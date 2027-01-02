use super::*;
use aegon_core::moe_cache::{MAX_MULTI_POOL_CLASSES, bucket_expert_strides};

fn sample_qwen4_35b_cfg() -> Qwen4MoeConfig {
    let num_hidden_layers = 40;
    let recurrent_layers = (0..num_hidden_layers).map(|i| (i + 1) % 4 != 0).collect();
    Qwen4MoeConfig {
        vocab_size: 248_320,
        hidden_size: 2048,
        num_hidden_layers,
        hc_count: 4,
        hc_lowrank: 256,
        num_attention_heads: 16,
        num_key_value_heads: 2,
        head_dim: 256,
        rotary_dim: 64,
        rope_theta: 10_000_000.0,
        rms_norm_eps: 1e-6,
        recurrent_layers,
        indexer_n_heads: 4,
        indexer_head_dim: 128,
        indexer_budget: 2048,
        indexer_compress_ratio: 4,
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
        eos_token_ids: vec![248_046],
    }
}

#[test]
fn state_and_snap_layout_is_aligned_and_disjoint() {
    let cfg = sample_qwen4_35b_cfg();
    let layout = build_state_and_snap_layout(&cfg, 2048, KvFormat::F16);

    assert_eq!(layout.restore_entries.len(), 60);
    assert!(layout.restore_entries.len() <= MAX_RESTORE_ENTRIES);
    assert_eq!(layout.state_total_bytes % 4096, 0);
    assert_eq!(layout.snap_step_stride % (DATA_ALIGN as usize), 0);

    let mut dst_ranges: Vec<(u64, u64)> = Vec::new();
    let mut src_ranges: Vec<(u64, u64)> = Vec::new();
    for e in &layout.restore_entries {
        assert_eq!(e.dst_off as u64 % DATA_ALIGN, 0);
        assert_eq!(e.src_off as u64 % DATA_ALIGN, 0);
        assert!(e.n_bytes > 0);
        let d0 = e.dst_off as u64;
        let d1 = d0 + e.n_bytes as u64;
        let s0 = e.src_off as u64;
        let s1 = s0 + e.n_bytes as u64;
        assert!(d1 <= layout.state_total_bytes as u64);
        assert!(s1 <= layout.snap_step_stride as u64);
        dst_ranges.push((d0, d1));
        src_ranges.push((s0, s1));
    }
    dst_ranges.sort_unstable();
    src_ranges.sort_unstable();
    for w in dst_ranges.windows(2) {
        assert!(w[0].1 <= w[1].0, "overlapping dst ranges: {:?} vs {:?}", w[0], w[1]);
    }
    for w in src_ranges.windows(2) {
        assert!(w[0].1 <= w[1].0, "overlapping src ranges: {:?} vs {:?}", w[0], w[1]);
    }

    for l in 0..cfg.num_hidden_layers {
        if !cfg.is_recurrent(l) {
            assert_eq!(layout.layer_snap_offs[l], (0, 0));
        }
    }
}

#[test]
fn method16_l2_and_cache_batch_sizing_supports_b32() {
    let cfg = sample_qwen4_35b_cfg();
    assert!(supports_method16_batch(&cfg, true));
    assert!(!supports_method16_batch(&cfg, false));

    assert!(q4p_batch_fits_l2(&cfg, 32));
    assert!(!q4p_batch_fits_l2(&cfg, 33));
    assert!(!q4p_batch_fits_l2(&cfg, 0));

    assert_eq!(compute_max_prefill_batch(&cfg, 2168, 32), 32);
    assert_eq!(compute_max_prefill_batch(&cfg, 2168, 16), 16);

    assert_eq!(compute_max_prefill_batch(&cfg, 200, 32), 23);
    assert_eq!(compute_max_prefill_batch(&cfg, 64, 32), 6);
    assert_eq!(compute_max_prefill_batch(&cfg, 16, 32), 0);

    let mut big = cfg.clone();
    big.num_attention_heads = 32;
    assert!(!q4p_batch_fits_l2(&big, 32));
    assert!(!q4p_batch_fits_l2(&big, 19));
    assert!(q4p_batch_fits_l2(&big, 18));
    assert_eq!(compute_max_prefill_batch(&big, 2168, 32), 18);
}

#[test]
fn ple_verify_snapshots_restore_exact_step_state() {
    let eos = 248_044u32;
    let hc_hs = 16usize;
    let state_len = 9usize;
    let dilation = 3usize;
    let mut live = PleState::new(eos, state_len, dilation, hc_hs);
    let mut snaps = PleVerifySnapshots::new();

    snaps.ensure_for(&live, DEFAULT_VERIFY_BATCH);
    assert_eq!(snaps.slots.len(), DEFAULT_VERIFY_BATCH - 1);

    let tokens = [101u32, 202u32, eos, 404u32, 505u32, 606u32, eos, 808u32];
    let mut expected_after: Vec<PleState> = Vec::new();
    for (t, &tok) in tokens.iter().enumerate() {
        if tok == eos {
            live.prev_tokens = [eos; 2];
        } else {
            live.prev_tokens[0] = live.prev_tokens[1];
            live.prev_tokens[1] = tok;
        }
        let r0 = live.ring_pos;
        for c in 0..hc_hs {
            live.conv_hist[r0 * hc_hs + c] = (t as f32 + 1.0) * 10.0 + c as f32;
        }
        live.ring_pos = (r0 + 1) % live.state_len;
        expected_after.push(live.clone());
        if t + 1 < tokens.len() {
            snaps.capture_step(t, &live);
        }
    }

    assert_eq!(snaps.slots.len(), MAX_VERIFY_BATCH - 1);
    assert_eq!(live, expected_after[MAX_VERIFY_BATCH - 1]);

    for keep in (1..MAX_VERIFY_BATCH).rev() {
        let mut restored = live.clone();
        snaps.restore_kept(keep, &mut restored).unwrap();
        assert_eq!(restored, expected_after[keep - 1]);
    }

    let mut tmp = live.clone();
    assert!(snaps.restore_kept(0, &mut tmp).is_err());
    assert!(snaps.restore_kept(MAX_VERIFY_BATCH, &mut tmp).is_err());
}

#[test]
fn verify_batch8_lazy_budget_and_plain_decode_unchanged() {
    let cfg = sample_qwen4_35b_cfg();
    let layout = build_state_and_snap_layout(&cfg, 4096, KvFormat::Q8G32);
    assert_eq!(layout.n_recurrent, 30);
    assert_eq!(
        snap_bytes_for_batch(layout.snap_step_stride, layout.n_recurrent, layout.snap_input_row_bytes, 1),
        0
    );
    let b4_snap = snap_bytes_for_batch(
        layout.snap_step_stride,
        layout.n_recurrent,
        layout.snap_input_row_bytes,
        DEFAULT_VERIFY_BATCH,
    );
    let b8_snap = snap_bytes_for_batch(
        layout.snap_step_stride,
        layout.n_recurrent,
        layout.snap_input_row_bytes,
        MAX_VERIFY_BATCH,
    );
    assert_eq!(
        b4_snap,
        align_up((layout.snap_step_stride + 3 * layout.n_recurrent * layout.snap_input_row_bytes) as u64, 4096)
    );
    assert_eq!(
        b8_snap,
        align_up((layout.snap_step_stride + 7 * layout.n_recurrent * layout.snap_input_row_bytes) as u64, 4096)
    );
    assert!(b8_snap < 75 * 1024 * 1024, "compact replay snap at B=8 must stay under 75 MiB, got {b8_snap}");
    assert!(b8_snap > b4_snap);

    let r1 = compute_dsp_dynamic_va_reserve_for_verify(&cfg, 1, None);
    let r4 = compute_dsp_dynamic_va_reserve_for_verify(&cfg, DEFAULT_VERIFY_BATCH, None);
    let r8 = compute_dsp_dynamic_va_reserve_for_verify(&cfg, MAX_VERIFY_BATCH, None);
    assert_eq!(r1, 16 * 1024 * 1024);
    assert_eq!(r4, 64 * 1024 * 1024);
    assert_eq!(r8, 64 * 1024 * 1024);

    for b in 1..=MAX_VERIFY_BATCH {
        assert!(q4p_batch_fits_l2(&cfg, b), "Qwen4-35B L2 must fit B={b}");
    }
}

#[test]
fn group_routed_experts_merges_shared_experts_across_batch() {
    let mut routes = [Qwen4RouteOut::default(); 4];
    routes[0].top_idx[0] = 7;  routes[0].top_w[0] = 0.6;
    routes[0].top_idx[1] = 42; routes[0].top_w[1] = 0.4;
    routes[1].top_idx[0] = 7;  routes[1].top_w[0] = 0.7;
    routes[1].top_idx[1] = 99; routes[1].top_w[1] = 0.3;
    routes[2].top_idx[0] = 42; routes[2].top_w[0] = 0.8;
    routes[2].top_idx[1] = 7;  routes[2].top_w[1] = 0.2;
    routes[3].top_idx[0] = 99; routes[3].top_w[0] = 0.5;
    routes[3].top_idx[1] = 12; routes[3].top_w[1] = 0.5;

    let (eids, groups) = group_routed_experts(&routes, 2, 256);
    assert_eq!(eids, vec![7, 42, 99, 12]);
    assert_eq!(groups.len(), 4);

    assert_eq!(groups[0].n_toks, 3);
    assert_eq!(&groups[0].tok_idx[..3], &[0, 1, 2]);
    assert_eq!(&groups[0].tok_k[..3], &[0, 0, 1]);
    assert_eq!(&groups[0].tok_w[..3], &[0.6, 0.7, 0.2]);

    assert_eq!(groups[1].n_toks, 2);
    assert_eq!(&groups[1].tok_idx[..2], &[0, 2]);
    assert_eq!(&groups[1].tok_k[..2], &[1, 0]);

    let mut routes32 = vec![Qwen4RouteOut::default(); 32];
    for (t, r) in routes32.iter_mut().enumerate() {
        r.top_idx[0] = 5;
        r.top_w[0] = (t as f32 + 1.0) * 0.01;
    }
    let (eids32, groups32) = group_routed_experts(&routes32, 1, 256);
    assert_eq!(eids32, vec![5]);
    assert_eq!(groups32[0].n_toks, 32);
    assert_eq!(groups32[0].tok_idx[31], 31);
}

#[test]
fn hexagon_cache_engine_prefetch_handoff_and_dsp_sync() {
    let slot_stride = 4096usize;
    let payload_bytes = 512usize;
    let n_slots = 6usize;

    let mut slab0 = vec![0xAAu8; 3 * slot_stride];
    let mut slab1 = vec![0xAAu8; 3 * slot_stride];
    let mut storage = Vec::with_capacity(n_slots);
    for i in 0..3 {
        let off = i * slot_stride;
        storage.push(ExpertSlotStorage {
            slab_idx: 0,
            offset: off,
            stride: slot_stride,
            ptr: unsafe { slab0.as_mut_ptr().add(off) },
            dsp_va: 0x1000_0000 + off as u32,
        });
    }
    for i in 0..3 {
        let off = i * slot_stride;
        storage.push(ExpertSlotStorage {
            slab_idx: 1,
            offset: off,
            stride: slot_stride,
            ptr: unsafe { slab1.as_mut_ptr().add(off) },
            dsp_va: 0x2000_0000 + off as u32,
        });
    }
    assert_eq!(storage[0].slab_idx, 0);
    assert_eq!(storage[3].slab_idx, 1);
    assert_eq!(storage[4].offset, slot_stride);

    let src_blobs: Vec<Vec<u8>> = (0..16u8)
        .map(|e| vec![e.wrapping_mul(17).wrapping_add(3); payload_bytes])
        .collect();

    let mut engine = HexagonCacheEngine::new(4, 16, 2, n_slots, slot_stride, 2);

    let issued = engine.submit_prefetches(&storage, 1, &[3, 7, 11], payload_bytes, |eid| {
        let b = &src_blobs[eid as usize];
        Some(PrefetchSrc::Mmap {
            ptr: b.as_ptr() as usize,
            len: b.len(),
        })
    });
    assert_eq!(issued, 3);
    assert_eq!(engine.stats().prefetch_issued, 3);
    let pf_slots: Vec<usize> = engine.inflight_slots.iter().map(|&(s, _, _, _, _)| s).collect();
    for s in pf_slots {
        assert_eq!(engine.prefetch_pool.wait_slot(s), PrefetchOutcome::Ready);
    }

    let mut decisions = [SlotDecision::Hit(0); 2];
    engine
        .plan_single_with_retry(&storage, 1, &[3, 7], &mut decisions)
        .unwrap();
    let mut slots_used = Vec::new();
    for (i, &dec) in decisions.iter().enumerate() {
        let eid = [3u32, 7u32][i];
        match dec {
            SlotDecision::Hit(slot) => {
                assert!(
                    engine.needs_dsp_sync[slot],
                    "reaped prefetched slot {slot} MUST require FastRPC DSP sync on first use"
                );
                engine.needs_dsp_sync[slot] = false;
                slots_used.push((slot, eid));
            }
            SlotDecision::PrefetchPending(slot) => {
                assert!(engine.await_pending_slot(&storage, slot, payload_bytes));
                assert!(engine.needs_dsp_sync[slot]);
                engine.needs_dsp_sync[slot] = false;
                slots_used.push((slot, eid));
            }
            other => panic!("expected Hit or PrefetchPending for prefetched eid={eid}, got {other:?}"),
        }
    }
    for &(slot, eid) in &slots_used {
        let dst = unsafe { std::slice::from_raw_parts(storage[slot].ptr, slot_stride) };
        assert_eq!(&dst[..payload_bytes], src_blobs[eid as usize].as_slice());
        assert!(
            dst[payload_bytes..payload_bytes + 128].iter().all(|&b| b == 0),
            "128-byte HVX tail must be zeroed after prefetch"
        );
    }
    assert_eq!(engine.stats().prefetch_hits, 2);

    engine
        .plan_single_with_retry(&storage, 1, &[3, 7], &mut decisions)
        .unwrap();
    for &dec in &decisions {
        match dec {
            SlotDecision::Hit(slot) => assert!(!engine.needs_dsp_sync[slot]),
            other => panic!("expected coherent Hit on second access, got {other:?}"),
        }
    }

    engine.assignments_buf.clear();
    engine.assignments_buf.push(ExpertAssignment { token: 0, expert: 11, weight: 0.6 });
    engine.assignments_buf.push(ExpertAssignment { token: 1, expert: 11, weight: 0.4 });
    engine.assignments_buf.push(ExpertAssignment { token: 0, expert: 12, weight: 0.5 });
    engine.plan_grouped_with_retry(&storage, 1).unwrap();
    assert_eq!(engine.grouped_plan.groups.len(), 2);
    let g11 = engine
        .grouped_plan
        .groups
        .iter()
        .find(|g| g.expert == 11)
        .copied()
        .unwrap();
    assert_eq!(engine.grouped_plan.group_tokens(&g11), &[0, 1]);
    match g11.status {
        GroupStatus::Hit => assert!(engine.needs_dsp_sync[g11.slot]),
        GroupStatus::PrefetchPending => {
            assert!(engine.await_pending_slot(&storage, g11.slot, payload_bytes));
        }
        GroupStatus::Miss => panic!("expert 11 was prefetched and should not miss"),
    }
    assert_eq!(engine.stats().prefetch_hits, 3);

    engine.drain_prefetches();
}

#[test]
fn hexagon_cache_engine_cancels_inflight_on_tight_capacity() {
    let slot_stride = 4096usize;
    let payload_bytes = 256usize;
    let n_slots = 4usize;
    let mut slab = vec![0u8; n_slots * slot_stride];
    let storage: Vec<ExpertSlotStorage> = (0..n_slots)
        .map(|i| ExpertSlotStorage {
            slab_idx: 0,
            offset: i * slot_stride,
            stride: slot_stride,
            ptr: unsafe { slab.as_mut_ptr().add(i * slot_stride) },
            dsp_va: 0x3000_0000 + (i * slot_stride) as u32,
        })
        .collect();
    let src = vec![0x55u8; payload_bytes];
    let mut engine = HexagonCacheEngine::new(4, 16, 4, n_slots, slot_stride, 1);

    let _ = engine.submit_prefetches(&storage, 1, &[10, 11], payload_bytes, |_| {
        Some(PrefetchSrc::Mmap {
            ptr: src.as_ptr() as usize,
            len: src.len(),
        })
    });

    let mut decisions = [SlotDecision::Hit(0); 4];
    engine
        .plan_single_with_retry(&storage, 0, &[0, 1, 2, 3], &mut decisions)
        .unwrap();
    for &d in &decisions {
        assert!(matches!(d, SlotDecision::Miss(_)));
    }
    engine.drain_prefetches();
}

#[test]
fn predict_batch_lookahead_prioritizes_shared_experts() {
    let hs = 4usize;
    let num_experts = 8usize;
    let mut router = vec![0.0f32; num_experts * hs];
    router[0] = 2.0;
    router[hs + 1] = 2.0;
    router[2 * hs + 2] = 2.0;
    router[3 * hs + 3] = 2.0;
    router[4 * hs] = 0.2;
    router[4 * hs + 1] = 0.2;

    let h1 = [0.5f32, 0.0, 1.0, 0.0];
    let mut out = Vec::new();
    let mut scratch = Vec::new();
    predict_batch_lookahead_experts(&h1, 1, hs, &RouterI8::new(&router, num_experts), num_experts, 2, 2, &mut out, &mut scratch);
    assert_eq!(out, vec![2, 0]);

    let h3 = [
        0.8f32, 1.0, 0.0, 0.0,
        0.7f32, 1.0, 0.0, 0.0,
        0.0f32, 1.0, 0.0, 0.9,
    ];
    predict_batch_lookahead_experts(&h3, 3, hs, &RouterI8::new(&router, num_experts), num_experts, 2, 3, &mut out, &mut scratch);
    assert_eq!(out, vec![1, 0, 3]);
}

#[test]
fn resolve_tok_rank_k_handles_ties_and_duplicate_experts_under_any_group_order() {
    let mut routes = [Qwen4RouteOut::default(); 4];
    routes[0].top_idx[..4].copy_from_slice(&[5, 2, 9, 5]);
    routes[0].top_w[..4].copy_from_slice(&[0.4, 0.3, 0.2, 0.1]);
    routes[1].top_idx[..4].copy_from_slice(&[2, 5, 11, 9]);
    routes[1].top_w[..4].copy_from_slice(&[0.35, 0.25, 0.25, 0.15]);

    let mut used = [0u16; Q4_PREFILL_MAX_B];
    assert_eq!(resolve_tok_rank_k(&routes, 0, 9, 4, &mut used), 2);
    assert_eq!(resolve_tok_rank_k(&routes, 1, 9, 4, &mut used), 3);
    assert_eq!(resolve_tok_rank_k(&routes, 0, 5, 4, &mut used), 0);
    assert_eq!(resolve_tok_rank_k(&routes, 0, 5, 4, &mut used), 3);
    assert_eq!(resolve_tok_rank_k(&routes, 1, 5, 4, &mut used), 1);
    assert_eq!(resolve_tok_rank_k(&routes, 1, 11, 4, &mut used), 2);
    assert_eq!(resolve_tok_rank_k(&routes, 0, 2, 4, &mut used), 1);
    assert_eq!(resolve_tok_rank_k(&routes, 1, 2, 4, &mut used), 0);
    assert_eq!(used[0], 0b1111);
    assert_eq!(used[1], 0b1111);
}

#[test]
fn hvx_host_qwen4_moe_batch_exact_and_scalar_ref() {
    let manifest = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dsp_dir = manifest.join("../../dsp/aegon_dsp");
    let src = dsp_dir.join("hvx_host_verify.c");
    let bin = std::env::temp_dir().join(format!(
        "aegon_hvx_host_verify_moe_{}",
        std::process::id()
    ));
    let st = std::process::Command::new("cc")
        .args(["-O0", "-Wall", "-Wextra", "-Wno-psabi", "-Werror", "-I"])
        .arg(&dsp_dir)
        .arg(&src)
        .args(["-lm", "-o"])
        .arg(&bin)
        .status()
        .expect("compile hvx_host_verify.c");
    assert!(st.success(), "cc hvx_host_verify.c failed");

    let out = std::process::Command::new(&bin)
        .arg("--self-test-moe")
        .output()
        .expect("run hvx_host_verify --self-test-moe");
    let _ = std::fs::remove_file(&bin);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "MOE self-test failed:\nstdout: {stdout}\nstderr: {stderr}"
    );
    assert!(
        stdout.contains("MOE_SELF_TEST PASS"),
        "missing MOE_SELF_TEST PASS in stdout: {stdout}"
    );
}

fn dsp_aegon_q2g64_mat_layout(rows: u32, cols: u32) -> (u32, u32) {
    let sc_off = ((rows * (cols >> 2)) + 127) & !127;
    let total = ((sc_off + rows * ((cols >> 6) << 1)) + 127) & !127;
    (sc_off, total)
}

fn dsp_aegon_q2g32_mat_layout(rows: u32, cols: u32) -> (u32, u32) {
    let sc_off = ((rows * (cols >> 2)) + 127) & !127;
    let total = ((sc_off + rows * ((cols >> 5) << 1)) + 127) & !127;
    (sc_off, total)
}

fn dsp_aegon_q3g32_mat_layout(rows: u32, cols: u32) -> (u32, u32, u32) {
    let hi1_off = ((rows * (cols >> 2)) + 127) & !127;
    let sc_off = ((hi1_off + rows * (cols >> 3)) + 127) & !127;
    let total = ((sc_off + rows * ((cols >> 5) << 1)) + 127) & !127;
    (hi1_off, sc_off, total)
}

fn dsp_aegon_exp_dtype_at(packed: u32, k: u32) -> u32 {
    (packed >> (k << 1)) & 3
}

fn dsp_aegon_grp_ntoks(raw: u32) -> u32 {
    raw & 0x3FFF_FFFF
}

fn dsp_aegon_grp_dtype(raw: u32) -> u32 {
    (raw >> 30) & 3
}

fn dsp_layer_desc_ok(l: &Qwen4LayerDesc) -> bool {
    let hs = l.hidden_size;
    let hc = l.hc_count;
    let lr = l.hc_lowrank;
    let std_res = (l.layer_flags & Q4_LAYER_FLAG_STD_RESIDUAL) != 0;
    let is_shortconv = (l.layer_flags & Q4_LAYER_FLAG_SHORTCONV) != 0;
    if hs == 0 || hs > 2048 || (hs & 255) != 0 {
        return false;
    }
    if hc == 0 || hc > 4 || (hc as u64) * (hs as u64) > 8192 {
        return false;
    }
    if !std_res && (lr == 0 || lr.saturating_add(hc) > 1024 || (lr & 255) != 0) {
        return false;
    }
    if l.num_experts == 0 || l.num_experts > 1024 {
        return false;
    }
    if l.top_k == 0 || l.top_k > 16 || l.top_k > l.num_experts {
        return false;
    }
    if l.shexp_inter > 2048 || (l.shexp_inter & 255) != 0 {
        return false;
    }
    if is_shortconv {
        if l.ssm_state_size < 2 || l.ssm_state_size > 8 {
            return false;
        }
    } else if l.is_full_attn == 0 {
        let n_kh = l.ssm_num_k_heads;
        let n_vh = l.ssm_num_v_heads;
        let d_k = l.ssm_state_size;
        let inner = l.ssm_inner_size;
        if n_kh == 0 || n_vh == 0 || n_vh > 32 || d_k == 0 {
            return false;
        }
        if inner == 0 || inner > 4096 || (inner & 255) != 0 || !inner.is_multiple_of(n_vh) {
            return false;
        }
        let qk_dim = (n_kh as u64) * (d_k as u64);
        let qkv_dim = 2 * qk_dim + (inner as u64);
        if qkv_dim > 8192 || qkv_dim + (inner as u64) > 12288 {
            return false;
        }
    } else {
        let n_heads = l.num_heads;
        let n_kv = l.num_kv_heads;
        let hd = l.head_dim;
        let rot = l.rotary_dim;
        if n_kv == 0 || n_heads < n_kv || !n_heads.is_multiple_of(n_kv) {
            return false;
        }
        if hd == 0 || hd > 512 || (hd & 63) != 0 {
            return false;
        }
        if rot > hd || rot > 128 || (rot & 1) != 0 {
            return false;
        }
        let q_dim = (n_heads as u64) * (hd as u64);
        let kv_dim = (n_kv as u64) * (hd as u64);
        if q_dim == 0 || q_dim > 4096 || (q_dim & 255) != 0 {
            return false;
        }
        if kv_dim == 0 || kv_dim > 2048 {
            return false;
        }
    }
    true
}

fn dsp_step_desc_ok(d: &Qwen4MoeStepDesc) -> bool {
    if d.top_k > 16 || d.total_top_k > 16 || d.hs > 2048 || d.hc > 4 || d.inter > 2048 {
        return false;
    }
    if d.gate_is_q4k > 7 {
        return false;
    }
    for k in 0..d.top_k as usize {
        if d.exp_slot[k] >= 16 {
            return false;
        }
    }
    if d.has_next_layer != 0 && !dsp_layer_desc_ok(&d.next_layer) {
        return false;
    }
    if d.top_k > 0 {
        if d.gate_is_q4k <= 1 {
            if d.hs == 0 || (d.hs & 255) != 0 {
                return false;
            }
            if d.inter == 0 || d.inter > 512 || (d.inter & 255) != 0 {
                return false;
            }
        } else if d.gate_is_q4k <= 5 {
            if d.hs == 0 || (d.hs & 511) != 0 {
                return false;
            }
            if d.inter == 0 || d.inter > 1024 || (d.inter & 511) != 0 {
                return false;
            }
            if d.gate_is_q4k == 5 {
                for k in 0..d.top_k {
                    if dsp_aegon_exp_dtype_at(d.up_is_q4k, k) > 2 {
                        return false;
                    }
                }
            }
        } else {
            if d.down_is_q4k > 7 {
                return false;
            }
            let in_align_mask = if d.gate_is_q4k == 7 { 511 } else { 255 };
            if d.hs == 0 || (d.hs & in_align_mask) != 0 {
                return false;
            }
            let dn_fmt = if d.down_is_q4k >= 4 {
                d.down_is_q4k
            } else {
                d.gate_is_q4k
            };
            let dn_align_mask = if dn_fmt == 5 || dn_fmt == 7 { 511 } else { 255 };
            if d.inter == 0 || (d.inter & dn_align_mask) != 0 {
                return false;
            }
        }
    }
    true
}

fn write_test_aegon_experts_file(
    path: &std::path::Path,
    cfg: &Qwen4MoeConfig,
    layer_specs: &[(usize, u32, Vec<ExpertDType>)],
) {
    use aegon_core::format::{AegonWriter, ArchId, DType, encode_expert_map_entry};

    let hs = cfg.hidden_size;
    let inter = cfg.moe_intermediate_size;
    let cfg_json = cfg.to_json_bytes();

    let mut wr = AegonWriter::create(path, ArchId::QwenMoE, &cfg_json, b"").unwrap();
    for &(layer, had_log2, ref dtypes) in layer_specs {
        let first = dtypes[0];
        let homogeneous = dtypes.iter().all(|&dt| dt == first);
        if homogeneous {
            let stride = first.record_bytes(hs, inter);
            let mut blob = Vec::with_capacity(dtypes.len() * stride);
            for eid in 0..dtypes.len() {
                let tag = ((layer as u8).wrapping_mul(31))
                    .wrapping_add((eid as u8).wrapping_mul(13))
                    .wrapping_add(first.fmt_id() + 1);
                for i in 0..stride {
                    blob.push(tag.wrapping_add((i % 251) as u8));
                }
            }
            wr.add_tensor_with_flags(
                &first.tensor_name(layer),
                first.dtype(),
                &[dtypes.len() as u64, stride as u64],
                had_log2,
                &blob,
            )
            .unwrap();
        } else {
            let mut buckets: [Vec<u8>; 4] = Default::default();
            let mut counts = [0usize; 4];
            let mut map_bytes = Vec::with_capacity(dtypes.len() * 2);
            for (eid, &dt) in dtypes.iter().enumerate() {
                let local_idx = counts[dt as usize];
                counts[dt as usize] += 1;
                let stride = dt.record_bytes(hs, inter);
                let tag = ((layer as u8).wrapping_mul(31))
                    .wrapping_add((eid as u8).wrapping_mul(13))
                    .wrapping_add(dt.fmt_id() + 1);
                for i in 0..stride {
                    buckets[dt as usize].push(tag.wrapping_add((i % 251) as u8));
                }
                let entry = encode_expert_map_entry(dt, local_idx).unwrap();
                map_bytes.extend_from_slice(&entry.to_le_bytes());
            }
            for dt in ExpertDType::ALL {
                let n = counts[dt as usize];
                if n > 0 {
                    let stride = dt.record_bytes(hs, inter);
                    wr.add_tensor_with_flags(
                        &dt.tensor_name(layer),
                        dt.dtype(),
                        &[n as u64, stride as u64],
                        had_log2,
                        &buckets[dt as usize],
                    )
                    .unwrap();
                }
            }
            wr.add_tensor_with_flags(
                &format!("blk.{layer}.exps_map"),
                DType::U16,
                &[dtypes.len() as u64],
                0,
                &map_bytes,
            )
            .unwrap();
        }
    }
    wr.finish().unwrap();
}

fn prefill_desc_bytes(d: &Qwen4PrefillDesc) -> &[u8; 372] {
    // SAFETY: `Qwen4PrefillDesc` is `#[repr(C)]`, 372 bytes with no padding.
    unsafe { &*(d as *const Qwen4PrefillDesc).cast() }
}

fn exp_group_bytes(g: &Qwen4ExpGroup) -> &[u8; 200] {
    // SAFETY: `Qwen4ExpGroup` is `#[repr(C)]`, 200 bytes with no padding.
    unsafe { &*(g as *const Qwen4ExpGroup).cast() }
}

#[test]
fn legacy_homogeneous_q2_descriptors_are_byte_identical() {
    let mut cfg = sample_qwen4_35b_cfg();
    cfg.num_hidden_layers = 2;
    cfg.num_experts = 8;
    cfg.num_experts_per_tok = 4;
    let hs = cfg.hidden_size;
    let hc = cfg.hc_count;
    let inter = cfg.moe_intermediate_size;

    let path = std::env::temp_dir().join(format!(
        "aegon_hex_legacy_q2_{}.aegon",
        std::process::id()
    ));
    write_test_aegon_experts_file(
        &path,
        &cfg,
        &[
            (0, 6, vec![ExpertDType::Q2G32; cfg.num_experts]),
            (1, 6, vec![ExpertDType::Q2G64; cfg.num_experts]),
        ],
    );
    let weights = WeightSource::open(&path).unwrap();
    let en_g32 = inspect_layer_experts(&weights, &cfg, 0).unwrap();
    let en_g64 = inspect_layer_experts(&weights, &cfg, 1).unwrap();
    assert!(en_g32.is_aegon() && en_g64.is_aegon());
    assert_eq!(weights.max_expert_bytes(), ExpertDType::Q2G32.record_bytes(hs, inter));

    let items_g32 = [
        StepExpertItem { dsp_va: 0x1000_0000, weight: 0.40, slot_k: 0, dtype: Some(ExpertDType::Q2G32) },
        StepExpertItem { dsp_va: 0x1010_0000, weight: 0.30, slot_k: 1, dtype: Some(ExpertDType::Q2G32) },
        StepExpertItem { dsp_va: 0x1020_0000, weight: 0.20, slot_k: 2, dtype: Some(ExpertDType::Q2G32) },
        StepExpertItem { dsp_va: 0x1030_0000, weight: 0.10, slot_k: 3, dtype: Some(ExpertDType::Q2G32) },
    ];
    let step_g32 = build_moe_step_desc(&en_g32, hs, hc, inter, 4, &items_g32);
    let mut expected_step_g32 = Qwen4MoeStepDesc {
        top_k: 4,
        hs: hs as u32,
        hc: hc as u32,
        inter: inter as u32,
        gate_bytes: aegon_core::quant::q2_g32_total_bytes(inter, hs) as u32,
        up_bytes: aegon_core::quant::q2_g32_total_bytes(inter, hs) as u32,
        gate_is_q4k: 2,
        up_is_q4k: 0,
        down_is_q4k: 0,
        has_next_layer: 0,
        return_h_streams: 0,
        exps_had_log2: 6,
        total_top_k: 4,
        exp_dsp_va: [0; 16],
        top_w: [0.0; 16],
        exp_slot: [0; 16],
        next_layer: Qwen4LayerDesc::default(),
    };
    for (i, it) in items_g32.iter().enumerate() {
        expected_step_g32.exp_dsp_va[i] = it.dsp_va;
        expected_step_g32.top_w[i] = it.weight;
        expected_step_g32.exp_slot[i] = it.slot_k;
    }
    assert_eq!(step_g32.as_bytes(), expected_step_g32.as_bytes());

    let items_g64 = [
        StepExpertItem { dsp_va: 0x2000_0000, weight: 0.65, slot_k: 0, dtype: Some(ExpertDType::Q2G64) },
        StepExpertItem { dsp_va: 0x2010_0000, weight: 0.35, slot_k: 2, dtype: Some(ExpertDType::Q2G64) },
    ];
    let step_g64 = build_moe_step_desc(&en_g64, hs, hc, inter, 4, &items_g64);
    let mut expected_step_g64 = Qwen4MoeStepDesc {
        top_k: 2,
        hs: hs as u32,
        hc: hc as u32,
        inter: inter as u32,
        gate_bytes: aegon_core::quant::q2_g64_total_bytes(inter, hs) as u32,
        up_bytes: aegon_core::quant::q2_g64_total_bytes(inter, hs) as u32,
        gate_is_q4k: 3,
        up_is_q4k: 0,
        down_is_q4k: 0,
        has_next_layer: 0,
        return_h_streams: 0,
        exps_had_log2: 6,
        total_top_k: 4,
        exp_dsp_va: [0; 16],
        top_w: [0.0; 16],
        exp_slot: [0; 16],
        next_layer: Qwen4LayerDesc::default(),
    };
    for (i, it) in items_g64.iter().enumerate() {
        expected_step_g64.exp_dsp_va[i] = it.dsp_va;
        expected_step_g64.top_w[i] = it.weight;
        expected_step_g64.exp_slot[i] = it.slot_k;
    }
    assert_eq!(step_g64.as_bytes(), expected_step_g64.as_bytes());

    let p_g32 = build_prefill_moe_desc(&en_g32, 4, hs, hc, inter, 4, 5, 1 | 2);
    let expected_p_g32 = Qwen4PrefillDesc {
        op_code: 1,
        batch: 4,
        flags: 1 | 2,
        hs: hs as u32,
        hc: hc as u32,
        inter: inter as u32,
        gate_bytes: aegon_core::quant::q2_g32_total_bytes(inter, hs) as u32,
        up_bytes: aegon_core::quant::q2_g32_total_bytes(inter, hs) as u32,
        n_groups: 5,
        snap_dsp_va: 0,
        snap_step_stride: 0,
        snap_conv_off: 0,
        snap_s_off: 0,
        exps_had_log2: 6,
        top_k: 4,
        layer: Qwen4LayerDesc::default(),
    };
    assert_eq!(prefill_desc_bytes(&p_g32), prefill_desc_bytes(&expected_p_g32));

    let p_g64 = build_prefill_moe_desc(&en_g64, 4, hs, hc, inter, 4, 5, 1 | 2);
    let expected_p_g64 = Qwen4PrefillDesc {
        flags: 1 | 2 | 8,
        gate_bytes: aegon_core::quant::q2_g64_total_bytes(inter, hs) as u32,
        up_bytes: aegon_core::quant::q2_g64_total_bytes(inter, hs) as u32,
        ..expected_p_g32
    };
    assert_eq!(prefill_desc_bytes(&p_g64), prefill_desc_bytes(&expected_p_g64));

    let slot_stride = align_up((weights.max_expert_bytes() + 128) as u64, 4096) as usize;
    let mut slab = vec![0u8; 8 * slot_stride];
    let storage: Vec<ExpertSlotStorage> = (0..8)
        .map(|i| ExpertSlotStorage {
            slab_idx: 0,
            offset: i * slot_stride,
            stride: slot_stride,
            ptr: unsafe { slab.as_mut_ptr().add(i * slot_stride) },
            dsp_va: 0x4000_0000 + (i * slot_stride) as u32,
        })
        .collect();
    let mut engine = HexagonCacheEngine::new(2, 8, 2, 8, slot_stride, 1);
    let mut routes = [Qwen4RouteOut::default(); 2];
    routes[0].top_idx[..2].copy_from_slice(&[1, 3]);
    routes[0].top_w[..2].copy_from_slice(&[0.7, 0.3]);
    routes[1].top_idx[..2].copy_from_slice(&[3, 5]);
    routes[1].top_w[..2].copy_from_slice(&[0.6, 0.4]);

    let plan_g32 = engine
        .plan_grouped_batch(&storage, &weights, 0, &en_g32, &routes, 2)
        .unwrap();
    assert_eq!(plan_g32.miss_groups.len(), 3);
    let mut expected_grp = Qwen4ExpGroup {
        exp_dsp_va: plan_g32.miss_groups[1].exp_dsp_va,
        n_toks: 2,
        tok_idx: [0; Q4_PREFILL_MAX_B],
        tok_k: [0; Q4_PREFILL_MAX_B],
        tok_w: [0.0; Q4_PREFILL_MAX_B],
    };
    expected_grp.tok_idx[..2].copy_from_slice(&[0, 1]);
    expected_grp.tok_k[..2].copy_from_slice(&[1, 0]);
    expected_grp.tok_w[..2].copy_from_slice(&[0.3, 0.6]);
    assert_eq!(exp_group_bytes(&plan_g32.miss_groups[1]), exp_group_bytes(&expected_grp));
    let expected_sync_g32 = (ExpertDType::Q2G32.record_bytes(hs, inter) + 128).min(slot_stride);
    assert_eq!(plan_g32.miss_sync_lens, vec![expected_sync_g32; 3]);

    engine.drain_prefetches();
    let _ = std::fs::remove_file(&path);
}

#[test]
fn homogeneous_q3g32_and_mixed_layer_descriptors_match_dsp_abi() {
    let mut cfg = sample_qwen4_35b_cfg();
    cfg.num_hidden_layers = 4;
    cfg.num_experts = 8;
    cfg.num_experts_per_tok = 8;
    let hs = cfg.hidden_size;
    let hc = cfg.hc_count;
    let inter = cfg.moe_intermediate_size;

    let (_, g_q2g64) = dsp_aegon_q2g64_mat_layout(inter as u32, hs as u32);
    let (_, d_q2g64) = dsp_aegon_q2g64_mat_layout(hs as u32, inter as u32);
    let (_, g_q2g32) = dsp_aegon_q2g32_mat_layout(inter as u32, hs as u32);
    let (_, d_q2g32) = dsp_aegon_q2g32_mat_layout(hs as u32, inter as u32);
    let (hi_g_q3, sc_g_q3, g_q3g32) = dsp_aegon_q3g32_mat_layout(inter as u32, hs as u32);
    let (hi_d_q3, sc_d_q3, d_q3g32) = dsp_aegon_q3g32_mat_layout(hs as u32, inter as u32);
    assert_eq!(ExpertDType::Q2G64.gate_bytes(hs, inter), g_q2g64 as usize);
    assert_eq!(ExpertDType::Q2G64.down_bytes(hs, inter), d_q2g64 as usize);
    assert_eq!(ExpertDType::Q2G64.record_bytes(hs, inter), (2 * g_q2g64 + d_q2g64) as usize);
    assert_eq!(ExpertDType::Q2G32.gate_bytes(hs, inter), g_q2g32 as usize);
    assert_eq!(ExpertDType::Q2G32.down_bytes(hs, inter), d_q2g32 as usize);
    assert_eq!(ExpertDType::Q2G32.record_bytes(hs, inter), (2 * g_q2g32 + d_q2g32) as usize);
    assert_eq!(ExpertDType::Q3G32.gate_bytes(hs, inter), g_q3g32 as usize);
    assert_eq!(ExpertDType::Q3G32.down_bytes(hs, inter), d_q3g32 as usize);
    assert_eq!(ExpertDType::Q3G32.record_bytes(hs, inter), (2 * g_q3g32 + d_q3g32) as usize);
    assert_eq!(aegon_core::quant::q3_g32_hi1_offset(inter, hs), hi_g_q3 as usize);
    assert_eq!(aegon_core::quant::q3_g32_scales_offset(inter, hs), sc_g_q3 as usize);
    assert_eq!(aegon_core::quant::q3_g32_hi1_offset(hs, inter), hi_d_q3 as usize);
    assert_eq!(aegon_core::quant::q3_g32_scales_offset(hs, inter), sc_d_q3 as usize);

    let mixed_dtypes = vec![
        ExpertDType::Q2G64,
        ExpertDType::Q3G32,
        ExpertDType::Q2G32,
        ExpertDType::Q3G32,
        ExpertDType::Q2G64,
        ExpertDType::Q2G32,
        ExpertDType::Q3G32,
        ExpertDType::Q2G64,
    ];
    let path = std::env::temp_dir().join(format!(
        "aegon_hex_q3_mixed_abi_{}.aegon",
        std::process::id()
    ));
    write_test_aegon_experts_file(
        &path,
        &cfg,
        &[
            (0, 6, vec![ExpertDType::Q2G64; 8]),
            (1, 6, vec![ExpertDType::Q2G32; 8]),
            (2, 6, vec![ExpertDType::Q3G32; 8]),
            (3, 6, mixed_dtypes.clone()),
        ],
    );
    let weights = WeightSource::open(&path).unwrap();
    assert_eq!(weights.max_expert_bytes(), (2 * g_q3g32 + d_q3g32) as usize);
    let slot_stride = align_up((weights.max_expert_bytes() + 128) as u64, 4096) as usize;
    assert_eq!(slot_stride, 1_380_352);

    let en0 = inspect_layer_experts(&weights, &cfg, 0).unwrap();
    let en1 = inspect_layer_experts(&weights, &cfg, 1).unwrap();
    let en2 = inspect_layer_experts(&weights, &cfg, 2).unwrap();
    let en3 = inspect_layer_experts(&weights, &cfg, 3).unwrap();
    assert!(supports_method16_batch(&cfg, [en0.is_aegon(), en1.is_aegon(), en2.is_aegon(), en3.is_aegon()].into_iter().all(|x| x)));

    for eid in 0..8 {
        let (dt, _off, len, had) = weights.expert_location(3, eid).unwrap();
        assert_eq!(dt, mixed_dtypes[eid]);
        assert_eq!(had, 6);
        assert_eq!(len, dt.record_bytes(hs, inter));
    }

    let q3_items: Vec<StepExpertItem> = (0..4)
        .map(|k| StepExpertItem {
            dsp_va: 0x3000_0000 + (k as u32) * slot_stride as u32,
            weight: 0.25,
            slot_k: k as u8,
            dtype: en2.expert_dtype(k as u32),
        })
        .collect();
    let step_q3 = build_moe_step_desc(&en2, hs, hc, inter, 8, &q3_items);
    assert!(dsp_step_desc_ok(&step_q3));
    assert_eq!(step_q3.gate_is_q4k, 4);
    assert_eq!(step_q3.up_is_q4k, 0);
    assert_eq!(step_q3.down_is_q4k, 0);
    assert_eq!(step_q3.gate_bytes, g_q3g32);
    assert_eq!(step_q3.up_bytes, g_q3g32);
    assert_eq!(step_q3.exps_had_log2, 6);

    let pref_q3 = build_prefill_moe_desc(&en2, 8, hs, hc, inter, 8, 6, 1 | 2);
    assert_eq!(pref_q3.flags, 1 | 2 | Q4P_FLAG_IS_Q3G32);
    assert_eq!(
        pref_q3.flags & (Q4P_FLAG_IS_G64 | Q4P_FLAG_IS_Q3G32 | Q4P_FLAG_MIXED_DTYPE),
        Q4P_FLAG_IS_Q3G32
    );
    assert_eq!(pref_q3.gate_bytes, g_q3g32);
    assert_eq!(pref_q3.up_bytes, g_q3g32);
    assert_eq!(encode_group_n_toks(&en2, 0, 5), 5);
    assert_eq!(dsp_aegon_grp_dtype(encode_group_n_toks(&en2, 0, 5)), 0);

    let mixed_items_8: Vec<StepExpertItem> = (0..8)
        .map(|k| StepExpertItem {
            dsp_va: 0x5000_0000 + (k as u32) * slot_stride as u32,
            weight: 0.125,
            slot_k: k as u8,
            dtype: en3.expert_dtype(k as u32),
        })
        .collect();
    let step_mix_m9 = build_moe_step_desc(&en3, hs, hc, inter, 8, &mixed_items_8);
    assert!(dsp_step_desc_ok(&step_mix_m9));
    assert_eq!(step_mix_m9.gate_is_q4k, 5);
    assert_eq!(step_mix_m9.gate_bytes, 0);
    assert_eq!(step_mix_m9.up_bytes, 0);
    assert_eq!(step_mix_m9.down_is_q4k, 0);
    assert_eq!(step_mix_m9.exps_had_log2, 6);
    for k in 0..8u32 {
        assert_eq!(
            dsp_aegon_exp_dtype_at(step_mix_m9.up_is_q4k, k),
            mixed_dtypes[k as usize].fmt_id() as u32
        );
    }

    let m14_items = [
        mixed_items_8[0],
        mixed_items_8[2],
        mixed_items_8[3],
        mixed_items_8[5],
        mixed_items_8[7],
    ];
    let m15_items = [mixed_items_8[1], mixed_items_8[4], mixed_items_8[6]];
    let step_m14 = build_moe_step_desc(&en3, hs, hc, inter, 8, &m14_items);
    let step_m15 = build_moe_step_desc(&en3, hs, hc, inter, 8, &m15_items);
    assert!(dsp_step_desc_ok(&step_m14) && dsp_step_desc_ok(&step_m15));
    assert_eq!(step_m14.gate_is_q4k, 5);
    assert_eq!(step_m15.gate_is_q4k, 5);
    for (i, it) in m14_items.iter().enumerate() {
        assert_eq!(
            dsp_aegon_exp_dtype_at(step_m14.up_is_q4k, i as u32),
            it.dtype.unwrap().fmt_id() as u32
        );
        assert_eq!(step_m14.exp_slot[i], it.slot_k);
    }
    for (i, it) in m15_items.iter().enumerate() {
        assert_eq!(
            dsp_aegon_exp_dtype_at(step_m15.up_is_q4k, i as u32),
            it.dtype.unwrap().fmt_id() as u32
        );
        assert_eq!(step_m15.exp_slot[i], it.slot_k);
    }

    let items_16: Vec<StepExpertItem> = (0..16)
        .map(|i| StepExpertItem {
            dsp_va: 0x6000_0000 + (i as u32) * 4096,
            weight: 0.0625,
            slot_k: i as u8,
            dtype: Some(mixed_dtypes[i % mixed_dtypes.len()]),
        })
        .collect();
    let step_mix_16 = build_moe_step_desc(&en3, hs, hc, inter, 16, &items_16);
    assert!(dsp_step_desc_ok(&step_mix_16));
    for i in 0..16u32 {
        assert_eq!(
            dsp_aegon_exp_dtype_at(step_mix_16.up_is_q4k, i),
            items_16[i as usize].dtype.unwrap().fmt_id() as u32
        );
    }

    let pref_mix = build_prefill_moe_desc(&en3, 8, hs, hc, inter, 8, 8, 1 | 2);
    assert_eq!(pref_mix.flags, 1 | 2 | Q4P_FLAG_MIXED_DTYPE);
    assert_eq!(
        pref_mix.flags & (Q4P_FLAG_IS_G64 | Q4P_FLAG_IS_Q3G32 | Q4P_FLAG_MIXED_DTYPE),
        Q4P_FLAG_MIXED_DTYPE
    );
    assert_eq!(pref_mix.gate_bytes, 0);
    assert_eq!(pref_mix.up_bytes, 0);
    for eid in 0..8u32 {
        let n = (eid % 4) + 1;
        let raw = encode_group_n_toks(&en3, eid, n);
        assert_eq!(dsp_aegon_grp_ntoks(raw), n);
        assert_eq!(dsp_aegon_grp_dtype(raw), mixed_dtypes[eid as usize].fmt_id() as u32);
    }

    let _ = std::fs::remove_file(&path);

    let q4_path = std::env::temp_dir().join(format!(
        "aegon_hex_q4_reject_{}.aegon",
        std::process::id()
    ));
    let mut small_cfg = cfg.clone();
    small_cfg.num_hidden_layers = 1;
    small_cfg.hidden_size = 512;
    small_cfg.moe_intermediate_size = 512;
    small_cfg.num_experts = 4;
    write_test_aegon_experts_file(
        &q4_path,
        &small_cfg,
        &[(
            0,
            0,
            vec![
                ExpertDType::Q2G64,
                ExpertDType::Q3G32,
                ExpertDType::Q4G32,
                ExpertDType::Q2G32,
            ],
        )],
    );
    let q4_weights = WeightSource::open(&q4_path).unwrap();
    let err = inspect_layer_experts(&q4_weights, &small_cfg, 0)
        .err()
        .expect("Q4_G32 routed expert must be rejected on Hexagon");
    assert!(err.contains("Q4_G32"), "unexpected error: {err}");
    let _ = std::fs::remove_file(&q4_path);
}

#[test]
fn mixed_layer_cache_reads_prefetch_and_step_link_sync_bytes() {
    let mut cfg = sample_qwen4_35b_cfg();
    cfg.num_hidden_layers = 2;
    cfg.hidden_size = 512;
    cfg.moe_intermediate_size = 512;
    cfg.num_experts = 8;
    cfg.num_experts_per_tok = 4;
    let hs = cfg.hidden_size;
    let hc = cfg.hc_count;
    let inter = cfg.moe_intermediate_size;

    let len_q2g64 = ExpertDType::Q2G64.record_bytes(hs, inter);
    let len_q2g32 = ExpertDType::Q2G32.record_bytes(hs, inter);
    let len_q3g32 = ExpertDType::Q3G32.record_bytes(hs, inter);
    assert!(len_q2g64 < len_q2g32 && len_q2g32 < len_q3g32);

    let dtypes = vec![
        ExpertDType::Q2G64,
        ExpertDType::Q2G64,
        ExpertDType::Q2G32,
        ExpertDType::Q2G32,
        ExpertDType::Q3G32,
        ExpertDType::Q3G32,
        ExpertDType::Q3G32,
        ExpertDType::Q3G32,
    ];
    let path = std::env::temp_dir().join(format!(
        "aegon_hex_mixed_cache_link_{}.aegon",
        std::process::id()
    ));
    write_test_aegon_experts_file(
        &path,
        &cfg,
        &[(0, 6, dtypes.clone()), (1, 6, dtypes.clone())],
    );
    let weights = WeightSource::open(&path).unwrap();
    let en0 = inspect_layer_experts(&weights, &cfg, 0).unwrap();
    let en1 = inspect_layer_experts(&weights, &cfg, 1).unwrap();
    assert_eq!(weights.max_expert_bytes(), len_q3g32);

    let slot_stride = align_up((weights.max_expert_bytes() + 128) as u64, 4096) as usize;
    let n_slots = 12usize;
    let mut slab = vec![0xCCu8; n_slots * slot_stride];
    let storage: Vec<ExpertSlotStorage> = (0..n_slots)
        .map(|i| ExpertSlotStorage {
            slab_idx: 0,
            offset: i * slot_stride,
            stride: slot_stride,
            ptr: unsafe { slab.as_mut_ptr().add(i * slot_stride) },
            dsp_va: 0x7000_0000 + (i * slot_stride) as u32,
        })
        .collect();
    let mut engine = HexagonCacheEngine::new(2, 8, 4, n_slots, slot_stride, 2);

    let mut mem: Box<StepLinkMem> = unsafe { Box::new(std::mem::zeroed()) };
    let mem_ptr: *mut StepLinkMem = &mut *mem;
    let recorded = Arc::new(Mutex::new(Vec::new()));
    let mut link = unsafe {
        StepLink::new(
            mem_ptr,
            0x8000_0000,
            crate::step_link::fake_dsp_recorder(mem_ptr as usize, Arc::clone(&recorded)),
        )
    }
    .unwrap();
    let aux = [0.0f32; 128];
    let mut stats = [0u64; 4];
    let mut route_out = Qwen4RouteOut::default();

    let plan1 = engine
        .plan_decode_layer(&storage, &weights, 0, &en0, &[0, 1], &[0.6, 0.4])
        .unwrap();
    assert_eq!(plan1.miss_sync_lens, vec![len_q2g64 + 128, len_q2g64 + 128]);
    run_miss_jobs(&plan1.miss_jobs, &en0, slot_stride);
    for (i, &eid) in [0u32, 1u32].iter().enumerate() {
        let dst = unsafe { std::slice::from_raw_parts(plan1.miss_ptrs[i] as *const u8, slot_stride) };
        let src = weights.expert_bytes(0, eid as usize).unwrap();
        assert_eq!(src.len(), len_q2g64);
        assert_eq!(&dst[..len_q2g64], src);
        assert!(dst[len_q2g64..len_q2g64 + 128].iter().all(|&b| b == 0));
    }
    let miss1 = plan1.miss_items();
    let step1 = build_moe_step_desc(&en0, hs, hc, inter, 2, &miss1);
    link.post_with_sync_lens(
        9,
        step1.as_bytes(),
        &aux,
        &plan1.miss_vas,
        &plan1.miss_sync_lens,
        &plan1.miss_slot_strides,
    )
    .unwrap();
    link.wait(&mut stats, Some(route_out.as_bytes_mut()), &mut []).unwrap();

    let plan2 = engine
        .plan_decode_layer(&storage, &weights, 0, &en0, &[0, 2], &[0.5, 0.5])
        .unwrap();
    assert_eq!(plan2.hits.len(), 1);
    assert_eq!(plan2.miss_sync_lens, vec![len_q2g32 + 128]);
    run_miss_jobs(&plan2.miss_jobs, &en0, slot_stride);
    let all2 = plan2.all_items();
    let step2 = build_moe_step_desc(&en0, hs, hc, inter, 2, &all2);
    link.post_with_sync_lens(
        9,
        step2.as_bytes(),
        &aux,
        &plan2.miss_vas,
        &plan2.miss_sync_lens,
        &plan2.miss_slot_strides,
    )
    .unwrap();
    link.wait(&mut stats, Some(route_out.as_bytes_mut()), &mut []).unwrap();

    let plan3 = engine
        .plan_decode_layer(&storage, &weights, 0, &en0, &[3, 4], &[0.3, 0.7])
        .unwrap();
    assert_eq!(plan3.miss_sync_lens, vec![len_q2g32 + 128, len_q3g32 + 128]);
    run_miss_jobs(&plan3.miss_jobs, &en0, slot_stride);
    let dst_q3 = unsafe { std::slice::from_raw_parts(plan3.miss_ptrs[1] as *const u8, slot_stride) };
    let src_q3 = weights.expert_bytes(0, 4).unwrap();
    assert_eq!(src_q3.len(), len_q3g32);
    assert_eq!(&dst_q3[..len_q3g32], src_q3);
    assert!(dst_q3[len_q3g32..len_q3g32 + 128].iter().all(|&b| b == 0));
    let miss3 = plan3.miss_items();
    let step3 = build_moe_step_desc(&en0, hs, hc, inter, 2, &miss3);
    link.post_with_sync_lens(
        9,
        step3.as_bytes(),
        &aux,
        &plan3.miss_vas,
        &plan3.miss_sync_lens,
        &plan3.miss_slot_strides,
    )
    .unwrap();
    link.wait(&mut stats, Some(route_out.as_bytes_mut()), &mut []).unwrap();

    let plan4 = engine
        .plan_decode_layer(&storage, &weights, 0, &en0, &[0, 4], &[0.4, 0.6])
        .unwrap();
    assert!(plan4.miss_exec.is_empty() && plan4.miss_vas.is_empty());
    let hit4 = plan4.hit_items();
    let step4 = build_moe_step_desc(&en0, hs, hc, inter, 2, &hit4);
    link.post_with_sync_lens(9, step4.as_bytes(), &aux, &[], &[], &[])
        .unwrap();
    link.wait(&mut stats, Some(route_out.as_bytes_mut()), &mut []).unwrap();

    let issued = engine.hint_next_layer_experts(&storage, &weights, 1, &en1, &[0, 5]);
    assert_eq!(issued, 2);
    while engine.prefetch_pool.queued_count() > 0 {
        std::thread::yield_now();
    }
    let plan5 = engine
        .plan_decode_layer(&storage, &weights, 1, &en1, &[0, 5], &[0.2, 0.8])
        .unwrap();
    assert!(plan5.miss_jobs.is_empty(), "both prefetched experts should need zero demand copy");
    assert_eq!(plan5.miss_sync_lens, vec![len_q2g64 + 128, len_q3g32 + 128]);
    let dst_pf_q2 = unsafe { std::slice::from_raw_parts(plan5.miss_ptrs[0] as *const u8, slot_stride) };
    let dst_pf_q3 = unsafe { std::slice::from_raw_parts(plan5.miss_ptrs[1] as *const u8, slot_stride) };
    assert_eq!(&dst_pf_q2[..len_q2g64], weights.expert_bytes(1, 0).unwrap());
    assert!(dst_pf_q2[len_q2g64..len_q2g64 + 128].iter().all(|&b| b == 0));
    assert_eq!(&dst_pf_q3[..len_q3g32], weights.expert_bytes(1, 5).unwrap());
    assert!(dst_pf_q3[len_q3g32..len_q3g32 + 128].iter().all(|&b| b == 0));
    let miss5 = plan5.miss_items();
    let step5 = build_moe_step_desc(&en1, hs, hc, inter, 2, &miss5);
    link.post_with_sync_lens(
        9,
        step5.as_bytes(),
        &aux,
        &plan5.miss_vas,
        &plan5.miss_sync_lens,
        &plan5.miss_slot_strides,
    )
    .unwrap();
    link.wait(&mut stats, Some(route_out.as_bytes_mut()), &mut []).unwrap();

    link.post_with_sync_lens(
        9,
        step1.as_bytes(),
        &aux,
        &[plan5.miss_vas[0]],
        &[len_q2g64 + 128],
        &[align_up((len_q2g64 + 128) as u64, 4096) as usize],
    )
    .unwrap();
    link.wait(&mut stats, Some(route_out.as_bytes_mut()), &mut []).unwrap();

    link.post(9, step1.as_bytes(), &aux, &[plan5.miss_vas[0]], len_q2g64 + 128)
        .unwrap();
    link.wait(&mut stats, Some(route_out.as_bytes_mut()), &mut []).unwrap();

    let overflow_len = (u16::MAX as usize + 1) * 128;
    assert!(
        link.post_with_sync_lens(
            9,
            step1.as_bytes(),
            &aux,
            &[plan5.miss_vas[0]],
            &[overflow_len],
            &[overflow_len + 4096],
        )
        .is_err()
    );

    drop(link);
    let u_q2g64 = (len_q2g64 + 128).div_ceil(128) as u16;
    let u_q2g32 = (len_q2g32 + 128).div_ceil(128) as u16;
    let u_q3g32 = (len_q3g32 + 128).div_ceil(128) as u16;
    let log = recorded.lock().unwrap();
    assert_eq!(log.len(), 7);
    assert_eq!((log[0].method, log[0].n_sync, log[0].sync_bytes), (9, 2, (len_q2g64 + 128) as u32));
    assert_eq!(log[0].sync_va, plan1.miss_vas);
    assert_eq!(log[0].sync_len_128[..2], [u_q2g64, u_q2g64]);
    assert!(log[0].sync_len_128[2..].iter().all(|&v| v == 0));
    assert_eq!(&log[0].step, step1.as_bytes());
    assert_eq!((log[1].method, log[1].n_sync, log[1].sync_bytes), (9, 1, (len_q2g32 + 128) as u32));
    assert_eq!(log[1].sync_va, plan2.miss_vas);
    assert_eq!(log[1].sync_len_128[0], u_q2g32);
    assert!(log[1].sync_len_128[1..].iter().all(|&v| v == 0));
    assert_eq!(&log[1].step, step2.as_bytes());
    assert_eq!((log[2].method, log[2].n_sync, log[2].sync_bytes), (9, 2, (len_q3g32 + 128) as u32));
    assert_eq!(log[2].sync_va, plan3.miss_vas);
    assert_eq!(log[2].sync_len_128[..2], [u_q2g32, u_q3g32]);
    assert!(log[2].sync_len_128[2..].iter().all(|&v| v == 0));
    assert_eq!(&log[2].step, step3.as_bytes());
    assert_eq!((log[3].method, log[3].n_sync, log[3].sync_bytes), (9, 0, 0));
    assert!(log[3].sync_va.is_empty());
    assert!(log[3].sync_len_128.iter().all(|&v| v == 0));
    assert_eq!(&log[3].step, step4.as_bytes());
    assert_eq!((log[4].method, log[4].n_sync, log[4].sync_bytes), (9, 2, (len_q3g32 + 128) as u32));
    assert_eq!(log[4].sync_va, plan5.miss_vas);
    assert_eq!(log[4].sync_len_128[..2], [u_q2g64, u_q3g32]);
    assert!(log[4].sync_len_128[2..].iter().all(|&v| v == 0));
    assert_eq!(&log[4].step, step5.as_bytes());
    assert_eq!((log[5].method, log[5].n_sync, log[5].sync_bytes), (9, 1, (len_q2g64 + 128) as u32));
    assert_eq!(log[5].sync_len_128[0], u_q2g64);
    assert!(log[5].sync_len_128[1..].iter().all(|&v| v == 0));
    assert_eq!((log[6].method, log[6].n_sync, log[6].sync_bytes), (9, 1, (len_q2g64 + 128) as u32));
    assert!(log[6].sync_len_128.iter().all(|&v| v == 0));

    let mut routes = [Qwen4RouteOut::default(); 2];
    routes[0].top_idx[..2].copy_from_slice(&[0, 6]);
    routes[0].top_w[..2].copy_from_slice(&[0.6, 0.4]);
    routes[1].top_idx[..2].copy_from_slice(&[4, 6]);
    routes[1].top_w[..2].copy_from_slice(&[0.5, 0.5]);
    let gplan = engine
        .plan_grouped_batch(&storage, &weights, 0, &en0, &routes, 2)
        .unwrap();
    assert_eq!(gplan.hit_groups.len(), 2);
    assert_eq!(gplan.miss_groups.len(), 1);
    assert_eq!(gplan.miss_sync_lens, vec![len_q3g32 + 128]);
    assert_eq!(dsp_aegon_grp_ntoks(gplan.miss_groups[0].n_toks), 2);
    assert_eq!(
        dsp_aegon_grp_dtype(gplan.miss_groups[0].n_toks),
        ExpertDType::Q3G32.fmt_id() as u32
    );
    let hit_dts: Vec<(u32, u32)> = gplan
        .hit_groups
        .iter()
        .map(|g| (dsp_aegon_grp_ntoks(g.n_toks), dsp_aegon_grp_dtype(g.n_toks)))
        .collect();
    assert!(hit_dts.contains(&(1, ExpertDType::Q2G64.fmt_id() as u32)));
    assert!(hit_dts.contains(&(1, ExpertDType::Q3G32.fmt_id() as u32)));

    engine.drain_prefetches();
    let _ = std::fs::remove_file(&path);
}

#[test]
fn hexagon_cache_engine_topk16_single_batch_and_mixed_q3_q4_stripe() {
    use aegon_core::quant::{q3_g32_total_bytes, q4_g32_total_bytes};

    let hs = 512usize;
    let inter = 256usize;
    let q4_g = q4_g32_total_bytes(inter, hs);
    let q4_d = q4_g32_total_bytes(hs, inter);
    let q4_tot = q4_g + q4_g + q4_d;
    let q3_g = q3_g32_total_bytes(inter, hs);
    let q3_d = q4_g32_total_bytes(hs, inter);
    let q3_tot = q3_g + q3_g + q3_d;
    let slot_stride = align_up((q4_tot.max(q3_tot) + 128) as u64, 4096) as usize;

    let n_slots = 192usize;
    let mut slab = vec![0u8; n_slots * slot_stride];
    let storage: Vec<ExpertSlotStorage> = (0..n_slots)
        .map(|i| ExpertSlotStorage {
            slab_idx: 0,
            offset: i * slot_stride,
            stride: slot_stride,
            ptr: unsafe { slab.as_mut_ptr().add(i * slot_stride) },
            dsp_va: 0x4000_0000 + (i * slot_stride) as u32,
        })
        .collect();

    let mut engine = HexagonCacheEngine::new(28, 160, 16, n_slots, slot_stride, 2);

    let top16: [u32; 16] = [0, 3, 7, 12, 19, 25, 31, 44, 58, 63, 77, 89, 102, 118, 134, 159];
    let mut dec = [SlotDecision::Hit(0); 16];
    engine.plan_single_with_retry(&storage, 1, &top16, &mut dec).unwrap();
    let mut seen_slots = std::collections::HashSet::new();
    for &d in &dec {
        match d {
            SlotDecision::Miss(slot) => assert!(seen_slots.insert(slot), "distinct miss slots"),
            other => panic!("expected Miss on cold cache, got {other:?}"),
        }
    }
    assert_eq!(seen_slots.len(), 16);

    engine.plan_single_with_retry(&storage, 1, &top16, &mut dec).unwrap();
    for &d in &dec {
        match d {
            SlotDecision::Hit(slot) => assert!(!engine.needs_dsp_sync[slot]),
            other => panic!("expected coherent Hit on warm repeat, got {other:?}"),
        }
    }

    let mut raw_q3_exp = vec![0u8; q3_tot];
    for (i, b) in raw_q3_exp.iter_mut().enumerate() {
        *b = ((i * 73 + 19) & 0xFF) as u8;
    }
    let mut expected_striped = raw_q3_exp.clone();
    let spec_l2 = ExpertStripeSpec {
        exp_fmt: EXP_FMT_Q3_STRIPE,
        down_fmt: EXP_FMT_Q4_STRIPE,
        hs,
        inter,
        gate_bytes: q3_g,
        up_bytes: q3_g,
        down_bytes: q3_d,
    };
    stripe_expert_slot_in_place(&mut expected_striped, spec_l2);
    assert_ne!(expected_striped, raw_q3_exp, "stripe rearrange must transform bytes");

    let pf_eids = [5u32, 17, 29, 41, 53, 65, 77, 89];
    let issued = engine.submit_prefetches_with_stripe(
        &storage,
        2,
        &pf_eids,
        q3_tot,
        spec_l2,
        |_| {
            Some(PrefetchSrc::Mmap {
                ptr: raw_q3_exp.as_ptr() as usize,
                len: raw_q3_exp.len(),
            })
        },
    );
    assert_eq!(issued, 8);
    while engine.prefetch_pool.queued_count() > 0 {
        std::thread::yield_now();
    }

    let l2_req: [u32; 16] = [5, 17, 29, 41, 53, 65, 77, 89, 1, 2, 3, 4, 6, 8, 9, 10];
    engine.plan_single_with_retry(&storage, 2, &l2_req, &mut dec).unwrap();
    for (i, &d) in dec.iter().enumerate() {
        if i < 8 {
            let slot = match d {
                SlotDecision::Hit(s) => s,
                SlotDecision::PrefetchPending(s) => {
                    assert!(engine.await_pending_slot_with_stripe(&storage, s, q3_tot, spec_l2));
                    s
                }
                other => panic!("expected Hit or PrefetchPending for prefetched eid, got {other:?}"),
            };
            assert!(engine.needs_dsp_sync[slot], "first use after prefetch must require DSP sync");
            let dst = unsafe { std::slice::from_raw_parts(storage[slot].ptr, slot_stride) };
            assert_eq!(&dst[..q3_tot], expected_striped.as_slice(), "prefetched expert must be striped");
            assert!(dst[q3_tot..q3_tot + 128].iter().all(|&b| b == 0), "128B tail must be zeroed");
            engine.needs_dsp_sync[slot] = false;
        } else {
            assert!(matches!(d, SlotDecision::Miss(_)));
        }
    }

    engine.assignments_buf.clear();
    for t in 0..4u32 {
        for k in 0..16u32 {
            engine.assignments_buf.push(ExpertAssignment {
                token: t,
                expert: t * 16 + k,
                weight: 3.66 / 16.0,
            });
        }
    }
    engine.plan_grouped_with_retry(&storage, 3).unwrap();
    assert_eq!(engine.grouped_plan.groups.len(), 64);

    engine.assignments_buf.clear();
    for t in 0..32u32 {
        for k in 0..16u32 {
            engine.assignments_buf.push(ExpertAssignment {
                token: t,
                expert: (t * 11 + k * 7) % 160,
                weight: 3.66 / 16.0,
            });
        }
    }
    engine.plan_grouped_with_retry(&storage, 4).unwrap();
    assert!(engine.grouped_plan.groups.len() <= 160);
    assert!(engine.grouped_plan.groups.len() >= 120);
    const { assert!(2 + Q4_PREFILL_MISS_CHUNK + 3 <= 16) };

    engine.drain_prefetches();
}

#[test]
fn hexagon_cache_engine_direct_io_and_bounce_fallback_byte_identical() {
    use aegon_core::moe_prefetch::DirectIoMode;
    use std::alloc::{Layout, alloc, dealloc};
    use std::io::Write;

    let payload_bytes = 6000usize;
    let padded_len = 8192usize;
    let slot_stride = HexagonExpertCache::slot_stride_for(padded_len);
    assert_eq!(slot_stride % 4096, 0);
    assert!(slot_stride >= padded_len);
    assert!(slot_stride >= payload_bytes + 128);

    let n_slots = 4usize;
    let n_experts = 4usize;

    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tmp_dio_tests");
    let _ = std::fs::create_dir_all(&dir);
    let tmp_path = dir.join(format!("hex_dio_{}.bin", std::process::id()));

    let mut file_bytes = vec![0u8; n_experts * padded_len];
    for e in 0..n_experts {
        let base = e * padded_len;
        for i in 0..payload_bytes {
            file_bytes[base + i] =
                (((e + 3).wrapping_mul(97) ^ i.wrapping_mul(19) ^ (i >> 5)) & 0xFF) as u8;
        }
    }
    {
        let mut f = std::fs::File::create(&tmp_path).unwrap();
        f.write_all(&file_bytes).unwrap();
        f.sync_all().unwrap();
    }

    let slab_layout = Layout::from_size_align(n_slots * slot_stride, 4096).unwrap();
    let slab_ptr = unsafe { alloc(slab_layout) };
    assert!(!slab_ptr.is_null());
    unsafe { std::ptr::write_bytes(slab_ptr, 0xAA, n_slots * slot_stride) };

    let storage: Vec<ExpertSlotStorage> = (0..n_slots)
        .map(|i| {
            let off = i * slot_stride;
            ExpertSlotStorage {
                slab_idx: 0,
                offset: off,
                stride: slot_stride,
                ptr: unsafe { slab_ptr.add(off) },
                dsp_va: 0x3000_0000 + off as u32,
            }
        })
        .collect();

    let en = ExpertNames {
        is_aegon_q2g32: false,
        is_aegon_q2g64: true,
        is_aegon_3d: false,
        is_fitq: false,
        fitq_shared_gu_in: false,
        fitq_payload_bytes: None,
        aegon_homo_dtype: Some(ExpertDType::Q2G64),
        aegon_mixed_dtypes: None,
        exp_fmt: 3,
        down_fmt: 3,
        hs: 0,
        inter: 0,
        exps_had_log2: 0,
        gate: String::new(),
        up: String::new(),
        down: String::new(),
        gate_bytes: 2000,
        up_bytes: 2000,
        down_bytes: 2000,
        gate_is_q4k: false,
        up_is_q4k: false,
        down_is_q4k: false,
    };

    let df_direct = DirectExpertFile::open(&tmp_path, DirectIoMode::Force).unwrap();
    let mut eng_direct = HexagonCacheEngine::new_with_direct(
        2,
        n_experts,
        2,
        n_slots,
        slot_stride,
        2,
        Some(df_direct.clone()),
    );
    assert!(eng_direct.direct_pool().unwrap().is_direct());
    assert_eq!(eng_direct.direct_pool().unwrap().num_workers(), 1);

    let issued = eng_direct.submit_prefetches(&storage, 0, &[1], payload_bytes, |eid| {
        Some(PrefetchSrc::DirectRead {
            file: df_direct.clone(),
            offset: (eid as usize * padded_len) as u64,
            payload_len: payload_bytes,
            padded_len,
        })
    });
    assert_eq!(issued, 1);
    while eng_direct.prefetch_pool.queued_count() > 0 {
        std::thread::yield_now();
    }

    let mut decisions = [SlotDecision::Hit(0); 2];
    eng_direct
        .plan_single_with_retry(&storage, 0, &[1, 2], &mut decisions)
        .unwrap();
    let slot1 = match decisions[0] {
        SlotDecision::Hit(s) => s,
        SlotDecision::PrefetchPending(s) => {
            assert!(eng_direct.await_pending_slot(&storage, s, payload_bytes));
            s
        }
        other => panic!("expected Hit/PrefetchPending for expert 1, got {other:?}"),
    };
    let slot2 = match decisions[1] {
        SlotDecision::Miss(s) => s,
        other => panic!("expected Miss for expert 2, got {other:?}"),
    };

    let miss_jobs = [MissJob {
        dst_addr: storage[slot2].ptr as usize,
        slot_stride,
        src: MissSrc::AegonDirect {
            file: df_direct.clone(),
            offset: (2 * padded_len) as u64,
            payload_len: payload_bytes,
            padded_len,
        },
    }];
    run_miss_jobs_dio(&miss_jobs, &en, slot_stride, eng_direct.direct_pool()).unwrap();

    let got1 = unsafe { std::slice::from_raw_parts(storage[slot1].ptr, slot_stride) };
    let got2 = unsafe { std::slice::from_raw_parts(storage[slot2].ptr, slot_stride) };
    assert_eq!(&got1[..payload_bytes], &file_bytes[padded_len..padded_len + payload_bytes]);
    assert!(got1[payload_bytes..payload_bytes + 128].iter().all(|&b| b == 0));
    assert_eq!(&got2[..payload_bytes], &file_bytes[2 * padded_len..2 * padded_len + payload_bytes]);
    assert!(got2[payload_bytes..payload_bytes + 128].iter().all(|&b| b == 0));
    assert_eq!(df_direct.stats().direct_reads, 2);
    assert_eq!(df_direct.stats().bounce_reads, 0);

    unsafe { std::ptr::write_bytes(slab_ptr, 0xBB, n_slots * slot_stride) };
    let df_bounce = DirectExpertFile::open(&tmp_path, DirectIoMode::Force).unwrap();
    df_bounce.set_simulate_direct_errno(14);
    let mut eng_bounce = HexagonCacheEngine::new_with_direct(
        2,
        n_experts,
        2,
        n_slots,
        slot_stride,
        2,
        Some(df_bounce.clone()),
    );
    let miss_b = [MissJob {
        dst_addr: storage[0].ptr as usize,
        slot_stride,
        src: MissSrc::AegonDirect {
            file: df_bounce.clone(),
            offset: (2 * padded_len) as u64,
            payload_len: payload_bytes,
            padded_len,
        },
    }];
    run_miss_jobs_dio(&miss_b, &en, slot_stride, eng_bounce.direct_pool()).unwrap();
    assert!(df_bounce.is_using_bounce());
    assert_eq!(df_bounce.stats().bounce_reads, 1);
    let got_b = unsafe { std::slice::from_raw_parts(storage[0].ptr, slot_stride) };
    assert_eq!(&got_b[..payload_bytes], &file_bytes[2 * padded_len..2 * padded_len + payload_bytes]);
    assert!(got_b[payload_bytes..payload_bytes + 128].iter().all(|&b| b == 0));

    eng_direct.drain_prefetches();
    eng_bounce.drain_prefetches();
    drop(eng_direct);
    drop(eng_bounce);
    unsafe { dealloc(slab_ptr, slab_layout) };
    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn hexagon_cache_engine_t2_demote_promote_and_trim_byte_identical() {
    use aegon_core::moe_prefetch::DirectIoMode;
    use aegon_core::moe_ram_tier::RamTierConfig;
    use std::alloc::{Layout, alloc, dealloc};
    use std::io::Write;

    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tmp_hvx_dio_tests");
    let _ = std::fs::create_dir_all(&dir);
    let tmp_path = dir.join(format!("hvx_t2_test_{}.bin", std::process::id()));

    let padded_len = 8192usize;
    let payload_bytes = 6000usize;
    let slot_stride = HexagonExpertCache::slot_stride_for(padded_len);
    let n_experts = 6usize;
    let n_slots = 2usize;

    let mut file_bytes = vec![0u8; n_experts * padded_len];
    for e in 0..n_experts {
        for i in 0..payload_bytes {
            file_bytes[e * padded_len + i] =
                (((e + 5).wrapping_mul(89) ^ i.wrapping_mul(17) ^ (i >> 4)) & 0xFF) as u8;
        }
    }
    {
        let mut f = std::fs::File::create(&tmp_path).unwrap();
        f.write_all(&file_bytes).unwrap();
        f.flush().unwrap();
    }

    let slab_layout = Layout::from_size_align(n_slots * slot_stride, 4096).unwrap();
    let slab_ptr = unsafe { alloc(slab_layout) };
    assert!(!slab_ptr.is_null());
    unsafe { std::ptr::write_bytes(slab_ptr, 0xCC, n_slots * slot_stride) };
    let storage: Vec<ExpertSlotStorage> = (0..n_slots)
        .map(|i| {
            let off = i * slot_stride;
            ExpertSlotStorage {
                slab_idx: 0,
                offset: off,
                stride: slot_stride,
                ptr: unsafe { slab_ptr.add(off) },
                dsp_va: 0x3100_0000 + off as u32,
            }
        })
        .collect();

    let en = ExpertNames {
        is_aegon_q2g32: false,
        is_aegon_q2g64: true,
        is_aegon_3d: false,
        is_fitq: false,
        fitq_shared_gu_in: false,
        fitq_payload_bytes: None,
        aegon_homo_dtype: Some(ExpertDType::Q2G64),
        aegon_mixed_dtypes: None,
        exp_fmt: 3,
        down_fmt: 3,
        hs: 0,
        inter: 0,
        exps_had_log2: 0,
        gate: String::new(),
        up: String::new(),
        down: String::new(),
        gate_bytes: 2000,
        up_bytes: 2000,
        down_bytes: 2000,
        gate_is_q4k: false,
        up_is_q4k: false,
        down_is_q4k: false,
    };

    let df = DirectExpertFile::open(&tmp_path, DirectIoMode::Force).unwrap();
    let mut t2_cfg = RamTierConfig::new(2, n_experts, padded_len, (8 * padded_len) as u64);
    t2_cfg.chunk_bytes = 4 * padded_len;
    t2_cfg.reserve_bytes = 0;
    t2_cfg.register_global = false;
    let t2 = MoeRamTier::new(t2_cfg);

    let mut eng = HexagonCacheEngine::new_with_tiers(
        2,
        n_experts,
        2,
        n_slots,
        slot_stride,
        1,
        Some(df.clone()),
        Some(Arc::clone(&t2)),
        vec![payload_bytes; 2],
    );

    let load_pair = |eng: &mut HexagonCacheEngine, pair: [u32; 2]| {
        let mut decs = [SlotDecision::Hit(0); 2];
        eng.plan_single_with_retry(&storage, 0, &pair, &mut decs).unwrap();
        let mut filled = [false; 2];
        let misses: Vec<_> = decs
            .iter()
            .enumerate()
            .filter_map(|(i, d)| match *d {
                SlotDecision::Miss(slot) => Some((i, slot, pair[i])),
                _ => None,
            })
            .collect();
        if !misses.is_empty() {
            let evs = eng.cache.last_evictions();
            eng.resolve_misses_against_t2(&storage, 0, payload_bytes, &misses, evs, &mut filled);
        }
        let mut jobs = Vec::new();
        for (i, d) in decs.iter().enumerate() {
            if let SlotDecision::Miss(slot) = *d
                && !filled[i]
            {
                jobs.push(MissJob {
                    dst_addr: storage[slot].ptr as usize,
                    slot_stride,
                    src: MissSrc::AegonDirect {
                        file: df.clone(),
                        offset: (pair[i] as usize * padded_len) as u64,
                        payload_len: payload_bytes,
                        padded_len,
                    },
                });
            }
        }
        run_miss_jobs_dio(&jobs, &en, slot_stride, eng.direct_pool()).unwrap();
        for (i, d) in decs.iter().enumerate() {
            let slot = d.slot();
            let got = unsafe { std::slice::from_raw_parts(storage[slot].ptr, slot_stride) };
            let eid = pair[i] as usize;
            assert_eq!(&got[..payload_bytes], &file_bytes[eid * padded_len..eid * padded_len + payload_bytes]);
            assert!(got[payload_bytes..payload_bytes + 128].iter().all(|&b| b == 0));
        }
        for s in 0..n_slots {
            if let Some(k) = eng.cache.slot_key(s) {
                assert!(!t2.contains(k), "duplicate key {k:?} in T1 and T2");
            }
        }
    };

    load_pair(&mut eng, [0, 1]);
    assert_eq!(df.stats().direct_reads, 2);
    assert_eq!(t2.stats().demotions, 0);

    load_pair(&mut eng, [2, 3]);
    assert_eq!(df.stats().direct_reads, 4);
    assert!(t2.contains(ExpertKey::new(0, 0)));
    assert!(t2.contains(ExpertKey::new(0, 1)));

    load_pair(&mut eng, [0, 1]);
    assert_eq!(df.stats().direct_reads, 4, "T2 hit must skip flash completely");
    assert_eq!(t2.stats().hits, 2);
    assert!(t2.contains(ExpertKey::new(0, 2)));
    assert!(t2.contains(ExpertKey::new(0, 3)));
    assert!(!t2.contains(ExpertKey::new(0, 0)));
    assert!(!t2.contains(ExpertKey::new(0, 1)));

    assert!(t2.trim_all() > 0);
    assert_eq!(t2.chunks_resident(), 0);

    eng.drain_prefetches();
    drop(eng);
    unsafe { dealloc(slab_ptr, slab_layout) };
    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn hexagon_cache_engine_les_hygiene_protect_gate_and_warmup() {
    use aegon_core::moe_prefetch::{DirectIoMode, PrefetchGate, PrefetchGateConfig};
    use aegon_core::moe_ram_tier::RamTierConfig;
    use std::alloc::{Layout, alloc, dealloc};
    use std::io::Write;

    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tmp_hvx_dio_tests");
    let _ = std::fs::create_dir_all(&dir);
    let tmp_path = dir.join(format!("hvx_les_test_{}.bin", std::process::id()));

    let padded_len = 8192usize;
    let payload_bytes = 6000usize;
    let slot_stride = HexagonExpertCache::slot_stride_for(padded_len);
    let n_layers = 4usize;
    let n_experts = 16usize;
    let n_slots = 12usize;

    let mut file_bytes = vec![0u8; n_layers * n_experts * padded_len];
    for l in 0..n_layers {
        for e in 0..n_experts {
            let base = (l * n_experts + e) * padded_len;
            for i in 0..payload_bytes {
                file_bytes[base + i] =
                    (((l + 1) * 31 + (e + 3) * 71) ^ (i * 13)) as u8;
            }
        }
    }
    {
        let mut f = std::fs::File::create(&tmp_path).unwrap();
        f.write_all(&file_bytes).unwrap();
        f.flush().unwrap();
    }

    let slab_layout = Layout::from_size_align(n_slots * slot_stride, 4096).unwrap();
    let slab_ptr = unsafe { alloc(slab_layout) };
    assert!(!slab_ptr.is_null());
    unsafe { std::ptr::write_bytes(slab_ptr, 0xCC, n_slots * slot_stride) };
    let storage: Vec<ExpertSlotStorage> = (0..n_slots)
        .map(|i| {
            let off = i * slot_stride;
            ExpertSlotStorage {
                slab_idx: 0,
                offset: off,
                stride: slot_stride,
                ptr: unsafe { slab_ptr.add(off) },
                dsp_va: 0x3200_0000 + off as u32,
            }
        })
        .collect();

    let df = DirectExpertFile::open(&tmp_path, DirectIoMode::Force).unwrap();
    let mut t2_cfg = RamTierConfig::new(n_layers, n_experts, padded_len, (16 * padded_len) as u64);
    t2_cfg.chunk_bytes = 8 * padded_len;
    t2_cfg.reserve_bytes = 0;
    t2_cfg.register_global = false;
    let t2 = MoeRamTier::new(t2_cfg);

    let mut eng = HexagonCacheEngine::new_with_tiers(
        n_layers,
        n_experts,
        2,
        n_slots,
        slot_stride,
        1,
        Some(df.clone()),
        Some(Arc::clone(&t2)),
        vec![payload_bytes; n_layers],
    );
    eng.gate = PrefetchGate::new(PrefetchGateConfig {
        enabled: true,
        min_expected_prob: 0.10,
        max_per_layer: 2,
        warmup_max_total: 4,
        warmup_max_per_layer: 2,
    });
    eng.gate.record_window_us(5000.0);

    let base_1_5 = (n_experts + 5) * padded_len;
    assert!(t2.demote(
        ExpertKey::new(1, 5),
        &file_bytes[base_1_5..base_1_5 + payload_bytes],
        4,
    ));

    let issued = eng.submit_prefetches_gated(
        &storage,
        1,
        &[(5, 0.35), (1, 0.30), (2, 0.20), (3, 0.15), (4, 0.02)],
        ExpertStripeSpec::default(),
        true,
        |eid| {
            Some((
                PrefetchSrc::DirectRead {
                    file: df.clone(),
                    offset: ((n_experts + eid as usize) * padded_len) as u64,
                    payload_len: payload_bytes,
                    padded_len,
                },
                payload_bytes,
            ))
        },
    );
    assert_eq!(issued, 2);
    assert_eq!(eng.les_stats.resident_protected, 1);
    assert!(t2.is_pred_protected(ExpertKey::new(1, 5)));
    assert_eq!(eng.les_stats.gated_out, 2);

    let pf_slots: Vec<usize> = eng.inflight_slots.iter().map(|&(s, _, _, _, _)| s).collect();
    for s in pf_slots {
        assert_eq!(eng.prefetch_pool.wait_slot(s), PrefetchOutcome::Ready);
    }
    eng.reap_completed_prefetches(&storage);
    assert!(eng.cache.peek(1, 1).is_some());
    assert!(eng.cache.peek(1, 2).is_some());

    let mut decs = [SlotDecision::Hit(0); 2];
    eng.plan_single_with_retry(&storage, 1, &[1, 7], &mut decs)
        .unwrap();
    assert!(matches!(decs[0], SlotDecision::Hit(_)));
    assert!(!t2.is_pred_protected(ExpertKey::new(1, 5)));
    assert_eq!(eng.cache.pred_protected_count(), 0);

    let warmup_preds = vec![
        vec![(0, 0.40), (1, 0.25), (2, 0.01)],
        vec![(1, 0.50), (3, 0.30), (4, 0.20)],
        vec![(9, 0.45)],
    ];
    let warm_sub = eng.submit_warmup_prefetches(&storage, &warmup_preds, |l, eid| {
        Some((
            PrefetchSrc::DirectRead {
                file: df.clone(),
                offset: ((l * n_experts + eid as usize) * padded_len) as u64,
                payload_len: payload_bytes,
                padded_len,
            },
            payload_bytes,
            ExpertStripeSpec::default(),
        ))
    });
    assert_eq!(warm_sub, 4);
    assert_eq!(eng.les_stats.warmup_submitted, 4);
    assert!(eng.cache.pred_protected_count() > 0);

    eng.drain_prefetches();
    drop(eng);
    unsafe { dealloc(slab_ptr, slab_layout) };
    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn dsp_va_reserve_prevents_smaller_trunk_method10_exhaustion_and_minimizes_nonspec_loss() {
    struct FakeDspVaWindow {
        free: Vec<(u64, u64)>,
        live_regions: usize,
    }

    impl FakeDspVaWindow {
        fn new(total_bytes: u64) -> Self {
            Self {
                free: vec![(0x1000_0000, 0x1000_0000 + total_bytes)],
                live_regions: 0,
            }
        }

        fn alloc_contiguous(&mut self, bytes: u64) -> Result<(u64, u64), String> {
            let len = align_up(bytes, 4096);
            for i in 0..self.free.len() {
                let (s, e) = self.free[i];
                if e - s >= len {
                    let addr = s;
                    if e - s == len {
                        self.free.remove(i);
                    } else {
                        self.free[i].0 = s + len;
                    }
                    self.live_regions += 1;
                    return Ok((addr, len));
                }
            }
            Err(format!(
                "simulated CDSP VA exhausted (want {len} B, max contiguous free {} B)",
                self.max_contiguous_free()
            ))
        }

        fn free_region(&mut self, span: (u64, u64)) {
            let (s, len) = span;
            let e = s + len;
            self.live_regions -= 1;
            self.free.push((s, e));
            self.free.sort_unstable_by_key(|r| r.0);
            let mut merged: Vec<(u64, u64)> = Vec::with_capacity(self.free.len());
            for r in self.free.drain(..) {
                if let Some(last) = merged.last_mut()
                    && last.1 == r.0
                {
                    last.1 = r.1;
                    continue;
                }
                merged.push(r);
            }
            self.free = merged;
        }

        fn max_contiguous_free(&self) -> u64 {
            self.free.iter().map(|&(s, e)| e - s).max().unwrap_or(0)
        }

        fn total_free(&self) -> u64 {
            self.free.iter().map(|&(s, e)| e - s).sum()
        }
    }

    impl DspSlabMapper for FakeDspVaWindow {
        type Handle = (u64, u64);

        fn map_region(
            &mut self,
            bytes: usize,
            _sync_for_cache: bool,
        ) -> Result<Self::Handle, String> {
            self.alloc_contiguous(bytes as u64)
        }

        fn unmap_region(&mut self, handle: Self::Handle) {
            self.free_region(handle);
        }
    }

    const MIB: u64 = 1024 * 1024;
    let cfg = sample_qwen4_35b_cfg();
    let slot_stride = align_up((ExpertDType::Q3G32.record_bytes(cfg.hidden_size, cfg.moe_intermediate_size) + 128) as u64, 4096) as usize;
    assert_eq!(slot_stride, 1_380_352);
    let slots_per_slab = EXPERT_CACHE_SLAB_BYTES / slot_stride;
    let slab_bytes = (slots_per_slab * slot_stride) as u64;
    let target_slots = 11 * slots_per_slab;
    let fallback_slots = 32usize;

    let spec_reserve = compute_dsp_dynamic_va_reserve_with(&cfg, true, None);
    let nonspec_reserve = compute_dsp_dynamic_va_reserve_with(&cfg, false, None);
    assert_eq!(spec_reserve, 64 * MIB as usize);
    assert_eq!(nonspec_reserve, 16 * MIB as usize);
    assert!(nonspec_reserve < spec_reserve);
    assert_eq!(
        compute_dsp_dynamic_va_reserve_with(&cfg, true, Some(96)),
        96 * MIB as usize
    );

    let method10_logits_bytes = (MAX_VERIFY_BATCH * cfg.vocab_size * 4) as u64;
    let method10_mixed_bytes = (MAX_VERIFY_BATCH * cfg.hidden_size * 4) as u64;
    let step_link_bytes = align_up(size_of::<StepLinkMem>() as u64, 4096);
    let state_bytes = 100 * MIB;
    let snap_bytes = 180 * MIB;

    let smaller_trunk_bytes = 1136 * MIB;
    let baseline_trunk_bytes = 1286 * MIB;
    let va_window = smaller_trunk_bytes + state_bytes + snap_bytes + step_link_bytes + 9 * slab_bytes + 2 * MIB;

    {
        let mut va = FakeDspVaWindow::new(va_window);
        let _trunk = va.alloc_contiguous(smaller_trunk_bytes).unwrap();
        let _state = va.alloc_contiguous(state_bytes).unwrap();
        let _snap = va.alloc_contiguous(snap_bytes).unwrap();
        let _link = va.alloc_contiguous(step_link_bytes).unwrap();
        let slabs = allocate_slabs_with_va_reserve(
            &mut va,
            target_slots,
            slots_per_slab,
            slot_stride,
            fallback_slots,
            0,
        )
        .unwrap();
        let slots: usize = slabs.iter().map(|&(_, n)| n).sum();
        assert_eq!(slots, 9 * slots_per_slab, "greedy 0-reserve eats the 9th slab");
        assert!(
            va.max_contiguous_free() < method10_logits_bytes,
            "expected < Method 10 logits free without reserve, got {}",
            va.max_contiguous_free()
        );
        assert!(
            va.alloc_contiguous(method10_logits_bytes).is_err(),
            "Method 10 verify_logits_batch must fail without VA reserve"
        );
    }

    let spec_slots_smaller_trunk = {
        let mut va = FakeDspVaWindow::new(va_window);
        let _trunk = va.alloc_contiguous(smaller_trunk_bytes).unwrap();
        let _state = va.alloc_contiguous(state_bytes).unwrap();
        let _snap = va.alloc_contiguous(snap_bytes).unwrap();
        let _link = va.alloc_contiguous(step_link_bytes).unwrap();
        let slabs = allocate_slabs_with_va_reserve(
            &mut va,
            target_slots,
            slots_per_slab,
            slot_stride,
            fallback_slots,
            spec_reserve,
        )
        .unwrap();
        let slots: usize = slabs.iter().map(|&(_, n)| n).sum();
        assert!(
            va.max_contiguous_free() >= spec_reserve as u64,
            "must leave >= {} B contiguous VA free, got {} B",
            spec_reserve,
            va.max_contiguous_free()
        );
        assert!(
            slots > 8 * slots_per_slab + slots_per_slab / 2,
            "step-down should reclaim > half a slab above reserve; got {slots} vs 8 slabs = {}",
            8 * slots_per_slab
        );
        let m10_logits = va.alloc_contiguous(method10_logits_bytes).unwrap();
        let m10_mixed = va.alloc_contiguous(method10_mixed_bytes).unwrap();
        va.free_region(m10_mixed);
        va.free_region(m10_logits);
        slots
    };

    {
        let mut va = FakeDspVaWindow::new(va_window);
        let _trunk = va.alloc_contiguous(baseline_trunk_bytes).unwrap();
        let _state = va.alloc_contiguous(state_bytes).unwrap();
        let _snap = va.alloc_contiguous(snap_bytes).unwrap();
        let _link = va.alloc_contiguous(step_link_bytes).unwrap();
        let slabs = allocate_slabs_with_va_reserve(
            &mut va,
            target_slots,
            slots_per_slab,
            slot_stride,
            fallback_slots,
            spec_reserve,
        )
        .unwrap();
        assert!(!slabs.is_empty());
        assert!(va.max_contiguous_free() >= spec_reserve as u64);
    }

    {
        let mut va_same = FakeDspVaWindow::new(va_window);
        let _trunk = va_same.alloc_contiguous(smaller_trunk_bytes).unwrap();
        let _state = va_same.alloc_contiguous(state_bytes).unwrap();
        let _snap = va_same.alloc_contiguous(snap_bytes).unwrap();
        let _link = va_same.alloc_contiguous(step_link_bytes).unwrap();
        let slabs_nonspec = allocate_slabs_with_va_reserve(
            &mut va_same,
            target_slots,
            slots_per_slab,
            slot_stride,
            fallback_slots,
            nonspec_reserve,
        )
        .unwrap();
        let nonspec_slots: usize = slabs_nonspec.iter().map(|&(_, n)| n).sum();
        assert!(
            nonspec_slots > spec_slots_smaller_trunk,
            "non-speculative mode ({nonspec_slots} slots) must retain more cache than speculative ({spec_slots_smaller_trunk} slots)"
        );
        assert!(
            va_same.max_contiguous_free() >= nonspec_reserve as u64,
            "non-spec must still keep >= 16 MiB free, got {}",
            va_same.max_contiguous_free()
        );
        let max_allowed_loss_slots = (nonspec_reserve / slot_stride) + 16;
        assert!(
            9 * slots_per_slab - nonspec_slots <= max_allowed_loss_slots,
            "non-spec lost too many slots: {} > {max_allowed_loss_slots}",
            9 * slots_per_slab - nonspec_slots
        );
    }

    {
        let tight_window = (fallback_slots * slot_stride) as u64 + spec_reserve as u64 + 4 * MIB;
        let mut va = FakeDspVaWindow::new(tight_window);
        let slabs = allocate_slabs_with_va_reserve(
            &mut va,
            target_slots,
            slots_per_slab,
            slot_stride,
            fallback_slots,
            spec_reserve,
        )
        .unwrap();
        let slots: usize = slabs.iter().map(|&(_, n)| n).sum();
        assert!(slots >= fallback_slots);
        assert!(va.total_free() >= spec_reserve as u64);
        assert!(va.max_contiguous_free() >= spec_reserve as u64);
    }

    let s_q2 = HexagonExpertCache::slot_stride_for(
        ExpertDType::Q2G64.record_bytes(cfg.hidden_size, cfg.moe_intermediate_size),
    );
    let s_q3 = slot_stride;
    let tp_info = TwoPoolClassInfo {
        slot_strides: [s_q2, s_q3],
        total_experts: [8192, 2048],
        max_layer_experts: [256, 256],
    };
    let tp_budget = (target_slots * s_q3) as usize;
    let tp_plan = plan_two_pool_budget(
        tp_info,
        tp_budget,
        EXPERT_CACHE_SLAB_BYTES,
        cfg.num_experts_per_tok,
        MAX_VERIFY_BATCH,
        None,
    )
    .unwrap();
    let tp_spec_total_slots = {
        let mut va = FakeDspVaWindow::new(va_window);
        let _trunk = va.alloc_contiguous(smaller_trunk_bytes).unwrap();
        let _state = va.alloc_contiguous(state_bytes).unwrap();
        let _snap = va.alloc_contiguous(snap_bytes).unwrap();
        let _link = va.alloc_contiguous(step_link_bytes).unwrap();
        let [s0, s1] = allocate_two_pool_slabs_with_va_reserve(
            &mut va,
            tp_plan,
            [8, 8],
            spec_reserve,
        )
        .unwrap();
        let n0: usize = s0.iter().map(|&(_, n)| n).sum();
        let n1: usize = s1.iter().map(|&(_, n)| n).sum();
        assert!(n0 >= tp_plan.floor_slots[0] && n1 >= tp_plan.floor_slots[1]);
        assert!(
            n0 + n1 > spec_slots_smaller_trunk + 400,
            "two-pool ({n0}+{n1}={}) should fit >> single-pool ({spec_slots_smaller_trunk}) in the same VA window",
            n0 + n1
        );
        assert!(
            va.max_contiguous_free() >= spec_reserve as u64,
            "two-pool must leave >= 64 MiB contiguous VA free, got {}",
            va.max_contiguous_free()
        );
        let m10_logits = va.alloc_contiguous(method10_logits_bytes).unwrap();
        let m10_mixed = va.alloc_contiguous(method10_mixed_bytes).unwrap();
        va.free_region(m10_mixed);
        va.free_region(m10_logits);
        n0 + n1
    };
    {
        let mut va = FakeDspVaWindow::new(va_window);
        let _trunk = va.alloc_contiguous(smaller_trunk_bytes).unwrap();
        let _state = va.alloc_contiguous(state_bytes).unwrap();
        let _snap = va.alloc_contiguous(snap_bytes).unwrap();
        let _link = va.alloc_contiguous(step_link_bytes).unwrap();
        let [s0, s1] = allocate_two_pool_slabs_with_va_reserve(
            &mut va,
            tp_plan,
            [8, 8],
            nonspec_reserve,
        )
        .unwrap();
        let tot: usize = s0.iter().map(|&(_, n)| n).sum::<usize>()
            + s1.iter().map(|&(_, n)| n).sum::<usize>();
        assert!(tot > tp_spec_total_slots);
        assert!(va.max_contiguous_free() >= nonspec_reserve as u64);
    }
    {
        let tight_tp_window =
            (tp_plan.floor_slots[0] * s_q2 + tp_plan.floor_slots[1] * s_q3) as u64
                + spec_reserve as u64
                + 8 * MIB;
        let mut va = FakeDspVaWindow::new(tight_tp_window);
        let [s0, s1] = allocate_two_pool_slabs_with_va_reserve(
            &mut va,
            tp_plan,
            [8, 8],
            spec_reserve,
        )
        .unwrap();
        let n0: usize = s0.iter().map(|&(_, n)| n).sum();
        let n1: usize = s1.iter().map(|&(_, n)| n).sum();
        assert!(n0 >= tp_plan.floor_slots[0]);
        assert!(n1 >= tp_plan.floor_slots[1]);
        assert!(va.max_contiguous_free() >= spec_reserve as u64);
    }
}

#[test]
fn qwen4_moe_config_and_layer_desc_validate_trunk_l2_scratch() {
    let base = sample_qwen4_35b_cfg();
    validate_qwen4_moe_hexagon_config(&base).unwrap();

    let mut bad_q = base.clone();
    bad_q.num_attention_heads = 32;
    assert!(validate_qwen4_moe_hexagon_config(&bad_q).is_err());

    let mut bad_kv = base.clone();
    bad_kv.num_key_value_heads = 16;
    assert!(validate_qwen4_moe_hexagon_config(&bad_kv).is_err());

    let mut bad_sh = base.clone();
    bad_sh.shared_expert_intermediate_size = 4096;
    assert!(validate_qwen4_moe_hexagon_config(&bad_sh).is_err());

    let mut bad_exp = base.clone();
    bad_exp.num_experts = 2048;
    assert!(validate_qwen4_moe_hexagon_config(&bad_exp).is_err());

    let mut bad_vh = base.clone();
    bad_vh.ssm_num_v_heads = 64;
    assert!(validate_qwen4_moe_hexagon_config(&bad_vh).is_err());

    let mut bad_qkv = base.clone();
    bad_qkv.ssm_num_k_heads = 32;
    assert!(validate_qwen4_moe_hexagon_config(&bad_qkv).is_err());

    let mut bad_hs_256 = base.clone();
    bad_hs_256.hidden_size = 768;
    assert!(validate_qwen4_moe_hexagon_config(&bad_hs_256).is_err());

    let dn_desc = Qwen4LayerDesc {
        is_full_attn: 0,
        hidden_size: 2048,
        hc_count: 4,
        hc_lowrank: 256,
        ssm_num_k_heads: 16,
        ssm_num_v_heads: 32,
        ssm_state_size: 128,
        ssm_inner_size: 4096,
        num_experts: 256,
        top_k: 8,
        shexp_inter: 512,
        ..Qwen4LayerDesc::default()
    };
    assert!(dsp_layer_desc_ok(&dn_desc));

    let mut dn_bad_shexp = dn_desc;
    dn_bad_shexp.shexp_inter = 4096;
    assert!(!dsp_layer_desc_ok(&dn_bad_shexp));

    let fa_desc = Qwen4LayerDesc {
        is_full_attn: 1,
        hidden_size: 2048,
        hc_count: 4,
        hc_lowrank: 256,
        num_heads: 16,
        num_kv_heads: 2,
        head_dim: 256,
        rotary_dim: 64,
        num_experts: 256,
        top_k: 8,
        shexp_inter: 512,
        ..Qwen4LayerDesc::default()
    };
    assert!(dsp_layer_desc_ok(&fa_desc));

    let mut fa_bad_q = fa_desc;
    fa_bad_q.num_heads = 32;
    assert!(!dsp_layer_desc_ok(&fa_bad_q));

    let mut fa_bad_kv = fa_desc;
    fa_bad_kv.num_kv_heads = 16;
    assert!(!dsp_layer_desc_ok(&fa_bad_kv));
}

#[test]
fn dsp_step_desc_ok_enforces_exact_per_mode_limits_and_accepts_shipped_packs() {
    let base_step = |mode: u32, hs: u32, inter: u32, down_mode: u32| Qwen4MoeStepDesc {
        top_k: 8,
        hs,
        hc: 4,
        inter,
        gate_is_q4k: mode,
        up_is_q4k: 0,
        down_is_q4k: down_mode,
        total_top_k: 8,
        ..Qwen4MoeStepDesc::default()
    };

    let mut q4_mixed = base_step(5, 2048, 512, 0);
    let mut packed = 0u32;
    for k in 0..8u32 {
        let dt = if k % 2 == 0 { 0u32 } else { 2u32 };
        packed |= dt << (k * 2);
    }
    q4_mixed.up_is_q4k = packed;
    assert!(dsp_step_desc_ok(&q4_mixed));
    for mode in 0..=4u32 {
        assert!(dsp_step_desc_ok(&base_step(mode, 2048, 512, 0)), "mode {mode} failed");
    }
    assert!(dsp_step_desc_ok(&base_step(6, 2048, 512, 6)));
    assert!(dsp_step_desc_ok(&base_step(7, 2048, 512, 7)));
    assert!(dsp_step_desc_ok(&base_step(6, 2048, 1792, 6)));
    assert!(dsp_step_desc_ok(&base_step(7, 2048, 1792, 6)));

    assert!(!dsp_step_desc_ok(&base_step(8, 2048, 512, 0)));
    assert!(!dsp_step_desc_ok(&base_step(99, 2048, 512, 0)));

    assert!(!dsp_step_desc_ok(&base_step(0, 2048, 768, 0)));
    assert!(!dsp_step_desc_ok(&base_step(1, 2048, 1024, 0)));
    assert!(!dsp_step_desc_ok(&base_step(0, 128, 256, 0)));
    assert!(!dsp_step_desc_ok(&base_step(1, 2048, 128, 0)));

    for mode in 2..=5u32 {
        assert!(dsp_step_desc_ok(&base_step(mode, 2048, 1024, 0)));
        assert!(!dsp_step_desc_ok(&base_step(mode, 2048, 1536, 0)));
        assert!(!dsp_step_desc_ok(&base_step(mode, 2048, 768, 0)));
        assert!(!dsp_step_desc_ok(&base_step(mode, 768, 512, 0)));
    }
    let mut bad_mix = q4_mixed;
    bad_mix.up_is_q4k |= 3u32 << (3 * 2);
    assert!(!dsp_step_desc_ok(&bad_mix));

    assert!(!dsp_step_desc_ok(&base_step(6, 128, 512, 6)));
    assert!(!dsp_step_desc_ok(&base_step(6, 2048, 128, 6)));
    assert!(!dsp_step_desc_ok(&base_step(6, 2048, 2304, 6)));
    assert!(!dsp_step_desc_ok(&base_step(6, 2048, 512, 8)));
    assert!(!dsp_step_desc_ok(&base_step(7, 768, 512, 7)));
    assert!(!dsp_step_desc_ok(&base_step(7, 2048, 1792, 7)));
    assert!(!dsp_step_desc_ok(&base_step(7, 2048, 1792, 0)));

    let mut with_bad_next = q4_mixed;
    with_bad_next.has_next_layer = 1;
    with_bad_next.next_layer = Qwen4LayerDesc::default();
    assert!(!dsp_step_desc_ok(&with_bad_next));
}

#[test]
fn mixed_aegon_direct_and_aegon_miss_jobs_load_and_stripe_all_slots_and_warmup_stripes() {
    use aegon_core::moe_prefetch::DirectIoMode;
    use aegon_core::quant::{q3_g32_total_bytes, q4_g32_total_bytes};
    use std::alloc::{Layout, alloc, dealloc};
    use std::io::Write;

    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tmp_hvx_dio_tests");
    let _ = std::fs::create_dir_all(&dir);
    let tmp_path = dir.join(format!("hvx_mixed_dio_stripe_{}.bin", std::process::id()));

    let hs = 512usize;
    let inter = 512usize;
    let gate_bytes = q3_g32_total_bytes(inter, hs);
    let up_bytes = q3_g32_total_bytes(inter, hs);
    let down_bytes = q4_g32_total_bytes(hs, inter);
    let payload_bytes = gate_bytes + up_bytes + down_bytes;
    let padded_len = align_up(payload_bytes as u64, 4096) as usize;
    let slot_stride = HexagonExpertCache::slot_stride_for(padded_len);
    let n_experts = 4usize;

    let mut file_bytes = vec![0u8; n_experts * padded_len];
    for e in 0..n_experts {
        for i in 0..payload_bytes {
            file_bytes[e * padded_len + i] =
                (((e + 3).wrapping_mul(67) ^ i.wrapping_mul(29) ^ (i >> 5)) & 0xFF) as u8;
        }
    }
    {
        let mut f = std::fs::File::create(&tmp_path).unwrap();
        f.write_all(&file_bytes).unwrap();
        f.flush().unwrap();
    }

    let en = ExpertNames {
        is_aegon_q2g32: false,
        is_aegon_q2g64: false,
        is_aegon_3d: false,
        is_fitq: false,
        fitq_shared_gu_in: false,
        fitq_payload_bytes: None,
        aegon_homo_dtype: None,
        aegon_mixed_dtypes: None,
        exp_fmt: EXP_FMT_Q3_STRIPE,
        down_fmt: EXP_FMT_Q4_STRIPE,
        hs,
        inter,
        exps_had_log2: 0,
        gate: String::new(),
        up: String::new(),
        down: String::new(),
        gate_bytes,
        up_bytes,
        down_bytes,
        gate_is_q4k: false,
        up_is_q4k: false,
        down_is_q4k: false,
    };
    let stripe_spec = en.stripe_spec();
    assert_eq!(stripe_spec.exp_fmt, EXP_FMT_Q3_STRIPE);
    assert_eq!(stripe_spec.down_fmt, EXP_FMT_Q4_STRIPE);

    let expected_slot = |eid: usize| -> Vec<u8> {
        let mut buf = vec![0u8; payload_bytes];
        buf.copy_from_slice(&file_bytes[eid * padded_len..eid * padded_len + payload_bytes]);
        stripe_expert_slot_in_place(&mut buf, stripe_spec);
        buf
    };
    let exp0 = expected_slot(0);
    let exp1 = expected_slot(1);
    let exp2 = expected_slot(2);
    assert_ne!(&exp0[..], &file_bytes[..payload_bytes]);

    let slab_layout = Layout::from_size_align(n_experts * slot_stride, 4096).unwrap();
    let slab_ptr = unsafe { alloc(slab_layout) };
    assert!(!slab_ptr.is_null());
    let storage: Vec<ExpertSlotStorage> = (0..n_experts)
        .map(|i| {
            let off = i * slot_stride;
            ExpertSlotStorage {
                slab_idx: 0,
                offset: off,
                stride: slot_stride,
                ptr: unsafe { slab_ptr.add(off) },
                dsp_va: 0x3800_0000 + off as u32,
            }
        })
        .collect();

    let df = DirectExpertFile::open(&tmp_path, DirectIoMode::Force).unwrap();
    let mut eng = HexagonCacheEngine::new_with_direct(
        1,
        n_experts,
        2,
        n_experts,
        slot_stride,
        2,
        Some(df.clone()),
    );
    let blob1 = &file_bytes[padded_len..padded_len + payload_bytes];

    let make_mixed = || {
        vec![
            MissJob {
                dst_addr: storage[0].ptr as usize,
                slot_stride,
                src: MissSrc::AegonDirect {
                    file: df.clone(),
                    offset: 0,
                    payload_len: payload_bytes,
                    padded_len,
                },
            },
            MissJob {
                dst_addr: storage[1].ptr as usize,
                slot_stride,
                src: MissSrc::Aegon(blob1),
            },
            MissJob {
                dst_addr: storage[2].ptr as usize,
                slot_stride,
                src: MissSrc::AegonDirect {
                    file: df.clone(),
                    offset: (2 * padded_len) as u64,
                    payload_len: payload_bytes,
                    padded_len,
                },
            },
        ]
    };

    let verify_slots = |label: &str| {
        for (slot, expected) in [(0usize, &exp0), (1, &exp1), (2, &exp2)] {
            let got = unsafe { std::slice::from_raw_parts(storage[slot].ptr, slot_stride) };
            assert_eq!(&got[..payload_bytes], &expected[..], "{label}: slot {slot} payload mismatch");
            let tail_end = (payload_bytes + 128).min(slot_stride);
            assert!(
                got[payload_bytes..tail_end].iter().all(|&b| b == 0),
                "{label}: slot {slot} tail not zeroed"
            );
        }
    };

    unsafe { std::ptr::write_bytes(slab_ptr, 0xEE, n_experts * slot_stride) };
    let jobs = make_mixed();
    run_miss_jobs_dio(&jobs, &en, slot_stride, eng.direct_pool()).unwrap();
    verify_slots("run_miss_jobs_dio");

    unsafe { std::ptr::write_bytes(slab_ptr, 0xDD, n_experts * slot_stride) };
    let jobs = make_mixed();
    std::thread::scope(|s| {
        run_miss_jobs_in_scope_dio(s, &jobs, &en, slot_stride, eng.direct_pool()).unwrap();
    });
    verify_slots("run_miss_jobs_in_scope_dio");

    unsafe { std::ptr::write_bytes(slab_ptr, 0xCC, n_experts * slot_stride) };
    let mut jobs = make_mixed();
    let opt_jobs = vec![Some(jobs.remove(0)), None, Some(jobs.remove(0)), Some(jobs.remove(0))];
    run_miss_jobs_opt_dio(&opt_jobs, &en, slot_stride, eng.direct_pool()).unwrap();
    verify_slots("run_miss_jobs_opt_dio");

    unsafe { std::ptr::write_bytes(slab_ptr, 0xBB, n_experts * slot_stride) };
    let mut jobs = make_mixed();
    let opt_jobs = vec![Some(jobs.remove(0)), None, Some(jobs.remove(0)), Some(jobs.remove(0))];
    std::thread::scope(|s| {
        run_miss_jobs_opt_in_scope_dio(s, &opt_jobs, &en, slot_stride, eng.direct_pool())
            .unwrap();
    });
    verify_slots("run_miss_jobs_opt_in_scope_dio");

    let jobs = make_mixed();
    assert!(run_miss_jobs_dio(&jobs, &en, slot_stride, None).is_err());

    unsafe { std::ptr::write_bytes(slab_ptr, 0xAA, n_experts * slot_stride) };
    let warmup_preds = vec![vec![(0u32, 0.90f32)]];
    let warm_sub = eng.submit_warmup_prefetches(&storage, &warmup_preds, |_l, eid| {
        Some((
            PrefetchSrc::DirectRead {
                file: df.clone(),
                offset: (eid as usize * padded_len) as u64,
                payload_len: payload_bytes,
                padded_len,
            },
            payload_bytes,
            en.stripe_spec(),
        ))
    });
    assert_eq!(warm_sub, 1);
    let warm_slot = eng.inflight_slots[0].0;
    assert_eq!(eng.prefetch_pool.wait_slot(warm_slot), PrefetchOutcome::Ready);
    eng.reap_completed_prefetches(&storage);
    let got_warm = unsafe { std::slice::from_raw_parts(storage[warm_slot].ptr, slot_stride) };
    assert_eq!(&got_warm[..payload_bytes], &exp0[..], "warmup slot must be striped");

    eng.drain_prefetches();
    drop(eng);
    unsafe { dealloc(slab_ptr, slab_layout) };
    let _ = std::fs::remove_file(&tmp_path);
}

struct TrackingStepLinkCounters {
    serve_calls: Arc<std::sync::atomic::AtomicUsize>,
    stop_count: Arc<std::sync::atomic::AtomicUsize>,
    in_flight: Arc<std::sync::atomic::AtomicBool>,
}

fn make_tracking_step_link_session(
    tag: &str,
) -> (
    crate::fastrpc::test_va_rpc::TestVaGuard,
    Qwen4MoeHexagonSession,
    TrackingStepLinkCounters,
    std::path::PathBuf,
) {
    use crate::fastrpc::test_va_rpc::TestVaGuard;
    use aegon_core::format::{AegonWriter, ArchId, DType};
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

    let va = TestVaGuard::new(64 * 1024 * 1024);
    let mut cfg = sample_qwen4_35b_cfg();
    cfg.num_hidden_layers = 4;
    cfg.recurrent_layers = vec![true, true, true, false];
    cfg.vocab_size = 64;
    cfg.hidden_size = 512;
    cfg.hc_count = 4;
    cfg.hc_lowrank = 64;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 64;
    cfg.rotary_dim = 64;
    cfg.ssm_num_k_heads = 2;
    cfg.ssm_num_v_heads = 4;
    cfg.ssm_state_size = 32;
    cfg.ssm_inner_size = 128;
    cfg.num_experts = 8;
    cfg.num_experts_per_tok = 4;
    cfg.moe_intermediate_size = 256;
    cfg.shared_expert_intermediate_size = 256;
    cfg.ple_layers = vec![1];
    cfg.ple_head_dim = 32;
    cfg.ple_head_offsets = vec![0; 16];
    cfg.ple_head_vocab_sizes = vec![64; 16];

    let hs = cfg.hidden_size;
    let hc_hs = cfg.hc_hidden_size();
    let lr = cfg.hc_lowrank;

    let tmp_path = std::env::temp_dir().join(format!(
        "aegon_q4_steplink_{tag}_{}.aegon",
        std::process::id()
    ));
    {
        let cfg_json = cfg.to_json_bytes();
        let mut wr = AegonWriter::create(&tmp_path, ArchId::QwenMoE, &cfg_json, b"").unwrap();
        let down_bytes = vec![0u8; lr * hc_hs * 4];
        let up_bytes = vec![0u8; hc_hs * lr * 4];
        wr.add_tensor(
            "output_hc_down.weight",
            DType::F32,
            &[lr as u64, hc_hs as u64],
            &down_bytes,
        )
        .unwrap();
        wr.add_tensor(
            "output_hc_up.weight",
            DType::F32,
            &[hc_hs as u64, lr as u64],
            &up_bytes,
        )
        .unwrap();
        wr.finish().unwrap();
    }
    let weights = WeightSource::open(&tmp_path).unwrap();
    let tok_json = r#"{"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":true},"model":{"type":"BPE","vocab":{"a":0},"merges":[]}}"#;
    let tok_bin = AegonTokenizer::compile_hf_json(tok_json.as_bytes()).unwrap();
    let tokenizer = AegonTokenizer::from_bytes(&tok_bin).unwrap();

    let kv_cap = 32usize;
    let state_layout = Qwen4MoeHexStateLayout::from_config(&cfg, kv_cap);
    let state_total_bytes = state_layout.total_bytes;

    let model = Arc::new(Qwen4MoeHexagonModel {
        weights,
        cfg: cfg.clone(),
        tokenizer,
        rpc: Arc::clone(&va.rpc),
        dsp_handle: 1,
        vtcm_bytes: 0,
        va_window_bytes: HEXAGON_MAX_MAPPED_RPCMEM_BYTES,
        dsp_lease: DspResourceLease::new(4, 8 * 1024 * 1024, false, false, true),
        slabs: Vec::new(),
        layer_descs: vec![Qwen4LayerDesc::default(); cfg.num_hidden_layers],
        expert_names: Vec::new(),
        max_expert_bytes: 0,
        ple_weights: (0..cfg.num_hidden_layers).map(|_| None).collect(),
        output_hc_norm: vec![1.0f32; hc_hs],
        output_hc_down: "output_hc_down.weight".to_string(),
        output_hc_up: "output_hc_up.weight".to_string(),
        output_hc_ptr: std::ptr::null_mut(),
        output_hc_size: 0,
        output_hc_dsp_va: 0,
        output_hc_norm_off: 0,
        output_hc_down_qs_off: 0,
        output_hc_down_sc_off: 0,
        output_hc_up_qs_off: 0,
        output_hc_up_sc_off: 0,
        ple_dsp_ptr: std::ptr::null_mut(),
        ple_dsp_size: 0,
        ple_dsp_va: 0,
        ple_norm_key_off: 0,
        ple_key_qs_off: 0,
        ple_key_sc_off: 0,
        ple_val_qs_off: 0,
        ple_val_sc_off: 0,
        ple_val_out_off: 0,
        lm_head_name: "output.weight".to_string(),
        lm_head_ptr: std::ptr::null_mut(),
        lm_head_size: 0,
        lm_head_dsp_va: 0x2000_0000,
        lm_head_sc_off: 0,
        kv_format: KvFormat::F16,
        state_layout,
        state_total_bytes,
        layer_snap_offs: Vec::new(),
        layer_dn_idx: vec![None; cfg.num_hidden_layers],
        snap_step_stride: 0,
        n_recurrent: 0,
        snap_input_row_bytes: 0,
        restore_entries: Vec::new(),
        can_batch_method16: false,
        inv_freq: vec![1.0f32; cfg.rotary_dim / 2],
        mem_at_load: None,
        aux_tap_tracker: AuxTapOwnerTracker::new(),
    });

    let state_ptr = va.rpc.alloc_rpcmem(state_total_bytes).unwrap();
    unsafe { std::ptr::write_bytes(state_ptr, 0, state_total_bytes) };
    let state_fd = va.rpc.to_fd(state_ptr).unwrap();
    let state_dsp_va = va
        .rpc
        .map_static(state_fd, state_ptr as u64, state_total_bytes)
        .unwrap();

    let mem_size = size_of::<StepLinkMem>();
    let mem_ptr = va.rpc.alloc_rpcmem(mem_size).unwrap();
    unsafe { std::ptr::write_bytes(mem_ptr, 0, mem_size) };
    let mem_fd = va.rpc.to_fd(mem_ptr).unwrap();
    let mem_dsp_va = va.rpc.map_static(mem_fd, mem_ptr as u64, mem_size).unwrap();

    let serve_calls = Arc::new(AtomicUsize::new(0));
    let stop_count = Arc::new(AtomicUsize::new(0));
    let in_flight = Arc::new(AtomicBool::new(false));
    let sc_c = Arc::clone(&serve_calls);
    let st_c = Arc::clone(&stop_count);
    let if_c = Arc::clone(&in_flight);
    let mem_addr = mem_ptr as usize;
    let serve: crate::step_link::ServeFn = Box::new(move |[_va, mut last, _idle]| {
        sc_c.fetch_add(1, Ordering::SeqCst);
        if_c.store(true, Ordering::SeqCst);
        let m = mem_addr as *mut u8;
        loop {
            // SAFETY: mailbox is mapped for the lifetime of `StepLink`, which drops before
            // `step_link_mem` is freed in `Qwen4MoeHexagonSession::drop`.
            unsafe {
                let cmd_seq = &*(m as *const AtomicU32);
                let seq = cmd_seq.load(Ordering::Acquire);
                if seq == last {
                    std::thread::yield_now();
                    continue;
                }
                let method = *(m as *const u32).add(1);
                let done_seq = &*(m.add(1152) as *const AtomicU32);
                let rc_ptr = m.add(1156) as *mut i32;
                let stop = method == u32::MAX;
                if stop {
                    *rc_ptr = 0;
                    st_c.fetch_add(1, Ordering::SeqCst);
                } else {
                    *rc_ptr = if method == 8 || method == 9 || method == 14 || method == 15 {
                        0
                    } else {
                        -99
                    };
                }
                last = seq;
                done_seq.store(seq, Ordering::Release);
                if stop {
                    break;
                }
            }
        }
        if_c.store(false, Ordering::SeqCst);
        Ok(())
    });

    let mut link = unsafe { StepLink::new(mem_ptr.cast(), mem_dsp_va as u32, serve) }.unwrap();
    link.pause().unwrap();

    let expert_cache = HexagonExpertCache {
        rpc: Arc::clone(&va.rpc),
        slabs: Vec::new(),
        storage: Vec::new(),
        two_pool: None,
        multi_pool: None,
        engine: HexagonCacheEngine::new(cfg.num_hidden_layers, cfg.num_experts, cfg.num_experts_per_tok, 0, 4096, 1),
        prewarmer: RamTierPrewarmer::disabled(),
        prewarm_t1_bridge: None,
        total_bytes: 0,
    };
    let dilation = cfg.ple_ngram_size;
    let state_len = (cfg.ple_conv_kernel - 1) * dilation;
    let ple_state = Some(PleState::new(cfg.ple_eos_token_id, state_len, dilation, hc_hs));

    let session = Qwen4MoeHexagonSession {
        max_ctx: kv_cap,
        pos: 0,
        pool: Arc::new(CpuPool::new(1)),
        state_ptr,
        state_size: state_total_bytes,
        state_dsp_va,
        snap_ptr: std::ptr::null_mut(),
        snap_size: 0,
        snap_dsp_va: 0,
        snap_max_batch: 0,
        speculative_wanted: false,
        verify_buf_cap: 0,
        drafter_reserved_va: 0,
        expert_cache,
        prewarm_wait_pending: false,
        step_link: Some(link),
        step_link_mem: Some((mem_ptr, mem_dsp_va)),
        lookahead_enabled: false,
        lookahead_routers: Vec::new(),
        prefetch_top: usize::MAX,
        profile: false,
        prof_tokens: 0,
        verify_passes: 0,
        verify_tokens_total: 0,
        verify_unique_experts_total: 0,
        verify_routed_assignments_total: 0,
        verify_demand_misses_total: 0,
        verify_demand_miss_bytes_total: 0,
        verify_dio_bytes_total: 0,
        last_verify_stats: Qwen4VerifyStats::default(),
        last_replay_us: 0,
        logits_hash_enabled: false,
        logits_hash: LOGITS_HASH_INIT,
        logits_hash_steps: 0,
        verify_hashes_after: [0u64; MAX_VERIFY_BATCH],
        verify_hashes_len: 0,
        lookahead_hidden: vec![0.0f32; hs],
        lookahead_mixed_b: Vec::new(),
        lookahead_eids: Vec::new(),
        lookahead_scratch: Vec::new(),
        prefill_last_preds: vec![Vec::new(); cfg.num_hidden_layers],
        recording_prefill_preds: false,
        ple_state,
        ngram_worker: None,
        ple_dsp_on: false,
        verify_ple_snaps: PleVerifySnapshots::new(),
        verify_h_streams_b: Vec::new(),
        verify_aux_b: Vec::new(),
        verify_mixed_b: Vec::new(),
        verify_logits_batch: Vec::new(),
        verify_top2: [DspTop2::default(); MAX_VERIFY_BATCH],
        verify_logits_valid: false,
        hex_argmax: true,
        last_top2: DspTop2::default(),
        last_verify_batch: 0,
        h_streams: vec![0.0f32; hc_hs],
        hc_norm_buf: vec![0.0f32; hc_hs],
        hc_down_act: vec![0.0f32; lr],
        hc_up_buf: vec![0.0f32; hc_hs],
        mixed_in: vec![0.0f32; hs],
        ple_query_n: vec![0.0f32; hc_hs],
        ple_gv: vec![0.0f32; hc_hs],
        ple_gv_n: vec![0.0f32; hc_hs],
        act_q: vec![0i8; hc_hs],
        act_sc: vec![0.0f32; hc_hs / 32],
        act_sum: vec![0i32; hc_hs / 32],
        aux_buf: [0.0f32; 128],
        session_id: model.aux_tap_tracker.alloc_session_id(),
        aux_hidden_layers: Vec::new(),
        aux_final_slot: None,
        aux_tap_cfg: AegonAuxTapCfg::default(),
        aux_tap_ptr: std::ptr::null_mut(),
        aux_tap_size: 0,
        aux_tap_dsp_va: 0,
        aux_tap_rows: 0,
        aux_tap_host_synced: Cell::new(false),
        logits: vec![0.0f32; cfg.vocab_size],
        logits_valid: false,
        model,
    };

    (
        va,
        session,
        TrackingStepLinkCounters {
            serve_calls,
            stop_count,
            in_flight,
        },
        tmp_path,
    )
}

fn arm_session_step_link(sess: &mut Qwen4MoeHexagonSession) {
    let link = sess.step_link.as_mut().expect("step_link must be present");
    link.post(9, &[0u8; STEP_BYTES], &[0.0f32; 128], &[], 0)
        .unwrap();
    let mut stats = [0u64; 4];
    link.wait(&mut stats, None, &mut []).unwrap();
    assert!(link.is_serving());
}

#[test]
fn step_link_paused_before_method6_on_reset_export_and_import() {
    use std::sync::atomic::Ordering;

    let (_va, mut sess, ctr, tmp_path) = make_tracking_step_link_session("m6");
    assert_eq!(ctr.serve_calls.load(Ordering::SeqCst), 1);
    assert_eq!(ctr.stop_count.load(Ordering::SeqCst), 1);
    assert!(!ctr.in_flight.load(Ordering::SeqCst));

    arm_session_step_link(&mut sess);
    assert_eq!(ctr.serve_calls.load(Ordering::SeqCst), 2);
    assert!(ctr.in_flight.load(Ordering::SeqCst));
    sess.pos = 5;
    unsafe { *sess.state_ptr = 0x7F };
    sess.reset();
    assert!(!ctr.in_flight.load(Ordering::SeqCst));
    assert!(!sess.step_link.as_ref().unwrap().is_serving());
    assert_eq!(ctr.stop_count.load(Ordering::SeqCst), 2);
    assert_eq!(sess.pos, 0);
    assert_eq!(unsafe { *sess.state_ptr }, 0);

    sess.pos = 6;
    let state_slice = unsafe { std::slice::from_raw_parts_mut(sess.state_ptr, sess.state_size) };
    for (i, chunk) in state_slice.chunks_exact_mut(4).enumerate() {
        let v = ((i % 97) as f32 - 48.0) * 0.125;
        chunk.copy_from_slice(&v.to_le_bytes());
    }
    if let Some(ple) = sess.ple_state.as_mut() {
        ple.prev_tokens = [42, 99];
        for (i, v) in ple.conv_hist.iter_mut().enumerate() {
            *v = ((i % 31) as f32) * 0.25;
        }
        ple.ring_pos = 2;
    }
    for (i, l) in sess.logits.iter_mut().enumerate() {
        *l = (i as f32) * 0.5 - 8.0;
    }
    sess.logits_valid = true;

    arm_session_step_link(&mut sess);
    assert_eq!(ctr.serve_calls.load(Ordering::SeqCst), 3);
    assert!(ctr.in_flight.load(Ordering::SeqCst));
    let mut exported = HandoffState::default();
    sess.export_state(&mut exported).unwrap();
    assert!(!ctr.in_flight.load(Ordering::SeqCst));
    assert!(!sess.step_link.as_ref().unwrap().is_serving());
    assert_eq!(ctr.stop_count.load(Ordering::SeqCst), 3);

    let mut exported_again = HandoffState::default();
    sess.export_state(&mut exported_again).unwrap();
    assert_eq!(ctr.stop_count.load(Ordering::SeqCst), 3);
    assert_eq!(exported.pos, exported_again.pos);

    sess.reset();
    assert_eq!(ctr.stop_count.load(Ordering::SeqCst), 3);
    arm_session_step_link(&mut sess);
    assert_eq!(ctr.serve_calls.load(Ordering::SeqCst), 4);
    assert!(ctr.in_flight.load(Ordering::SeqCst));
    sess.import_state(&exported).unwrap();
    assert!(!ctr.in_flight.load(Ordering::SeqCst));
    assert!(!sess.step_link.as_ref().unwrap().is_serving());
    assert_eq!(ctr.stop_count.load(Ordering::SeqCst), 4);
    assert_eq!(sess.pos, exported.pos);

    arm_session_step_link(&mut sess);
    assert_eq!(ctr.serve_calls.load(Ordering::SeqCst), 5);
    assert!(ctr.in_flight.load(Ordering::SeqCst));
    sess.import_state(&exported).unwrap();
    assert!(!ctr.in_flight.load(Ordering::SeqCst));
    assert!(!sess.step_link.as_ref().unwrap().is_serving());
    assert_eq!(ctr.stop_count.load(Ordering::SeqCst), 5);

    let mut reexported = HandoffState::default();
    sess.export_state(&mut reexported).unwrap();
    assert_eq!(reexported.pos, exported.pos);
    assert_eq!(reexported.layers.len(), exported.layers.len());
    assert_eq!(reexported.logits.len(), exported.logits.len());
    for (a, b) in exported.logits.iter().zip(reexported.logits.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    for (l, (a, b)) in exported.layers.iter().zip(reexported.layers.iter()).enumerate() {
        match (a, b) {
            (aegon_core::handoff::LayerState::Kv(akv), aegon_core::handoff::LayerState::Kv(bkv)) => {
                assert_eq!(akv.k, bkv.k, "KV K mismatch at layer {l}");
                assert_eq!(akv.v, bkv.v, "KV V mismatch at layer {l}");
            }
            (
                aegon_core::handoff::LayerState::Recurrent(ar),
                aegon_core::handoff::LayerState::Recurrent(br),
            ) => {
                assert_eq!(ar.conv.len(), br.conv.len());
                assert_eq!(ar.s.len(), br.s.len());
                for (x, y) in ar.conv.iter().zip(br.conv.iter()) {
                    assert_eq!(x.to_bits(), y.to_bits(), "conv mismatch at slot {l}");
                }
                for (x, y) in ar.s.iter().zip(br.s.iter()) {
                    assert_eq!(x.to_bits(), y.to_bits(), "s mismatch at slot {l}");
                }
            }
            _ => panic!("layer variant mismatch at slot {l}"),
        }
    }

    arm_session_step_link(&mut sess);
    assert_eq!(ctr.serve_calls.load(Ordering::SeqCst), 6);
    assert!(ctr.in_flight.load(Ordering::SeqCst));

    drop(sess);
    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn step_link_paused_before_method3_and_method8() {
    use std::sync::atomic::Ordering;

    {
        let (_va, mut sess, ctr, tmp_path) =
            make_tracking_step_link_session("pause");
        let model = Arc::clone(&sess.model);
        let mut route = Qwen4RouteOut::default();

        arm_session_step_link(&mut sess);
        let calls_after_l0 = ctr.serve_calls.load(Ordering::SeqCst);
        let stops_before = ctr.stop_count.load(Ordering::SeqCst);
        assert!(ctr.in_flight.load(Ordering::SeqCst));

        sess.invoke_layer_start(&model, 1, 0, false, &mut route)
            .unwrap();
        assert!(ctr.in_flight.load(Ordering::SeqCst));
        assert!(sess.step_link.as_ref().unwrap().is_serving());
        assert_eq!(ctr.stop_count.load(Ordering::SeqCst), stops_before);
        assert_eq!(ctr.serve_calls.load(Ordering::SeqCst), calls_after_l0);

        sess.invoke_layer_start(&model, 0, 1, false, &mut route)
            .unwrap();
        assert!(ctr.in_flight.load(Ordering::SeqCst));
        assert_eq!(ctr.stop_count.load(Ordering::SeqCst), stops_before);
        assert_eq!(ctr.serve_calls.load(Ordering::SeqCst), calls_after_l0);

        sess.compute_final_logits(&model).unwrap();
        assert!(!ctr.in_flight.load(Ordering::SeqCst));
        assert!(!sess.step_link.as_ref().unwrap().is_serving());
        assert_eq!(ctr.stop_count.load(Ordering::SeqCst), stops_before + 1);

        sess.invoke_layer_start(&model, 0, 2, false, &mut route)
            .unwrap();
        assert!(ctr.in_flight.load(Ordering::SeqCst));
        assert_eq!(ctr.stop_count.load(Ordering::SeqCst), stops_before + 1);
        assert_eq!(ctr.serve_calls.load(Ordering::SeqCst), calls_after_l0 + 1);

        drop(sess);
        let _ = std::fs::remove_file(&tmp_path);
    }
}

#[test]
fn twopool_hexagon_expert_cache_end_to_end_shrink_regrow_and_uniform_unchanged() {
    use crate::fastrpc::test_va_rpc::TestVaGuard;
    use aegon_core::moe_cache::{PinnedBudgetInput, plan_pinned_budget_with};

    let mut cfg = sample_qwen4_35b_cfg();
    cfg.num_hidden_layers = 4;
    cfg.hidden_size = 512;
    cfg.moe_intermediate_size = 512;
    cfg.num_experts = 16;
    cfg.num_experts_per_tok = 4;
    let hs = cfg.hidden_size;
    let inter = cfg.moe_intermediate_size;
    let len_q2 = ExpertDType::Q2G64.record_bytes(hs, inter);
    let len_q3 = ExpertDType::Q3G32.record_bytes(hs, inter);
    let s_q2 = HexagonExpertCache::slot_stride_for(len_q2);
    let s_q3 = HexagonExpertCache::slot_stride_for(len_q3);
    assert!(s_q2 < s_q3);

    let mixed_layer: Vec<ExpertDType> = (0..16)
        .map(|e| if e < 12 { ExpertDType::Q2G64 } else { ExpertDType::Q3G32 })
        .collect();
    let mixed_path = std::env::temp_dir().join(format!(
        "aegon_hex_twopool_e2e_{}.aegon",
        std::process::id()
    ));
    write_test_aegon_experts_file(
        &mixed_path,
        &cfg,
        &(0..4).map(|l| (l, 6u32, mixed_layer.clone())).collect::<Vec<_>>(),
    );
    let ws = WeightSource::open(&mixed_path).unwrap();
    let ens: Vec<ExpertNames> = (0..4)
        .map(|l| inspect_layer_experts(&ws, &cfg, l).unwrap())
        .collect();

    let budget_bytes = 24 * s_q2 + 12 * s_q3;
    let pplan = plan_pinned_budget_with(PinnedBudgetInput {
        slot_bytes: s_q3,
        max_slab_bytes: EXPERT_CACHE_SLAB_BYTES,
        trunk_pinned_bytes: 0,
        kv_pinned_bytes: 0,
        t2_min_bytes: 0,
        min_slots: 8,
        pinned_ceiling_env_mb: Some(budget_bytes.div_ceil(1024 * 1024) as u64),
        moe_cache_env_mb: None,
        legacy_cache_env_mb: None,
        sys_mem: None,
        clamp_explicit_to_ceiling: true,
    })
    .unwrap();
    let va_guard = TestVaGuard::new(64 * 1024 * 1024);
    let mut cache = HexagonExpertCache::new_with_plan(
        Arc::clone(&va_guard.rpc),
        1,
        &ws,
        &cfg,
        &ens,
        s_q3,
        pplan,
        4 * 1024 * 1024,
    )
    .expect("two-pool HexagonExpertCache::new_with_plan");

    let (dts, caps, pbytes, _) = cache.two_pool_info().expect("mixed file must activate two-pool");
    assert_eq!(dts, [ExpertDType::Q2G64, ExpertDType::Q3G32]);
    assert!(caps[0] >= 4 && caps[1] >= 4);
    assert_eq!(pbytes[0], caps[0] * s_q2);
    assert_eq!(pbytes[1], caps[1] * s_q3);
    assert_eq!(cache.total_bytes(), pbytes[0] + pbytes[1]);
    assert!(cache.total_bytes() <= pplan.slab_plan.total_planned_bytes());

    let plan_warm = cache
        .plan_decode_layer(&ws, 0, &ens[0], &[0, 1, 12, 13], &[0.25; 4])
        .unwrap();
    assert_eq!(plan_warm.miss_jobs.len(), 4);
    assert_eq!(plan_warm.miss_slot_strides, vec![s_q2, s_q2, s_q3, s_q3]);
    assert_eq!(plan_warm.miss_sync_lens, vec![len_q2 + 128, len_q2 + 128, len_q3 + 128, len_q3 + 128]);
    run_miss_jobs_dio(&plan_warm.miss_jobs, &ens[0], s_q3, cache.direct_pool()).unwrap();
    for (i, &eid) in [0usize, 1, 12, 13].iter().enumerate() {
        let expected = ws.expert_bytes(0, eid).unwrap();
        let got = unsafe {
            std::slice::from_raw_parts(plan_warm.miss_ptrs[i] as *const u8, plan_warm.miss_slot_strides[i])
        };
        assert_eq!(&got[..expected.len()], expected);
        assert!(got[expected.len()..expected.len() + 128].iter().all(|&b| b == 0));
    }

    let plan_hit = cache
        .plan_decode_layer(&ws, 0, &ens[0], &[0, 1, 12, 13], &[0.25; 4])
        .unwrap();
    assert_eq!(plan_hit.hits.len(), 4);
    let (_, _, _, cs) = cache.two_pool_stats().unwrap();
    assert_eq!((cs[0].hits, cs[0].misses), (2, 2));
    assert_eq!((cs[1].hits, cs[1].misses), (2, 2));

    let before_bytes = cache.total_bytes();
    let release_req = 2 * s_q2 + 2 * s_q3;
    if before_bytes > 8 * s_q2 + 8 * s_q3 + release_req {
        let freed = cache.release_va(1, release_req, 8, 64).expect("two-pool release_va");
        assert!(freed >= release_req);
        let (_, caps_shrunk, _, _) = cache.two_pool_info().unwrap();
        assert!(caps_shrunk[0] >= 4 && caps_shrunk[1] >= 4);
        assert!(cache.total_bytes() < before_bytes);

        let plan_after = cache
            .plan_decode_layer(&ws, 0, &ens[0], &[0, 2, 12, 14], &[0.25; 4])
            .unwrap();
        run_miss_jobs_dio(&plan_after.miss_jobs, &ens[0], s_q3, cache.direct_pool()).unwrap();

        let added = cache.restore_va(1, before_bytes, 64);
        assert!(added > 0);
        let (_, caps_regrown, _, _) = cache.two_pool_info().unwrap();
        assert!(caps_regrown[0] >= caps_shrunk[0] && caps_regrown[1] >= caps_shrunk[1]);
    }

    let snap_total = cache.total_bytes();
    assert!(cache.release_va(1, snap_total, 8, 64).is_err());
    assert_eq!(cache.total_bytes(), snap_total);
    drop(cache);
    let _ = std::fs::remove_file(&mixed_path);

    let unif_path = std::env::temp_dir().join(format!(
        "aegon_hex_unif_e2e_{}.aegon",
        std::process::id()
    ));
    write_test_aegon_experts_file(
        &unif_path,
        &cfg,
        &(0..4)
            .map(|l| (l, 6u32, vec![ExpertDType::Q2G64; 16]))
            .collect::<Vec<_>>(),
    );
    let ws_u = WeightSource::open(&unif_path).unwrap();
    let ens_u: Vec<ExpertNames> = (0..4)
        .map(|l| inspect_layer_experts(&ws_u, &cfg, l).unwrap())
        .collect();
    let pplan_u = plan_pinned_budget_with(PinnedBudgetInput {
        slot_bytes: s_q2,
        max_slab_bytes: EXPERT_CACHE_SLAB_BYTES,
        trunk_pinned_bytes: 0,
        kv_pinned_bytes: 0,
        t2_min_bytes: 0,
        min_slots: 8,
        pinned_ceiling_env_mb: Some(8),
        moe_cache_env_mb: None,
        legacy_cache_env_mb: None,
        sys_mem: None,
        clamp_explicit_to_ceiling: true,
    })
    .unwrap();
    let cache_u = HexagonExpertCache::new_with_plan(
        Arc::clone(&va_guard.rpc),
        1,
        &ws_u,
        &cfg,
        &ens_u,
        s_q2,
        pplan_u,
        4 * 1024 * 1024,
    )
    .expect("uniform single-pool cache");
    assert!(cache_u.two_pool_info().is_none(), "uniform Q2_G64 must stay single-pool");
    assert_eq!(cache_u.slot_stride(), s_q2);
    drop(cache_u);
    let _ = std::fs::remove_file(&unif_path);
}

#[test]
fn twopool_oversized_load_into_small_slot_is_rejected_without_overrun() {
    let small_stride = 8192usize;
    let big_payload = vec![0x5Au8; 12288];
    let mut backing = vec![0xA5u8; small_stride + 64];
    let dst_addr = backing.as_mut_ptr() as usize;
    let en = ExpertNames {
        is_aegon_q2g32: false,
        is_aegon_q2g64: false,
        is_aegon_3d: false,
        is_fitq: false,
        fitq_shared_gu_in: false,
        fitq_payload_bytes: None,
        aegon_homo_dtype: None,
        aegon_mixed_dtypes: Some(vec![ExpertDType::Q2G64, ExpertDType::Q3G32]),
        exp_fmt: 5,
        down_fmt: 5,
        hs: 512,
        inter: 512,
        exps_had_log2: 0,
        gate: String::new(),
        up: String::new(),
        down: String::new(),
        gate_is_q4k: false,
        up_is_q4k: false,
        down_is_q4k: false,
        gate_bytes: 0,
        up_bytes: 0,
        down_bytes: 0,
    };
    let jobs = [MissJob {
        dst_addr,
        slot_stride: small_stride,
        src: MissSrc::Aegon(&big_payload),
    }];
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run_miss_jobs_dio(&jobs, &en, small_stride, None)
    }));
    match res {
        Ok(Ok(())) => panic!("oversized payload into small slot must fail"),
        Ok(Err(msg)) => assert!(msg.contains("exceeds destination slot stride"), "unexpected: {msg}"),
        Err(_) if cfg!(debug_assertions) => {}
        Err(_) => panic!("release builds must return Err, not panic"),
    }
    assert!(
        backing[small_stride..].iter().all(|&b| b == 0xA5),
        "canary after small slot was corrupted!"
    );
}

#[test]
fn twopool_mixed_host_simulation_eviction_parity() {
    use aegon_core::moe_ram_tier::RamTierConfig;

    let mut cfg = sample_qwen4_35b_cfg();
    cfg.num_hidden_layers = 4;
    cfg.hidden_size = 512;
    cfg.moe_intermediate_size = 512;
    cfg.num_experts = 16;
    cfg.num_experts_per_tok = 4;
    let hs = cfg.hidden_size;
    let inter = cfg.moe_intermediate_size;
    let len_q2 = ExpertDType::Q2G64.record_bytes(hs, inter);
    let len_q3 = ExpertDType::Q3G32.record_bytes(hs, inter);
    let s_q2 = HexagonExpertCache::slot_stride_for(len_q2);
    let s_q3 = HexagonExpertCache::slot_stride_for(len_q3);

    let dtypes_per_layer: Vec<Vec<ExpertDType>> = (0..4)
        .map(|l| {
            (0..16)
                .map(|e| {
                    if (e + l * 3) % 16 < 10 {
                        ExpertDType::Q2G64
                    } else {
                        ExpertDType::Q3G32
                    }
                })
                .collect()
        })
        .collect();
    let path = std::env::temp_dir().join(format!(
        "aegon_hex_twopool_parity_{}.aegon",
        std::process::id()
    ));
    write_test_aegon_experts_file(
        &path,
        &cfg,
        &dtypes_per_layer
            .iter()
            .enumerate()
            .map(|(l, dts)| (l, 6u32, dts.clone()))
            .collect::<Vec<_>>(),
    );
    let ws = WeightSource::open(&path).unwrap();
    let ens: Vec<ExpertNames> = (0..4)
        .map(|l| inspect_layer_experts(&ws, &cfg, l).unwrap())
        .collect();
    let (info, dts, key_classes) =
        analyze_expert_size_classes(&cfg, &ens).expect("two distinct strides");
    assert_eq!(dts, [ExpertDType::Q2G64, ExpertDType::Q3G32]);
    assert_eq!(info.slot_strides, [s_q2, s_q3]);

    let ref_cap = 64usize;
    let mut ref_slab = vec![0u8; ref_cap * s_q3];
    let ref_storage: Vec<ExpertSlotStorage> = (0..ref_cap)
        .map(|i| ExpertSlotStorage {
            slab_idx: 0,
            offset: i * s_q3,
            stride: s_q3,
            ptr: unsafe { ref_slab.as_mut_ptr().add(i * s_q3) },
            dsp_va: 0x4000_0000 + (i * s_q3) as u32,
        })
        .collect();
    let mut ref_eng = HexagonCacheEngine::new(4, 16, 4, ref_cap, s_q3, 1);

    let cap0 = 8usize;
    let cap1 = 6usize;
    let mut slab0 = vec![0xEEu8; cap0 * s_q2];
    let mut slab1 = vec![0xDDu8; cap1 * s_q3];
    let mut tp_storage = Vec::with_capacity(cap0 + cap1);
    for i in 0..cap0 {
        let off = i * s_q2;
        tp_storage.push(ExpertSlotStorage {
            slab_idx: 0,
            offset: off,
            stride: s_q2,
            ptr: unsafe { slab0.as_mut_ptr().add(off) },
            dsp_va: 0x5000_0000 + off as u32,
        });
    }
    for i in 0..cap1 {
        let off = i * s_q3;
        tp_storage.push(ExpertSlotStorage {
            slab_idx: 1,
            offset: off,
            stride: s_q3,
            ptr: unsafe { slab1.as_mut_ptr().add(off) },
            dsp_va: 0x6000_0000 + off as u32,
        });
    }
    let mut t2_cfg = RamTierConfig::new(4, 16, s_q3, (12 * s_q3) as u64);
    t2_cfg.chunk_bytes = 6 * s_q3;
    t2_cfg.reserve_bytes = 0;
    t2_cfg.register_global = false;
    let t2 = MoeRamTier::new(t2_cfg);
    let mut tp_eng = HexagonCacheEngine::new_two_pool(
        4,
        16,
        4,
        [cap0, cap1],
        key_classes,
        s_q3,
        2,
        None,
        Some(Arc::clone(&t2)),
        vec![len_q3; 4],
    );
    tp_eng.set_mixed_expert_payloads(hs, inter, &ens);

    let eval_plan_logits = |storage: &[ExpertSlotStorage],
                            plan: &LayerExpertPlan<'_>,
                            layer_idx: usize,
                            tok_idx: usize|
     -> [f32; 16] {
        let mut out = [0.0f32; 16];
        for item in plan.all_items() {
            let st = storage
                .iter()
                .find(|s| s.dsp_va == item.dsp_va)
                .expect("dsp_va must map to a valid cache slot");
            let dt = item.dtype.expect("mixed dtype");
            let plen = dt.record_bytes(hs, inter);
            assert!(plen <= st.stride);
            let bytes = unsafe { std::slice::from_raw_parts(st.ptr, st.stride) };
            assert!(
                bytes[plen..(plen + 128).min(st.stride)]
                    .iter()
                    .all(|&b| b == 0),
                "HVX tail not zeroed at tok={tok_idx} layer={layer_idx} va={:#x}",
                item.dsp_va
            );
            let mut acc = 0.0f32;
            let mut p = 0usize;
            while p < plen {
                acc += (bytes[p] as i8 as f32) * 1e-4;
                p += 257;
            }
            let idx = (item.slot_k as usize + layer_idx * 4) % out.len();
            out[idx] += item.weight * acc;
        }
        out
    };

    let mut rng = 0xD00D_F00D_2026_1221u64;
    let mut next = || {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        rng.wrapping_mul(0x2545_f491_4f6c_dd1d)
    };
    for tok in 0..24usize {
        for l in 0..4usize {
            let mut top_idx = [0u32; 4];
            let top_w = [0.40f32, 0.30, 0.20, 0.10];
            for k in 0..4 {
                loop {
                    let cand = (next() as usize % 16) as u32;
                    if !top_idx[..k].contains(&cand) {
                        top_idx[k] = cand;
                        break;
                    }
                }
            }
            let ref_plan = ref_eng
                .plan_decode_layer(&ref_storage, &ws, l, &ens[l], &top_idx, &top_w)
                .unwrap();
            run_miss_jobs(&ref_plan.miss_jobs, &ens[l], s_q3);

            let tp_plan = tp_eng
                .plan_decode_layer(&tp_storage, &ws, l, &ens[l], &top_idx, &top_w)
                .unwrap();
            run_miss_jobs(&tp_plan.miss_jobs, &ens[l], s_q3);

            if l + 1 < 4 {
                let _ = tp_eng.hint_next_layer_experts(
                    &tp_storage,
                    &ws,
                    l + 1,
                    &ens[l + 1],
                    &[top_idx[0], top_idx[1]],
                );
            }

            let ref_out = eval_plan_logits(&ref_storage, &ref_plan, l, tok);
            let tp_out = eval_plan_logits(&tp_storage, &tp_plan, l, tok);
            for i in 0..ref_out.len() {
                assert_eq!(
                    ref_out[i].to_bits(),
                    tp_out[i].to_bits(),
                    "logit mismatch at tok={tok} layer={l} idx={i}: ref={} tp={}",
                    ref_out[i],
                    tp_out[i]
                );
            }
        }
    }

    let cs = tp_eng.cache.class_stats().expect("two-pool class stats");
    assert!(cs[0].evictions > 0, "expected class-0 (Q2_G64) evictions, got 0");
    assert!(cs[1].evictions > 0, "expected class-1 (Q3_G32) evictions, got 0");
    assert_eq!(ref_eng.stats().evictions, 0);
    assert!(t2.stats().demotions > 0);

    let mut routes = [Qwen4RouteOut::default(); 2];
    routes[0].top_idx[..4].copy_from_slice(&[0, 1, 10, 11]);
    routes[0].top_w[..4].copy_from_slice(&[0.4, 0.3, 0.2, 0.1]);
    routes[1].top_idx[..4].copy_from_slice(&[1, 2, 11, 12]);
    routes[1].top_w[..4].copy_from_slice(&[0.35, 0.25, 0.25, 0.15]);
    let ref_gp = ref_eng
        .plan_grouped_batch(&ref_storage, &ws, 0, &ens[0], &routes, 4)
        .unwrap();
    run_miss_jobs_opt(&ref_gp.miss_jobs, &ens[0], s_q3);
    let tp_gp = tp_eng
        .plan_grouped_batch(&tp_storage, &ws, 0, &ens[0], &routes, 4)
        .unwrap();
    run_miss_jobs_opt(&tp_gp.miss_jobs, &ens[0], s_q3);
    assert_eq!(
        ref_gp.hit_groups.len() + ref_gp.miss_groups.len(),
        tp_gp.hit_groups.len() + tp_gp.miss_groups.len()
    );
    for grp in tp_gp.hit_groups.iter().chain(tp_gp.miss_groups.iter()) {
        let st = tp_storage
            .iter()
            .find(|s| s.dsp_va == grp.exp_dsp_va)
            .expect("group dsp_va valid");
        let fmt = dsp_aegon_grp_dtype(grp.n_toks);
        if fmt == ExpertDType::Q2G64.fmt_id() as u32 {
            assert_eq!(st.stride, s_q2);
        } else {
            assert_eq!(st.stride, s_q3);
        }
    }

    ref_eng.drain_prefetches();
    tp_eng.drain_prefetches();
    let _ = std::fs::remove_file(&path);
}

#[test]
fn qwen4_moe_hexagon_aux_tap_validation_lifecycle_and_zero_cost() {
    let (_va, mut sess, _counters, _path) = make_tracking_step_link_session("aux_tap_lifecycle");
    let n_layers = sess.model.cfg.num_hidden_layers;
    let hs = sess.model.cfg.hidden_size;
    let base_pinned = sess.pinned_bytes();

    assert!(sess.supports_aux_hidden());
    assert!(sess.aux_hidden_layers().is_empty());
    assert!(sess.verify_aux_hidden(0).is_empty());
    assert!(sess.verify_aux_hidden_device().is_none());
    assert_eq!(sess.model.aux_tap_tracker.current_owner(), 0);

    assert!(sess.set_aux_hidden_layers(&[n_layers + 1]).is_err());
    assert!(sess.set_aux_hidden_layers(&[0, 0]).is_err());
    assert!(sess.set_aux_hidden_layers(&[0, 1, 2, 3, 4, 5, 6, 7, 8]).is_err());
    assert_eq!(sess.pinned_bytes(), base_pinned);

    sess.set_aux_hidden_layers(&[0, n_layers]).unwrap();
    assert_eq!(sess.aux_hidden_layers(), &[0, n_layers]);
    assert_eq!(sess.aux_final_slot, Some(1));
    assert_ne!(sess.aux_tap_dsp_va, 0);
    assert!(sess.pinned_bytes() > base_pinned);
    assert_eq!(sess.model.aux_tap_tracker.current_owner(), sess.session_id);
    assert!(sess.verify_aux_hidden_device().is_none());

    let mixed_rows: Vec<f32> = (0..2 * hs).map(|i| (i as f32) * 0.25 + 1.0).collect();
    sess.aux_tap_rows = 2;
    sess.write_final_aux_tap_rows(&mixed_rows, 2).unwrap();
    let view = sess.verify_aux_hidden_device().expect("device view present");
    assert_eq!(view.handle, sess.aux_tap_dsp_va);
    assert_eq!(view.rows, 2);
    assert_eq!(view.row_stride_bytes, 2 * hs * 4);
    assert_eq!(view.dtype, AuxHiddenDtype::F32);
    assert_eq!(&sess.verify_aux_hidden(0)[hs..2 * hs], &mixed_rows[..hs]);
    assert_eq!(&sess.verify_aux_hidden(1)[hs..2 * hs], &mixed_rows[hs..2 * hs]);
    assert!(sess.verify_aux_hidden(2).is_empty());

    sess.reset();
    assert!(sess.verify_aux_hidden(0).is_empty());
    assert!(sess.verify_aux_hidden_device().is_none());

    sess.set_aux_hidden_layers(&[]).unwrap();
    assert!(sess.aux_hidden_layers().is_empty());
    assert_eq!(sess.aux_tap_dsp_va, 0);
    assert_eq!(sess.pinned_bytes(), base_pinned);
    assert_eq!(sess.model.aux_tap_tracker.current_owner(), 0);
    let _ = std::fs::remove_file(&_path);
}

#[test]
fn qwen4_moe_hexagon_pause_step_link_keeps_dsp_lease_active() {
    let (_va, mut sess, _counters, path) = make_tracking_step_link_session("pause_keeps_lease");
    assert!(sess.model.dsp_lease.is_active());
    sess.pause_step_link().unwrap();
    assert!(
        sess.model.dsp_lease.is_active(),
        "pause_step_link must keep the DSP lease active within a turn"
    );
    sess.yield_dsp();
    assert!(
        !sess.model.dsp_lease.is_active(),
        "yield_dsp must release the DSP lease between turns"
    );
    let _ = std::fs::remove_file(&path);
}

#[test]
fn qwen4_moe_hexagon_lm_head_dsp_info_any_accepts_q4_and_rejects_invalid() {
    use crate::fastrpc::test_va_rpc::TestVaGuard;
    use aegon_core::format::{AegonWriter, ArchId, DType};
    use aegon_core::mtp_weights::q8_g32_total_bytes;
    use aegon_core::quant::{q2_g32_total_bytes, q2_g64_total_bytes, q3_g32_total_bytes, q4_g32_total_bytes};

    let mut cfg = sample_qwen4_35b_cfg();
    cfg.num_hidden_layers = 1;
    cfg.recurrent_layers = vec![false];
    cfg.vocab_size = 16;
    cfg.hidden_size = 64;
    cfg.hc_count = 2;
    cfg.hc_lowrank = 16;
    cfg.num_attention_heads = 2;
    cfg.num_key_value_heads = 1;
    cfg.head_dim = 32;
    cfg.rotary_dim = 32;
    cfg.num_experts = 2;
    cfg.num_experts_per_tok = 1;
    cfg.moe_intermediate_size = 32;
    cfg.shared_expert_intermediate_size = 32;
    cfg.ple_layers = vec![];
    cfg.tie_word_embeddings = false;
    let expected_sc_off = q4_g32_scales_offset(cfg.vocab_size, cfg.hidden_size) as u32;
    let cfg_json = cfg.to_json_bytes();
    let tok_json = r#"{"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":true},"model":{"type":"BPE","vocab":{"a":0},"merges":[]}}"#;
    let tok_bin = AegonTokenizer::compile_hf_json(tok_json.as_bytes()).unwrap();
    let state_layout = Qwen4MoeHexStateLayout::from_config(&cfg, 8);
    let state_total_bytes = state_layout.total_bytes;

    let va = TestVaGuard::new(4 * 1024 * 1024);
    let build_model = |tag: &str,
                       head: Option<(DType, u32, Vec<u8>)>,
                       lm_head_dsp_va: u64,
                       lm_head_sc_off: u32| {
        let path = std::env::temp_dir().join(format!(
            "aegon_q4_lm_head_info_{}_{}_{}.aegon",
            tag,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        {
            let mut wr = AegonWriter::create(&path, ArchId::QwenMoE, &cfg_json, &tok_bin).unwrap();
            if let Some((dt, flags, data)) = head {
                wr.add_tensor_with_flags(
                    "output.weight",
                    dt,
                    &[cfg.vocab_size as u64, cfg.hidden_size as u64],
                    flags,
                    &data,
                )
                .unwrap();
            }
            wr.finish().unwrap();
        }
        let weights = WeightSource::open(&path).unwrap();
        let tokenizer = AegonTokenizer::from_bytes(&tok_bin).unwrap();
        let model = Qwen4MoeHexagonModel {
            weights,
            cfg: cfg.clone(),
            tokenizer,
            rpc: Arc::clone(&va.rpc),
            dsp_handle: 1,
            vtcm_bytes: 0,
            va_window_bytes: HEXAGON_MAX_MAPPED_RPCMEM_BYTES,
            dsp_lease: DspResourceLease::new(4, 8 * 1024 * 1024, false, false, true),
            slabs: Vec::new(),
            layer_descs: vec![Qwen4LayerDesc::default(); cfg.num_hidden_layers],
            expert_names: Vec::new(),
            max_expert_bytes: 0,
            ple_weights: (0..cfg.num_hidden_layers).map(|_| None).collect(),
            output_hc_norm: vec![1.0f32; cfg.hc_hidden_size()],
            output_hc_down: "output_hc_down.weight".to_string(),
            output_hc_up: "output_hc_up.weight".to_string(),
            output_hc_ptr: std::ptr::null_mut(),
            output_hc_size: 0,
            output_hc_dsp_va: 0,
            output_hc_norm_off: 0,
            output_hc_down_qs_off: 0,
            output_hc_down_sc_off: 0,
            output_hc_up_qs_off: 0,
            output_hc_up_sc_off: 0,
            ple_dsp_ptr: std::ptr::null_mut(),
            ple_dsp_size: 0,
            ple_dsp_va: 0,
            ple_norm_key_off: 0,
            ple_key_qs_off: 0,
            ple_key_sc_off: 0,
            ple_val_qs_off: 0,
            ple_val_sc_off: 0,
            ple_val_out_off: 0,
            lm_head_name: "output.weight".to_string(),
            lm_head_ptr: std::ptr::null_mut(),
            lm_head_size: 0,
            lm_head_dsp_va,
            lm_head_sc_off,
            kv_format: KvFormat::F16,
            state_layout: state_layout.clone(),
            state_total_bytes,
            layer_snap_offs: Vec::new(),
            layer_dn_idx: vec![None; cfg.num_hidden_layers],
            snap_step_stride: 0,
            n_recurrent: 0,
            snap_input_row_bytes: 0,
            restore_entries: Vec::new(),
            can_batch_method16: false,
            inv_freq: vec![1.0f32; cfg.rotary_dim / 2],
            mem_at_load: None,
            aux_tap_tracker: AuxTapOwnerTracker::new(),
        };
        (model, path)
    };

    let q4_bytes = vec![0u8; q4_g32_total_bytes(cfg.vocab_size, cfg.hidden_size)];
    let (m_ok, p_ok) = build_model(
        "ok_q4",
        Some((DType::Q4G32, 0, q4_bytes.clone())),
        0x2000_0000,
        expected_sc_off,
    );
    assert_eq!(m_ok.lm_head_dsp_info_any(), Some((0x2000_0000, expected_sc_off, false)));
    drop(m_ok);
    let _ = std::fs::remove_file(&p_ok);

    let (m_unm, p_unm) = build_model(
        "unmapped",
        Some((DType::Q4G32, 0, q4_bytes.clone())),
        0,
        expected_sc_off,
    );
    assert_eq!(m_unm.lm_head_dsp_info_any(), None);
    drop(m_unm);
    let _ = std::fs::remove_file(&p_unm);

    let (m_hi, p_hi) = build_model(
        "va_u64",
        Some((DType::Q4G32, 0, q4_bytes.clone())),
        0x1_0000_0000,
        expected_sc_off,
    );
    assert_eq!(m_hi.lm_head_dsp_info_any(), None);
    drop(m_hi);
    let _ = std::fs::remove_file(&p_hi);

    let (m_al, p_al) = build_model(
        "misaligned",
        Some((DType::Q4G32, 0, q4_bytes.clone())),
        0x2000_0040,
        expected_sc_off,
    );
    assert_eq!(m_al.lm_head_dsp_info_any(), None);
    drop(m_al);
    let _ = std::fs::remove_file(&p_al);

    let (m_sc, p_sc) = build_model(
        "bad_sc_off",
        Some((DType::Q4G32, 0, q4_bytes.clone())),
        0x2000_0000,
        expected_sc_off + 4,
    );
    assert_eq!(m_sc.lm_head_dsp_info_any(), None);
    drop(m_sc);
    let _ = std::fs::remove_file(&p_sc);

    let (m_rot, p_rot) = build_model(
        "rotated",
        Some((DType::Q4G32, 6, q4_bytes.clone())),
        0x2000_0000,
        expected_sc_off,
    );
    assert_eq!(m_rot.lm_head_dsp_info_any(), Some((0x2000_0000, expected_sc_off, false)));
    drop(m_rot);
    let _ = std::fs::remove_file(&p_rot);

    let (m_rot_bad, p_rot_bad) = build_model(
        "rotated_bad",
        Some((DType::Q4G32, 7, q4_bytes)),
        0x2000_0000,
        expected_sc_off,
    );
    assert_eq!(m_rot_bad.lm_head_dsp_info_any(), None);
    drop(m_rot_bad);
    let _ = std::fs::remove_file(&p_rot_bad);

    let (m_q3, p_q3) = build_model(
        "q3",
        Some((DType::Q3G32, 0, vec![0u8; q3_g32_total_bytes(cfg.vocab_size, cfg.hidden_size)])),
        0x2000_0000,
        expected_sc_off,
    );
    assert_eq!(m_q3.lm_head_dsp_info_any(), Some((0x2000_0000, expected_sc_off, false)));
    drop(m_q3);
    let _ = std::fs::remove_file(&p_q3);

    let (m_q3_rot, p_q3_rot) = build_model(
        "q3_rot",
        Some((DType::Q3G32, 6, vec![0u8; q3_g32_total_bytes(cfg.vocab_size, cfg.hidden_size)])),
        0x2000_0000,
        expected_sc_off,
    );
    assert_eq!(m_q3_rot.lm_head_dsp_info_any(), Some((0x2000_0000, expected_sc_off, false)));
    drop(m_q3_rot);
    let _ = std::fs::remove_file(&p_q3_rot);

    let (m_q2_32, p_q2_32) = build_model(
        "q2_32",
        Some((DType::Q2G32, 0, vec![0u8; q2_g32_total_bytes(cfg.vocab_size, cfg.hidden_size)])),
        0x2000_0000,
        expected_sc_off,
    );
    assert_eq!(m_q2_32.lm_head_dsp_info_any(), None);
    drop(m_q2_32);
    let _ = std::fs::remove_file(&p_q2_32);

    let (m_q2_64, p_q2_64) = build_model(
        "q2_64",
        Some((DType::Q2G64, 0, vec![0u8; q2_g64_total_bytes(cfg.vocab_size, cfg.hidden_size)])),
        0x2000_0000,
        expected_sc_off,
    );
    assert_eq!(m_q2_64.lm_head_dsp_info_any(), None);
    drop(m_q2_64);
    let _ = std::fs::remove_file(&p_q2_64);

    let (m_q8, p_q8) = build_model(
        "q8",
        Some((DType::Q8G32, 0, vec![0u8; q8_g32_total_bytes(cfg.vocab_size, cfg.hidden_size)])),
        0x2000_0000,
        expected_sc_off,
    );
    assert_eq!(m_q8.lm_head_dsp_info_any(), None);
    drop(m_q8);
    let _ = std::fs::remove_file(&p_q8);

    let (m_miss, p_miss) = build_model("missing", None, 0x2000_0000, expected_sc_off);
    assert_eq!(m_miss.lm_head_dsp_info_any(), None);
    drop(m_miss);
    let _ = std::fs::remove_file(&p_miss);
    drop(va);
}

#[test]
fn big_prefill_batch_l2_slots_minicpm_cap_and_split_groups() {
    use aegon_core::format::{AegonWriter, ArchId, DType};

    let q4 = sample_qwen4_35b_cfg();
    assert!(supports_big_prefill_batch(&q4));
    assert!(q4p_big_batch_fits_l2(&q4, 64, false));
    assert!(q4p_big_batch_fits_l2(&q4, 128, false));
    assert!(q4p_big_batch_fits_l2(&q4, 64, true));
    assert!(q4p_big_batch_fits_l2(&q4, 128, true));

    assert_eq!(compute_max_prefill_batch_big(&q4, 2800, false, 128), 128);
    assert_eq!(compute_max_prefill_batch_big(&q4, 2800, false, 64), 64);
    assert_eq!(compute_max_prefill_batch_big(&q4, 2800, false, 32), 32);
    let mixed_b = compute_max_prefill_batch_big(&q4, 2800, true, 128);
    assert_eq!(mixed_b, 128, "got mixed_b={mixed_b}");
    assert_eq!(compute_max_prefill_batch_big(&q4, 271, false, 128), 31);
    assert_eq!(compute_max_prefill_batch_big(&q4, 144, false, 128), 16);

    let mut mcpm = sample_qwen4_35b_cfg();
    mcpm.hc_count = 1;
    assert!(!supports_big_prefill_batch(&mcpm));
    assert_eq!(compute_max_prefill_batch_big(&mcpm, 2800, false, 128), 32);

    let mut cfg = sample_qwen4_35b_cfg();
    cfg.num_hidden_layers = 1;
    cfg.num_experts = 4;
    cfg.num_experts_per_tok = 2;
    let hs = cfg.hidden_size;
    let inter = cfg.moe_intermediate_size;
    let rec = ExpertDType::Q2G64.record_bytes(hs, inter);
    let slot_stride = align_up((rec + 128) as u64, 4096) as usize;
    let mut slab = vec![0u8; 8 * slot_stride];
    let storage: Vec<ExpertSlotStorage> = (0..8)
        .map(|i| ExpertSlotStorage {
            slab_idx: 0,
            offset: i * slot_stride,
            stride: slot_stride,
            ptr: unsafe { slab.as_mut_ptr().add(i * slot_stride) },
            dsp_va: 0x4000_0000 + (i * slot_stride) as u32,
        })
        .collect();
    let path = std::env::temp_dir().join(format!("aegon_p2_split_{}.aegon", std::process::id()));
    let mut wr = AegonWriter::create(&path, ArchId::QwenMoE, &cfg.to_json_bytes(), b"").unwrap();
    let exp_data = vec![0u8; 4 * rec];
    wr.add_tensor_with_flags("blk.0.exps_q2g64", DType::Q2G64, &[4, rec as u64], 0, &exp_data)
        .unwrap();
    wr.finish().unwrap();
    let weights = aegon_core::weights::WeightSource::open(&path).unwrap();
    let en = inspect_layer_experts(&weights, &cfg, 0).unwrap();

    let mut routes = vec![Qwen4RouteOut::default(); 64];
    for (t, r) in routes.iter_mut().enumerate() {
        r.top_idx[..2].copy_from_slice(&[0, 1 + (t as u32 & 1)]);
        r.top_w[..2].copy_from_slice(&[0.6, 0.4]);
    }
    let mut engine = HexagonCacheEngine::new(1, 4, 2, 8, slot_stride, 1);
    let plan = engine
        .plan_grouped_batch(&storage, &weights, 0, &en, &routes, 2)
        .unwrap();
    assert_eq!(plan.unique_experts, 3);
    assert_eq!(plan.miss_ptrs.len(), 3);
    assert_eq!(plan.miss_group_ranges.len(), 3);
    assert_eq!(plan.miss_groups.len(), 4);
    assert_eq!(plan.miss_group_ranges[0], 0..2);
    assert_eq!(plan.miss_groups[0].n_toks, 32);
    assert_eq!(plan.miss_groups[1].n_toks, 32);
    assert_eq!(plan.miss_groups[0].exp_dsp_va, plan.miss_groups[1].exp_dsp_va);
    assert_eq!(plan.miss_groups[2].n_toks, 32);
    assert_eq!(plan.miss_groups[3].n_toks, 32);
    engine.drain_prefetches();
    let _ = std::fs::remove_file(&path);
}

#[test]
fn top2_usable_rejects_non_finite_and_oob() {
    let ok = DspTop2 {
        best_id: 7,
        best_bits: 1.5f32.to_bits(),
        second_id: 3,
        second_bits: 1.0f32.to_bits(),
        flags: 0,
        reserved: 0,
    };
    assert!(Qwen4MoeHexagonSession::top2_usable(ok, 16));
    assert!(!Qwen4MoeHexagonSession::top2_usable(ok, 7));

    let flagged = DspTop2 { flags: 1, ..ok };
    assert!(!Qwen4MoeHexagonSession::top2_usable(flagged, 16));

    let neg_inf = DspTop2 { best_bits: f32::NEG_INFINITY.to_bits(), ..ok };
    assert!(!Qwen4MoeHexagonSession::top2_usable(neg_inf, 16));

    let h0 = hash_top2_entry(LOGITS_HASH_INIT, ok.best_id, ok);
    let h1 = hash_top2_entry(LOGITS_HASH_INIT, ok.best_id, ok);
    let h2 = hash_top2_entry(LOGITS_HASH_INIT, ok.second_id, ok);
    assert_eq!(h0, h1);
    assert_ne!(h0, h2);
}

#[test]
fn ngram_worker_panic_returns_err_without_hanging() {
    let (_va, sess, _ctr, tmp_path) = make_tracking_step_link_session("ngram_panic");
    let pool = Arc::new(CpuPool::new(1));
    let worker = NgramWorker::new(Arc::clone(&sess.model), pool).unwrap();
    let mut ahead = worker.submit(usize::MAX, &[0], [0, 0], false);
    let res = ahead.take();
    assert!(matches!(res, Some(Err(ref e)) if e.contains("panicked")));
    drop(worker);
    drop(sess);
    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn start_ngram_prep_single_token_returns_complete_prep() {
    use aegon_core::format::{AegonWriter, ArchId, DType};
    let (_va, mut sess, _ctr, tmp_path_old) = make_tracking_step_link_session("ngram_1tok_base");
    let _ = std::fs::remove_file(&tmp_path_old);
    let mut cfg = sess.model.cfg.clone();
    cfg.ple_layers = vec![1];
    cfg.ple_heads_per_ngram = 1;
    cfg.ple_head_dim = 32;
    cfg.ple_head_offsets = vec![0; 2];
    cfg.ple_head_vocab_sizes = vec![4; 2];
    let hs = cfg.hidden_size;
    let hc_hs = cfg.hc_hidden_size();
    let emb_dim = cfg.ple_embed_dim();

    let tmp_path = std::env::temp_dir().join(format!(
        "aegon_q4_ngram_1tok_{}.aegon",
        std::process::id()
    ));
    {
        let cfg_json = cfg.to_json_bytes();
        let mut wr = AegonWriter::create(&tmp_path, ArchId::QwenMoE, &cfg_json, b"").unwrap();
        let emb_bytes = vec![0u8; 4 * cfg.ple_head_dim * 4];
        let key_bytes = vec![0u8; hc_hs * emb_dim * 4];
        let val_bytes = vec![0u8; hs * emb_dim * 4];
        wr.add_tensor(
            "per_layer_token_embd.weight",
            DType::F32,
            &[4, cfg.ple_head_dim as u64],
            &emb_bytes,
        )
        .unwrap();
        wr.add_tensor(
            "ple_key.weight",
            DType::F32,
            &[hc_hs as u64, emb_dim as u64],
            &key_bytes,
        )
        .unwrap();
        wr.add_tensor(
            "ple_value.weight",
            DType::F32,
            &[hs as u64, emb_dim as u64],
            &val_bytes,
        )
        .unwrap();
        wr.finish().unwrap();
    }
    let weights = WeightSource::open(&tmp_path).unwrap();
    let tok_json = r#"{"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":true},"model":{"type":"BPE","vocab":{"a":0},"merges":[]}}"#;
    let tok_bin = AegonTokenizer::compile_hf_json(tok_json.as_bytes()).unwrap();
    let tokenizer = AegonTokenizer::from_bytes(&tok_bin).unwrap();
    let model = Arc::new(Qwen4MoeHexagonModel {
        weights,
        cfg: cfg.clone(),
        tokenizer,
        rpc: Arc::clone(&sess.model.rpc),
        dsp_handle: 1,
        vtcm_bytes: 0,
        va_window_bytes: HEXAGON_MAX_MAPPED_RPCMEM_BYTES,
        dsp_lease: DspResourceLease::new(4, 8 * 1024 * 1024, false, false, true),
        slabs: Vec::new(),
        layer_descs: vec![Qwen4LayerDesc::default(); cfg.num_hidden_layers],
        expert_names: Vec::new(),
        max_expert_bytes: 0,
        ple_weights: (0..cfg.num_hidden_layers)
            .map(|l| {
                (l == 1).then(|| PleLayerWeights {
                    key_proj: "ple_key.weight".to_string(),
                    value_proj: "ple_value.weight".to_string(),
                    norm_key: vec![1.0f32; hc_hs],
                    norm_query: vec![1.0f32; hc_hs],
                    norm_conv: vec![1.0f32; hc_hs],
                    conv1d: vec![0.0f32; hc_hs * cfg.ple_conv_kernel],
                })
            })
            .collect(),
        output_hc_norm: Vec::new(),
        output_hc_down: String::new(),
        output_hc_up: String::new(),
        output_hc_ptr: std::ptr::null_mut(),
        output_hc_size: 0,
        output_hc_dsp_va: 0,
        output_hc_norm_off: 0,
        output_hc_down_qs_off: 0,
        output_hc_down_sc_off: 0,
        output_hc_up_qs_off: 0,
        output_hc_up_sc_off: 0,
        ple_dsp_ptr: std::ptr::null_mut(),
        ple_dsp_size: 0,
        ple_dsp_va: 0x1000_0000,
        ple_norm_key_off: 0,
        ple_key_qs_off: 0,
        ple_key_sc_off: 0,
        ple_val_qs_off: 0,
        ple_val_sc_off: 0,
        ple_val_out_off: 0,
        lm_head_name: String::new(),
        lm_head_ptr: std::ptr::null_mut(),
        lm_head_size: 0,
        lm_head_dsp_va: 0,
        lm_head_sc_off: 0,
        kv_format: KvFormat::F16,
        state_layout: sess.model.state_layout.clone(),
        state_total_bytes: sess.model.state_total_bytes,
        layer_snap_offs: Vec::new(),
        layer_dn_idx: vec![None; cfg.num_hidden_layers],
        snap_step_stride: 0,
        n_recurrent: 0,
        snap_input_row_bytes: 0,
        restore_entries: Vec::new(),
        can_batch_method16: false,
        inv_freq: Vec::new(),
        mem_at_load: None,
        aux_tap_tracker: AuxTapOwnerTracker::new(),
    });
    let pool = Arc::new(CpuPool::new(1));
    sess.ngram_worker = Some(NgramWorker::new(Arc::clone(&model), Arc::clone(&pool)).unwrap());
    sess.pool = pool;
    sess.model = model;
    sess.ple_dsp_on = true;
    sess.ple_state = Some(Qwen4MoePleState::new(cfg.ple_eos_token_id, 4, 1, hc_hs));
    assert!(sess.step_link.is_some());
    assert!(sess.model.ple_proj_desc().is_some());

    let mut ahead = sess.start_ngram_prep(&[0]);
    let preps = ahead.take().unwrap().unwrap();
    assert_eq!(preps.len(), 1);
    assert_eq!(preps[0].key_n.len(), hc_hs);
    assert_eq!(preps[0].val.len(), hs);
    assert!(preps[0].emb.is_empty());

    drop(sess);
    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn verify_batch_ple_dsp_matches_plain_steps_bit_exact() {
    use aegon_core::format::{AegonWriter, ArchId, DType};
    use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

    let (va, mut sess, _ctr, tmp_path_old) = make_tracking_step_link_session("ple_verify_eq");
    let _ = std::fs::remove_file(&tmp_path_old);
    let mut cfg = sess.model.cfg.clone();
    cfg.ple_layers = vec![1];
    cfg.ple_heads_per_ngram = 1;
    cfg.ple_head_dim = 32;
    cfg.ple_head_offsets = vec![0; 2];
    cfg.ple_head_vocab_sizes = vec![4; 2];
    let hs = cfg.hidden_size;
    let hc_hs = cfg.hc_hidden_size();
    let emb_dim = cfg.ple_embed_dim();
    let tokens = [0u32, 1u32, 2u32];

    let tmp_path = std::env::temp_dir().join(format!(
        "aegon_q4_ple_verify_eq_{}.aegon",
        std::process::id()
    ));
    {
        let cfg_json = cfg.to_json_bytes();
        let mut wr = AegonWriter::create(&tmp_path, ArchId::QwenMoE, &cfg_json, b"").unwrap();
        let mut emb = vec![0f32; 4 * cfg.ple_head_dim];
        for (i, v) in emb.iter_mut().enumerate() {
            *v = (i as f32) * 0.03125 - 1.0;
        }
        let emb_bytes: Vec<u8> = emb.iter().flat_map(|v| v.to_le_bytes()).collect();
        let key_bytes = vec![0u8; hc_hs * emb_dim * 4];
        let val_bytes = vec![0u8; hs * emb_dim * 4];
        wr.add_tensor(
            "per_layer_token_embd.weight",
            DType::F32,
            &[4, cfg.ple_head_dim as u64],
            &emb_bytes,
        )
        .unwrap();
        wr.add_tensor(
            "ple_key.weight",
            DType::F32,
            &[hc_hs as u64, emb_dim as u64],
            &key_bytes,
        )
        .unwrap();
        wr.add_tensor(
            "ple_value.weight",
            DType::F32,
            &[hs as u64, emb_dim as u64],
            &val_bytes,
        )
        .unwrap();
        wr.finish().unwrap();
    }

    let ple_buf_bytes = 4096usize;
    let ple_dsp_ptr = va.rpc.alloc_rpcmem(ple_buf_bytes).unwrap();
    unsafe { std::ptr::write_bytes(ple_dsp_ptr, 0, ple_buf_bytes) };
    let ple_fd = va.rpc.to_fd(ple_dsp_ptr).unwrap();
    let ple_dsp_va = va
        .rpc
        .map_static(ple_fd, ple_dsp_ptr as u64, ple_buf_bytes)
        .unwrap();

    let mem_size = size_of::<StepLinkMem>();
    let mem_ptr = va.rpc.alloc_rpcmem(mem_size).unwrap();
    unsafe { std::ptr::write_bytes(mem_ptr, 0, mem_size) };
    let mem_fd = va.rpc.to_fd(mem_ptr).unwrap();
    let mem_dsp_va = va.rpc.map_static(mem_fd, mem_ptr as u64, mem_size).unwrap();
    let mem_addr = mem_ptr as usize;
    let val_addr = ple_dsp_ptr as usize;
    let ple_calls = Arc::new(AtomicUsize::new(0));
    let ple_calls_c = Arc::clone(&ple_calls);
    let serve: crate::step_link::ServeFn = Box::new(move |[_va, mut last, _idle]| {
        let m = mem_addr as *mut u8;
        loop {
            // SAFETY: mailbox and ple_dsp_ptr remain mapped until `sess` and `model` drop.
            unsafe {
                let cmd_seq = &*(m as *const AtomicU32);
                let seq = cmd_seq.load(Ordering::Acquire);
                if seq == last {
                    std::thread::yield_now();
                    continue;
                }
                let method = *(m as *const u32).add(1);
                let done_seq = &*(m.add(1152) as *const AtomicU32);
                let rc_ptr = m.add(1156) as *mut i32;
                let stop = method == u32::MAX;
                if stop {
                    *rc_ptr = 0;
                } else if method == crate::step_link::STEP_LINK_PLE_PROJ {
                    ple_calls_c.fetch_add(1, Ordering::SeqCst);
                    let h_out = m.add(128) as *mut f32;
                    let mut sum = 0.0f32;
                    for i in 0..emb_dim {
                        sum += *h_out.add(i);
                    }
                    for i in 0..hc_hs {
                        *h_out.add(i) = sum + (i as f32) * 0.25;
                    }
                    let v_out = val_addr as *mut f32;
                    for i in 0..hs {
                        *v_out.add(i) = sum * 0.5 - (i as f32) * 0.125;
                    }
                    *rc_ptr = 0;
                } else {
                    *rc_ptr = -99;
                }
                last = seq;
                done_seq.store(seq, Ordering::Release);
                if stop {
                    return Ok(());
                }
            }
        }
    });
    // SAFETY: `mem_ptr` points to a mapped `StepLinkMem` freed only after `drop(sess)`.
    let step_link = unsafe { StepLink::new(mem_ptr.cast::<StepLinkMem>(), mem_dsp_va as u32, serve) }.unwrap();

    let weights = WeightSource::open(&tmp_path).unwrap();
    let tok_json = r#"{"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":true},"model":{"type":"BPE","vocab":{"a":0},"merges":[]}}"#;
    let tok_bin = AegonTokenizer::compile_hf_json(tok_json.as_bytes()).unwrap();
    let tokenizer = AegonTokenizer::from_bytes(&tok_bin).unwrap();
    let model = Arc::new(Qwen4MoeHexagonModel {
        weights,
        cfg: cfg.clone(),
        tokenizer,
        rpc: Arc::clone(&sess.model.rpc),
        dsp_handle: 1,
        vtcm_bytes: 0,
        va_window_bytes: HEXAGON_MAX_MAPPED_RPCMEM_BYTES,
        dsp_lease: DspResourceLease::new(4, 8 * 1024 * 1024, false, false, true),
        slabs: Vec::new(),
        layer_descs: vec![Qwen4LayerDesc::default(); cfg.num_hidden_layers],
        expert_names: Vec::new(),
        max_expert_bytes: 0,
        ple_weights: (0..cfg.num_hidden_layers)
            .map(|l| {
                (l == 1).then(|| PleLayerWeights {
                    key_proj: "ple_key.weight".to_string(),
                    value_proj: "ple_value.weight".to_string(),
                    norm_key: vec![1.0f32; hc_hs],
                    norm_query: vec![1.0f32; hc_hs],
                    norm_conv: vec![1.0f32; hc_hs],
                    conv1d: vec![0.0f32; hc_hs * cfg.ple_conv_kernel],
                })
            })
            .collect(),
        output_hc_norm: Vec::new(),
        output_hc_down: String::new(),
        output_hc_up: String::new(),
        output_hc_ptr: std::ptr::null_mut(),
        output_hc_size: 0,
        output_hc_dsp_va: 0,
        output_hc_norm_off: 0,
        output_hc_down_qs_off: 0,
        output_hc_down_sc_off: 0,
        output_hc_up_qs_off: 0,
        output_hc_up_sc_off: 0,
        ple_dsp_ptr,
        ple_dsp_size: ple_buf_bytes,
        ple_dsp_va,
        ple_norm_key_off: 0,
        ple_key_qs_off: 0,
        ple_key_sc_off: 0,
        ple_val_qs_off: 0,
        ple_val_sc_off: 0,
        ple_val_out_off: 0,
        lm_head_name: String::new(),
        lm_head_ptr: std::ptr::null_mut(),
        lm_head_size: 0,
        lm_head_dsp_va: 0,
        lm_head_sc_off: 0,
        kv_format: KvFormat::F16,
        state_layout: sess.model.state_layout.clone(),
        state_total_bytes: sess.model.state_total_bytes,
        layer_snap_offs: Vec::new(),
        layer_dn_idx: vec![None; cfg.num_hidden_layers],
        snap_step_stride: 0,
        n_recurrent: 0,
        snap_input_row_bytes: 0,
        restore_entries: Vec::new(),
        can_batch_method16: false,
        inv_freq: Vec::new(),
        mem_at_load: None,
        aux_tap_tracker: AuxTapOwnerTracker::new(),
    });
    let pool = Arc::new(CpuPool::new(1));
    sess.ngram_worker = Some(NgramWorker::new(Arc::clone(&model), Arc::clone(&pool)).unwrap());
    sess.pool = pool;
    sess.model = Arc::clone(&model);
    sess.step_link = Some(step_link);
    sess.ple_dsp_on = true;
    sess.ple_state = Some(Qwen4MoePleState::new(cfg.ple_eos_token_id, 4, 1, hc_hs));

    let verify_preps = sess
        .prepare_ple_dsp_for_verify(&model, &tokens)
        .unwrap()
        .expect("verify batch must use DSP PLE projection when enabled");
    assert_eq!(verify_preps.len(), tokens.len());
    assert_eq!(ple_calls.load(Ordering::SeqCst), tokens.len());

    let mut prev = [cfg.ple_eos_token_id; 2];
    for (i, &tok) in tokens.iter().enumerate() {
        sess.ple_state.as_mut().unwrap().prev_tokens = prev;
        let mut ahead = sess.start_ngram_prep_ex(&[tok], true);
        let mut p = ahead.take().unwrap().unwrap();
        let emb = std::mem::take(&mut p[0].emb);
        let plain = sess.run_ple_proj_dsp(&emb).unwrap();
        assert_eq!(verify_preps[i].key_n.len(), plain.key_n.len());
        assert_eq!(verify_preps[i].val.len(), plain.val.len());
        for (a, b) in verify_preps[i].key_n.iter().zip(plain.key_n.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in verify_preps[i].val.iter().zip(plain.val.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        prev = next_prev_tokens(&cfg, tok, prev);
    }

    sess.ple_dsp_on = false;
    assert!(sess.prepare_ple_dsp_for_verify(&model, &tokens).unwrap().is_none());

    drop(sess);
    drop(model);
    va.rpc.unmap_static(mem_dsp_va, mem_size);
    va.rpc.free_rpcmem(mem_ptr);
    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn budget_counts_output_hc_buffer_matching_model() {
    use aegon_core::format::{AegonWriter, ArchId, DType};
    use aegon_core::quant::q4_g32_total_bytes;

    let mut cfg = sample_qwen4_35b_cfg();
    cfg.num_hidden_layers = 1;
    cfg.num_experts = 4;
    cfg.num_experts_per_tok = 2;
    cfg.recurrent_layers = vec![false];
    cfg.ple_layers = Vec::new();
    let hs = cfg.hidden_size;
    let hc = cfg.hc_count;
    let hc_hs = cfg.hc_hidden_size();
    let lr = cfg.hc_lowrank;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let sh_inter = cfg.shared_expert_intermediate_size;
    let inter = cfg.moe_intermediate_size;

    let write_pack = |path: &std::path::Path, ohc_dt: DType, ohc_had: u32| {
        let mut wr = AegonWriter::create(path, ArchId::QwenMoE, &cfg.to_json_bytes(), b"").unwrap();
        let f32_zeros = |n: usize| vec![0u8; n * 4];
        let q4_zeros = |r: usize, c: usize| vec![0u8; q4_g32_total_bytes(r, c)];
        let ohc_down_bytes = match ohc_dt {
            DType::Q4G32 => q4_zeros(lr, hc_hs),
            DType::Q3G32 => vec![0u8; aegon_core::quant::q3_g32_total_bytes(lr, hc_hs)],
            DType::Q2G64 => vec![0u8; aegon_core::quant::q2_g64_total_bytes(lr, hc_hs)],
            _ => unreachable!(),
        };
        let rec = ExpertDType::Q2G64.record_bytes(hs, inter);

        let p = "blk.0";
        wr.add_tensor_with_flags(&format!("{p}.hc_attn_norm.weight"), DType::F32, &[hc_hs as u64], 0, &f32_zeros(hc_hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.hc_attn_down_inject.weight"), DType::Q4G32, &[(lr + hc) as u64, hc_hs as u64], 0, &q4_zeros(lr + hc, hc_hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.hc_attn_up.weight"), DType::Q4G32, &[hc_hs as u64, lr as u64], 0, &q4_zeros(hc_hs, lr)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.attn_q_norm.weight"), DType::F32, &[cfg.head_dim as u64], 0, &f32_zeros(cfg.head_dim)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.attn_k_norm.weight"), DType::F32, &[cfg.head_dim as u64], 0, &f32_zeros(cfg.head_dim)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.attn_q.weight"), DType::Q4G32, &[(q_dim * 2) as u64, hs as u64], 0, &q4_zeros(q_dim * 2, hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.attn_k.weight"), DType::Q4G32, &[kv_dim as u64, hs as u64], 0, &q4_zeros(kv_dim, hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.attn_v.weight"), DType::Q4G32, &[kv_dim as u64, hs as u64], 0, &q4_zeros(kv_dim, hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.attn_output.weight"), DType::Q4G32, &[hs as u64, q_dim as u64], 0, &q4_zeros(hs, q_dim)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.hc_ffn_norm.weight"), DType::F32, &[hc_hs as u64], 0, &f32_zeros(hc_hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.hc_ffn_down_inject.weight"), DType::Q4G32, &[(lr + hc) as u64, hc_hs as u64], 0, &q4_zeros(lr + hc, hc_hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.hc_ffn_up.weight"), DType::Q4G32, &[hc_hs as u64, lr as u64], 0, &q4_zeros(hc_hs, lr)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ffn_gate_inp.weight"), DType::F32, &[cfg.num_experts as u64, hs as u64], 0, &f32_zeros(cfg.num_experts * hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ffn_gate_inp_shexp.weight"), DType::F32, &[hs as u64], 0, &f32_zeros(hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ffn_gate_shexp.weight"), DType::Q4G32, &[sh_inter as u64, hs as u64], 0, &q4_zeros(sh_inter, hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ffn_up_shexp.weight"), DType::Q4G32, &[sh_inter as u64, hs as u64], 0, &q4_zeros(sh_inter, hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ffn_down_shexp.weight"), DType::Q4G32, &[hs as u64, sh_inter as u64], 0, &q4_zeros(hs, sh_inter)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.exps_q2g64"), DType::Q2G64, &[4, rec as u64], 0, &vec![0u8; 4 * rec]).unwrap();
        wr.add_tensor_with_flags("output_hc_norm.weight", DType::F32, &[hc_hs as u64], 0, &f32_zeros(hc_hs)).unwrap();
        wr.add_tensor_with_flags("output_hc_down.weight", ohc_dt, &[lr as u64, hc_hs as u64], ohc_had, &ohc_down_bytes).unwrap();
        wr.add_tensor_with_flags("output_hc_up.weight", DType::Q4G32, &[hc_hs as u64, lr as u64], 0, &q4_zeros(hc_hs, lr)).unwrap();
        wr.add_tensor_with_flags("output.weight", DType::Q4G32, &[cfg.vocab_size as u64, hs as u64], 0, &q4_zeros(cfg.vocab_size, hs)).unwrap();
        wr.finish().unwrap();
    };

    let p_on = std::env::temp_dir().join(format!("aegon_ohc_on_{}.aegon", std::process::id()));
    let p_rot = std::env::temp_dir().join(format!("aegon_ohc_rot_{}.aegon", std::process::id()));
    let p_q3_rot = std::env::temp_dir().join(format!("aegon_ohc_q3_rot_{}.aegon", std::process::id()));
    let p_off = std::env::temp_dir().join(format!("aegon_ohc_off_{}.aegon", std::process::id()));
    write_pack(&p_on, DType::Q4G32, 0);
    write_pack(&p_rot, DType::Q4G32, 6);
    write_pack(&p_q3_rot, DType::Q3G32, 6);
    write_pack(&p_off, DType::Q2G64, 0);
    let w_on = aegon_core::weights::WeightSource::open(&p_on).unwrap();
    let w_rot = aegon_core::weights::WeightSource::open(&p_rot).unwrap();
    let w_q3_rot = aegon_core::weights::WeightSource::open(&p_q3_rot).unwrap();
    let w_off = aegon_core::weights::WeightSource::open(&p_off).unwrap();
    let wb_on = qwen4_moe_static_weight_breakdown(&w_on, &cfg).unwrap();
    let wb_rot = qwen4_moe_static_weight_breakdown(&w_rot, &cfg).unwrap();
    let wb_q3_rot = qwen4_moe_static_weight_breakdown(&w_q3_rot, &cfg).unwrap();
    let wb_off = qwen4_moe_static_weight_breakdown(&w_off, &cfg).unwrap();

    let norm_b = (hc_hs * 4) as u64;
    let down_b = w_on.q4_soa_size_bytes("output_hc_down.weight").unwrap() as u64;
    let up_b = w_on.q4_soa_size_bytes("output_hc_up.weight").unwrap() as u64;
    let expected = align_up(
        align_up(align_up(norm_b, DATA_ALIGN) + down_b, DATA_ALIGN) + up_b,
        4096,
    );
    assert_eq!(expected, 2_392_064);
    assert_eq!(wb_on.trunk_plus_lm_bytes - wb_off.trunk_plus_lm_bytes, expected);
    assert_eq!(wb_rot.trunk_plus_lm_bytes - wb_off.trunk_plus_lm_bytes, expected);
    assert_eq!(wb_q3_rot.trunk_plus_lm_bytes - wb_off.trunk_plus_lm_bytes, expected);
    assert_eq!(wb_on.output_hc_bytes, expected);
    assert_eq!(wb_rot.output_hc_bytes, expected);
    assert_eq!(wb_q3_rot.output_hc_bytes, expected);
    assert_eq!(wb_off.output_hc_bytes, 0);

    let _ = std::fs::remove_file(&p_on);
    let _ = std::fs::remove_file(&p_rot);
    let _ = std::fs::remove_file(&p_q3_rot);
    let _ = std::fs::remove_file(&p_off);
}

#[test]
fn budget_counts_ple_dsp_buffer_matching_model() {
    use aegon_core::format::{AegonWriter, ArchId, DType};
    use aegon_core::quant::q4_g32_total_bytes;

    let mut cfg = sample_qwen4_35b_cfg();
    cfg.num_hidden_layers = 1;
    cfg.num_experts = 4;
    cfg.num_experts_per_tok = 2;
    cfg.recurrent_layers = vec![false];
    cfg.ple_layers = vec![0];
    cfg.ple_heads_per_ngram = 4;
    cfg.ple_head_dim = 64;
    cfg.ple_head_offsets = vec![0; 8];
    cfg.ple_head_vocab_sizes = vec![16; 8];
    let hs = cfg.hidden_size;
    let hc = cfg.hc_count;
    let hc_hs = cfg.hc_hidden_size();
    let lr = cfg.hc_lowrank;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let sh_inter = cfg.shared_expert_intermediate_size;
    let inter = cfg.moe_intermediate_size;
    let emb_dim = cfg.ple_embed_dim();

    let write_pack = |path: &std::path::Path, ple_had: u32| {
        let mut wr = AegonWriter::create(path, ArchId::QwenMoE, &cfg.to_json_bytes(), b"").unwrap();
        let f32_zeros = |n: usize| vec![0u8; n * 4];
        let q4_zeros = |r: usize, c: usize| vec![0u8; q4_g32_total_bytes(r, c)];
        let rec = ExpertDType::Q2G64.record_bytes(hs, inter);

        let p = "blk.0";
        wr.add_tensor_with_flags(&format!("{p}.hc_attn_norm.weight"), DType::F32, &[hc_hs as u64], 0, &f32_zeros(hc_hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.hc_attn_down_inject.weight"), DType::Q4G32, &[(lr + hc) as u64, hc_hs as u64], 0, &q4_zeros(lr + hc, hc_hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.hc_attn_up.weight"), DType::Q4G32, &[hc_hs as u64, lr as u64], 0, &q4_zeros(hc_hs, lr)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.attn_q_norm.weight"), DType::F32, &[cfg.head_dim as u64], 0, &f32_zeros(cfg.head_dim)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.attn_k_norm.weight"), DType::F32, &[cfg.head_dim as u64], 0, &f32_zeros(cfg.head_dim)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.attn_q.weight"), DType::Q4G32, &[(q_dim * 2) as u64, hs as u64], 0, &q4_zeros(q_dim * 2, hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.attn_k.weight"), DType::Q4G32, &[kv_dim as u64, hs as u64], 0, &q4_zeros(kv_dim, hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.attn_v.weight"), DType::Q4G32, &[kv_dim as u64, hs as u64], 0, &q4_zeros(kv_dim, hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.attn_output.weight"), DType::Q4G32, &[hs as u64, q_dim as u64], 0, &q4_zeros(hs, q_dim)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.hc_ffn_norm.weight"), DType::F32, &[hc_hs as u64], 0, &f32_zeros(hc_hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.hc_ffn_down_inject.weight"), DType::Q4G32, &[(lr + hc) as u64, hc_hs as u64], 0, &q4_zeros(lr + hc, hc_hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.hc_ffn_up.weight"), DType::Q4G32, &[hc_hs as u64, lr as u64], 0, &q4_zeros(hc_hs, lr)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ffn_gate_inp.weight"), DType::F32, &[cfg.num_experts as u64, hs as u64], 0, &f32_zeros(cfg.num_experts * hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ffn_gate_inp_shexp.weight"), DType::F32, &[hs as u64], 0, &f32_zeros(hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ffn_gate_shexp.weight"), DType::Q4G32, &[sh_inter as u64, hs as u64], 0, &q4_zeros(sh_inter, hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ffn_up_shexp.weight"), DType::Q4G32, &[sh_inter as u64, hs as u64], 0, &q4_zeros(sh_inter, hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ffn_down_shexp.weight"), DType::Q4G32, &[hs as u64, sh_inter as u64], 0, &q4_zeros(hs, sh_inter)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.exps_q2g64"), DType::Q2G64, &[4, rec as u64], 0, &vec![0u8; 4 * rec]).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ple_norm_key.weight"), DType::F32, &[hc_hs as u64], 0, &f32_zeros(hc_hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ple_key.weight"), DType::Q4G32, &[hc_hs as u64, emb_dim as u64], ple_had, &q4_zeros(hc_hs, emb_dim)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ple_value.weight"), DType::Q4G32, &[hs as u64, emb_dim as u64], 0, &q4_zeros(hs, emb_dim)).unwrap();
        wr.add_tensor_with_flags("output.weight", DType::Q4G32, &[cfg.vocab_size as u64, hs as u64], 0, &q4_zeros(cfg.vocab_size, hs)).unwrap();
        wr.finish().unwrap();
    };

    let p_on = std::env::temp_dir().join(format!("aegon_q4_budget_ple_on_{}.aegon", std::process::id()));
    let p_off = std::env::temp_dir().join(format!("aegon_q4_budget_ple_off_{}.aegon", std::process::id()));
    write_pack(&p_on, 0);
    write_pack(&p_off, 6);
    let w_on = aegon_core::weights::WeightSource::open(&p_on).unwrap();
    let w_off = aegon_core::weights::WeightSource::open(&p_off).unwrap();
    let wb_on = qwen4_moe_static_weight_breakdown(&w_on, &cfg).unwrap();
    let wb_off = qwen4_moe_static_weight_breakdown(&w_off, &cfg).unwrap();

    let nk_b = (hc_hs * 4) as u64;
    let k_b = w_on.q4_soa_size_bytes("blk.0.ple_key.weight").unwrap() as u64;
    let v_b = w_on.q4_soa_size_bytes("blk.0.ple_value.weight").unwrap() as u64;
    let expected = align_up(
        align_up(
            align_up(align_up(nk_b, DATA_ALIGN) + k_b, DATA_ALIGN) + v_b,
            DATA_ALIGN,
        ) + (hs * 4) as u64,
        4096,
    );
    assert_eq!(wb_on.ple_dsp_bytes, expected);
    assert_eq!(wb_off.ple_dsp_bytes, 0);
    assert_eq!(wb_on.trunk_plus_lm_bytes - wb_off.trunk_plus_lm_bytes, expected);

    let _ = std::fs::remove_file(&p_on);
    let _ = std::fs::remove_file(&p_off);
}

#[test]
fn choose_prefill_batch_from_inspect_layer_experts_q2g64_and_striped() {
    use aegon_core::format::{AegonWriter, ArchId, DType};

    let cfg = sample_qwen4_35b_cfg();
    let hs = cfg.hidden_size;
    let inter = cfg.moe_intermediate_size;
    let rec = ExpertDType::Q2G64.record_bytes(hs, inter);
    let path = std::env::temp_dir().join(format!(
        "aegon_prefill_b_inspect_q2g64_{}.aegon",
        std::process::id()
    ));
    let mut one_cfg = cfg.clone();
    one_cfg.num_hidden_layers = 1;
    one_cfg.num_experts = 4;
    one_cfg.num_experts_per_tok = 2;
    let mut wr = AegonWriter::create(&path, ArchId::QwenMoE, &one_cfg.to_json_bytes(), b"").unwrap();
    wr.add_tensor_with_flags(
        "blk.0.exps_q2g64",
        DType::Q2G64,
        &[4, rec as u64],
        0,
        &vec![0u8; 4 * rec],
    )
    .unwrap();
    wr.finish().unwrap();
    let weights = aegon_core::weights::WeightSource::open(&path).unwrap();
    let en = inspect_layer_experts(&weights, &one_cfg, 0).unwrap();
    let _ = std::fs::remove_file(&path);

    assert_eq!(en.exp_fmt, Q4_EXP_MODE_AEGON_Q2G64);
    assert_eq!(en.down_fmt, Q4_EXP_MODE_AEGON_Q2G64);
    assert!(en.stripe_spec().exp_fmt != 0);
    assert!(!is_expert_striped(en.stripe_spec()));

    let layers = [en];
    assert_eq!(
        choose_prefill_batch(&cfg, &layers, false, None, 2800, None),
        PrefillBatchChoice { used: 128, requested: 128 }
    );
    assert_eq!(
        choose_prefill_batch(&cfg, &layers, false, None, 2800, Some(64)),
        PrefillBatchChoice { used: 64, requested: 64 }
    );
    assert_eq!(
        choose_prefill_batch(&cfg, &layers, false, None, 2800, Some(128)),
        PrefillBatchChoice { used: 128, requested: 128 }
    );
    assert_eq!(
        choose_prefill_batch(&cfg, &layers, true, None, 2800, Some(128)),
        PrefillBatchChoice { used: 32, requested: 128 }
    );

    let mut mcpm = cfg.clone();
    mcpm.hc_count = 1;
    assert_eq!(
        choose_prefill_batch(&mcpm, &layers, false, None, 2800, Some(128)),
        PrefillBatchChoice { used: 32, requested: 128 }
    );

    let mk_fmt = |exp_fmt: u32, down_fmt: u32| ExpertNames {
        is_aegon_q2g32: exp_fmt == Q4_EXP_MODE_AEGON_Q2G32,
        is_aegon_q2g64: exp_fmt == Q4_EXP_MODE_AEGON_Q2G64,
        is_aegon_3d: false,
        is_fitq: false,
        fitq_shared_gu_in: false,
        fitq_payload_bytes: None,
        aegon_homo_dtype: match exp_fmt {
            Q4_EXP_MODE_AEGON_Q2G32 => Some(ExpertDType::Q2G32),
            Q4_EXP_MODE_AEGON_Q2G64 => Some(ExpertDType::Q2G64),
            Q4_EXP_MODE_AEGON_Q3G32 => Some(ExpertDType::Q3G32),
            _ => None,
        },
        aegon_mixed_dtypes: (exp_fmt == Q4_EXP_MODE_AEGON_MIXED)
            .then(|| vec![ExpertDType::Q2G64; 4]),
        exp_fmt,
        down_fmt,
        hs,
        inter,
        exps_had_log2: 0,
        gate: String::new(),
        up: String::new(),
        down: String::new(),
        gate_is_q4k: false,
        up_is_q4k: false,
        down_is_q4k: false,
        gate_bytes: 0,
        up_bytes: 0,
        down_bytes: 0,
    };

    for (ef, df) in [
        (EXP_FMT_Q4_STRIPE, EXP_FMT_Q4_STRIPE),
        (EXP_FMT_Q3_STRIPE, EXP_FMT_Q3_STRIPE),
        (EXP_FMT_Q3_STRIPE, EXP_FMT_Q4_STRIPE),
        (EXP_FMT_Q4_STRIPE, Q4_EXP_MODE_AEGON_Q2G64),
        (Q4_EXP_MODE_AEGON_Q2G64, EXP_FMT_Q4_STRIPE),
        (Q4_EXP_MODE_AEGON_Q2G64, EXP_FMT_Q3_STRIPE),
        (0, 0),
    ] {
        let striped = [mk_fmt(ef, df)];
        assert_eq!(
            choose_prefill_batch(&cfg, &striped, false, None, 2800, Some(128)),
            PrefillBatchChoice { used: 32, requested: 128 },
            "expected cap 32 for exp_fmt={ef} down_fmt={df}"
        );
    }

    for fmt in [
        Q4_EXP_MODE_AEGON_Q2G32,
        Q4_EXP_MODE_AEGON_Q2G64,
        Q4_EXP_MODE_AEGON_Q3G32,
    ] {
        let ok = [mk_fmt(fmt, fmt)];
        assert_eq!(
            choose_prefill_batch(&cfg, &ok, false, None, 2800, None),
            PrefillBatchChoice { used: 128, requested: 128 },
            "expected 128 for homogeneous fmt={fmt}"
        );
    }

    let mixed = [mk_fmt(Q4_EXP_MODE_AEGON_MIXED, Q4_EXP_MODE_AEGON_MIXED)];
    let mc = choose_prefill_batch(&cfg, &mixed, false, None, 2800, Some(128));
    assert_eq!(mc.used, 128);
    assert_eq!(mc.requested, 128);
}

#[test]
fn format_prefill_b_shows_asked_when_lower() {
    assert_eq!(format_prefill_b(32, 128), "B=32 (asked 128)");
    assert_eq!(format_prefill_b(64, 128), "B=64 (asked 128)");
    assert_eq!(format_prefill_b(128, 128), "B=128");
    assert_eq!(format_prefill_b(32, 32), "B=32");
    assert_eq!(format_prefill_b(31, 64), "B=31 (asked 64)");
}

fn fill_rng_f32_bytes(state: &mut u64, n: usize, scale: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 4);
    for _ in 0..n {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((*state >> 40) as u32) as f32 / (1u32 << 24) as f32;
        out.extend_from_slice(&((u * 2.0 - 1.0) * scale).to_le_bytes());
    }
    out
}

fn fill_rng_q4_g32(state: &mut u64, rows: usize, cols: usize) -> Vec<u8> {
    use aegon_core::quant::q4_g32_total_bytes;

    let mut out = vec![0u8; q4_g32_total_bytes(rows, cols)];
    let sc_off = q4_g32_scales_offset(rows, cols);
    for b in &mut out[..rows * (cols / 2)] {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        *b = (*state >> 56) as u8;
    }
    let n_sc = rows * (cols / 32);
    for i in 0..n_sc {
        let off = sc_off + i * 2;
        out[off..off + 2].copy_from_slice(&0x2400u16.to_le_bytes());
    }
    out
}

fn fill_rng_q2_g64_exp(state: &mut u64, hs: usize, inter: usize) -> Vec<u8> {
    let g_bytes = aegon_core::quant::q2_g64_total_bytes(inter, hs);
    let d_bytes = aegon_core::quant::q2_g64_total_bytes(hs, inter);
    let g_sc_off = align_up((inter * (hs / 4)) as u64, 128) as usize;
    let d_sc_off = align_up((hs * (inter / 4)) as u64, 128) as usize;
    let mut rec = vec![0u8; g_bytes * 2 + d_bytes];
    for (base, rows, cols, sc_off) in [
        (0, inter, hs, g_sc_off),
        (g_bytes, inter, hs, g_sc_off),
        (g_bytes * 2, hs, inter, d_sc_off),
    ] {
        for b in &mut rec[base..base + rows * (cols / 4)] {
            *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (*state >> 56) as u8;
        }
        let n_sc = rows * (cols / 64);
        for i in 0..n_sc {
            let off = base + sc_off + i * 2;
            rec[off..off + 2].copy_from_slice(&0x2400u16.to_le_bytes());
        }
    }
    rec
}

fn write_e2e_q2g64_prefill_pack(path: &std::path::Path, cfg: &Qwen4MoeConfig) {
    use aegon_core::format::{AegonWriter, ArchId, DType};

    let hs = cfg.hidden_size;
    let hc = cfg.hc_count;
    let hc_hs = cfg.hc_hidden_size();
    let lr = cfg.hc_lowrank;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let qkv_dim = cfg.ssm_qkv_dim();
    let inner = cfg.ssm_inner_size;
    let sh_inter = cfg.shared_expert_intermediate_size;
    let inter = cfg.moe_intermediate_size;
    let tok_json = r#"{"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":true},"model":{"type":"BPE","vocab":{"a":0},"merges":[]}}"#;
    let tok_bin = AegonTokenizer::compile_hf_json(tok_json.as_bytes()).unwrap();
    let mut wr = AegonWriter::create(path, ArchId::QwenMoE, &cfg.to_json_bytes(), &tok_bin).unwrap();
    let mut rng = 0x1234_5678_9abc_def0u64;

    wr.add_tensor_with_flags(
        "token_embd.weight",
        DType::F32,
        &[cfg.vocab_size as u64, hs as u64],
        0,
        &fill_rng_f32_bytes(&mut rng, cfg.vocab_size * hs, 0.25),
    )
    .unwrap();

    for l in 0..cfg.num_hidden_layers {
        let p = format!("blk.{l}");
        let ones_f32 = |n: usize| -> Vec<u8> {
            let mut v = Vec::with_capacity(n * 4);
            for _ in 0..n {
                v.extend_from_slice(&1.0f32.to_le_bytes());
            }
            v
        };
        wr.add_tensor_with_flags(&format!("{p}.hc_attn_norm.weight"), DType::F32, &[hc_hs as u64], 0, &ones_f32(hc_hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.hc_attn_down_inject.weight"), DType::Q4G32, &[(lr + hc) as u64, hc_hs as u64], 0, &fill_rng_q4_g32(&mut rng, lr + hc, hc_hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.hc_attn_up.weight"), DType::Q4G32, &[hc_hs as u64, lr as u64], 0, &fill_rng_q4_g32(&mut rng, hc_hs, lr)).unwrap();

        if cfg.is_recurrent(l) {
            wr.add_tensor_with_flags(&format!("{p}.attn_qkv_gate.weight"), DType::Q4G32, &[(qkv_dim + inner) as u64, hs as u64], 0, &fill_rng_q4_g32(&mut rng, qkv_dim + inner, hs)).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.ssm_beta_alpha.weight"), DType::F32, &[(2 * cfg.ssm_num_v_heads) as u64, hs as u64], 0, &fill_rng_f32_bytes(&mut rng, 2 * cfg.ssm_num_v_heads * hs, 0.1)).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.ssm_out.weight"), DType::Q4G32, &[hs as u64, inner as u64], 0, &fill_rng_q4_g32(&mut rng, hs, inner)).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.ssm_conv1d.weight"), DType::F32, &[qkv_dim as u64, cfg.ssm_conv_kernel as u64], 0, &fill_rng_f32_bytes(&mut rng, qkv_dim * cfg.ssm_conv_kernel, 0.25)).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.ssm_a"), DType::F32, &[cfg.ssm_num_v_heads as u64], 0, &fill_rng_f32_bytes(&mut rng, cfg.ssm_num_v_heads, 0.1)).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.ssm_dt.bias"), DType::F32, &[cfg.ssm_num_v_heads as u64], 0, &fill_rng_f32_bytes(&mut rng, cfg.ssm_num_v_heads, 0.1)).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.ssm_norm.weight"), DType::F32, &[cfg.ssm_v_head_dim() as u64], 0, &ones_f32(cfg.ssm_v_head_dim())).unwrap();
        } else {
            wr.add_tensor_with_flags(&format!("{p}.attn_q_norm.weight"), DType::F32, &[cfg.head_dim as u64], 0, &ones_f32(cfg.head_dim)).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.attn_k_norm.weight"), DType::F32, &[cfg.head_dim as u64], 0, &ones_f32(cfg.head_dim)).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.attn_q.weight"), DType::Q4G32, &[(q_dim * 2) as u64, hs as u64], 0, &fill_rng_q4_g32(&mut rng, q_dim * 2, hs)).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.attn_k.weight"), DType::Q4G32, &[kv_dim as u64, hs as u64], 0, &fill_rng_q4_g32(&mut rng, kv_dim, hs)).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.attn_v.weight"), DType::Q4G32, &[kv_dim as u64, hs as u64], 0, &fill_rng_q4_g32(&mut rng, kv_dim, hs)).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.attn_output.weight"), DType::Q4G32, &[hs as u64, q_dim as u64], 0, &fill_rng_q4_g32(&mut rng, hs, q_dim)).unwrap();
        }

        wr.add_tensor_with_flags(&format!("{p}.hc_ffn_norm.weight"), DType::F32, &[hc_hs as u64], 0, &ones_f32(hc_hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.hc_ffn_down_inject.weight"), DType::Q4G32, &[(lr + hc) as u64, hc_hs as u64], 0, &fill_rng_q4_g32(&mut rng, lr + hc, hc_hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.hc_ffn_up.weight"), DType::Q4G32, &[hc_hs as u64, lr as u64], 0, &fill_rng_q4_g32(&mut rng, hc_hs, lr)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ffn_gate_inp.weight"), DType::F32, &[cfg.num_experts as u64, hs as u64], 0, &fill_rng_f32_bytes(&mut rng, cfg.num_experts * hs, 0.2)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ffn_gate_inp_shexp.weight"), DType::F32, &[hs as u64], 0, &fill_rng_f32_bytes(&mut rng, hs, 0.2)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ffn_gate_shexp.weight"), DType::Q4G32, &[sh_inter as u64, hs as u64], 0, &fill_rng_q4_g32(&mut rng, sh_inter, hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ffn_up_shexp.weight"), DType::Q4G32, &[sh_inter as u64, hs as u64], 0, &fill_rng_q4_g32(&mut rng, sh_inter, hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ffn_down_shexp.weight"), DType::Q4G32, &[hs as u64, sh_inter as u64], 0, &fill_rng_q4_g32(&mut rng, hs, sh_inter)).unwrap();

        let rec_bytes = ExpertDType::Q2G64.record_bytes(hs, inter);
        let mut exps = Vec::with_capacity(cfg.num_experts * rec_bytes);
        for _ in 0..cfg.num_experts {
            let mut rec = fill_rng_q2_g64_exp(&mut rng, hs, inter);
            assert_eq!(rec.len(), rec_bytes);
            exps.append(&mut rec);
        }
        wr.add_tensor_with_flags(&format!("{p}.exps_q2g64"), DType::Q2G64, &[cfg.num_experts as u64, rec_bytes as u64], 0, &exps).unwrap();
    }

    let ones_hc = vec![1.0f32; hc_hs];
    let ones_hc_b: Vec<u8> = ones_hc.iter().flat_map(|v| v.to_le_bytes()).collect();
    wr.add_tensor_with_flags("output_hc_norm.weight", DType::F32, &[hc_hs as u64], 0, &ones_hc_b).unwrap();
    wr.add_tensor_with_flags("output_hc_down.weight", DType::Q4G32, &[lr as u64, hc_hs as u64], 0, &fill_rng_q4_g32(&mut rng, lr, hc_hs)).unwrap();
    wr.add_tensor_with_flags("output_hc_up.weight", DType::Q4G32, &[hc_hs as u64, lr as u64], 0, &fill_rng_q4_g32(&mut rng, hc_hs, lr)).unwrap();
    wr.add_tensor_with_flags("output.weight", DType::Q4G32, &[cfg.vocab_size as u64, hs as u64], 0, &fill_rng_q4_g32(&mut rng, cfg.vocab_size, hs)).unwrap();
    wr.finish().unwrap();
}

#[test]
fn q2g64_session_prefill_gt_128_uses_b128_and_matches_b32_bit_exact() {
    if std::env::var("AEGON_TEST_Q2G64_E2E_CHILD").is_ok() {
        let model_path = std::env::var("AEGON_TEST_Q2G64_MODEL").unwrap();
        let dsp_dir = std::env::var("AEGON_TEST_Q2G64_DSP_DIR").unwrap();
        let logits_path = std::env::var("AEGON_TEST_Q2G64_LOGITS").unwrap();
        let stats_path = std::env::var("AEGON_TEST_Q2G64_STATS").unwrap();
        let _ = std::fs::remove_file(&stats_path);
        let ws = WeightSource::open(std::path::Path::new(&model_path)).unwrap();
        let model = Arc::new(Qwen4MoeHexagonModel::load(ws, &dsp_dir, 256).unwrap());
        let mut sess = Qwen4MoeHexagonSession::new(model, 256, 2).unwrap();
        sess.profile = true;
        let prompt: Vec<u32> = (0u32..136u32).map(|i| i % 64).collect();
        sess.prefill_tokens(&prompt).unwrap();
        assert!(sess.logits_valid);
        assert!(sess.logits.iter().all(|v| v.is_finite()));
        assert!(sess.logits.iter().any(|&v| v != 0.0));
        let mut bytes = Vec::with_capacity(sess.logits.len() * 4);
        for &v in &sess.logits {
            bytes.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        std::fs::write(&logits_path, &bytes).unwrap();
        return;
    }

    let tmp_dir = std::env::temp_dir().join(format!("aegon_q2g64_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dsp_dir = manifest_dir.join("../../dsp/aegon_dsp");
    let shim_c = tmp_dir.join("cdsprpc_shim.c");
    let shim_so = tmp_dir.join("libcdsprpc.so");
    let shim_src = r#"
#define _GNU_SOURCE
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include "aegon_dsp_skel.c"

static pthread_mutex_t g_rpc_mu = PTHREAD_MUTEX_INITIALIZER;
static struct { void *ptr; size_t sz; } g_allocs[4096];
static uint64_t g_op1 = 0, g_op3 = 0, g_op4 = 0, g_max_op1 = 0, g_max_op4 = 0;

static void write_stats(void) {
    const char *p = getenv("AEGON_TEST_Q2G64_STATS");
    if (!p || !*p) return;
    FILE *f = fopen(p, "w");
    if (!f) return;
    fprintf(f, "%llu %llu %llu %llu %llu\n",
        (unsigned long long)g_op1, (unsigned long long)g_op3, (unsigned long long)g_op4,
        (unsigned long long)g_max_op1, (unsigned long long)g_max_op4);
    fclose(f);
}

void rpcmem_init(void) {}
int remote_session_control(uint32_t req, void *data, uint32_t len) { (void)req; (void)data; (void)len; return 0; }
int remote_handle64_open(const char *uri, uint64_t *h) { (void)uri; *h = 1; return 0; }
int remote_handle64_close(uint64_t h) { (void)h; write_stats(); return 0; }
int remote_handle64_control(uint64_t h, uint32_t req, void *data, uint32_t len) { (void)h; (void)req; (void)data; (void)len; return 0; }
int remote_handle64_invoke(uint64_t h, uint32_t sc, remote_arg *pra) {
    pthread_mutex_lock(&g_rpc_mu);
    uint32_t m = (sc >> 24) & 0x1fu;
    if (m == 16u && pra && pra[0].buf.pv && pra[0].buf.nLen >= 8u) {
        const qwen4_prefill_desc_t *d = (const qwen4_prefill_desc_t *)pra[0].buf.pv;
        if (d->op_code == 1u) { g_op1++; if (d->batch > g_max_op1) g_max_op1 = d->batch; }
        else if (d->op_code == 3u) { g_op3++; }
        else if (d->op_code == 4u) { g_op4++; if (d->batch > g_max_op4) g_max_op4 = d->batch; }
    }
    int rc = aegon_dsp_skel_handle_invoke(h, sc, pra);
    write_stats();
    pthread_mutex_unlock(&g_rpc_mu);
    return rc;
}
void *rpcmem_alloc2(int heap, uint32_t flags, size_t size) {
    (void)heap; (void)flags;
    size_t sz = ((size ? size : 4096u) + 4095u) & ~4095u;
    void *p = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0);
    if (p == MAP_FAILED) return NULL;
    pthread_mutex_lock(&g_rpc_mu);
    for (int i = 0; i < 4096; i++) {
        if (!g_allocs[i].ptr) { g_allocs[i].ptr = p; g_allocs[i].sz = sz; break; }
    }
    pthread_mutex_unlock(&g_rpc_mu);
    return p;
}
void *rpcmem_alloc(int heap, uint32_t flags, int size) { return size < 0 ? NULL : rpcmem_alloc2(heap, flags, (size_t)size); }
void rpcmem_free(void *ptr) {
    if (!ptr) return;
    pthread_mutex_lock(&g_rpc_mu);
    for (int i = 0; i < 4096; i++) {
        if (g_allocs[i].ptr == ptr) {
            munmap(ptr, g_allocs[i].sz);
            g_allocs[i].ptr = NULL;
            g_allocs[i].sz = 0;
            break;
        }
    }
    pthread_mutex_unlock(&g_rpc_mu);
}
int rpcmem_to_fd(void *ptr) { (void)ptr; return 1; }
int remote_mem_map(int fd, int flags, int attrs, uint64_t vaddr, size_t size, uint64_t *out_rva) {
    (void)fd; (void)flags; (void)attrs;
    if (vaddr == 0 || vaddr + size > 0xffffffffULL) return -12;
    *out_rva = vaddr;
    return 0;
}
int remote_mem_unmap(int fd, uint64_t rva, size_t size) { (void)fd; (void)rva; (void)size; return 0; }
"#;
    std::fs::write(&shim_c, shim_src).unwrap();
    let status = std::process::Command::new("cc")
        .args([
            "-O0",
            "-shared",
            "-fPIC",
            "-Wno-psabi",
            "-Wno-unused-function",
            "-Wno-unused-parameter",
            "-pthread",
        ])
        .arg(format!("-I{}", dsp_dir.display()))
        .arg(&shim_c)
        .arg("-o")
        .arg(&shim_so)
        .arg("-lm")
        .status()
        .unwrap();
    assert!(status.success(), "cc failed building libcdsprpc.so shim");

    let mut cfg = sample_qwen4_35b_cfg();
    cfg.num_hidden_layers = 2;
    cfg.recurrent_layers = vec![true, false];
    cfg.vocab_size = 128;
    cfg.hidden_size = 512;
    cfg.hc_count = 4;
    cfg.hc_lowrank = 256;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 128;
    cfg.rotary_dim = 64;
    cfg.ssm_num_k_heads = 2;
    cfg.ssm_num_v_heads = 4;
    cfg.ssm_state_size = 128;
    cfg.ssm_inner_size = 512;
    cfg.ssm_conv_kernel = 4;
    cfg.num_experts = 16;
    cfg.num_experts_per_tok = 2;
    cfg.moe_intermediate_size = 512;
    cfg.shared_expert_intermediate_size = 256;
    cfg.ple_layers = Vec::new();
    let model_path = tmp_dir.join("q2g64_e2e.aegon");
    write_e2e_q2g64_prefill_pack(&model_path, &cfg);

    let run_mode = |tag: &str, req_b: Option<&str>| -> (Vec<u8>, [u64; 5], String) {
        let logits_path = tmp_dir.join(format!("logits_{tag}.bin"));
        let stats_path = tmp_dir.join(format!("stats_{tag}.txt"));
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.arg("--exact")
            .arg("qwen4_moe_dsp::tests::q2g64_session_prefill_gt_128_uses_b128_and_matches_b32_bit_exact")
            .arg("--nocapture")
            .env("LD_LIBRARY_PATH", &tmp_dir)
            .env("AEGON_TEST_Q2G64_E2E_CHILD", "1")
            .env("AEGON_TEST_Q2G64_MODEL", &model_path)
            .env("AEGON_TEST_Q2G64_DSP_DIR", &tmp_dir)
            .env("AEGON_TEST_Q2G64_LOGITS", &logits_path)
            .env("AEGON_TEST_Q2G64_STATS", &stats_path)
            .env("AEGON_STEP_LINK", "0")
            .env("AEGON_HEXAGON_HMX", "0")
            .env("AEGON_HVX_UDMA", "0")
            .env("AEGON_PROFILE", "1");
        if let Some(b) = req_b {
            cmd.env("AEGON_HEXAGON_PREFILL_B", b);
        } else {
            cmd.env_remove("AEGON_HEXAGON_PREFILL_B");
        }
        let out = cmd.output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(
            out.status.success(),
            "child {tag} failed:\nstdout:\n{}\nstderr:\n{stderr}",
            String::from_utf8_lossy(&out.stdout)
        );
        let logits = std::fs::read(&logits_path).unwrap();
        let stats_txt = std::fs::read_to_string(&stats_path).unwrap();
        let vals: Vec<u64> = stats_txt
            .split_whitespace()
            .map(|s| s.parse::<u64>().unwrap())
            .collect();
        assert_eq!(vals.len(), 5);
        (logits, [vals[0], vals[1], vals[2], vals[3], vals[4]], stderr)
    };

    let (logits_b128, stats_b128, err_b128) = run_mode("b128", Some("128"));
    let (logits_def, stats_def, err_def) = run_mode("def", None);
    let (logits_b32, stats_b32, err_b32) = run_mode("b32", Some("32"));

    assert!(stats_b128[1] > 0 && stats_b128[2] > 0 && stats_b128[4] == 128, "b128 stats={stats_b128:?} stderr={err_b128}");
    assert!(err_b128.contains("B=128 ") && !err_b128.contains("(asked "), "err_b128={err_b128}");
    assert!(stats_def[1] > 0 && stats_def[2] > 0 && stats_def[4] == 128, "def stats={stats_def:?} stderr={err_def}");
    assert!(err_def.contains("B=128 ") && !err_def.contains("(asked "), "err_def={err_def}");
    assert!(stats_b32[1] == 0 && stats_b32[2] == 0 && stats_b32[3] == 32, "b32 stats={stats_b32:?} stderr={err_b32}");
    assert!(err_b32.contains("B=32 ") && !err_b32.contains("(asked "), "err_b32={err_b32}");

    assert_eq!(logits_b128.len(), cfg.vocab_size * 4);
    assert_eq!(logits_b128, logits_b32, "B=128 logits differ from B=32");
    assert_eq!(logits_def, logits_b32, "default logits differ from B=32");

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

fn fill_rng_u32_vec(rng: &mut u64, n: usize) -> Vec<u32> {
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        *rng ^= *rng << 13;
        *rng ^= *rng >> 7;
        *rng ^= *rng << 17;
        v.push((*rng >> 16) as u32);
    }
    v
}

fn fill_rng_f32_vec(rng: &mut u64, n: usize, scale: f32) -> Vec<f32> {
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        *rng ^= *rng << 13;
        *rng ^= *rng >> 7;
        *rng ^= *rng << 17;
        let f = ((*rng >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0;
        v.push(f * scale);
    }
    v
}

fn fill_rng_srow_vec(rng: &mut u64, n: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        *rng ^= *rng << 13;
        *rng ^= *rng >> 7;
        *rng ^= *rng << 17;
        let f = 0.05 + (((*rng >> 40) as f32) / ((1u64 << 24) as f32)) * 0.25;
        let sign = if (*rng & 1) != 0 { -1.0 } else { 1.0 };
        v.push(sign * f);
    }
    v
}

fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(x.is_finite() && y.is_finite(), "non-finite value {x} vs {y}");
        let d = (x as f64) - (y as f64);
        num += d * d;
        den += (y as f64) * (y as f64);
    }
    (num.sqrt() / den.sqrt().max(1e-12)) as f32
}

fn pack_fitq_matrix_rng(
    rng: &mut u64,
    code_id: u8,
    rows: usize,
    cols: usize,
    rot_in: usize,
    rot_out: usize,
    shared_in_signs: Option<Vec<u32>>,
) -> (Vec<u8>, Vec<f32>, Option<Vec<u32>>, Option<Vec<u32>>, f32) {
    let s_row = fill_rng_srow_vec(rng, rows);
    let in_signs = if rot_in > 1 {
        Some(shared_in_signs.unwrap_or_else(|| fill_rng_u32_vec(rng, cols.div_ceil(32))))
    } else {
        None
    };
    let out_signs = if rot_out > 1 {
        Some(fill_rng_u32_vec(rng, rows.div_ceil(32)))
    } else {
        None
    };
    if code_id == aegon_core::fitq::FITQ_PLAIN8_CODE_ID {
        let mut raw = vec![0u8; rows * cols];
        for b in &mut raw {
            *rng ^= *rng << 13;
            *rng ^= *rng >> 7;
            *rng ^= *rng << 17;
            *b = (*rng & 0xFF) as u8;
        }
        (raw, s_row, out_signs, in_signs, 1.0)
    } else {
        let spec = aegon_core::fitq::fitq_code_by_id(code_id).unwrap();
        let n_words = (rows / 16) * (cols / 16) * spec.words_per_tile;
        let words = fill_rng_u32_vec(rng, n_words);
        let mut raw = Vec::with_capacity(n_words * 4);
        for w in words {
            raw.extend_from_slice(&w.to_le_bytes());
        }
        (raw, s_row, out_signs, in_signs, spec.default_unit)
    }
}

fn write_e2e_fitq_pack(
    path: &std::path::Path,
    cfg: &Qwen4MoeConfig,
    shared_gu: bool,
    gu_codes: &[u8],
    dn_codes: &[u8],
    rot_in_override: Option<usize>,
) {
    use aegon_core::fitq::{FitqMatrixPackInput, pack_fitq_expert_record_from_parts};
    use aegon_core::format::{
        AegonWriter, ArchId, DType, TENSOR_FLAG_EXPERT_ALIGN_4K, encode_fitq_layer_dir,
    };

    let hs = cfg.hidden_size;
    let hc = cfg.hc_count;
    let hc_hs = cfg.hc_hidden_size();
    let lr = cfg.hc_lowrank;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let qkv_dim = cfg.ssm_qkv_dim();
    let inner = cfg.ssm_inner_size;
    let sh_inter = cfg.shared_expert_intermediate_size;
    let inter = cfg.moe_intermediate_size;
    let tok_json = r#"{"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":true},"model":{"type":"BPE","vocab":{"a":0},"merges":[]}}"#;
    let tok_bin = AegonTokenizer::compile_hf_json(tok_json.as_bytes()).unwrap();
    let mut wr = AegonWriter::create(path, ArchId::QwenMoE, &cfg.to_json_bytes(), &tok_bin).unwrap();
    let mut rng = 0x51A7_C0DE_1234_5678u64;

    wr.add_tensor_with_flags(
        "token_embd.weight",
        DType::F32,
        &[cfg.vocab_size as u64, hs as u64],
        0,
        &fill_rng_f32_bytes(&mut rng, cfg.vocab_size * hs, 0.25),
    )
    .unwrap();

    let ones_f32 = |n: usize| -> Vec<u8> {
        let mut v = Vec::with_capacity(n * 4);
        for _ in 0..n {
            v.extend_from_slice(&1.0f32.to_le_bytes());
        }
        v
    };

    for l in 0..cfg.num_hidden_layers {
        let p = format!("blk.{l}");
        wr.add_tensor_with_flags(&format!("{p}.hc_attn_norm.weight"), DType::F32, &[hc_hs as u64], 0, &ones_f32(hc_hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.hc_attn_down_inject.weight"), DType::Q4G32, &[(lr + hc) as u64, hc_hs as u64], 0, &fill_rng_q4_g32(&mut rng, lr + hc, hc_hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.hc_attn_up.weight"), DType::Q4G32, &[hc_hs as u64, lr as u64], 0, &fill_rng_q4_g32(&mut rng, hc_hs, lr)).unwrap();

        if cfg.is_recurrent(l) {
            wr.add_tensor_with_flags(&format!("{p}.attn_qkv_gate.weight"), DType::Q4G32, &[(qkv_dim + inner) as u64, hs as u64], 0, &fill_rng_q4_g32(&mut rng, qkv_dim + inner, hs)).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.ssm_beta_alpha.weight"), DType::F32, &[(2 * cfg.ssm_num_v_heads) as u64, hs as u64], 0, &fill_rng_f32_bytes(&mut rng, 2 * cfg.ssm_num_v_heads * hs, 0.1)).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.ssm_out.weight"), DType::Q4G32, &[hs as u64, inner as u64], 0, &fill_rng_q4_g32(&mut rng, hs, inner)).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.ssm_conv1d.weight"), DType::F32, &[qkv_dim as u64, cfg.ssm_conv_kernel as u64], 0, &fill_rng_f32_bytes(&mut rng, qkv_dim * cfg.ssm_conv_kernel, 0.25)).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.ssm_a"), DType::F32, &[cfg.ssm_num_v_heads as u64], 0, &fill_rng_f32_bytes(&mut rng, cfg.ssm_num_v_heads, 0.1)).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.ssm_dt.bias"), DType::F32, &[cfg.ssm_num_v_heads as u64], 0, &fill_rng_f32_bytes(&mut rng, cfg.ssm_num_v_heads, 0.1)).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.ssm_norm.weight"), DType::F32, &[cfg.ssm_v_head_dim() as u64], 0, &ones_f32(cfg.ssm_v_head_dim())).unwrap();
        } else {
            wr.add_tensor_with_flags(&format!("{p}.attn_q_norm.weight"), DType::F32, &[cfg.head_dim as u64], 0, &ones_f32(cfg.head_dim)).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.attn_k_norm.weight"), DType::F32, &[cfg.head_dim as u64], 0, &ones_f32(cfg.head_dim)).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.attn_q.weight"), DType::Q4G32, &[(q_dim * 2) as u64, hs as u64], 0, &fill_rng_q4_g32(&mut rng, q_dim * 2, hs)).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.attn_k.weight"), DType::Q4G32, &[kv_dim as u64, hs as u64], 0, &fill_rng_q4_g32(&mut rng, kv_dim, hs)).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.attn_v.weight"), DType::Q4G32, &[kv_dim as u64, hs as u64], 0, &fill_rng_q4_g32(&mut rng, kv_dim, hs)).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.attn_output.weight"), DType::Q4G32, &[hs as u64, q_dim as u64], 0, &fill_rng_q4_g32(&mut rng, hs, q_dim)).unwrap();
        }

        wr.add_tensor_with_flags(&format!("{p}.hc_ffn_norm.weight"), DType::F32, &[hc_hs as u64], 0, &ones_f32(hc_hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.hc_ffn_down_inject.weight"), DType::Q4G32, &[(lr + hc) as u64, hc_hs as u64], 0, &fill_rng_q4_g32(&mut rng, lr + hc, hc_hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.hc_ffn_up.weight"), DType::Q4G32, &[hc_hs as u64, lr as u64], 0, &fill_rng_q4_g32(&mut rng, hc_hs, lr)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ffn_gate_inp.weight"), DType::F32, &[cfg.num_experts as u64, hs as u64], 0, &fill_rng_f32_bytes(&mut rng, cfg.num_experts * hs, 0.2)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ffn_gate_inp_shexp.weight"), DType::F32, &[hs as u64], 0, &fill_rng_f32_bytes(&mut rng, hs, 0.2)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ffn_gate_shexp.weight"), DType::Q4G32, &[sh_inter as u64, hs as u64], 0, &fill_rng_q4_g32(&mut rng, sh_inter, hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ffn_up_shexp.weight"), DType::Q4G32, &[sh_inter as u64, hs as u64], 0, &fill_rng_q4_g32(&mut rng, sh_inter, hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ffn_down_shexp.weight"), DType::Q4G32, &[hs as u64, sh_inter as u64], 0, &fill_rng_q4_g32(&mut rng, hs, sh_inter)).unwrap();

        let shared_gu_signs = if shared_gu {
            Some(fill_rng_u32_vec(&mut rng, hs.div_ceil(32)))
        } else {
            None
        };
        let mut blobs = Vec::with_capacity(cfg.num_experts);
        let mut dir_entries = Vec::with_capacity(cfg.num_experts);
        let dir_raw_bytes =
            aegon_core::format::FITQ_LAYER_DIR_HEADER_BYTES + cfg.num_experts * aegon_core::format::FITQ_LAYER_DIR_ENTRY_BYTES;
        let mut cur_off = align_up(dir_raw_bytes as u64, 4096);

        for e in 0..cfg.num_experts {
            let gu_cid = gu_codes[e % gu_codes.len()];
            let dn_cid = dn_codes[e % dn_codes.len()];
            let (gu_ri, gu_ro, dn_ri, dn_ro) = if let Some(ri) = rot_in_override {
                (ri, ri.min(inter), ri.min(inter), ri.min(hs))
            } else if shared_gu {
                let ro = if e % 2 == 0 { 128 } else { 512.min(inter) };
                (512.min(hs), ro, 128.min(inter), 512.min(hs))
            } else {
                let ri = match e % 3 {
                    0 => 128,
                    1 => 512.min(hs),
                    _ => 1,
                };
                let ro = if e % 2 == 0 { 128 } else { 1 };
                (ri, ro, if e % 2 == 0 { 128 } else { 1 }, if e % 3 == 0 { 1 } else { 128 })
            };
            let (gu_raw, gu_sr, gu_os, gu_is, gu_unit) = pack_fitq_matrix_rng(
                &mut rng,
                gu_cid,
                2 * inter,
                hs,
                gu_ri,
                gu_ro,
                if shared_gu { shared_gu_signs.clone() } else { None },
            );
            let (dn_raw, dn_sr, dn_os, dn_is, dn_unit) =
                pack_fitq_matrix_rng(&mut rng, dn_cid, hs, inter, dn_ri, dn_ro, None);
            let (rec, _) = pack_fitq_expert_record_from_parts(
                hs,
                inter,
                &FitqMatrixPackInput {
                    code_id: gu_cid,
                    rot_in: gu_ri,
                    rot_out: gu_ro,
                    unit: gu_unit,
                    streams_or_u8: &gu_raw,
                    s_row: &gu_sr,
                    out_signs_words: gu_os.as_deref(),
                    in_signs_words: gu_is.as_deref(),
                },
                &FitqMatrixPackInput {
                    code_id: dn_cid,
                    rot_in: dn_ri,
                    rot_out: dn_ro,
                    unit: dn_unit,
                    streams_or_u8: &dn_raw,
                    s_row: &dn_sr,
                    out_signs_words: dn_os.as_deref(),
                    in_signs_words: dn_is.as_deref(),
                },
            )
            .unwrap();
            let payload_len = rec.len();
            let padded_len = align_up(payload_len as u64, 4096) as usize;
            dir_entries.push((cur_off, payload_len as u32, padded_len as u32));
            cur_off += padded_len as u64;
            blobs.push((rec, padded_len));
        }
        let dir_buf = encode_fitq_layer_dir(&dir_entries);
        assert_eq!(dir_buf.len() as u64, align_up(dir_raw_bytes as u64, 4096));
        let mut tdata = Vec::with_capacity(cur_off as usize);
        tdata.extend_from_slice(&dir_buf);
        for (rec, padded_len) in blobs {
            let p_len = rec.len();
            tdata.extend_from_slice(&rec);
            tdata.resize(tdata.len() + (padded_len - p_len), 0);
        }
        wr.add_tensor_with_flags(
            &format!("{p}.exps_fitq"),
            DType::Fitq,
            &[tdata.len() as u64],
            TENSOR_FLAG_EXPERT_ALIGN_4K,
            &tdata,
        )
        .unwrap();
    }

    let ones_hc = vec![1.0f32; hc_hs];
    let ones_hc_b: Vec<u8> = ones_hc.iter().flat_map(|v| v.to_le_bytes()).collect();
    wr.add_tensor_with_flags("output_hc_norm.weight", DType::F32, &[hc_hs as u64], 0, &ones_hc_b).unwrap();
    wr.add_tensor_with_flags("output_hc_down.weight", DType::Q4G32, &[lr as u64, hc_hs as u64], 0, &fill_rng_q4_g32(&mut rng, lr, hc_hs)).unwrap();
    wr.add_tensor_with_flags("output_hc_up.weight", DType::Q4G32, &[hc_hs as u64, lr as u64], 0, &fill_rng_q4_g32(&mut rng, hc_hs, lr)).unwrap();
    wr.add_tensor_with_flags("output.weight", DType::Q4G32, &[cfg.vocab_size as u64, hs as u64], 0, &fill_rng_q4_g32(&mut rng, cfg.vocab_size, hs)).unwrap();
    wr.finish().unwrap();
}

#[test]
fn fitq_multipool_cache_tight_packing_and_budget() {
    let hs = 2048usize;
    let inter = 512usize;
    let n_layers = 40usize;
    let n_experts = 256usize;
    let code_bytes = |cid: u8| -> usize {
        let gu_n = 2 * inter;
        let gu_w = aegon_core::fitq::fitq_matrix_payload_words(cid, gu_n, hs).unwrap();
        let dn_w = aegon_core::fitq::fitq_matrix_payload_words(cid, hs, inter).unwrap();
        80 + gu_w * 4 + gu_n * 4 + dn_w * 4 + hs * 4 + 2048
    };
    let mut strides = Vec::with_capacity(n_layers * n_experts);
    let mut raw_bytes = 0u128;
    for l in 0..n_layers {
        for e in 0..n_experts {
            let cid = if l % 10 == 0 && e == 0 {
                aegon_core::fitq::FITQ_PLAIN8_CODE_ID
            } else {
                match e % 7 {
                    0 => 0,
                    1 => 1,
                    2 => 2,
                    3 => 3,
                    4 => 4,
                    5 => 5,
                    _ => 6,
                }
            };
            let b = code_bytes(cid);
            raw_bytes += b as u128;
            strides.push(HexagonExpertCache::slot_stride_for(b));
        }
    }
    let (info, key_classes) = bucket_expert_strides(&strides, n_layers, n_experts, MAX_MULTI_POOL_CLASSES);
    assert!(info.slot_strides.len() >= 2 && info.slot_strides.len() <= MAX_MULTI_POOL_CLASSES);
    let mut packed_bytes = 0u128;
    let mut max_stride = 0usize;
    for (idx, &s) in strides.iter().enumerate() {
        let cls = key_classes[idx] as usize;
        let bs = info.slot_strides[cls];
        assert!(bs >= s);
        packed_bytes += bs as u128;
        max_stride = max_stride.max(s);
    }
    let waste_frac = (packed_bytes as f64 - raw_bytes as f64) / (raw_bytes as f64);
    let single_pool_bytes = (max_stride as u128) * (n_layers * n_experts) as u128;
    assert!(
        waste_frac < 0.05,
        "MultiPool FITQ internal padding waste {:.2}% >= 5%",
        waste_frac * 100.0
    );
    assert!(
        (single_pool_bytes as f64) > (packed_bytes as f64) * 5.0,
        "expected single max-stride pool to be >5x larger than MultiPool"
    );
    let budget = (packed_bytes as usize) / 2;
    let plan = plan_multi_pool_budget(&info, budget, 8, EXPERT_CACHE_SLAB_BYTES);
    assert!(plan.total_planned_bytes() <= budget);
    assert!(plan.total_slots() > 0);
}

#[test]
fn fitq_vectors_v2_and_all_15_codes_hvx_host_emu_parity() {
    let tmp_dir = std::env::temp_dir().join(format!("aegon_fitq_hvx_emu_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dsp_dir = manifest_dir.join("../../dsp/aegon_dsp");
    let drv_c = tmp_dir.join("fitq_emu_drv.c");
    let drv_bin = tmp_dir.join("fitq_emu_drv");
    let drv_src = r#"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "aegon_dsp_skel.c"

static float read_f32_le(const uint8_t *p) {
    float f;
    memcpy(&f, p, 4);
    return f;
}

static uint32_t read_u32_le(const uint8_t *p) {
    uint32_t u;
    memcpy(&u, p, 4);
    return u;
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    FILE *f = fopen(argv[1], "rb");
    if (!f) return 3;
    char mode[16] = {0};
    if (fread(mode, 1, 4, f) != 4) return 4;
    fitq_thr_ws_t ws;
    fitq_bind_thr_ws(0u, &ws);
    if (memcmp(mode, "MVEC", 4) == 0) {
        uint8_t hdr[28];
        if (fread(hdr, 1, 28, f) != 28) return 5;
        uint32_t code_id = read_u32_le(hdr + 0);
        uint32_t rows = read_u32_le(hdr + 4);
        uint32_t cols = read_u32_le(hdr + 8);
        uint32_t rot_in = read_u32_le(hdr + 12);
        uint32_t rot_out = read_u32_le(hdr + 16);
        uint32_t use_a8 = read_u32_le(hdr + 20);
        float unit = read_f32_le(hdr + 24);
        uint32_t st_bytes = 0;
        if (fread(&st_bytes, 1, 4, f) != 4) return 6;
        uint8_t *st = aligned_alloc(128, ((st_bytes + 127u) & ~127u));
        float *srow = aligned_alloc(128, ((rows * 4u + 127u) & ~127u));
        float *xin = aligned_alloc(128, ((cols * 4u + 127u) & ~127u));
        float *xrot = aligned_alloc(128, ((cols * 4u + 127u) & ~127u));
        float *yout = aligned_alloc(128, ((rows * 4u + 127u) & ~127u));
        uint32_t in_sw_len = (rot_in > 1u) ? ((cols + 31u) >> 5) : 0u;
        uint32_t out_sw_len = (rot_out > 1u) ? ((rows + 31u) >> 5) : 0u;
        uint32_t *in_sw = in_sw_len ? malloc(in_sw_len * 4u) : NULL;
        uint32_t *out_sw = out_sw_len ? malloc(out_sw_len * 4u) : NULL;
        if (fread(st, 1, st_bytes, f) != st_bytes) return 7;
        if (fread(srow, 4, rows, f) != rows) return 8;
        if (fread(xin, 4, cols, f) != cols) return 9;
        if (in_sw_len && fread(in_sw, 4, in_sw_len, f) != in_sw_len) return 10;
        if (out_sw_len && fread(out_sw, 4, out_sw_len, f) != out_sw_len) return 11;
        fclose(f);
        fitq_fwht_transform_f32(xin, xrot, cols, rot_in, in_sw, 0u, 1u);
        fitq_matvec_hvx_a8_ws(code_id, rows, cols, (const uint32_t *)st, srow, unit, xrot, use_a8, NULL, NULL, NULL, yout, &ws);
        if (rot_out > 1u) {
            fitq_fwht_transform_f32(yout, yout, rows, rot_out, out_sw, 0u, 0u);
        }
        FILE *o = fopen(argv[2], "wb");
        if (!o) return 12;
        fwrite(yout, 4, rows, o);
        fclose(o);
        free(st); free(srow); free(xin); free(xrot); free(yout); free(in_sw); free(out_sw);
        return 0;
    }
    fclose(f);
    return 13;
}
"#;
    std::fs::write(&drv_c, drv_src).unwrap();
    let status = std::process::Command::new("cc")
        .args([
            "-O0",
            "-Wno-psabi",
            "-Wno-unused-function",
            "-Wno-unused-parameter",
        ])
        .arg(format!("-I{}", dsp_dir.display()))
        .arg(&drv_c)
        .arg("-o")
        .arg(&drv_bin)
        .arg("-lm")
        .status()
        .unwrap();
    assert!(status.success(), "cc failed building fitq_emu_drv");

    let run_c_mv = |code_id: u8,
                    rows: usize,
                    cols: usize,
                    rot_in: usize,
                    rot_out: usize,
                    use_a8: bool,
                    unit: f32,
                    st_bytes: &[u8],
                    s_row: &[f32],
                    x_in: &[f32],
                    in_signs: Option<&[u32]>,
                    out_signs: Option<&[u32]>|
     -> Vec<f32> {
        let in_p = tmp_dir.join("mv_in.bin");
        let out_p = tmp_dir.join("mv_out.bin");
        let mut buf = Vec::new();
        buf.extend_from_slice(b"MVEC");
        buf.extend_from_slice(&(code_id as u32).to_le_bytes());
        buf.extend_from_slice(&(rows as u32).to_le_bytes());
        buf.extend_from_slice(&(cols as u32).to_le_bytes());
        buf.extend_from_slice(&(rot_in as u32).to_le_bytes());
        buf.extend_from_slice(&(rot_out as u32).to_le_bytes());
        buf.extend_from_slice(&(use_a8 as u32).to_le_bytes());
        buf.extend_from_slice(&unit.to_le_bytes());
        buf.extend_from_slice(&(st_bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(st_bytes);
        for &s in s_row {
            buf.extend_from_slice(&s.to_le_bytes());
        }
        for &x in x_in {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        if let Some(sw) = in_signs {
            for &w in sw {
                buf.extend_from_slice(&w.to_le_bytes());
            }
        }
        if let Some(sw) = out_signs {
            for &w in sw {
                buf.extend_from_slice(&w.to_le_bytes());
            }
        }
        std::fs::write(&in_p, &buf).unwrap();
        let st = std::process::Command::new(&drv_bin)
            .arg(&in_p)
            .arg(&out_p)
            .status()
            .unwrap();
        assert!(st.success(), "fitq_emu_drv failed for code_id={code_id}");
        let out_b = std::fs::read(&out_p).unwrap();
        out_b
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };

    let mut rng = 0xCAFE_BABE_1234_9876u64;
    for cid in 0u8..=15u8 {
        let cases: &[(usize, usize, usize, usize, bool)] = if cid <= 6 {
            &[
                (512, 256, 128, 128, true),
                (512, 512, 512, 256, true),
                (512, 2048, 2048, 128, true),
                (256, 512, 128, 128, true),
                (256, 512, 1, 1, false),
            ]
        } else {
            &[
                (256, 512, 128, 128, true),
                (512, 256, 1, 1, false),
            ]
        };
        for &(rows, cols, ri, ro, use_a8) in cases {
            let (raw, s_row, out_sw, in_sw, unit) =
                pack_fitq_matrix_rng(&mut rng, cid, rows, cols, ri, ro, None);
            let x_in = fill_rng_f32_vec(&mut rng, cols, 0.5);
            let hvx_streams_bytes = if cid == aegon_core::fitq::FITQ_PLAIN8_CODE_ID {
                raw.clone()
            } else {
                let spec = aegon_core::fitq::fitq_code_by_id(cid).unwrap();
                let words: Vec<u32> = raw
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let ilv =
                    aegon_core::fitq::interleave_streams_hvx(&words, rows, cols, spec.words_per_tile)
                        .unwrap();
                let mut b = Vec::with_capacity(ilv.len() * 4);
                for w in ilv {
                    b.extend_from_slice(&w.to_le_bytes());
                }
                b
            };
            let got = run_c_mv(
                cid,
                rows,
                cols,
                ri,
                ro,
                use_a8,
                unit,
                &hvx_streams_bytes,
                &s_row,
                &x_in,
                in_sw.as_deref(),
                out_sw.as_deref(),
            );
            let mut x_rot = vec![0.0f32; cols];
            aegon_core::fitq::apply_signs_and_fwht_in_f32(&x_in, ri, in_sw.as_deref(), &mut x_rot);
            let st_words: Vec<u32> = hvx_streams_bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let mut expected = vec![0.0f32; rows];
            aegon_core::fitq::matvec_fitq_hvx_a8(
                cid,
                rows,
                cols,
                &st_words,
                &s_row,
                unit,
                &x_rot,
                use_a8,
                &mut expected,
            )
            .unwrap();
            aegon_core::fitq::apply_fwht_and_signs_out_f32(&mut expected, ro, out_sw.as_deref());
            let err = rel_l2(&got, &expected);
            assert!(
                err < 1e-5,
                "FITQ HVX mismatch cid={cid} ({rows}x{cols} ri={ri} ro={ro} a8={use_a8}): rel_l2={err:.3e}"
            );
        }
    }

    for &rot in &[1usize, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048] {
        let (raw, s_row, out_sw, in_sw, unit) =
            pack_fitq_matrix_rng(&mut rng, 2, 256, rot.max(16), rot.min(rot.max(16)), rot.min(256), None);
        let cols = rot.max(16);
        let rows = 256usize;
        let ri = rot;
        let ro = rot.min(256);
        let x_in = fill_rng_f32_vec(&mut rng, cols, 0.5);
        let spec = aegon_core::fitq::fitq_code_by_id(2).unwrap();
        let words: Vec<u32> = raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let ilv = aegon_core::fitq::interleave_streams_hvx(&words, rows, cols, spec.words_per_tile).unwrap();
        let mut hvx_b = Vec::with_capacity(ilv.len() * 4);
        for w in &ilv {
            hvx_b.extend_from_slice(&w.to_le_bytes());
        }
        let got = run_c_mv(2, rows, cols, ri, ro, ri > 1, unit, &hvx_b, &s_row, &x_in, in_sw.as_deref(), out_sw.as_deref());
        let mut x_rot = vec![0.0f32; cols];
        aegon_core::fitq::apply_signs_and_fwht_in_f32(&x_in, ri, in_sw.as_deref(), &mut x_rot);
        let mut expected = vec![0.0f32; rows];
        aegon_core::fitq::matvec_fitq_hvx_a8(2, rows, cols, &ilv, &s_row, unit, &x_rot, ri > 1, &mut expected).unwrap();
        aegon_core::fitq::apply_fwht_and_signs_out_f32(&mut expected, ro, out_sw.as_deref());
        let err = rel_l2(&got, &expected);
        assert!(err < 1e-5, "FWHT rot={rot} mismatch: rel_l2={err:.3e}");
    }

    let v2_dir = manifest_dir.join("../../../../../.local/missions/qwen4-fitq2-eval/fitq/vectors_v2/e2e_256x512");
    if v2_dir.join("fitq_manifest.json").exists() {
        let ckpt = aegon_core::fitq::FitqCheckpoint::open_with_options(&v2_dir, true, true, false).unwrap();
        let dump_py = format!(
            concat!(
                "import struct,zipfile\n",
                "base={:?}\n",
                "out={:?}\n",
                "with zipfile.ZipFile(base+'/e2e_reference.npz') as z:\n",
                "    for k in ['X','y_a8__fq0p5','y_a8__fq0p75','y_a8__fq1','y_a8__fq1p25','y_a8__fq1p5','y_a8__fq1p75','y_a8__fq2','y_a8__fq2p5','y_a8__fq3','y_a8__fq3p5','y_a8__fq4','y_a8__fq4p5','y_a8__fq5','y_a8__fq5p5','y_a8__fq6']:\n",
                "        raw=z.read(k+'.npy')\n",
                "        m=raw[6]\n",
                "        off=(10+struct.unpack('<H',raw[8:10])[0]) if m==1 else (12+struct.unpack('<I',raw[8:12])[0])\n",
                "        open(out+'/'+k+'.bin','wb').write(raw[off:])\n"
            ),
            v2_dir.to_string_lossy(),
            tmp_dir.to_string_lossy()
        );
        let py_st = std::process::Command::new("python3").args(["-c", &dump_py]).status().unwrap();
        assert!(py_st.success());
        let x_raw = std::fs::read(tmp_dir.join("X.bin")).unwrap();
        let x_row0: Vec<f32> = x_raw[..512 * 4]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let (_, _, in_signs) = ckpt.read_signs_words("L0.in.x").unwrap();
        for spec in &aegon_core::fitq::FITQ_CODES {
            let tname = format!("model.language_model.layers.0.proj_{}.weight", spec.name);
            let rec = ckpt.records.get(&tname).unwrap();
            let (unit, streams_key, s_row_key, out_signs_key) = match &rec.kind {
                aegon_core::fitq::FitqRecordKind::Packed {
                    unit,
                    streams_key,
                    s_row_key,
                    out_signs_key,
                    ..
                } => (*unit, streams_key.as_str(), s_row_key.as_str(), out_signs_key.as_deref().unwrap()),
                other => panic!("expected Packed record for {tname}, got {other:?}"),
            };
            let st_w = ckpt.read_part_u32(streams_key).unwrap();
            let s_row = ckpt.read_part_f32(s_row_key).unwrap();
            let out_signs = ckpt.read_part_u32(out_signs_key).unwrap();
            let ilv = aegon_core::fitq::interleave_streams_hvx(&st_w, 256, 512, spec.words_per_tile).unwrap();
            let mut ilv_b = Vec::with_capacity(ilv.len() * 4);
            for w in ilv {
                ilv_b.extend_from_slice(&w.to_le_bytes());
            }
            let got = run_c_mv(spec.id, 256, 512, 128, 128, true, unit, &ilv_b, &s_row, &x_row0, Some(&in_signs), Some(&out_signs));
            let y_raw = std::fs::read(tmp_dir.join(format!("y_a8__{}.bin", spec.name))).unwrap();
            let y_exp: Vec<f32> = y_raw[..256 * 4]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let err = rel_l2(&got, &y_exp);
            assert!(err < 1e-5, "vectors_v2 e2e_256x512 {} rel_l2={err:.3e}", spec.name);
        }
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn fitq_qwen4_moe_host_sim_e2e_parity() {
    if std::env::var("AEGON_TEST_FITQ_E2E_CHILD").is_ok() {
        let model_path = std::env::var("AEGON_TEST_FITQ_MODEL").unwrap();
        let dsp_dir = std::env::var("AEGON_TEST_FITQ_DSP_DIR").unwrap();
        let mode = std::env::var("AEGON_TEST_FITQ_MODE").unwrap();
        let out_path = std::env::var("AEGON_TEST_FITQ_LOGITS").unwrap();
        let ws = WeightSource::open(std::path::Path::new(&model_path)).unwrap();
        if mode == "cpu" {
            let cpu_model = Arc::new(aegon_cpu::qwen4_moe::Qwen4MoeCpuModel::load(ws).unwrap());
            let mut sess = aegon_cpu::qwen4_moe::Qwen4MoeCpuSession::new(cpu_model, 256, 2);
            let prompt: Vec<u32> = (0u32..136u32).map(|i| i % 64).collect();
            let mut out_logits = Vec::new();
            for (i, &tok) in prompt.iter().enumerate() {
                let want = i == 0 || i == 3 || i == prompt.len() - 1;
                sess.forward_token(tok, want).unwrap();
                if want {
                    out_logits.extend_from_slice(&sess.logits);
                }
            }
            let mut b = Vec::with_capacity(out_logits.len() * 4);
            for v in out_logits {
                b.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            std::fs::write(&out_path, &b).unwrap();
            return;
        }
        let model = Arc::new(Qwen4MoeHexagonModel::load(ws, &dsp_dir, 256).unwrap());
        let mut sess = Qwen4MoeHexagonSession::new(model, 256, 2).unwrap();
        let prompt: Vec<u32> = (0u32..136u32).map(|i| i % 64).collect();
        let mut out_logits = Vec::new();
        match mode.as_str() {
            "single" | "steplink" => {
                for (i, &tok) in prompt.iter().enumerate() {
                    let want = i == 0 || i == 3 || i == prompt.len() - 1;
                    sess.forward_token(tok, want).unwrap();
                    if want {
                        out_logits.extend_from_slice(&sess.logits);
                    }
                }
            }
            "verify4" => {
                let mut v_out = Vec::new();
                sess.forward_verify_batch(&prompt[..4], &mut v_out).unwrap();
                out_logits.extend_from_slice(&v_out[0]);
                out_logits.extend_from_slice(&v_out[3]);
                for (i, &tok) in prompt[4..].iter().enumerate() {
                    let want = i + 4 == prompt.len() - 1;
                    sess.forward_token(tok, want).unwrap();
                    if want {
                        out_logits.extend_from_slice(&sess.logits);
                    }
                }
            }
            "b32" | "b128" => {
                sess.prefill_tokens(&prompt).unwrap();
                out_logits.extend_from_slice(&sess.logits);
            }
            other => panic!("unknown mode {other}"),
        }
        let mut b = Vec::with_capacity(out_logits.len() * 4);
        for v in out_logits {
            b.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        std::fs::write(&out_path, &b).unwrap();
        return;
    }

    let tmp_dir = std::env::temp_dir().join(format!("aegon_fitq_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dsp_dir = manifest_dir.join("../../dsp/aegon_dsp");
    let shim_c = tmp_dir.join("cdsprpc_shim.c");
    let shim_so = tmp_dir.join("libcdsprpc.so");
    let shim_src = r#"
#define _GNU_SOURCE
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include "aegon_dsp_skel.c"

static pthread_mutex_t g_rpc_mu = PTHREAD_MUTEX_INITIALIZER;
static struct { void *ptr; size_t sz; } g_allocs[4096];
static uint64_t g_op1 = 0, g_op3 = 0, g_op4 = 0, g_max_op1 = 0, g_max_op4 = 0, g_m27 = 0;

static void write_stats(void) {
    const char *p = getenv("AEGON_TEST_FITQ_STATS");
    if (!p || !*p) return;
    FILE *f = fopen(p, "w");
    if (!f) return;
    fprintf(f, "%llu %llu %llu %llu %llu %llu\n",
        (unsigned long long)g_op1, (unsigned long long)g_op3, (unsigned long long)g_op4,
        (unsigned long long)g_max_op1, (unsigned long long)g_max_op4, (unsigned long long)g_m27);
    fclose(f);
}

void rpcmem_init(void) {}
int remote_session_control(uint32_t req, void *data, uint32_t len) { (void)req; (void)data; (void)len; return 0; }
int remote_handle64_open(const char *uri, uint64_t *h) { (void)uri; *h = 1; return 0; }
int remote_handle64_close(uint64_t h) { (void)h; write_stats(); return 0; }
int remote_handle64_control(uint64_t h, uint32_t req, void *data, uint32_t len) { (void)h; (void)req; (void)data; (void)len; return 0; }
int remote_handle64_invoke(uint64_t h, uint32_t sc, remote_arg *pra) {
    pthread_mutex_lock(&g_rpc_mu);
    uint32_t m = (sc >> 24) & 0x1fu;
    if (m == 27u) { g_m27++; }
    if (m == 16u && pra && pra[0].buf.pv && pra[0].buf.nLen >= 8u) {
        const qwen4_prefill_desc_t *d = (const qwen4_prefill_desc_t *)pra[0].buf.pv;
        if (d->op_code == 1u) { g_op1++; if (d->batch > g_max_op1) g_max_op1 = d->batch; }
        else if (d->op_code == 3u) { g_op3++; }
        else if (d->op_code == 4u) { g_op4++; if (d->batch > g_max_op4) g_max_op4 = d->batch; }
    }
    int rc = aegon_dsp_skel_handle_invoke(h, sc, pra);
    write_stats();
    pthread_mutex_unlock(&g_rpc_mu);
    return rc;
}
void *rpcmem_alloc2(int heap, uint32_t flags, size_t size) {
    (void)heap; (void)flags;
    size_t sz = ((size ? size : 4096u) + 4095u) & ~4095u;
    void *p = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0);
    if (p == MAP_FAILED) return NULL;
    pthread_mutex_lock(&g_rpc_mu);
    for (int i = 0; i < 4096; i++) {
        if (!g_allocs[i].ptr) { g_allocs[i].ptr = p; g_allocs[i].sz = sz; break; }
    }
    pthread_mutex_unlock(&g_rpc_mu);
    return p;
}
void *rpcmem_alloc(int heap, uint32_t flags, int size) { return size < 0 ? NULL : rpcmem_alloc2(heap, flags, (size_t)size); }
void rpcmem_free(void *ptr) {
    if (!ptr) return;
    pthread_mutex_lock(&g_rpc_mu);
    for (int i = 0; i < 4096; i++) {
        if (g_allocs[i].ptr == ptr) {
            munmap(ptr, g_allocs[i].sz);
            g_allocs[i].ptr = NULL;
            g_allocs[i].sz = 0;
            break;
        }
    }
    pthread_mutex_unlock(&g_rpc_mu);
}
int rpcmem_to_fd(void *ptr) { (void)ptr; return 1; }
int remote_mem_map(int fd, int flags, int attrs, uint64_t vaddr, size_t size, uint64_t *out_rva) {
    (void)fd; (void)flags; (void)attrs;
    if (vaddr == 0 || vaddr + size > 0xffffffffULL) return -12;
    *out_rva = vaddr;
    return 0;
}
int remote_mem_unmap(int fd, uint64_t rva, size_t size) { (void)fd; (void)rva; (void)size; return 0; }
"#;
    std::fs::write(&shim_c, shim_src).unwrap();
    let status = std::process::Command::new("cc")
        .args([
            "-O0",
            "-shared",
            "-fPIC",
            "-Wno-psabi",
            "-Wno-unused-function",
            "-Wno-unused-parameter",
            "-pthread",
        ])
        .arg(format!("-I{}", dsp_dir.display()))
        .arg(&shim_c)
        .arg("-o")
        .arg(&shim_so)
        .arg("-lm")
        .status()
        .unwrap();
    assert!(status.success(), "cc failed building libcdsprpc.so shim");

    let mut cfg = sample_qwen4_35b_cfg();
    cfg.num_hidden_layers = 2;
    cfg.recurrent_layers = vec![true, false];
    cfg.vocab_size = 128;
    cfg.hidden_size = 512;
    cfg.hc_count = 4;
    cfg.hc_lowrank = 256;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 128;
    cfg.rotary_dim = 64;
    cfg.ssm_num_k_heads = 2;
    cfg.ssm_num_v_heads = 4;
    cfg.ssm_state_size = 128;
    cfg.ssm_inner_size = 512;
    cfg.ssm_conv_kernel = 4;
    cfg.num_experts = 16;
    cfg.num_experts_per_tok = 2;
    cfg.moe_intermediate_size = 512;
    cfg.shared_expert_intermediate_size = 256;
    cfg.ple_layers = Vec::new();

    let mixed_codes = [0u8, 1, 2, 3, 4, 5, 6, 8, 15];
    let model_shared = tmp_dir.join("fitq_shared.aegon");
    write_e2e_fitq_pack(&model_shared, &cfg, true, &mixed_codes, &mixed_codes, None);
    let model_unrot = tmp_dir.join("fitq_unrot.aegon");
    write_e2e_fitq_pack(&model_unrot, &cfg, false, &[0, 2, 6, 8, 15], &[1, 3, 5, 10, 15], Some(1));

    let run_child = |tag: &str, model_p: &std::path::Path, mode: &str, step_link: &str, req_b: Option<&str>| -> (Vec<f32>, [u64; 6]) {
        let lp = tmp_dir.join(format!("logits_{tag}.bin"));
        let sp = tmp_dir.join(format!("stats_{tag}.txt"));
        let _ = std::fs::remove_file(&sp);
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.arg("--exact")
            .arg("qwen4_moe_dsp::tests::fitq_qwen4_moe_host_sim_e2e_parity")
            .arg("--nocapture")
            .env("LD_LIBRARY_PATH", &tmp_dir)
            .env("AEGON_TEST_FITQ_E2E_CHILD", "1")
            .env("AEGON_TEST_FITQ_MODEL", model_p)
            .env("AEGON_TEST_FITQ_DSP_DIR", &tmp_dir)
            .env("AEGON_TEST_FITQ_MODE", mode)
            .env("AEGON_TEST_FITQ_LOGITS", &lp)
            .env("AEGON_TEST_FITQ_STATS", &sp)
            .env("AEGON_STEP_LINK", step_link)
            .env("AEGON_HEXAGON_HMX", "0")
            .env("AEGON_HVX_UDMA", "0");
        if let Some(b) = req_b {
            cmd.env("AEGON_HEXAGON_PREFILL_B", b);
        } else {
            cmd.env_remove("AEGON_HEXAGON_PREFILL_B");
        }
        let out = cmd.output().unwrap();
        assert!(
            out.status.success(),
            "child {tag} failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let lb = std::fs::read(&lp).unwrap();
        let logits = lb
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let stats = if mode == "cpu" {
            [0u64; 6]
        } else {
            let txt = std::fs::read_to_string(&sp).unwrap_or_else(|_| "0 0 0 0 0 0".into());
            let v: Vec<u64> = txt.split_whitespace().map(|s| s.parse().unwrap()).collect();
            [v[0], v[1], v[2], v[3], v[4], v[5]]
        };
        (logits, stats)
    };

    let (cpu_l, _) = run_child("cpu", &model_shared, "cpu", "0", None);
    let (s_l, _) = run_child("single", &model_shared, "single", "0", None);
    let (sl_l, sl_st) = run_child("steplink", &model_shared, "steplink", "1", None);
    let (v4_l, _) = run_child("verify4", &model_shared, "verify4", "0", None);
    let (b32_l, b32_st) = run_child("b32", &model_shared, "b32", "0", Some("32"));
    let (b128_l, b128_st) = run_child("b128", &model_shared, "b128", "0", Some("128"));

    let v = cfg.vocab_size;
    let s_cpu = rel_l2(&s_l, &cpu_l);
    let sl_s = rel_l2(&sl_l, &s_l);
    let v4_s = rel_l2(&v4_l, &s_l);
    let b32_s = rel_l2(&b32_l, &s_l[2 * v..]);
    let b128_b32 = rel_l2(&b128_l, &b32_l);
    let s_last_cpu = rel_l2(&s_l[2 * v..], &cpu_l[2 * v..]);
    let b32_cpu = rel_l2(&b32_l, &cpu_l[2 * v..]);
    let b128_cpu = rel_l2(&b128_l, &cpu_l[2 * v..]);
    assert!(s_cpu < 5e-2, "single vs cpu rel_l2={s_cpu:.3e}");
    assert!(sl_s < 1e-5, "steplink vs single rel_l2={sl_s:.3e}");
    assert!(sl_st[5] > 0, "expected Method 27 step link to run, stats={sl_st:?}");
    assert!(v4_s < 1e-5, "verify4 vs single rel_l2={v4_s:.3e}");
    assert!(b32_s < 1e-5, "b32 vs single rel_l2={b32_s:.3e}");
    assert!(b32_cpu < 5e-2, "b32 vs cpu rel_l2={b32_cpu:.3e}");
    assert!(b32_st[1] == 0 && b32_st[2] == 0 && b32_st[3] == 32, "b32 stats={b32_st:?}");
    assert!(b128_cpu < 5e-2, "b128 vs cpu rel_l2={b128_cpu:.3e}");
    assert!(b128_st[1] > 0 && b128_st[2] > 0 && b128_st[4] == 128, "b128 stats={b128_st:?}");
    assert!(b128_b32 < 1e-5, "b128 vs b32 rel_l2={b128_b32:.3e}");
    for off in [0usize, v, 2 * v] {
        let arg_c = (0..v).max_by(|&a, &b| cpu_l[off + a].total_cmp(&cpu_l[off + b])).unwrap();
        let arg_s = (0..v).max_by(|&a, &b| s_l[off + a].total_cmp(&s_l[off + b])).unwrap();
        assert_eq!(arg_c, arg_s, "argmax mismatch at offset {off}");
    }

    let (ucpu_l, _) = run_child("ucpu", &model_unrot, "cpu", "0", None);
    let (us_l, _) = run_child("usingle", &model_unrot, "single", "0", None);
    let us_cpu = rel_l2(&us_l, &ucpu_l);
    assert!(us_cpu < 5e-2, "unrot single vs cpu rel_l2={us_cpu:.3e}");
    eprintln!(
        "fitq_e2e_parity: s_vs_cpu={s_cpu:.3e} last_vs_cpu={s_last_cpu:.3e} sl_vs_s={sl_s:.3e} v4_vs_s={v4_s:.3e} b32_vs_s={b32_s:.3e} b128_vs_b32={b128_b32:.3e} unrot_vs_cpu={us_cpu:.3e}"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn t3hc_q3g32_had6_budget_and_cpu_fallbacks_match_unrotated() {
    use aegon_core::format::{AegonWriter, ArchId, DType};
    use aegon_core::quant::{fwht_inplace, hadamard_rotate_rows, q3_g32_total_bytes, quantize_matrix_q3_g32};

    let mut bcfg = sample_qwen4_35b_cfg();
    bcfg.num_hidden_layers = 1;
    bcfg.num_experts = 4;
    bcfg.num_experts_per_tok = 2;
    bcfg.recurrent_layers = vec![false];
    bcfg.ple_layers = vec![];
    bcfg.tie_word_embeddings = false;
    let bhs = bcfg.hidden_size;
    let bhc = bcfg.hc_count;
    let bhc_hs = bcfg.hc_hidden_size();
    let blr = bcfg.hc_lowrank;
    let q_dim = bcfg.num_attention_heads * bcfg.head_dim;
    let kv_dim = bcfg.num_key_value_heads * bcfg.head_dim;
    let sh_inter = bcfg.shared_expert_intermediate_size;
    let inter = bcfg.moe_intermediate_size;
    let bpath = std::env::temp_dir().join(format!(
        "aegon_t3hc_budget_{}.aegon",
        std::process::id()
    ));
    {
        let mut wr = AegonWriter::create(&bpath, ArchId::QwenMoE, &bcfg.to_json_bytes(), b"").unwrap();
        let f32_z = |n: usize| vec![0u8; n * 4];
        let q3_z = |r: usize, c: usize| vec![0u8; q3_g32_total_bytes(r, c)];
        let rec = ExpertDType::Q2G64.record_bytes(bhs, inter);
        let p = "blk.0";
        wr.add_tensor_with_flags(&format!("{p}.hc_attn_norm.weight"), DType::F32, &[bhc_hs as u64], 0, &f32_z(bhc_hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.hc_attn_down_inject.weight"), DType::Q3G32, &[(blr + bhc) as u64, bhc_hs as u64], 6, &q3_z(blr + bhc, bhc_hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.hc_attn_up.weight"), DType::Q3G32, &[bhc_hs as u64, blr as u64], 6, &q3_z(bhc_hs, blr)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.attn_q_norm.weight"), DType::F32, &[bcfg.head_dim as u64], 0, &f32_z(bcfg.head_dim)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.attn_k_norm.weight"), DType::F32, &[bcfg.head_dim as u64], 0, &f32_z(bcfg.head_dim)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.attn_q.weight"), DType::Q3G32, &[(q_dim * 2) as u64, bhs as u64], 6, &q3_z(q_dim * 2, bhs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.attn_k.weight"), DType::Q3G32, &[kv_dim as u64, bhs as u64], 6, &q3_z(kv_dim, bhs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.attn_v.weight"), DType::Q3G32, &[kv_dim as u64, bhs as u64], 6, &q3_z(kv_dim, bhs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.attn_output.weight"), DType::Q3G32, &[bhs as u64, q_dim as u64], 6, &q3_z(bhs, q_dim)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.hc_ffn_norm.weight"), DType::F32, &[bhc_hs as u64], 0, &f32_z(bhc_hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.hc_ffn_down_inject.weight"), DType::Q3G32, &[(blr + bhc) as u64, bhc_hs as u64], 6, &q3_z(blr + bhc, bhc_hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.hc_ffn_up.weight"), DType::Q3G32, &[bhc_hs as u64, blr as u64], 6, &q3_z(bhc_hs, blr)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ffn_gate_inp.weight"), DType::F32, &[bcfg.num_experts as u64, bhs as u64], 0, &f32_z(bcfg.num_experts * bhs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ffn_gate_inp_shexp.weight"), DType::F32, &[bhs as u64], 0, &f32_z(bhs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ffn_gate_shexp.weight"), DType::Q3G32, &[sh_inter as u64, bhs as u64], 6, &q3_z(sh_inter, bhs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ffn_up_shexp.weight"), DType::Q3G32, &[sh_inter as u64, bhs as u64], 6, &q3_z(sh_inter, bhs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ffn_down_shexp.weight"), DType::Q3G32, &[bhs as u64, sh_inter as u64], 6, &q3_z(bhs, sh_inter)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.exps_q2g64"), DType::Q2G64, &[4, rec as u64], 6, &vec![0u8; 4 * rec]).unwrap();
        wr.add_tensor_with_flags("output_hc_norm.weight", DType::F32, &[bhc_hs as u64], 0, &f32_z(bhc_hs)).unwrap();
        wr.add_tensor_with_flags("output_hc_down.weight", DType::Q3G32, &[blr as u64, bhc_hs as u64], 6, &q3_z(blr, bhc_hs)).unwrap();
        wr.add_tensor_with_flags("output_hc_up.weight", DType::Q3G32, &[bhc_hs as u64, blr as u64], 6, &q3_z(bhc_hs, blr)).unwrap();
        wr.add_tensor_with_flags("output.weight", DType::Q3G32, &[bcfg.vocab_size as u64, bhs as u64], 6, &q3_z(bcfg.vocab_size, bhs)).unwrap();
        wr.finish().unwrap();
    }
    let bws = WeightSource::open(&bpath).unwrap();
    let _ = std::fs::remove_file(&bpath);
    let wb = qwen4_moe_static_weight_breakdown(&bws, &bcfg).unwrap();
    let expected_ohc = align_up(
        align_up(
            align_up((bhc_hs * 4) as u64, DATA_ALIGN)
                + bws.q4_soa_size_bytes("output_hc_down.weight").unwrap() as u64,
            DATA_ALIGN,
        ) + bws.q4_soa_size_bytes("output_hc_up.weight").unwrap() as u64,
        4096,
    );
    let expected_lm = align_up(bws.q4_soa_size_bytes("output.weight").unwrap() as u64, 4096);
    assert_eq!(wb.output_hc_bytes, expected_ohc);
    assert!(wb.trunk_plus_lm_bytes >= expected_ohc + expected_lm);

    let (_va, mut sess, _ctr, old_tmp) = make_tracking_step_link_session("t3hc_cpu_fb");
    let _ = std::fs::remove_file(&old_tmp);
    let cfg = sess.model.cfg.clone();
    let hs = cfg.hidden_size;
    let hc_hs = cfg.hc_hidden_size();
    let lr = cfg.hc_lowrank;
    let vocab = cfg.vocab_size;
    let had = 6u32;

    let gen_mat = |rows: usize, cols: usize, seed: u64| -> Vec<f32> {
        let mut st = seed;
        (0..rows * cols)
            .map(|_| {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                (((st & 0x00ff_ffff) as f32 / 8_388_608.0) - 1.0) * 0.35
            })
            .collect()
    };
    let w_down = gen_mat(lr, hc_hs, 0x1111_2222_3333_4444);
    let w_up = gen_mat(hc_hs, lr, 0x5555_6666_7777_8888);
    let w_lm = gen_mat(vocab, hs, 0x9999_aaaa_bbbb_cccc);
    let norm_w: Vec<f32> = (0..hc_hs).map(|i| 0.8 + 0.3 * (i as f32 * 0.19).sin()).collect();

    let mut w_down_rot = w_down.clone();
    hadamard_rotate_rows(&mut w_down_rot, lr, hc_hs, had);
    let mut w_up_rot = w_up.clone();
    hadamard_rotate_rows(&mut w_up_rot, hc_hs, lr, had);
    let mut w_lm_rot = w_lm.clone();
    hadamard_rotate_rows(&mut w_lm_rot, vocab, hs, had);

    let tok_json = r#"{"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":true},"model":{"type":"BPE","vocab":{"a":0},"merges":[]}}"#;
    let tok_bin = AegonTokenizer::compile_hf_json(tok_json.as_bytes()).unwrap();
    let make_model = |tag: &str, flags: u32, wd: &[f32], wu: &[f32], wl: &[f32]| {
        let p = std::env::temp_dir().join(format!(
            "aegon_t3hc_fb_{tag}_{}.aegon",
            std::process::id()
        ));
        {
            let mut wr = AegonWriter::create(&p, ArchId::QwenMoE, &cfg.to_json_bytes(), b"").unwrap();
            wr.add_tensor_with_flags(
                "output_hc_down.weight",
                DType::Q3G32,
                &[lr as u64, hc_hs as u64],
                flags,
                &quantize_matrix_q3_g32(wd, lr, hc_hs),
            )
            .unwrap();
            wr.add_tensor_with_flags(
                "output_hc_up.weight",
                DType::Q3G32,
                &[hc_hs as u64, lr as u64],
                flags,
                &quantize_matrix_q3_g32(wu, hc_hs, lr),
            )
            .unwrap();
            wr.add_tensor_with_flags(
                "output.weight",
                DType::Q3G32,
                &[vocab as u64, hs as u64],
                flags,
                &quantize_matrix_q3_g32(wl, vocab, hs),
            )
            .unwrap();
            wr.finish().unwrap();
        }
        let weights = WeightSource::open(&p).unwrap();
        let _ = std::fs::remove_file(&p);
        Arc::new(Qwen4MoeHexagonModel {
            weights,
            cfg: cfg.clone(),
            tokenizer: AegonTokenizer::from_bytes(&tok_bin).unwrap(),
            rpc: Arc::clone(&sess.model.rpc),
            dsp_handle: 1,
            vtcm_bytes: 0,
            va_window_bytes: HEXAGON_MAX_MAPPED_RPCMEM_BYTES,
            dsp_lease: DspResourceLease::new(4, 8 * 1024 * 1024, false, false, true),
            slabs: Vec::new(),
            layer_descs: vec![Qwen4LayerDesc::default(); cfg.num_hidden_layers],
            expert_names: Vec::new(),
            max_expert_bytes: 0,
            ple_weights: (0..cfg.num_hidden_layers).map(|_| None).collect(),
            output_hc_norm: norm_w.clone(),
            output_hc_down: "output_hc_down.weight".to_string(),
            output_hc_up: "output_hc_up.weight".to_string(),
            output_hc_ptr: std::ptr::null_mut(),
            output_hc_size: 0,
            output_hc_dsp_va: 0,
            output_hc_norm_off: 0,
            output_hc_down_qs_off: 0,
            output_hc_down_sc_off: 0,
            output_hc_up_qs_off: 0,
            output_hc_up_sc_off: 0,
            ple_dsp_ptr: std::ptr::null_mut(),
            ple_dsp_size: 0,
            ple_dsp_va: 0,
            ple_norm_key_off: 0,
            ple_key_qs_off: 0,
            ple_key_sc_off: 0,
            ple_val_qs_off: 0,
            ple_val_sc_off: 0,
            ple_val_out_off: 0,
            lm_head_name: "output.weight".to_string(),
            lm_head_ptr: std::ptr::null_mut(),
            lm_head_size: 0,
            lm_head_dsp_va: 0,
            lm_head_sc_off: 0,
            kv_format: KvFormat::F16,
            state_layout: sess.model.state_layout.clone(),
            state_total_bytes: sess.model.state_total_bytes,
            layer_snap_offs: Vec::new(),
            layer_dn_idx: vec![None; cfg.num_hidden_layers],
            snap_step_stride: 0,
            n_recurrent: 0,
            snap_input_row_bytes: 0,
            restore_entries: Vec::new(),
            can_batch_method16: false,
            inv_freq: Vec::new(),
            mem_at_load: None,
            aux_tap_tracker: AuxTapOwnerTracker::new(),
        })
    };

    let m_rot = make_model("rot", had, &w_down_rot, &w_up_rot, &w_lm_rot);
    let m_unrot = make_model("unrot", 0, &w_down, &w_up, &w_lm);
    assert!(m_rot.lm_head_dsp_info_any().is_none());

    let h_in: Vec<f32> = gen_mat(1, hc_hs, 0xdead_beef_cafe_babe);
    let mut mixed_rot = vec![0.0f32; hs];
    let mut mixed_unrot = vec![0.0f32; hs];
    sess.collapse_output_hc_single(&m_rot, &h_in, &mut mixed_rot).unwrap();
    let mut expected_norm = vec![0.0f32; hc_hs];
    group_rmsnorm(&h_in, &norm_w, hs, cfg.rms_norm_eps, &mut expected_norm);
    assert_eq!(sess.hc_norm_buf, expected_norm);
    let norm_after_rot = sess.hc_norm_buf.clone();
    sess.collapse_output_hc_single(&m_unrot, &h_in, &mut mixed_unrot).unwrap();
    assert_eq!(norm_after_rot, expected_norm);

    let mut exact_down_rot = expected_norm.clone();
    fwht_inplace(&mut exact_down_rot, had);
    let mut q_hc = vec![0i8; hc_hs];
    let mut sc_hc = vec![0.0f32; hc_hs / 32];
    let mut sum_hc = vec![0i32; hc_hs / 32];
    quantize_act_q8_g32(&exact_down_rot, &mut q_hc, &mut sc_hc, &mut sum_hc);
    let mut exact_down_out = vec![0.0f32; lr];
    gemv_view_pool(&sess.pool, m_rot.weights.matrix("output_hc_down.weight").unwrap(), &exact_down_rot, &q_hc, &sc_hc, &sum_hc, &mut exact_down_out);
    let inv_hc = 1.0 / (cfg.hc_count as f32);
    for v in &mut exact_down_out {
        *v = silu(*v * inv_hc);
    }
    fwht_inplace(&mut exact_down_out, had);
    let mut q_lr = vec![0i8; lr];
    let mut sc_lr = vec![0.0f32; lr / 32];
    let mut sum_lr = vec![0i32; lr / 32];
    quantize_act_q8_g32(&exact_down_out, &mut q_lr, &mut sc_lr, &mut sum_lr);
    let mut exact_up_out = vec![0.0f32; hc_hs];
    gemv_view_pool(&sess.pool, m_rot.weights.matrix("output_hc_up.weight").unwrap(), &exact_down_out, &q_lr, &sc_lr, &sum_lr, &mut exact_up_out);
    let mut mixed_exact = vec![0.0f32; hs];
    for s in 0..cfg.hc_count {
        let off = s * hs;
        for d in 0..hs {
            mixed_exact[d] += sigmoid(exact_up_out[off + d]) * expected_norm[off + d];
        }
    }
    for d in 0..hs {
        mixed_exact[d] *= inv_hc;
    }
    assert_eq!(mixed_rot, mixed_exact);

    let ohc_err = rel_l2(&mixed_rot, &mixed_unrot);
    assert!(ohc_err < 2.5e-1, "output_hc had=6 vs unrot rel_l2={ohc_err:.4e}");

    let lm_in: Vec<f32> = gen_mat(1, hs, 0x0fed_cba9_8765_4321);
    sess.mixed_in.copy_from_slice(&lm_in);
    sess.invoke_lm_head_full_single(&m_rot).unwrap();
    assert_eq!(sess.mixed_in, lm_in);
    let logits_rot = sess.logits.clone();

    sess.invoke_lm_head_full_single(&m_unrot).unwrap();
    let logits_unrot = sess.logits.clone();

    let mut lm_in_rot = lm_in.clone();
    fwht_inplace(&mut lm_in_rot, had);
    let mut q_lm = vec![0i8; hs];
    let mut sc_lm = vec![0.0f32; hs / 32];
    let mut sum_lm = vec![0i32; hs / 32];
    quantize_act_q8_g32(&lm_in_rot, &mut q_lm, &mut sc_lm, &mut sum_lm);
    let mut logits_exact = vec![0.0f32; vocab];
    gemv_view_pool(&sess.pool, m_rot.weights.matrix("output.weight").unwrap(), &lm_in_rot, &q_lm, &sc_lm, &sum_lm, &mut logits_exact);
    assert_eq!(logits_rot, logits_exact);

    let lm_err = rel_l2(&logits_rot, &logits_unrot);
    assert!(lm_err < 2.5e-1, "lm_head had=6 vs unrot rel_l2={lm_err:.4e}");

    sess.verify_mixed_b.resize(2 * hs, 0.0);
    sess.verify_mixed_b[..hs].copy_from_slice(&lm_in);
    sess.verify_mixed_b[hs..2 * hs].copy_from_slice(&lm_in);
    sess.invoke_lm_head_full_batch(&m_rot, 2).unwrap();
    assert_eq!(&sess.verify_logits_batch[..vocab], logits_rot.as_slice());
    assert_eq!(&sess.verify_logits_batch[vocab..2 * vocab], logits_rot.as_slice());
}

#[test]
fn fitq_budget_does_not_add_extra_4k_page_for_unpadded_payloads() {
    let mut cfg = sample_qwen4_35b_cfg();
    cfg.num_hidden_layers = 2;
    cfg.num_experts = 4;
    cfg.num_experts_per_tok = 2;
    cfg.hidden_size = 512;
    cfg.hc_lowrank = 256;
    cfg.ssm_inner_size = 512;
    cfg.ssm_num_v_heads = 4;
    cfg.ssm_num_k_heads = 4;
    cfg.ssm_state_size = 64;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 128;
    cfg.rotary_dim = 64;
    cfg.shared_expert_intermediate_size = 512;
    cfg.moe_intermediate_size = 256;
    cfg.vocab_size = 128;
    cfg.ple_layers.clear();
    cfg.recurrent_layers = vec![true, false];

    let path = std::env::temp_dir().join(format!(
        "aegon_fitq_budget_no_extra_4k_{}.aegon",
        std::process::id()
    ));
    write_e2e_fitq_pack(&path, &cfg, true, &[3], &[3], Some(128));
    let weights = WeightSource::open(&path).unwrap();

    let pc_spec = aegon_core::moe_ram_tier::PageCacheSpec::from_weights(
        &weights,
        cfg.num_hidden_layers,
        cfg.num_experts,
    )
    .expect("PageCacheSpec::from_weights must support FITQ archives");
    assert_eq!(pc_spec.locations.len(), cfg.num_hidden_layers * cfg.num_experts);
    for l in 0..cfg.num_hidden_layers {
        for e in 0..cfg.num_experts {
            let loc = weights.fitq_expert_location(l, e).unwrap();
            let entry = pc_spec.locations[l * cfg.num_experts + e];
            assert_eq!(entry.file_offset, loc.file_offset);
            assert_eq!(entry.payload_len as usize, loc.payload_len);
            assert_eq!(entry.padded_len as usize, loc.padded_len);
        }
    }
    let _ = std::fs::remove_file(&path);

    let max_payload = weights.max_expert_bytes();
    let max_padded = weights.max_expert_padded_bytes();
    assert_ne!(max_payload % 4096, 0, "test expects non-4K-multiple FITQ payload");
    assert_eq!(max_padded as u64, align_up(max_payload as u64, 4096));

    let wb = qwen4_moe_static_weight_breakdown(&weights, &cfg).unwrap();
    let expected_stride = align_up((max_payload + 128) as u64, 4096);
    assert_eq!(wb.max_expert_bytes, max_payload);
    assert_eq!(wb.slot_stride, expected_stride);
    assert_eq!(wb.slot_stride, max_padded as u64);

    let en0 = inspect_layer_experts(&weights, &cfg, 0).unwrap();
    assert_eq!(
        HexagonExpertCache::slot_stride_for(en0.max_payload_bytes()) as u64,
        wb.slot_stride
    );
}

#[test]
fn choose_prefill_batch_multi_tight_ram_8bucket_keeps_b128() {
    let mut cfg = sample_qwen4_35b_cfg();
    cfg.num_experts = 512;
    cfg.num_experts_per_tok = 8;
    let fitq_en = ExpertNames {
        is_aegon_q2g32: false,
        is_aegon_q2g64: false,
        is_aegon_3d: false,
        is_fitq: true,
        fitq_shared_gu_in: true,
        fitq_payload_bytes: Some(vec![64 * 1024; cfg.num_experts]),
        aegon_homo_dtype: None,
        aegon_mixed_dtypes: None,
        exp_fmt: Q4_EXP_MODE_FITQ,
        down_fmt: Q4_EXP_MODE_FITQ,
        hs: cfg.hidden_size,
        inter: cfg.moe_intermediate_size,
        exps_had_log2: 0,
        gate: String::new(),
        up: String::new(),
        down: String::new(),
        gate_is_q4k: false,
        up_is_q4k: false,
        down_is_q4k: false,
        gate_bytes: 0,
        up_bytes: 0,
        down_bytes: 0,
    };
    let layers = [fitq_en];
    let caps = [40usize, 52, 60, 72, 84, 96, 64, 48];
    let max_layer = [180usize, 160, 140, 120, 180, 200, 150, 90];
    assert!(q4p_big_batch_fits_l2_ex(&cfg, 128, false, true, true));
    assert!(q4p_big_batch_fits_l2_ex(&cfg, 256, false, true, true));
    assert!(q4p_big_batch_fits_l2_ex(&cfg, 512, false, true, true));
    assert_eq!(
        choose_prefill_batch_multi(
            &cfg,
            &layers,
            false,
            Some((&caps, &max_layer)),
            caps.iter().sum(),
            None,
        ),
        PrefillBatchChoice {
            used: 512,
            requested: 512,
        }
    );
    assert_eq!(
        choose_prefill_batch_multi(
            &cfg,
            &layers,
            false,
            Some((&caps, &max_layer)),
            caps.iter().sum(),
            Some(64),
        ),
        PrefillBatchChoice {
            used: 64,
            requested: 64,
        }
    );
    assert_eq!(
        choose_prefill_batch_multi(
            &cfg,
            &layers,
            false,
            Some((&caps, &max_layer)),
            caps.iter().sum(),
            Some(256),
        ),
        PrefillBatchChoice {
            used: 256,
            requested: 256,
        }
    );
    let zero_active_caps = [40usize, 0, 60, 72, 84, 96, 64, 48];
    assert_eq!(
        choose_prefill_batch_multi(
            &cfg,
            &layers,
            false,
            Some((&zero_active_caps, &max_layer)),
            zero_active_caps.iter().sum(),
            None,
        ),
        PrefillBatchChoice {
            used: 0,
            requested: 512,
        }
    );
    let zero_inactive_caps = [40usize, 0, 60, 72, 84, 96, 64, 48];
    let zero_inactive_ml = [180usize, 0, 140, 120, 180, 200, 150, 90];
    assert_eq!(
        choose_prefill_batch_multi(
            &cfg,
            &layers,
            false,
            Some((&zero_inactive_caps, &zero_inactive_ml)),
            zero_inactive_caps.iter().sum(),
            None,
        ),
        PrefillBatchChoice {
            used: 512,
            requested: 512,
        }
    );
    assert_eq!(
        choose_prefill_batch_multi(&cfg, &layers, false, None, 1, None),
        PrefillBatchChoice {
            used: 512,
            requested: 512,
        }
    );
    assert_eq!(
        choose_prefill_batch_multi(&cfg, &layers, false, None, 0, None),
        PrefillBatchChoice {
            used: 0,
            requested: 512,
        }
    );
}

#[test]
fn rejects_non_dividing_hadamard_log2_at_load_and_host_fallback() {
    use aegon_core::format::{AegonWriter, ArchId, DType};
    use aegon_core::quant::{q3_g32_total_bytes, q4_g32_total_bytes};

    assert_eq!(validate_host_had_log2("ok_zero", 0, 64).unwrap(), 0);
    assert_eq!(validate_host_had_log2("ok_div", 6, 64).unwrap(), 6);
    assert!(validate_host_had_log2("bad_div", 7, 64).is_err());
    assert!(validate_host_had_log2("bad_zero_cols", 6, 0).is_err());
    assert!(validate_host_had_log2("bad_shift", usize::BITS, 256).is_err());

    let mut cfg = sample_qwen4_35b_cfg();
    cfg.num_hidden_layers = 1;
    cfg.num_experts = 2;
    cfg.num_experts_per_tok = 1;
    cfg.hidden_size = 256;
    cfg.hc_count = 1;
    cfg.hc_lowrank = 64;
    cfg.num_attention_heads = 2;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 128;
    cfg.rotary_dim = 64;
    cfg.shared_expert_intermediate_size = 256;
    cfg.moe_intermediate_size = 128;
    cfg.vocab_size = 64;
    cfg.ple_layers = vec![0];
    cfg.ple_ngram_size = 2;
    cfg.ple_heads_per_ngram = 1;
    cfg.ple_head_dim = 64;
    cfg.recurrent_layers = vec![false];

    let build_bad_archive = |tag: &str, ohc_up_had: u32, ple_key_had: u32| -> WeightSource {
        let hs = cfg.hidden_size;
        let hc_hs = cfg.hc_hidden_size();
        let lr = cfg.hc_lowrank;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let sh_inter = cfg.shared_expert_intermediate_size;
        let ple_dim = cfg.ple_embed_dim();
        let p = "blk.0";
        let path = std::env::temp_dir().join(format!(
            "aegon_bad_had_{tag}_{}.aegon",
            std::process::id()
        ));
        let mut wr = AegonWriter::create(&path, ArchId::QwenMoE, &cfg.to_json_bytes(), b"").unwrap();
        let zf32 = |n: usize| vec![0u8; n * 4];
        let zq4 = |r: usize, c: usize| vec![0u8; q4_g32_total_bytes(r, c)];
        let zq3 = |r: usize, c: usize| vec![0u8; q3_g32_total_bytes(r, c)];
        wr.add_tensor_with_flags("token_embd.weight", DType::F32, &[cfg.vocab_size as u64, hs as u64], 0, &zf32(cfg.vocab_size * hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.hc_attn_norm.weight"), DType::F32, &[hc_hs as u64], 0, &zf32(hc_hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.hc_attn_down_inject.weight"), DType::Q4G32, &[(lr + cfg.hc_count) as u64, hc_hs as u64], 0, &zq4(lr + cfg.hc_count, hc_hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.hc_attn_up.weight"), DType::Q4G32, &[hc_hs as u64, lr as u64], 0, &zq4(hc_hs, lr)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.attn_q_norm.weight"), DType::F32, &[cfg.head_dim as u64], 0, &zf32(cfg.head_dim)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.attn_k_norm.weight"), DType::F32, &[cfg.head_dim as u64], 0, &zf32(cfg.head_dim)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.attn_q.weight"), DType::Q4G32, &[(q_dim * 2) as u64, hs as u64], 0, &zq4(q_dim * 2, hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.attn_k.weight"), DType::Q4G32, &[kv_dim as u64, hs as u64], 0, &zq4(kv_dim, hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.attn_v.weight"), DType::Q4G32, &[kv_dim as u64, hs as u64], 0, &zq4(kv_dim, hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.attn_output.weight"), DType::Q4G32, &[hs as u64, q_dim as u64], 0, &zq4(hs, q_dim)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.hc_ffn_norm.weight"), DType::F32, &[hc_hs as u64], 0, &zf32(hc_hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.hc_ffn_down_inject.weight"), DType::Q4G32, &[(lr + cfg.hc_count) as u64, hc_hs as u64], 0, &zq4(lr + cfg.hc_count, hc_hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.hc_ffn_up.weight"), DType::Q4G32, &[hc_hs as u64, lr as u64], 0, &zq4(hc_hs, lr)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ffn_gate_inp.weight"), DType::F32, &[cfg.num_experts as u64, hs as u64], 0, &zf32(cfg.num_experts * hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ffn_gate_inp_shexp.weight"), DType::F32, &[hs as u64], 0, &zf32(hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ffn_gate_shexp.weight"), DType::Q4G32, &[sh_inter as u64, hs as u64], 0, &zq4(sh_inter, hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ffn_up_shexp.weight"), DType::Q4G32, &[sh_inter as u64, hs as u64], 0, &zq4(sh_inter, hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ffn_down_shexp.weight"), DType::Q4G32, &[hs as u64, sh_inter as u64], 0, &zq4(hs, sh_inter)).unwrap();
        let rec_b = ExpertDType::Q2G64.record_bytes(hs, cfg.moe_intermediate_size);
        let stride = align_up(rec_b as u64, 4096) as usize;
        wr.add_tensor_with_flags(&format!("{p}.exps_q2g64"), DType::Q2G64, &[cfg.num_experts as u64, stride as u64], aegon_core::format::TENSOR_FLAG_EXPERT_ALIGN_4K, &vec![0u8; cfg.num_experts * stride]).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ple_norm_key.weight"), DType::F32, &[hc_hs as u64], 0, &zf32(hc_hs)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ple_key.weight"), DType::Q3G32, &[hc_hs as u64, ple_dim as u64], ple_key_had, &zq3(hc_hs, ple_dim)).unwrap();
        wr.add_tensor_with_flags(&format!("{p}.ple_value.weight"), DType::Q3G32, &[hs as u64, ple_dim as u64], 0, &zq3(hs, ple_dim)).unwrap();
        wr.add_tensor_with_flags("output_hc_norm.weight", DType::F32, &[hc_hs as u64], 0, &zf32(hc_hs)).unwrap();
        wr.add_tensor_with_flags("output_hc_down.weight", DType::Q3G32, &[lr as u64, hc_hs as u64], 0, &zq3(lr, hc_hs)).unwrap();
        wr.add_tensor_with_flags("output_hc_up.weight", DType::Q3G32, &[hc_hs as u64, lr as u64], ohc_up_had, &zq3(hc_hs, lr)).unwrap();
        wr.add_tensor_with_flags("output.weight", DType::Q3G32, &[cfg.vocab_size as u64, hs as u64], 0, &zq3(cfg.vocab_size, hs)).unwrap();
        wr.finish().unwrap();
        let ws = WeightSource::open(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        ws
    };

    let ws_ok = build_bad_archive("ok", 6, 6);
    assert!(qwen4_moe_static_weight_breakdown(&ws_ok, &cfg).is_ok());

    let ws_bad_ohc = build_bad_archive("ohc", 7, 0);
    let err_ohc = qwen4_moe_static_weight_breakdown(&ws_bad_ohc, &cfg)
        .err()
        .expect("expected error for output_hc_up non-dividing hadamard_log2");
    assert!(err_ohc.contains("output_hc_up.weight"), "got: {err_ohc}");

    let ws_bad_ple = build_bad_archive("ple", 0, 7);
    let err_ple = qwen4_moe_static_weight_breakdown(&ws_bad_ple, &cfg)
        .err()
        .expect("expected error for ple_key non-dividing hadamard_log2");
    assert!(err_ple.contains("ple_key.weight"), "got: {err_ple}");
}

#[test]
fn partition_prefill_waves_prioritizes_t1_hits_and_respects_caps() {
    let n_layers = 2usize;
    let n_experts = 16usize;
    let top_k = 2usize;
    let caps = vec![2usize, 3, 2, 2];
    let mut key_classes = vec![0u8; n_layers * n_experts];
    for e in 0..n_experts {
        let cls = match e {
            0..=1 => 0u8,
            2..=9 => 1u8,
            10..=12 => 2u8,
            _ => 3u8,
        };
        key_classes[e] = cls;
        key_classes[n_experts + e] = cls;
    }

    let mut eng = HexagonCacheEngine::new_multi_pool(
        n_layers,
        n_experts,
        top_k,
        caps.clone(),
        key_classes.clone(),
        4096,
        1,
        None,
        None,
        vec![4096; n_layers],
    );

    let mut init_plan = GroupedPlan::with_capacity(n_experts, 8);
    eng.cache
        .plan_grouped(
            0,
            &[
                ExpertAssignment {
                    token: 0,
                    expert: 7,
                    weight: 0.5,
                },
                ExpertAssignment {
                    token: 0,
                    expert: 9,
                    weight: 0.5,
                },
            ],
            &mut init_plan,
        )
        .unwrap();
    assert!(eng.cache.peek(0, 7).is_some());
    assert!(eng.cache.peek(0, 9).is_some());

    let mut routes = Vec::new();
    for (t, (e0, e1)) in [
        (2u32, 3u32),
        (4, 5),
        (6, 7),
        (8, 9),
        (0, 10),
        (1, 11),
        (12, 13),
        (3, 5),
    ]
    .into_iter()
    .enumerate()
    {
        let mut r = Qwen4RouteOut::default();
        r.top_idx[0] = e0;
        r.top_idx[1] = e1;
        r.top_w[0] = 0.25 + t as f32 * 0.01;
        r.top_w[1] = 0.75 - t as f32 * 0.01;
        routes.push(r);
    }

    let waves = eng.partition_prefill_waves(0, &routes, top_k);
    assert_eq!(waves.len(), 3, "8 unique experts in cap=3 bucket => 3 waves");

    let mut wave0_b1: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
    let mut all_assigns: Vec<(u32, u32, u32)> = Vec::new();
    for (wi, w) in waves.iter().enumerate() {
        let mut per_cls: Vec<std::collections::BTreeSet<u32>> =
            (0..caps.len()).map(|_| std::collections::BTreeSet::new()).collect();
        for a in w {
            let cls = key_classes[a.expert as usize] as usize;
            per_cls[cls].insert(a.expert);
            if wi == 0 && cls == 1 {
                wave0_b1.insert(a.expert);
            }
            all_assigns.push((a.token, a.expert, a.weight.to_bits()));
        }
        for (cls, set) in per_cls.iter().enumerate() {
            assert!(
                set.len() <= caps[cls],
                "wave {wi} class {cls} has {} unique > cap {}",
                set.len(),
                caps[cls]
            );
        }
    }
    assert!(wave0_b1.contains(&7), "T1 hit expert 7 must be in wave 0: {wave0_b1:?}");
    assert!(wave0_b1.contains(&9), "T1 hit expert 9 must be in wave 0: {wave0_b1:?}");
    assert_eq!(wave0_b1.len(), 3);

    let mut expected_assigns: Vec<(u32, u32, u32)> = Vec::new();
    for (t, r) in routes.iter().enumerate() {
        for k in 0..top_k {
            expected_assigns.push((t as u32, r.top_idx[k], r.top_w[k].to_bits()));
        }
    }
    all_assigns.sort_unstable();
    expected_assigns.sort_unstable();
    assert_eq!(all_assigns, expected_assigns);
}

#[test]
fn fitq_tight_ram_multiwave_b128_matches_b32_and_b1_bit_exact_on_dsp_sim() {
    if std::env::var("AEGON_TEST_FITQ_MW_CHILD").is_ok() {
        let model_path = std::env::var("AEGON_TEST_FITQ_MW_MODEL").unwrap();
        let dsp_dir = std::env::var("AEGON_TEST_FITQ_MW_DSP_DIR").unwrap();
        let mode = std::env::var("AEGON_TEST_FITQ_MW_MODE").unwrap();
        let out_path = std::env::var("AEGON_TEST_FITQ_MW_LOGITS").unwrap();
        let ws = WeightSource::open(std::path::Path::new(&model_path)).unwrap();
        let model = Arc::new(Qwen4MoeHexagonModel::load(ws, &dsp_dir, 256).unwrap());
        let mut sess = Qwen4MoeHexagonSession::new(model, 256, 2).unwrap();
        if mode == "b128_tight" {
            let (old_caps, new_caps) = {
                let meta = sess
                    .expert_cache
                    .multi_pool
                    .as_ref()
                    .expect("expected multi-pool FITQ cache");
                let old_caps: Vec<usize> = meta.pool_storage.iter().map(Vec::len).collect();
                let new_caps = vec![1usize; old_caps.len()];
                (old_caps, new_caps)
            };
            sess.expert_cache.engine.drain_prefetches();
            let meta = sess.expert_cache.multi_pool.as_mut().unwrap();
            for (c, &nc) in new_caps.iter().enumerate() {
                meta.pool_storage[c].truncate(nc);
            }
            sess.expert_cache.storage.clear();
            for ps in &meta.pool_storage {
                sess.expert_cache.storage.extend_from_slice(ps);
            }
            sess.expert_cache
                .engine
                .resize_multi_pool_slots(&old_caps, &new_caps, &new_caps);
            let (caps_after, _, max_layer_after) = sess.expert_cache.multi_pool_info().unwrap();
            assert!(caps_after.iter().all(|&c| c == 1), "caps={caps_after:?}");
            assert!(
                max_layer_after.iter().any(|&ml| ml > 1),
                "max_layer={max_layer_after:?}"
            );
            assert!(sess.can_speculative_verify(4));
        }
        let prompt: Vec<u32> = (0u32..136u32).map(|i| i % 64).collect();
        match mode.as_str() {
            "b1" => {
                for (i, &tok) in prompt.iter().enumerate() {
                    let want = i + 1 == prompt.len();
                    sess.forward_token(tok, want).unwrap();
                }
            }
            "b32" | "b128_tight" => {
                sess.prefill_tokens(&prompt).unwrap();
            }
            other => panic!("unknown mode {other}"),
        }
        assert!(sess.logits_valid);
        assert!(sess.logits.iter().all(|v| v.is_finite()));
        let mut b = Vec::with_capacity(sess.logits.len() * 4);
        for &v in &sess.logits {
            b.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        std::fs::write(&out_path, &b).unwrap();
        return;
    }

    let tmp_dir = std::env::temp_dir().join(format!("aegon_fitq_mw_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dsp_dir = manifest_dir.join("../../dsp/aegon_dsp");
    let shim_c = tmp_dir.join("cdsprpc_shim.c");
    let shim_so = tmp_dir.join("libcdsprpc.so");
    let shim_src = r#"
#define _GNU_SOURCE
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include "aegon_dsp_skel.c"

static pthread_mutex_t g_rpc_mu = PTHREAD_MUTEX_INITIALIZER;
static struct { void *ptr; size_t sz; } g_allocs[4096];
static uint64_t g_op1 = 0, g_op3 = 0, g_op4 = 0, g_op4_red = 0, g_max_op1 = 0, g_max_op4 = 0;

static void write_stats(void) {
    const char *p = getenv("AEGON_TEST_FITQ_MW_STATS");
    if (!p || !*p) return;
    FILE *f = fopen(p, "w");
    if (!f) return;
    fprintf(f, "%llu %llu %llu %llu %llu %llu\n",
        (unsigned long long)g_op1, (unsigned long long)g_op3, (unsigned long long)g_op4,
        (unsigned long long)g_op4_red, (unsigned long long)g_max_op1, (unsigned long long)g_max_op4);
    fclose(f);
}

void rpcmem_init(void) {}
int remote_session_control(uint32_t req, void *data, uint32_t len) { (void)req; (void)data; (void)len; return 0; }
int remote_handle64_open(const char *uri, uint64_t *h) { (void)uri; *h = 1; return 0; }
int remote_handle64_close(uint64_t h) { (void)h; write_stats(); return 0; }
int remote_handle64_control(uint64_t h, uint32_t req, void *data, uint32_t len) { (void)h; (void)req; (void)data; (void)len; return 0; }
int remote_handle64_invoke(uint64_t h, uint32_t sc, remote_arg *pra) {
    pthread_mutex_lock(&g_rpc_mu);
    uint32_t m = (sc >> 24) & 0x1fu;
    if (m == 16u && pra && pra[0].buf.pv && pra[0].buf.nLen >= 12u) {
        const qwen4_prefill_desc_t *d = (const qwen4_prefill_desc_t *)pra[0].buf.pv;
        if (d->op_code == 1u) { g_op1++; if (d->batch > g_max_op1) g_max_op1 = d->batch; }
        else if (d->op_code == 3u) { g_op3++; }
        else if (d->op_code == 4u) {
            g_op4++;
            if (d->flags & 2u) g_op4_red++;
            if (d->batch > g_max_op4) g_max_op4 = d->batch;
        }
    }
    int rc = aegon_dsp_skel_handle_invoke(h, sc, pra);
    write_stats();
    pthread_mutex_unlock(&g_rpc_mu);
    return rc;
}
void *rpcmem_alloc2(int heap, uint32_t flags, size_t size) {
    (void)heap; (void)flags;
    size_t sz = ((size ? size : 4096u) + 4095u) & ~4095u;
    void *p = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0);
    if (p == MAP_FAILED) return NULL;
    pthread_mutex_lock(&g_rpc_mu);
    for (int i = 0; i < 4096; i++) {
        if (!g_allocs[i].ptr) { g_allocs[i].ptr = p; g_allocs[i].sz = sz; break; }
    }
    pthread_mutex_unlock(&g_rpc_mu);
    return p;
}
void *rpcmem_alloc(int heap, uint32_t flags, int size) { return size < 0 ? NULL : rpcmem_alloc2(heap, flags, (size_t)size); }
void rpcmem_free(void *ptr) {
    if (!ptr) return;
    pthread_mutex_lock(&g_rpc_mu);
    for (int i = 0; i < 4096; i++) {
        if (g_allocs[i].ptr == ptr) {
            munmap(ptr, g_allocs[i].sz);
            g_allocs[i].ptr = NULL;
            g_allocs[i].sz = 0;
            break;
        }
    }
    pthread_mutex_unlock(&g_rpc_mu);
}
int rpcmem_to_fd(void *ptr) { (void)ptr; return 1; }
int remote_mem_map(int fd, int flags, int attrs, uint64_t vaddr, size_t size, uint64_t *out_rva) {
    (void)fd; (void)flags; (void)attrs;
    if (vaddr == 0 || vaddr + size > 0xffffffffULL) return -12;
    *out_rva = vaddr;
    return 0;
}
int remote_mem_unmap(int fd, uint64_t rva, size_t size) { (void)fd; (void)rva; (void)size; return 0; }
"#;
    std::fs::write(&shim_c, shim_src).unwrap();
    let status = std::process::Command::new("cc")
        .args([
            "-O0",
            "-shared",
            "-fPIC",
            "-Wno-psabi",
            "-Wno-unused-function",
            "-Wno-unused-parameter",
            "-pthread",
        ])
        .arg(format!("-I{}", dsp_dir.display()))
        .arg(&shim_c)
        .arg("-o")
        .arg(&shim_so)
        .arg("-lm")
        .status()
        .unwrap();
    assert!(status.success(), "cc failed building libcdsprpc.so shim");

    let mut cfg = sample_qwen4_35b_cfg();
    cfg.num_hidden_layers = 2;
    cfg.recurrent_layers = vec![true, false];
    cfg.vocab_size = 128;
    cfg.hidden_size = 512;
    cfg.hc_count = 4;
    cfg.hc_lowrank = 256;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 128;
    cfg.rotary_dim = 64;
    cfg.ssm_num_k_heads = 2;
    cfg.ssm_num_v_heads = 4;
    cfg.ssm_state_size = 128;
    cfg.ssm_inner_size = 512;
    cfg.ssm_conv_kernel = 4;
    cfg.num_experts = 16;
    cfg.num_experts_per_tok = 4;
    cfg.moe_intermediate_size = 512;
    cfg.shared_expert_intermediate_size = 256;
    cfg.ple_layers = Vec::new();

    let mixed_codes = [0u8, 1, 2, 3, 4, 5, 6, 8, 15];
    let model_path = tmp_dir.join("fitq_mw.aegon");
    write_e2e_fitq_pack(&model_path, &cfg, true, &mixed_codes, &mixed_codes, None);

    let run_child = |tag: &str, mode: &str, req_b: Option<&str>| -> (Vec<f32>, [u64; 6]) {
        let lp = tmp_dir.join(format!("logits_{tag}.bin"));
        let sp = tmp_dir.join(format!("stats_{tag}.txt"));
        let _ = std::fs::remove_file(&sp);
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.arg("--exact")
            .arg("qwen4_moe_dsp::tests::fitq_tight_ram_multiwave_b128_matches_b32_and_b1_bit_exact_on_dsp_sim")
            .arg("--nocapture")
            .env("LD_LIBRARY_PATH", &tmp_dir)
            .env("AEGON_TEST_FITQ_MW_CHILD", "1")
            .env("AEGON_TEST_FITQ_MW_MODEL", &model_path)
            .env("AEGON_TEST_FITQ_MW_DSP_DIR", &tmp_dir)
            .env("AEGON_TEST_FITQ_MW_MODE", mode)
            .env("AEGON_TEST_FITQ_MW_LOGITS", &lp)
            .env("AEGON_TEST_FITQ_MW_STATS", &sp)
            .env("AEGON_STEP_LINK", "0")
            .env("AEGON_HEXAGON_HMX", "0")
            .env("AEGON_HVX_UDMA", "0");
        if let Some(b) = req_b {
            cmd.env("AEGON_HEXAGON_PREFILL_B", b);
        } else {
            cmd.env_remove("AEGON_HEXAGON_PREFILL_B");
        }
        let out = cmd.output().unwrap();
        assert!(
            out.status.success(),
            "child {tag} failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let lb = std::fs::read(&lp).unwrap();
        let logits = lb
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let txt = std::fs::read_to_string(&sp).unwrap_or_else(|_| "0 0 0 0 0 0".into());
        let v: Vec<u64> = txt.split_whitespace().map(|s| s.parse().unwrap()).collect();
        (logits, [v[0], v[1], v[2], v[3], v[4], v[5]])
    };

    let (b1_l, _) = run_child("b1", "b1", None);
    let (b32_l, b32_st) = run_child("b32", "b32", Some("32"));
    let (b128_l, b128_st) = run_child("b128_tight", "b128_tight", Some("128"));

    assert_eq!(b32_st[2], 0, "b32 must not use op4: {b32_st:?}");
    assert_eq!(b32_st[4], 32, "b32 max_op1 != 32: {b32_st:?}");
    assert_eq!(b128_st[5], 128, "b128_tight must execute B=128: {b128_st:?}");
    assert_eq!(
        b128_st[3], cfg.num_hidden_layers as u64,
        "b128_tight must reduce once per layer: {b128_st:?}"
    );
    assert!(
        b128_st[2] > b128_st[3],
        "b128_tight must run multiple op4 waves per layer: {b128_st:?}"
    );

    let diff_b32: usize = b128_l
        .iter()
        .zip(b32_l.iter())
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let diff_b1: usize = b128_l
        .iter()
        .zip(b1_l.iter())
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(
        diff_b32,
        0,
        "b128_tight vs b32 diff_bits={diff_b32} rel_l2={:.3e}",
        rel_l2(&b128_l, &b32_l)
    );
    assert_eq!(
        diff_b1,
        0,
        "b128_tight vs b1 diff_bits={diff_b1} rel_l2={:.3e}",
        rel_l2(&b128_l, &b1_l)
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

fn build_prewarm_test_shim(tmp_dir: &std::path::Path) {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dsp_dir = manifest_dir.join("../../dsp/aegon_dsp");
    let shim_c = tmp_dir.join("cdsprpc_shim.c");
    let shim_so = tmp_dir.join("libcdsprpc.so");
    let shim_src = r#"
#define _GNU_SOURCE
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <sys/mman.h>
#include "aegon_dsp_skel.c"

static pthread_mutex_t g_rpc_mu = PTHREAD_MUTEX_INITIALIZER;
static struct { void *ptr; size_t sz; } g_allocs[4096];

void rpcmem_init(void) {}
int remote_session_control(uint32_t req, void *data, uint32_t len) { (void)req; (void)data; (void)len; return 0; }
int remote_handle64_open(const char *uri, uint64_t *h) { (void)uri; *h = 1; return 0; }
int remote_handle64_close(uint64_t h) { (void)h; return 0; }
int remote_handle64_control(uint64_t h, uint32_t req, void *data, uint32_t len) { (void)h; (void)req; (void)data; (void)len; return 0; }
int remote_handle64_invoke(uint64_t h, uint32_t sc, remote_arg *pra) {
    pthread_mutex_lock(&g_rpc_mu);
    int rc = aegon_dsp_skel_handle_invoke(h, sc, pra);
    pthread_mutex_unlock(&g_rpc_mu);
    return rc;
}
void *rpcmem_alloc2(int heap, uint32_t flags, size_t size) {
    (void)heap; (void)flags;
    size_t sz = ((size ? size : 4096u) + 4095u) & ~4095u;
    void *p = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0);
    if (p == MAP_FAILED) return NULL;
    pthread_mutex_lock(&g_rpc_mu);
    for (int i = 0; i < 4096; i++) {
        if (!g_allocs[i].ptr) { g_allocs[i].ptr = p; g_allocs[i].sz = sz; break; }
    }
    pthread_mutex_unlock(&g_rpc_mu);
    return p;
}
void *rpcmem_alloc(int heap, uint32_t flags, int size) { return size < 0 ? NULL : rpcmem_alloc2(heap, flags, (size_t)size); }
void rpcmem_free(void *ptr) {
    if (!ptr) return;
    pthread_mutex_lock(&g_rpc_mu);
    for (int i = 0; i < 4096; i++) {
        if (g_allocs[i].ptr == ptr) {
            munmap(ptr, g_allocs[i].sz);
            g_allocs[i].ptr = NULL;
            g_allocs[i].sz = 0;
            break;
        }
    }
    pthread_mutex_unlock(&g_rpc_mu);
}
int rpcmem_to_fd(void *ptr) { (void)ptr; return 1; }
int remote_mem_map(int fd, int flags, int attrs, uint64_t vaddr, size_t size, uint64_t *out_rva) {
    (void)fd; (void)flags; (void)attrs;
    if (vaddr == 0 || vaddr + size > 0xffffffffULL) return -12;
    *out_rva = vaddr;
    return 0;
}
int remote_mem_unmap(int fd, uint64_t rva, size_t size) { (void)fd; (void)rva; (void)size; return 0; }
"#;
    std::fs::write(&shim_c, shim_src).unwrap();
    let status = std::process::Command::new("cc")
        .args([
            "-O0",
            "-shared",
            "-fPIC",
            "-Wno-psabi",
            "-Wno-unused-function",
            "-Wno-unused-parameter",
            "-pthread",
        ])
        .arg(format!("-I{}", dsp_dir.display()))
        .arg(&shim_c)
        .arg("-o")
        .arg(&shim_so)
        .arg("-lm")
        .status()
        .unwrap();
    assert!(status.success(), "cc failed building libcdsprpc.so shim");
}

fn prewarm_test_cfg() -> Qwen4MoeConfig {
    let mut cfg = sample_qwen4_35b_cfg();
    cfg.num_hidden_layers = 2;
    cfg.recurrent_layers = vec![true, false];
    cfg.vocab_size = 128;
    cfg.hidden_size = 512;
    cfg.hc_count = 4;
    cfg.hc_lowrank = 256;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 128;
    cfg.rotary_dim = 64;
    cfg.ssm_num_k_heads = 2;
    cfg.ssm_num_v_heads = 4;
    cfg.ssm_state_size = 128;
    cfg.ssm_inner_size = 512;
    cfg.ssm_conv_kernel = 4;
    cfg.num_experts = 64;
    cfg.num_experts_per_tok = 2;
    cfg.moe_intermediate_size = 512;
    cfg.shared_expert_intermediate_size = 256;
    cfg.ple_layers = Vec::new();
    cfg
}

#[test]
fn hexagon_session_prewarm_populates_t1_and_t2_and_matches_disabled_bit_exact() {
    if std::env::var("AEGON_TEST_PREWARM_CHILD").is_ok() {
        let model_path = std::env::var("AEGON_TEST_PREWARM_MODEL").unwrap();
        let dsp_dir = std::env::var("AEGON_TEST_PREWARM_DSP_DIR").unwrap();
        let mode = std::env::var("AEGON_TEST_PREWARM_MODE").unwrap();
        let out_path = std::env::var("AEGON_TEST_PREWARM_LOGITS").unwrap();
        let ws = WeightSource::open(std::path::Path::new(&model_path)).unwrap();
        let model = Arc::new(Qwen4MoeHexagonModel::load(ws, &dsp_dir, 256).unwrap());
        let mut sess = Qwen4MoeHexagonSession::new(model, 256, 2).unwrap();
        assert!(
            sess.expert_cache.engine.ram_tier.is_some(),
            "expected T2 ram_tier to be active"
        );
        if mode == "enabled" {
            sess.expert_cache.wait_prewarm_done();
            let pw = sess.prewarm_stats();
            assert_eq!(pw.status, PrewarmStatus::Complete, "pw={pw:?}");
            assert!(pw.t1_experts > 0, "expected t1_experts > 0, got {pw:?}");
            assert!(pw.t2_experts > 0, "expected t2_experts > 0, got {pw:?}");
            assert_eq!(pw.experts_prewarmed, pw.experts_total, "pw={pw:?}");
        } else {
            let pw = sess.prewarm_stats();
            assert_eq!(pw.status, PrewarmStatus::Disabled, "pw={pw:?}");
            assert_eq!(pw.experts_prewarmed, 0, "pw={pw:?}");
        }

        let prompt: Vec<u32> = (0u32..16u32).map(|i| i % 64).collect();
        sess.prefill_tokens(&prompt).unwrap();
        let mut out_logits = sess.logits.clone();
        sess.forward_token(7, true).unwrap();
        out_logits.extend_from_slice(&sess.logits);

        if mode == "enabled" {
            let dio_reads = sess
                .expert_cache
                .direct_io_stats()
                .map(|(_, s)| s.direct_reads + s.bounce_reads + s.buffered_reads)
                .unwrap_or(0);
            assert_eq!(dio_reads, 0, "expected 0 demand UFS reads after full prewarm");
            let t2 = sess.expert_cache.ram_tier_stats().unwrap();
            assert_eq!(t2.misses, 0, "expected 0 T2 misses after full prewarm: {t2:?}");
        }

        let mut b = Vec::with_capacity(out_logits.len() * 4);
        for v in out_logits {
            b.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        std::fs::write(&out_path, &b).unwrap();
        return;
    }

    let tmp_dir = std::env::temp_dir().join(format!("aegon_hex_prewarm_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    build_prewarm_test_shim(&tmp_dir);

    let cfg = prewarm_test_cfg();
    let model_path = tmp_dir.join("prewarm_fitq.aegon");
    write_e2e_fitq_pack(&model_path, &cfg, true, &[0, 1, 2, 3], &[0, 1, 2, 3], None);

    let run_child = |tag: &str, mode: &str, prewarm_env: &str| -> (Vec<f32>, String) {
        let lp = tmp_dir.join(format!("logits_{tag}.bin"));
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("--exact")
            .arg("qwen4_moe_dsp::tests::hexagon_session_prewarm_populates_t1_and_t2_and_matches_disabled_bit_exact")
            .arg("--nocapture")
            .env("LD_LIBRARY_PATH", &tmp_dir)
            .env("AEGON_TEST_PREWARM_CHILD", "1")
            .env("AEGON_TEST_PREWARM_MODEL", &model_path)
            .env("AEGON_TEST_PREWARM_DSP_DIR", &tmp_dir)
            .env("AEGON_TEST_PREWARM_MODE", mode)
            .env("AEGON_TEST_PREWARM_LOGITS", &lp)
            .env("AEGON_MOE_CACHE_MB", "1")
            .env("AEGON_MOE_RAM_TIER_MB", "64")
            .env("AEGON_MOE_RAM_TIER_RESERVE_MB", "0")
            .env("AEGON_MOE_PREWARM", prewarm_env)
            .env("AEGON_PROFILE", "1")
            .env("AEGON_STEP_LINK", "0")
            .env("AEGON_HEXAGON_HMX", "0")
            .env("AEGON_HVX_UDMA", "0")
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(
            out.status.success(),
            "child {tag} failed:\nstdout:\n{}\nstderr:\n{stderr}",
            String::from_utf8_lossy(&out.stdout),
        );
        let lb = std::fs::read(&lp).unwrap();
        let logits = lb
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        (logits, stderr)
    };

    let (enabled_l, enabled_err) = run_child("enabled", "enabled", "1");
    let (disabled_l, disabled_err) = run_child("disabled", "disabled", "0");

    assert!(enabled_err.contains("[aegon-prewarm dsp]"), "stderr={enabled_err}");
    assert!(enabled_err.contains("prewarm_status=complete"), "stderr={enabled_err}");
    assert!(enabled_err.contains("active_ms="), "stderr={enabled_err}");
    assert!(enabled_err.contains("prewarm_mb_s="), "stderr={enabled_err}");
    assert!(enabled_err.contains("[aegon-prewarm summary]"), "stderr={enabled_err}");
    assert!(disabled_err.contains("prewarm_status=disabled"), "stderr={disabled_err}");

    let diff_bits = enabled_l
        .iter()
        .zip(disabled_l.iter())
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(diff_bits, 0, "prewarm enabled vs disabled diff_bits={diff_bits}");

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn hexagon_prewarm_disabled_spawns_no_thread_and_drop_is_clean() {
    if std::env::var("AEGON_TEST_PREWARM_LIFE_CHILD").is_ok() {
        let model_path = std::env::var("AEGON_TEST_PREWARM_LIFE_MODEL").unwrap();
        let dsp_dir = std::env::var("AEGON_TEST_PREWARM_LIFE_DSP_DIR").unwrap();
        let mode = std::env::var("AEGON_TEST_PREWARM_LIFE_MODE").unwrap();
        let ws = WeightSource::open(std::path::Path::new(&model_path)).unwrap();
        let model = Arc::new(Qwen4MoeHexagonModel::load(ws, &dsp_dir, 256).unwrap());
        let sess = Qwen4MoeHexagonSession::new(model, 256, 2).unwrap();
        if mode == "disabled" {
            let pw = sess.prewarm_stats();
            assert_eq!(pw.status, PrewarmStatus::Disabled, "pw={pw:?}");
            assert_eq!(pw.experts_prewarmed, 0);
            assert!(sess.expert_cache.prewarm_t1_bridge.is_none());
            assert!(sess.expert_cache.prewarmer.is_done());
        } else {
            assert!(sess.expert_cache.prewarm_t1_bridge.is_some());
        }
        drop(sess);
        return;
    }

    let tmp_dir = std::env::temp_dir().join(format!("aegon_hex_prewarm_life_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    build_prewarm_test_shim(&tmp_dir);

    let cfg = prewarm_test_cfg();
    let model_path = tmp_dir.join("prewarm_life.aegon");
    write_e2e_fitq_pack(&model_path, &cfg, true, &[0, 1, 2, 3], &[0, 1, 2, 3], None);

    for (mode, env_val) in [("disabled", "0"), ("drop_mid_prewarm", "1")] {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("--exact")
            .arg("qwen4_moe_dsp::tests::hexagon_prewarm_disabled_spawns_no_thread_and_drop_is_clean")
            .arg("--nocapture")
            .env("LD_LIBRARY_PATH", &tmp_dir)
            .env("AEGON_TEST_PREWARM_LIFE_CHILD", "1")
            .env("AEGON_TEST_PREWARM_LIFE_MODEL", &model_path)
            .env("AEGON_TEST_PREWARM_LIFE_DSP_DIR", &tmp_dir)
            .env("AEGON_TEST_PREWARM_LIFE_MODE", mode)
            .env("AEGON_MOE_CACHE_MB", "1")
            .env("AEGON_MOE_RAM_TIER_MB", "64")
            .env("AEGON_MOE_RAM_TIER_RESERVE_MB", "0")
            .env("AEGON_MOE_PREWARM", env_val)
            .env("AEGON_STEP_LINK", "0")
            .env("AEGON_HEXAGON_HMX", "0")
            .env("AEGON_HVX_UDMA", "0")
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "child {mode} failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn fitq_multipool_select_ram_tier_uses_exact_buckets_and_16mib_chunks() {
    use aegon_core::moe_ram_tier::{RamTierBackend, ScopedRamTierBackendOverride};

    const KIB: usize = 1024;
    const MIB: usize = 1024 * 1024;

    let tmp_dir =
        std::env::temp_dir().join(format!("aegon_fitq_mc_select_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let cfg = prewarm_test_cfg();
    let model_path = tmp_dir.join("fitq_mc.aegon");
    write_e2e_fitq_pack(&model_path, &cfg, true, &[0, 1, 2, 3], &[0, 1, 2, 3], None);
    let ws = WeightSource::open(&model_path).unwrap();
    let df = DirectExpertFile::open_buffered_random(&model_path).unwrap();

    let t2_strides = [
        320 * KIB,
        384 * KIB,
        448 * KIB,
        512 * KIB,
        560 * KIB,
        624 * KIB,
        688 * KIB,
        784 * KIB,
    ];
    let experts_not_in_t1 = [900usize, 1200, 1300, 1500, 1200, 850, 600, 450];
    let expected_bytes: u64 = t2_strides
        .iter()
        .zip(experts_not_in_t1.iter())
        .map(|(&s, &n)| (n as u64) * (s as u64))
        .sum();

    let _anon = ScopedRamTierBackendOverride::new(RamTierBackend::Anon);
    let (_, ram_tier, _) = HexagonExpertCache::select_io_and_ram_tier_multi(
        &ws,
        40,
        256,
        &[],
        1024,
        512 * MIB,
        &t2_strides,
        &experts_not_in_t1,
        Some(df),
    );
    let t2 = ram_tier.expect("expected 8-class anonymous MoeRamTier");
    assert_eq!(t2.num_classes(), 8);
    assert!(t2.is_multi_class());
    assert_eq!(t2.chunk_bytes(), 16 * MIB);
    assert_eq!(t2.multi_class_strides(), t2_strides.to_vec());
    assert_eq!(t2.max_bytes(), expected_bytes);

    drop(t2);
    drop(ws);
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn hexagon_session_prewarm_wait_populates_and_reaps_t1_before_turn1_with_zero_misses() {
    if std::env::var("AEGON_TEST_PREWARM_WAIT_CHILD").is_ok() {
        let model_path = std::env::var("AEGON_TEST_PREWARM_WAIT_MODEL").unwrap();
        let dsp_dir = std::env::var("AEGON_TEST_PREWARM_WAIT_DSP_DIR").unwrap();
        let mode = std::env::var("AEGON_TEST_PREWARM_WAIT_MODE").unwrap();
        let ws = WeightSource::open(std::path::Path::new(&model_path)).unwrap();
        let model = Arc::new(Qwen4MoeHexagonModel::load(ws, &dsp_dir, 256).unwrap());
        let mut sess = Qwen4MoeHexagonSession::new(model, 256, 2).unwrap();
        assert!(
            sess.expert_cache.engine.ram_tier.is_some(),
            "expected T2 ram_tier to be active"
        );
        if mode == "explicit" {
            let pw = sess.wait_prewarm_done();
            assert_eq!(pw.status, PrewarmStatus::Complete, "pw={pw:?}");
            assert!(pw.t1_experts > 0, "expected t1_experts > 0, got {pw:?}");
            assert!(pw.t2_experts > 0, "expected t2_experts > 0, got {pw:?}");
            assert_eq!(pw.experts_prewarmed, pw.experts_total, "pw={pw:?}");
            assert!(pw.active_ms <= pw.elapsed_ms, "pw={pw:?}");
            if let Some(ref bridge) = sess.expert_cache.prewarm_t1_bridge {
                assert!(
                    bridge.drain_completed().is_empty(),
                    "expected T1 prewarmed slots already reaped by wait_prewarm_done"
                );
            }
        }

        let prompt: Vec<u32> = (0u32..16u32).map(|i| i % 64).collect();
        sess.prefill_tokens(&prompt).unwrap();
        sess.forward_token(7, true).unwrap();

        let pw = sess.prewarm_stats();
        assert_eq!(pw.status, PrewarmStatus::Complete, "pw={pw:?}");
        assert!(pw.t1_experts > 0, "expected t1_experts > 0, got {pw:?}");
        assert!(pw.t2_experts > 0, "expected t2_experts > 0, got {pw:?}");
        assert_eq!(pw.experts_prewarmed, pw.experts_total, "pw={pw:?}");
        assert!(pw.active_ms <= pw.elapsed_ms, "pw={pw:?}");

        let dio_reads = sess
            .expert_cache
            .direct_io_stats()
            .map(|(_, s)| s.direct_reads + s.bounce_reads + s.buffered_reads)
            .unwrap_or(0);
        assert_eq!(dio_reads, 0, "expected 0 demand UFS reads in mode={mode}");
        let t2 = sess.expert_cache.ram_tier_stats().unwrap();
        assert_eq!(t2.misses, 0, "expected 0 T2 misses in mode={mode}: {t2:?}");
        return;
    }

    let tmp_dir =
        std::env::temp_dir().join(format!("aegon_hex_prewarm_wait_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    build_prewarm_test_shim(&tmp_dir);

    let cfg = prewarm_test_cfg();
    let model_path = tmp_dir.join("prewarm_wait_fitq.aegon");
    write_e2e_fitq_pack(&model_path, &cfg, true, &[0, 1, 2, 3], &[0, 1, 2, 3], None);

    for (mode, wait_env) in [("env_wait", "1"), ("explicit", "0")] {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("--exact")
            .arg("qwen4_moe_dsp::tests::hexagon_session_prewarm_wait_populates_and_reaps_t1_before_turn1_with_zero_misses")
            .arg("--nocapture")
            .env("LD_LIBRARY_PATH", &tmp_dir)
            .env("AEGON_TEST_PREWARM_WAIT_CHILD", "1")
            .env("AEGON_TEST_PREWARM_WAIT_MODEL", &model_path)
            .env("AEGON_TEST_PREWARM_WAIT_DSP_DIR", &tmp_dir)
            .env("AEGON_TEST_PREWARM_WAIT_MODE", mode)
            .env("AEGON_MOE_CACHE_MB", "1")
            .env("AEGON_MOE_RAM_TIER_MB", "64")
            .env("AEGON_MOE_RAM_TIER_RESERVE_MB", "0")
            .env("AEGON_MOE_PREWARM", "1")
            .env("AEGON_MOE_PREWARM_WAIT", wait_env)
            .env("AEGON_PROFILE", "1")
            .env("AEGON_STEP_LINK", "0")
            .env("AEGON_HEXAGON_HMX", "0")
            .env("AEGON_HVX_UDMA", "0")
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(
            out.status.success(),
            "child {mode} failed:\nstdout:\n{}\nstderr:\n{stderr}",
            String::from_utf8_lossy(&out.stdout),
        );
        assert!(stderr.contains("[aegon-prewarm dsp]"), "mode={mode} stderr={stderr}");
        assert!(stderr.contains("[aegon-prewarm summary]"), "mode={mode} stderr={stderr}");
        assert!(stderr.contains("active_ms="), "mode={mode} stderr={stderr}");
        assert!(stderr.contains("prewarm_mb_s="), "mode={mode} stderr={stderr}");
        assert!(stderr.contains("prewarm_status=complete"), "mode={mode} stderr={stderr}");
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
