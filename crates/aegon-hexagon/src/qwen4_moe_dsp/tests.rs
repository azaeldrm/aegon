use super::*;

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

    // 30 recurrent layers -> 60 restore entries (fits in 1 Method 18 RPC <= 64)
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

    // Full attention layers have (0, 0) snap offsets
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

    // B=32 fits inside 4096 KB g_prefill_l2 with phase overlay
    assert!(q4p_batch_fits_l2(&cfg, 32));
    assert!(!q4p_batch_fits_l2(&cfg, 33));
    assert!(!q4p_batch_fits_l2(&cfg, 0));

    // 2 GB cache (~2168 slots) allows full B=32; user override to 16 is respected
    assert_eq!(compute_max_prefill_batch(&cfg, 2168, 32), 32);
    assert_eq!(compute_max_prefill_batch(&cfg, 2168, 16), 16);

    // Tight cache slots clamp B so unique experts + 16 never exceed cache capacity
    assert_eq!(compute_max_prefill_batch(&cfg, 200, 32), 23);
    assert_eq!(compute_max_prefill_batch(&cfg, 64, 32), 6);
    assert_eq!(compute_max_prefill_batch(&cfg, 16, 32), 0);

    // Oversized attention dimension cleanly clamps below B=32 (18 * 132 KB = 2376 KB <= 2396 KB, 19 exceeds)
    let mut big = cfg.clone();
    big.num_attention_heads = 32; // q_dim = 8192 -> full-attn scratch exceeds 2396 KB at B=32
    assert!(!q4p_batch_fits_l2(&big, 32));
    assert!(!q4p_batch_fits_l2(&big, 19));
    assert!(q4p_batch_fits_l2(&big, 18));
    assert_eq!(compute_max_prefill_batch(&big, 2168, 32), 18);
}

#[test]
fn ple_verify_snapshots_restore_exact_step_state() {
    let eos = 248_044u32;
    let hc_hs = 16usize;
    let state_len = 9usize; // (4 - 1) * 3
    let dilation = 3usize;
    let mut live = PleState::new(eos, state_len, dilation, hc_hs);
    let mut snaps = PleVerifySnapshots::new();

    // Simulate 4 speculative verify tokens including an EOS token in the middle
    let tokens = [101u32, 202u32, eos, 404u32];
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

    // keep_tokens == 4 -> live already equals expected_after[3]
    assert_eq!(live, expected_after[3]);

    // Test restoring to keep_tokens = 3, 2, 1
    for keep in [3usize, 2, 1] {
        let mut restored = live.clone();
        snaps.restore_kept(keep, &mut restored).unwrap();
        assert_eq!(restored, expected_after[keep - 1]);
    }

    // Invalid keep_tokens = 0 or out-of-range returns Err
    let mut tmp = live.clone();
    assert!(snaps.restore_kept(0, &mut tmp).is_err());
    assert!(snaps.restore_kept(4, &mut tmp).is_err());
}

#[test]
fn group_routed_experts_merges_shared_experts_across_batch() {
    // B=4 draft verify batch with top_k=2 sharing experts 7 and 42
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

    // Expert 7 shared by tokens 0, 1, 2 (at canonical ranks 0, 0, 1!)
    assert_eq!(groups[0].n_toks, 3);
    assert_eq!(&groups[0].tok_idx[..3], &[0, 1, 2]);
    assert_eq!(&groups[0].tok_k[..3], &[0, 0, 1]);
    assert_eq!(&groups[0].tok_w[..3], &[0.6, 0.7, 0.2]);

    // Expert 42 shared by tokens 0, 2 (at canonical ranks 1, 0!)
    assert_eq!(groups[1].n_toks, 2);
    assert_eq!(&groups[1].tok_idx[..2], &[0, 2]);
    assert_eq!(&groups[1].tok_k[..2], &[1, 0]);

    // Full B=32 batch all routing to expert 5 fits all 32 tokens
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

    // Allocate fake slab memory and map slots -> (slab_idx, offset, ptr, dsp_va)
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

    // Source expert weight blobs (distinct byte patterns per expert)
    let src_blobs: Vec<Vec<u8>> = (0..16u8)
        .map(|e| vec![e.wrapping_mul(17).wrapping_add(3); payload_bytes])
        .collect();

    let mut engine = HexagonCacheEngine::new(4, 16, 2, n_slots, slot_stride, 2);

    // 1. Submit L+1 lookahead prefetches for layer 1 experts [3, 7, 11]
    let issued = engine.submit_prefetches(&storage, 1, &[3, 7, 11], payload_bytes, |eid| {
        let b = &src_blobs[eid as usize];
        Some(PrefetchSrc::Mmap {
            ptr: b.as_ptr() as usize,
            len: b.len(),
        })
    });
    assert_eq!(issued, 3);
    assert_eq!(engine.stats().prefetch_issued, 3);
    // Simulate layer L compute overlapping with the background prefetch worker so the
    // submitted prefetches actually land before layer L+1 plans (otherwise LES Rule 1
    // intentionally cancels still-queued prefetches to serve them as demand reads).
    let pf_slots: Vec<usize> = engine.inflight_slots.iter().map(|&(s, _, _, _, _)| s).collect();
    for s in pf_slots {
        assert_eq!(engine.prefetch_pool.wait_slot(s), PrefetchOutcome::Ready);
    }

    // 2. Plan layer 1 demanding [3, 7]: both must either be Hit (with needs_dsp_sync) or PrefetchPending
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
    // Verify exact payload bytes AND zeroed 128-byte HVX tail in destination slots!
    for &(slot, eid) in &slots_used {
        let dst = unsafe { std::slice::from_raw_parts(storage[slot].ptr, slot_stride) };
        assert_eq!(&dst[..payload_bytes], src_blobs[eid as usize].as_slice());
        assert!(
            dst[payload_bytes..payload_bytes + 128].iter().all(|&b| b == 0),
            "128-byte HVX tail must be zeroed after prefetch"
        );
    }
    assert_eq!(engine.stats().prefetch_hits, 2);

    // 3. Second use of [3, 7]: MUST be coherent Hits with needs_dsp_sync == false!
    engine
        .plan_single_with_retry(&storage, 1, &[3, 7], &mut decisions)
        .unwrap();
    for &dec in &decisions {
        match dec {
            SlotDecision::Hit(slot) => assert!(!engine.needs_dsp_sync[slot]),
            other => panic!("expected coherent Hit on second access, got {other:?}"),
        }
    }

    // 4. Plan grouped batch over layer 1 including unused prefetched expert 11 + demand miss 12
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

    // Prefetch 2 experts for layer 1
    let _ = engine.submit_prefetches(&storage, 1, &[10, 11], payload_bytes, |_| {
        Some(PrefetchSrc::Mmap {
            ptr: src.as_ptr() as usize,
            len: src.len(),
        })
    });

    // Now demand 4 completely different experts for layer 0 (needs all 4 slots!)
    // Must cancel any still-inflight prefetches cleanly and succeed!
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
    // 8 experts, hidden_size = 4; router is orthogonal basis + scaled variants
    let hs = 4usize;
    let num_experts = 8usize;
    let mut router = vec![0.0f32; num_experts * hs];
    // Expert 0 aligns with dim 0, Expert 1 with dim 1, Expert 2 with dim 2, Expert 3 with dim 3
    router[0 * hs + 0] = 2.0;
    router[1 * hs + 1] = 2.0;
    router[2 * hs + 2] = 2.0;
    router[3 * hs + 3] = 2.0;
    // Expert 4 aligns weakly with dim 0+1
    router[4 * hs + 0] = 0.2;
    router[4 * hs + 1] = 0.2;

    // Single token (B=1) favoring dim 2 then dim 0
    let h1 = [0.5f32, 0.0, 1.0, 0.0];
    let mut out = Vec::new();
    let mut scratch = Vec::new();
    predict_batch_lookahead_experts(&h1, 1, hs, &RouterI8::new(&router, num_experts), num_experts, 2, 2, &mut out, &mut scratch);
    assert_eq!(out, vec![2, 0]);

    // Batch B=3: all 3 tokens pick expert 1; 2 tokens pick expert 0; 1 token picks expert 3
    let h3 = [
        0.8f32, 1.0, 0.0, 0.0, // top-2: 1, 0
        0.7f32, 1.0, 0.0, 0.0, // top-2: 1, 0
        0.0f32, 1.0, 0.0, 0.9, // top-2: 1, 3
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

// Exact mirrors of the C DSP helpers in `dsp/aegon_dsp/q3_experts_hvx.inc` so host tests
// verify every byte size, offset, and bit field against the committed DSP math.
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
        if inner == 0 || inner > 4096 || (inner & 255) != 0 || (inner % n_vh) != 0 {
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
        if n_kv == 0 || n_heads < n_kv || (n_heads % n_kv) != 0 {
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
    let hs = cfg.hidden_size; // 2048
    let hc = cfg.hc_count; // 4
    let inter = cfg.moe_intermediate_size; // 512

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

    // Legacy Q2_G32 single-token descriptor (Method 9 / 14 / 15) must be byte-identical.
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

    // Legacy Q2_G64 single-token descriptor must be byte-identical.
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

    // Legacy Method 16 Qwen4PrefillDesc must be byte-identical for Q2_G32 and Q2_G64.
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

    // Legacy Method 16 Qwen4ExpGroup must have bits [31:30] == 0 (byte-identical).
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
        n_toks: 2, // bits 31:30 == 0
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
    let hs = cfg.hidden_size; // 2048
    let hc = cfg.hc_count; // 4
    let inter = cfg.moe_intermediate_size; // 512

    // Cross-check Rust ExpertDType math against exact C DSP `q3_experts_hvx.inc` formulas.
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

    // Verify per-expert `expert_location` lengths match DSP math for every layer & expert.
    for eid in 0..8 {
        let (dt, _off, len, had) = weights.expert_location(3, eid).unwrap();
        assert_eq!(dt, mixed_dtypes[eid]);
        assert_eq!(had, 6);
        assert_eq!(len, dt.record_bytes(hs, inter));
    }

    // Homogeneous Q3_G32 (layer 2): gate_is_q4k == 4, Method 16 flag Q4P_FLAG_IS_Q3G32 (1<<9).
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

    // Mixed layer (layer 3): Method 9 full (8 items), Method 14/15 split, and 16-item full bit-width.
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

    // Method 14 (hits at ranks 0, 2, 3, 5, 7) + Method 15 (misses at ranks 1, 4, 6)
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

    // Verify all 16 2-bit slots of `up_is_q4k` (including bits 31:30 for item 15).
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

    // Method 16 mixed descriptor: flag Q4P_FLAG_MIXED_DTYPE (1<<10), Q2G64/Q3G32 clear, n_toks[31:30] per group.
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

    // Q4_G32 routed experts must be rejected explicitly on Hexagon (DSP rejects fmt_id 3).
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

    // Layer 0 & Layer 1 mixed:
    //   eids 0, 1 -> Q2G64; eids 2, 3 -> Q2G32; eids 4, 5, 6, 7 -> Q3G32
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

    // Start a real StepLink with a recording fake DSP to verify exact `sync_bytes` and descriptors.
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

    // Step 1: ONLY Q2_G64 misses (eids 0, 1) -> step_link sync_bytes == len_q2g64 + 128.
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

    // Step 2: hit Q2_G64 (eid 0) + miss Q2_G32 (eid 2) -> sync_bytes == len_q2g32 + 128.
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

    // Step 3: miss Q2_G32 (eid 3) + miss Q3_G32 (eid 4) -> per-slot sync_len_128 differs!
    let plan3 = engine
        .plan_decode_layer(&storage, &weights, 0, &en0, &[3, 4], &[0.3, 0.7])
        .unwrap();
    assert_eq!(plan3.miss_sync_lens, vec![len_q2g32 + 128, len_q3g32 + 128]);
    run_miss_jobs(&plan3.miss_jobs, &en0, slot_stride);
    // Verify Q3_G32 payload was NOT truncated or zeroed at len_q2g64 / len_q2g32!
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

    // Step 4: 100% cache hit (eids 0, 4) -> n_sync == 0, sync_bytes == 0, all sync_len_128 == 0!
    let plan4 = engine
        .plan_decode_layer(&storage, &weights, 0, &en0, &[0, 4], &[0.4, 0.6])
        .unwrap();
    assert!(plan4.miss_exec.is_empty() && plan4.miss_vas.is_empty());
    let hit4 = plan4.hit_items();
    let step4 = build_moe_step_desc(&en0, hs, hc, inter, 2, &hit4);
    link.post_with_sync_lens(9, step4.as_bytes(), &aux, &[], &[], &[])
        .unwrap();
    link.wait(&mut stats, Some(route_out.as_bytes_mut()), &mut []).unwrap();

    // Step 5: Async lookahead prefetch of mixed layer 1 [eid 0 (Q2_G64), eid 5 (Q3_G32)]!
    let issued = engine.hint_next_layer_experts(&storage, &weights, 1, &en1, &[0, 5]);
    assert_eq!(issued, 2);
    // Allow background prefetch workers to start/complete before demand planning (LES Rule 1
    // cancels still-queued prefetches so demand reads jump ahead).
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

    // Step 6 (long-then-short staleness check): after Step 5 (2 slots: Q2_G64 + Q3_G32),
    // post a 1-slot short Q2_G64 sync and verify entry [1..16] are all cleared to 0!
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

    // Step 7 (legacy wrapper `post()` zeroes all 16 sync_len_128 entries for fallback).
    link.post(9, step1.as_bytes(), &aux, &[plan5.miss_vas[0]], len_q2g64 + 128)
        .unwrap();
    link.wait(&mut stats, Some(route_out.as_bytes_mut()), &mut []).unwrap();

    // Hard error on u16 overflow (> 65535 * 128 B) without modifying mailbox.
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
    // Step 6: long-then-short staleness verified (slot 0 = Q2_G64, slot 1..16 = 0!)
    assert_eq!((log[5].method, log[5].n_sync, log[5].sync_bytes), (9, 1, (len_q2g64 + 128) as u32));
    assert_eq!(log[5].sync_len_128[0], u_q2g64);
    assert!(log[5].sync_len_128[1..].iter().all(|&v| v == 0));
    // Step 7: legacy `post()` cleared all 16 sync_len_128 entries to 0
    assert_eq!((log[6].method, log[6].n_sync, log[6].sync_bytes), (9, 1, (len_q2g64 + 128) as u32));
    assert!(log[6].sync_len_128.iter().all(|&v| v == 0));

    // Verify Method 16 grouped batch on mixed layer 0 packs per-group dtype bits and sync_lens!
    let mut routes = [Qwen4RouteOut::default(); 2];
    // eid 0 (Q2G64, hit), eid 4 (Q3G32, hit), eid 6 (Q3G32, miss), eid 7 (Q3G32, miss)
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

    // MiniCPM5-15B-A2.5B shape: 28 layers, 160 experts, top_k = 16, hs = 2048, inter = 512.
    // Use scaled-down valid striped dimensions (hs = 512, inter = 256) so test runs in < 50 ms
    // while exercising exact Q3 & Q4 stripe rearrangement on prefetch completion + full 160/16 planning.
    let hs = 512usize;
    let inter = 256usize;
    let q4_g = q4_g32_total_bytes(inter, hs);
    let q4_d = q4_g32_total_bytes(hs, inter);
    let q4_tot = q4_g + q4_g + q4_d;
    let q3_g = q3_g32_total_bytes(inter, hs);
    let q3_d = q4_g32_total_bytes(hs, inter); // inter=256 (not %512) -> Q4 down, Q3 gate/up!
    let q3_tot = q3_g + q3_g + q3_d;
    let slot_stride = align_up((q4_tot.max(q3_tot) + 128) as u64, 4096) as usize;

    let n_slots = 192usize; // > 160 unique experts so B=32 capped at 160 fits with headroom!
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

    // 1. All-16 miss on layer 1 (Q4_G32), then verify all-16 coherent hit on repeat!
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

    // 2. Prefetch mixed Q3/Q4 stripe layer (layer 2) and verify in-place striping on completion!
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
    // Allow background prefetch workers to start/complete before demand planning (LES Rule 1
    // cancels still-queued prefetches so demand reads jump ahead).
    while engine.prefetch_pool.queued_count() > 0 {
        std::thread::yield_now();
    }

    // Demand 16 experts on layer 2: 8 prefetched + 8 cold misses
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

    // 3. Grouped verify B=4 (4 x 16 = 64 distinct experts)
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

    // 4. Grouped prefill B=32 (32 x 16 = 512 assignments, capped at all 160 unique experts!)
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
    // FastRPC 16-buffer invariant: 2 fixed inputs + Q4_PREFILL_MISS_CHUNK + 3 outputs <= 16
    assert!(2 + Q4_PREFILL_MISS_CHUNK + 3 <= 16);

    engine.drain_prefetches();
}

#[test]
fn hexagon_cache_engine_direct_io_and_bounce_fallback_byte_identical() {
    use aegon_core::moe_prefetch::DirectIoMode;
    use std::alloc::{Layout, alloc, dealloc};
    use std::io::Write;

    let payload_bytes = 6000usize;
    let padded_len = 8192usize; // 2 * 4096
    let slot_stride = HexagonExpertCache::slot_stride_for(padded_len);
    assert_eq!(slot_stride % 4096, 0);
    assert!(slot_stride >= padded_len);
    assert!(slot_stride >= payload_bytes + 128);

    let n_slots = 4usize;
    let n_experts = 4usize;

    // Place temp file under target/ (real fs, not tmpfs) so O_DIRECT works.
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

    // Allocate 4096-aligned fake rpcmem slab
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

    // (a) Direct-to-slot path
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

    // Prefetch expert 1 via DirectRead
    let issued = eng_direct.submit_prefetches(&storage, 0, &[1], payload_bytes, |eid| {
        Some(PrefetchSrc::DirectRead {
            file: df_direct.clone(),
            offset: (eid as usize * padded_len) as u64,
            payload_len: payload_bytes,
            padded_len,
        })
    });
    assert_eq!(issued, 1);
    // Allow the background I/O thread to start/complete the prefetch (simulating overlap
    // during layer L compute; LES Rule 1 cancels still-queued prefetches for demand reads).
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

    // Execute demand miss for expert 2 via the single big-core direct I/O thread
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

    // (b) Forced bounce fallback (simulate EFAULT = 14 as if rpcmem refused get_user_pages)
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
    let n_slots = 2usize; // tiny T1 so every miss forces an eviction into T2!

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
        // No duplicates between T1 and T2!
        for s in 0..n_slots {
            if let Some(k) = eng.cache.slot_key(s) {
                assert!(!t2.contains(k), "duplicate key {k:?} in T1 and T2");
            }
        }
    };

    // Step 1: cold load [0, 1] from flash (2 direct reads)
    load_pair(&mut eng, [0, 1]);
    assert_eq!(df.stats().direct_reads, 2);
    assert_eq!(t2.stats().demotions, 0);

    // Step 2: load [2, 3] -> evicts [0, 1] into T2, reads [2, 3] from flash (total 4 direct reads)
    load_pair(&mut eng, [2, 3]);
    assert_eq!(df.stats().direct_reads, 4);
    assert!(t2.contains(ExpertKey::new(0, 0)));
    assert!(t2.contains(ExpertKey::new(0, 1)));

    // Step 3: reload [0, 1] -> MUST hit T2 (0 additional direct reads!) and demote [2, 3] to T2!
    load_pair(&mut eng, [0, 1]);
    assert_eq!(df.stats().direct_reads, 4, "T2 hit must skip flash completely");
    assert_eq!(t2.stats().hits, 2);
    assert!(t2.contains(ExpertKey::new(0, 2)));
    assert!(t2.contains(ExpertKey::new(0, 3)));
    assert!(!t2.contains(ExpertKey::new(0, 0)));
    assert!(!t2.contains(ExpertKey::new(0, 1)));

    // Trim frees all T2 chunks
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

    // Seed expert (1, 5) into T2 (not T1) so we verify T2 hits are protected with 0 flash I/O.
    let base_1_5 = (n_experts + 5) * padded_len;
    assert!(t2.demote(
        ExpertKey::new(1, 5),
        &file_bytes[base_1_5..base_1_5 + payload_bytes],
        4,
    ));

    // Submit gated prefetches for layer 1:
    // - eid 5 (p=0.35): in T2 -> protected in T2, 0 flash reads!
    // - eid 1 (p=0.30): flash submitted (#1)
    // - eid 2 (p=0.20): flash submitted (#2, hits max_per_layer=2)
    // - eid 3 (p=0.15): gated out by max_per_layer=2
    // - eid 4 (p=0.02): gated out by min_expected_prob=0.10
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

    // Wait for the 2 flash prefetches to finish (not drain_all, which cancels queued jobs),
    // then reap them into Ready and verify both are resident and protected.
    let pf_slots: Vec<usize> = eng.inflight_slots.iter().map(|&(s, _, _, _, _)| s).collect();
    for s in pf_slots {
        assert_eq!(eng.prefetch_pool.wait_slot(s), PrefetchOutcome::Ready);
    }
    eng.reap_completed_prefetches(&storage);
    assert!(eng.cache.peek(1, 1).is_some());
    assert!(eng.cache.peek(1, 2).is_some());

    // Plan layer 1 picking [1, 7] -> consumes (1, 1) and retires layer 1's remaining protections!
    let mut decs = [SlotDecision::Hit(0); 2];
    eng.plan_single_with_retry(&storage, 1, &[1, 7], &mut decs)
        .unwrap();
    assert!(matches!(decs[0], SlotDecision::Hit(_)));
    assert!(!t2.is_pred_protected(ExpertKey::new(1, 5)));
    assert_eq!(eng.cache.pred_protected_count(), 0);

    // Run post-prefill warm-up across layers 0..3.
    let warmup_preds = vec![
        vec![(0, 0.40), (1, 0.25), (2, 0.01)], // layer 0: 0 & 1 pass (2)
        vec![(1, 0.50), (3, 0.30), (4, 0.20)], // layer 1: 1 already in T1 (protected), 3 & 4 pass (2 -> total 4)
        vec![(9, 0.45)],                        // layer 2: capped by warmup_max_total=4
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
    /// Contiguous-free-list simulator of Qualcomm's 32-bit CDSP SMMU VA window.
    /// Mirrors real `remote_mem_map` / `remote_mem_unmap`: allocations require a single
    /// contiguous free VA range; unmapping coalesces adjacent free spans.
    struct FakeDspVaWindow {
        free: Vec<(u64, u64)>, // sorted, non-overlapping [start, end)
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
    let slots_per_slab = EXPERT_CACHE_SLAB_BYTES / slot_stride; // 194 slots (~255.3 MiB)
    let slab_bytes = (slots_per_slab * slot_stride) as u64;
    let target_slots = 11 * slots_per_slab; // pinned RAM budget allows ~2.8 GiB (> VA window)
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

    // Method 10 dynamic buffers: verify_logits_batch (4 * 248320 * 4 = 3.79 MiB) + verify_mixed_b (32 KiB)
    let method10_logits_bytes = (MAX_VERIFY_BATCH * cfg.vocab_size * 4) as u64;
    let method10_mixed_bytes = (MAX_VERIFY_BATCH * cfg.hidden_size * 4) as u64;
    let step_link_bytes = align_up(size_of::<StepLinkMem>() as u64, 4096);
    let state_bytes = 100 * MIB;
    let snap_bytes = 180 * MIB;

    // Realistic S24 Ultra 32-bit CDSP SMMU VA window tuned to the exact failure edge:
    // - Baseline trunk (1286 MiB) + state + snap + step_link leaves ~2150 MiB -> fits 8 slabs (~2042 MiB), >100 MiB left.
    // - Stage 1/3 smaller trunk (1136 MiB, 150 MiB smaller) + state + snap + step_link leaves 9*slab + 2 MiB
    //   -> greedy (0 reserve) fits a 9th 255.3 MiB slab, leaving ONLY 2 MiB (< 3.79 MiB Method 10 logits)!
    let smaller_trunk_bytes = 1136 * MIB;
    let baseline_trunk_bytes = 1286 * MIB;
    let va_window = smaller_trunk_bytes + state_bytes + snap_bytes + step_link_bytes + 9 * slab_bytes + 2 * MIB;

    // 1. Reproduce the S24 Ultra bug when va_reserve == 0 on the smaller Stage 1/3 trunk:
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

    // 2. With our fix (spec_reserve = 64 MiB), the smaller Stage 1/3 trunk leaves >= 64 MiB
    //    contiguous VA free AND reclaims partial slab VA via step-down!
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
        // Step-down should reclaim most of the 9th slab (> 8.5 slabs instead of dropping to 8.0)!
        assert!(
            slots > 8 * slots_per_slab + slots_per_slab / 2,
            "step-down should reclaim > half a slab above reserve; got {slots} vs 8 slabs = {}",
            8 * slots_per_slab
        );
        // Simulated Method 10 dynamic mapping (verify_logits_batch + verify_mixed_b) succeeds!
        let m10_logits = va.alloc_contiguous(method10_logits_bytes).unwrap();
        let m10_mixed = va.alloc_contiguous(method10_mixed_bytes).unwrap();
        va.free_region(m10_mixed);
        va.free_region(m10_logits);
        slots
    };

    // 3. Baseline larger trunk ALSO leaves >= 64 MiB free cleanly!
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

    // 4. Decode WITHOUT speculation (AEGON_SPECULATIVE=0, no snap_ptr): uses only 16 MiB
    //    non-spec reserve, losing at most ~12 slots (vs 64 MiB spec reserve) while keeping
    //    >= 16 MiB contiguous VA free for Method 3 single-token logits + Method 16 prefill!
    {
        // Compare with the EXACT same pre-cache remaining VA to verify non-spec loses less cache
        // purely from the smaller reserve (16 MiB vs 64 MiB), AND also without snap_ptr.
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
        // Total cache loss vs greedy 9-slab upper bound is bounded by reserve + MIN_STEP_SLOTS.
        let max_allowed_loss_slots = (nonspec_reserve / slot_stride) + 16;
        assert!(
            9 * slots_per_slab - nonspec_slots <= max_allowed_loss_slots,
            "non-spec lost too many slots: {} > {max_allowed_loss_slots}",
            9 * slots_per_slab - nonspec_slots
        );
    }

    // 5. Tight VA fallback still preserves the full reserve!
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

    // 6. Two-pool VA reserve (Q2_G64 + Q3_G32): preserves >= 64 MiB spec / >= 16 MiB non-spec
    //    contiguous VA, steps down cleanly, delivers significantly more total slots than the
    //    single 1.32 MiB pool in the exact same VA window, and keeps both pools >= floor!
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
        // Method 10 dynamic buffers map cleanly above two-pool slabs!
        let m10_logits = va.alloc_contiguous(method10_logits_bytes).unwrap();
        let m10_mixed = va.alloc_contiguous(method10_mixed_bytes).unwrap();
        va.free_region(m10_mixed);
        va.free_region(m10_logits);
        n0 + n1
    };
    // Non-speculative 16 MiB reserve keeps more two-pool slots than 64 MiB spec reserve.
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
    // Tight VA fallback keeps BOTH pools >= hard floor while preserving >= 64 MiB reserve!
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
    // Real Qwen4-35B-A3B config must pass.
    let base = sample_qwen4_35b_cfg();
    validate_qwen4_moe_hexagon_config(&base).unwrap();

    // Oversized q_dim (> 4096 overflows attn_out / conv_out).
    let mut bad_q = base.clone();
    bad_q.num_attention_heads = 32; // 32 * 256 = 8192 > 4096
    assert!(validate_qwen4_moe_hexagon_config(&bad_q).is_err());

    // Oversized kv_dim (> 2048 overflows k_buf / v_buf).
    let mut bad_kv = base.clone();
    bad_kv.num_key_value_heads = 16; // 16 * 256 = 4096 > 2048
    assert!(validate_qwen4_moe_hexagon_config(&bad_kv).is_err());

    // Oversized shared_expert_intermediate_size (> 2048 overflows shexp_gate / shexp_up).
    let mut bad_sh = base.clone();
    bad_sh.shared_expert_intermediate_size = 4096;
    assert!(validate_qwen4_moe_hexagon_config(&bad_sh).is_err());

    // Oversized router num_experts (> 1024 overflows router_logits).
    let mut bad_exp = base.clone();
    bad_exp.num_experts = 2048;
    assert!(validate_qwen4_moe_hexagon_config(&bad_exp).is_err());

    // Oversized DeltaNet beta_alpha (> 32 v-heads overflows beta_alpha[64]).
    let mut bad_vh = base.clone();
    bad_vh.ssm_num_v_heads = 64;
    assert!(validate_qwen4_moe_hexagon_config(&bad_vh).is_err());

    // Oversized DeltaNet qkv_dim + inner (> 12288 overflows qkv_gate_buf).
    let mut bad_qkv = base.clone();
    bad_qkv.ssm_num_k_heads = 32; // qk_dim=4096, qkv_dim=12288, +inner=16384
    assert!(validate_qwen4_moe_hexagon_config(&bad_qkv).is_err());

    // C3-02: hidden_size / q_dim with % 512 == 256 must be rejected.
    let mut bad_hs_256 = base.clone();
    bad_hs_256.hidden_size = 768;
    assert!(validate_qwen4_moe_hexagon_config(&bad_hs_256).is_err());

    // DSP-side qwen4_layer_desc_ok mirror matches real Qwen4-35B DeltaNet & FullAttn layers.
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
    fa_bad_q.num_heads = 32; // q_dim = 8192 > 4096
    assert!(!dsp_layer_desc_ok(&fa_bad_q));

    let mut fa_bad_kv = fa_desc;
    fa_bad_kv.num_kv_heads = 16; // kv_dim = 4096 > 2048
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

    // Real shipped Qwen4-35B mixed Q2_G64/Q3_G32 (mode 5, hs=2048, inter=512).
    let mut q4_mixed = base_step(5, 2048, 512, 0);
    // Pack alternating Q2_G64 (0) and Q3_G32 (2) across 8 items.
    let mut packed = 0u32;
    for k in 0..8u32 {
        let dt = if k % 2 == 0 { 0u32 } else { 2u32 };
        packed |= dt << (k * 2);
    }
    q4_mixed.up_is_q4k = packed;
    assert!(dsp_step_desc_ok(&q4_mixed));
    // Real homogeneous Qwen4-35B modes 0, 1, 2, 3, 4 (hs=2048, inter=512).
    for mode in 0..=4u32 {
        assert!(dsp_step_desc_ok(&base_step(mode, 2048, 512, 0)), "mode {mode} failed");
    }
    // MiniCPM5-15B striped Q4/Q3 (hs=2048, inter=512, hc=1).
    assert!(dsp_step_desc_ok(&base_step(6, 2048, 512, 6)));
    assert!(dsp_step_desc_ok(&base_step(7, 2048, 512, 7)));
    // LFM2.5-8B striped Q4 (inter=1792) and mixed Q3-in / Q4-down (inter=1792).
    assert!(dsp_step_desc_ok(&base_step(6, 2048, 1792, 6)));
    assert!(dsp_step_desc_ok(&base_step(7, 2048, 1792, 6)));

    // Reject unknown gate_is_q4k > 7.
    assert!(!dsp_step_desc_ok(&base_step(8, 2048, 512, 0)));
    assert!(!dsp_step_desc_ok(&base_step(99, 2048, 512, 0)));

    // Modes 0/1: inter_buf[512] -> reject inter > 512 or non-256 aligned.
    assert!(!dsp_step_desc_ok(&base_step(0, 2048, 768, 0)));
    assert!(!dsp_step_desc_ok(&base_step(1, 2048, 1024, 0)));
    assert!(!dsp_step_desc_ok(&base_step(0, 128, 256, 0)));
    assert!(!dsp_step_desc_ok(&base_step(1, 2048, 128, 0)));

    // Modes 2/3/4/5: in_q0..3[256] holds 1024 elems, requires 512 alignment.
    for mode in 2..=5u32 {
        assert!(dsp_step_desc_ok(&base_step(mode, 2048, 1024, 0)));
        assert!(!dsp_step_desc_ok(&base_step(mode, 2048, 1536, 0)));
        assert!(!dsp_step_desc_ok(&base_step(mode, 2048, 768, 0)));
        assert!(!dsp_step_desc_ok(&base_step(mode, 768, 512, 0)));
    }
    // Mode 5: reject packed dtype 3 (Q4_G32).
    let mut bad_mix = q4_mixed;
    bad_mix.up_is_q4k |= 3u32 << (3 * 2);
    assert!(!dsp_step_desc_ok(&bad_mix));

    // Mode 6/7 striped: reject bad alignments / invalid down_is_q4k / Q3-down with inter=1792.
    assert!(!dsp_step_desc_ok(&base_step(6, 128, 512, 6)));
    assert!(!dsp_step_desc_ok(&base_step(6, 2048, 128, 6)));
    assert!(!dsp_step_desc_ok(&base_step(6, 2048, 2304, 6)));
    assert!(!dsp_step_desc_ok(&base_step(6, 2048, 512, 8)));
    assert!(!dsp_step_desc_ok(&base_step(7, 768, 512, 7)));
    assert!(!dsp_step_desc_ok(&base_step(7, 2048, 1792, 7)));
    assert!(!dsp_step_desc_ok(&base_step(7, 2048, 1792, 0)));

    // has_next_layer must validate next_layer descriptor too.
    let mut with_bad_next = q4_mixed;
    with_bad_next.has_next_layer = 1;
    with_bad_next.next_layer = Qwen4LayerDesc::default(); // hs=0 -> invalid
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

    // Striped Q3-in / Q4-down expert (hs=512, inter=512) so striping visibly rearranges bytes.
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
    // Sanity check that striping actually transforms the payload.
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

    // 1. run_miss_jobs_dio with mixed AegonDirect + Aegon
    unsafe { std::ptr::write_bytes(slab_ptr, 0xEE, n_experts * slot_stride) };
    let jobs = make_mixed();
    run_miss_jobs_dio(&jobs, &en, slot_stride, eng.direct_pool()).unwrap();
    verify_slots("run_miss_jobs_dio");

    // 2. run_miss_jobs_in_scope_dio with mixed AegonDirect + Aegon
    unsafe { std::ptr::write_bytes(slab_ptr, 0xDD, n_experts * slot_stride) };
    let jobs = make_mixed();
    std::thread::scope(|s| {
        run_miss_jobs_in_scope_dio(s, &jobs, &en, slot_stride, eng.direct_pool()).unwrap();
    });
    verify_slots("run_miss_jobs_in_scope_dio");

    // 3. run_miss_jobs_opt_dio with mixed AegonDirect + Aegon + None
    unsafe { std::ptr::write_bytes(slab_ptr, 0xCC, n_experts * slot_stride) };
    let mut jobs = make_mixed();
    let opt_jobs = vec![Some(jobs.remove(0)), None, Some(jobs.remove(0)), Some(jobs.remove(0))];
    run_miss_jobs_opt_dio(&opt_jobs, &en, slot_stride, eng.direct_pool()).unwrap();
    verify_slots("run_miss_jobs_opt_dio");

    // 4. run_miss_jobs_opt_in_scope_dio with mixed AegonDirect + Aegon + None
    unsafe { std::ptr::write_bytes(slab_ptr, 0xBB, n_experts * slot_stride) };
    let mut jobs = make_mixed();
    let opt_jobs = vec![Some(jobs.remove(0)), None, Some(jobs.remove(0)), Some(jobs.remove(0))];
    std::thread::scope(|s| {
        run_miss_jobs_opt_in_scope_dio(s, &opt_jobs, &en, slot_stride, eng.direct_pool())
            .unwrap();
    });
    verify_slots("run_miss_jobs_opt_in_scope_dio");

    // 5. Missing DirectIO pool with AegonDirect must error rather than silently skip.
    let jobs = make_mixed();
    assert!(run_miss_jobs_dio(&jobs, &en, slot_stride, None).is_err());

    // 6. submit_warmup_prefetches must apply the per-layer ExpertStripeSpec.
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
        dsp_lease: DspResourceLease::new(4, 8 * 1024 * 1024, false, true),
        slabs: Vec::new(),
        layer_descs: vec![Qwen4LayerDesc::default(); cfg.num_hidden_layers],
        expert_names: Vec::new(),
        max_expert_bytes: 0,
        ple_weights: (0..cfg.num_hidden_layers).map(|_| None).collect(),
        output_hc_norm: vec![1.0f32; hc_hs],
        output_hc_down: "output_hc_down.weight".to_string(),
        output_hc_up: "output_hc_up.weight".to_string(),
        lm_head_name: "output.weight".to_string(),
        lm_head_ptr: std::ptr::null_mut(),
        lm_head_size: 0,
        lm_head_dsp_va: 0x2000_0000, // non-zero so compute_final_logits hits Method 3 path
        lm_head_sc_off: 0,
        kv_format: KvFormat::F16,
        state_layout,
        state_total_bytes,
        layer_snap_offs: Vec::new(),
        snap_step_stride: 0,
        restore_entries: Vec::new(),
        can_batch_method16: false,
        inv_freq: vec![1.0f32; cfg.rotary_dim / 2],
        mem_at_load: None,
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
                    *rc_ptr = if method == 9 || method == 14 || method == 15 {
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
        engine: HexagonCacheEngine::new(cfg.num_hidden_layers, cfg.num_experts, cfg.num_experts_per_tok, 0, 4096, 1),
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
        expert_cache,
        step_link: Some(link),
        step_link_mem: Some((mem_ptr, mem_dsp_va)),
        lookahead_enabled: false,
        lookahead_routers: Vec::new(),
        prefetch_top: usize::MAX,
        profile: false,
        prof_tokens: 0,
        logits_hash_enabled: false,
        logits_hash: LOGITS_HASH_INIT,
        logits_hash_steps: 0,
        verify_hashes_after: [0u64; 4],
        verify_hashes_len: 0,
        lookahead_hidden: vec![0.0f32; hs],
        lookahead_mixed_b: Vec::new(),
        lookahead_eids: Vec::new(),
        lookahead_scratch: Vec::new(),
        prefill_last_preds: vec![Vec::new(); cfg.num_hidden_layers],
        recording_prefill_preds: false,
        ple_state,
        verify_ple_snaps: PleVerifySnapshots::new(),
        verify_h_streams_b: Vec::new(),
        verify_aux_b: Vec::new(),
        verify_mixed_b: Vec::new(),
        verify_logits_batch: Vec::new(),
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
    // Init did 1 self-check serve call and 1 pause STOP.
    assert_eq!(ctr.serve_calls.load(Ordering::SeqCst), 1);
    assert_eq!(ctr.stop_count.load(Ordering::SeqCst), 1);
    assert!(!ctr.in_flight.load(Ordering::SeqCst));

    // 1. reset() unconditionally pauses active StepLink before Method 6 and zeros state.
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

    // Populate patterned state + PLE + logits so export -> import roundtrip verifies exact preservation.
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

    // 2. export_state() unconditionally pauses active StepLink before Method 6 (0, 1).
    arm_session_step_link(&mut sess);
    assert_eq!(ctr.serve_calls.load(Ordering::SeqCst), 3);
    assert!(ctr.in_flight.load(Ordering::SeqCst));
    let mut exported = HandoffState::default();
    sess.export_state(&mut exported).unwrap();
    assert!(!ctr.in_flight.load(Ordering::SeqCst));
    assert!(!sess.step_link.as_ref().unwrap().is_serving());
    assert_eq!(ctr.stop_count.load(Ordering::SeqCst), 3);

    // Calling export_state() again while already paused must be a no-op on StepLink (no extra STOP).
    let mut exported_again = HandoffState::default();
    sess.export_state(&mut exported_again).unwrap();
    assert_eq!(ctr.stop_count.load(Ordering::SeqCst), 3);
    assert_eq!(exported.pos, exported_again.pos);

    // 3. import_state() with pos == 0 unconditionally pauses active StepLink before Method 6 (1, 0).
    sess.reset(); // resets state & pos to 0 (already paused -> no extra STOP)
    assert_eq!(ctr.stop_count.load(Ordering::SeqCst), 3);
    arm_session_step_link(&mut sess);
    assert_eq!(ctr.serve_calls.load(Ordering::SeqCst), 4);
    assert!(ctr.in_flight.load(Ordering::SeqCst));
    sess.import_state(&exported).unwrap();
    assert!(!ctr.in_flight.load(Ordering::SeqCst));
    assert!(!sess.step_link.as_ref().unwrap().is_serving());
    assert_eq!(ctr.stop_count.load(Ordering::SeqCst), 4);
    assert_eq!(sess.pos, exported.pos);

    // 4. import_state() with pos > 0 (hits drain_dsp_state + Method 6) also pauses active StepLink once.
    arm_session_step_link(&mut sess);
    assert_eq!(ctr.serve_calls.load(Ordering::SeqCst), 5);
    assert!(ctr.in_flight.load(Ordering::SeqCst));
    sess.import_state(&exported).unwrap();
    assert!(!ctr.in_flight.load(Ordering::SeqCst));
    assert!(!sess.step_link.as_ref().unwrap().is_serving());
    assert_eq!(ctr.stop_count.load(Ordering::SeqCst), 5);

    // Re-exporting after import must yield bit-identical state and logits.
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

    // Verify lazy resume still works after import_state pause.
    arm_session_step_link(&mut sess);
    assert_eq!(ctr.serve_calls.load(Ordering::SeqCst), 6);
    assert!(ctr.in_flight.load(Ordering::SeqCst));

    drop(sess);
    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn step_link_paused_before_method3_and_method8() {
    use std::sync::atomic::Ordering;

    // Method 8 & Method 3 pause StepLink and
    // subsequent post() lazily re-arms it; pausing an already-paused link is a no-op.
    {
        let (_va, mut sess, ctr, tmp_path) =
            make_tracking_step_link_session("pause");
        let model = Arc::clone(&sess.model);
        let mut route = Qwen4RouteOut::default();

        // Arm StepLink (Layer 0 MoE), then Layer 1 PLE Method 8 must pause it.
        arm_session_step_link(&mut sess);
        let calls_after_l0 = ctr.serve_calls.load(Ordering::SeqCst);
        let stops_before = ctr.stop_count.load(Ordering::SeqCst);
        assert!(ctr.in_flight.load(Ordering::SeqCst));

        sess.invoke_layer_start(&model, 1, 0, false, &mut route)
            .unwrap();
        assert!(!ctr.in_flight.load(Ordering::SeqCst));
        assert!(!sess.step_link.as_ref().unwrap().is_serving());
        assert_eq!(ctr.stop_count.load(Ordering::SeqCst), stops_before + 1);

        // Second Method 8 while already paused is a no-op (no extra STOP).
        sess.invoke_layer_start(&model, 0, 1, false, &mut route)
            .unwrap();
        assert!(!ctr.in_flight.load(Ordering::SeqCst));
        assert_eq!(ctr.stop_count.load(Ordering::SeqCst), stops_before + 1);

        // Lazy re-arm on next MoE step starts a fresh Method 27 call.
        arm_session_step_link(&mut sess);
        assert_eq!(ctr.serve_calls.load(Ordering::SeqCst), calls_after_l0 + 1);
        assert!(ctr.in_flight.load(Ordering::SeqCst));

        // Method 3 (compute_final_logits) must pause StepLink.
        sess.compute_final_logits(&model).unwrap();
        assert!(!ctr.in_flight.load(Ordering::SeqCst));
        assert!(!sess.step_link.as_ref().unwrap().is_serving());
        assert_eq!(ctr.stop_count.load(Ordering::SeqCst), stops_before + 2);

        // Next token's Layer 0 Method 8 is a no-op (already paused by Method 3).
        sess.invoke_layer_start(&model, 0, 2, false, &mut route)
            .unwrap();
        assert_eq!(ctr.stop_count.load(Ordering::SeqCst), stops_before + 2);

        // Re-arming for the next token's MoE layer succeeds cleanly.
        arm_session_step_link(&mut sess);
        assert_eq!(ctr.serve_calls.load(Ordering::SeqCst), calls_after_l0 + 2);
        assert!(ctr.in_flight.load(Ordering::SeqCst));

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

    // 1. Mixed file (12 Q2_G64 + 4 Q3_G32 per layer across 4 layers => 48 Q2, 16 Q3).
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

    // Budget = 24 Q2 slots + 12 Q3 slots (~9.6 MiB total) so both pools have surplus above floor.
    let budget_bytes = 24 * s_q2 + 12 * s_q3;
    let pplan = plan_pinned_budget_with(PinnedBudgetInput {
        slot_bytes: s_q3,
        max_slab_bytes: EXPERT_CACHE_SLAB_BYTES,
        trunk_pinned_bytes: 0,
        kv_pinned_bytes: 0,
        t2_min_bytes: 0,
        min_slots: 8,
        pinned_ceiling_env_mb: Some(((budget_bytes + 1024 * 1024 - 1) / (1024 * 1024)) as u64),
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

    // Warm experts in BOTH pools and verify class-isolated strides + byte-exact loads.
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

    // Verify hits in both pools & per-class stats.
    let plan_hit = cache
        .plan_decode_layer(&ws, 0, &ens[0], &[0, 1, 12, 13], &[0.25; 4])
        .unwrap();
    assert_eq!(plan_hit.hits.len(), 4);
    let (_, _, _, cs) = cache.two_pool_stats().unwrap();
    assert_eq!((cs[0].hits, cs[0].misses), (2, 2));
    assert_eq!((cs[1].hits, cs[1].misses), (2, 2));

    // Shrink VA cleanly while keeping both pools usable above floors!
    let before_bytes = cache.total_bytes();
    let release_req = 2 * s_q2 + 2 * s_q3;
    if before_bytes > 8 * s_q2 + 8 * s_q3 + release_req {
        let freed = cache.release_va(1, release_req, 8, 64).expect("two-pool release_va");
        assert!(freed >= release_req);
        let (_, caps_shrunk, _, _) = cache.two_pool_info().unwrap();
        assert!(caps_shrunk[0] >= 4 && caps_shrunk[1] >= 4);
        assert!(cache.total_bytes() < before_bytes);

        // Both pools still serve decode cleanly after shrink!
        let plan_after = cache
            .plan_decode_layer(&ws, 0, &ens[0], &[0, 2, 12, 14], &[0.25; 4])
            .unwrap();
        run_miss_jobs_dio(&plan_after.miss_jobs, &ens[0], s_q3, cache.direct_pool()).unwrap();

        // Regrow VA back to full budget!
        let added = cache.restore_va(1, before_bytes, 64);
        assert!(added > 0);
        let (_, caps_regrown, _, _) = cache.two_pool_info().unwrap();
        assert!(caps_regrown[0] >= caps_shrunk[0] && caps_regrown[1] >= caps_shrunk[1]);
    }

    // Refusing to breach per-class floors leaves cache untouched!
    let snap_total = cache.total_bytes();
    assert!(cache.release_va(1, snap_total, 8, 64).is_err());
    assert_eq!(cache.total_bytes(), snap_total);
    drop(cache);
    let _ = std::fs::remove_file(&mixed_path);

    // 2. Uniform Q2_G64 file MUST stay on single-pool (`two_pool_info().is_none()`).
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
    // Allocate small slot + 64-byte canary immediately after to prove zero memory corruption!
    let mut backing = vec![0xA5u8; small_stride + 64];
    let dst_addr = backing.as_mut_ptr() as usize;
    let en = ExpertNames {
        is_aegon_q2g32: false,
        is_aegon_q2g64: false,
        is_aegon_3d: false,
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
    // In debug builds `debug_assert!` fires; in release builds the hard `Err(...)` fires.
    // Either way, it MUST reject the write and leave the canary untouched!
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run_miss_jobs_dio(&jobs, &en, small_stride, None)
    }));
    match res {
        Ok(Ok(())) => panic!("oversized payload into small slot must fail"),
        Ok(Err(msg)) => assert!(msg.contains("exceeds destination slot stride"), "unexpected: {msg}"),
        Err(_) => {
            // Expected in debug builds where debug_assert! trips before returning Err.
            assert!(cfg!(debug_assertions), "release builds must return Err, not panic");
        }
    }
    assert!(
        backing[small_stride..].iter().all(|&b| b == 0xA5),
        "canary after small slot was corrupted!"
    );
}

#[test]
fn twopool_mixed_host_simulation_eviction_parity() {
    use aegon_core::moe_ram_tier::RamTierConfig;

    // Mixed Q2_G64 + Q3_G32 archive: 4 layers x 16 experts (10 Q2_G64 + 6 Q3_G32 per layer).
    // Compare a tight two-pool cache (cap0 = 8, cap1 = 6 -> forces heavy evictions in BOTH
    // classes, plus T2 RAM tier + async prefetch) against an unlimited cache holding all 64
    // experts: every expert's cached weight bytes & FFN output must match BIT-FOR-BIT!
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

    // Reference unlimited single-pool cache (holds all 64 experts -> 0 evictions).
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

    // Tight two-pool cache: cap0 = 8 (Q2_G64 @ s_q2), cap1 = 6 (Q3_G32 @ s_q3) + T2 RAM tier!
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

    // Helper: deterministic weighted accumulation over expert payload bytes (mirrors DSP MoE
    // logit contribution directly from the cached slot VA -> host ptr).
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
            // Check 128-byte HVX zeroed tail on EVERY active expert!
            assert!(
                bytes[plen..(plen + 128).min(st.stride)]
                    .iter()
                    .all(|&b| b == 0),
                "HVX tail not zeroed at tok={tok_idx} layer={layer_idx} va={:#x}",
                item.dsp_va
            );
            // Sample deterministic strided bytes across gate, up, and down matrices.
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

    // Replay 24 decode tokens x 4 layers with deterministic mixed Q2/Q3 routing + L+1 prefetch.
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

            // Exercise L+1 prefetch into two-pool cache!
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

    // Verify evictions genuinely occurred in BOTH size classes AND T2 hits occurred!
    let cs = tp_eng.cache.class_stats().expect("two-pool class stats");
    assert!(cs[0].evictions > 0, "expected class-0 (Q2_G64) evictions, got 0");
    assert!(cs[1].evictions > 0, "expected class-1 (Q3_G32) evictions, got 0");
    assert_eq!(ref_eng.stats().evictions, 0);
    assert!(t2.stats().demotions > 0);

    // Also verify grouped prefill batch B=2 parity under evicting two-pool cache!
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
