//! Regression tests for MiniCPM5-15B long-context (`pos >= 1288, kv_cap = 2048`)
//! speculative verification on Hexagon v75 (`Method 8/9/14/15/16/27`) and
//! `StepLink` (`Method 27`) quiescence + ARM64 cache-coherency invariants.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use aegon_hexagon::step_link::{ROUTE_BYTES, STEP_BYTES, ServeFn, StepLink, StepLinkMem};

const STOP: u32 = u32::MAX;
const RC_UNKNOWN_METHOD: i32 = -99;

fn mailbox() -> Box<StepLinkMem> {
    // SAFETY: StepLinkMem is plain data / atomics.
    unsafe { Box::new(std::mem::zeroed()) }
}

/// Stand-in for DSP `op_step_link_serve` (Method 27) that tracks whether Method 27 is
/// currently active on `dsp_handle` so tests can assert zero overlap with Method 16.
fn tracking_fake_dsp(
    mem: usize,
    calls: Arc<AtomicUsize>,
    in_flight: Arc<AtomicBool>,
    overlap_detected: Arc<AtomicBool>,
    other_rpc_active: Arc<AtomicBool>,
    fail_on_call: usize,
    idle: Duration,
) -> ServeFn {
    Box::new(move |[va, mut last, _]| {
        assert_eq!(va, 0x2000);
        let call_num = calls.fetch_add(1, Ordering::SeqCst) + 1;
        in_flight.store(true, Ordering::SeqCst);
        let m = mem as *mut StepLinkMem;
        let mut t = Instant::now();
        let res = loop {
            if other_rpc_active.load(Ordering::SeqCst) {
                overlap_detected.store(true, Ordering::SeqCst);
            }
            // SAFETY: test owns the mailbox for the lifetime of StepLink.
            unsafe {
                let cmd_seq = &*(m as *const u32 as *const AtomicU32);
                let seq = cmd_seq.load(Ordering::Acquire);
                if seq == last {
                    if t.elapsed() > idle {
                        break Ok(());
                    }
                    std::thread::yield_now();
                    continue;
                }
                if fail_on_call != 0 && call_num == fail_on_call {
                    break Err("remote_handle64_invoke(method=27) failed: 0x00000068".into());
                }
                let method = *(m as *const u32).add(1);
                let done_seq = &*((m as *const u8).add(1152) as *const AtomicU32);
                let rc_ptr = (m as *mut u8).add(1156) as *mut i32;
                let stop = method == STOP;
                if !stop {
                    *rc_ptr = if method == 9 || method == 14 || method == 15 {
                        0
                    } else {
                        RC_UNKNOWN_METHOD
                    };
                } else {
                    *rc_ptr = 0;
                }
                last = seq;
                done_seq.store(seq, Ordering::Release);
                if stop {
                    break Ok(());
                }
            }
            t = Instant::now();
        };
        in_flight.store(false, Ordering::SeqCst);
        res
    })
}

/// Regression check: `Qwen35MoeSessionState::invoke_moe_step` must flush CPU caches for
/// `miss_ptrs` (`cache_write_back`) before `link.post(...)`, matching `qwen4_moe_dsp/step.rs`,
/// and both MoE sessions must pause `step_link` before entering batched Method 12/16 paths.
#[test]
fn qwen35_moe_step_link_flushes_miss_ptrs_and_quiesces_before_batch() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let src = std::fs::read_to_string(manifest_dir.join("src/qwen35_dsp.rs"))
        .expect("read src/qwen35_dsp.rs");

    let invoke_start = src
        .find("fn invoke_moe_step(")
        .expect("find Qwen35MoeSessionState::invoke_moe_step");
    let invoke_end = src[invoke_start..]
        .find("fn run_single(")
        .map(|o| invoke_start + o)
        .expect("find run_single after invoke_moe_step");
    let invoke_body = &src[invoke_start..invoke_end];
    let post_idx = invoke_body
        .find("link.post_with_sync_lens(")
        .or_else(|| invoke_body.find("link.post("))
        .expect("find link.post_with_sync_lens or link.post in invoke_moe_step");
    assert!(
        invoke_body[..post_idx].contains("cache_write_back("),
        "Qwen35MoeSessionState::invoke_moe_step must call cache_write_back on miss_ptrs before link.post"
    );

    let run_single_end = src[invoke_end..]
        .find("fn invoke_prefill_moe_chunk(")
        .map(|o| invoke_end + o)
        .expect("find invoke_prefill_moe_chunk after run_single");
    let run_single_body = &src[invoke_end..run_single_end];
    assert!(
        run_single_body.contains("pause_step_link"),
        "Qwen35MoeSessionState::run_single must pause step_link before returning so Method 27 cannot overlap with Method 10/12/16/31"
    );

    let run_batch_start = src
        .find("fn run_batch(")
        .expect("find Qwen35MoeSessionState::run_batch");
    let run_batch_body = &src[run_batch_start..run_batch_start + 512];
    assert!(
        run_batch_body.contains("pause_step_link"),
        "Qwen35MoeSessionState::run_batch must pause step_link before invoking Method 16"
    );

    let q4_src = ["session", "step", "prefill"]
        .map(|m| {
            let path = manifest_dir.join(format!("src/qwen4_moe_dsp/{m}.rs"));
            std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
        })
        .concat();
    let open_start = q4_src
        .find("pub(crate) fn open_step_link_raw(")
        .expect("find open_step_link_raw");
    let open_end = q4_src[open_start..]
        .find("fn open_step_link(")
        .map(|o| open_start + o)
        .expect("find open_step_link after open_step_link_raw");
    assert!(
        q4_src[open_start..open_end].contains("link.pause()"),
        "open_step_link_raw must pause Method 27 after the init self-check"
    );
    let m16_start = q4_src
        .find("fn run_method16_chunk(")
        .expect("find run_method16_chunk");
    assert!(
        q4_src[m16_start..m16_start + 512].contains("link.pause()"),
        "Qwen4MoeHexagonSession::run_method16_chunk must pause Method 27 before Method 16"
    );
}

#[test]
fn step_link_pause_prevents_method16_overlap_and_resumes() {
    let mut mem = mailbox();
    let p: *mut StepLinkMem = &mut *mem;
    let calls = Arc::new(AtomicUsize::new(0));
    let in_flight = Arc::new(AtomicBool::new(false));
    let overlap = Arc::new(AtomicBool::new(false));
    let other_rpc = Arc::new(AtomicBool::new(false));

    let mut link = unsafe {
        StepLink::new(
            p,
            0x2000,
            tracking_fake_dsp(
                p as usize,
                calls.clone(),
                in_flight.clone(),
                overlap.clone(),
                other_rpc.clone(),
                0,
                Duration::from_millis(50),
            ),
        )
    }
    .unwrap();

    // Pause right after init (matching open_step_link_raw) -> idempotent when called twice.
    link.pause().unwrap();
    assert!(!link.is_serving());
    assert!(!in_flight.load(Ordering::SeqCst));
    link.pause().unwrap();
    assert!(!link.is_serving());

    // Alternate 20 single-token rounds (multiple layers per round) + pause + simulated Method 16.
    for round in 0..20usize {
        for layer in 0..4usize {
            let mut step = [0u8; STEP_BYTES];
            step[0] = (round * 4 + layer) as u8;
            let method = if layer % 2 == 0 { 14 } else { 15 };
            let vas: &[u32] = if method == 14 { &[] } else { &[0x10000, 0x20000] };
            let sync_bytes = if method == 14 { 0 } else { 4096 };
            link.post(method, &step, &[0.0; 128], vas, sync_bytes).unwrap();
            let mut stats = [0u64; 4];
            let mut route = [0u8; ROUTE_BYTES];
            link.wait(&mut stats, if method == 14 { None } else { Some(&mut route) }, &mut [])
                .unwrap();
        }
        assert!(link.is_serving());
        link.pause().unwrap();
        assert!(!link.is_serving());
        assert!(!in_flight.load(Ordering::SeqCst));

        // Simulate Method 12/16 running concurrently on the same dsp_handle:
        other_rpc.store(true, Ordering::SeqCst);
        let concurrent = in_flight.load(Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(1));
        other_rpc.store(false, Ordering::SeqCst);
        assert!(
            !concurrent && !overlap.load(Ordering::SeqCst),
            "Method 27 remained in-flight while Method 16 ran (round {round})"
        );
    }
    // 1 initial check + 20 resumed rounds = 21 Method 27 invokes total.
    assert_eq!(calls.load(Ordering::SeqCst), 21);
    drop(link);
}

#[test]
fn step_link_pause_handles_idle_timeout_race_and_surfaces_0x68_error() {
    // 1. Idle timeout racing with pause() must return Ok and resume cleanly.
    {
        let mut mem = mailbox();
        let p: *mut StepLinkMem = &mut *mem;
        let calls = Arc::new(AtomicUsize::new(0));
        let in_flight = Arc::new(AtomicBool::new(false));
        let overlap = Arc::new(AtomicBool::new(false));
        let other_rpc = Arc::new(AtomicBool::new(false));

        let mut link = unsafe {
            StepLink::new(
                p,
                0x2000,
                tracking_fake_dsp(
                    p as usize,
                    calls.clone(),
                    in_flight.clone(),
                    overlap,
                    other_rpc,
                    0,
                    Duration::from_micros(150),
                ),
            )
        }
        .unwrap();

        for i in 0..30usize {
            link.post(9, &[i as u8; STEP_BYTES], &[0.0; 128], &[], 0)
                .unwrap();
            link.wait(&mut [0u64; 4], None, &mut []).unwrap();
            if i % 3 == 0 {
                std::thread::sleep(Duration::from_micros(150));
            }
            link.pause().unwrap();
            assert!(!link.is_serving());
            assert!(!in_flight.load(Ordering::SeqCst));
        }
        drop(link);
    }

    // 2. If Method 27 fails with 0x00000068 (ECONNRESET), error surfaces clearly.
    {
        let mut mem = mailbox();
        let p: *mut StepLinkMem = &mut *mem;
        let calls = Arc::new(AtomicUsize::new(0));
        let in_flight = Arc::new(AtomicBool::new(false));
        let overlap = Arc::new(AtomicBool::new(false));
        let other_rpc = Arc::new(AtomicBool::new(false));

        let mut link = unsafe {
            StepLink::new(
                p,
                0x2000,
                tracking_fake_dsp(
                    p as usize,
                    calls,
                    in_flight,
                    overlap,
                    other_rpc,
                    2, // fail on the 2nd Method 27 call
                    Duration::from_millis(50),
                ),
            )
        }
        .unwrap();
        link.pause().unwrap();
        link.post(9, &[0u8; STEP_BYTES], &[0.0; 128], &[], 0)
            .unwrap();
        let err = link.wait(&mut [0u64; 4], None, &mut []).unwrap_err();
        assert!(
            err.contains("0x00000068"),
            "expected 0x00000068 in error, got: {err}"
        );
    }
}

const LONG_CTX_HARNESS_C: &str = r#"
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <unistd.h>
#include <sys/mman.h>

#define main hvx_moe_q34_verify_orig_main
#include "hvx_moe_q34_verify.c"
#undef main

static int test_minicpm5_long_ctx_verify_b2_to_b8_and_pause(void) {
    const uint32_t hs = 2048u, n_heads = 32u, n_kv = 2u, hd = 128u, rot = 128u;
    const uint32_t n_exp = 160u, top_k = 16u, inter = 512u, shexp_inter = 512u;
    const uint32_t kv_cap = 2048u;
    const float attn_scale = 1.0f / sqrtf((float)hd);

    size_t kv_tensor_bytes = (size_t)n_kv * kv_cap * hd * 2u;
    size_t l1_k_off = 0u;
    size_t l1_v_off = align_up_sz(l1_k_off + kv_tensor_bytes, 128u);
    size_t l2_k_off = align_up_sz(l1_v_off + kv_tensor_bytes, 128u);
    size_t l2_v_off = align_up_sz(l2_k_off + kv_tensor_bytes, 128u);
    size_t state_bytes = align_up_sz(l2_v_off + kv_tensor_bytes, 4096u);

    moe_layer_fixture_t L1, L2;
    build_moe_layer_fixture(
        &L1, hs, n_heads, n_kv, hd, rot, 1u, 0u, attn_scale,
        n_exp, top_k, inter, shexp_inter, 1u, 3.66f, 1e-20f,
        EXP_FMT_Q4_STRIPE, EXP_FMT_Q4_STRIPE,
        kv_cap, (uint32_t)l1_k_off, (uint32_t)l1_v_off, 0x7001ULL
    );
    build_moe_layer_fixture(
        &L2, hs, n_heads, n_kv, hd, rot, 1u, 0u, attn_scale,
        n_exp, top_k, inter, shexp_inter, 1u, 3.66f, 1e-20f,
        EXP_FMT_Q3_STRIPE, EXP_FMT_Q3_STRIPE,
        kv_cap, (uint32_t)l2_k_off, (uint32_t)l2_v_off, 0x7002ULL
    );

    uint8_t *st_base = (uint8_t *)xalloc_low32(state_bytes);
    uint8_t *st_seq  = (uint8_t *)xalloc_low32(state_bytes);
    uint8_t *st_bat  = (uint8_t *)xalloc_low32(state_bytes);

    // Populate KV slots [0..1288) to match needle_long.txt's exact 1288-token prefill length.
    rng_t r = { 0x7099ULL };
    {
        float row[128];
        uint16_t *k1 = (uint16_t *)(st_base + l1_k_off);
        uint16_t *v1 = (uint16_t *)(st_base + l1_v_off);
        uint16_t *k2 = (uint16_t *)(st_base + l2_k_off);
        uint16_t *v2 = (uint16_t *)(st_base + l2_v_off);
        for (uint32_t h = 0u; h < n_kv; h++) {
            for (uint32_t p = 0u; p < 1288u; p++) {
                for (uint32_t d = 0u; d < hd; d++) row[d] = rng_f32(&r, 0.4f);
                ref_vhf_pack_row(row, k1 + ((size_t)h * kv_cap + p) * hd, hd);
                for (uint32_t d = 0u; d < hd; d++) row[d] = rng_f32(&r, 0.4f);
                ref_vhf_pack_row(row, v1 + ((size_t)h * kv_cap + p) * hd, hd);
                for (uint32_t d = 0u; d < hd; d++) row[d] = rng_f32(&r, 0.4f);
                ref_vhf_pack_row(row, k2 + ((size_t)h * kv_cap + p) * hd, hd);
                for (uint32_t d = 0u; d < hd; d++) row[d] = rng_f32(&r, 0.4f);
                ref_vhf_pack_row(row, v2 + ((size_t)h * kv_cap + p) * hd, hd);
            }
        }
        memcpy(st_seq, st_base, state_bytes);
    }

    const uint32_t POS0 = 1288u;
    const uint32_t MAXB = 8u;
    float *h_in = (float *)xalloc_aligned(128u, (size_t)(MAXB + 1u) * hs * 4u);
    float *aux  = (float *)xalloc_aligned(128u, (size_t)(MAXB + 1u) * 128u * 4u);
    for (uint32_t t = 0u; t <= MAXB; t++) {
        for (uint32_t c = 0u; c < hs; c++) h_in[(size_t)t * hs + c] = rng_f32(&r, 0.7f);
        ref_fill_rope_aux(aux + (size_t)t * 128u, rot, 5000000.0f, POS0 + t);
    }

    // 1. Sequential B=1 at pos=1288..1295 using Method 8 + Method 27 step_link (M14+M15 & M9,
    //    explicit STEP_LINK_STOP pause after each token matching Qwen35MoeSessionState::run_single).
    float *h_seq = (float *)xalloc_aligned(128u, (size_t)MAXB * hs * 4u);
    qwen4_route_out_t seq_ro1[8], seq_ro2[8];
    for (uint32_t t = 0u; t < MAXB; t++) {
        uint32_t pos = POS0 + t;
        qwen4_layer_desc_t d1 = L1.desc; d1.pos = pos; d1.state_dsp_va = (uint32_t)(uintptr_t)st_seq;
        qwen4_layer_desc_t d2 = L2.desc; d2.pos = pos; d2.state_dsp_va = (uint32_t)(uintptr_t)st_seq;
        qwen4_route_out_t ro1, ro2;
        if (invoke_m8(&d1, aux + (size_t)t * 128u, h_in + (size_t)t * hs, &ro1) != 0) return 10;
        seq_ro1[t] = ro1;

        step_link_t *sl = (step_link_t *)xalloc_low32(sizeof(step_link_t));
        step_link_thr_arg_t warg = { sl, (uint32_t)(uintptr_t)sl, 0, 0 };
        pthread_t th;
        if (pthread_create(&th, NULL, step_link_worker_fn, &warg) != 0) return 11;

        qwen4_moe_step_desc_t s1h, s1m, s2;
        fill_step_from_route(&s1h, &L1, &ro1, 0u, 6u, top_k);
        fill_step_from_route(&s1m, &L1, &ro1, 6u, 10u, top_k);
        s1m.has_next_layer = 1u; s1m.next_layer = d2;

        sl->method = 14u; sl->n_sync = 0u; sl->sync_bytes = 0u;
        memcpy(sl->aux, aux + (size_t)t * 128u, 128u * 4u);
        sl->step = s1h;
        __atomic_store_n(&sl->cmd_seq, 1u, __ATOMIC_RELEASE);
        if (step_link_wait_seq(sl, &warg, 1u) != 0 || sl->rc != 0) return 12;

        sl->method = 15u; sl->n_sync = 10u; sl->sync_bytes = L1.gate_bytes + L1.up_bytes + L1.down_bytes;
        for (uint32_t k = 0u; k < 10u; k++) sl->sync_va[k] = s1m.exp_dsp_va[k];
        memcpy(sl->aux, aux + (size_t)t * 128u, 128u * 4u);
        sl->step = s1m;
        __atomic_store_n(&sl->cmd_seq, 2u, __ATOMIC_RELEASE);
        if (step_link_wait_seq(sl, &warg, 2u) != 0 || sl->rc != 0) return 13;
        ro2 = sl->route;
        seq_ro2[t] = ro2;

        fill_step_from_route(&s2, &L2, &ro2, 0u, top_k, top_k);
        s2.return_h_streams = 1u;
        sl->method = 9u; sl->n_sync = 16u; sl->sync_bytes = L2.gate_bytes + L2.up_bytes + L2.down_bytes;
        for (uint32_t k = 0u; k < 16u; k++) sl->sync_va[k] = s2.exp_dsp_va[k];
        memcpy(sl->aux, aux + (size_t)t * 128u, 128u * 4u);
        sl->step = s2;
        __atomic_store_n(&sl->cmd_seq, 3u, __ATOMIC_RELEASE);
        if (step_link_wait_seq(sl, &warg, 3u) != 0 || sl->rc != 0) return 14;
        memcpy(h_seq + (size_t)t * hs, sl->h_out, hs * 4u);

        sl->method = STEP_LINK_STOP;
        __atomic_store_n(&sl->cmd_seq, 4u, __ATOMIC_RELEASE);
        pthread_join(th, NULL);
        if (warg.rc != 0) return 15;
        xfree_low32(sl, sizeof(step_link_t));
    }

    // 2. Batched Method 16 verify at pos0=1288 for B = 4 (ngram max + rollback) and B = 8 (DSpark max)
    //    with 11-group chunking, <4 row-sliced tail, and fused next-layer trunk -> 0-BIT EXACT vs Method 27!
    qwen4_exp_group_t *groups = (qwen4_exp_group_t *)xalloc_aligned(128u, 256u * sizeof(qwen4_exp_group_t));
    uint32_t bs[] = { 4u, 8u };
    for (uint32_t bi = 0u; bi < 2u; bi++) {
        uint32_t B = bs[bi];
        memcpy(st_bat, st_base, state_bytes);
        float *h_bat = (float *)xalloc_aligned(128u, (size_t)B * hs * 4u);
        qwen4_route_out_t ro1_b[8], ro2_b[8];

        qwen4_prefill_desc_t td;
        memset(&td, 0, sizeof(td));
        td.op_code = 0u; td.batch = B; td.flags = 1u; td.hs = hs; td.hc = 1u; td.inter = inter; td.top_k = top_k;
        td.layer = L1.desc; td.layer.pos = POS0; td.layer.state_dsp_va = (uint32_t)(uintptr_t)st_bat;
        if (invoke_m16_trunk(&td, aux, h_in, ro1_b) != 0) return 20;
        for (uint32_t t = 0u; t < B; t++) {
            if (memcmp(&ro1_b[t], &seq_ro1[t], sizeof(qwen4_route_out_t)) != 0) return 21;
        }

        uint32_t ng1 = build_groups_from_routes(&L1, ro1_b, B, top_k, groups);
        uint32_t off = 0u;
        while (off < ng1) {
            uint32_t take = (ng1 - off) > 11u ? 11u : (ng1 - off);
            uint32_t is_first = (off == 0u) ? 1u : 0u;
            uint32_t is_last = (off + take == ng1) ? 1u : 0u;
            qwen4_prefill_desc_t md;
            memset(&md, 0, sizeof(md));
            md.op_code = 1u; md.batch = B;
            md.flags = Q4P_FLAG_EXP_Q4_STRIPE | (is_first ? 1u : 0u) | (is_last ? (2u | 16u) : 0u);
            md.hs = hs; md.hc = 1u; md.inter = inter;
            md.gate_bytes = L1.gate_bytes; md.up_bytes = L1.up_bytes;
            md.n_groups = take; md.top_k = top_k;
            if (is_last) {
                md.layer = L2.desc; md.layer.pos = POS0; md.layer.state_dsp_va = (uint32_t)(uintptr_t)st_bat;
            }
            if (invoke_m16_moe(&md, groups + off, take, is_last ? ro2_b : NULL, NULL) != 0) return 22;
            off += take;
        }
        for (uint32_t t = 0u; t < B; t++) {
            if (memcmp(&ro2_b[t], &seq_ro2[t], sizeof(qwen4_route_out_t)) != 0) return 23;
        }

        uint32_t ng2 = build_groups_from_routes(&L2, ro2_b, B, top_k, groups);
        off = 0u;
        while (off < ng2) {
            uint32_t take = (ng2 - off) > 11u ? 11u : (ng2 - off);
            uint32_t is_first = (off == 0u) ? 1u : 0u;
            uint32_t is_last = (off + take == ng2) ? 1u : 0u;
            qwen4_prefill_desc_t md;
            memset(&md, 0, sizeof(md));
            md.op_code = 1u; md.batch = B;
            md.flags = Q4P_FLAG_EXP_Q3_STRIPE | (is_first ? 1u : 0u) | (is_last ? (2u | 4u) : 0u);
            md.hs = hs; md.hc = 1u; md.inter = inter;
            md.gate_bytes = L2.gate_bytes; md.up_bytes = L2.up_bytes;
            md.n_groups = take; md.top_k = top_k;
            if (invoke_m16_moe(&md, groups + off, take, NULL, is_last ? h_bat : NULL) != 0) return 24;
            off += take;
        }

        char lbl[64];
        snprintf(lbl, sizeof(lbl), "MiniCPM5 long-ctx pos=1288 B=%u vs M27", B);
        if (check_bit_exact_f32(h_seq, h_bat, (size_t)B * hs, lbl) != 0) return 25;

        // For B=4, test rollback keep=2 followed by a plain step at pos=1290 with token MAXB!
        if (B == 4u) {
            float *h_rb = (float *)xalloc_aligned(128u, hs * 4u);
            float *h_cl = (float *)xalloc_aligned(128u, hs * 4u);
            uint8_t *st_cl = (uint8_t *)xalloc_low32(state_bytes);
            memcpy(st_cl, st_base, state_bytes);
            for (uint32_t step_i = 0u; step_i < 3u; step_i++) {
                uint32_t src_t = (step_i < 2u) ? step_i : MAXB;
                uint32_t p = POS0 + step_i;
                qwen4_layer_desc_t d1 = L1.desc; d1.pos = p; d1.state_dsp_va = (uint32_t)(uintptr_t)st_cl;
                qwen4_layer_desc_t d2 = L2.desc; d2.pos = p; d2.state_dsp_va = (uint32_t)(uintptr_t)st_cl;
                qwen4_route_out_t r1, r2, dro;
                if (invoke_m8(&d1, aux + (size_t)step_i * 128u, h_in + (size_t)src_t * hs, &r1) != 0) return 30;
                qwen4_moe_step_desc_t s1, s2;
                fill_step_from_route(&s1, &L1, &r1, 0u, top_k, top_k); s1.has_next_layer = 1u; s1.next_layer = d2;
                if (invoke_m9_or_m15(9u, &s1, aux + (size_t)step_i * 128u, &r2, NULL) != 0) return 31;
                fill_step_from_route(&s2, &L2, &r2, 0u, top_k, top_k); s2.return_h_streams = 1u;
                if (invoke_m9_or_m15(9u, &s2, aux + (size_t)step_i * 128u, &dro, h_cl) != 0) return 32;
            }
            {
                uint32_t p = POS0 + 2u;
                qwen4_layer_desc_t d1 = L1.desc; d1.pos = p; d1.state_dsp_va = (uint32_t)(uintptr_t)st_bat;
                qwen4_layer_desc_t d2 = L2.desc; d2.pos = p; d2.state_dsp_va = (uint32_t)(uintptr_t)st_bat;
                qwen4_route_out_t r1, r2, dro;
                if (invoke_m8(&d1, aux + 2u * 128u, h_in + (size_t)MAXB * hs, &r1) != 0) return 33;
                qwen4_moe_step_desc_t s1, s2;
                fill_step_from_route(&s1, &L1, &r1, 0u, top_k, top_k); s1.has_next_layer = 1u; s1.next_layer = d2;
                if (invoke_m9_or_m15(9u, &s1, aux + 2u * 128u, &r2, NULL) != 0) return 34;
                fill_step_from_route(&s2, &L2, &r2, 0u, top_k, top_k); s2.return_h_streams = 1u;
                if (invoke_m9_or_m15(9u, &s2, aux + 2u * 128u, &dro, h_rb) != 0) return 35;
            }
            if (check_bit_exact_f32(h_cl, h_rb, hs, "MiniCPM5 long-ctx pos=1288 rollback keep=2") != 0) return 36;
            xfree_low32(st_cl, state_bytes);
            free(h_rb); free(h_cl);
        }
        free(h_bat);
    }

    free(groups); free(h_in); free(aux); free(h_seq);
    xfree_low32(st_base, state_bytes);
    xfree_low32(st_seq, state_bytes);
    xfree_low32(st_bat, state_bytes);
    free_moe_layer_fixture(&L1);
    free_moe_layer_fixture(&L2);
    printf("MINICPM5_LONG_CTX_VERIFY PASS (pos=1288..1295, kv_cap=2048, B=4,8 0-bit exact + rollback)\n");
    return 0;
}

int main(void) {
    dsp_init_host();
    int rc = test_minicpm5_long_ctx_verify_b2_to_b8_and_pause();
    dsp_shutdown_host();
    return rc;
}
"#;

fn build_long_ctx_verifier() -> &'static PathBuf {
    static BIN: OnceLock<PathBuf> = OnceLock::new();
    BIN.get_or_init(|| {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let dsp_dir = manifest_dir
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("dsp/aegon_dsp");
        let pid = std::process::id();
        let src = std::env::temp_dir().join(format!("aegon_moe_long_verify_{pid}.c"));
        let out = std::env::temp_dir().join(format!("aegon_moe_long_verify_{pid}"));
        std::fs::write(&src, LONG_CTX_HARNESS_C).expect("write long-ctx C harness");
        let status = Command::new("cc")
            .args([
                "-O0",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wno-unused-function",
                "-Wno-psabi",
                "-I",
            ])
            .arg(&dsp_dir)
            .arg(&src)
            .arg("-o")
            .arg(&out)
            .args(["-lpthread", "-lm"])
            .status()
            .expect("failed to invoke host C compiler for long-ctx verifier");
        let _ = std::fs::remove_file(&src);
        assert!(status.success(), "compiling long-ctx HVX verifier failed");
        out
    })
}

#[test]
fn hvx_host_minicpm5_long_ctx_verify_b2_to_b8_and_step_link_pause() {
    let bin = build_long_ctx_verifier();
    let out = Command::new(bin)
        .output()
        .expect("failed to execute long-ctx HVX verifier");
    assert!(
        out.status.success(),
        "long-ctx HVX verifier failed (rc={:?}):\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}
