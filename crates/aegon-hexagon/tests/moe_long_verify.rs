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

#[test]
fn qwen35_moe_step_link_flushes_miss_ptrs_and_quiesces_before_batch() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let src = std::fs::read_to_string(manifest_dir.join("src/qwen35_dsp/moe_session.rs"))
        .expect("read src/qwen35_dsp/moe_session.rs");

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
        q4_src[m16_start..m16_start + 1024].contains("link.pause()"),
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

    link.pause().unwrap();
    assert!(!link.is_serving());
    assert!(!in_flight.load(Ordering::SeqCst));
    link.pause().unwrap();
    assert!(!link.is_serving());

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

        other_rpc.store(true, Ordering::SeqCst);
        let concurrent = in_flight.load(Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(1));
        other_rpc.store(false, Ordering::SeqCst);
        assert!(
            !concurrent && !overlap.load(Ordering::SeqCst),
            "Method 27 remained in-flight while Method 16 ran (round {round})"
        );
    }
    assert_eq!(calls.load(Ordering::SeqCst), 21);
    drop(link);
}

#[test]
fn step_link_pause_handles_idle_timeout_race_and_surfaces_0x68_error() {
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
                    2,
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

static void fill_q2g64_soa(uint8_t *buf, uint32_t rows, uint32_t cols, rng_t *r, float scale_mag) {
    uint32_t sc_off = 0u, tot = 0u;
    aegon_q2g64_mat_layout(rows, cols, &sc_off, &tot);
    size_t qs_bytes = (size_t)rows * (cols >> 2);
    for (size_t i = 0u; i < qs_bytes; i++) buf[i] = (uint8_t)(rng_u32(r) >> 24);
    uint16_t *sc = (uint16_t *)(buf + sc_off);
    size_t n_sc = (size_t)rows * (cols >> 6);
    for (size_t i = 0u; i < n_sc; i++) {
        float s = scale_mag * (0.25f + 0.75f * ((float)(rng_u32(r) & 255u) / 255.0f));
        sc[i] = ref_f32_to_f16(s);
    }
}

typedef struct {
    qwen4_layer_desc_t desc;
    uint8_t *slab;
    size_t slab_bytes;
    uint8_t *exps[16];
    uint8_t exp_dt[16];
    size_t exp_alloc[16];
} qwen4_dn_layer_t;

static void build_qwen4_hc_layer(
    qwen4_dn_layer_t *out,
    uint32_t is_full,
    uint32_t hs, uint32_t hc, uint32_t lr,
    uint32_t n_heads, uint32_t n_kv, uint32_t hd, uint32_t rot,
    uint32_t n_kh, uint32_t n_vh, uint32_t d_k, uint32_t inner,
    uint32_t n_exp, uint32_t top_k, uint32_t inter, uint32_t sh_inter,
    uint32_t kv_cap, uint32_t st_off0, uint32_t st_off1, uint64_t seed
) {
    memset(out, 0, sizeof(*out));
    rng_t r = { seed };
    uint32_t hc_hs = hc * hs;
    uint32_t q_dim = n_heads * hd;
    uint32_t kv_dim = n_kv * hd;
    uint32_t qkv_dim = 2u * n_kh * d_k + inner;
    uint32_t d_v = inner / n_vh;

    size_t cur = 0u;
    qwen4_layer_desc_t d;
    memset(&d, 0, sizeof(d));
    d.is_full_attn = is_full;
    d.hidden_size = hs;
    d.hc_count = hc;
    d.hc_lowrank = lr;
    d.num_heads = n_heads;
    d.num_kv_heads = n_kv;
    d.head_dim = hd;
    d.rotary_dim = rot;
    d.ssm_num_k_heads = n_kh;
    d.ssm_num_v_heads = n_vh;
    d.ssm_state_size = d_k;
    d.ssm_inner_size = inner;
    d.num_experts = n_exp;
    d.top_k = top_k;
    d.shexp_inter = sh_inter;
    d.kv_capacity = kv_cap;
    d.rms_norm_eps = 1e-6f;
    d.layer_flags = is_full ? Q4_LAYER_FLAG_KV_Q8 : 0u;

    uint32_t sc = 0u;
    cur = align_up_sz(cur, 128u); d.hc_attn_norm_off = (uint32_t)cur; cur += (size_t)hc_hs * 4u;
    cur = align_up_sz(cur, 128u); d.hc_attn_down_qs_off = (uint32_t)cur; cur += q4_soa_bytes(lr + hc, hc_hs, &sc); d.hc_attn_down_sc_off = d.hc_attn_down_qs_off + sc;
    cur = align_up_sz(cur, 128u); d.hc_attn_up_qs_off = (uint32_t)cur; cur += q4_soa_bytes(hc_hs, lr, &sc); d.hc_attn_up_sc_off = d.hc_attn_up_qs_off + sc;

    if (!is_full) {
        d.state_conv_off = st_off0;
        d.state_s_off = st_off1;
        cur = align_up_sz(cur, 128u); d.qkv_gate_qs_off = (uint32_t)cur; cur += q4_soa_bytes(qkv_dim + inner, hs, &sc); d.qkv_gate_sc_off = d.qkv_gate_qs_off + sc;
        cur = align_up_sz(cur, 128u); d.beta_alpha_f32_off = (uint32_t)cur; cur += (size_t)2u * n_vh * hs * 4u;
        cur = align_up_sz(cur, 128u); d.ssm_out_qs_off = (uint32_t)cur; cur += q4_soa_bytes(hs, inner, &sc); d.ssm_out_sc_off = d.ssm_out_qs_off + sc;
        cur = align_up_sz(cur, 128u); d.ssm_conv1d_off = (uint32_t)cur; cur += (size_t)qkv_dim * 4u * 4u;
        cur = align_up_sz(cur, 128u); d.ssm_a_off = (uint32_t)cur; cur += (size_t)n_vh * 4u;
        cur = align_up_sz(cur, 128u); d.ssm_dt_bias_off = (uint32_t)cur; cur += (size_t)n_vh * 4u;
        cur = align_up_sz(cur, 128u); d.ssm_norm_off = (uint32_t)cur; cur += (size_t)d_v * 4u;
    } else {
        d.kv_k_off = st_off0;
        d.kv_v_off = st_off1;
        cur = align_up_sz(cur, 128u); d.q_norm_off = (uint32_t)cur; cur += (size_t)hd * 4u;
        cur = align_up_sz(cur, 128u); d.k_norm_off = (uint32_t)cur; cur += (size_t)hd * 4u;
        cur = align_up_sz(cur, 128u); d.q_qs_off = (uint32_t)cur; cur += q4_soa_bytes(q_dim * 2u, hs, &sc); d.q_sc_off = d.q_qs_off + sc;
        cur = align_up_sz(cur, 128u); d.k_qs_off = (uint32_t)cur; cur += q4_soa_bytes(kv_dim, hs, &sc); d.k_sc_off = d.k_qs_off + sc;
        cur = align_up_sz(cur, 128u); d.v_qs_off = (uint32_t)cur; cur += q4_soa_bytes(kv_dim, hs, &sc); d.v_sc_off = d.v_qs_off + sc;
        cur = align_up_sz(cur, 128u); d.o_qs_off = (uint32_t)cur; cur += q4_soa_bytes(hs, q_dim, &sc); d.o_sc_off = d.o_qs_off + sc;
    }

    cur = align_up_sz(cur, 128u); d.hc_ffn_norm_off = (uint32_t)cur; cur += (size_t)hc_hs * 4u;
    cur = align_up_sz(cur, 128u); d.hc_ffn_down_qs_off = (uint32_t)cur; cur += q4_soa_bytes(lr + hc, hc_hs, &sc); d.hc_ffn_down_sc_off = d.hc_ffn_down_qs_off + sc;
    cur = align_up_sz(cur, 128u); d.hc_ffn_up_qs_off = (uint32_t)cur; cur += q4_soa_bytes(hc_hs, lr, &sc); d.hc_ffn_up_sc_off = d.hc_ffn_up_qs_off + sc;
    cur = align_up_sz(cur, 128u); d.router_f32_off = (uint32_t)cur; cur += (size_t)n_exp * hs * 4u;
    cur = align_up_sz(cur, 128u); d.shexp_gate_inp_off = (uint32_t)cur; cur += (size_t)hs * 4u;
    cur = align_up_sz(cur, 128u); d.shexp_gate_qs_off = (uint32_t)cur; cur += q4_soa_bytes(sh_inter, hs, &sc); d.shexp_gate_sc_off = d.shexp_gate_qs_off + sc;
    cur = align_up_sz(cur, 128u); d.shexp_up_qs_off = (uint32_t)cur; cur += q4_soa_bytes(sh_inter, hs, &sc); d.shexp_up_sc_off = d.shexp_up_qs_off + sc;
    cur = align_up_sz(cur, 128u); d.shexp_down_qs_off = (uint32_t)cur; cur += q4_soa_bytes(hs, sh_inter, &sc); d.shexp_down_sc_off = d.shexp_down_qs_off + sc;

    size_t slab_bytes = align_up_sz(cur, 4096u);
    uint8_t *slab = (uint8_t *)xalloc_low32(slab_bytes);
    d.slab_dsp_va = (uint32_t)(uintptr_t)slab;

    float *f = (float *)(slab + d.hc_attn_norm_off);
    for (uint32_t i = 0u; i < hc_hs; i++) f[i] = 0.8f + rng_f32(&r, 0.2f);
    fill_q4_soa(slab + d.hc_attn_down_qs_off, lr + hc, hc_hs, &r, 0.04f);
    fill_q4_soa(slab + d.hc_attn_up_qs_off, hc_hs, lr, &r, 0.04f);
    if (!is_full) {
        fill_q4_soa(slab + d.qkv_gate_qs_off, qkv_dim + inner, hs, &r, 0.04f);
        f = (float *)(slab + d.beta_alpha_f32_off);
        for (uint32_t i = 0u; i < 2u * n_vh * hs; i++) f[i] = rng_f32(&r, 0.05f);
        fill_q4_soa(slab + d.ssm_out_qs_off, hs, inner, &r, 0.04f);
        f = (float *)(slab + d.ssm_conv1d_off);
        for (uint32_t i = 0u; i < qkv_dim * 4u; i++) f[i] = rng_f32(&r, 0.2f);
        f = (float *)(slab + d.ssm_a_off);
        for (uint32_t i = 0u; i < n_vh; i++) f[i] = -0.3f - 0.1f * (float)(i & 3u);
        f = (float *)(slab + d.ssm_dt_bias_off);
        for (uint32_t i = 0u; i < n_vh; i++) f[i] = rng_f32(&r, 0.2f);
        f = (float *)(slab + d.ssm_norm_off);
        for (uint32_t i = 0u; i < d_v; i++) f[i] = 0.9f + rng_f32(&r, 0.1f);
    } else {
        f = (float *)(slab + d.q_norm_off);
        for (uint32_t i = 0u; i < hd; i++) f[i] = 0.9f + rng_f32(&r, 0.1f);
        f = (float *)(slab + d.k_norm_off);
        for (uint32_t i = 0u; i < hd; i++) f[i] = 0.9f + rng_f32(&r, 0.1f);
        fill_q4_soa(slab + d.q_qs_off, q_dim * 2u, hs, &r, 0.04f);
        fill_q4_soa(slab + d.k_qs_off, kv_dim, hs, &r, 0.04f);
        fill_q4_soa(slab + d.v_qs_off, kv_dim, hs, &r, 0.04f);
        fill_q4_soa(slab + d.o_qs_off, hs, q_dim, &r, 0.04f);
    }
    f = (float *)(slab + d.hc_ffn_norm_off);
    for (uint32_t i = 0u; i < hc_hs; i++) f[i] = 0.8f + rng_f32(&r, 0.2f);
    fill_q4_soa(slab + d.hc_ffn_down_qs_off, lr + hc, hc_hs, &r, 0.04f);
    fill_q4_soa(slab + d.hc_ffn_up_qs_off, hc_hs, lr, &r, 0.04f);
    f = (float *)(slab + d.router_f32_off);
    for (uint32_t i = 0u; i < n_exp * hs; i++) f[i] = rng_f32(&r, 0.15f);
    f = (float *)(slab + d.shexp_gate_inp_off);
    for (uint32_t i = 0u; i < hs; i++) f[i] = rng_f32(&r, 0.05f);
    fill_q4_soa(slab + d.shexp_gate_qs_off, sh_inter, hs, &r, 0.04f);
    fill_q4_soa(slab + d.shexp_up_qs_off, sh_inter, hs, &r, 0.04f);
    fill_q4_soa(slab + d.shexp_down_qs_off, hs, sh_inter, &r, 0.04f);

    uint32_t g2_sc, g2_b, d2_sc, d2_b;
    aegon_q2g64_mat_layout(inter, hs, &g2_sc, &g2_b);
    aegon_q2g64_mat_layout(hs, inter, &d2_sc, &d2_b);
    uint32_t g3_hi, g3_sc, g3_b, d3_hi, d3_sc, d3_b;
    aegon_q3g32_mat_layout(inter, hs, &g3_hi, &g3_sc, &g3_b);
    aegon_q3g32_mat_layout(hs, inter, &d3_hi, &d3_sc, &d3_b);

    for (uint32_t e = 0u; e < n_exp; e++) {
        uint8_t dt = (e & 1u) ? AEGON_EXP_DTYPE_Q3_G32 : AEGON_EXP_DTYPE_Q2_G64;
        out->exp_dt[e] = dt;
        size_t pay = (dt == AEGON_EXP_DTYPE_Q2_G64) ? (2u * g2_b + d2_b) : (2u * g3_b + d3_b);
        size_t alloc = align_up_sz(pay + 128u, 4096u);
        uint8_t *eb = (uint8_t *)xalloc_low32(alloc);
        if (dt == AEGON_EXP_DTYPE_Q2_G64) {
            fill_q2g64_soa(eb, inter, hs, &r, 0.04f);
            fill_q2g64_soa(eb + g2_b, inter, hs, &r, 0.04f);
            fill_q2g64_soa(eb + 2u * g2_b, hs, inter, &r, 0.04f);
        } else {
            fill_q3_soa(eb, inter, hs, &r, 0.04f);
            fill_q3_soa(eb + g3_b, inter, hs, &r, 0.04f);
            fill_q3_soa(eb + 2u * g3_b, hs, inter, &r, 0.04f);
        }
        out->exps[e] = eb;
        out->exp_alloc[e] = alloc;
    }

    out->desc = d;
    out->slab = slab;
    out->slab_bytes = slab_bytes;
}

static void free_qwen4_hc_layer(qwen4_dn_layer_t *L) {
    for (uint32_t e = 0u; e < L->desc.num_experts; e++) {
        if (L->exps[e]) xfree_low32(L->exps[e], L->exp_alloc[e]);
    }
    xfree_low32(L->slab, L->slab_bytes);
}

static uint32_t build_mixed_groups(
    const qwen4_dn_layer_t *L,
    const qwen4_route_out_t *routes,
    uint32_t batch,
    uint32_t top_k,
    qwen4_exp_group_t *groups
) {
    int map[16];
    for (uint32_t i = 0u; i < 16u; i++) map[i] = -1;
    uint32_t ng = 0u;
    for (uint32_t t = 0u; t < batch; t++) {
        for (uint32_t k = 0u; k < top_k; k++) {
            uint32_t eid = routes[t].top_idx[k];
            int gi = map[eid];
            if (gi < 0) {
                gi = (int)ng++;
                map[eid] = gi;
                memset(&groups[gi], 0, sizeof(qwen4_exp_group_t));
                groups[gi].exp_dsp_va = (uint32_t)(uintptr_t)L->exps[eid];
            }
            uint32_t pos = groups[gi].n_toks & 0x3FFFFFFFu;
            groups[gi].tok_idx[pos] = (uint8_t)t;
            groups[gi].tok_k[pos] = (uint8_t)k;
            groups[gi].tok_w[pos] = routes[t].top_w[k];
            groups[gi].n_toks = (pos + 1u) | ((uint32_t)L->exp_dt[eid] << 30);
        }
    }
    return ng;
}

static int invoke_m3_lm(
    const uint8_t *lm_base, uint32_t vocab, uint32_t hs, uint32_t sc_off,
    const float *x, float *out
) {
    uint32_t params[5] = { vocab, hs, sc_off, 0u, (uint32_t)(uintptr_t)lm_base };
    uint32_t dummy = 0u;
    uint64_t stats[4] = { 0 };
    remote_arg args[5];
    args[0].buf.pv = &dummy; args[0].buf.nLen = 4u;
    args[1].buf.pv = (void *)x; args[1].buf.nLen = (size_t)hs * 4u;
    args[2].buf.pv = params; args[2].buf.nLen = sizeof(params);
    args[3].buf.pv = out; args[3].buf.nLen = (size_t)vocab * 4u;
    args[4].buf.pv = stats; args[4].buf.nLen = sizeof(stats);
    return aegon_dsp_skel_handle_invoke(0, MAKE_SCALAR(3u, 3u, 2u), args);
}

static int invoke_m10_lm(
    const uint8_t *lm_base, uint32_t vocab, uint32_t hs, uint32_t sc_off,
    uint32_t batch, const float *x_b, float *out_b
) {
    uint32_t params[6] = { vocab, hs, sc_off, batch, (uint32_t)(uintptr_t)lm_base, 0u };
    uint32_t dummy = 0u;
    uint64_t stats[4] = { 0 };
    remote_arg args[5];
    args[0].buf.pv = &dummy; args[0].buf.nLen = 4u;
    args[1].buf.pv = (void *)x_b; args[1].buf.nLen = (size_t)batch * hs * 4u;
    args[2].buf.pv = params; args[2].buf.nLen = sizeof(params);
    args[3].buf.pv = out_b; args[3].buf.nLen = (size_t)batch * vocab * 4u;
    args[4].buf.pv = stats; args[4].buf.nLen = sizeof(stats);
    return aegon_dsp_skel_handle_invoke(0, MAKE_SCALAR(10u, 3u, 2u), args);
}

static int invoke_m16_set_aux_tap(const aegon_aux_tap_cfg_t *cfg) {
    qwen4_prefill_desc_t d;
    memset(&d, 0, sizeof(d));
    d.op_code = 2u;
    d.flags = 6u;
    uint32_t dummy = 0u;
    remote_arg args[3];
    args[0].buf.pv = &d; args[0].buf.nLen = sizeof(d);
    args[1].buf.pv = (void *)cfg; args[1].buf.nLen = sizeof(*cfg);
    args[2].buf.pv = &dummy; args[2].buf.nLen = 4u;
    return aegon_dsp_skel_handle_invoke(0, MAKE_SCALAR(16u, 2u, 1u), args);
}

static int invoke_m16_replay_dn(
    const qwen4_dn_replay_hdr_t *hdr,
    const qwen4_dn_replay_entry_t *entries,
    uint32_t n_entries
) {
    qwen4_prefill_desc_t d;
    memset(&d, 0, sizeof(d));
    d.op_code = 2u;
    d.flags = 7u;
    uint64_t stats[2] = { 0 };
    remote_arg args[4];
    args[0].buf.pv = &d; args[0].buf.nLen = sizeof(d);
    args[1].buf.pv = (void *)hdr; args[1].buf.nLen = sizeof(*hdr);
    args[2].buf.pv = (void *)entries; args[2].buf.nLen = (size_t)n_entries * sizeof(*entries);
    args[3].buf.pv = stats; args[3].buf.nLen = sizeof(stats);
    return aegon_dsp_skel_handle_invoke(0, MAKE_SCALAR(16u, 3u, 1u), args);
}

static int invoke_m18_restore(
    uint32_t state_va, uint32_t snap_slot_va,
    uint32_t conv_dst, uint32_t conv_src, uint32_t conv_bytes,
    uint32_t s_dst, uint32_t s_src, uint32_t s_bytes
) {
    qwen35_restore_desc_t desc;
    memset(&desc, 0, sizeof(desc));
    desc.state_dsp_va = state_va;
    desc.snap_slot_dsp_va = snap_slot_va;
    desc.num_entries = 2u;
    desc.entries[0].dst_off = conv_dst;
    desc.entries[0].src_off = conv_src;
    desc.entries[0].n_bytes = conv_bytes;
    desc.entries[1].dst_off = s_dst;
    desc.entries[1].src_off = s_src;
    desc.entries[1].n_bytes = s_bytes;
    uint64_t stats[2] = { 0 };
    remote_arg args[2];
    args[0].buf.pv = &desc; args[0].buf.nLen = sizeof(desc);
    args[1].buf.pv = stats; args[1].buf.nLen = sizeof(stats);
    return aegon_dsp_skel_handle_invoke(0, MAKE_SCALAR(18u, 1u, 1u), args);
}

static int run_qwen4_single_token(
    const qwen4_dn_layer_t *L0, const qwen4_dn_layer_t *L1,
    uint8_t *state_buf, uint32_t pos,
    const float *aux_t, const float *h_in_t,
    float *h_out_t, qwen4_route_out_t *ro0_out, qwen4_route_out_t *ro1_out
) {
    uint32_t hs = L0->desc.hidden_size;
    uint32_t hc = L0->desc.hc_count;
    uint32_t inter = L0->desc.shexp_inter;
    uint32_t top_k = L0->desc.top_k;
    qwen4_layer_desc_t d0 = L0->desc; d0.pos = pos; d0.state_dsp_va = (uint32_t)(uintptr_t)state_buf;
    qwen4_layer_desc_t d1 = L1->desc; d1.pos = pos; d1.state_dsp_va = (uint32_t)(uintptr_t)state_buf;
    qwen4_route_out_t ro0, ro1, dro;
    memset(&ro0, 0, sizeof(ro0));
    memset(&ro1, 0, sizeof(ro1));
    memset(&dro, 0, sizeof(dro));
    if (invoke_m8(&d0, aux_t, h_in_t, &ro0) != 0) return -1;
    if (ro0_out) *ro0_out = ro0;

    qwen4_moe_step_desc_t s0;
    memset(&s0, 0, sizeof(s0));
    s0.top_k = top_k; s0.total_top_k = top_k; s0.hs = hs; s0.hc = hc; s0.inter = inter;
    s0.gate_is_q4k = 5u;
    uint32_t pack0 = 0u;
    for (uint32_t k = 0u; k < top_k; k++) {
        uint32_t eid = ro0.top_idx[k];
        s0.exp_dsp_va[k] = (uint32_t)(uintptr_t)L0->exps[eid];
        s0.top_w[k] = ro0.top_w[k];
        s0.exp_slot[k] = (uint8_t)k;
        pack0 |= ((uint32_t)L0->exp_dt[eid] << (2u * k));
    }
    s0.up_is_q4k = pack0;
    s0.has_next_layer = 1u;
    s0.next_layer = d1;
    if (invoke_m9_or_m15(9u, &s0, aux_t, &ro1, NULL) != 0) return -2;
    if (ro1_out) *ro1_out = ro1;

    qwen4_moe_step_desc_t s1;
    memset(&s1, 0, sizeof(s1));
    s1.top_k = top_k; s1.total_top_k = top_k; s1.hs = hs; s1.hc = hc; s1.inter = inter;
    s1.gate_is_q4k = 5u;
    uint32_t pack1 = 0u;
    for (uint32_t k = 0u; k < top_k; k++) {
        uint32_t eid = ro1.top_idx[k];
        s1.exp_dsp_va[k] = (uint32_t)(uintptr_t)L1->exps[eid];
        s1.top_w[k] = ro1.top_w[k];
        s1.exp_slot[k] = (uint8_t)k;
        pack1 |= ((uint32_t)L1->exp_dt[eid] << (2u * k));
    }
    s1.up_is_q4k = pack1;
    s1.return_h_streams = 1u;
    if (invoke_m9_or_m15(9u, &s1, aux_t, &dro, h_out_t) != 0) return -3;
    return 0;
}

static int test_qwen4_deltanet_verify_b1_to_b8_and_all_rollbacks(void) {
    const uint32_t hs = 512u, hc = 4u, lr = 256u, hc_hs = hs * hc;
    const uint32_t n_heads = 4u, n_kv = 2u, hd = 128u, rot = 64u;
    const uint32_t n_kh = 2u, n_vh = 4u, d_k = 128u, inner = 512u;
    const uint32_t n_exp = 16u, top_k = 4u, inter = 512u, sh_inter = 512u;
    const uint32_t kv_cap = 64u, vocab = 256u;
    const uint32_t qkv_dim = 2u * n_kh * d_k + inner;
    const uint32_t conv_bytes = 3u * qkv_dim * 4u;
    const uint32_t s_bytes = n_vh * d_k * (inner / n_vh) * 4u;

    size_t kv_bytes = (size_t)n_kv * kv_cap * (hd + (hd >> 5) * 2u);
    size_t l0_conv_off = 0u;
    size_t l0_s_off = align_up_sz(l0_conv_off + conv_bytes, 128u);
    size_t l1_k_off = align_up_sz(l0_s_off + s_bytes, 128u);
    size_t l1_v_off = align_up_sz(l1_k_off + kv_bytes, 128u);
    size_t state_bytes = align_up_sz(l1_v_off + kv_bytes, 4096u);

    size_t snap_conv_off = 0u;
    size_t snap_s_off = align_up_sz(snap_conv_off + conv_bytes, 128u);
    size_t snap_inputs_off = align_up_sz(snap_s_off + s_bytes, 128u);
    size_t snap_row_bytes = align_up_sz(((size_t)qkv_dim + 128u) * 4u, 128u);
    size_t snap_total = align_up_sz(snap_inputs_off + 7u * snap_row_bytes, 4096u);

    qwen4_dn_layer_t L0, L1;
    build_qwen4_hc_layer(
        &L0, 0u, hs, hc, lr, n_heads, n_kv, hd, rot, n_kh, n_vh, d_k, inner,
        n_exp, top_k, inter, sh_inter, kv_cap, (uint32_t)l0_conv_off, (uint32_t)l0_s_off, 0x8101ULL
    );
    L0.desc.layer_idx = 0u;
    build_qwen4_hc_layer(
        &L1, 1u, hs, hc, lr, n_heads, n_kv, hd, rot, n_kh, n_vh, d_k, inner,
        n_exp, top_k, inter, sh_inter, kv_cap, (uint32_t)l1_k_off, (uint32_t)l1_v_off, 0x8102ULL
    );
    L1.desc.layer_idx = 1u;

    uint32_t lm_sc_off = 0u;
    size_t lm_bytes = align_up_sz(q4_soa_bytes(vocab, hs, &lm_sc_off), 4096u);
    uint8_t *lm_slab = (uint8_t *)xalloc_low32(lm_bytes);
    rng_t r = { 0x8199ULL };
    fill_q4_soa(lm_slab, vocab, hs, &r, 0.05f);

    uint8_t *st_base = (uint8_t *)xalloc_low32(state_bytes);
    uint8_t *st_seq  = (uint8_t *)xalloc_low32(state_bytes);
    uint8_t *st_bat  = (uint8_t *)xalloc_low32(state_bytes);
    uint8_t *snap_buf = (uint8_t *)xalloc_low32(snap_total);

    const uint32_t POS0 = 3u;
    float *h_pre = (float *)xalloc_aligned(128u, (size_t)POS0 * hc_hs * 4u);
    float *aux_pre = (float *)xalloc_aligned(128u, (size_t)POS0 * 128u * 4u);
    float *h_tmp = (float *)xalloc_aligned(128u, (size_t)hc_hs * 4u);
    for (uint32_t p = 0u; p < POS0; p++) {
        for (uint32_t c = 0u; c < hc_hs; c++) h_pre[(size_t)p * hc_hs + c] = rng_f32(&r, 0.6f);
        ref_fill_rope_aux(aux_pre + (size_t)p * 128u, rot, 10000000.0f, p);
        if (run_qwen4_single_token(&L0, &L1, st_base, p, aux_pre + (size_t)p * 128u, h_pre + (size_t)p * hc_hs, h_tmp, NULL, NULL) != 0) return 50;
    }

    const uint32_t MAXB = 8u;
    float *h_in = (float *)xalloc_aligned(128u, (size_t)(MAXB + 2u) * hc_hs * 4u);
    float *aux  = (float *)xalloc_aligned(128u, (size_t)(MAXB + 2u) * 128u * 4u);
    for (uint32_t t = 0u; t < MAXB + 2u; t++) {
        for (uint32_t c = 0u; c < hc_hs; c++) h_in[(size_t)t * hc_hs + c] = rng_f32(&r, 0.6f);
        ref_fill_rope_aux(aux + (size_t)t * 128u, rot, 10000000.0f, POS0 + t);
    }

    const uint32_t N_TAPS = 2u;
    const uint32_t AUX_DIM = N_TAPS * hs;
    size_t tap_buf_bytes = align_up_sz((size_t)MAXB * AUX_DIM * 4u, 4096u);
    float *tap_dsp_buf = (float *)xalloc_low32(tap_buf_bytes);
    float *tap_seq = (float *)xalloc_aligned(128u, (size_t)MAXB * AUX_DIM * 4u);
    aegon_aux_tap_cfg_t tap_cfg;
    memset(&tap_cfg, 0, sizeof(tap_cfg));
    tap_cfg.tap_buf_dsp_va = (uint32_t)(uintptr_t)tap_dsp_buf;
    tap_cfg.row_stride_f32 = AUX_DIM;
    tap_cfg.hs = hs;
    tap_cfg.num_taps = N_TAPS;
    tap_cfg.tap_layers[0] = 0u;
    tap_cfg.tap_layers[1] = 1u;
    if (invoke_m16_set_aux_tap(&tap_cfg) != 0) return 67;

    uint8_t *st_rb = (uint8_t *)xalloc_low32(state_bytes);
    uint8_t *st_cl_after = (uint8_t *)xalloc_aligned(128u, (size_t)MAXB * state_bytes);
    float *h_cl_next = (float *)xalloc_aligned(128u, (size_t)MAXB * hc_hs * 4u);
    float *h_rb_next = (float *)xalloc_aligned(128u, (size_t)hc_hs * 4u);

    memcpy(st_seq, st_base, state_bytes);
    float *h_seq = (float *)xalloc_aligned(128u, (size_t)MAXB * hc_hs * 4u);
    float *l_seq = (float *)xalloc_aligned(128u, (size_t)MAXB * vocab * 4u);
    qwen4_route_out_t seq_ro0[8], seq_ro1[8];
    memset(seq_ro0, 0, sizeof(seq_ro0));
    memset(seq_ro1, 0, sizeof(seq_ro1));
    for (uint32_t t = 0u; t < MAXB; t++) {
        memset(tap_dsp_buf, 0, (size_t)AUX_DIM * 4u);
        if (run_qwen4_single_token(&L0, &L1, st_seq, POS0 + t, aux + (size_t)t * 128u, h_in + (size_t)t * hc_hs, h_seq + (size_t)t * hc_hs, &seq_ro0[t], &seq_ro1[t]) != 0) return 51;
        memcpy(tap_seq + (size_t)t * AUX_DIM, tap_dsp_buf, (size_t)AUX_DIM * 4u);
        if (memcmp(tap_dsp_buf + hs, h_seq + (size_t)t * hc_hs, (size_t)hs * 4u) == 0) {
            fprintf(stderr, "Qwen4 layer1 tap was overwritten by post-MoE h_streams at t=%u\n", t);
            return 68;
        }
        memcpy(st_cl_after + (size_t)t * state_bytes, st_seq, state_bytes);
        if (invoke_m3_lm(lm_slab, vocab, hs, lm_sc_off, h_seq + (size_t)t * hc_hs, l_seq + (size_t)t * vocab) != 0) return 52;
    }
    for (uint32_t keep = 1u; keep <= MAXB; keep++) {
        memcpy(st_rb, st_cl_after + (size_t)(keep - 1u) * state_bytes, state_bytes);
        if (run_qwen4_single_token(&L0, &L1, st_rb, POS0 + keep, aux + (size_t)keep * 128u, h_in + (size_t)MAXB * hc_hs, h_cl_next + (size_t)(keep - 1u) * hc_hs, NULL, NULL) != 0) return 64;
    }

    qwen4_exp_group_t *groups = (qwen4_exp_group_t *)xalloc_aligned(128u, 32u * sizeof(qwen4_exp_group_t));
    float *h_bat = (float *)xalloc_aligned(128u, (size_t)MAXB * hc_hs * 4u);
    float *lm_in_b = (float *)xalloc_aligned(128u, (size_t)MAXB * hs * 4u);
    float *l_bat = (float *)xalloc_aligned(128u, (size_t)MAXB * vocab * 4u);

    for (uint32_t B = 1u; B <= MAXB; B++) {
        memcpy(st_bat, st_base, state_bytes);
        memset(snap_buf, 0xCC, snap_total);
        memset(tap_dsp_buf, 0, tap_buf_bytes);
        qwen4_route_out_t ro0_b[8], ro1_b[8];
        memset(ro0_b, 0, sizeof(ro0_b));
        memset(ro1_b, 0, sizeof(ro1_b));

        qwen4_prefill_desc_t td;
        memset(&td, 0, sizeof(td));
        td.op_code = 0u; td.batch = B; td.flags = 1u | ((B >= 2u) ? Q4P_FLAG_SNAP_REPLAY : 0u);
        td.hs = hs; td.hc = hc; td.inter = inter; td.top_k = top_k;
        td.layer = L0.desc; td.layer.pos = POS0; td.layer.state_dsp_va = (uint32_t)(uintptr_t)st_bat;
        if (B >= 2u) {
            td.snap_dsp_va = (uint32_t)(uintptr_t)snap_buf;
            td.snap_step_stride = (uint32_t)snap_inputs_off;
            td.snap_conv_off = (uint32_t)snap_conv_off;
            td.snap_s_off = (uint32_t)snap_s_off;
        }
        if (invoke_m16_trunk(&td, aux, h_in, ro0_b) != 0) return 53;
        for (uint32_t t = 0u; t < B; t++) {
            if (memcmp(ro0_b[t].top_idx, seq_ro0[t].top_idx, top_k * sizeof(uint32_t)) != 0 ||
                memcmp(ro0_b[t].top_w, seq_ro0[t].top_w, top_k * sizeof(float)) != 0) {
                fprintf(stderr, "Qwen4 B=%u layer0 route mismatch at t=%u (idx %u vs %u, w %.8g vs %.8g)\n",
                        B, t, ro0_b[t].top_idx[0], seq_ro0[t].top_idx[0], ro0_b[t].top_w[0], seq_ro0[t].top_w[0]);
                return 54;
            }
        }

        uint32_t ng0 = build_mixed_groups(&L0, ro0_b, B, top_k, groups);
        qwen4_prefill_desc_t md0;
        memset(&md0, 0, sizeof(md0));
        md0.op_code = 1u; md0.batch = B;
        md0.flags = Q4P_FLAG_MIXED_DTYPE | 1u | 2u | 16u;
        md0.hs = hs; md0.hc = hc; md0.inter = inter; md0.n_groups = ng0; md0.top_k = top_k;
        md0.layer = L1.desc; md0.layer.pos = POS0; md0.layer.state_dsp_va = (uint32_t)(uintptr_t)st_bat;
        if (invoke_m16_moe(&md0, groups, ng0, ro1_b, NULL) != 0) return 55;
        for (uint32_t t = 0u; t < B; t++) {
            if (memcmp(ro1_b[t].top_idx, seq_ro1[t].top_idx, top_k * sizeof(uint32_t)) != 0 ||
                memcmp(ro1_b[t].top_w, seq_ro1[t].top_w, top_k * sizeof(float)) != 0) {
                fprintf(stderr, "Qwen4 B=%u layer1 route mismatch at t=%u (idx %u vs %u, w %.8g vs %.8g)\n",
                        B, t, ro1_b[t].top_idx[0], seq_ro1[t].top_idx[0], ro1_b[t].top_w[0], seq_ro1[t].top_w[0]);
                return 56;
            }
        }

        uint32_t ng1 = build_mixed_groups(&L1, ro1_b, B, top_k, groups);
        qwen4_prefill_desc_t md1;
        memset(&md1, 0, sizeof(md1));
        md1.op_code = 1u; md1.batch = B;
        md1.flags = Q4P_FLAG_MIXED_DTYPE | 1u | 2u | 4u;
        md1.hs = hs; md1.hc = hc; md1.inter = inter; md1.n_groups = ng1; md1.top_k = top_k;
        if (invoke_m16_moe(&md1, groups, ng1, NULL, h_bat) != 0) return 57;

        char lbl[96];
        snprintf(lbl, sizeof(lbl), "Qwen4 HC+DeltaNet+FullAttn+MixedMoE B=%u h_streams", B);
        if (check_bit_exact_f32(h_seq, h_bat, (size_t)B * hc_hs, lbl) != 0) return 58;

        snprintf(lbl, sizeof(lbl), "Qwen4 HC attn_mix aux_taps B=%u", B);
        if (check_bit_exact_f32(tap_seq, tap_dsp_buf, (size_t)B * AUX_DIM, lbl) != 0) return 69;

        for (uint32_t t = 0u; t < B; t++) {
            memcpy(lm_in_b + (size_t)t * hs, h_bat + (size_t)t * hc_hs, (size_t)hs * 4u);
        }
        if (invoke_m10_lm(lm_slab, vocab, hs, lm_sc_off, B, lm_in_b, l_bat) != 0) return 59;
        snprintf(lbl, sizeof(lbl), "Qwen4 Method10 vs Method3 LM logits B=%u", B);
        if (check_bit_exact_f32(l_seq, l_bat, (size_t)B * vocab, lbl) != 0) return 60;

        if (B >= 2u) {
            for (uint32_t keep = 1u; keep <= B; keep++) {
                memcpy(st_rb, st_bat, state_bytes);
                if (keep < B) {
                    qwen4_dn_replay_hdr_t rh;
                    memset(&rh, 0, sizeof(rh));
                    rh.state_dsp_va = (uint32_t)(uintptr_t)st_rb;
                    rh.snap_dsp_va = (uint32_t)(uintptr_t)snap_buf;
                    rh.keep_tokens = keep;
                    rh.num_layers = 1u;
                    rh.n_kh = n_kh;
                    rh.n_vh = n_vh;
                    rh.d_k = d_k;
                    rh.inner = inner;
                    rh.eps = 1e-6f;
                    qwen4_dn_replay_entry_t re;
                    memset(&re, 0, sizeof(re));
                    re.slab_dsp_va = L0.desc.slab_dsp_va;
                    re.ssm_conv1d_off = L0.desc.ssm_conv1d_off;
                    re.ssm_a_off = L0.desc.ssm_a_off;
                    re.ssm_dt_bias_off = L0.desc.ssm_dt_bias_off;
                    re.ssm_norm_off = L0.desc.ssm_norm_off;
                    re.state_conv_off = (uint32_t)l0_conv_off;
                    re.state_s_off = (uint32_t)l0_s_off;
                    re.snap_conv_off = (uint32_t)snap_conv_off;
                    re.snap_s_off = (uint32_t)snap_s_off;
                    re.snap_inputs_off = (uint32_t)snap_inputs_off;
                    if (invoke_m16_replay_dn(&rh, &re, 1u) != 0) return 61;
                }
                const uint8_t *ref_st = st_cl_after + (size_t)(keep - 1u) * state_bytes;
                if (memcmp(st_rb + l0_conv_off, ref_st + l0_conv_off, conv_bytes) != 0) {
                    fprintf(stderr, "Qwen4 replay conv_hist mismatch B=%u keep=%u\n", B, keep);
                    return 62;
                }
                if (memcmp(st_rb + l0_s_off, ref_st + l0_s_off, s_bytes) != 0) {
                    fprintf(stderr, "Qwen4 replay S state mismatch B=%u keep=%u\n", B, keep);
                    return 63;
                }
                if (run_qwen4_single_token(&L0, &L1, st_rb, POS0 + keep, aux + (size_t)keep * 128u, h_in + (size_t)MAXB * hc_hs, h_rb_next, NULL, NULL) != 0) return 65;
                snprintf(lbl, sizeof(lbl), "Qwen4 replay B=%u keep=%u continuation", B, keep);
                if (check_bit_exact_f32(h_cl_next + (size_t)(keep - 1u) * hc_hs, h_rb_next, hc_hs, lbl) != 0) return 71;
            }
        }
    }

    {
        qwen4_route_out_t ro9[9];
        qwen4_prefill_desc_t td9;
        memset(&td9, 0, sizeof(td9));
        td9.op_code = 0u; td9.batch = 9u; td9.flags = 1u | Q4P_FLAG_SNAP_REPLAY; td9.hs = hs; td9.hc = hc; td9.inter = inter; td9.top_k = top_k;
        td9.layer = L0.desc; td9.layer.pos = POS0; td9.layer.state_dsp_va = (uint32_t)(uintptr_t)st_bat;
        td9.snap_dsp_va = (uint32_t)(uintptr_t)snap_buf;
        td9.snap_step_stride = (uint32_t)snap_inputs_off;
        td9.snap_conv_off = (uint32_t)snap_conv_off;
        td9.snap_s_off = (uint32_t)snap_s_off;
        if (invoke_m16_trunk(&td9, aux, h_in, ro9) != -2) return 66;
    }

    aegon_aux_tap_cfg_t tap_zero;
    memset(&tap_zero, 0, sizeof(tap_zero));
    if (invoke_m16_set_aux_tap(&tap_zero) != 0) return 70;

    free(h_pre); free(aux_pre); free(h_tmp); free(h_in); free(aux);
    free(h_seq); free(l_seq); free(groups); free(h_bat); free(lm_in_b); free(l_bat);
    free(st_cl_after); free(h_rb_next); free(h_cl_next); free(tap_seq);
    xfree_low32(tap_dsp_buf, tap_buf_bytes);
    xfree_low32(lm_slab, lm_bytes);
    xfree_low32(st_base, state_bytes);
    xfree_low32(st_seq, state_bytes);
    xfree_low32(st_bat, state_bytes);
    xfree_low32(st_rb, state_bytes);
    xfree_low32(snap_buf, snap_total);
    free_qwen4_hc_layer(&L0);
    free_qwen4_hc_layer(&L1);
    printf("QWEN4_DELTANET_VERIFY_B1_TO_B8 PASS (B=1..8 0-bit exact routes+h+M10 logits+aux_taps, B=2..8 keep=1..B replay exact, B=9 rejected)\n");
    return 0;
}

int main(void) {
    dsp_init_host();
    int rc = test_minicpm5_long_ctx_verify_b2_to_b8_and_pause();
    if (rc == 0) rc = test_qwen4_deltanet_verify_b1_to_b8_and_all_rollbacks();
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
