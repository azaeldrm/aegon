//! Regression tests for C3-07a: `Qwen4MoeHexagonSession` safe `StepLink` (Method 27) pause
//! before Method 6 (`reset` / `export_state` / `import_state`) and conditional pause before
//! Method 3 / Method 8 (`AEGON_Q4_STEPLINK_PAUSE_ALL`), plus DSP host-emu verification that
//! `decode -> StepLink pause -> state export -> reset/clobber -> state import -> StepLink resume -> decode`
//! and per-Method-8 `StepLink` pause/resume produce 0-bit identical outputs.

use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

/// Structural guard matching `tests/moe_long_verify.rs`: ensure `Qwen4MoeHexagonSession`
/// unconditionally pauses `StepLink` before Method 6 in `reset`, `export_state`, and
/// `import_state`, and gates Method 8 (`invoke_layer_start`) and Method 3
/// (`compute_final_logits`) behind `step_link_pause_all`.
#[test]
fn qwen4_moe_session_pauses_step_link_before_method6_and_gates_method3_8() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let src = std::fs::read_to_string(manifest_dir.join("src/qwen4_moe_dsp.rs"))
        .expect("read src/qwen4_moe_dsp.rs");

    // 1. reset() must call pause_step_link() before drain_dsp_state() / Method 6.
    let reset_start = src
        .find("impl Qwen4MoeHexagonSession")
        .and_then(|o| src[o..].find("pub fn reset(&mut self)").map(|r| o + r))
        .expect("find Qwen4MoeHexagonSession::reset");
    let reset_end = src[reset_start..]
        .find("pub fn can_speculative_verify(")
        .map(|o| reset_start + o)
        .expect("find end of reset");
    let reset_body = &src[reset_start..reset_end];
    let pause_pos = reset_body
        .find("self.pause_step_link()")
        .expect("reset() must call self.pause_step_link()");
    let drain_pos = reset_body
        .find("self.drain_dsp_state()")
        .expect("reset() must call self.drain_dsp_state()");
    let m6_pos = reset_body
        .find("invoke(self.model.dsp_handle, 6,")
        .expect("reset() must invoke Method 6");
    assert!(
        pause_pos < drain_pos && pause_pos < m6_pos,
        "reset() must pause step_link before Method 6"
    );

    // 2. export_state() must call pause_step_link() before Method 6.
    let export_start = src
        .find("fn export_state(&mut self, out: &mut HandoffState)")
        .expect("find export_state");
    let import_start = src[export_start..]
        .find("fn import_state(&mut self, st: &HandoffState)")
        .map(|o| export_start + o)
        .expect("find import_state");
    let export_body = &src[export_start..import_start];
    let exp_pause = export_body
        .find("self.pause_step_link()?")
        .expect("export_state() must call self.pause_step_link()?");
    let exp_m6 = export_body
        .find(".invoke(self.model.dsp_handle, 6,")
        .expect("export_state() must invoke Method 6");
    assert!(
        exp_pause < exp_m6,
        "export_state() must pause step_link before Method 6"
    );

    // 3. import_state() must call pause_step_link() before drain_dsp_state() and Method 6.
    let import_end = src[import_start..]
        .find("impl Drop for Qwen4MoeHexagonSession")
        .map(|o| import_start + o)
        .expect("find end of import_state");
    let import_body = &src[import_start..import_end];
    let imp_pause = import_body
        .find("self.pause_step_link()?")
        .expect("import_state() must call self.pause_step_link()?");
    let imp_drain = import_body
        .find("self.drain_dsp_state()")
        .expect("import_state() calls drain_dsp_state()");
    let imp_m6 = import_body
        .find(".invoke(self.model.dsp_handle, 6,")
        .expect("import_state() invokes Method 6");
    assert!(
        imp_pause < imp_drain && imp_pause < imp_m6,
        "import_state() must pause step_link before drain_dsp_state() and Method 6"
    );

    // 4. invoke_layer_start() (Method 8) must check step_link_pause_all before Method 8.
    let m8_start = src
        .find("fn invoke_layer_start(")
        .expect("find invoke_layer_start");
    let m8_end = src[m8_start..]
        .find("fn invoke_moe_step(")
        .map(|o| m8_start + o)
        .expect("find end of invoke_layer_start");
    let m8_body = &src[m8_start..m8_end];
    let m8_guard = m8_body
        .find("if self.step_link_pause_all")
        .expect("invoke_layer_start must check self.step_link_pause_all");
    let m8_rpc = m8_body
        .find("model.rpc.invoke(model.dsp_handle, 8,")
        .expect("invoke_layer_start invokes Method 8");
    assert!(
        m8_guard < m8_rpc && m8_body[m8_guard..m8_rpc].contains("self.pause_step_link()?"),
        "invoke_layer_start must pause step_link behind step_link_pause_all before Method 8"
    );

    // 5. compute_final_logits() (Method 3) must check step_link_pause_all before Method 3.
    let m3_start = src
        .find("fn compute_final_logits(&mut self,")
        .expect("find compute_final_logits");
    let m3_end = src[m3_start..]
        .find("fn compute_final_logits_batch(")
        .map(|o| m3_start + o)
        .expect("find end of compute_final_logits");
    let m3_body = &src[m3_start..m3_end];
    let m3_guard = m3_body
        .find("if self.step_link_pause_all")
        .expect("compute_final_logits must check self.step_link_pause_all");
    let m3_rpc = m3_body
        .find("model.rpc.invoke(model.dsp_handle, 3,")
        .expect("compute_final_logits invokes Method 3");
    assert!(
        m3_guard < m3_rpc && m3_body[m3_guard..m3_rpc].contains("self.pause_step_link()?"),
        "compute_final_logits must pause step_link behind step_link_pause_all before Method 3"
    );
}

const STEP_LINK_PAUSE_HARNESS_C: &str = r#"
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

typedef struct {
    step_link_t *mem;
    uint32_t dsp_va;
    uint32_t last_done;
    int rc;
    int done;
} live_link_thr_arg_t;

static void *live_link_worker_fn(void *arg) {
    live_link_thr_arg_t *A = (live_link_thr_arg_t *)arg;
    // Method 27 in[0]: { mailbox_dsp_va, last_done_seq, idle_limit_ticks }
    uint32_t params[3] = { A->dsp_va, A->last_done, 0x7FFFFFFFu };
    remote_arg pra[1];
    pra[0].buf.pv = params; pra[0].buf.nLen = sizeof(params);
    A->rc = aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(27, 1, 0), pra);
    __atomic_store_n(&A->done, 1, __ATOMIC_RELEASE);
    return NULL;
}

static int live_link_wait_seq(step_link_t *sl, live_link_thr_arg_t *warg, uint32_t seq) {
    for (uint32_t iter = 0u; iter < 5000000u; iter++) {
        if (__atomic_load_n(&sl->done_seq, __ATOMIC_ACQUIRE) == seq) return 0;
        if (__atomic_load_n(&warg->done, __ATOMIC_ACQUIRE) != 0) {
            fprintf(stderr, "live_link worker exited prematurely rc=%d\n", warg->rc);
            return -1;
        }
        usleep(10);
    }
    fprintf(stderr, "live_link timed out waiting for seq=%u\n", seq);
    return -2;
}

typedef struct {
    step_link_t *sl;
    live_link_thr_arg_t warg;
    pthread_t th;
    int active;
    uint32_t seq;
    uint32_t serve_calls;
} live_step_link_t;

static int live_link_init(live_step_link_t *L) {
    memset(L, 0, sizeof(*L));
    L->sl = (step_link_t *)xalloc_low32(sizeof(step_link_t));
    if (!L->sl) return -1;
    memset(L->sl, 0, sizeof(step_link_t));
    return 0;
}

static int live_link_ensure_serving(live_step_link_t *L, uint32_t last_done) {
    if (L->active) return 0;
    L->warg.mem = L->sl;
    L->warg.dsp_va = (uint32_t)(uintptr_t)L->sl;
    L->warg.last_done = last_done;
    L->warg.rc = 0;
    L->warg.done = 0;
    if (pthread_create(&L->th, NULL, live_link_worker_fn, &L->warg) != 0) return -1;
    L->active = 1;
    L->serve_calls++;
    return 0;
}

static int live_link_pause(live_step_link_t *L) {
    if (!L->active) return 0;
    L->seq++;
    L->sl->method = STEP_LINK_STOP;
    L->sl->n_sync = 0u;
    __atomic_store_n(&L->sl->cmd_seq, L->seq, __ATOMIC_RELEASE);
    pthread_join(L->th, NULL);
    L->active = 0;
    return L->warg.rc;
}

static void live_link_destroy(live_step_link_t *L) {
    (void)live_link_pause(L);
    if (L->sl) {
        xfree_low32(L->sl, sizeof(step_link_t));
        L->sl = NULL;
    }
}

static int live_link_post_and_wait(
    live_step_link_t *L,
    uint32_t method,
    const qwen4_moe_step_desc_t *step,
    const float *aux,
    const uint32_t *sync_va,
    uint32_t n_sync,
    uint32_t sync_bytes
) {
    uint32_t prev_seq = L->seq;
    L->seq++;
    L->sl->method = method;
    L->sl->n_sync = n_sync;
    L->sl->sync_bytes = sync_bytes;
    for (uint32_t i = 0u; i < n_sync; i++) L->sl->sync_va[i] = sync_va[i];
    memcpy(L->sl->aux, aux, 128u * 4u);
    L->sl->step = *step;
    __atomic_store_n(&L->sl->cmd_seq, L->seq, __ATOMIC_RELEASE);
    if (live_link_ensure_serving(L, prev_seq) != 0) return -1;
    if (live_link_wait_seq(L->sl, &L->warg, L->seq) != 0) return -2;
    return L->sl->rc;
}

static int run_one_token(
    live_step_link_t *L,
    const moe_layer_fixture_t *L1,
    const moe_layer_fixture_t *L2,
    uint8_t *state_buf,
    uint32_t pos,
    const float *aux,
    const float *h_in,
    float *h_out,
    int pause_before_m8
) {
    uint32_t top_k = L1->desc.top_k;
    qwen4_layer_desc_t d1 = L1->desc; d1.pos = pos; d1.state_dsp_va = (uint32_t)(uintptr_t)state_buf;
    qwen4_layer_desc_t d2 = L2->desc; d2.pos = pos; d2.state_dsp_va = (uint32_t)(uintptr_t)state_buf;

    if (pause_before_m8) {
        if (live_link_pause(L) != 0) return 10;
    }
    qwen4_route_out_t ro1;
    if (invoke_m8(&d1, aux, h_in, &ro1) != 0) return 11;

    // Layer 1 MoE split (Method 14 + Method 15 returning h_streams so Layer 2 starts with Method 8,
    // mirroring Qwen4-35B's PLE boundary between Layer 0 and Layer 1).
    qwen4_moe_step_desc_t s1h, s1m;
    uint32_t k_hit = top_k / 2u;
    uint32_t k_miss = top_k - k_hit;
    fill_step_from_route(&s1h, L1, &ro1, 0u, k_hit, top_k);
    fill_step_from_route(&s1m, L1, &ro1, k_hit, k_miss, top_k);
    s1m.has_next_layer = 0u;
    s1m.return_h_streams = 1u;

    if (live_link_post_and_wait(L, 14u, &s1h, aux, NULL, 0u, 0u) != 0) return 12;
    uint32_t sync1[16];
    for (uint32_t k = 0u; k < k_miss; k++) sync1[k] = s1m.exp_dsp_va[k];
    if (live_link_post_and_wait(
            L, 15u, &s1m, aux, sync1, k_miss,
            L1->gate_bytes + L1->up_bytes + L1->down_bytes) != 0) return 13;

    float h_mid[2048];
    memcpy(h_mid, L->sl->h_out, L1->desc.hidden_size * 4u);

    if (pause_before_m8) {
        if (live_link_pause(L) != 0) return 14;
    }
    qwen4_route_out_t ro2;
    if (invoke_m8(&d2, aux, h_mid, &ro2) != 0) return 15;

    qwen4_moe_step_desc_t s2;
    fill_step_from_route(&s2, L2, &ro2, 0u, top_k, top_k);
    s2.return_h_streams = 1u;
    uint32_t sync2[16];
    for (uint32_t k = 0u; k < top_k; k++) sync2[k] = s2.exp_dsp_va[k];
    if (live_link_post_and_wait(
            L, 9u, &s2, aux, sync2, top_k,
            L2->gate_bytes + L2->up_bytes + L2->down_bytes) != 0) return 16;

    memcpy(h_out, L->sl->h_out, L2->desc.hidden_size * 4u);
    return 0;
}

static int test_step_link_pause_export_import_and_m8_pause_exact(void) {
    const uint32_t hs = 512u, n_heads = 8u, n_kv = 2u, hd = 64u, rot = 64u;
    const uint32_t n_exp = 32u, top_k = 4u, inter = 512u, shexp_inter = 256u;
    const uint32_t kv_cap = 32u;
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
        kv_cap, (uint32_t)l1_k_off, (uint32_t)l1_v_off, 0x8101ULL
    );
    build_moe_layer_fixture(
        &L2, hs, n_heads, n_kv, hd, rot, 1u, 0u, attn_scale,
        n_exp, top_k, inter, shexp_inter, 1u, 3.66f, 1e-20f,
        EXP_FMT_Q3_STRIPE, EXP_FMT_Q3_STRIPE,
        kv_cap, (uint32_t)l2_k_off, (uint32_t)l2_v_off, 0x8102ULL
    );

    const uint32_t N_TOKS = 4u;
    rng_t r = { 0x8199ULL };
    float *h_in = (float *)xalloc_aligned(128u, (size_t)N_TOKS * hs * 4u);
    float *aux  = (float *)xalloc_aligned(128u, (size_t)N_TOKS * 128u * 4u);
    for (uint32_t t = 0u; t < N_TOKS; t++) {
        for (uint32_t c = 0u; c < hs; c++) h_in[(size_t)t * hs + c] = rng_f32(&r, 0.7f);
        ref_fill_rope_aux(aux + (size_t)t * 128u, rot, 5000000.0f, t);
    }

    uint8_t *st_ref   = (uint8_t *)xalloc_low32(state_bytes);
    uint8_t *st_handoff = (uint8_t *)xalloc_low32(state_bytes);
    uint8_t *st_pause = (uint8_t *)xalloc_low32(state_bytes);
    uint8_t *exported = (uint8_t *)malloc(state_bytes);
    memset(st_ref, 0, state_bytes);
    memset(st_handoff, 0, state_bytes);
    memset(st_pause, 0, state_bytes);

    float *h_ref     = (float *)xalloc_aligned(128u, (size_t)N_TOKS * hs * 4u);
    float *h_handoff = (float *)xalloc_aligned(128u, (size_t)N_TOKS * hs * 4u);
    float *h_pause   = (float *)xalloc_aligned(128u, (size_t)N_TOKS * hs * 4u);

    // 1. Reference: continuous decode for tokens 0..3 with persistent StepLink.
    live_step_link_t link_ref;
    if (live_link_init(&link_ref) != 0) return 20;
    for (uint32_t t = 0u; t < N_TOKS; t++) {
        int rc = run_one_token(
            &link_ref, &L1, &L2, st_ref, t,
            aux + (size_t)t * 128u, h_in + (size_t)t * hs, h_ref + (size_t)t * hs, 0
        );
        if (rc != 0) return 20 + rc;
    }
    if (link_ref.serve_calls != 1u) return 29;
    live_link_destroy(&link_ref);

    // 2. Decode tokens 0..1 -> pause StepLink -> export state -> reset/poison state ->
    //    import state -> lazily resume StepLink -> decode tokens 2..3 -> 0-bit exact!
    live_step_link_t link_ho;
    if (live_link_init(&link_ho) != 0) return 40;
    for (uint32_t t = 0u; t < 2u; t++) {
        int rc = run_one_token(
            &link_ho, &L1, &L2, st_handoff, t,
            aux + (size_t)t * 128u, h_in + (size_t)t * hs, h_handoff + (size_t)t * hs, 0
        );
        if (rc != 0) return 40 + rc;
    }
    if (link_ho.active != 1 || link_ho.serve_calls != 1u) return 48;
    // Pause before state export (Method 6), export bytes, poison & reset, import bytes back.
    if (live_link_pause(&link_ho) != 0 || link_ho.active != 0) return 49;
    // Idempotent pause when already paused.
    if (live_link_pause(&link_ho) != 0 || link_ho.active != 0) return 50;
    memcpy(exported, st_handoff, state_bytes);
    memset(st_handoff, 0xA5, state_bytes);
    memset(st_handoff, 0, state_bytes);
    memcpy(st_handoff, exported, state_bytes);
    // Resume lazily on tokens 2..3.
    for (uint32_t t = 2u; t < N_TOKS; t++) {
        int rc = run_one_token(
            &link_ho, &L1, &L2, st_handoff, t,
            aux + (size_t)t * 128u, h_in + (size_t)t * hs, h_handoff + (size_t)t * hs, 0
        );
        if (rc != 0) return 50 + rc;
    }
    if (link_ho.serve_calls != 2u) return 68;
    live_link_destroy(&link_ho);

    if (check_bit_exact_f32(h_ref, h_handoff, (size_t)N_TOKS * hs, "StepLink pause+export+import+decode") != 0) {
        return 69;
    }

    // 3. Pause StepLink before every Method 8 + lazy resume on next MoE layer (PAUSE_ALL=1 pattern):
    //    must launch 2*N_TOKS Method 27 calls (Layer 1 MoE + Layer 2 MoE per token) and stay 0-bit exact!
    live_step_link_t link_pa;
    if (live_link_init(&link_pa) != 0) return 70;
    for (uint32_t t = 0u; t < N_TOKS; t++) {
        int rc = run_one_token(
            &link_pa, &L1, &L2, st_pause, t,
            aux + (size_t)t * 128u, h_in + (size_t)t * hs, h_pause + (size_t)t * hs, 1
        );
        if (rc != 0) return 70 + rc;
    }
    // Pause at end of token (matching Method 3 compute_final_logits pause).
    if (live_link_pause(&link_pa) != 0 || link_pa.active != 0) return 88;
    if (link_pa.serve_calls != 2u * N_TOKS) return 89;
    live_link_destroy(&link_pa);

    if (check_bit_exact_f32(h_ref, h_pause, (size_t)N_TOKS * hs, "StepLink PAUSE_ALL=1 before Method 8") != 0) {
        return 90;
    }

    free(exported);
    free(h_in); free(aux); free(h_ref); free(h_handoff); free(h_pause);
    xfree_low32(st_ref, state_bytes);
    xfree_low32(st_handoff, state_bytes);
    xfree_low32(st_pause, state_bytes);
    free_moe_layer_fixture(&L1);
    free_moe_layer_fixture(&L2);
    printf("STEP_LINK_PAUSE_EXPORT_IMPORT_PASS (N=%u tokens, 0-bit exact across pause/export/import & PAUSE_ALL)\n", N_TOKS);
    return 0;
}

int main(void) {
    dsp_init_host();
    int rc = test_step_link_pause_export_import_and_m8_pause_exact();
    dsp_shutdown_host();
    return rc;
}
"#;

fn build_step_link_pause_verifier() -> &'static PathBuf {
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
        let src = std::env::temp_dir().join(format!("aegon_q4_step_link_pause_{pid}.c"));
        let out = std::env::temp_dir().join(format!("aegon_q4_step_link_pause_{pid}"));
        std::fs::write(&src, STEP_LINK_PAUSE_HARNESS_C).expect("write step-link pause C harness");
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
            .expect("failed to invoke host C compiler for step-link pause verifier");
        let _ = std::fs::remove_file(&src);
        assert!(status.success(), "compiling step-link pause HVX verifier failed");
        out
    })
}

#[test]
fn hvx_host_step_link_pause_export_import_and_pause_all_are_bit_exact() {
    let bin = build_step_link_pause_verifier();
    let out = Command::new(bin)
        .output()
        .expect("failed to execute step-link pause HVX verifier");
    assert!(
        out.status.success(),
        "step-link pause HVX verifier failed (rc={:?}):\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}
