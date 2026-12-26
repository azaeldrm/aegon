#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <sys/mman.h>

#include "aegon_dsp_skel.c"

#define MAKE_SCALAR(method, n_in, n_out) \
    ((((uint32_t)(method) & 0x1fu) << 24) | (((uint32_t)(n_in) & 0xffu) << 16) | (((uint32_t)(n_out) & 0xffu) << 8))

static uint64_t g_rng_state = 0x9e3779b97f4a7c15ULL;

static uint64_t rng_next(void) {
    uint64_t x = g_rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng_state = x;
    return x * 2685821657736338717ULL;
}

static float rng_f32(float lo, float hi) {
    uint32_t r = (uint32_t)(rng_next() >> 40);
    float u = (float)r * (1.0f / 16777216.0f);
    return lo + (hi - lo) * u;
}

static void fill_f32(float *p, size_t n, float lo, float hi) {
    for (size_t i = 0; i < n; i++) p[i] = rng_f32(lo, hi);
}

static void fill_q4(uint8_t *qs, uint16_t *sc, uint32_t rows, uint32_t cols, float sc_lo, float sc_hi) {
    size_t q_bytes = (size_t)rows * (cols >> 1);
    size_t s_elems = (size_t)rows * (cols >> 5);
    for (size_t i = 0; i < q_bytes; i++) {
        qs[i] = (uint8_t)(rng_next() & 0xffu);
    }
    for (size_t i = 0; i < s_elems; i++) {
        sc[i] = f32_to_f16_bits(rng_f32(sc_lo, sc_hi));
    }
}

static void *xalloc_low32(size_t bytes) {
    size_t sz = (bytes + 4095u) & ~(size_t)4095u;
    if (sz == 0u) sz = 4096u;
    void *p = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0);
    if (p == MAP_FAILED) {
        fprintf(stderr, "mmap(MAP_32BIT, %zu) failed\n", sz);
        exit(98);
    }
    memset(p, 0, sz);
    return p;
}

static void xfree_low32(void *p, size_t bytes) {
    if (!p) return;
    size_t sz = (bytes + 4095u) & ~(size_t)4095u;
    if (sz == 0u) sz = 4096u;
    munmap(p, sz);
}

static uint32_t bump_alloc(uint32_t *cursor, uint32_t bytes, uint32_t align) {
    uint32_t off = (*cursor + align - 1u) & ~(align - 1u);
    *cursor = off + bytes;
    return off;
}

static size_t count_diff_bits(const void *a, const void *b, size_t bytes) {
    const uint8_t *pa = (const uint8_t *)a;
    const uint8_t *pb = (const uint8_t *)b;
    size_t diff = 0;
    for (size_t i = 0; i < bytes; i++) {
        uint8_t x = (uint8_t)(pa[i] ^ pb[i]);
        if (x) diff += (size_t)__builtin_popcount((unsigned)x);
    }
    return diff;
}

static void check_exact(const char *tag, const void *a, const void *b, size_t bytes) {
    size_t d = count_diff_bits(a, b, bytes);
    if (d != 0) {
        const uint32_t *ua = (const uint32_t *)a;
        const uint32_t *ub = (const uint32_t *)b;
        size_t n4 = bytes / 4u;
        size_t shown = 0;
        fprintf(stderr, "FAIL %s: %zu differing bits across %zu bytes\n", tag, d, bytes);
        for (size_t i = 0; i < n4 && shown < 8; i++) {
            if (ua[i] != ub[i]) {
                float fa, fb;
                memcpy(&fa, &ua[i], 4);
                memcpy(&fb, &ub[i], 4);
                fprintf(stderr, "  idx=%zu ref=0x%08x(%g) got=0x%08x(%g)\n", i, ua[i], fa, ub[i], fb);
                shown++;
            }
        }
        exit(1);
    }
}

static void dsp_init_host(uint32_t udma_mode) {
    uint32_t in_p[4] = { 4u, 8u * 1024u * 1024u, udma_mode, 0u };
    uint64_t out_p[6];
    memset(out_p, 0, sizeof(out_p));
    remote_arg pra[2];
    pra[0].buf.pv = in_p;
    pra[0].buf.nLen = sizeof(in_p);
    pra[1].buf.pv = out_p;
    pra[1].buf.nLen = sizeof(out_p);
    int rc = aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(2u, 1u, 1u), pra);
    if (rc != 0) {
        fprintf(stderr, "op_init failed rc=%d\n", rc);
        exit(2);
    }
#ifdef AEGON_HOST_UDMA_EMU
    if (udma_mode != 0u && !udma_runtime_ready()) {
        fprintf(stderr, "UDMA emu failed to activate (out4=0x%llx)\n", (unsigned long long)out_p[4]);
        exit(2);
    }
#endif
}

static void fill_aux_rope(float *aux, uint32_t rot, uint32_t pos) {
    memset(aux, 0, 128u * sizeof(float));
    uint32_t half = rot >> 1;
    for (uint32_t i = 0; i < half; i++) {
        double freq = pow(1000000.0, -2.0 * (double)i / (double)rot);
        double ang = (double)pos * freq;
        aux[i] = (float)cos(ang);
        aux[64u + i] = (float)sin(ang);
    }
}

static void test_q4s_blk64(void) {
    const uint32_t shapes[4][2] = {
        { 2048u, 4096u },
        {  263u, 4096u },
        {  260u, 8192u },
        {   19u, 8192u }
    };
    for (uint32_t s = 0; s < 4u; s++) {
        uint32_t rows = shapes[s][0];
        uint32_t cols = shapes[s][1];
        float *x = (float *)aligned_alloc(128u, (size_t)cols * sizeof(float));
        uint8_t *qs = (uint8_t *)aligned_alloc(128u, (size_t)rows * (cols >> 1));
        uint16_t *sc = (uint16_t *)aligned_alloc(128u, (size_t)rows * (cols >> 5) * sizeof(uint16_t));
        float *out_ref = (float *)aligned_alloc(128u, (size_t)rows * sizeof(float));
        float *out_fast = (float *)aligned_alloc(128u, (size_t)rows * sizeof(float));
        fill_f32(x, cols, -1.5f, 1.5f);
        fill_q4(qs, sc, rows, cols, 0.005f, 0.05f);

        dispatch_quant_act(x, cols);
        g_q4_short_fast = 0u;
        run_q4_gemv_vtcm_rem0(qs, sc, out_ref, rows, cols);
        g_q4_short_fast = 1u;
        run_q4_gemv_vtcm_rem0(qs, sc, out_fast, rows, cols);

        char tag[64];
        snprintf(tag, sizeof(tag), "q4s_blk64_%ux%u", rows, cols);
        check_exact(tag, out_ref, out_fast, (size_t)rows * sizeof(float));

        free(x); free(qs); free(sc); free(out_ref); free(out_fast);
    }
    printf("PASS --q4s-blk64: 0 differing bits across 4 shapes (4096/8192 cols)\n");
}

typedef struct {
    float h_streams[8192];
    float mixed_in[2048];
    float shexp_out[2048];
    float ffn_inj[4];
    qwen4_route_out_t route;
} trunk_snap_t;

static void run_trunk_snapshot(
    const qwen4_layer_desc_t *L_in,
    const float *h_init,
    uint32_t hc_hs,
    const uint8_t *state_init,
    uint8_t *state_work,
    size_t state_bytes,
    uint32_t n_tokens,
    uint32_t fuse_flag,
    uint32_t udma_flag,
    trunk_snap_t *snaps
) {
    memcpy(state_work, state_init, state_bytes);
    memcpy(g_q4_h_streams, h_init, (size_t)hc_hs * sizeof(float));
    g_q4_trunk_fuse = fuse_flag;
    __atomic_store_n(&g_udma_enable, udma_flag, __ATOMIC_RELEASE);

    float aux[128] __attribute__((aligned(128)));
    for (uint32_t tok = 0; tok < n_tokens; tok++) {
        qwen4_layer_desc_t L = *L_in;
        L.pos = tok;
        L.state_dsp_va = (uint32_t)(uintptr_t)state_work;
        fill_aux_rope(aux, L.rotary_dim ? L.rotary_dim : 64u, tok);
        memset(&snaps[tok], 0, sizeof(snaps[tok]));
        run_qwen4_trunk_inplace(&L, aux, &snaps[tok].route);
        memcpy(snaps[tok].h_streams, g_q4_h_streams, (size_t)hc_hs * sizeof(float));
        memcpy(snaps[tok].mixed_in, g_q4_mixed_in, (size_t)L.hidden_size * sizeof(float));
        memcpy(snaps[tok].shexp_out, g_q4_shexp_out, (size_t)L.hidden_size * sizeof(float));
        memcpy(snaps[tok].ffn_inj, g_q4_ffn_inj, sizeof(snaps[tok].ffn_inj));
        for (uint32_t i = 0; i < hc_hs; i++) {
            g_q4_h_streams[i] += 0.05f * g_q4_shexp_out[i % L.hidden_size];
        }
    }
#ifdef AEGON_HOST_UDMA_EMU
    if (udma_flag != 0u && __atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) != 0u) {
        fprintf(stderr, "UDMA became unexpectedly disabled during test\n");
        exit(3);
    }
#endif
}

static void compare_trunk_runs(
    const char *name,
    const trunk_snap_t *ref, const uint8_t *st_ref,
    const trunk_snap_t *got, const uint8_t *st_got,
    uint32_t hc_hs, uint32_t hs, size_t state_bytes, uint32_t n_tokens
) {
    char tag[128];
    for (uint32_t t = 0; t < n_tokens; t++) {
        snprintf(tag, sizeof(tag), "%s tok%u h_streams", name, t);
        check_exact(tag, ref[t].h_streams, got[t].h_streams, (size_t)hc_hs * sizeof(float));
        snprintf(tag, sizeof(tag), "%s tok%u mixed_in", name, t);
        check_exact(tag, ref[t].mixed_in, got[t].mixed_in, (size_t)hs * sizeof(float));
        snprintf(tag, sizeof(tag), "%s tok%u shexp_out", name, t);
        check_exact(tag, ref[t].shexp_out, got[t].shexp_out, (size_t)hs * sizeof(float));
        snprintf(tag, sizeof(tag), "%s tok%u ffn_inj", name, t);
        check_exact(tag, ref[t].ffn_inj, got[t].ffn_inj, sizeof(ref[t].ffn_inj));
        snprintf(tag, sizeof(tag), "%s tok%u route", name, t);
        check_exact(tag, &ref[t].route, &got[t].route, sizeof(qwen4_route_out_t));
    }
    snprintf(tag, sizeof(tag), "%s state_buf", name);
    check_exact(tag, st_ref, st_got, state_bytes);
}

typedef struct {
    step_link_t *mem;
    int rc;
} step_link_serve_arg_t;

static void *step_link_serve_thread(void *arg) {
    step_link_serve_arg_t *a = (step_link_serve_arg_t *)arg;
    uint32_t params[3] = { (uint32_t)(uintptr_t)a->mem, 0u, 100000000u };
    remote_arg pra[1];
    pra[0].buf.pv = params;
    pra[0].buf.nLen = sizeof(params);
    a->rc = aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(27u, 1u, 0u), pra);
    return NULL;
}

static void test_qwen4_deltanet(uint32_t has_udma) {
    const uint32_t hs = 2048u, hc = 4u, lr = 256u, hc_hs = hc * hs;
    const uint32_t n_kh = 16u, n_vh = 32u, d_k = 128u, inner = 4096u;
    const uint32_t qkv_dim = 2u * n_kh * d_k + inner;
    const uint32_t qkv_total = qkv_dim + inner;
    const uint32_t n_exp = 256u, top_k = 8u, shexp_inter = 512u;

    uint32_t cur = 0u;
    qwen4_layer_desc_t L;
    memset(&L, 0, sizeof(L));
    L.is_full_attn = 0u;
    L.hidden_size = hs;
    L.hc_count = hc;
    L.hc_lowrank = lr;
    L.ssm_num_k_heads = n_kh;
    L.ssm_num_v_heads = n_vh;
    L.ssm_state_size = d_k;
    L.ssm_inner_size = inner;
    L.num_experts = n_exp;
    L.top_k = top_k;
    L.shexp_inter = shexp_inter;
    L.rms_norm_eps = 1e-6f;

    L.hc_attn_norm_off    = bump_alloc(&cur, hc_hs * 4u, 128u);
    L.hc_attn_down_qs_off = bump_alloc(&cur, (lr + hc) * (hc_hs >> 1), 128u);
    L.hc_attn_down_sc_off = bump_alloc(&cur, (lr + hc) * (hc_hs >> 5) * 2u, 128u);
    L.hc_attn_up_qs_off   = bump_alloc(&cur, hc_hs * (lr >> 1), 128u);
    L.hc_attn_up_sc_off   = bump_alloc(&cur, hc_hs * (lr >> 5) * 2u, 128u);
    L.qkv_gate_qs_off     = bump_alloc(&cur, qkv_total * (hs >> 1), 128u);
    L.qkv_gate_sc_off     = bump_alloc(&cur, qkv_total * (hs >> 5) * 2u, 128u);
    L.beta_alpha_f32_off  = bump_alloc(&cur, (2u * n_vh) * hs * 4u, 128u);
    L.ssm_out_qs_off      = bump_alloc(&cur, hs * (inner >> 1), 128u);
    L.ssm_out_sc_off      = bump_alloc(&cur, hs * (inner >> 5) * 2u, 128u);
    L.ssm_conv1d_off      = bump_alloc(&cur, qkv_dim * 4u * 4u, 128u);
    L.ssm_a_off           = bump_alloc(&cur, n_vh * 4u, 128u);
    L.ssm_dt_bias_off     = bump_alloc(&cur, n_vh * 4u, 128u);
    L.ssm_norm_off        = bump_alloc(&cur, d_k * 4u, 128u);
    L.hc_ffn_norm_off     = bump_alloc(&cur, hc_hs * 4u, 128u);
    L.hc_ffn_down_qs_off  = bump_alloc(&cur, (lr + hc) * (hc_hs >> 1), 128u);
    L.hc_ffn_down_sc_off  = bump_alloc(&cur, (lr + hc) * (hc_hs >> 5) * 2u, 128u);
    L.hc_ffn_up_qs_off    = bump_alloc(&cur, hc_hs * (lr >> 1), 128u);
    L.hc_ffn_up_sc_off    = bump_alloc(&cur, hc_hs * (lr >> 5) * 2u, 128u);
    L.router_f32_off      = bump_alloc(&cur, n_exp * hs * 4u, 128u);
    L.shexp_gate_inp_off  = bump_alloc(&cur, hs * 4u, 128u);
    L.shexp_gate_qs_off   = bump_alloc(&cur, shexp_inter * (hs >> 1), 128u);
    L.shexp_gate_sc_off   = bump_alloc(&cur, shexp_inter * (hs >> 5) * 2u, 128u);
    L.shexp_up_qs_off     = bump_alloc(&cur, shexp_inter * (hs >> 1), 128u);
    L.shexp_up_sc_off     = bump_alloc(&cur, shexp_inter * (hs >> 5) * 2u, 128u);
    L.shexp_down_qs_off   = bump_alloc(&cur, hs * (shexp_inter >> 1), 128u);
    L.shexp_down_sc_off   = bump_alloc(&cur, hs * (shexp_inter >> 5) * 2u, 128u);

    uint32_t st_cur = 0u;
    L.state_conv_off = bump_alloc(&st_cur, 3u * qkv_dim * 4u, 128u);
    L.state_s_off    = bump_alloc(&st_cur, n_vh * d_k * d_k * 4u, 128u);
    size_t slab_bytes = cur;
    size_t state_bytes = st_cur;

    uint8_t *slab = (uint8_t *)xalloc_low32(slab_bytes);
    uint8_t *st_init = (uint8_t *)xalloc_low32(state_bytes);
    uint8_t *st_ref = (uint8_t *)xalloc_low32(state_bytes);
    uint8_t *st_got = (uint8_t *)xalloc_low32(state_bytes);
    L.slab_dsp_va = (uint32_t)(uintptr_t)slab;

    fill_f32((float *)(slab + L.hc_attn_norm_off), hc_hs, 0.7f, 1.3f);
    fill_q4(slab + L.hc_attn_down_qs_off, (uint16_t *)(slab + L.hc_attn_down_sc_off), lr + hc, hc_hs, 0.002f, 0.01f);
    fill_q4(slab + L.hc_attn_up_qs_off, (uint16_t *)(slab + L.hc_attn_up_sc_off), hc_hs, lr, 0.005f, 0.02f);
    fill_q4(slab + L.qkv_gate_qs_off, (uint16_t *)(slab + L.qkv_gate_sc_off), qkv_total, hs, 0.003f, 0.015f);
    fill_f32((float *)(slab + L.beta_alpha_f32_off), (size_t)(2u * n_vh) * hs, -0.05f, 0.05f);
    fill_q4(slab + L.ssm_out_qs_off, (uint16_t *)(slab + L.ssm_out_sc_off), hs, inner, 0.003f, 0.012f);
    fill_f32((float *)(slab + L.ssm_conv1d_off), (size_t)qkv_dim * 4u, -0.2f, 0.2f);
    fill_f32((float *)(slab + L.ssm_a_off), n_vh, -0.6f, -0.1f);
    fill_f32((float *)(slab + L.ssm_dt_bias_off), n_vh, -0.5f, 0.5f);
    fill_f32((float *)(slab + L.ssm_norm_off), d_k, 0.8f, 1.2f);
    fill_f32((float *)(slab + L.hc_ffn_norm_off), hc_hs, 0.7f, 1.3f);
    fill_q4(slab + L.hc_ffn_down_qs_off, (uint16_t *)(slab + L.hc_ffn_down_sc_off), lr + hc, hc_hs, 0.002f, 0.01f);
    fill_q4(slab + L.hc_ffn_up_qs_off, (uint16_t *)(slab + L.hc_ffn_up_sc_off), hc_hs, lr, 0.005f, 0.02f);
    fill_f32((float *)(slab + L.router_f32_off), (size_t)n_exp * hs, -0.05f, 0.05f);
    fill_f32((float *)(slab + L.shexp_gate_inp_off), hs, -0.05f, 0.05f);
    fill_q4(slab + L.shexp_gate_qs_off, (uint16_t *)(slab + L.shexp_gate_sc_off), shexp_inter, hs, 0.003f, 0.015f);
    fill_q4(slab + L.shexp_up_qs_off, (uint16_t *)(slab + L.shexp_up_sc_off), shexp_inter, hs, 0.003f, 0.015f);
    fill_q4(slab + L.shexp_down_qs_off, (uint16_t *)(slab + L.shexp_down_sc_off), hs, shexp_inter, 0.003f, 0.015f);

    fill_f32((float *)(st_init + L.state_conv_off), (size_t)3u * qkv_dim, -0.2f, 0.2f);
    fill_f32((float *)(st_init + L.state_s_off), (size_t)n_vh * d_k * d_k, -0.1f, 0.1f);

    float h_init[8192];
    fill_f32(h_init, hc_hs, -0.5f, 0.5f);

    trunk_snap_t ref[3], got[3];
    run_trunk_snapshot(&L, h_init, hc_hs, st_init, st_ref, state_bytes, 3u, 0u, 0u, ref);
    run_trunk_snapshot(&L, h_init, hc_hs, st_init, st_got, state_bytes, 3u, 1u, 0u, got);
    compare_trunk_runs("qwen4_deltanet_l2", ref, st_ref, got, st_got, hc_hs, hs, state_bytes, 3u);

    if (has_udma) {
        run_trunk_snapshot(&L, h_init, hc_hs, st_init, st_got, state_bytes, 3u, 0u, 1u, got);
        compare_trunk_runs("qwen4_deltanet_unfused_udma", ref, st_ref, got, st_got, hc_hs, hs, state_bytes, 3u);
        run_trunk_snapshot(&L, h_init, hc_hs, st_init, st_got, state_bytes, 3u, 1u, 1u, got);
        compare_trunk_runs("qwen4_deltanet_fused_udma", ref, st_ref, got, st_got, hc_hs, hs, state_bytes, 3u);
    }

    g_q4_dbg_enabled = 1u;
    g_q4_dbg_layer = 0u;
    g_q4_dbg_tok = 0u;
    run_trunk_snapshot(&L, h_init, hc_hs, st_init, st_got, state_bytes, 1u, 1u, has_udma, got);
    compare_trunk_runs("qwen4_deltanet_dbg", ref, st_ref, got, st_got, hc_hs, hs, 0u, 1u);
    g_q4_dbg_enabled = 0u;

    for (uint32_t want_la = 0u; want_la <= 1u; want_la++) {
        memcpy(st_ref, st_init, state_bytes);
        memcpy(st_got, st_init, state_bytes);
        qwen4_layer_desc_t Ld = L;
        Ld.pos = 0u;
        Ld.state_dsp_va = (uint32_t)(uintptr_t)st_ref;
        float aux_buf[128];
        fill_aux_rope(aux_buf, 64u, 0u);
        qwen4_route_out_t ro_ref, ro_got;
        memset(&ro_ref, 0, sizeof(ro_ref));
        memset(&ro_got, 0, sizeof(ro_got));
        uint64_t stats_ref[4] = {0, 0, 0, 0};
        float la_ref[2048];
        memset(la_ref, 0, sizeof(la_ref));
        remote_arg pra[6];
        pra[0].buf.pv = &Ld; pra[0].buf.nLen = sizeof(Ld);
        pra[1].buf.pv = aux_buf; pra[1].buf.nLen = sizeof(aux_buf);
        pra[2].buf.pv = h_init; pra[2].buf.nLen = hc_hs * 4u;
        pra[3].buf.pv = &ro_ref; pra[3].buf.nLen = sizeof(ro_ref);
        pra[4].buf.pv = stats_ref; pra[4].buf.nLen = sizeof(stats_ref);
        pra[5].buf.pv = la_ref; pra[5].buf.nLen = hs * 4u;
        int rc_dir = aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(8u, 3u, want_la ? 3u : 2u), pra);
        if (rc_dir != 0) {
            fprintf(stderr, "FAIL step_link_m8: direct m8 rc=%d\n", rc_dir);
            exit(1);
        }
        float h_ref_after[8192];
        memcpy(h_ref_after, g_q4_h_streams, hc_hs * 4u);

        step_link_t *sl = (step_link_t *)xalloc_low32(sizeof(step_link_t));
        step_link_serve_arg_t sarg = { sl, -777 };
        pthread_t sth;
        if (pthread_create(&sth, NULL, step_link_serve_thread, &sarg) != 0) {
            fprintf(stderr, "FAIL step_link_m8: pthread_create failed\n");
            exit(1);
        }
        Ld.state_dsp_va = (uint32_t)(uintptr_t)st_got;
        memcpy(&sl->step, &Ld, sizeof(Ld));
        memcpy(sl->aux, aux_buf, sizeof(aux_buf));
        memcpy(sl->h_out, h_init, hc_hs * 4u);
        sl->n_sync = 0u;
        sl->sync_bytes = want_la;
        sl->method = 8u;
        __atomic_store_n(&sl->cmd_seq, 1u, __ATOMIC_RELEASE);
        while (__atomic_load_n(&sl->done_seq, __ATOMIC_ACQUIRE) != 1u) {}
        int rc_sl = sl->rc;
        sl->method = STEP_LINK_STOP;
        sl->n_sync = 0u;
        __atomic_store_n(&sl->cmd_seq, 2u, __ATOMIC_RELEASE);
        pthread_join(sth, NULL);
        if (sarg.rc != 0 || rc_sl != 0) {
            fprintf(stderr, "FAIL step_link_m8(want_la=%u): sarg.rc=%d sl.rc=%d\n", want_la, sarg.rc, rc_sl);
            exit(1);
        }
        ro_got = sl->route;
        if (memcmp(&ro_ref, &ro_got, sizeof(ro_ref)) != 0) {
            fprintf(stderr, "FAIL step_link_m8(want_la=%u): route mismatch\n", want_la);
            exit(1);
        }
        if (want_la && memcmp(la_ref, sl->h_out, hs * 4u) != 0) {
            fprintf(stderr, "FAIL step_link_m8(want_la=1): lookahead_hidden mismatch\n");
            exit(1);
        }
        if (memcmp(h_ref_after, g_q4_h_streams, hc_hs * 4u) != 0) {
            fprintf(stderr, "FAIL step_link_m8(want_la=%u): g_q4_h_streams mismatch\n", want_la);
            exit(1);
        }
        if (memcmp(st_ref, st_got, state_bytes) != 0) {
            fprintf(stderr, "FAIL step_link_m8(want_la=%u): state mismatch\n", want_la);
            exit(1);
        }
        xfree_low32(sl, sizeof(step_link_t));
    }

    xfree_low32(slab, slab_bytes);
    xfree_low32(st_init, state_bytes);
    xfree_low32(st_ref, state_bytes);
    xfree_low32(st_got, state_bytes);
    printf("PASS --qwen4-deltanet (udma=%u): 0 differing bits across 3 tokens + state + dbg\n", has_udma);
}

static void test_qwen4_fullattn(uint32_t kv_flag, const char *kv_name, uint32_t has_udma) {
    const uint32_t hs = 2048u, hc = 4u, lr = 256u, hc_hs = hc * hs;
    const uint32_t n_heads = 16u, n_kv = 2u, hd = 256u, rot = 64u;
    const uint32_t q_dim = n_heads * hd, kv_dim = n_kv * hd, kv_cap = 32u;
    const uint32_t n_exp = 256u, top_k = 8u, shexp_inter = 512u;

    uint32_t cur = 0u;
    qwen4_layer_desc_t L;
    memset(&L, 0, sizeof(L));
    L.is_full_attn = 1u;
    L.hidden_size = hs;
    L.hc_count = hc;
    L.hc_lowrank = lr;
    L.num_heads = n_heads;
    L.num_kv_heads = n_kv;
    L.head_dim = hd;
    L.rotary_dim = rot;
    L.num_experts = n_exp;
    L.top_k = top_k;
    L.shexp_inter = shexp_inter;
    L.kv_capacity = kv_cap;
    L.rms_norm_eps = 1e-6f;
    L.layer_flags = kv_flag;

    L.hc_attn_norm_off    = bump_alloc(&cur, hc_hs * 4u, 128u);
    L.hc_attn_down_qs_off = bump_alloc(&cur, (lr + hc) * (hc_hs >> 1), 128u);
    L.hc_attn_down_sc_off = bump_alloc(&cur, (lr + hc) * (hc_hs >> 5) * 2u, 128u);
    L.hc_attn_up_qs_off   = bump_alloc(&cur, hc_hs * (lr >> 1), 128u);
    L.hc_attn_up_sc_off   = bump_alloc(&cur, hc_hs * (lr >> 5) * 2u, 128u);
    L.q_qs_off            = bump_alloc(&cur, (q_dim * 2u) * (hs >> 1), 128u);
    L.q_sc_off            = bump_alloc(&cur, (q_dim * 2u) * (hs >> 5) * 2u, 128u);
    L.k_qs_off            = bump_alloc(&cur, kv_dim * (hs >> 1), 128u);
    L.k_sc_off            = bump_alloc(&cur, kv_dim * (hs >> 5) * 2u, 128u);
    L.v_qs_off            = bump_alloc(&cur, kv_dim * (hs >> 1), 128u);
    L.v_sc_off            = bump_alloc(&cur, kv_dim * (hs >> 5) * 2u, 128u);
    L.o_qs_off            = bump_alloc(&cur, hs * (q_dim >> 1), 128u);
    L.o_sc_off            = bump_alloc(&cur, hs * (q_dim >> 5) * 2u, 128u);
    L.q_norm_off          = bump_alloc(&cur, hd * 4u, 128u);
    L.k_norm_off          = bump_alloc(&cur, hd * 4u, 128u);
    L.hc_ffn_norm_off     = bump_alloc(&cur, hc_hs * 4u, 128u);
    L.hc_ffn_down_qs_off  = bump_alloc(&cur, (lr + hc) * (hc_hs >> 1), 128u);
    L.hc_ffn_down_sc_off  = bump_alloc(&cur, (lr + hc) * (hc_hs >> 5) * 2u, 128u);
    L.hc_ffn_up_qs_off    = bump_alloc(&cur, hc_hs * (lr >> 1), 128u);
    L.hc_ffn_up_sc_off    = bump_alloc(&cur, hc_hs * (lr >> 5) * 2u, 128u);
    L.router_f32_off      = bump_alloc(&cur, n_exp * hs * 4u, 128u);
    L.shexp_gate_inp_off  = bump_alloc(&cur, hs * 4u, 128u);
    L.shexp_gate_qs_off   = bump_alloc(&cur, shexp_inter * (hs >> 1), 128u);
    L.shexp_gate_sc_off   = bump_alloc(&cur, shexp_inter * (hs >> 5) * 2u, 128u);
    L.shexp_up_qs_off     = bump_alloc(&cur, shexp_inter * (hs >> 1), 128u);
    L.shexp_up_sc_off     = bump_alloc(&cur, shexp_inter * (hs >> 5) * 2u, 128u);
    L.shexp_down_qs_off   = bump_alloc(&cur, hs * (shexp_inter >> 1), 128u);
    L.shexp_down_sc_off   = bump_alloc(&cur, hs * (shexp_inter >> 5) * 2u, 128u);

    uint32_t st_cur = 0u;
    uint32_t kv_one_bytes = (kv_flag == Q4_LAYER_FLAG_KV_Q8)
        ? (uint32_t)(kv_q8_scale_offset(n_kv, kv_cap, hd) + (size_t)n_kv * kv_cap * (hd >> 5) * 2u)
        : (kv_flag == Q4_LAYER_FLAG_KV_FP16 ? (n_kv * kv_cap * hd * 2u) : (n_kv * kv_cap * hd * 4u));
    L.kv_k_off = bump_alloc(&st_cur, kv_one_bytes, 128u);
    L.kv_v_off = bump_alloc(&st_cur, kv_one_bytes, 128u);
    size_t slab_bytes = cur;
    size_t state_bytes = st_cur;

    uint8_t *slab = (uint8_t *)xalloc_low32(slab_bytes);
    uint8_t *st_init = (uint8_t *)xalloc_low32(state_bytes);
    uint8_t *st_ref = (uint8_t *)xalloc_low32(state_bytes);
    uint8_t *st_got = (uint8_t *)xalloc_low32(state_bytes);
    L.slab_dsp_va = (uint32_t)(uintptr_t)slab;

    fill_f32((float *)(slab + L.hc_attn_norm_off), hc_hs, 0.7f, 1.3f);
    fill_q4(slab + L.hc_attn_down_qs_off, (uint16_t *)(slab + L.hc_attn_down_sc_off), lr + hc, hc_hs, 0.002f, 0.01f);
    fill_q4(slab + L.hc_attn_up_qs_off, (uint16_t *)(slab + L.hc_attn_up_sc_off), hc_hs, lr, 0.005f, 0.02f);
    fill_q4(slab + L.q_qs_off, (uint16_t *)(slab + L.q_sc_off), q_dim * 2u, hs, 0.003f, 0.015f);
    fill_q4(slab + L.k_qs_off, (uint16_t *)(slab + L.k_sc_off), kv_dim, hs, 0.003f, 0.015f);
    fill_q4(slab + L.v_qs_off, (uint16_t *)(slab + L.v_sc_off), kv_dim, hs, 0.003f, 0.015f);
    fill_q4(slab + L.o_qs_off, (uint16_t *)(slab + L.o_sc_off), hs, q_dim, 0.003f, 0.012f);
    fill_f32((float *)(slab + L.q_norm_off), hd, 0.8f, 1.2f);
    fill_f32((float *)(slab + L.k_norm_off), hd, 0.8f, 1.2f);
    fill_f32((float *)(slab + L.hc_ffn_norm_off), hc_hs, 0.7f, 1.3f);
    fill_q4(slab + L.hc_ffn_down_qs_off, (uint16_t *)(slab + L.hc_ffn_down_sc_off), lr + hc, hc_hs, 0.002f, 0.01f);
    fill_q4(slab + L.hc_ffn_up_qs_off, (uint16_t *)(slab + L.hc_ffn_up_sc_off), hc_hs, lr, 0.005f, 0.02f);
    fill_f32((float *)(slab + L.router_f32_off), (size_t)n_exp * hs, -0.05f, 0.05f);
    fill_f32((float *)(slab + L.shexp_gate_inp_off), hs, -0.05f, 0.05f);
    fill_q4(slab + L.shexp_gate_qs_off, (uint16_t *)(slab + L.shexp_gate_sc_off), shexp_inter, hs, 0.003f, 0.015f);
    fill_q4(slab + L.shexp_up_qs_off, (uint16_t *)(slab + L.shexp_up_sc_off), shexp_inter, hs, 0.003f, 0.015f);
    fill_q4(slab + L.shexp_down_qs_off, (uint16_t *)(slab + L.shexp_down_sc_off), hs, shexp_inter, 0.003f, 0.015f);

    float h_init[8192];
    fill_f32(h_init, hc_hs, -0.5f, 0.5f);

    trunk_snap_t ref[4], got[4];
    run_trunk_snapshot(&L, h_init, hc_hs, st_init, st_ref, state_bytes, 4u, 0u, 0u, ref);
    run_trunk_snapshot(&L, h_init, hc_hs, st_init, st_got, state_bytes, 4u, 1u, 0u, got);
    char label[64];
    snprintf(label, sizeof(label), "qwen4_fullattn_%s_l2", kv_name);
    compare_trunk_runs(label, ref, st_ref, got, st_got, hc_hs, hs, state_bytes, 4u);

    if (has_udma) {
        run_trunk_snapshot(&L, h_init, hc_hs, st_init, st_got, state_bytes, 4u, 1u, 1u, got);
        snprintf(label, sizeof(label), "qwen4_fullattn_%s_udma", kv_name);
        compare_trunk_runs(label, ref, st_ref, got, st_got, hc_hs, hs, state_bytes, 4u);
    }

    xfree_low32(slab, slab_bytes);
    xfree_low32(st_init, state_bytes);
    xfree_low32(st_ref, state_bytes);
    xfree_low32(st_got, state_bytes);
    printf("PASS --qwen4-fullattn-%s (udma=%u): 0 differing bits across 4 tokens + KV\n", kv_name, has_udma);
}

static void test_minicpm5_fullattn(uint32_t kv_flag, const char *kv_name, uint32_t has_udma) {
    const uint32_t hs = 2048u, hc = 1u, hc_hs = hs;
    const uint32_t n_heads = 32u, n_kv = 2u, hd = 128u, rot = 128u;
    const uint32_t q_dim = n_heads * hd, kv_dim = n_kv * hd, kv_cap = 32u;
    const uint32_t n_exp = 160u, top_k = 16u, shexp_inter = 512u;

    uint32_t cur = 0u;
    qwen4_layer_desc_t L;
    memset(&L, 0, sizeof(L));
    L.is_full_attn = 1u;
    L.hidden_size = hs;
    L.hc_count = hc;
    L.num_heads = n_heads;
    L.num_kv_heads = n_kv;
    L.head_dim = hd;
    L.rotary_dim = rot;
    L.num_experts = n_exp;
    L.top_k = top_k;
    L.shexp_inter = shexp_inter;
    L.kv_capacity = kv_cap;
    L.rms_norm_eps = 1e-6f;
    L.layer_flags = Q4_LAYER_FLAG_STD_RESIDUAL
        | Q4_LAYER_FLAG_NO_QK_NORM
        | Q4_LAYER_FLAG_UNGATED_ATTN
        | Q4_LAYER_FLAG_ROUTER_SIGMOID_BIAS
        | Q4_LAYER_FLAG_NO_SHEXP_GATE
        | kv_flag;
    L.routed_scaling = 2.5f;
    L.router_norm_eps = 1e-20f;

    L.hc_attn_norm_off    = bump_alloc(&cur, hs * 4u, 128u);
    L.q_qs_off            = bump_alloc(&cur, q_dim * (hs >> 1), 128u);
    L.q_sc_off            = bump_alloc(&cur, q_dim * (hs >> 5) * 2u, 128u);
    L.k_qs_off            = bump_alloc(&cur, kv_dim * (hs >> 1), 128u);
    L.k_sc_off            = bump_alloc(&cur, kv_dim * (hs >> 5) * 2u, 128u);
    L.v_qs_off            = bump_alloc(&cur, kv_dim * (hs >> 1), 128u);
    L.v_sc_off            = bump_alloc(&cur, kv_dim * (hs >> 5) * 2u, 128u);
    L.o_qs_off            = bump_alloc(&cur, hs * (q_dim >> 1), 128u);
    L.o_sc_off            = bump_alloc(&cur, hs * (q_dim >> 5) * 2u, 128u);
    L.hc_ffn_norm_off     = bump_alloc(&cur, hs * 4u, 128u);
    L.router_f32_off      = bump_alloc(&cur, n_exp * hs * 4u, 128u);
    L.router_bias_f32_off = bump_alloc(&cur, n_exp * 4u, 128u);
    L.shexp_gate_qs_off   = bump_alloc(&cur, shexp_inter * (hs >> 1), 128u);
    L.shexp_gate_sc_off   = bump_alloc(&cur, shexp_inter * (hs >> 5) * 2u, 128u);
    L.shexp_up_qs_off     = bump_alloc(&cur, shexp_inter * (hs >> 1), 128u);
    L.shexp_up_sc_off     = bump_alloc(&cur, shexp_inter * (hs >> 5) * 2u, 128u);
    L.shexp_down_qs_off   = bump_alloc(&cur, hs * (shexp_inter >> 1), 128u);
    L.shexp_down_sc_off   = bump_alloc(&cur, hs * (shexp_inter >> 5) * 2u, 128u);

    uint32_t st_cur = 0u;
    uint32_t kv_one_bytes = (kv_flag == Q4_LAYER_FLAG_KV_Q8)
        ? (uint32_t)(kv_q8_scale_offset(n_kv, kv_cap, hd) + (size_t)n_kv * kv_cap * (hd >> 5) * 2u)
        : (kv_flag == Q4_LAYER_FLAG_KV_FP16 ? (n_kv * kv_cap * hd * 2u) : (n_kv * kv_cap * hd * 4u));
    L.kv_k_off = bump_alloc(&st_cur, kv_one_bytes, 128u);
    L.kv_v_off = bump_alloc(&st_cur, kv_one_bytes, 128u);
    size_t slab_bytes = cur;
    size_t state_bytes = st_cur;

    uint8_t *slab = (uint8_t *)xalloc_low32(slab_bytes);
    uint8_t *st_init = (uint8_t *)xalloc_low32(state_bytes);
    uint8_t *st_ref = (uint8_t *)xalloc_low32(state_bytes);
    uint8_t *st_got = (uint8_t *)xalloc_low32(state_bytes);
    L.slab_dsp_va = (uint32_t)(uintptr_t)slab;

    fill_f32((float *)(slab + L.hc_attn_norm_off), hs, 0.7f, 1.3f);
    fill_q4(slab + L.q_qs_off, (uint16_t *)(slab + L.q_sc_off), q_dim, hs, 0.003f, 0.015f);
    fill_q4(slab + L.k_qs_off, (uint16_t *)(slab + L.k_sc_off), kv_dim, hs, 0.003f, 0.015f);
    fill_q4(slab + L.v_qs_off, (uint16_t *)(slab + L.v_sc_off), kv_dim, hs, 0.003f, 0.015f);
    fill_q4(slab + L.o_qs_off, (uint16_t *)(slab + L.o_sc_off), hs, q_dim, 0.003f, 0.012f);
    fill_f32((float *)(slab + L.hc_ffn_norm_off), hs, 0.7f, 1.3f);
    fill_f32((float *)(slab + L.router_f32_off), (size_t)n_exp * hs, -0.05f, 0.05f);
    fill_f32((float *)(slab + L.router_bias_f32_off), n_exp, -0.1f, 0.1f);
    fill_q4(slab + L.shexp_gate_qs_off, (uint16_t *)(slab + L.shexp_gate_sc_off), shexp_inter, hs, 0.003f, 0.015f);
    fill_q4(slab + L.shexp_up_qs_off, (uint16_t *)(slab + L.shexp_up_sc_off), shexp_inter, hs, 0.003f, 0.015f);
    fill_q4(slab + L.shexp_down_qs_off, (uint16_t *)(slab + L.shexp_down_sc_off), hs, shexp_inter, 0.003f, 0.015f);

    float h_init[2048];
    fill_f32(h_init, hc_hs, -0.5f, 0.5f);

    trunk_snap_t ref[4], got[4];
    run_trunk_snapshot(&L, h_init, hc_hs, st_init, st_ref, state_bytes, 4u, 0u, 0u, ref);
    run_trunk_snapshot(&L, h_init, hc_hs, st_init, st_got, state_bytes, 4u, 1u, 0u, got);
    char label[64];
    snprintf(label, sizeof(label), "minicpm5_%s_l2", kv_name);
    compare_trunk_runs(label, ref, st_ref, got, st_got, hc_hs, hs, state_bytes, 4u);

    if (has_udma) {
        run_trunk_snapshot(&L, h_init, hc_hs, st_init, st_got, state_bytes, 4u, 1u, 1u, got);
        snprintf(label, sizeof(label), "minicpm5_%s_udma", kv_name);
        compare_trunk_runs(label, ref, st_ref, got, st_got, hc_hs, hs, state_bytes, 4u);
    }

    xfree_low32(slab, slab_bytes);
    xfree_low32(st_init, state_bytes);
    xfree_low32(st_ref, state_bytes);
    xfree_low32(st_got, state_bytes);
    printf("PASS --minicpm5-%s (udma=%u): 0 differing bits across 4 tokens + KV\n", kv_name, has_udma);
}

static void test_step_link_when_yielded(void) {
    op_shutdown();
    if (g_ctx.initialized != 0) {
        fprintf(stderr, "FAIL step_link_yielded: expected g_ctx.initialized == 0\n");
        exit(1);
    }
    step_link_t *m = (step_link_t *)xalloc_low32(sizeof(step_link_t));
    step_link_serve_arg_t arg = { m, -777 };
    pthread_t th;
    if (pthread_create(&th, NULL, step_link_serve_thread, &arg) != 0) {
        fprintf(stderr, "FAIL step_link_yielded: pthread_create failed\n");
        exit(1);
    }

    m->method = 0u;
    m->n_sync = 0u;
    __atomic_store_n(&m->cmd_seq, 1u, __ATOMIC_RELEASE);
    while (__atomic_load_n(&m->done_seq, __ATOMIC_ACQUIRE) != 1u) {}
    if (m->rc != -99) {
        fprintf(stderr, "FAIL step_link_yielded: probe rc=%d expected -99\n", m->rc);
        exit(1);
    }

    m->method = 9u;
    m->n_sync = 0u;
    __atomic_store_n(&m->cmd_seq, 2u, __ATOMIC_RELEASE);
    while (__atomic_load_n(&m->done_seq, __ATOMIC_ACQUIRE) != 2u) {}
    if (m->rc != -1) {
        fprintf(stderr, "FAIL step_link_yielded: uninit method 9 rc=%d expected -1\n", m->rc);
        exit(1);
    }

    m->method = STEP_LINK_STOP;
    m->n_sync = 0u;
    __atomic_store_n(&m->cmd_seq, 3u, __ATOMIC_RELEASE);
    pthread_join(th, NULL);
    if (arg.rc != 0 || m->rc != 0 || m->done_seq != 3u) {
        fprintf(stderr, "FAIL step_link_yielded: stop invoke_rc=%d m.rc=%d done=%u\n", arg.rc, m->rc, m->done_seq);
        exit(1);
    }
    xfree_low32(m, sizeof(step_link_t));
    printf("PASS --step-link-yielded: method=27 probe(-99), guard(-1), stop(0) while g_ctx.initialized==0\n");
}

int main(void) {
#ifdef AEGON_HOST_UDMA_EMU
    const uint32_t has_udma = 1u;
#else
    const uint32_t has_udma = 0u;
#endif
    dsp_init_host(has_udma);
    test_q4s_blk64();
    test_qwen4_deltanet(has_udma);
    test_qwen4_fullattn(Q4_LAYER_FLAG_KV_FP16, "f16", has_udma);
    test_qwen4_fullattn(Q4_LAYER_FLAG_KV_Q8, "q8", has_udma);
    test_minicpm5_fullattn(Q4_LAYER_FLAG_KV_FP16, "f16", has_udma);
    test_minicpm5_fullattn(Q4_LAYER_FLAG_KV_Q8, "q8", has_udma);
    test_step_link_when_yielded();
    printf("ALL PASS (udma_emu=%u)\n", has_udma);
    return 0;
}
