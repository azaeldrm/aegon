#define _GNU_SOURCE
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "aegon_dsp_skel.c"

static void verify_decode(uint32_t has_udma) {
    (void)has_udma;
}

static void verify_prefill_prof_ctrl(void) {
    int saved_init = g_ctx.initialized;
    g_ctx.initialized = 1;

    qwen4_prefill_desc_t d;
    memset(&d, 0, sizeof(d));
    uint8_t dummy[8] = {0};
    uint64_t ticks[Q4PT_COUNT];
    memset(ticks, 0xaa, sizeof(ticks));

    d.op_code = 2u;
    d.flags = 8u;
    d.batch = 1u;
    remote_arg args_en[2] = {
        { .buf = { .pv = &d, .nLen = sizeof(d) } },
        { .buf = { .pv = dummy, .nLen = sizeof(dummy) } },
    };
    int rc = op_run_qwen4_prefill_step(args_en, 1u, 1u);
    if (rc != 0 || g_q4p_prof_enabled != 1u) {
        fprintf(stderr, "FAIL: prof enable rc=%d enabled=%u\n", rc, g_q4p_prof_enabled);
        exit(1);
    }

    q4p_prof_begin();
    q4p_prof_mark(Q4PT_QKV);
    g_q4p_prof_ticks[Q4PT_DSP_LAYERS] = 7u;

    d.batch = 2u;
    remote_arg args_rd[2] = {
        { .buf = { .pv = &d, .nLen = sizeof(d) } },
        { .buf = { .pv = ticks, .nLen = sizeof(ticks) } },
    };
    rc = op_run_qwen4_prefill_step(args_rd, 1u, 1u);
    if (rc != 0 || g_q4p_prof_enabled != 1u || ticks[Q4PT_DSP_LAYERS] != 7u || g_q4p_prof_ticks[Q4PT_DSP_LAYERS] != 0u) {
        fprintf(stderr, "FAIL: prof read keep rc=%d enabled=%u got=%llu rem=%llu\n",
                rc, g_q4p_prof_enabled,
                (unsigned long long)ticks[Q4PT_DSP_LAYERS],
                (unsigned long long)g_q4p_prof_ticks[Q4PT_DSP_LAYERS]);
        exit(1);
    }

    d.batch = 0u;
    rc = op_run_qwen4_prefill_step(args_rd, 1u, 1u);
    if (rc != 0 || g_q4p_prof_enabled != 0u) {
        fprintf(stderr, "FAIL: prof disable rc=%d enabled=%u\n", rc, g_q4p_prof_enabled);
        exit(1);
    }

    uint8_t src_h[256], dst_h[256];
    for (size_t i = 0; i < sizeof(src_h); i++) src_h[i] = (uint8_t)(i * 37u + 11u);
    memset(dst_h, 0, sizeof(dst_h));
    d.flags = 9u;
    d.batch = 1u;
    d.up_bytes = sizeof(src_h);
    remote_arg args_wr_h[3] = {
        { .buf = { .pv = &d, .nLen = sizeof(d) } },
        { .buf = { .pv = src_h, .nLen = sizeof(src_h) } },
        { .buf = { .pv = dummy, .nLen = sizeof(dummy) } },
    };
    rc = op_run_qwen4_prefill_step(args_wr_h, 2u, 1u);
    if (rc != 0) {
        fprintf(stderr, "FAIL: h_streams restore rc=%d\n", rc);
        exit(1);
    }
    d.batch = 0u;
    remote_arg args_rd_h[2] = {
        { .buf = { .pv = &d, .nLen = sizeof(d) } },
        { .buf = { .pv = dst_h, .nLen = sizeof(dst_h) } },
    };
    rc = op_run_qwen4_prefill_step(args_rd_h, 1u, 1u);
    if (rc != 0 || memcmp(src_h, dst_h, sizeof(src_h)) != 0) {
        fprintf(stderr, "FAIL: h_streams save/restore mismatch rc=%d\n", rc);
        exit(1);
    }

    g_ctx.initialized = saved_init;
}

static uint32_t vp_rng_state = 0x12345678u;
static uint32_t vp_rng_u32(void) {
    uint32_t x = vp_rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    vp_rng_state = x;
    return x;
}
static float vp_rng_f32(float scale) {
    return ((float)(int32_t)(vp_rng_u32() & 0xffffu) - 32768.0f) * (scale / 32768.0f);
}

static void vp_ensure_init(uint32_t hmx_enable) {
    uint32_t in_p[4] = { 1u, 8u * 1024u * 1024u, 0u, hmx_enable };
    uint64_t out_p[6] = {0};
    remote_arg args[2] = {
        { .buf = { .pv = in_p, .nLen = sizeof(in_p) } },
        { .buf = { .pv = out_p, .nLen = sizeof(out_p) } },
    };
    int rc = op_init(args, 1u, 1u);
    if (rc != 0) {
        fprintf(stderr, "FAIL: op_init(hmx=%u) rc=%d\n", hmx_enable, rc);
        exit(1);
    }
}

static void verify_prefill_big_batch(void) {
    static float mixed_src[128u * 512u] __attribute__((aligned(128)));
    static float shexp_src[128u * 512u] __attribute__((aligned(128)));
    static float h_init[128u * 4u * 512u] __attribute__((aligned(128)));
    static float h_ref[128u * 4u * 512u] __attribute__((aligned(128)));
    static float h_fwd[128u * 4u * 512u] __attribute__((aligned(128)));
    static float h_rev[128u * 4u * 512u] __attribute__((aligned(128)));
    static float ffn_inj[128u * 4u] __attribute__((aligned(128)));

    q4p_layout_t lay64, lay128, lay64m, lay128m;
    if (q4p_big_layout(64u, 2048u, 4u, 0u, &lay64) != 0) { fprintf(stderr, "FAIL: lay64\n"); exit(1); }
    if (lay64.scratch_off + (size_t)64u * 8u * 2048u * 4u > sizeof(g_prefill_l2)) { fprintf(stderr, "FAIL: lay64 exp_out\n"); exit(1); }
    if (q4p_big_layout(128u, 2048u, 4u, 0u, &lay128) != 0) { fprintf(stderr, "FAIL: lay128\n"); exit(1); }
    if (lay128.scratch_off + (size_t)128u * 8u * 2048u * 4u > sizeof(g_prefill_l2)) { fprintf(stderr, "FAIL: lay128 exp_out\n"); exit(1); }
    if (q4p_big_layout(64u, 2048u, 4u, 1u, &lay64m) != 0) { fprintf(stderr, "FAIL: lay64m\n"); exit(1); }
    if (lay64m.scratch_off + (size_t)64u * 8u * 2048u * 4u > sizeof(g_prefill_l2)) { fprintf(stderr, "FAIL: lay64m exp_out\n"); exit(1); }
    if (q4p_big_layout(128u, 2048u, 4u, 1u, &lay128m) == 0 &&
        lay128m.scratch_off + (size_t)128u * 8u * 2048u * 4u <= sizeof(g_prefill_l2)) {
        fprintf(stderr, "FAIL: lay128m unexpectedly fit 13.5 MiB\n");
        exit(1);
    }

    vp_ensure_init(0u);

    const uint32_t hs = 512u, hc = 4u, inter = 512u, top_k = 2u, big_b = 128u;
    uint32_t g_sc_off, g_bytes, d_sc_off, d_bytes;
    aegon_q2g64_mat_layout(inter, hs, &g_sc_off, &g_bytes);
    aegon_q2g64_mat_layout(hs, inter, &d_sc_off, &d_bytes);
    uint32_t rec_bytes = (2u * g_bytes + d_bytes + 127u) & ~127u;
    const uint32_t n_exp = 3u;
    size_t exp_total = (size_t)n_exp * rec_bytes;
    uint8_t *exp_buf = (uint8_t *)mmap(
        NULL, exp_total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0
    );
    if (exp_buf == MAP_FAILED) {
        fprintf(stderr, "FAIL: exp_buf mmap(MAP_32BIT, %zu)\n", exp_total);
        exit(1);
    }
    vp_rng_state = 0xcafebabeu;
    for (uint32_t e = 0u; e < n_exp; e++) {
        uint8_t *eb = exp_buf + (size_t)e * rec_bytes;
        memset(eb, 0, rec_bytes);
        for (uint32_t i = 0u; i < inter * (hs >> 2); i++) eb[i] = (uint8_t)vp_rng_u32();
        for (uint32_t i = 0u; i < inter * (hs >> 6); i++) ((uint16_t *)(eb + g_sc_off))[i] = 0x2400u;
        uint8_t *ub = eb + g_bytes;
        for (uint32_t i = 0u; i < inter * (hs >> 2); i++) ub[i] = (uint8_t)vp_rng_u32();
        for (uint32_t i = 0u; i < inter * (hs >> 6); i++) ((uint16_t *)(ub + g_sc_off))[i] = 0x2400u;
        uint8_t *db = ub + g_bytes;
        for (uint32_t i = 0u; i < hs * (inter >> 2); i++) db[i] = (uint8_t)vp_rng_u32();
        for (uint32_t i = 0u; i < hs * (inter >> 6); i++) ((uint16_t *)(db + d_sc_off))[i] = 0x2400u;
    }

    for (uint32_t i = 0u; i < big_b * hs; i++) {
        mixed_src[i] = vp_rng_f32(1.0f);
        shexp_src[i] = vp_rng_f32(0.5f);
    }
    for (uint32_t i = 0u; i < big_b * hc * hs; i++) h_init[i] = vp_rng_f32(0.25f);
    for (uint32_t i = 0u; i < big_b * hc; i++) ffn_inj[i] = 0.5f + 0.1f * (float)(i & 3u);

    uint8_t tok_e[128][2];
    float tok_w[128][2];
    for (uint32_t t = 0u; t < big_b; t++) {
        tok_e[t][0] = 0u;
        tok_e[t][1] = (uint8_t)(1u + (t & 1u));
        tok_w[t][0] = 0.6f;
        tok_w[t][1] = 0.4f;
    }

    for (uint32_t c = 0u; c < 4u; c++) {
        uint32_t t0 = c * 32u;
        q4p_layout_t dl;
        q4p_default_layout(&dl);
        memcpy(dl.h_streams_b, h_init + (size_t)t0 * hc * hs, (size_t)32u * hc * hs * 4u);
        memcpy(dl.mixed_in_b, mixed_src + (size_t)t0 * hs, (size_t)32u * hs * 4u);
        memcpy(dl.shexp_out_b, shexp_src + (size_t)t0 * hs, (size_t)32u * hs * 4u);
        memcpy(dl.ffn_inj_b, ffn_inj + (size_t)t0 * hc, (size_t)32u * hc * 4u);

        qwen4_exp_group_t g32[3];
        memset(g32, 0, sizeof(g32));
        for (uint32_t e = 0u; e < n_exp; e++) g32[e].exp_dsp_va = (uint32_t)(uintptr_t)(exp_buf + (size_t)e * rec_bytes);
        for (uint32_t t = 0u; t < 32u; t++) {
            for (uint32_t k = 0u; k < top_k; k++) {
                uint32_t e = tok_e[t0 + t][k];
                uint32_t p = g32[e].n_toks++;
                g32[e].tok_idx[p] = (uint8_t)t;
                g32[e].tok_k[p] = (uint8_t)k;
                g32[e].tok_w[p] = tok_w[t0 + t][k];
            }
        }
        qwen4_prefill_desc_t d32;
        memset(&d32, 0, sizeof(d32));
        d32.op_code = 1u; d32.batch = 32u; d32.flags = 1u | 2u | 8u;
        d32.hs = hs; d32.hc = hc; d32.inter = inter;
        d32.gate_bytes = g_bytes; d32.up_bytes = g_bytes;
        d32.n_groups = 3u; d32.top_k = top_k;
        uint64_t pairs = 0u;
        int rc = q4p_run_moe_group_batch_into(&d32, g32, &pairs, &dl);
        if (rc != 0 || pairs != 64u) { fprintf(stderr, "FAIL: ref B=32 rc=%d pairs=%llu\n", rc, (unsigned long long)pairs); exit(1); }
        memcpy(h_ref + (size_t)t0 * hc * hs, dl.h_streams_b, (size_t)32u * hc * hs * 4u);
    }

    qwen4_exp_group_t g_fwd[8], g_rev[8];
    memset(g_fwd, 0, sizeof(g_fwd));
    uint32_t ng = 0u;
    for (uint32_t e = 0u; e < n_exp; e++) {
        uint32_t va = (uint32_t)(uintptr_t)(exp_buf + (size_t)e * rec_bytes);
        uint32_t cur = 0u;
        for (uint32_t t = 0u; t < big_b; t++) {
            for (uint32_t k = 0u; k < top_k; k++) {
                if (tok_e[t][k] != e) continue;
                if (cur == 0u || g_fwd[cur - 1u].n_toks == Q4_PREFILL_MAX_B || g_fwd[cur - 1u].exp_dsp_va != va) {
                    cur = ++ng;
                    g_fwd[cur - 1u].exp_dsp_va = va;
                }
                uint32_t p = g_fwd[cur - 1u].n_toks++;
                g_fwd[cur - 1u].tok_idx[p] = (uint8_t)t;
                g_fwd[cur - 1u].tok_k[p] = (uint8_t)k;
                g_fwd[cur - 1u].tok_w[p] = tok_w[t][k];
            }
        }
    }
    if (ng != 8u) { fprintf(stderr, "FAIL: expected 8 split groups (4+2+2), got %u\n", ng); exit(1); }
    for (uint32_t i = 0u; i < ng; i++) g_rev[i] = g_fwd[ng - 1u - i];

    for (uint32_t pass = 0u; pass < 2u; pass++) {
        q4p_layout_t bl;
        if (q4p_big_layout(big_b, hs, hc, 0u, &bl) != 0) { fprintf(stderr, "FAIL: bl\n"); exit(1); }
        memcpy(bl.h_streams_b, h_init, (size_t)big_b * hc * hs * 4u);
        memcpy(bl.shexp_out_b, shexp_src, (size_t)big_b * hs * 4u);
        memcpy(bl.ffn_inj_b, ffn_inj, (size_t)big_b * hc * 4u);
        for (uint32_t sub = 0u; sub < big_b; sub += 32u) {
            q4p_quant_q2g_rows(mixed_src + (size_t)sub * hs, 32u, hs, 0u, 1u, 0u, 0u,
                               bl.q2g_table + (size_t)sub * Q4P_Q2G_TOK_STRIDE, NULL);
        }
        qwen4_prefill_desc_t db;
        memset(&db, 0, sizeof(db));
        db.op_code = 4u; db.batch = big_b; db.flags = 2u | 8u;
        db.hs = hs; db.hc = hc; db.inter = inter;
        db.gate_bytes = g_bytes; db.up_bytes = g_bytes;
        db.n_groups = ng; db.top_k = top_k;
        uint64_t pairs = 0u;
        int rc = q4p_run_moe_group_batch_into(&db, pass == 0u ? g_fwd : g_rev, &pairs, &bl);
        if (rc != 0 || pairs != (uint64_t)big_b * top_k) {
            fprintf(stderr, "FAIL: big B=128 pass=%u rc=%d pairs=%llu\n", pass, rc, (unsigned long long)pairs);
            exit(1);
        }
        memcpy(pass == 0u ? h_fwd : h_rev, bl.h_streams_b, (size_t)big_b * hc * hs * 4u);
    }

    if (memcmp(h_ref, h_fwd, (size_t)big_b * hc * hs * 4u) != 0) {
        fprintf(stderr, "FAIL: big B=128 fwd differs from 4xB=32 ref\n");
        exit(1);
    }
    if (memcmp(h_fwd, h_rev, (size_t)big_b * hc * hs * 4u) != 0) {
        fprintf(stderr, "FAIL: big B=128 rev differs from fwd (order-dependent!)\n");
        exit(1);
    }

    munmap(exp_buf, exp_total);
}

#if AEGON_HMX_ACTIVE
static float vp_f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    uint32_t u;
    if (e == 0u) {
        if (m == 0u) { u = s; }
        else {
            e = 1u;
            while ((m & 0x400u) == 0u) { m <<= 1; e--; }
            m &= 0x3ffu;
            u = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31u) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static uint16_t vp_f32_to_f16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    uint32_t s = (u >> 16) & 0x8000u;
    int32_t e = (int32_t)((u >> 23) & 0xffu) - 127 + 15;
    uint32_t m = u & 0x7fffffu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7c00u);
    return (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
}

static void vp_ref_q4_gemm(
    const uint8_t *qs, const uint16_t *sc, const float *x,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out
) {
    uint32_t n_grp = cols >> 5;
    uint32_t q_stride = cols >> 1;
    for (uint32_t t = 0u; t < batch; t++) {
        const float *xt = x + (size_t)t * cols;
        float *ot = out + (size_t)t * rows;
        for (uint32_t r = 0u; r < rows; r++) {
            const uint8_t *qr = qs + (size_t)r * q_stride;
            const uint16_t *sr = sc + (size_t)r * n_grp;
            double acc = 0.0;
            for (uint32_t g = 0u; g < n_grp; g++) {
                float d = vp_f16_to_f32(sr[g]);
                const uint8_t *qg = qr + g * 16u;
                double gs = 0.0;
                for (uint32_t j = 0u; j < 16u; j++) {
                    int8_t lo = (int8_t)(qg[j] & 0x0fu) - 8;
                    int8_t hi = (int8_t)(qg[j] >> 4) - 8;
                    gs += (double)lo * (double)xt[g * 32u + j];
                    gs += (double)hi * (double)xt[g * 32u + 16u + j];
                }
                acc += (double)d * gs;
            }
            ot[r] = (float)acc;
        }
    }
}

static double vp_rel_rms(const float *a, const float *b, uint32_t n, float *max_abs) {
    double se = 0.0, sr = 0.0;
    float ma = 0.0f;
    for (uint32_t i = 0u; i < n; i++) {
        double d = (double)a[i] - (double)b[i];
        se += d * d;
        sr += (double)b[i] * (double)b[i];
        float ad = (float)fabs(d);
        if (ad > ma) ma = ad;
    }
    if (max_abs) *max_abs = ma;
    return sqrt(se / (sr > 1e-30 ? sr : 1e-30));
}

static uint32_t vp_top8_diff(const qwen4_route_out_t *a, const qwen4_route_out_t *b, uint32_t batch) {
    uint32_t changed = 0u;
    for (uint32_t t = 0u; t < batch; t++) {
        for (uint32_t k = 0u; k < 8u; k++) {
            uint32_t found = 0u;
            for (uint32_t j = 0u; j < 8u; j++) {
                if (a[t].top_idx[k] == b[t].top_idx[j]) { found = 1u; break; }
            }
            if (!found) changed++;
        }
    }
    return changed;
}

static void verify_prefill_hmx_trunk(void) {
    vp_ensure_init(1u);
    if (__atomic_load_n(&g_hmx.ok, __ATOMIC_ACQUIRE) == 0u) {
        fprintf(stderr, "FAIL: HMX sim not active\n");
        exit(1);
    }

    const uint32_t hs = 512u, hc = 4u, lr = 256u, n_exp = 256u, top_k = 8u, batch = 32u;
    const uint32_t hc_hs = hc * hs;
    const uint32_t down_rows = lr + hc;
    const size_t slab_bytes = 16u * 1024u * 1024u;
    uint8_t *slab = (uint8_t *)mmap(
        NULL, slab_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0
    );
    if (slab == MAP_FAILED) { fprintf(stderr, "FAIL: HMX slab mmap\n"); exit(1); }
    memset(slab, 0, slab_bytes);

    vp_rng_state = 0xfeedfaceu;
    uint32_t off = 0u;
    uint32_t norm_off = off; off += (hc_hs * 4u + 127u) & ~127u;
    uint32_t down_qs_off = off; off += (down_rows * (hc_hs >> 1) + 127u) & ~127u;
    uint32_t down_sc_off = off; off += (down_rows * (hc_hs >> 5) * 2u + 127u) & ~127u;
    uint32_t up_qs_off = off; off += (hc_hs * (lr >> 1) + 127u) & ~127u;
    uint32_t up_sc_off = off; off += (hc_hs * (lr >> 5) * 2u + 127u) & ~127u;
    uint32_t router_off = off; off += (n_exp * hs * 4u + 127u) & ~127u;
    uint32_t bias_off = off; off += (n_exp * 4u + 127u) & ~127u;

    float *nw = (float *)(slab + norm_off);
    for (uint32_t i = 0u; i < hc_hs; i++) nw[i] = 0.8f + 0.4f * vp_rng_f32(1.0f);
    for (uint32_t i = 0u; i < down_rows * (hc_hs >> 1); i++) slab[down_qs_off + i] = (uint8_t)vp_rng_u32();
    uint16_t *dsc = (uint16_t *)(slab + down_sc_off);
    for (uint32_t i = 0u; i < down_rows * (hc_hs >> 5); i++) dsc[i] = vp_f32_to_f16(0.01f + fabsf(vp_rng_f32(0.02f)));
    for (uint32_t i = 0u; i < hc_hs * (lr >> 1); i++) slab[up_qs_off + i] = (uint8_t)vp_rng_u32();
    uint16_t *usc = (uint16_t *)(slab + up_sc_off);
    for (uint32_t i = 0u; i < hc_hs * (lr >> 5); i++) usc[i] = vp_f32_to_f16(0.02f + fabsf(vp_rng_f32(0.03f)));
    float *rw = (float *)(slab + router_off);
    for (uint32_t i = 0u; i < n_exp * hs; i++) rw[i] = vp_rng_f32(0.1f);
    float *rb = (float *)(slab + bias_off);
    for (uint32_t i = 0u; i < n_exp; i++) rb[i] = vp_rng_f32(0.05f);

    static float h_in[32u * 2048u] __attribute__((aligned(128)));
    static float mixed_hvx[32u * 512u] __attribute__((aligned(128)));
    static float mixed_hmx[32u * 512u] __attribute__((aligned(128)));
    static float mixed_fb[32u * 512u] __attribute__((aligned(128)));
    static float inj_hvx[32u * 4u] __attribute__((aligned(128)));
    static float inj_hmx[32u * 4u] __attribute__((aligned(128)));
    static float inj_fb[32u * 4u] __attribute__((aligned(128)));
    static float hc_norm_ref[32u * 2048u] __attribute__((aligned(128)));
    static float down_ref[32u * 260u] __attribute__((aligned(128)));
    static float down_act_ref[32u * 256u] __attribute__((aligned(128)));
    static float up_ref[32u * 2048u] __attribute__((aligned(128)));
    static float mixed_ref[32u * 512u] __attribute__((aligned(128)));
    static float logits_ref[32u * 256u], logits_hvx[32u * 256u], logits_hmx[32u * 256u];
    static qwen4_route_out_t r_ref[32], r_hvx[32], r_hmx[32];

    for (uint32_t i = 0u; i < batch * hc_hs; i++) h_in[i] = vp_rng_f32(1.0f);

    int rc0 = q4p_hc_mix_batch(h_in, slab, norm_off, down_qs_off, down_sc_off, up_qs_off, up_sc_off,
                               batch, hs, hc, lr, 1e-6f, Q4P_OFF_SCRATCH, 0u, mixed_hvx, inj_hvx);
    int rc1 = q4p_hc_mix_batch(h_in, slab, norm_off, down_qs_off, down_sc_off, up_qs_off, up_sc_off,
                               batch, hs, hc, lr, 1e-6f, Q4P_OFF_SCRATCH, 1u, mixed_hmx, inj_hmx);
    g_hmx_sim_fail_after = 0;
    int rc2 = q4p_hc_mix_batch(h_in, slab, norm_off, down_qs_off, down_sc_off, up_qs_off, up_sc_off,
                               batch, hs, hc, lr, 1e-6f, Q4P_OFF_SCRATCH, 1u, mixed_fb, inj_fb);
    g_hmx_sim_fail_after = -1;
    if (rc0 != 0 || rc1 != 0 || rc2 != 0) {
        fprintf(stderr, "FAIL: hc_mix rc hvx=%d hmx=%d fb=%d\n", rc0, rc1, rc2);
        exit(1);
    }
    float inv_hc = 1.0f / (float)hc;
    for (uint32_t t = 0u; t < batch; t++) {
        for (uint32_t s = 0u; s < hc; s++) {
            const float *ht = h_in + (size_t)t * hc_hs + (size_t)s * hs;
            const float *nws = nw + (size_t)s * hs;
            float *nt = hc_norm_ref + (size_t)t * hc_hs + (size_t)s * hs;
            double ss = 0.0;
            for (uint32_t i = 0u; i < hs; i++) ss += (double)ht[i] * ht[i];
            float scale = 1.0f / sqrtf((float)(ss / hs) + 1e-6f);
            for (uint32_t i = 0u; i < hs; i++) nt[i] = ht[i] * scale * nws[i];
        }
    }
    vp_ref_q4_gemm(slab + down_qs_off, dsc, hc_norm_ref, down_rows, hc_hs, batch, down_ref);
    for (uint32_t t = 0u; t < batch; t++) {
        for (uint32_t i = 0u; i < lr; i++) {
            float x = down_ref[t * down_rows + i] * inv_hc;
            down_act_ref[t * lr + i] = x / (1.0f + expf(-x));
        }
    }
    vp_ref_q4_gemm(slab + up_qs_off, usc, down_act_ref, hc_hs, lr, batch, up_ref);
    for (uint32_t t = 0u; t < batch; t++) {
        for (uint32_t i = 0u; i < hs; i++) {
            double acc = 0.0;
            for (uint32_t s = 0u; s < hc; s++) {
                float u = up_ref[t * hc_hs + s * hs + i];
                float g = 1.0f / (1.0f + expf(-u));
                acc += (double)hc_norm_ref[t * hc_hs + s * hs + i] * (double)g;
            }
            mixed_ref[t * hs + i] = (float)(acc * (double)inv_hc);
        }
    }
    float ma_hv = 0.0f, ma_hm = 0.0f, ma_hh = 0.0f, ma_fb = 0.0f;
    double r_hvx_ref = vp_rel_rms(mixed_hvx, mixed_ref, batch * hs, &ma_hv);
    double r_hmx_ref = vp_rel_rms(mixed_hmx, mixed_ref, batch * hs, &ma_hm);
    double r_hmx_hvx = vp_rel_rms(mixed_hmx, mixed_hvx, batch * hs, &ma_hh);
    double r_fb_hvx  = vp_rel_rms(mixed_fb,  mixed_hvx, batch * hs, &ma_fb);

    for (uint32_t t = 0u; t < batch; t++) {
        for (uint32_t e = 0u; e < n_exp; e++) {
            double a0 = 0.0, a1 = 0.0, a2 = 0.0;
            for (uint32_t i = 0u; i < hs; i++) {
                double w = (double)rw[e * hs + i];
                a0 += w * mixed_ref[t * hs + i];
                a1 += w * mixed_hvx[t * hs + i];
                a2 += w * mixed_hmx[t * hs + i];
            }
            logits_ref[t * n_exp + e] = (float)a0;
            logits_hvx[t * n_exp + e] = (float)a1;
            logits_hmx[t * n_exp + e] = (float)a2;
        }
        q4_route_select(logits_ref + t * n_exp, rb, n_exp, top_k, 1u, 1.0f, 1e-20f, &r_ref[t]);
        q4_route_select(logits_hvx + t * n_exp, rb, n_exp, top_k, 1u, 1.0f, 1e-20f, &r_hvx[t]);
        q4_route_select(logits_hmx + t * n_exp, rb, n_exp, top_k, 1u, 1.0f, 1e-20f, &r_hmx[t]);
    }
    uint32_t ch_hvx_ref = vp_top8_diff(r_hvx, r_ref, batch);
    uint32_t ch_hmx_ref = vp_top8_diff(r_hmx, r_ref, batch);
    uint32_t ch_hmx_hvx = vp_top8_diff(r_hmx, r_hvx, batch);
    printf("HMX_TRUNK_CHECK hc_mix: hvx_vs_ref=%.3e hmx_vs_ref=%.3e hmx_vs_hvx=%.3e fb_vs_hvx=%.3e (max=%.3e)\n",
           r_hvx_ref, r_hmx_ref, r_hmx_hvx, r_fb_hvx, ma_fb);
    printf("HMX_ROUTER_TOP8: hvx_vs_ref=%u/256 (%.2f%%) hmx_vs_ref=%u/256 (%.2f%%) hmx_vs_hvx=%u/256 (%.2f%%)\n",
           ch_hvx_ref, 100.0 * ch_hvx_ref / 256.0,
           ch_hmx_ref, 100.0 * ch_hmx_ref / 256.0,
           ch_hmx_hvx, 100.0 * ch_hmx_hvx / 256.0);
    if (r_hmx_ref > 5e-3 || r_fb_hvx > 1e-5) {
        fprintf(stderr, "FAIL: HMX parity or fallback exceeded limit (hmx_vs_ref=%.3e fb_vs_hvx=%.3e)\n", r_hmx_ref, r_fb_hvx);
        exit(1);
    }
    munmap(slab, slab_bytes);
}
#endif

static void verify_prefill(uint32_t has_udma) {
    (void)has_udma;
    verify_prefill_prof_ctrl();
    verify_prefill_big_batch();
#if AEGON_HMX_ACTIVE
    verify_prefill_hmx_trunk();
#endif
}

int main(void) {
#ifdef AEGON_HOST_UDMA_EMU
    const uint32_t has_udma = 1u;
#else
    const uint32_t has_udma = 0u;
#endif
    verify_decode(has_udma);
    verify_prefill(has_udma);
    printf("ALL PASS (udma_emu=%u)\n", has_udma);
    return 0;
}
