#define _GNU_SOURCE
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "aegon_dsp_skel.c"

#define MAKE_SCALAR(method, n_in, n_out) \
    ((((uint32_t)(method) & 0x1fu) << 24) | (((uint32_t)(n_in) & 0xffu) << 16) | (((uint32_t)(n_out) & 0xffu) << 8))

static uint64_t g_dec_rng = 0xd1b54a32d192ed03ULL;

static uint64_t dec_rng_next(void) {
    uint64_t x = g_dec_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_dec_rng = x;
    return x * 2685821657736338717ULL;
}

static float dec_rng_f32(float lo, float hi) {
    uint32_t r = (uint32_t)(dec_rng_next() >> 40);
    return lo + (hi - lo) * ((float)r * (1.0f / 16777216.0f));
}

static void dec_fill_f32(float *p, size_t n, float lo, float hi) {
    for (size_t i = 0; i < n; i++) p[i] = dec_rng_f32(lo, hi);
}

static void dec_fill_q4(uint8_t *qs, uint16_t *sc, uint32_t rows, uint32_t cols, float sc_lo, float sc_hi) {
    size_t qb = (size_t)rows * (cols >> 1);
    size_t sn = (size_t)rows * (cols >> 5);
    for (size_t i = 0; i < qb; i++) qs[i] = (uint8_t)(dec_rng_next() & 0xffu);
    for (size_t i = 0; i < sn; i++) sc[i] = f32_to_f16_bits(dec_rng_f32(sc_lo, sc_hi));
}

static void *dec_xalloc_low32(size_t bytes) {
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

static void dec_xfree_low32(void *p, size_t bytes) {
    if (!p) return;
    size_t sz = (bytes + 4095u) & ~(size_t)4095u;
    if (sz == 0u) sz = 4096u;
    munmap(p, sz);
}

static void dec_dsp_init(uint32_t udma_mode) {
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
}

static uint32_t dec_argmax_temp0(const float *vals, uint32_t n) {
    uint32_t best_i = 0u;
    float best_v = -INFINITY;
    for (uint32_t i = 0u; i < n; i++) {
        if (vals[i] > best_v) {
            best_v = vals[i];
            best_i = i;
        }
    }
    return best_i;
}

static void dec_check_top2_edge_cases(void) {
    float vals[1024] __attribute__((aligned(128)));
    for (uint32_t i = 0u; i < 1024u; i++) vals[i] = -5.0f - (float)(i & 15u);

    vals[17] = 3.25f;
    vals[500] = 3.25f;
    vals[999] = 3.25f;
    aegon_top2_t t[4];
    for (uint32_t k = 0u; k < 4u; k++) {
        aegon_top2_init(&t[k]);
        aegon_top2_update_slice(&t[k], vals + k * 256u, k * 256u, 256u);
    }
    aegon_top2_t m = t[0];
    for (uint32_t k = 1u; k < 4u; k++) aegon_top2_merge(&m, &t[k]);
    if (m.flags != 0u || m.best_id != dec_argmax_temp0(vals, 1024u) || m.best_id != 17u) {
        fprintf(stderr, "FAIL top2 tie edge: flags=%u best_id=%u bits=0x%08x\n", m.flags, m.best_id, m.best_bits);
        exit(1);
    }

    for (uint32_t i = 0u; i < 1024u; i++) vals[i] = -10.0f;
    vals[300] = -0.0f;
    vals[700] = 0.0f;
    for (uint32_t k = 0u; k < 4u; k++) {
        aegon_top2_init(&t[k]);
        aegon_top2_update_slice(&t[k], vals + k * 256u, k * 256u, 256u);
    }
    m = t[0];
    for (uint32_t k = 1u; k < 4u; k++) aegon_top2_merge(&m, &t[k]);
    if (m.flags != 0u || m.best_id != dec_argmax_temp0(vals, 1024u) || m.best_id != 300u) {
        fprintf(stderr, "FAIL top2 signed zero tie: flags=%u best_id=%u\n", m.flags, m.best_id);
        exit(1);
    }

    vals[512] = NAN;
    aegon_top2_init(&t[0]);
    aegon_top2_update_slice(&t[0], vals, 0u, 1024u);
    if ((t[0].flags & 1u) == 0u) {
        fprintf(stderr, "FAIL top2 NaN did not set non-finite flag\n");
        exit(1);
    }

    vals[512] = INFINITY;
    aegon_top2_init(&t[0]);
    aegon_top2_update_slice(&t[0], vals, 0u, 1024u);
    if ((t[0].flags & 1u) == 0u) {
        fprintf(stderr, "FAIL top2 +inf did not set non-finite flag\n");
        exit(1);
    }

    vals[512] = -INFINITY;
    aegon_top2_init(&t[0]);
    aegon_top2_update_slice(&t[0], vals, 0u, 1024u);
    if ((t[0].flags & 1u) == 0u) {
        fprintf(stderr, "FAIL top2 -inf did not set non-finite flag\n");
        exit(1);
    }
    printf("PASS decode top2 edge cases (ties, signed-zero, NaN, +-inf)\n");
}

static void dec_check_lm_head_top2(uint32_t has_udma) {
    const uint32_t rows = 515u;
    const uint32_t cols_m3 = 2048u;
    const uint32_t q_bytes_m3 = rows * (cols_m3 >> 1);
    const uint32_t sc_off_m3 = q_bytes_m3;
    const uint32_t mat_bytes_m3 = sc_off_m3 + rows * (cols_m3 >> 5) * 2u;
    uint8_t *mat3 = (uint8_t *)dec_xalloc_low32(mat_bytes_m3);
    dec_fill_q4(mat3, (uint16_t *)(mat3 + sc_off_m3), rows, cols_m3, 0.005f, 0.05f);
    memcpy(mat3 + (size_t)410u * (cols_m3 >> 1), mat3 + (size_t)12u * (cols_m3 >> 1), cols_m3 >> 1);
    memcpy(mat3 + sc_off_m3 + (size_t)410u * (cols_m3 >> 5) * 2u, mat3 + sc_off_m3 + (size_t)12u * (cols_m3 >> 5) * 2u, (cols_m3 >> 5) * 2u);

    float *x3 = (float *)dec_xalloc_low32((size_t)cols_m3 * sizeof(float));
    float *y = (float *)dec_xalloc_low32((size_t)8u * rows * sizeof(float));
    aegon_top2_t top2[8];
    uint64_t stats[4];
    dec_fill_f32(x3, cols_m3, -1.0f, 1.0f);

    uint32_t dummy = 0u;
    uint32_t p3_full[8] = { rows, cols_m3, sc_off_m3, 1u, (uint32_t)(uintptr_t)mat3, has_udma ? 1u : 0u, 0u, 0u };
    uint32_t p3_top2[8] = { rows, cols_m3, sc_off_m3, 1u, (uint32_t)(uintptr_t)mat3, has_udma ? 1u : 0u, 0u, AEGON_GEMV_FLAG_TOP2 };
    remote_arg pra[5];
    pra[0].buf.pv = &dummy; pra[0].buf.nLen = 4u;
    pra[1].buf.pv = x3;     pra[1].buf.nLen = cols_m3 * sizeof(float);
    pra[2].buf.pv = p3_full; pra[2].buf.nLen = sizeof(p3_full);
    pra[3].buf.pv = y;      pra[3].buf.nLen = rows * sizeof(float);
    pra[4].buf.pv = stats;  pra[4].buf.nLen = sizeof(stats);
    if (aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(3u, 3u, 2u), pra) != 0) exit(2);

    pra[2].buf.pv = p3_top2;
    pra[3].buf.pv = &top2[0]; pra[3].buf.nLen = sizeof(aegon_top2_t);
    if (aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(3u, 3u, 2u), pra) != 0) exit(2);

    uint32_t ref_id = dec_argmax_temp0(y, rows);
    uint32_t ref_bits;
    memcpy(&ref_bits, &y[ref_id], 4u);
    if (top2[0].flags != 0u || top2[0].best_id != ref_id || top2[0].best_bits != ref_bits) {
        fprintf(stderr, "FAIL method3 top2: ref=(%u,0x%08x) got=(%u,0x%08x,flags=%u)\n",
            ref_id, ref_bits, top2[0].best_id, top2[0].best_bits, top2[0].flags);
        exit(1);
    }
    dec_xfree_low32(x3, (size_t)cols_m3 * sizeof(float));
    dec_xfree_low32(mat3, mat_bytes_m3);

    const uint32_t cols_m10 = 512u;
    const uint32_t sc_off_m10 = rows * (cols_m10 >> 1);
    const uint32_t mat_bytes_m10 = sc_off_m10 + rows * (cols_m10 >> 5) * 2u;
    uint8_t *mat10 = (uint8_t *)dec_xalloc_low32(mat_bytes_m10);
    dec_fill_q4(mat10, (uint16_t *)(mat10 + sc_off_m10), rows, cols_m10, 0.005f, 0.05f);
    memcpy(mat10 + (size_t)410u * (cols_m10 >> 1), mat10 + (size_t)12u * (cols_m10 >> 1), cols_m10 >> 1);
    memcpy(mat10 + sc_off_m10 + (size_t)410u * (cols_m10 >> 5) * 2u, mat10 + sc_off_m10 + (size_t)12u * (cols_m10 >> 5) * 2u, (cols_m10 >> 5) * 2u);
    float *x10 = (float *)dec_xalloc_low32((size_t)8u * cols_m10 * sizeof(float));
    dec_fill_f32(x10, (size_t)8u * cols_m10, -1.0f, 1.0f);

    const uint32_t batches[3] = { 1u, 4u, 8u };
    for (uint32_t bi = 0u; bi < 3u; bi++) {
        uint32_t b = batches[bi];
        uint32_t p10_full[8] = { rows, cols_m10, sc_off_m10, b, (uint32_t)(uintptr_t)mat10, has_udma ? 1u : 0u, 0u, 0u };
        uint32_t p10_top2[8] = { rows, cols_m10, sc_off_m10, b, (uint32_t)(uintptr_t)mat10, has_udma ? 1u : 0u, 0u, AEGON_GEMV_FLAG_TOP2 };
        pra[1].buf.pv = x10; pra[1].buf.nLen = (size_t)b * cols_m10 * sizeof(float);
        pra[2].buf.pv = p10_full; pra[2].buf.nLen = sizeof(p10_full);
        pra[3].buf.pv = y; pra[3].buf.nLen = (size_t)b * rows * sizeof(float);
        if (aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(10u, 3u, 2u), pra) != 0) exit(2);

        pra[2].buf.pv = p10_top2;
        pra[3].buf.pv = top2; pra[3].buf.nLen = (size_t)b * sizeof(aegon_top2_t);
        if (aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(10u, 3u, 2u), pra) != 0) exit(2);

        for (uint32_t t = 0u; t < b; t++) {
            uint32_t r_id = dec_argmax_temp0(y + (size_t)t * rows, rows);
            uint32_t r_bits;
            memcpy(&r_bits, y + (size_t)t * rows + r_id, 4u);
            if (top2[t].flags != 0u || top2[t].best_id != r_id || top2[t].best_bits != r_bits) {
                fprintf(stderr, "FAIL method10 top2 b=%u t=%u: ref=(%u,0x%08x) got=(%u,0x%08x,flags=%u)\n",
                    b, t, r_id, r_bits, top2[t].best_id, top2[t].best_bits, top2[t].flags);
                exit(1);
            }
        }
    }

    dec_xfree_low32(y, (size_t)8u * rows * sizeof(float));
    dec_xfree_low32(x10, (size_t)8u * cols_m10 * sizeof(float));
    dec_xfree_low32(mat10, mat_bytes_m10);
    printf("PASS decode lm_head top2 parity (method 3 & 10, B=1/4/8, udma_emu=%u)\n", has_udma);
}

static void dec_cpu_rmsnorm(const float *x, const float *w, uint32_t n, float eps, float *out) {
    float ss = 0.0f;
    for (uint32_t i = 0u; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (uint32_t i = 0u; i < n; i++) out[i] = x[i] * inv * w[i];
}

static void dec_cpu_quant_q8_g32(const float *x, uint32_t n, int8_t *q, float *sc, int32_t *sum) {
    uint32_t ng = n >> 5;
    for (uint32_t g = 0u; g < ng; g++) {
        const float *b = x + (g << 5);
        float amax = 0.0f;
        for (uint32_t i = 0u; i < 32u; i++) {
            float a = fabsf(b[i]);
            if (a > amax) amax = a;
        }
        float s = amax > 0.0f ? (amax / 127.0f) : 0.0f;
        float inv = s > 0.0f ? (1.0f / s) : 0.0f;
        sc[g] = s;
        int32_t sm = 0;
        for (uint32_t i = 0u; i < 32u; i++) {
            float v = b[i] * inv;
            int32_t qi = (int32_t)rintf(v);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            q[(g << 5) + i] = (int8_t)qi;
            sm += qi;
        }
        sum[g] = sm;
    }
}

static void dec_cpu_q4_gemv(
    const uint8_t *qs, const uint16_t *sc, uint32_t rows, uint32_t cols,
    const int8_t *xq, const float *xsc, const int32_t *xsum, float *out
) {
    uint32_t ng = cols >> 5;
    uint32_t q_stride = cols >> 1;
    for (uint32_t r = 0u; r < rows; r++) {
        const uint8_t *qr = qs + (size_t)r * q_stride;
        const uint16_t *sr = sc + (size_t)r * ng;
        float acc = 0.0f;
        for (uint32_t g = 0u; g < ng; g++) {
            float ws = f16_bits_to_f32(sr[g]);
            int32_t dot = 0;
            uint32_t off = g << 5;
            const uint8_t *qblk = qr + (g << 4);
            for (uint32_t i = 0u; i < 16u; i++) {
                uint8_t byte = qblk[i];
                int32_t w_lo = (int32_t)(byte & 0x0fu) - 8;
                int32_t w_hi = (int32_t)(byte >> 4) - 8;
                dot += w_lo * (int32_t)xq[off + i] + w_hi * (int32_t)xq[off + 16u + i];
            }
            (void)xsum;
            acc += (float)dot * ws * xsc[g];
        }
        out[r] = acc;
    }
}

static void dec_check_output_hc_and_head(uint32_t has_udma) {
    const uint32_t hs = 2048u;
    const uint32_t hc = 4u;
    const uint32_t hc_hs = hc * hs;
    const uint32_t lr = 256u;
    const uint32_t vocab = 512u;
    const float eps = 1e-6f;

    uint32_t norm_off = 0u;
    uint32_t norm_bytes = hc_hs * 4u;
    uint32_t down_qs_off = (norm_bytes + 127u) & ~127u;
    uint32_t down_qb = lr * (hc_hs >> 1);
    uint32_t down_sc_off = down_qs_off + down_qb;
    uint32_t down_sb = lr * (hc_hs >> 5) * 2u;
    uint32_t up_qs_off = (down_sc_off + down_sb + 127u) & ~127u;
    uint32_t up_qb = hc_hs * (lr >> 1);
    uint32_t up_sc_off = up_qs_off + up_qb;
    uint32_t up_sb = hc_hs * (lr >> 5) * 2u;
    uint32_t slab_bytes = up_sc_off + up_sb;

    uint8_t *hc_slab = (uint8_t *)dec_xalloc_low32(slab_bytes);
    float *nw = (float *)(hc_slab + norm_off);
    dec_fill_f32(nw, hc_hs, 0.7f, 1.3f);
    dec_fill_q4(hc_slab + down_qs_off, (uint16_t *)(hc_slab + down_sc_off), lr, hc_hs, 0.002f, 0.02f);
    dec_fill_q4(hc_slab + up_qs_off, (uint16_t *)(hc_slab + up_sc_off), hc_hs, lr, 0.002f, 0.02f);

    uint32_t lm_sc_off = vocab * (hs >> 1);
    uint32_t lm_bytes = lm_sc_off + vocab * (hs >> 5) * 2u;
    uint8_t *lm_mat = (uint8_t *)dec_xalloc_low32(lm_bytes);
    dec_fill_q4(lm_mat, (uint16_t *)(lm_mat + lm_sc_off), vocab, hs, 0.005f, 0.04f);

    float *h_in = (float *)dec_xalloc_low32(hc_hs * sizeof(float));
    dec_fill_f32(h_in, hc_hs, -1.0f, 1.0f);

    float *cpu_hn = (float *)calloc(hc_hs, sizeof(float));
    float *cpu_down = (float *)calloc(lr, sizeof(float));
    float *cpu_up = (float *)calloc(hc_hs, sizeof(float));
    float *cpu_mixed = (float *)calloc(hs, sizeof(float));
    float *cpu_logits = (float *)calloc(vocab, sizeof(float));
    int8_t *xq = (int8_t *)calloc(hc_hs, 1u);
    float *xsc = (float *)calloc(hc_hs >> 5, sizeof(float));
    int32_t *xsum = (int32_t *)calloc(hc_hs >> 5, sizeof(int32_t));

    float inv_hc = 1.0f / (float)hc;
    for (uint32_t s = 0u; s < hc; s++) {
        dec_cpu_rmsnorm(h_in + s * hs, nw + s * hs, hs, eps, cpu_hn + s * hs);
    }
    dec_cpu_quant_q8_g32(cpu_hn, hc_hs, xq, xsc, xsum);
    dec_cpu_q4_gemv(hc_slab + down_qs_off, (const uint16_t *)(hc_slab + down_sc_off), lr, hc_hs, xq, xsc, xsum, cpu_down);
    for (uint32_t i = 0u; i < lr; i++) {
        float x = cpu_down[i] * inv_hc;
        cpu_down[i] = x / (1.0f + expf(-x));
    }
    dec_cpu_quant_q8_g32(cpu_down, lr, xq, xsc, xsum);
    dec_cpu_q4_gemv(hc_slab + up_qs_off, (const uint16_t *)(hc_slab + up_sc_off), hc_hs, lr, xq, xsc, xsum, cpu_up);
    for (uint32_t s = 0u; s < hc; s++) {
        for (uint32_t d = 0u; d < hs; d++) {
            float sg = 1.0f / (1.0f + expf(-cpu_up[s * hs + d]));
            cpu_mixed[d] += sg * cpu_hn[s * hs + d];
        }
    }
    for (uint32_t d = 0u; d < hs; d++) cpu_mixed[d] *= inv_hc;
    dec_cpu_quant_q8_g32(cpu_mixed, hs, xq, xsc, xsum);
    dec_cpu_q4_gemv(lm_mat, (const uint16_t *)(lm_mat + lm_sc_off), vocab, hs, xq, xsc, xsum, cpu_logits);
    uint32_t cpu_argmax = dec_argmax_temp0(cpu_logits, vocab);

    qwen4_output_head_desc_t hd;
    memset(&hd, 0, sizeof(hd));
    hd.flags = Q4_OUT_HEAD_FLAG_TOP2 | Q4_OUT_HEAD_FLAG_RET_MIXED;
    hd.hs = hs;
    hd.hc = hc;
    hd.lr = lr;
    hd.vocab = vocab;
    hd.eps = eps;
    hd.hc_slab_va = (uint32_t)(uintptr_t)hc_slab;
    hd.norm_off = norm_off;
    hd.down_qs_off = down_qs_off;
    hd.down_sc_off = down_sc_off;
    hd.up_qs_off = up_qs_off;
    hd.up_sc_off = up_sc_off;
    hd.lm_head_va = (uint32_t)(uintptr_t)lm_mat;
    hd.lm_head_sc_off = lm_sc_off;

    step_link_t *sl = (step_link_t *)dec_xalloc_low32(sizeof(step_link_t));
    memcpy(sl->aux, &hd, sizeof(hd));
    memcpy(sl->h_out, h_in, hc_hs * sizeof(float));
    sl->method = STEP_LINK_OUTPUT_HEAD;
    int32_t rc = step_link_run(sl);
    if (rc != 0) {
        fprintf(stderr, "FAIL step_link STEP_LINK_OUTPUT_HEAD rc=%d\n", rc);
        exit(1);
    }

    aegon_top2_t got_top2;
    memcpy(&got_top2, &sl->route, sizeof(got_top2));

    float *dsp_logits = (float *)dec_xalloc_low32(vocab * sizeof(float));
    uint32_t dummy = 0u;
    uint32_t p3[8] = { vocab, hs, lm_sc_off, 1u, (uint32_t)(uintptr_t)lm_mat, has_udma ? 1u : 0u, 0u, 0u };
    uint64_t stats[4];
    remote_arg pra[5];
    pra[0].buf.pv = &dummy; pra[0].buf.nLen = 4u;
    pra[1].buf.pv = sl->h_out; pra[1].buf.nLen = hs * sizeof(float);
    pra[2].buf.pv = p3; pra[2].buf.nLen = sizeof(p3);
    pra[3].buf.pv = dsp_logits; pra[3].buf.nLen = vocab * sizeof(float);
    pra[4].buf.pv = stats; pra[4].buf.nLen = sizeof(stats);
    if (aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(3u, 3u, 2u), pra) != 0) exit(2);

    float max_mixed_diff = 0.0f;
    for (uint32_t d = 0u; d < hs; d++) {
        float diff = fabsf(sl->h_out[d] - cpu_mixed[d]);
        if (diff > max_mixed_diff) max_mixed_diff = diff;
    }
    float max_logit_diff = 0.0f;
    for (uint32_t v = 0u; v < vocab; v++) {
        float diff = fabsf(dsp_logits[v] - cpu_logits[v]);
        if (diff > max_logit_diff) max_logit_diff = diff;
    }
    uint32_t dsp_full_argmax = dec_argmax_temp0(dsp_logits, vocab);
    if (got_top2.flags != 0u || got_top2.best_id != dsp_full_argmax) {
        fprintf(stderr, "FAIL output_hc top2 != dsp full argmax: top2=(%u,flags=%u) full=%u\n",
            got_top2.best_id, got_top2.flags, dsp_full_argmax);
        exit(1);
    }
    if (max_mixed_diff > 1e-2f || max_logit_diff > 5e-1f) {
        fprintf(stderr, "FAIL output_hc diff too large: max_mixed_diff=%g max_logit_diff=%g\n",
            max_mixed_diff, max_logit_diff);
        exit(1);
    }

    const uint32_t vb = 4u;
    float *h_batch = (float *)dec_xalloc_low32((size_t)vb * hc_hs * sizeof(float));
    float *m_batch = (float *)dec_xalloc_low32((size_t)vb * hs * sizeof(float));
    aegon_top2_t plain_top2[4];
    aegon_top2_t batch_top2[4];
    dec_fill_f32(h_batch, (size_t)vb * hc_hs, -1.0f, 1.0f);
    qwen4_output_head_desc_t hd_only = hd;
    hd_only.flags = Q4_OUT_HEAD_FLAG_RET_MIXED;
    hd_only.lm_head_va = 0u;
    for (uint32_t t = 0u; t < vb; t++) {
        memcpy(sl->aux, &hd, sizeof(hd));
        memcpy(sl->h_out, h_batch + (size_t)t * hc_hs, hc_hs * sizeof(float));
        sl->method = STEP_LINK_OUTPUT_HEAD;
        if (step_link_run(sl) != 0) exit(1);
        memcpy(&plain_top2[t], &sl->route, sizeof(aegon_top2_t));
        float plain_mixed[2048];
        memcpy(plain_mixed, sl->h_out, hs * sizeof(float));

        memcpy(sl->aux, &hd_only, sizeof(hd_only));
        memcpy(sl->h_out, h_batch + (size_t)t * hc_hs, hc_hs * sizeof(float));
        sl->method = STEP_LINK_OUTPUT_HEAD;
        if (step_link_run(sl) != 0) exit(1);
        if (memcmp(sl->h_out, plain_mixed, hs * sizeof(float)) != 0) {
            fprintf(stderr, "FAIL verify DSP collapse mixed_in != plain t=%u\n", t);
            exit(1);
        }
        memcpy(m_batch + (size_t)t * hs, sl->h_out, hs * sizeof(float));
    }
    uint32_t p10_t2[8] = { vocab, hs, lm_sc_off, vb, (uint32_t)(uintptr_t)lm_mat, has_udma ? 1u : 0u, 0u, AEGON_GEMV_FLAG_TOP2 };
    pra[0].buf.pv = &dummy; pra[0].buf.nLen = 4u;
    pra[1].buf.pv = m_batch; pra[1].buf.nLen = (size_t)vb * hs * sizeof(float);
    pra[2].buf.pv = p10_t2; pra[2].buf.nLen = sizeof(p10_t2);
    pra[3].buf.pv = batch_top2; pra[3].buf.nLen = (size_t)vb * sizeof(aegon_top2_t);
    pra[4].buf.pv = stats; pra[4].buf.nLen = sizeof(stats);
    if (aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(10u, 3u, 2u), pra) != 0) exit(2);
    for (uint32_t t = 0u; t < vb; t++) {
        if (plain_top2[t].best_id != batch_top2[t].best_id
            || plain_top2[t].best_bits != batch_top2[t].best_bits
            || plain_top2[t].second_id != batch_top2[t].second_id
            || plain_top2[t].second_bits != batch_top2[t].second_bits
            || plain_top2[t].flags != batch_top2[t].flags) {
            fprintf(stderr, "FAIL verify DSP top2 != plain t=%u: plain=(%u,0x%08x,%u,0x%08x) batch=(%u,0x%08x,%u,0x%08x)\n",
                t, plain_top2[t].best_id, plain_top2[t].best_bits, plain_top2[t].second_id, plain_top2[t].second_bits,
                batch_top2[t].best_id, batch_top2[t].best_bits, batch_top2[t].second_id, batch_top2[t].second_bits);
            exit(1);
        }
    }
    dec_xfree_low32(m_batch, (size_t)vb * hs * sizeof(float));
    dec_xfree_low32(h_batch, (size_t)vb * hc_hs * sizeof(float));

    dec_xfree_low32(dsp_logits, vocab * sizeof(float));
    dec_xfree_low32(sl, sizeof(step_link_t));
    free(xsum); free(xsc); free(xq); free(cpu_logits); free(cpu_mixed); free(cpu_up); free(cpu_down); free(cpu_hn);
    dec_xfree_low32(h_in, hc_hs * sizeof(float));
    dec_xfree_low32(lm_mat, lm_bytes);
    dec_xfree_low32(hc_slab, slab_bytes);
    printf("PASS decode output_hc+lm_head+top2 (udma_emu=%u): max_mixed_diff=%.6g max_logit_diff=%.6g argmax_dsp=%u argmax_cpu=%u\n",
        has_udma, max_mixed_diff, max_logit_diff, got_top2.best_id, cpu_argmax);
}

static void dec_check_ple_proj(uint32_t has_udma) {
    (void)has_udma;
    const uint32_t hs = 512u;
    const uint32_t hc = 4u;
    const uint32_t hc_hs = hc * hs;
    const uint32_t emb_dim = 512u;
    const float eps = 1e-6f;

    uint32_t nk_off = 0u;
    uint32_t nk_bytes = hc_hs * 4u;
    uint32_t k_qs_off = (nk_bytes + 127u) & ~127u;
    uint32_t k_qb = hc_hs * (emb_dim >> 1);
    uint32_t k_sc_off = k_qs_off + k_qb;
    uint32_t k_sb = hc_hs * (emb_dim >> 5) * 2u;
    uint32_t v_qs_off = (k_sc_off + k_sb + 127u) & ~127u;
    uint32_t v_qb = hs * (emb_dim >> 1);
    uint32_t v_sc_off = v_qs_off + v_qb;
    uint32_t v_sb = hs * (emb_dim >> 5) * 2u;
    uint32_t vo_off = (v_sc_off + v_sb + 127u) & ~127u;
    uint32_t slab_bytes = vo_off + hs * 4u;

    uint8_t *slab = (uint8_t *)dec_xalloc_low32(slab_bytes);
    float *nk = (float *)(slab + nk_off);
    dec_fill_f32(nk, hc_hs, 0.7f, 1.3f);
    dec_fill_q4(slab + k_qs_off, (uint16_t *)(slab + k_sc_off), hc_hs, emb_dim, 0.002f, 0.02f);
    dec_fill_q4(slab + v_qs_off, (uint16_t *)(slab + v_sc_off), hs, emb_dim, 0.002f, 0.02f);

    float *emb = (float *)dec_xalloc_low32(emb_dim * sizeof(float));
    dec_fill_f32(emb, emb_dim, -1.0f, 1.0f);

    int8_t *xq = (int8_t *)calloc(emb_dim, 1u);
    float *xsc = (float *)calloc(emb_dim >> 5, sizeof(float));
    int32_t *xsum = (int32_t *)calloc(emb_dim >> 5, sizeof(int32_t));
    float *cpu_k = (float *)calloc(hc_hs, sizeof(float));
    float *cpu_kn = (float *)calloc(hc_hs, sizeof(float));
    float *cpu_v = (float *)calloc(hs, sizeof(float));
    dec_cpu_quant_q8_g32(emb, emb_dim, xq, xsc, xsum);
    dec_cpu_q4_gemv(slab + k_qs_off, (const uint16_t *)(slab + k_sc_off), hc_hs, emb_dim, xq, xsc, xsum, cpu_k);
    dec_cpu_q4_gemv(slab + v_qs_off, (const uint16_t *)(slab + v_sc_off), hs, emb_dim, xq, xsc, xsum, cpu_v);
    for (uint32_t s = 0u; s < hc; s++) {
        dec_cpu_rmsnorm(cpu_k + s * hs, nk + s * hs, hs, eps, cpu_kn + s * hs);
    }

    qwen4_ple_proj_desc_t pd;
    memset(&pd, 0, sizeof(pd));
    pd.hs = hs;
    pd.hc = hc;
    pd.emb_dim = emb_dim;
    pd.eps = eps;
    pd.ple_slab_va = (uint32_t)(uintptr_t)slab;
    pd.norm_key_off = nk_off;
    pd.key_qs_off = k_qs_off;
    pd.key_sc_off = k_sc_off;
    pd.val_qs_off = v_qs_off;
    pd.val_sc_off = v_sc_off;
    pd.val_out_off = vo_off;

    step_link_t *sl = (step_link_t *)dec_xalloc_low32(sizeof(step_link_t));
    memcpy(sl->aux, &pd, sizeof(pd));
    memcpy(sl->h_out, emb, emb_dim * sizeof(float));
    sl->method = STEP_LINK_PLE_PROJ;
    int32_t rc = step_link_run(sl);
    if (rc != 0) {
        fprintf(stderr, "FAIL step_link STEP_LINK_PLE_PROJ rc=%d\n", rc);
        exit(1);
    }

    const float *dsp_kn = sl->h_out;
    const float *dsp_v = (const float *)(slab + vo_off);
    float max_kn_diff = 0.0f;
    float max_v_diff = 0.0f;
    for (uint32_t i = 0u; i < hc_hs; i++) {
        float d = fabsf(dsp_kn[i] - cpu_kn[i]);
        if (d > max_kn_diff) max_kn_diff = d;
    }
    for (uint32_t i = 0u; i < hs; i++) {
        float d = fabsf(dsp_v[i] - cpu_v[i]);
        if (d > max_v_diff) max_v_diff = d;
    }
    if (max_kn_diff > 1e-2f || max_v_diff > 1e-2f) {
        fprintf(stderr, "FAIL ple_proj diff too large: max_kn_diff=%g max_v_diff=%g\n", max_kn_diff, max_v_diff);
        exit(1);
    }

    dec_xfree_low32(sl, sizeof(step_link_t));
    free(cpu_v); free(cpu_kn); free(cpu_k); free(xsum); free(xsc); free(xq);
    dec_xfree_low32(emb, emb_dim * sizeof(float));
    dec_xfree_low32(slab, slab_bytes);
    printf("PASS decode ple_proj (udma_emu=%u): max_kn_diff=%.6g max_v_diff=%.6g\n", has_udma, max_kn_diff, max_v_diff);
}

static uint32_t dec_bump(uint32_t *cur, uint32_t bytes, uint32_t align) {
    uint32_t off = (*cur + align - 1u) & ~(align - 1u);
    *cur = off + bytes;
    return off;
}

static void dec_check_exact_bytes(const char *tag, const void *a, const void *b, size_t n) {
    if (memcmp(a, b, n) != 0) {
        const uint32_t *ua = (const uint32_t *)a;
        const uint32_t *ub = (const uint32_t *)b;
        for (size_t i = 0u; i < n / 4u; i++) {
            if (ua[i] != ub[i]) {
                fprintf(stderr, "FAIL %s: first diff idx=%zu ref=0x%08x got=0x%08x\n", tag, i, ua[i], ub[i]);
                break;
            }
        }
        exit(1);
    }
}

static void dec_check_trunk_phase4_barriers(uint32_t has_udma) {
    const uint32_t hs = 2048u, hc = 4u, lr = 256u, hc_hs = hc * hs;
    const uint32_t n_exp = 256u, top_k = 8u, shexp_inter = 512u;
    uint32_t bar_dn[2] = {0u, 0u};
    uint32_t bar_fa[2] = {0u, 0u};

    for (uint32_t is_fa = 0u; is_fa <= 1u; is_fa++) {
        uint32_t cur = 0u, st_cur = 0u;
        qwen4_layer_desc_t L;
        memset(&L, 0, sizeof(L));
        L.is_full_attn = is_fa;
        L.hidden_size = hs;
        L.hc_count = hc;
        L.hc_lowrank = lr;
        L.num_experts = n_exp;
        L.top_k = top_k;
        L.shexp_inter = shexp_inter;
        L.rms_norm_eps = 1e-6f;
        L.hc_attn_norm_off    = dec_bump(&cur, hc_hs * 4u, 128u);
        L.hc_attn_down_qs_off = dec_bump(&cur, (lr + hc) * (hc_hs >> 1), 128u);
        L.hc_attn_down_sc_off = dec_bump(&cur, (lr + hc) * (hc_hs >> 5) * 2u, 128u);
        L.hc_attn_up_qs_off   = dec_bump(&cur, hc_hs * (lr >> 1), 128u);
        L.hc_attn_up_sc_off   = dec_bump(&cur, hc_hs * (lr >> 5) * 2u, 128u);
        uint32_t n_kh = 16u, n_vh = 32u, d_k = 128u, inner = 4096u;
        uint32_t qkv_dim = 2u * n_kh * d_k + inner;
        uint32_t qkv_total = qkv_dim + inner;
        uint32_t n_heads = 16u, n_kv = 2u, hd = 256u, q_dim = n_heads * hd, kv_dim = n_kv * hd, kv_cap = 32u;
        if (!is_fa) {
            L.ssm_num_k_heads = n_kh; L.ssm_num_v_heads = n_vh; L.ssm_state_size = d_k; L.ssm_inner_size = inner;
            L.qkv_gate_qs_off    = dec_bump(&cur, qkv_total * (hs >> 1), 128u);
            L.qkv_gate_sc_off    = dec_bump(&cur, qkv_total * (hs >> 5) * 2u, 128u);
            L.beta_alpha_f32_off = dec_bump(&cur, (2u * n_vh) * hs * 4u, 128u);
            L.ssm_out_qs_off     = dec_bump(&cur, hs * (inner >> 1), 128u);
            L.ssm_out_sc_off     = dec_bump(&cur, hs * (inner >> 5) * 2u, 128u);
            L.ssm_conv1d_off     = dec_bump(&cur, qkv_dim * 4u * 4u, 128u);
            L.ssm_a_off          = dec_bump(&cur, n_vh * 4u, 128u);
            L.ssm_dt_bias_off    = dec_bump(&cur, n_vh * 4u, 128u);
            L.ssm_norm_off       = dec_bump(&cur, d_k * 4u, 128u);
            L.state_conv_off     = dec_bump(&st_cur, 3u * qkv_dim * 4u, 128u);
            L.state_s_off        = dec_bump(&st_cur, n_vh * d_k * d_k * 4u, 128u);
        } else {
            L.num_heads = n_heads; L.num_kv_heads = n_kv; L.head_dim = hd; L.rotary_dim = 64u;
            L.kv_capacity = kv_cap; L.pos = 8u;
            L.q_qs_off   = dec_bump(&cur, (q_dim * 2u) * (hs >> 1), 128u);
            L.q_sc_off   = dec_bump(&cur, (q_dim * 2u) * (hs >> 5) * 2u, 128u);
            L.k_qs_off   = dec_bump(&cur, kv_dim * (hs >> 1), 128u);
            L.k_sc_off   = dec_bump(&cur, kv_dim * (hs >> 5) * 2u, 128u);
            L.v_qs_off   = dec_bump(&cur, kv_dim * (hs >> 1), 128u);
            L.v_sc_off   = dec_bump(&cur, kv_dim * (hs >> 5) * 2u, 128u);
            L.o_qs_off = dec_bump(&cur, hs * (q_dim >> 1), 128u);
            L.o_sc_off = dec_bump(&cur, hs * (q_dim >> 5) * 2u, 128u);
            L.q_norm_off = dec_bump(&cur, hd * 4u, 128u);
            L.k_norm_off = dec_bump(&cur, hd * 4u, 128u);
            L.kv_k_off   = dec_bump(&st_cur, (size_t)kv_cap * kv_dim * 4u, 128u);
            L.kv_v_off   = dec_bump(&st_cur, (size_t)kv_cap * kv_dim * 4u, 128u);
        }
        L.hc_ffn_norm_off    = dec_bump(&cur, hc_hs * 4u, 128u);
        L.hc_ffn_down_qs_off = dec_bump(&cur, (lr + hc) * (hc_hs >> 1), 128u);
        L.hc_ffn_down_sc_off = dec_bump(&cur, (lr + hc) * (hc_hs >> 5) * 2u, 128u);
        L.hc_ffn_up_qs_off   = dec_bump(&cur, hc_hs * (lr >> 1), 128u);
        L.hc_ffn_up_sc_off   = dec_bump(&cur, hc_hs * (lr >> 5) * 2u, 128u);
        L.router_f32_off     = dec_bump(&cur, n_exp * hs * 4u, 128u);
        L.shexp_gate_inp_off = dec_bump(&cur, hs * 4u, 128u);
        L.shexp_gate_qs_off  = dec_bump(&cur, shexp_inter * (hs >> 1), 128u);
        L.shexp_gate_sc_off  = dec_bump(&cur, shexp_inter * (hs >> 5) * 2u, 128u);
        L.shexp_up_qs_off    = dec_bump(&cur, shexp_inter * (hs >> 1), 128u);
        L.shexp_up_sc_off    = dec_bump(&cur, shexp_inter * (hs >> 5) * 2u, 128u);
        L.shexp_down_qs_off  = dec_bump(&cur, hs * (shexp_inter >> 1), 128u);
        L.shexp_down_sc_off  = dec_bump(&cur, hs * (shexp_inter >> 5) * 2u, 128u);

        uint8_t *slab = (uint8_t *)dec_xalloc_low32(cur);
        uint8_t *st_init = (uint8_t *)dec_xalloc_low32(st_cur);
        uint8_t *st_run = (uint8_t *)dec_xalloc_low32(st_cur);
        L.slab_dsp_va = (uint32_t)(uintptr_t)slab;
        L.state_dsp_va = (uint32_t)(uintptr_t)st_run;

        dec_fill_f32((float *)(slab + L.hc_attn_norm_off), hc_hs, 0.7f, 1.3f);
        dec_fill_q4(slab + L.hc_attn_down_qs_off, (uint16_t *)(slab + L.hc_attn_down_sc_off), lr + hc, hc_hs, 0.002f, 0.01f);
        dec_fill_q4(slab + L.hc_attn_up_qs_off, (uint16_t *)(slab + L.hc_attn_up_sc_off), hc_hs, lr, 0.005f, 0.02f);
        if (!is_fa) {
            dec_fill_q4(slab + L.qkv_gate_qs_off, (uint16_t *)(slab + L.qkv_gate_sc_off), qkv_total, hs, 0.003f, 0.015f);
            dec_fill_f32((float *)(slab + L.beta_alpha_f32_off), (size_t)(2u * n_vh) * hs, -0.05f, 0.05f);
            dec_fill_q4(slab + L.ssm_out_qs_off, (uint16_t *)(slab + L.ssm_out_sc_off), hs, inner, 0.003f, 0.012f);
            dec_fill_f32((float *)(slab + L.ssm_conv1d_off), (size_t)qkv_dim * 4u, -0.2f, 0.2f);
            dec_fill_f32((float *)(slab + L.ssm_a_off), n_vh, -0.6f, -0.1f);
            dec_fill_f32((float *)(slab + L.ssm_dt_bias_off), n_vh, -0.5f, 0.5f);
            dec_fill_f32((float *)(slab + L.ssm_norm_off), d_k, 0.8f, 1.2f);
            dec_fill_f32((float *)(st_init + L.state_conv_off), (size_t)3u * qkv_dim, -0.2f, 0.2f);
            dec_fill_f32((float *)(st_init + L.state_s_off), (size_t)n_vh * d_k * d_k, -0.1f, 0.1f);
        } else {
            dec_fill_q4(slab + L.q_qs_off, (uint16_t *)(slab + L.q_sc_off), q_dim * 2u, hs, 0.003f, 0.015f);
            dec_fill_q4(slab + L.k_qs_off, (uint16_t *)(slab + L.k_sc_off), kv_dim, hs, 0.003f, 0.015f);
            dec_fill_q4(slab + L.v_qs_off, (uint16_t *)(slab + L.v_sc_off), kv_dim, hs, 0.003f, 0.015f);
            dec_fill_q4(slab + L.o_qs_off, (uint16_t *)(slab + L.o_sc_off), hs, q_dim, 0.003f, 0.012f);
            dec_fill_f32((float *)(slab + L.q_norm_off), hd, 0.8f, 1.2f);
            dec_fill_f32((float *)(slab + L.k_norm_off), hd, 0.8f, 1.2f);
            dec_fill_f32((float *)(st_init + L.kv_k_off), (size_t)kv_cap * kv_dim, -0.2f, 0.2f);
            dec_fill_f32((float *)(st_init + L.kv_v_off), (size_t)kv_cap * kv_dim, -0.2f, 0.2f);
        }
        dec_fill_f32((float *)(slab + L.hc_ffn_norm_off), hc_hs, 0.7f, 1.3f);
        dec_fill_q4(slab + L.hc_ffn_down_qs_off, (uint16_t *)(slab + L.hc_ffn_down_sc_off), lr + hc, hc_hs, 0.002f, 0.01f);
        dec_fill_q4(slab + L.hc_ffn_up_qs_off, (uint16_t *)(slab + L.hc_ffn_up_sc_off), hc_hs, lr, 0.005f, 0.02f);
        dec_fill_f32((float *)(slab + L.router_f32_off), (size_t)n_exp * hs, -0.05f, 0.05f);
        dec_fill_f32((float *)(slab + L.shexp_gate_inp_off), hs, -0.05f, 0.05f);
        dec_fill_q4(slab + L.shexp_gate_qs_off, (uint16_t *)(slab + L.shexp_gate_sc_off), shexp_inter, hs, 0.003f, 0.015f);
        dec_fill_q4(slab + L.shexp_up_qs_off, (uint16_t *)(slab + L.shexp_up_sc_off), shexp_inter, hs, 0.003f, 0.015f);
        dec_fill_q4(slab + L.shexp_down_qs_off, (uint16_t *)(slab + L.shexp_down_sc_off), hs, shexp_inter, 0.003f, 0.015f);

        float *h_init = (float *)dec_xalloc_low32(hc_hs * 4u);
        float *aux = (float *)dec_xalloc_low32(128u * 4u);
        dec_fill_f32(h_init, hc_hs, -0.5f, 0.5f);
        for (uint32_t i = 0u; i < 64u; i++) { aux[i] = 1.0f; aux[64u + i] = 0.0f; }

        float *h_ref = (float *)calloc(hc_hs, 4u);
        float *m_ref = (float *)calloc(hs, 4u);
        float *s_ref = (float *)calloc(hs, 4u);
        qwen4_route_out_t ro_ref, ro_got;

        for (uint32_t fuse = 0u; fuse <= 1u; fuse++) {
            g_q4_trunk_fuse = fuse;
            memcpy(g_q4_h_streams, h_init, hc_hs * 4u);
            memcpy(st_run, st_init, st_cur);
            memset(&ro_got, 0, sizeof(ro_got));
            g_q4_host_barrier_count = 0u;
            run_qwen4_trunk_inplace(&L, aux, &ro_got);
            if (is_fa) bar_fa[fuse] = g_q4_host_barrier_count;
            else       bar_dn[fuse] = g_q4_host_barrier_count;
            if (fuse == 0u) {
                memcpy(h_ref, g_q4_h_streams, hc_hs * 4u);
                memcpy(m_ref, g_q4_mixed_in, hs * 4u);
                memcpy(s_ref, g_q4_shexp_out, hs * 4u);
                ro_ref = ro_got;
            } else {
                dec_check_exact_bytes(is_fa ? "p4_fa_h_streams" : "p4_dn_h_streams", h_ref, g_q4_h_streams, hc_hs * 4u);
                dec_check_exact_bytes(is_fa ? "p4_fa_mixed_in" : "p4_dn_mixed_in", m_ref, g_q4_mixed_in, hs * 4u);
                dec_check_exact_bytes(is_fa ? "p4_fa_shexp_out" : "p4_dn_shexp_out", s_ref, g_q4_shexp_out, hs * 4u);
                dec_check_exact_bytes(is_fa ? "p4_fa_route" : "p4_dn_route", &ro_ref, &ro_got, sizeof(ro_ref));
            }
        }
        g_q4_trunk_fuse = 1u;
        free(s_ref); free(m_ref); free(h_ref);
        dec_xfree_low32(aux, 128u * 4u);
        dec_xfree_low32(h_init, hc_hs * 4u);
        dec_xfree_low32(st_run, st_cur);
        dec_xfree_low32(st_init, st_cur);
        dec_xfree_low32(slab, cur);
    }

    uint32_t tok_unfused = 30u * bar_dn[0] + 10u * bar_fa[0];
    uint32_t tok_fused   = 30u * bar_dn[1] + 10u * bar_fa[1];
    if (tok_fused >= tok_unfused) {
        fprintf(stderr, "FAIL phase4 barrier reduction: unfused=%u fused=%u\n", tok_unfused, tok_fused);
        exit(1);
    }
    printf("PASS decode phase4_trunk (udma_emu=%u): dn_bar=%u->%u fa_bar=%u->%u trunk_40L=%u->%u\n",
        has_udma, bar_dn[0], bar_dn[1], bar_fa[0], bar_fa[1], tok_unfused, tok_fused);
}

static void verify_decode(uint32_t has_udma) {
    dec_dsp_init(has_udma ? 1u : 0u);
    dec_check_top2_edge_cases();
    dec_check_lm_head_top2(has_udma);
    dec_check_output_hc_and_head(has_udma);
    dec_check_ple_proj(has_udma);
    dec_check_trunk_phase4_barriers(has_udma);
}

static void verify_prefill(uint32_t has_udma) {
    (void)has_udma;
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
