// HMX provenance:
//   No new HMX instruction sequences or tile layouts are added in this file.
//   The host-sim tests only invoke `op_init`, `q4p_hc_mix_batch`,
//   `q4p_hmx_try_prep_act`, and `q4p_hmx_try_mat_gemm_b` (reusing existing
//   `dsp/aegon_dsp/hmx_f16.inc` helpers: `hmx_can_handle`, `hmx_mat_eligible`,
//   `hmx_prepare_act_f32`, `dispatch_hmx_mat_gemm_b`, plus `g_hmx.ok` and
//   `g_hmx_sim_fail_after`), citing Qualcomm Hexagon HMX Programmer's Reference
//   Manual 80-N2040-62 Rev AA, upstream LLVM a3d24e4a (Apache-2.0),
//   google/XNNPACK (BSD-3), qualcomm/hexagon-mlir (BSD-3), qualcomm/fastrpc
//   cee3789f (BSD-3), and oxstack/oxe fd0f0088 (MIT).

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

static void vp_fill_exp_mat(uint8_t *dst, uint32_t dt, uint32_t rows, uint32_t cols) {
    uint32_t hi1_off = 0u, sc_off = 0u, total = 0u, n_sc = 0u;
    if (dt == AEGON_EXP_DTYPE_Q2_G64) {
        aegon_q2g64_mat_layout(rows, cols, &sc_off, &total);
        n_sc = rows * (cols >> 6);
    } else if (dt == AEGON_EXP_DTYPE_Q2_G32) {
        aegon_q2g32_mat_layout(rows, cols, &sc_off, &total);
        n_sc = rows * (cols >> 5);
    } else {
        aegon_q3g32_mat_layout(rows, cols, &hi1_off, &sc_off, &total);
        n_sc = rows * (cols >> 5);
    }
    memset(dst, 0, total);
    uint32_t q_bytes = rows * (cols >> 2);
    for (uint32_t i = 0u; i < q_bytes; i++) dst[i] = (uint8_t)vp_rng_u32();
    if (dt == AEGON_EXP_DTYPE_Q3_G32) {
        uint32_t h_bytes = rows * (cols >> 3);
        for (uint32_t i = 0u; i < h_bytes; i++) dst[hi1_off + i] = (uint8_t)vp_rng_u32();
    }
    for (uint32_t i = 0u; i < n_sc; i++) ((uint16_t *)(dst + sc_off))[i] = 0x2400u;
}

static void vp_verify_big_fmt_case(
    const char *label,
    uint32_t fmt_mode,
    uint32_t big_b,
    uint32_t top_k,
    uint32_t n_exp,
    const uint32_t *exp_dts,
    uint32_t expected_ng
) {
    static float mixed_src[128u * 512u] __attribute__((aligned(128)));
    static float shexp_src[128u * 512u] __attribute__((aligned(128)));
    static float h_init[128u * 4u * 512u] __attribute__((aligned(128)));
    static float h_ref[128u * 4u * 512u] __attribute__((aligned(128)));
    static float h_fwd[128u * 4u * 512u] __attribute__((aligned(128)));
    static float h_rev[128u * 4u * 512u] __attribute__((aligned(128)));
    static float ffn_inj[128u * 4u] __attribute__((aligned(128)));

    const uint32_t hs = 512u, hc = 4u, inter = 512u;
    const uint32_t is_g64 = (fmt_mode == 3u) ? 1u : 0u;
    const uint32_t is_q3 = (fmt_mode == 4u) ? 1u : 0u;
    const uint32_t is_mixed = (fmt_mode == 5u) ? 1u : 0u;
    const uint32_t dtype_flag = is_mixed ? Q4P_FLAG_MIXED_DTYPE : (is_q3 ? Q4P_FLAG_IS_Q3G32 : (is_g64 ? 8u : 0u));

    uint32_t g_bytes[3] = {0u, 0u, 0u}, rec_bytes = 0u;
    for (uint32_t e = 0u; e < n_exp; e++) {
        uint32_t hi1 = 0u, sc = 0u, gb = 0u, db = 0u;
        if (exp_dts[e] == AEGON_EXP_DTYPE_Q2_G64) {
            aegon_q2g64_mat_layout(inter, hs, &sc, &gb);
            aegon_q2g64_mat_layout(hs, inter, &sc, &db);
        } else if (exp_dts[e] == AEGON_EXP_DTYPE_Q2_G32) {
            aegon_q2g32_mat_layout(inter, hs, &sc, &gb);
            aegon_q2g32_mat_layout(hs, inter, &sc, &db);
        } else {
            aegon_q3g32_mat_layout(inter, hs, &hi1, &sc, &gb);
            aegon_q3g32_mat_layout(hs, inter, &hi1, &sc, &db);
        }
        g_bytes[e] = gb;
        uint32_t rb = (2u * gb + db + 127u) & ~127u;
        if (rb > rec_bytes) rec_bytes = rb;
    }

    size_t exp_total = (size_t)n_exp * rec_bytes;
    uint8_t *exp_buf = (uint8_t *)mmap(
        NULL, exp_total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0
    );
    if (exp_buf == MAP_FAILED) {
        fprintf(stderr, "FAIL: %s exp_buf mmap(MAP_32BIT, %zu)\n", label, exp_total);
        exit(1);
    }

    vp_rng_state = 0xcafebabeu ^ (fmt_mode * 0x101u) ^ (expected_ng * 17u);
    for (uint32_t e = 0u; e < n_exp; e++) {
        uint8_t *eb = exp_buf + (size_t)e * rec_bytes;
        memset(eb, 0, rec_bytes);
        vp_fill_exp_mat(eb, exp_dts[e], inter, hs);
        vp_fill_exp_mat(eb + g_bytes[e], exp_dts[e], inter, hs);
        vp_fill_exp_mat(eb + 2u * g_bytes[e], exp_dts[e], hs, inter);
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
        if (top_k == 1u) {
            tok_e[t][0] = (uint8_t)(t % n_exp);
            tok_w[t][0] = 1.0f;
        } else {
            tok_e[t][0] = 0u;
            tok_e[t][1] = (uint8_t)(1u + (t & 1u));
            tok_w[t][0] = 0.6f;
            tok_w[t][1] = 0.4f;
        }
    }

    uint32_t n_chunks = big_b / 32u;
    for (uint32_t c = 0u; c < n_chunks; c++) {
        uint32_t t0 = c * 32u;
        q4p_layout_t dl;
        q4p_default_layout(&dl);
        memcpy(dl.h_streams_b, h_init + (size_t)t0 * hc * hs, (size_t)32u * hc * hs * 4u);
        memcpy(dl.mixed_in_b, mixed_src + (size_t)t0 * hs, (size_t)32u * hs * 4u);
        memcpy(dl.shexp_out_b, shexp_src + (size_t)t0 * hs, (size_t)32u * hs * 4u);
        memcpy(dl.ffn_inj_b, ffn_inj + (size_t)t0 * hc, (size_t)32u * hc * 4u);

        qwen4_exp_group_t g32[3];
        uint32_t cnt[3] = {0u, 0u, 0u};
        memset(g32, 0, sizeof(g32));
        for (uint32_t e = 0u; e < n_exp; e++) g32[e].exp_dsp_va = (uint32_t)(uintptr_t)(exp_buf + (size_t)e * rec_bytes);
        for (uint32_t t = 0u; t < 32u; t++) {
            for (uint32_t k = 0u; k < top_k; k++) {
                uint32_t e = tok_e[t0 + t][k];
                uint32_t p = cnt[e]++;
                g32[e].tok_idx[p] = (uint8_t)t;
                g32[e].tok_k[p] = (uint8_t)k;
                g32[e].tok_w[p] = tok_w[t0 + t][k];
            }
        }
        uint32_t ng32 = 0u;
        qwen4_exp_group_t g32_pack[3];
        memset(g32_pack, 0, sizeof(g32_pack));
        for (uint32_t e = 0u; e < n_exp; e++) {
            if (cnt[e] == 0u) continue;
            g32_pack[ng32] = g32[e];
            g32_pack[ng32].n_toks = is_mixed ? AEGON_GRP_PACK_NTOKS(cnt[e], exp_dts[e]) : cnt[e];
            ng32++;
        }
        qwen4_prefill_desc_t d32;
        memset(&d32, 0, sizeof(d32));
        d32.op_code = 1u; d32.batch = 32u; d32.flags = 1u | 2u | dtype_flag;
        d32.hs = hs; d32.hc = hc; d32.inter = inter;
        d32.gate_bytes = is_mixed ? 0u : g_bytes[0];
        d32.up_bytes = is_mixed ? 0u : g_bytes[0];
        d32.n_groups = ng32; d32.top_k = top_k;
        uint64_t pairs = 0u;
        int rc = q4p_run_moe_group_batch_into(&d32, g32_pack, &pairs, &dl);
        if (rc != 0 || pairs != (uint64_t)32u * top_k) {
            fprintf(stderr, "FAIL: %s ref B=32 rc=%d pairs=%llu\n", label, rc, (unsigned long long)pairs);
            exit(1);
        }
        memcpy(h_ref + (size_t)t0 * hc * hs, dl.h_streams_b, (size_t)32u * hc * hs * 4u);
    }

    qwen4_exp_group_t g_fwd[16], g_rev[16];
    uint32_t g_cnt[16];
    uint32_t g_dt[16];
    memset(g_fwd, 0, sizeof(g_fwd));
    memset(g_cnt, 0, sizeof(g_cnt));
    memset(g_dt, 0, sizeof(g_dt));
    uint32_t ng = 0u;
    for (uint32_t e = 0u; e < n_exp; e++) {
        uint32_t va = (uint32_t)(uintptr_t)(exp_buf + (size_t)e * rec_bytes);
        uint32_t cur = 0u;
        for (uint32_t t = 0u; t < big_b; t++) {
            for (uint32_t k = 0u; k < top_k; k++) {
                if (tok_e[t][k] != e) continue;
                if (cur == 0u || g_cnt[cur - 1u] == Q4_PREFILL_MAX_B || g_fwd[cur - 1u].exp_dsp_va != va) {
                    cur = ++ng;
                    g_fwd[cur - 1u].exp_dsp_va = va;
                    g_dt[cur - 1u] = exp_dts[e];
                }
                uint32_t p = g_cnt[cur - 1u]++;
                g_fwd[cur - 1u].tok_idx[p] = (uint8_t)t;
                g_fwd[cur - 1u].tok_k[p] = (uint8_t)k;
                g_fwd[cur - 1u].tok_w[p] = tok_w[t][k];
            }
        }
    }
    if (ng != expected_ng) {
        fprintf(stderr, "FAIL: %s expected %u split groups, got %u\n", label, expected_ng, ng);
        exit(1);
    }
    for (uint32_t i = 0u; i < ng; i++) {
        g_fwd[i].n_toks = is_mixed ? AEGON_GRP_PACK_NTOKS(g_cnt[i], g_dt[i]) : g_cnt[i];
    }
    for (uint32_t i = 0u; i < ng; i++) g_rev[i] = g_fwd[ng - 1u - i];

    for (uint32_t pass = 0u; pass < 2u; pass++) {
        q4p_layout_t bl;
        if (q4p_big_layout(big_b, hs, hc, is_mixed, &bl) != 0) { fprintf(stderr, "FAIL: %s bl\n", label); exit(1); }
        memcpy(bl.h_streams_b, h_init, (size_t)big_b * hc * hs * 4u);
        memcpy(bl.shexp_out_b, shexp_src, (size_t)big_b * hs * 4u);
        memcpy(bl.ffn_inj_b, ffn_inj, (size_t)big_b * hc * 4u);
        for (uint32_t sub = 0u; sub < big_b; sub += 32u) {
            uint8_t *q2_sub = bl.q2g_table + (size_t)sub * Q4P_Q2G_TOK_STRIDE;
            uint8_t *q3_sub = bl.q3g_table ? (bl.q3g_table + (size_t)sub * Q4P_Q3G_TOK_STRIDE) : NULL;
            q4p_quant_q2g_rows(mixed_src + (size_t)sub * hs, 32u, hs, 0u, is_g64, is_q3, is_mixed, q2_sub, q3_sub);
        }
        qwen4_prefill_desc_t db;
        memset(&db, 0, sizeof(db));
        db.op_code = 4u; db.batch = big_b; db.flags = 2u | dtype_flag;
        db.hs = hs; db.hc = hc; db.inter = inter;
        db.gate_bytes = is_mixed ? 0u : g_bytes[0];
        db.up_bytes = is_mixed ? 0u : g_bytes[0];
        db.n_groups = ng; db.top_k = top_k;
        uint64_t pairs = 0u;
        int rc = q4p_run_moe_group_batch_into(&db, pass == 0u ? g_fwd : g_rev, &pairs, &bl);
        if (rc != 0 || pairs != (uint64_t)big_b * top_k) {
            fprintf(stderr, "FAIL: %s big B=%u pass=%u rc=%d pairs=%llu\n", label, big_b, pass, rc, (unsigned long long)pairs);
            exit(1);
        }
        memcpy(pass == 0u ? h_fwd : h_rev, bl.h_streams_b, (size_t)big_b * hc * hs * 4u);
    }

    if (memcmp(h_ref, h_fwd, (size_t)big_b * hc * hs * 4u) != 0) {
        fprintf(stderr, "FAIL: %s big B=%u fwd differs from %uxB=32 ref\n", label, big_b, n_chunks);
        exit(1);
    }
    if (memcmp(h_fwd, h_rev, (size_t)big_b * hc * hs * 4u) != 0) {
        fprintf(stderr, "FAIL: %s big B=%u rev differs from fwd\n", label, big_b);
        exit(1);
    }

    munmap(exp_buf, exp_total);
}

static void verify_prefill_big_batch(void) {
    q4p_layout_t lay64, lay128, lay64m, lay128m, lay512f, lay512m;
    if (q4p_big_layout(64u, 2048u, 4u, 0u, &lay64) != 0) { fprintf(stderr, "FAIL: lay64\n"); exit(1); }
    if (lay64.scratch_off + (size_t)64u * 8u * 2048u * 4u > sizeof(g_prefill_l2)) { fprintf(stderr, "FAIL: lay64 exp_out\n"); exit(1); }
    if (q4p_big_layout(128u, 2048u, 4u, 0u, &lay128) != 0) { fprintf(stderr, "FAIL: lay128\n"); exit(1); }
    if (lay128.scratch_off + (size_t)128u * 8u * 2048u * 4u > sizeof(g_prefill_l2)) { fprintf(stderr, "FAIL: lay128 exp_out\n"); exit(1); }
    if (q4p_big_layout(64u, 2048u, 4u, 1u, &lay64m) != 0) { fprintf(stderr, "FAIL: lay64m\n"); exit(1); }
    if (lay64m.scratch_off + (size_t)64u * 8u * 2048u * 4u > sizeof(g_prefill_l2)) { fprintf(stderr, "FAIL: lay64m exp_out\n"); exit(1); }
    if (q4p_big_layout(128u, 2048u, 4u, 1u, &lay128m) != 0) { fprintf(stderr, "FAIL: lay128m\n"); exit(1); }
    if (lay128m.scratch_off + (size_t)128u * 8u * 2048u * 4u > sizeof(g_prefill_l2)) { fprintf(stderr, "FAIL: lay128m exp_out\n"); exit(1); }
    if (q4p_big_layout_ex(512u, 2048u, 4u, 0u, 1u, &lay512f) != 0) { fprintf(stderr, "FAIL: lay512f\n"); exit(1); }
    if (q4p_big_layout(512u, 2048u, 4u, 1u, &lay512m) == 0 &&
        lay512m.scratch_off + (size_t)512u * 8u * 2048u * 4u <= sizeof(g_prefill_l2)) {
        fprintf(stderr, "FAIL: lay512m unexpectedly fit g_prefill_l2\n");
        exit(1);
    }

    vp_ensure_init(0u);

    const uint32_t dt_q2g32[3] = {AEGON_EXP_DTYPE_Q2_G32, AEGON_EXP_DTYPE_Q2_G32, AEGON_EXP_DTYPE_Q2_G32};
    const uint32_t dt_q2g64[3] = {AEGON_EXP_DTYPE_Q2_G64, AEGON_EXP_DTYPE_Q2_G64, AEGON_EXP_DTYPE_Q2_G64};
    const uint32_t dt_q3g32[3] = {AEGON_EXP_DTYPE_Q3_G32, AEGON_EXP_DTYPE_Q3_G32, AEGON_EXP_DTYPE_Q3_G32};
    const uint32_t dt_mixed3[3] = {AEGON_EXP_DTYPE_Q2_G64, AEGON_EXP_DTYPE_Q2_G32, AEGON_EXP_DTYPE_Q3_G32};
    const uint32_t dt_mixed2[2] = {AEGON_EXP_DTYPE_Q2_G32, AEGON_EXP_DTYPE_Q3_G32};

    vp_verify_big_fmt_case("q2g32_b128_par", 2u, 128u, 2u, 3u, dt_q2g32, 8u);
    vp_verify_big_fmt_case("q2g64_b128_par", 3u, 128u, 2u, 3u, dt_q2g64, 8u);
    vp_verify_big_fmt_case("q3g32_b128_par", 4u, 128u, 2u, 3u, dt_q3g32, 8u);
    vp_verify_big_fmt_case("mixed_b64_par",  5u,  64u, 2u, 3u, dt_mixed3, 4u);

    vp_verify_big_fmt_case("q2g32_b64_seq", 2u, 64u, 1u, 2u, dt_q2g32, 2u);
    vp_verify_big_fmt_case("q2g64_b64_seq", 3u, 64u, 1u, 2u, dt_q2g64, 2u);
    vp_verify_big_fmt_case("q3g32_b64_seq", 4u, 64u, 1u, 2u, dt_q3g32, 2u);
    vp_verify_big_fmt_case("mixed_b64_seq", 5u, 64u, 1u, 2u, dt_mixed2, 2u);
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

    vp_ensure_init(1u);
    static float x_qkv[32u * 512u] __attribute__((aligned(128)));
    static float out1_clean[32u * 256u] __attribute__((aligned(128)));
    static float out2_clean[32u * 256u] __attribute__((aligned(128)));
    static float out3_clean[32u * 256u] __attribute__((aligned(128)));
    static float out1_mid[32u * 256u] __attribute__((aligned(128)));
    static float out2_mid[32u * 256u] __attribute__((aligned(128)));
    static float out3_mid[32u * 256u] __attribute__((aligned(128)));
    static float out2_hvx[32u * 256u] __attribute__((aligned(128)));
    static float out3_hvx[32u * 256u] __attribute__((aligned(128)));
    for (uint32_t i = 0u; i < 32u * 512u; i++) x_qkv[i] = vp_rng_f32(1.0f);
    const uint8_t *w_qs = slab + up_qs_off;
    const uint16_t *w_sc = (const uint16_t *)(slab + up_sc_off);
    const uint32_t m_rows = 256u, m_cols = 512u;

    dispatch_quant_xb_ex(x_qkv, batch, m_cols, qmask_for_mat(MAT_DTYPE_Q4_G32, 0u), 0u);
    dispatch_mat_gemm_b_ex(MAT_DTYPE_Q4_G32, 0u, w_qs, NULL, w_sc, m_rows, m_cols, batch, out2_hvx);
    memcpy(out3_hvx, out2_hvx, sizeof(out3_hvx));

    g_hmx_sim_fail_after = -1;
    if (!q4p_hmx_try_prep_act(1u, x_qkv, batch, m_cols)) { fprintf(stderr, "FAIL: prep_act clean\n"); exit(1); }
    int ok1 = q4p_hmx_try_mat_gemm_b(1u, MAT_DTYPE_Q4_G32, 0u, 0u, w_qs, NULL, w_sc, m_rows, m_cols, batch, out1_clean);
    int ok2 = q4p_hmx_try_mat_gemm_b(1u, MAT_DTYPE_Q4_G32, 0u, 0u, w_qs, NULL, w_sc, m_rows, m_cols, batch, out2_clean);
    int ok3 = q4p_hmx_try_mat_gemm_b(1u, MAT_DTYPE_Q4_G32, 0u, 0u, w_qs, NULL, w_sc, m_rows, m_cols, batch, out3_clean);
    if (!ok1 || !ok2 || !ok3) { fprintf(stderr, "FAIL: clean 3-matmul HMX (%d,%d,%d)\n", ok1, ok2, ok3); exit(1); }

    if (!q4p_hmx_try_prep_act(1u, x_qkv, batch, m_cols)) { fprintf(stderr, "FAIL: prep_act inelig\n"); exit(1); }
    int b1 = q4p_hmx_try_mat_gemm_b(1u, MAT_DTYPE_Q4_G32, 0u, 0u, w_qs, NULL, w_sc, m_rows, m_cols, batch, out1_mid);
    int b2 = q4p_hmx_try_mat_gemm_b(1u, MAT_DTYPE_Q4_G32, 0u, 6u, w_qs, NULL, w_sc, m_rows, m_cols, batch, out2_mid);
    if (!b2) {
        dispatch_quant_xb_ex(x_qkv, batch, m_cols, qmask_for_mat(MAT_DTYPE_Q4_G32, 0u), 0u);
        dispatch_mat_gemm_b_ex(MAT_DTYPE_Q4_G32, 0u, w_qs, NULL, w_sc, m_rows, m_cols, batch, out2_mid);
    }
    int b3 = q4p_hmx_try_mat_gemm_b(1u, MAT_DTYPE_Q4_G32, 0u, 0u, w_qs, NULL, w_sc, m_rows, m_cols, batch, out3_mid);
    if (!b1 || b2 || !b3) {
        fprintf(stderr, "FAIL: inelig-mid flags expected (1,0,1), got (%d,%d,%d)\n", b1, b2, b3);
        exit(1);
    }
    if (memcmp(out1_mid, out1_clean, sizeof(out1_clean)) != 0 ||
        memcmp(out2_mid, out2_hvx, sizeof(out2_hvx)) != 0 ||
        memcmp(out3_mid, out3_clean, sizeof(out3_clean)) != 0) {
        fprintf(stderr, "FAIL: inelig-mid output mismatch\n");
        exit(1);
    }
    printf("HMX_MID_INELIG: mat1=HMX exact, mat2=HVX exact, mat3=HMX exact (0 bit diffs)\n");

    g_hmx_sim_fail_after = 1;
    if (!q4p_hmx_try_prep_act(1u, x_qkv, batch, m_cols)) { fprintf(stderr, "FAIL: prep_act mid\n"); exit(1); }
    int f1 = q4p_hmx_try_mat_gemm_b(1u, MAT_DTYPE_Q4_G32, 0u, 0u, w_qs, NULL, w_sc, m_rows, m_cols, batch, out1_mid);
    int f2 = q4p_hmx_try_mat_gemm_b(1u, MAT_DTYPE_Q4_G32, 0u, 0u, w_qs, NULL, w_sc, m_rows, m_cols, batch, out2_mid);
    if (!f2) {
        dispatch_quant_xb_ex(x_qkv, batch, m_cols, qmask_for_mat(MAT_DTYPE_Q4_G32, 0u), 0u);
        dispatch_mat_gemm_b_ex(MAT_DTYPE_Q4_G32, 0u, w_qs, NULL, w_sc, m_rows, m_cols, batch, out2_mid);
    }
    int f3 = q4p_hmx_try_mat_gemm_b(1u, MAT_DTYPE_Q4_G32, 0u, 0u, w_qs, NULL, w_sc, m_rows, m_cols, batch, out3_mid);
    if (!f3) {
        dispatch_quant_xb_ex(x_qkv, batch, m_cols, qmask_for_mat(MAT_DTYPE_Q4_G32, 0u), 0u);
        dispatch_mat_gemm_b_ex(MAT_DTYPE_Q4_G32, 0u, w_qs, NULL, w_sc, m_rows, m_cols, batch, out3_mid);
    }
    g_hmx_sim_fail_after = -1;
    if (!f1 || f2) {
        fprintf(stderr, "FAIL: runtime-mid flags expected (1,0,*), got (%d,%d,%d)\n", f1, f2, f3);
        exit(1);
    }
    if (memcmp(out1_mid, out1_clean, sizeof(out1_clean)) != 0 ||
        memcmp(out2_mid, out2_hvx, sizeof(out2_hvx)) != 0 ||
        memcmp(out3_mid, f3 ? out3_clean : out3_hvx, sizeof(out3_clean)) != 0) {
        fprintf(stderr, "FAIL: runtime-mid output mismatch (f3=%d)\n", f3);
        exit(1);
    }
    printf("HMX_MID_FALLBACK: mat1=HMX exact, mat2=HVX fallback exact, mat3=%s exact (0 bit diffs)\n",
           f3 ? "HMX re-packed" : "HVX (latched off)");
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
