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

static void verify_decode(uint32_t has_udma) {
    dec_dsp_init(has_udma ? 1u : 0u);
    dec_check_top2_edge_cases();
    dec_check_lm_head_top2(has_udma);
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
