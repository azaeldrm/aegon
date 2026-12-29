#define _GNU_SOURCE
#define AEGON_HMX_HOST_SIM 1

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>

#include "aegon_dsp_skel.c"

#define MAKE_SCALAR(method, n_in, n_out) \
    ((((uint32_t)(method) & 0x1fu) << 24) | (((uint32_t)(n_in) & 0xffu) << 16) | (((uint32_t)(n_out) & 0xffu) << 8))

static void *xalloc_aligned(size_t align, size_t bytes) {
    void *p = NULL;
    size_t sz = (bytes + align - 1u) & ~(align - 1u);
    if (sz == 0u) sz = align;
    if (posix_memalign(&p, align, sz) != 0 || !p) {
        fprintf(stderr, "OOM allocating %zu bytes\n", sz);
        exit(99);
    }
    memset(p, 0, sz);
    return p;
}

static inline size_t align_up_sz(size_t v, size_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

static uint64_t rng_next(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static float rng_f32(uint64_t *s, float amp) {
    double u = (double)(rng_next(s) >> 11) * (1.0 / (double)(1ULL << 53));
    return (float)((u * 2.0 - 1.0) * (double)amp);
}

static uint32_t f32_to_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

static uint8_t *build_fitq_matrix(
    uint32_t code_id,
    uint32_t rows,
    uint32_t cols,
    uint32_t rot_in,
    uint32_t rot_out,
    float unit,
    float srow_amp,
    uint64_t *rng,
    size_t *out_bytes
) {
    size_t streams_bytes = 0u;
    if (code_id == FITQ_PLAIN8_CODE_ID) {
        streams_bytes = (size_t)rows * cols;
    } else {
        uint32_t nt_n = rows >> 4;
        uint32_t nt_k = cols >> 4;
        uint32_t w_words = g_fitq_codes[code_id].words_per_tile;
        streams_bytes = (size_t)nt_n * nt_k * w_words * 4u;
    }
    size_t srow_bytes = (size_t)rows * 4u;
    size_t in_sign_words = (rot_in > 1u) ? ((cols + 31u) >> 5) : 0u;
    size_t out_sign_words = (rot_out > 1u) ? ((rows + 31u) >> 5) : 0u;

    size_t off = FITQ_MATRIX_HEADER_BYTES;
    size_t streams_off = align_up_sz(off, 128u);
    off = streams_off + streams_bytes;
    size_t srow_off = align_up_sz(off, 128u);
    off = srow_off + srow_bytes;
    size_t in_signs_off = 0u;
    if (in_sign_words > 0u) {
        in_signs_off = align_up_sz(off, 128u);
        off = in_signs_off + in_sign_words * 4u;
    }
    size_t out_signs_off = 0u;
    if (out_sign_words > 0u) {
        out_signs_off = align_up_sz(off, 128u);
        off = out_signs_off + out_sign_words * 4u;
    }
    size_t total = align_up_sz(off, 128u);

    uint8_t *buf = (uint8_t *)xalloc_aligned(128u, total);
    fitq_matrix_hdr_t *hdr = (fitq_matrix_hdr_t *)buf;
    hdr->magic = FITQ_MATRIX_MAGIC;
    hdr->code_id = code_id;
    hdr->rows = rows;
    hdr->cols = cols;
    hdr->rot_in = rot_in;
    hdr->rot_out = rot_out;
    hdr->unit_bits = (code_id == FITQ_PLAIN8_CODE_ID) ? f32_to_bits(1.0f) : f32_to_bits(unit);
    hdr->flags = (code_id == FITQ_PLAIN8_CODE_ID) ? 0u : FITQ_EXPERT_FLAG_HVX_INTERLEAVED;
    hdr->streams_off_w = (uint32_t)(streams_off >> 2);
    hdr->srow_off_w = (uint32_t)(srow_off >> 2);
    hdr->in_signs_off_w = (uint32_t)(in_signs_off >> 2);
    hdr->out_signs_off_w = (uint32_t)(out_signs_off >> 2);

    if (code_id == FITQ_PLAIN8_CODE_ID) {
        uint8_t *u8 = buf + streams_off;
        for (size_t i = 0u; i < streams_bytes; i++) {
            u8[i] = (uint8_t)(rng_next(rng) & 255u);
        }
    } else {
        uint32_t *st = (uint32_t *)(buf + streams_off);
        size_t n_words = streams_bytes >> 2;
        for (size_t i = 0u; i < n_words; i++) {
            st[i] = (uint32_t)rng_next(rng);
        }
    }

    float *sr = (float *)(buf + srow_off);
    for (uint32_t r = 0u; r < rows; r++) {
        float mag = 0.5f + 0.5f * (float)((rng_next(rng) & 255u) / 255.0f);
        sr[r] = srow_amp * mag;
    }

    if (in_sign_words > 0u) {
        uint32_t *si = (uint32_t *)(buf + in_signs_off);
        for (size_t i = 0u; i < in_sign_words; i++) si[i] = (uint32_t)rng_next(rng);
    }
    if (out_sign_words > 0u) {
        uint32_t *so = (uint32_t *)(buf + out_signs_off);
        for (size_t i = 0u; i < out_sign_words; i++) so[i] = (uint32_t)rng_next(rng);
    }

    if (out_bytes) *out_bytes = total;
    return buf;
}

static void ref_expand_fitq_32rows_kchunk(
    uint16_t *dst,
    const uint8_t *rec,
    uint32_t r0,
    uint32_t cols,
    uint32_t k0,
    uint32_t k_len
) {
    const fitq_matrix_hdr_t *hdr = (const fitq_matrix_hdr_t *)rec;
    const uint32_t *words = (const uint32_t *)rec;
    const uint32_t *streams = words + hdr->streams_off_w;
    uint32_t code_id = hdr->code_id;
    uint32_t kt = k_len >> 5;
    int16_t cx2 = g_fitq_centre_x2[code_id];
    uint16_t half_ws = (code_id == FITQ_PLAIN8_CODE_ID)
        ? 0x2000u
        : f32_to_f16_bits(0.5f * fitq_f32_from_bits(hdr->unit_bits));
    float f_ws = emu_f16_to_f32(half_ws);

    uint8_t tile_q[256];
    uint32_t tw[64];
    uint32_t fwt[64];
    uint8_t blk[32][32];

    for (uint32_t g = 0u; g < kt; g++) {
        uint32_t kk0 = k0 + (g << 5);
        if (code_id == FITQ_PLAIN8_CODE_ID) {
            const uint8_t *u8 = (const uint8_t *)streams;
            for (uint32_t o = 0u; o < 32u; o++) {
                memcpy(blk[o], u8 + (size_t)(r0 + o) * cols + kk0, 32u);
            }
        } else {
            uint32_t nt_n = hdr->rows >> 4;
            uint32_t nt_k = cols >> 4;
            uint32_t w_words = g_fitq_codes[code_id].words_per_tile;
            uint32_t t_lo = r0 >> 4;
            uint32_t t0 = t_lo & ~31u;
            uint32_t g_tiles = (nt_n - t0 < 32u) ? (nt_n - t0) : 32u;
            size_t grp_off = (size_t)t0 * nt_k * w_words;
            for (uint32_t rh = 0u; rh < 2u; rh++) {
                uint32_t lane = (t_lo & 31u) + rh;
                for (uint32_t ch = 0u; ch < 2u; ch++) {
                    uint32_t kti = (kk0 >> 4) + ch;
                    for (uint32_t w = 0u; w < w_words; w++) {
                        tw[w] = streams[grp_off + ((size_t)kti * w_words + w) * g_tiles + lane];
                    }
                    fitq_decode_tile_q_scalar(code_id, tw, tile_q, fwt);
                    for (uint32_t tr = 0u; tr < 16u; tr++) {
                        memcpy(&blk[rh * 16u + tr][ch * 16u], tile_q + tr * 16u, 16u);
                    }
                }
            }
        }
        uint16_t *tile = dst + (size_t)g * 1024u;
        for (uint32_t p = 0u; p < 16u; p++) {
            for (uint32_t o = 0u; o < 32u; o++) {
                float v0 = (float)((int32_t)blk[o][2u * p + 0u] * 2 - (int32_t)cx2) * f_ws;
                float v1 = (float)((int32_t)blk[o][2u * p + 1u] * 2 - (int32_t)cx2) * f_ws;
                tile[p * 64u + 2u * o + 0u] = f32_to_f16_bits(v0);
                tile[p * 64u + 2u * o + 1u] = f32_to_f16_bits(v1);
            }
        }
    }
}

static void ref_fitq_gemm_f32(
    const uint8_t *rec,
    const float *x_in_b,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    float *out_b
) {
    const fitq_matrix_hdr_t *hdr = (const fitq_matrix_hdr_t *)rec;
    const uint32_t *words = (const uint32_t *)rec;
    const uint32_t *streams = words + hdr->streams_off_w;
    const float *s_row = (const float *)(words + hdr->srow_off_w);
    const uint32_t *in_signs = (hdr->rot_in > 1u) ? (words + hdr->in_signs_off_w) : NULL;
    const uint32_t *out_signs = (hdr->rot_out > 1u) ? (words + hdr->out_signs_off_w) : NULL;
    uint32_t code_id = hdr->code_id;
    float unit = (code_id == FITQ_PLAIN8_CODE_ID) ? 1.0f : fitq_f32_from_bits(hdr->unit_bits);
    float centre = (code_id == FITQ_PLAIN8_CODE_ID) ? 128.0f : g_fitq_codes[code_id].centre;

    float *x_rot_b = (float *)xalloc_aligned(128u, (size_t)batch * cols * 4u);
    for (uint32_t t = 0u; t < batch; t++) {
        fitq_fwht_transform_f32(
            x_in_b + (size_t)t * cols,
            x_rot_b + (size_t)t * cols,
            cols, hdr->rot_in, in_signs, 0u, 1u
        );
    }

    memset(out_b, 0, (size_t)batch * rows * 4u);
    if (code_id == FITQ_PLAIN8_CODE_ID) {
        const uint8_t *u8 = (const uint8_t *)streams;
        for (uint32_t r = 0u; r < rows; r++) {
            const uint8_t *rb = u8 + (size_t)r * cols;
            float sr = s_row[r];
            for (uint32_t t = 0u; t < batch; t++) {
                const float *xr = x_rot_b + (size_t)t * cols;
                float sum = 0.0f;
                for (uint32_t c = 0u; c < cols; c++) {
                    sum += ((float)rb[c] - centre) * xr[c];
                }
                out_b[(size_t)t * rows + r] = sr * sum;
            }
        }
    } else {
        uint32_t nt_n = rows >> 4;
        uint32_t nt_k = cols >> 4;
        uint32_t w_words = g_fitq_codes[code_id].words_per_tile;
        uint32_t tw[64];
        uint32_t fwt[64];
        uint8_t tile_q[256];
        for (uint32_t tg = 0u; tg < nt_n; tg++) {
            uint32_t t0 = tg & ~31u;
            uint32_t lane = tg & 31u;
            uint32_t g_tiles = (nt_n - t0 < 32u) ? (nt_n - t0) : 32u;
            size_t grp_off = (size_t)t0 * nt_k * w_words;
            uint32_t rbase = tg << 4;
            for (uint32_t kt = 0u; kt < nt_k; kt++) {
                uint32_t c0 = kt << 4;
                for (uint32_t w = 0u; w < w_words; w++) {
                    tw[w] = streams[grp_off + ((size_t)kt * w_words + w) * g_tiles + lane];
                }
                fitq_decode_tile_q_scalar(code_id, tw, tile_q, fwt);
                for (uint32_t tr = 0u; tr < 16u; tr++) {
                    uint32_t r = rbase + tr;
                    const uint8_t *qr = tile_q + tr * 16u;
                    for (uint32_t t = 0u; t < batch; t++) {
                        const float *xr = x_rot_b + (size_t)t * cols + c0;
                        float s = 0.0f;
                        for (uint32_t tc = 0u; tc < 16u; tc++) {
                            s += ((float)qr[tc] - centre) * xr[tc];
                        }
                        out_b[(size_t)t * rows + r] += s;
                    }
                }
            }
            for (uint32_t tr = 0u; tr < 16u; tr++) {
                uint32_t r = rbase + tr;
                float sru = s_row[r] * unit;
                for (uint32_t t = 0u; t < batch; t++) {
                    out_b[(size_t)t * rows + r] *= sru;
                }
            }
        }
    }

    if (hdr->rot_out > 1u) {
        for (uint32_t t = 0u; t < batch; t++) {
            float *dst = out_b + (size_t)t * rows;
            fitq_fwht_transform_f32(dst, dst, rows, hdr->rot_out, out_signs, 0u, 0u);
        }
    }
    free(x_rot_b);
}

typedef struct {
    double max_abs;
    double rel_l2;
    double cos_sim;
} err_stats_t;

static err_stats_t cmp_f32(const float *got, const float *ref, size_t n) {
    err_stats_t st = { 0.0, 0.0, 0.0 };
    double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double a = (double)got[i];
        double b = (double)ref[i];
        double d = fabs(a - b);
        if (d > st.max_abs) st.max_abs = d;
        dot += a * b;
        na += a * a;
        nb += b * b;
        diff2 += (a - b) * (a - b);
    }
    st.rel_l2 = (nb > 0.0) ? sqrt(diff2 / nb) : sqrt(diff2);
    st.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / sqrt(na * nb)) : 0.0;
    return st;
}

static void init_sim_dsp(uint32_t n_threads) {
    memset(&g_ctx, 0, sizeof(g_ctx));
    memset(&g_hmx, 0, sizeof(g_hmx));
    memset(&g_hmx_act, 0, sizeof(g_hmx_act));
    g_ctx.vtcm_bytes = 8u * 1024u * 1024u;
    g_ctx.vtcm_base = (uint8_t *)xalloc_aligned(4096u, g_ctx.vtcm_bytes);
    g_ctx.n_threads = n_threads;
    g_ctx.initialized = 1;
    g_ctx.xb_lohi_vtcm = (int8_t *)(g_ctx.vtcm_base + VTCM_XB_LOHI_OFF);
    g_ctx.xb_q3_vtcm = (int8_t *)(g_ctx.vtcm_base + VTCM_XB_Q3_OFF);
    g_ctx.xb_q2g64_vtcm = (int8_t *)(g_ctx.vtcm_base + VTCM_XB_Q2G64_OFF);
    g_ctx.xb_lohi_st_vtcm = (int8_t *)(g_ctx.vtcm_base + VTCM_XB_LOHI_ST_OFF);
    g_ctx.xb_q3_st_vtcm = (int8_t *)(g_ctx.vtcm_base + VTCM_XB_Q3_ST_OFF);
    g_ctx.x_lo = g_x_lo_l2[0];
    g_ctx.x_hi = g_x_hi_l2[0];
    g_ctx.x_q8 = g_x_q8_l2;
    g_ctx.x_sc_hf = g_x_sc_hf_l2[0];
    g_ctx.x_sc_f32 = g_x_sc_f32_l2[0];
    g_ctx.x_sum_x8 = g_x_sum_l2[0];
    g_hmx.vtcm_base = g_ctx.vtcm_base + VTCM_HMX_OFF;
    g_hmx.vtcm_bytes = VTCM_HMX_SIZE;
    g_hmx.ok = 1u;
    g_hmx.step = HMX_STEP_OK;
    g_hmx_sim_fail_after = -1;
}

static void free_sim_dsp(void) {
    free(g_ctx.vtcm_base);
    g_ctx.vtcm_base = NULL;
    g_hmx.vtcm_base = NULL;
    g_hmx.ok = 0u;
    g_ctx.initialized = 0;
}

static int test_tile_expand_exact(void) {
    uint64_t rng = 0x123456789ABCDEF0ULL;
    static const uint32_t codes[] = { 0u, 1u, 2u, 4u, 6u, 7u, 8u, 10u, 12u, 14u, 15u };
    uint32_t rows = 512u, cols = 256u;
    uint16_t *got = (uint16_t *)xalloc_aligned(128u, (size_t)(cols / 32u) * 2048u);
    uint16_t *ref = (uint16_t *)xalloc_aligned(128u, (size_t)(cols / 32u) * 2048u);
    int fails = 0;

    for (size_t ci = 0u; ci < sizeof(codes) / sizeof(codes[0]); ci++) {
        uint32_t cid = codes[ci];
        float unit = (cid == FITQ_PLAIN8_CODE_ID) ? 1.0f : 0.25f;
        uint8_t *rec = build_fitq_matrix(cid, rows, cols, 256u, 1u, unit, 0.02f, &rng, NULL);
        for (uint32_t r0 = 0u; r0 < rows; r0 += 96u) {
            if (r0 + 32u > rows) break;
            hmx_expand_fitq_32rows_kchunk(got, rec, r0, cols, 0u, cols, &g_hmx_thr_scratch[0]);
            ref_expand_fitq_32rows_kchunk(ref, rec, r0, cols, 0u, cols);
            if (memcmp(got, ref, (size_t)(cols / 32u) * 2048u) != 0) {
                fprintf(stderr, "FAIL tile_expand code_id=%u r0=%u mismatch\n", cid, r0);
                for (size_t i = 0u; i < (size_t)(cols / 32u) * 1024u; i++) {
                    if (got[i] != ref[i]) {
                        fprintf(stderr, "  first diff idx=%zu got=0x%04x ref=0x%04x\n", i, got[i], ref[i]);
                        break;
                    }
                }
                fails++;
            }
        }
        free(rec);
    }
    free(got);
    free(ref);
    if (fails == 0) {
        printf("PASS tile_expand bit-exact (%zu codes)\n", sizeof(codes) / sizeof(codes[0]));
    }
    return fails;
}

typedef struct {
    uint32_t code_id;
    uint32_t rows;
    uint32_t cols;
    uint32_t batch;
    uint32_t rot_in;
    uint32_t rot_out;
    uint32_t check_exact_ref;
    const char *label;
} gemm_case_t;

static int test_tile_gemm(void) {
    int fails = test_tile_expand_exact();
    uint64_t rng = 0xCAFEBABE55AA1122ULL;

    static const gemm_case_t cases[] = {
        { 4u,   512u,  1024u, 32u,  512u,    1u, 1u, "fq1p5_512x1024_b32_rin512" },
        { 6u,   512u,  1024u, 32u,  512u,  512u, 1u, "fq2_512x1024_b32_rin512_rout512" },
        { 7u,   512u,  1024u, 32u,  512u,  512u, 1u, "fq2p5_512x1024_b32_rin512_rout512" },
        { 8u,   512u,  1024u, 32u,  512u,    1u, 1u, "fq3_512x1024_b32_rin512" },
        { 10u,  512u,  1024u, 32u,  512u,  512u, 1u, "fq3p5_512x1024_b32_rin512_rout512" },
        { 14u,  512u,  1024u, 32u,  512u,  512u, 1u, "fq4_512x1024_b32_rin512_rout512" },
        { 15u,  512u,  1024u, 32u,  512u,    1u, 1u, "plain8_512x1024_b32_rin512" },
        { 15u,  512u,  1024u, 32u,  512u,  512u, 1u, "plain8_512x1024_b32_rin512_rout512" },
        { 6u,   512u,  1024u, 32u,    1u,    1u, 1u, "fq2_512x1024_b32_norot" },
        { 6u,  4096u,  4096u, 32u, 2048u,    1u, 0u, "granite_fq2_4096x4096_b32_rin2048" },
        { 6u,  4096u,  4096u, 64u, 2048u, 2048u, 0u, "granite_fq2_4096x4096_b64_rin2048_rout2048" },
        { 6u, 12800u,  4096u, 32u, 2048u,    1u, 0u, "granite_fq2_12800x4096_b32_rin2048" },
        { 6u,  4096u, 12800u, 32u,  512u,    1u, 0u, "granite_fq2_4096x12800_b32_rin512" },
        { 6u,  4096u, 12800u, 64u,  512u, 2048u, 0u, "granite_fq2_4096x12800_b64_rin512_rout2048" },
        { 6u,   512u, 16384u, 64u, 2048u,  512u, 1u, "multichunk_fq2_512x16384_b64_rin2048_rout512" },
        { 15u, 4096u,  4096u, 32u, 1024u,    1u, 0u, "granite_plain8_4096x4096_b32_rin1024" },
    };

    for (size_t i = 0u; i < sizeof(cases) / sizeof(cases[0]); i++) {
        const gemm_case_t *c = &cases[i];
        float unit = (c->code_id == FITQ_PLAIN8_CODE_ID) ? 1.0f : 0.0625f;
        float srow_amp = (c->code_id == FITQ_PLAIN8_CODE_ID) ? 0.002f : 0.05f;
        uint8_t *rec = build_fitq_matrix(c->code_id, c->rows, c->cols, c->rot_in, c->rot_out, unit, srow_amp, &rng, NULL);
        float *x_b = (float *)xalloc_aligned(128u, (size_t)c->batch * c->cols * 4u);
        float *y_hmx = (float *)xalloc_aligned(128u, (size_t)c->batch * c->rows * 4u);
        float *y_hvx = (float *)xalloc_aligned(128u, (size_t)c->batch * c->rows * 4u);
        for (size_t j = 0u; j < (size_t)c->batch * c->cols; j++) x_b[j] = rng_f32(&rng, 0.5f);

        g_hmx.ok = 1u;
        g_hmx_act.packed_valid = 0u;
        int ok = dispatch_hmx_fitq_gemm_b(rec, x_b, c->rows, c->cols, c->batch, y_hmx);
        if (!ok) {
            fprintf(stderr, "FAIL %s: dispatch_hmx_fitq_gemm_b returned 0\n", c->label);
            fails++;
        } else if (c->check_exact_ref) {
            float *y_ref = (float *)xalloc_aligned(128u, (size_t)c->batch * c->rows * 4u);
            dispatch_fitq_dense_gemm_hvx_b(rec, x_b, c->rows, c->cols, c->batch, y_hvx);
            ref_fitq_gemm_f32(rec, x_b, c->rows, c->cols, c->batch, y_ref);
            err_stats_t e_hmx = cmp_f32(y_hmx, y_ref, (size_t)c->batch * c->rows);
            err_stats_t e_hvx = cmp_f32(y_hvx, y_ref, (size_t)c->batch * c->rows);
            double hmx_tol = (c->code_id == 14u) ? 5e-3 : 3e-3;
            double hvx_tol = (c->rot_in > 1u) ? 2.5e-2 : 1e-4;
            int bad = (e_hmx.rel_l2 > hmx_tol || e_hmx.cos_sim < 0.9999
                       || e_hvx.rel_l2 > hvx_tol || e_hvx.cos_sim < 0.9995);
            printf("%s %s: hmx(rel=%.2e cos=%.6f max=%.2e) hvx(rel=%.2e cos=%.6f max=%.2e)\n",
                   bad ? "FAIL" : "PASS", c->label,
                   e_hmx.rel_l2, e_hmx.cos_sim, e_hmx.max_abs,
                   e_hvx.rel_l2, e_hvx.cos_sim, e_hvx.max_abs);
            if (bad) fails++;
            free(y_ref);
        } else {
            uint32_t probe_b = (c->batch > 4u) ? 4u : c->batch;
            float *y_hvx_p = (float *)xalloc_aligned(128u, (size_t)probe_b * c->rows * 4u);
            dispatch_fitq_dense_gemm_hvx_b(rec, x_b, c->rows, c->cols, probe_b, y_hvx_p);
            err_stats_t e = cmp_f32(y_hmx, y_hvx_p, (size_t)probe_b * c->rows);
            int bad = (e.rel_l2 > 2.5e-2 || e.cos_sim < 0.9995);
            printf("%s %s: hmx_vs_hvx(probe_b=%u rel=%.2e cos=%.6f max=%.2e)\n",
                   bad ? "FAIL" : "PASS", c->label, probe_b, e.rel_l2, e.cos_sim, e.max_abs);
            if (bad) fails++;
            free(y_hvx_p);
        }

        free(rec);
        free(x_b);
        free(y_hmx);
        free(y_hvx);
    }

    {
        uint32_t rows = 512u, cols = 1024u, batch = 32u;
        uint8_t *rec = build_fitq_matrix(6u, rows, cols, 512u, 512u, 0.0625f, 0.05f, &rng, NULL);
        float *x_b = (float *)xalloc_aligned(128u, (size_t)batch * cols * 4u);
        float *y_fb = (float *)xalloc_aligned(128u, (size_t)batch * rows * 4u);
        float *y_hvx = (float *)xalloc_aligned(128u, (size_t)batch * rows * 4u);
        for (size_t j = 0u; j < (size_t)batch * cols; j++) x_b[j] = rng_f32(&rng, 0.5f);
        dispatch_fitq_dense_gemm_hvx_b(rec, x_b, rows, cols, batch, y_hvx);

        uint64_t hmx_counts[2] = { 0u, 0u };
        g_hmx.ok = 1u;
        g_hmx.step = HMX_STEP_OK;
        g_hmx_act.packed_valid = 0u;
        g_hmx_sim_fail_after = 0;
        qwen35_prefill_mat(MAT_DTYPE_FITQ, 0u, 0u, rec, NULL, NULL, x_b, rows, cols, batch, y_fb, hmx_counts);
        err_stats_t e = cmp_f32(y_fb, y_hvx, (size_t)batch * rows);
        int bad = (hmx_counts[0] != 0u || hmx_counts[1] != 1u || g_hmx.ok != 0u || e.max_abs > 1e-6);
        printf("%s runtime_fail_fallback: ok=%u hmx_ok=%llu hmx_fb=%llu max=%.2e\n",
               bad ? "FAIL" : "PASS", g_hmx.ok,
               (unsigned long long)hmx_counts[0], (unsigned long long)hmx_counts[1], e.max_abs);
        if (bad) fails++;
        g_hmx.ok = 1u;
        g_hmx.step = HMX_STEP_OK;
        g_hmx_sim_fail_after = -1;
        free(rec);
        free(x_b);
        free(y_fb);
        free(y_hvx);
    }

    return fails;
}

static size_t append_blob(uint8_t *slab, size_t *off, const void *src, size_t bytes) {
    size_t pos = align_up_sz(*off, 128u);
    memcpy(slab + pos, src, bytes);
    *off = pos + bytes;
    return pos;
}

static int test_gqa_e2e(void) {
    uint64_t rng = 0x20261229ULL;
    const uint32_t num_layers = 2u;
    const uint32_t hs = 512u;
    const uint32_t inter = 1024u;
    const uint32_t n_heads = 8u;
    const uint32_t n_kv = 4u;
    const uint32_t hd = 64u;
    const uint32_t q_dim = n_heads * hd;
    const uint32_t kv_dim = n_kv * hd;
    const uint32_t kv_cap = 64u;
    const uint32_t batch = 32u;

    size_t slab_cap = 32u * 1024u * 1024u;
    uint8_t *slab = (uint8_t *)xalloc_aligned(128u, slab_cap);
    size_t slab_off = 0u;

    qwen35_slab_desc_t sd;
    memset(&sd, 0, sizeof(sd));
    sd.num_layers = num_layers;
    sd.pos = 0u;
    sd.hidden_size = hs;
    sd.intermediate_size = inter;
    sd.num_heads = n_heads;
    sd.num_kv_heads = n_kv;
    sd.head_dim = hd;
    sd.rotary_dim = hd;
    sd.kv_capacity = kv_cap;
    sd.rms_norm_eps = 1e-5f;
    sd.attention_scale = 1.0f / sqrtf((float)hd);
    sd.flags = QWEN35_SLAB_FLAG_QK_NORM;

    size_t state_off = 0u;
    static const uint32_t mat_codes[2][7] = {
        { 6u, 7u, 8u, 6u, 6u, 8u, 15u },
        { 15u, 6u, 7u, 8u, 7u, 6u, 6u },
    };
    static const uint32_t mat_rout[2][7] = {
        { 512u, 256u, 256u, 512u, 512u, 1u, 512u },
        { 1u, 256u, 1u, 512u, 1u, 512u, 1u },
    };

    float *norm_tmp = (float *)xalloc_aligned(128u, hs * 4u);
    for (uint32_t li = 0u; li < num_layers; li++) {
        qwen35_layer_desc_t *L = &sd.layers[li];
        L->layer_idx = li;
        L->is_full_attn = QWEN35_LAYER_FULL_ATTN;
        L->fitq_mask = 0x7Fu;

        for (uint32_t i = 0u; i < hs; i++) norm_tmp[i] = 0.8f + 0.4f * ((float)(rng_next(&rng) & 255u) / 255.0f);
        L->attn_norm_off = (uint32_t)append_blob(slab, &slab_off, norm_tmp, hs * 4u);
        for (uint32_t i = 0u; i < hs; i++) norm_tmp[i] = 0.8f + 0.4f * ((float)(rng_next(&rng) & 255u) / 255.0f);
        L->post_attn_norm_off = (uint32_t)append_blob(slab, &slab_off, norm_tmp, hs * 4u);
        for (uint32_t i = 0u; i < hd; i++) norm_tmp[i] = 0.8f + 0.4f * ((float)(rng_next(&rng) & 255u) / 255.0f);
        L->q_norm_off = (uint32_t)append_blob(slab, &slab_off, norm_tmp, hd * 4u);
        for (uint32_t i = 0u; i < hd; i++) norm_tmp[i] = 0.8f + 0.4f * ((float)(rng_next(&rng) & 255u) / 255.0f);
        L->k_norm_off = (uint32_t)append_blob(slab, &slab_off, norm_tmp, hd * 4u);

        uint32_t mr[7] = { q_dim, kv_dim, kv_dim, hs, inter, inter, hs };
        uint32_t mc[7] = { hs, hs, hs, q_dim, hs, hs, inter };
        uint32_t *offs[7] = {
            &L->q_qs_off, &L->k_qs_off, &L->v_qs_off, &L->o_qs_off,
            &L->ffn_gate_qs_off, &L->ffn_up_qs_off, &L->ffn_down_qs_off
        };
        for (uint32_t s = 0u; s < 7u; s++) {
            uint32_t cid = mat_codes[li][s];
            float unit = (cid == FITQ_PLAIN8_CODE_ID) ? 1.0f : 0.0625f;
            float srow_amp = (cid == FITQ_PLAIN8_CODE_ID) ? 0.0005f : 0.008f;
            size_t mb = 0u;
            uint8_t *m = build_fitq_matrix(cid, mr[s], mc[s], 256u, mat_rout[li][s], unit, srow_amp, &rng, &mb);
            *offs[s] = (uint32_t)append_blob(slab, &slab_off, m, mb);
            free(m);
        }

        size_t kv_bytes = (size_t)n_kv * kv_cap * hd * 2u;
        L->kv_k_off = (uint32_t)state_off;
        state_off += align_up_sz(kv_bytes, 128u);
        L->kv_v_off = (uint32_t)state_off;
        state_off += align_up_sz(kv_bytes, 128u);
    }
    free(norm_tmp);
    if (slab_off > slab_cap) {
        fprintf(stderr, "FAIL: slab overflow %zu > %zu\n", slab_off, slab_cap);
        free(slab);
        return 1;
    }

    float *aux_all = (float *)xalloc_aligned(128u, (size_t)batch * 128u * 4u);
    for (uint32_t t = 0u; t < batch; t++) {
        float *c = aux_all + (size_t)t * 128u;
        float *s = c + 64u;
        for (uint32_t j = 0u; j < hd / 2u; j++) {
            float ang = (float)t * powf(10000.0f, -2.0f * (float)j / (float)hd);
            c[j] = cosf(ang);
            s[j] = sinf(ang);
        }
    }

    float *h_in = (float *)xalloc_aligned(128u, (size_t)batch * hs * 4u);
    for (size_t i = 0u; i < (size_t)batch * hs; i++) h_in[i] = rng_f32(&rng, 0.5f);

    uint8_t *st_hmx = (uint8_t *)xalloc_aligned(128u, state_off);
    uint8_t *st_hvx = (uint8_t *)xalloc_aligned(128u, state_off);
    uint8_t *st_b1  = (uint8_t *)xalloc_aligned(128u, state_off);
    float *out_hmx = (float *)xalloc_aligned(128u, (size_t)batch * hs * 4u);
    float *out_hvx = (float *)xalloc_aligned(128u, (size_t)batch * hs * 4u);
    float *out_b1  = (float *)xalloc_aligned(128u, (size_t)batch * hs * 4u);

    uint64_t sub_ticks[3] = { 0u, 0u, 0u };
    uint64_t hmx_counts[2] = { 0u, 0u };
    uint64_t attn_sub[4] = { 0u, 0u, 0u, 0u };
    uint64_t dn_sub[4] = { 0u, 0u, 0u, 0u };

    g_hmx.ok = 1u;
    g_hmx.step = HMX_STEP_OK;
    g_hmx_act.packed_valid = 0u;
    memcpy(g_prefill_l2, h_in, (size_t)batch * hs * 4u);
    int rc_hmx = run_qwen35_slab_batch_hmx_body(
        slab, &sd, 0u, batch, aux_all, st_hmx, sub_ticks, hmx_counts, attn_sub, dn_sub
    );
    memcpy(out_hmx, g_prefill_l2, (size_t)batch * hs * 4u);

    g_hmx.ok = 0u;
    g_hmx.step = HMX_STEP_DISABLED;
    memcpy(g_prefill_l2, h_in, (size_t)batch * hs * 4u);
    int rc_hvx = run_qwen35_slab_batch_body(
        slab, &sd, 0u, batch, aux_all, st_hvx, NULL, 0u, sub_ticks
    );
    memcpy(out_hvx, g_prefill_l2, (size_t)batch * hs * 4u);

    for (uint32_t t = 0u; t < batch; t++) {
        memcpy(g_l2_scratch, h_in + (size_t)t * hs, (size_t)hs * 4u);
        run_qwen35_slab_b1_body(slab, &sd, t, aux_all + (size_t)t * 128u, st_b1, sub_ticks);
        memcpy(out_b1 + (size_t)t * hs, g_l2_scratch, (size_t)hs * 4u);
    }

    err_stats_t e_hmx_hvx = cmp_f32(out_hmx, out_hvx, (size_t)batch * hs);
    err_stats_t e_hmx_b1  = cmp_f32(out_hmx, out_b1, (size_t)batch * hs);
    err_stats_t e_hvx_b1  = cmp_f32(out_hvx, out_b1, (size_t)batch * hs);

    int bad = (rc_hmx != 0 || rc_hvx != 0
               || hmx_counts[0] != 14u || hmx_counts[1] != 0u
               || e_hmx_hvx.cos_sim < 0.9999 || e_hmx_hvx.rel_l2 > 2e-2
               || e_hmx_b1.cos_sim < 0.9999 || e_hmx_b1.rel_l2 > 2e-2
               || e_hvx_b1.max_abs > 1e-4);
    printf("%s gqa_e2e: rc=(%d,%d) hmx_counts=(%llu,%llu) hmx_vs_hvx(rel=%.2e cos=%.6f max=%.2e) hmx_vs_b1(rel=%.2e cos=%.6f max=%.2e) hvx_vs_b1(max=%.2e)\n",
           bad ? "FAIL" : "PASS", rc_hmx, rc_hvx,
           (unsigned long long)hmx_counts[0], (unsigned long long)hmx_counts[1],
           e_hmx_hvx.rel_l2, e_hmx_hvx.cos_sim, e_hmx_hvx.max_abs,
           e_hmx_b1.rel_l2, e_hmx_b1.cos_sim, e_hmx_b1.max_abs,
           e_hvx_b1.max_abs);

    free(slab);
    free(aux_all);
    free(h_in);
    free(st_hmx);
    free(st_hvx);
    free(st_b1);
    free(out_hmx);
    free(out_hvx);
    free(out_b1);
    return bad ? 1 : 0;
}

static uint8_t *read_file_aligned(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "FAIL: cannot open %s for reading\n", path);
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long sz = ftell(f);
    if (sz < 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    size_t len = (size_t)sz;
    uint8_t *buf = (uint8_t *)xalloc_aligned(128u, len > 0u ? len : 128u);
    if (len > 0u && fread(buf, 1u, len, f) != len) {
        fprintf(stderr, "FAIL: short read from %s\n", path);
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *out_len = len;
    return buf;
}

static int write_file_exact(const char *path, const void *buf, size_t len) {
    FILE *f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "FAIL: cannot open %s for writing\n", path);
        return 1;
    }
    if (len > 0u && fwrite(buf, 1u, len, f) != len) {
        fprintf(stderr, "FAIL: short write to %s\n", path);
        fclose(f);
        return 1;
    }
    fclose(f);
    return 0;
}

static int verify_slab_from_files(
    const char *desc_path,
    const char *slab_path,
    const char *aux_path,
    const char *h_in_path,
    const char *h_out_hmx_path,
    const char *h_out_hvx_path,
    const char *h_out_b1_path
) {
    size_t desc_len = 0u, slab_len = 0u, aux_len = 0u, h_in_len = 0u;
    uint8_t *desc_raw = read_file_aligned(desc_path, &desc_len);
    uint8_t *slab = read_file_aligned(slab_path, &slab_len);
    uint8_t *aux_raw = read_file_aligned(aux_path, &aux_len);
    uint8_t *h_in_raw = read_file_aligned(h_in_path, &h_in_len);
    if (!desc_raw || !slab || !aux_raw || !h_in_raw) {
        free(desc_raw); free(slab); free(aux_raw); free(h_in_raw);
        return 1;
    }
    if (desc_len != sizeof(qwen35_slab_desc_t)) {
        fprintf(stderr, "FAIL: desc size %zu != sizeof(qwen35_slab_desc_t)=%zu\n",
                desc_len, sizeof(qwen35_slab_desc_t));
        free(desc_raw); free(slab); free(aux_raw); free(h_in_raw);
        return 1;
    }

    qwen35_slab_desc_t sd;
    memcpy(&sd, desc_raw, sizeof(sd));
    free(desc_raw);

    if (sd.hidden_size == 0u || (aux_len % (128u * 4u)) != 0u) {
        fprintf(stderr, "FAIL: invalid hidden_size=%u or aux_len=%zu\n", sd.hidden_size, aux_len);
        free(slab); free(aux_raw); free(h_in_raw);
        return 1;
    }
    uint32_t batch = (uint32_t)(aux_len / (128u * 4u));
    if (sd.flags & QWEN35_SLAB_FLAG_DUAL_ROPE) {
        if ((batch & 1u) != 0u) {
            free(slab); free(aux_raw); free(h_in_raw);
            return 1;
        }
        batch >>= 1;
    }
    size_t h_bytes = (size_t)batch * sd.hidden_size * 4u;
    if (batch == 0u || batch > HMX_MAX_BATCH || h_in_len != h_bytes) {
        fprintf(stderr, "FAIL: batch=%u h_in_len=%zu != expected=%zu\n", batch, h_in_len, h_bytes);
        free(slab); free(aux_raw); free(h_in_raw);
        return 1;
    }

    size_t kv_fmt_bytes = (sd.flags & QWEN35_SLAB_FLAG_KV_Q8)
        ? ((size_t)sd.num_kv_heads * sd.kv_capacity * (sd.head_dim + (sd.head_dim >> 5) * 2u))
        : ((size_t)sd.num_kv_heads * sd.kv_capacity * sd.head_dim * 2u);
    size_t state_bytes = 0u;
    for (uint32_t li = 0u; li < sd.num_layers; li++) {
        const qwen35_layer_desc_t *L = &sd.layers[li];
        size_t end_k = (size_t)L->kv_k_off + align_up_sz(kv_fmt_bytes, 128u);
        size_t end_v = (size_t)L->kv_v_off + align_up_sz(kv_fmt_bytes, 128u);
        if (end_k > state_bytes) state_bytes = end_k;
        if (end_v > state_bytes) state_bytes = end_v;
    }
    if (state_bytes == 0u) state_bytes = 128u;

    const float *aux_all = (const float *)aux_raw;
    const float *h_in = (const float *)h_in_raw;
    uint8_t *st_hmx = (uint8_t *)xalloc_aligned(128u, state_bytes);
    uint8_t *st_hvx = (uint8_t *)xalloc_aligned(128u, state_bytes);
    uint8_t *st_b1  = (uint8_t *)xalloc_aligned(128u, state_bytes);
    float *out_hmx = (float *)xalloc_aligned(128u, h_bytes);
    float *out_hvx = (float *)xalloc_aligned(128u, h_bytes);
    float *out_b1  = (float *)xalloc_aligned(128u, h_bytes);

    uint64_t sub_ticks[3] = { 0u, 0u, 0u };
    uint64_t hmx_counts[2] = { 0u, 0u };
    uint64_t attn_sub[4] = { 0u, 0u, 0u, 0u };
    uint64_t dn_sub[4] = { 0u, 0u, 0u, 0u };

    g_hmx.ok = 1u;
    g_hmx.step = HMX_STEP_OK;
    g_hmx_act.packed_valid = 0u;
    memcpy(g_prefill_l2, h_in, h_bytes);
    int rc_hmx = run_qwen35_slab_batch_hmx_body(
        slab, &sd, sd.pos, batch, aux_all, st_hmx, sub_ticks, hmx_counts, attn_sub, dn_sub
    );
    memcpy(out_hmx, g_prefill_l2, h_bytes);

    g_hmx.ok = 0u;
    g_hmx.step = HMX_STEP_DISABLED;
    memcpy(g_prefill_l2, h_in, h_bytes);
    int rc_hvx = run_qwen35_slab_batch_body(
        slab, &sd, sd.pos, batch, aux_all, st_hvx, NULL, 0u, sub_ticks
    );
    memcpy(out_hvx, g_prefill_l2, h_bytes);

    for (uint32_t t = 0u; t < batch; t++) {
        memcpy(g_l2_scratch, h_in + (size_t)t * sd.hidden_size, (size_t)sd.hidden_size * 4u);
        run_qwen35_slab_b1_body(slab, &sd, sd.pos + t, aux_all + (size_t)t * 128u, st_b1, sub_ticks);
        memcpy(out_b1 + (size_t)t * sd.hidden_size, g_l2_scratch, (size_t)sd.hidden_size * 4u);
    }

    int werr = 0;
    werr |= write_file_exact(h_out_hmx_path, out_hmx, h_bytes);
    werr |= write_file_exact(h_out_hvx_path, out_hvx, h_bytes);
    werr |= write_file_exact(h_out_b1_path, out_b1, h_bytes);

    printf("VERIFY_SLAB rc=(%d,%d) hmx_counts=(%llu,%llu) batch=%u hs=%u layers=%u\n",
           rc_hmx, rc_hvx,
           (unsigned long long)hmx_counts[0], (unsigned long long)hmx_counts[1],
           batch, sd.hidden_size, sd.num_layers);

    free(slab); free(aux_raw); free(h_in_raw);
    free(st_hmx); free(st_hvx); free(st_b1);
    free(out_hmx); free(out_hvx); free(out_b1);
    return (rc_hmx != 0 || rc_hvx != 0 || werr != 0) ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "--verify-slab") == 0) {
        if (argc != 9) {
            fprintf(stderr, "usage: %s --verify-slab <desc> <slab> <aux> <h_in> <out_hmx> <out_hvx> <out_b1>\n", argv[0]);
            return 2;
        }
        init_sim_dsp(4u);
        int rc = verify_slab_from_files(argv[2], argv[3], argv[4], argv[5], argv[6], argv[7], argv[8]);
        free_sim_dsp();
        return rc;
    }
    int do_tile = 0, do_gqa = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--tile-gemm") == 0) do_tile = 1;
        else if (strcmp(argv[i], "--gqa-e2e") == 0) do_gqa = 1;
    }
    if (!do_tile && !do_gqa) {
        do_tile = 1;
        do_gqa = 1;
    }

    init_sim_dsp(4u);
    int fails = 0;
    if (do_tile) fails += test_tile_gemm();
    if (do_gqa) fails += test_gqa_e2e();
    free_sim_dsp();

    if (fails != 0) {
        fprintf(stderr, "TOTAL FAILS: %d\n", fails);
        return 1;
    }
    printf("ALL PASSED\n");
    return 0;
}
