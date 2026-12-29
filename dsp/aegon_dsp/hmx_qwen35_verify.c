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

static inline int dsp_invoke(uint32_t sc, remote_arg *pra) {
    return aegon_dsp_skel_handle_invoke(1u, sc, pra);
}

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

static void fill_q4_matrix(uint8_t *qs, uint16_t *sc, uint32_t rows, uint32_t cols, uint64_t *rng, float sc_amp) {
    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    for (uint32_t r = 0u; r < rows; r++) {
        uint8_t *qr = qs + (size_t)r * q_stride;
        uint16_t *sr = sc + (size_t)r * n_groups;
        for (uint32_t g = 0u; g < n_groups; g++) {
            float s = (0.25f + 0.75f * (float)((rng_next(rng) & 255u) / 255.0f)) * sc_amp;
            sr[g] = f32_to_f16_bits(s);
            for (uint32_t j = 0u; j < 16u; j++) {
                uint32_t q0 = 1u + (uint32_t)(rng_next(rng) % 15u);
                uint32_t q1 = 1u + (uint32_t)(rng_next(rng) % 15u);
                qr[g * 16u + j] = (uint8_t)((q1 << 4) | q0);
            }
        }
    }
}

static void stripe_q4_rows(const uint8_t *src, uint8_t *dst, uint32_t rows, uint32_t cols) {
    uint32_t q_stride = cols >> 1;
    uint32_t n_hvx = cols >> 8;
    uint32_t n_blk32 = n_hvx >> 2;
    for (uint32_t r = 0u; r < rows; r++) {
        const uint8_t *sr = src + (size_t)r * q_stride;
        uint8_t *dr = dst + (size_t)r * q_stride;
        size_t off = 0u;
        for (uint32_t b = 0u; b < n_blk32; b++) {
            const uint32_t *su = (const uint32_t *)(sr + off);
            uint32_t *du = (uint32_t *)(dr + off);
            for (uint32_t g = 0u; g < 32u; g++) {
                for (uint32_t w = 0u; w < 4u; w++) {
                    du[w * 32u + g] = su[g * 4u + w];
                }
            }
            off += 512u;
        }
        if ((n_hvx & 2u) != 0u) {
            const uint32_t *su = (const uint32_t *)(sr + off);
            uint32_t *du = (uint32_t *)(dr + off);
            for (uint32_t g = 0u; g < 16u; g++) {
                for (uint32_t w = 0u; w < 4u; w++) {
                    du[w * 16u + g] = su[g * 4u + w];
                }
            }
            off += 256u;
        }
        if ((n_hvx & 1u) != 0u) {
            memcpy(dr + off, sr + off, 128u);
        }
    }
}

static void fill_q3_matrix(uint8_t *lo2, uint8_t *hi1, uint16_t *sc, uint32_t rows, uint32_t cols, uint64_t *rng, float sc_amp) {
    uint32_t lo2_stride = cols >> 2;
    uint32_t hi1_stride = cols >> 3;
    uint32_t n_groups = cols >> 5;
    for (uint32_t r = 0u; r < rows; r++) {
        uint8_t *lr = lo2 + (size_t)r * lo2_stride;
        uint8_t *hr = hi1 + (size_t)r * hi1_stride;
        uint16_t *sr = sc + (size_t)r * n_groups;
        for (uint32_t g = 0u; g < n_groups; g++) {
            float s = (0.25f + 0.75f * (float)((rng_next(rng) & 255u) / 255.0f)) * sc_amp;
            sr[g] = f32_to_f16_bits(s);
            uint32_t u[32];
            for (uint32_t m = 0u; m < 32u; m++) u[m] = (uint32_t)(rng_next(rng) & 7u);
            for (uint32_t j = 0u; j < 8u; j++) {
                lr[g * 8u + j] = (uint8_t)(
                    (u[j] & 3u)
                    | ((u[j + 8u] & 3u) << 2)
                    | ((u[j + 16u] & 3u) << 4)
                    | ((u[j + 24u] & 3u) << 6)
                );
            }
            for (uint32_t k = 0u; k < 4u; k++) {
                uint32_t j0 = k * 2u;
                uint32_t j1 = j0 + 1u;
                uint32_t lo_n = ((u[j0] >> 2) & 1u)
                    | (((u[j0 + 8u] >> 2) & 1u) << 1)
                    | (((u[j0 + 16u] >> 2) & 1u) << 2)
                    | (((u[j0 + 24u] >> 2) & 1u) << 3);
                uint32_t hi_n = ((u[j1] >> 2) & 1u)
                    | (((u[j1 + 8u] >> 2) & 1u) << 1)
                    | (((u[j1 + 16u] >> 2) & 1u) << 2)
                    | (((u[j1 + 24u] >> 2) & 1u) << 3);
                hr[g * 4u + k] = (uint8_t)(lo_n | (hi_n << 4));
            }
        }
    }
}

static void q3_gemm_f64_ref(
    const uint8_t *lo2_plain, const uint8_t *hi1_plain, const uint16_t *sc,
    const float *x, uint32_t rows, uint32_t cols, uint32_t batch,
    float *y_ref
) {
    uint32_t lo_stride = cols >> 2;
    uint32_t hi_stride = cols >> 3;
    uint32_t n_groups = cols >> 5;
    double *w_row = (double *)malloc((size_t)cols * sizeof(double));
    for (uint32_t r = 0u; r < rows; r++) {
        const uint8_t *lr = lo2_plain + (size_t)r * lo_stride;
        const uint8_t *hr = hi1_plain + (size_t)r * hi_stride;
        const uint16_t *sr = sc + (size_t)r * n_groups;
        for (uint32_t g = 0u; g < n_groups; g++) {
            double s = (double)emu_f16_to_f32(sr[g]);
            for (uint32_t j = 0u; j < 8u; j++) {
                uint8_t lb = lr[g * 8u + j];
                uint8_t hb = hr[g * 4u + (j >> 1)];
                uint32_t nib = (j & 1u) ? (uint32_t)(hb >> 4) : (uint32_t)(hb & 0x0fu);
                uint32_t u0 = (uint32_t)(lb & 3u) | ((nib & 1u) << 2);
                uint32_t u1 = (uint32_t)((lb >> 2) & 3u) | (((nib >> 1) & 1u) << 2);
                uint32_t u2 = (uint32_t)((lb >> 4) & 3u) | (((nib >> 2) & 1u) << 2);
                uint32_t u3 = (uint32_t)((lb >> 6) & 3u) | (((nib >> 3) & 1u) << 2);
                w_row[g * 32u + j + 0u]  = ((double)u0 - 3.5) * s;
                w_row[g * 32u + j + 8u]  = ((double)u1 - 3.5) * s;
                w_row[g * 32u + j + 16u] = ((double)u2 - 3.5) * s;
                w_row[g * 32u + j + 24u] = ((double)u3 - 3.5) * s;
            }
        }
        for (uint32_t t = 0u; t < batch; t++) {
            const float *xt = x + (size_t)t * cols;
            double acc = 0.0;
            for (uint32_t c = 0u; c < cols; c++) {
                acc += (double)xt[c] * w_row[c];
            }
            y_ref[(size_t)t * rows + r] = (float)acc;
        }
    }
    free(w_row);
}

static void q4_gemm_f64_ref(
    const uint8_t *qs_plain, const uint16_t *sc,
    const float *x, uint32_t rows, uint32_t cols, uint32_t batch,
    float *y_ref
) {
    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    double *w_row = (double *)malloc((size_t)cols * sizeof(double));
    for (uint32_t r = 0u; r < rows; r++) {
        const uint8_t *qr = qs_plain + (size_t)r * q_stride;
        const uint16_t *sr = sc + (size_t)r * n_groups;
        for (uint32_t g = 0u; g < n_groups; g++) {
            double s = (double)emu_f16_to_f32(sr[g]);
            for (uint32_t j = 0u; j < 16u; j++) {
                uint8_t byte = qr[g * 16u + j];
                w_row[g * 32u + j]       = (double)((int32_t)(byte & 0x0fu) - 8) * s;
                w_row[g * 32u + j + 16u] = (double)((int32_t)(byte >> 4) - 8) * s;
            }
        }
        for (uint32_t t = 0u; t < batch; t++) {
            const float *xt = x + (size_t)t * cols;
            double acc = 0.0;
            for (uint32_t c = 0u; c < cols; c++) {
                acc += (double)xt[c] * w_row[c];
            }
            y_ref[(size_t)t * rows + r] = (float)acc;
        }
    }
    free(w_row);
}

static void compute_diff_stats(
    const float *a, const float *b, size_t n,
    double *out_max_abs, double *out_rel_rms
) {
    double max_abs = 0.0, sum_err2 = 0.0, sum_ref2 = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double da = (double)a[i];
        double db = (double)b[i];
        double e = fabs(da - db);
        if (e > max_abs) max_abs = e;
        sum_err2 += e * e;
        sum_ref2 += db * db;
    }
    *out_max_abs = max_abs;
    *out_rel_rms = (sum_ref2 > 0.0) ? sqrt(sum_err2 / sum_ref2) : sqrt(sum_err2);
}

static int call_op_init(uint32_t n_threads, uint32_t vtcm_bytes, uint32_t enable_hmx, uint64_t out[6]) {
    uint32_t params[4] = { n_threads, vtcm_bytes, 0u, enable_hmx };
    remote_arg pra[2];
    pra[0].buf.pv = params;
    pra[0].buf.nLen = sizeof(params);
    pra[1].buf.pv = out;
    pra[1].buf.nLen = 6u * sizeof(uint64_t);
    return dsp_invoke(MAKE_SCALAR(2u, 1u, 1u), pra);
}

static size_t slab_alloc_f32(uint8_t *slab, size_t *cursor, uint32_t len, uint64_t *rng, float base, float amp) {
    *cursor = align_up_sz(*cursor, 128u);
    size_t off = *cursor;
    float *p = (float *)(slab + off);
    for (uint32_t i = 0u; i < len; i++) {
        p[i] = base + rng_f32(rng, amp);
    }
    *cursor += (size_t)len * sizeof(float);
    return off;
}

static void slab_alloc_q4(
    uint8_t *slab, size_t *cursor,
    uint32_t rows, uint32_t cols, uint32_t striped, uint64_t *rng, float sc_amp,
    uint32_t *out_qs_off, uint32_t *out_sc_off
) {
    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    *cursor = align_up_sz(*cursor, 128u);
    size_t qs_off = *cursor;
    *cursor += (size_t)rows * q_stride;
    *cursor = align_up_sz(*cursor, 128u);
    size_t sc_off = *cursor;
    *cursor += (size_t)rows * n_groups * 2u;

    uint8_t *tmp_plain = (uint8_t *)xalloc_aligned(128u, (size_t)rows * q_stride);
    fill_q4_matrix(tmp_plain, (uint16_t *)(slab + sc_off), rows, cols, rng, sc_amp);
    if (striped) {
        stripe_q4_rows(tmp_plain, slab + qs_off, rows, cols);
    } else {
        memcpy(slab + qs_off, tmp_plain, (size_t)rows * q_stride);
    }
    free(tmp_plain);
    *out_qs_off = (uint32_t)qs_off;
    *out_sc_off = (uint32_t)sc_off;
}

static void slab_alloc_q3(
    uint8_t *slab, size_t *cursor,
    uint32_t rows, uint32_t cols, uint32_t striped, uint64_t *rng, float sc_amp,
    uint32_t *out_lo2_off, uint32_t *out_hi1_off, uint32_t *out_sc_off
) {
    uint32_t lo2_stride = cols >> 2;
    uint32_t hi1_stride = cols >> 3;
    uint32_t n_groups = cols >> 5;
    *cursor = align_up_sz(*cursor, 128u);
    size_t lo2_off = *cursor;
    *cursor += (size_t)rows * lo2_stride;
    *cursor = align_up_sz(*cursor, 128u);
    size_t hi1_off = *cursor;
    *cursor += (size_t)rows * hi1_stride;
    *cursor = align_up_sz(*cursor, 128u);
    size_t sc_off = *cursor;
    *cursor += (size_t)rows * n_groups * 2u;

    uint8_t *tmp_lo = (uint8_t *)xalloc_aligned(128u, (size_t)rows * lo2_stride);
    uint8_t *tmp_hi = (uint8_t *)xalloc_aligned(128u, (size_t)rows * hi1_stride);
    fill_q3_matrix(tmp_lo, tmp_hi, (uint16_t *)(slab + sc_off), rows, cols, rng, sc_amp);
    if (striped) {
        q3_stripe_rearrange_weights(slab + lo2_off, slab + hi1_off, tmp_lo, tmp_hi, rows, cols);
    } else {
        memcpy(slab + lo2_off, tmp_lo, (size_t)rows * lo2_stride);
        memcpy(slab + hi1_off, tmp_hi, (size_t)rows * hi1_stride);
    }
    free(tmp_lo);
    free(tmp_hi);
    *out_lo2_off = (uint32_t)lo2_off;
    *out_hi1_off = (uint32_t)hi1_off;
    *out_sc_off = (uint32_t)sc_off;
}

static void fill_qwen35_aux(
    float *aux, uint32_t pos0, uint32_t batch, uint32_t rot_dim, float rope_theta,
    uint32_t dual_rope, uint32_t hd, float sw_theta
) {
    memset(aux, 0, (size_t)batch * (dual_rope ? 256u : 128u) * sizeof(float));
    uint32_t half_r = rot_dim >> 1;
    for (uint32_t t = 0u; t < batch; t++) {
        double p = (double)(pos0 + t);
        float *row = aux + (size_t)t * 128u;
        for (uint32_t k = 0u; k < half_r; k++) {
            double inv_f = pow((double)rope_theta, -2.0 * (double)k / (double)rot_dim);
            row[k]       = (float)cos(p * inv_f);
            row[64u + k] = (float)sin(p * inv_f);
        }
    }
    if (dual_rope) {
        uint32_t half_s = hd >> 1;
        float *base = aux + (size_t)batch * 128u;
        for (uint32_t t = 0u; t < batch; t++) {
            double p = (double)(pos0 + t);
            float *row = base + (size_t)t * 128u;
            for (uint32_t k = 0u; k < half_s; k++) {
                double inv_f = pow((double)sw_theta, -2.0 * (double)k / (double)hd);
                row[k]       = (float)cos(p * inv_f);
                row[64u + k] = (float)sin(p * inv_f);
            }
        }
    }
}

static int run_qwen35_chunk(
    uint8_t *slab, size_t slab_bytes,
    qwen35_slab_desc_t *sd, uint32_t pos0, uint32_t batch,
    float rope_theta, float sw_theta,
    const float *h_in_all, float *h_out_all,
    uint8_t *state_buf, size_t state_bytes,
    uint64_t stats[13]
) {
    uint32_t hs = sd->hidden_size;
    uint32_t dual_rope = (sd->flags & QWEN35_SLAB_FLAG_DUAL_ROPE) != 0u;
    size_t aux_f32 = (size_t)batch * (dual_rope ? 256u : 128u);
    float *aux = (float *)xalloc_aligned(128u, aux_f32 * sizeof(float));
    fill_qwen35_aux(aux, pos0, batch, sd->rotary_dim, rope_theta, dual_rope, sd->head_dim, sw_theta);

    sd->pos = pos0;
    memset(stats, 0, 13u * sizeof(uint64_t));
    remote_arg pra[7];
    pra[0].buf.pv = slab;                                    pra[0].buf.nLen = (uint32_t)slab_bytes;
    pra[1].buf.pv = sd;                                      pra[1].buf.nLen = (uint32_t)sizeof(qwen35_slab_desc_t);
    pra[2].buf.pv = aux;                                     pra[2].buf.nLen = (uint32_t)(aux_f32 * 4u);
    pra[3].buf.pv = (void *)(h_in_all + (size_t)pos0 * hs);  pra[3].buf.nLen = batch * hs * 4u;
    pra[4].buf.pv = (void *)(h_out_all + (size_t)pos0 * hs); pra[4].buf.nLen = batch * hs * 4u;
    pra[5].buf.pv = state_buf;                               pra[5].buf.nLen = (uint32_t)state_bytes;
    pra[6].buf.pv = stats;                                   pra[6].buf.nLen = 13u * sizeof(uint64_t);

    int rc = dsp_invoke(MAKE_SCALAR(12u, 4u, 3u), pra);
    free(aux);
    return rc;
}

static int run_qwen35_b1(
    uint8_t *slab, size_t slab_bytes,
    qwen35_slab_desc_t *sd, uint32_t pos,
    float rope_theta, float sw_theta,
    const float *h_in, float *h_out,
    uint8_t *state_buf, size_t state_bytes,
    uint64_t stats[7]
) {
    uint32_t hs = sd->hidden_size;
    uint32_t dual_rope = (sd->flags & QWEN35_SLAB_FLAG_DUAL_ROPE) != 0u;
    size_t aux_f32 = dual_rope ? 256u : 128u;
    float *aux = (float *)xalloc_aligned(128u, aux_f32 * sizeof(float));
    fill_qwen35_aux(aux, pos, 1u, sd->rotary_dim, rope_theta, dual_rope, sd->head_dim, sw_theta);

    sd->pos = pos;
    memset(stats, 0, 7u * sizeof(uint64_t));
    remote_arg pra[7];
    pra[0].buf.pv = slab;             pra[0].buf.nLen = (uint32_t)slab_bytes;
    pra[1].buf.pv = sd;               pra[1].buf.nLen = (uint32_t)sizeof(qwen35_slab_desc_t);
    pra[2].buf.pv = aux;              pra[2].buf.nLen = (uint32_t)(aux_f32 * 4u);
    pra[3].buf.pv = (void *)h_in;     pra[3].buf.nLen = hs * 4u;
    pra[4].buf.pv = (void *)h_out;    pra[4].buf.nLen = hs * 4u;
    pra[5].buf.pv = state_buf;        pra[5].buf.nLen = (uint32_t)state_bytes;
    pra[6].buf.pv = stats;            pra[6].buf.nLen = 7u * sizeof(uint64_t);

    int rc = dsp_invoke(MAKE_SCALAR(7u, 4u, 3u), pra);
    free(aux);
    return rc;
}

static int test_helpers_vs_f64_ref(void) {
    uint64_t rng = 0x1122334455667788ULL;
    const uint32_t batch = 48u;
    const uint32_t cols = 512u;
    float *g = (float *)xalloc_aligned(128u, (size_t)batch * cols * 4u);
    float *u = (float *)xalloc_aligned(128u, (size_t)batch * cols * 4u);
    float *ref = (float *)xalloc_aligned(128u, (size_t)batch * cols * 4u);
    for (size_t i = 0u; i < (size_t)batch * cols; i++) {
        g[i] = rng_f32(&rng, 4.0f);
        u[i] = rng_f32(&rng, 2.0f);
        double gv = (double)g[i];
        ref[i] = (float)((gv / (1.0 + exp(-gv))) * (double)u[i]);
    }
    qwen35_swiglu_f32_b_inplace(g, u, batch, cols);
    double max_abs = 0.0, rel_rms = 0.0;
    compute_diff_stats(g, ref, (size_t)batch * cols, &max_abs, &rel_rms);
    printf("HELPER SwiGLU vs f64: max_abs=%.6f rel_rms=%.7f\n", max_abs, rel_rms);
    if (!(rel_rms < 1.0e-3)) return 101;

    for (size_t i = 0u; i < (size_t)batch * cols; i++) {
        g[i] = rng_f32(&rng, 3.0f);
        u[i] = rng_f32(&rng, 4.0f);
        ref[i] = (float)((double)g[i] / (1.0 + exp(-(double)u[i])));
    }
    qwen35_apply_attn_gate_f32_b(g, u, batch, cols);
    compute_diff_stats(g, ref, (size_t)batch * cols, &max_abs, &rel_rms);
    printf("HELPER AttnGate vs f64: max_abs=%.6f rel_rms=%.7f\n", max_abs, rel_rms);
    if (!(rel_rms < 1.0e-3)) return 102;

    const uint32_t n_heads = 16u;
    const uint32_t hd = 64u;
    const uint32_t q_dim = n_heads * hd;
    float *ao = (float *)xalloc_aligned(128u, (size_t)batch * q_dim * 4u);
    float *ao_ref = (float *)xalloc_aligned(128u, (size_t)batch * q_dim * 4u);
    float *hg = (float *)xalloc_aligned(128u, (size_t)batch * 64u * 4u);
    for (uint32_t bt = 0u; bt < batch; bt++) {
        for (uint32_t h = 0u; h < n_heads; h++) {
            float gv = rng_f32(&rng, 3.0f);
            hg[(size_t)bt * 64u + h] = gv;
            double sg = 1.0 / (1.0 + exp(-(double)gv));
            for (uint32_t d = 0u; d < hd; d++) {
                float x = rng_f32(&rng, 2.0f);
                ao[(size_t)bt * q_dim + (size_t)h * hd + d] = x;
                ao_ref[(size_t)bt * q_dim + (size_t)h * hd + d] = (float)((double)x * sg);
            }
        }
    }
    qwen35_apply_head_gate_f32_b(ao, hg, batch, n_heads, hd, 64u);
    compute_diff_stats(ao, ao_ref, (size_t)batch * q_dim, &max_abs, &rel_rms);
    printf("HELPER HeadGate vs f64: max_abs=%.6f rel_rms=%.7f\n", max_abs, rel_rms);
    if (!(rel_rms < 1.0e-5)) return 103;

    free(g); free(u); free(ref); free(ao); free(ao_ref); free(hg);
    return 0;
}

static int test_six_model_production_shapes_and_widths(void) {
    uint64_t init_out[6] = {0};
    if (call_op_init(4u, 8u * 1024u * 1024u, 1u, init_out) != 0 || !hmx_is_ready()) return 200;

    struct {
        const char *name;
        uint32_t rows;
        uint32_t cols;
        uint32_t batch;
        uint32_t striped;
        int expect_ok;
    } mat_checks[] = {
        { "Qwen3.5-2B qkv",       6144u,  2048u, 128u, 1u, 1 },
        { "Qwen3.5-2B ffn_down",  2048u,  6144u, 128u, 1u, 1 },
        { "Qwen3.5-4B q_gated",   8192u,  2560u, 128u, 1u, 1 },
        { "Qwen3.5-4B ssm_out",   2560u,  4096u, 128u, 1u, 1 },
        { "Qwen3.5-4B ffn_down",  2560u,  9216u, 128u, 1u, 1 },
        { "LFM3-1.7B sc_in",      6144u,  2048u, 128u, 1u, 1 },
        { "LFM3-1.7B ffn_down",   2048u,  7680u, 128u, 0u, 1 },
        { "MiniCPM5-2B k_proj",    256u,  2048u, 128u, 0u, 1 },
        { "MiniCPM5-2B ffn_down", 2048u,  6144u, 128u, 1u, 1 },
        { "Granite-3B q_proj",    2560u,  2560u, 128u, 1u, 1 },
        { "Granite-3B ffn_down",  2560u,  8192u, 128u, 1u, 1 },
        { "Granite-8B ffn_gate", 12800u,  4096u,  96u, 1u, 1 },
        { "Granite-8B ffn_down",  4096u, 12800u,  96u, 0u, 1 },
        { "Over-cap ffn_down",    4096u, HMX_MAX_COLS + 512u, 96u, 0u, 0 },
    };
    for (uint32_t i = 0u; i < (uint32_t)(sizeof(mat_checks) / sizeof(mat_checks[0])); i++) {
        int ok = qwen35_hmx_mat_eligible(MAT_DTYPE_Q4_G32, 0u, mat_checks[i].rows, mat_checks[i].cols, mat_checks[i].batch);
        if (ok != mat_checks[i].expect_ok) {
            fprintf(stderr, "FAIL: %s eligibility got %d expected %d\n", mat_checks[i].name, ok, mat_checks[i].expect_ok);
            return 201;
        }
        if (ok) {
            uint32_t na = (mat_checks[i].batch + 31u) >> 5;
            uint32_t k_chunk = 0u, n_slots = 0u;
            hmx_plan_vtcm(mat_checks[i].cols, na, g_hmx.vtcm_bytes, &k_chunk, &n_slots);
            if (n_slots < HMX_MIN_RING_SLOTS) {
                fprintf(stderr, "FAIL: %s VTCM plan n_slots=%u < %u\n", mat_checks[i].name, n_slots, HMX_MIN_RING_SLOTS);
                return 202;
            }
        }
    }

    if (qwen35_hmx_mat_eligible(MAT_DTYPE_Q3_G32, 0u, 2048u, 2048u, 64u) != 1) return 203;
    if (qwen35_hmx_mat_eligible(MAT_DTYPE_Q3_G32, 0u, 2048u, 256u, 64u) != 0) return 203;
    if (qwen35_hmx_mat_eligible(MAT_DTYPE_Q3_G32, 7u, 2048u, 2048u, 64u) != 0) return 203;
    if (qwen35_hmx_mat_eligible(MAT_DTYPE_Q2_G32, 0u, 2048u, 2048u, 64u) != 0) return 203;
    if (qwen35_hmx_mat_eligible(MAT_DTYPE_Q4_G32, 7u, 2048u, 2048u, 64u) != 0) return 204;
    if (qwen35_hmx_mat_eligible(MAT_DTYPE_Q4_G32, 0u, 2048u, 2048u, 15u) != 0) return 205;

    for (uint32_t i = 0u; i < (uint32_t)(sizeof(mat_checks) / sizeof(mat_checks[0])); i++) {
        int ok3 = qwen35_hmx_mat_eligible(MAT_DTYPE_Q3_G32, 0u, mat_checks[i].rows, mat_checks[i].cols, mat_checks[i].batch);
        if (ok3 != mat_checks[i].expect_ok) {
            fprintf(stderr, "FAIL: %s Q3 eligibility got %d expected %d\n", mat_checks[i].name, ok3, mat_checks[i].expect_ok);
            return 201;
        }
    }

    struct {
        const char *name;
        uint32_t hs;
        uint32_t inter;
        uint32_t batch;
        int expect_fused;
    } fused_plans[] = {
        { "Qwen3.5-2B",   2048u,  6144u, 128u, 1 },
        { "Qwen3.5-4B",   2560u,  9216u, 128u, 1 },
        { "LFM3-1.7B",    2048u,  7680u, 128u, 1 },
        { "MiniCPM5-2B",  2048u,  6144u, 128u, 1 },
        { "Granite-3B",   2560u,  8192u, 128u, 1 },
        { "Granite-8B",   4096u, 12800u,  96u, 1 },
    };
    for (uint32_t i = 0u; i < (uint32_t)(sizeof(fused_plans) / sizeof(fused_plans[0])); i++) {
        int elig_q4 = qwen35_hmx_mat_eligible(MAT_DTYPE_Q4_G32, 0u, fused_plans[i].inter, fused_plans[i].hs, fused_plans[i].batch)
                   && qwen35_hmx_mat_eligible(MAT_DTYPE_Q4_G32, 0u, fused_plans[i].hs, fused_plans[i].inter, fused_plans[i].batch);
        int elig_q3 = qwen35_hmx_mat_eligible(MAT_DTYPE_Q3_G32, 0u, fused_plans[i].inter, fused_plans[i].hs, fused_plans[i].batch)
                   && qwen35_hmx_mat_eligible(MAT_DTYPE_Q3_G32, 0u, fused_plans[i].hs, fused_plans[i].inter, fused_plans[i].batch);
        if (elig_q4 != fused_plans[i].expect_fused || elig_q3 != fused_plans[i].expect_fused) {
            fprintf(stderr, "FAIL: %s fused eligibility q4=%d q3=%d expected=%d\n",
                fused_plans[i].name, elig_q4, elig_q3, fused_plans[i].expect_fused);
            return 202;
        }
        if (fused_plans[i].expect_fused) {
            uint32_t na = (fused_plans[i].batch + 31u) >> 5;
            uint32_t k_chunk = 0u, s_gu = 0u, s_dn = 0u, sc = 0u;
            int planned = hmx_plan_fused_mlp_vtcm(
                fused_plans[i].hs, fused_plans[i].inter, na, g_hmx.vtcm_bytes,
                &k_chunk, &s_gu, &s_dn, &sc
            );
            if (!planned || s_gu < HMX_MIN_RING_SLOTS || s_dn < HMX_MIN_RING_SLOTS) {
                fprintf(stderr, "FAIL: %s fused VTCM plan failed planned=%d s_gu=%u s_dn=%u\n",
                    fused_plans[i].name, planned, s_gu, s_dn);
                return 202;
            }
            printf("FUSED_PLAN %s (%ux%u B=%u): single=%u k_chunk=%u s_gu=%u s_dn=%u\n",
                fused_plans[i].name, fused_plans[i].hs, fused_plans[i].inter, fused_plans[i].batch,
                sc, k_chunk, s_gu, s_dn);
        }
    }

    uint32_t attn_hds[3] = { 64u, 128u, 256u };
    for (uint32_t i = 0u; i < 3u; i++) {
        if (!hmx_attn_can_handle(KV_FMT_Q8, 128u, attn_hds[i])) return 206;
        if (hmx_attn_can_handle(KV_FMT_F16, 128u, attn_hds[i])) return 207;
    }

    struct { uint32_t cols; uint32_t striped; } width_cases[] = {
        { 2048u, 1u }, { 2560u, 1u }, { 4096u, 1u },
        { 6144u, 1u }, { 7680u, 0u }, { 8192u, 1u }, { 9216u, 1u },
    };
    uint64_t rng = 0xABCDEF0123456789ULL;
    const uint32_t rows = 64u;
    const uint32_t batch = 32u;
    for (uint32_t i = 0u; i < (uint32_t)(sizeof(width_cases) / sizeof(width_cases[0])); i++) {
        uint32_t cols = width_cases[i].cols;
        uint32_t striped = width_cases[i].striped;
        size_t q_bytes = align_up_sz((size_t)rows * (cols >> 1), 128u);
        size_t sc_bytes = align_up_sz((size_t)rows * (cols >> 5) * 2u, 128u);
        uint8_t *mp = (uint8_t *)xalloc_aligned(128u, q_bytes + sc_bytes);
        uint8_t *mu = (uint8_t *)xalloc_aligned(128u, q_bytes + sc_bytes);
        uint16_t *sc = (uint16_t *)(mp + q_bytes);
        fill_q4_matrix(mp, sc, rows, cols, &rng, 0.03f);
        memcpy(mu, mp, q_bytes + sc_bytes);
        if (striped) stripe_q4_rows(mp, mu, rows, cols);

        float *x = (float *)xalloc_aligned(128u, (size_t)batch * cols * 4u);
        float *y_hmx = (float *)xalloc_aligned(128u, (size_t)batch * rows * 4u);
        float *y_ref = (float *)xalloc_aligned(128u, (size_t)batch * rows * 4u);
        for (size_t k = 0u; k < (size_t)batch * cols; k++) x[k] = rng_f32(&rng, 1.0f);
        q4_gemm_f64_ref(mp, sc, x, rows, cols, batch, y_ref);

        uint64_t hmx_cnt[2] = {0, 0};
        hmx_prepare_act_f32(x, batch, cols);
        qwen35_prefill_mat(MAT_DTYPE_Q4_G32, striped, 0u, mu, NULL, (const uint16_t *)(mu + q_bytes), x, rows, cols, batch, y_hmx, hmx_cnt);
        if (hmx_cnt[0] != 1ULL || hmx_cnt[1] != 0ULL) return 208;
        double max_abs = 0.0, rel_rms = 0.0;
        compute_diff_stats(y_hmx, y_ref, (size_t)batch * rows, &max_abs, &rel_rms);
        printf("PROD_WIDTH_Q4 [64x%u B=32 %s]: max_abs=%.5f rel_rms=%.6f\n", cols, striped ? "stripe" : "plain", max_abs, rel_rms);
        if (!(rel_rms < 2.0e-3)) return 209;
        free(mp); free(mu);

        size_t lo_bytes = align_up_sz((size_t)rows * (cols >> 2), 128u);
        size_t hi_bytes = align_up_sz((size_t)rows * (cols >> 3), 128u);
        uint8_t *q3_lo_p = (uint8_t *)xalloc_aligned(128u, lo_bytes);
        uint8_t *q3_hi_p = (uint8_t *)xalloc_aligned(128u, hi_bytes);
        uint8_t *q3_lo_u = (uint8_t *)xalloc_aligned(128u, lo_bytes);
        uint8_t *q3_hi_u = (uint8_t *)xalloc_aligned(128u, hi_bytes);
        uint16_t *q3_sc = (uint16_t *)xalloc_aligned(128u, sc_bytes);
        fill_q3_matrix(q3_lo_p, q3_hi_p, q3_sc, rows, cols, &rng, 0.03f);
        if (striped) {
            q3_stripe_rearrange_weights(q3_lo_u, q3_hi_u, q3_lo_p, q3_hi_p, rows, cols);
        } else {
            memcpy(q3_lo_u, q3_lo_p, lo_bytes);
            memcpy(q3_hi_u, q3_hi_p, hi_bytes);
        }
        q3_gemm_f64_ref(q3_lo_p, q3_hi_p, q3_sc, x, rows, cols, batch, y_ref);
        hmx_cnt[0] = 0ULL;
        hmx_cnt[1] = 0ULL;
        hmx_prepare_act_f32(x, batch, cols);
        qwen35_prefill_mat(MAT_DTYPE_Q3_G32, striped, 0u, q3_lo_u, q3_hi_u, q3_sc, x, rows, cols, batch, y_hmx, hmx_cnt);
        if (hmx_cnt[0] != 1ULL || hmx_cnt[1] != 0ULL) return 211;
        compute_diff_stats(y_hmx, y_ref, (size_t)batch * rows, &max_abs, &rel_rms);
        printf("PROD_WIDTH_Q3 [64x%u B=32 %s]: max_abs=%.5f rel_rms=%.6f\n", cols, striped ? "stripe" : "plain", max_abs, rel_rms);
        if (!(rel_rms < 2.0e-3)) return 212;
        free(q3_lo_p); free(q3_hi_p); free(q3_lo_u); free(q3_hi_u); free(q3_sc);
        free(x); free(y_hmx); free(y_ref);
    }

    qwen35_slab_desc_t g8_sd;
    memset(&g8_sd, 0, sizeof(g8_sd));
    g8_sd.num_layers = 1u;
    g8_sd.hidden_size = 4096u;
    g8_sd.intermediate_size = 12800u;
    g8_sd.num_heads = 32u;
    g8_sd.num_kv_heads = 8u;
    g8_sd.head_dim = 128u;
    g8_sd.rotary_dim = 128u;
    g8_sd.kv_capacity = 128u;
    g8_sd.rms_norm_eps = 1e-6f;
    g8_sd.flags = QWEN35_SLAB_FLAG_KV_Q8;
    g8_sd.layers[0].is_full_attn = QWEN35_LAYER_FULL_ATTN;
    uint64_t dummy_sub[3] = {0}, dummy_hmx[2] = {0}, dummy_asub[4] = {0}, dummy_dsub[4] = {0};
    int rc_ovf = run_qwen35_slab_batch_hmx_body(NULL, &g8_sd, 0u, 128u, NULL, NULL, dummy_sub, dummy_hmx, dummy_asub, dummy_dsub);
    if (rc_ovf != -3) {
        fprintf(stderr, "FAIL: Granite-8B B=128 expected -3 L2 overflow guard, got %d\n", rc_ovf);
        return 210;
    }
    printf("PROD_SHAPES: all 6 models verified (including Granite-8B B=128 -3 guard, cols=12800 HMX, & over-cap fallback)\n");
    return 0;
}

static int test_qwen35_deltanet_and_gated_attn_slab(void) {
    const uint32_t n_layers = 2u;
    const uint32_t hs = 512u;
    const uint32_t inter = 1024u;
    const uint32_t n_heads = 4u;
    const uint32_t n_kv = 2u;
    const uint32_t hd = 256u;
    const uint32_t q_dim = n_heads * hd;
    const uint32_t kv_dim = n_kv * hd;
    const uint32_t n_kh = 2u;
    const uint32_t n_vh = 4u;
    const uint32_t d_k = 128u;
    const uint32_t inner = 512u;
    const uint32_t qkv_dim = 2u * n_kh * d_k + inner;
    const uint32_t total_b = 64u;
    const uint32_t kv_cap = 128u;

    uint64_t rng = 0x90352B4B11223344ULL;
    uint8_t *slab = (uint8_t *)xalloc_aligned(128u, 16u * 1024u * 1024u);
    size_t cursor = 0u;

    qwen35_slab_desc_t sd;
    memset(&sd, 0, sizeof(sd));
    sd.num_layers = n_layers;
    sd.hidden_size = hs;
    sd.intermediate_size = inter;
    sd.num_heads = n_heads;
    sd.num_kv_heads = n_kv;
    sd.head_dim = hd;
    sd.rotary_dim = 64u;
    sd.ssm_num_k_heads = n_kh;
    sd.ssm_num_v_heads = n_vh;
    sd.ssm_state_size = d_k;
    sd.ssm_inner_size = inner;
    sd.kv_capacity = kv_cap;
    sd.rms_norm_eps = 1e-6f;
    sd.attention_scale = 1.0f / sqrtf((float)hd);
    sd.flags = QWEN35_SLAB_FLAG_QK_NORM | QWEN35_SLAB_FLAG_GATED_ATTN | QWEN35_SLAB_FLAG_KV_Q8;

    size_t st_cursor = 0u;
    for (uint32_t li = 0u; li < n_layers; li++) {
        qwen35_layer_desc_t *L = &sd.layers[li];
        L->layer_idx = li;
        uint32_t striped = (li == 1u) ? 1u : 0u;
        L->mat_dtypes = striped ? (0x7fu << MAT_STRIPE_BIT_BASE) : 0u;
        L->attn_norm_off = (uint32_t)slab_alloc_f32(slab, &cursor, hs, &rng, 1.0f, 0.1f);
        L->post_attn_norm_off = (uint32_t)slab_alloc_f32(slab, &cursor, hs, &rng, 1.0f, 0.1f);

        if (li == 0u) {
            L->is_full_attn = QWEN35_LAYER_DELTANET;
            slab_alloc_q4(slab, &cursor, qkv_dim, hs, striped, &rng, 0.025f, &L->qkv_qs_off, &L->qkv_sc_off);
            slab_alloc_q4(slab, &cursor, inner, hs, striped, &rng, 0.025f, &L->gate_dn_qs_off, &L->gate_dn_sc_off);
            slab_alloc_q4(slab, &cursor, hs, inner, striped, &rng, 0.025f, &L->ssm_out_qs_off, &L->ssm_out_sc_off);
            L->ssm_alpha_f32_off = (uint32_t)slab_alloc_f32(slab, &cursor, n_vh * hs, &rng, 0.0f, 0.05f);
            L->ssm_beta_f32_off  = (uint32_t)slab_alloc_f32(slab, &cursor, n_vh * hs, &rng, 0.0f, 0.05f);
            L->ssm_conv1d_off    = (uint32_t)slab_alloc_f32(slab, &cursor, qkv_dim * 4u, &rng, 0.0f, 0.25f);
            L->ssm_a_off         = (uint32_t)slab_alloc_f32(slab, &cursor, n_vh, &rng, -0.5f, 0.2f);
            L->ssm_dt_bias_off   = (uint32_t)slab_alloc_f32(slab, &cursor, n_vh, &rng, 0.0f, 0.2f);
            L->ssm_norm_off      = (uint32_t)slab_alloc_f32(slab, &cursor, 128u, &rng, 1.0f, 0.1f);

            st_cursor = align_up_sz(st_cursor, 128u);
            L->state_conv_off = (uint32_t)st_cursor;
            st_cursor += (size_t)3u * qkv_dim * 4u;
            st_cursor = align_up_sz(st_cursor, 128u);
            L->state_s_off = (uint32_t)st_cursor;
            st_cursor += (size_t)n_vh * d_k * (inner / n_vh) * 4u;
        } else {
            L->is_full_attn = QWEN35_LAYER_FULL_ATTN;
            L->q_norm_off = (uint32_t)slab_alloc_f32(slab, &cursor, hd, &rng, 1.0f, 0.1f);
            L->k_norm_off = (uint32_t)slab_alloc_f32(slab, &cursor, hd, &rng, 1.0f, 0.1f);
            slab_alloc_q4(slab, &cursor, q_dim * 2u, hs, striped, &rng, 0.025f, &L->q_qs_off, &L->q_sc_off);
            slab_alloc_q4(slab, &cursor, kv_dim, hs, striped, &rng, 0.025f, &L->k_qs_off, &L->k_sc_off);
            slab_alloc_q4(slab, &cursor, kv_dim, hs, striped, &rng, 0.025f, &L->v_qs_off, &L->v_sc_off);
            slab_alloc_q4(slab, &cursor, hs, q_dim, striped, &rng, 0.025f, &L->o_qs_off, &L->o_sc_off);

            size_t kv_tb = align_up_sz(kv_q8_tensor_bytes(n_kv, kv_cap, hd), 128u);
            st_cursor = align_up_sz(st_cursor, 128u);
            L->kv_k_off = (uint32_t)st_cursor; st_cursor += kv_tb;
            L->kv_v_off = (uint32_t)st_cursor; st_cursor += kv_tb;
        }

        slab_alloc_q4(slab, &cursor, inter, hs, striped, &rng, 0.025f, &L->ffn_gate_qs_off, &L->ffn_gate_sc_off);
        slab_alloc_q4(slab, &cursor, inter, hs, striped, &rng, 0.025f, &L->ffn_up_qs_off, &L->ffn_up_sc_off);
        slab_alloc_q4(slab, &cursor, hs, inter, striped, &rng, 0.025f, &L->ffn_down_qs_off, &L->ffn_down_sc_off);
    }
    size_t slab_bytes = align_up_sz(cursor, 128u);
    size_t state_bytes = align_up_sz(st_cursor, 128u);

    float *h_in = (float *)xalloc_aligned(128u, (size_t)total_b * hs * 4u);
    for (size_t i = 0u; i < (size_t)total_b * hs; i++) h_in[i] = rng_f32(&rng, 1.0f);

    float *h_hvx = (float *)xalloc_aligned(128u, (size_t)total_b * hs * 4u);
    float *h_hmx = (float *)xalloc_aligned(128u, (size_t)total_b * hs * 4u);
    float *h_noattn = (float *)xalloc_aligned(128u, (size_t)total_b * hs * 4u);
    float *h_fail_m = (float *)xalloc_aligned(128u, (size_t)total_b * hs * 4u);
    float *h_post_off = (float *)xalloc_aligned(128u, (size_t)total_b * hs * 4u);
    float *h_fail_a = (float *)xalloc_aligned(128u, (size_t)total_b * hs * 4u);
    float *h_b4_off = (float *)xalloc_aligned(128u, 4u * hs * 4u);
    float *h_b4_on  = (float *)xalloc_aligned(128u, 4u * hs * 4u);
    uint8_t *st_hvx = (uint8_t *)xalloc_aligned(128u, state_bytes);
    uint8_t *st_hmx = (uint8_t *)xalloc_aligned(128u, state_bytes);
    uint8_t *st_tmp = (uint8_t *)xalloc_aligned(128u, state_bytes);

    uint64_t init_out[6] = {0};
    uint64_t stats[13] = {0};

    if (call_op_init(4u, 8u * 1024u * 1024u, 0u, init_out) != 0 || hmx_is_ready()) return 301;
    memset(st_hvx, 0, state_bytes);
    for (uint32_t pos0 = 0u; pos0 < total_b; pos0 += 32u) {
        int rc = run_qwen35_chunk(slab, slab_bytes, &sd, pos0, 32u, 10000000.0f, 10000.0f, h_in, h_hvx, st_hvx, state_bytes, stats);
        if (rc != 0 || stats[7] != 0ULL || stats[8] != 0ULL) return 302;
    }
    memset(st_tmp, 0, state_bytes);
    if (run_qwen35_chunk(slab, slab_bytes, &sd, 0u, 4u, 10000000.0f, 10000.0f, h_in, h_b4_off, st_tmp, state_bytes, stats) != 0) return 303;

    if (call_op_init(4u, 8u * 1024u * 1024u, 1u, init_out) != 0 || !hmx_is_ready()) return 304;
    memset(st_hmx, 0, state_bytes);
    {
        g_hmx_fused_job.act_kind = 99u;
        g_hmx_fused_job.batch = 0u;
        int rc = run_qwen35_chunk(slab, slab_bytes, &sd, 0u, total_b, 10000000.0f, 10000.0f, h_in, h_hmx, st_hmx, state_bytes, stats);
        if (rc != 0 || stats[7] != 13ULL || stats[8] != 0ULL) {
            fprintf(stderr, "FAIL: Qwen3.5 HMX B=64 rc=%d ran=%llu fb=%llu (expected 13, 0)\n",
                rc, (unsigned long long)stats[7], (unsigned long long)stats[8]);
            return 305;
        }
        if (g_hmx_fused_job.act_kind != HMX_ACT_SILU || g_hmx_fused_job.batch != total_b) {
            fprintf(stderr, "FAIL: Qwen3.5 fused SwiGLU did not run (act=%u batch=%u)\n",
                g_hmx_fused_job.act_kind, g_hmx_fused_job.batch);
            return 305;
        }
        double max_abs = 0.0, rel_rms = 0.0;
        compute_diff_stats(h_hmx, h_hvx, (size_t)total_b * hs, &max_abs, &rel_rms);
        double s_max = 0.0, s_rel = 0.0;
        compute_diff_stats(
            (const float *)(st_hmx + sd.layers[0].state_s_off),
            (const float *)(st_hvx + sd.layers[0].state_s_off),
            (size_t)n_vh * d_k * (inner / n_vh), &s_max, &s_rel
        );
        printf("QWEN35_DN_GATED HMX_B64 vs HVX_B32: h_rel=%.6f s_rel=%.6f ran=%llu fb=%llu\n",
            rel_rms, s_rel, (unsigned long long)stats[7], (unsigned long long)stats[8]);
        if (!(rel_rms < 3.0e-2) || !(s_rel < 2.0e-2)) return 306;
    }

    memset(st_tmp, 0, state_bytes);
    {
        int rc = run_qwen35_chunk(slab, slab_bytes, &sd, 0u, 4u, 10000000.0f, 10000.0f, h_in, h_b4_on, st_tmp, state_bytes, stats);
        if (rc != 0 || stats[7] != 0ULL || stats[8] != 0ULL) return 307;
        if (memcmp(h_b4_on, h_b4_off, 4u * hs * sizeof(float)) != 0) return 308;
        printf("QWEN35 B=4 guard: 0-bit identical to HMX-off\n");
    }

    if (call_op_init(4u, 8u * 1024u * 1024u, 1u | 2u, init_out) != 0 || !hmx_is_ready() || g_hmx.attn_enabled) return 309;
    memset(st_tmp, 0, state_bytes);
    {
        int rc = run_qwen35_chunk(slab, slab_bytes, &sd, 0u, total_b, 10000000.0f, 10000.0f, h_in, h_noattn, st_tmp, state_bytes, stats);
        if (rc != 0 || stats[7] != 13ULL || stats[8] != 0ULL) return 310;
        double max_abs = 0.0, rel_rms = 0.0;
        compute_diff_stats(h_noattn, h_hvx, (size_t)total_b * hs, &max_abs, &rel_rms);
        printf("QWEN35_DN_GATED HMX_ATTN=0: rel_rms=%.6f ran=%llu\n", rel_rms, (unsigned long long)stats[7]);
        if (!(rel_rms < 3.0e-2)) return 311;
        double a_max = 0.0, a_rel = 0.0;
        compute_diff_stats(h_hmx, h_noattn, (size_t)total_b * hs, &a_max, &a_rel);
        printf("QWEN35_DN_GATED HMX_ATTN vs HVX_ATTN (same HMX mats): max_abs=%.6f rel_rms=%.6f\n", a_max, a_rel);
        if (!(a_rel < 5.0e-3)) return 320;
    }

    if (call_op_init(4u, 8u * 1024u * 1024u, 1u, init_out) != 0 || !hmx_is_ready()) return 312;
    memset(st_tmp, 0, state_bytes);
    g_hmx_sim_fail_after = 1;
    {
        int rc = run_qwen35_chunk(slab, slab_bytes, &sd, 0u, total_b, 10000000.0f, 10000.0f, h_in, h_fail_m, st_tmp, state_bytes, stats);
        if (rc != 0 || stats[7] != 1ULL || stats[8] != 1ULL || hmx_is_ready()) return 313;
        double max_abs = 0.0, rel_rms = 0.0;
        compute_diff_stats(h_fail_m, h_hvx, (size_t)total_b * hs, &max_abs, &rel_rms);
        printf("QWEN35 FORCED_STANDALONE_MAT_FAIL: rel_rms=%.6f ran=%llu fb=%llu\n",
            rel_rms, (unsigned long long)stats[7], (unsigned long long)stats[8]);
        if (!(rel_rms < 3.5e-2)) return 314;
    }

    if (call_op_init(4u, 8u * 1024u * 1024u, 1u, init_out) != 0 || !hmx_is_ready()) return 312;
    memset(st_tmp, 0, state_bytes);
    g_hmx_sim_fail_after = 3;
    {
        int rc = run_qwen35_chunk(slab, slab_bytes, &sd, 0u, total_b, 10000000.0f, 10000.0f, h_in, h_fail_m, st_tmp, state_bytes, stats);
        if (rc != 0 || stats[7] != 3ULL || stats[8] != 1ULL || hmx_is_ready()) return 313;
        double max_abs = 0.0, rel_rms = 0.0;
        compute_diff_stats(h_fail_m, h_hvx, (size_t)total_b * hs, &max_abs, &rel_rms);
        printf("QWEN35 FORCED_FUSED_GU_FAIL: rel_rms=%.6f ran=%llu fb=%llu\n",
            rel_rms, (unsigned long long)stats[7], (unsigned long long)stats[8]);
        if (!(rel_rms < 3.5e-2)) return 314;
    }

    if (call_op_init(4u, 8u * 1024u * 1024u, 1u, init_out) != 0 || !hmx_is_ready()) return 312;
    memset(st_tmp, 0, state_bytes);
    g_hmx_sim_fail_after = 4;
    {
        int rc = run_qwen35_chunk(slab, slab_bytes, &sd, 0u, total_b, 10000000.0f, 10000.0f, h_in, h_fail_m, st_tmp, state_bytes, stats);
        if (rc != 0 || stats[7] != 3ULL || stats[8] != 1ULL || hmx_is_ready()) return 313;
        double max_abs = 0.0, rel_rms = 0.0;
        compute_diff_stats(h_fail_m, h_hvx, (size_t)total_b * hs, &max_abs, &rel_rms);
        printf("QWEN35 FORCED_FUSED_DN_FAIL: rel_rms=%.6f ran=%llu fb=%llu\n",
            rel_rms, (unsigned long long)stats[7], (unsigned long long)stats[8]);
        if (!(rel_rms < 3.5e-2)) return 314;
    }

    memset(st_tmp, 0, state_bytes);
    {
        int rc = run_qwen35_chunk(slab, slab_bytes, &sd, 0u, total_b, 10000000.0f, 10000.0f, h_in, h_post_off, st_tmp, state_bytes, stats);
        if (rc != 0 || stats[7] != 0ULL || stats[8] != 0ULL || hmx_is_ready()) return 315;
        double max_abs = 0.0, rel_rms = 0.0;
        compute_diff_stats(h_post_off, h_hvx, (size_t)total_b * hs, &max_abs, &rel_rms);
        printf("QWEN35 POST_FAIL_HVX_B64 vs HVX_B32: max_abs=%.7f rel_rms=%.7f\n", max_abs, rel_rms);
        if (!(rel_rms < 1.0e-5)) return 316;
    }

    if (call_op_init(4u, 8u * 1024u * 1024u, 1u, init_out) != 0 || !hmx_is_ready() || !g_hmx.attn_enabled) return 317;
    memset(st_tmp, 0, state_bytes);
    g_hmx_attn_sim_fail_after = 0;
    {
        int rc = run_qwen35_chunk(slab, slab_bytes, &sd, 0u, total_b, 10000000.0f, 10000.0f, h_in, h_fail_a, st_tmp, state_bytes, stats);
        if (rc != 0 || stats[8] != 1ULL || hmx_is_ready()) return 318;
        double max_abs = 0.0, rel_rms = 0.0;
        compute_diff_stats(h_fail_a, h_hvx, (size_t)total_b * hs, &max_abs, &rel_rms);
        printf("QWEN35 FORCED_ATTN_FAIL: rel_rms=%.6f ran=%llu fb=%llu\n",
            rel_rms, (unsigned long long)stats[7], (unsigned long long)stats[8]);
        if (!(rel_rms < 3.5e-2)) return 319;
    }

    free(slab); free(h_in);
    free(h_hvx); free(h_hmx); free(h_noattn); free(h_fail_m); free(h_post_off); free(h_fail_a);
    free(h_b4_off); free(h_b4_on); free(st_hvx); free(st_hmx); free(st_tmp);
    return 0;
}

static int test_lfm3_shortconv_sliding_headgate_sandwich(void) {
    const uint32_t n_layers = 3u;
    const uint32_t hs = 512u;
    const uint32_t inter = 1536u;
    const uint32_t n_heads = 4u;
    const uint32_t n_kv = 2u;
    const uint32_t hd = 128u;
    const uint32_t q_dim = n_heads * hd;
    const uint32_t kv_dim = n_kv * hd;
    const uint32_t sw = 32u;
    const uint32_t kv_cap = 128u;
    const uint32_t total_b = 64u;
    const uint32_t conv_k = 7u;

    uint64_t rng = 0x1F317B0055667788ULL;
    uint8_t *slab = (uint8_t *)xalloc_aligned(128u, 16u * 1024u * 1024u);
    size_t cursor = 0u;

    qwen35_slab_desc_t sd;
    memset(&sd, 0, sizeof(sd));
    sd.num_layers = n_layers;
    sd.hidden_size = hs;
    sd.intermediate_size = inter;
    sd.num_heads = n_heads;
    sd.num_kv_heads = n_kv;
    sd.head_dim = hd;
    sd.rotary_dim = 64u;
    sd.kv_capacity = kv_cap;
    sd.rms_norm_eps = 1e-6f;
    sd.attention_scale = 1.0f / sqrtf((float)hd);
    sd.flags = QWEN35_SLAB_FLAG_QK_NORM | QWEN35_SLAB_FLAG_SANDWICH_NORM
             | QWEN35_SLAB_FLAG_HEAD_GATE | QWEN35_SLAB_FLAG_DUAL_ROPE | QWEN35_SLAB_FLAG_KV_Q8;
    sd.conv_kernel = conv_k;
    sd.sliding_window = sw;

    size_t st_cursor = 0u;
    for (uint32_t li = 0u; li < n_layers; li++) {
        qwen35_layer_desc_t *L = &sd.layers[li];
        L->layer_idx = li;
        L->attn_norm_off = (uint32_t)slab_alloc_f32(slab, &cursor, hs, &rng, 1.0f, 0.1f);
        L->post_attn_norm_off = (uint32_t)slab_alloc_f32(slab, &cursor, hs, &rng, 1.0f, 0.1f);
        L->post_op_norm_off = (uint32_t)slab_alloc_f32(slab, &cursor, hs, &rng, 1.0f, 0.1f);
        L->post_ffn_norm_off = (uint32_t)slab_alloc_f32(slab, &cursor, hs, &rng, 1.0f, 0.1f);

        if (li == 0u) {
            L->is_full_attn = QWEN35_LAYER_SHORTCONV;
            L->mat_dtypes = (1u << (MAT_STRIPE_BIT_BASE + 0u)) | (1u << (MAT_STRIPE_BIT_BASE + 4u)) | (1u << (MAT_STRIPE_BIT_BASE + 5u));
            slab_alloc_q4(slab, &cursor, 3u * hs, hs, 1u, &rng, 0.025f, &L->qkv_qs_off, &L->qkv_sc_off);
            slab_alloc_q4(slab, &cursor, hs, hs, 0u, &rng, 0.025f, &L->ssm_out_qs_off, &L->ssm_out_sc_off);
            L->ssm_conv1d_off = (uint32_t)slab_alloc_f32(slab, &cursor, conv_k * hs, &rng, 0.0f, 0.2f);
            st_cursor = align_up_sz(st_cursor, 128u);
            L->state_conv_off = (uint32_t)st_cursor;
            st_cursor += (size_t)(conv_k - 1u) * hs * 4u;
        } else {
            uint32_t is_sw = (li == 2u) ? 1u : 0u;
            L->is_full_attn = is_sw ? QWEN35_LAYER_SLIDING_ATTN : QWEN35_LAYER_FULL_ATTN;
            L->mat_dtypes = (1u << (MAT_STRIPE_BIT_BASE + 4u)) | (1u << (MAT_STRIPE_BIT_BASE + 5u));
            L->q_norm_off = (uint32_t)slab_alloc_f32(slab, &cursor, hd, &rng, 1.0f, 0.1f);
            L->k_norm_off = (uint32_t)slab_alloc_f32(slab, &cursor, hd, &rng, 1.0f, 0.1f);
            L->head_gate_f32_off = (uint32_t)slab_alloc_f32(slab, &cursor, n_heads * hs, &rng, 0.0f, 0.08f);
            slab_alloc_q4(slab, &cursor, q_dim, hs, 0u, &rng, 0.025f, &L->q_qs_off, &L->q_sc_off);
            slab_alloc_q4(slab, &cursor, kv_dim, hs, 0u, &rng, 0.025f, &L->k_qs_off, &L->k_sc_off);
            slab_alloc_q4(slab, &cursor, kv_dim, hs, 0u, &rng, 0.025f, &L->v_qs_off, &L->v_sc_off);
            slab_alloc_q4(slab, &cursor, hs, q_dim, 0u, &rng, 0.025f, &L->o_qs_off, &L->o_sc_off);

            uint32_t cap = is_sw ? sw : kv_cap;
            size_t kv_tb = align_up_sz(kv_q8_tensor_bytes(n_kv, cap, hd), 128u);
            st_cursor = align_up_sz(st_cursor, 128u);
            L->kv_k_off = (uint32_t)st_cursor; st_cursor += kv_tb;
            L->kv_v_off = (uint32_t)st_cursor; st_cursor += kv_tb;
        }
        slab_alloc_q4(slab, &cursor, inter, hs, 1u, &rng, 0.025f, &L->ffn_gate_qs_off, &L->ffn_gate_sc_off);
        slab_alloc_q4(slab, &cursor, inter, hs, 1u, &rng, 0.025f, &L->ffn_up_qs_off, &L->ffn_up_sc_off);
        slab_alloc_q4(slab, &cursor, hs, inter, 0u, &rng, 0.025f, &L->ffn_down_qs_off, &L->ffn_down_sc_off);
    }
    size_t slab_bytes = align_up_sz(cursor, 128u);
    size_t state_bytes = align_up_sz(st_cursor, 128u);

    float *h_in = (float *)xalloc_aligned(128u, (size_t)total_b * hs * 4u);
    for (size_t i = 0u; i < (size_t)total_b * hs; i++) h_in[i] = rng_f32(&rng, 1.0f);

    float *h_hvx = (float *)xalloc_aligned(128u, (size_t)total_b * hs * 4u);
    float *h_hmx_nowrap = (float *)xalloc_aligned(128u, (size_t)32u * hs * 4u);
    float *h_hmx_wrap = (float *)xalloc_aligned(128u, (size_t)total_b * hs * 4u);
    uint8_t *st_hvx = (uint8_t *)xalloc_aligned(128u, state_bytes);
    uint8_t *st_hmx = (uint8_t *)xalloc_aligned(128u, state_bytes);
    uint64_t init_out[6] = {0};
    uint64_t stats[13] = {0};

    if (call_op_init(4u, 8u * 1024u * 1024u, 0u, init_out) != 0) return 401;
    memset(st_hvx, 0, state_bytes);
    for (uint32_t pos0 = 0u; pos0 < total_b; pos0 += 32u) {
        if (run_qwen35_chunk(slab, slab_bytes, &sd, pos0, 32u, 1000000.0f, 10000.0f, h_in, h_hvx, st_hvx, state_bytes, stats) != 0) return 402;
    }

    if (call_op_init(4u, 8u * 1024u * 1024u, 1u, init_out) != 0 || !hmx_is_ready()) return 403;
    memset(st_hmx, 0, state_bytes);
    {
        int rc = run_qwen35_chunk(slab, slab_bytes, &sd, 0u, 32u, 1000000.0f, 10000.0f, h_in, h_hmx_nowrap, st_hmx, state_bytes, stats);
        if (rc != 0 || stats[7] != 19ULL || stats[8] != 0ULL) return 404;
        double max_abs = 0.0, rel_rms = 0.0;
        compute_diff_stats(h_hmx_nowrap, h_hvx, (size_t)32u * hs, &max_abs, &rel_rms);
        printf("LFM3_STYLE HMX_B32 (sw=32 no-wrap): rel_rms=%.6f ran=%llu\n", rel_rms, (unsigned long long)stats[7]);
        if (!(rel_rms < 3.0e-2)) return 405;
    }

    memset(st_hmx, 0, state_bytes);
    {
        int rc = run_qwen35_chunk(slab, slab_bytes, &sd, 0u, total_b, 1000000.0f, 10000.0f, h_in, h_hmx_wrap, st_hmx, state_bytes, stats);
        if (rc != 0 || stats[7] != 19ULL || stats[8] != 0ULL) return 406;
        double max_abs = 0.0, rel_rms = 0.0;
        compute_diff_stats(h_hmx_wrap, h_hvx, (size_t)total_b * hs, &max_abs, &rel_rms);
        double c_max = 0.0, c_rel = 0.0;
        compute_diff_stats(
            (const float *)(st_hmx + sd.layers[0].state_conv_off),
            (const float *)(st_hvx + sd.layers[0].state_conv_off),
            (size_t)(conv_k - 1u) * hs, &c_max, &c_rel
        );
        printf("LFM3_STYLE HMX_B64 (sw=32 wrap): h_rel=%.6f conv_rel=%.6f ran=%llu\n",
            rel_rms, c_rel, (unsigned long long)stats[7]);
        if (!(rel_rms < 3.0e-2) || !(c_rel < 2.0e-2)) return 407;
    }

    free(slab); free(h_in); free(h_hvx); free(h_hmx_nowrap); free(h_hmx_wrap); free(st_hvx); free(st_hmx);
    return 0;
}

static int test_minicpm5_and_granite_gqa_mixed_q3_and_f16kv(void) {
    uint64_t rng = 0x52B3B8B0CAFEBABEULL;
    uint64_t init_out[6] = {0};
    uint64_t stats[13] = {0};

    {
        const uint32_t hs = 512u, inter = 1024u, n_heads = 16u, n_kv = 2u, hd = 128u;
        const uint32_t q_dim = n_heads * hd, kv_dim = n_kv * hd, kv_cap = 128u, total_b = 48u;
        uint8_t *slab = (uint8_t *)xalloc_aligned(128u, 16u * 1024u * 1024u);
        size_t cursor = 0u, st_cursor = 0u;

        qwen35_slab_desc_t sd;
        memset(&sd, 0, sizeof(sd));
        sd.num_layers = 2u;
        sd.hidden_size = hs;
        sd.intermediate_size = inter;
        sd.num_heads = n_heads;
        sd.num_kv_heads = n_kv;
        sd.head_dim = hd;
        sd.rotary_dim = 128u;
        sd.kv_capacity = kv_cap;
        sd.rms_norm_eps = 1e-6f;
        sd.attention_scale = 1.0f / sqrtf((float)hd);
        sd.flags = QWEN35_SLAB_FLAG_KV_Q8;

        for (uint32_t li = 0u; li < 2u; li++) {
            qwen35_layer_desc_t *L = &sd.layers[li];
            L->layer_idx = li;
            L->is_full_attn = QWEN35_LAYER_FULL_ATTN;
            L->attn_norm_off = (uint32_t)slab_alloc_f32(slab, &cursor, hs, &rng, 1.0f, 0.1f);
            L->post_attn_norm_off = (uint32_t)slab_alloc_f32(slab, &cursor, hs, &rng, 1.0f, 0.1f);
            slab_alloc_q4(slab, &cursor, q_dim, hs, 1u, &rng, 0.025f, &L->q_qs_off, &L->q_sc_off);
            slab_alloc_q4(slab, &cursor, kv_dim, hs, 0u, &rng, 0.025f, &L->k_qs_off, &L->k_sc_off);
            slab_alloc_q4(slab, &cursor, kv_dim, hs, 0u, &rng, 0.025f, &L->v_qs_off, &L->v_sc_off);
            slab_alloc_q4(slab, &cursor, hs, q_dim, 0u, &rng, 0.025f, &L->o_qs_off, &L->o_sc_off);
            if (li == 0u) {
                L->mat_dtypes = (1u << (MAT_STRIPE_BIT_BASE + 0u));
                slab_alloc_q4(slab, &cursor, inter, hs, 0u, &rng, 0.025f, &L->ffn_gate_qs_off, &L->ffn_gate_sc_off);
                slab_alloc_q4(slab, &cursor, inter, hs, 0u, &rng, 0.025f, &L->ffn_up_qs_off, &L->ffn_up_sc_off);
                slab_alloc_q4(slab, &cursor, hs, inter, 0u, &rng, 0.025f, &L->ffn_down_qs_off, &L->ffn_down_sc_off);
            } else {
                L->mat_dtypes = (1u << (MAT_STRIPE_BIT_BASE + 0u))
                              | (1u << (MAT_STRIPE_BIT_BASE + 4u))
                              | (1u << (MAT_STRIPE_BIT_BASE + 5u))
                              | (MAT_DTYPE_Q3_G32 << (4u * 2u))
                              | (MAT_DTYPE_Q3_G32 << (5u * 2u))
                              | (MAT_DTYPE_Q3_G32 << (6u * 2u));
                slab_alloc_q3(slab, &cursor, inter, hs, 1u, &rng, 0.025f, &L->ffn_gate_qs_off, &L->ffn_gate_hi_off, &L->ffn_gate_sc_off);
                slab_alloc_q3(slab, &cursor, inter, hs, 1u, &rng, 0.025f, &L->ffn_up_qs_off, &L->ffn_up_hi_off, &L->ffn_up_sc_off);
                slab_alloc_q3(slab, &cursor, hs, inter, 0u, &rng, 0.025f, &L->ffn_down_qs_off, &L->ffn_down_hi_off, &L->ffn_down_sc_off);
            }
            size_t kv_tb = align_up_sz(kv_q8_tensor_bytes(n_kv, kv_cap, hd), 128u);
            st_cursor = align_up_sz(st_cursor, 128u);
            L->kv_k_off = (uint32_t)st_cursor; st_cursor += kv_tb;
            L->kv_v_off = (uint32_t)st_cursor; st_cursor += kv_tb;
        }
        size_t slab_bytes = align_up_sz(cursor, 128u);
        size_t state_bytes = align_up_sz(st_cursor, 128u);
        float *h_in = (float *)xalloc_aligned(128u, (size_t)total_b * hs * 4u);
        for (size_t i = 0u; i < (size_t)total_b * hs; i++) h_in[i] = rng_f32(&rng, 1.0f);
        float *h_hvx = (float *)xalloc_aligned(128u, (size_t)total_b * hs * 4u);
        float *h_hmx = (float *)xalloc_aligned(128u, (size_t)total_b * hs * 4u);
        uint8_t *st = (uint8_t *)xalloc_aligned(128u, state_bytes);

        if (call_op_init(4u, 8u * 1024u * 1024u, 0u, init_out) != 0) return 501;
        memset(st, 0, state_bytes);
        if (run_qwen35_chunk(slab, slab_bytes, &sd, 0u, 32u, 10000.0f, 10000.0f, h_in, h_hvx, st, state_bytes, stats) != 0) return 502;
        if (run_qwen35_chunk(slab, slab_bytes, &sd, 32u, 16u, 10000.0f, 10000.0f, h_in, h_hvx, st, state_bytes, stats) != 0) return 503;

        if (call_op_init(4u, 8u * 1024u * 1024u, 1u, init_out) != 0 || !hmx_is_ready()) return 504;
        memset(st, 0, state_bytes);
        g_hmx_fused_job.act_kind = 99u;
        g_hmx_fused_job.gate_dtype = 99u;
        g_hmx_fused_job.batch = 0u;
        int rc = run_qwen35_chunk(slab, slab_bytes, &sd, 0u, total_b, 10000.0f, 10000.0f, h_in, h_hmx, st, state_bytes, stats);
        if (rc != 0 || stats[7] != 14ULL || stats[8] != 0ULL) {
            fprintf(stderr, "FAIL: MiniCPM5 G=8 mixed-Q3 expected ran=14 fb=0, got rc=%d ran=%llu fb=%llu\n",
                rc, (unsigned long long)stats[7], (unsigned long long)stats[8]);
            return 505;
        }
        if (g_hmx_fused_job.act_kind != HMX_ACT_SILU || g_hmx_fused_job.gate_dtype != MAT_DTYPE_Q3_G32 || g_hmx_fused_job.batch != total_b) {
            fprintf(stderr, "FAIL: MiniCPM5 L1 Q3 fused SwiGLU did not run (act=%u dt=%u b=%u)\n",
                g_hmx_fused_job.act_kind, g_hmx_fused_job.gate_dtype, g_hmx_fused_job.batch);
            return 505;
        }
        double max_abs = 0.0, rel_rms = 0.0;
        compute_diff_stats(h_hmx, h_hvx, (size_t)total_b * hs, &max_abs, &rel_rms);
        printf("MINICPM5_STYLE G=8 hd=128 mixed-Q3 B=48: rel_rms=%.6f ran=%llu\n", rel_rms, (unsigned long long)stats[7]);
        if (!(rel_rms < 4.0e-2)) return 506;

        float *h_cmp = (float *)xalloc_aligned(128u, (size_t)total_b * hs * 4u);
        g_hmx.attn_enabled = 0u;
        memset(st, 0, state_bytes);
        if (run_qwen35_chunk(slab, slab_bytes, &sd, 0u, total_b, 10000.0f, 10000.0f, h_in, h_cmp, st, state_bytes, stats) != 0) return 507;
        g_hmx.attn_enabled = 1u;
        double a_max = 0.0, a_rel = 0.0;
        compute_diff_stats(h_hmx, h_cmp, (size_t)total_b * hs, &a_max, &a_rel);
        printf("MINICPM5_STYLE HMX_ATTN vs HVX_ATTN: rel_rms=%.6f\n", a_rel);
        if (!(a_rel < 2.0e-2)) return 508;

        if (call_op_init(4u, 8u * 1024u * 1024u, 0u, init_out) != 0) return 509;
        memset(st, 0, state_bytes);
        if (run_qwen35_chunk(slab, slab_bytes, &sd, 0u, total_b, 10000.0f, 10000.0f, h_in, h_cmp, st, state_bytes, stats) != 0) return 510;
        double c_max = 0.0, c_rel = 0.0;
        compute_diff_stats(h_cmp, h_hvx, (size_t)total_b * hs, &c_max, &c_rel);
        printf("MINICPM5_STYLE HVX_B48_CHUNKED vs HVX_B32_16: max_abs=%.7f rel_rms=%.7f\n", c_max, c_rel);
        if (c_max != 0.0) return 511;
        free(h_cmp);
        free(slab); free(h_in); free(h_hvx); free(h_hmx); free(st);
    }

    {
        const uint32_t hs = 512u, inter = 1024u, n_heads = 20u, n_kv = 4u, hd = 64u;
        const uint32_t q_dim = n_heads * hd, kv_dim = n_kv * hd, kv_cap = 128u, total_b = 48u;
        uint8_t *slab = (uint8_t *)xalloc_aligned(128u, 16u * 1024u * 1024u);
        size_t cursor = 0u;

        qwen35_slab_desc_t sd;
        memset(&sd, 0, sizeof(sd));
        sd.num_layers = 1u;
        sd.hidden_size = hs;
        sd.intermediate_size = inter;
        sd.num_heads = n_heads;
        sd.num_kv_heads = n_kv;
        sd.head_dim = hd;
        sd.rotary_dim = 64u;
        sd.kv_capacity = kv_cap;
        sd.rms_norm_eps = 1e-6f;
        sd.attention_scale = 1.0f / 64.0f;

        qwen35_layer_desc_t *L = &sd.layers[0];
        L->layer_idx = 0u;
        L->is_full_attn = QWEN35_LAYER_FULL_ATTN;
        L->attn_norm_off = (uint32_t)slab_alloc_f32(slab, &cursor, hs, &rng, 1.0f, 0.1f);
        L->post_attn_norm_off = (uint32_t)slab_alloc_f32(slab, &cursor, hs, &rng, 1.0f, 0.1f);
        slab_alloc_q4(slab, &cursor, q_dim, hs, 0u, &rng, 0.025f, &L->q_qs_off, &L->q_sc_off);
        slab_alloc_q4(slab, &cursor, kv_dim, hs, 0u, &rng, 0.025f, &L->k_qs_off, &L->k_sc_off);
        slab_alloc_q4(slab, &cursor, kv_dim, hs, 0u, &rng, 0.025f, &L->v_qs_off, &L->v_sc_off);
        slab_alloc_q4(slab, &cursor, hs, q_dim, 0u, &rng, 0.025f, &L->o_qs_off, &L->o_sc_off);
        slab_alloc_q4(slab, &cursor, inter, hs, 0u, &rng, 0.025f, &L->ffn_gate_qs_off, &L->ffn_gate_sc_off);
        slab_alloc_q4(slab, &cursor, inter, hs, 0u, &rng, 0.025f, &L->ffn_up_qs_off, &L->ffn_up_sc_off);
        slab_alloc_q4(slab, &cursor, hs, inter, 0u, &rng, 0.025f, &L->ffn_down_qs_off, &L->ffn_down_sc_off);
        size_t slab_bytes = align_up_sz(cursor, 128u);

        float *h_in = (float *)xalloc_aligned(128u, (size_t)total_b * hs * 4u);
        for (size_t i = 0u; i < (size_t)total_b * hs; i++) h_in[i] = rng_f32(&rng, 1.0f);
        float *h_hvx = (float *)xalloc_aligned(128u, (size_t)total_b * hs * 4u);
        float *h_hmx = (float *)xalloc_aligned(128u, (size_t)total_b * hs * 4u);

        for (uint32_t fmt_i = 0u; fmt_i < 2u; fmt_i++) {
            uint32_t is_q8 = (fmt_i == 0u) ? 1u : 0u;
            sd.flags = is_q8 ? QWEN35_SLAB_FLAG_KV_Q8 : 0u;
            size_t kv_tb = is_q8
                ? align_up_sz(kv_q8_tensor_bytes(n_kv, kv_cap, hd), 128u)
                : align_up_sz((size_t)n_kv * kv_cap * hd * 2u, 128u);
            L->kv_k_off = 0u;
            L->kv_v_off = (uint32_t)kv_tb;
            size_t state_bytes = 2u * kv_tb;
            uint8_t *st = (uint8_t *)xalloc_aligned(128u, state_bytes);

            if (call_op_init(4u, 8u * 1024u * 1024u, 0u, init_out) != 0) return 520;
            memset(st, 0, state_bytes);
            if (run_qwen35_chunk(slab, slab_bytes, &sd, 0u, 32u, 10000.0f, 10000.0f, h_in, h_hvx, st, state_bytes, stats) != 0) return 521;
            if (run_qwen35_chunk(slab, slab_bytes, &sd, 32u, 16u, 10000.0f, 10000.0f, h_in, h_hvx, st, state_bytes, stats) != 0) return 522;

            if (call_op_init(4u, 8u * 1024u * 1024u, 1u, init_out) != 0 || !hmx_is_ready()) return 523;
            memset(st, 0, state_bytes);
            int rc = run_qwen35_chunk(slab, slab_bytes, &sd, 0u, total_b, 10000.0f, 10000.0f, h_in, h_hmx, st, state_bytes, stats);
            if (rc != 0 || stats[7] != 7ULL || stats[8] != 0ULL) return 524;
            double max_abs = 0.0, rel_rms = 0.0;
            compute_diff_stats(h_hmx, h_hvx, (size_t)total_b * hs, &max_abs, &rel_rms);
            printf("GRANITE_STYLE G=5 hd=64 %s B=48: rel_rms=%.6f ran=%llu\n",
                is_q8 ? "Q8_KV" : "F16_KV", rel_rms, (unsigned long long)stats[7]);
            if (!(rel_rms < 3.0e-2)) return 525;
            free(st);
        }
        free(slab); free(h_in); free(h_hvx); free(h_hmx);
    }

    return 0;
}

static void rmsnorm_f64_ref(const float *x, const float *w, uint32_t n, float eps, float *out) {
    double ss = 0.0;
    for (uint32_t i = 0u; i < n; i++) ss += (double)x[i] * (double)x[i];
    double inv = 1.0 / sqrt(ss / (double)n + (double)eps);
    for (uint32_t i = 0u; i < n; i++) out[i] = (float)((double)x[i] * inv * (double)w[i]);
}

static void rope_head_f64_ref(float *v, uint32_t rot, uint32_t pos, float theta) {
    uint32_t half = rot >> 1;
    for (uint32_t k = 0u; k < half; k++) {
        double inv_f = pow((double)theta, -2.0 * (double)k / (double)rot);
        double ang = (double)pos * inv_f;
        double c = cos(ang), s = sin(ang);
        double a = (double)v[k], b = (double)v[k + half];
        v[k]        = (float)(a * c - b * s);
        v[k + half] = (float)(a * s + b * c);
    }
}

static void q8_roundtrip_vec_ref(const float *src, float *dst, uint32_t hd) {
    uint32_t n_grp = hd >> 5;
    for (uint32_t g = 0u; g < n_grp; g++) {
        float amax = 0.0f;
        for (uint32_t i = 0u; i < 32u; i++) {
            float a = fabsf(src[g * 32u + i]);
            if (a > amax) amax = a;
        }
        uint16_t sc_h = f32_to_f16_bits(amax);
        float sc_f = emu_f16_to_f32(sc_h);
        float inv = (sc_f > 0.0f) ? (127.0f / sc_f) : 0.0f;
        float dec = sc_f * (1.0f / 127.0f);
        for (uint32_t i = 0u; i < 32u; i++) {
            int32_t q = (int32_t)lrintf(src[g * 32u + i] * inv);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            dst[g * 32u + i] = (float)q * dec;
        }
    }
}

static void lfm3_sliding_layer_f64_step(
    const uint8_t *slab, const qwen35_slab_desc_t *sd, const qwen35_layer_desc_t *L,
    float sw_theta, uint32_t pos0, uint32_t batch,
    const float *h_in, float *h_out,
    float *k_hist, float *v_hist
) {
    uint32_t hs = sd->hidden_size;
    uint32_t inter = sd->intermediate_size;
    uint32_t n_heads = sd->num_heads;
    uint32_t n_kv = sd->num_kv_heads;
    uint32_t hd = sd->head_dim;
    uint32_t G = n_heads / n_kv;
    uint32_t q_dim = n_heads * hd;
    uint32_t kv_dim = n_kv * hd;
    uint32_t sw = sd->sliding_window;
    float eps = sd->rms_norm_eps;
    double scale = (double)sd->attention_scale;

    const float *an_w   = (const float *)(slab + L->attn_norm_off);
    const float *pan_w  = (const float *)(slab + L->post_attn_norm_off);
    const float *pop_w  = (const float *)(slab + L->post_op_norm_off);
    const float *pfn_w  = (const float *)(slab + L->post_ffn_norm_off);
    const float *qn_w   = (const float *)(slab + L->q_norm_off);
    const float *kn_w   = (const float *)(slab + L->k_norm_off);
    const float *hg_w   = (const float *)(slab + L->head_gate_f32_off);

    float *norm_b  = (float *)malloc((size_t)batch * hs * 4u);
    float *q_b     = (float *)malloc((size_t)batch * q_dim * 4u);
    float *k_b     = (float *)malloc((size_t)batch * kv_dim * 4u);
    float *v_b     = (float *)malloc((size_t)batch * kv_dim * 4u);
    float *at_b    = (float *)malloc((size_t)batch * q_dim * 4u);
    float *o_b     = (float *)malloc((size_t)batch * hs * 4u);
    float *h_mid   = (float *)malloc((size_t)batch * hs * 4u);
    float *g_b     = (float *)malloc((size_t)batch * inter * 4u);
    float *u_b     = (float *)malloc((size_t)batch * inter * 4u);
    float *mlp_o   = (float *)malloc((size_t)batch * hs * 4u);
    double *sc_tmp = (double *)malloc((size_t)(sw + 4u) * sizeof(double));

    for (uint32_t bt = 0u; bt < batch; bt++) {
        rmsnorm_f64_ref(h_in + (size_t)bt * hs, an_w, hs, eps, norm_b + (size_t)bt * hs);
    }
    q4_gemm_f64_ref(slab + L->q_qs_off, (const uint16_t *)(slab + L->q_sc_off), norm_b, q_dim, hs, batch, q_b);
    q4_gemm_f64_ref(slab + L->k_qs_off, (const uint16_t *)(slab + L->k_sc_off), norm_b, kv_dim, hs, batch, k_b);
    q4_gemm_f64_ref(slab + L->v_qs_off, (const uint16_t *)(slab + L->v_sc_off), norm_b, kv_dim, hs, batch, v_b);

    for (uint32_t bt = 0u; bt < batch; bt++) {
        uint32_t pq = pos0 + bt;
        for (uint32_t h = 0u; h < n_heads; h++) {
            float *qh = q_b + (size_t)bt * q_dim + (size_t)h * hd;
            rmsnorm_f64_ref(qh, qn_w, hd, eps, qh);
            rope_head_f64_ref(qh, hd, pq, sw_theta);
        }
        for (uint32_t kh = 0u; kh < n_kv; kh++) {
            float *kp = k_b + (size_t)bt * kv_dim + (size_t)kh * hd;
            float *vp = v_b + (size_t)bt * kv_dim + (size_t)kh * hd;
            rmsnorm_f64_ref(kp, kn_w, hd, eps, kp);
            rope_head_f64_ref(kp, hd, pq, sw_theta);
            q8_roundtrip_vec_ref(kp, k_hist + ((size_t)pq * n_kv + kh) * hd, hd);
            q8_roundtrip_vec_ref(vp, v_hist + ((size_t)pq * n_kv + kh) * hd, hd);
        }
        uint32_t st_p = (pq + 1u > sw) ? (pq + 1u - sw) : 0u;
        uint32_t slen = (pq + 1u) - st_p;
        const float *nb = norm_b + (size_t)bt * hs;
        for (uint32_t h = 0u; h < n_heads; h++) {
            uint32_t kvh = h / G;
            const float *qh = q_b + (size_t)bt * q_dim + (size_t)h * hd;
            double m = -1e300;
            for (uint32_t t = 0u; t < slen; t++) {
                const float *kh = k_hist + ((size_t)(st_p + t) * n_kv + kvh) * hd;
                double d = 0.0;
                for (uint32_t j = 0u; j < hd; j++) d += (double)qh[j] * (double)kh[j];
                d *= scale;
                sc_tmp[t] = d;
                if (d > m) m = d;
            }
            double sum_w = 0.0;
            for (uint32_t t = 0u; t < slen; t++) {
                sc_tmp[t] = exp(sc_tmp[t] - m);
                sum_w += sc_tmp[t];
            }
            double inv_w = 1.0 / sum_w;
            double hg_dot = 0.0;
            const float *hgr = hg_w + (size_t)h * hs;
            for (uint32_t j = 0u; j < hs; j++) hg_dot += (double)hgr[j] * (double)nb[j];
            double hg_sig = 1.0 / (1.0 + exp(-hg_dot));
            float *oh = at_b + (size_t)bt * q_dim + (size_t)h * hd;
            for (uint32_t j = 0u; j < hd; j++) {
                double acc = 0.0;
                for (uint32_t t = 0u; t < slen; t++) {
                    const float *vh = v_hist + ((size_t)(st_p + t) * n_kv + kvh) * hd;
                    acc += sc_tmp[t] * inv_w * (double)vh[j];
                }
                oh[j] = (float)(acc * hg_sig);
            }
        }
    }

    q4_gemm_f64_ref(slab + L->o_qs_off, (const uint16_t *)(slab + L->o_sc_off), at_b, hs, q_dim, batch, o_b);
    for (uint32_t bt = 0u; bt < batch; bt++) {
        float tmp[256];
        rmsnorm_f64_ref(o_b + (size_t)bt * hs, pop_w, hs, eps, tmp);
        for (uint32_t i = 0u; i < hs; i++) h_mid[(size_t)bt * hs + i] = h_in[(size_t)bt * hs + i] + tmp[i];
        rmsnorm_f64_ref(h_mid + (size_t)bt * hs, pan_w, hs, eps, norm_b + (size_t)bt * hs);
    }

    q4_gemm_f64_ref(slab + L->ffn_gate_qs_off, (const uint16_t *)(slab + L->ffn_gate_sc_off), norm_b, inter, hs, batch, g_b);
    q4_gemm_f64_ref(slab + L->ffn_up_qs_off, (const uint16_t *)(slab + L->ffn_up_sc_off), norm_b, inter, hs, batch, u_b);
    for (size_t i = 0u; i < (size_t)batch * inter; i++) {
        double gv = (double)g_b[i];
        g_b[i] = (float)((gv / (1.0 + exp(-gv))) * (double)u_b[i]);
    }
    q4_gemm_f64_ref(slab + L->ffn_down_qs_off, (const uint16_t *)(slab + L->ffn_down_sc_off), g_b, hs, inter, batch, mlp_o);
    for (uint32_t bt = 0u; bt < batch; bt++) {
        float tmp[256];
        rmsnorm_f64_ref(mlp_o + (size_t)bt * hs, pfn_w, hs, eps, tmp);
        for (uint32_t i = 0u; i < hs; i++) h_out[(size_t)bt * hs + i] = h_mid[(size_t)bt * hs + i] + tmp[i];
    }

    free(norm_b); free(q_b); free(k_b); free(v_b); free(at_b); free(o_b);
    free(h_mid); free(g_b); free(u_b); free(mlp_o); free(sc_tmp);
}

static int test_lfm3_sw_slack_cross_window_decode_and_rollback(void) {
    uint64_t rng = 0x51A03840F00DCAFEULL;
    const uint32_t hs = 256u, inter = 512u, n_heads = 16u, n_kv = 4u, hd = 128u;
    const uint32_t q_dim = n_heads * hd, kv_dim = n_kv * hd;
    const uint32_t sw = 256u, sw_cap = sw + HMX_MAX_BATCH, kv_cap = 2048u;
    const uint32_t max_pos = 1200u;

    uint8_t *slab = (uint8_t *)xalloc_aligned(128u, 16u * 1024u * 1024u);
    size_t cursor = 0u;

    qwen35_slab_desc_t sd_slack;
    memset(&sd_slack, 0, sizeof(sd_slack));
    sd_slack.num_layers = 1u;
    sd_slack.hidden_size = hs;
    sd_slack.intermediate_size = inter;
    sd_slack.num_heads = n_heads;
    sd_slack.num_kv_heads = n_kv;
    sd_slack.head_dim = hd;
    sd_slack.rotary_dim = 64u;
    sd_slack.kv_capacity = kv_cap;
    sd_slack.rms_norm_eps = 1e-6f;
    sd_slack.attention_scale = 1.0f / sqrtf((float)hd);
    sd_slack.flags = QWEN35_SLAB_FLAG_QK_NORM
                   | QWEN35_SLAB_FLAG_SANDWICH_NORM
                   | QWEN35_SLAB_FLAG_HEAD_GATE
                   | QWEN35_SLAB_FLAG_DUAL_ROPE
                   | QWEN35_SLAB_FLAG_KV_Q8;
    sd_slack.sliding_window = sw;
    sd_slack.sw_kv_capacity = sw_cap;

    qwen35_layer_desc_t *L = &sd_slack.layers[0];
    L->layer_idx = 0u;
    L->is_full_attn = QWEN35_LAYER_SLIDING_ATTN;
    L->attn_norm_off = (uint32_t)slab_alloc_f32(slab, &cursor, hs, &rng, 1.0f, 0.1f);
    L->post_attn_norm_off = (uint32_t)slab_alloc_f32(slab, &cursor, hs, &rng, 1.0f, 0.1f);
    L->post_op_norm_off = (uint32_t)slab_alloc_f32(slab, &cursor, hs, &rng, 1.0f, 0.1f);
    L->post_ffn_norm_off = (uint32_t)slab_alloc_f32(slab, &cursor, hs, &rng, 1.0f, 0.1f);
    L->q_norm_off = (uint32_t)slab_alloc_f32(slab, &cursor, hd, &rng, 1.0f, 0.1f);
    L->k_norm_off = (uint32_t)slab_alloc_f32(slab, &cursor, hd, &rng, 1.0f, 0.1f);
    L->head_gate_f32_off = (uint32_t)slab_alloc_f32(slab, &cursor, n_heads * hs, &rng, 0.0f, 0.08f);
    slab_alloc_q4(slab, &cursor, q_dim, hs, 0u, &rng, 0.025f, &L->q_qs_off, &L->q_sc_off);
    slab_alloc_q4(slab, &cursor, kv_dim, hs, 0u, &rng, 0.025f, &L->k_qs_off, &L->k_sc_off);
    slab_alloc_q4(slab, &cursor, kv_dim, hs, 0u, &rng, 0.025f, &L->v_qs_off, &L->v_sc_off);
    slab_alloc_q4(slab, &cursor, hs, q_dim, 0u, &rng, 0.025f, &L->o_qs_off, &L->o_sc_off);
    slab_alloc_q4(slab, &cursor, inter, hs, 0u, &rng, 0.025f, &L->ffn_gate_qs_off, &L->ffn_gate_sc_off);
    slab_alloc_q4(slab, &cursor, inter, hs, 0u, &rng, 0.025f, &L->ffn_up_qs_off, &L->ffn_up_sc_off);
    slab_alloc_q4(slab, &cursor, hs, inter, 0u, &rng, 0.025f, &L->ffn_down_qs_off, &L->ffn_down_sc_off);
    size_t slab_bytes = align_up_sz(cursor, 128u);

    size_t kv_tb_slack = align_up_sz(kv_q8_tensor_bytes(n_kv, sw_cap, hd), 128u);
    L->kv_k_off = 0u;
    L->kv_v_off = (uint32_t)kv_tb_slack;
    size_t st_bytes_slack = 2u * kv_tb_slack;

    qwen35_slab_desc_t sd_noslack = sd_slack;
    sd_noslack.sw_kv_capacity = 0u;
    size_t kv_tb_noslack = align_up_sz(kv_q8_tensor_bytes(n_kv, sw, hd), 128u);
    sd_noslack.layers[0].kv_k_off = 0u;
    sd_noslack.layers[0].kv_v_off = (uint32_t)kv_tb_noslack;
    size_t st_bytes_noslack = 2u * kv_tb_noslack;

    {
        qwen35_slab_desc_t sd_bad = sd_slack;
        sd_bad.sw_kv_capacity = 128u;
        if (qwen35_slab_check_striped(&sd_bad) != -2) return 601;
    }

    float *hist_k_src = (float *)xalloc_aligned(128u, (size_t)max_pos * kv_dim * 4u);
    float *hist_v_src = (float *)xalloc_aligned(128u, (size_t)max_pos * kv_dim * 4u);
    float *hist_k_q8  = (float *)xalloc_aligned(128u, (size_t)max_pos * kv_dim * 4u);
    float *hist_v_q8  = (float *)xalloc_aligned(128u, (size_t)max_pos * kv_dim * 4u);
    float *h_in_all   = (float *)xalloc_aligned(128u, (size_t)max_pos * hs * 4u);
    for (size_t i = 0u; i < (size_t)max_pos * kv_dim; i++) {
        hist_k_src[i] = rng_f32(&rng, 1.5f);
        hist_v_src[i] = rng_f32(&rng, 1.5f);
    }
    for (uint32_t p = 0u; p < max_pos; p++) {
        for (uint32_t kh = 0u; kh < n_kv; kh++) {
            size_t o = ((size_t)p * n_kv + kh) * hd;
            q8_roundtrip_vec_ref(hist_k_src + o, hist_k_q8 + o, hd);
            q8_roundtrip_vec_ref(hist_v_src + o, hist_v_q8 + o, hd);
        }
    }
    for (size_t i = 0u; i < (size_t)max_pos * hs; i++) h_in_all[i] = rng_f32(&rng, 1.0f);

    float *h_hmx         = (float *)xalloc_aligned(128u, (size_t)max_pos * hs * 4u);
    float *h_hmx_noattn  = (float *)xalloc_aligned(128u, (size_t)max_pos * hs * 4u);
    float *h_hvx_slack   = (float *)xalloc_aligned(128u, (size_t)max_pos * hs * 4u);
    float *h_hvx_noslack = (float *)xalloc_aligned(128u, (size_t)max_pos * hs * 4u);
    float *h_cpu_ref     = (float *)xalloc_aligned(128u, (size_t)max_pos * hs * 4u);
    float *ref_k_work    = (float *)xalloc_aligned(128u, (size_t)max_pos * kv_dim * 4u);
    float *ref_v_work    = (float *)xalloc_aligned(128u, (size_t)max_pos * kv_dim * 4u);

    uint8_t *st_hmx         = (uint8_t *)xalloc_aligned(128u, st_bytes_slack);
    uint8_t *st_hmx_noattn  = (uint8_t *)xalloc_aligned(128u, st_bytes_slack);
    uint8_t *st_hvx_slack   = (uint8_t *)xalloc_aligned(128u, st_bytes_slack);
    uint8_t *st_hvx_noslack = (uint8_t *)xalloc_aligned(128u, st_bytes_noslack);

    uint64_t init_out[6] = {0};
    uint64_t stats[13] = {0};
    const uint32_t pos0_list[4]  = { 200u, 250u, 300u, 1000u };
    const uint32_t batch_list[2] = { 64u, 128u };

    for (uint32_t pi = 0u; pi < 4u; pi++) {
        uint32_t pos0 = pos0_list[pi];
        for (uint32_t bi = 0u; bi < 2u; bi++) {
            uint32_t batch = batch_list[bi];

            memset(st_hmx, 0, st_bytes_slack);
            memset(st_hvx_noslack, 0, st_bytes_noslack);
            uint32_t p_fill0 = (pos0 > sw_cap) ? (pos0 - sw_cap) : 0u;
            for (uint32_t p = p_fill0; p < pos0; p++) {
                uint32_t s_sl = p % sw_cap;
                for (uint32_t kh = 0u; kh < n_kv; kh++) {
                    size_t o = ((size_t)p * n_kv + kh) * hd;
                    kv_q8_store_kv_row(
                        st_hmx + sd_slack.layers[0].kv_k_off,
                        st_hmx + sd_slack.layers[0].kv_v_off,
                        hist_k_src + o, hist_v_src + o,
                        (size_t)kh * sw_cap + s_sl, n_kv, sw_cap, hd
                    );
                }
            }
            uint32_t p_fill_ns = (pos0 > sw) ? (pos0 - sw) : 0u;
            for (uint32_t p = p_fill_ns; p < pos0; p++) {
                uint32_t s_ns = p % sw;
                for (uint32_t kh = 0u; kh < n_kv; kh++) {
                    size_t o = ((size_t)p * n_kv + kh) * hd;
                    kv_q8_store_kv_row(
                        st_hvx_noslack + sd_noslack.layers[0].kv_k_off,
                        st_hvx_noslack + sd_noslack.layers[0].kv_v_off,
                        hist_k_src + o, hist_v_src + o,
                        (size_t)kh * sw + s_ns, n_kv, sw, hd
                    );
                }
            }
            memcpy(st_hmx_noattn, st_hmx, st_bytes_slack);
            memcpy(st_hvx_slack, st_hmx, st_bytes_slack);
            memcpy(ref_k_work, hist_k_q8, (size_t)pos0 * kv_dim * 4u);
            memcpy(ref_v_work, hist_v_q8, (size_t)pos0 * kv_dim * 4u);

            if (call_op_init(4u, 8u * 1024u * 1024u, 0u, init_out) != 0) return 602;
            for (uint32_t t0 = 0u; t0 < batch; t0 += 32u) {
                uint32_t tb = (batch - t0 > 32u) ? 32u : (batch - t0);
                if (run_qwen35_chunk(slab, slab_bytes, &sd_slack, pos0 + t0, tb, 1000000.0f, 10000.0f, h_in_all, h_hvx_slack, st_hvx_slack, st_bytes_slack, stats) != 0) return 603;
                if (run_qwen35_chunk(slab, slab_bytes, &sd_noslack, pos0 + t0, tb, 1000000.0f, 10000.0f, h_in_all, h_hvx_noslack, st_hvx_noslack, st_bytes_noslack, stats) != 0) return 604;
            }
            double hvx_max = 0.0, hvx_rel = 0.0;
            compute_diff_stats(
                h_hvx_slack + (size_t)pos0 * hs,
                h_hvx_noslack + (size_t)pos0 * hs,
                (size_t)batch * hs, &hvx_max, &hvx_rel
            );
            if (hvx_max != 0.0) {
                fprintf(stderr, "FAIL: HVX slack vs noslack pos0=%u B=%u max_abs=%.7f\n", pos0, batch, hvx_max);
                return 605;
            }

            if (call_op_init(4u, 8u * 1024u * 1024u, 1u, init_out) != 0 || !hmx_is_ready()) return 606;
            g_hmx_attn_job.batch = 0u;
            int rc = run_qwen35_chunk(slab, slab_bytes, &sd_slack, pos0, batch, 1000000.0f, 10000.0f, h_in_all, h_hmx, st_hmx, st_bytes_slack, stats);
            if (rc != 0 || stats[7] != 7ULL || stats[8] != 0ULL) {
                fprintf(stderr, "FAIL: HMX slack pos0=%u B=%u rc=%d ran=%llu fb=%llu\n",
                    pos0, batch, rc, (unsigned long long)stats[7], (unsigned long long)stats[8]);
                return 607;
            }
            if (g_hmx_attn_job.batch != batch) {
                fprintf(stderr, "FAIL: HMX attention did not run directly at pos0=%u B=%u (got job.batch=%u)\n",
                    pos0, batch, g_hmx_attn_job.batch);
                return 608;
            }

            g_hmx.attn_enabled = 0u;
            g_hmx_attn_job.batch = 0u;
            if (run_qwen35_chunk(slab, slab_bytes, &sd_slack, pos0, batch, 1000000.0f, 10000.0f, h_in_all, h_hmx_noattn, st_hmx_noattn, st_bytes_slack, stats) != 0) return 609;
            if (g_hmx_attn_job.batch != 0u) return 609;
            g_hmx.attn_enabled = 1u;

            lfm3_sliding_layer_f64_step(
                slab, &sd_slack, &sd_slack.layers[0], 10000.0f, pos0, batch,
                h_in_all + (size_t)pos0 * hs, h_cpu_ref + (size_t)pos0 * hs,
                ref_k_work, ref_v_work
            );

            double cpu_max = 0.0, cpu_rel = 0.0;
            compute_diff_stats(h_hmx + (size_t)pos0 * hs, h_cpu_ref + (size_t)pos0 * hs, (size_t)batch * hs, &cpu_max, &cpu_rel);
            double hmx_hvx_max = 0.0, hmx_hvx_rel = 0.0;
            compute_diff_stats(h_hmx + (size_t)pos0 * hs, h_hvx_noslack + (size_t)pos0 * hs, (size_t)batch * hs, &hmx_hvx_max, &hmx_hvx_rel);
            double attn_max = 0.0, attn_rel = 0.0;
            compute_diff_stats(h_hmx + (size_t)pos0 * hs, h_hmx_noattn + (size_t)pos0 * hs, (size_t)batch * hs, &attn_max, &attn_rel);

            printf("LFM3_SW_SLACK pos0=%4u B=%3u: HMX_vs_CPU=%.6f HMX_vs_HVX=%.6f HMX_ATTN_vs_HVX_ATTN=%.6f HVX_slack_diff=%.1f\n",
                pos0, batch, cpu_rel, hmx_hvx_rel, attn_rel, hvx_max);
            if (!(cpu_rel < 5.0e-3)) return 610;
            if (!(hmx_hvx_rel < 3.0e-2)) return 611;
            if (!(attn_rel < 1.0e-2)) return 612;

            if (batch == 128u && (pos0 == 250u || pos0 == 300u || pos0 == 1000u)) {
                uint32_t d_start = pos0 + batch;
                float d_hmx[4][256], d_hvx_sl[4][256], d_hvx_ns[4][256], d_cpu[4][256];
                uint64_t d_st[7];
                for (uint32_t dt = 0u; dt < 4u; dt++) {
                    uint32_t dp = d_start + dt;
                    if (run_qwen35_b1(slab, slab_bytes, &sd_slack, dp, 1000000.0f, 10000.0f, h_in_all + (size_t)dp * hs, d_hmx[dt], st_hmx, st_bytes_slack, d_st) != 0) return 613;
                    if (run_qwen35_b1(slab, slab_bytes, &sd_slack, dp, 1000000.0f, 10000.0f, h_in_all + (size_t)dp * hs, d_hvx_sl[dt], st_hvx_slack, st_bytes_slack, d_st) != 0) return 614;
                    if (run_qwen35_b1(slab, slab_bytes, &sd_noslack, dp, 1000000.0f, 10000.0f, h_in_all + (size_t)dp * hs, d_hvx_ns[dt], st_hvx_noslack, st_bytes_noslack, d_st) != 0) return 615;
                    lfm3_sliding_layer_f64_step(
                        slab, &sd_slack, &sd_slack.layers[0], 10000.0f, dp, 1u,
                        h_in_all + (size_t)dp * hs, d_cpu[dt], ref_k_work, ref_v_work
                    );
                }
                double d_exact_max = 0.0, d_exact_rel = 0.0;
                compute_diff_stats(&d_hvx_sl[0][0], &d_hvx_ns[0][0], 4u * hs, &d_exact_max, &d_exact_rel);
                double d_hmx_hvx_max = 0.0, d_hmx_hvx_rel = 0.0;
                compute_diff_stats(&d_hmx[0][0], &d_hvx_ns[0][0], 4u * hs, &d_hmx_hvx_max, &d_hmx_hvx_rel);
                double d_hmx_cpu_max = 0.0, d_hmx_cpu_rel = 0.0;
                compute_diff_stats(&d_hmx[0][0], &d_cpu[0][0], 4u * hs, &d_hmx_cpu_max, &d_hmx_cpu_rel);
                printf("LFM3_SW_SLACK_DECODE after pos0=%u+128 (%u..%u): HVX_sl_vs_ns=%.7f HMX_vs_HVX=%.6f HMX_vs_CPU=%.6f\n",
                    pos0, d_start, d_start + 3u, d_exact_max, d_hmx_hvx_rel, d_hmx_cpu_rel);
                if (d_exact_max != 0.0) return 616;
                if (!(d_hmx_hvx_rel < 3.0e-2)) return 617;
                if (!(d_hmx_cpu_rel < 3.0e-2)) return 618;
            }
        }
    }

    {
        const uint32_t rb_pos0 = 382u;
        const uint32_t rb_b = 4u;
        if (call_op_init(4u, 8u * 1024u * 1024u, 0u, init_out) != 0) return 619;
        memset(st_hmx, 0, st_bytes_slack);
        for (uint32_t p = 0u; p < rb_pos0; p++) {
            uint32_t s_sl = p % sw_cap;
            for (uint32_t kh = 0u; kh < n_kv; kh++) {
                size_t o = ((size_t)p * n_kv + kh) * hd;
                kv_q8_store_kv_row(
                    st_hmx + sd_slack.layers[0].kv_k_off,
                    st_hmx + sd_slack.layers[0].kv_v_off,
                    hist_k_src + o, hist_v_src + o,
                    (size_t)kh * sw_cap + s_sl, n_kv, sw_cap, hd
                );
            }
        }

        uint8_t *st_seq[4];
        float seq_out[4][256];
        uint64_t b1_st[7];
        memcpy(st_hvx_slack, st_hmx, st_bytes_slack);
        for (uint32_t t = 0u; t < rb_b; t++) {
            st_seq[t] = (uint8_t *)xalloc_aligned(128u, st_bytes_slack);
            if (run_qwen35_b1(slab, slab_bytes, &sd_slack, rb_pos0 + t, 1000000.0f, 10000.0f, h_in_all + (size_t)(rb_pos0 + t) * hs, seq_out[t], st_hvx_slack, st_bytes_slack, b1_st) != 0) return 620;
            memcpy(st_seq[t], st_hvx_slack, st_bytes_slack);
        }

        size_t slot_kv_b = align_up_sz(kv_q8_tensor_bytes(n_kv, 1u, hd), 128u);
        size_t snap_stride_b = 2u * slot_kv_b;
        uint8_t *snap_buf = (uint8_t *)xalloc_aligned(128u, (size_t)(rb_b - 1u) * snap_stride_b);
        memset(snap_buf, 0, (size_t)(rb_b - 1u) * snap_stride_b);
        qwen35_slab_desc_t sd_rb = sd_slack;
        sd_rb.layers[0].snap_conv_off = 0u;
        sd_rb.layers[0].snap_s_off = (uint32_t)slot_kv_b;

        memcpy(st_hvx_slack, st_hmx, st_bytes_slack);
        float *aux_rb = (float *)xalloc_aligned(128u, (size_t)rb_b * 256u * 4u);
        fill_qwen35_aux(aux_rb, rb_pos0, rb_b, sd_rb.rotary_dim, 1000000.0f, 1u, hd, 10000.0f);
        float *h_b = (float *)(g_prefill_l2 + 0u);
        memcpy(h_b, h_in_all + (size_t)rb_pos0 * hs, (size_t)rb_b * hs * 4u);
        uint64_t sub_ticks[3] = {0};
        int locked = hvx_enter();
        int rb_rc = run_qwen35_slab_batch_body(
            slab, &sd_rb, rb_pos0, rb_b, aux_rb, st_hvx_slack, snap_buf, (uint32_t)(snap_stride_b >> 2), sub_ticks
        );
        hvx_leave(locked);
        if (rb_rc != 0) return 621;

        double rb_max = 0.0, rb_rel = 0.0;
        compute_diff_stats(h_b, &seq_out[0][0], (size_t)rb_b * hs, &rb_max, &rb_rel);
        if (rb_max != 0.0) return 622;

        uint8_t *st_after_batch = (uint8_t *)xalloc_aligned(128u, st_bytes_slack);
        memcpy(st_after_batch, st_hvx_slack, st_bytes_slack);
        size_t kv_sc_off = kv_q8_scale_offset(n_kv, sw_cap, hd);
        size_t sn_sc_off = kv_q8_scale_offset(n_kv, 1u, hd);
        size_t sc_row_b = (size_t)(hd >> 5) * 2u;

        for (uint32_t keep = 1u; keep < rb_b; keep++) {
            memcpy(st_hvx_slack, st_after_batch, st_bytes_slack);
            for (uint32_t t = keep; t < rb_b; t++) {
                uint32_t abs_p = rb_pos0 + t;
                if (abs_p < sw_cap) continue;
                uint32_t ring_slot = abs_p % sw_cap;
                const uint8_t *sn_step = snap_buf + (size_t)(t - 1u) * snap_stride_b;
                for (uint32_t kh = 0u; kh < n_kv; kh++) {
                    size_t kq = ((size_t)kh * sw_cap + ring_slot) * hd;
                    size_t sq = (size_t)kh * hd;
                    size_t ks = kv_sc_off + ((size_t)kh * sw_cap + ring_slot) * sc_row_b;
                    size_t ss = sn_sc_off + (size_t)kh * sc_row_b;
                    memcpy(st_hvx_slack + sd_rb.layers[0].kv_k_off + kq, sn_step + sd_rb.layers[0].snap_conv_off + sq, hd);
                    memcpy(st_hvx_slack + sd_rb.layers[0].kv_k_off + ks, sn_step + sd_rb.layers[0].snap_conv_off + ss, sc_row_b);
                    memcpy(st_hvx_slack + sd_rb.layers[0].kv_v_off + kq, sn_step + sd_rb.layers[0].snap_s_off + sq, hd);
                    memcpy(st_hvx_slack + sd_rb.layers[0].kv_v_off + ks, sn_step + sd_rb.layers[0].snap_s_off + ss, sc_row_b);
                }
            }
            float follow_rb[256], follow_seq[256];
            if (run_qwen35_b1(slab, slab_bytes, &sd_slack, rb_pos0 + keep, 1000000.0f, 10000.0f, h_in_all + (size_t)(rb_pos0 + keep) * hs, follow_rb, st_hvx_slack, st_bytes_slack, b1_st) != 0) return 623;
            memcpy(st_hmx_noattn, st_seq[keep - 1u], st_bytes_slack);
            if (run_qwen35_b1(slab, slab_bytes, &sd_slack, rb_pos0 + keep, 1000000.0f, 10000.0f, h_in_all + (size_t)(rb_pos0 + keep) * hs, follow_seq, st_hmx_noattn, st_bytes_slack, b1_st) != 0) return 624;
            double f_max = 0.0, f_rel = 0.0;
            compute_diff_stats(follow_rb, follow_seq, hs, &f_max, &f_rel);
            if (f_max != 0.0) return 625;
            if (memcmp(st_hvx_slack, st_hmx_noattn, st_bytes_slack) != 0) return 626;
        }
        printf("LFM3_SW_SLACK_ROLLBACK pos0=%u B=%u across sw_cap=%u: 0-bit exact state & decode for keep=1,2,3\n",
            rb_pos0, rb_b, sw_cap);
        for (uint32_t t = 0u; t < rb_b; t++) free(st_seq[t]);
        free(snap_buf); free(aux_rb); free(st_after_batch);
    }

    free(slab); free(hist_k_src); free(hist_v_src); free(hist_k_q8); free(hist_v_q8);
    free(h_in_all); free(h_hmx); free(h_hmx_noattn); free(h_hvx_slack); free(h_hvx_noslack);
    free(h_cpu_ref); free(ref_k_work); free(ref_v_work);
    free(st_hmx); free(st_hmx_noattn); free(st_hvx_slack); free(st_hvx_noslack);
    return 0;
}

static void mat_gemm_f64_ref_any(
    uint32_t dtype,
    const uint8_t *qs_plain, const uint8_t *hi_plain, const uint16_t *sc,
    const float *x, uint32_t rows, uint32_t cols, uint32_t batch,
    float *y_ref
) {
    if (dtype == MAT_DTYPE_Q3_G32) {
        q3_gemm_f64_ref(qs_plain, hi_plain, sc, x, rows, cols, batch, y_ref);
    } else {
        q4_gemm_f64_ref(qs_plain, sc, x, rows, cols, batch, y_ref);
    }
}

static int test_fused_swiglu_q4_q3m_and_fallbacks(void) {
    uint64_t rng = 0x51C10F05ED031234ULL;
    uint64_t init_out[6] = {0};
    uint64_t stats[13] = {0};

    if (call_op_init(4u, 8u * 1024u * 1024u, 1u, init_out) != 0 || !hmx_is_ready()) return 700;

    {
        struct {
            const char *name;
            uint32_t g_dt, u_dt, d_dt;
            uint32_t g_st, u_st, d_st;
            uint32_t vtcm_override;
        } cases[] = {
            { "Q4_stripe_single",      MAT_DTYPE_Q4_G32, MAT_DTYPE_Q4_G32, MAT_DTYPE_Q4_G32, 1u, 1u, 1u, 0u },
            { "Q4_LFM3_down_plain",    MAT_DTYPE_Q4_G32, MAT_DTYPE_Q4_G32, MAT_DTYPE_Q4_G32, 1u, 1u, 0u, 0u },
            { "Q3_stripe_single",      MAT_DTYPE_Q3_G32, MAT_DTYPE_Q3_G32, MAT_DTYPE_Q3_G32, 1u, 1u, 1u, 0u },
            { "Q3_LFM3_down_plain",    MAT_DTYPE_Q3_G32, MAT_DTYPE_Q3_G32, MAT_DTYPE_Q3_G32, 1u, 1u, 0u, 0u },
            { "Q3_stripe_multichunk",  MAT_DTYPE_Q3_G32, MAT_DTYPE_Q3_G32, MAT_DTYPE_Q3_G32, 1u, 1u, 1u, 192u * HMX_TILE_BYTES },
            { "Mixed_Q3Q4Q3",          MAT_DTYPE_Q3_G32, MAT_DTYPE_Q4_G32, MAT_DTYPE_Q3_G32, 1u, 1u, 0u, 0u },
        };
        const uint32_t hs = 512u, inter = 1536u, batch = 32u;
        float *x = (float *)xalloc_aligned(128u, (size_t)batch * hs * 4u);
        float *g_ref = (float *)xalloc_aligned(128u, (size_t)batch * inter * 4u);
        float *u_ref = (float *)xalloc_aligned(128u, (size_t)batch * inter * 4u);
        float *y_ref = (float *)xalloc_aligned(128u, (size_t)batch * hs * 4u);
        float *y_hmx = (float *)xalloc_aligned(128u, (size_t)batch * hs * 4u);
        for (size_t i = 0u; i < (size_t)batch * hs; i++) x[i] = rng_f32(&rng, 1.0f);

        for (uint32_t ci = 0u; ci < (uint32_t)(sizeof(cases) / sizeof(cases[0])); ci++) {
            uint32_t dts[3] = { cases[ci].g_dt, cases[ci].u_dt, cases[ci].d_dt };
            uint32_t sts[3] = { cases[ci].g_st, cases[ci].u_st, cases[ci].d_st };
            uint32_t rs[3]  = { inter, inter, hs };
            uint32_t cs[3]  = { hs, hs, inter };
            uint8_t *qp[3] = {0}, *hp[3] = {0}, *qu[3] = {0}, *hu[3] = {0};
            uint16_t *sc[3] = {0};
            for (uint32_t m = 0u; m < 3u; m++) {
                size_t sc_b = align_up_sz((size_t)rs[m] * (cs[m] >> 5) * 2u, 128u);
                sc[m] = (uint16_t *)xalloc_aligned(128u, sc_b);
                if (dts[m] == MAT_DTYPE_Q3_G32) {
                    size_t lo_b = align_up_sz((size_t)rs[m] * (cs[m] >> 2), 128u);
                    size_t hi_b = align_up_sz((size_t)rs[m] * (cs[m] >> 3), 128u);
                    qp[m] = (uint8_t *)xalloc_aligned(128u, lo_b);
                    hp[m] = (uint8_t *)xalloc_aligned(128u, hi_b);
                    qu[m] = (uint8_t *)xalloc_aligned(128u, lo_b);
                    hu[m] = (uint8_t *)xalloc_aligned(128u, hi_b);
                    fill_q3_matrix(qp[m], hp[m], sc[m], rs[m], cs[m], &rng, 0.03f);
                    if (sts[m]) {
                        q3_stripe_rearrange_weights(qu[m], hu[m], qp[m], hp[m], rs[m], cs[m]);
                    } else {
                        memcpy(qu[m], qp[m], lo_b);
                        memcpy(hu[m], hp[m], hi_b);
                    }
                } else {
                    size_t q_b = align_up_sz((size_t)rs[m] * (cs[m] >> 1), 128u);
                    qp[m] = (uint8_t *)xalloc_aligned(128u, q_b);
                    qu[m] = (uint8_t *)xalloc_aligned(128u, q_b);
                    fill_q4_matrix(qp[m], sc[m], rs[m], cs[m], &rng, 0.03f);
                    if (sts[m]) {
                        stripe_q4_rows(qp[m], qu[m], rs[m], cs[m]);
                    } else {
                        memcpy(qu[m], qp[m], q_b);
                    }
                }
            }

            mat_gemm_f64_ref_any(dts[0], qp[0], hp[0], sc[0], x, inter, hs, batch, g_ref);
            mat_gemm_f64_ref_any(dts[1], qp[1], hp[1], sc[1], x, inter, hs, batch, u_ref);
            for (size_t i = 0u; i < (size_t)batch * inter; i++) {
                double gv = (double)g_ref[i];
                g_ref[i] = (float)((gv / (1.0 + exp(-gv))) * (double)u_ref[i]);
            }
            mat_gemm_f64_ref_any(dts[2], qp[2], hp[2], sc[2], g_ref, hs, inter, batch, y_ref);

            uint32_t saved_vtcm = g_hmx.vtcm_bytes;
            if (cases[ci].vtcm_override) g_hmx.vtcm_bytes = cases[ci].vtcm_override;
            int ok = dispatch_hmx_fused_mlp_b(
                x, HMX_ACT_SILU,
                dts[0], qu[0], hu[0], sc[0], sts[0],
                dts[1], qu[1], hu[1], sc[1], sts[1],
                dts[2], qu[2], hu[2], sc[2], sts[2],
                hs, inter, batch, y_hmx, NULL, NULL, NULL
            );
            g_hmx.vtcm_bytes = saved_vtcm;
            if (!ok) {
                fprintf(stderr, "FAIL: fused SwiGLU case %s returned 0\n", cases[ci].name);
                return 701;
            }
            double max_abs = 0.0, rel_rms = 0.0;
            compute_diff_stats(y_hmx, y_ref, (size_t)batch * hs, &max_abs, &rel_rms);
            printf("FUSED_SWIGLU_DIRECT [%s 512x1536 B=32]: max_abs=%.5f rel_rms=%.6f\n",
                cases[ci].name, max_abs, rel_rms);
            if (!(rel_rms < 5.0e-3)) return 702;

            for (uint32_t m = 0u; m < 3u; m++) {
                free(qp[m]); free(hp[m]); free(qu[m]); free(hu[m]); free(sc[m]);
            }
        }
        free(x); free(g_ref); free(u_ref); free(y_ref); free(y_hmx);
    }

    {
        const uint32_t hs = 512u, inter = 1536u, n_heads = 4u, n_kv = 2u, hd = 128u;
        const uint32_t q_dim = n_heads * hd, kv_dim = n_kv * hd, sw = 16u, sw_cap = sw + HMX_MAX_BATCH, kv_cap = 256u;
        const uint32_t total_b = 32u, conv_k = 7u;
        uint8_t *slab = (uint8_t *)xalloc_aligned(128u, 16u * 1024u * 1024u);
        size_t cursor = 0u, st_cursor = 0u;

        qwen35_slab_desc_t sd;
        memset(&sd, 0, sizeof(sd));
        sd.num_layers = 3u;
        sd.hidden_size = hs;
        sd.intermediate_size = inter;
        sd.num_heads = n_heads;
        sd.num_kv_heads = n_kv;
        sd.head_dim = hd;
        sd.rotary_dim = 64u;
        sd.kv_capacity = kv_cap;
        sd.rms_norm_eps = 1e-6f;
        sd.attention_scale = 1.0f / sqrtf((float)hd);
        sd.flags = QWEN35_SLAB_FLAG_QK_NORM | QWEN35_SLAB_FLAG_SANDWICH_NORM
                 | QWEN35_SLAB_FLAG_HEAD_GATE | QWEN35_SLAB_FLAG_DUAL_ROPE | QWEN35_SLAB_FLAG_KV_Q8;
        sd.conv_kernel = conv_k;
        sd.sliding_window = sw;
        sd.sw_kv_capacity = sw_cap;

        uint32_t q3_all_ffn = (MAT_DTYPE_Q3_G32 << (4u * 2u))
                            | (MAT_DTYPE_Q3_G32 << (5u * 2u))
                            | (MAT_DTYPE_Q3_G32 << (6u * 2u))
                            | (1u << (MAT_STRIPE_BIT_BASE + 4u))
                            | (1u << (MAT_STRIPE_BIT_BASE + 5u));

        for (uint32_t li = 0u; li < 3u; li++) {
            qwen35_layer_desc_t *L = &sd.layers[li];
            L->layer_idx = li;
            L->attn_norm_off = (uint32_t)slab_alloc_f32(slab, &cursor, hs, &rng, 1.0f, 0.1f);
            L->post_attn_norm_off = (uint32_t)slab_alloc_f32(slab, &cursor, hs, &rng, 1.0f, 0.1f);
            L->post_op_norm_off = (uint32_t)slab_alloc_f32(slab, &cursor, hs, &rng, 1.0f, 0.1f);
            L->post_ffn_norm_off = (uint32_t)slab_alloc_f32(slab, &cursor, hs, &rng, 1.0f, 0.1f);
            if (li == 0u) {
                L->is_full_attn = QWEN35_LAYER_SHORTCONV;
                L->mat_dtypes = q3_all_ffn
                              | (MAT_DTYPE_Q3_G32 << (0u * 2u))
                              | (MAT_DTYPE_Q3_G32 << (3u * 2u))
                              | (1u << (MAT_STRIPE_BIT_BASE + 0u));
                slab_alloc_q3(slab, &cursor, 3u * hs, hs, 1u, &rng, 0.025f, &L->qkv_qs_off, &L->qkv_hi_off, &L->qkv_sc_off);
                slab_alloc_q3(slab, &cursor, hs, hs, 0u, &rng, 0.025f, &L->ssm_out_qs_off, &L->ssm_out_hi_off, &L->ssm_out_sc_off);
                L->ssm_conv1d_off = (uint32_t)slab_alloc_f32(slab, &cursor, conv_k * hs, &rng, 0.0f, 0.2f);
                st_cursor = align_up_sz(st_cursor, 128u);
                L->state_conv_off = (uint32_t)st_cursor;
                st_cursor += (size_t)(conv_k - 1u) * hs * 4u;
            } else {
                uint32_t is_sw = (li == 2u) ? 1u : 0u;
                L->is_full_attn = is_sw ? QWEN35_LAYER_SLIDING_ATTN : QWEN35_LAYER_FULL_ATTN;
                L->mat_dtypes = q3_all_ffn
                              | (MAT_DTYPE_Q3_G32 << (0u * 2u))
                              | (MAT_DTYPE_Q3_G32 << (1u * 2u))
                              | (MAT_DTYPE_Q3_G32 << (2u * 2u))
                              | (MAT_DTYPE_Q3_G32 << (3u * 2u))
                              | (1u << (MAT_STRIPE_BIT_BASE + 0u))
                              | (1u << (MAT_STRIPE_BIT_BASE + 3u));
                L->q_norm_off = (uint32_t)slab_alloc_f32(slab, &cursor, hd, &rng, 1.0f, 0.1f);
                L->k_norm_off = (uint32_t)slab_alloc_f32(slab, &cursor, hd, &rng, 1.0f, 0.1f);
                L->head_gate_f32_off = (uint32_t)slab_alloc_f32(slab, &cursor, n_heads * hs, &rng, 0.0f, 0.08f);
                slab_alloc_q3(slab, &cursor, q_dim, hs, 1u, &rng, 0.025f, &L->q_qs_off, &L->q_hi_off, &L->q_sc_off);
                slab_alloc_q3(slab, &cursor, kv_dim, hs, 0u, &rng, 0.025f, &L->k_qs_off, &L->k_hi_off, &L->k_sc_off);
                slab_alloc_q3(slab, &cursor, kv_dim, hs, 0u, &rng, 0.025f, &L->v_qs_off, &L->v_hi_off, &L->v_sc_off);
                slab_alloc_q3(slab, &cursor, hs, q_dim, 1u, &rng, 0.025f, &L->o_qs_off, &L->o_hi_off, &L->o_sc_off);
                uint32_t cap = is_sw ? sw_cap : kv_cap;
                size_t kv_tb = align_up_sz(kv_q8_tensor_bytes(n_kv, cap, hd), 128u);
                st_cursor = align_up_sz(st_cursor, 128u);
                L->kv_k_off = (uint32_t)st_cursor; st_cursor += kv_tb;
                L->kv_v_off = (uint32_t)st_cursor; st_cursor += kv_tb;
            }
            slab_alloc_q3(slab, &cursor, inter, hs, 1u, &rng, 0.025f, &L->ffn_gate_qs_off, &L->ffn_gate_hi_off, &L->ffn_gate_sc_off);
            slab_alloc_q3(slab, &cursor, inter, hs, 1u, &rng, 0.025f, &L->ffn_up_qs_off, &L->ffn_up_hi_off, &L->ffn_up_sc_off);
            slab_alloc_q3(slab, &cursor, hs, inter, 0u, &rng, 0.025f, &L->ffn_down_qs_off, &L->ffn_down_hi_off, &L->ffn_down_sc_off);
        }
        size_t slab_bytes = align_up_sz(cursor, 128u);
        size_t state_bytes = align_up_sz(st_cursor, 128u);
        float *h_in  = (float *)xalloc_aligned(128u, (size_t)total_b * hs * 4u);
        float *h_hvx = (float *)xalloc_aligned(128u, (size_t)total_b * hs * 4u);
        float *h_hmx = (float *)xalloc_aligned(128u, (size_t)total_b * hs * 4u);
        float *h_alt = (float *)xalloc_aligned(128u, (size_t)total_b * hs * 4u);
        uint8_t *st  = (uint8_t *)xalloc_aligned(128u, state_bytes);
        for (size_t i = 0u; i < (size_t)total_b * hs; i++) h_in[i] = rng_f32(&rng, 1.0f);

        if (call_op_init(4u, 8u * 1024u * 1024u, 0u, init_out) != 0) return 710;
        memset(st, 0, state_bytes);
        for (uint32_t p = 0u; p < total_b; p += 32u) {
            if (run_qwen35_chunk(slab, slab_bytes, &sd, p, 32u, 1000000.0f, 10000.0f, h_in, h_hvx, st, state_bytes, stats) != 0) return 711;
            if (stats[7] != 0ULL || stats[8] != 0ULL) return 711;
        }

        if (call_op_init(4u, 8u * 1024u * 1024u, 1u, init_out) != 0 || !hmx_is_ready()) return 712;
        memset(st, 0, state_bytes);
        g_hmx_fused_job.act_kind = 99u;
        g_hmx_fused_job.gate_dtype = 99u;
        g_hmx_fused_job.batch = 0u;
        g_hmx_attn_job.batch = 0u;
        int rc = run_qwen35_chunk(slab, slab_bytes, &sd, 0u, total_b, 1000000.0f, 10000.0f, h_in, h_hmx, st, state_bytes, stats);
        if (rc != 0 || stats[7] != 19ULL || stats[8] != 0ULL) {
            fprintf(stderr, "FAIL: LFM3 q3m expected ran=19 fb=0 got rc=%d ran=%llu fb=%llu\n",
                rc, (unsigned long long)stats[7], (unsigned long long)stats[8]);
            return 713;
        }
        if (g_hmx_fused_job.act_kind != HMX_ACT_SILU || g_hmx_fused_job.gate_dtype != MAT_DTYPE_Q3_G32 || g_hmx_fused_job.batch != total_b) return 714;
        if (g_hmx_attn_job.batch != total_b) return 714;
        double max_abs = 0.0, rel_rms = 0.0;
        compute_diff_stats(h_hmx, h_hvx, (size_t)total_b * hs, &max_abs, &rel_rms);
        printf("LFM3_Q3M_FULL HMX_B32 vs HVX_B32: rel_rms=%.6f ran=%llu fb=%llu\n",
            rel_rms, (unsigned long long)stats[7], (unsigned long long)stats[8]);
        if (!(rel_rms < 3.5e-2)) return 715;

        uint32_t saved_vtcm = g_hmx.vtcm_bytes;
        g_hmx.vtcm_bytes = 180u * HMX_TILE_BYTES;
        g_hmx.attn_enabled = 0u;
        g_hmx_fused_job.batch = 0u;
        memset(st, 0, state_bytes);
        rc = run_qwen35_chunk(slab, slab_bytes, &sd, 0u, total_b, 1000000.0f, 10000.0f, h_in, h_alt, st, state_bytes, stats);
        g_hmx.vtcm_bytes = saved_vtcm;
        g_hmx.attn_enabled = 1u;
        if (rc != 0 || stats[7] != 19ULL || stats[8] != 0ULL || !hmx_is_ready() || g_hmx_fused_job.batch != 0u) {
            fprintf(stderr, "FAIL: non-fatal fused VTCM decline rc=%d ran=%llu fb=%llu ready=%d fused_b=%u\n",
                rc, (unsigned long long)stats[7], (unsigned long long)stats[8], hmx_is_ready(), g_hmx_fused_job.batch);
            return 716;
        }
        compute_diff_stats(h_alt, h_hvx, (size_t)total_b * hs, &max_abs, &rel_rms);
        printf("LFM3_Q3M NONFATAL_FUSED_DECLINE -> UNFUSED_HMX: rel_rms=%.6f ran=%llu fb=%llu ready=%d\n",
            rel_rms, (unsigned long long)stats[7], (unsigned long long)stats[8], hmx_is_ready());
        if (!(rel_rms < 3.5e-2)) return 717;

        for (int fail_stage = 0; fail_stage < 2; fail_stage++) {
            if (call_op_init(4u, 8u * 1024u * 1024u, 1u, init_out) != 0 || !hmx_is_ready()) return 718;
            memset(st, 0, state_bytes);
            g_hmx_sim_fail_after = 2 + fail_stage;
            rc = run_qwen35_chunk(slab, slab_bytes, &sd, 0u, total_b, 1000000.0f, 10000.0f, h_in, h_alt, st, state_bytes, stats);
            if (rc != 0 || stats[7] != 2ULL || stats[8] != 1ULL || hmx_is_ready()) {
                fprintf(stderr, "FAIL: LFM3 Q3 fused fail stage=%d rc=%d ran=%llu fb=%llu ready=%d\n",
                    fail_stage, rc, (unsigned long long)stats[7], (unsigned long long)stats[8], hmx_is_ready());
                return 719;
            }
            compute_diff_stats(h_alt, h_hvx, (size_t)total_b * hs, &max_abs, &rel_rms);
            printf("LFM3_Q3M FORCED_FUSED_%s_FAIL: rel_rms=%.6f ran=%llu fb=%llu\n",
                fail_stage == 0 ? "GU" : "DN", rel_rms, (unsigned long long)stats[7], (unsigned long long)stats[8]);
            if (!(rel_rms < 4.0e-2)) return 720;
        }

        memset(st, 0, state_bytes);
        rc = run_qwen35_chunk(slab, slab_bytes, &sd, 0u, total_b, 1000000.0f, 10000.0f, h_in, h_alt, st, state_bytes, stats);
        if (rc != 0 || stats[7] != 0ULL || stats[8] != 0ULL || hmx_is_ready()) return 721;
        compute_diff_stats(h_alt, h_hvx, (size_t)total_b * hs, &max_abs, &rel_rms);
        printf("LFM3_Q3M POST_FAIL_HVX vs HVX_B32: max_abs=%.7f rel_rms=%.7f\n", max_abs, rel_rms);
        if (max_abs != 0.0) return 722;

        free(slab); free(h_in); free(h_hvx); free(h_hmx); free(h_alt); free(st);
    }

    {
        const uint32_t hs = 512u, inter = 768u, n_heads = 16u, n_kv = 4u, hd = 128u;
        const uint32_t q_dim = n_heads * hd, kv_dim = n_kv * hd, kv_cap = 128u, total_b = 48u;
        uint8_t *slab = (uint8_t *)xalloc_aligned(128u, 16u * 1024u * 1024u);
        size_t cursor = 0u;

        qwen35_slab_desc_t sd;
        memset(&sd, 0, sizeof(sd));
        sd.num_layers = 1u;
        sd.hidden_size = hs;
        sd.intermediate_size = inter;
        sd.num_heads = n_heads;
        sd.num_kv_heads = n_kv;
        sd.head_dim = hd;
        sd.rotary_dim = 128u;
        sd.kv_capacity = kv_cap;
        sd.rms_norm_eps = 1e-6f;
        sd.attention_scale = 1.0f / 128.0f;
        sd.flags = QWEN35_SLAB_FLAG_KV_Q8;

        qwen35_layer_desc_t *L = &sd.layers[0];
        L->layer_idx = 0u;
        L->is_full_attn = QWEN35_LAYER_FULL_ATTN;
        L->mat_dtypes = (MAT_DTYPE_Q3_G32 << (0u * 2u))
                      | (MAT_DTYPE_Q3_G32 << (1u * 2u))
                      | (MAT_DTYPE_Q3_G32 << (2u * 2u))
                      | (MAT_DTYPE_Q3_G32 << (3u * 2u))
                      | (MAT_DTYPE_Q3_G32 << (4u * 2u))
                      | (MAT_DTYPE_Q3_G32 << (5u * 2u))
                      | (MAT_DTYPE_Q3_G32 << (6u * 2u))
                      | (1u << (MAT_STRIPE_BIT_BASE + 0u))
                      | (1u << (MAT_STRIPE_BIT_BASE + 3u))
                      | (1u << (MAT_STRIPE_BIT_BASE + 4u))
                      | (1u << (MAT_STRIPE_BIT_BASE + 5u));
        L->attn_norm_off = (uint32_t)slab_alloc_f32(slab, &cursor, hs, &rng, 1.0f, 0.1f);
        L->post_attn_norm_off = (uint32_t)slab_alloc_f32(slab, &cursor, hs, &rng, 1.0f, 0.1f);
        slab_alloc_q3(slab, &cursor, q_dim, hs, 1u, &rng, 0.025f, &L->q_qs_off, &L->q_hi_off, &L->q_sc_off);
        slab_alloc_q3(slab, &cursor, kv_dim, hs, 0u, &rng, 0.025f, &L->k_qs_off, &L->k_hi_off, &L->k_sc_off);
        slab_alloc_q3(slab, &cursor, kv_dim, hs, 0u, &rng, 0.025f, &L->v_qs_off, &L->v_hi_off, &L->v_sc_off);
        slab_alloc_q3(slab, &cursor, hs, q_dim, 1u, &rng, 0.025f, &L->o_qs_off, &L->o_hi_off, &L->o_sc_off);
        slab_alloc_q3(slab, &cursor, inter, hs, 1u, &rng, 0.025f, &L->ffn_gate_qs_off, &L->ffn_gate_hi_off, &L->ffn_gate_sc_off);
        slab_alloc_q3(slab, &cursor, inter, hs, 1u, &rng, 0.025f, &L->ffn_up_qs_off, &L->ffn_up_hi_off, &L->ffn_up_sc_off);
        slab_alloc_q3(slab, &cursor, hs, inter, 0u, &rng, 0.025f, &L->ffn_down_qs_off, &L->ffn_down_hi_off, &L->ffn_down_sc_off);
        size_t slab_bytes = align_up_sz(cursor, 128u);
        size_t kv_tb = align_up_sz(kv_q8_tensor_bytes(n_kv, kv_cap, hd), 128u);
        L->kv_k_off = 0u;
        L->kv_v_off = (uint32_t)kv_tb;
        size_t state_bytes = 2u * kv_tb;

        float *h_in  = (float *)xalloc_aligned(128u, (size_t)total_b * hs * 4u);
        float *h_hvx = (float *)xalloc_aligned(128u, (size_t)total_b * hs * 4u);
        float *h_hmx = (float *)xalloc_aligned(128u, (size_t)total_b * hs * 4u);
        uint8_t *st  = (uint8_t *)xalloc_aligned(128u, state_bytes);
        for (size_t i = 0u; i < (size_t)total_b * hs; i++) h_in[i] = rng_f32(&rng, 1.0f);

        if (call_op_init(4u, 8u * 1024u * 1024u, 0u, init_out) != 0) return 730;
        memset(st, 0, state_bytes);
        if (run_qwen35_chunk(slab, slab_bytes, &sd, 0u, 32u, 10000.0f, 10000.0f, h_in, h_hvx, st, state_bytes, stats) != 0) return 731;
        if (run_qwen35_chunk(slab, slab_bytes, &sd, 32u, 16u, 10000.0f, 10000.0f, h_in, h_hvx, st, state_bytes, stats) != 0) return 731;

        if (call_op_init(4u, 8u * 1024u * 1024u, 1u, init_out) != 0 || !hmx_is_ready()) return 732;
        memset(st, 0, state_bytes);
        g_hmx_fused_job.batch = 0u;
        int rc = run_qwen35_chunk(slab, slab_bytes, &sd, 0u, total_b, 10000.0f, 10000.0f, h_in, h_hmx, st, state_bytes, stats);
        if (rc != 0 || stats[7] != 6ULL || stats[8] != 0ULL || !hmx_is_ready() || g_hmx_fused_job.batch != 0u) {
            fprintf(stderr, "FAIL: Granite-8B-style down-ineligible fallback rc=%d ran=%llu fb=%llu ready=%d fused_b=%u\n",
                rc, (unsigned long long)stats[7], (unsigned long long)stats[8], hmx_is_ready(), g_hmx_fused_job.batch);
            return 733;
        }
        double max_abs = 0.0, rel_rms = 0.0;
        compute_diff_stats(h_hmx, h_hvx, (size_t)total_b * hs, &max_abs, &rel_rms);
        printf("GRANITE8B_STYLE_DOWN_DECLINE Q3M B=48: rel_rms=%.6f ran=%llu fb=%llu ready=%d\n",
            rel_rms, (unsigned long long)stats[7], (unsigned long long)stats[8], hmx_is_ready());
        if (!(rel_rms < 3.5e-2)) return 734;

        free(slab); free(h_in); free(h_hvx); free(h_hmx); free(st);
    }

    return 0;
}

static int test_dn_shortconv_conv_zero_bit_exact(void) {
    uint64_t rng = 0xD14E7A005C012345ULL;
    uint64_t init_out[6] = {0};
    if (call_op_init(4u, 8u * 1024u * 1024u, 1u, init_out) != 0) return 800;

    {
        const uint32_t n_kh = 2u, n_vh = 4u, d_k = 128u, d_v = 128u, batch = 32u;
        const uint32_t qk_dim = n_kh * d_k;
        const uint32_t inner = n_vh * d_v;
        const uint32_t qkv_dim = 2u * qk_dim + inner;
        const uint32_t s_f32 = n_vh * d_k * d_v;

        float *qkv = (float *)xalloc_aligned(128u, (size_t)batch * qkv_dim * 4u);
        float *z   = (float *)xalloc_aligned(128u, (size_t)batch * inner * 4u);
        float *ab_a = (float *)xalloc_aligned(128u, (size_t)batch * 64u * 4u);
        float *ab_b = (float *)xalloc_aligned(128u, (size_t)batch * 64u * 4u);
        float *ssm_a = (float *)xalloc_aligned(128u, n_vh * 4u);
        float *dt_b  = (float *)xalloc_aligned(128u, n_vh * 4u);
        float *norm  = (float *)xalloc_aligned(128u, d_v * 4u);
        float *s0    = (float *)xalloc_aligned(128u, (size_t)s_f32 * 4u);
        float *s_seq = (float *)xalloc_aligned(128u, (size_t)s_f32 * 4u);
        float *s_vtcm = (float *)xalloc_aligned(128u, (size_t)s_f32 * 4u);
        float *s_ddr  = (float *)xalloc_aligned(128u, (size_t)s_f32 * 4u);
        float *y_seq  = (float *)xalloc_aligned(128u, (size_t)batch * inner * 4u);
        float *y_vtcm = (float *)xalloc_aligned(128u, (size_t)batch * inner * 4u);
        float *y_ddr  = (float *)xalloc_aligned(128u, (size_t)batch * inner * 4u);
        float *sn_seq = (float *)xalloc_aligned(128u, (size_t)(batch - 1u) * s_f32 * 4u);
        float *sn_bat = (float *)xalloc_aligned(128u, (size_t)(batch - 1u) * s_f32 * 4u);

        for (size_t i = 0u; i < (size_t)batch * qkv_dim; i++) qkv[i] = rng_f32(&rng, 1.5f);
        for (size_t i = 0u; i < (size_t)batch * inner; i++) z[i] = rng_f32(&rng, 2.0f);
        for (size_t i = 0u; i < (size_t)batch * 64u; i++) {
            ab_a[i] = rng_f32(&rng, 1.0f);
            ab_b[i] = rng_f32(&rng, 1.0f);
        }
        for (uint32_t h = 0u; h < n_vh; h++) {
            ssm_a[h] = -0.3f - 0.1f * (float)h;
            dt_b[h] = rng_f32(&rng, 0.5f);
        }
        for (uint32_t i = 0u; i < d_v; i++) norm[i] = 1.0f + rng_f32(&rng, 0.2f);
        for (size_t i = 0u; i < s_f32; i++) s0[i] = rng_f32(&rng, 0.5f);

        for (uint32_t sig = 0u; sig < 2u; sig++) {
            memcpy(s_seq, s0, (size_t)s_f32 * 4u);
            for (uint32_t t = 0u; t < batch; t++) {
                const float *qt = qkv + (size_t)t * qkv_dim;
                g_ctx.job_kind = JOB_KIND_DELTANET;
                g_ctx.dn_job.q_all = qt;
                g_ctx.dn_job.k_all = qt + qk_dim;
                g_ctx.dn_job.v_all = qt + 2u * qk_dim;
                g_ctx.dn_job.z_all = z + (size_t)t * inner;
                g_ctx.dn_job.alpha = ab_a + (size_t)t * 64u;
                g_ctx.dn_job.beta_raw = ab_b + (size_t)t * 64u;
                g_ctx.dn_job.ssm_a = ssm_a;
                g_ctx.dn_job.ssm_dt_bias = dt_b;
                g_ctx.dn_job.ssm_norm = norm;
                g_ctx.dn_job.s_state = s_seq;
                g_ctx.dn_job.y_out = y_seq + (size_t)t * inner;
                g_ctx.dn_job.n_k_heads = n_kh;
                g_ctx.dn_job.n_v_heads = n_vh;
                g_ctx.dn_job.d_k = d_k;
                g_ctx.dn_job.d_v = d_v;
                g_ctx.dn_job.eps = 1e-6f;
                g_ctx.dn_job.use_sigmoid_gate = sig;
                dispatch_current_job();
                if (t + 1u < batch) {
                    memcpy(sn_seq + (size_t)t * s_f32, s_seq, (size_t)s_f32 * 4u);
                }
            }

            memcpy(s_vtcm, s0, (size_t)s_f32 * 4u);
            memset(sn_bat, 0, (size_t)(batch - 1u) * s_f32 * 4u);
            g_ctx.job_kind = JOB_KIND_DELTANET_B;
            g_ctx.dn_job.q_all = qkv;
            g_ctx.dn_job.z_all = z;
            g_ctx.dn_job.alpha = ab_a;
            g_ctx.dn_job.beta_raw = ab_b;
            g_ctx.dn_job.ssm_a = ssm_a;
            g_ctx.dn_job.ssm_dt_bias = dt_b;
            g_ctx.dn_job.ssm_norm = norm;
            g_ctx.dn_job.s_state = s_vtcm;
            g_ctx.dn_job.y_out = y_vtcm;
            g_ctx.dn_job.n_k_heads = n_kh;
            g_ctx.dn_job.n_v_heads = n_vh;
            g_ctx.dn_job.d_k = d_k;
            g_ctx.dn_job.d_v = d_v;
            g_ctx.dn_job.eps = 1e-6f;
            g_ctx.dn_job.use_sigmoid_gate = sig;
            g_ctx.dn_job.batch = batch;
            g_ctx.dn_job.qkv_stride = qkv_dim;
            g_ctx.dn_job.z_stride = inner;
            g_ctx.dn_job.ab_stride = 64u;
            g_ctx.dn_job.snap_s_base = sn_bat;
            g_ctx.dn_job.snap_s_stride_f32 = s_f32;
            dispatch_current_job();

            if (memcmp(y_vtcm, y_seq, (size_t)batch * inner * 4u) != 0) return 801;
            if (memcmp(s_vtcm, s_seq, (size_t)s_f32 * 4u) != 0) return 802;
            if (memcmp(sn_bat, sn_seq, (size_t)(batch - 1u) * s_f32 * 4u) != 0) return 803;

            uint8_t *saved_udma = g_ctx.udma_buf_vtcm;
            g_ctx.udma_buf_vtcm = NULL;
            memcpy(s_ddr, s0, (size_t)s_f32 * 4u);
            g_ctx.dn_job.s_state = s_ddr;
            g_ctx.dn_job.y_out = y_ddr;
            g_ctx.dn_job.snap_s_base = NULL;
            g_ctx.dn_job.snap_s_stride_f32 = 0u;
            dispatch_current_job();
            g_ctx.udma_buf_vtcm = saved_udma;

            if (memcmp(y_ddr, y_seq, (size_t)batch * inner * 4u) != 0) return 804;
            if (memcmp(s_ddr, s_seq, (size_t)s_f32 * 4u) != 0) return 805;
        }
        printf("DN_VTCM_FUSED_EXACT B=32 (silu & sigmoid, VTCM & DDR, snap): 0-bit identical to B=1\n");
        free(qkv); free(z); free(ab_a); free(ab_b); free(ssm_a); free(dt_b); free(norm);
        free(s0); free(s_seq); free(s_vtcm); free(s_ddr);
        free(y_seq); free(y_vtcm); free(y_ddr); free(sn_seq); free(sn_bat);
    }

    {
        const uint32_t hs = 512u, batch = 32u;
        const uint32_t ks[4] = { 3u, 4u, 7u, 5u };
        float *bcx = (float *)xalloc_aligned(128u, (size_t)batch * 3u * hs * 4u);
        float *w   = (float *)xalloc_aligned(128u, 8u * hs * 4u);
        float *h0  = (float *)xalloc_aligned(128u, 7u * hs * 4u);
        float *h_seq = (float *)xalloc_aligned(128u, 7u * hs * 4u);
        float *h_bat = (float *)xalloc_aligned(128u, 7u * hs * 4u);
        float *y_seq = (float *)xalloc_aligned(128u, (size_t)batch * hs * 4u);
        float *y_bat = (float *)xalloc_aligned(128u, (size_t)batch * hs * 4u);
        float *sn_seq = (float *)xalloc_aligned(128u, (size_t)(batch - 1u) * 7u * hs * 4u);
        float *sn_bat = (float *)xalloc_aligned(128u, (size_t)(batch - 1u) * 7u * hs * 4u);
        for (size_t i = 0u; i < (size_t)batch * 3u * hs; i++) bcx[i] = rng_f32(&rng, 1.5f);
        for (size_t i = 0u; i < 8u * hs; i++) w[i] = rng_f32(&rng, 0.5f);
        for (size_t i = 0u; i < 7u * hs; i++) h0[i] = rng_f32(&rng, 0.5f);

        for (uint32_t ki = 0u; ki < 4u; ki++) {
            uint32_t k = ks[ki];
            uint32_t hl = k - 1u;
            memcpy(h_seq, h0, (size_t)hl * hs * 4u);
            for (uint32_t t = 0u; t < batch; t++) {
                g_ctx.job_kind = JOB_KIND_SHORTCONV;
                g_ctx.shortconv_job.bcx_in = bcx + (size_t)t * 3u * hs;
                g_ctx.shortconv_job.conv_w_t = w;
                g_ctx.shortconv_job.conv_hist = h_seq;
                g_ctx.shortconv_job.y_out = y_seq + (size_t)t * hs;
                g_ctx.shortconv_job.hs = hs;
                g_ctx.shortconv_job.kernel = k;
                g_ctx.shortconv_job.batch = 1u;
                g_ctx.shortconv_job.snap_conv_base = NULL;
                g_ctx.shortconv_job.snap_stride_f32 = 0u;
                dispatch_current_job();
                if (t + 1u < batch) {
                    memcpy(sn_seq + (size_t)t * hl * hs, h_seq, (size_t)hl * hs * 4u);
                }
            }

            for (uint32_t with_snap = 0u; with_snap < 2u; with_snap++) {
                memcpy(h_bat, h0, (size_t)hl * hs * 4u);
                memset(sn_bat, 0, (size_t)(batch - 1u) * hl * hs * 4u);
                g_ctx.job_kind = JOB_KIND_SHORTCONV;
                g_ctx.shortconv_job.bcx_in = bcx;
                g_ctx.shortconv_job.conv_w_t = w;
                g_ctx.shortconv_job.conv_hist = h_bat;
                g_ctx.shortconv_job.y_out = y_bat;
                g_ctx.shortconv_job.hs = hs;
                g_ctx.shortconv_job.kernel = k;
                g_ctx.shortconv_job.batch = batch;
                g_ctx.shortconv_job.snap_conv_base = with_snap ? sn_bat : NULL;
                g_ctx.shortconv_job.snap_stride_f32 = with_snap ? (hl * hs) : 0u;
                dispatch_current_job();

                if (memcmp(y_bat, y_seq, (size_t)batch * hs * 4u) != 0) return 810;
                if (memcmp(h_bat, h_seq, (size_t)hl * hs * 4u) != 0) return 811;
                if (with_snap && memcmp(sn_bat, sn_seq, (size_t)(batch - 1u) * hl * hs * 4u) != 0) return 812;
            }
        }
        printf("SHORTCONV_REG_EXACT k=3,4,5,7 B=32 (snap & nosnap): 0-bit identical to B=1\n");
        free(bcx); free(w); free(h0); free(h_seq); free(h_bat);
        free(y_seq); free(y_bat); free(sn_seq); free(sn_bat);
    }

    {
        const uint32_t dim = 1024u, batch = 32u;
        float *qkv0 = (float *)xalloc_aligned(128u, (size_t)batch * dim * 4u);
        float *qkv_seq = (float *)xalloc_aligned(128u, (size_t)batch * dim * 4u);
        float *qkv_bat = (float *)xalloc_aligned(128u, (size_t)batch * dim * 4u);
        float *w   = (float *)xalloc_aligned(128u, (size_t)dim * 4u * 4u);
        float *h0  = (float *)xalloc_aligned(128u, 3u * dim * 4u);
        float *h_seq = (float *)xalloc_aligned(128u, 3u * dim * 4u);
        float *h_bat = (float *)xalloc_aligned(128u, 3u * dim * 4u);
        for (size_t i = 0u; i < (size_t)batch * dim; i++) qkv0[i] = rng_f32(&rng, 1.5f);
        for (size_t i = 0u; i < (size_t)dim * 4u; i++) w[i] = rng_f32(&rng, 0.5f);
        for (size_t i = 0u; i < 3u * dim; i++) h0[i] = rng_f32(&rng, 0.5f);

        memcpy(h_seq, h0, 3u * dim * 4u);
        for (uint32_t t = 0u; t < batch; t++) {
            g_ctx.job_kind = JOB_KIND_CONV_SILU;
            g_ctx.conv_job.qkv_in = qkv0 + (size_t)t * dim;
            g_ctx.conv_job.conv_w = w;
            g_ctx.conv_job.conv_hist = h_seq;
            g_ctx.conv_job.conv_out = qkv_seq + (size_t)t * dim;
            g_ctx.conv_job.qkv_dim = dim;
            dispatch_current_job();
        }
        memcpy(qkv_bat, qkv0, (size_t)batch * dim * 4u);
        memcpy(h_bat, h0, 3u * dim * 4u);
        g_ctx.job_kind = JOB_KIND_CONV_SILU_B;
        g_ctx.conv_job.conv_w = w;
        g_ctx.conv_job.conv_hist = h_bat;
        g_ctx.conv_job.conv_out = qkv_bat;
        g_ctx.conv_job.qkv_dim = dim;
        g_ctx.conv_job.batch = batch;
        g_ctx.conv_job.snap_conv_base = NULL;
        g_ctx.conv_job.snap_conv_stride_f32 = 0u;
        dispatch_current_job();

        if (memcmp(qkv_bat, qkv_seq, (size_t)batch * dim * 4u) != 0) return 820;
        if (memcmp(h_bat, h_seq, 3u * dim * 4u) != 0) return 821;
        printf("CONV_SILU_B_EXACT dim=1024 B=32: 0-bit identical to B=1\n");
        free(qkv0); free(qkv_seq); free(qkv_bat); free(w); free(h0); free(h_seq); free(h_bat);
    }

    return 0;
}

int main(void) {
    int rc;
    if ((rc = test_helpers_vs_f64_ref()) != 0) {
        fprintf(stderr, "FAIL test_helpers_vs_f64_ref rc=%d\n", rc);
        return rc;
    }
    if ((rc = test_dn_shortconv_conv_zero_bit_exact()) != 0) {
        fprintf(stderr, "FAIL test_dn_shortconv_conv_zero_bit_exact rc=%d\n", rc);
        return rc;
    }
    if ((rc = test_six_model_production_shapes_and_widths()) != 0) {
        fprintf(stderr, "FAIL test_six_model_production_shapes_and_widths rc=%d\n", rc);
        return rc;
    }
    if ((rc = test_qwen35_deltanet_and_gated_attn_slab()) != 0) {
        fprintf(stderr, "FAIL test_qwen35_deltanet_and_gated_attn_slab rc=%d\n", rc);
        return rc;
    }
    if ((rc = test_lfm3_shortconv_sliding_headgate_sandwich()) != 0) {
        fprintf(stderr, "FAIL test_lfm3_shortconv_sliding_headgate_sandwich rc=%d\n", rc);
        return rc;
    }
    if ((rc = test_minicpm5_and_granite_gqa_mixed_q3_and_f16kv()) != 0) {
        fprintf(stderr, "FAIL test_minicpm5_and_granite_gqa_mixed_q3_and_f16kv rc=%d\n", rc);
        return rc;
    }
    if ((rc = test_lfm3_sw_slack_cross_window_decode_and_rollback()) != 0) {
        fprintf(stderr, "FAIL test_lfm3_sw_slack_cross_window_decode_and_rollback rc=%d\n", rc);
        return rc;
    }
    if ((rc = test_fused_swiglu_q4_q3m_and_fallbacks()) != 0) {
        fprintf(stderr, "FAIL test_fused_swiglu_q4_q3m_and_fallbacks rc=%d\n", rc);
        return rc;
    }
    op_shutdown();
    printf("PASS: hmx_qwen35_verify\n");
    return 0;
}
