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
            for (uint32_t b = 0u; b < 8u; b++) {
                uint8_t lo_byte = 0u;
                for (uint32_t sub = 0u; sub < 4u; sub++) {
                    uint32_t q = 1u + (uint32_t)(rng_next(rng) % 7u);
                    lo_byte |= (uint8_t)((q & 3u) << (sub * 2u));
                    uint32_t idx = b * 4u + sub;
                    if (q & 4u) hr[g * 4u + (idx >> 3)] |= (uint8_t)(1u << (idx & 7u));
                }
                lr[g * 8u + b] = lo_byte;
            }
        }
    }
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
    uint32_t rows, uint32_t cols, uint64_t *rng, float sc_amp,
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

    fill_q3_matrix(slab + lo2_off, slab + hi1_off, (uint16_t *)(slab + sc_off), rows, cols, rng, sc_amp);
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
        { "Granite-8B ffn_down",  4096u, 12800u,  96u, 0u, 0 },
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

    if (qwen35_hmx_mat_eligible(MAT_DTYPE_Q3_G32, 0u, 2048u, 2048u, 64u) != 0) return 203;
    if (qwen35_hmx_mat_eligible(MAT_DTYPE_Q4_G32, 7u, 2048u, 2048u, 64u) != 0) return 204;
    if (qwen35_hmx_mat_eligible(MAT_DTYPE_Q4_G32, 0u, 2048u, 2048u, 15u) != 0) return 205;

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
        printf("PROD_WIDTH [64x%u B=32 %s]: max_abs=%.5f rel_rms=%.6f\n", cols, striped ? "stripe" : "plain", max_abs, rel_rms);
        if (!(rel_rms < 2.0e-3)) return 209;
        free(mp); free(mu); free(x); free(y_hmx); free(y_ref);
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
    uint64_t dummy_sub[3] = {0}, dummy_hmx[2] = {0}, dummy_asub[4] = {0};
    int rc_ovf = run_qwen35_slab_batch_hmx_body(NULL, &g8_sd, 0u, 128u, NULL, NULL, dummy_sub, dummy_hmx, dummy_asub);
    if (rc_ovf != -3) {
        fprintf(stderr, "FAIL: Granite-8B B=128 expected -3 L2 overflow guard, got %d\n", rc_ovf);
        return 210;
    }
    printf("PROD_SHAPES: all 6 models verified (including Granite-8B B=128 -3 guard & cols=12800 fallback)\n");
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
        int rc = run_qwen35_chunk(slab, slab_bytes, &sd, 0u, total_b, 10000000.0f, 10000.0f, h_in, h_hmx, st_hmx, state_bytes, stats);
        if (rc != 0 || stats[7] != 13ULL || stats[8] != 0ULL) {
            fprintf(stderr, "FAIL: Qwen3.5 HMX B=64 rc=%d ran=%llu fb=%llu (expected 13, 0)\n",
                rc, (unsigned long long)stats[7], (unsigned long long)stats[8]);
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
    g_hmx_sim_fail_after = 4;
    {
        int rc = run_qwen35_chunk(slab, slab_bytes, &sd, 0u, total_b, 10000000.0f, 10000.0f, h_in, h_fail_m, st_tmp, state_bytes, stats);
        if (rc != 0 || stats[7] != 4ULL || stats[8] != 1ULL || hmx_is_ready()) return 313;
        double max_abs = 0.0, rel_rms = 0.0;
        compute_diff_stats(h_fail_m, h_hvx, (size_t)total_b * hs, &max_abs, &rel_rms);
        printf("QWEN35 FORCED_MAT_FAIL: rel_rms=%.6f ran=%llu fb=%llu\n",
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
                              | (MAT_DTYPE_Q3_G32 << (4u * 2u))
                              | (MAT_DTYPE_Q3_G32 << (5u * 2u))
                              | (MAT_DTYPE_Q3_G32 << (6u * 2u));
                slab_alloc_q3(slab, &cursor, inter, hs, &rng, 0.025f, &L->ffn_gate_qs_off, &L->ffn_gate_hi_off, &L->ffn_gate_sc_off);
                slab_alloc_q3(slab, &cursor, inter, hs, &rng, 0.025f, &L->ffn_up_qs_off, &L->ffn_up_hi_off, &L->ffn_up_sc_off);
                slab_alloc_q3(slab, &cursor, hs, inter, &rng, 0.025f, &L->ffn_down_qs_off, &L->ffn_down_hi_off, &L->ffn_down_sc_off);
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
        int rc = run_qwen35_chunk(slab, slab_bytes, &sd, 0u, total_b, 10000.0f, 10000.0f, h_in, h_hmx, st, state_bytes, stats);
        if (rc != 0 || stats[7] != 11ULL || stats[8] != 0ULL) {
            fprintf(stderr, "FAIL: MiniCPM5 G=8 mixed-Q3 expected ran=11 fb=0, got rc=%d ran=%llu fb=%llu\n",
                rc, (unsigned long long)stats[7], (unsigned long long)stats[8]);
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

int main(void) {
    int rc;
    if ((rc = test_helpers_vs_f64_ref()) != 0) {
        fprintf(stderr, "FAIL test_helpers_vs_f64_ref rc=%d\n", rc);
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
    op_shutdown();
    printf("PASS: hmx_qwen35_verify\n");
    return 0;
}
