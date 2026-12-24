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

static void fill_q4_matrix_ex(uint8_t *qs, uint16_t *sc, uint32_t rows, uint32_t cols, uint64_t *rng, float sc_amp, uint32_t zero_mean) {
    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    for (uint32_t r = 0u; r < rows; r++) {
        uint8_t *qr = qs + (size_t)r * q_stride;
        uint16_t *sr = sc + (size_t)r * n_groups;
        for (uint32_t g = 0u; g < n_groups; g++) {
            float s = (0.25f + 0.75f * (float)((rng_next(rng) & 255u) / 255.0f)) * sc_amp;
            sr[g] = f32_to_f16_bits(s);
            for (uint32_t j = 0u; j < 16u; j++) {
                uint32_t q0 = zero_mean ? (1u + (uint32_t)(rng_next(rng) % 15u)) : (uint32_t)(rng_next(rng) & 15u);
                uint32_t q1 = zero_mean ? (1u + (uint32_t)(rng_next(rng) % 15u)) : (uint32_t)(rng_next(rng) & 15u);
                qr[g * 16u + j] = (uint8_t)((q1 << 4) | q0);
            }
        }
    }
}

static void fill_q4_matrix(uint8_t *qs, uint16_t *sc, uint32_t rows, uint32_t cols, uint64_t *rng, float sc_amp) {
    fill_q4_matrix_ex(qs, sc, rows, cols, rng, sc_amp, 0u);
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

static int test_hmx_driver_shapes(void) {
    uint64_t init_out[6] = {0};
    int rc = call_op_init(4u, 8u * 1024u * 1024u, 1u, init_out);
    if (rc != 0 || ((init_out[5] >> 40) & 1ULL) == 0ULL) {
        fprintf(stderr, "FAIL: op_init with HMX sim failed: rc=%d out5=0x%llx\n", rc, (unsigned long long)init_out[5]);
        return 1;
    }

    struct {
        uint32_t rows;
        uint32_t cols;
        uint32_t batch;
        uint32_t striped;
        uint32_t expect_k_chunks;
    } cases[] = {
        { 256u,   512u,  33u, 0u, 1u },
        { 256u,   512u,  64u, 1u, 1u },
        { 256u,  1536u, 100u, 0u, 1u },
        { 256u,  1536u, 128u, 1u, 1u },
        { 128u, 10240u, 128u, 0u, 2u },
        { 128u, 10240u, 128u, 1u, 2u },
        {  96u, 10240u, 100u, 1u, 2u },
    };
    uint32_t n_cases = (uint32_t)(sizeof(cases) / sizeof(cases[0]));
    uint64_t rng = 0xCAFEBABE12345678ULL;

    for (uint32_t ci = 0u; ci < n_cases; ci++) {
        uint32_t rows = cases[ci].rows;
        uint32_t cols = cases[ci].cols;
        uint32_t batch = cases[ci].batch;
        uint32_t striped = cases[ci].striped;

        uint32_t q_stride = cols >> 1;
        uint32_t n_groups = cols >> 5;
        size_t q_bytes = align_up_sz((size_t)rows * q_stride, 128u);
        size_t sc_bytes = align_up_sz((size_t)rows * n_groups * 2u, 128u);
        uint8_t *mat_plain = (uint8_t *)xalloc_aligned(128u, q_bytes + sc_bytes);
        uint8_t *mat_use   = (uint8_t *)xalloc_aligned(128u, q_bytes + sc_bytes);
        uint16_t *sc_plain = (uint16_t *)(mat_plain + q_bytes);
        fill_q4_matrix(mat_plain, sc_plain, rows, cols, &rng, 0.04f);
        memcpy(mat_use, mat_plain, q_bytes + sc_bytes);
        if (striped) {
            stripe_q4_rows(mat_plain, mat_use, rows, cols);
        }

        float *x = (float *)xalloc_aligned(128u, (size_t)batch * cols * sizeof(float));
        for (uint32_t t = 0u; t < batch; t++) {
            float scale = (t % 3u == 0u) ? 4.0f : ((t % 3u == 1u) ? 0.05f : 1.0f);
            for (uint32_t c = 0u; c < cols; c++) {
                x[(size_t)t * cols + c] = rng_f32(&rng, scale);
            }
        }
        float *y_got = (float *)xalloc_aligned(128u, (size_t)batch * rows * sizeof(float));
        float *y_ref = (float *)xalloc_aligned(128u, (size_t)batch * rows * sizeof(float));
        q4_gemm_f64_ref(mat_plain, sc_plain, x, rows, cols, batch, y_ref);

        uint32_t na = (batch + 31u) >> 5;
        uint32_t k_chunk = 0u, n_slots = 0u;
        hmx_plan_vtcm(cols, na, g_hmx.vtcm_bytes, &k_chunk, &n_slots);
        uint32_t k_chunks = (cols + k_chunk - 1u) / k_chunk;
        if (k_chunks < cases[ci].expect_k_chunks) {
            fprintf(stderr, "FAIL: case %u expected >= %u K-chunks, got %u (k_chunk=%u)\n",
                ci, cases[ci].expect_k_chunks, k_chunks, k_chunk);
            return 2;
        }

        uint32_t flags = AEGON_GEMV_FLAG_HMX | (striped ? AEGON_GEMV_FLAG_STRIPE : 0u);
        uint32_t params[8] = { rows, cols, (uint32_t)q_bytes, batch, 0u, 0u, 0u, flags };
        uint64_t stats[4] = {0};
        remote_arg pra[5];
        pra[0].buf.pv = mat_use;   pra[0].buf.nLen = (uint32_t)(q_bytes + sc_bytes);
        pra[1].buf.pv = x;         pra[1].buf.nLen = batch * cols * 4u;
        pra[2].buf.pv = params;    pra[2].buf.nLen = sizeof(params);
        pra[3].buf.pv = y_got;     pra[3].buf.nLen = batch * rows * 4u;
        pra[4].buf.pv = stats;     pra[4].buf.nLen = sizeof(stats);
        rc = dsp_invoke(MAKE_SCALAR(10u, 3u, 2u), pra);
        if (rc != 0 || (stats[3] & 1ULL) == 0ULL) {
            fprintf(stderr, "FAIL: case %u Method 10 HMX failed: rc=%d stats3=0x%llx\n",
                ci, rc, (unsigned long long)stats[3]);
            return 3;
        }

        double max_abs = 0.0, rel_rms = 0.0;
        compute_diff_stats(y_got, y_ref, (size_t)batch * rows, &max_abs, &rel_rms);
        printf("HMX_DRIVER [%ux%u B=%u %s s=%u k_chunks=%u]: max_abs=%.5f rel_rms=%.6f\n",
            rows, cols, batch, striped ? "stripe" : "plain", n_slots, k_chunks, max_abs, rel_rms);
        if (!(rel_rms < 2.0e-3)) {
            fprintf(stderr, "FAIL: case %u rel_rms=%.6f >= 2e-3\n", ci, rel_rms);
            return 4;
        }

        free(mat_plain);
        free(mat_use);
        free(x);
        free(y_got);
        free(y_ref);
    }
    return 0;
}

static size_t slab_alloc_norm_ex(uint8_t *slab, size_t *cursor, uint32_t len, uint64_t *rng, float base_val) {
    *cursor = align_up_sz(*cursor, 128u);
    size_t off = *cursor;
    float *p = (float *)(slab + off);
    for (uint32_t i = 0u; i < len; i++) {
        p[i] = base_val * (1.0f + rng_f32(rng, 0.12f));
    }
    *cursor += (size_t)len * sizeof(float);
    return off;
}

static size_t slab_alloc_norm(uint8_t *slab, size_t *cursor, uint32_t len, uint64_t *rng) {
    return slab_alloc_norm_ex(slab, cursor, len, rng, 1.0f);
}

static void slab_alloc_q4(
    uint8_t *slab, size_t *cursor,
    uint32_t rows, uint32_t cols, uint32_t striped, uint64_t *rng,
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
    fill_q4_matrix_ex(tmp_plain, (uint16_t *)(slab + sc_off), rows, cols, rng, 0.025f, 1u);
    if (striped) {
        stripe_q4_rows(tmp_plain, slab + qs_off, rows, cols);
    } else {
        memcpy(slab + qs_off, tmp_plain, (size_t)rows * q_stride);
    }
    free(tmp_plain);
    *out_qs_off = (uint32_t)qs_off;
    *out_sc_off = (uint32_t)sc_off;
}

static int run_slab_chunk(
    uint8_t *slab, size_t slab_bytes,
    slab_desc_t *sd, uint32_t pos0, uint32_t batch,
    const float *cos_s_all, const float *sin_s_all,
    const float *cos_f_all, const float *sin_f_all,
    const float *ple_all,
    uint32_t total_b,
    const float *h_in_all, float *h_out_all,
    uint8_t *kv_buf, size_t kv_bytes,
    uint64_t stats[17]
) {
    uint32_t hs = sd->hidden_size;
    uint32_t ple_dim = sd->ple_dim;
    uint32_t n_l = sd->num_layers;
    size_t aux_f32 = (size_t)batch * (768u + n_l * ple_dim);
    float *aux = (float *)xalloc_aligned(128u, aux_f32 * sizeof(float));

    memcpy(aux + (size_t)0u * batch,   cos_s_all + (size_t)pos0 * 128u, (size_t)batch * 128u * 4u);
    memcpy(aux + (size_t)128u * batch, sin_s_all + (size_t)pos0 * 128u, (size_t)batch * 128u * 4u);
    memcpy(aux + (size_t)256u * batch, cos_f_all + (size_t)pos0 * 256u, (size_t)batch * 256u * 4u);
    memcpy(aux + (size_t)512u * batch, sin_f_all + (size_t)pos0 * 256u, (size_t)batch * 256u * 4u);
    float *ple_dst = aux + (size_t)768u * batch;
    for (uint32_t li = 0u; li < n_l; li++) {
        for (uint32_t t = 0u; t < batch; t++) {
            const float *src = ple_all + ((size_t)li * total_b + (pos0 + t)) * ple_dim;
            memcpy(ple_dst + ((size_t)li * batch + t) * ple_dim, src, (size_t)ple_dim * 4u);
        }
    }

    sd->pos = pos0;
    memset(stats, 0, 17u * sizeof(uint64_t));
    remote_arg pra[7];
    pra[0].buf.pv = slab;                                          pra[0].buf.nLen = (uint32_t)slab_bytes;
    pra[1].buf.pv = sd;                                            pra[1].buf.nLen = (uint32_t)sizeof(slab_desc_t);
    pra[2].buf.pv = aux;                                           pra[2].buf.nLen = (uint32_t)(aux_f32 * 4u);
    pra[3].buf.pv = (void *)(h_in_all + (size_t)pos0 * hs);        pra[3].buf.nLen = batch * hs * 4u;
    pra[4].buf.pv = (void *)(h_out_all + (size_t)pos0 * hs);       pra[4].buf.nLen = batch * hs * 4u;
    pra[5].buf.pv = kv_buf;                                        pra[5].buf.nLen = (uint32_t)kv_bytes;
    pra[6].buf.pv = stats;                                         pra[6].buf.nLen = 17u * sizeof(uint64_t);

    int rc = dsp_invoke(MAKE_SCALAR(13u, 4u, 3u), pra);
    free(aux);
    return rc;
}

static int test_gemma4_slab_prefill(void) {
    const uint32_t n_layers = 2u;
    const uint32_t hs = 512u;
    const uint32_t inter = 1024u;
    const uint32_t n_heads = 8u;
    const uint32_t n_kv = 2u;
    const uint32_t hd = 64u;
    const uint32_t q_dim = n_heads * hd;
    const uint32_t kv_dim = n_kv * hd;
    const uint32_t ple_dim = 256u;
    const uint32_t total_b = 128u;
    const uint32_t sw = 32u;
    const uint32_t sw_cap = sw + 32u;
    const uint32_t fl_cap = 160u;

    uint64_t rng = 0x51A7BEEF99887766ULL;
    size_t slab_cap = 16u * 1024u * 1024u;
    uint8_t *slab = (uint8_t *)xalloc_aligned(128u, slab_cap);
    size_t cursor = 0u;

    slab_desc_t sd;
    memset(&sd, 0, sizeof(sd));
    sd.num_layers = n_layers;
    sd.hidden_size = hs;
    sd.intermediate_size = inter;
    sd.num_heads = n_heads;
    sd.num_kv_heads = n_kv;
    sd.ple_dim = ple_dim;
    sd.rms_norm_eps = 1e-6f;
    sd.sliding_window = sw;
    sd.kv_format = KV_FMT_Q8;

    size_t kv_cursor = 0u;
    for (uint32_t li = 0u; li < n_layers; li++) {
        layer_desc_t *L = &sd.layers[li];
        uint32_t is_sliding = (li == 0u) ? 1u : 0u;
        uint32_t cap = is_sliding ? sw_cap : fl_cap;
        uint32_t striped = (li == 1u) ? 1u : 0u;
        size_t sc_off = kv_q8_scale_offset(n_kv, cap, hd);
        size_t kv_tensor_bytes = align_up_sz(sc_off + (size_t)n_kv * cap * (hd >> 5) * 2u, 128u);

        L->layer_idx = li;
        L->is_sliding = is_sliding;
        L->is_kv_shared = 0u;
        L->kv_cache_idx = li;
        L->head_dim = hd;
        L->q_dim = q_dim;
        L->kv_dim = kv_dim;
        L->kv_capacity = cap;
        L->kv_k_off = (uint32_t)kv_cursor; kv_cursor += kv_tensor_bytes;
        L->kv_v_off = (uint32_t)kv_cursor; kv_cursor += kv_tensor_bytes;
        L->layer_scalar = (li == 0u) ? 0.93f : 1.0f;
        L->mat_dtypes = striped ? (0x0ffu << MAT_STRIPE_BIT_BASE) : 0u;
        L->had_log2_pack = 0u;

        L->in_norm_off        = (uint32_t)slab_alloc_norm(slab, &cursor, hs, &rng);
        L->post_attn_norm_off = (uint32_t)slab_alloc_norm(slab, &cursor, hs, &rng);
        L->pre_ffn_norm_off   = (uint32_t)slab_alloc_norm(slab, &cursor, hs, &rng);
        L->post_ffn_norm_off  = (uint32_t)slab_alloc_norm(slab, &cursor, hs, &rng);
        L->post_ple_norm_off  = (uint32_t)slab_alloc_norm(slab, &cursor, hs, &rng);
        float qk_scale = (float)pow((double)hd, -0.25);
        L->q_norm_off         = (uint32_t)slab_alloc_norm_ex(slab, &cursor, hd, &rng, qk_scale);
        L->k_norm_off         = (uint32_t)slab_alloc_norm_ex(slab, &cursor, hd, &rng, qk_scale);

        slab_alloc_q4(slab, &cursor, q_dim,   hs,      striped, &rng, &L->q_qs_off,        &L->q_sc_off);
        slab_alloc_q4(slab, &cursor, kv_dim,  hs,      striped, &rng, &L->k_qs_off,        &L->k_sc_off);
        slab_alloc_q4(slab, &cursor, kv_dim,  hs,      striped, &rng, &L->v_qs_off,        &L->v_sc_off);
        slab_alloc_q4(slab, &cursor, hs,      q_dim,   striped, &rng, &L->o_qs_off,        &L->o_sc_off);
        slab_alloc_q4(slab, &cursor, inter,   hs,      striped, &rng, &L->gate_qs_off,     &L->gate_sc_off);
        slab_alloc_q4(slab, &cursor, inter,   hs,      striped, &rng, &L->up_qs_off,       &L->up_sc_off);
        slab_alloc_q4(slab, &cursor, hs,      inter,   striped, &rng, &L->down_qs_off,     &L->down_sc_off);
        slab_alloc_q4(slab, &cursor, ple_dim, hs,      striped, &rng, &L->ple_gate_qs_off, &L->ple_gate_sc_off);
        slab_alloc_q4(slab, &cursor, hs,      ple_dim, 0u,      &rng, &L->ple_proj_qs_off, &L->ple_proj_sc_off);
    }

    size_t slab_bytes = align_up_sz(cursor, 128u);
    size_t kv_bytes = align_up_sz(kv_cursor, 128u);

    float *cos_s = (float *)xalloc_aligned(128u, (size_t)total_b * 128u * 4u);
    float *sin_s = (float *)xalloc_aligned(128u, (size_t)total_b * 128u * 4u);
    float *cos_f = (float *)xalloc_aligned(128u, (size_t)total_b * 256u * 4u);
    float *sin_f = (float *)xalloc_aligned(128u, (size_t)total_b * 256u * 4u);
    for (uint32_t t = 0u; t < total_b; t++) {
        for (uint32_t i = 0u; i < hd / 2u; i++) {
            double inv_s = pow(10000.0, -2.0 * (double)i / (double)hd);
            double inv_f = pow(1000000.0, -2.0 * (double)i / (double)hd);
            cos_s[(size_t)t * 128u + i] = (float)cos((double)t * inv_s);
            sin_s[(size_t)t * 128u + i] = (float)sin((double)t * inv_s);
            cos_f[(size_t)t * 256u + i] = (float)cos((double)t * inv_f);
            sin_f[(size_t)t * 256u + i] = (float)sin((double)t * inv_f);
        }
    }

    float *h_in = (float *)xalloc_aligned(128u, (size_t)total_b * hs * 4u);
    float *ple_all = (float *)xalloc_aligned(128u, (size_t)n_layers * total_b * ple_dim * 4u);
    for (size_t i = 0u; i < (size_t)total_b * hs; i++) h_in[i] = rng_f32(&rng, 1.2f);
    for (size_t i = 0u; i < (size_t)n_layers * total_b * ple_dim; i++) ple_all[i] = rng_f32(&rng, 0.8f);

    float *h_hvx_b32   = (float *)xalloc_aligned(128u, (size_t)total_b * hs * 4u);
    float *h_hmx_b128  = (float *)xalloc_aligned(128u, (size_t)total_b * hs * 4u);
    float *h_fail_b128 = (float *)xalloc_aligned(128u, (size_t)total_b * hs * 4u);
    float *h_after_off = (float *)xalloc_aligned(128u, (size_t)total_b * hs * 4u);
    float *h_b4_off    = (float *)xalloc_aligned(128u, 4u * hs * 4u);
    float *h_b4_on     = (float *)xalloc_aligned(128u, 4u * hs * 4u);
    uint8_t *kv_buf    = (uint8_t *)xalloc_aligned(128u, kv_bytes);

    uint64_t init_out[6] = {0};
    uint64_t stats[17] = {0};
    float *h_hmx_noattn = (float *)xalloc_aligned(128u, (size_t)total_b * hs * 4u);
    float *h_attn_fail  = (float *)xalloc_aligned(128u, (size_t)total_b * hs * 4u);

    if (call_op_init(4u, 8u * 1024u * 1024u, 0u, init_out) != 0) return 10;
    if (((init_out[5] >> 40) & 1ULL) != 0ULL) {
        fprintf(stderr, "FAIL: expected HMX off\n");
        return 11;
    }
    memset(kv_buf, 0, kv_bytes);
    for (uint32_t pos0 = 0u; pos0 < total_b; pos0 += 32u) {
        int rc = run_slab_chunk(slab, slab_bytes, &sd, pos0, 32u, cos_s, sin_s, cos_f, sin_f, ple_all, total_b, h_in, h_hvx_b32, kv_buf, kv_bytes, stats);
        if (rc != 0 || stats[11] != 0ULL || stats[12] != 0ULL) {
            fprintf(stderr, "FAIL: HVX B=32 chunk pos0=%u rc=%d hmx=%llu fb=%llu\n",
                pos0, rc, (unsigned long long)stats[11], (unsigned long long)stats[12]);
            return 12;
        }
    }
    memset(kv_buf, 0, kv_bytes);
    if (run_slab_chunk(slab, slab_bytes, &sd, 0u, 4u, cos_s, sin_s, cos_f, sin_f, ple_all, total_b, h_in, h_b4_off, kv_buf, kv_bytes, stats) != 0) {
        return 13;
    }

    if (call_op_init(4u, 8u * 1024u * 1024u, 1u, init_out) != 0 || ((init_out[5] >> 40) & 1ULL) == 0ULL) {
        fprintf(stderr, "FAIL: could not enable HMX sim\n");
        return 14;
    }
    memset(kv_buf, 0, kv_bytes);
    {
        int rc = run_slab_chunk(slab, slab_bytes, &sd, 0u, 128u, cos_s, sin_s, cos_f, sin_f, ple_all, total_b, h_in, h_hmx_b128, kv_buf, kv_bytes, stats);
        if (rc != 0) {
            fprintf(stderr, "FAIL: HMX B=128 rc=%d\n", rc);
            return 15;
        }
        if (stats[11] != 18ULL || stats[12] != 0ULL) {
            fprintf(stderr, "FAIL: HMX B=128 expected 18 HMX matmuls & 0 fallbacks, got ran=%llu fb=%llu\n",
                (unsigned long long)stats[11], (unsigned long long)stats[12]);
            return 16;
        }
        double max_abs = 0.0, rel_rms = 0.0;
        compute_diff_stats(h_hmx_b128, h_hvx_b32, (size_t)total_b * hs, &max_abs, &rel_rms);
        printf("GEMMA4_SLAB HMX_B128 vs HVX_B32 (2L sw=%u cap=%u PLE=256): max_abs=%.6f rel_rms=%.6f hmx_ran=%llu hmx_fb=%llu\n",
            sw, sw_cap, max_abs, rel_rms, (unsigned long long)stats[11], (unsigned long long)stats[12]);
        for (uint32_t seg = 0u; seg < 4u; seg++) {
            double sm = 0.0, sr = 0.0;
            compute_diff_stats(
                h_hmx_b128 + (size_t)seg * 32u * hs,
                h_hvx_b32 + (size_t)seg * 32u * hs,
                32u * hs, &sm, &sr
            );
            printf("  tokens [%u..%u]: max_abs=%.6f rel_rms=%.6f\n", seg * 32u, seg * 32u + 31u, sm, sr);
            if (!(sr < 3.0e-2)) {
                fprintf(stderr, "FAIL: segment %u rel_rms=%.6f >= 3e-2 (sliding KV ring trap?)\n", seg, sr);
                return 17;
            }
        }
        if (!(rel_rms <= 0.0195)) {
            fprintf(stderr, "FAIL: overall GEMMA4 HMX B=128 vs HVX B=32 rel_rms=%.6f > 0.0195\n", rel_rms);
            return 18;
        }
    }

    memset(kv_buf, 0, kv_bytes);
    {
        int rc = run_slab_chunk(slab, slab_bytes, &sd, 0u, 4u, cos_s, sin_s, cos_f, sin_f, ple_all, total_b, h_in, h_b4_on, kv_buf, kv_bytes, stats);
        if (rc != 0 || stats[11] != 0ULL || stats[12] != 0ULL) {
            fprintf(stderr, "FAIL: B=4 must not use HMX: rc=%d ran=%llu fb=%llu\n",
                rc, (unsigned long long)stats[11], (unsigned long long)stats[12]);
            return 19;
        }
        if (memcmp(h_b4_on, h_b4_off, 4u * hs * sizeof(float)) != 0) {
            fprintf(stderr, "FAIL: B=4 output differed when HMX was enabled\n");
            return 20;
        }
        printf("GEMMA4_SLAB B=4 guard: 0-bit identical to HMX-off (hmx_ran=0)\n");
    }

    memset(kv_buf, 0, kv_bytes);
    g_hmx_sim_fail_after = 5;
    {
        int rc = run_slab_chunk(slab, slab_bytes, &sd, 0u, 128u, cos_s, sin_s, cos_f, sin_f, ple_all, total_b, h_in, h_fail_b128, kv_buf, kv_bytes, stats);
        if (rc != 0) {
            fprintf(stderr, "FAIL: forced mid-slab failure returned rc=%d\n", rc);
            return 21;
        }
        if (stats[11] != 4ULL || stats[12] != 1ULL) {
            fprintf(stderr, "FAIL: forced mid-slab failure (between gate/up and down) expected ran=4 fb=1, got ran=%llu fb=%llu\n",
                (unsigned long long)stats[11], (unsigned long long)stats[12]);
            return 22;
        }
        if (hmx_is_ready()) {
            fprintf(stderr, "FAIL: HMX must stay off for the session after mid-slab failure\n");
            return 23;
        }
        double max_abs = 0.0, rel_rms = 0.0;
        compute_diff_stats(h_fail_b128, h_hvx_b32, (size_t)total_b * hs, &max_abs, &rel_rms);
        printf("GEMMA4_SLAB FORCED_MID_SLAB_FAIL (between gate/up & down): max_abs=%.6f rel_rms=%.6f hmx_ran=%llu hmx_fb=%llu hmx_ok=%d\n",
            max_abs, rel_rms, (unsigned long long)stats[11], (unsigned long long)stats[12], hmx_is_ready());
        if (!(rel_rms < 3.0e-2)) {
            fprintf(stderr, "FAIL: forced mid-slab failure output drifted: rel_rms=%.6f\n", rel_rms);
            return 24;
        }
    }

    memset(kv_buf, 0, kv_bytes);
    {
        int rc = run_slab_chunk(slab, slab_bytes, &sd, 0u, 128u, cos_s, sin_s, cos_f, sin_f, ple_all, total_b, h_in, h_after_off, kv_buf, kv_bytes, stats);
        if (rc != 0 || stats[11] != 0ULL || stats[12] != 0ULL || hmx_is_ready()) {
            fprintf(stderr, "FAIL: post-failure slab must stay off HMX: rc=%d ran=%llu fb=%llu ok=%d\n",
                rc, (unsigned long long)stats[11], (unsigned long long)stats[12], hmx_is_ready());
            return 25;
        }
        double max_abs = 0.0, rel_rms = 0.0;
        compute_diff_stats(h_after_off, h_hvx_b32, (size_t)total_b * hs, &max_abs, &rel_rms);
        printf("GEMMA4_SLAB POST_FAIL_HVX_B128 vs HVX_B32: max_abs=%.8f rel_rms=%.8f\n", max_abs, rel_rms);
        if (!(rel_rms < 1.0e-5)) {
            fprintf(stderr, "FAIL: post-failure HVX B=128 vs HVX B=32 drifted: rel_rms=%.8f\n", rel_rms);
            return 26;
        }
    }

    if (call_op_init(4u, 8u * 1024u * 1024u, 1u | 2u, init_out) != 0 || ((init_out[5] >> 40) & 1ULL) == 0ULL) {
        fprintf(stderr, "FAIL: could not enable HMX with attn=0\n");
        return 27;
    }
    if (g_hmx.attn_enabled != 0u) {
        fprintf(stderr, "FAIL: expected g_hmx.attn_enabled == 0\n");
        return 28;
    }
    memset(kv_buf, 0, kv_bytes);
    {
        int rc = run_slab_chunk(slab, slab_bytes, &sd, 0u, 128u, cos_s, sin_s, cos_f, sin_f, ple_all, total_b, h_in, h_hmx_noattn, kv_buf, kv_bytes, stats);
        if (rc != 0 || stats[11] != 18ULL || stats[12] != 0ULL) {
            fprintf(stderr, "FAIL: HMX attn=0 B=128 rc=%d ran=%llu fb=%llu\n",
                rc, (unsigned long long)stats[11], (unsigned long long)stats[12]);
            return 29;
        }
        double max_abs = 0.0, rel_rms = 0.0;
        compute_diff_stats(h_hmx_noattn, h_hvx_b32, (size_t)total_b * hs, &max_abs, &rel_rms);
        printf("GEMMA4_SLAB HMX_B128 (attn=off) vs HVX_B32: max_abs=%.6f rel_rms=%.6f hmx_ran=%llu\n",
            max_abs, rel_rms, (unsigned long long)stats[11]);
        if (!(rel_rms < 3.0e-2)) {
            fprintf(stderr, "FAIL: HMX attn=off drifted: rel_rms=%.6f\n", rel_rms);
            return 30;
        }
    }

    if (call_op_init(4u, 8u * 1024u * 1024u, 1u, init_out) != 0 || !hmx_is_ready() || !g_hmx.attn_enabled) {
        fprintf(stderr, "FAIL: could not re-enable HMX+attn\n");
        return 31;
    }
    memset(kv_buf, 0, kv_bytes);
    g_hmx_attn_sim_fail_after = 2;
    {
        int rc = run_slab_chunk(slab, slab_bytes, &sd, 0u, 128u, cos_s, sin_s, cos_f, sin_f, ple_all, total_b, h_in, h_attn_fail, kv_buf, kv_bytes, stats);
        if (rc != 0 || stats[12] != 1ULL || hmx_is_ready()) {
            fprintf(stderr, "FAIL: mid-attention failure inside Method 13: rc=%d ran=%llu fb=%llu ok=%d\n",
                rc, (unsigned long long)stats[11], (unsigned long long)stats[12], hmx_is_ready());
            return 32;
        }
        double max_abs = 0.0, rel_rms = 0.0;
        compute_diff_stats(h_attn_fail, h_hvx_b32, (size_t)total_b * hs, &max_abs, &rel_rms);
        printf("GEMMA4_SLAB FORCED_MID_ATTN_FAIL: max_abs=%.6f rel_rms=%.6f hmx_ran=%llu hmx_fb=%llu hmx_ok=%d\n",
            max_abs, rel_rms, (unsigned long long)stats[11], (unsigned long long)stats[12], hmx_is_ready());
        if (!(rel_rms < 3.0e-2)) {
            fprintf(stderr, "FAIL: mid-attention failure output drifted: rel_rms=%.6f\n", rel_rms);
            return 33;
        }
    }

    free(slab);
    free(cos_s); free(sin_s); free(cos_f); free(sin_f);
    free(h_in); free(ple_all);
    free(h_hvx_b32); free(h_hmx_b128); free(h_fail_b128); free(h_after_off);
    free(h_hmx_noattn); free(h_attn_fail);
    free(h_b4_off); free(h_b4_on); free(kv_buf);
    return 0;
}

static void attn_q8_f64_ref(
    const float *q_buf,
    const void *kv_k_base,
    const void *kv_v_base,
    float *out_ref,
    float attn_scale,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t hd,
    uint32_t kv_cap,
    uint32_t is_sliding,
    uint32_t batch,
    uint32_t pos0,
    uint32_t sw
) {
    uint32_t G = n_heads / n_kv;
    uint32_t q_dim = n_heads * hd;
    uint32_t kd = hd >> 5;
    size_t sc_off = kv_q8_scale_offset(n_kv, kv_cap, hd);
    const int8_t   *k_q  = (const int8_t *)kv_k_base;
    const uint16_t *k_sc = (const uint16_t *)((const uint8_t *)kv_k_base + sc_off);
    const int8_t   *v_q  = (const int8_t *)kv_v_base;
    const uint16_t *v_sc = (const uint16_t *)((const uint8_t *)kv_v_base + sc_off);

    uint32_t max_seq = pos0 + batch;
    if (is_sliding && sw > 0u && max_seq > sw) max_seq = sw;
    double *scores = (double *)malloc((size_t)max_seq * sizeof(double));
    double *acc = (double *)malloc((size_t)hd * sizeof(double));

    for (uint32_t bt = 0u; bt < batch; bt++) {
        uint32_t p_cur = pos0 + bt;
        uint32_t win = (is_sliding && sw > 0u) ? sw : (p_cur + 1u);
        uint32_t start_pos = (p_cur + 1u > win) ? (p_cur + 1u - win) : 0u;
        uint32_t seq_len = p_cur + 1u - start_pos;

        for (uint32_t h = 0u; h < n_heads; h++) {
            uint32_t kvh = h / G;
            size_t head_slot_off = (size_t)kvh * kv_cap;
            const float *qh = q_buf + (size_t)bt * q_dim + (size_t)h * hd;

            double max_s = -1e300;
            for (uint32_t si = 0u; si < seq_len; si++) {
                uint32_t p = start_pos + si;
                uint32_t slot = is_sliding ? (p % kv_cap) : p;
                const int8_t   *kq = k_q  + (head_slot_off + slot) * hd;
                const uint16_t *ks = k_sc + (head_slot_off + slot) * kd;
                double dot = 0.0;
                for (uint32_t g = 0u; g < kd; g++) {
                    double s = (double)emu_f16_to_f32(ks[g]) / 127.0;
                    for (uint32_t j = 0u; j < 32u; j++) {
                        dot += (double)qh[g * 32u + j] * ((double)kq[g * 32u + j] * s);
                    }
                }
                dot *= (double)attn_scale;
                scores[si] = dot;
                if (dot > max_s) max_s = dot;
            }

            for (uint32_t d = 0u; d < hd; d++) acc[d] = 0.0;
            double sum_p = 0.0;
            for (uint32_t si = 0u; si < seq_len; si++) {
                double w = exp(scores[si] - max_s);
                sum_p += w;
                uint32_t p = start_pos + si;
                uint32_t slot = is_sliding ? (p % kv_cap) : p;
                const int8_t   *vq = v_q  + (head_slot_off + slot) * hd;
                const uint16_t *vs = v_sc + (head_slot_off + slot) * kd;
                for (uint32_t g = 0u; g < kd; g++) {
                    double s = (double)emu_f16_to_f32(vs[g]) / 127.0;
                    for (uint32_t j = 0u; j < 32u; j++) {
                        acc[g * 32u + j] += w * ((double)vq[g * 32u + j] * s);
                    }
                }
            }
            float *dst = out_ref + (size_t)bt * q_dim + (size_t)h * hd;
            double inv_sum = (sum_p > 0.0) ? (1.0 / sum_p) : 0.0;
            for (uint32_t d = 0u; d < hd; d++) dst[d] = (float)(acc[d] * inv_sum);
        }
    }
    free(scores);
    free(acc);
}

static void run_hvx_attn_chunked_test(
    const float *q_buf, const void *kv_k_base, const void *kv_v_base,
    float *attn_out, float attn_scale,
    uint32_t n_heads, uint32_t n_kv, uint32_t hd,
    uint32_t kv_cap, uint32_t is_sliding, uint32_t batch, uint32_t pos0, uint32_t sw
) {
    float *scores = (float *)(g_l2_scratch + 320u * 1024u);
    uint32_t q_dim = n_heads * hd;
    uint32_t kv_stride = n_kv * hd;
    for (uint32_t t0 = 0u; t0 < batch; t0 += MAX_PREFILL_B) {
        uint32_t tb = batch - t0;
        if (tb > MAX_PREFILL_B) tb = MAX_PREFILL_B;
        g_ctx.job_kind = JOB_KIND_ATTN_B;
        g_ctx.attn_job.q_buf = q_buf + (size_t)t0 * q_dim;
        g_ctx.attn_job.kv_k_base = (void *)kv_k_base;
        g_ctx.attn_job.kv_v_base = (void *)kv_v_base;
        g_ctx.attn_job.gate_buf = NULL;
        g_ctx.attn_job.attn_out = attn_out + (size_t)t0 * q_dim;
        g_ctx.attn_job.scores_base = scores;
        g_ctx.attn_job.attn_scale = attn_scale;
        g_ctx.attn_job.n_heads = n_heads;
        g_ctx.attn_job.n_kv = n_kv;
        g_ctx.attn_job.hd = hd;
        g_ctx.attn_job.kv_stride = kv_stride;
        g_ctx.attn_job.kv_capacity = kv_cap;
        g_ctx.attn_job.is_sliding = is_sliding;
        g_ctx.attn_job.batch = tb;
        g_ctx.attn_job.pos0 = pos0 + t0;
        g_ctx.attn_job.sliding_window = sw ? sw : kv_cap;
        g_ctx.attn_job.kv_fmt = KV_FMT_Q8;
        g_ctx.attn_job.head_gate_buf = NULL;
        dispatch_current_job();
    }
}

static void fill_q8_kv_slot(
    void *kv_base, uint32_t n_kv, uint32_t kv_cap, uint32_t hd,
    uint32_t kvh, uint32_t slot, const float *row_f32
) {
    uint32_t kd = hd >> 5;
    size_t sc_off = kv_q8_scale_offset(n_kv, kv_cap, hd);
    int8_t   *q_dst  = (int8_t *)kv_base + ((size_t)kvh * kv_cap + slot) * hd;
    uint16_t *sc_dst = (uint16_t *)((uint8_t *)kv_base + sc_off) + ((size_t)kvh * kv_cap + slot) * kd;
    hvx_store_f32_as_kv_q8(row_f32, q_dst, sc_dst, hd);
}

static int run_one_attn_case_scaled(
    const char *label,
    uint32_t n_heads, uint32_t n_kv, uint32_t hd,
    uint32_t kv_cap, uint32_t is_sliding, uint32_t sw,
    uint32_t pos0, uint32_t batch,
    float attn_scale,
    uint32_t pattern,
    double tol_rel_rms,
    uint64_t *rng
) {
    uint32_t q_dim = n_heads * hd;
    size_t kv_bytes = kv_q8_tensor_bytes(n_kv, kv_cap, hd);
    uint8_t *kv_k = (uint8_t *)xalloc_aligned(128u, kv_bytes);
    uint8_t *kv_v = (uint8_t *)xalloc_aligned(128u, kv_bytes);
    float *q_buf   = (float *)xalloc_aligned(128u, (size_t)batch * q_dim * sizeof(float));
    float *out_ref = (float *)xalloc_aligned(128u, (size_t)batch * q_dim * sizeof(float));
    float *out_hvx = (float *)xalloc_aligned(128u, (size_t)batch * q_dim * sizeof(float));
    float *out_hmx = (float *)xalloc_aligned(128u, (size_t)batch * q_dim * sizeof(float));
    float *tmp_row = (float *)xalloc_aligned(128u, (size_t)hd * sizeof(float));

    memset(kv_k, 0x7f, kv_bytes);
    memset(kv_v, 0x7f, kv_bytes);

    uint32_t p_end = pos0 + batch - 1u;
    uint32_t fill_start = 0u;
    if (is_sliding && p_end >= kv_cap) {
        fill_start = p_end + 1u - kv_cap;
    }

    float qk_amp = (float)pow((double)hd, -0.25) * 0.9f;
    for (uint32_t bt = 0u; bt < batch; bt++) {
        for (uint32_t h = 0u; h < n_heads; h++) {
            float *qh = q_buf + (size_t)bt * q_dim + (size_t)h * hd;
            if (pattern == 1u || pattern == 2u || pattern == 3u) {
                for (uint32_t d = 0u; d < hd; d++) {
                    qh[d] = (d < 8u) ? 1.0f : rng_f32(rng, 0.05f);
                }
            } else {
                float rsc = (bt % 3u == 0u) ? 2.5f : ((bt % 3u == 1u) ? 0.35f : 1.0f);
                for (uint32_t d = 0u; d < hd; d++) qh[d] = rng_f32(rng, qk_amp * rsc);
            }
        }
    }

    for (uint32_t kvh = 0u; kvh < n_kv; kvh++) {
        for (uint32_t p = fill_start; p <= p_end; p++) {
            uint32_t slot = is_sliding ? (p % kv_cap) : p;
            if (pattern == 1u) {
                uint32_t dom_p = (pos0 > 4u) ? (pos0 / 2u) : 0u;
                for (uint32_t d = 0u; d < hd; d++) {
                    tmp_row[d] = (p == dom_p && d < 8u) ? 3.0f : rng_f32(rng, 0.08f);
                }
            } else if (pattern == 2u) {
                for (uint32_t d = 0u; d < hd; d++) tmp_row[d] = (d < 8u) ? 0.25f : 0.0f;
            } else if (pattern == 3u) {
                float val = (p >= pos0) ? 1.5f : -0.35f;
                for (uint32_t d = 0u; d < hd; d++) {
                    tmp_row[d] = (d < 8u) ? val : rng_f32(rng, 0.04f);
                }
            } else {
                float ksc = (p % 17u == 0u) ? 2.2f : 1.0f;
                for (uint32_t d = 0u; d < hd; d++) tmp_row[d] = rng_f32(rng, qk_amp * ksc);
            }
            fill_q8_kv_slot(kv_k, n_kv, kv_cap, hd, kvh, slot, tmp_row);

            float vsc = (p % 19u == 0u) ? 3.0f : 1.0f;
            for (uint32_t d = 0u; d < hd; d++) tmp_row[d] = rng_f32(rng, 0.8f * vsc);
            fill_q8_kv_slot(kv_v, n_kv, kv_cap, hd, kvh, slot, tmp_row);
        }
    }

    attn_q8_f64_ref(q_buf, kv_k, kv_v, out_ref, attn_scale, n_heads, n_kv, hd, kv_cap, is_sliding, batch, pos0, sw);
    run_hvx_attn_chunked_test(q_buf, kv_k, kv_v, out_hvx, attn_scale, n_heads, n_kv, hd, kv_cap, is_sliding, batch, pos0, sw);

    uint64_t attn_sub[4] = {0, 0, 0, 0};
    int ran = hmx_attn_q8_gqa(
        q_buf, kv_k, kv_v, out_hmx, attn_scale,
        n_heads, n_kv, hd, kv_cap, is_sliding, batch, pos0, sw, attn_sub
    );
    if (!ran) {
        fprintf(stderr, "FAIL: HMX attention returned 0 on %s\n", label);
        return 40;
    }

    double hmx_mad = 0.0, hmx_rms = 0.0, hvx_mad = 0.0, hvx_rms = 0.0;
    compute_diff_stats(out_hmx, out_ref, (size_t)batch * q_dim, &hmx_mad, &hmx_rms);
    compute_diff_stats(out_hvx, out_ref, (size_t)batch * q_dim, &hvx_mad, &hvx_rms);
    printf("ATTN %-34s | HMX vs f64: max=%.2e relRMS=%.2e | HVX vs f64: max=%.2e relRMS=%.2e\n",
        label, hmx_mad, hmx_rms, hvx_mad, hvx_rms);

    int rc = 0;
    if (!(hmx_rms < tol_rel_rms)) {
        fprintf(stderr, "FAIL: %s HMX relRMS=%.6f >= %.6f\n", label, hmx_rms, tol_rel_rms);
        rc = 41;
    }
    free(kv_k); free(kv_v); free(q_buf); free(out_ref); free(out_hvx); free(out_hmx); free(tmp_row);
    return rc;
}

static int run_one_attn_case(
    const char *label,
    uint32_t n_heads, uint32_t n_kv, uint32_t hd,
    uint32_t kv_cap, uint32_t is_sliding, uint32_t sw,
    uint32_t pos0, uint32_t batch,
    uint32_t pattern,
    double tol_rel_rms,
    uint64_t *rng
) {
    return run_one_attn_case_scaled(
        label, n_heads, n_kv, hd, kv_cap, is_sliding, sw, pos0, batch, 1.0f, pattern, tol_rel_rms, rng
    );
}

static int test_hmx_attention_standalone(void) {
    uint64_t init_out[6] = {0};
    if (call_op_init(4u, 8u * 1024u * 1024u, 1u, init_out) != 0 || !hmx_is_ready() || !g_hmx.attn_enabled) {
        fprintf(stderr, "FAIL: op_init for standalone HMX attn test failed\n");
        return 35;
    }
    uint64_t rng = 0xA77E117020261223ULL;
    int rc = 0;

    const uint32_t cached_list[3] = { 40u, 1000u, 5000u };
    const uint32_t batch_list[3]  = { 16u, 33u, 128u };
    for (uint32_t ci = 0u; ci < 3u; ci++) {
        uint32_t pos0 = cached_list[ci];
        uint32_t hd = (ci == 0u) ? 256u : ((ci == 1u) ? 128u : 64u);
        uint32_t n_heads = (ci == 2u) ? 4u : 8u;
        uint32_t n_kv = (ci == 2u) ? 1u : 2u;
        uint32_t cap = pos0 + 128u;
        for (uint32_t bi = 0u; bi < 3u; bi++) {
            uint32_t b = batch_list[bi];
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "full cached=%u B=%u hd=%u", pos0, b, hd);
            rc = run_one_attn_case(lbl, n_heads, n_kv, hd, cap, 0u, 0u, pos0, b, 0u, 1.5e-2, &rng);
            if (rc != 0) return rc;
        }
    }
    rc = run_one_attn_case("full cached=128 B=33 hd=512", 8u, 2u, 512u, 256u, 0u, 0u, 128u, 33u, 0u, 1.5e-2, &rng);
    if (rc != 0) return rc;

    rc = run_one_attn_case("sliding before-wrap pos0=32 B=32",   8u, 2u, 256u, 160u, 1u, 128u,  32u, 32u, 0u, 1.5e-2, &rng);
    if (rc != 0) return rc;
    rc = run_one_attn_case("sliding exact-wrap pos0=128 B=32",   8u, 2u, 256u, 160u, 1u, 128u, 128u, 32u, 0u, 1.5e-2, &rng);
    if (rc != 0) return rc;
    rc = run_one_attn_case("sliding straddle-wrap pos0=144 B=32",8u, 2u, 256u, 160u, 1u, 128u, 144u, 32u, 0u, 1.5e-2, &rng);
    if (rc != 0) return rc;
    rc = run_one_attn_case("sliding past-wrap pos0=512 B=32",    8u, 2u, 256u, 160u, 1u, 128u, 512u, 32u, 0u, 1.5e-2, &rng);
    if (rc != 0) return rc;

    rc = run_one_attn_case("dist one-dominant pos0=2048 B=32",   4u, 1u, 128u, 2100u, 0u, 0u, 2048u, 32u, 1u, 1.5e-2, &rng);
    if (rc != 0) return rc;
    rc = run_one_attn_case("dist all-equal pos0=2048 B=32",      4u, 1u, 128u, 2100u, 0u, 0u, 2048u, 32u, 2u, 1.5e-2, &rng);
    if (rc != 0) return rc;
    rc = run_one_attn_case("dist last-chunk-max pos0=2048 B=32", 4u, 1u, 128u, 2100u, 0u, 0u, 2048u, 32u, 3u, 1.5e-2, &rng);
    if (rc != 0) return rc;

    {
        float dory2_scale = 1.0f / sqrtf(128.0f);
        rc = run_one_attn_case_scaled("dory2 G=3 pos0=0 B=16 hd=128", 24u, 8u, 128u, 256u, 0u, 0u, 0u, 16u, dory2_scale, 0u, 1.5e-2, &rng);
        if (rc != 0) return rc;
        rc = run_one_attn_case_scaled("dory2 G=3 pos0=128 B=33 hd=128", 12u, 4u, 128u, 256u, 0u, 0u, 128u, 33u, dory2_scale, 0u, 1.5e-2, &rng);
        if (rc != 0) return rc;
        rc = run_one_attn_case_scaled("dory2 G=3 pos0=1024 B=128 hd=128", 6u, 2u, 128u, 1280u, 0u, 0u, 1024u, 128u, dory2_scale, 0u, 1.5e-2, &rng);
        if (rc != 0) return rc;
    }

    {
        uint32_t n_heads = 4u, n_kv = 1u, hd = 128u, pos0 = 2048u, batch = 64u, cap = 2120u;
        uint32_t q_dim = n_heads * hd;
        size_t kv_bytes = kv_q8_tensor_bytes(n_kv, cap, hd);
        uint8_t *kv_k = (uint8_t *)xalloc_aligned(128u, kv_bytes);
        uint8_t *kv_v = (uint8_t *)xalloc_aligned(128u, kv_bytes);
        float *q_buf   = (float *)xalloc_aligned(128u, (size_t)batch * q_dim * 4u);
        float *out_hvx = (float *)xalloc_aligned(128u, (size_t)batch * q_dim * 4u);
        float *out_fb  = (float *)xalloc_aligned(128u, (size_t)batch * q_dim * 4u);
        float *tmp_row = (float *)xalloc_aligned(128u, (size_t)hd * 4u);
        for (size_t i = 0u; i < (size_t)batch * q_dim; i++) q_buf[i] = rng_f32(&rng, 0.3f);
        for (uint32_t p = 0u; p < pos0 + batch; p++) {
            for (uint32_t d = 0u; d < hd; d++) tmp_row[d] = rng_f32(&rng, 0.3f);
            fill_q8_kv_slot(kv_k, n_kv, cap, hd, 0u, p, tmp_row);
            for (uint32_t d = 0u; d < hd; d++) tmp_row[d] = rng_f32(&rng, 0.7f);
            fill_q8_kv_slot(kv_v, n_kv, cap, hd, 0u, p, tmp_row);
        }
        run_hvx_attn_chunked_test(q_buf, kv_k, kv_v, out_hvx, 1.0f, n_heads, n_kv, hd, cap, 0u, batch, pos0, 0u);

        uint64_t attn_sub[4] = {0};
        g_hmx_attn_sim_fail_after = 1;
        int ran = hmx_attn_q8_gqa(q_buf, kv_k, kv_v, out_fb, 1.0f, n_heads, n_kv, hd, cap, 0u, batch, pos0, 0u, attn_sub);
        if (ran != 0 || hmx_is_ready()) {
            fprintf(stderr, "FAIL: standalone mid-attention failure did not abort & disable HMX (ran=%d ok=%d)\n",
                ran, hmx_is_ready());
            return 42;
        }
        run_hvx_attn_chunked_test(q_buf, kv_k, kv_v, out_fb, 1.0f, n_heads, n_kv, hd, cap, 0u, batch, pos0, 0u);
        if (memcmp(out_fb, out_hvx, (size_t)batch * q_dim * sizeof(float)) != 0) {
            fprintf(stderr, "FAIL: standalone mid-attention HVX redo was not 0-bit identical to HVX\n");
            return 43;
        }
        printf("ATTN forced-mid-attn-fail (chunk 1)   | aborted cleanly (hmx_ok=0), HVX redo 0-bit exact\n");
        free(kv_k); free(kv_v); free(q_buf); free(out_hvx); free(out_fb); free(tmp_row);
    }
    return 0;
}

static int test_hmx_attn_f16_scale_all65536(void) {
    const int32_t shifts[] = {
        -25, -22, -18, -15, -14, -11, -10, -5, -2, -1,
          0,   1,   2,   5,  10,  14,  15, 22, 25
    };
    const uint32_t n_shifts = (uint32_t)(sizeof(shifts) / sizeof(shifts[0]));
    uint16_t *in_all  = (uint16_t *)xalloc_aligned(128u, 65536u * sizeof(uint16_t));
    uint16_t *out_all = (uint16_t *)xalloc_aligned(128u, 65536u * sizeof(uint16_t));
    for (uint32_t i = 0u; i < 65536u; i++) in_all[i] = (uint16_t)i;

    for (uint32_t si = 0u; si < n_shifts; si++) {
        int32_t p = shifts[si];
        union { uint32_t u; float f; } pow2_u;
        pow2_u.u = (uint32_t)(p + 127) << 23;
        float mul_f = pow2_u.f;

        for (uint32_t base = 0u; base < 65536u; base += 64u) {
            HVX_Vector vin  = *(const HVX_Vector *)(in_all + base);
            HVX_Vector vout = hmx_attn_scale_f16_pow2_v(vin, p);
            *(HVX_Vector *)(out_all + base) = vout;
        }

        for (uint32_t i = 0u; i < 65536u; i++) {
            uint16_t raw = (uint16_t)i;
            uint32_t exp_bits = (raw >> 10) & 0x1fu;
            uint16_t got = out_all[i];
            if (exp_bits < 31u) {
                uint16_t ref = kv_f32_to_f16_rne(hmx_attn_f16_to_f32(raw) * mul_f);
                if (got != ref) {
                    fprintf(stderr, "FAIL: f16_scale_pow2_v mismatch raw=0x%04x shift=%d got=0x%04x ref=0x%04x\n",
                        raw, p, got, ref);
                    free(in_all); free(out_all);
                    return 50;
                }
            } else {
                uint16_t sign = raw & 0x8000u;
                uint16_t ref = ((raw & 0x03ffu) == 0u) ? (uint16_t)(sign | 0x7c00u) : (uint16_t)(sign | 0x7e00u);
                if (got != ref) {
                    fprintf(stderr, "FAIL: f16_scale_pow2_v spec mismatch raw=0x%04x shift=%d got=0x%04x ref=0x%04x\n",
                        raw, p, got, ref);
                    free(in_all); free(out_all);
                    return 51;
                }
            }
        }
    }

    struct { uint32_t off; uint32_t len; } scan_cases[] = {
        { 0u, 65536u },
        { 0u, 1024u },
        { 32768u, 1024u },
        { 3u, 131u },
        { 0x7c00u, 1024u },
        { 0x7bf0u, 64u },
    };
    for (uint32_t ci = 0u; ci < (uint32_t)(sizeof(scan_cases) / sizeof(scan_cases[0])); ci++) {
        uint32_t off = scan_cases[ci].off;
        uint32_t len = scan_cases[ci].len;
        uint16_t ref = 0u;
        for (uint32_t k = 0u; k < len; k++) {
            uint16_t h = in_all[off + k] & 0x7fffu;
            if (h < 0x7c00u && h > ref) ref = h;
        }
        uint16_t got = hmx_attn_max_finite_f16_slice(in_all + off, len);
        if (got != ref) {
            fprintf(stderr, "FAIL: max_finite_f16_slice case %u (off=%u len=%u) got=0x%04x ref=0x%04x\n",
                ci, off, len, got, ref);
            free(in_all); free(out_all);
            return 52;
        }
    }

    printf("ATTN_F16_SCALE all 65,536 inputs x %u shifts + max_finite scan: 0 mismatches (100%% bit-identical)\n",
        n_shifts);
    free(in_all);
    free(out_all);
    return 0;
}

static void run_hvx_mlp_ref(
    const float *x,
    const uint8_t *g_qs, const uint16_t *g_sc, uint32_t g_st,
    const uint8_t *u_qs, const uint16_t *u_sc, uint32_t u_st,
    const uint8_t *d_qs, const uint16_t *d_sc, uint32_t d_st,
    uint32_t hs, uint32_t inter, uint32_t batch,
    float *out_hvx
) {
    float *g_buf = (float *)xalloc_aligned(128u, (size_t)batch * inter * sizeof(float));
    float *u_buf = (float *)xalloc_aligned(128u, (size_t)batch * inter * sizeof(float));
    uint32_t qm_g = qmask_for_mat(MAT_DTYPE_Q4_G32, g_st);
    uint32_t qm_u = qmask_for_mat(MAT_DTYPE_Q4_G32, u_st);
    uint32_t qm_d = qmask_for_mat(MAT_DTYPE_Q4_G32, d_st);

    for (uint32_t t0 = 0u; t0 < batch; t0 += MAX_PREFILL_B) {
        uint32_t tb = batch - t0;
        if (tb > MAX_PREFILL_B) tb = MAX_PREFILL_B;
        dispatch_quant_xb_ex(x + (size_t)t0 * hs, tb, hs, qm_g | qm_u, 0u);
        dispatch_mat_gemm_b_ex(MAT_DTYPE_Q4_G32, g_st, g_qs, NULL, g_sc, inter, hs, tb, g_buf + (size_t)t0 * inter);
        dispatch_mat_gemm_b_ex(MAT_DTYPE_Q4_G32, u_st, u_qs, NULL, u_sc, inter, hs, tb, u_buf + (size_t)t0 * inter);
    }
    dispatch_geglu_f32_b(g_buf, u_buf, batch, inter);
    for (uint32_t t0 = 0u; t0 < batch; t0 += MAX_PREFILL_B) {
        uint32_t tb = batch - t0;
        if (tb > MAX_PREFILL_B) tb = MAX_PREFILL_B;
        dispatch_quant_xb_ex(g_buf + (size_t)t0 * inter, tb, inter, qm_d, 0u);
        dispatch_mat_gemm_b_ex(MAT_DTYPE_Q4_G32, d_st, d_qs, NULL, d_sc, hs, inter, tb, out_hvx + (size_t)t0 * hs);
    }
    free(g_buf);
    free(u_buf);
}

static void run_f64_mlp_ref(
    const float *x,
    const uint8_t *g_plain, const uint16_t *g_sc,
    const uint8_t *u_plain, const uint16_t *u_sc,
    const uint8_t *d_plain, const uint16_t *d_sc,
    uint32_t hs, uint32_t inter, uint32_t batch,
    float *out_ref
) {
    float *g_f = (float *)xalloc_aligned(128u, (size_t)batch * inter * sizeof(float));
    float *u_f = (float *)xalloc_aligned(128u, (size_t)batch * inter * sizeof(float));
    q4_gemm_f64_ref(g_plain, g_sc, x, inter, hs, batch, g_f);
    q4_gemm_f64_ref(u_plain, u_sc, x, inter, hs, batch, u_f);
    for (size_t i = 0u; i < (size_t)batch * inter; i++) {
        double g = (double)g_f[i];
        double u = (double)u_f[i];
        double inner = 0.7978845608028654 * (g + 0.044715 * g * g * g);
        double act = 0.5 * g * (1.0 + tanh(inner)) * u;
        g_f[i] = (float)act;
    }
    q4_gemm_f64_ref(d_plain, d_sc, g_f, hs, inter, batch, out_ref);
    free(g_f);
    free(u_f);
}

static int test_hmx_fused_mlp(void) {
    uint64_t init_out[6] = {0};
    if (call_op_init(4u, 8u * 1024u * 1024u, 1u, init_out) != 0 || !hmx_is_ready()) {
        fprintf(stderr, "FAIL: op_init for fused MLP test failed\n");
        return 60;
    }

    {
        uint32_t kc = 0u, s_gu = 0u, s_dn = 0u, sc = 0u;
        if (!hmx_plan_fused_mlp_vtcm(1536u, 6144u, 4u, g_hmx.vtcm_bytes, &kc, &s_gu, &s_dn, &sc)
            || sc != 1u || kc != 6144u || s_gu < 4u || s_dn < 4u) {
            fprintf(stderr, "FAIL: E2B fused MLP VTCM plan unexpected: kc=%u s_gu=%u s_dn=%u sc=%u\n", kc, s_gu, s_dn, sc);
            return 61;
        }
        printf("FUSED_MLP_PLAN E2B (1536x6144 B=128): single_chunk=%u k_chunk=%u s_gu=%u s_dn=%u\n", sc, kc, s_gu, s_dn);

        if (!hmx_plan_fused_mlp_vtcm(2560u, 10240u, 4u, g_hmx.vtcm_bytes, &kc, &s_gu, &s_dn, &sc)
            || sc != 0u || (kc & 1023u) != 0u || s_gu < 4u || s_dn < 4u) {
            fprintf(stderr, "FAIL: E4B fused MLP VTCM plan unexpected: kc=%u s_gu=%u s_dn=%u sc=%u\n", kc, s_gu, s_dn, sc);
            return 62;
        }
        printf("FUSED_MLP_PLAN E4B (2560x10240 B=128): single_chunk=%u k_chunk=%u s_gu=%u s_dn=%u\n", sc, kc, s_gu, s_dn);
    }

    const uint32_t hs = 512u, inter = 1024u;
    uint64_t rng = 0xF05ED11099887766ULL;
    size_t gu_q_b = (size_t)inter * (hs >> 1);
    size_t gu_s_b = (size_t)inter * (hs >> 5) * 2u;
    size_t dn_q_b = (size_t)hs * (inter >> 1);
    size_t dn_s_b = (size_t)hs * (inter >> 5) * 2u;

    uint8_t *g_plain = (uint8_t *)xalloc_aligned(128u, gu_q_b);
    uint8_t *g_st    = (uint8_t *)xalloc_aligned(128u, gu_q_b);
    uint16_t *g_sc   = (uint16_t *)xalloc_aligned(128u, gu_s_b);
    uint8_t *u_plain = (uint8_t *)xalloc_aligned(128u, gu_q_b);
    uint8_t *u_st    = (uint8_t *)xalloc_aligned(128u, gu_q_b);
    uint16_t *u_sc   = (uint16_t *)xalloc_aligned(128u, gu_s_b);
    uint8_t *d_plain = (uint8_t *)xalloc_aligned(128u, dn_q_b);
    uint8_t *d_st    = (uint8_t *)xalloc_aligned(128u, dn_q_b);
    uint16_t *d_sc   = (uint16_t *)xalloc_aligned(128u, dn_s_b);

    fill_q4_matrix_ex(g_plain, g_sc, inter, hs, &rng, 0.04f, 1u);
    fill_q4_matrix_ex(u_plain, u_sc, inter, hs, &rng, 0.04f, 1u);
    fill_q4_matrix_ex(d_plain, d_sc, hs, inter, &rng, 0.04f, 1u);
    stripe_q4_rows(g_plain, g_st, inter, hs);
    stripe_q4_rows(u_plain, u_st, inter, hs);
    stripe_q4_rows(d_plain, d_st, hs, inter);

    const uint32_t batches[] = { 16u, 17u, 64u, 127u, 128u };
    for (uint32_t bi = 0u; bi < (uint32_t)(sizeof(batches) / sizeof(batches[0])); bi++) {
        uint32_t B = batches[bi];
        uint32_t striped = (bi & 1u);
        const uint8_t *gq = striped ? g_st : g_plain;
        const uint8_t *uq = striped ? u_st : u_plain;
        const uint8_t *dq = striped ? d_st : d_plain;

        float *x = (float *)xalloc_aligned(128u, (size_t)B * hs * sizeof(float));
        for (uint32_t t = 0u; t < B; t++) {
            float *xr = x + (size_t)t * hs;
            if (t == 0u) {
                for (uint32_t c = 0u; c < hs; c++) xr[c] = 0.0f;
            } else if (t == 1u) {
                for (uint32_t c = 0u; c < hs; c++) xr[c] = rng_f32(&rng, 1e-5f);
            } else if (t == 2u) {
                for (uint32_t c = 0u; c < hs; c++) xr[c] = rng_f32(&rng, 500.0f);
            } else if (t == 3u) {
                for (uint32_t c = 0u; c < hs; c++) xr[c] = (c < 256u) ? rng_f32(&rng, 1e-4f) : rng_f32(&rng, 200.0f);
            } else {
                float amp = (t % 3u == 0u) ? 2.5f : ((t % 3u == 1u) ? 0.3f : 1.0f);
                for (uint32_t c = 0u; c < hs; c++) xr[c] = rng_f32(&rng, amp);
            }
        }

        float *y_fused = (float *)xalloc_aligned(128u, (size_t)B * hs * sizeof(float));
        float *y_hvx   = (float *)xalloc_aligned(128u, (size_t)B * hs * sizeof(float));
        float *y_f64   = (float *)xalloc_aligned(128u, (size_t)B * hs * sizeof(float));
        run_f64_mlp_ref(x, g_plain, g_sc, u_plain, u_sc, d_plain, d_sc, hs, inter, B, y_f64);
        run_hvx_mlp_ref(x, gq, g_sc, striped, uq, u_sc, striped, dq, d_sc, striped, hs, inter, B, y_hvx);

        uint64_t t_gu = 0, t_ge = 0, t_dn = 0;
        int ok = dispatch_q4_hmx_fused_mlp_b(
            x, gq, g_sc, striped, uq, u_sc, striped, dq, d_sc, striped,
            hs, inter, B, y_fused, &t_gu, &t_ge, &t_dn
        );
        if (!ok) {
            fprintf(stderr, "FAIL: fused MLP B=%u returned 0\n", B);
            return 63;
        }

        for (uint32_t c = 0u; c < hs; c++) {
            if (y_fused[c] != 0.0f) {
                fprintf(stderr, "FAIL: fused MLP B=%u zero row c=%u got %g != 0\n", B, c, y_fused[c]);
                return 64;
            }
        }
        double r_tiny = 0.0, r_huge = 0.0, r_mix = 0.0, r_norm = 0.0, r_hvx_norm = 0.0, dummy = 0.0;
        compute_diff_stats(y_fused + 1u * hs, y_f64 + 1u * hs, hs, &dummy, &r_tiny);
        compute_diff_stats(y_fused + 2u * hs, y_f64 + 2u * hs, hs, &dummy, &r_huge);
        compute_diff_stats(y_fused + 3u * hs, y_f64 + 3u * hs, hs, &dummy, &r_mix);
        compute_diff_stats(y_fused + 4u * hs, y_f64 + 4u * hs, (size_t)(B - 4u) * hs, &dummy, &r_norm);
        compute_diff_stats(y_hvx   + 4u * hs, y_f64 + 4u * hs, (size_t)(B - 4u) * hs, &dummy, &r_hvx_norm);

        for (size_t i = 0u; i < (size_t)B * hs; i++) {
            if (!isfinite(y_fused[i])) {
                fprintf(stderr, "FAIL: fused MLP B=%u non-finite at %zu\n", B, i);
                return 65;
            }
        }
        printf("FUSED_MLP B=%3u %-6s | vs f64 relRMS: tiny=%.2e huge=%.2e mix=%.2e norm=%.2e (HVX=%.2e)\n",
            B, striped ? "stripe" : "plain", r_tiny, r_huge, r_mix, r_norm, r_hvx_norm);
        if (!(r_tiny < 5e-3 && r_huge < 5e-3 && r_mix < 5e-3 && r_norm < 5e-3)) {
            fprintf(stderr, "FAIL: fused MLP B=%u accuracy exceeded 5e-3\n", B);
            return 66;
        }
        free(x); free(y_fused); free(y_hvx); free(y_f64);
    }

    {
        uint32_t m_inter = 2048u, m_B = 64u;
        size_t m_gu_q = (size_t)m_inter * (hs >> 1);
        size_t m_gu_s = (size_t)m_inter * (hs >> 5) * 2u;
        size_t m_dn_q = (size_t)hs * (m_inter >> 1);
        size_t m_dn_s = (size_t)hs * (m_inter >> 5) * 2u;
        uint8_t *mg_p = (uint8_t *)xalloc_aligned(128u, m_gu_q);
        uint8_t *mg_s = (uint8_t *)xalloc_aligned(128u, m_gu_q);
        uint16_t *mg_sc = (uint16_t *)xalloc_aligned(128u, m_gu_s);
        uint8_t *mu_p = (uint8_t *)xalloc_aligned(128u, m_gu_q);
        uint8_t *mu_s = (uint8_t *)xalloc_aligned(128u, m_gu_q);
        uint16_t *mu_sc = (uint16_t *)xalloc_aligned(128u, m_gu_s);
        uint8_t *md_p = (uint8_t *)xalloc_aligned(128u, m_dn_q);
        uint8_t *md_s = (uint8_t *)xalloc_aligned(128u, m_dn_q);
        uint16_t *md_sc = (uint16_t *)xalloc_aligned(128u, m_dn_s);
        fill_q4_matrix_ex(mg_p, mg_sc, m_inter, hs, &rng, 0.03f, 1u);
        fill_q4_matrix_ex(mu_p, mu_sc, m_inter, hs, &rng, 0.03f, 1u);
        fill_q4_matrix_ex(md_p, md_sc, hs, m_inter, &rng, 0.03f, 1u);
        stripe_q4_rows(mg_p, mg_s, m_inter, hs);
        stripe_q4_rows(mu_p, mu_s, m_inter, hs);
        stripe_q4_rows(md_p, md_s, hs, m_inter);

        float *mx = (float *)xalloc_aligned(128u, (size_t)m_B * hs * 4u);
        for (size_t i = 0u; i < (size_t)m_B * hs; i++) mx[i] = rng_f32(&rng, 1.5f);
        float *my_fused = (float *)xalloc_aligned(128u, (size_t)m_B * hs * 4u);
        float *my_f64   = (float *)xalloc_aligned(128u, (size_t)m_B * hs * 4u);
        run_f64_mlp_ref(mx, mg_p, mg_sc, mu_p, mu_sc, md_p, md_sc, hs, m_inter, m_B, my_f64);

        uint32_t saved_vtcm = g_hmx.vtcm_bytes;
        g_hmx.vtcm_bytes = 280u * HMX_TILE_BYTES;
        uint32_t kc = 0u, s_gu = 0u, s_dn = 0u, sc = 0u;
        int plan_ok = hmx_plan_fused_mlp_vtcm(hs, m_inter, 2u, g_hmx.vtcm_bytes, &kc, &s_gu, &s_dn, &sc);
        if (!plan_ok || sc != 0u || kc != 1024u) {
            g_hmx.vtcm_bytes = saved_vtcm;
            fprintf(stderr, "FAIL: multi-K-chunk test plan failed: ok=%d sc=%u kc=%u\n", plan_ok, sc, kc);
            return 67;
        }
        uint64_t t_gu = 0, t_ge = 0, t_dn = 0;
        int ran = dispatch_q4_hmx_fused_mlp_b(
            mx, mg_s, mg_sc, 1u, mu_s, mu_sc, 1u, md_s, md_sc, 1u,
            hs, m_inter, m_B, my_fused, &t_gu, &t_ge, &t_dn
        );
        g_hmx.vtcm_bytes = saved_vtcm;
        if (!ran) {
            fprintf(stderr, "FAIL: multi-K-chunk fused MLP returned 0\n");
            return 68;
        }
        double mad = 0.0, rms = 0.0;
        compute_diff_stats(my_fused, my_f64, (size_t)m_B * hs, &mad, &rms);
        printf("FUSED_MLP MULTI_K_CHUNK (512x2048 B=64 stripe kc=1024 s_gu=%u s_dn=%u): relRMS=%.2e\n",
            s_gu, s_dn, rms);
        if (!(rms < 5e-3)) {
            fprintf(stderr, "FAIL: multi-K-chunk fused MLP relRMS=%.6f >= 5e-3\n", rms);
            return 69;
        }
        free(mg_p); free(mg_s); free(mg_sc);
        free(mu_p); free(mu_s); free(mu_sc);
        free(md_p); free(md_s); free(md_sc);
        free(mx); free(my_fused); free(my_f64);
    }

    {
        uint32_t B = 64u;
        float *x = (float *)xalloc_aligned(128u, (size_t)B * hs * 4u);
        for (size_t i = 0u; i < (size_t)B * hs; i++) x[i] = rng_f32(&rng, 1.1f);
        float *y_hvx = (float *)xalloc_aligned(128u, (size_t)B * hs * 4u);
        float *y_fb  = (float *)xalloc_aligned(128u, (size_t)B * hs * 4u);
        run_hvx_mlp_ref(x, g_st, g_sc, 1u, u_st, u_sc, 1u, d_st, d_sc, 1u, hs, inter, B, y_hvx);

        uint64_t t_gu = 0, t_ge = 0, t_dn = 0;
        g_hmx_sim_fail_after = 1;
        int ran = dispatch_q4_hmx_fused_mlp_b(
            x, g_st, g_sc, 1u, u_st, u_sc, 1u, d_st, d_sc, 1u,
            hs, inter, B, y_fb, &t_gu, &t_ge, &t_dn
        );
        if (ran != 0 || hmx_is_ready()) {
            fprintf(stderr, "FAIL: forced failure between gate/up and down did not abort & disable HMX (ran=%d ok=%d)\n",
                ran, hmx_is_ready());
            return 70;
        }
        run_hvx_mlp_ref(x, g_st, g_sc, 1u, u_st, u_sc, 1u, d_st, d_sc, 1u, hs, inter, B, y_fb);
        if (memcmp(y_fb, y_hvx, (size_t)B * hs * sizeof(float)) != 0) {
            fprintf(stderr, "FAIL: HVX redo after between-gate_up-and-down failure was not 0-bit exact\n");
            return 71;
        }
        printf("FUSED_MLP forced-fail-between-gate_up-and-down: aborted cleanly (hmx_ok=0), HVX redo 0-bit exact\n");
        free(x); free(y_hvx); free(y_fb);
    }

    free(g_plain); free(g_st); free(g_sc);
    free(u_plain); free(u_st); free(u_sc);
    free(d_plain); free(d_st); free(d_sc);
    return 0;
}

static void run_hvx_relu2_mlp_ref(
    const float *x,
    const uint8_t *u_qs, const uint16_t *u_sc, uint32_t u_st,
    const uint8_t *d_qs, const uint16_t *d_sc, uint32_t d_st,
    uint32_t hs, uint32_t inter, uint32_t batch,
    float *out_hvx
) {
    float *u_buf = (float *)xalloc_aligned(128u, (size_t)batch * inter * sizeof(float));
    uint32_t qm_u = qmask_for_mat(MAT_DTYPE_Q4_G32, u_st);
    uint32_t qm_d = qmask_for_mat(MAT_DTYPE_Q4_G32, d_st);

    for (uint32_t t0 = 0u; t0 < batch; t0 += MAX_PREFILL_B) {
        uint32_t tb = batch - t0;
        if (tb > MAX_PREFILL_B) tb = MAX_PREFILL_B;
        dispatch_quant_xb_ex(x + (size_t)t0 * hs, tb, hs, qm_u, 0u);
        dispatch_mat_gemm_b_ex(MAT_DTYPE_Q4_G32, u_st, u_qs, NULL, u_sc, inter, hs, tb, u_buf + (size_t)t0 * inter);
    }
    dory2_run_cond_relu2(u_buf, batch, inter);
    for (uint32_t t0 = 0u; t0 < batch; t0 += MAX_PREFILL_B) {
        uint32_t tb = batch - t0;
        if (tb > MAX_PREFILL_B) tb = MAX_PREFILL_B;
        dispatch_quant_xb_ex(u_buf + (size_t)t0 * inter, tb, inter, qm_d, 0u);
        dispatch_mat_gemm_b_ex(MAT_DTYPE_Q4_G32, d_st, d_qs, NULL, d_sc, hs, inter, tb, out_hvx + (size_t)t0 * hs);
    }
    free(u_buf);
}

static void run_f64_relu2_mlp_ref(
    const float *x,
    const uint8_t *u_plain, const uint16_t *u_sc,
    const uint8_t *d_plain, const uint16_t *d_sc,
    uint32_t hs, uint32_t inter, uint32_t batch,
    float *out_ref
) {
    float *u_f = (float *)xalloc_aligned(128u, (size_t)batch * inter * sizeof(float));
    q4_gemm_f64_ref(u_plain, u_sc, x, inter, hs, batch, u_f);
    for (size_t i = 0u; i < (size_t)batch * inter; i++) {
        double v = (double)u_f[i];
        double r = (v > 0.0) ? v : 0.0;
        u_f[i] = (float)(r * r);
    }
    q4_gemm_f64_ref(d_plain, d_sc, u_f, hs, inter, batch, out_ref);
    free(u_f);
}

static int test_hmx_dory2_shapes_and_relu2_mlp(void) {
    uint64_t init_out[6] = {0};
    if (call_op_init(4u, 8u * 1024u * 1024u, 1u, init_out) != 0 || !hmx_is_ready()) {
        fprintf(stderr, "FAIL: op_init for Dory2 HMX test failed\n");
        return 80;
    }

    {
        uint32_t kc = 0u, s_up = 0u, s_dn = 0u, sc = 0u;
        if (!hmx_plan_fused_relu2_mlp_vtcm(3072u, 12288u, 4u, g_hmx.vtcm_bytes, &kc, &s_up, &s_dn, &sc)
            || sc != 0u || kc != 4096u || s_up < 4u || s_dn < 4u) {
            fprintf(stderr, "FAIL: Dory2 4B fused ReLU2 B=128 plan unexpected: kc=%u s_up=%u s_dn=%u sc=%u\n", kc, s_up, s_dn, sc);
            return 81;
        }
        printf("FUSED_RELU2_PLAN Dory2-4B (3072x12288 B=128): single_chunk=%u k_chunk=%u s_up=%u s_dn=%u\n", sc, kc, s_up, s_dn);

        if (!hmx_plan_fused_relu2_mlp_vtcm(3072u, 12288u, 2u, g_hmx.vtcm_bytes, &kc, &s_up, &s_dn, &sc)
            || sc != 0u || kc != 6144u || s_up < 4u || s_dn < 4u) {
            fprintf(stderr, "FAIL: Dory2 4B fused ReLU2 B=64 plan unexpected: kc=%u s_up=%u s_dn=%u sc=%u\n", kc, s_up, s_dn, sc);
            return 82;
        }
        printf("FUSED_RELU2_PLAN Dory2-4B (3072x12288 B=64): single_chunk=%u k_chunk=%u s_up=%u s_dn=%u\n", sc, kc, s_up, s_dn);

        if (!hmx_plan_fused_relu2_mlp_vtcm(256u, 512u, 4u, g_hmx.vtcm_bytes, &kc, &s_up, &s_dn, &sc)
            || sc != 1u || kc != 512u || s_up < 4u || s_dn < 4u) {
            fprintf(stderr, "FAIL: Dory2 tiny fused ReLU2 B=128 plan unexpected: kc=%u s_up=%u s_dn=%u sc=%u\n", kc, s_up, s_dn, sc);
            return 83;
        }
        printf("FUSED_RELU2_PLAN Dory2-tiny (256x512 B=128): single_chunk=%u k_chunk=%u s_up=%u s_dn=%u\n", sc, kc, s_up, s_dn);
    }

    uint64_t rng = 0xD0212026CAFEBABEULL;
    struct {
        const char *name;
        uint32_t rows;
        uint32_t cols;
        uint32_t batch;
        uint32_t striped;
        uint32_t expect_k_chunks;
    } dory2_cases[] = {
        { "ad_down",      256u,  3072u, 128u, 0u, 1u },
        { "ad_up",        512u,   256u, 128u, 0u, 1u },
        { "proj_3072",    256u,  3072u,  65u, 0u, 1u },
        { "proj_3072_s",  256u,  3072u,  65u, 1u, 1u },
        { "dory2_3072_s", 256u,  3072u, 128u, 1u, 1u },
        { "ffn_dn_p",      64u, 12288u, 128u, 0u, 2u },
        { "ffn_dn_s",      64u, 12288u, 128u, 1u, 2u },
    };
    for (uint32_t ci = 0u; ci < (uint32_t)(sizeof(dory2_cases) / sizeof(dory2_cases[0])); ci++) {
        uint32_t rows = dory2_cases[ci].rows;
        uint32_t cols = dory2_cases[ci].cols;
        uint32_t batch = dory2_cases[ci].batch;
        uint32_t striped = dory2_cases[ci].striped;
        size_t q_bytes = align_up_sz((size_t)rows * (cols >> 1), 128u);
        size_t sc_bytes = align_up_sz((size_t)rows * (cols >> 5) * 2u, 128u);
        uint8_t *mat_plain = (uint8_t *)xalloc_aligned(128u, q_bytes + sc_bytes);
        uint8_t *mat_use   = (uint8_t *)xalloc_aligned(128u, q_bytes + sc_bytes);
        uint16_t *sc_plain = (uint16_t *)(mat_plain + q_bytes);
        fill_q4_matrix(mat_plain, sc_plain, rows, cols, &rng, 0.03f);
        memcpy(mat_use, mat_plain, q_bytes + sc_bytes);
        if (striped) stripe_q4_rows(mat_plain, mat_use, rows, cols);

        float *x = (float *)xalloc_aligned(128u, (size_t)batch * cols * sizeof(float));
        for (size_t i = 0u; i < (size_t)batch * cols; i++) x[i] = rng_f32(&rng, 1.2f);
        float *y_got = (float *)xalloc_aligned(128u, (size_t)batch * rows * sizeof(float));
        float *y_ref = (float *)xalloc_aligned(128u, (size_t)batch * rows * sizeof(float));
        q4_gemm_f64_ref(mat_plain, sc_plain, x, rows, cols, batch, y_ref);

        uint32_t na = (batch + 31u) >> 5;
        uint32_t k_chunk = 0u, n_slots = 0u;
        hmx_plan_vtcm(cols, na, g_hmx.vtcm_bytes, &k_chunk, &n_slots);
        uint32_t k_chunks = (cols + k_chunk - 1u) / k_chunk;
        if (k_chunks < dory2_cases[ci].expect_k_chunks) {
            fprintf(stderr, "FAIL: Dory2 shape %s expected >= %u K-chunks, got %u\n",
                dory2_cases[ci].name, dory2_cases[ci].expect_k_chunks, k_chunks);
            return 84;
        }
        hmx_prepare_act_f32(x, batch, cols);
        int ran = dispatch_q4_hmx_gemm_b(mat_use, (const uint16_t *)(mat_use + q_bytes), rows, cols, batch, y_got, striped);
        if (!ran) {
            fprintf(stderr, "FAIL: Dory2 shape %s dispatch_q4_hmx_gemm_b failed\n", dory2_cases[ci].name);
            return 85;
        }
        double mad = 0.0, rms = 0.0;
        compute_diff_stats(y_got, y_ref, (size_t)batch * rows, &mad, &rms);
        printf("DORY2_HMX_SHAPE %-10s [%ux%u B=%u %s k_chunks=%u]: relRMS=%.6f\n",
            dory2_cases[ci].name, rows, cols, batch, striped ? "stripe" : "plain", k_chunks, rms);
        if (!(rms < 2.0e-3)) {
            fprintf(stderr, "FAIL: Dory2 shape %s relRMS=%.6f >= 2e-3\n", dory2_cases[ci].name, rms);
            return 86;
        }
        free(mat_plain); free(mat_use); free(x); free(y_got); free(y_ref);
    }

    {
        const uint32_t rows = 64u, cols = 3072u, batch = 128u;
        size_t q_bytes = (size_t)rows * (cols >> 1);
        size_t sc_bytes = (size_t)rows * (cols >> 5) * sizeof(uint16_t);
        uint8_t *qp = (uint8_t *)xalloc_aligned(128u, q_bytes);
        uint8_t *qs = (uint8_t *)xalloc_aligned(128u, q_bytes);
        uint16_t *sc = (uint16_t *)xalloc_aligned(128u, sc_bytes);
        fill_q4_matrix(qp, sc, rows, cols, &rng, 0.03f);
        stripe_q4_rows(qp, qs, rows, cols);

        size_t tile_bytes = (size_t)(cols >> 5) * HMX_TILE_BYTES;
        uint8_t *tp = (uint8_t *)xalloc_aligned(128u, tile_bytes);
        uint8_t *ts = (uint8_t *)xalloc_aligned(128u, tile_bytes);
        hmx_expand_q4_32rows_kchunk(tp, qp, sc, 0u, cols, 0u, cols, 0u, &g_hmx_thr_scratch[0]);
        hmx_expand_q4_32rows_kchunk(ts, qs, sc, 0u, cols, 0u, cols, 1u, &g_hmx_thr_scratch[0]);
        if (memcmp(tp, ts, tile_bytes) != 0) {
            fprintf(stderr, "FAIL: HMX expand cols=3072 full striped != plain\n");
            return 96;
        }
        for (uint32_t k0 = 0u; k0 < cols; k0 += 1024u) {
            size_t sub_bytes = (size_t)(1024u >> 5) * HMX_TILE_BYTES;
            hmx_expand_q4_32rows_kchunk(tp, qp, sc, 32u, cols, k0, 1024u, 0u, &g_hmx_thr_scratch[0]);
            hmx_expand_q4_32rows_kchunk(ts, qs, sc, 32u, cols, k0, 1024u, 1u, &g_hmx_thr_scratch[0]);
            if (memcmp(tp, ts, sub_bytes) != 0) {
                fprintf(stderr, "FAIL: HMX expand cols=3072 k0=%u k_len=1024 striped != plain\n", k0);
                return 97;
            }
        }

        float *x = (float *)xalloc_aligned(128u, (size_t)batch * cols * sizeof(float));
        for (size_t i = 0u; i < (size_t)batch * cols; i++) x[i] = rng_f32(&rng, 1.3f);
        float *yp = (float *)xalloc_aligned(128u, (size_t)batch * rows * sizeof(float));
        float *ys = (float *)xalloc_aligned(128u, (size_t)batch * rows * sizeof(float));
        hmx_prepare_act_f32(x, batch, cols);
        if (!dispatch_q4_hmx_gemm_b(qp, sc, rows, cols, batch, yp, 0u)
            || !dispatch_q4_hmx_gemm_b(qs, sc, rows, cols, batch, ys, 1u)) {
            fprintf(stderr, "FAIL: HMX GEMM cols=3072 striped vs plain dispatch failed\n");
            return 98;
        }
        if (memcmp(yp, ys, (size_t)batch * rows * sizeof(float)) != 0) {
            fprintf(stderr, "FAIL: HMX GEMM cols=3072 striped != plain\n");
            return 99;
        }
        printf("DORY2_HMX_STRIPE_3072 expand(full + 3x1024) & GEMM(64x3072 B=128): 0-bit exact (striped == plain)\n");
        free(qp); free(qs); free(sc); free(tp); free(ts); free(x); free(yp); free(ys);
    }

    const uint32_t hs = 512u, inter = 1024u;
    size_t u_q_b = (size_t)inter * (hs >> 1);
    size_t u_s_b = (size_t)inter * (hs >> 5) * 2u;
    size_t d_q_b = (size_t)hs * (inter >> 1);
    size_t d_s_b = (size_t)hs * (inter >> 5) * 2u;
    uint8_t *u_plain = (uint8_t *)xalloc_aligned(128u, u_q_b);
    uint8_t *u_st    = (uint8_t *)xalloc_aligned(128u, u_q_b);
    uint16_t *u_sc   = (uint16_t *)xalloc_aligned(128u, u_s_b);
    uint8_t *d_plain = (uint8_t *)xalloc_aligned(128u, d_q_b);
    uint8_t *d_st    = (uint8_t *)xalloc_aligned(128u, d_q_b);
    uint16_t *d_sc   = (uint16_t *)xalloc_aligned(128u, d_s_b);
    fill_q4_matrix_ex(u_plain, u_sc, inter, hs, &rng, 0.04f, 1u);
    fill_q4_matrix_ex(d_plain, d_sc, hs, inter, &rng, 0.04f, 1u);
    stripe_q4_rows(u_plain, u_st, inter, hs);
    stripe_q4_rows(d_plain, d_st, hs, inter);

    const uint32_t batches[] = { 16u, 17u, 64u, 127u, 128u };
    for (uint32_t bi = 0u; bi < (uint32_t)(sizeof(batches) / sizeof(batches[0])); bi++) {
        uint32_t B = batches[bi];
        uint32_t striped = (bi & 1u);
        const uint8_t *uq = striped ? u_st : u_plain;
        const uint8_t *dq = striped ? d_st : d_plain;

        float *x = (float *)xalloc_aligned(128u, (size_t)B * hs * sizeof(float));
        for (uint32_t t = 0u; t < B; t++) {
            float *xr = x + (size_t)t * hs;
            if (t == 0u) {
                for (uint32_t c = 0u; c < hs; c++) xr[c] = 0.0f;
            } else if (t == 1u) {
                for (uint32_t c = 0u; c < hs; c++) xr[c] = rng_f32(&rng, 1e-4f);
            } else if (t == 2u) {
                for (uint32_t c = 0u; c < hs; c++) xr[c] = rng_f32(&rng, 250.0f);
            } else if (t == 3u) {
                for (uint32_t c = 0u; c < hs; c++) xr[c] = (c < 256u) ? rng_f32(&rng, 1e-3f) : rng_f32(&rng, 80.0f);
            } else {
                float amp = (t % 3u == 0u) ? 2.5f : ((t % 3u == 1u) ? 0.3f : 1.0f);
                for (uint32_t c = 0u; c < hs; c++) xr[c] = rng_f32(&rng, amp);
            }
        }
        float *y_fused = (float *)xalloc_aligned(128u, (size_t)B * hs * sizeof(float));
        float *y_hvx   = (float *)xalloc_aligned(128u, (size_t)B * hs * sizeof(float));
        float *y_f64   = (float *)xalloc_aligned(128u, (size_t)B * hs * sizeof(float));
        run_f64_relu2_mlp_ref(x, u_plain, u_sc, d_plain, d_sc, hs, inter, B, y_f64);
        run_hvx_relu2_mlp_ref(x, uq, u_sc, striped, dq, d_sc, striped, hs, inter, B, y_hvx);

        uint64_t t_up = 0, t_act = 0, t_dn = 0;
        int ok = dispatch_q4_hmx_fused_relu2_mlp_b(
            x, uq, u_sc, striped, dq, d_sc, striped, hs, inter, B, y_fused, &t_up, &t_act, &t_dn
        );
        if (!ok) {
            fprintf(stderr, "FAIL: fused ReLU2 MLP B=%u returned 0\n", B);
            return 87;
        }
        for (uint32_t c = 0u; c < hs; c++) {
            if (y_fused[c] != 0.0f) {
                fprintf(stderr, "FAIL: fused ReLU2 MLP B=%u zero row c=%u got %g\n", B, c, y_fused[c]);
                return 88;
            }
        }
        double r_tiny = 0.0, r_huge = 0.0, r_mix = 0.0, r_norm = 0.0, r_hvx = 0.0, dummy = 0.0;
        compute_diff_stats(y_fused + 1u * hs, y_f64 + 1u * hs, hs, &dummy, &r_tiny);
        compute_diff_stats(y_fused + 2u * hs, y_f64 + 2u * hs, hs, &dummy, &r_huge);
        compute_diff_stats(y_fused + 3u * hs, y_f64 + 3u * hs, hs, &dummy, &r_mix);
        compute_diff_stats(y_fused + 4u * hs, y_f64 + 4u * hs, (size_t)(B - 4u) * hs, &dummy, &r_norm);
        compute_diff_stats(y_hvx   + 4u * hs, y_f64 + 4u * hs, (size_t)(B - 4u) * hs, &dummy, &r_hvx);
        for (size_t i = 0u; i < (size_t)B * hs; i++) {
            if (!isfinite(y_fused[i])) {
                fprintf(stderr, "FAIL: fused ReLU2 MLP B=%u non-finite at %zu\n", B, i);
                return 89;
            }
        }
        printf("FUSED_RELU2 B=%3u %-6s | vs f64 relRMS: tiny=%.2e huge=%.2e mix=%.2e norm=%.2e (HVX=%.2e)\n",
            B, striped ? "stripe" : "plain", r_tiny, r_huge, r_mix, r_norm, r_hvx);
        if (!(r_tiny < 5e-3 && r_huge < 5e-3 && r_mix < 5e-3 && r_norm < 5e-3)) {
            fprintf(stderr, "FAIL: fused ReLU2 MLP B=%u accuracy exceeded 5e-3\n", B);
            return 90;
        }
        free(x); free(y_fused); free(y_hvx); free(y_f64);
    }

    {
        uint32_t m_inter = 2048u, m_B = 64u;
        size_t m_u_q = (size_t)m_inter * (hs >> 1);
        size_t m_u_s = (size_t)m_inter * (hs >> 5) * 2u;
        size_t m_d_q = (size_t)hs * (m_inter >> 1);
        size_t m_d_s = (size_t)hs * (m_inter >> 5) * 2u;
        uint8_t *mu_p = (uint8_t *)xalloc_aligned(128u, m_u_q);
        uint8_t *mu_s = (uint8_t *)xalloc_aligned(128u, m_u_q);
        uint16_t *mu_sc = (uint16_t *)xalloc_aligned(128u, m_u_s);
        uint8_t *md_p = (uint8_t *)xalloc_aligned(128u, m_d_q);
        uint8_t *md_s = (uint8_t *)xalloc_aligned(128u, m_d_q);
        uint16_t *md_sc = (uint16_t *)xalloc_aligned(128u, m_d_s);
        fill_q4_matrix_ex(mu_p, mu_sc, m_inter, hs, &rng, 0.03f, 1u);
        fill_q4_matrix_ex(md_p, md_sc, hs, m_inter, &rng, 0.03f, 1u);
        stripe_q4_rows(mu_p, mu_s, m_inter, hs);
        stripe_q4_rows(md_p, md_s, hs, m_inter);

        float *mx = (float *)xalloc_aligned(128u, (size_t)m_B * hs * 4u);
        for (size_t i = 0u; i < (size_t)m_B * hs; i++) mx[i] = rng_f32(&rng, 1.5f);
        float *my_fused = (float *)xalloc_aligned(128u, (size_t)m_B * hs * 4u);
        float *my_f64   = (float *)xalloc_aligned(128u, (size_t)m_B * hs * 4u);
        run_f64_relu2_mlp_ref(mx, mu_p, mu_sc, md_p, md_sc, hs, m_inter, m_B, my_f64);

        uint32_t saved_vtcm = g_hmx.vtcm_bytes;
        g_hmx.vtcm_bytes = 250u * HMX_TILE_BYTES;
        uint32_t kc = 0u, s_up = 0u, s_dn = 0u, sc = 0u;
        int plan_ok = hmx_plan_fused_relu2_mlp_vtcm(hs, m_inter, 2u, g_hmx.vtcm_bytes, &kc, &s_up, &s_dn, &sc);
        if (!plan_ok || sc != 0u || kc != 1024u) {
            g_hmx.vtcm_bytes = saved_vtcm;
            fprintf(stderr, "FAIL: multi-K-chunk ReLU2 plan failed: ok=%d sc=%u kc=%u\n", plan_ok, sc, kc);
            return 91;
        }
        uint64_t t_up = 0, t_act = 0, t_dn = 0;
        int ran = dispatch_q4_hmx_fused_relu2_mlp_b(
            mx, mu_s, mu_sc, 1u, md_s, md_sc, 1u, hs, m_inter, m_B, my_fused, &t_up, &t_act, &t_dn
        );
        g_hmx.vtcm_bytes = saved_vtcm;
        if (!ran) {
            fprintf(stderr, "FAIL: multi-K-chunk fused ReLU2 MLP returned 0\n");
            return 92;
        }
        double mad = 0.0, rms = 0.0;
        compute_diff_stats(my_fused, my_f64, (size_t)m_B * hs, &mad, &rms);
        printf("FUSED_RELU2 MULTI_K_CHUNK (512x2048 B=64 stripe kc=1024 s_up=%u s_dn=%u): relRMS=%.2e\n",
            s_up, s_dn, rms);
        if (!(rms < 5e-3)) {
            fprintf(stderr, "FAIL: multi-K-chunk fused ReLU2 relRMS=%.6f >= 5e-3\n", rms);
            return 93;
        }
        free(mu_p); free(mu_s); free(mu_sc);
        free(md_p); free(md_s); free(md_sc);
        free(mx); free(my_fused); free(my_f64);
    }

    {
        uint32_t B = 64u;
        float *x = (float *)xalloc_aligned(128u, (size_t)B * hs * 4u);
        for (size_t i = 0u; i < (size_t)B * hs; i++) x[i] = rng_f32(&rng, 1.1f);
        float *y_hvx = (float *)xalloc_aligned(128u, (size_t)B * hs * 4u);
        float *y_fb  = (float *)xalloc_aligned(128u, (size_t)B * hs * 4u);
        run_hvx_relu2_mlp_ref(x, u_st, u_sc, 1u, d_st, d_sc, 1u, hs, inter, B, y_hvx);

        uint64_t t_up = 0, t_act = 0, t_dn = 0;
        g_hmx_sim_fail_after = 1;
        int ran = dispatch_q4_hmx_fused_relu2_mlp_b(
            x, u_st, u_sc, 1u, d_st, d_sc, 1u, hs, inter, B, y_fb, &t_up, &t_act, &t_dn
        );
        if (ran != 0 || hmx_is_ready()) {
            fprintf(stderr, "FAIL: forced ReLU2 failure between up and down did not abort & disable HMX (ran=%d ok=%d)\n",
                ran, hmx_is_ready());
            return 94;
        }
        run_hvx_relu2_mlp_ref(x, u_st, u_sc, 1u, d_st, d_sc, 1u, hs, inter, B, y_fb);
        if (memcmp(y_fb, y_hvx, (size_t)B * hs * sizeof(float)) != 0) {
            fprintf(stderr, "FAIL: HVX redo after ReLU2 failure was not 0-bit exact\n");
            return 95;
        }
        printf("FUSED_RELU2 forced-fail-between-up-and-down: aborted cleanly (hmx_ok=0), HVX redo 0-bit exact\n");
        free(x); free(y_hvx); free(y_fb);
    }

    free(u_plain); free(u_st); free(u_sc);
    free(d_plain); free(d_st); free(d_sc);
    return 0;
}

int main(void) {
    int rc = test_hmx_attn_f16_scale_all65536();
    if (rc != 0) return rc;
    rc = test_hmx_driver_shapes();
    if (rc != 0) return rc;
    rc = test_hmx_fused_mlp();
    if (rc != 0) return rc;
    rc = test_hmx_dory2_shapes_and_relu2_mlp();
    if (rc != 0) return rc;
    rc = test_hmx_attention_standalone();
    if (rc != 0) return rc;
    rc = test_gemma4_slab_prefill();
    if (rc != 0) return rc;
    printf("PASS: hmx_host_sim_verify (all-65536 f16 scale + driver + fused MLP + Dory2 shapes & fused ReLU2 + HMX attention + Gemma4 B=128 vs B=32 + B=4 guard + failures)\n");
    return 0;
}
