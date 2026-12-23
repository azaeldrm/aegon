// ============================================================================
// Host-emulated Verification Driver for the FP16 HMX Ring/K-chunk Driver
// and Gemma 4 Prefill Wiring (`run_gemma4_slab_batch_hmx_body`, Method 13).
//
// Compiles the production `dsp/aegon_dsp/aegon_dsp_skel.c` with
// `-DAEGON_HMX_HOST_SIM=1 -pthread` so:
//   1. The real 4-thread HMX ring pipeline (`run_hmx_q4_gemm_b_slice`),
//      K-chunk split, plain & striped Q4_G32 expansion, and B=33/64/100/128
//      run concurrently on host pthreads with a test-only scalar FP16 tile
//      multiply model and are verified against an f64 reference.
//   2. A synthetic 2-layer Gemma 4 slab (sliding + full, PLE enabled, plain +
//      striped Q4_G32, sliding KV ring capacity = sw + 32 = 64 < 128!) runs at
//      B=128 on HMX and is compared against HVX B=32 (4 chunks of 32).
//   3. B=4 never uses HMX even when HMX is on (0-bit exact vs HMX-off).
//   4. Forced mid-slab HMX failure disables HMX for the session, redoes the
//      aborted matmul on HVX in sub-batches of 32 from f32, and finishes
//      the slab cleanly.
// ============================================================================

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

// ============================================================================
// Test 1: HMX ring driver + K-chunk split + B={33,64,100,128} (plain & striped)
// ============================================================================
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
        // K-chunk split: cols=10240, B=128 (na=4) exceeds 3.5 MB HMX VTCM -> must split into >= 2 K-chunks!
        { 128u, 10240u, 128u, 0u, 2u },
        { 128u, 10240u, 128u, 1u, 2u },
        // Odd batch K-chunk split: cols=10240, B=100 (na=4)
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

// ============================================================================
// Test 2 & 3: Synthetic Gemma 4 Slab (HMX B=128 vs HVX B=32, B=4 guard, forced mid-slab failure)
// ============================================================================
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
    const float *ple_all, // [num_layers][total_b][ple_dim]
    uint32_t total_b,
    const float *h_in_all, float *h_out_all,
    uint8_t *kv_buf, size_t kv_bytes,
    uint64_t stats[13]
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
    memset(stats, 0, 13u * sizeof(uint64_t));
    remote_arg pra[7];
    pra[0].buf.pv = slab;                                          pra[0].buf.nLen = (uint32_t)slab_bytes;
    pra[1].buf.pv = sd;                                            pra[1].buf.nLen = (uint32_t)sizeof(slab_desc_t);
    pra[2].buf.pv = aux;                                           pra[2].buf.nLen = (uint32_t)(aux_f32 * 4u);
    pra[3].buf.pv = (void *)(h_in_all + (size_t)pos0 * hs);        pra[3].buf.nLen = batch * hs * 4u;
    pra[4].buf.pv = (void *)(h_out_all + (size_t)pos0 * hs);       pra[4].buf.nLen = batch * hs * 4u;
    pra[5].buf.pv = kv_buf;                                        pra[5].buf.nLen = (uint32_t)kv_bytes;
    pra[6].buf.pv = stats;                                         pra[6].buf.nLen = 13u * sizeof(uint64_t);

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
    const uint32_t q_dim = n_heads * hd;   // 512
    const uint32_t kv_dim = n_kv * hd;     // 128
    const uint32_t ple_dim = 256u;
    const uint32_t total_b = 128u;
    const uint32_t sw = 32u;
    const uint32_t sw_cap = sw + 32u;      // 64 (< 128: directly stresses the sliding-window KV ring!)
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
        uint32_t striped = (li == 1u) ? 1u : 0u; // Layer 0 plain Q4, Layer 1 striped Q4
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
        // Real Gemma 4 striping rule: matrices with cols >= 512 may be striped; ple_proj (cols=256) stays plain.
        L->mat_dtypes = striped ? (0x0ffu << MAT_STRIPE_BIT_BASE) : 0u;
        L->had_log2_pack = 0u;

        L->in_norm_off        = (uint32_t)slab_alloc_norm(slab, &cursor, hs, &rng);
        L->post_attn_norm_off = (uint32_t)slab_alloc_norm(slab, &cursor, hs, &rng);
        L->pre_ffn_norm_off   = (uint32_t)slab_alloc_norm(slab, &cursor, hs, &rng);
        L->post_ffn_norm_off  = (uint32_t)slab_alloc_norm(slab, &cursor, hs, &rng);
        L->post_ple_norm_off  = (uint32_t)slab_alloc_norm(slab, &cursor, hs, &rng);
        // Gemma 4 uses attn_scale = 1.0 with learned q_norm/k_norm (~hd^-0.25 so q.k has O(1) variance).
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
    uint64_t stats[13] = {0};

    // 2a. HVX baseline (HMX off): 4 chunks of B=32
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
    // Also record B=4 HMX-off reference
    memset(kv_buf, 0, kv_bytes);
    if (run_slab_chunk(slab, slab_bytes, &sd, 0u, 4u, cos_s, sin_s, cos_f, sin_f, ple_all, total_b, h_in, h_b4_off, kv_buf, kv_bytes, stats) != 0) {
        return 13;
    }

    // 2b. HMX on: 1 chunk of B=128 (stresses sliding KV ring cap=64 < 128!)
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
        if (!(rel_rms < 3.0e-2)) {
            fprintf(stderr, "FAIL: overall GEMMA4 HMX B=128 vs HVX B=32 rel_rms=%.6f >= 3e-2\n", rel_rms);
            return 18;
        }
    }

    // 2c. B=4 with HMX on MUST NOT use HMX and MUST be 0-bit identical to HMX-off!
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

    // 2d. Forced mid-slab HMX failure (abort on 6th matmul -> Layer 0 `up` mid-ring!)
    memset(kv_buf, 0, kv_bytes);
    g_hmx_sim_fail_after = 5;
    {
        int rc = run_slab_chunk(slab, slab_bytes, &sd, 0u, 128u, cos_s, sin_s, cos_f, sin_f, ple_all, total_b, h_in, h_fail_b128, kv_buf, kv_bytes, stats);
        if (rc != 0) {
            fprintf(stderr, "FAIL: forced mid-slab failure returned rc=%d\n", rc);
            return 21;
        }
        if (stats[11] != 5ULL || stats[12] != 1ULL) {
            fprintf(stderr, "FAIL: forced mid-slab failure expected ran=5 fb=1, got ran=%llu fb=%llu\n",
                (unsigned long long)stats[11], (unsigned long long)stats[12]);
            return 22;
        }
        if (hmx_is_ready()) {
            fprintf(stderr, "FAIL: HMX must stay off for the session after mid-slab failure\n");
            return 23;
        }
        double max_abs = 0.0, rel_rms = 0.0;
        compute_diff_stats(h_fail_b128, h_hvx_b32, (size_t)total_b * hs, &max_abs, &rel_rms);
        printf("GEMMA4_SLAB FORCED_MID_SLAB_FAIL (after 5): max_abs=%.6f rel_rms=%.6f hmx_ran=%llu hmx_fb=%llu hmx_ok=%d\n",
            max_abs, rel_rms, (unsigned long long)stats[11], (unsigned long long)stats[12], hmx_is_ready());
        if (!(rel_rms < 3.0e-2)) {
            fprintf(stderr, "FAIL: forced mid-slab failure output drifted: rel_rms=%.6f\n", rel_rms);
            return 24;
        }
    }

    // Subsequent slab call after mid-slab failure must stay on HVX (0 HMX matmuls, 0 fallbacks) and match HVX B=32 closely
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

    free(slab);
    free(cos_s); free(sin_s); free(cos_f); free(sin_f);
    free(h_in); free(ple_all);
    free(h_hvx_b32); free(h_hmx_b128); free(h_fail_b128); free(h_after_off);
    free(h_b4_off); free(h_b4_on); free(kv_buf);
    return 0;
}

int main(void) {
    int rc = test_hmx_driver_shapes();
    if (rc != 0) return rc;
    rc = test_gemma4_slab_prefill();
    if (rc != 0) return rc;
    printf("PASS: hmx_host_sim_verify (driver + K-chunk + Gemma4 B=128 vs B=32 + B=4 guard + mid-slab failure)\n");
    return 0;
}
