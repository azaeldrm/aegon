use std::path::PathBuf;
use std::process::Command;

const C_SRC: &str = r##"
#define _GNU_SOURCE
#define AEGON_HMX_HOST_SIM 1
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

static uint64_t g_rng = 0x9e3779b97f4a7c15ULL;

static uint64_t rng_next(void) {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return x * 2685821657736338717ULL;
}

static float rng_f32(float lo, float hi) {
    uint32_t r = (uint32_t)(rng_next() >> 40);
    return lo + (hi - lo) * ((float)r * (1.0f / 16777216.0f));
}

static void fill_f32(float *p, size_t n, float lo, float hi) {
    for (size_t i = 0; i < n; i++) p[i] = rng_f32(lo, hi);
}

static void fill_q4(uint8_t *qs, uint16_t *sc, uint32_t rows, uint32_t cols, float lo, float hi) {
    size_t qb = (size_t)rows * (cols >> 1);
    size_t sn = (size_t)rows * (cols >> 5);
    for (size_t i = 0; i < qb; i++) qs[i] = (uint8_t)(rng_next() & 0xffu);
    for (size_t i = 0; i < sn; i++) sc[i] = f32_to_f16_bits(rng_f32(lo, hi));
}

static void *xalloc_low32(size_t bytes) {
    size_t sz = (bytes + 4095u) & ~(size_t)4095u;
    if (sz == 0u) sz = 4096u;
    void *p = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0);
    if (p == MAP_FAILED) {
        fprintf(stderr, "mmap failed %zu\n", sz);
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

static size_t align128(size_t x) {
    return (x + 127u) & ~(size_t)127u;
}

static void dsp_init_hmx(uint32_t hmx_enable) {
    uint32_t in_p[4] = { 4u, 8u * 1024u * 1024u, 0u, hmx_enable };
    uint64_t out_p[6];
    memset(out_p, 0, sizeof(out_p));
    remote_arg pra[2];
    pra[0].buf.pv = in_p; pra[0].buf.nLen = sizeof(in_p);
    pra[1].buf.pv = out_p; pra[1].buf.nLen = sizeof(out_p);
    int rc = aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(2u, 1u, 1u), pra);
    if (rc != 0) {
        fprintf(stderr, "op_init failed rc=%d\n", rc);
        exit(2);
    }
}

static float max_abs_diff(const float *a, const float *b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (isnan(d) || isinf(d)) return 1e30f;
        if (d > mx) mx = d;
    }
    return mx;
}

static float max_rel_err(const float *a, const float *b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (isnan(d) || isinf(d)) return 1e30f;
        float denom = fabsf(b[i]);
        if (denom < 1.0f) denom = 1.0f;
        float r = d / denom;
        if (r > mx) mx = r;
    }
    return mx;
}

static void check_tail_gemm_f32(void) {
    const uint32_t rows = 4u, cols = 8192u, batch = 128u;
    size_t qb = (size_t)rows * (cols >> 1);
    size_t sb = (size_t)rows * (cols >> 5) * 2u;
    uint8_t *qs = (uint8_t *)xalloc_low32(qb);
    uint16_t *sc = (uint16_t *)xalloc_low32(sb);
    float *x = (float *)xalloc_low32((size_t)batch * cols * 4u);
    float *out_f32 = (float *)xalloc_low32((size_t)batch * rows * 4u);
    float *out_q4 = (float *)xalloc_low32((size_t)batch * rows * 4u);
    float *ref = (float *)calloc((size_t)batch * rows, sizeof(float));
    fill_q4(qs, sc, rows, cols, 0.002f, 0.02f);
    fill_f32(x, (size_t)batch * cols, -1.0f, 1.0f);

    q4p_dispatch_q4_f32_tail_gemm_b(qs, sc, x, rows, cols, batch, out_f32);
    q4p_hvx_mat_gemm_b_chunked(MAT_DTYPE_Q4_G32, 0u, 0u, qs, NULL, sc, x, rows, cols, batch, out_q4);

    uint32_t ng = cols >> 5;
    for (uint32_t t = 0u; t < batch; t++) {
        for (uint32_t r = 0u; r < rows; r++) {
            float acc = 0.0f;
            const uint8_t *qr = qs + (size_t)r * (cols >> 1);
            const uint16_t *sr = sc + (size_t)r * ng;
            const float *xt = x + (size_t)t * cols;
            for (uint32_t g = 0u; g < ng; g++) {
                float s = f16_bits_to_f32(sr[g]);
                const uint8_t *qb_g = qr + ((size_t)g << 4);
                const float *xg = xt + ((size_t)g << 5);
                for (uint32_t i = 0u; i < 16u; i++) {
                    uint8_t b = qb_g[i];
                    acc += (float)((int32_t)(b & 0x0fu) - 8) * s * xg[i];
                    acc += (float)((int32_t)(b >> 4) - 8) * s * xg[16u + i];
                }
            }
            ref[(size_t)t * rows + r] = acc;
        }
    }

    float d_ref = max_abs_diff(out_f32, ref, (size_t)batch * rows);
    float d_q4 = max_rel_err(out_f32, out_q4, (size_t)batch * rows);
    if (d_ref > 5e-4f || d_q4 > 0.04f) {
        fprintf(stderr, "FAIL tail_gemm_f32: d_ref=%g d_q4=%g\n", d_ref, d_q4);
        exit(1);
    }
    printf("PASS tail_gemm_f32 (d_ref=%.6f d_q4_rel=%.5f)\n", d_ref, d_q4);

    xfree_low32(qs, qb);
    xfree_low32(sc, sb);
    xfree_low32(x, (size_t)batch * cols * 4u);
    xfree_low32(out_f32, (size_t)batch * rows * 4u);
    xfree_low32(out_q4, (size_t)batch * rows * 4u);
    free(ref);
}

static void check_conv_silu_inplace(void) {
    const uint32_t qkv_dim = 8192u, inner = 4096u, stride = qkv_dim + inner, batch = 128u;
    float *w = (float *)xalloc_low32((size_t)qkv_dim * 4u * 4u);
    float *hist_a = (float *)xalloc_low32((size_t)3u * qkv_dim * 4u);
    float *hist_b = (float *)xalloc_low32((size_t)3u * qkv_dim * 4u);
    float *buf_a = (float *)xalloc_low32((size_t)batch * stride * 4u);
    float *buf_b = (float *)xalloc_low32((size_t)batch * qkv_dim * 4u);
    float *z_orig = (float *)calloc((size_t)batch * inner, sizeof(float));
    fill_f32(w, (size_t)qkv_dim * 4u, -0.5f, 0.5f);
    fill_f32(hist_a, (size_t)3u * qkv_dim, -1.0f, 1.0f);
    memcpy(hist_b, hist_a, (size_t)3u * qkv_dim * 4u);
    fill_f32(buf_a, (size_t)batch * stride, -1.0f, 1.0f);
    for (uint32_t t = 0u; t < batch; t++) {
        memcpy(buf_b + (size_t)t * qkv_dim, buf_a + (size_t)t * stride, qkv_dim * 4u);
        memcpy(z_orig + (size_t)t * inner, buf_a + (size_t)t * stride + qkv_dim, inner * 4u);
    }

    g_ctx.job_kind = JOB_KIND_CONV_SILU_B;
    g_ctx.conv_job.conv_w = w;
    g_ctx.conv_job.conv_hist = hist_a;
    g_ctx.conv_job.conv_out = buf_a;
    g_ctx.conv_job.qkv_dim = qkv_dim;
    g_ctx.conv_job.qkv_stride = stride;
    g_ctx.conv_job.batch = batch;
    g_ctx.conv_job.snap_conv_base = NULL;
    g_ctx.conv_job.snap_conv_stride_f32 = 0u;
    dispatch_current_job();

    g_ctx.conv_job.conv_hist = hist_b;
    g_ctx.conv_job.conv_out = buf_b;
    g_ctx.conv_job.qkv_stride = 0u;
    dispatch_current_job();

    float d_qkv = 0.0f, d_z = 0.0f;
    for (uint32_t t = 0u; t < batch; t++) {
        float dq = max_abs_diff(buf_a + (size_t)t * stride, buf_b + (size_t)t * qkv_dim, qkv_dim);
        float dz = max_abs_diff(buf_a + (size_t)t * stride + qkv_dim, z_orig + (size_t)t * inner, inner);
        if (dq > d_qkv) d_qkv = dq;
        if (dz > d_z) d_z = dz;
    }
    float d_hist = max_abs_diff(hist_a, hist_b, (size_t)3u * qkv_dim);
    if (d_qkv > 1e-6f || d_z != 0.0f || d_hist > 1e-6f) {
        fprintf(stderr, "FAIL conv_silu_inplace: d_qkv=%g d_z=%g d_hist=%g\n", d_qkv, d_z, d_hist);
        exit(1);
    }
    printf("PASS conv_silu_inplace (d_qkv=%.8f d_z=%.8f d_hist=%.8f)\n", d_qkv, d_z, d_hist);

    xfree_low32(w, (size_t)qkv_dim * 4u * 4u);
    xfree_low32(hist_a, (size_t)3u * qkv_dim * 4u);
    xfree_low32(hist_b, (size_t)3u * qkv_dim * 4u);
    xfree_low32(buf_a, (size_t)batch * stride * 4u);
    xfree_low32(buf_b, (size_t)batch * qkv_dim * 4u);
    free(z_orig);
}

static void check_parallel_elem_ops(void) {
    const uint32_t hs = 2048u, hc = 4u, lr = 256u, batch = 128u, hc_hs = hc * hs;
    const float eps = 1e-6f;
    const float inv_hc = 1.0f / (float)hc;
    float *h = (float *)xalloc_low32((size_t)batch * hc_hs * 4u);
    float *nw = (float *)xalloc_low32((size_t)hc_hs * 4u);
    float *hn = (float *)xalloc_low32((size_t)batch * hc_hs * 4u);
    float *hn_ref = (float *)xalloc_low32((size_t)batch * hc_hs * 4u);
    float *up = (float *)xalloc_low32((size_t)batch * hc_hs * 4u);
    float *mixed = (float *)xalloc_low32((size_t)batch * hs * 4u);
    float *mixed_ref = (float *)calloc((size_t)batch * hs, sizeof(float));
    float *down = (float *)xalloc_low32((size_t)batch * lr * 4u);
    float *tail = (float *)xalloc_low32((size_t)batch * hc * 4u);
    float *da = (float *)xalloc_low32((size_t)batch * lr * 4u);
    float *inj = (float *)xalloc_low32((size_t)batch * hc * 4u);
    float *sub = (float *)xalloc_low32((size_t)batch * hs * 4u);
    float *h_inj = (float *)xalloc_low32((size_t)batch * hc_hs * 4u);
    float *h_inj_ref = (float *)calloc((size_t)batch * hc_hs, sizeof(float));

    fill_f32(h, (size_t)batch * hc_hs, -1.0f, 1.0f);
    fill_f32(nw, hc_hs, 0.5f, 1.5f);
    fill_f32(up, (size_t)batch * hc_hs, -3.0f, 3.0f);
    fill_f32(down, (size_t)batch * lr, -4.0f, 4.0f);
    fill_f32(tail, (size_t)batch * hc, -4.0f, 4.0f);
    fill_f32(sub, (size_t)batch * hs, -1.0f, 1.0f);
    memcpy(h_inj, h, (size_t)batch * hc_hs * 4u);
    memcpy(h_inj_ref, h, (size_t)batch * hc_hs * 4u);

    q4p_dispatch_hc_norm_b(h, nw, hn, batch, hs, hc, eps);
    for (uint32_t t = 0u; t < batch; t++) {
        for (uint32_t s = 0u; s < hc; s++) {
            size_t o = ((size_t)t * hc + s) * hs;
            dsp_rmsnorm(h + o, nw + (size_t)s * hs, hs, eps, hn_ref + o);
        }
    }
    float d_norm = max_abs_diff(hn, hn_ref, (size_t)batch * hc_hs);

    q4p_dispatch_elem_b(Q4P_ELEM_HC_ACT_DOWN, down, tail, da, inj, NULL, batch, lr, hc, lr, 0u, inv_hc, 0.0f);
    float d_da = 0.0f, d_inj = 0.0f;
    for (uint32_t t = 0u; t < batch; t++) {
        for (uint32_t i = 0u; i < lr; i++) {
            float r = dsp_silu_fast(down[(size_t)t * lr + i] * inv_hc);
            float d = fabsf(da[(size_t)t * lr + i] - r);
            if (d > d_da) d_da = d;
        }
        for (uint32_t s = 0u; s < hc; s++) {
            float r = 2.0f * dsp_sigmoid_fast(tail[(size_t)t * hc + s] * inv_hc);
            float d = fabsf(inj[(size_t)t * hc + s] - r);
            if (d > d_inj) d_inj = d;
        }
    }

    uint32_t mix_batches[4] = { 1u, 3u, 4u, 128u };
    float d_mix = 0.0f;
    for (uint32_t bi = 0u; bi < 4u; bi++) {
        uint32_t mb = mix_batches[bi];
        dispatch_hc_sigmoid_mix_b(up, hn, mixed, hs, hc, mb, inv_hc);
        for (uint32_t t = 0u; t < mb; t++) {
            for (uint32_t i = 0u; i < hs; i++) {
                float acc = 0.0f;
                for (uint32_t s = 0u; s < hc; s++) {
                    size_t o = ((size_t)t * hc + s) * hs + i;
                    acc += (1.0f / (1.0f + expf(-up[o]))) * hn[o];
                }
                mixed_ref[(size_t)t * hs + i] = acc * inv_hc;
            }
        }
        float dm = max_abs_diff(mixed, mixed_ref, (size_t)mb * hs);
        if (dm > d_mix) d_mix = dm;
    }

    q4p_dispatch_elem_b(Q4P_ELEM_INJECT, sub, inj, h_inj, NULL, NULL, batch, hs, hc, 0u, 0u, 0.0f, 0.0f);
    for (uint32_t t = 0u; t < batch; t++) {
        for (uint32_t s = 0u; s < hc; s++) {
            float w = inj[(size_t)t * hc + s];
            for (uint32_t i = 0u; i < hs; i++) {
                h_inj_ref[((size_t)t * hc + s) * hs + i] += sub[(size_t)t * hs + i] * w;
            }
        }
    }
    float d_h_inj = max_abs_diff(h_inj, h_inj_ref, (size_t)batch * hc_hs);

    if (d_norm > 1e-6f || d_da > 1e-3f || d_inj > 1e-6f || d_mix > 1e-3f || d_h_inj > 1e-5f) {
        fprintf(stderr, "FAIL parallel_elem_ops: d_norm=%g d_da=%g d_inj=%g d_mix=%g d_h_inj=%g\n",
                d_norm, d_da, d_inj, d_mix, d_h_inj);
        exit(1);
    }

    const uint32_t n_exp = 256u, top_k = 8u;
    float *rl_a = (float *)xalloc_low32((size_t)batch * n_exp * 4u);
    float *rl_b = (float *)xalloc_low32((size_t)batch * n_exp * 4u);
    float *rbias = (float *)xalloc_low32((size_t)n_exp * 4u);
    qwen4_route_out_t *ro_a = (qwen4_route_out_t *)xalloc_low32((size_t)batch * sizeof(qwen4_route_out_t));
    qwen4_route_out_t *ro_b = (qwen4_route_out_t *)xalloc_low32((size_t)batch * sizeof(qwen4_route_out_t));
    fill_f32(rl_a, (size_t)batch * n_exp, -5.0f, 5.0f);
    memcpy(rl_b, rl_a, (size_t)batch * n_exp * 4u);
    fill_f32(rbias, n_exp, -0.5f, 0.5f);
    q4p_dispatch_elem_b(Q4P_ELEM_TOPK, NULL, rbias, rl_a, NULL, ro_a, batch, n_exp, top_k, 0u, 1u, 1.0f, 1e-20f);
    for (uint32_t t = 0u; t < batch; t++) {
        q4_route_select(rl_b + (size_t)t * n_exp, rbias, n_exp, top_k, 1u, 1.0f, 1e-20f, &ro_b[t]);
        if (memcmp(&ro_a[t], &ro_b[t], sizeof(qwen4_route_out_t)) != 0) {
            fprintf(stderr, "FAIL topk mismatch at t=%u\n", t);
            exit(1);
        }
    }

    float *sh_inp = (float *)xalloc_low32(hs * 4u);
    float *sh_sc = (float *)xalloc_low32(batch * 4u);
    float *sh_out = (float *)xalloc_low32((size_t)batch * hs * 4u);
    float *sh_ref = (float *)calloc((size_t)batch * hs, sizeof(float));
    fill_f32(sh_inp, hs, -0.5f, 0.5f);
    fill_f32(sh_out, (size_t)batch * hs, -1.0f, 1.0f);
    memcpy(sh_ref, sh_out, (size_t)batch * hs * 4u);
    q4p_dispatch_elem_b(Q4P_ELEM_SHEXP_GATE_DOT, mixed, sh_inp, sh_sc, NULL, NULL, batch, hs, 0u, 0u, 0u, 0.0f, 0.0f);
    float d_sh_sc = 0.0f;
    for (uint32_t t = 0u; t < batch; t++) {
        float acc = 0.0f;
        for (uint32_t i = 0u; i < hs; i++) acc += mixed[(size_t)t * hs + i] * sh_inp[i];
        float r = dsp_sigmoid_fast(acc);
        float d = fabsf(sh_sc[t] - r);
        if (d > d_sh_sc) d_sh_sc = d;
        for (uint32_t i = 0u; i < hs; i++) sh_ref[(size_t)t * hs + i] *= sh_sc[t];
    }
    q4p_dispatch_elem_b(Q4P_ELEM_SHEXP_SCALE, NULL, sh_sc, sh_out, NULL, NULL, batch, hs, 0u, 0u, 0u, 0.0f, 0.0f);
    float d_sh_out = max_abs_diff(sh_out, sh_ref, (size_t)batch * hs);
    if (d_sh_sc > 1e-4f || d_sh_out > 1e-6f) {
        fprintf(stderr, "FAIL shexp ops: d_sh_sc=%g d_sh_out=%g\n", d_sh_sc, d_sh_out);
        exit(1);
    }

    printf("PASS parallel_elem_ops (norm=%g da=%g inj=%g mix=%g h_inj=%g topk=exact sh_sc=%g sh_out=%g)\n",
           d_norm, d_da, d_inj, d_mix, d_h_inj, d_sh_sc, d_sh_out);

    xfree_low32(h, (size_t)batch * hc_hs * 4u);
    xfree_low32(nw, (size_t)hc_hs * 4u);
    xfree_low32(hn, (size_t)batch * hc_hs * 4u);
    xfree_low32(up, (size_t)batch * hc_hs * 4u);
    xfree_low32(mixed, (size_t)batch * hs * 4u);
    xfree_low32(down, (size_t)batch * lr * 4u);
    xfree_low32(tail, (size_t)batch * hc * 4u);
    xfree_low32(da, (size_t)batch * lr * 4u);
    xfree_low32(inj, (size_t)batch * hc * 4u);
    xfree_low32(sub, (size_t)batch * hs * 4u);
    xfree_low32(h_inj, (size_t)batch * hc_hs * 4u);
    xfree_low32(rl_a, (size_t)batch * n_exp * 4u);
    xfree_low32(rl_b, (size_t)batch * n_exp * 4u);
    xfree_low32(rbias, (size_t)n_exp * 4u);
    xfree_low32(ro_a, (size_t)batch * sizeof(qwen4_route_out_t));
    xfree_low32(ro_b, (size_t)batch * sizeof(qwen4_route_out_t));
    xfree_low32(sh_inp, hs * 4u);
    xfree_low32(sh_sc, batch * 4u);
    xfree_low32(sh_out, (size_t)batch * hs * 4u);
    xfree_low32(hn_ref, (size_t)batch * hc_hs * 4u); free(mixed_ref); free(h_inj_ref); free(sh_ref);
}

static size_t slab_alloc_q4(uint8_t *base, size_t *off, uint32_t rows, uint32_t cols, uint32_t *qs_off, uint32_t *sc_off, float lo, float hi) {
    *off = align128(*off);
    *qs_off = (uint32_t)*off;
    size_t qb = (size_t)rows * (cols >> 1);
    *off = align128(*off + qb);
    *sc_off = (uint32_t)*off;
    size_t sb = (size_t)rows * (cols >> 5) * 2u;
    *off = align128(*off + sb);
    if (base) fill_q4(base + *qs_off, (uint16_t *)(base + *sc_off), rows, cols, lo, hi);
    return *off;
}

static size_t slab_alloc_f32(uint8_t *base, size_t *off, size_t n, uint32_t *out_off, float lo, float hi) {
    *off = align128(*off);
    *out_off = (uint32_t)*off;
    *off = align128(*off + n * 4u);
    if (base) fill_f32((float *)(base + *out_off), n, lo, hi);
    return *off;
}

static void build_slab_and_layer(uint32_t is_full_attn, uint8_t **out_slab, size_t *out_slab_sz, uint8_t **out_state, size_t *out_state_sz, qwen4_layer_desc_t *L) {
    const uint32_t hs = 2048u, hc = 4u, lr = 256u, hc_hs = hc * hs;
    const uint32_t n_kh = 16u, n_vh = 32u, d_k = 128u, inner = 4096u, qkv_dim = 8192u;
    const uint32_t n_heads = 16u, n_kv = 2u, hd = 256u, rot = 64u, q_dim = n_heads * hd, kv_dim = n_kv * hd;
    const uint32_t kv_cap = 256u;
    const uint32_t n_exp = 256u, top_k = 8u, shexp_inter = 512u;

    memset(L, 0, sizeof(*L));
    L->is_full_attn = is_full_attn;
    L->hidden_size = hs;
    L->hc_count = hc;
    L->hc_lowrank = lr;
    L->num_heads = n_heads;
    L->num_kv_heads = n_kv;
    L->head_dim = hd;
    L->rotary_dim = rot;
    L->ssm_num_k_heads = n_kh;
    L->ssm_num_v_heads = n_vh;
    L->ssm_state_size = d_k;
    L->ssm_inner_size = inner;
    L->num_experts = n_exp;
    L->top_k = top_k;
    L->shexp_inter = shexp_inter;
    L->kv_capacity = kv_cap;
    L->rms_norm_eps = 1e-6f;
    L->layer_flags = Q4_LAYER_FLAG_KV_Q8 | Q4_LAYER_FLAG_ROUTER_SIGMOID_BIAS;
    L->attention_scale = 1.0f / sqrtf((float)hd);
    L->routed_scaling = 1.0f;
    L->router_norm_eps = 1e-20f;

    size_t off = 0u;
    slab_alloc_f32(NULL, &off, hc_hs, &L->hc_attn_norm_off, 0.8f, 1.2f);
    slab_alloc_q4(NULL, &off, lr + hc, hc_hs, &L->hc_attn_down_qs_off, &L->hc_attn_down_sc_off, 0.001f, 0.008f);
    slab_alloc_q4(NULL, &off, hc_hs, lr, &L->hc_attn_up_qs_off, &L->hc_attn_up_sc_off, 0.001f, 0.008f);
    if (!is_full_attn) {
        slab_alloc_q4(NULL, &off, qkv_dim + inner, hs, &L->qkv_gate_qs_off, &L->qkv_gate_sc_off, 0.001f, 0.006f);
        slab_alloc_f32(NULL, &off, (size_t)2u * n_vh * hs, &L->beta_alpha_f32_off, -0.05f, 0.05f);
        slab_alloc_q4(NULL, &off, hs, inner, &L->ssm_out_qs_off, &L->ssm_out_sc_off, 0.001f, 0.006f);
        slab_alloc_f32(NULL, &off, (size_t)qkv_dim * 4u, &L->ssm_conv1d_off, -0.2f, 0.2f);
        slab_alloc_f32(NULL, &off, n_vh, &L->ssm_a_off, -1.5f, -0.1f);
        slab_alloc_f32(NULL, &off, n_vh, &L->ssm_dt_bias_off, -1.0f, 1.0f);
        slab_alloc_f32(NULL, &off, inner / n_vh, &L->ssm_norm_off, 0.8f, 1.2f);
    } else {
        slab_alloc_q4(NULL, &off, q_dim * 2u, hs, &L->q_qs_off, &L->q_sc_off, 0.001f, 0.006f);
        slab_alloc_q4(NULL, &off, kv_dim, hs, &L->k_qs_off, &L->k_sc_off, 0.001f, 0.006f);
        slab_alloc_q4(NULL, &off, kv_dim, hs, &L->v_qs_off, &L->v_sc_off, 0.001f, 0.006f);
        slab_alloc_q4(NULL, &off, hs, q_dim, &L->o_qs_off, &L->o_sc_off, 0.001f, 0.006f);
        slab_alloc_f32(NULL, &off, hd, &L->q_norm_off, 0.8f, 1.2f);
        slab_alloc_f32(NULL, &off, hd, &L->k_norm_off, 0.8f, 1.2f);
    }
    slab_alloc_f32(NULL, &off, hc_hs, &L->hc_ffn_norm_off, 0.8f, 1.2f);
    slab_alloc_q4(NULL, &off, lr + hc, hc_hs, &L->hc_ffn_down_qs_off, &L->hc_ffn_down_sc_off, 0.001f, 0.008f);
    slab_alloc_q4(NULL, &off, hc_hs, lr, &L->hc_ffn_up_qs_off, &L->hc_ffn_up_sc_off, 0.001f, 0.008f);
    slab_alloc_f32(NULL, &off, (size_t)n_exp * hs, &L->router_f32_off, -0.05f, 0.05f);
    slab_alloc_f32(NULL, &off, n_exp, &L->router_bias_f32_off, -0.1f, 0.1f);
    slab_alloc_f32(NULL, &off, hs, &L->shexp_gate_inp_off, -0.05f, 0.05f);
    slab_alloc_q4(NULL, &off, shexp_inter, hs, &L->shexp_gate_qs_off, &L->shexp_gate_sc_off, 0.001f, 0.008f);
    slab_alloc_q4(NULL, &off, shexp_inter, hs, &L->shexp_up_qs_off, &L->shexp_up_sc_off, 0.001f, 0.008f);
    slab_alloc_q4(NULL, &off, hs, shexp_inter, &L->shexp_down_qs_off, &L->shexp_down_sc_off, 0.001f, 0.008f);

    uint8_t *slab = (uint8_t *)xalloc_low32(off);
    off = 0u;
    slab_alloc_f32(slab, &off, hc_hs, &L->hc_attn_norm_off, 0.8f, 1.2f);
    slab_alloc_q4(slab, &off, lr + hc, hc_hs, &L->hc_attn_down_qs_off, &L->hc_attn_down_sc_off, 0.001f, 0.008f);
    slab_alloc_q4(slab, &off, hc_hs, lr, &L->hc_attn_up_qs_off, &L->hc_attn_up_sc_off, 0.001f, 0.008f);
    if (!is_full_attn) {
        slab_alloc_q4(slab, &off, qkv_dim + inner, hs, &L->qkv_gate_qs_off, &L->qkv_gate_sc_off, 0.001f, 0.006f);
        slab_alloc_f32(slab, &off, (size_t)2u * n_vh * hs, &L->beta_alpha_f32_off, -0.05f, 0.05f);
        slab_alloc_q4(slab, &off, hs, inner, &L->ssm_out_qs_off, &L->ssm_out_sc_off, 0.001f, 0.006f);
        slab_alloc_f32(slab, &off, (size_t)qkv_dim * 4u, &L->ssm_conv1d_off, -0.2f, 0.2f);
        slab_alloc_f32(slab, &off, n_vh, &L->ssm_a_off, -1.5f, -0.1f);
        slab_alloc_f32(slab, &off, n_vh, &L->ssm_dt_bias_off, -1.0f, 1.0f);
        slab_alloc_f32(slab, &off, inner / n_vh, &L->ssm_norm_off, 0.8f, 1.2f);
    } else {
        slab_alloc_q4(slab, &off, q_dim * 2u, hs, &L->q_qs_off, &L->q_sc_off, 0.001f, 0.006f);
        slab_alloc_q4(slab, &off, kv_dim, hs, &L->k_qs_off, &L->k_sc_off, 0.001f, 0.006f);
        slab_alloc_q4(slab, &off, kv_dim, hs, &L->v_qs_off, &L->v_sc_off, 0.001f, 0.006f);
        slab_alloc_q4(slab, &off, hs, q_dim, &L->o_qs_off, &L->o_sc_off, 0.001f, 0.006f);
        slab_alloc_f32(slab, &off, hd, &L->q_norm_off, 0.8f, 1.2f);
        slab_alloc_f32(slab, &off, hd, &L->k_norm_off, 0.8f, 1.2f);
    }
    slab_alloc_f32(slab, &off, hc_hs, &L->hc_ffn_norm_off, 0.8f, 1.2f);
    slab_alloc_q4(slab, &off, lr + hc, hc_hs, &L->hc_ffn_down_qs_off, &L->hc_ffn_down_sc_off, 0.001f, 0.008f);
    slab_alloc_q4(slab, &off, hc_hs, lr, &L->hc_ffn_up_qs_off, &L->hc_ffn_up_sc_off, 0.001f, 0.008f);
    slab_alloc_f32(slab, &off, (size_t)n_exp * hs, &L->router_f32_off, -0.05f, 0.05f);
    slab_alloc_f32(slab, &off, n_exp, &L->router_bias_f32_off, -0.1f, 0.1f);
    slab_alloc_f32(slab, &off, hs, &L->shexp_gate_inp_off, -0.05f, 0.05f);
    slab_alloc_q4(slab, &off, shexp_inter, hs, &L->shexp_gate_qs_off, &L->shexp_gate_sc_off, 0.001f, 0.008f);
    slab_alloc_q4(slab, &off, shexp_inter, hs, &L->shexp_up_qs_off, &L->shexp_up_sc_off, 0.001f, 0.008f);
    slab_alloc_q4(slab, &off, hs, shexp_inter, &L->shexp_down_qs_off, &L->shexp_down_sc_off, 0.001f, 0.008f);

    size_t st_sz = 0u;
    if (!is_full_attn) {
        L->state_conv_off = 0u;
        st_sz = align128((size_t)3u * qkv_dim * 4u);
        L->state_s_off = (uint32_t)st_sz;
        st_sz += align128((size_t)n_vh * d_k * (inner / n_vh) * 4u);
    } else {
        size_t kv_plane = align128(kv_q8_tensor_bytes(n_kv, kv_cap, hd));
        L->kv_k_off = 0u;
        L->kv_v_off = (uint32_t)kv_plane;
        st_sz = kv_plane * 2u;
    }
    uint8_t *state = (uint8_t *)xalloc_low32(st_sz);
    L->slab_dsp_va = (uint32_t)(uintptr_t)slab;
    L->state_dsp_va = (uint32_t)(uintptr_t)state;
    *out_slab = slab;
    *out_slab_sz = off;
    *out_state = state;
    *out_state_sz = st_sz;
}

static int invoke_op3(
    const qwen4_layer_desc_t *L, uint32_t flags, uint32_t big_b, uint32_t sub_off, uint32_t sub_b,
    const float *aux, const float *h_in, qwen4_route_out_t *ro, float *mixed_out
) {
    qwen4_prefill_desc_t D;
    memset(&D, 0, sizeof(D));
    D.op_code = 3u;
    D.batch = sub_b;
    D.flags = flags;
    D.hs = L->hidden_size;
    D.hc = L->hc_count;
    D.gate_bytes = big_b;
    D.up_bytes = sub_off;
    D.top_k = L->top_k;
    D.layer = *L;
    uint64_t stats[4] = { 0u, 0u, 0u, 0u };
    remote_arg pra[6];
    pra[0].buf.pv = &D; pra[0].buf.nLen = sizeof(D);
    pra[1].buf.pv = (void *)aux; pra[1].buf.nLen = (uint32_t)((size_t)sub_b * 128u * 4u);
    pra[2].buf.pv = (void *)h_in; pra[2].buf.nLen = (uint32_t)((size_t)sub_b * L->hc_count * L->hidden_size * 4u);
    pra[3].buf.pv = ro; pra[3].buf.nLen = (uint32_t)((size_t)sub_b * sizeof(qwen4_route_out_t));
    pra[4].buf.pv = stats; pra[4].buf.nLen = sizeof(stats);
    pra[5].buf.pv = mixed_out; pra[5].buf.nLen = (uint32_t)((size_t)sub_b * L->hidden_size * 4u);
    return aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(16u, 3u, 3u), pra);
}

static int g_any_fail = 0;

static void check_op3_layer(uint32_t is_full_attn, uint32_t big_b, uint32_t use_hmx, uint32_t fail_attn) {
    const uint32_t hs = 2048u, hc = 4u, hc_hs = hc * hs;
    uint8_t *slab = NULL, *state_init = NULL;
    size_t slab_sz = 0u, state_sz = 0u;
    qwen4_layer_desc_t L;
    build_slab_and_layer(is_full_attn, &slab, &slab_sz, &state_init, &state_sz, &L);
    if (!is_full_attn) fill_f32((float *)state_init, state_sz / 4u, -0.05f, 0.05f);

    uint8_t *state_ref = (uint8_t *)xalloc_low32(state_sz);
    uint8_t *state_sp  = (uint8_t *)xalloc_low32(state_sz);
    memcpy(state_ref, state_init, state_sz);
    memcpy(state_sp, state_init, state_sz);

    float *aux = (float *)xalloc_low32((size_t)big_b * 128u * 4u);
    float *h_in = (float *)xalloc_low32((size_t)big_b * hc_hs * 4u);
    fill_f32(h_in, (size_t)big_b * hc_hs, -0.5f, 0.5f);
    for (uint32_t t = 0u; t < big_b; t++) {
        for (uint32_t i = 0u; i < 64u; i++) {
            float ang = (float)t * 0.03f / powf(10000.0f, (float)i / 32.0f);
            aux[(size_t)t * 128u + i] = cosf(ang);
            aux[(size_t)t * 128u + 64u + i] = sinf(ang);
        }
    }

    qwen4_route_out_t *ro_ref = (qwen4_route_out_t *)calloc(big_b, sizeof(qwen4_route_out_t));
    qwen4_route_out_t *ro_sp  = (qwen4_route_out_t *)calloc(big_b, sizeof(qwen4_route_out_t));
    float *mx_ref = (float *)calloc((size_t)big_b * hs, sizeof(float));
    float *mx_sp  = (float *)calloc((size_t)big_b * hs, sizeof(float));
    float *h_ref  = (float *)calloc((size_t)big_b * hc_hs, sizeof(float));
    float *sh_ref = (float *)calloc((size_t)big_b * hs, sizeof(float));
    float *in_ref = (float *)calloc((size_t)big_b * hc, sizeof(float));

    uint32_t flags = 1u | 2u | Q4P_FLAG_FITQ | (use_hmx ? Q4P_FLAG_TRUNK_HMX : 0u);
    dsp_init_hmx(use_hmx);
    g_hmx_attn_sim_fail_after = -1;
    g_hmx_sim_fail_after = -1;
    L.state_dsp_va = (uint32_t)(uintptr_t)state_ref;
    for (uint32_t off = 0u; off < big_b; off += 32u) {
        L.pos = off;
        int rc = invoke_op3(&L, flags, big_b, off, 32u, aux + (size_t)off * 128u, h_in + (size_t)off * hc_hs, ro_ref + off, mx_ref + (size_t)off * hs);
        if (rc != 0) {
            fprintf(stderr, "FAIL op3 ref (attn=%u B=%u hmx=%u off=%u) rc=%d\n", is_full_attn, big_b, use_hmx, off, rc);
            exit(1);
        }
    }
    q4p_layout_t lay;
    if (q4p_big_layout_ex(big_b, hs, hc, 0u, 1u, &lay) != 0) exit(3);
    memcpy(h_ref, lay.h_streams_b, (size_t)big_b * hc_hs * 4u);
    memcpy(sh_ref, lay.shexp_out_b, (size_t)big_b * hs * 4u);
    memcpy(in_ref, lay.ffn_inj_b, (size_t)big_b * hc * 4u);

    dsp_init_hmx(use_hmx);
    g_hmx_attn_sim_fail_after = fail_attn ? 0 : -1;
    g_hmx_sim_fail_after = -1;
    L.state_dsp_va = (uint32_t)(uintptr_t)state_sp;
    L.pos = 0u;
    int rc = invoke_op3(&L, flags, big_b, 0u, big_b, aux, h_in, ro_sp, mx_sp);
    if (rc != 0) {
        fprintf(stderr, "FAIL op3 single-pass (attn=%u B=%u hmx=%u fail_attn=%u) rc=%d\n", is_full_attn, big_b, use_hmx, fail_attn, rc);
        exit(1);
    }
    if (fail_attn && hmx_is_ready()) {
        fprintf(stderr, "FAIL op3 fail_attn did not disable HMX\n");
        exit(1);
    }
    g_hmx_attn_sim_fail_after = -1;

    float d_mx = max_rel_err(mx_sp, mx_ref, (size_t)big_b * hs);
    float d_h  = max_rel_err(lay.h_streams_b, h_ref, (size_t)big_b * hc_hs);
    float d_sh = max_rel_err(lay.shexp_out_b, sh_ref, (size_t)big_b * hs);
    float d_in = max_abs_diff(lay.ffn_inj_b, in_ref, (size_t)big_b * hc);
    float d_st = is_full_attn ? 0.0f : max_rel_err((const float *)(state_sp + L.state_s_off), (const float *)(state_ref + L.state_s_off), (size_t)L.ssm_num_v_heads * L.ssm_state_size * (L.ssm_inner_size / L.ssm_num_v_heads));
    uint32_t route_mismatch = 0u;
    for (uint32_t t = 0u; t < big_b; t++) {
        for (uint32_t k = 0u; k < L.top_k; k++) {
            if (ro_sp[t].top_idx[k] != ro_ref[t].top_idx[k]) route_mismatch++;
        }
    }
    float tol = (use_hmx && !fail_attn) ? 0.03f : (fail_attn ? 0.08f : 0.01f);
    if (d_mx > tol || d_h > tol || d_sh > tol || d_in > 0.02f || d_st > tol || route_mismatch > (big_b * L.top_k / 20u + 2u)) {
        fprintf(stderr, "FAIL op3 parity (attn=%u B=%u hmx=%u fail_attn=%u): d_mx=%g d_h=%g d_sh=%g d_in=%g d_st=%g route_mis=%u\n",
                is_full_attn, big_b, use_hmx, fail_attn, d_mx, d_h, d_sh, d_in, d_st, route_mismatch);
        for (uint32_t t = 0u; t < big_b; t += (big_b / 4u ? big_b / 4u : 1u)) {
            fprintf(stderr, "  t=%u in_ref=%.4f in_sp=%.4f h_ref=%.4f h_sp=%.4f mx_ref=%.4f mx_sp=%.4f\n",
                    t, in_ref[t * hc], lay.ffn_inj_b[t * hc],
                    h_ref[t * hc_hs], lay.h_streams_b[t * hc_hs],
                    mx_ref[t * hs], mx_sp[t * hs]);
        }
        fprintf(stderr, "  hmx_ok=%u st_ref=%.6f st_sp=%.6f\n",
                hmx_is_ready(),
                is_full_attn ? 0.0f : ((const float *)(state_ref + L.state_s_off))[0],
                is_full_attn ? 0.0f : ((const float *)(state_sp + L.state_s_off))[0]);
        g_any_fail = 1;
    } else {
        printf("PASS op3 single-pass (attn=%u B=%u hmx=%u fail_attn=%u): d_mx=%.5f d_h=%.5f d_sh=%.5f d_in=%.5f d_st=%.5f route_mis=%u\n",
               is_full_attn, big_b, use_hmx, fail_attn, d_mx, d_h, d_sh, d_in, d_st, route_mismatch);
    }

    xfree_low32(slab, slab_sz);
    xfree_low32(state_init, state_sz);
    xfree_low32(state_ref, state_sz);
    xfree_low32(state_sp, state_sz);
    xfree_low32(aux, (size_t)big_b * 128u * 4u);
    xfree_low32(h_in, (size_t)big_b * hc_hs * 4u);
    free(ro_ref); free(ro_sp); free(mx_ref); free(mx_sp); free(h_ref); free(sh_ref); free(in_ref);
}

static void check_op5_ple_proj_batch(void) {
    const uint32_t hs = 2048u, hc = 4u, hc_hs = hc * hs, emb_dim = 1280u;
    const float eps = 1e-6f;
    size_t off = 0u;
    uint32_t key_qs_off, key_sc_off, val_qs_off, val_sc_off, norm_key_off, val_out_off;
    slab_alloc_q4(NULL, &off, hc_hs, emb_dim, &key_qs_off, &key_sc_off, 0.001f, 0.01f);
    slab_alloc_q4(NULL, &off, hs, emb_dim, &val_qs_off, &val_sc_off, 0.001f, 0.01f);
    slab_alloc_f32(NULL, &off, hc_hs, &norm_key_off, 0.8f, 1.2f);
    off = align128(off);
    val_out_off = (uint32_t)off;
    off = align128(off + (size_t)hs * 4u);
    uint8_t *slab = (uint8_t *)xalloc_low32(off);
    size_t fill_off = 0u;
    slab_alloc_q4(slab, &fill_off, hc_hs, emb_dim, &key_qs_off, &key_sc_off, 0.001f, 0.01f);
    slab_alloc_q4(slab, &fill_off, hs, emb_dim, &val_qs_off, &val_sc_off, 0.001f, 0.01f);
    slab_alloc_f32(slab, &fill_off, hc_hs, &norm_key_off, 0.8f, 1.2f);

    qwen4_ple_proj_desc_t P;
    memset(&P, 0, sizeof(P));
    P.hs = hs;
    P.hc = hc;
    P.emb_dim = emb_dim;
    P.eps = eps;
    P.ple_slab_va = (uint32_t)(uintptr_t)slab;
    P.norm_key_off = norm_key_off;
    P.key_qs_off = key_qs_off;
    P.key_sc_off = key_sc_off;
    P.val_qs_off = val_qs_off;
    P.val_sc_off = val_sc_off;
    P.val_out_off = val_out_off;

    const uint32_t max_b = 256u;
    float *embs = (float *)xalloc_low32((size_t)max_b * emb_dim * 4u);
    fill_f32(embs, (size_t)max_b * emb_dim, -0.5f, 0.5f);

    float *kn_hmx = (float *)xalloc_low32((size_t)max_b * hc_hs * 4u);
    float *vl_hmx = (float *)xalloc_low32((size_t)max_b * hs * 4u);
    float *kn_hvx = (float *)xalloc_low32((size_t)max_b * hc_hs * 4u);
    float *vl_hvx = (float *)xalloc_low32((size_t)max_b * hs * 4u);
    float *kn_256 = (float *)xalloc_low32((size_t)max_b * hc_hs * 4u);
    float *vl_256 = (float *)xalloc_low32((size_t)max_b * hs * 4u);
    float *k_ref  = (float *)calloc((size_t)max_b * hc_hs, sizeof(float));
    float *kn_ref = (float *)calloc((size_t)max_b * hc_hs, sizeof(float));
    float *vl_ref = (float *)calloc((size_t)max_b * hs, sizeof(float));

    uint32_t batches[3] = { 7u, 128u, 256u };
    for (uint32_t bi = 0u; bi < 3u; bi++) {
        uint32_t b = batches[bi];
        qwen4_prefill_desc_t D;
        memset(&D, 0, sizeof(D));
        D.op_code = 5u;
        D.batch = b;
        D.hs = hs;
        D.hc = hc;

        uint64_t stats[4] = { 0u, 0u, 0u, 0u };
        remote_arg pra[6];
        pra[0].buf.pv = &D; pra[0].buf.nLen = sizeof(D);
        pra[1].buf.pv = &P; pra[1].buf.nLen = sizeof(P);
        pra[2].buf.pv = embs; pra[2].buf.nLen = (uint32_t)((size_t)b * emb_dim * 4u);

        memset(g_q4p_prof_ticks, 0, sizeof(g_q4p_prof_ticks));
        g_q4p_prof_enabled = 1u;

        dsp_init_hmx(1u);
        D.flags = Q4P_FLAG_TRUNK_HMX;
        pra[3].buf.pv = (b == 256u) ? kn_256 : kn_hmx;
        pra[3].buf.nLen = (uint32_t)((size_t)b * hc_hs * 4u);
        pra[4].buf.pv = stats; pra[4].buf.nLen = sizeof(stats);
        pra[5].buf.pv = (b == 256u) ? vl_256 : vl_hmx;
        pra[5].buf.nLen = (uint32_t)((size_t)b * hs * 4u);
        int rc = aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(16u, 3u, 3u), pra);
        if (rc != 0) {
            fprintf(stderr, "FAIL op5 HMX (B=%u) rc=%d\n", b, rc);
            exit(1);
        }
        if (g_q4p_prof_ticks[Q4PT_DSP_LAYERS] != 0u) {
            fprintf(stderr, "FAIL op5 inflated Q4PT_DSP_LAYERS=%llu\n",
                    (unsigned long long)g_q4p_prof_ticks[Q4PT_DSP_LAYERS]);
            exit(1);
        }
        g_q4p_prof_enabled = 0u;

        if (b != 256u) {
            dsp_init_hmx(0u);
            D.flags = 0u;
            pra[3].buf.pv = kn_hvx;
            pra[5].buf.pv = vl_hvx;
            rc = aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(16u, 3u, 3u), pra);
            if (rc != 0) {
                fprintf(stderr, "FAIL op5 HVX (B=%u) rc=%d\n", b, rc);
                exit(1);
            }
        }

        if (b == 128u) {
            uint32_t ng = emb_dim >> 5;
            const uint8_t *kqs = slab + key_qs_off;
            const uint16_t *ksc = (const uint16_t *)(slab + key_sc_off);
            const uint8_t *vqs = slab + val_qs_off;
            const uint16_t *vsc = (const uint16_t *)(slab + val_sc_off);
            const float *nw = (const float *)(slab + norm_key_off);
            for (uint32_t t = 0u; t < 4u; t++) {
                const float *et = embs + (size_t)t * emb_dim;
                for (uint32_t r = 0u; r < hc_hs; r++) {
                    float acc = 0.0f;
                    const uint8_t *qr = kqs + (size_t)r * (emb_dim >> 1);
                    const uint16_t *sr = ksc + (size_t)r * ng;
                    for (uint32_t g = 0u; g < ng; g++) {
                        float s = f16_bits_to_f32(sr[g]);
                        const uint8_t *qbg = qr + ((size_t)g << 4);
                        const float *xg = et + ((size_t)g << 5);
                        for (uint32_t i = 0u; i < 16u; i++) {
                            uint8_t byte = qbg[i];
                            acc += (float)((int32_t)(byte & 0x0fu) - 8) * s * xg[i];
                            acc += (float)((int32_t)(byte >> 4) - 8) * s * xg[16u + i];
                        }
                    }
                    k_ref[(size_t)t * hc_hs + r] = acc;
                }
                for (uint32_t s = 0u; s < hc; s++) {
                    size_t o = ((size_t)t * hc + s) * hs;
                    dsp_rmsnorm(k_ref + o, nw + (size_t)s * hs, hs, eps, kn_ref + o);
                }
                for (uint32_t r = 0u; r < hs; r++) {
                    float acc = 0.0f;
                    const uint8_t *qr = vqs + (size_t)r * (emb_dim >> 1);
                    const uint16_t *sr = vsc + (size_t)r * ng;
                    for (uint32_t g = 0u; g < ng; g++) {
                        float s = f16_bits_to_f32(sr[g]);
                        const uint8_t *qbg = qr + ((size_t)g << 4);
                        const float *xg = et + ((size_t)g << 5);
                        for (uint32_t i = 0u; i < 16u; i++) {
                            uint8_t byte = qbg[i];
                            acc += (float)((int32_t)(byte & 0x0fu) - 8) * s * xg[i];
                            acc += (float)((int32_t)(byte >> 4) - 8) * s * xg[16u + i];
                        }
                    }
                    vl_ref[(size_t)t * hs + r] = acc;
                }
            }
            float dk_hmx = max_rel_err(kn_hmx, kn_ref, (size_t)4u * hc_hs);
            float dv_hmx = max_rel_err(vl_hmx, vl_ref, (size_t)4u * hs);
            float dk_hvx = max_rel_err(kn_hvx, kn_ref, (size_t)4u * hc_hs);
            float dv_hvx = max_rel_err(vl_hvx, vl_ref, (size_t)4u * hs);
            if (dk_hmx > 0.03f || dv_hmx > 0.03f || dk_hvx > 0.03f || dv_hvx > 0.03f) {
                fprintf(stderr, "FAIL op5 ref B=128: dk_hmx=%g dv_hmx=%g dk_hvx=%g dv_hvx=%g\n",
                        dk_hmx, dv_hmx, dk_hvx, dv_hvx);
                g_any_fail = 1;
            } else {
                printf("PASS op5 PLE proj B=128 (dk_hmx=%.5f dv_hmx=%.5f dk_hvx=%.5f dv_hvx=%.5f)\n",
                       dk_hmx, dv_hmx, dk_hvx, dv_hvx);
            }
        } else if (b == 7u) {
            float dk = max_abs_diff(kn_hmx, kn_hvx, (size_t)b * hc_hs);
            float dv = max_abs_diff(vl_hmx, vl_hvx, (size_t)b * hs);
            if (dk != 0.0f || dv != 0.0f) {
                fprintf(stderr, "FAIL op5 B=7 fallback mismatch: dk=%g dv=%g\n", dk, dv);
                g_any_fail = 1;
            } else {
                printf("PASS op5 PLE proj B=7 fallback exact\n");
            }
        } else if (b == 256u) {
            dsp_init_hmx(1u);
            D.batch = 128u;
            D.flags = Q4P_FLAG_TRUNK_HMX;
            for (uint32_t s_off = 0u; s_off < 256u; s_off += 128u) {
                pra[2].buf.pv = embs + (size_t)s_off * emb_dim;
                pra[2].buf.nLen = (uint32_t)((size_t)128u * emb_dim * 4u);
                pra[3].buf.pv = kn_hmx + (size_t)s_off * hc_hs;
                pra[3].buf.nLen = (uint32_t)((size_t)128u * hc_hs * 4u);
                pra[5].buf.pv = vl_hmx + (size_t)s_off * hs;
                pra[5].buf.nLen = (uint32_t)((size_t)128u * hs * 4u);
                rc = aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(16u, 3u, 3u), pra);
                if (rc != 0) exit(1);
            }
            float dk = max_abs_diff(kn_256, kn_hmx, (size_t)256u * hc_hs);
            float dv = max_abs_diff(vl_256, vl_hmx, (size_t)256u * hs);
            if (dk != 0.0f || dv != 0.0f) {
                fprintf(stderr, "FAIL op5 B=256 vs 128+128: dk=%g dv=%g\n", dk, dv);
                g_any_fail = 1;
            } else {
                printf("PASS op5 PLE proj B=256 single-call exact vs 128+128\n");
            }
        }
    }

    xfree_low32(slab, off);
    xfree_low32(embs, (size_t)max_b * emb_dim * 4u);
    xfree_low32(kn_hmx, (size_t)max_b * hc_hs * 4u);
    xfree_low32(vl_hmx, (size_t)max_b * hs * 4u);
    xfree_low32(kn_hvx, (size_t)max_b * hc_hs * 4u);
    xfree_low32(vl_hvx, (size_t)max_b * hs * 4u);
    xfree_low32(kn_256, (size_t)max_b * hc_hs * 4u);
    xfree_low32(vl_256, (size_t)max_b * hs * 4u);
    free(k_ref); free(kn_ref); free(vl_ref);
}

static void check_op3_fused_big(uint32_t is_full_attn, uint32_t load_h_in) {
    const uint32_t hs = 2048u, hc = 4u, hc_hs = hc * hs, big_b = 256u;
    uint8_t *slab = NULL, *state_init = NULL;
    size_t slab_sz = 0u, state_sz = 0u;
    qwen4_layer_desc_t L;
    build_slab_and_layer(is_full_attn, &slab, &slab_sz, &state_init, &state_sz, &L);
    if (!is_full_attn) fill_f32((float *)state_init, state_sz / 4u, -0.05f, 0.05f);

    uint8_t *state_split = (uint8_t *)xalloc_low32(state_sz);
    uint8_t *state_fused = (uint8_t *)xalloc_low32(state_sz);
    memcpy(state_split, state_init, state_sz);
    memcpy(state_fused, state_init, state_sz);

    float *aux = (float *)xalloc_low32((size_t)big_b * 128u * 4u);
    float *h_in = (float *)xalloc_low32((size_t)big_b * hc_hs * 4u);
    fill_f32(h_in, (size_t)big_b * hc_hs, -0.5f, 0.5f);
    for (uint32_t t = 0u; t < big_b; t++) {
        for (uint32_t i = 0u; i < 64u; i++) {
            float ang = (float)t * 0.03f / powf(10000.0f, (float)i / 32.0f);
            aux[(size_t)t * 128u + i] = cosf(ang);
            aux[(size_t)t * 128u + 64u + i] = sinf(ang);
        }
    }

    qwen4_route_out_t *ro_split = (qwen4_route_out_t *)calloc(big_b, sizeof(qwen4_route_out_t));
    qwen4_route_out_t *ro_fused = (qwen4_route_out_t *)calloc(big_b, sizeof(qwen4_route_out_t));
    float *mx_split = (float *)calloc((size_t)big_b * hs, sizeof(float));
    float *mx_fused = (float *)calloc((size_t)big_b * hs, sizeof(float));
    float *h_split  = (float *)calloc((size_t)big_b * hc_hs, sizeof(float));
    float *sh_split = (float *)calloc((size_t)big_b * hs, sizeof(float));
    float *in_split = (float *)calloc((size_t)big_b * hc, sizeof(float));

    uint32_t flags = (load_h_in ? 1u : 0u) | 2u | Q4P_FLAG_FITQ | Q4P_FLAG_TRUNK_HMX;
    q4p_layout_t lay;
    if (q4p_big_layout_ex(big_b, hs, hc, 0u, 1u, &lay) != 0) exit(3);

    dsp_init_hmx(1u);
    if (!load_h_in) memcpy(lay.h_streams_b, h_in, (size_t)big_b * hc_hs * 4u);
    L.state_dsp_va = (uint32_t)(uintptr_t)state_split;
    for (uint32_t off = 0u; off < big_b; off += 128u) {
        L.pos = off;
        int rc = invoke_op3(&L, flags, big_b, off, 128u, aux + (size_t)off * 128u, h_in + (size_t)off * hc_hs, ro_split + off, mx_split + (size_t)off * hs);
        if (rc != 0) {
            fprintf(stderr, "FAIL op3 split 128+128 (attn=%u load_h=%u off=%u) rc=%d\n", is_full_attn, load_h_in, off, rc);
            exit(1);
        }
    }
    memcpy(h_split, lay.h_streams_b, (size_t)big_b * hc_hs * 4u);
    memcpy(sh_split, lay.shexp_out_b, (size_t)big_b * hs * 4u);
    memcpy(in_split, lay.ffn_inj_b, (size_t)big_b * hc * 4u);

    dsp_init_hmx(1u);
    if (!load_h_in) memcpy(lay.h_streams_b, h_in, (size_t)big_b * hc_hs * 4u);
    L.state_dsp_va = (uint32_t)(uintptr_t)state_fused;
    L.pos = 0u;
    int rc = invoke_op3(&L, flags, big_b, 0u, big_b, aux, h_in, ro_fused, mx_fused);
    if (rc != 0) {
        fprintf(stderr, "FAIL op3 fused B=256 (attn=%u load_h=%u) rc=%d\n", is_full_attn, load_h_in, rc);
        exit(1);
    }

    float d_mx = max_abs_diff(mx_fused, mx_split, (size_t)big_b * hs);
    float d_h  = max_abs_diff(lay.h_streams_b, h_split, (size_t)big_b * hc_hs);
    float d_sh = max_abs_diff(lay.shexp_out_b, sh_split, (size_t)big_b * hs);
    float d_in = max_abs_diff(lay.ffn_inj_b, in_split, (size_t)big_b * hc);
    int ro_diff = memcmp(ro_fused, ro_split, (size_t)big_b * sizeof(qwen4_route_out_t));
    int st_diff = is_full_attn ? 0 : memcmp(state_fused, state_split, state_sz);
    if (d_mx != 0.0f || d_h != 0.0f || d_sh != 0.0f || d_in != 0.0f || ro_diff != 0 || st_diff != 0) {
        fprintf(stderr, "FAIL op3 fused B=256 vs 128+128 (attn=%u load_h=%u): d_mx=%g d_h=%g d_sh=%g d_in=%g ro=%d st=%d\n",
                is_full_attn, load_h_in, d_mx, d_h, d_sh, d_in, ro_diff, st_diff);
        g_any_fail = 1;
    } else {
        printf("PASS op3 fused B=256 exact vs 128+128 (attn=%u load_h=%u)\n", is_full_attn, load_h_in);
    }

    xfree_low32(slab, slab_sz);
    xfree_low32(state_init, state_sz);
    xfree_low32(state_split, state_sz);
    xfree_low32(state_fused, state_sz);
    xfree_low32(aux, (size_t)big_b * 128u * 4u);
    xfree_low32(h_in, (size_t)big_b * hc_hs * 4u);
    free(ro_split); free(ro_fused); free(mx_split); free(mx_fused); free(h_split); free(sh_split); free(in_split);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);
    dsp_init_hmx(1u);
    check_tail_gemm_f32();
    check_conv_silu_inplace();
    check_parallel_elem_ops();

    check_op3_layer(0u, 64u, 1u, 0u);
    check_op3_layer(0u, 128u, 1u, 0u);
    check_op3_layer(0u, 64u, 0u, 0u);
    check_op3_layer(0u, 128u, 0u, 0u);

    check_op3_layer(1u, 64u, 1u, 0u);
    check_op3_layer(1u, 128u, 1u, 0u);
    check_op3_layer(1u, 64u, 0u, 0u);
    check_op3_layer(1u, 128u, 0u, 0u);
    check_op3_layer(1u, 64u, 1u, 1u);

    check_op5_ple_proj_batch();
    check_op3_fused_big(0u, 1u);
    check_op3_fused_big(0u, 0u);
    check_op3_fused_big(1u, 1u);
    check_op3_fused_big(1u, 0u);

    if (g_any_fail) return 1;
    printf("ALL PASS qwen4_trunk_batch_dsp\n");
    return 0;
}
"##;

#[test]
fn qwen4_trunk_batch_single_pass_dsp() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dsp_dir = manifest_dir
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("dsp/aegon_dsp");
    let pid = std::process::id();
    let src = std::env::temp_dir().join(format!("aegon_qwen4_trunk_batch_{pid}.c"));
    let out = std::env::temp_dir().join(format!("aegon_qwen4_trunk_batch_{pid}"));
    std::fs::write(&src, C_SRC).expect("failed to write temporary C verifier");

    let t0 = std::time::Instant::now();
    let status = Command::new("cc")
        .args([
            "-O1",
            "-Wall",
            "-Wextra",
            "-Wno-psabi",
            "-Wno-unused-function",
            "-Wno-unused-parameter",
            "-Werror",
        ])
        .arg(format!("-I{}", dsp_dir.display()))
        .arg(&src)
        .arg("-o")
        .arg(&out)
        .arg("-lm")
        .arg("-lpthread")
        .status()
        .expect("failed to invoke host C compiler `cc`");
    let _ = std::fs::remove_file(&src);
    eprintln!("cc finished in {:.2}s", t0.elapsed().as_secs_f64());
    assert!(status.success(), "compiling qwen4_trunk_batch_dsp verifier failed");

    let t1 = std::time::Instant::now();
    let run = Command::new(&out)
        .output()
        .expect("failed to execute qwen4_trunk_batch_dsp verifier");
    eprintln!("run finished in {:.2}s", t1.elapsed().as_secs_f64());
    let _ = std::fs::remove_file(&out);
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        run.status.success(),
        "qwen4_trunk_batch_dsp verifier failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("ALL PASS qwen4_trunk_batch_dsp"),
        "missing PASS sentinel:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    eprint!("{stdout}");
}
