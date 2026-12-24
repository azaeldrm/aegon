#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <sys/mman.h>

#include "aegon_dsp_skel.c"

#define MAKE_SCALAR(method, n_in, n_out) \
    ((((uint32_t)(method) & 0x1fu) << 24) | (((uint32_t)(n_in) & 0xffu) << 16) | (((uint32_t)(n_out) & 0xffu) << 8))

typedef struct { uint64_t s; } rng_t;
static inline uint32_t rng_u32(rng_t *r) {
    r->s = r->s * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(r->s >> 32);
}
static inline float rng_f32(rng_t *r, float scale) {
    float u = ((float)(rng_u32(r) >> 8) / (float)(1u << 24)) * 2.0f - 1.0f;
    return u * scale;
}

static void *xalloc_aligned(size_t align, size_t bytes) {
    void *p = NULL;
    size_t sz = (bytes + align - 1u) & ~(align - 1u);
    if (sz == 0u) sz = align;
    if (posix_memalign(&p, align, sz) != 0 || !p) {
        fprintf(stderr, "OOM %zu\n", sz);
        exit(99);
    }
    memset(p, 0, sz);
    return p;
}

static inline float ref_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static inline float ref_silu(float x) {
    return x / (1.0f + expf(-x));
}

static inline float ref_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return logf(1.0f + expf(x));
}

static void ref_rmsnorm(const float *x, const float *w, uint32_t n, float eps, float *out) {
    double ss = 0.0;
    for (uint32_t i = 0u; i < n; i++) ss += (double)x[i] * (double)x[i];
    float inv = 1.0f / sqrtf((float)(ss / (double)n) + eps);
    for (uint32_t i = 0u; i < n; i++) out[i] = (x[i] * inv) * (w ? w[i] : 1.0f);
}

static float max_abs_diff(const float *a, const float *b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0u; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static void ref_gdp_straightforward(
    const float *conv_out,
    const float *gdp_in,
    const float *a_log,
    const float *dt_bias,
    const float *norm_w,
    float *s_hv_dv_dk,
    float *y_out,
    uint32_t hv, uint32_t dv, uint32_t hk, uint32_t dk, uint32_t m,
    uint32_t batch, uint32_t conv_ch, uint32_t in_stride, float eps,
    uint32_t use_mod_mapping
) {
    uint32_t vd = hv * dv;
    uint32_t kd = hk * dk;
    uint32_t ratio = hv / hk;
    float q_scale = 1.0f / sqrtf((float)dk);
    float *kn = (float *)malloc((size_t)m * kd * sizeof(float));
    float *qn = (float *)malloc((size_t)kd * sizeof(float));

    for (uint32_t t = 0u; t < batch; t++) {
        const float *conv_t = conv_out + (size_t)t * conv_ch;
        const float *in_t = gdp_in + (size_t)t * in_stride;
        const float *v_t = conv_t;
        const float *k_t = conv_t + (size_t)m * vd;
        const float *q_t = k_t + (size_t)m * kd;
        const float *z_t = in_t + conv_ch;
        const float *b_t = z_t + vd;
        const float *a_t = b_t + (size_t)m * hv;
        float *yt = y_out + (size_t)t * vd;

        for (uint32_t s = 0u; s < m; s++) {
            for (uint32_t kh = 0u; kh < hk; kh++) {
                const float *ks = k_t + (size_t)s * kd + (size_t)kh * dk;
                float *dst = kn + (size_t)s * kd + (size_t)kh * dk;
                double ss = 0.0;
                for (uint32_t i = 0u; i < dk; i++) ss += (double)ks[i] * (double)ks[i];
                float inv = 1.0f / sqrtf((float)ss + 1e-6f);
                for (uint32_t i = 0u; i < dk; i++) dst[i] = ks[i] * inv;
            }
        }
        for (uint32_t kh = 0u; kh < hk; kh++) {
            const float *qh = q_t + (size_t)kh * dk;
            float *dst = qn + (size_t)kh * dk;
            double ss = 0.0;
            for (uint32_t i = 0u; i < dk; i++) ss += (double)qh[i] * (double)qh[i];
            float inv = q_scale / sqrtf((float)ss + 1e-6f);
            for (uint32_t i = 0u; i < dk; i++) dst[i] = qh[i] * inv;
        }

        for (uint32_t h = 0u; h < hv; h++) {
            uint32_t kh = use_mod_mapping ? (h % hk) : (h / ratio);
            float *sh = s_hv_dv_dk + (size_t)h * dv * dk;
            float dec = expf(-expf(a_log[h]) * ref_softplus(a_t[h] + dt_bias[h]));
            for (uint32_t i = 0u; i < dv * dk; i++) sh[i] *= dec;

            for (uint32_t s = 0u; s < m; s++) {
                const float *ks = kn + (size_t)s * kd + (size_t)kh * dk;
                const float *vs = v_t + (size_t)(s * hv + h) * dv;
                float beta = ref_sigmoid(b_t[s * hv + h]);
                for (uint32_t r = 0u; r < dv; r++) {
                    double pred = 0.0;
                    for (uint32_t c = 0u; c < dk; c++) pred += (double)sh[r * dk + c] * (double)ks[c];
                    float d = (vs[r] - (float)pred) * beta;
                    for (uint32_t c = 0u; c < dk; c++) sh[r * dk + c] += d * ks[c];
                }
            }
            const float *qh = qn + (size_t)kh * dk;
            for (uint32_t r = 0u; r < dv; r++) {
                double acc = 0.0;
                for (uint32_t c = 0u; c < dk; c++) acc += (double)sh[r * dk + c] * (double)qh[c];
                yt[h * dv + r] = (float)acc * ref_silu(z_t[h * dv + r]);
            }
        }

        uint32_t grp_len = vd / hk;
        for (uint32_t g = 0u; g < hk; g++) {
            ref_rmsnorm(yt + (size_t)g * grp_len, norm_w + (size_t)g * grp_len, grp_len, eps, yt + (size_t)g * grp_len);
        }
    }

    free(kn);
    free(qn);
}

static void transpose_s_host_to_dsp(
    const float *src, float *dst, uint32_t hv, uint32_t dv, uint32_t dk
) {
    for (uint32_t h = 0u; h < hv; h++) {
        const float *sh = src + (size_t)h * dv * dk;
        float *dh = dst + (size_t)h * dk * dv;
        for (uint32_t r = 0u; r < dv; r++) {
            for (uint32_t c = 0u; c < dk; c++) {
                dh[c * dv + r] = sh[r * dk + c];
            }
        }
    }
}

static void transpose_s_dsp_to_host(
    const float *src, float *dst, uint32_t hv, uint32_t dv, uint32_t dk
) {
    for (uint32_t h = 0u; h < hv; h++) {
        const float *sh = src + (size_t)h * dk * dv;
        float *dh = dst + (size_t)h * dv * dk;
        for (uint32_t c = 0u; c < dk; c++) {
            for (uint32_t r = 0u; r < dv; r++) {
                dh[r * dk + c] = sh[c * dv + r];
            }
        }
    }
}

static void test_gdp_batch(uint32_t hv, uint32_t dv, uint32_t hk, uint32_t dk, uint32_t m, uint32_t batch, uint64_t seed) {
    rng_t rng = { seed };
    uint32_t vd = hv * dv;
    uint32_t kd = hk * dk;
    uint32_t conv_ch = m * (vd + kd) + kd;
    uint32_t in_stride = conv_ch + vd + m * hv + hv;
    float eps = 1e-5f;

    float *conv_out = (float *)xalloc_aligned(128, (size_t)batch * conv_ch * sizeof(float));
    float *gdp_in = (float *)xalloc_aligned(128, (size_t)batch * in_stride * sizeof(float));
    float *a_log = (float *)xalloc_aligned(128, (size_t)hv * sizeof(float));
    float *dt_bias = (float *)xalloc_aligned(128, (size_t)hv * sizeof(float));
    float *norm_w = (float *)xalloc_aligned(128, (size_t)vd * sizeof(float));
    float *s_init = (float *)xalloc_aligned(128, (size_t)hv * dv * dk * sizeof(float));
    float *s_ref = (float *)xalloc_aligned(128, (size_t)hv * dv * dk * sizeof(float));
    float *s_mod = (float *)xalloc_aligned(128, (size_t)hv * dv * dk * sizeof(float));
    float *s_dsp = (float *)xalloc_aligned(128, (size_t)hv * dk * dv * sizeof(float));
    float *s_dsp_b1 = (float *)xalloc_aligned(128, (size_t)hv * dk * dv * sizeof(float));
    float *s_back = (float *)xalloc_aligned(128, (size_t)hv * dv * dk * sizeof(float));
    float *y_ref = (float *)xalloc_aligned(128, (size_t)batch * vd * sizeof(float));
    float *y_mod = (float *)xalloc_aligned(128, (size_t)batch * vd * sizeof(float));
    float *y_dsp = (float *)xalloc_aligned(128, (size_t)batch * vd * sizeof(float));
    float *y_dsp_b1 = (float *)xalloc_aligned(128, (size_t)batch * vd * sizeof(float));

    for (size_t i = 0u; i < (size_t)batch * conv_ch; i++) conv_out[i] = rng_f32(&rng, 1.2f);
    for (size_t i = 0u; i < (size_t)batch * in_stride; i++) gdp_in[i] = rng_f32(&rng, 1.5f);
    for (uint32_t i = 0u; i < hv; i++) {
        a_log[i] = rng_f32(&rng, 0.8f) - 1.2f;
        dt_bias[i] = rng_f32(&rng, 0.5f) - 0.5f;
    }
    for (uint32_t i = 0u; i < vd; i++) norm_w[i] = 1.0f + rng_f32(&rng, 0.25f);
    for (size_t i = 0u; i < (size_t)hv * dv * dk; i++) s_init[i] = rng_f32(&rng, 0.3f);

    memcpy(s_ref, s_init, (size_t)hv * dv * dk * sizeof(float));
    memcpy(s_mod, s_init, (size_t)hv * dv * dk * sizeof(float));
    transpose_s_host_to_dsp(s_init, s_dsp, hv, dv, dk);
    transpose_s_host_to_dsp(s_init, s_dsp_b1, hv, dv, dk);

    ref_gdp_straightforward(conv_out, gdp_in, a_log, dt_bias, norm_w, s_ref, y_ref, hv, dv, hk, dk, m, batch, conv_ch, in_stride, eps, 0u);
    ref_gdp_straightforward(conv_out, gdp_in, a_log, dt_bias, norm_w, s_mod, y_mod, hv, dv, hk, dk, m, batch, conv_ch, in_stride, eps, 1u);

    uint32_t kn_stride = (uint32_t)((((size_t)batch * m * dk) + 31u) & ~(size_t)31u);
    uint32_t qn_stride = (uint32_t)((((size_t)batch * dk) + 31u) & ~(size_t)31u);
    uint32_t gr_stride = (uint32_t)((((size_t)batch * 16u) + 31u) & ~(size_t)31u);
    float *kn_scr = (float *)xalloc_aligned(128, (size_t)MAX_WORKERS * kn_stride * sizeof(float));
    float *qn_scr = (float *)xalloc_aligned(128, (size_t)MAX_WORKERS * qn_stride * sizeof(float));
    float *gr_scr = (float *)xalloc_aligned(128, (size_t)MAX_WORKERS * gr_stride * sizeof(float));

    g_ctx.job_kind = JOB_KIND_DORY2_GDP;
    g_ctx.dory2_gdp_job.conv_out = conv_out;
    g_ctx.dory2_gdp_job.gdp_in = gdp_in;
    g_ctx.dory2_gdp_job.a_log = a_log;
    g_ctx.dory2_gdp_job.dt_bias = dt_bias;
    g_ctx.dory2_gdp_job.norm_w = norm_w;
    g_ctx.dory2_gdp_job.s_state = s_dsp;
    g_ctx.dory2_gdp_job.y_out = y_dsp;
    g_ctx.dory2_gdp_job.kn_scratch = kn_scr;
    g_ctx.dory2_gdp_job.qn_scratch = qn_scr;
    g_ctx.dory2_gdp_job.gram_scratch = gr_scr;
    g_ctx.dory2_gdp_job.n_v_heads = hv;
    g_ctx.dory2_gdp_job.d_v = dv;
    g_ctx.dory2_gdp_job.n_k_heads = hk;
    g_ctx.dory2_gdp_job.d_k = dk;
    g_ctx.dory2_gdp_job.writes = m;
    g_ctx.dory2_gdp_job.batch = batch;
    g_ctx.dory2_gdp_job.conv_stride = conv_ch;
    g_ctx.dory2_gdp_job.in_stride = in_stride;
    g_ctx.dory2_gdp_job.kn_thr_stride = kn_stride;
    g_ctx.dory2_gdp_job.qn_thr_stride = qn_stride;
    g_ctx.dory2_gdp_job.gram_thr_stride = gr_stride;
    g_ctx.dory2_gdp_job.eps = eps;
    dispatch_current_job();

    for (uint32_t t = 0u; t < batch; t++) {
        g_ctx.job_kind = JOB_KIND_DORY2_GDP;
        g_ctx.dory2_gdp_job.conv_out = conv_out + (size_t)t * conv_ch;
        g_ctx.dory2_gdp_job.gdp_in = gdp_in + (size_t)t * in_stride;
        g_ctx.dory2_gdp_job.s_state = s_dsp_b1;
        g_ctx.dory2_gdp_job.y_out = y_dsp_b1 + (size_t)t * vd;
        g_ctx.dory2_gdp_job.batch = 1u;
        dispatch_current_job();
    }

    transpose_s_dsp_to_host(s_dsp, s_back, hv, dv, dk);
    float y_err = max_abs_diff(y_dsp, y_ref, (size_t)batch * vd);
    float s_err = max_abs_diff(s_back, s_ref, (size_t)hv * dv * dk);
    float b1_y_err = max_abs_diff(y_dsp, y_dsp_b1, (size_t)batch * vd);
    float b1_s_err = max_abs_diff(s_dsp, s_dsp_b1, (size_t)hv * dk * dv);
    float mod_err = max_abs_diff(y_dsp, y_mod, (size_t)batch * vd);

    printf("GDP hv=%u hk=%u dk=%u dv=%u m=%u B=%u: y_err=%.3e s_err=%.3e b1_y=%.3e b1_s=%.3e mod_err=%.3e\n",
           hv, hk, dk, dv, m, batch, y_err, s_err, b1_y_err, b1_s_err, mod_err);
    if (y_err > 5e-4f || s_err > 5e-4f || b1_y_err > 1e-6f || b1_s_err > 1e-6f) {
        fprintf(stderr, "FAIL: GDP accuracy check failed\n");
        exit(1);
    }
    if (hk > 1u && hv > hk && mod_err < 0.1f) {
        fprintf(stderr, "FAIL: h %% hk mapping must diverge sharply (got %.3e)\n", mod_err);
        exit(2);
    }

    free(conv_out); free(gdp_in); free(a_log); free(dt_bias); free(norm_w);
    free(s_init); free(s_ref); free(s_mod); free(s_dsp); free(s_dsp_b1); free(s_back);
    free(y_ref); free(y_mod); free(y_dsp); free(y_dsp_b1);
    free(kn_scr); free(qn_scr); free(gr_scr);
}

static void test_conv_batch(uint32_t conv_ch, uint32_t in_stride, uint32_t batch, uint64_t seed) {
    rng_t rng = { seed };
    float *in_buf = (float *)xalloc_aligned(128, (size_t)batch * in_stride * sizeof(float));
    float *conv_w = (float *)xalloc_aligned(128, (size_t)conv_ch * 4u * sizeof(float));
    float *h_init = (float *)xalloc_aligned(128, (size_t)3u * conv_ch * sizeof(float));
    float *h_ref = (float *)xalloc_aligned(128, (size_t)3u * conv_ch * sizeof(float));
    float *h_dsp = (float *)xalloc_aligned(128, (size_t)3u * conv_ch * sizeof(float));
    float *h_b1 = (float *)xalloc_aligned(128, (size_t)3u * conv_ch * sizeof(float));
    float *out_ref = (float *)xalloc_aligned(128, (size_t)batch * conv_ch * sizeof(float));
    float *out_dsp = (float *)xalloc_aligned(128, (size_t)batch * conv_ch * sizeof(float));
    float *out_b1 = (float *)xalloc_aligned(128, (size_t)batch * conv_ch * sizeof(float));

    for (size_t i = 0u; i < (size_t)batch * in_stride; i++) in_buf[i] = rng_f32(&rng, 2.0f);
    for (size_t i = 0u; i < (size_t)conv_ch * 4u; i++) conv_w[i] = rng_f32(&rng, 0.8f);
    for (size_t i = 0u; i < (size_t)3u * conv_ch; i++) h_init[i] = rng_f32(&rng, 1.5f);

    memcpy(h_ref, h_init, (size_t)3u * conv_ch * sizeof(float));
    memcpy(h_dsp, h_init, (size_t)3u * conv_ch * sizeof(float));
    memcpy(h_b1, h_init, (size_t)3u * conv_ch * sizeof(float));

    for (uint32_t t = 0u; t < batch; t++) {
        const float *x = in_buf + (size_t)t * in_stride;
        float *y = out_ref + (size_t)t * conv_ch;
        for (uint32_t c = 0u; c < conv_ch; c++) {
            const float *wc = conv_w + (size_t)c * 4u;
            float a0 = h_ref[0u * conv_ch + c];
            float a1 = h_ref[1u * conv_ch + c];
            float a2 = h_ref[2u * conv_ch + c];
            float a3 = x[c];
            y[c] = ref_silu(wc[0] * a0 + wc[1] * a1 + wc[2] * a2 + wc[3] * a3);
            h_ref[0u * conv_ch + c] = a1;
            h_ref[1u * conv_ch + c] = a2;
            h_ref[2u * conv_ch + c] = a3;
        }
    }

    g_ctx.job_kind = JOB_KIND_DORY2_CONV_SILU;
    g_ctx.dory2_conv_job.in_base = in_buf;
    g_ctx.dory2_conv_job.conv_w = conv_w;
    g_ctx.dory2_conv_job.conv_hist = h_dsp;
    g_ctx.dory2_conv_job.out_base = out_dsp;
    g_ctx.dory2_conv_job.conv_ch = conv_ch;
    g_ctx.dory2_conv_job.in_stride = in_stride;
    g_ctx.dory2_conv_job.batch = batch;
    dispatch_current_job();

    for (uint32_t t = 0u; t < batch; t++) {
        g_ctx.job_kind = JOB_KIND_DORY2_CONV_SILU;
        g_ctx.dory2_conv_job.in_base = in_buf + (size_t)t * in_stride;
        g_ctx.dory2_conv_job.conv_hist = h_b1;
        g_ctx.dory2_conv_job.out_base = out_b1 + (size_t)t * conv_ch;
        g_ctx.dory2_conv_job.batch = 1u;
        dispatch_current_job();
    }

    float o_err = max_abs_diff(out_dsp, out_ref, (size_t)batch * conv_ch);
    float h_err = max_abs_diff(h_dsp, h_ref, (size_t)3u * conv_ch);
    float b1_err = max_abs_diff(out_dsp, out_b1, (size_t)batch * conv_ch);
    float b1_herr = max_abs_diff(h_dsp, h_b1, (size_t)3u * conv_ch);
    printf("CONV ch=%u stride=%u B=%u: out_err=%.3e hist_err=%.3e b1_out=%.3e b1_hist=%.3e\n",
           conv_ch, in_stride, batch, o_err, h_err, b1_err, b1_herr);
    if (o_err > 1e-4f || h_err > 1e-6f || b1_err > 1e-6f || b1_herr > 0.0f) {
        fprintf(stderr, "FAIL: conv check failed\n");
        exit(3);
    }

    free(in_buf); free(conv_w); free(h_init); free(h_ref); free(h_dsp); free(h_b1);
    free(out_ref); free(out_dsp); free(out_b1);
}

static void test_relu2_and_cond(void) {
    rng_t rng = { 0xCAFEBABE12345678ULL };
    for (uint32_t bi = 0u; bi < 2u; bi++) {
        uint32_t batch = bi == 0u ? 1u : 4u;
        uint32_t inter = 12288u;
        float *r_in = (float *)xalloc_aligned(128, (size_t)batch * inter * sizeof(float));
        float *r_ref = (float *)xalloc_aligned(128, (size_t)batch * inter * sizeof(float));
        for (size_t i = 0u; i < (size_t)batch * inter; i++) {
            float v = rng_f32(&rng, 3.0f);
            r_in[i] = v;
            float rv = v > 0.0f ? v : 0.0f;
            r_ref[i] = rv * rv;
        }
        dory2_run_cond_relu2(r_in, batch, inter);
        float re = max_abs_diff(r_in, r_ref, (size_t)batch * inter);
        printf("RELU2 dim=%u B=%u: err=%.3e\n", inter, batch, re);
        if (re > 1e-5f) {
            fprintf(stderr, "FAIL: relu2 err=%.3e\n", re);
            exit(4);
        }
        free(r_in); free(r_ref);

        uint32_t hs = 3072u;
        uint32_t rank = 256u;
        float eps = 1e-5f;
        float *h = (float *)xalloc_aligned(128, (size_t)batch * hs * sizeof(float));
        float *h_in = (float *)xalloc_aligned(128, (size_t)batch * hs * sizeof(float));
        float *st = (float *)xalloc_aligned(128, (size_t)batch * hs * sizeof(float));
        float *st_ref = (float *)xalloc_aligned(128, (size_t)batch * hs * sizeof(float));
        float *li = (float *)xalloc_aligned(128, (size_t)batch * hs * sizeof(float));
        float *li_ref = (float *)xalloc_aligned(128, (size_t)batch * hs * sizeof(float));
        float *x_dsp = (float *)xalloc_aligned(128, (size_t)batch * hs * sizeof(float));
        float *x_ref = (float *)xalloc_aligned(128, (size_t)batch * hs * sizeof(float));
        float *y = (float *)xalloc_aligned(128, (size_t)batch * hs * sizeof(float));
        float *nw = (float *)xalloc_aligned(128, (size_t)hs * sizeof(float));
        float *gm = (float *)xalloc_aligned(128, (size_t)hs * sizeof(float));
        float *bt = (float *)xalloc_aligned(128, (size_t)hs * sizeof(float));
        float *gt = (float *)xalloc_aligned(128, (size_t)hs * sizeof(float));
        float *im = (float *)xalloc_aligned(128, (size_t)hs * sizeof(float));
        float *spb = (float *)xalloc_aligned(128, (size_t)hs * sizeof(float));
        float *ba = (float *)xalloc_aligned(128, (size_t)hs * sizeof(float));
        float *ad = (float *)xalloc_aligned(128, (size_t)batch * rank * sizeof(float));
        float *ad_ref = (float *)xalloc_aligned(128, (size_t)batch * rank * sizeof(float));
        float *ag = (float *)xalloc_aligned(128, (size_t)rank * sizeof(float));

        for (size_t i = 0u; i < (size_t)batch * hs; i++) {
            h[i] = rng_f32(&rng, 2.0f);
            h_in[i] = rng_f32(&rng, 2.0f);
            st[i] = rng_f32(&rng, 2.0f);
            st_ref[i] = st[i];
            y[i] = rng_f32(&rng, 1.5f);
        }
        for (uint32_t i = 0u; i < hs; i++) {
            nw[i] = 1.0f + rng_f32(&rng, 0.2f);
            gm[i] = rng_f32(&rng, 0.3f);
            bt[i] = rng_f32(&rng, 0.3f);
            gt[i] = rng_f32(&rng, 0.3f);
            im[i] = rng_f32(&rng, 0.3f);
            spb[i] = rng_f32(&rng, 0.3f);
            ba[i] = ref_softplus(rng_f32(&rng, 0.6f) - 0.3f);
        }
        for (size_t i = 0u; i < (size_t)batch * rank; i++) {
            ad[i] = rng_f32(&rng, 2.0f);
            ad_ref[i] = ad[i];
        }
        for (uint32_t i = 0u; i < rank; i++) ag[i] = rng_f32(&rng, 0.5f);

        dory2_run_cond_norm_affine(x_dsp, h, nw, gm, bt, batch, hs, eps);
        for (uint32_t t = 0u; t < batch; t++) {
            ref_rmsnorm(h + (size_t)t * hs, nw, hs, eps, x_ref + (size_t)t * hs);
            for (uint32_t j = 0u; j < hs; j++) {
                x_ref[t * hs + j] = x_ref[t * hs + j] * (1.0f + gm[j]) + bt[j];
            }
        }
        float e_aff = max_abs_diff(x_dsp, x_ref, (size_t)batch * hs);

        dory2_run_cond_mul_vec(ad, ag, batch, rank);
        for (uint32_t t = 0u; t < batch; t++) {
            for (uint32_t r = 0u; r < rank; r++) ad_ref[t * rank + r] *= ag[r];
        }
        float e_mul = max_abs_diff(ad, ad_ref, (size_t)batch * rank);

        dory2_run_cond_add_gated(x_dsp, y, gt, batch, hs);
        for (uint32_t t = 0u; t < batch; t++) {
            for (uint32_t j = 0u; j < hs; j++) x_ref[t * hs + j] += y[t * hs + j] * (1.0f + gt[j]);
        }
        float e_add = max_abs_diff(x_dsp, x_ref, (size_t)batch * hs);

        float e_entry = 0.0f;
        for (uint32_t k = 0u; k < 2u; k++) {
            dory2_run_cond_loop_entry(x_dsp, li, st, h_in, nw, gm, bt, im, batch, hs, k, eps);
            for (uint32_t t = 0u; t < batch; t++) {
                for (uint32_t j = 0u; j < hs; j++) li_ref[t * hs + j] = st[t * hs + j] + h_in[t * hs + j];
                if (k == 0u) {
                    memcpy(x_ref + (size_t)t * hs, li_ref + (size_t)t * hs, (size_t)hs * sizeof(float));
                } else {
                    ref_rmsnorm(li_ref + (size_t)t * hs, nw, hs, eps, x_ref + (size_t)t * hs);
                    for (uint32_t j = 0u; j < hs; j++) {
                        x_ref[t * hs + j] = x_ref[t * hs + j] * (1.0f + gm[j]) + bt[j] + im[j] * h_in[t * hs + j];
                    }
                }
            }
            float d1 = max_abs_diff(x_dsp, x_ref, (size_t)batch * hs);
            float d2 = max_abs_diff(li, li_ref, (size_t)batch * hs);
            if (d1 > e_entry) e_entry = d1;
            if (d2 > e_entry) e_entry = d2;
        }

        float e_exit = 0.0f;
        for (uint32_t k = 0u; k < 2u; k++) {
            dory2_run_cond_loop_exit(st, h, y, spb, ba, gt, batch, hs, k);
            float k0b = (k == 0u) ? 1.0f : 0.0f;
            for (uint32_t t = 0u; t < batch; t++) {
                for (uint32_t j = 0u; j < hs; j++) {
                    float beta = ref_sigmoid(y[t * hs + j] + spb[j]) * ba[j];
                    float nv = st_ref[t * hs + j] + beta * (h[t * hs + j] - st_ref[t * hs + j]);
                    st_ref[t * hs + j] += (k0b + gt[j]) * (nv - st_ref[t * hs + j]);
                }
            }
            float d = max_abs_diff(st, st_ref, (size_t)batch * hs);
            if (d > e_exit) e_exit = d;
        }

        printf("COND B=%u: norm_aff=%.3e mul_vec=%.3e add_gate=%.3e entry=%.3e exit=%.3e\n",
               batch, e_aff, e_mul, e_add, e_entry, e_exit);
        if (e_aff > 1e-5f || e_mul > 1e-6f || e_add > 1e-5f || e_entry > 1e-5f || e_exit > 2e-5f) {
            fprintf(stderr, "FAIL: conditioning check failed\n");
            exit(5);
        }

        free(h); free(h_in); free(st); free(st_ref); free(li); free(li_ref);
        free(x_dsp); free(x_ref); free(y); free(nw); free(gm); free(bt);
        free(gt); free(im); free(spb); free(ba); free(ad); free(ad_ref); free(ag);
    }
}

static void quant_q4_soa_ref(
    const float *w, uint32_t rows, uint32_t cols, uint8_t *qs, uint16_t *sc
) {
    uint32_t ng = cols >> 5;
    size_t q_stride = cols >> 1;
    for (uint32_t r = 0u; r < rows; r++) {
        uint8_t *qr = qs + (size_t)r * q_stride;
        uint16_t *sr = sc + (size_t)r * ng;
        for (uint32_t g = 0u; g < ng; g++) {
            const float *src = w + (size_t)r * cols + (size_t)g * 32u;
            float amax = 0.0f;
            for (uint32_t i = 0u; i < 32u; i++) {
                float a = fabsf(src[i]);
                if (a > amax) amax = a;
            }
            float scale = amax > 0.0f ? (amax / 7.0f) : 0.0f;
            float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
            sr[g] = emu_f32_to_f16_bits(scale);
            for (uint32_t i = 0u; i < 16u; i++) {
                int q0 = (int)lrintf(src[i] * inv) + 8;
                int q1 = (int)lrintf(src[i + 16u] * inv) + 8;
                if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
                if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
                qr[(size_t)g * 16u + i] = (uint8_t)(q0 | (q1 << 4));
            }
        }
    }
}

static void ref_q4_gemm(
    const uint8_t *qs, const uint16_t *sc, const float *x,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out
) {
    uint32_t ng = cols >> 5;
    size_t q_stride = cols >> 1;
    for (uint32_t t = 0u; t < batch; t++) {
        const float *xt = x + (size_t)t * cols;
        float *ot = out + (size_t)t * rows;
        for (uint32_t r = 0u; r < rows; r++) {
            const uint8_t *qr = qs + (size_t)r * q_stride;
            const uint16_t *sr = sc + (size_t)r * ng;
            double acc = 0.0;
            for (uint32_t g = 0u; g < ng; g++) {
                float ws = f16_bits_to_f32(sr[g]);
                const float *xg = xt + (size_t)g * 32u;
                double gsum = 0.0;
                for (uint32_t i = 0u; i < 16u; i++) {
                    uint8_t b = qr[(size_t)g * 16u + i];
                    int q0 = (int)(b & 0x0fu) - 8;
                    int q1 = (int)(b >> 4) - 8;
                    gsum += (double)q0 * (double)xg[i] + (double)q1 * (double)xg[i + 16u];
                }
                acc += gsum * (double)ws;
            }
            ot[r] = (float)acc;
        }
    }
}

static void test_q4_shape(const char *label, uint32_t rows, uint32_t cols, uint32_t batch, uint32_t striped, uint64_t seed) {
    rng_t rng = { seed };
    float *w = (float *)xalloc_aligned(128, (size_t)rows * cols * sizeof(float));
    float *x = (float *)xalloc_aligned(128, (size_t)batch * cols * sizeof(float));
    float *out_ref = (float *)xalloc_aligned(128, (size_t)batch * rows * sizeof(float));
    float *out_dsp = (float *)xalloc_aligned(128, (size_t)batch * rows * sizeof(float));
    uint8_t *qs = (uint8_t *)xalloc_aligned(128, (size_t)rows * (cols >> 1));
    uint8_t *qs_st = (uint8_t *)xalloc_aligned(128, (size_t)rows * (cols >> 1));
    uint16_t *sc = (uint16_t *)xalloc_aligned(128, (size_t)rows * (cols >> 5) * sizeof(uint16_t));

    float scale = 0.5f / sqrtf((float)cols);
    for (size_t i = 0u; i < (size_t)rows * cols; i++) w[i] = rng_f32(&rng, scale);
    for (size_t i = 0u; i < (size_t)batch * cols; i++) x[i] = rng_f32(&rng, 1.0f);
    quant_q4_soa_ref(w, rows, cols, qs, sc);
    ref_q4_gemm(qs, sc, x, rows, cols, batch, out_ref);
    if (striped) {
        q4_stripe_rearrange_weights(qs_st, qs, rows, cols);
    }

    uint32_t qm = striped ? QMASK_Q4_STRIPE : QMASK_Q4;
    dory2_quant_mat(x, batch, cols, qm, 0u);
    dory2_run_mat(MAT_DTYPE_Q4_G32, striped, striped ? qs_st : qs, NULL, sc, rows, cols, batch, out_dsp);

    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < (size_t)batch * rows; i++) {
        dot += (double)out_ref[i] * (double)out_dsp[i];
        na += (double)out_ref[i] * (double)out_ref[i];
        nb += (double)out_dsp[i] * (double)out_dsp[i];
    }
    double cos_sim = dot / sqrt(na * nb);
    float err = max_abs_diff(out_ref, out_dsp, (size_t)batch * rows);
    printf("Q4 %-10s %ux%u B=%u striped=%u: max_err=%.4e cos=%.6f\n",
           label, rows, cols, batch, striped, err, cos_sim);
    if (cos_sim < 0.999) {
        fprintf(stderr, "FAIL: Q4 shape %s cos=%.6f\n", label, cos_sim);
        exit(6);
    }

    free(w); free(x); free(out_ref); free(out_dsp); free(qs); free(qs_st); free(sc);
}

int main(void) {
    uint32_t init_in[4] = { 4u, 8u * 1024u * 1024u, 0u, 0u };
    uint64_t init_out[6] = { 0u, 0u, 0u, 0u, 0u, 0u };
    remote_arg pra[2];
    pra[0].buf.pv = init_in;
    pra[0].buf.nLen = sizeof(init_in);
    pra[1].buf.pv = init_out;
    pra[1].buf.nLen = sizeof(init_out);
    if (aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(2, 1, 1), pra) != 0) {
        fprintf(stderr, "FAIL: op_init failed\n");
        return 10;
    }

    test_gdp_batch(96u, 32u, 8u, 64u, 3u, 1u, 0x1111ULL);
    test_gdp_batch(96u, 32u, 8u, 64u, 3u, 4u, 0x2222ULL);
    test_gdp_batch(96u, 32u, 8u, 64u, 3u, 32u, 0x3333ULL);
    test_gdp_batch(8u, 32u, 2u, 64u, 3u, 4u, 0x4444ULL);

    test_conv_batch(11264u, 14720u, 1u, 0x5555ULL);
    test_conv_batch(11264u, 14720u, 4u, 0x6666ULL);
    test_conv_batch(11264u, 14720u, 32u, 0x7777ULL);

    test_relu2_and_cond();

    test_q4_shape("ad_down", 256u, 3072u, 1u, 0u, 0x8001ULL);
    test_q4_shape("ad_down", 256u, 3072u, 4u, 0u, 0x8002ULL);
    test_q4_shape("ad_up", 3072u, 256u, 1u, 0u, 0x8003ULL);
    test_q4_shape("ad_up", 3072u, 256u, 4u, 0u, 0x8004ULL);
    test_q4_shape("gdp_in", 14720u, 3072u, 1u, 0u, 0x8005ULL);
    test_q4_shape("gdp_out", 3072u, 3072u, 4u, 0u, 0x8006ULL);
    test_q4_shape("ffn_up", 12288u, 3072u, 1u, 0u, 0x8007ULL);
    test_q4_shape("ffn_down", 3072u, 12288u, 1u, 1u, 0x8008ULL);
    test_q4_shape("ffn_down", 3072u, 12288u, 4u, 1u, 0x8009ULL);

    aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(5, 0, 0), NULL);
    printf("ALL DORY2 KERNEL VERIFIER CHECKS PASSED\n");
    return 0;
}
