#define _GNU_SOURCE
#define AEGON_HMX_HOST_SIM 1
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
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

    float *in_inplace = (float *)xalloc_aligned(128, (size_t)batch * in_stride * sizeof(float));
    float *h_inplace = (float *)xalloc_aligned(128, (size_t)3u * conv_ch * sizeof(float));
    memcpy(in_inplace, in_buf, (size_t)batch * in_stride * sizeof(float));
    memcpy(h_inplace, h_init, (size_t)3u * conv_ch * sizeof(float));
    g_ctx.job_kind = JOB_KIND_DORY2_CONV_SILU;
    g_ctx.dory2_conv_job.in_base = in_inplace;
    g_ctx.dory2_conv_job.conv_w = conv_w;
    g_ctx.dory2_conv_job.conv_hist = h_inplace;
    g_ctx.dory2_conv_job.out_base = in_inplace;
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
    float ip_err = 0.0f;
    float ip_tail_err = 0.0f;
    for (uint32_t t = 0u; t < batch; t++) {
        float d1 = max_abs_diff(in_inplace + (size_t)t * in_stride, out_dsp + (size_t)t * conv_ch, conv_ch);
        if (d1 > ip_err) ip_err = d1;
        float d2 = max_abs_diff(in_inplace + (size_t)t * in_stride + conv_ch, in_buf + (size_t)t * in_stride + conv_ch, in_stride - conv_ch);
        if (d2 > ip_tail_err) ip_tail_err = d2;
    }
    float ip_herr = max_abs_diff(h_inplace, h_dsp, (size_t)3u * conv_ch);
    printf("CONV ch=%u stride=%u B=%u: out_err=%.3e hist_err=%.3e b1_out=%.3e b1_hist=%.3e ip_err=%.3e ip_tail=%.3e\n",
           conv_ch, in_stride, batch, o_err, h_err, b1_err, b1_herr, ip_err, ip_tail_err);
    if (o_err > 1e-4f || h_err > 1e-6f || b1_err > 1e-6f || b1_herr > 0.0f || ip_err > 0.0f || ip_tail_err > 0.0f || ip_herr > 0.0f) {
        fprintf(stderr, "FAIL: conv check failed\n");
        exit(3);
    }

    free(in_buf); free(conv_w); free(h_init); free(h_ref); free(h_dsp); free(h_b1);
    free(in_inplace); free(h_inplace);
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

static void *xalloc_low32(size_t bytes) {
    size_t sz = (bytes + 4095u) & ~(size_t)4095u;
    if (sz == 0u) sz = 4096u;
    void *p = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0);
    if (p == MAP_FAILED || !p || ((uintptr_t)p + sz) > 0xffffffffULL) {
        fprintf(stderr, "FAIL: mmap MAP_32BIT %zu bytes failed\n", sz);
        exit(98);
    }
    memset(p, 0, sz);
    return p;
}

static size_t d2_align128(size_t v) {
    return (v + 127u) & ~(size_t)127u;
}

static uint32_t d2_alloc_f32(uint8_t *buf, size_t *cur, uint32_t n, rng_t *rng, float scale, float bias) {
    *cur = d2_align128(*cur);
    uint32_t off = (uint32_t)*cur;
    float *p = (float *)(buf + off);
    for (uint32_t i = 0u; i < n; i++) p[i] = rng_f32(rng, scale) + bias;
    *cur += (size_t)n * sizeof(float);
    return off;
}

static void d2_alloc_q4(
    uint8_t *buf, size_t *cur, uint32_t rows, uint32_t cols, uint32_t striped, rng_t *rng,
    uint32_t *qs_off, uint32_t *sc_off
) {
    float *w = (float *)xalloc_aligned(128, (size_t)rows * cols * sizeof(float));
    float sc = 0.45f / sqrtf((float)cols);
    for (size_t i = 0u; i < (size_t)rows * cols; i++) w[i] = rng_f32(rng, sc);
    size_t q_bytes = (size_t)rows * (cols >> 1);
    size_t s_bytes = (size_t)rows * (cols >> 5) * sizeof(uint16_t);
    uint8_t *qs_tmp = (uint8_t *)xalloc_aligned(128, q_bytes);
    *cur = d2_align128(*cur);
    *qs_off = (uint32_t)*cur;
    *cur += q_bytes;
    *cur = d2_align128(*cur);
    *sc_off = (uint32_t)*cur;
    *cur += s_bytes;
    quant_q4_soa_ref(w, rows, cols, qs_tmp, (uint16_t *)(buf + *sc_off));
    if (striped) {
        q4_stripe_rearrange_weights(buf + *qs_off, qs_tmp, rows, cols);
    } else {
        memcpy(buf + *qs_off, qs_tmp, q_bytes);
    }
    free(qs_tmp);
    free(w);
}

static double d2_rel_rms(const float *a, const float *b, size_t n) {
    double se = 0.0, sr = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = (double)a[i] - (double)b[i];
        se += d * d;
        sr += (double)b[i] * (double)b[i];
    }
    return sr > 0.0 ? sqrt(se / sr) : sqrt(se);
}

static int d2_init_hmx(uint32_t hmx_flags) {
    uint32_t init_in[4] = { 4u, 8u * 1024u * 1024u, 0u, hmx_flags };
    uint64_t init_out[6] = { 0u, 0u, 0u, 0u, 0u, 0u };
    remote_arg pra[2];
    pra[0].buf.pv = init_in;
    pra[0].buf.nLen = sizeof(init_in);
    pra[1].buf.pv = init_out;
    pra[1].buf.nLen = sizeof(init_out);
    if (aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(2, 1, 1), pra) != 0) return -1;
    return ((init_out[5] >> 40) & 1ULL) ? 1 : 0;
}

static void test_dory2_step_hmx_and_fallbacks(void) {
    rng_t rng = { 0xD021BEEF55AA3311ULL };
    const uint32_t hs = 256u;
    const uint32_t inter = 512u;
    const uint32_t vocab = 320u;
    const uint32_t n_heads = 4u;
    const uint32_t n_kv = 2u;
    const uint32_t hd = 64u;
    const uint32_t q_dim = n_heads * hd;
    const uint32_t kv_dim = n_kv * hd;
    const uint32_t hv = 8u;
    const uint32_t dv = 32u;
    const uint32_t hk = 2u;
    const uint32_t dk = 64u;
    const uint32_t m = 3u;
    const uint32_t vd = hv * dv;
    const uint32_t kd = hk * dk;
    const uint32_t conv_ch = m * (vd + kd) + kd;
    const uint32_t gdp_in_rows = conv_ch + vd + m * hv + hv;
    const uint32_t rank = 256u;
    const uint32_t loops = 2u;
    const uint32_t max_loops = 2u;
    const uint32_t cond_rows = 3u;
    const uint32_t kv_cap = 160u;
    const uint32_t total_b = 64u;

    const uint32_t kinds[9] = {
        DORY2_LAYER_GDP, DORY2_LAYER_ATTN, DORY2_LAYER_MLP,
        DORY2_LAYER_GDP, DORY2_LAYER_ATTN, DORY2_LAYER_MLP,
        DORY2_LAYER_GDP, DORY2_LAYER_ATTN, DORY2_LAYER_MLP
    };

    size_t slab_sz = 4u * 1024u * 1024u;
    uint8_t *slab = (uint8_t *)xalloc_low32(slab_sz);
    size_t seam_sz = 1024u * 1024u;
    uint8_t *seam = (uint8_t *)xalloc_low32(seam_sz);
    size_t vl_sz = 16384u;
    dory2_layer_desc_t *vl_base = (dory2_layer_desc_t *)xalloc_low32(vl_sz);

    size_t sc = 0u;
    dory2_layer_desc_t phys[9];
    memset(phys, 0, sizeof(phys));
    for (uint32_t l = 0u; l < 9u; l++) {
        phys[l].kind = kinds[l];
        phys[l].slab_dsp_va = (uint32_t)(uintptr_t)slab;
        phys[l].norm_off = d2_alloc_f32(slab, &sc, hs, &rng, 0.1f, 1.0f);
        if (l >= 3u) {
            phys[l].flags = DORY2_VL_FLAG_HAS_COND;
            phys[l].cond_gamma_off = d2_alloc_f32(slab, &sc, hs, &rng, 0.08f, 0.0f);
            phys[l].cond_beta_off  = d2_alloc_f32(slab, &sc, hs, &rng, 0.05f, 0.0f);
            phys[l].cond_gate_off  = d2_alloc_f32(slab, &sc, hs, &rng, 0.08f, 0.0f);
            phys[l].cond_ag_off    = d2_alloc_f32(slab, &sc, rank, &rng, 0.1f, 0.0f);
            d2_alloc_q4(slab, &sc, rank, hs, 0u, &rng, &phys[l].down_qs_off, &phys[l].down_sc_off);
            d2_alloc_q4(slab, &sc, hs, rank, 0u, &rng, &phys[l].up_qs_off, &phys[l].up_sc_off);
        }
        if (kinds[l] == DORY2_LAYER_GDP) {
            d2_alloc_q4(slab, &sc, gdp_in_rows, hs, 0u, &rng, &phys[l].w0_qs_off, &phys[l].w0_sc_off);
            d2_alloc_q4(slab, &sc, hs, vd, 0u, &rng, &phys[l].w1_qs_off, &phys[l].w1_sc_off);
            phys[l].gdp_conv_off    = d2_alloc_f32(slab, &sc, conv_ch * 4u, &rng, 0.25f, 0.0f);
            phys[l].gdp_a_log_off   = d2_alloc_f32(slab, &sc, hv, &rng, 0.4f, -1.5f);
            phys[l].gdp_dt_bias_off = d2_alloc_f32(slab, &sc, hv, &rng, 0.4f, -0.5f);
            phys[l].gdp_norm_off    = d2_alloc_f32(slab, &sc, vd, &rng, 0.1f, 1.0f);
        } else if (kinds[l] == DORY2_LAYER_ATTN) {
            d2_alloc_q4(slab, &sc, q_dim, hs, 0u, &rng, &phys[l].w0_qs_off, &phys[l].w0_sc_off);
            d2_alloc_q4(slab, &sc, kv_dim, hs, 0u, &rng, &phys[l].w1_qs_off, &phys[l].w1_sc_off);
            d2_alloc_q4(slab, &sc, kv_dim, hs, 0u, &rng, &phys[l].w2_qs_off, &phys[l].w2_sc_off);
            d2_alloc_q4(slab, &sc, hs, q_dim, 0u, &rng, &phys[l].w3_qs_off, &phys[l].w3_sc_off);
        } else {
            uint32_t dn_st = (l == 5u) ? 1u : 0u;
            d2_alloc_q4(slab, &sc, inter, hs, 0u, &rng, &phys[l].w0_qs_off, &phys[l].w0_sc_off);
            d2_alloc_q4(slab, &sc, hs, inter, dn_st, &rng, &phys[l].w1_qs_off, &phys[l].w1_sc_off);
            if (dn_st) phys[l].mat_dtypes |= (1u << (MAT_STRIPE_BIT_BASE + 1u));
        }
    }

    size_t smc = 0u;
    dory2_step_desc_t D;
    memset(&D, 0, sizeof(D));
    D.subop = DORY2_SUBOP_STEP;
    D.loops = loops;
    D.n_input_layers = 3u;
    D.n_recurrent_layers = 3u;
    D.n_output_layers = 3u;
    D.hidden_size = hs;
    D.intermediate_size = inter;
    D.vocab_size = vocab;
    D.num_heads = n_heads;
    D.num_kv_heads = n_kv;
    D.head_dim = hd;
    D.kv_capacity = kv_cap;
    D.gdp_value_heads = hv;
    D.gdp_value_dim = dv;
    D.gdp_key_heads = hk;
    D.gdp_key_dim = dk;
    D.gdp_writes = m;
    D.conv_kernel = 4u;
    D.adapter_rank = rank;
    D.max_loops = max_loops;
    D.rms_norm_eps = 1e-5f;
    D.vlayers_dsp_va = (uint32_t)(uintptr_t)vl_base;
    D.seam_dsp_va = (uint32_t)(uintptr_t)seam;
    D.entry_norm_off = d2_alloc_f32(seam, &smc, hs, &rng, 0.1f, 1.0f);
    D.base_alpha_off = d2_alloc_f32(seam, &smc, hs, &rng, 0.1f, 0.5f);
    D.entry_gamma_off = d2_alloc_f32(seam, &smc, cond_rows * hs, &rng, 0.08f, 0.0f);
    D.entry_beta_off = d2_alloc_f32(seam, &smc, cond_rows * hs, &rng, 0.05f, 0.0f);
    D.input_mix_off = d2_alloc_f32(seam, &smc, cond_rows * hs, &rng, 0.08f, 0.0f);
    D.exit_gate_off = d2_alloc_f32(seam, &smc, cond_rows * hs, &rng, 0.08f, 0.0f);
    D.state_proj_bias_off = d2_alloc_f32(seam, &smc, hs, &rng, 0.05f, 0.0f);
    D.output_norm_off = d2_alloc_f32(seam, &smc, hs, &rng, 0.1f, 1.0f);
    d2_alloc_q4(seam, &smc, hs, hs, 0u, &rng, &D.state_proj_qs_off, &D.state_proj_sc_off);

    uint32_t vseq[12] = { 0u, 1u, 2u, 3u, 4u, 5u, 3u, 4u, 5u, 6u, 7u, 8u };
    size_t kv_q8_bytes = d2_align128(kv_q8_tensor_bytes(n_kv, kv_cap, hd));
    size_t kv_f16_bytes = d2_align128((size_t)n_kv * kv_cap * hd * 2u);
    size_t kv_slot_bytes = (kv_q8_bytes > kv_f16_bytes) ? kv_q8_bytes : kv_f16_bytes;
    size_t st_cur = 0u;
    for (uint32_t i = 0u; i < 12u; i++) {
        vl_base[i] = phys[vseq[i]];
        if (vl_base[i].kind == DORY2_LAYER_GDP) {
            st_cur = d2_align128(st_cur);
            vl_base[i].state0_off = (uint32_t)st_cur;
            st_cur += (size_t)3u * conv_ch * sizeof(float);
            st_cur = d2_align128(st_cur);
            vl_base[i].state1_off = (uint32_t)st_cur;
            st_cur += (size_t)hv * dk * dv * sizeof(float);
        } else if (vl_base[i].kind == DORY2_LAYER_ATTN) {
            st_cur = d2_align128(st_cur);
            vl_base[i].state0_off = (uint32_t)st_cur;
            st_cur += kv_slot_bytes;
            st_cur = d2_align128(st_cur);
            vl_base[i].state1_off = (uint32_t)st_cur;
            st_cur += kv_slot_bytes;
        }
    }
    size_t state_sz = (st_cur + 4095u) & ~(size_t)4095u;
    uint8_t *state_buf = (uint8_t *)xalloc_low32(state_sz);
    D.state_dsp_va = (uint32_t)(uintptr_t)state_buf;

    float *h_in = (float *)xalloc_aligned(128, (size_t)total_b * hs * sizeof(float));
    for (size_t i = 0u; i < (size_t)total_b * hs; i++) h_in[i] = rng_f32(&rng, 0.8f);
    float *out_hvx = (float *)xalloc_aligned(128, (size_t)total_b * hs * sizeof(float));
    float *out_hmx = (float *)xalloc_aligned(128, (size_t)total_b * hs * sizeof(float));
    float *out_noattn = (float *)xalloc_aligned(128, (size_t)total_b * hs * sizeof(float));
    float *out_fail_mat = (float *)xalloc_aligned(128, (size_t)total_b * hs * sizeof(float));
    float *out_post_fail = (float *)xalloc_aligned(128, (size_t)total_b * hs * sizeof(float));
    float *out_fail_attn = (float *)xalloc_aligned(128, (size_t)total_b * hs * sizeof(float));
    float *out_b4_off = (float *)xalloc_aligned(128, 4u * hs * sizeof(float));
    float *out_b4_on = (float *)xalloc_aligned(128, 4u * hs * sizeof(float));
    float *out_f16_hvx = (float *)xalloc_aligned(128, (size_t)total_b * hs * sizeof(float));
    float *out_f16_hmx = (float *)xalloc_aligned(128, (size_t)total_b * hs * sizeof(float));
    aegon_top2_t top2;
    uint64_t stats[20];

    #define RUN_D2_CHUNK(flags_val, pos0_val, batch_val, in_ptr, out_ptr) do { \
        D.flags = (flags_val); D.pos0 = (pos0_val); D.batch = (batch_val); \
        memset(stats, 0, sizeof(stats)); \
        remote_arg _p[5]; \
        _p[0].buf.pv = &D; _p[0].buf.nLen = sizeof(D); \
        _p[1].buf.pv = (void *)(in_ptr); _p[1].buf.nLen = (batch_val) * hs * 4u; \
        _p[2].buf.pv = (void *)(out_ptr); _p[2].buf.nLen = (batch_val) * hs * 4u; \
        _p[3].buf.pv = &top2; _p[3].buf.nLen = sizeof(top2); \
        _p[4].buf.pv = stats; _p[4].buf.nLen = sizeof(stats); \
        int _rc = aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(31, 2, 3), _p); \
        if (_rc != 0) { fprintf(stderr, "FAIL: op_run_dory2_step rc=%d\n", _rc); exit(20); } \
    } while (0)

    uint32_t q8_all = DORY2_STEP_FLAG_KV_Q8 | DORY2_STEP_FLAG_ALL_NORM_OUT;
    if (d2_init_hmx(0u) != 0) { fprintf(stderr, "FAIL: HMX off init\n"); exit(21); }
    memset(state_buf, 0, state_sz);
    RUN_D2_CHUNK(q8_all, 0u, 32u, h_in, out_hvx);
    if (stats[7] != 0u || stats[8] != 0u) { fprintf(stderr, "FAIL: HVX-only used HMX\n"); exit(22); }
    RUN_D2_CHUNK(q8_all, 32u, 32u, h_in + 32u * hs, out_hvx + 32u * hs);
    memset(state_buf, 0, state_sz);
    RUN_D2_CHUNK(q8_all, 0u, 4u, h_in, out_b4_off);

    if (d2_init_hmx(1u) != 1) { fprintf(stderr, "FAIL: HMX on init\n"); exit(23); }
    memset(state_buf, 0, state_sz);
    RUN_D2_CHUNK(q8_all, 0u, total_b, h_in, out_hmx);
    double rms_hmx = d2_rel_rms(out_hmx, out_hvx, (size_t)total_b * hs);
    printf("DORY2_STEP HMX B=%u vs HVX B=32: relRMS=%.5f hmx_ran=%llu hmx_fb=%llu\n",
           total_b, rms_hmx, (unsigned long long)stats[7], (unsigned long long)stats[8]);
    if (stats[7] == 0u || stats[8] != 0u || !(rms_hmx < 3.0e-2)) {
        fprintf(stderr, "FAIL: Dory2 HMX B=%u check failed\n", total_b);
        exit(24);
    }

    memset(state_buf, 0, state_sz);
    RUN_D2_CHUNK(q8_all, 0u, 4u, h_in, out_b4_on);
    if (stats[7] != 0u || stats[8] != 0u || memcmp(out_b4_on, out_b4_off, 4u * hs * sizeof(float)) != 0) {
        fprintf(stderr, "FAIL: Dory2 B=4 guard violated\n");
        exit(25);
    }
    printf("DORY2_STEP B=4 guard: 0-bit identical to HMX-off (hmx_ran=0)\n");

    if (d2_init_hmx(1u | 2u) != 1 || g_hmx.attn_enabled != 0u) {
        fprintf(stderr, "FAIL: HMX attn=0 init\n");
        exit(26);
    }
    memset(state_buf, 0, state_sz);
    RUN_D2_CHUNK(q8_all, 0u, total_b, h_in, out_noattn);
    double rms_noattn = d2_rel_rms(out_noattn, out_hvx, (size_t)total_b * hs);
    printf("DORY2_STEP HMX (attn=off) B=%u: relRMS=%.5f hmx_ran=%llu attn_hmx=%llu\n",
           total_b, rms_noattn, (unsigned long long)stats[7], (unsigned long long)stats[14]);
    if (stats[7] == 0u || stats[8] != 0u || stats[14] != 0u || !(rms_noattn < 3.0e-2)) {
        fprintf(stderr, "FAIL: Dory2 HMX attn=off check failed\n");
        exit(27);
    }

    if (d2_init_hmx(1u) != 1) { fprintf(stderr, "FAIL: HMX re-enable init\n"); exit(28); }
    memset(state_buf, 0, state_sz);
    g_hmx_sim_fail_after = 6;
    RUN_D2_CHUNK(q8_all, 0u, total_b, h_in, out_fail_mat);
    double rms_fmat = d2_rel_rms(out_fail_mat, out_hvx, (size_t)total_b * hs);
    printf("DORY2_STEP FORCED_MID_MAT_FAIL: relRMS=%.5f hmx_ran=%llu hmx_fb=%llu hmx_ok=%d\n",
           rms_fmat, (unsigned long long)stats[7], (unsigned long long)stats[8], hmx_is_ready());
    if (stats[8] != 1u || hmx_is_ready() || !(rms_fmat < 3.0e-2)) {
        fprintf(stderr, "FAIL: Dory2 forced mid-mat fail check failed\n");
        exit(29);
    }

    memset(state_buf, 0, state_sz);
    RUN_D2_CHUNK(q8_all, 0u, total_b, h_in, out_post_fail);
    double rms_post = d2_rel_rms(out_post_fail, out_hvx, (size_t)total_b * hs);
    printf("DORY2_STEP POST_FAIL_HVX B=%u vs HVX B=32: relRMS=%.8f hmx_ran=%llu hmx_fb=%llu\n",
           total_b, rms_post, (unsigned long long)stats[7], (unsigned long long)stats[8]);
    if (stats[7] != 0u || stats[8] != 0u || memcmp(out_post_fail, out_hvx, (size_t)total_b * hs * sizeof(float)) != 0) {
        fprintf(stderr, "FAIL: post-fail HVX B=%u was not 0-bit identical to HVX B=32\n", total_b);
        exit(30);
    }

    if (d2_init_hmx(1u) != 1) { fprintf(stderr, "FAIL: HMX re-enable for attn fail\n"); exit(31); }
    memset(state_buf, 0, state_sz);
    g_hmx_attn_sim_fail_after = 1;
    RUN_D2_CHUNK(q8_all, 0u, total_b, h_in, out_fail_attn);
    double rms_fattn = d2_rel_rms(out_fail_attn, out_hvx, (size_t)total_b * hs);
    printf("DORY2_STEP FORCED_MID_ATTN_FAIL: relRMS=%.5f hmx_ran=%llu hmx_fb=%llu hmx_ok=%d\n",
           rms_fattn, (unsigned long long)stats[7], (unsigned long long)stats[8], hmx_is_ready());
    if (stats[8] != 1u || hmx_is_ready() || !(rms_fattn < 3.0e-2)) {
        fprintf(stderr, "FAIL: Dory2 forced mid-attn fail check failed\n");
        exit(32);
    }

    uint32_t f16_all = DORY2_STEP_FLAG_ALL_NORM_OUT;
    if (d2_init_hmx(0u) != 0) { fprintf(stderr, "FAIL: HMX off for F16 KV\n"); exit(33); }
    memset(state_buf, 0, state_sz);
    RUN_D2_CHUNK(f16_all, 0u, 32u, h_in, out_f16_hvx);
    RUN_D2_CHUNK(f16_all, 32u, 32u, h_in + 32u * hs, out_f16_hvx + 32u * hs);

    if (d2_init_hmx(1u) != 1) { fprintf(stderr, "FAIL: HMX on for F16 KV\n"); exit(34); }
    memset(state_buf, 0, state_sz);
    RUN_D2_CHUNK(f16_all, 0u, total_b, h_in, out_f16_hmx);
    double rms_f16 = d2_rel_rms(out_f16_hmx, out_f16_hvx, (size_t)total_b * hs);
    printf("DORY2_STEP HMX F16-KV B=%u: relRMS=%.5f hmx_ran=%llu attn_hmx=%llu\n",
           total_b, rms_f16, (unsigned long long)stats[7], (unsigned long long)stats[14]);
    if (stats[7] == 0u || stats[8] != 0u || stats[14] != 0u || !(rms_f16 < 3.0e-2)) {
        fprintf(stderr, "FAIL: Dory2 F16-KV HMX check failed\n");
        exit(35);
    }
    #undef RUN_D2_CHUNK

    munmap(slab, slab_sz);
    munmap(seam, seam_sz);
    munmap(vl_base, vl_sz);
    munmap(state_buf, state_sz);
    free(h_in); free(out_hvx); free(out_hmx); free(out_noattn);
    free(out_fail_mat); free(out_post_fail); free(out_fail_attn);
    free(out_b4_off); free(out_b4_on); free(out_f16_hvx); free(out_f16_hmx);
}

static void test_q4_stripe_3072_bit_exact(void) {
    const uint32_t cols = 3072u;
    const uint32_t q_stride = cols >> 1;
    const uint32_t n_groups = cols >> 5;
    const uint32_t rows_list[] = { 1u, 2u, 3u, 5u, 17u, 31u, 32u, 33u, 63u, 64u, 65u, 97u };
    const uint32_t batches[]   = { 1u, 2u, 3u, 4u, 5u, 8u };
    const uint32_t max_b = 8u;
    uint64_t total_vals = 0ULL;

    float *x_all = (float *)xalloc_aligned(128u, (size_t)max_b * cols * sizeof(float));
    for (uint32_t ri = 0u; ri < (uint32_t)(sizeof(rows_list) / sizeof(rows_list[0])); ri++) {
        uint32_t rows = rows_list[ri];
        size_t q_bytes = (size_t)rows * q_stride;
        size_t sc_bytes = (size_t)rows * n_groups * sizeof(uint16_t);
        uint8_t *qs_leg = (uint8_t *)xalloc_aligned(128u, q_bytes);
        uint8_t *qs_str = (uint8_t *)xalloc_aligned(128u, q_bytes);
        uint16_t *sc    = (uint16_t *)xalloc_aligned(128u, sc_bytes);
        float *y_ref    = (float *)xalloc_aligned(128u, (size_t)max_b * rows * sizeof(float));
        float *y_got    = (float *)xalloc_aligned(128u, (size_t)max_b * rows * sizeof(float));

        for (uint32_t mode = 0u; mode < 4u; mode++) {
            rng_t st = { 0x30720000ULL + (uint64_t)ri * 131ULL + (uint64_t)mode * 17ULL };
            if (mode == 0u) {
                for (size_t i = 0u; i < q_bytes; i++) qs_leg[i] = (uint8_t)(rng_u32(&st) & 0xffu);
                for (size_t i = 0u; i < (size_t)rows * n_groups; i++) sc[i] = f32_to_f16_bits(rng_f32(&st, 0.08f));
                for (size_t i = 0u; i < (size_t)max_b * cols; i++) x_all[i] = rng_f32(&st, 1.4f);
            } else if (mode == 1u) {
                memset(qs_leg, 0x00, q_bytes);
                for (size_t i = 0u; i < (size_t)rows * n_groups; i++) {
                    float s = ((i & 3u) == 0u) ? 0.0f : (((i & 1u) ? 1.0f : -1.0f) * 0.02f * (float)((i % 7u) + 1u));
                    sc[i] = f32_to_f16_bits(s);
                }
                for (uint32_t t = 0u; t < max_b; t++) {
                    for (uint32_t c = 0u; c < cols; c++) x_all[(size_t)t * cols + c] = 127.0f * (float)(t + 1u);
                }
            } else if (mode == 2u) {
                memset(qs_leg, 0xFF, q_bytes);
                for (size_t i = 0u; i < (size_t)rows * n_groups; i++) {
                    float s = ((i % 5u) == 0u) ? 0.0f : ((i & 1u) ? -0.25f : 0.125f);
                    sc[i] = f32_to_f16_bits(s);
                }
                for (uint32_t t = 0u; t < max_b; t++) {
                    for (uint32_t c = 0u; c < cols; c++) x_all[(size_t)t * cols + c] = -127.0f * (float)(t + 1u);
                }
            } else {
                for (size_t i = 0u; i < q_bytes; i++) qs_leg[i] = (((i ^ (i >> 4)) & 1u) != 0u) ? 0x0Fu : 0xF0u;
                for (size_t i = 0u; i < (size_t)rows * n_groups; i++) {
                    float s = ((i % 11u) == 0u) ? 0.0f : ((i & 2u) ? 0.5f : -0.375f);
                    sc[i] = f32_to_f16_bits(s);
                }
                for (uint32_t t = 0u; t < max_b; t++) {
                    for (uint32_t c = 0u; c < cols; c++) {
                        uint32_t g = c >> 5;
                        x_all[(size_t)t * cols + c] = (((g + t) % 7u) == 0u) ? 0.0f : (((c + t) & 1u) ? 127.0f : -127.0f);
                    }
                }
            }

            q4_stripe_rearrange_weights(qs_str, qs_leg, rows, cols);
            for (uint32_t t = 0u; t < max_b; t++) {
                dispatch_quant_act_ex(x_all + (size_t)t * cols, cols, QMASK_Q4, 0u);
                dory2_run_mat(MAT_DTYPE_Q4_G32, 0u, qs_leg, NULL, sc, rows, cols, 1u, y_ref + (size_t)t * rows);
            }
            dispatch_q4_stripe_quant_xb(x_all, max_b, cols);

            for (uint32_t bi = 0u; bi < (uint32_t)(sizeof(batches) / sizeof(batches[0])); bi++) {
                uint32_t batch = batches[bi];
                memset(y_got, 0xA5, (size_t)batch * rows * sizeof(float));
                run_q4_stripe_gemm_batch_range_core(
                    qs_str, sc, (const uint8_t *)g_ctx.xb_lohi_st_vtcm, XB_LOHI_STRIDE_BYTES,
                    g_xb_sc, g_xb_sum, y_got, rows, 0u, rows, cols, batch, &g_q4st_scratch[0]
                );
                if (memcmp(y_ref, y_got, (size_t)batch * rows * sizeof(float)) != 0) {
                    fprintf(stderr, "FAIL: q4_stripe_3072 full mismatch rows=%u mode=%u B=%u\n", rows, mode, batch);
                    exit(36);
                }

                memset(y_got, 0x5A, (size_t)batch * rows * sizeof(float));
                uint32_t chunk = (rows + 3u) / 4u;
                for (uint32_t tid = 0u; tid < 4u; tid++) {
                    uint32_t r0 = tid * chunk;
                    uint32_t r1 = r0 + chunk;
                    if (r0 >= rows) continue;
                    if (r1 > rows) r1 = rows;
                    run_q4_stripe_gemm_batch_range_core(
                        qs_str, sc, (const uint8_t *)g_ctx.xb_lohi_st_vtcm, XB_LOHI_STRIDE_BYTES,
                        g_xb_sc, g_xb_sum, y_got, rows, r0, r1, cols, batch, &g_q4st_scratch[tid]
                    );
                }
                if (memcmp(y_ref, y_got, (size_t)batch * rows * sizeof(float)) != 0) {
                    fprintf(stderr, "FAIL: q4_stripe_3072 4thr mismatch rows=%u mode=%u B=%u\n", rows, mode, batch);
                    exit(37);
                }
                total_vals += 2ULL * (uint64_t)batch * rows;
            }
        }
        free(qs_leg); free(qs_str); free(sc); free(y_ref); free(y_got);
    }
    free(x_all);
    printf("PASS: q4_stripe_3072 bit-exact (%llu values across 12 row counts x 4 modes x 6 batches, 0 differing bits)\n",
           (unsigned long long)total_vals);
}

static void test_dory2_relu2_quant_q4st_exact(void) {
    const uint32_t dims[] = { 4096u, 12288u };
    for (uint32_t di = 0u; di < 2u; di++) {
        uint32_t cols = dims[di];
        uint32_t rows = 64u;
        uint32_t n_groups = cols >> 5;
        uint32_t pad_g = (n_groups + 63u) & ~63u;
        size_t xb_bytes = (size_t)(cols >> 8) * 256u;
        rng_t st = { 0x99887766ULL + di * 997ULL };

        float *x_src = (float *)xalloc_aligned(128u, (size_t)cols * sizeof(float));
        float *x_ref = (float *)xalloc_aligned(128u, (size_t)cols * sizeof(float));
        for (uint32_t i = 0u; i < cols; i++) {
            float v = rng_f32(&st, 3.0f);
            if ((i % 13u) == 0u) v = 0.0f;
            x_src[i] = v;
            x_ref[i] = v;
        }

        uint8_t *qs = (uint8_t *)xalloc_aligned(128u, (size_t)rows * (cols >> 1));
        uint16_t *sc = (uint16_t *)xalloc_aligned(128u, (size_t)rows * n_groups * sizeof(uint16_t));
        for (size_t i = 0u; i < (size_t)rows * (cols >> 1); i++) qs[i] = (uint8_t)(rng_u32(&st) & 0xffu);
        for (size_t i = 0u; i < (size_t)rows * n_groups; i++) sc[i] = f32_to_f16_bits(rng_f32(&st, 0.04f));

        uint8_t *xb_ref = (uint8_t *)xalloc_aligned(128u, xb_bytes);
        uint16_t sc_ref[512];
        int32_t sum_ref[512];
        float *y_ref = (float *)xalloc_aligned(128u, (size_t)rows * sizeof(float));
        float *y_got = (float *)xalloc_aligned(128u, (size_t)rows * sizeof(float));

        dory2_run_cond_relu2(x_ref, 1u, cols);
        dispatch_q4_stripe_quant_xb(x_ref, 1u, cols);
        memcpy(xb_ref, g_ctx.xb_lohi_st_vtcm, xb_bytes);
        memcpy(sc_ref, g_xb_sc[0], (size_t)pad_g * sizeof(uint16_t));
        memcpy(sum_ref, g_xb_sum[0], (size_t)pad_g * sizeof(int32_t));
        dispatch_q4_stripe_gemm_b(qs, sc, rows, cols, 1u, y_ref);

        memset(g_ctx.xb_lohi_st_vtcm, 0x5A, xb_bytes);
        memset(g_xb_sc[0], 0x5A, (size_t)pad_g * sizeof(uint16_t));
        memset(g_xb_sum[0], 0x5A, (size_t)pad_g * sizeof(int32_t));
        dory2_run_cond_relu2_quant_q4st(x_src, cols);
        if (memcmp(xb_ref, g_ctx.xb_lohi_st_vtcm, xb_bytes) != 0
            || memcmp(sc_ref, g_xb_sc[0], (size_t)pad_g * sizeof(uint16_t)) != 0
            || memcmp(sum_ref, g_xb_sum[0], (size_t)pad_g * sizeof(int32_t)) != 0) {
            fprintf(stderr, "FAIL: dory2_relu2_quant_q4st buffer mismatch cols=%u\n", cols);
            exit(38);
        }
        dispatch_q4_stripe_gemm_b(qs, sc, rows, cols, 1u, y_got);
        if (memcmp(y_ref, y_got, (size_t)rows * sizeof(float)) != 0) {
            fprintf(stderr, "FAIL: dory2_relu2_quant_q4st gemm mismatch cols=%u\n", cols);
            exit(39);
        }

        free(x_src); free(x_ref); free(qs); free(sc); free(xb_ref); free(y_ref); free(y_got);
    }
    printf("PASS: dory2_relu2_quant_q4st exact match (cols=4096,12288, 0 differing bits)\n");
}

static void legacy_e1e06b8_conv_silu_all(
    const float *in_base,
    const float *w,
    float *conv_hist,
    float *out_base,
    uint32_t dim,
    uint32_t in_stride,
    uint32_t batch
) {
    float *h0 = conv_hist;
    float *h1 = conv_hist + dim;
    float *h2 = conv_hist + 2u * dim;
    uint32_t out_stride = (out_base == in_base) ? in_stride : dim;
    uint32_t in_al = ((((uintptr_t)in_base) & 127u) == 0u) && ((in_stride & 31u) == 0u);
    uint32_t out_al = ((((uintptr_t)out_base) & 127u) == 0u) && ((out_stride & 31u) == 0u);
    uint32_t c = 0u;
    for (; c + 32u <= dim; c += 32u) {
        HVX_Vector vw0, vw1, vw2, vw3;
        hvx_load_conv4_weights(w + (c << 2), &vw0, &vw1, &vw2, &vw3);
        HVX_Vector a0 = hvx_load_unaligned(h0 + c);
        HVX_Vector a1 = hvx_load_unaligned(h1 + c);
        HVX_Vector a2 = hvx_load_unaligned(h2 + c);
        for (uint32_t t = 0u; t < batch; t++) {
            const float *ip = in_base + (size_t)t * in_stride + c;
            float *op = out_base + (size_t)t * out_stride + c;
            HVX_Vector a3 = dory2_load_vec(ip, in_al);
            HVX_Vector s = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vw0, a0), Q6_Vqf32_vmpy_VsfVsf(vw1, a1)),
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vw2, a2), Q6_Vqf32_vmpy_VsfVsf(vw3, a3))
            );
            HVX_Vector y = hvx_silu_fast(Q6_Vsf_equals_Vqf32(s));
            dory2_store_vec(op, y, out_al);
            a0 = a1;
            a1 = a2;
            a2 = a3;
        }
        hvx_store_unaligned(h0 + c, a0);
        hvx_store_unaligned(h1 + c, a1);
        hvx_store_unaligned(h2 + c, a2);
    }
    for (; c < dim; c++) {
        const float *wc = w + (c << 2);
        float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
        float a0 = h0[c], a1 = h1[c], a2 = h2[c];
        for (uint32_t t = 0u; t < batch; t++) {
            float a3 = in_base[(size_t)t * in_stride + c];
            float s = w0 * a0 + w1 * a1 + w2 * a2 + w3 * a3;
            out_base[(size_t)t * out_stride + c] = dsp_silu_fast(s);
            a0 = a1;
            a1 = a2;
            a2 = a3;
        }
        h0[c] = a0;
        h1[c] = a1;
        h2[c] = a2;
    }
}

static void legacy_e1e06b8_gdp_all(
    const float *conv_out,
    const float *gdp_in,
    const float *a_log,
    const float *dt_bias,
    const float *norm_w,
    float *s_state,
    float *y_out,
    uint32_t hv, uint32_t dv, uint32_t hk, uint32_t dk, uint32_t m,
    uint32_t batch, uint32_t conv_stride, uint32_t in_stride, float eps
) {
    uint32_t ratio = hv / hk;
    uint32_t vd = hv * dv;
    uint32_t kd = hk * dk;
    uint32_t grp_len = ratio * dv;
    uint32_t conv_ch = m * (vd + kd) + kd;
    float q_scale = 1.0f / dsp_sqrtf((float)dk);
    float *kn_thr = (float *)xalloc_aligned(128, (size_t)batch * m * dk * sizeof(float));
    float *qn_thr = (float *)xalloc_aligned(128, (size_t)batch * dk * sizeof(float));
    float *gr_thr = (float *)xalloc_aligned(128, (size_t)batch * 16u * sizeof(float));
    HVX_Vector v_zero = Q6_V_vzero();

    for (uint32_t kh = 0u; kh < hk; kh++) {
        uint32_t h_start = kh * ratio;
        uint32_t h_end = h_start + ratio;
        for (uint32_t t = 0u; t < batch; t++) {
            const float *conv_t = conv_out + (size_t)t * conv_stride;
            const float *k_base = conv_t + (size_t)m * vd;
            const float *q_base = k_base + (size_t)m * kd;
            float *kn_t = kn_thr + (size_t)t * m * dk;
            float *qn_t = qn_thr + (size_t)t * dk;
            for (uint32_t s = 0u; s < m; s++) {
                dory2_l2_norm_vec(k_base + (size_t)s * kd + (size_t)kh * dk, kn_t + (size_t)s * dk, dk, 1.0f);
            }
            dory2_l2_norm_vec(q_base + (size_t)kh * dk, qn_t, dk, q_scale);
            float *gt = gr_thr + (size_t)t * 16u;
            gt[0] = dory2_dot_f32_aligned(kn_t + 0u * dk, kn_t + 1u * dk, dk);
            gt[1] = dory2_dot_f32_aligned(kn_t + 0u * dk, kn_t + 2u * dk, dk);
            gt[2] = dory2_dot_f32_aligned(kn_t + 1u * dk, kn_t + 2u * dk, dk);
        }

        for (uint32_t h = h_start; h < h_end; h++) {
            HVX_Vector *s_base = (HVX_Vector *)(s_state + (size_t)h * dk * dv);
            float neg_exp_a = -dsp_expf(a_log[h]);
            float dt_b = dt_bias[h];
            const float *k0 = kn_thr + 0u * dk;
            const float *k1 = kn_thr + 1u * dk;
            const float *k2 = kn_thr + 2u * dk;
            HVX_Vector r0 = v_zero, r1 = v_zero, r2 = v_zero;
            for (uint32_t i = 0u; i < dk; i++) {
                HVX_Vector si = s_base[i];
                r0 = Q6_Vqf32_vadd_Vqf32Vqf32(r0, Q6_Vqf32_vmpy_VsfVsf(si, hvx_splat_f32(k0[i])));
                r1 = Q6_Vqf32_vadd_Vqf32Vqf32(r1, Q6_Vqf32_vmpy_VsfVsf(si, hvx_splat_f32(k1[i])));
                r2 = Q6_Vqf32_vadd_Vqf32Vqf32(r2, Q6_Vqf32_vmpy_VsfVsf(si, hvx_splat_f32(k2[i])));
            }
            for (uint32_t t = 0u; t < batch; t++) {
                const float *conv_t = conv_out + (size_t)t * conv_stride;
                const float *in_t = gdp_in + (size_t)t * in_stride;
                const float *z_t = in_t + conv_ch;
                const float *b_t = z_t + vd;
                const float *a_t = b_t + (size_t)3u * hv;
                const float *kn_t = kn_thr + (size_t)t * 3u * dk;
                const float *qt = qn_thr + (size_t)t * dk;
                const float *gt = gr_thr + (size_t)t * 16u;
                k0 = kn_t + 0u * dk;
                k1 = kn_t + 1u * dk;
                k2 = kn_t + 2u * dk;

                float dec = dsp_expf(neg_exp_a * dsp_softplus(a_t[h] + dt_b));
                float b0 = dsp_sigmoid(b_t[0u * hv + h]);
                float b1 = dsp_sigmoid(b_t[1u * hv + h]);
                float b2 = dsp_sigmoid(b_t[2u * hv + h]);
                HVX_Vector v_dec = hvx_splat_f32(dec);

                HVX_Vector v0 = hvx_load_unaligned(conv_t + (size_t)(0u * hv + h) * 32u);
                HVX_Vector v1 = hvx_load_unaligned(conv_t + (size_t)(1u * hv + h) * 32u);
                HVX_Vector v2 = hvx_load_unaligned(conv_t + (size_t)(2u * hv + h) * 32u);

                HVX_Vector p0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(r0), v_dec));
                HVX_Vector u0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                    Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v0, p0)), hvx_splat_f32(b0)
                ));
                HVX_Vector p1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(r1), v_dec),
                    Q6_Vqf32_vmpy_VsfVsf(u0, hvx_splat_f32(gt[0]))
                ));
                HVX_Vector u1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                    Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v1, p1)), hvx_splat_f32(b1)
                ));
                HVX_Vector p2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vqf32(
                        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(r2), v_dec),
                        Q6_Vqf32_vmpy_VsfVsf(u0, hvx_splat_f32(gt[1]))
                    ),
                    Q6_Vqf32_vmpy_VsfVsf(u1, hvx_splat_f32(gt[2]))
                ));
                HVX_Vector u2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                    Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v2, p2)), hvx_splat_f32(b2)
                ));

                HVX_Vector vo = v_zero;
                if (t + 1u < batch) {
                    const float *kn_n = kn_thr + (size_t)(t + 1u) * 3u * dk;
                    const float *nk0 = kn_n + 0u * dk;
                    const float *nk1 = kn_n + 1u * dk;
                    const float *nk2 = kn_n + 2u * dk;
                    HVX_Vector nr0 = v_zero, nr1 = v_zero, nr2 = v_zero;
                    for (uint32_t i = 0u; i < dk; i++) {
                        HVX_Vector sn = Q6_Vqf32_vmpy_VsfVsf(s_base[i], v_dec);
                        sn = Q6_Vqf32_vadd_Vqf32Vqf32(sn, Q6_Vqf32_vmpy_VsfVsf(u0, hvx_splat_f32(k0[i])));
                        sn = Q6_Vqf32_vadd_Vqf32Vqf32(sn, Q6_Vqf32_vmpy_VsfVsf(u1, hvx_splat_f32(k1[i])));
                        sn = Q6_Vqf32_vadd_Vqf32Vqf32(sn, Q6_Vqf32_vmpy_VsfVsf(u2, hvx_splat_f32(k2[i])));
                        HVX_Vector sf = Q6_Vsf_equals_Vqf32(sn);
                        s_base[i] = sf;
                        vo  = Q6_Vqf32_vadd_Vqf32Vqf32(vo,  Q6_Vqf32_vmpy_VsfVsf(sf, hvx_splat_f32(qt[i])));
                        nr0 = Q6_Vqf32_vadd_Vqf32Vqf32(nr0, Q6_Vqf32_vmpy_VsfVsf(sf, hvx_splat_f32(nk0[i])));
                        nr1 = Q6_Vqf32_vadd_Vqf32Vqf32(nr1, Q6_Vqf32_vmpy_VsfVsf(sf, hvx_splat_f32(nk1[i])));
                        nr2 = Q6_Vqf32_vadd_Vqf32Vqf32(nr2, Q6_Vqf32_vmpy_VsfVsf(sf, hvx_splat_f32(nk2[i])));
                    }
                    r0 = nr0; r1 = nr1; r2 = nr2;
                } else {
                    for (uint32_t i = 0u; i < dk; i++) {
                        HVX_Vector sn = Q6_Vqf32_vmpy_VsfVsf(s_base[i], v_dec);
                        sn = Q6_Vqf32_vadd_Vqf32Vqf32(sn, Q6_Vqf32_vmpy_VsfVsf(u0, hvx_splat_f32(k0[i])));
                        sn = Q6_Vqf32_vadd_Vqf32Vqf32(sn, Q6_Vqf32_vmpy_VsfVsf(u1, hvx_splat_f32(k1[i])));
                        sn = Q6_Vqf32_vadd_Vqf32Vqf32(sn, Q6_Vqf32_vmpy_VsfVsf(u2, hvx_splat_f32(k2[i])));
                        HVX_Vector sf = Q6_Vsf_equals_Vqf32(sn);
                        s_base[i] = sf;
                        vo = Q6_Vqf32_vadd_Vqf32Vqf32(vo, Q6_Vqf32_vmpy_VsfVsf(sf, hvx_splat_f32(qt[i])));
                    }
                }
                HVX_Vector zv = hvx_load_unaligned(z_t + (size_t)h * 32u);
                HVX_Vector yv = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(vo), hvx_silu_fast(zv)));
                hvx_store_unaligned(y_out + (size_t)t * vd + (size_t)h * 32u, yv);
            }
        }

        uint32_t grp_vecs = grp_len >> 5;
        const float *nwg = norm_w + (size_t)kh * grp_len;
        uint32_t nw_al = ((((uintptr_t)nwg) & 127u) == 0u);
        for (uint32_t t = 0u; t < batch; t++) {
            float *yg = y_out + (size_t)t * vd + (size_t)kh * grp_len;
            uint32_t y_al = ((((uintptr_t)yg) & 127u) == 0u);
            HVX_Vector ss_v = Q6_V_vzero();
            for (uint32_t i = 0u; i < grp_vecs; i++) {
                HVX_Vector vi = dory2_load_vec(yg + (i << 5), y_al);
                ss_v = Q6_Vqf32_vadd_Vqf32Vqf32(ss_v, Q6_Vqf32_vmpy_VsfVsf(vi, vi));
            }
            float ss = hvx_reduce_qf32_scalar(ss_v);
            HVX_Vector v_inv = hvx_splat_f32(1.0f / dsp_sqrtf(ss / (float)grp_len + eps));
            for (uint32_t i = 0u; i < grp_vecs; i++) {
                HVX_Vector vi = dory2_load_vec(yg + (i << 5), y_al);
                HVX_Vector wi = dory2_load_vec(nwg + (i << 5), nw_al);
                HVX_Vector xn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vi, v_inv));
                dory2_store_vec(yg + (i << 5), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xn, wi)), y_al);
            }
        }
    }
    free(kn_thr); free(qn_thr); free(gr_thr);
}

static void test_dory2_vtcm_parity_and_bias_guard(void) {
    if (g_ctx.vtcm_base == NULL || g_ctx.vtcm_bytes < VTCM_HMX_END_BYTES) {
        fprintf(stderr, "FAIL: VTCM must be >= VTCM_HMX_END_BYTES in host sim\n");
        exit(40);
    }

    const struct {
        uint32_t hv, dv, hk, dk, m, batch;
        uint64_t seed;
    } gdp_cases[] = {
        { 96u, 32u, 8u, 64u, 3u, 128u, 0xCAFE0001ULL },
        {  6u, 32u, 2u, 64u, 3u,  32u, 0xCAFE0002ULL },
        {  4u, 32u, 4u, 64u, 3u,  17u, 0xCAFE0003ULL },
    };

    uint8_t bias_saved[DORY2_HMX_BIAS_RESERVE];
    uint8_t bias_sentinel[DORY2_HMX_BIAS_RESERVE];
    uint8_t *bias_ptr = (uint8_t *)g_ctx.vtcm_base + VTCM_HMX_OFF;
    for (uint32_t i = 0u; i < DORY2_HMX_BIAS_RESERVE; i++) {
        bias_sentinel[i] = (uint8_t)((i * 73u + 0xA5u) & 0xffu);
    }

    for (uint32_t ci = 0u; ci < 3u; ci++) {
        uint32_t hv = gdp_cases[ci].hv;
        uint32_t dv = gdp_cases[ci].dv;
        uint32_t hk = gdp_cases[ci].hk;
        uint32_t dk = gdp_cases[ci].dk;
        uint32_t m = gdp_cases[ci].m;
        uint32_t batch = gdp_cases[ci].batch;
        uint32_t vd = hv * dv;
        uint32_t kd = hk * dk;
        uint32_t conv_ch = m * (vd + kd) + kd;
        uint32_t in_stride = conv_ch + vd + m * hv + hv;
        float eps = 1e-5f;
        rng_t rng = { gdp_cases[ci].seed };

        float *conv_out = (float *)xalloc_aligned(128, (size_t)batch * conv_ch * sizeof(float));
        float *gdp_in = (float *)xalloc_aligned(128, (size_t)batch * in_stride * sizeof(float));
        float *a_log = (float *)xalloc_aligned(128, (size_t)hv * sizeof(float));
        float *dt_bias = (float *)xalloc_aligned(128, (size_t)hv * sizeof(float));
        float *norm_w = (float *)xalloc_aligned(128, (size_t)vd * sizeof(float));
        float *s_init = (float *)xalloc_aligned(128, (size_t)hv * dk * dv * sizeof(float));
        float *s_vtcm = (float *)xalloc_aligned(128, (size_t)hv * dk * dv * sizeof(float));
        float *s_fb = (float *)xalloc_aligned(128, (size_t)hv * dk * dv * sizeof(float));
        float *s_leg = (float *)xalloc_aligned(128, (size_t)hv * dk * dv * sizeof(float));
        float *y_vtcm = (float *)xalloc_aligned(128, (size_t)batch * vd * sizeof(float));
        float *y_fb = (float *)xalloc_aligned(128, (size_t)batch * vd * sizeof(float));
        float *y_leg = (float *)xalloc_aligned(128, (size_t)batch * vd * sizeof(float));

        for (size_t i = 0u; i < (size_t)batch * conv_ch; i++) conv_out[i] = rng_f32(&rng, 1.2f);
        for (size_t i = 0u; i < (size_t)batch * in_stride; i++) gdp_in[i] = rng_f32(&rng, 1.5f);
        for (uint32_t i = 0u; i < hv; i++) {
            a_log[i] = rng_f32(&rng, 0.8f) - 1.2f;
            dt_bias[i] = rng_f32(&rng, 0.5f) - 0.5f;
        }
        for (uint32_t i = 0u; i < vd; i++) norm_w[i] = 1.0f + rng_f32(&rng, 0.25f);
        for (size_t i = 0u; i < (size_t)hv * dk * dv; i++) s_init[i] = rng_f32(&rng, 0.3f);
        memcpy(s_vtcm, s_init, (size_t)hv * dk * dv * sizeof(float));
        memcpy(s_fb, s_init, (size_t)hv * dk * dv * sizeof(float));
        memcpy(s_leg, s_init, (size_t)hv * dk * dv * sizeof(float));

        uint32_t kn_stride = (uint32_t)((((size_t)batch * m * dk) + 31u) & ~(size_t)31u);
        uint32_t qn_stride = (uint32_t)((((size_t)batch * dk) + 31u) & ~(size_t)31u);
        uint32_t gr_stride = (uint32_t)((((size_t)batch * 16u) + 31u) & ~(size_t)31u);
        float *kn_scr = (float *)xalloc_aligned(128, (size_t)MAX_WORKERS * kn_stride * sizeof(float));
        float *qn_scr = (float *)xalloc_aligned(128, (size_t)MAX_WORKERS * qn_stride * sizeof(float));
        float *gr_scr = (float *)xalloc_aligned(128, (size_t)MAX_WORKERS * gr_stride * sizeof(float));

        memcpy(bias_saved, bias_ptr, DORY2_HMX_BIAS_RESERVE);
        memcpy(bias_ptr, bias_sentinel, DORY2_HMX_BIAS_RESERVE);
        g_dory2_gdp_sub_ticks[0] = 0ULL;
        g_dory2_gdp_sub_ticks[1] = 0ULL;
        g_dory2_gdp_sub_ticks[2] = 0ULL;

        g_ctx.job_kind = JOB_KIND_DORY2_GDP;
        g_ctx.dory2_gdp_job.conv_out = conv_out;
        g_ctx.dory2_gdp_job.gdp_in = gdp_in;
        g_ctx.dory2_gdp_job.a_log = a_log;
        g_ctx.dory2_gdp_job.dt_bias = dt_bias;
        g_ctx.dory2_gdp_job.norm_w = norm_w;
        g_ctx.dory2_gdp_job.s_state = s_vtcm;
        g_ctx.dory2_gdp_job.y_out = y_vtcm;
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

        if (memcmp(bias_ptr, bias_sentinel, DORY2_HMX_BIAS_RESERVE) != 0) {
            fprintf(stderr, "FAIL: Dory2 GDP VTCM clobbered HMX bias tile (case %u)\n", ci);
            exit(41);
        }
        memcpy(bias_ptr, bias_saved, DORY2_HMX_BIAS_RESERVE);

        uint32_t saved_vtcm_bytes = g_ctx.vtcm_bytes;
        g_ctx.vtcm_bytes = VTCM_TOTAL_USED_BYTES;
        g_ctx.dory2_gdp_job.s_state = s_fb;
        g_ctx.dory2_gdp_job.y_out = y_fb;
        dispatch_current_job();
        g_ctx.vtcm_bytes = saved_vtcm_bytes;

        legacy_e1e06b8_gdp_all(
            conv_out, gdp_in, a_log, dt_bias, norm_w, s_leg, y_leg,
            hv, dv, hk, dk, m, batch, conv_ch, in_stride, eps
        );

        if (memcmp(y_vtcm, y_leg, (size_t)batch * vd * sizeof(float)) != 0
            || memcmp(s_vtcm, s_leg, (size_t)hv * dk * dv * sizeof(float)) != 0) {
            fprintf(stderr, "FAIL: GDP VTCM vs e1e06b8 not 0-bit exact (case %u: y=%.3e s=%.3e)\n",
                    ci,
                    max_abs_diff(y_vtcm, y_leg, (size_t)batch * vd),
                    max_abs_diff(s_vtcm, s_leg, (size_t)hv * dk * dv));
            exit(42);
        }
        if (memcmp(y_vtcm, y_fb, (size_t)batch * vd * sizeof(float)) != 0
            || memcmp(s_vtcm, s_fb, (size_t)hv * dk * dv * sizeof(float)) != 0) {
            fprintf(stderr, "FAIL: GDP VTCM vs fallback not bit-exact (case %u: y=%.3e s=%.3e)\n",
                    ci,
                    max_abs_diff(y_vtcm, y_fb, (size_t)batch * vd),
                    max_abs_diff(s_vtcm, s_fb, (size_t)hv * dk * dv));
            exit(42);
        }

        free(conv_out); free(gdp_in); free(a_log); free(dt_bias); free(norm_w);
        free(s_init); free(s_vtcm); free(s_fb); free(s_leg); free(y_vtcm); free(y_fb); free(y_leg);
        free(kn_scr); free(qn_scr); free(gr_scr);
    }

    const struct {
        uint32_t conv_ch, in_stride, batch, unaligned;
        uint64_t seed;
    } conv_cases[] = {
        { 11264u, 14720u, 128u, 0u, 0xBEEF0001ULL },
        {  1088u,  1472u,  19u, 0u, 0xBEEF0002ULL },
        {  1088u,  1477u,  19u, 1u, 0xBEEF0003ULL },
    };
    for (uint32_t ci = 0u; ci < 3u; ci++) {
        uint32_t ch = conv_cases[ci].conv_ch;
        uint32_t st = conv_cases[ci].in_stride;
        uint32_t batch = conv_cases[ci].batch;
        uint32_t pad = conv_cases[ci].unaligned ? 3u : 0u;
        rng_t rng = { conv_cases[ci].seed };

        float *in_raw = (float *)xalloc_aligned(128, ((size_t)batch * st + 32u) * sizeof(float));
        float *in_buf = in_raw + pad;
        float *conv_w = (float *)xalloc_aligned(128, (size_t)ch * 4u * sizeof(float));
        float *h_init = (float *)xalloc_aligned(128, (size_t)3u * ch * sizeof(float));
        float *h_vtcm = (float *)xalloc_aligned(128, (size_t)3u * ch * sizeof(float));
        float *h_fb = (float *)xalloc_aligned(128, (size_t)3u * ch * sizeof(float));
        float *h_leg = (float *)xalloc_aligned(128, (size_t)3u * ch * sizeof(float));
        float *o_vtcm_raw = (float *)xalloc_aligned(128, ((size_t)batch * ch + 32u) * sizeof(float));
        float *o_fb_raw = (float *)xalloc_aligned(128, ((size_t)batch * ch + 32u) * sizeof(float));
        float *o_leg_raw = (float *)xalloc_aligned(128, ((size_t)batch * ch + 32u) * sizeof(float));
        float *o_vtcm = o_vtcm_raw + pad;
        float *o_fb = o_fb_raw + pad;
        float *o_leg = o_leg_raw + pad;

        for (size_t i = 0u; i < (size_t)batch * st; i++) in_buf[i] = rng_f32(&rng, 2.0f);
        for (size_t i = 0u; i < (size_t)ch * 4u; i++) conv_w[i] = rng_f32(&rng, 0.8f);
        for (size_t i = 0u; i < (size_t)3u * ch; i++) h_init[i] = rng_f32(&rng, 1.5f);
        memcpy(h_vtcm, h_init, (size_t)3u * ch * sizeof(float));
        memcpy(h_fb, h_init, (size_t)3u * ch * sizeof(float));
        memcpy(h_leg, h_init, (size_t)3u * ch * sizeof(float));

        g_ctx.job_kind = JOB_KIND_DORY2_CONV_SILU;
        g_ctx.dory2_conv_job.in_base = in_buf;
        g_ctx.dory2_conv_job.conv_w = conv_w;
        g_ctx.dory2_conv_job.conv_hist = h_vtcm;
        g_ctx.dory2_conv_job.out_base = o_vtcm;
        g_ctx.dory2_conv_job.conv_ch = ch;
        g_ctx.dory2_conv_job.in_stride = st;
        g_ctx.dory2_conv_job.batch = batch;
        dispatch_current_job();

        uint8_t *saved_udma = g_ctx.udma_buf_vtcm;
        g_ctx.udma_buf_vtcm = NULL;
        g_ctx.dory2_conv_job.conv_hist = h_fb;
        g_ctx.dory2_conv_job.out_base = o_fb;
        dispatch_current_job();
        g_ctx.udma_buf_vtcm = saved_udma;

        legacy_e1e06b8_conv_silu_all(in_buf, conv_w, h_leg, o_leg, ch, st, batch);

        if (memcmp(o_vtcm, o_leg, (size_t)batch * ch * sizeof(float)) != 0
            || memcmp(h_vtcm, h_leg, (size_t)3u * ch * sizeof(float)) != 0) {
            fprintf(stderr, "FAIL: CONV VTCM vs e1e06b8 not 0-bit exact (case %u: o=%.3e h=%.3e)\n",
                    ci,
                    max_abs_diff(o_vtcm, o_leg, (size_t)batch * ch),
                    max_abs_diff(h_vtcm, h_leg, (size_t)3u * ch));
            exit(43);
        }
        if (memcmp(o_vtcm, o_fb, (size_t)batch * ch * sizeof(float)) != 0
            || memcmp(h_vtcm, h_fb, (size_t)3u * ch * sizeof(float)) != 0) {
            fprintf(stderr, "FAIL: CONV VTCM vs fallback not bit-exact (case %u: o=%.3e h=%.3e)\n",
                    ci,
                    max_abs_diff(o_vtcm, o_fb, (size_t)batch * ch),
                    max_abs_diff(h_vtcm, h_fb, (size_t)3u * ch));
            exit(43);
        }

        free(in_raw); free(conv_w); free(h_init); free(h_vtcm); free(h_fb); free(h_leg);
        free(o_vtcm_raw); free(o_fb_raw); free(o_leg_raw);
    }

    printf("PASS: Dory2 GDP & CONV VTCM vs e1e06b8 & fallback 0-bit exact (4B + odd-ratio + unaligned) + HMX bias tile intact\n");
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
    test_gdp_batch(96u, 32u, 8u, 64u, 3u, 128u, 0x3444ULL);
    test_gdp_batch(8u, 32u, 2u, 64u, 3u, 4u, 0x4444ULL);

    test_conv_batch(11264u, 14720u, 1u, 0x5555ULL);
    test_conv_batch(11264u, 14720u, 4u, 0x6666ULL);
    test_conv_batch(11264u, 14720u, 32u, 0x7777ULL);
    test_conv_batch(11264u, 14720u, 128u, 0x7888ULL);

    test_relu2_and_cond();

    test_q4_shape("ad_down", 256u, 3072u, 1u, 0u, 0x8001ULL);
    test_q4_shape("ad_down", 256u, 3072u, 4u, 0u, 0x8002ULL);
    test_q4_shape("ad_up", 3072u, 256u, 1u, 0u, 0x8003ULL);
    test_q4_shape("ad_up", 3072u, 256u, 4u, 0u, 0x8004ULL);
    test_q4_shape("gdp_in", 14720u, 3072u, 1u, 0u, 0x8005ULL);
    test_q4_shape("gdp_in_st", 14720u, 3072u, 1u, 1u, 0x8005ULL);
    test_q4_shape("gdp_out", 3072u, 3072u, 4u, 0u, 0x8006ULL);
    test_q4_shape("gdp_out_st", 3072u, 3072u, 4u, 1u, 0x8006ULL);
    test_q4_shape("ffn_up", 12288u, 3072u, 1u, 0u, 0x8007ULL);
    test_q4_shape("ffn_up_st", 12288u, 3072u, 1u, 1u, 0x8007ULL);
    test_q4_shape("ffn_down", 3072u, 12288u, 1u, 1u, 0x8008ULL);
    test_q4_shape("ffn_down", 3072u, 12288u, 4u, 1u, 0x8009ULL);

    test_q4_stripe_3072_bit_exact();
    test_dory2_relu2_quant_q4st_exact();
    test_dory2_vtcm_parity_and_bias_guard();
    test_dory2_step_hmx_and_fallbacks();

    aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(5, 0, 0), NULL);
    printf("ALL DORY2 KERNEL VERIFIER CHECKS PASSED\n");
    return 0;
}
