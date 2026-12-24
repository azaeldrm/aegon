// ShortConv and DeltaNet.
// Part of aegon_dsp_skel.c, included there in order.

// conv_hist[j * hs + d] holds last (k-1) rows of u = B * x, oldest first, updated in place.
// When snap_conv_base != NULL and batch >= 2, captures post-token state for t = 0..batch-2.
__attribute__((noinline))
static void run_shortconv_slice(uint32_t tid) {
    const shortconv_job_t *sj = &g_ctx.shortconv_job;
    uint32_t hs = sj->hs;
    uint32_t k = sj->kernel;
    if (k < 2u || k > 8u) return;
    uint32_t hist_len = k - 1u;
    uint32_t batch = sj->batch;
    uint32_t n_vec = hs >> 5;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (n_vec + nt - 1u) / nt;
    uint32_t v0 = tid * chunk;
    uint32_t v1 = v0 + chunk;
    if (v0 >= n_vec) return;
    if (v1 > n_vec) v1 = n_vec;

    const float *bcx_in = sj->bcx_in;
    const float *conv_w_t = sj->conv_w_t;
    float *conv_hist = sj->conv_hist;
    float *y_out = sj->y_out;
    float *snap_base = sj->snap_conv_base;
    uint32_t snap_stride = sj->snap_stride_f32;
    size_t bcx_stride = (size_t)hs * 3u;

    for (uint32_t v = v0; v < v1; v++) {
        uint32_t d = v << 5;
        HVX_Vector h_reg[7];
        HVX_Vector w_reg[8];
        for (uint32_t j = 0u; j < hist_len; j++) {
            h_reg[j] = hvx_load_unaligned(conv_hist + (size_t)j * hs + d);
        }
        for (uint32_t j = 0u; j < k; j++) {
            w_reg[j] = hvx_load_unaligned(conv_w_t + (size_t)j * hs + d);
        }

        for (uint32_t t = 0u; t < batch; t++) {
            const float *tok = bcx_in + (size_t)t * bcx_stride + d;
            HVX_Vector vB = hvx_load_unaligned(tok);
            HVX_Vector vC = hvx_load_unaligned(tok + hs);
            HVX_Vector vX = hvx_load_unaligned(tok + ((size_t)hs << 1));
            HVX_Vector vU = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vB, vX));
            HVX_Vector acc = Q6_Vqf32_vmpy_VsfVsf(h_reg[0], w_reg[0]);
            for (uint32_t j = 1u; j < hist_len; j++) {
                acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(h_reg[j], w_reg[j]));
            }
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(vU, w_reg[hist_len]));
            HVX_Vector vAcc = Q6_Vsf_equals_Vqf32(acc);
            HVX_Vector vY = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vC, vAcc));
            hvx_store_unaligned(y_out + (size_t)t * hs + d, vY);
            for (uint32_t j = 0u; j + 1u < hist_len; j++) {
                h_reg[j] = h_reg[j + 1u];
            }
            h_reg[hist_len - 1u] = vU;
            if (snap_base != NULL && (t + 1u) < batch) {
                float *sn = snap_base + (size_t)t * snap_stride + d;
                for (uint32_t j = 0u; j < hist_len; j++) {
                    hvx_store_unaligned(sn + (size_t)j * hs, h_reg[j]);
                }
            }
        }

        for (uint32_t j = 0u; j < hist_len; j++) {
            hvx_store_unaligned(conv_hist + (size_t)j * hs + d, h_reg[j]);
        }
    }
}

// Shared pure-HVX Gated DeltaNet recurrent step (d_k = d_v = 128 = 4 HVX vectors):
// - Algebraic factoring: Pass 1 is READ-ONLY (cuts 50% of 64 KB state writes!), Pass 2 fuses dec*S + k*u!
// - l2fetch_1d ahead of Pass 1 rows
// - HVX L2 norm of q/k + inline HVX d_v=128 RMSNorm + HVX hvx_sigmoid_fast/hvx_silu_fast gate
// - Zero expf@plt / logf@plt / umodsi3@plt!
static __attribute__((always_inline)) inline void hvx_deltanet_step_128(
    const float *q_src,
    const float *k_src,
    const float *v_src,
    const float *z_src,
    const float *ssm_norm,
    float *y_dst,
    HVX_Vector *s_base,
    float ssm_a_h,
    float dt_bias_h,
    float alpha_ht,
    float beta_ht,
    float q_scale,
    float eps,
    uint32_t use_sigmoid_gate,
    float *qn,
    float *kn
) {
    HVX_Vector v_zero = Q6_V_vzero();

    // 1. Vectorized HVX L2 normalization of q & k (d_k == 128 = 4 vectors)
    const HVX_Vector *qv_in = (const HVX_Vector *)q_src;
    const HVX_Vector *kv_in = (const HVX_Vector *)k_src;
    HVX_Vector q0 = qv_in[0], q1 = qv_in[1], q2 = qv_in[2], q3 = qv_in[3];
    HVX_Vector k0 = kv_in[0], k1 = kv_in[1], k2 = kv_in[2], k3 = kv_in[3];
    HVX_Vector qsq_v = Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(q0, q0), Q6_Vqf32_vmpy_VsfVsf(q1, q1)),
        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(q2, q2), Q6_Vqf32_vmpy_VsfVsf(q3, q3))
    );
    HVX_Vector ksq_v = Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(k0, k0), Q6_Vqf32_vmpy_VsfVsf(k1, k1)),
        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(k2, k2), Q6_Vqf32_vmpy_VsfVsf(k3, k3))
    );
    HVX_Vector v_qinv = hvx_splat_f32(q_scale / dsp_sqrtf(hvx_reduce_qf32_scalar(qsq_v) + 1e-6f));
    HVX_Vector v_kinv = hvx_splat_f32(1.0f / dsp_sqrtf(hvx_reduce_qf32_scalar(ksq_v) + 1e-6f));
    HVX_Vector *qnv = (HVX_Vector *)qn;
    HVX_Vector *knv = (HVX_Vector *)kn;
    qnv[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(q0, v_qinv));
    qnv[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(q1, v_qinv));
    qnv[2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(q2, v_qinv));
    qnv[3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(q3, v_qinv));
    knv[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(k0, v_kinv));
    knv[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(k1, v_kinv));
    knv[2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(k2, v_kinv));
    knv[3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(k3, v_kinv));

    float g = ssm_a_h * dsp_softplus_fast(alpha_ht + dt_bias_h);
    HVX_Vector v_dec = hvx_splat_f32(dsp_expf_fast(g));
    HVX_Vector v_bet = hvx_splat_f32(dsp_sigmoid_fast(beta_ht));

    // 2. Pass 1 (READ-ONLY!): r_raw = sum_i k[i] * S[i], with l2fetch_1d ahead!
    l2fetch_1d(s_base, 8u * 512u);
    HVX_Vector r0 = v_zero, r1 = v_zero, r2 = v_zero, r3 = v_zero;
    for (uint32_t i = 0; i < 128u; i++) {
        if ((i & 7u) == 0u && i + 8u < 128u) {
            l2fetch_1d(s_base + ((i + 8u) << 2), 8u * 512u);
        }
        const HVX_Vector *sr = s_base + (i << 2);
        HVX_Vector v_ki = hvx_splat_f32(kn[i]);
        r0 = Q6_Vqf32_vadd_Vqf32Vqf32(r0, Q6_Vqf32_vmpy_VsfVsf(sr[0], v_ki));
        r1 = Q6_Vqf32_vadd_Vqf32Vqf32(r1, Q6_Vqf32_vmpy_VsfVsf(sr[1], v_ki));
        r2 = Q6_Vqf32_vadd_Vqf32Vqf32(r2, Q6_Vqf32_vmpy_VsfVsf(sr[2], v_ki));
        r3 = Q6_Vqf32_vadd_Vqf32Vqf32(r3, Q6_Vqf32_vmpy_VsfVsf(sr[3], v_ki));
    }

    // Scale r *= v_dec ONCE after Pass 1, then u = v_bet * (v - r)
    const HVX_Vector *vv = (const HVX_Vector *)v_src;
    HVX_Vector dr0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(r0), v_dec));
    HVX_Vector dr1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(r1), v_dec));
    HVX_Vector dr2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(r2), v_dec));
    HVX_Vector dr3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(r3), v_dec));
    HVX_Vector u0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_bet, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vv[0], dr0))));
    HVX_Vector u1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_bet, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vv[1], dr1))));
    HVX_Vector u2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_bet, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vv[2], dr2))));
    HVX_Vector u3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_bet, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vv[3], dr3))));

    // 3. Pass 2 (Single RMW!): s_new = v_dec * sr + v_ki * u, o += s_new * v_qi
    HVX_Vector o0 = v_zero, o1 = v_zero, o2 = v_zero, o3 = v_zero;
    for (uint32_t i = 0; i < 128u; i++) {
        HVX_Vector *sr = s_base + (i << 2);
        HVX_Vector v_ki = hvx_splat_f32(kn[i]);
        HVX_Vector v_qi = hvx_splat_f32(qn[i]);
        HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(sr[0], v_dec), Q6_Vqf32_vmpy_VsfVsf(v_ki, u0)));
        HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(sr[1], v_dec), Q6_Vqf32_vmpy_VsfVsf(v_ki, u1)));
        HVX_Vector s2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(sr[2], v_dec), Q6_Vqf32_vmpy_VsfVsf(v_ki, u2)));
        HVX_Vector s3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(sr[3], v_dec), Q6_Vqf32_vmpy_VsfVsf(v_ki, u3)));
        sr[0] = s0; sr[1] = s1; sr[2] = s2; sr[3] = s3;
        o0 = Q6_Vqf32_vadd_Vqf32Vqf32(o0, Q6_Vqf32_vmpy_VsfVsf(s0, v_qi));
        o1 = Q6_Vqf32_vadd_Vqf32Vqf32(o1, Q6_Vqf32_vmpy_VsfVsf(s1, v_qi));
        o2 = Q6_Vqf32_vadd_Vqf32Vqf32(o2, Q6_Vqf32_vmpy_VsfVsf(s2, v_qi));
        o3 = Q6_Vqf32_vadd_Vqf32Vqf32(o3, Q6_Vqf32_vmpy_VsfVsf(s3, v_qi));
    }

    // 4. Inline HVX d_v == 128 RMSNorm + HVX sigmoid/SiLU gate directly into y_dst (zero stack bounce!)
    HVX_Vector os0 = Q6_Vsf_equals_Vqf32(o0);
    HVX_Vector os1 = Q6_Vsf_equals_Vqf32(o1);
    HVX_Vector os2 = Q6_Vsf_equals_Vqf32(o2);
    HVX_Vector os3 = Q6_Vsf_equals_Vqf32(o3);
    HVX_Vector ss_v = Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(os0, os0), Q6_Vqf32_vmpy_VsfVsf(os1, os1)),
        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(os2, os2), Q6_Vqf32_vmpy_VsfVsf(os3, os3))
    );
    HVX_Vector v_inv = hvx_splat_f32(1.0f / dsp_sqrtf(hvx_reduce_qf32_scalar(ss_v) * (1.0f / 128.0f) + eps));
    HVX_Vector nw0 = hvx_load_unaligned(ssm_norm +  0);
    HVX_Vector nw1 = hvx_load_unaligned(ssm_norm + 32);
    HVX_Vector nw2 = hvx_load_unaligned(ssm_norm + 64);
    HVX_Vector nw3 = hvx_load_unaligned(ssm_norm + 96);
    os0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(os0, v_inv)), nw0));
    os1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(os1, v_inv)), nw1));
    os2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(os2, v_inv)), nw2));
    os3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(os3, v_inv)), nw3));

    const HVX_Vector *zv = (const HVX_Vector *)z_src;
    HVX_Vector *yv = (HVX_Vector *)y_dst;
    if (use_sigmoid_gate) {
        yv[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(os0, hvx_sigmoid_fast(zv[0])));
        yv[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(os1, hvx_sigmoid_fast(zv[1])));
        yv[2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(os2, hvx_sigmoid_fast(zv[2])));
        yv[3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(os3, hvx_sigmoid_fast(zv[3])));
    } else {
        yv[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(os0, hvx_silu_fast(zv[0])));
        yv[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(os1, hvx_silu_fast(zv[1])));
        yv[2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(os2, hvx_silu_fast(zv[2])));
        yv[3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(os3, hvx_silu_fast(zv[3])));
    }
}

// Pure-HVX 4-thread Gated DeltaNet recurrent step (d_k = d_v = 128 = 4 HVX vectors per row!)
__attribute__((noinline))
static void run_deltanet_slice(uint32_t tid) {
    const deltanet_job_t *dj = &g_ctx.dn_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t n_vh = dj->n_v_heads;
    uint32_t n_kh = dj->n_k_heads;
    uint32_t d_k = dj->d_k;
    uint32_t d_v = dj->d_v;
    uint32_t chunk = (n_vh + nt - 1u) / nt;
    uint32_t h0 = tid * chunk;
    uint32_t h1 = h0 + chunk;
    if (h0 >= n_vh) return;
    if (h1 > n_vh) h1 = n_vh;

    float q_scale = 1.0f / dsp_sqrtf((float)d_k);
    float qn[128] __attribute__((aligned(128)));
    float kn[128] __attribute__((aligned(128)));

    uint32_t kh = h0;
    while (kh >= n_kh) kh -= n_kh;

    for (uint32_t h = h0; h < h1; h++) {
        hvx_deltanet_step_128(
            dj->q_all + (size_t)kh * d_k,
            dj->k_all + (size_t)kh * d_k,
            dj->v_all + (size_t)h * d_v,
            dj->z_all + (size_t)h * d_v,
            dj->ssm_norm,
            dj->y_out + (size_t)h * d_v,
            (HVX_Vector *)(dj->s_state + (size_t)h * d_k * d_v),
            dj->ssm_a[h],
            dj->ssm_dt_bias[h],
            dj->alpha[h],
            dj->beta_raw[h],
            q_scale,
            dj->eps,
            dj->use_sigmoid_gate,
            qn,
            kn
        );
        if (++kh == n_kh) kh = 0u;
    }
}

// Pure-HVX 4-thread BATCHED Gated DeltaNet across B tokens!
__attribute__((noinline))
static void run_deltanet_batch_slice(uint32_t tid) {
    const deltanet_job_t *dj = &g_ctx.dn_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t n_vh = dj->n_v_heads;
    uint32_t n_kh = dj->n_k_heads;
    uint32_t d_k = dj->d_k;
    uint32_t d_v = dj->d_v;
    uint32_t qk_dim = n_kh * d_k;
    uint32_t batch = dj->batch;
    uint32_t qkv_stride = dj->qkv_stride;
    uint32_t z_stride = dj->z_stride;
    uint32_t ab_stride = dj->ab_stride;
    uint32_t chunk = (n_vh + nt - 1u) / nt;
    uint32_t h0 = tid * chunk;
    uint32_t h1 = h0 + chunk;
    if (h0 >= n_vh) return;
    if (h1 > n_vh) h1 = n_vh;

    float q_scale = 1.0f / dsp_sqrtf((float)d_k);
    float qn[128] __attribute__((aligned(128)));
    float kn[128] __attribute__((aligned(128)));

    uint32_t kh = h0;
    while (kh >= n_kh) kh -= n_kh;

    float *snap_s_base = dj->snap_s_base;
    uint32_t snap_s_stride = dj->snap_s_stride_f32;
    uint32_t s_head_vecs = (d_k * d_v) >> 5;

    for (uint32_t h = h0; h < h1; h++) {
        HVX_Vector *s_base = (HVX_Vector *)(dj->s_state + (size_t)h * d_k * d_v);
        float ssm_a_h = dj->ssm_a[h];
        float dt_bias_h = dj->ssm_dt_bias[h];

        for (uint32_t t = 0; t < batch; t++) {
            const float *qkv_t = dj->q_all + (size_t)t * qkv_stride;
            hvx_deltanet_step_128(
                qkv_t + (size_t)kh * d_k,
                qkv_t + (size_t)qk_dim + (size_t)kh * d_k,
                qkv_t + (size_t)(2u * qk_dim) + (size_t)h * d_v,
                dj->z_all + (size_t)t * z_stride + (size_t)h * d_v,
                dj->ssm_norm,
                dj->y_out + (size_t)t * z_stride + (size_t)h * d_v,
                s_base,
                ssm_a_h,
                dt_bias_h,
                dj->alpha[(size_t)t * ab_stride + h],
                dj->beta_raw[(size_t)t * ab_stride + h],
                q_scale,
                dj->eps,
                dj->use_sigmoid_gate,
                qn,
                kn
            );
            if (__builtin_expect(snap_s_base != NULL && t + 1u < batch, 0)) {
                HVX_Vector *dst = (HVX_Vector *)(snap_s_base + (size_t)t * snap_s_stride + (size_t)h * d_k * d_v);
                for (uint32_t v = 0; v < s_head_vecs; v++) {
                    dst[v] = s_base[v];
                }
            }
        }
        if (++kh == n_kh) kh = 0u;
    }
}
