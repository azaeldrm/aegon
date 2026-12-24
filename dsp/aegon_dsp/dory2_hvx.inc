#ifndef AEGON_DORY2_HVX_INC
#define AEGON_DORY2_HVX_INC

#define DORY2_COND_NORM_AFFINE 0u
#define DORY2_COND_MUL_VEC     1u
#define DORY2_COND_ADD_GATED   2u
#define DORY2_COND_LOOP_ENTRY  3u
#define DORY2_COND_LOOP_EXIT   4u
#define DORY2_COND_RELU2            5u
#define DORY2_COND_RELU2_QUANT_Q4ST 6u

#define DORY2_MAX_WRITES 4u
#define DORY2_MAX_DK     128u

static __attribute__((always_inline)) inline HVX_Vector dory2_load_vec(const float *p, uint32_t aligned) {
    return aligned ? *(const HVX_Vector *)p : hvx_load_unaligned(p);
}

static __attribute__((always_inline)) inline void dory2_store_vec(float *p, HVX_Vector v, uint32_t aligned) {
    if (aligned) *(HVX_Vector *)p = v;
    else hvx_store_unaligned(p, v);
}

static __attribute__((noinline)) void run_dory2_conv_silu_slice(uint32_t tid) {
    const dory2_conv_job_t *cj = &g_ctx.dory2_conv_job;
    uint32_t dim = cj->conv_ch;
    uint32_t batch = cj->batch;
    uint32_t in_stride = cj->in_stride;
    uint32_t nt = g_ctx.n_threads;
    uint32_t n_vec = dim >> 5;
    uint32_t chunk_v = (n_vec + nt - 1u) / nt;
    uint32_t c0 = (tid * chunk_v) << 5;
    uint32_t c1 = ((tid + 1u) * chunk_v) << 5;
    if (tid + 1u == nt || c1 > dim) c1 = dim;
    if (c0 >= dim) return;

    const float *in_base = cj->in_base;
    const float *w = cj->conv_w;
    float *h0 = cj->conv_hist;
    float *h1 = cj->conv_hist + dim;
    float *h2 = cj->conv_hist + 2u * dim;
    float *out_base = cj->out_base;
    uint32_t out_stride = (out_base == in_base) ? in_stride : dim;
    uint32_t in_al = ((((uintptr_t)in_base) & 127u) == 0u) && ((in_stride & 31u) == 0u);
    uint32_t out_al = ((((uintptr_t)out_base) & 127u) == 0u) && ((out_stride & 31u) == 0u);

    uint32_t c = c0;
    for (; c + 32u <= c1; c += 32u) {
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
    for (; c < c1; c++) {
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

static __attribute__((always_inline)) inline void dory2_l2_norm_vec(
    const float *src, float *dst, uint32_t dk, float extra_scale
) {
    uint32_t nv = dk >> 5;
    HVX_Vector ss_v = Q6_V_vzero();
    for (uint32_t i = 0u; i < nv; i++) {
        HVX_Vector vi = hvx_load_unaligned(src + (i << 5));
        ss_v = Q6_Vqf32_vadd_Vqf32Vqf32(ss_v, Q6_Vqf32_vmpy_VsfVsf(vi, vi));
    }
    float ss = hvx_reduce_qf32_scalar(ss_v);
    float inv = extra_scale / dsp_sqrtf(ss + 1e-6f);
    HVX_Vector v_inv = hvx_splat_f32(inv);
    HVX_Vector *dv = (HVX_Vector *)dst;
    for (uint32_t i = 0u; i < nv; i++) {
        HVX_Vector vi = hvx_load_unaligned(src + (i << 5));
        dv[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vi, v_inv));
    }
}

static __attribute__((always_inline)) inline float dory2_dot_f32_aligned(
    const float *a, const float *b, uint32_t dk
) {
    uint32_t nv = dk >> 5;
    const HVX_Vector *av = (const HVX_Vector *)a;
    const HVX_Vector *bv = (const HVX_Vector *)b;
    HVX_Vector acc = Q6_V_vzero();
    for (uint32_t i = 0u; i < nv; i++) {
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(av[i], bv[i]));
    }
    return hvx_reduce_qf32_scalar(acc);
}

static __attribute__((noinline)) void dory2_gdp_head_m3_dv32_batch(
    HVX_Vector *s_base,
    uint32_t dk,
    uint32_t batch,
    uint32_t h,
    uint32_t hv,
    uint32_t vd,
    uint32_t conv_ch,
    uint32_t conv_stride,
    uint32_t in_stride,
    float neg_exp_a,
    float dt_b,
    const float *conv_out,
    const float *gdp_in,
    const float *kn_thr,
    const float *qn_thr,
    const float *gr_thr,
    float *y_out
) {
    HVX_Vector v_zero = Q6_V_vzero();
    const float *k0 = kn_thr + 0u * dk;
    const float *k1 = kn_thr + 1u * dk;
    const float *k2 = kn_thr + 2u * dk;
    HVX_Vector r0 = v_zero, r1 = v_zero, r2 = v_zero;
#ifdef __hexagon__
    _Pragma("clang loop unroll(disable)")
#endif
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
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v0, p0)),
            hvx_splat_f32(b0)
        ));

        HVX_Vector p1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(r1), v_dec),
            Q6_Vqf32_vmpy_VsfVsf(u0, hvx_splat_f32(gt[0]))
        ));
        HVX_Vector u1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v1, p1)),
            hvx_splat_f32(b1)
        ));

        HVX_Vector p2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(r2), v_dec),
                Q6_Vqf32_vmpy_VsfVsf(u0, hvx_splat_f32(gt[1]))
            ),
            Q6_Vqf32_vmpy_VsfVsf(u1, hvx_splat_f32(gt[2]))
        ));
        HVX_Vector u2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v2, p2)),
            hvx_splat_f32(b2)
        ));

        HVX_Vector vo = v_zero;
        if (t + 1u < batch) {
            const float *kn_n = kn_thr + (size_t)(t + 1u) * 3u * dk;
            const float *nk0 = kn_n + 0u * dk;
            const float *nk1 = kn_n + 1u * dk;
            const float *nk2 = kn_n + 2u * dk;
            HVX_Vector nr0 = v_zero, nr1 = v_zero, nr2 = v_zero;
#ifdef __hexagon__
            _Pragma("clang loop unroll(disable)")
#endif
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
            r0 = nr0;
            r1 = nr1;
            r2 = nr2;
        } else {
#ifdef __hexagon__
            _Pragma("clang loop unroll(disable)")
#endif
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

static __attribute__((noinline)) void run_dory2_gdp_slice(uint32_t tid) {
    const dory2_gdp_job_t *dj = &g_ctx.dory2_gdp_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t hv = dj->n_v_heads;
    uint32_t dv = dj->d_v;
    uint32_t hk = dj->n_k_heads;
    uint32_t dk = dj->d_k;
    uint32_t m = dj->writes;
    uint32_t batch = dj->batch;
    if (hk == 0u || hv == 0u || dv == 0u || dk == 0u || m == 0u || m > DORY2_MAX_WRITES) return;

    uint32_t chunk = (hk + nt - 1u) / nt;
    uint32_t kh0 = tid * chunk;
    uint32_t kh1 = kh0 + chunk;
    if (kh0 >= hk) return;
    if (kh1 > hk) kh1 = hk;

    uint32_t ratio = hv / hk;
    uint32_t vd = hv * dv;
    uint32_t kd = hk * dk;
    uint32_t grp_len = ratio * dv;
    uint32_t conv_ch = m * (vd + kd) + kd;
    uint32_t conv_stride = dj->conv_stride;
    uint32_t in_stride = dj->in_stride;
    uint32_t dv_vecs = dv >> 5;
    float q_scale = 1.0f / dsp_sqrtf((float)dk);
    float eps = dj->eps;

    float *kn_thr = dj->kn_scratch + (size_t)tid * dj->kn_thr_stride;
    float *qn_thr = dj->qn_scratch + (size_t)tid * dj->qn_thr_stride;
    float *gr_thr = dj->gram_scratch + (size_t)tid * dj->gram_thr_stride;

    for (uint32_t kh = kh0; kh < kh1; kh++) {
        uint32_t h_start = kh * ratio;
        uint32_t h_end = h_start + ratio;
        l2fetch_1d(dj->s_state + (size_t)h_start * dk * dv, dk * dv * 4u);
        for (uint32_t t = 0u; t < batch; t++) {
            const float *conv_t = dj->conv_out + (size_t)t * conv_stride;
            const float *k_base = conv_t + (size_t)m * vd;
            const float *q_base = k_base + (size_t)m * kd;
            float *kn_t = kn_thr + (size_t)t * m * dk;
            float *qn_t = qn_thr + (size_t)t * dk;
            for (uint32_t s = 0u; s < m; s++) {
                dory2_l2_norm_vec(k_base + (size_t)s * kd + (size_t)kh * dk, kn_t + (size_t)s * dk, dk, 1.0f);
            }
            dory2_l2_norm_vec(q_base + (size_t)kh * dk, qn_t, dk, q_scale);
            if (m == 3u) {
                float *gt = gr_thr + (size_t)t * 16u;
                gt[0] = dory2_dot_f32_aligned(kn_t + 0u * dk, kn_t + 1u * dk, dk);
                gt[1] = dory2_dot_f32_aligned(kn_t + 0u * dk, kn_t + 2u * dk, dk);
                gt[2] = dory2_dot_f32_aligned(kn_t + 1u * dk, kn_t + 2u * dk, dk);
            }
        }

        for (uint32_t h = h_start; h < h_end; h++) {
            HVX_Vector *s_base = (HVX_Vector *)(dj->s_state + (size_t)h * dk * dv);
            if (h + 1u < h_end) {
                l2fetch_1d(dj->s_state + (size_t)(h + 1u) * dk * dv, dk * dv * 4u);
            }
            float neg_exp_a = -dsp_expf(dj->a_log[h]);
            float dt_b = dj->dt_bias[h];

            if (m == 3u && dv == 32u) {
                dory2_gdp_head_m3_dv32_batch(
                    s_base, dk, batch, h, hv, vd, conv_ch, conv_stride, in_stride,
                    neg_exp_a, dt_b, dj->conv_out, dj->gdp_in, kn_thr, qn_thr, gr_thr, dj->y_out
                );
            } else {
                HVX_Vector v_zero = Q6_V_vzero();
                for (uint32_t t = 0u; t < batch; t++) {
                    const float *conv_t = dj->conv_out + (size_t)t * conv_stride;
                    const float *in_t = dj->gdp_in + (size_t)t * in_stride;
                    const float *z_t = in_t + conv_ch;
                    const float *b_t = z_t + vd;
                    const float *a_t = b_t + (size_t)m * hv;
                    const float *kn_t = kn_thr + (size_t)t * m * dk;
                    const float *qn_t = qn_thr + (size_t)t * dk;

                    float dec = dsp_expf(neg_exp_a * dsp_softplus(a_t[h] + dt_b));
                    HVX_Vector v_dec = hvx_splat_f32(dec);
                    for (uint32_t i = 0u; i < dk * dv_vecs; i++) {
                        s_base[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s_base[i], v_dec));
                    }
                    for (uint32_t s = 0u; s < m; s++) {
                        const float *ks = kn_t + (size_t)s * dk;
                        const float *vs = conv_t + (size_t)(s * hv + h) * dv;
                        HVX_Vector v_bet = hvx_splat_f32(dsp_sigmoid(b_t[s * hv + h]));
                        for (uint32_t vv = 0u; vv < dv_vecs; vv++) {
                            HVX_Vector pred = v_zero;
                            for (uint32_t i = 0u; i < dk; i++) {
                                pred = Q6_Vqf32_vadd_Vqf32Vqf32(
                                    pred,
                                    Q6_Vqf32_vmpy_VsfVsf(s_base[i * dv_vecs + vv], hvx_splat_f32(ks[i]))
                                );
                            }
                            HVX_Vector v_in = hvx_load_unaligned(vs + (vv << 5));
                            HVX_Vector u = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v_in, Q6_Vsf_equals_Vqf32(pred))),
                                v_bet
                            ));
                            for (uint32_t i = 0u; i < dk; i++) {
                                s_base[i * dv_vecs + vv] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                                    Q6_Vqf32_vmpy_VsfVsf(u, hvx_splat_f32(ks[i])),
                                    s_base[i * dv_vecs + vv]
                                ));
                            }
                        }
                    }
                    for (uint32_t vv = 0u; vv < dv_vecs; vv++) {
                        HVX_Vector vo = v_zero;
                        for (uint32_t i = 0u; i < dk; i++) {
                            vo = Q6_Vqf32_vadd_Vqf32Vqf32(
                                vo,
                                Q6_Vqf32_vmpy_VsfVsf(s_base[i * dv_vecs + vv], hvx_splat_f32(qn_t[i]))
                            );
                        }
                        HVX_Vector zv = hvx_load_unaligned(z_t + (size_t)h * dv + (vv << 5));
                        HVX_Vector yv = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(vo), hvx_silu_fast(zv)));
                        hvx_store_unaligned(dj->y_out + (size_t)t * vd + (size_t)h * dv + (vv << 5), yv);
                    }
                }
            }
        }

        uint32_t grp_vecs = grp_len >> 5;
        const float *nwg = dj->norm_w + (size_t)kh * grp_len;
        uint32_t nw_al = ((((uintptr_t)nwg) & 127u) == 0u);
        for (uint32_t t = 0u; t < batch; t++) {
            float *yg = dj->y_out + (size_t)t * vd + (size_t)kh * grp_len;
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
}

static __attribute__((noinline)) void dory2_relu2_quant_q4st_range(
    const float *x, uint32_t cols, uint32_t tid, uint32_t nt
) {
    uint32_t n_groups = cols >> 5;
    uint32_t n_blk32 = cols >> 10;
    uint32_t chunk = (n_blk32 + nt - 1u) / nt;
    uint32_t c0 = tid * chunk;
    uint32_t c1 = c0 + chunk;
    if (c1 > n_blk32) c1 = n_blk32;

    uint32_t x_al = (((uintptr_t)x) & 127u) == 0u;
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector *vout = (HVX_Vector *)g_ctx.xb_lohi_st_vtcm;
    HVX_Vector * __restrict tmp = (g_ctx.udma_buf_vtcm != NULL)
        ? (HVX_Vector *)(g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES)
        : g_q4st_scratch[tid].s_buf[0];

    for (uint32_t c = c0; c < c1; c++) {
        uint32_t g8_base = c << 2;
        HVX_Vector * __restrict lo = tmp;
        HVX_Vector * __restrict hi = tmp + 4u;
        for (uint32_t w = 0u; w < 4u; w++) {
            uint32_t g_base = (g8_base + w) << 3;
            const float *x_base = x + (g_base << 5);
            HVX_Vector acc_lo = v_zero, acc_hi = v_zero;
            for (uint32_t k = 0u; k < 8u; k++) {
                uint32_t g = g_base + k;
                HVX_Vector xv = dory2_load_vec(x_base + (k << 5), x_al);
                HVX_Vector r = Q6_Vsf_vmax_VsfVsf(xv, v_zero);
                HVX_Vector y = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r, r));
                HVX_Vector vb = hvx_quant_group32_vec(y, &g_xb_sc[0][g], NULL, &g_xb_sum[0][g]);
                acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
            }
            lo[w] = acc_lo;
            hi[w] = acc_hi;
        }
        HVX_Vector tl0, tl1, tl2, tl3, th0, th1, th2, th3;
        q4st_transpose4(lo[0], lo[1], lo[2], lo[3], &tl0, &tl1, &tl2, &tl3);
        q4st_transpose4(hi[0], hi[1], hi[2], hi[3], &th0, &th1, &th2, &th3);
        HVX_Vector *vo = vout + (g8_base << 1);
        vo[0] = tl0; vo[1] = th0;
        vo[2] = tl1; vo[3] = th1;
        vo[4] = tl2; vo[5] = th2;
        vo[6] = tl3; vo[7] = th3;
    }

    if (tid == 0u) {
        uint32_t pad_g = (n_groups + 63u) & ~63u;
        for (uint32_t g = n_groups; g < pad_g; g++) {
            g_xb_sc[0][g] = 0u;
            g_xb_sum[0][g] = 0;
        }
    }
}

static __attribute__((noinline)) void run_dory2_cond_range(
    const dory2_cond_job_t *cj, uint32_t tid, uint32_t nt
) {
    uint32_t op = cj->op;
    uint32_t batch = cj->batch;
    uint32_t dim = cj->dim;
    uint32_t nv = dim >> 5;

    if (op == DORY2_COND_RELU2_QUANT_Q4ST) {
        dory2_relu2_quant_q4st_range(cj->dst, dim, tid, nt);
        return;
    }

    if (op == DORY2_COND_RELU2) {
        uint32_t total_v = batch * nv;
        uint32_t chunk = (total_v + nt - 1u) / nt;
        uint32_t v0 = tid * chunk;
        uint32_t v1 = v0 + chunk;
        if (v0 >= total_v) return;
        if (v1 > total_v) v1 = total_v;
        HVX_Vector v_zero = Q6_V_vzero();
        uint32_t al = ((((uintptr_t)cj->dst) & 127u) == 0u);
        for (uint32_t v = v0; v < v1; v++) {
            float *p = cj->dst + (size_t)(v << 5);
            HVX_Vector x = dory2_load_vec(p, al);
            HVX_Vector r = Q6_Vsf_vmax_VsfVsf(x, v_zero);
            dory2_store_vec(p, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r, r)), al);
        }
        return;
    }

    uint32_t chunk = (batch + nt - 1u) / nt;
    uint32_t t0 = tid * chunk;
    uint32_t t1 = t0 + chunk;
    if (t0 >= batch) return;
    if (t1 > batch) t1 = batch;

    HVX_Vector v_one = hvx_splat_f32(1.0f);

    if (op == DORY2_COND_NORM_AFFINE) {
        float eps = cj->eps;
        uint32_t nw_al = ((((uintptr_t)cj->vec0) & 127u) == 0u);
        uint32_t has_aff = (cj->vec1 != NULL) ? 1u : 0u;
        uint32_t g_al = has_aff && ((((uintptr_t)cj->vec1) & 127u) == 0u);
        uint32_t b_al = has_aff && ((((uintptr_t)cj->vec2) & 127u) == 0u);
        for (uint32_t t = t0; t < t1; t++) {
            const float *src_t = cj->src0 + (size_t)t * dim;
            float *dst_t = cj->dst + (size_t)t * dim;
            uint32_t s_al = ((((uintptr_t)src_t) & 127u) == 0u);
            uint32_t d_al = ((((uintptr_t)dst_t) & 127u) == 0u);
            HVX_Vector ss_v = Q6_V_vzero();
            for (uint32_t i = 0u; i < nv; i++) {
                HVX_Vector vi = dory2_load_vec(src_t + (i << 5), s_al);
                ss_v = Q6_Vqf32_vadd_Vqf32Vqf32(ss_v, Q6_Vqf32_vmpy_VsfVsf(vi, vi));
            }
            HVX_Vector v_inv = hvx_splat_f32(1.0f / dsp_sqrtf(hvx_reduce_qf32_scalar(ss_v) / (float)dim + eps));
            if (has_aff) {
                for (uint32_t i = 0u; i < nv; i++) {
                    HVX_Vector vi = dory2_load_vec(src_t + (i << 5), s_al);
                    HVX_Vector wi = dory2_load_vec(cj->vec0 + (i << 5), nw_al);
                    HVX_Vector gi = dory2_load_vec(cj->vec1 + (i << 5), g_al);
                    HVX_Vector bi = dory2_load_vec(cj->vec2 + (i << 5), b_al);
                    HVX_Vector xn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vi, v_inv)), wi
                    ));
                    HVX_Vector sc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_one, gi));
                    HVX_Vector out_v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(xn, sc), bi));
                    dory2_store_vec(dst_t + (i << 5), out_v, d_al);
                }
            } else {
                for (uint32_t i = 0u; i < nv; i++) {
                    HVX_Vector vi = dory2_load_vec(src_t + (i << 5), s_al);
                    HVX_Vector wi = dory2_load_vec(cj->vec0 + (i << 5), nw_al);
                    HVX_Vector xn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vi, v_inv)), wi
                    ));
                    dory2_store_vec(dst_t + (i << 5), xn, d_al);
                }
            }
        }
        return;
    }

    if (op == DORY2_COND_MUL_VEC) {
        uint32_t v_al = ((((uintptr_t)cj->vec0) & 127u) == 0u);
        for (uint32_t t = t0; t < t1; t++) {
            float *dst_t = cj->dst + (size_t)t * dim;
            uint32_t d_al = ((((uintptr_t)dst_t) & 127u) == 0u);
            for (uint32_t i = 0u; i < nv; i++) {
                HVX_Vector dv = dory2_load_vec(dst_t + (i << 5), d_al);
                HVX_Vector gv = dory2_load_vec(cj->vec0 + (i << 5), v_al);
                dory2_store_vec(dst_t + (i << 5), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(dv, gv)), d_al);
            }
        }
        return;
    }

    if (op == DORY2_COND_ADD_GATED) {
        uint32_t has_gate = (cj->vec0 != NULL) ? 1u : 0u;
        uint32_t g_al = has_gate && ((((uintptr_t)cj->vec0) & 127u) == 0u);
        for (uint32_t t = t0; t < t1; t++) {
            float *dst_t = cj->dst + (size_t)t * dim;
            const float *src_t = cj->src0 + (size_t)t * dim;
            uint32_t d_al = ((((uintptr_t)dst_t) & 127u) == 0u);
            uint32_t s_al = ((((uintptr_t)src_t) & 127u) == 0u);
            if (has_gate) {
                for (uint32_t i = 0u; i < nv; i++) {
                    HVX_Vector hv = dory2_load_vec(dst_t + (i << 5), d_al);
                    HVX_Vector yv = dory2_load_vec(src_t + (i << 5), s_al);
                    HVX_Vector gv = dory2_load_vec(cj->vec0 + (i << 5), g_al);
                    HVX_Vector sc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_one, gv));
                    HVX_Vector out_v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(yv, sc), hv));
                    dory2_store_vec(dst_t + (i << 5), out_v, d_al);
                }
            } else {
                for (uint32_t i = 0u; i < nv; i++) {
                    HVX_Vector hv = dory2_load_vec(dst_t + (i << 5), d_al);
                    HVX_Vector yv = dory2_load_vec(src_t + (i << 5), s_al);
                    dory2_store_vec(dst_t + (i << 5), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(hv, yv)), d_al);
                }
            }
        }
        return;
    }

    if (op == DORY2_COND_LOOP_ENTRY) {
        uint32_t k_loop = cj->k_loop;
        float eps = cj->eps;
        uint32_t nw_al = (k_loop > 0u) && ((((uintptr_t)cj->vec0) & 127u) == 0u);
        uint32_t eg_al = (k_loop > 0u) && ((((uintptr_t)cj->vec1) & 127u) == 0u);
        uint32_t eb_al = (k_loop > 0u) && ((((uintptr_t)cj->vec2) & 127u) == 0u);
        uint32_t im_al = (k_loop > 0u) && ((((uintptr_t)cj->vec3) & 127u) == 0u);
        for (uint32_t t = t0; t < t1; t++) {
            float *h_t = cj->dst + (size_t)t * dim;
            float *li_t = cj->dst1 + (size_t)t * dim;
            const float *st_t = cj->src0 + (size_t)t * dim;
            const float *hi_t = cj->src1 + (size_t)t * dim;
            uint32_t h_al = ((((uintptr_t)h_t) & 127u) == 0u);
            uint32_t li_al = ((((uintptr_t)li_t) & 127u) == 0u);
            uint32_t st_al = ((((uintptr_t)st_t) & 127u) == 0u);
            uint32_t hi_al = ((((uintptr_t)hi_t) & 127u) == 0u);
            if (k_loop == 0u) {
                for (uint32_t i = 0u; i < nv; i++) {
                    HVX_Vector sv = dory2_load_vec(st_t + (i << 5), st_al);
                    HVX_Vector hiv = dory2_load_vec(hi_t + (i << 5), hi_al);
                    HVX_Vector liv = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(sv, hiv));
                    dory2_store_vec(li_t + (i << 5), liv, li_al);
                    dory2_store_vec(h_t + (i << 5), liv, h_al);
                }
            } else {
                HVX_Vector ss_v = Q6_V_vzero();
                for (uint32_t i = 0u; i < nv; i++) {
                    HVX_Vector sv = dory2_load_vec(st_t + (i << 5), st_al);
                    HVX_Vector hiv = dory2_load_vec(hi_t + (i << 5), hi_al);
                    HVX_Vector liv = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(sv, hiv));
                    dory2_store_vec(li_t + (i << 5), liv, li_al);
                    ss_v = Q6_Vqf32_vadd_Vqf32Vqf32(ss_v, Q6_Vqf32_vmpy_VsfVsf(liv, liv));
                }
                HVX_Vector v_inv = hvx_splat_f32(1.0f / dsp_sqrtf(hvx_reduce_qf32_scalar(ss_v) / (float)dim + eps));
                for (uint32_t i = 0u; i < nv; i++) {
                    HVX_Vector liv = dory2_load_vec(li_t + (i << 5), li_al);
                    HVX_Vector nw = dory2_load_vec(cj->vec0 + (i << 5), nw_al);
                    HVX_Vector eg = dory2_load_vec(cj->vec1 + (i << 5), eg_al);
                    HVX_Vector eb = dory2_load_vec(cj->vec2 + (i << 5), eb_al);
                    HVX_Vector im = dory2_load_vec(cj->vec3 + (i << 5), im_al);
                    HVX_Vector hiv = dory2_load_vec(hi_t + (i << 5), hi_al);
                    HVX_Vector xn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(liv, v_inv)), nw
                    ));
                    HVX_Vector sc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_one, eg));
                    HVX_Vector acc = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(xn, sc), eb);
                    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(im, hiv));
                    dory2_store_vec(h_t + (i << 5), Q6_Vsf_equals_Vqf32(acc), h_al);
                }
            }
        }
        return;
    }

    if (op == DORY2_COND_LOOP_EXIT) {
        HVX_Vector v_k0 = hvx_splat_f32((cj->k_loop == 0u) ? 1.0f : 0.0f);
        uint32_t b_al = ((((uintptr_t)cj->vec0) & 127u) == 0u);
        uint32_t ba_al = ((((uintptr_t)cj->vec1) & 127u) == 0u);
        uint32_t ex_al = ((((uintptr_t)cj->vec2) & 127u) == 0u);
        for (uint32_t t = t0; t < t1; t++) {
            float *st_t = cj->dst + (size_t)t * dim;
            const float *h_t = cj->src0 + (size_t)t * dim;
            const float *sp_t = cj->src1 + (size_t)t * dim;
            uint32_t st_al = ((((uintptr_t)st_t) & 127u) == 0u);
            uint32_t h_al = ((((uintptr_t)h_t) & 127u) == 0u);
            uint32_t sp_al = ((((uintptr_t)sp_t) & 127u) == 0u);
            for (uint32_t i = 0u; i < nv; i++) {
                HVX_Vector st = dory2_load_vec(st_t + (i << 5), st_al);
                HVX_Vector hv = dory2_load_vec(h_t + (i << 5), h_al);
                HVX_Vector sp = dory2_load_vec(sp_t + (i << 5), sp_al);
                HVX_Vector spb = dory2_load_vec(cj->vec0 + (i << 5), b_al);
                HVX_Vector ba = dory2_load_vec(cj->vec1 + (i << 5), ba_al);
                HVX_Vector ex = dory2_load_vec(cj->vec2 + (i << 5), ex_al);
                HVX_Vector sig = hvx_sigmoid_fast(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(sp, spb)));
                HVX_Vector beta = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(sig, ba));
                HVX_Vector diff_hs = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(hv, st));
                HVX_Vector new_v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(beta, diff_hs), st));
                HVX_Vector g_ex = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_k0, ex));
                HVX_Vector diff_ns = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(new_v, st));
                HVX_Vector out_st = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(g_ex, diff_ns), st));
                dory2_store_vec(st_t + (i << 5), out_st, st_al);
            }
        }
        return;
    }
}

static __attribute__((noinline)) void run_dory2_cond_slice(uint32_t tid) {
    run_dory2_cond_range(&g_ctx.dory2_cond_job, tid, g_ctx.n_threads);
}

#endif
