#ifndef AEGON_DORY2_HVX_INC
#define AEGON_DORY2_HVX_INC

#define DORY2_COND_NORM_AFFINE 0u
#define DORY2_COND_MUL_VEC     1u
#define DORY2_COND_ADD_GATED   2u
#define DORY2_COND_LOOP_ENTRY  3u
#define DORY2_COND_LOOP_EXIT   4u
#define DORY2_COND_RELU2            5u
#define DORY2_COND_RELU2_QUANT_Q4ST 6u

#define DORY2_MAX_WRITES         4u
#define DORY2_MAX_DK             128u
#define DORY2_CONV_BLK_V         16u
#define DORY2_CONV_T_BLK         16u
#define DORY2_HMX_BIAS_RESERVE   2048u
#define DORY2_GDP_MAX_BATCH      128u

static uint64_t g_dory2_gdp_sub_ticks[3];

static inline size_t dory2_hvx_align128(size_t v) {
    return (v + 127u) & ~(size_t)127u;
}

static __attribute__((always_inline)) inline HVX_Vector dory2_load_vec(const float *p, uint32_t aligned) {
    return aligned ? *(const HVX_Vector *)p : hvx_load_unaligned(p);
}

static __attribute__((always_inline)) inline void dory2_store_vec(float *p, HVX_Vector v, uint32_t aligned) {
    if (aligned) *(HVX_Vector *)p = v;
    else hvx_store_unaligned(p, v);
}

static __attribute__((noinline)) void dory2_conv_block_aligned(
    const float * __restrict in_base,
    float * __restrict out_base,
    uint32_t in_stride,
    uint32_t out_stride,
    uint32_t batch,
    uint32_t cb,
    uint32_t blk_v,
    const HVX_Vector * __restrict vw0,
    const HVX_Vector * __restrict vw1,
    const HVX_Vector * __restrict vw2,
    const HVX_Vector * __restrict vw3,
    HVX_Vector * __restrict h_ring0,
    HVX_Vector * __restrict h_ring1,
    HVX_Vector * __restrict h_ring2,
    uint32_t * __restrict out_rot
) {
    const uint32_t blk_bytes = blk_v << 7;
    const uint32_t stride_bytes = in_stride << 2;
    const uint32_t can_2d = (stride_bytes <= 65535u) ? 1u : 0u;
    HVX_Vector * __restrict p0 = h_ring0;
    HVX_Vector * __restrict p1 = h_ring1;
    HVX_Vector * __restrict p2 = h_ring2;

    if (can_2d) {
        uint32_t h0_pf = (batch < DORY2_CONV_T_BLK) ? batch : DORY2_CONV_T_BLK;
        l2fetch_2d(in_base + cb, blk_bytes, stride_bytes, h0_pf);
    } else {
        l2fetch_1d(in_base + cb, blk_bytes);
        if (batch > 1u) l2fetch_1d(in_base + in_stride + cb, blk_bytes);
    }

    for (uint32_t t0 = 0u; t0 < batch; t0 += DORY2_CONV_T_BLK) {
        uint32_t t1 = t0 + DORY2_CONV_T_BLK;
        if (t1 > batch) t1 = batch;
        if (can_2d && t1 < batch) {
            uint32_t nt_pf = batch - t1;
            if (nt_pf > DORY2_CONV_T_BLK) nt_pf = DORY2_CONV_T_BLK;
            l2fetch_2d(in_base + (size_t)t1 * in_stride + cb, blk_bytes, stride_bytes, nt_pf);
        }
        for (uint32_t t = t0; t < t1; t++) {
            if (!can_2d && t + 2u < batch) {
                l2fetch_1d(in_base + (size_t)(t + 2u) * in_stride + cb, blk_bytes);
            }
            const HVX_Vector * __restrict ip = (const HVX_Vector *)(in_base + (size_t)t * in_stride + cb);
            HVX_Vector * __restrict op = (HVX_Vector *)(out_base + (size_t)t * out_stride + cb);
            for (uint32_t v = 0u; v < blk_v; v++) {
                HVX_Vector a0 = p0[v];
                HVX_Vector a1 = p1[v];
                HVX_Vector a2 = p2[v];
                HVX_Vector a3 = ip[v];
                p0[v] = a3;
                HVX_Vector s = Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vw0[v], a0), Q6_Vqf32_vmpy_VsfVsf(vw1[v], a1)),
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vw2[v], a2), Q6_Vqf32_vmpy_VsfVsf(vw3[v], a3))
                );
                op[v] = hvx_silu_fast(Q6_Vsf_equals_Vqf32(s));
            }
            HVX_Vector *tmp = p0;
            p0 = p1;
            p1 = p2;
            p2 = tmp;
        }
    }
    *out_rot = batch % 3u;
}

static __attribute__((noinline)) void dory2_conv_block_unaligned(
    const float * __restrict in_base,
    float * __restrict out_base,
    uint32_t in_stride,
    uint32_t out_stride,
    uint32_t batch,
    uint32_t cb,
    uint32_t blk_v,
    const HVX_Vector * __restrict vw0,
    const HVX_Vector * __restrict vw1,
    const HVX_Vector * __restrict vw2,
    const HVX_Vector * __restrict vw3,
    HVX_Vector * __restrict h_ring0,
    HVX_Vector * __restrict h_ring1,
    HVX_Vector * __restrict h_ring2,
    uint32_t * __restrict out_rot
) {
    const uint32_t blk_bytes = blk_v << 7;
    const uint32_t stride_bytes = in_stride << 2;
    const uint32_t can_2d = (stride_bytes <= 65535u) ? 1u : 0u;
    HVX_Vector * __restrict p0 = h_ring0;
    HVX_Vector * __restrict p1 = h_ring1;
    HVX_Vector * __restrict p2 = h_ring2;

    if (can_2d) {
        uint32_t h0_pf = (batch < DORY2_CONV_T_BLK) ? batch : DORY2_CONV_T_BLK;
        l2fetch_2d(in_base + cb, blk_bytes, stride_bytes, h0_pf);
    }

    for (uint32_t t0 = 0u; t0 < batch; t0 += DORY2_CONV_T_BLK) {
        uint32_t t1 = t0 + DORY2_CONV_T_BLK;
        if (t1 > batch) t1 = batch;
        if (can_2d && t1 < batch) {
            uint32_t nt_pf = batch - t1;
            if (nt_pf > DORY2_CONV_T_BLK) nt_pf = DORY2_CONV_T_BLK;
            l2fetch_2d(in_base + (size_t)t1 * in_stride + cb, blk_bytes, stride_bytes, nt_pf);
        }
        for (uint32_t t = t0; t < t1; t++) {
            const float *ip = in_base + (size_t)t * in_stride + cb;
            float *op = out_base + (size_t)t * out_stride + cb;
            for (uint32_t v = 0u; v < blk_v; v++) {
                HVX_Vector a0 = p0[v];
                HVX_Vector a1 = p1[v];
                HVX_Vector a2 = p2[v];
                HVX_Vector a3 = hvx_load_unaligned(ip + (v << 5));
                p0[v] = a3;
                HVX_Vector s = Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vw0[v], a0), Q6_Vqf32_vmpy_VsfVsf(vw1[v], a1)),
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vw2[v], a2), Q6_Vqf32_vmpy_VsfVsf(vw3[v], a3))
                );
                hvx_store_unaligned(op + (v << 5), hvx_silu_fast(Q6_Vsf_equals_Vqf32(s)));
            }
            HVX_Vector *tmp = p0;
            p0 = p1;
            p1 = p2;
            p2 = tmp;
        }
    }
    *out_rot = batch % 3u;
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
    if (c0 >= dim || batch == 0u) return;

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
    if (batch >= 4u && g_ctx.udma_buf_vtcm != NULL && g_ctx.vtcm_bytes >= VTCM_TOTAL_USED_BYTES) {
        HVX_Vector *vt = (HVX_Vector *)(g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES);
        HVX_Vector *vw0 = vt + 0u * DORY2_CONV_BLK_V;
        HVX_Vector *vw1 = vt + 1u * DORY2_CONV_BLK_V;
        HVX_Vector *vw2 = vt + 2u * DORY2_CONV_BLK_V;
        HVX_Vector *vw3 = vt + 3u * DORY2_CONV_BLK_V;
        HVX_Vector *hr[3];
        hr[0] = vt + 4u * DORY2_CONV_BLK_V;
        hr[1] = vt + 5u * DORY2_CONV_BLK_V;
        hr[2] = vt + 6u * DORY2_CONV_BLK_V;

        for (; c + 32u <= c1; c += (DORY2_CONV_BLK_V << 5)) {
            uint32_t rem_v = (c1 - c) >> 5;
            uint32_t blk_v = (rem_v > DORY2_CONV_BLK_V) ? DORY2_CONV_BLK_V : rem_v;
            for (uint32_t v = 0u; v < blk_v; v++) {
                uint32_t cc = c + (v << 5);
                hvx_load_conv4_weights(w + (cc << 2), &vw0[v], &vw1[v], &vw2[v], &vw3[v]);
                hr[0][v] = hvx_load_unaligned(h0 + cc);
                hr[1][v] = hvx_load_unaligned(h1 + cc);
                hr[2][v] = hvx_load_unaligned(h2 + cc);
            }
            uint32_t rot = 0u;
            if (in_al && out_al) {
                dory2_conv_block_aligned(
                    in_base, out_base, in_stride, out_stride, batch, c, blk_v,
                    vw0, vw1, vw2, vw3, hr[0], hr[1], hr[2], &rot
                );
            } else {
                dory2_conv_block_unaligned(
                    in_base, out_base, in_stride, out_stride, batch, c, blk_v,
                    vw0, vw1, vw2, vw3, hr[0], hr[1], hr[2], &rot
                );
            }
            const HVX_Vector *f0 = hr[rot];
            const HVX_Vector *f1 = hr[(rot + 1u) % 3u];
            const HVX_Vector *f2 = hr[(rot + 2u) % 3u];
            for (uint32_t v = 0u; v < blk_v; v++) {
                uint32_t cc = c + (v << 5);
                hvx_store_unaligned(h0 + cc, f0[v]);
                hvx_store_unaligned(h1 + cc, f1[v]);
                hvx_store_unaligned(h2 + cc, f2[v]);
            }
            if (blk_v < DORY2_CONV_BLK_V) {
                c += (blk_v << 5);
                break;
            }
        }
    } else {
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

static __attribute__((always_inline)) inline HVX_Vector dory2_hvx_logf_pos_fast(HVX_Vector x) {
    HVX_Vector v_exp_i = Q6_Vw_vsub_VwVw(
        Q6_Vw_vasr_VwR(Q6_V_vand_VV(x, Q6_V_vsplat_R(0x7f800000)), 23),
        Q6_V_vsplat_R(127)
    );
    HVX_Vector v_m = Q6_V_vor_VV(
        Q6_V_vand_VV(x, Q6_V_vsplat_R(0x007fffff)),
        Q6_V_vsplat_R(0x3f800000)
    );
    HVX_VectorPred q_gt = Q6_Q_vcmp_gt_VwVw(v_m, Q6_V_vsplat_R(0x3fb504f3));
    HVX_Vector v_m_half = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_m, hvx_splat_f32(0.5f)));
    HVX_Vector v_e_inc = Q6_Vw_vadd_VwVw(v_exp_i, Q6_V_vsplat_R(1));
    v_m = Q6_V_vmux_QVV(q_gt, v_m_half, v_m);
    v_exp_i = Q6_V_vmux_QVV(q_gt, v_e_inc, v_exp_i);

    HVX_Vector c_one = hvx_splat_f32(1.0f);
    HVX_Vector num = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v_m, c_one));
    HVX_Vector den = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_m, c_one));
    HVX_Vector t = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(num, hvx_rcpf_fast(den)));
    HVX_Vector t2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(t, t));
    HVX_Vector p = hvx_splat_f32(0.14285714f);
    p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p, t2), hvx_splat_f32(0.2f)));
    p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p, t2), hvx_splat_f32(0.33333333f)));
    p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p, t2), c_one));
    HVX_Vector two_t = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(t, hvx_splat_f32(2.0f)));
    HVX_Vector p_sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(two_t, p));
    HVX_Vector ef = Q6_Vsf_equals_Vw(v_exp_i);
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
        Q6_Vqf32_vmpy_VsfVsf(ef, hvx_splat_f32(0.69314718f)), p_sf
    ));
}

static __attribute__((always_inline)) inline HVX_Vector dory2_hvx_softplus_fast(HVX_Vector x) {
    HVX_Vector v_20 = Q6_V_vsplat_R(0x41a00000);
    HVX_VectorPred q_hi = Q6_Q_vcmp_gt_VwVw(x, v_20);
    HVX_Vector neg_x = Q6_V_vxor_VV(x, Q6_V_vsplat_R((int32_t)0x80000000u));
    HVX_VectorPred q_lo = Q6_Q_vcmp_gt_VwVw(neg_x, v_20);
    HVX_Vector ex = hvx_expf_fast(x);
    HVX_Vector one_p_ex = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(hvx_splat_f32(1.0f), ex));
    HVX_Vector mid = dory2_hvx_logf_pos_fast(one_p_ex);
    HVX_Vector r = Q6_V_vmux_QVV(q_lo, ex, mid);
    return Q6_V_vmux_QVV(q_hi, x, r);
}

static __attribute__((noinline)) void dory2_gdp_gates_chunk32(
    const float * __restrict a_src,
    const float * __restrict b0_src,
    const float * __restrict b1_src,
    const float * __restrict b2_src,
    const float * __restrict neg_exp_a,
    const float * __restrict dt_b,
    uint32_t n,
    float * __restrict dec_out,
    float * __restrict b0_out,
    float * __restrict b1_out,
    float * __restrict b2_out
) {
    union {
        HVX_Vector v;
        float f[32];
    } tmp __attribute__((aligned(128)));
    tmp.v = Q6_V_vzero();

    for (uint32_t i = 0u; i < n; i++) tmp.f[i] = a_src[i];
    HVX_Vector va = tmp.v;
    for (uint32_t i = 0u; i < n; i++) tmp.f[i] = dt_b[i];
    HVX_Vector vdt = tmp.v;
    for (uint32_t i = 0u; i < n; i++) tmp.f[i] = neg_exp_a[i];
    HVX_Vector vna = tmp.v;
    HVX_Vector sp  = dory2_hvx_softplus_fast(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(va, vdt)));
    HVX_Vector dec = hvx_expf_fast(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vna, sp)));
    tmp.v = dec;
    for (uint32_t i = 0u; i < n; i++) dec_out[i] = tmp.f[i];

    tmp.v = Q6_V_vzero();
    for (uint32_t i = 0u; i < n; i++) tmp.f[i] = b0_src[i];
    tmp.v = hvx_sigmoid_fast(tmp.v);
    for (uint32_t i = 0u; i < n; i++) b0_out[i] = tmp.f[i];

    tmp.v = Q6_V_vzero();
    for (uint32_t i = 0u; i < n; i++) tmp.f[i] = b1_src[i];
    tmp.v = hvx_sigmoid_fast(tmp.v);
    for (uint32_t i = 0u; i < n; i++) b1_out[i] = tmp.f[i];

    tmp.v = Q6_V_vzero();
    for (uint32_t i = 0u; i < n; i++) tmp.f[i] = b2_src[i];
    tmp.v = hvx_sigmoid_fast(tmp.v);
    for (uint32_t i = 0u; i < n; i++) b2_out[i] = tmp.f[i];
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

static __attribute__((noinline)) void dory2_gdp_prep_kh_vtcm(
    const dory2_gdp_job_t * __restrict dj,
    uint32_t kh,
    uint32_t ratio,
    uint32_t vd,
    uint32_t kd,
    uint32_t conv_ch,
    float q_scale,
    float * __restrict kn_vt,
    float * __restrict qn_vt,
    float * __restrict gr_vt,
    HVX_Vector * __restrict v_pack,
    float * __restrict gates_vt
) {
    const uint32_t dk = dj->d_k;
    const uint32_t hv = dj->n_v_heads;
    const uint32_t batch = dj->batch;
    const uint32_t conv_stride = dj->conv_stride;
    const uint32_t in_stride = dj->in_stride;
    const uint32_t h_start = kh * ratio;
    const uint32_t n_pairs = ratio >> 1;
    const uint32_t has_tail = ratio & 1u;
    const uint32_t v_bytes = ratio << 7;
    const uint32_t k_bytes = dk << 2;
    const uint32_t v_al = ((((uintptr_t)dj->conv_out) & 127u) == 0u)
        && ((conv_stride & 31u) == 0u) && ((vd & 31u) == 0u);

    float neg_exp_a[32];
    float dt_b[32];
    float dec_tmp[32];
    float b0_tmp[32];
    float b1_tmp[32];
    float b2_tmp[32];
    const uint32_t b_bytes = ratio << 2;

    if (ratio <= 32u) {
        for (uint32_t i = 0u; i < ratio; i++) {
            uint32_t h = h_start + i;
            neg_exp_a[i] = -dsp_expf(dj->a_log[h]);
            dt_b[i] = dj->dt_bias[h];
        }
    } else {
        for (uint32_t h_off = 0u; h_off < ratio; h_off += 32u) {
            uint32_t n = ratio - h_off;
            if (n > 32u) n = 32u;
            for (uint32_t i = 0u; i < n; i++) {
                uint32_t h = h_start + h_off + i;
                neg_exp_a[i] = -dsp_expf(dj->a_log[h]);
                dt_b[i] = dj->dt_bias[h];
            }
            for (uint32_t t = 0u; t < batch; t++) {
                const float *in_t = dj->gdp_in + (size_t)t * in_stride;
                const float *b_t = in_t + conv_ch + vd;
                const float *a_t = b_t + (size_t)3u * hv;
                dory2_gdp_gates_chunk32(
                    a_t + h_start + h_off,
                    b_t + 0u * hv + h_start + h_off,
                    b_t + 1u * hv + h_start + h_off,
                    b_t + 2u * hv + h_start + h_off,
                    neg_exp_a, dt_b, n,
                    dec_tmp, b0_tmp, b1_tmp, b2_tmp
                );
                for (uint32_t i = 0u; i < n; i++) {
                    uint32_t lh = h_off + i;
                    uint32_t pair = lh >> 1;
                    if (pair < n_pairs) {
                        float *gd = gates_vt + ((size_t)pair * batch + t) * 8u + (lh & 1u) * 4u;
                        gd[0] = dec_tmp[i];
                        gd[1] = b0_tmp[i];
                        gd[2] = b1_tmp[i];
                        gd[3] = b2_tmp[i];
                    } else {
                        float *gd = gates_vt + (size_t)n_pairs * batch * 8u + (size_t)t * 4u;
                        gd[0] = dec_tmp[i];
                        gd[1] = b0_tmp[i];
                        gd[2] = b1_tmp[i];
                        gd[3] = b2_tmp[i];
                    }
                }
            }
        }
    }

    for (uint32_t p = 0u; p < 2u && p < batch; p++) {
        const float *ct = dj->conv_out + (size_t)p * conv_stride;
        l2fetch_1d(ct + (size_t)(0u * hv + h_start) * 32u, v_bytes);
        l2fetch_1d(ct + (size_t)(1u * hv + h_start) * 32u, v_bytes);
        l2fetch_1d(ct + (size_t)(2u * hv + h_start) * 32u, v_bytes);
        const float *kp = ct + (size_t)3u * vd;
        l2fetch_1d(kp + 0u * kd + (size_t)kh * dk, k_bytes);
        l2fetch_1d(kp + 1u * kd + (size_t)kh * dk, k_bytes);
        l2fetch_1d(kp + 2u * kd + (size_t)kh * dk, k_bytes);
        l2fetch_1d(kp + 3u * kd + (size_t)kh * dk, k_bytes);
        if (ratio <= 32u) {
            const float *bp = dj->gdp_in + (size_t)p * in_stride + conv_ch + vd;
            l2fetch_1d(bp + 0u * hv + h_start, b_bytes);
            l2fetch_1d(bp + 1u * hv + h_start, b_bytes);
            l2fetch_1d(bp + 2u * hv + h_start, b_bytes);
            l2fetch_1d(bp + 3u * hv + h_start, b_bytes);
        }
    }

    for (uint32_t t = 0u; t < batch; t++) {
        if (t + 2u < batch) {
            const float *ct_pf = dj->conv_out + (size_t)(t + 2u) * conv_stride;
            l2fetch_1d(ct_pf + (size_t)(0u * hv + h_start) * 32u, v_bytes);
            l2fetch_1d(ct_pf + (size_t)(1u * hv + h_start) * 32u, v_bytes);
            l2fetch_1d(ct_pf + (size_t)(2u * hv + h_start) * 32u, v_bytes);
            const float *k_pf = ct_pf + (size_t)3u * vd;
            l2fetch_1d(k_pf + 0u * kd + (size_t)kh * dk, k_bytes);
            l2fetch_1d(k_pf + 1u * kd + (size_t)kh * dk, k_bytes);
            l2fetch_1d(k_pf + 2u * kd + (size_t)kh * dk, k_bytes);
            l2fetch_1d(k_pf + 3u * kd + (size_t)kh * dk, k_bytes);
            if (ratio <= 32u) {
                const float *b_pf = dj->gdp_in + (size_t)(t + 2u) * in_stride + conv_ch + vd;
                l2fetch_1d(b_pf + 0u * hv + h_start, b_bytes);
                l2fetch_1d(b_pf + 1u * hv + h_start, b_bytes);
                l2fetch_1d(b_pf + 2u * hv + h_start, b_bytes);
                l2fetch_1d(b_pf + 3u * hv + h_start, b_bytes);
            }
        }
        if (ratio <= 32u) {
            const float *b_t = dj->gdp_in + (size_t)t * in_stride + conv_ch + vd;
            const float *a_t = b_t + (size_t)3u * hv;
            dory2_gdp_gates_chunk32(
                a_t + h_start,
                b_t + 0u * hv + h_start,
                b_t + 1u * hv + h_start,
                b_t + 2u * hv + h_start,
                neg_exp_a, dt_b, ratio,
                dec_tmp, b0_tmp, b1_tmp, b2_tmp
            );
            for (uint32_t pair = 0u; pair < n_pairs; pair++) {
                uint32_t ha = pair << 1;
                float *gd = gates_vt + ((size_t)pair * batch + t) * 8u;
                gd[0] = dec_tmp[ha];
                gd[1] = b0_tmp[ha];
                gd[2] = b1_tmp[ha];
                gd[3] = b2_tmp[ha];
                gd[4] = dec_tmp[ha + 1u];
                gd[5] = b0_tmp[ha + 1u];
                gd[6] = b1_tmp[ha + 1u];
                gd[7] = b2_tmp[ha + 1u];
            }
            if (has_tail) {
                uint32_t ht = n_pairs << 1;
                float *gd = gates_vt + (size_t)n_pairs * batch * 8u + (size_t)t * 4u;
                gd[0] = dec_tmp[ht];
                gd[1] = b0_tmp[ht];
                gd[2] = b1_tmp[ht];
                gd[3] = b2_tmp[ht];
            }
        }
        const float *conv_t = dj->conv_out + (size_t)t * conv_stride;
        const float *k_base = conv_t + (size_t)3u * vd;
        const float *q_base = k_base + (size_t)3u * kd;
        float *kn_t = kn_vt + (size_t)t * 3u * dk;
        float *qn_t = qn_vt + (size_t)t * dk;
        dory2_l2_norm_vec(k_base + 0u * kd + (size_t)kh * dk, kn_t + 0u * dk, dk, 1.0f);
        dory2_l2_norm_vec(k_base + 1u * kd + (size_t)kh * dk, kn_t + 1u * dk, dk, 1.0f);
        dory2_l2_norm_vec(k_base + 2u * kd + (size_t)kh * dk, kn_t + 2u * dk, dk, 1.0f);
        dory2_l2_norm_vec(q_base + (size_t)kh * dk, qn_t, dk, q_scale);
        float *gt = gr_vt + (size_t)t * 4u;
        gt[0] = dory2_dot_f32_aligned(kn_t + 0u * dk, kn_t + 1u * dk, dk);
        gt[1] = dory2_dot_f32_aligned(kn_t + 0u * dk, kn_t + 2u * dk, dk);
        gt[2] = dory2_dot_f32_aligned(kn_t + 1u * dk, kn_t + 2u * dk, dk);

        const float *v0_base = conv_t + (size_t)(0u * hv + h_start) * 32u;
        const float *v1_base = conv_t + (size_t)(1u * hv + h_start) * 32u;
        const float *v2_base = conv_t + (size_t)(2u * hv + h_start) * 32u;
        if (v_al) {
            const HVX_Vector *v0v = (const HVX_Vector *)v0_base;
            const HVX_Vector *v1v = (const HVX_Vector *)v1_base;
            const HVX_Vector *v2v = (const HVX_Vector *)v2_base;
            for (uint32_t pair = 0u; pair < n_pairs; pair++) {
                uint32_t ha = pair << 1;
                HVX_Vector *dst = v_pack + ((size_t)pair * batch + t) * 6u;
                dst[0] = v0v[ha];
                dst[1] = v1v[ha];
                dst[2] = v2v[ha];
                dst[3] = v0v[ha + 1u];
                dst[4] = v1v[ha + 1u];
                dst[5] = v2v[ha + 1u];
            }
            if (has_tail) {
                uint32_t ht = n_pairs << 1;
                HVX_Vector *dst = v_pack + (size_t)n_pairs * batch * 6u + (size_t)t * 3u;
                dst[0] = v0v[ht];
                dst[1] = v1v[ht];
                dst[2] = v2v[ht];
            }
        } else {
            for (uint32_t pair = 0u; pair < n_pairs; pair++) {
                uint32_t ha = pair << 1;
                HVX_Vector *dst = v_pack + ((size_t)pair * batch + t) * 6u;
                dst[0] = hvx_load_unaligned(v0_base + (size_t)ha * 32u);
                dst[1] = hvx_load_unaligned(v1_base + (size_t)ha * 32u);
                dst[2] = hvx_load_unaligned(v2_base + (size_t)ha * 32u);
                dst[3] = hvx_load_unaligned(v0_base + (size_t)(ha + 1u) * 32u);
                dst[4] = hvx_load_unaligned(v1_base + (size_t)(ha + 1u) * 32u);
                dst[5] = hvx_load_unaligned(v2_base + (size_t)(ha + 1u) * 32u);
            }
            if (has_tail) {
                uint32_t ht = n_pairs << 1;
                HVX_Vector *dst = v_pack + (size_t)n_pairs * batch * 6u + (size_t)t * 3u;
                dst[0] = hvx_load_unaligned(v0_base + (size_t)ht * 32u);
                dst[1] = hvx_load_unaligned(v1_base + (size_t)ht * 32u);
                dst[2] = hvx_load_unaligned(v2_base + (size_t)ht * 32u);
            }
        }
    }
}

static __attribute__((noinline)) void dory2_gdp_pair_m3_dv32_vtcm(
    HVX_Vector * __restrict sa,
    HVX_Vector * __restrict sb,
    uint32_t dk,
    uint32_t batch,
    uint32_t ratio,
    uint32_t h_off,
    const HVX_Vector * __restrict v_pair,
    const float * __restrict kn_vt,
    const float * __restrict qn_vt,
    const float * __restrict gr_vt,
    const float * __restrict gates_pair,
    HVX_Vector * __restrict y_vt
) {
    HVX_Vector v_zero = Q6_V_vzero();
    const float * __restrict k0 = kn_vt + 0u * dk;
    const float * __restrict k1 = kn_vt + 1u * dk;
    const float * __restrict k2 = kn_vt + 2u * dk;
    HVX_Vector r0a = v_zero, r1a = v_zero, r2a = v_zero;
    HVX_Vector r0b = v_zero, r1b = v_zero, r2b = v_zero;
#ifdef __hexagon__
    _Pragma("clang loop unroll(disable)")
#endif
    for (uint32_t i = 0u; i < dk; i++) {
        HVX_Vector vk0 = hvx_splat_f32(k0[i]);
        HVX_Vector vk1 = hvx_splat_f32(k1[i]);
        HVX_Vector vk2 = hvx_splat_f32(k2[i]);
        HVX_Vector sia = sa[i];
        HVX_Vector sib = sb[i];
        r0a = Q6_Vqf32_vadd_Vqf32Vqf32(r0a, Q6_Vqf32_vmpy_VsfVsf(sia, vk0));
        r0b = Q6_Vqf32_vadd_Vqf32Vqf32(r0b, Q6_Vqf32_vmpy_VsfVsf(sib, vk0));
        r1a = Q6_Vqf32_vadd_Vqf32Vqf32(r1a, Q6_Vqf32_vmpy_VsfVsf(sia, vk1));
        r1b = Q6_Vqf32_vadd_Vqf32Vqf32(r1b, Q6_Vqf32_vmpy_VsfVsf(sib, vk1));
        r2a = Q6_Vqf32_vadd_Vqf32Vqf32(r2a, Q6_Vqf32_vmpy_VsfVsf(sia, vk2));
        r2b = Q6_Vqf32_vadd_Vqf32Vqf32(r2b, Q6_Vqf32_vmpy_VsfVsf(sib, vk2));
    }

    for (uint32_t t = 0u; t < batch; t++) {
        const float * __restrict kn_t = kn_vt + (size_t)t * 3u * dk;
        const float * __restrict qt = qn_vt + (size_t)t * dk;
        const float * __restrict gt = gr_vt + (size_t)t * 4u;
        const float * __restrict gp = gates_pair + (size_t)t * 8u;
        const HVX_Vector * __restrict vp = v_pair + (size_t)t * 6u;
        k0 = kn_t + 0u * dk;
        k1 = kn_t + 1u * dk;
        k2 = kn_t + 2u * dk;

        HVX_Vector v_deca = hvx_splat_f32(gp[0]);
        HVX_Vector v_decb = hvx_splat_f32(gp[4]);
        HVX_Vector v_g0 = hvx_splat_f32(gt[0]);
        HVX_Vector v_g1 = hvx_splat_f32(gt[1]);
        HVX_Vector v_g2 = hvx_splat_f32(gt[2]);

        HVX_Vector p0a = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(r0a), v_deca));
        HVX_Vector p0b = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(r0b), v_decb));
        HVX_Vector u0a = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vp[0], p0a)), hvx_splat_f32(gp[1])
        ));
        HVX_Vector u0b = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vp[3], p0b)), hvx_splat_f32(gp[5])
        ));

        HVX_Vector p1a = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(r1a), v_deca),
            Q6_Vqf32_vmpy_VsfVsf(u0a, v_g0)
        ));
        HVX_Vector p1b = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(r1b), v_decb),
            Q6_Vqf32_vmpy_VsfVsf(u0b, v_g0)
        ));
        HVX_Vector u1a = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vp[1], p1a)), hvx_splat_f32(gp[2])
        ));
        HVX_Vector u1b = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vp[4], p1b)), hvx_splat_f32(gp[6])
        ));

        HVX_Vector p2a = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(r2a), v_deca),
                Q6_Vqf32_vmpy_VsfVsf(u0a, v_g1)
            ),
            Q6_Vqf32_vmpy_VsfVsf(u1a, v_g2)
        ));
        HVX_Vector p2b = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(r2b), v_decb),
                Q6_Vqf32_vmpy_VsfVsf(u0b, v_g1)
            ),
            Q6_Vqf32_vmpy_VsfVsf(u1b, v_g2)
        ));
        HVX_Vector u2a = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vp[2], p2a)), hvx_splat_f32(gp[3])
        ));
        HVX_Vector u2b = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vp[5], p2b)), hvx_splat_f32(gp[7])
        ));

        HVX_Vector voa = v_zero, vob = v_zero;
        if (t + 1u < batch) {
            const float * __restrict kn_n = kn_vt + (size_t)(t + 1u) * 3u * dk;
            const float * __restrict nk0 = kn_n + 0u * dk;
            const float * __restrict nk1 = kn_n + 1u * dk;
            const float * __restrict nk2 = kn_n + 2u * dk;
            HVX_Vector nr0a = v_zero, nr1a = v_zero, nr2a = v_zero;
            HVX_Vector nr0b = v_zero, nr1b = v_zero, nr2b = v_zero;
#ifdef __hexagon__
            _Pragma("clang loop unroll(disable)")
#endif
            for (uint32_t i = 0u; i < dk; i++) {
                HVX_Vector vk0 = hvx_splat_f32(k0[i]);
                HVX_Vector vk1 = hvx_splat_f32(k1[i]);
                HVX_Vector vk2 = hvx_splat_f32(k2[i]);
                HVX_Vector sna = Q6_Vqf32_vmpy_VsfVsf(sa[i], v_deca);
                HVX_Vector snb = Q6_Vqf32_vmpy_VsfVsf(sb[i], v_decb);
                sna = Q6_Vqf32_vadd_Vqf32Vqf32(sna, Q6_Vqf32_vmpy_VsfVsf(u0a, vk0));
                snb = Q6_Vqf32_vadd_Vqf32Vqf32(snb, Q6_Vqf32_vmpy_VsfVsf(u0b, vk0));
                sna = Q6_Vqf32_vadd_Vqf32Vqf32(sna, Q6_Vqf32_vmpy_VsfVsf(u1a, vk1));
                snb = Q6_Vqf32_vadd_Vqf32Vqf32(snb, Q6_Vqf32_vmpy_VsfVsf(u1b, vk1));
                sna = Q6_Vqf32_vadd_Vqf32Vqf32(sna, Q6_Vqf32_vmpy_VsfVsf(u2a, vk2));
                snb = Q6_Vqf32_vadd_Vqf32Vqf32(snb, Q6_Vqf32_vmpy_VsfVsf(u2b, vk2));
                HVX_Vector sfa = Q6_Vsf_equals_Vqf32(sna);
                HVX_Vector sfb = Q6_Vsf_equals_Vqf32(snb);
                sa[i] = sfa;
                sb[i] = sfb;
                HVX_Vector vq   = hvx_splat_f32(qt[i]);
                HVX_Vector vnk0 = hvx_splat_f32(nk0[i]);
                HVX_Vector vnk1 = hvx_splat_f32(nk1[i]);
                HVX_Vector vnk2 = hvx_splat_f32(nk2[i]);
                voa  = Q6_Vqf32_vadd_Vqf32Vqf32(voa,  Q6_Vqf32_vmpy_VsfVsf(sfa, vq));
                vob  = Q6_Vqf32_vadd_Vqf32Vqf32(vob,  Q6_Vqf32_vmpy_VsfVsf(sfb, vq));
                nr0a = Q6_Vqf32_vadd_Vqf32Vqf32(nr0a, Q6_Vqf32_vmpy_VsfVsf(sfa, vnk0));
                nr0b = Q6_Vqf32_vadd_Vqf32Vqf32(nr0b, Q6_Vqf32_vmpy_VsfVsf(sfb, vnk0));
                nr1a = Q6_Vqf32_vadd_Vqf32Vqf32(nr1a, Q6_Vqf32_vmpy_VsfVsf(sfa, vnk1));
                nr1b = Q6_Vqf32_vadd_Vqf32Vqf32(nr1b, Q6_Vqf32_vmpy_VsfVsf(sfb, vnk1));
                nr2a = Q6_Vqf32_vadd_Vqf32Vqf32(nr2a, Q6_Vqf32_vmpy_VsfVsf(sfa, vnk2));
                nr2b = Q6_Vqf32_vadd_Vqf32Vqf32(nr2b, Q6_Vqf32_vmpy_VsfVsf(sfb, vnk2));
            }
            r0a = nr0a; r1a = nr1a; r2a = nr2a;
            r0b = nr0b; r1b = nr1b; r2b = nr2b;
        } else {
#ifdef __hexagon__
            _Pragma("clang loop unroll(disable)")
#endif
            for (uint32_t i = 0u; i < dk; i++) {
                HVX_Vector vk0 = hvx_splat_f32(k0[i]);
                HVX_Vector vk1 = hvx_splat_f32(k1[i]);
                HVX_Vector vk2 = hvx_splat_f32(k2[i]);
                HVX_Vector sna = Q6_Vqf32_vmpy_VsfVsf(sa[i], v_deca);
                HVX_Vector snb = Q6_Vqf32_vmpy_VsfVsf(sb[i], v_decb);
                sna = Q6_Vqf32_vadd_Vqf32Vqf32(sna, Q6_Vqf32_vmpy_VsfVsf(u0a, vk0));
                snb = Q6_Vqf32_vadd_Vqf32Vqf32(snb, Q6_Vqf32_vmpy_VsfVsf(u0b, vk0));
                sna = Q6_Vqf32_vadd_Vqf32Vqf32(sna, Q6_Vqf32_vmpy_VsfVsf(u1a, vk1));
                snb = Q6_Vqf32_vadd_Vqf32Vqf32(snb, Q6_Vqf32_vmpy_VsfVsf(u1b, vk1));
                sna = Q6_Vqf32_vadd_Vqf32Vqf32(sna, Q6_Vqf32_vmpy_VsfVsf(u2a, vk2));
                snb = Q6_Vqf32_vadd_Vqf32Vqf32(snb, Q6_Vqf32_vmpy_VsfVsf(u2b, vk2));
                HVX_Vector sfa = Q6_Vsf_equals_Vqf32(sna);
                HVX_Vector sfb = Q6_Vsf_equals_Vqf32(snb);
                sa[i] = sfa;
                sb[i] = sfb;
                HVX_Vector vq = hvx_splat_f32(qt[i]);
                voa = Q6_Vqf32_vadd_Vqf32Vqf32(voa, Q6_Vqf32_vmpy_VsfVsf(sfa, vq));
                vob = Q6_Vqf32_vadd_Vqf32Vqf32(vob, Q6_Vqf32_vmpy_VsfVsf(sfb, vq));
            }
        }

        HVX_Vector *yd = y_vt + (size_t)t * ratio + h_off;
        yd[0] = Q6_Vsf_equals_Vqf32(voa);
        yd[1] = Q6_Vsf_equals_Vqf32(vob);
    }
}

static __attribute__((noinline)) void dory2_gdp_single_m3_dv32_vtcm(
    HVX_Vector * __restrict s_vt,
    uint32_t dk,
    uint32_t batch,
    uint32_t ratio,
    uint32_t h_off,
    const HVX_Vector * __restrict v_single,
    const float * __restrict kn_vt,
    const float * __restrict qn_vt,
    const float * __restrict gr_vt,
    const float * __restrict gates_single,
    HVX_Vector * __restrict y_vt
) {
    HVX_Vector v_zero = Q6_V_vzero();
    const float * __restrict k0 = kn_vt + 0u * dk;
    const float * __restrict k1 = kn_vt + 1u * dk;
    const float * __restrict k2 = kn_vt + 2u * dk;
    HVX_Vector r0 = v_zero, r1 = v_zero, r2 = v_zero;
#ifdef __hexagon__
    _Pragma("clang loop unroll(disable)")
#endif
    for (uint32_t i = 0u; i < dk; i++) {
        HVX_Vector si = s_vt[i];
        r0 = Q6_Vqf32_vadd_Vqf32Vqf32(r0, Q6_Vqf32_vmpy_VsfVsf(si, hvx_splat_f32(k0[i])));
        r1 = Q6_Vqf32_vadd_Vqf32Vqf32(r1, Q6_Vqf32_vmpy_VsfVsf(si, hvx_splat_f32(k1[i])));
        r2 = Q6_Vqf32_vadd_Vqf32Vqf32(r2, Q6_Vqf32_vmpy_VsfVsf(si, hvx_splat_f32(k2[i])));
    }

    for (uint32_t t = 0u; t < batch; t++) {
        const float * __restrict kn_t = kn_vt + (size_t)t * 3u * dk;
        const float * __restrict qt = qn_vt + (size_t)t * dk;
        const float * __restrict gt = gr_vt + (size_t)t * 4u;
        const float * __restrict gp = gates_single + (size_t)t * 4u;
        const HVX_Vector * __restrict vp = v_single + (size_t)t * 3u;
        k0 = kn_t + 0u * dk;
        k1 = kn_t + 1u * dk;
        k2 = kn_t + 2u * dk;

        HVX_Vector v_dec = hvx_splat_f32(gp[0]);
        HVX_Vector p0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(r0), v_dec));
        HVX_Vector u0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vp[0], p0)), hvx_splat_f32(gp[1])
        ));
        HVX_Vector p1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(r1), v_dec),
            Q6_Vqf32_vmpy_VsfVsf(u0, hvx_splat_f32(gt[0]))
        ));
        HVX_Vector u1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vp[1], p1)), hvx_splat_f32(gp[2])
        ));
        HVX_Vector p2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(r2), v_dec),
                Q6_Vqf32_vmpy_VsfVsf(u0, hvx_splat_f32(gt[1]))
            ),
            Q6_Vqf32_vmpy_VsfVsf(u1, hvx_splat_f32(gt[2]))
        ));
        HVX_Vector u2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vp[2], p2)), hvx_splat_f32(gp[3])
        ));

        HVX_Vector vo = v_zero;
        if (t + 1u < batch) {
            const float * __restrict kn_n = kn_vt + (size_t)(t + 1u) * 3u * dk;
            const float * __restrict nk0 = kn_n + 0u * dk;
            const float * __restrict nk1 = kn_n + 1u * dk;
            const float * __restrict nk2 = kn_n + 2u * dk;
            HVX_Vector nr0 = v_zero, nr1 = v_zero, nr2 = v_zero;
#ifdef __hexagon__
            _Pragma("clang loop unroll(disable)")
#endif
            for (uint32_t i = 0u; i < dk; i++) {
                HVX_Vector sn = Q6_Vqf32_vmpy_VsfVsf(s_vt[i], v_dec);
                sn = Q6_Vqf32_vadd_Vqf32Vqf32(sn, Q6_Vqf32_vmpy_VsfVsf(u0, hvx_splat_f32(k0[i])));
                sn = Q6_Vqf32_vadd_Vqf32Vqf32(sn, Q6_Vqf32_vmpy_VsfVsf(u1, hvx_splat_f32(k1[i])));
                sn = Q6_Vqf32_vadd_Vqf32Vqf32(sn, Q6_Vqf32_vmpy_VsfVsf(u2, hvx_splat_f32(k2[i])));
                HVX_Vector sf = Q6_Vsf_equals_Vqf32(sn);
                s_vt[i] = sf;
                vo  = Q6_Vqf32_vadd_Vqf32Vqf32(vo,  Q6_Vqf32_vmpy_VsfVsf(sf, hvx_splat_f32(qt[i])));
                nr0 = Q6_Vqf32_vadd_Vqf32Vqf32(nr0, Q6_Vqf32_vmpy_VsfVsf(sf, hvx_splat_f32(nk0[i])));
                nr1 = Q6_Vqf32_vadd_Vqf32Vqf32(nr1, Q6_Vqf32_vmpy_VsfVsf(sf, hvx_splat_f32(nk1[i])));
                nr2 = Q6_Vqf32_vadd_Vqf32Vqf32(nr2, Q6_Vqf32_vmpy_VsfVsf(sf, hvx_splat_f32(nk2[i])));
            }
            r0 = nr0; r1 = nr1; r2 = nr2;
        } else {
#ifdef __hexagon__
            _Pragma("clang loop unroll(disable)")
#endif
            for (uint32_t i = 0u; i < dk; i++) {
                HVX_Vector sn = Q6_Vqf32_vmpy_VsfVsf(s_vt[i], v_dec);
                sn = Q6_Vqf32_vadd_Vqf32Vqf32(sn, Q6_Vqf32_vmpy_VsfVsf(u0, hvx_splat_f32(k0[i])));
                sn = Q6_Vqf32_vadd_Vqf32Vqf32(sn, Q6_Vqf32_vmpy_VsfVsf(u1, hvx_splat_f32(k1[i])));
                sn = Q6_Vqf32_vadd_Vqf32Vqf32(sn, Q6_Vqf32_vmpy_VsfVsf(u2, hvx_splat_f32(k2[i])));
                HVX_Vector sf = Q6_Vsf_equals_Vqf32(sn);
                s_vt[i] = sf;
                vo = Q6_Vqf32_vadd_Vqf32Vqf32(vo, Q6_Vqf32_vmpy_VsfVsf(sf, hvx_splat_f32(qt[i])));
            }
        }
        y_vt[(size_t)t * ratio + h_off] = Q6_Vsf_equals_Vqf32(vo);
    }
}

static __attribute__((noinline)) void dory2_gdp_silu_rmsnorm_kh_vtcm(
    HVX_Vector * __restrict y_vt,
    const float * __restrict gdp_in,
    const float * __restrict nwg,
    float * __restrict y_out,
    uint32_t kh,
    uint32_t ratio,
    uint32_t vd,
    uint32_t conv_ch,
    uint32_t in_stride,
    uint32_t batch,
    float eps
) {
    const uint32_t grp_len = ratio << 5;
    const uint32_t z_off = conv_ch + kh * grp_len;
    const uint32_t y_off = kh * grp_len;
    const uint32_t z_bytes = grp_len << 2;
    const uint32_t nw_al = ((((uintptr_t)nwg) & 127u) == 0u);
    const uint32_t z_al = ((((uintptr_t)(gdp_in + z_off)) & 127u) == 0u) && ((in_stride & 31u) == 0u);
    const uint32_t y_al = ((((uintptr_t)(y_out + y_off)) & 127u) == 0u) && ((vd & 31u) == 0u);
    float ss_all[DORY2_GDP_MAX_BATCH];

    for (uint32_t p = 0u; p < 2u && p < batch; p++) {
        l2fetch_1d(gdp_in + (size_t)p * in_stride + z_off, z_bytes);
    }

    for (uint32_t t = 0u; t < batch; t++) {
        if (t + 2u < batch) {
            l2fetch_1d(gdp_in + (size_t)(t + 2u) * in_stride + z_off, z_bytes);
        }
        HVX_Vector * __restrict yt = y_vt + (size_t)t * ratio;
        const float *zg = gdp_in + (size_t)t * in_stride + z_off;
        HVX_Vector ss_v = Q6_V_vzero();
        if (z_al) {
            const HVX_Vector *zv = (const HVX_Vector *)zg;
            for (uint32_t i = 0u; i < ratio; i++) {
                HVX_Vector yv = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(yt[i], hvx_silu_fast(zv[i])));
                yt[i] = yv;
                ss_v = Q6_Vqf32_vadd_Vqf32Vqf32(ss_v, Q6_Vqf32_vmpy_VsfVsf(yv, yv));
            }
        } else {
            for (uint32_t i = 0u; i < ratio; i++) {
                HVX_Vector zv = hvx_load_unaligned(zg + (i << 5));
                HVX_Vector yv = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(yt[i], hvx_silu_fast(zv)));
                yt[i] = yv;
                ss_v = Q6_Vqf32_vadd_Vqf32Vqf32(ss_v, Q6_Vqf32_vmpy_VsfVsf(yv, yv));
            }
        }
        ss_all[t] = hvx_reduce_qf32_scalar(ss_v);
    }
    for (uint32_t t = 0u; t < batch; t++) {
        const HVX_Vector * __restrict yt = y_vt + (size_t)t * ratio;
        float *yg = y_out + (size_t)t * vd + y_off;
        HVX_Vector v_inv = hvx_splat_f32(1.0f / dsp_sqrtf(ss_all[t] / (float)grp_len + eps));
        if (y_al && nw_al) {
            const HVX_Vector *wv = (const HVX_Vector *)nwg;
            HVX_Vector *ov = (HVX_Vector *)yg;
            for (uint32_t i = 0u; i < ratio; i++) {
                HVX_Vector xn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(yt[i], v_inv));
                ov[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xn, wv[i]));
            }
        } else {
            for (uint32_t i = 0u; i < ratio; i++) {
                HVX_Vector wi = dory2_load_vec(nwg + (i << 5), nw_al);
                HVX_Vector xn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(yt[i], v_inv));
                dory2_store_vec(yg + (i << 5), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xn, wi)), y_al);
            }
        }
    }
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

        float dec, b0, b1, b2;
        dory2_gdp_gates_chunk32(
            &a_t[h], &b_t[0u * hv + h], &b_t[1u * hv + h], &b_t[2u * hv + h],
            &neg_exp_a, &dt_b, 1u, &dec, &b0, &b1, &b2
        );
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
    if (hk == 0u || hv == 0u || dv == 0u || dk == 0u || m == 0u || m > DORY2_MAX_WRITES || batch == 0u) return;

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

    if (m == 3u && dv == 32u && batch <= DORY2_GDP_MAX_BATCH && g_ctx.vtcm_base != NULL && g_ctx.vtcm_bytes >= VTCM_HMX_END_BYTES) {
        size_t s_bytes = dory2_hvx_align128((size_t)2u * dk * 128u);
        size_t kn_bytes = dory2_hvx_align128((size_t)batch * 3u * dk * 4u);
        size_t qn_bytes = dory2_hvx_align128((size_t)batch * dk * 4u);
        size_t gr_bytes = dory2_hvx_align128((size_t)batch * 4u * 4u);
        size_t vp_bytes = dory2_hvx_align128((size_t)ratio * batch * 3u * 128u);
        size_t yv_bytes = dory2_hvx_align128((size_t)batch * ratio * 128u);
        size_t gt_bytes = dory2_hvx_align128((size_t)ratio * batch * 4u * 4u);
        size_t per_thr = s_bytes + kn_bytes + qn_bytes + gr_bytes + vp_bytes + yv_bytes + gt_bytes;
        size_t avail = (size_t)(VTCM_HMX_SIZE - DORY2_HMX_BIAS_RESERVE);
        if (per_thr * (size_t)nt <= avail) {
            uint8_t *vt_base = (uint8_t *)g_ctx.vtcm_base + VTCM_HMX_OFF + DORY2_HMX_BIAS_RESERVE + (size_t)tid * per_thr;
            size_t vo = 0u;
            HVX_Vector *s_vt = (HVX_Vector *)(vt_base + vo); vo += s_bytes;
            float *kn_vt     = (float *)(vt_base + vo);      vo += kn_bytes;
            float *qn_vt     = (float *)(vt_base + vo);      vo += qn_bytes;
            float *gr_vt     = (float *)(vt_base + vo);      vo += gr_bytes;
            HVX_Vector *v_pk = (HVX_Vector *)(vt_base + vo); vo += vp_bytes;
            HVX_Vector *y_vt = (HVX_Vector *)(vt_base + vo); vo += yv_bytes;
            float *gates_vt  = (float *)(vt_base + vo);
            HVX_Vector *sa = s_vt;
            HVX_Vector *sb = s_vt + dk;
            uint32_t n_pairs = ratio >> 1;
            uint32_t has_tail = ratio & 1u;
            uint32_t s_head_bytes = dk << 7;

            for (uint32_t kh = kh0; kh < kh1; kh++) {
                uint32_t h_start = kh * ratio;
                uint64_t t_p0 = (tid == 0u) ? read_utimer() : 0ULL;
                dory2_gdp_prep_kh_vtcm(
                    dj, kh, ratio, vd, kd, conv_ch, q_scale,
                    kn_vt, qn_vt, gr_vt, v_pk, gates_vt
                );
                uint64_t t_p1 = (tid == 0u) ? read_utimer() : 0ULL;

                if (n_pairs > 0u) {
                    l2fetch_1d(dj->s_state + (size_t)h_start * dk * 32u, s_head_bytes * 2u);
                } else if (has_tail) {
                    l2fetch_1d(dj->s_state + (size_t)h_start * dk * 32u, s_head_bytes);
                }

                for (uint32_t pair = 0u; pair < n_pairs; pair++) {
                    uint32_t h_off = pair << 1;
                    uint32_t ha = h_start + h_off;
                    uint32_t hb = ha + 1u;
                    if (pair + 1u < n_pairs) {
                        l2fetch_1d(dj->s_state + (size_t)(ha + 2u) * dk * 32u, s_head_bytes * 2u);
                    } else if (has_tail) {
                        l2fetch_1d(dj->s_state + (size_t)(ha + 2u) * dk * 32u, s_head_bytes);
                    }
                    HVX_Vector *da = (HVX_Vector *)(dj->s_state + (size_t)ha * dk * 32u);
                    HVX_Vector *db = (HVX_Vector *)(dj->s_state + (size_t)hb * dk * 32u);
                    for (uint32_t i = 0u; i < dk; i++) {
                        sa[i] = da[i];
                        sb[i] = db[i];
                    }
                    dory2_gdp_pair_m3_dv32_vtcm(
                        sa, sb, dk, batch, ratio, h_off,
                        v_pk + (size_t)pair * batch * 6u,
                        kn_vt, qn_vt, gr_vt,
                        gates_vt + (size_t)pair * batch * 8u,
                        y_vt
                    );
                    for (uint32_t i = 0u; i < dk; i++) {
                        da[i] = sa[i];
                        db[i] = sb[i];
                    }
                }
                if (has_tail) {
                    uint32_t h_off = n_pairs << 1;
                    uint32_t ht = h_start + h_off;
                    HVX_Vector *dt = (HVX_Vector *)(dj->s_state + (size_t)ht * dk * 32u);
                    for (uint32_t i = 0u; i < dk; i++) sa[i] = dt[i];
                    dory2_gdp_single_m3_dv32_vtcm(
                        sa, dk, batch, ratio, h_off,
                        v_pk + (size_t)n_pairs * batch * 6u,
                        kn_vt, qn_vt, gr_vt,
                        gates_vt + (size_t)n_pairs * batch * 8u,
                        y_vt
                    );
                    for (uint32_t i = 0u; i < dk; i++) dt[i] = sa[i];
                }
                uint64_t t_p2 = (tid == 0u) ? read_utimer() : 0ULL;

                dory2_gdp_silu_rmsnorm_kh_vtcm(
                    y_vt, dj->gdp_in, dj->norm_w + (size_t)kh * grp_len,
                    dj->y_out, kh, ratio, vd, conv_ch, in_stride, batch, eps
                );
                if (tid == 0u) {
                    uint64_t t_p3 = read_utimer();
                    g_dory2_gdp_sub_ticks[0] += t_p1 - t_p0;
                    g_dory2_gdp_sub_ticks[1] += t_p2 - t_p1;
                    g_dory2_gdp_sub_ticks[2] += t_p3 - t_p2;
                }
            }
            return;
        }
    }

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
