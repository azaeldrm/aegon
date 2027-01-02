static __attribute__((noinline)) void hvx_shortconv_k7_vec(
    const float * __restrict bcx_in,
    const float * __restrict conv_w_t,
    float * __restrict conv_hist,
    float * __restrict y_out,
    float * __restrict snap_base,
    uint32_t snap_stride,
    uint32_t hs,
    uint32_t batch,
    uint32_t d,
    uint32_t aligned
) {
    size_t bcx_stride = (size_t)hs * 3u;
    HVX_Vector h0 = hvx_load_unaligned(conv_hist + (size_t)0u * hs + d);
    HVX_Vector h1 = hvx_load_unaligned(conv_hist + (size_t)1u * hs + d);
    HVX_Vector h2 = hvx_load_unaligned(conv_hist + (size_t)2u * hs + d);
    HVX_Vector h3 = hvx_load_unaligned(conv_hist + (size_t)3u * hs + d);
    HVX_Vector h4 = hvx_load_unaligned(conv_hist + (size_t)4u * hs + d);
    HVX_Vector h5 = hvx_load_unaligned(conv_hist + (size_t)5u * hs + d);
    HVX_Vector w0 = hvx_load_unaligned(conv_w_t + (size_t)0u * hs + d);
    HVX_Vector w1 = hvx_load_unaligned(conv_w_t + (size_t)1u * hs + d);
    HVX_Vector w2 = hvx_load_unaligned(conv_w_t + (size_t)2u * hs + d);
    HVX_Vector w3 = hvx_load_unaligned(conv_w_t + (size_t)3u * hs + d);
    HVX_Vector w4 = hvx_load_unaligned(conv_w_t + (size_t)4u * hs + d);
    HVX_Vector w5 = hvx_load_unaligned(conv_w_t + (size_t)5u * hs + d);
    HVX_Vector w6 = hvx_load_unaligned(conv_w_t + (size_t)6u * hs + d);

    if (snap_base == NULL && aligned) {
        for (uint32_t t = 0u; t < batch; t++) {
            const float *tok = bcx_in + (size_t)t * bcx_stride + d;
            HVX_Vector vB = *(const HVX_Vector *)tok;
            HVX_Vector vC = *(const HVX_Vector *)(tok + hs);
            HVX_Vector vX = *(const HVX_Vector *)(tok + ((size_t)hs << 1));
            HVX_Vector vU = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vB, vX));
            HVX_Vector acc = Q6_Vqf32_vmpy_VsfVsf(h0, w0);
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(h1, w1));
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(h2, w2));
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(h3, w3));
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(h4, w4));
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(h5, w5));
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(vU, w6));
            HVX_Vector vY = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vC, Q6_Vsf_equals_Vqf32(acc)));
            *(HVX_Vector *)(y_out + (size_t)t * hs + d) = vY;
            h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = vU;
        }
    } else {
        for (uint32_t t = 0u; t < batch; t++) {
            const float *tok = bcx_in + (size_t)t * bcx_stride + d;
            HVX_Vector vB = hvx_load_unaligned(tok);
            HVX_Vector vC = hvx_load_unaligned(tok + hs);
            HVX_Vector vX = hvx_load_unaligned(tok + ((size_t)hs << 1));
            HVX_Vector vU = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vB, vX));
            HVX_Vector acc = Q6_Vqf32_vmpy_VsfVsf(h0, w0);
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(h1, w1));
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(h2, w2));
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(h3, w3));
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(h4, w4));
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(h5, w5));
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(vU, w6));
            HVX_Vector vY = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vC, Q6_Vsf_equals_Vqf32(acc)));
            hvx_store_unaligned(y_out + (size_t)t * hs + d, vY);
            h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = vU;
            if (snap_base != NULL && (t + 1u) < batch) {
                float *sn = snap_base + (size_t)t * snap_stride + d;
                hvx_store_unaligned(sn + (size_t)0u * hs, h0);
                hvx_store_unaligned(sn + (size_t)1u * hs, h1);
                hvx_store_unaligned(sn + (size_t)2u * hs, h2);
                hvx_store_unaligned(sn + (size_t)3u * hs, h3);
                hvx_store_unaligned(sn + (size_t)4u * hs, h4);
                hvx_store_unaligned(sn + (size_t)5u * hs, h5);
            }
        }
    }

    hvx_store_unaligned(conv_hist + (size_t)0u * hs + d, h0);
    hvx_store_unaligned(conv_hist + (size_t)1u * hs + d, h1);
    hvx_store_unaligned(conv_hist + (size_t)2u * hs + d, h2);
    hvx_store_unaligned(conv_hist + (size_t)3u * hs + d, h3);
    hvx_store_unaligned(conv_hist + (size_t)4u * hs + d, h4);
    hvx_store_unaligned(conv_hist + (size_t)5u * hs + d, h5);
}

static __attribute__((noinline)) void hvx_shortconv_k3_vec(
    const float * __restrict bcx_in,
    const float * __restrict conv_w_t,
    float * __restrict conv_hist,
    float * __restrict y_out,
    float * __restrict snap_base,
    uint32_t snap_stride,
    uint32_t hs,
    uint32_t batch,
    uint32_t d,
    uint32_t aligned
) {
    size_t bcx_stride = (size_t)hs * 3u;
    HVX_Vector h0 = hvx_load_unaligned(conv_hist + (size_t)0u * hs + d);
    HVX_Vector h1 = hvx_load_unaligned(conv_hist + (size_t)1u * hs + d);
    HVX_Vector w0 = hvx_load_unaligned(conv_w_t + (size_t)0u * hs + d);
    HVX_Vector w1 = hvx_load_unaligned(conv_w_t + (size_t)1u * hs + d);
    HVX_Vector w2 = hvx_load_unaligned(conv_w_t + (size_t)2u * hs + d);

    if (snap_base == NULL && aligned) {
        for (uint32_t t = 0u; t < batch; t++) {
            const float *tok = bcx_in + (size_t)t * bcx_stride + d;
            HVX_Vector vB = *(const HVX_Vector *)tok;
            HVX_Vector vC = *(const HVX_Vector *)(tok + hs);
            HVX_Vector vX = *(const HVX_Vector *)(tok + ((size_t)hs << 1));
            HVX_Vector vU = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vB, vX));
            HVX_Vector acc = Q6_Vqf32_vmpy_VsfVsf(h0, w0);
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(h1, w1));
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(vU, w2));
            HVX_Vector vY = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vC, Q6_Vsf_equals_Vqf32(acc)));
            *(HVX_Vector *)(y_out + (size_t)t * hs + d) = vY;
            h0 = h1; h1 = vU;
        }
    } else {
        for (uint32_t t = 0u; t < batch; t++) {
            const float *tok = bcx_in + (size_t)t * bcx_stride + d;
            HVX_Vector vB = hvx_load_unaligned(tok);
            HVX_Vector vC = hvx_load_unaligned(tok + hs);
            HVX_Vector vX = hvx_load_unaligned(tok + ((size_t)hs << 1));
            HVX_Vector vU = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vB, vX));
            HVX_Vector acc = Q6_Vqf32_vmpy_VsfVsf(h0, w0);
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(h1, w1));
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(vU, w2));
            HVX_Vector vY = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vC, Q6_Vsf_equals_Vqf32(acc)));
            hvx_store_unaligned(y_out + (size_t)t * hs + d, vY);
            h0 = h1; h1 = vU;
            if (snap_base != NULL && (t + 1u) < batch) {
                float *sn = snap_base + (size_t)t * snap_stride + d;
                hvx_store_unaligned(sn + (size_t)0u * hs, h0);
                hvx_store_unaligned(sn + (size_t)1u * hs, h1);
            }
        }
    }

    hvx_store_unaligned(conv_hist + (size_t)0u * hs + d, h0);
    hvx_store_unaligned(conv_hist + (size_t)1u * hs + d, h1);
}

static __attribute__((noinline)) void hvx_shortconv_k4_vec(
    const float * __restrict bcx_in,
    const float * __restrict conv_w_t,
    float * __restrict conv_hist,
    float * __restrict y_out,
    float * __restrict snap_base,
    uint32_t snap_stride,
    uint32_t hs,
    uint32_t batch,
    uint32_t d,
    uint32_t aligned
) {
    size_t bcx_stride = (size_t)hs * 3u;
    HVX_Vector h0 = hvx_load_unaligned(conv_hist + (size_t)0u * hs + d);
    HVX_Vector h1 = hvx_load_unaligned(conv_hist + (size_t)1u * hs + d);
    HVX_Vector h2 = hvx_load_unaligned(conv_hist + (size_t)2u * hs + d);
    HVX_Vector w0 = hvx_load_unaligned(conv_w_t + (size_t)0u * hs + d);
    HVX_Vector w1 = hvx_load_unaligned(conv_w_t + (size_t)1u * hs + d);
    HVX_Vector w2 = hvx_load_unaligned(conv_w_t + (size_t)2u * hs + d);
    HVX_Vector w3 = hvx_load_unaligned(conv_w_t + (size_t)3u * hs + d);

    if (snap_base == NULL && aligned) {
        for (uint32_t t = 0u; t < batch; t++) {
            const float *tok = bcx_in + (size_t)t * bcx_stride + d;
            HVX_Vector vB = *(const HVX_Vector *)tok;
            HVX_Vector vC = *(const HVX_Vector *)(tok + hs);
            HVX_Vector vX = *(const HVX_Vector *)(tok + ((size_t)hs << 1));
            HVX_Vector vU = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vB, vX));
            HVX_Vector acc = Q6_Vqf32_vmpy_VsfVsf(h0, w0);
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(h1, w1));
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(h2, w2));
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(vU, w3));
            HVX_Vector vY = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vC, Q6_Vsf_equals_Vqf32(acc)));
            *(HVX_Vector *)(y_out + (size_t)t * hs + d) = vY;
            h0 = h1; h1 = h2; h2 = vU;
        }
    } else {
        for (uint32_t t = 0u; t < batch; t++) {
            const float *tok = bcx_in + (size_t)t * bcx_stride + d;
            HVX_Vector vB = hvx_load_unaligned(tok);
            HVX_Vector vC = hvx_load_unaligned(tok + hs);
            HVX_Vector vX = hvx_load_unaligned(tok + ((size_t)hs << 1));
            HVX_Vector vU = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vB, vX));
            HVX_Vector acc = Q6_Vqf32_vmpy_VsfVsf(h0, w0);
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(h1, w1));
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(h2, w2));
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(vU, w3));
            HVX_Vector vY = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vC, Q6_Vsf_equals_Vqf32(acc)));
            hvx_store_unaligned(y_out + (size_t)t * hs + d, vY);
            h0 = h1; h1 = h2; h2 = vU;
            if (snap_base != NULL && (t + 1u) < batch) {
                float *sn = snap_base + (size_t)t * snap_stride + d;
                hvx_store_unaligned(sn + (size_t)0u * hs, h0);
                hvx_store_unaligned(sn + (size_t)1u * hs, h1);
                hvx_store_unaligned(sn + (size_t)2u * hs, h2);
            }
        }
    }

    hvx_store_unaligned(conv_hist + (size_t)0u * hs + d, h0);
    hvx_store_unaligned(conv_hist + (size_t)1u * hs + d, h1);
    hvx_store_unaligned(conv_hist + (size_t)2u * hs + d, h2);
}

static __attribute__((noinline)) void hvx_shortconv_generic_vec(
    const float * __restrict bcx_in,
    const float * __restrict conv_w_t,
    float * __restrict conv_hist,
    float * __restrict y_out,
    float * __restrict snap_base,
    uint32_t snap_stride,
    uint32_t hs,
    uint32_t k,
    uint32_t batch,
    uint32_t d
) {
    uint32_t hist_len = k - 1u;
    size_t bcx_stride = (size_t)hs * 3u;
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

__attribute__((noinline))
static void run_shortconv_slice(uint32_t tid) {
    const shortconv_job_t *sj = &g_ctx.shortconv_job;
    uint32_t hs = sj->hs;
    uint32_t k = sj->kernel;
    if (k < 2u || k > 8u) return;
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
    uint32_t aligned = ((((uintptr_t)bcx_in) | ((uintptr_t)y_out)) & 127u) == 0u && (hs & 31u) == 0u;
    uint32_t bcx_stride_b = (uint32_t)(bcx_stride * 4u);

    if (k == 7u || k == 4u || k == 3u) {
        if (batch >= 4u && bcx_stride_b <= 65535u) {
            uint32_t d0 = v0 << 5;
            l2fetch_2d(bcx_in + d0, 128u, bcx_stride_b, batch);
            l2fetch_2d(bcx_in + hs + d0, 128u, bcx_stride_b, batch);
            l2fetch_2d(bcx_in + ((size_t)hs << 1) + d0, 128u, bcx_stride_b, batch);
        }
        for (uint32_t v = v0; v < v1; v++) {
            uint32_t d = v << 5;
            if (batch >= 4u && v + 1u < v1 && bcx_stride_b <= 65535u) {
                uint32_t dn = (v + 1u) << 5;
                l2fetch_2d(bcx_in + dn, 128u, bcx_stride_b, batch);
                l2fetch_2d(bcx_in + hs + dn, 128u, bcx_stride_b, batch);
                l2fetch_2d(bcx_in + ((size_t)hs << 1) + dn, 128u, bcx_stride_b, batch);
            }
            if (k == 7u) {
                hvx_shortconv_k7_vec(bcx_in, conv_w_t, conv_hist, y_out, snap_base, snap_stride, hs, batch, d, aligned);
            } else if (k == 4u) {
                hvx_shortconv_k4_vec(bcx_in, conv_w_t, conv_hist, y_out, snap_base, snap_stride, hs, batch, d, aligned);
            } else {
                hvx_shortconv_k3_vec(bcx_in, conv_w_t, conv_hist, y_out, snap_base, snap_stride, hs, batch, d, aligned);
            }
        }
        return;
    }

    for (uint32_t v = v0; v < v1; v++) {
        hvx_shortconv_generic_vec(bcx_in, conv_w_t, conv_hist, y_out, snap_base, snap_stride, hs, k, batch, v << 5);
    }
}

static __attribute__((noinline)) void hvx_dn_l2norm_128(
    const float * __restrict src,
    float scale,
    float * __restrict dst
) {
    const HVX_Vector * __restrict sv = (const HVX_Vector *)src;
    HVX_Vector * __restrict dv = (HVX_Vector *)dst;
    HVX_Vector x0 = sv[0], x1 = sv[1], x2 = sv[2], x3 = sv[3];
    HVX_Vector sq_v = Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, x0), Q6_Vqf32_vmpy_VsfVsf(x1, x1)),
        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2, x2), Q6_Vqf32_vmpy_VsfVsf(x3, x3))
    );
    HVX_Vector v_inv = hvx_splat_f32(scale / dsp_sqrtf(hvx_reduce_qf32_scalar(sq_v) + 1e-6f));
    dv[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, v_inv));
    dv[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x1, v_inv));
    dv[2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2, v_inv));
    dv[3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x3, v_inv));
}

static __attribute__((noinline)) void hvx_dn_r_pass_128(
    const HVX_Vector * __restrict s_base,
    const float * __restrict kn,
    HVX_Vector * __restrict r_out,
    uint32_t do_l2fetch
) {
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector r0 = v_zero, r1 = v_zero, r2 = v_zero, r3 = v_zero;
    if (do_l2fetch) {
        l2fetch_1d(s_base, 8u * 512u);
        for (uint32_t i = 0u; i < 128u; i++) {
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
    } else {
        for (uint32_t i = 0u; i < 128u; i++) {
            const HVX_Vector *sr = s_base + (i << 2);
            HVX_Vector v_ki = hvx_splat_f32(kn[i]);
            r0 = Q6_Vqf32_vadd_Vqf32Vqf32(r0, Q6_Vqf32_vmpy_VsfVsf(sr[0], v_ki));
            r1 = Q6_Vqf32_vadd_Vqf32Vqf32(r1, Q6_Vqf32_vmpy_VsfVsf(sr[1], v_ki));
            r2 = Q6_Vqf32_vadd_Vqf32Vqf32(r2, Q6_Vqf32_vmpy_VsfVsf(sr[2], v_ki));
            r3 = Q6_Vqf32_vadd_Vqf32Vqf32(r3, Q6_Vqf32_vmpy_VsfVsf(sr[3], v_ki));
        }
    }
    r_out[0] = r0; r_out[1] = r1; r_out[2] = r2; r_out[3] = r3;
}

static __attribute__((noinline)) void hvx_dn_update_o_128(
    HVX_Vector * __restrict s_base,
    const float * __restrict kn,
    const float * __restrict qn,
    float dec_f,
    const HVX_Vector * __restrict u_in,
    HVX_Vector * __restrict o_out
) {
    HVX_Vector v_dec = hvx_splat_f32(dec_f);
    HVX_Vector u0 = u_in[0], u1 = u_in[1], u2 = u_in[2], u3 = u_in[3];
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector o0 = v_zero, o1 = v_zero, o2 = v_zero, o3 = v_zero;
    for (uint32_t i = 0u; i < 128u; i++) {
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
    o_out[0] = o0; o_out[1] = o1; o_out[2] = o2; o_out[3] = o3;
}

static __attribute__((noinline)) void hvx_dn_update_o_rnext_128(
    HVX_Vector * __restrict s_base,
    const float * __restrict kn_cur,
    const float * __restrict qn,
    const float * __restrict kn_next,
    float dec_f,
    const HVX_Vector * __restrict u_in,
    HVX_Vector * __restrict o_out,
    HVX_Vector * __restrict r_next_out
) {
    HVX_Vector v_dec = hvx_splat_f32(dec_f);
    HVX_Vector u0 = u_in[0], u1 = u_in[1], u2 = u_in[2], u3 = u_in[3];
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector o0 = v_zero, o1 = v_zero, o2 = v_zero, o3 = v_zero;
    HVX_Vector rn0 = v_zero, rn1 = v_zero, rn2 = v_zero, rn3 = v_zero;
    for (uint32_t i = 0u; i < 128u; i++) {
        HVX_Vector *sr = s_base + (i << 2);
        HVX_Vector v_ki = hvx_splat_f32(kn_cur[i]);
        HVX_Vector v_qi = hvx_splat_f32(qn[i]);
        HVX_Vector v_kni = hvx_splat_f32(kn_next[i]);
        HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(sr[0], v_dec), Q6_Vqf32_vmpy_VsfVsf(v_ki, u0)));
        HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(sr[1], v_dec), Q6_Vqf32_vmpy_VsfVsf(v_ki, u1)));
        HVX_Vector s2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(sr[2], v_dec), Q6_Vqf32_vmpy_VsfVsf(v_ki, u2)));
        HVX_Vector s3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(sr[3], v_dec), Q6_Vqf32_vmpy_VsfVsf(v_ki, u3)));
        sr[0] = s0; sr[1] = s1; sr[2] = s2; sr[3] = s3;
        o0 = Q6_Vqf32_vadd_Vqf32Vqf32(o0, Q6_Vqf32_vmpy_VsfVsf(s0, v_qi));
        o1 = Q6_Vqf32_vadd_Vqf32Vqf32(o1, Q6_Vqf32_vmpy_VsfVsf(s1, v_qi));
        o2 = Q6_Vqf32_vadd_Vqf32Vqf32(o2, Q6_Vqf32_vmpy_VsfVsf(s2, v_qi));
        o3 = Q6_Vqf32_vadd_Vqf32Vqf32(o3, Q6_Vqf32_vmpy_VsfVsf(s3, v_qi));
        rn0 = Q6_Vqf32_vadd_Vqf32Vqf32(rn0, Q6_Vqf32_vmpy_VsfVsf(s0, v_kni));
        rn1 = Q6_Vqf32_vadd_Vqf32Vqf32(rn1, Q6_Vqf32_vmpy_VsfVsf(s1, v_kni));
        rn2 = Q6_Vqf32_vadd_Vqf32Vqf32(rn2, Q6_Vqf32_vmpy_VsfVsf(s2, v_kni));
        rn3 = Q6_Vqf32_vadd_Vqf32Vqf32(rn3, Q6_Vqf32_vmpy_VsfVsf(s3, v_kni));
    }
    o_out[0] = o0; o_out[1] = o1; o_out[2] = o2; o_out[3] = o3;
    r_next_out[0] = rn0; r_next_out[1] = rn1; r_next_out[2] = rn2; r_next_out[3] = rn3;
}

static __attribute__((noinline)) void hvx_dn_norm_gate_out_128(
    const HVX_Vector * __restrict o_in,
    const float * __restrict ssm_norm,
    const float * __restrict z_src,
    float * __restrict y_dst,
    float eps,
    uint32_t use_sigmoid_gate
) {
    HVX_Vector os0 = Q6_Vsf_equals_Vqf32(o_in[0]);
    HVX_Vector os1 = Q6_Vsf_equals_Vqf32(o_in[1]);
    HVX_Vector os2 = Q6_Vsf_equals_Vqf32(o_in[2]);
    HVX_Vector os3 = Q6_Vsf_equals_Vqf32(o_in[3]);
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

    const HVX_Vector * __restrict zv = (const HVX_Vector *)z_src;
    HVX_Vector * __restrict yv = (HVX_Vector *)y_dst;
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

static __attribute__((noinline)) void hvx_dn_copy_vecs_512(
    HVX_Vector * __restrict dst,
    const HVX_Vector * __restrict src,
    uint32_t do_l2fetch
) {
    if (do_l2fetch) {
        l2fetch_1d(src, 16u * 512u);
        for (uint32_t v = 0u; v < 512u; v += 4u) {
            if ((v & 31u) == 0u && v + 64u < 512u) {
                l2fetch_1d(src + v + 64u, 16u * 512u);
            }
            dst[v + 0u] = src[v + 0u];
            dst[v + 1u] = src[v + 1u];
            dst[v + 2u] = src[v + 2u];
            dst[v + 3u] = src[v + 3u];
        }
    } else {
        for (uint32_t v = 0u; v < 512u; v += 4u) {
            dst[v + 0u] = src[v + 0u];
            dst[v + 1u] = src[v + 1u];
            dst[v + 2u] = src[v + 2u];
            dst[v + 3u] = src[v + 3u];
        }
    }
}

static inline void hvx_dn_compute_u_128(
    const HVX_Vector * __restrict r_in,
    const float * __restrict v_src,
    float dec_f,
    float bet_f,
    HVX_Vector * __restrict u_out
) {
    HVX_Vector v_dec = hvx_splat_f32(dec_f);
    HVX_Vector v_bet = hvx_splat_f32(bet_f);
    const HVX_Vector * __restrict vv = (const HVX_Vector *)v_src;
    HVX_Vector dr0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(r_in[0]), v_dec));
    HVX_Vector dr1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(r_in[1]), v_dec));
    HVX_Vector dr2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(r_in[2]), v_dec));
    HVX_Vector dr3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(r_in[3]), v_dec));
    u_out[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_bet, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vv[0], dr0))));
    u_out[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_bet, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vv[1], dr1))));
    u_out[2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_bet, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vv[2], dr2))));
    u_out[3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_bet, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vv[3], dr3))));
}

typedef struct __attribute__((aligned(128))) {
    float qn[128];
    float kn_a[128];
    float kn_b[128];
    HVX_Vector r_buf[4];
    HVX_Vector u_buf[4];
    HVX_Vector o_buf[4];
} dn_thr_scratch_t;

static dn_thr_scratch_t g_dn_thr_scratch[MAX_WORKERS] __attribute__((aligned(128)));

static __attribute__((noinline)) void hvx_dn_update_o_128_pf(
    HVX_Vector * __restrict s_base,
    const HVX_Vector * __restrict s_next,
    const float * __restrict kn,
    const float * __restrict qn,
    float dec_f,
    const HVX_Vector * __restrict u_in,
    HVX_Vector * __restrict o_out
) {
    HVX_Vector v_dec = hvx_splat_f32(dec_f);
    HVX_Vector u0 = u_in[0], u1 = u_in[1], u2 = u_in[2], u3 = u_in[3];
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector o0 = v_zero, o1 = v_zero, o2 = v_zero, o3 = v_zero;
    for (uint32_t i = 0u; i < 128u; i++) {
        if (s_next != NULL && (i & 7u) == 0u) {
            l2fetch_1d(s_next + (i << 2), 8u * 512u);
        }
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
    o_out[0] = o0; o_out[1] = o1; o_out[2] = o2; o_out[3] = o3;
}

__attribute__((noinline))
static void run_deltanet_slice(uint32_t tid) {
    if (tid >= MAX_WORKERS) return;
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
    dn_thr_scratch_t *sc = &g_dn_thr_scratch[tid];

    uint32_t kh = h0;
    while (kh >= n_kh) kh -= n_kh;

    for (uint32_t h = h0; h < h1; h++) {
        HVX_Vector *s_base = (HVX_Vector *)(dj->s_state + (size_t)h * d_k * d_v);
        hvx_dn_l2norm_128(dj->q_all + (size_t)kh * d_k, q_scale, sc->qn);
        hvx_dn_l2norm_128(dj->k_all + (size_t)kh * d_k, 1.0f, sc->kn_a);
        float g = dj->ssm_a[h] * dsp_softplus_fast(dj->alpha[h] + dj->ssm_dt_bias[h]);
        float dec_f = dsp_expf_fast(g);
        float bet_f = dsp_sigmoid_fast(dj->beta_raw[h]);
        hvx_dn_r_pass_128(s_base, sc->kn_a, sc->r_buf, 1u);
        hvx_dn_compute_u_128(sc->r_buf, dj->v_all + (size_t)h * d_v, dec_f, bet_f, sc->u_buf);
        hvx_dn_update_o_128(s_base, sc->kn_a, sc->qn, dec_f, sc->u_buf, sc->o_buf);
        hvx_dn_norm_gate_out_128(
            sc->o_buf, dj->ssm_norm, dj->z_all + (size_t)h * d_v,
            dj->y_out + (size_t)h * d_v, dj->eps, dj->use_sigmoid_gate
        );
        if (++kh == n_kh) kh = 0u;
    }
}

__attribute__((noinline))
static void run_deltanet_quant_slice(uint32_t tid) {
    if (tid >= MAX_WORKERS) return;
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
    dn_thr_scratch_t *sc = &g_dn_thr_scratch[tid];
    HVX_Vector *vlo_dst = (HVX_Vector *)g_ctx.x_lo;
    HVX_Vector *vhi_dst = (HVX_Vector *)g_ctx.x_hi;
    HVX_Vector acc_lo = Q6_V_vzero();
    HVX_Vector acc_hi = Q6_V_vzero();

    uint32_t kh = h0;
    while (kh >= n_kh) kh -= n_kh;

    for (uint32_t h = h0; h < h1; h++) {
        HVX_Vector *s_base = (HVX_Vector *)(dj->s_state + (size_t)h * d_k * d_v);
        const HVX_Vector *s_next = (h + 1u < h1)
            ? (const HVX_Vector *)(dj->s_state + (size_t)(h + 1u) * d_k * d_v)
            : NULL;
        hvx_dn_l2norm_128(dj->q_all + (size_t)kh * d_k, q_scale, sc->qn);
        hvx_dn_l2norm_128(dj->k_all + (size_t)kh * d_k, 1.0f, sc->kn_a);
        float g = dj->ssm_a[h] * dsp_softplus_fast(dj->alpha[h] + dj->ssm_dt_bias[h]);
        float dec_f = dsp_expf_fast(g);
        float bet_f = dsp_sigmoid_fast(dj->beta_raw[h]);
        hvx_dn_r_pass_128(s_base, sc->kn_a, sc->r_buf, (h == h0) ? 1u : 0u);
        hvx_dn_compute_u_128(sc->r_buf, dj->v_all + (size_t)h * d_v, dec_f, bet_f, sc->u_buf);
        hvx_dn_update_o_128_pf(s_base, s_next, sc->kn_a, sc->qn, dec_f, sc->u_buf, sc->o_buf);
        float *yh = dj->y_out + (size_t)h * d_v;
        hvx_dn_norm_gate_out_128(
            sc->o_buf, dj->ssm_norm, dj->z_all + (size_t)h * d_v,
            yh, dj->eps, dj->use_sigmoid_gate
        );
        const HVX_Vector *yv = (const HVX_Vector *)yh;
        uint32_t g_base = h << 2;
        for (uint32_t k = 0u; k < 4u; k++) {
            uint32_t gg = g_base + k;
            HVX_Vector vb = hvx_quant_group32_vec(
                yv[k], &g_ctx.x_sc_hf[gg], &g_ctx.x_sc_f32[gg], &g_ctx.x_sum_x8[gg]
            );
            acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
            acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
        }
        if ((h & 1u) != 0u) {
            uint32_t g8 = h >> 1;
            vlo_dst[g8] = acc_lo;
            vhi_dst[g8] = acc_hi;
            acc_lo = Q6_V_vzero();
            acc_hi = Q6_V_vzero();
        }
        if (++kh == n_kh) kh = 0u;
    }

    if (tid == 0u) {
        uint32_t n_groups = (n_vh * d_v) >> 5;
        uint32_t pad_end = (n_groups + 63u) & ~63u;
        for (uint32_t g = n_groups; g < pad_end; g++) {
            g_ctx.x_sc_f32[g] = 0.0f;
            g_ctx.x_sc_hf[g] = 0u;
            g_ctx.x_sum_x8[g] = 0;
        }
    }
}

_Static_assert(128u * 128u * sizeof(float) <= UDMA_THR_BUF_BYTES, "DeltaNet head state exceeds per-thread VTCM scratch");
_Static_assert(VTCM_UDMA_BUF_OFF + VTCM_UDMA_BUF_SIZE <= VTCM_TOTAL_USED_BYTES, "UDMA VTCM region must fit base VTCM budget");

__attribute__((noinline))
static void run_deltanet_batch_slice(uint32_t tid) {
    if (tid >= MAX_WORKERS) return;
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
    uint32_t y_stride = n_vh * d_v;
    uint32_t ab_stride = dj->ab_stride;
    uint32_t chunk = (n_vh + nt - 1u) / nt;
    uint32_t h0 = tid * chunk;
    uint32_t h1 = h0 + chunk;
    if (h0 >= n_vh || batch == 0u) return;
    if (h1 > n_vh) h1 = n_vh;

    float q_scale = 1.0f / dsp_sqrtf((float)d_k);
    dn_thr_scratch_t *sc = &g_dn_thr_scratch[tid];

    uint32_t kh = h0;
    while (kh >= n_kh) kh -= n_kh;

    float *snap_s_base = dj->snap_s_base;
    uint32_t snap_s_stride = dj->snap_s_stride_f32;
    uint32_t s_head_vecs = (d_k * d_v) >> 5;
    uint32_t use_vtcm = (g_ctx.udma_buf_vtcm != NULL
        && g_ctx.vtcm_bytes >= VTCM_UDMA_BUF_OFF + VTCM_UDMA_BUF_SIZE
        && d_k == 128u && d_v == 128u
        && batch >= 2u) ? 1u : 0u;
    HVX_Vector *s_vtcm = use_vtcm
        ? (HVX_Vector *)(g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES)
        : NULL;

    for (uint32_t h = h0; h < h1; h++) {
        HVX_Vector *s_ddr = (HVX_Vector *)(dj->s_state + (size_t)h * d_k * d_v);
        HVX_Vector *s_work = use_vtcm ? s_vtcm : s_ddr;
        if (use_vtcm) {
            hvx_dn_copy_vecs_512(s_vtcm, s_ddr, 1u);
        }
        float ssm_a_h = dj->ssm_a[h];
        float dt_bias_h = dj->ssm_dt_bias[h];

        float *kn_cur = sc->kn_a;
        float *kn_next = sc->kn_b;
        const float *qkv_0 = dj->q_all;
        hvx_dn_l2norm_128(qkv_0 + (size_t)qk_dim + (size_t)kh * d_k, 1.0f, kn_cur);
        hvx_dn_r_pass_128(s_work, kn_cur, sc->r_buf, use_vtcm ? 0u : 1u);

        for (uint32_t t = 0u; t < batch; t++) {
            const float *qkv_t = dj->q_all + (size_t)t * qkv_stride;
            hvx_dn_l2norm_128(qkv_t + (size_t)kh * d_k, q_scale, sc->qn);
            float g = ssm_a_h * dsp_softplus_fast(dj->alpha[(size_t)t * ab_stride + h] + dt_bias_h);
            float dec_f = dsp_expf_fast(g);
            float bet_f = dsp_sigmoid_fast(dj->beta_raw[(size_t)t * ab_stride + h]);
            hvx_dn_compute_u_128(sc->r_buf, qkv_t + (size_t)(2u * qk_dim) + (size_t)h * d_v, dec_f, bet_f, sc->u_buf);

            if (t + 1u < batch) {
                const float *qkv_n = qkv_t + qkv_stride;
                hvx_dn_l2norm_128(qkv_n + (size_t)qk_dim + (size_t)kh * d_k, 1.0f, kn_next);
                hvx_dn_update_o_rnext_128(s_work, kn_cur, sc->qn, kn_next, dec_f, sc->u_buf, sc->o_buf, sc->r_buf);
                float *tmp_k = kn_cur; kn_cur = kn_next; kn_next = tmp_k;
            } else {
                hvx_dn_update_o_128(s_work, kn_cur, sc->qn, dec_f, sc->u_buf, sc->o_buf);
            }

            hvx_dn_norm_gate_out_128(
                sc->o_buf, dj->ssm_norm,
                dj->z_all + (size_t)t * z_stride + (size_t)h * d_v,
                dj->y_out + (size_t)t * y_stride + (size_t)h * d_v,
                dj->eps, dj->use_sigmoid_gate
            );
            if (__builtin_expect(snap_s_base != NULL && t + 1u < batch, 0)) {
                HVX_Vector *dst = (HVX_Vector *)(snap_s_base + (size_t)t * snap_s_stride + (size_t)h * d_k * d_v);
                for (uint32_t v = 0u; v < s_head_vecs; v++) {
                    dst[v] = s_work[v];
                }
            }
        }
        if (use_vtcm) {
            hvx_dn_copy_vecs_512(s_ddr, s_vtcm, 0u);
        }
        if (++kh == n_kh) kh = 0u;
    }
}
