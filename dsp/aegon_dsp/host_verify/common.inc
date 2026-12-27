static inline HVX_Vector host_quant_group32_q4_vec(
    HVX_Vector v,
    uint16_t *out_sc_hf_half,
    int32_t *out_sum_x8
) {
    HVX_Vector v_abs = Q6_V_vand_VV(v, Q6_V_vsplat_R(0x7fffffff));
    HVX_Vector m = Q6_Vw_vmax_VwVw(v_abs, Q6_V_vror_VR(v_abs, 64));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 32));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 16));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 8));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 4));
    union { int32_t i; float f; } u_max;
    u_max.i = Q6_R_vextract_VR(m, 0);
    float amax = u_max.f;
    float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
    *out_sc_hf_half = f32_to_f16_bits(scale);

    HVX_Vector v_inv = hvx_splat_f32(inv);
    HVX_Vector v_sc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v, v_inv));
    HVX_Vector v_rnd = Q6_V_vor_VV(
        Q6_V_vand_VV(v_sc, Q6_V_vsplat_R((int32_t)0x80000000u)),
        Q6_V_vsplat_R(0x3f000000)
    );
    HVX_Vector v_q = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_sc, v_rnd)));
    v_q = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(v_q, Q6_V_vsplat_R(127)), Q6_V_vsplat_R(-127));

    HVX_Vector v_s = Q6_Vw_vadd_VwVw(v_q, Q6_V_vror_VR(v_q, 64));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 32));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 16));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 8));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 4));
    int32_t s = Q6_R_vextract_VR(v_s, 0);
    *out_sum_x8 = s * 8;

    HVX_Vector vh = Q6_Vh_vpacke_VwVw(v_q, v_q);
    return Q6_Vb_vpacke_VhVh(vh, vh);
}

static void host_quantize_act_q4_single(const float *x, uint32_t cols) {
    uint32_t n_groups = cols >> 5;
    uint32_t n_g8 = n_groups >> 3;
    uint32_t pad_g = (n_groups + 63u) & ~63u;
    HVX_Vector *vlo = (HVX_Vector *)g_ctx.x_lo;
    HVX_Vector *vhi = (HVX_Vector *)g_ctx.x_hi;
    HVX_Vector v_zero = Q6_V_vzero();
    for (uint32_t g8 = 0; g8 < n_g8; g8++) {
        uint32_t g_base = g8 << 3;
        HVX_Vector acc_lo = v_zero, acc_hi = v_zero;
        for (uint32_t k = 0; k < 8u; k++) {
            uint32_t g = g_base + k;
            HVX_Vector v = hvx_load_unaligned(x + (g << 5));
            HVX_Vector vb = host_quant_group32_q4_vec(v, &g_ctx.x_sc_hf[g], &g_ctx.x_sum_x8[g]);
            acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
            acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
        }
        vlo[g8] = acc_lo;
        vhi[g8] = acc_hi;
    }
    for (uint32_t g = n_groups; g < pad_g; g++) {
        g_ctx.x_sc_hf[g] = 0;
        g_ctx.x_sum_x8[g] = 0;
    }
}

static void host_quantize_act_q4_batch(const float *x_all, uint32_t batch, uint32_t cols) {
    uint32_t n_groups = cols >> 5;
    uint32_t n_g8 = n_groups >> 3;
    uint32_t pad_g = (n_groups + 63u) & ~63u;
    HVX_Vector v_zero = Q6_V_vzero();
    for (uint32_t t = 0; t < batch; t++) {
        const float *x = x_all + (size_t)t * cols;
        HVX_Vector *vt = (HVX_Vector *)(g_ctx.xb_lohi_vtcm + (size_t)t * XB_LOHI_STRIDE_BYTES);
        for (uint32_t g8 = 0; g8 < n_g8; g8++) {
            uint32_t g_base = g8 << 3;
            HVX_Vector acc_lo = v_zero, acc_hi = v_zero;
            for (uint32_t k = 0; k < 8u; k++) {
                uint32_t g = g_base + k;
                HVX_Vector v = hvx_load_unaligned(x + (g << 5));
                HVX_Vector vb = host_quant_group32_q4_vec(v, &g_xb_sc[t][g], &g_xb_sum[t][g]);
                acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
            }
            vt[(g8 << 1) + 0u] = acc_lo;
            vt[(g8 << 1) + 1u] = acc_hi;
        }
        for (uint32_t g = n_groups; g < pad_g; g++) {
            g_xb_sc[t][g] = 0;
            g_xb_sum[t][g] = 0;
        }
    }
}

static inline HVX_Vector host_quant_group32_q3_vec(
    HVX_Vector v,
    uint16_t *out_sc_hf_half,
    int32_t *out_sum_x7
) {
    HVX_Vector v_abs = Q6_V_vand_VV(v, Q6_V_vsplat_R(0x7fffffff));
    HVX_Vector m = Q6_Vw_vmax_VwVw(v_abs, Q6_V_vror_VR(v_abs, 64));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 32));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 16));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 8));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 4));
    union { int32_t i; float f; } u_max;
    u_max.i = Q6_R_vextract_VR(m, 0);
    float amax = u_max.f;
    float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
    *out_sc_hf_half = f32_to_f16_bits(scale * 0.5f);

    HVX_Vector v_inv = hvx_splat_f32(inv);
    HVX_Vector v_sc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v, v_inv));
    HVX_Vector v_rnd = Q6_V_vor_VV(
        Q6_V_vand_VV(v_sc, Q6_V_vsplat_R((int32_t)0x80000000u)),
        Q6_V_vsplat_R(0x3f000000)
    );
    HVX_Vector v_q = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_sc, v_rnd)));
    v_q = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(v_q, Q6_V_vsplat_R(127)), Q6_V_vsplat_R(-127));

    HVX_Vector v_s = Q6_Vw_vadd_VwVw(v_q, Q6_V_vror_VR(v_q, 64));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 32));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 16));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 8));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 4));
    int32_t s = Q6_R_vextract_VR(v_s, 0);
    *out_sum_x7 = s * 7;

    HVX_Vector vh = Q6_Vh_vpacke_VwVw(v_q, v_q);
    return Q6_Vb_vpacke_VhVh(vh, vh);
}

static void host_quantize_act_q3_single(const float *x, uint32_t cols) {
    uint32_t n_groups = cols >> 5;
    uint32_t n_g16 = n_groups >> 4;
    uint32_t pad_g = (n_groups + 63u) & ~63u;
    HVX_Vector *vq0 = (HVX_Vector *)g_ctx.x_q3[0];
    HVX_Vector *vq1 = (HVX_Vector *)g_ctx.x_q3[1];
    HVX_Vector *vq2 = (HVX_Vector *)g_ctx.x_q3[2];
    HVX_Vector *vq3 = (HVX_Vector *)g_ctx.x_q3[3];
    HVX_Vector v_zero = Q6_V_vzero();
    for (uint32_t g16 = 0; g16 < n_g16; g16++) {
        uint32_t g_base = g16 << 4;
        HVX_Vector acc0 = v_zero, acc1 = v_zero, acc2 = v_zero, acc3 = v_zero;
        for (uint32_t k = 0; k < 16u; k++) {
            uint32_t g = g_base + k;
            HVX_Vector v = hvx_load_unaligned(x + (g << 5));
            HVX_Vector vb = host_quant_group32_q3_vec(v, &g_ctx.x_q3_sc_hf[g], &g_ctx.x_q3_sum_x7[g]);
            acc0 = Q6_V_valign_VVR(vb, acc0, 8);
            acc1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 8), acc1, 8);
            acc2 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc2, 8);
            acc3 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 24), acc3, 8);
        }
        vq0[g16] = acc0;
        vq1[g16] = acc1;
        vq2[g16] = acc2;
        vq3[g16] = acc3;
    }
    for (uint32_t g = n_groups; g < pad_g; g++) {
        g_ctx.x_q3_sc_hf[g] = 0;
        g_ctx.x_q3_sum_x7[g] = 0;
    }
}

static void host_quantize_act_q3_batch(const float *x_all, uint32_t batch, uint32_t cols) {
    uint32_t n_groups = cols >> 5;
    uint32_t n_g16 = n_groups >> 4;
    uint32_t pad_g = (n_groups + 63u) & ~63u;
    HVX_Vector v_zero = Q6_V_vzero();
    for (uint32_t t = 0; t < batch; t++) {
        const float *x = x_all + (size_t)t * cols;
        HVX_Vector *vt = (HVX_Vector *)(g_ctx.xb_q3_vtcm + (size_t)t * XB_Q3_STRIDE_BYTES);
        for (uint32_t g16 = 0; g16 < n_g16; g16++) {
            uint32_t g_base = g16 << 4;
            HVX_Vector acc0 = v_zero, acc1 = v_zero, acc2 = v_zero, acc3 = v_zero;
            for (uint32_t k = 0; k < 16u; k++) {
                uint32_t g = g_base + k;
                HVX_Vector v = hvx_load_unaligned(x + (g << 5));
                HVX_Vector vb = host_quant_group32_q3_vec(v, &g_xb_q3_sc[t][g], &g_xb_q3_sum_x7[t][g]);
                acc0 = Q6_V_valign_VVR(vb, acc0, 8);
                acc1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 8), acc1, 8);
                acc2 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc2, 8);
                acc3 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 24), acc3, 8);
            }
            vt[(g16 << 2) + 0u] = acc0;
            vt[(g16 << 2) + 1u] = acc1;
            vt[(g16 << 2) + 2u] = acc2;
            vt[(g16 << 2) + 3u] = acc3;
        }
        for (uint32_t g = n_groups; g < pad_g; g++) {
            g_xb_q3_sc[t][g] = 0;
            g_xb_q3_sum_x7[t][g] = 0;
        }
    }
}

static inline void old_hvx_q3_unpack4(
    HVX_Vector p, HVX_Vector hi_b, HVX_Vector v_03, HVX_Vector v_04,
    HVX_Vector *w0, HVX_Vector *w1, HVX_Vector *w2, HVX_Vector *w3
) {
    *w0 = Q6_V_vor_VV(Q6_V_vand_VV(p, v_03), Q6_V_vand_VV(Q6_Vh_vasl_VhR(hi_b, 2), v_04));
    *w1 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p, 2), v_03), Q6_V_vand_VV(Q6_Vh_vasl_VhR(hi_b, 1), v_04));
    *w2 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p, 4), v_03), Q6_V_vand_VV(hi_b, v_04));
    *w3 = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(p, 6), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(hi_b, 1), v_04));
}

static void old_q3_gemv_ref(
    const uint8_t *lo2_all, const uint8_t *hi1_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, float *out
) {
    uint32_t lo2_stride = cols >> 2, hi1_stride = cols >> 3, n_groups = cols >> 5;
    uint32_t n_hvx = cols >> 9, n_sb = n_hvx >> 2, rem = n_hvx & 3u;
    const HVX_Vector *xq0 = (const HVX_Vector *)g_ctx.x_q3[0];
    const HVX_Vector *xq1 = (const HVX_Vector *)g_ctx.x_q3[1];
    const HVX_Vector *xq2 = (const HVX_Vector *)g_ctx.x_q3[2];
    const HVX_Vector *xq3 = (const HVX_Vector *)g_ctx.x_q3[3];
    const HVX_Vector *xsc = (const HVX_Vector *)g_ctx.x_q3_sc_hf;
    const HVX_Vector *xsum = (const HVX_Vector *)g_ctx.x_q3_sum_x7;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03), v_04 = Q6_Vb_vsplat_R(0x04), v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
    for (uint32_t r = 0; r < rows; r++) {
        const HVX_Vector *qv = (const HVX_Vector *)(lo2_all + (size_t)r * lo2_stride);
        const uint8_t *hi_row = hi1_all + (size_t)r * hi1_stride;
        const uint16_t *sc_row = sc_all + (size_t)r * n_groups;
        HVX_Vector acc = v_zero;
        for (uint32_t sb = 0; sb < n_sb; sb++) {
            uint32_t b = sb << 2, h = sb << 1;
            HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hvx_load_unaligned(hi_row + ((size_t)(h + 0u) << 7)), v_0f);
            HVX_Vector w0, w1, w2, w3;
            old_hvx_q3_unpack4(qv[b + 0u], Q6_V_lo_W(hp0), v_03, v_04, &w0, &w1, &w2, &w3);
            HVX_Vector d0 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u]);
            old_hvx_q3_unpack4(qv[b + 1u], Q6_V_hi_W(hp0), v_03, v_04, &w0, &w1, &w2, &w3);
            HVX_Vector d1 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u]);
            HVX_Vector dl = hvx_deal_add_w(d1, d0);
            dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xsum[h + 0u]);

            HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hvx_load_unaligned(hi_row + ((size_t)(h + 1u) << 7)), v_0f);
            old_hvx_q3_unpack4(qv[b + 2u], Q6_V_lo_W(hp1), v_03, v_04, &w0, &w1, &w2, &w3);
            HVX_Vector d2 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u]);
            old_hvx_q3_unpack4(qv[b + 3u], Q6_V_hi_W(hp1), v_03, v_04, &w0, &w1, &w2, &w3);
            HVX_Vector d3 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xq0[b + 3u], xq1[b + 3u], xq2[b + 3u], xq3[b + 3u]);
            HVX_Vector dh = hvx_deal_add_w(d3, d2);
            dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xsum[h + 1u]);
            acc = hvx_q3_fold64(acc, dl, dh, hvx_load_unaligned(sc_row + (sb << 6)), xsc[sb]);
        }
        if (rem > 0u) {
            uint32_t b = n_sb << 2, h = n_sb << 1;
            HVX_Vector h0_pad = v_zero, h1_pad = v_zero;
            memcpy(h0_pad.b, hi_row + ((size_t)h << 7), (rem >= 2u) ? 128u : 64u);
            HVX_VectorPair hp0 = hvx_q3_unpack_hi1(h0_pad, v_0f);
            HVX_Vector w0, w1, w2, w3;
            old_hvx_q3_unpack4(qv[b + 0u], Q6_V_lo_W(hp0), v_03, v_04, &w0, &w1, &w2, &w3);
            HVX_Vector d0 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u]);
            HVX_Vector d1 = v_zero;
            if (rem >= 2u) {
                old_hvx_q3_unpack4(qv[b + 1u], Q6_V_hi_W(hp0), v_03, v_04, &w0, &w1, &w2, &w3);
                d1 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u]);
            }
            HVX_Vector dl = hvx_deal_add_w(d1, d0);
            dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xsum[h + 0u]);
            HVX_Vector dh = v_zero;
            if (rem == 3u) {
                memcpy(h1_pad.b, hi_row + ((size_t)(h + 1u) << 7), 64u);
                HVX_VectorPair hp1 = hvx_q3_unpack_hi1(h1_pad, v_0f);
                old_hvx_q3_unpack4(qv[b + 2u], Q6_V_lo_W(hp1), v_03, v_04, &w0, &w1, &w2, &w3);
                HVX_Vector d2 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u]);
                dh = hvx_deal_add_w(v_zero, d2);
                dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xsum[h + 1u]);
            }
            HVX_Vector w_sc_pad = v_zero;
            memcpy(w_sc_pad.b, sc_row + (n_sb << 6), (size_t)rem * 32u);
            acc = hvx_q3_fold64(acc, dl, dh, w_sc_pad, xsc[n_sb]);
        }
        out[r] = hvx_reduce_qf32_scalar(acc);
    }
}

static void old_q3_gemm_batch_ref(
    const uint8_t *lo2_all, const uint8_t *hi1_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out
) {
    uint32_t lo2_stride = cols >> 2, hi1_stride = cols >> 3, n_groups = cols >> 5;
    uint32_t n_hvx = cols >> 9, n_sb = n_hvx >> 2, rem = n_hvx & 3u;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03), v_04 = Q6_Vb_vsplat_R(0x04), v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
    for (uint32_t t = 0; t < batch; t++) {
        const HVX_Vector *xt = (const HVX_Vector *)(g_ctx.xb_q3_vtcm + (size_t)t * XB_Q3_STRIDE_BYTES);
        const HVX_Vector *xs = (const HVX_Vector *)g_xb_q3_sum_x7[t];
        const HVX_Vector *xc = (const HVX_Vector *)g_xb_q3_sc[t];
        for (uint32_t r = 0; r < rows; r++) {
            const HVX_Vector *qv = (const HVX_Vector *)(lo2_all + (size_t)r * lo2_stride);
            const uint8_t *hi_row = hi1_all + (size_t)r * hi1_stride;
            const uint16_t *sc_row = sc_all + (size_t)r * n_groups;
            HVX_Vector acc = v_zero;
            for (uint32_t sb = 0; sb < n_sb; sb++) {
                uint32_t b = sb << 2, h = sb << 1, xb = b << 2;
                HVX_Vector w_sc = hvx_load_unaligned(sc_row + (sb << 6));
                HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hvx_load_unaligned(hi_row + ((size_t)(h + 0u) << 7)), v_0f);
                HVX_Vector w0, w1, w2, w3;
                old_hvx_q3_unpack4(qv[b + 0u], Q6_V_lo_W(hp0), v_03, v_04, &w0, &w1, &w2, &w3);
                HVX_Vector d0 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt[xb + 0u], xt[xb + 1u], xt[xb + 2u], xt[xb + 3u]);
                old_hvx_q3_unpack4(qv[b + 1u], Q6_V_hi_W(hp0), v_03, v_04, &w0, &w1, &w2, &w3);
                HVX_Vector d1 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt[xb + 4u], xt[xb + 5u], xt[xb + 6u], xt[xb + 7u]);
                HVX_Vector dl = hvx_deal_add_w(d1, d0);
                dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs[h + 0u]);
                acc = hvx_q3_fold64(acc, dl, v_zero, w_sc, xc[sb]);

                HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hvx_load_unaligned(hi_row + ((size_t)(h + 1u) << 7)), v_0f);
                old_hvx_q3_unpack4(qv[b + 2u], Q6_V_lo_W(hp1), v_03, v_04, &w0, &w1, &w2, &w3);
                HVX_Vector d2 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt[xb + 8u], xt[xb + 9u], xt[xb + 10u], xt[xb + 11u]);
                old_hvx_q3_unpack4(qv[b + 3u], Q6_V_hi_W(hp1), v_03, v_04, &w0, &w1, &w2, &w3);
                HVX_Vector d3 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt[xb + 12u], xt[xb + 13u], xt[xb + 14u], xt[xb + 15u]);
                HVX_Vector dh = hvx_deal_add_w(d3, d2);
                dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs[h + 1u]);
                acc = hvx_q3_fold64(acc, v_zero, dh, w_sc, xc[sb]);
            }
            if (rem > 0u) {
                uint32_t b = n_sb << 2, h = n_sb << 1, xb = b << 2;
                HVX_Vector w_sc_pad = v_zero;
                memcpy(w_sc_pad.b, sc_row + (n_sb << 6), (size_t)rem * 32u);
                HVX_Vector h0_pad = v_zero;
                memcpy(h0_pad.b, hi_row + ((size_t)h << 7), (rem >= 2u) ? 128u : 64u);
                HVX_VectorPair hp0 = hvx_q3_unpack_hi1(h0_pad, v_0f);
                HVX_Vector w0, w1, w2, w3;
                old_hvx_q3_unpack4(qv[b + 0u], Q6_V_lo_W(hp0), v_03, v_04, &w0, &w1, &w2, &w3);
                HVX_Vector d0 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt[xb + 0u], xt[xb + 1u], xt[xb + 2u], xt[xb + 3u]);
                HVX_Vector d1 = v_zero;
                if (rem >= 2u) {
                    old_hvx_q3_unpack4(qv[b + 1u], Q6_V_hi_W(hp0), v_03, v_04, &w0, &w1, &w2, &w3);
                    d1 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt[xb + 4u], xt[xb + 5u], xt[xb + 6u], xt[xb + 7u]);
                }
                HVX_Vector dl = hvx_deal_add_w(d1, d0);
                dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs[h + 0u]);
                acc = hvx_q3_fold64(acc, dl, v_zero, w_sc_pad, xc[n_sb]);
                if (rem == 3u) {
                    HVX_Vector h1_pad = v_zero;
                    memcpy(h1_pad.b, hi_row + ((size_t)(h + 1u) << 7), 64u);
                    HVX_VectorPair hp1 = hvx_q3_unpack_hi1(h1_pad, v_0f);
                    old_hvx_q3_unpack4(qv[b + 2u], Q6_V_lo_W(hp1), v_03, v_04, &w0, &w1, &w2, &w3);
                    HVX_Vector d2 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt[xb + 8u], xt[xb + 9u], xt[xb + 10u], xt[xb + 11u]);
                    HVX_Vector dh = hvx_deal_add_w(v_zero, d2);
                    dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs[h + 1u]);
                    acc = hvx_q3_fold64(acc, v_zero, dh, w_sc_pad, xc[n_sb]);
                }
            }
            out[(size_t)t * rows + r] = hvx_reduce_qf32_scalar(acc);
        }
    }
}

static void cpu_q3_g32_gemv_ref(
    const uint8_t *lo2_all, const uint8_t *hi1_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, const float *x, float *out
) {
    uint32_t n_groups = cols >> 5;
    uint32_t lo2_stride = cols >> 2, hi1_stride = cols >> 3;
    int8_t *xq = (int8_t *)malloc(cols);
    float *xsc = (float *)malloc((size_t)n_groups * sizeof(float));
    int32_t *xsum = (int32_t *)malloc((size_t)n_groups * sizeof(int32_t));
    for (uint32_t g = 0; g < n_groups; g++) {
        float amax = 0.0f;
        for (uint32_t i = 0; i < 32u; i++) {
            float a = fabsf(x[g * 32u + i]);
            if (a > amax) amax = a;
        }
        float s = amax > 0.0f ? (amax / 127.0f) : 0.0f;
        float inv = s > 0.0f ? (1.0f / s) : 0.0f;
        xsc[g] = s;
        int32_t sum = 0;
        for (uint32_t i = 0; i < 32u; i++) {
            float qf = x[g * 32u + i] * inv;
            int32_t qi = (int32_t)roundf(qf);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            xq[g * 32u + i] = (int8_t)qi;
            sum += qi;
        }
        xsum[g] = sum;
    }
    for (uint32_t r = 0; r < rows; r++) {
        const uint8_t *lo2_row = lo2_all + (size_t)r * lo2_stride;
        const uint8_t *hi1_row = hi1_all + (size_t)r * hi1_stride;
        const uint16_t *sc_row = sc_all + (size_t)r * n_groups;
        float acc = 0.0f;
        for (uint32_t g = 0; g < n_groups; g++) {
            float wsc = emu_f16_to_f32(sc_row[g]);
            int32_t dot_u3 = 0;
            for (uint32_t k = 0; k < 4u; k++) {
                uint8_t hb = hi1_row[g * 4u + k];
                uint32_t e = 2u * k, o = 2u * k + 1u;
                uint8_t le = lo2_row[g * 8u + e];
                uint8_t lo = lo2_row[g * 8u + o];
                uint8_t he0 = (hb >> 0) & 1u, he1 = (hb >> 1) & 1u, he2 = (hb >> 2) & 1u, he3 = (hb >> 3) & 1u;
                uint8_t ho0 = (hb >> 4) & 1u, ho1 = (hb >> 5) & 1u, ho2 = (hb >> 6) & 1u, ho3 = (hb >> 7) & 1u;
                dot_u3 += (int32_t)((le & 3u) | (he0 << 2)) * (int32_t)xq[g * 32u + e];
                dot_u3 += (int32_t)(((le >> 2) & 3u) | (he1 << 2)) * (int32_t)xq[g * 32u + e + 8u];
                dot_u3 += (int32_t)(((le >> 4) & 3u) | (he2 << 2)) * (int32_t)xq[g * 32u + e + 16u];
                dot_u3 += (int32_t)(((le >> 6) & 3u) | (he3 << 2)) * (int32_t)xq[g * 32u + e + 24u];
                dot_u3 += (int32_t)((lo & 3u) | (ho0 << 2)) * (int32_t)xq[g * 32u + o];
                dot_u3 += (int32_t)(((lo >> 2) & 3u) | (ho1 << 2)) * (int32_t)xq[g * 32u + o + 8u];
                dot_u3 += (int32_t)(((lo >> 4) & 3u) | (ho2 << 2)) * (int32_t)xq[g * 32u + o + 16u];
                dot_u3 += (int32_t)(((lo >> 6) & 3u) | (ho3 << 2)) * (int32_t)xq[g * 32u + o + 24u];
            }
            acc += ((float)dot_u3 - 3.5f * (float)xsum[g]) * wsc * xsc[g];
        }
        out[r] = acc;
    }
    free(xq);
    free(xsc);
    free(xsum);
}

static void host_fill_q3_matrix(
    uint8_t *lo2_all, uint8_t *hi1_all, uint16_t *sc_all,
    uint32_t rows, uint32_t cols
) {
    uint32_t lo2_stride = cols >> 2, hi1_stride = cols >> 3, n_groups = cols >> 5;
    for (uint32_t r = 0; r < rows; r++) {
        uint8_t *lo2_row = lo2_all + (size_t)r * lo2_stride;
        uint8_t *hi1_row = hi1_all + (size_t)r * hi1_stride;
        uint16_t *sc_row = sc_all + (size_t)r * n_groups;
        for (uint32_t g = 0; g < n_groups; g++) {
            float blk[32];
            float amax = 0.0f;
            for (uint32_t i = 0; i < 32u; i++) {
                uint32_t idx = (r * cols + g * 32u + i);
                uint32_t h = (idx * 1664525u + 1013904223u) >> 16;
                float v = ((float)(h & 0xffu) / 128.0f - 1.0f) * 0.08f;
                blk[i] = v;
                float a = fabsf(v);
                if (a > amax) amax = a;
            }
            float base_s = amax / 3.5f;
            uint16_t sc_h = f32_to_f16_bits(base_s);
            float s = emu_f16_to_f32(sc_h);
            sc_row[g] = sc_h;
            uint8_t u3[32];
            float inv = s > 0.0f ? (1.0f / s) : 0.0f;
            for (uint32_t i = 0; i < 32u; i++) {
                float q = roundf(blk[i] * inv + 3.5f);
                if (q < 0.0f) q = 0.0f;
                if (q > 7.0f) q = 7.0f;
                u3[i] = (uint8_t)q;
            }
            for (uint32_t j = 0; j < 8u; j++) {
                lo2_row[g * 8u + j] = (uint8_t)((u3[j] & 3u)
                    | ((u3[j + 8u] & 3u) << 2)
                    | ((u3[j + 16u] & 3u) << 4)
                    | ((u3[j + 24u] & 3u) << 6));
            }
            for (uint32_t k = 0; k < 4u; k++) {
                uint32_t e = 2u * k, o = 2u * k + 1u;
                uint8_t lo_nib = (uint8_t)(((u3[e] >> 2) & 1u)
                    | (((u3[e + 8u] >> 2) & 1u) << 1)
                    | (((u3[e + 16u] >> 2) & 1u) << 2)
                    | (((u3[e + 24u] >> 2) & 1u) << 3));
                uint8_t hi_nib = (uint8_t)(((u3[o] >> 2) & 1u)
                    | (((u3[o + 8u] >> 2) & 1u) << 1)
                    | (((u3[o + 16u] >> 2) & 1u) << 2)
                    | (((u3[o + 24u] >> 2) & 1u) << 3));
                hi1_row[g * 4u + k] = (uint8_t)(lo_nib | (hi_nib << 4));
            }
        }
    }
}

static void host_fill_canary(uint32_t *buf, size_t n_floats) {
    for (size_t i = 0; i < HOST_CANARY_FLOATS; i++) buf[i] = HOST_CANARY_BITS;
    memset(buf + HOST_CANARY_FLOATS, 0, n_floats * sizeof(uint32_t));
    for (size_t i = 0; i < HOST_CANARY_FLOATS; i++) buf[HOST_CANARY_FLOATS + n_floats + i] = HOST_CANARY_BITS;
}

static int host_check_canary(const uint32_t *buf, size_t n_floats, const char *label) {
    for (size_t i = 0; i < HOST_CANARY_FLOATS; i++) {
        if (buf[i] != HOST_CANARY_BITS) {
            fprintf(stderr, "CANARY UNDERFLOW in %s at pre[%zu]=0x%08x\n", label, i, buf[i]);
            return -1;
        }
        if (buf[HOST_CANARY_FLOATS + n_floats + i] != HOST_CANARY_BITS) {
            fprintf(stderr, "CANARY OVERFLOW in %s at post[%zu]=0x%08x\n", label, i, buf[HOST_CANARY_FLOATS + n_floats + i]);
            return -1;
        }
    }
    return 0;
}

static void *xaligned_alloc(size_t align, size_t size) {
    size_t sz = (size + align - 1u) & ~(align - 1u);
    void *p = NULL;
    if (posix_memalign(&p, align, sz ? sz : align) != 0) {
        fprintf(stderr, "posix_memalign failed\n");
        exit(2);
    }
    memset(p, 0, sz ? sz : align);
    return p;
}

static void read_exact(void *buf, size_t n) {
    if (n == 0) return;
    if (fread(buf, 1, n, stdin) != n) {
        fprintf(stderr, "unexpected EOF reading %zu bytes\n", n);
        exit(3);
    }
}

static void write_exact(const void *buf, size_t n) {
    if (n == 0) return;
    if (fwrite(buf, 1, n, stdout) != n) {
        fprintf(stderr, "write failed for %zu bytes\n", n);
        exit(4);
    }
}

static void host_run_q3_gemv_ddr(
    const uint8_t *lo2_all, const uint8_t *hi1_all, const uint16_t *sc_all,
    float *out, uint32_t rows, uint32_t cols, uint64_t *pad64
) {
    uint32_t lo2_stride = cols >> 2, hi1_stride = cols >> 3, n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1;
    uint32_t rem = (cols >> 9) & 3u;
    if (rem == 0u) {
        run_q3_gemv_2row_even_aligned(lo2_all, hi1_all, sc_all, out, 0u, rows, cols, 1u);
        return;
    }
    HVX_Vector v_tail_mask = hvx_make_tail_mask_q3_pad(rem, pad64);
    uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
    uint32_t r1_fast = (rows > tail_safe) ? (rows - tail_safe) : 0u;
    uint32_t r1_even = r1_fast & ~1u;
    if (r1_even > 0u) {
        if (rem == 2u) {
            run_q3_gemv_2row_even_rem2(lo2_all, hi1_all, sc_all, out, 0u, r1_even, cols, v_tail_mask, 1u);
        } else {
            run_q3_gemv_2row_odd_paired(lo2_all, hi1_all, sc_all, out, 0u, r1_even, cols, v_tail_mask, 1u);
        }
    }
    for (uint32_t r = r1_even; r < rows; r++) {
        out[r] = hvx_q3g32_dot_row_safe(
            lo2_all + (size_t)r * lo2_stride,
            hi1_all + (size_t)r * hi1_stride,
            sc_all  + (size_t)r * n_groups,
            cols, pad64
        );
    }
}

static uint32_t host_q3_r1_fast(uint32_t rows, uint32_t cols) {
    uint32_t rem = (cols >> 9) & 3u;
    if (rem == 0u) return rows;
    uint32_t sc_row_bytes = (cols >> 5) << 1;
    uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
    return (rows > tail_safe) ? (rows - tail_safe) : 0u;
}

