__attribute__((noinline))
static void run_norm_fuse_batch_slice(uint32_t tid) {
    const norm_fuse_job_t *nj = &g_ctx.norm_fuse_job;
    uint32_t batch = nj->batch;
    uint32_t cols = nj->cols;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (batch + nt - 1u) / nt;
    uint32_t t0 = tid * chunk;
    uint32_t t1 = t0 + chunk;
    if (t0 >= batch) return;
    if (t1 > batch) t1 = batch;

    uint32_t nv = cols >> 5;
    uint32_t n_g8 = nv >> 3;
    uint32_t pad_groups = (nv + 63u) & ~63u;
    float eps = nj->eps;
    float lsc = nj->layer_scalar;
    uint32_t do_lsc = (lsc != 1.0f);
    HVX_Vector v_lsc = hvx_splat_f32(lsc);
    uint32_t post_al = nj->post_nw && ((((uintptr_t)nj->post_nw) & 127u) == 0u);
    uint32_t pre_al  = nj->pre_nw  && ((((uintptr_t)nj->pre_nw)  & 127u) == 0u);

    for (uint32_t t = t0; t < t1; t++) {
        HVX_Vector *hv = (HVX_Vector *)(nj->h_b + (size_t)t * cols);

        if (nj->add_src) {
            const HVX_Vector *av = (const HVX_Vector *)(nj->add_src + (size_t)t * cols);
            if (nj->post_nw) {
                HVX_Vector ss_v = Q6_V_vzero();
                for (uint32_t i = 0; i < nv; i++) {
                    HVX_Vector ai = av[i];
                    ss_v = Q6_Vqf32_vadd_Vqf32Vqf32(ss_v, Q6_Vqf32_vmpy_VsfVsf(ai, ai));
                }
                HVX_Vector v_inv = hvx_splat_f32(1.0f / dsp_sqrtf(hvx_reduce_qf32_scalar(ss_v) / (float)cols + eps));
                if (post_al) {
                    const HVX_Vector *pw = (const HVX_Vector *)nj->post_nw;
                    for (uint32_t i = 0; i < nv; i++) {
                        HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(av[i], v_inv));
                        HVX_Vector nrm = Q6_Vqf32_vmpy_VsfVsf(xi, pw[i]);
                        hv[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(nrm, hv[i]));
                    }
                } else {
                    for (uint32_t i = 0; i < nv; i++) {
                        HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(av[i], v_inv));
                        HVX_Vector wi = hvx_load_unaligned(nj->post_nw + (i << 5));
                        HVX_Vector nrm = Q6_Vqf32_vmpy_VsfVsf(xi, wi);
                        hv[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(nrm, hv[i]));
                    }
                }
            } else {
                for (uint32_t i = 0; i < nv; i++) {
                    hv[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(hv[i], av[i]));
                }
            }
        }

        if (do_lsc) {
            for (uint32_t i = 0; i < nv; i++) {
                hv[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hv[i], v_lsc));
            }
        }

        uint32_t qmask = nj->do_quant;
        uint32_t had_log2 = nj->had_log2;
        if (qmask == QMASK_Q4 && had_log2 == 0u) {
            HVX_Vector *vout = (HVX_Vector *)(g_ctx.xb_lohi_vtcm + (size_t)t * XB_LOHI_STRIDE_BYTES);
            if (nj->pre_nw) {
                HVX_Vector ss_v = Q6_V_vzero();
                for (uint32_t i = 0; i < nv; i++) {
                    HVX_Vector hi = hv[i];
                    ss_v = Q6_Vqf32_vadd_Vqf32Vqf32(ss_v, Q6_Vqf32_vmpy_VsfVsf(hi, hi));
                }
                HVX_Vector v_inv = hvx_splat_f32(1.0f / dsp_sqrtf(hvx_reduce_qf32_scalar(ss_v) / (float)cols + eps));
                HVX_Vector *nout = nj->norm_out ? (HVX_Vector *)(nj->norm_out + (size_t)t * cols) : NULL;
                if (pre_al) {
                    const HVX_Vector *pw = (const HVX_Vector *)nj->pre_nw;
                    for (uint32_t g8 = 0; g8 < n_g8; g8++) {
                        uint32_t g_base = g8 << 3;
                        HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
                        for (uint32_t k = 0; k < 8u; k++) {
                            uint32_t g = g_base + k;
                            HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hv[g], v_inv));
                            HVX_Vector yn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xi, pw[g]));
                            if (nout) nout[g] = yn;
                            HVX_Vector vb = hvx_quant_group32_vec(yn, &g_xb_sc[t][g], NULL, &g_xb_sum[t][g]);
                            acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                            acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                        }
                        vout[(g8 << 1) + 0u] = acc_lo;
                        vout[(g8 << 1) + 1u] = acc_hi;
                    }
                } else {
                    for (uint32_t g8 = 0; g8 < n_g8; g8++) {
                        uint32_t g_base = g8 << 3;
                        HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
                        for (uint32_t k = 0; k < 8u; k++) {
                            uint32_t g = g_base + k;
                            HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hv[g], v_inv));
                            HVX_Vector wi = hvx_load_unaligned(nj->pre_nw + (g << 5));
                            HVX_Vector yn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xi, wi));
                            if (nout) nout[g] = yn;
                            HVX_Vector vb = hvx_quant_group32_vec(yn, &g_xb_sc[t][g], NULL, &g_xb_sum[t][g]);
                            acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                            acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                        }
                        vout[(g8 << 1) + 0u] = acc_lo;
                        vout[(g8 << 1) + 1u] = acc_hi;
                    }
                }
            } else {
                for (uint32_t g8 = 0; g8 < n_g8; g8++) {
                    uint32_t g_base = g8 << 3;
                    HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
                    for (uint32_t k = 0; k < 8u; k++) {
                        uint32_t g = g_base + k;
                        HVX_Vector vb = hvx_quant_group32_vec(hv[g], &g_xb_sc[t][g], NULL, &g_xb_sum[t][g]);
                        acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                        acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                    }
                    vout[(g8 << 1) + 0u] = acc_lo;
                    vout[(g8 << 1) + 1u] = acc_hi;
                }
            }
            for (uint32_t pg = nv; pg < pad_groups; pg++) {
                g_xb_sc[t][pg] = 0;
                g_xb_sum[t][pg] = 0;
            }
        } else if (qmask != 0u) {
            uint32_t need_q4    = (qmask & QMASK_Q4) != 0u;
            uint32_t need_q4_st = (qmask & QMASK_Q4_STRIPE) != 0u;
            uint32_t need_q4a   = need_q4 || need_q4_st;
            uint32_t need_q3    = (qmask & QMASK_Q3) != 0u;
            uint32_t need_q3_st = (qmask & QMASK_Q3_STRIPE) != 0u;
            uint32_t need_q2g32 = (qmask & QMASK_Q2_G32) != 0u;
            uint32_t need_q3q2  = need_q3 || need_q2g32;
            uint32_t need_q3a   = need_q3q2 || need_q3_st;
            uint32_t need_q2g64 = (qmask & QMASK_Q2_G64) != 0u;
            uint32_t n_g16 = nv >> 4;
            HVX_Vector *vq4    = (HVX_Vector *)(g_ctx.xb_lohi_vtcm    + (size_t)t * XB_LOHI_STRIDE_BYTES);
            HVX_Vector *vq4_st = g_ctx.xb_lohi_st_vtcm ? (HVX_Vector *)(g_ctx.xb_lohi_st_vtcm + (size_t)t * XB_LOHI_STRIDE_BYTES) : NULL;
            HVX_Vector *vq3    = (HVX_Vector *)(g_ctx.xb_q3_vtcm      + (size_t)t * XB_Q3_STRIDE_BYTES);
            HVX_Vector *vq3_st = g_ctx.xb_q3_st_vtcm   ? (HVX_Vector *)(g_ctx.xb_q3_st_vtcm   + (size_t)t * XB_Q3_STRIDE_BYTES)   : NULL;
            HVX_Vector *vg64   = (HVX_Vector *)(g_ctx.xb_q2g64_vtcm   + (size_t)t * XB_Q2G64_STRIDE_BYTES);
            HVX_Vector v_zero = Q6_V_vzero();
            HVX_Vector v_inv = v_zero;
            HVX_Vector *nout = nj->norm_out ? (HVX_Vector *)(nj->norm_out + (size_t)t * cols) : NULL;
            if (nj->pre_nw) {
                HVX_Vector ss_v = v_zero;
                for (uint32_t i = 0; i < nv; i++) {
                    HVX_Vector hi = hv[i];
                    ss_v = Q6_Vqf32_vadd_Vqf32Vqf32(ss_v, Q6_Vqf32_vmpy_VsfVsf(hi, hi));
                }
                v_inv = hvx_splat_f32(1.0f / dsp_sqrtf(hvx_reduce_qf32_scalar(ss_v) / (float)cols + eps));
            }
            for (uint32_t g16 = 0; g16 < n_g16; g16++) {
                uint32_t g_base = g16 << 4;
                HVX_Vector acc_lo = v_zero, acc_hi = v_zero;
                HVX_Vector lo0_st = v_zero, hi0_st = v_zero, lo1_st = v_zero, hi1_st = v_zero;
                HVX_Vector q3_0 = v_zero, q3_1 = v_zero, q3_2 = v_zero, q3_3 = v_zero;
                HVX_Vector g64_0 = v_zero, g64_1 = v_zero, g64_2 = v_zero, g64_3 = v_zero;
                for (uint32_t q4 = 0; q4 < 16u; q4 += 4u) {
                    HVX_Vector v[4];
                    for (uint32_t j = 0; j < 4u; j++) {
                        uint32_t g = g_base + q4 + j;
                        HVX_Vector yn;
                        if (nj->pre_nw) {
                            HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hv[g], v_inv));
                            HVX_Vector wi = pre_al ? ((const HVX_Vector *)nj->pre_nw)[g] : hvx_load_unaligned(nj->pre_nw + (g << 5));
                            yn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xi, wi));
                            if (nout) nout[g] = yn;
                        } else {
                            yn = hv[g];
                        }
                        v[j] = yn;
                    }
                    hvx_fwht_apply4(&v[0], &v[1], &v[2], &v[3], had_log2);
                    for (uint32_t j = 0; j < 4u; j++) {
                        uint32_t k = q4 + j;
                        uint32_t g = g_base + k;
                        if (qmask == QMASK_Q2_G64) {
                            if ((g & 1u) == 0u) {
                                HVX_Vector vb = hvx_quant_group32_q2_vec(v[j], &g_xb_q2g64_sc[t][g], &g_xb_q2g64_sum_even_x3[t][g >> 1]);
                                g64_0 = Q6_V_valign_VVR(vb, g64_0, 16);
                                g64_1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), g64_1, 16);
                            } else {
                                HVX_Vector vb = hvx_quant_group32_q2_vec(v[j], &g_xb_q2g64_sc[t][g], &g_xb_q2g64_sum_odd_x3[t][g >> 1]);
                                g64_2 = Q6_V_valign_VVR(vb, g64_2, 16);
                                g64_3 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), g64_3, 16);
                            }
                        } else if (qmask == QMASK_Q3 || qmask == QMASK_Q3_STRIPE) {
                            HVX_Vector vb = hvx_quant_group32_q3_vec(v[j], &g_xb_q3_sc[t][g], &g_xb_q3_sum_x7[t][g]);
                            q3_0 = Q6_V_valign_VVR(vb, q3_0, 8);
                            q3_1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 8), q3_1, 8);
                            q3_2 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), q3_2, 8);
                            q3_3 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 24), q3_3, 8);
                        } else {
                            float scale;
                            int32_t s;
                            HVX_Vector vb = hvx_quant_group32_core(v[j], &scale, &s);
                            uint16_t sc_half = (need_q3a || need_q2g64) ? f32_to_f16_bits(scale * 0.5f) : 0u;
                            if (need_q4a) {
                                g_xb_sc[t][g] = f32_to_f16_bits(scale);
                                g_xb_sum[t][g] = s << 3;
                                acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                                acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                                if (k == 7u) {
                                    if (need_q4) {
                                        uint32_t g8 = g16 << 1;
                                        vq4[(g8 << 1) + 0u] = acc_lo;
                                        vq4[(g8 << 1) + 1u] = acc_hi;
                                    }
                                    lo0_st = acc_lo; hi0_st = acc_hi;
                                    acc_lo = v_zero; acc_hi = v_zero;
                                } else if (k == 15u) {
                                    if (need_q4) {
                                        uint32_t g8 = (g16 << 1) + 1u;
                                        vq4[(g8 << 1) + 0u] = acc_lo;
                                        vq4[(g8 << 1) + 1u] = acc_hi;
                                    }
                                    lo1_st = acc_lo; hi1_st = acc_hi;
                                }
                            }
                            if (need_q3a) {
                                g_xb_q3_sc[t][g] = sc_half;
                                if (need_q3 || need_q3_st) g_xb_q3_sum_x7[t][g] = (s << 3) - s;
                                if (need_q2g32) g_xb_q2_sum_x3[t][g] = (s << 1) + s;
                                q3_0 = Q6_V_valign_VVR(vb, q3_0, 8);
                                q3_1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 8), q3_1, 8);
                                q3_2 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), q3_2, 8);
                                q3_3 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 24), q3_3, 8);
                            }
                            if (need_q2g64) {
                                g_xb_q2g64_sc[t][g] = sc_half;
                                if ((g & 1u) == 0u) {
                                    g_xb_q2g64_sum_even_x3[t][g >> 1] = (s << 1) + s;
                                    g64_0 = Q6_V_valign_VVR(vb, g64_0, 16);
                                    g64_1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), g64_1, 16);
                                } else {
                                    g_xb_q2g64_sum_odd_x3[t][g >> 1] = (s << 1) + s;
                                    g64_2 = Q6_V_valign_VVR(vb, g64_2, 16);
                                    g64_3 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), g64_3, 16);
                                }
                            }
                        }
                    }
                }
                if (need_q4_st && vq4_st) {
                    q4st_store_g16(vq4_st, g16, n_g16, lo0_st, hi0_st, lo1_st, hi1_st);
                }
                if (need_q3q2) {
                    vq3[(g16 << 2) + 0u] = q3_0;
                    vq3[(g16 << 2) + 1u] = q3_1;
                    vq3[(g16 << 2) + 2u] = q3_2;
                    vq3[(g16 << 2) + 3u] = q3_3;
                }
                if (need_q3_st && vq3_st) {
                    q3st_store_g16(vq3_st, g16, n_g16, q3_0, q3_1, q3_2, q3_3);
                }
                if (need_q2g64) {
                    vg64[(g16 << 2) + 0u] = g64_0;
                    vg64[(g16 << 2) + 1u] = g64_1;
                    vg64[(g16 << 2) + 2u] = g64_2;
                    vg64[(g16 << 2) + 3u] = g64_3;
                }
            }
            for (uint32_t g_base = n_g16 << 4; g_base + 8u <= nv; g_base += 8u) {
                HVX_Vector acc_lo = v_zero, acc_hi = v_zero;
                for (uint32_t q4 = 0u; q4 < 8u; q4 += 4u) {
                    HVX_Vector v[4];
                    for (uint32_t j = 0u; j < 4u; j++) {
                        uint32_t g = g_base + q4 + j;
                        HVX_Vector yn;
                        if (nj->pre_nw) {
                            HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hv[g], v_inv));
                            HVX_Vector wi = pre_al ? ((const HVX_Vector *)nj->pre_nw)[g] : hvx_load_unaligned(nj->pre_nw + (g << 5));
                            yn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xi, wi));
                            if (nout) nout[g] = yn;
                        } else {
                            yn = hv[g];
                        }
                        v[j] = yn;
                    }
                    hvx_fwht_apply4(&v[0], &v[1], &v[2], &v[3], had_log2);
                    for (uint32_t j = 0u; j < 4u; j++) {
                        uint32_t g = g_base + q4 + j;
                        if (need_q4a) {
                            float scale;
                            int32_t s;
                            HVX_Vector vb = hvx_quant_group32_core(v[j], &scale, &s);
                            g_xb_sc[t][g] = f32_to_f16_bits(scale);
                            g_xb_sum[t][g] = s << 3;
                            acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                            acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                        }
                    }
                }
                if (need_q4) {
                    uint32_t g8 = g_base >> 3;
                    vq4[(g8 << 1) + 0u] = acc_lo;
                    vq4[(g8 << 1) + 1u] = acc_hi;
                }
            }
            if (nj->pre_nw && nout) {
                for (uint32_t g = nv & ~7u; g < nv; g++) {
                    HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hv[g], v_inv));
                    HVX_Vector wi = pre_al ? ((const HVX_Vector *)nj->pre_nw)[g] : hvx_load_unaligned(nj->pre_nw + (g << 5));
                    nout[g] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xi, wi));
                }
            }
            for (uint32_t pg = nv; pg < pad_groups; pg++) {
                if (need_q4a) { g_xb_sc[t][pg] = 0; g_xb_sum[t][pg] = 0; }
                if (need_q3a) {
                    g_xb_q3_sc[t][pg] = 0;
                    if (need_q3 || need_q3_st) g_xb_q3_sum_x7[t][pg] = 0;
                    if (need_q2g32) g_xb_q2_sum_x3[t][pg] = 0;
                }
                if (need_q2g64) { g_xb_q2g64_sc[t][pg] = 0; }
            }
            if (need_q2g64) {
                uint32_t n_w = nv >> 1;
                uint32_t pad_w = (n_w + 31u) & ~31u;
                for (uint32_t G = n_w; G < pad_w; G++) {
                    g_xb_q2g64_sum_even_x3[t][G] = 0;
                    g_xb_q2g64_sum_odd_x3[t][G] = 0;
                }
            }
        } else if (nj->norm_out != NULL) {
            HVX_Vector *nout = (HVX_Vector *)(nj->norm_out + (size_t)t * cols);
            if (nj->pre_nw) {
                HVX_Vector ss_v = Q6_V_vzero();
                for (uint32_t i = 0; i < nv; i++) {
                    HVX_Vector hi = hv[i];
                    ss_v = Q6_Vqf32_vadd_Vqf32Vqf32(ss_v, Q6_Vqf32_vmpy_VsfVsf(hi, hi));
                }
                HVX_Vector v_inv = hvx_splat_f32(1.0f / dsp_sqrtf(hvx_reduce_qf32_scalar(ss_v) / (float)cols + eps));
                if (pre_al) {
                    const HVX_Vector *pw = (const HVX_Vector *)nj->pre_nw;
                    for (uint32_t i = 0; i < nv; i++) {
                        HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hv[i], v_inv));
                        nout[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xi, pw[i]));
                    }
                } else {
                    for (uint32_t i = 0; i < nv; i++) {
                        HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hv[i], v_inv));
                        HVX_Vector wi = hvx_load_unaligned(nj->pre_nw + (i << 5));
                        nout[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xi, wi));
                    }
                }
            } else {
                for (uint32_t i = 0; i < nv; i++) {
                    nout[i] = hv[i];
                }
            }
        }
    }
}

__attribute__((noinline))
static void run_geglu_f32_batch_slice(uint32_t tid) {
    const geglu_f32_job_t *gj = &g_ctx.geglu_f32_job;
    uint32_t total_v = gj->batch * (gj->cols >> 5);
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (total_v + nt - 1u) / nt;
    uint32_t v0 = tid * chunk;
    uint32_t v1 = v0 + chunk;
    if (v0 >= total_v) return;
    if (v1 > total_v) v1 = total_v;

    HVX_Vector *gv = (HVX_Vector *)gj->gate_io;
    if ((((uintptr_t)gj->up_src) & 127u) == 0u) {
        const HVX_Vector *uv = (const HVX_Vector *)gj->up_src;
        for (uint32_t v = v0; v < v1; v++) {
            gv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_gelu_tanh(gv[v]), uv[v]));
        }
    } else {
        const float *up = gj->up_src;
        for (uint32_t v = v0; v < v1; v++) {
            HVX_Vector vu = hvx_load_unaligned(up + ((size_t)v << 5));
            gv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_gelu_tanh(gv[v]), vu));
        }
    }
}

__attribute__((noinline))
static void run_f32_gemm_ab_batch_slice(uint32_t tid) {
    const f32_gemm_ab_job_t *aj = &g_ctx.f32_ab_job;
    uint32_t n_vh = aj->n_vh;
    uint32_t total_rows = (aj->w_beta != NULL) ? (n_vh << 1) : n_vh;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (total_rows + nt - 1u) / nt;
    uint32_t r0 = tid * chunk;
    uint32_t r1 = r0 + chunk;
    if (r0 >= total_rows) return;
    if (r1 > total_rows) r1 = total_rows;

    uint32_t hs = aj->hs;
    uint32_t n_vec = hs >> 5;
    uint32_t row_bytes = hs << 2;
    uint32_t batch = aj->batch;
    uint32_t out_stride = aj->out_stride;
    HVX_Vector v_zero = Q6_V_vzero();

    for (uint32_t m = 0u; m < 2u; m++) {
        if (m == 1u && aj->w_beta == NULL) break;
        uint32_t seg_lo = m * n_vh;
        uint32_t seg_hi = seg_lo + n_vh;
        uint32_t lo = (r0 > seg_lo) ? r0 : seg_lo;
        uint32_t hi = (r1 < seg_hi) ? r1 : seg_hi;
        if (lo >= hi) continue;

        const float *mat = (m == 0u) ? aj->w_alpha : aj->w_beta;
        float *dst = (m == 0u) ? aj->alpha_out : aj->beta_out;
        uint32_t sr0 = lo - seg_lo;
        uint32_t sr1 = hi - seg_lo;
        uint32_t m_al = (((uintptr_t)mat) & 127u) == 0u && (hs & 31u) == 0u;

        for (uint32_t tb0 = 0u; tb0 < batch; tb0 += 32u) {
            uint32_t tb_end = (tb0 + 32u < batch) ? (tb0 + 32u) : batch;
            uint32_t r = sr0;
            uint32_t warm = (sr1 - sr0) < 4u ? (sr1 - sr0) : 4u;
            for (uint32_t k = 0u; k < warm; k++) {
                l2fetch_1d(mat + (size_t)(sr0 + k) * hs, row_bytes);
            }

            if (tb0 + 4u <= tb_end) {
                for (; r + 4u <= sr1; r += 4u) {
                    if (r + 4u < sr1) {
                        uint32_t pf = (sr1 - (r + 4u)) < 4u ? (sr1 - (r + 4u)) : 4u;
                        for (uint32_t k = 0u; k < pf; k++) {
                            l2fetch_1d(mat + (size_t)(r + 4u + k) * hs, row_bytes);
                        }
                    }
                    const float *p0 = mat + (size_t)(r + 0u) * hs;
                    const float *p1 = p0 + hs;
                    const float *p2 = p1 + hs;
                    const float *p3 = p2 + hs;
                    uint32_t t0 = tb0;
                    for (; t0 + 4u <= tb_end; t0 += 4u) {
                        const HVX_Vector *x0 = (const HVX_Vector *)(aj->x_b + (size_t)(t0 + 0u) * hs);
                        const HVX_Vector *x1 = (const HVX_Vector *)(aj->x_b + (size_t)(t0 + 1u) * hs);
                        const HVX_Vector *x2 = (const HVX_Vector *)(aj->x_b + (size_t)(t0 + 2u) * hs);
                        const HVX_Vector *x3 = (const HVX_Vector *)(aj->x_b + (size_t)(t0 + 3u) * hs);
                        HVX_Vector a00 = v_zero, a01 = v_zero, a02 = v_zero, a03 = v_zero;
                        HVX_Vector a10 = v_zero, a11 = v_zero, a12 = v_zero, a13 = v_zero;
                        HVX_Vector a20 = v_zero, a21 = v_zero, a22 = v_zero, a23 = v_zero;
                        HVX_Vector a30 = v_zero, a31 = v_zero, a32 = v_zero, a33 = v_zero;
                        if (m_al) {
                            const HVX_Vector *mv0 = (const HVX_Vector *)p0;
                            const HVX_Vector *mv1 = (const HVX_Vector *)p1;
                            const HVX_Vector *mv2 = (const HVX_Vector *)p2;
                            const HVX_Vector *mv3 = (const HVX_Vector *)p3;
                            for (uint32_t v = 0u; v < n_vec; v++) {
                                HVX_Vector xv0 = x0[v];
                                HVX_Vector xv1 = x1[v];
                                HVX_Vector xv2 = x2[v];
                                HVX_Vector xv3 = x3[v];
                                HVX_Vector wv0 = mv0[v];
                                a00 = Q6_Vqf32_vadd_Vqf32Vqf32(a00, Q6_Vqf32_vmpy_VsfVsf(wv0, xv0));
                                a01 = Q6_Vqf32_vadd_Vqf32Vqf32(a01, Q6_Vqf32_vmpy_VsfVsf(wv0, xv1));
                                a02 = Q6_Vqf32_vadd_Vqf32Vqf32(a02, Q6_Vqf32_vmpy_VsfVsf(wv0, xv2));
                                a03 = Q6_Vqf32_vadd_Vqf32Vqf32(a03, Q6_Vqf32_vmpy_VsfVsf(wv0, xv3));
                                HVX_Vector wv1 = mv1[v];
                                a10 = Q6_Vqf32_vadd_Vqf32Vqf32(a10, Q6_Vqf32_vmpy_VsfVsf(wv1, xv0));
                                a11 = Q6_Vqf32_vadd_Vqf32Vqf32(a11, Q6_Vqf32_vmpy_VsfVsf(wv1, xv1));
                                a12 = Q6_Vqf32_vadd_Vqf32Vqf32(a12, Q6_Vqf32_vmpy_VsfVsf(wv1, xv2));
                                a13 = Q6_Vqf32_vadd_Vqf32Vqf32(a13, Q6_Vqf32_vmpy_VsfVsf(wv1, xv3));
                                HVX_Vector wv2 = mv2[v];
                                a20 = Q6_Vqf32_vadd_Vqf32Vqf32(a20, Q6_Vqf32_vmpy_VsfVsf(wv2, xv0));
                                a21 = Q6_Vqf32_vadd_Vqf32Vqf32(a21, Q6_Vqf32_vmpy_VsfVsf(wv2, xv1));
                                a22 = Q6_Vqf32_vadd_Vqf32Vqf32(a22, Q6_Vqf32_vmpy_VsfVsf(wv2, xv2));
                                a23 = Q6_Vqf32_vadd_Vqf32Vqf32(a23, Q6_Vqf32_vmpy_VsfVsf(wv2, xv3));
                                HVX_Vector wv3 = mv3[v];
                                a30 = Q6_Vqf32_vadd_Vqf32Vqf32(a30, Q6_Vqf32_vmpy_VsfVsf(wv3, xv0));
                                a31 = Q6_Vqf32_vadd_Vqf32Vqf32(a31, Q6_Vqf32_vmpy_VsfVsf(wv3, xv1));
                                a32 = Q6_Vqf32_vadd_Vqf32Vqf32(a32, Q6_Vqf32_vmpy_VsfVsf(wv3, xv2));
                                a33 = Q6_Vqf32_vadd_Vqf32Vqf32(a33, Q6_Vqf32_vmpy_VsfVsf(wv3, xv3));
                            }
                        } else {
                            for (uint32_t v = 0u; v < n_vec; v++) {
                                uint32_t off = v << 5;
                                HVX_Vector xv0 = x0[v];
                                HVX_Vector xv1 = x1[v];
                                HVX_Vector xv2 = x2[v];
                                HVX_Vector xv3 = x3[v];
                                HVX_Vector wv0 = hvx_load_unaligned(p0 + off);
                                a00 = Q6_Vqf32_vadd_Vqf32Vqf32(a00, Q6_Vqf32_vmpy_VsfVsf(wv0, xv0));
                                a01 = Q6_Vqf32_vadd_Vqf32Vqf32(a01, Q6_Vqf32_vmpy_VsfVsf(wv0, xv1));
                                a02 = Q6_Vqf32_vadd_Vqf32Vqf32(a02, Q6_Vqf32_vmpy_VsfVsf(wv0, xv2));
                                a03 = Q6_Vqf32_vadd_Vqf32Vqf32(a03, Q6_Vqf32_vmpy_VsfVsf(wv0, xv3));
                                HVX_Vector wv1 = hvx_load_unaligned(p1 + off);
                                a10 = Q6_Vqf32_vadd_Vqf32Vqf32(a10, Q6_Vqf32_vmpy_VsfVsf(wv1, xv0));
                                a11 = Q6_Vqf32_vadd_Vqf32Vqf32(a11, Q6_Vqf32_vmpy_VsfVsf(wv1, xv1));
                                a12 = Q6_Vqf32_vadd_Vqf32Vqf32(a12, Q6_Vqf32_vmpy_VsfVsf(wv1, xv2));
                                a13 = Q6_Vqf32_vadd_Vqf32Vqf32(a13, Q6_Vqf32_vmpy_VsfVsf(wv1, xv3));
                                HVX_Vector wv2 = hvx_load_unaligned(p2 + off);
                                a20 = Q6_Vqf32_vadd_Vqf32Vqf32(a20, Q6_Vqf32_vmpy_VsfVsf(wv2, xv0));
                                a21 = Q6_Vqf32_vadd_Vqf32Vqf32(a21, Q6_Vqf32_vmpy_VsfVsf(wv2, xv1));
                                a22 = Q6_Vqf32_vadd_Vqf32Vqf32(a22, Q6_Vqf32_vmpy_VsfVsf(wv2, xv2));
                                a23 = Q6_Vqf32_vadd_Vqf32Vqf32(a23, Q6_Vqf32_vmpy_VsfVsf(wv2, xv3));
                                HVX_Vector wv3 = hvx_load_unaligned(p3 + off);
                                a30 = Q6_Vqf32_vadd_Vqf32Vqf32(a30, Q6_Vqf32_vmpy_VsfVsf(wv3, xv0));
                                a31 = Q6_Vqf32_vadd_Vqf32Vqf32(a31, Q6_Vqf32_vmpy_VsfVsf(wv3, xv1));
                                a32 = Q6_Vqf32_vadd_Vqf32Vqf32(a32, Q6_Vqf32_vmpy_VsfVsf(wv3, xv2));
                                a33 = Q6_Vqf32_vadd_Vqf32Vqf32(a33, Q6_Vqf32_vmpy_VsfVsf(wv3, xv3));
                            }
                        }
                        hvx_reduce4_qf32_store_rem(a00, a01, a02, a03, dst, out_stride, t0, r + 0u, 4u);
                        hvx_reduce4_qf32_store_rem(a10, a11, a12, a13, dst, out_stride, t0, r + 1u, 4u);
                        hvx_reduce4_qf32_store_rem(a20, a21, a22, a23, dst, out_stride, t0, r + 2u, 4u);
                        hvx_reduce4_qf32_store_rem(a30, a31, a32, a33, dst, out_stride, t0, r + 3u, 4u);
                    }
                    if (t0 < tb_end) {
                        const float *wrows[4] = { p0, p1, p2, p3 };
                        for (uint32_t rr = 0u; rr < 4u; rr++) {
                            const float *w_row = wrows[rr];
                            uint32_t w_al = (((uintptr_t)w_row) & 127u) == 0u;
                            uint32_t rem = tb_end - t0;
                            if (rem >= 2u) {
                                uint32_t i1 = t0 + 1u;
                                uint32_t i2 = (rem >= 3u) ? (t0 + 2u) : t0;
                                const HVX_Vector *x0 = (const HVX_Vector *)(aj->x_b + (size_t)t0 * hs);
                                const HVX_Vector *x1 = (const HVX_Vector *)(aj->x_b + (size_t)i1 * hs);
                                const HVX_Vector *x2 = (const HVX_Vector *)(aj->x_b + (size_t)i2 * hs);
                                HVX_Vector a0 = v_zero, a1 = v_zero, a2 = v_zero, a3 = v_zero;
                                if (w_al) {
                                    const HVX_Vector *mv = (const HVX_Vector *)w_row;
                                    for (uint32_t v = 0u; v < n_vec; v++) {
                                        HVX_Vector wv = mv[v];
                                        a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(wv, x0[v]));
                                        a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(wv, x1[v]));
                                        a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_VsfVsf(wv, x2[v]));
                                        a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_VsfVsf(wv, x0[v]));
                                    }
                                } else {
                                    for (uint32_t v = 0u; v < n_vec; v++) {
                                        HVX_Vector wv = hvx_load_unaligned(w_row + (v << 5));
                                        a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(wv, x0[v]));
                                        a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(wv, x1[v]));
                                        a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_VsfVsf(wv, x2[v]));
                                        a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_VsfVsf(wv, x0[v]));
                                    }
                                }
                                hvx_reduce4_qf32_store_rem(a0, a1, a2, a3, dst, out_stride, t0, r + rr, rem);
                            } else {
                                const HVX_Vector *xt = (const HVX_Vector *)(aj->x_b + (size_t)t0 * hs);
                                HVX_Vector a = v_zero;
                                if (w_al) {
                                    const HVX_Vector *mv = (const HVX_Vector *)w_row;
                                    for (uint32_t v = 0u; v < n_vec; v++) {
                                        a = Q6_Vqf32_vadd_Vqf32Vqf32(a, Q6_Vqf32_vmpy_VsfVsf(mv[v], xt[v]));
                                    }
                                } else {
                                    for (uint32_t v = 0u; v < n_vec; v++) {
                                        a = Q6_Vqf32_vadd_Vqf32Vqf32(a, Q6_Vqf32_vmpy_VsfVsf(hvx_load_unaligned(w_row + (v << 5)), xt[v]));
                                    }
                                }
                                dst[(size_t)t0 * out_stride + r + rr] = hvx_reduce_qf32_scalar(a);
                            }
                        }
                    }
                }
            }

            for (; r < sr1; r++) {
                const float *w_row = mat + (size_t)r * hs;
                uint32_t w_al = (((uintptr_t)w_row) & 127u) == 0u;
                uint32_t t0 = tb0;
                for (; t0 + 2u <= tb_end; t0 += 4u) {
                    uint32_t rem = tb_end - t0;
                    uint32_t i1 = t0 + 1u;
                    uint32_t i2 = (rem >= 3u) ? (t0 + 2u) : t0;
                    uint32_t i3 = (rem >= 4u) ? (t0 + 3u) : t0;
                    const HVX_Vector *x0 = (const HVX_Vector *)(aj->x_b + (size_t)t0 * hs);
                    const HVX_Vector *x1 = (const HVX_Vector *)(aj->x_b + (size_t)i1 * hs);
                    const HVX_Vector *x2 = (const HVX_Vector *)(aj->x_b + (size_t)i2 * hs);
                    const HVX_Vector *x3 = (const HVX_Vector *)(aj->x_b + (size_t)i3 * hs);
                    HVX_Vector a0 = v_zero, a1 = v_zero, a2 = v_zero, a3 = v_zero;
                    if (w_al) {
                        const HVX_Vector *mv = (const HVX_Vector *)w_row;
                        for (uint32_t v = 0u; v < n_vec; v++) {
                            HVX_Vector wv = mv[v];
                            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(wv, x0[v]));
                            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(wv, x1[v]));
                            a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_VsfVsf(wv, x2[v]));
                            a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_VsfVsf(wv, x3[v]));
                        }
                    } else {
                        for (uint32_t v = 0u; v < n_vec; v++) {
                            HVX_Vector wv = hvx_load_unaligned(w_row + (v << 5));
                            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(wv, x0[v]));
                            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(wv, x1[v]));
                            a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_VsfVsf(wv, x2[v]));
                            a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_VsfVsf(wv, x3[v]));
                        }
                    }
                    hvx_reduce4_qf32_store_rem(a0, a1, a2, a3, dst, out_stride, t0, r, rem);
                }
                if (t0 < tb_end) {
                    const HVX_Vector *xt = (const HVX_Vector *)(aj->x_b + (size_t)t0 * hs);
                    HVX_Vector a = v_zero;
                    if (w_al) {
                        const HVX_Vector *mv = (const HVX_Vector *)w_row;
                        for (uint32_t v = 0u; v < n_vec; v++) {
                            a = Q6_Vqf32_vadd_Vqf32Vqf32(a, Q6_Vqf32_vmpy_VsfVsf(mv[v], xt[v]));
                        }
                    } else {
                        for (uint32_t v = 0u; v < n_vec; v++) {
                            a = Q6_Vqf32_vadd_Vqf32Vqf32(a, Q6_Vqf32_vmpy_VsfVsf(hvx_load_unaligned(w_row + (v << 5)), xt[v]));
                        }
                    }
                    dst[(size_t)t0 * out_stride + r] = hvx_reduce_qf32_scalar(a);
                }
            }
        }
    }
}

__attribute__((noinline))
static void run_qkv_norm_rope_batch_slice(uint32_t tid) {
    const qkv_norm_rope_job_t *rj = &g_ctx.qkv_rope_job;
    uint32_t batch = rj->batch;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (batch + nt - 1u) / nt;
    uint32_t t0 = tid * chunk;
    uint32_t t1 = t0 + chunk;
    if (t0 >= batch) return;
    if (t1 > batch) t1 = batch;

    uint32_t n_heads = rj->n_heads;
    uint32_t n_kv = rj->n_kv;
    uint32_t hd = rj->hd;
    uint32_t rot = rj->rotary_dim;
    uint32_t q_dim = n_heads * hd;
    uint32_t kv_dim = n_kv * hd;
    uint32_t kv_stride = rj->kv_stride;
    uint32_t kv_cap = rj->kv_capacity;
    uint32_t is_sliding = rj->is_sliding;
    float eps = rj->eps;

    uint32_t slot = rj->pos0 + t0;
    if (is_sliding && kv_cap > 0u) {
        if ((kv_cap & (kv_cap - 1u)) == 0u) slot &= (kv_cap - 1u);
        else { while (slot >= kv_cap) slot -= kv_cap; }
    }

    if (rj->mode == 0u) {
        for (uint32_t t = t0; t < t1; t++) {
            const float *cos_t = rj->cos_base + (size_t)t * rj->rope_stride;
            const float *sin_t = rj->sin_base + (size_t)t * rj->rope_stride;
            float *qt = rj->q_src + (size_t)t * q_dim;
            for (uint32_t head = 0; head < n_heads; head++) {
                float *qh = qt + (size_t)head * hd;
                dsp_rmsnorm(qh, rj->q_nw, hd, eps, qh);
                hvx_rope_head(qh, rot, cos_t, sin_t);
            }
            if (rj->k_src) {
                float *kt = rj->k_src + (size_t)t * kv_dim;
                float *vt = rj->v_src + (size_t)t * kv_dim;
                if (rj->kv_fmt == KV_FMT_Q8) {
                    size_t sc_off = kv_q8_scale_offset(n_kv, kv_cap, hd);
                    uint32_t n_grp = hd >> 5;
                    int8_t   *kv_k_q  = (int8_t *)rj->kv_k_base;
                    uint16_t *kv_k_sc = (uint16_t *)((uint8_t *)rj->kv_k_base + sc_off);
                    int8_t   *kv_v_q  = (int8_t *)rj->kv_v_base;
                    uint16_t *kv_v_sc = (uint16_t *)((uint8_t *)rj->kv_v_base + sc_off);
                    for (uint32_t head = 0; head < n_kv; head++) {
                        size_t hs_idx = (size_t)head * kv_cap + slot;
                        float *kh = kt + (size_t)head * hd;
                        dsp_rmsnorm(kh, rj->k_nw, hd, eps, kh);
                        hvx_rope_head(kh, rot, cos_t, sin_t);
                        hvx_store_f32_as_kv_q8(kh, kv_k_q + hs_idx * hd, kv_k_sc + hs_idx * n_grp, hd);
                        float *vh = vt + (size_t)head * hd;
                        dsp_rmsnorm(vh, NULL, hd, eps, vh);
                        hvx_store_f32_as_kv_q8(vh, kv_v_q + hs_idx * hd, kv_v_sc + hs_idx * n_grp, hd);
                    }
                } else if (rj->kv_fmt == KV_FMT_F16) {
                    uint16_t *kv_k_hf = (uint16_t *)rj->kv_k_base;
                    uint16_t *kv_v_hf = (uint16_t *)rj->kv_v_base;
                    for (uint32_t head = 0; head < n_kv; head++) {
                        float *kh = kt + (size_t)head * hd;
                        dsp_rmsnorm(kh, rj->k_nw, hd, eps, kh);
                        hvx_rope_head(kh, rot, cos_t, sin_t);
                        hvx_store_f32_as_vhf(kh, kv_k_hf + ((size_t)head * kv_cap + slot) * hd, hd);
                        float *vh = vt + (size_t)head * hd;
                        dsp_rmsnorm(vh, NULL, hd, eps, vh);
                        hvx_store_f32_as_vhf(vh, kv_v_hf + ((size_t)head * kv_cap + slot) * hd, hd);
                    }
                } else {
                    float *k_dst = (float *)rj->kv_k_base + (size_t)slot * kv_stride;
                    float *v_dst = (float *)rj->kv_v_base + (size_t)slot * kv_stride;
                    for (uint32_t head = 0; head < n_kv; head++) {
                        float *kd = k_dst + (size_t)head * hd;
                        dsp_rmsnorm(kt + (size_t)head * hd, rj->k_nw, hd, eps, kd);
                        hvx_rope_head(kd, rot, cos_t, sin_t);
                        dsp_rmsnorm(vt + (size_t)head * hd, NULL, hd, eps, v_dst + (size_t)head * hd);
                    }
                }
            }
            slot++;
            if (is_sliding && slot == kv_cap) slot = 0u;
        }
    } else {
        uint32_t hd_v = hd >> 5;
        uint32_t kv_v = kv_dim >> 5;
        uint32_t gated = (rj->gate_dst != NULL) ? 1u : 0u;
        for (uint32_t t = t0; t < t1; t++) {
            const float *cos_t = rj->cos_base + (size_t)t * 128u;
            const float *sin_t = cos_t + 64u;
            float *qt = rj->q_dst + (size_t)t * q_dim;
            if (gated) {
                const float *qg = rj->q_src + (size_t)t * (q_dim * 2u);
                float *gt = rj->gate_dst + (size_t)t * q_dim;
                for (uint32_t head = 0; head < n_heads; head++) {
                    const float *q_s = qg + (size_t)head * (hd * 2u);
                    const HVX_Vector *g_sv = (const HVX_Vector *)(q_s + hd);
                    HVX_Vector *g_dv = (HVX_Vector *)(gt + (size_t)head * hd);
                    for (uint32_t v = 0; v < hd_v; v++) g_dv[v] = g_sv[v];
                    float *qd = qt + (size_t)head * hd;
                    if (rj->q_nw) {
                        dsp_rmsnorm(q_s, rj->q_nw, hd, eps, qd);
                    } else {
                        const HVX_Vector *q_sv = (const HVX_Vector *)q_s;
                        HVX_Vector *q_dv = (HVX_Vector *)qd;
                        for (uint32_t v = 0; v < hd_v; v++) q_dv[v] = q_sv[v];
                    }
                    hvx_rope_head(qd, rot, cos_t, sin_t);
                }
            } else {
                for (uint32_t head = 0; head < n_heads; head++) {
                    float *qd = qt + (size_t)head * hd;
                    if (rj->q_nw) dsp_rmsnorm(qd, rj->q_nw, hd, eps, qd);
                    hvx_rope_head(qd, rot, cos_t, sin_t);
                }
            }
            float *kt = rj->k_src + (size_t)t * kv_dim;
            float *vt = rj->v_src + (size_t)t * kv_dim;
            if (rj->kv_k_base == NULL) {
                for (uint32_t head = 0; head < n_kv; head++) {
                    float *kh = kt + (size_t)head * hd;
                    if (rj->k_nw) dsp_rmsnorm(kh, rj->k_nw, hd, eps, kh);
                    hvx_rope_head(kh, rot, cos_t, sin_t);
                }
            } else if (rj->kv_fmt == KV_FMT_Q8) {
                size_t sc_off = kv_q8_scale_offset(n_kv, kv_cap, hd);
                uint32_t n_grp = hd >> 5;
                int8_t   *kv_k_q  = (int8_t *)rj->kv_k_base;
                uint16_t *kv_k_sc = (uint16_t *)((uint8_t *)rj->kv_k_base + sc_off);
                int8_t   *kv_v_q  = (int8_t *)rj->kv_v_base;
                uint16_t *kv_v_sc = (uint16_t *)((uint8_t *)rj->kv_v_base + sc_off);
                for (uint32_t head = 0; head < n_kv; head++) {
                    size_t hs_idx = (size_t)head * kv_cap + slot;
                    float *kh = kt + (size_t)head * hd;
                    if (rj->k_nw) dsp_rmsnorm(kh, rj->k_nw, hd, eps, kh);
                    hvx_rope_head(kh, rot, cos_t, sin_t);
                    hvx_store_f32_as_kv_q8(kh, kv_k_q + hs_idx * hd, kv_k_sc + hs_idx * n_grp, hd);
                    hvx_store_f32_as_kv_q8(vt + (size_t)head * hd, kv_v_q + hs_idx * hd, kv_v_sc + hs_idx * n_grp, hd);
                }
            } else if (rj->kv_fmt == KV_FMT_F16) {
                uint16_t *kv_k_hf = (uint16_t *)rj->kv_k_base;
                uint16_t *kv_v_hf = (uint16_t *)rj->kv_v_base;
                for (uint32_t head = 0; head < n_kv; head++) {
                    float *kh = kt + (size_t)head * hd;
                    if (rj->k_nw) dsp_rmsnorm(kh, rj->k_nw, hd, eps, kh);
                    hvx_rope_head(kh, rot, cos_t, sin_t);
                    hvx_store_f32_as_vhf(kh, kv_k_hf + ((size_t)head * kv_cap + slot) * hd, hd);
                    hvx_store_f32_as_vhf(vt + (size_t)head * hd, kv_v_hf + ((size_t)head * kv_cap + slot) * hd, hd);
                }
            } else {
                float *k_dst = (float *)rj->kv_k_base + (size_t)slot * kv_stride;
                float *v_dst = (float *)rj->kv_v_base + (size_t)slot * kv_stride;
                for (uint32_t head = 0; head < n_kv; head++) {
                    float *kd = k_dst + (size_t)head * hd;
                    if (rj->k_nw) {
                        dsp_rmsnorm(kt + (size_t)head * hd, rj->k_nw, hd, eps, kd);
                    } else {
                        __builtin_memcpy(kd, kt + (size_t)head * hd, (size_t)hd * sizeof(float));
                    }
                    hvx_rope_head(kd, rot, cos_t, sin_t);
                }
                if ((((uintptr_t)v_dst | (uintptr_t)vt) & 127u) == 0u && (kv_dim & 31u) == 0u) {
                    HVX_Vector *vd = (HVX_Vector *)v_dst;
                    const HVX_Vector *vs = (const HVX_Vector *)vt;
                    for (uint32_t v = 0; v < kv_v; v++) vd[v] = vs[v];
                } else {
                    __builtin_memcpy(v_dst, vt, (size_t)kv_dim * sizeof(float));
                }
            }
            slot++;
            if (is_sliding && slot == kv_cap) slot = 0u;
        }
    }
}

__attribute__((noinline))
static void run_norm_res_quant_slice(uint32_t tid) {
    const norm_res_quant_job_t *nj = &g_ctx.norm_rq_job;
    uint32_t cols = nj->cols;
    uint32_t n_groups = cols >> 5;
    uint32_t nt = g_ctx.n_threads;

    uint32_t qmask = nj->quant_mode;
    uint32_t had_log2 = nj->had_log2;
    if (qmask != QMASK_Q4 || had_log2 != 0u) {
        uint32_t need_q4    = (qmask & QMASK_Q4) != 0u;
        uint32_t need_q4_st = (qmask & QMASK_Q4_STRIPE) != 0u;
        uint32_t need_q4a   = need_q4 || need_q4_st;
        uint32_t need_q3    = (qmask & QMASK_Q3) != 0u;
        uint32_t need_q3_st = (qmask & QMASK_Q3_STRIPE) != 0u;
        uint32_t need_q2g32 = (qmask & QMASK_Q2_G32) != 0u;
        uint32_t need_q3q2  = need_q3 || need_q2g32;
        uint32_t need_q3a   = need_q3q2 || need_q3_st;
        uint32_t need_q2g64 = (qmask & QMASK_Q2_G64) != 0u;
        uint32_t n_g16 = n_groups >> 4;
        uint32_t q0, q1;
        if (nt == 4u) {
            q0 = (tid * n_g16) >> 2;
            q1 = ((tid + 1u) * n_g16) >> 2;
        } else {
            uint32_t chunk = (n_g16 + nt - 1u) / nt;
            q0 = tid * chunk;
            q1 = q0 + chunk;
            if (q1 > n_g16) q1 = n_g16;
        }
        HVX_Vector *hv = (HVX_Vector *)nj->h;
        HVX_Vector *vlo_dst = (HVX_Vector *)g_ctx.x_lo;
        HVX_Vector *vhi_dst = (HVX_Vector *)g_ctx.x_hi;
        HVX_Vector *vq4_st  = g_ctx.xb_lohi_st_vtcm ? (HVX_Vector *)g_ctx.xb_lohi_st_vtcm : NULL;
        HVX_Vector *vq3_0 = (HVX_Vector *)g_ctx.x_q3[0];
        HVX_Vector *vq3_1 = (HVX_Vector *)g_ctx.x_q3[1];
        HVX_Vector *vq3_2 = (HVX_Vector *)g_ctx.x_q3[2];
        HVX_Vector *vq3_3 = (HVX_Vector *)g_ctx.x_q3[3];
        HVX_Vector *vq3_st = g_ctx.xb_q3_st_vtcm ? (HVX_Vector *)g_ctx.xb_q3_st_vtcm : NULL;
        HVX_Vector *vg64_0 = (HVX_Vector *)g_ctx.x_q2g64[0];
        HVX_Vector *vg64_1 = (HVX_Vector *)g_ctx.x_q2g64[1];
        HVX_Vector *vg64_2 = (HVX_Vector *)g_ctx.x_q2g64[2];
        HVX_Vector *vg64_3 = (HVX_Vector *)g_ctx.x_q2g64[3];
        HVX_Vector v_zero = Q6_V_vzero();
        HVX_Vector *nout = nj->norm_out ? (HVX_Vector *)nj->norm_out : NULL;
        HVX_Vector v_inv = nj->pre_nw ? hvx_splat_f32(nj->inv_pre) : hvx_splat_f32(nj->inv_post);
        uint32_t pre_al  = nj->pre_nw  && ((((uintptr_t)nj->pre_nw)  & 127u) == 0u);
        uint32_t post_al = nj->post_nw && ((((uintptr_t)nj->post_nw) & 127u) == 0u);
        const HVX_Vector *av = nj->add_src ? (const HVX_Vector *)nj->add_src : NULL;
        float lsc = nj->layer_scalar;
        uint32_t do_lsc = (lsc != 1.0f);
        HVX_Vector v_lsc = hvx_splat_f32(lsc);

        for (uint32_t g16 = q0; g16 < q1; g16++) {
            uint32_t g_base = g16 << 4;
            HVX_Vector acc_lo = v_zero, acc_hi = v_zero;
            HVX_Vector lo0_st = v_zero, hi0_st = v_zero, lo1_st = v_zero, hi1_st = v_zero;
            HVX_Vector q3_0 = v_zero, q3_1 = v_zero, q3_2 = v_zero, q3_3 = v_zero;
            HVX_Vector g64_0 = v_zero, g64_1 = v_zero, g64_2 = v_zero, g64_3 = v_zero;
            for (uint32_t q4 = 0; q4 < 16u; q4 += 4u) {
                HVX_Vector v[4];
                for (uint32_t j = 0; j < 4u; j++) {
                    uint32_t g = g_base + q4 + j;
                    HVX_Vector yn;
                    if (nj->pre_nw) {
                        HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hv[g], v_inv));
                        HVX_Vector wi = pre_al ? ((const HVX_Vector *)nj->pre_nw)[g] : hvx_load_unaligned(nj->pre_nw + (g << 5));
                        yn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xi, wi));
                        if (nout) nout[g] = yn;
                    } else if (av && nj->post_nw) {
                        HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(av[g], v_inv));
                        HVX_Vector wi = post_al ? ((const HVX_Vector *)nj->post_nw)[g] : hvx_load_unaligned(nj->post_nw + (g << 5));
                        HVX_Vector nrm = Q6_Vqf32_vmpy_VsfVsf(xi, wi);
                        yn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(nrm, hv[g]));
                        if (do_lsc) yn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(yn, v_lsc));
                        hv[g] = yn;
                    } else {
                        yn = hv[g];
                        if (av) yn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(yn, av[g]));
                        if (do_lsc) yn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(yn, v_lsc));
                        if (av || do_lsc) hv[g] = yn;
                    }
                    v[j] = yn;
                }
                hvx_fwht_apply4(&v[0], &v[1], &v[2], &v[3], had_log2);
                for (uint32_t j = 0; j < 4u; j++) {
                    uint32_t k = q4 + j;
                    uint32_t g = g_base + k;
                    if (qmask == QMASK_Q2_G64) {
                        if ((g & 1u) == 0u) {
                            HVX_Vector vb = hvx_quant_group32_q2_vec(v[j], &g_ctx.x_q2g64_sc_hf[g], &g_ctx.x_q2g64_sum_even_x3[g >> 1]);
                            g64_0 = Q6_V_valign_VVR(vb, g64_0, 16);
                            g64_1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), g64_1, 16);
                        } else {
                            HVX_Vector vb = hvx_quant_group32_q2_vec(v[j], &g_ctx.x_q2g64_sc_hf[g], &g_ctx.x_q2g64_sum_odd_x3[g >> 1]);
                            g64_2 = Q6_V_valign_VVR(vb, g64_2, 16);
                            g64_3 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), g64_3, 16);
                        }
                    } else if (qmask == QMASK_Q3) {
                        HVX_Vector vb = hvx_quant_group32_q3_vec(v[j], &g_ctx.x_q3_sc_hf[g], &g_ctx.x_q3_sum_x7[g]);
                        q3_0 = Q6_V_valign_VVR(vb, q3_0, 8);
                        q3_1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 8), q3_1, 8);
                        q3_2 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), q3_2, 8);
                        q3_3 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 24), q3_3, 8);
                    } else if (qmask == QMASK_Q3_STRIPE) {
                        HVX_Vector vb = hvx_quant_group32_q3_vec(v[j], &g_xb_q3_sc[0][g], &g_xb_q3_sum_x7[0][g]);
                        q3_0 = Q6_V_valign_VVR(vb, q3_0, 8);
                        q3_1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 8), q3_1, 8);
                        q3_2 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), q3_2, 8);
                        q3_3 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 24), q3_3, 8);
                    } else {
                        float scale;
                        int32_t s;
                        HVX_Vector vb = hvx_quant_group32_core(v[j], &scale, &s);
                        uint16_t sc_hf   = need_q4a ? f32_to_f16_bits(scale) : 0u;
                        uint16_t sc_half = (need_q3a || need_q2g64) ? f32_to_f16_bits(scale * 0.5f) : 0u;
                        if (need_q4a) {
                            if (need_q4) {
                                g_ctx.x_sc_f32[g] = scale;
                                g_ctx.x_sc_hf[g] = sc_hf;
                                g_ctx.x_sum_x8[g] = s << 3;
                            }
                            if (need_q4_st) {
                                g_xb_sc[0][g] = sc_hf;
                                g_xb_sum[0][g] = s << 3;
                            }
                            acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                            acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                            if (k == 7u) {
                                if (need_q4) {
                                    uint32_t g8 = g16 << 1;
                                    vlo_dst[g8] = acc_lo;
                                    vhi_dst[g8] = acc_hi;
                                }
                                lo0_st = acc_lo; hi0_st = acc_hi;
                                acc_lo = v_zero; acc_hi = v_zero;
                            } else if (k == 15u) {
                                if (need_q4) {
                                    uint32_t g8 = (g16 << 1) + 1u;
                                    vlo_dst[g8] = acc_lo;
                                    vhi_dst[g8] = acc_hi;
                                }
                                lo1_st = acc_lo; hi1_st = acc_hi;
                            }
                        }
                        if (need_q3a) {
                            if (need_q3q2) {
                                g_ctx.x_q3_sc_hf[g] = sc_half;
                                if (need_q3) g_ctx.x_q3_sum_x7[g] = (s << 3) - s;
                                if (need_q2g32) g_ctx.x_q2_sum_x3[g] = (s << 1) + s;
                            }
                            if (need_q3_st) {
                                g_xb_q3_sc[0][g] = sc_half;
                                g_xb_q3_sum_x7[0][g] = (s << 3) - s;
                            }
                            q3_0 = Q6_V_valign_VVR(vb, q3_0, 8);
                            q3_1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 8), q3_1, 8);
                            q3_2 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), q3_2, 8);
                            q3_3 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 24), q3_3, 8);
                        }
                        if (need_q2g64) {
                            g_ctx.x_q2g64_sc_hf[g] = sc_half;
                            if ((g & 1u) == 0u) {
                                g_ctx.x_q2g64_sum_even_x3[g >> 1] = (s << 1) + s;
                                g64_0 = Q6_V_valign_VVR(vb, g64_0, 16);
                                g64_1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), g64_1, 16);
                            } else {
                                g_ctx.x_q2g64_sum_odd_x3[g >> 1] = (s << 1) + s;
                                g64_2 = Q6_V_valign_VVR(vb, g64_2, 16);
                                g64_3 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), g64_3, 16);
                            }
                        }
                    }
                }
            }
            if (need_q4_st && vq4_st) {
                q4st_store_g16(vq4_st, g16, n_g16, lo0_st, hi0_st, lo1_st, hi1_st);
            }
            if (need_q3q2) {
                vq3_0[g16] = q3_0; vq3_1[g16] = q3_1; vq3_2[g16] = q3_2; vq3_3[g16] = q3_3;
            }
            if (need_q3_st && vq3_st) {
                q3st_store_g16(vq3_st, g16, n_g16, q3_0, q3_1, q3_2, q3_3);
            }
            if (need_q2g64) {
                vg64_0[g16] = g64_0; vg64_1[g16] = g64_1; vg64_2[g16] = g64_2; vg64_3[g16] = g64_3;
            }
        }
        if (tid == 0) {
            for (uint32_t g_base = n_g16 << 4; g_base + 8u <= n_groups; g_base += 8u) {
                HVX_Vector acc_lo = v_zero, acc_hi = v_zero;
                for (uint32_t q4 = 0u; q4 < 8u; q4 += 4u) {
                    HVX_Vector v[4];
                    for (uint32_t j = 0u; j < 4u; j++) {
                        uint32_t g = g_base + q4 + j;
                        HVX_Vector yn;
                        if (nj->pre_nw) {
                            HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hv[g], v_inv));
                            HVX_Vector wi = pre_al ? ((const HVX_Vector *)nj->pre_nw)[g] : hvx_load_unaligned(nj->pre_nw + (g << 5));
                            yn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xi, wi));
                            if (nout) nout[g] = yn;
                        } else if (av && nj->post_nw) {
                            HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(av[g], v_inv));
                            HVX_Vector wi = post_al ? ((const HVX_Vector *)nj->post_nw)[g] : hvx_load_unaligned(nj->post_nw + (g << 5));
                            HVX_Vector nrm = Q6_Vqf32_vmpy_VsfVsf(xi, wi);
                            yn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(nrm, hv[g]));
                            if (do_lsc) yn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(yn, v_lsc));
                            hv[g] = yn;
                        } else {
                            yn = hv[g];
                            if (av) yn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(yn, av[g]));
                            if (do_lsc) yn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(yn, v_lsc));
                            if (av || do_lsc) hv[g] = yn;
                        }
                        v[j] = yn;
                    }
                    hvx_fwht_apply4(&v[0], &v[1], &v[2], &v[3], had_log2);
                    for (uint32_t j = 0u; j < 4u; j++) {
                        uint32_t g = g_base + q4 + j;
                        if (need_q4a) {
                            float scale;
                            int32_t s;
                            HVX_Vector vb = hvx_quant_group32_core(v[j], &scale, &s);
                            uint16_t sc_hf = f32_to_f16_bits(scale);
                            if (need_q4) {
                                g_ctx.x_sc_f32[g] = scale;
                                g_ctx.x_sc_hf[g] = sc_hf;
                                g_ctx.x_sum_x8[g] = s << 3;
                            }
                            if (need_q4_st) {
                                g_xb_sc[0][g] = sc_hf;
                                g_xb_sum[0][g] = s << 3;
                            }
                            acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                            acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                        }
                    }
                }
                if (need_q4) {
                    uint32_t g8 = g_base >> 3;
                    vlo_dst[g8] = acc_lo;
                    vhi_dst[g8] = acc_hi;
                }
            }
            for (uint32_t g = n_groups & ~7u; g < n_groups; g++) {
                if (nj->pre_nw) {
                    HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hv[g], v_inv));
                    HVX_Vector wi = pre_al ? ((const HVX_Vector *)nj->pre_nw)[g] : hvx_load_unaligned(nj->pre_nw + (g << 5));
                    if (nout) nout[g] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xi, wi));
                } else if (av && nj->post_nw) {
                    HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(av[g], v_inv));
                    HVX_Vector wi = post_al ? ((const HVX_Vector *)nj->post_nw)[g] : hvx_load_unaligned(nj->post_nw + (g << 5));
                    HVX_Vector nrm = Q6_Vqf32_vmpy_VsfVsf(xi, wi);
                    HVX_Vector yn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(nrm, hv[g]));
                    if (do_lsc) yn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(yn, v_lsc));
                    hv[g] = yn;
                } else {
                    HVX_Vector yn = hv[g];
                    if (av) yn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(yn, av[g]));
                    if (do_lsc) yn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(yn, v_lsc));
                    if (av || do_lsc) hv[g] = yn;
                }
            }
            uint32_t pad_end = (n_groups + 63u) & ~63u;
            for (uint32_t g = n_groups; g < pad_end; g++) {
                if (need_q4) { g_ctx.x_sc_f32[g] = 0.0f; g_ctx.x_sc_hf[g] = 0; g_ctx.x_sum_x8[g] = 0; }
                if (need_q4_st) { g_xb_sc[0][g] = 0; g_xb_sum[0][g] = 0; }
                if (need_q3q2) {
                    g_ctx.x_q3_sc_hf[g] = 0;
                    if (need_q3) g_ctx.x_q3_sum_x7[g] = 0;
                    if (need_q2g32) g_ctx.x_q2_sum_x3[g] = 0;
                }
                if (need_q3_st) { g_xb_q3_sc[0][g] = 0; g_xb_q3_sum_x7[0][g] = 0; }
                if (need_q2g64) { g_ctx.x_q2g64_sc_hf[g] = 0; }
            }
            if (need_q2g64) {
                uint32_t n_w = n_groups >> 1;
                uint32_t pad_w = (n_w + 31u) & ~31u;
                for (uint32_t G = n_w; G < pad_w; G++) {
                    g_ctx.x_q2g64_sum_even_x3[G] = 0;
                    g_ctx.x_q2g64_sum_odd_x3[G] = 0;
                }
            }
        }
        return;
    }

    uint32_t n_g8 = n_groups >> 3;
    uint32_t b0, b1;
    if (nt == 4u) {
        b0 = (tid * n_g8) >> 2;
        b1 = ((tid + 1u) * n_g8) >> 2;
    } else {
        uint32_t chunk = (n_g8 + nt - 1u) / nt;
        b0 = tid * chunk;
        b1 = b0 + chunk;
        if (b1 > n_g8) b1 = n_g8;
    }

    HVX_Vector *hv = (HVX_Vector *)nj->h;
    HVX_Vector *vlo_dst = (HVX_Vector *)g_ctx.x_lo;
    HVX_Vector *vhi_dst = (HVX_Vector *)g_ctx.x_hi;

    if (nj->pre_nw) {
        HVX_Vector v_inv = hvx_splat_f32(nj->inv_pre);
        HVX_Vector *nout = nj->norm_out ? (HVX_Vector *)nj->norm_out : NULL;
        uint32_t w_al = (((uintptr_t)nj->pre_nw) & 127u) == 0u;
        if (w_al) {
            const HVX_Vector *pw = (const HVX_Vector *)nj->pre_nw;
            for (uint32_t g8 = b0; g8 < b1; g8++) {
                uint32_t g_base = g8 << 3;
                HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
                for (uint32_t k = 0; k < 8u; k++) {
                    uint32_t g = g_base + k;
                    HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hv[g], v_inv));
                    HVX_Vector yn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xi, pw[g]));
                    if (nout) nout[g] = yn;
                    HVX_Vector vb = hvx_quant_group32_vec(
                        yn, &g_ctx.x_sc_hf[g], &g_ctx.x_sc_f32[g], &g_ctx.x_sum_x8[g]
                    );
                    acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                    acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                }
                vlo_dst[g8] = acc_lo;
                vhi_dst[g8] = acc_hi;
            }
        } else {
            for (uint32_t g8 = b0; g8 < b1; g8++) {
                uint32_t g_base = g8 << 3;
                HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
                for (uint32_t k = 0; k < 8u; k++) {
                    uint32_t g = g_base + k;
                    HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hv[g], v_inv));
                    HVX_Vector wi = hvx_load_unaligned(nj->pre_nw + (g << 5));
                    HVX_Vector yn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xi, wi));
                    if (nout) nout[g] = yn;
                    HVX_Vector vb = hvx_quant_group32_vec(
                        yn, &g_ctx.x_sc_hf[g], &g_ctx.x_sc_f32[g], &g_ctx.x_sum_x8[g]
                    );
                    acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                    acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                }
                vlo_dst[g8] = acc_lo;
                vhi_dst[g8] = acc_hi;
            }
        }
    } else if (nj->add_src && nj->post_nw) {
        const HVX_Vector *av = (const HVX_Vector *)nj->add_src;
        HVX_Vector v_inv = hvx_splat_f32(nj->inv_post);
        float lsc = nj->layer_scalar;
        uint32_t do_lsc = (lsc != 1.0f);
        HVX_Vector v_lsc = hvx_splat_f32(lsc);
        uint32_t w_al = (((uintptr_t)nj->post_nw) & 127u) == 0u;
        if (w_al) {
            const HVX_Vector *pw = (const HVX_Vector *)nj->post_nw;
            for (uint32_t g8 = b0; g8 < b1; g8++) {
                uint32_t g_base = g8 << 3;
                HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
                for (uint32_t k = 0; k < 8u; k++) {
                    uint32_t g = g_base + k;
                    HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(av[g], v_inv));
                    HVX_Vector nrm = Q6_Vqf32_vmpy_VsfVsf(xi, pw[g]);
                    HVX_Vector hn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(nrm, hv[g]));
                    if (do_lsc) hn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hn, v_lsc));
                    hv[g] = hn;
                    HVX_Vector vb = hvx_quant_group32_vec(
                        hn, &g_ctx.x_sc_hf[g], &g_ctx.x_sc_f32[g], &g_ctx.x_sum_x8[g]
                    );
                    acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                    acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                }
                vlo_dst[g8] = acc_lo;
                vhi_dst[g8] = acc_hi;
            }
        } else {
            for (uint32_t g8 = b0; g8 < b1; g8++) {
                uint32_t g_base = g8 << 3;
                HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
                for (uint32_t k = 0; k < 8u; k++) {
                    uint32_t g = g_base + k;
                    HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(av[g], v_inv));
                    HVX_Vector wi = hvx_load_unaligned(nj->post_nw + (g << 5));
                    HVX_Vector nrm = Q6_Vqf32_vmpy_VsfVsf(xi, wi);
                    HVX_Vector hn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(nrm, hv[g]));
                    if (do_lsc) hn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hn, v_lsc));
                    hv[g] = hn;
                    HVX_Vector vb = hvx_quant_group32_vec(
                        hn, &g_ctx.x_sc_hf[g], &g_ctx.x_sc_f32[g], &g_ctx.x_sum_x8[g]
                    );
                    acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                    acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                }
                vlo_dst[g8] = acc_lo;
                vhi_dst[g8] = acc_hi;
            }
        }
    } else {
        const HVX_Vector *av = nj->add_src ? (const HVX_Vector *)nj->add_src : NULL;
        float lsc = nj->layer_scalar;
        uint32_t do_lsc = (lsc != 1.0f);
        HVX_Vector v_lsc = hvx_splat_f32(lsc);
        for (uint32_t g8 = b0; g8 < b1; g8++) {
            uint32_t g_base = g8 << 3;
            HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
            for (uint32_t k = 0; k < 8u; k++) {
                uint32_t g = g_base + k;
                HVX_Vector hn = hv[g];
                if (av) hn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(hn, av[g]));
                if (do_lsc) hn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hn, v_lsc));
                if (av || do_lsc) hv[g] = hn;
                HVX_Vector vb = hvx_quant_group32_vec(
                    hn, &g_ctx.x_sc_hf[g], &g_ctx.x_sc_f32[g], &g_ctx.x_sum_x8[g]
                );
                acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
            }
            vlo_dst[g8] = acc_lo;
            vhi_dst[g8] = acc_hi;
        }
    }

    if (tid == 0) {
        uint32_t pad_end = (n_groups + 63u) & ~63u;
        for (uint32_t g = n_groups; g < pad_end; g++) {
            g_ctx.x_sc_f32[g] = 0.0f;
            g_ctx.x_sc_hf[g] = 0;
            g_ctx.x_sum_x8[g] = 0;
        }
    }
}

__attribute__((noinline))
static void run_f32_gemv_slice(uint32_t tid) {
    const f32_gemv_job_t *fj = &g_ctx.f32_gemv_job;
    uint32_t rows = fj->rows;
    uint32_t cols = fj->cols;
    uint32_t total = fj->mat1 ? (rows << 1) : rows;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (total + nt - 1u) / nt;
    uint32_t idx0 = tid * chunk;
    uint32_t idx1 = idx0 + chunk;
    if (idx0 >= total) return;
    if (idx1 > total) idx1 = total;

    uint32_t n_vec = cols >> 5;
    uint32_t row_bytes = cols << 2;
    const HVX_Vector *xv = (const HVX_Vector *)fj->x;
    HVX_Vector v_zero = Q6_V_vzero();

    for (uint32_t m = 0; m < 2u; m++) {
        uint32_t seg_lo = m * rows;
        uint32_t seg_hi = seg_lo + rows;
        uint32_t lo = idx0 > seg_lo ? idx0 : seg_lo;
        uint32_t hi = idx1 < seg_hi ? idx1 : seg_hi;
        if (lo >= hi) continue;
        const float *mat = (m == 0u) ? fj->mat0 : fj->mat1;
        float *out = (m == 0u) ? fj->out0 : fj->out1;
        uint32_t r0 = lo - seg_lo;
        uint32_t r1 = hi - seg_lo;
        uint32_t m_al = (((uintptr_t)mat) & 127u) == 0u && (cols & 31u) == 0u;

        uint32_t warm = (r1 - r0) < 4u ? (r1 - r0) : 4u;
        l2fetch_1d(mat + (size_t)r0 * cols, warm * row_bytes);

        uint32_t r = r0;
        for (; r + 2u <= r1; r += 2u) {
            if (((r - r0) & 3u) == 0u && r + 4u < r1) {
                uint32_t pf = (r1 - (r + 4u)) < 4u ? (r1 - (r + 4u)) : 4u;
                l2fetch_1d(mat + (size_t)(r + 4u) * cols, pf * row_bytes);
            }
            const float *p0 = mat + (size_t)r * cols;
            const float *p1 = p0 + cols;
            HVX_Vector a0 = v_zero, a1 = v_zero;
            if (m_al) {
                const HVX_Vector *mv0 = (const HVX_Vector *)p0;
                const HVX_Vector *mv1 = (const HVX_Vector *)p1;
                for (uint32_t v = 0; v < n_vec; v++) {
                    HVX_Vector xi = xv[v];
                    a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(mv0[v], xi));
                    a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(mv1[v], xi));
                }
            } else {
                for (uint32_t v = 0; v < n_vec; v++) {
                    HVX_Vector xi = xv[v];
                    a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(hvx_load_unaligned(p0 + (v << 5)), xi));
                    a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(hvx_load_unaligned(p1 + (v << 5)), xi));
                }
            }
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_V_vror_VR(a0, 64));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_V_vror_VR(a1, 64));
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_V_vror_VR(a0, 32));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_V_vror_VR(a1, 32));
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_V_vror_VR(a0, 16));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_V_vror_VR(a1, 16));
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_V_vror_VR(a0, 8));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_V_vror_VR(a1, 8));
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_V_vror_VR(a0, 4));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_V_vror_VR(a1, 4));
            union { int32_t i; float f; } o0, o1;
            o0.i = Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(a0), 0);
            o1.i = Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(a1), 0);
            out[r + 0u] = o0.f;
            out[r + 1u] = o1.f;
        }
        for (; r < r1; r++) {
            const float *p0 = mat + (size_t)r * cols;
            HVX_Vector a0 = v_zero;
            if (m_al) {
                const HVX_Vector *mv0 = (const HVX_Vector *)p0;
                for (uint32_t v = 0; v < n_vec; v++) {
                    a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(mv0[v], xv[v]));
                }
            } else {
                for (uint32_t v = 0; v < n_vec; v++) {
                    a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(hvx_load_unaligned(p0 + (v << 5)), xv[v]));
                }
            }
            out[r] = hvx_reduce_qf32_scalar(a0);
        }
    }
}

static void f32_gemv_rows_aligned(const float *mat, const HVX_Vector *xv, float *out, uint32_t n, uint32_t cols) {
    uint32_t n_vec = cols >> 5;
    HVX_Vector v_zero = Q6_V_vzero();
    uint32_t r = 0u;
    for (; r + 4u <= n; r += 4u) {
        const HVX_Vector *mv0 = (const HVX_Vector *)(mat + (size_t)r * cols);
        const HVX_Vector *mv1 = mv0 + n_vec;
        const HVX_Vector *mv2 = mv1 + n_vec;
        const HVX_Vector *mv3 = mv2 + n_vec;
        HVX_Vector a0 = v_zero, a1 = v_zero, a2 = v_zero, a3 = v_zero;
        for (uint32_t v = 0u; v < n_vec; v++) {
            HVX_Vector xi = xv[v];
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(mv0[v], xi));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(mv1[v], xi));
            a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_VsfVsf(mv2[v], xi));
            a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_VsfVsf(mv3[v], xi));
        }
        hvx_reduce4_qf32_store(a0, a1, a2, a3, out, 1u, r, 0u);
    }
    for (; r < n; r += 2u) {
        const HVX_Vector *mv0 = (const HVX_Vector *)(mat + (size_t)r * cols);
        const HVX_Vector *mv1 = (r + 1u < n) ? mv0 + n_vec : mv0;
        HVX_Vector a0 = v_zero, a1 = v_zero;
        for (uint32_t v = 0u; v < n_vec; v++) {
            HVX_Vector xi = xv[v];
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(mv0[v], xi));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(mv1[v], xi));
        }
        out[r] = hvx_reduce_qf32_scalar(a0);
        if (r + 1u < n) out[r + 1u] = hvx_reduce_qf32_scalar(a1);
    }
}

__attribute__((noinline))
static void run_f32_gemv_udma_slice(uint32_t tid) {
    const f32_gemv_job_t *fj = &g_ctx.f32_gemv_job;
    uint32_t cols = fj->cols;
    uint32_t row_bytes = cols << 2;
    uint32_t chunk = (fj->rows + g_ctx.n_threads - 1u) / g_ctx.n_threads;
    uint32_t r = tid * chunk;
    if (r >= fj->rows) return;
    uint32_t r1 = (r + chunk < fj->rows) ? r + chunk : fj->rows;
    uint32_t tile = (UDMA_SLOT_BYTES / row_bytes) & ~1u;
    const HVX_Vector *xv = (const HVX_Vector *)fj->x;

    uint8_t *slot = g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES;
    udma_desc_slot_t *desc = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR;
    uint32_t ctrl = udma_mode_ctrl_flags(g_udma_default_mode);
    uint32_t cur = 0u;
    uint32_t take = (r1 - r < tile) ? r1 - r : tile;
    udma_build_1d(&desc[0].d1, NULL, fj->mat0 + (size_t)r * cols, slot, take * row_bytes, ctrl);
    udma_desc_publish(&desc[0].d1);
    udma_start(&desc[0].d1);
    while (r < r1) {
        uint32_t next = r + take;
        uint32_t take_next = (r1 - next < tile) ? r1 - next : tile;
        uint32_t other = cur ^ 1u;
        if (take_next > 0u) {
            udma_desc_1d_t *d = &desc[other * 4u].d1;
            udma_build_1d(d, NULL, fj->mat0 + (size_t)next * cols, slot + other * UDMA_SLOT_BYTES, take_next * row_bytes, ctrl);
            udma_desc_publish(d);
        }
        uint32_t st = 0u;
        if (udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &st) != UDMA_OK) {
            __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
            f32_gemv_rows_aligned(fj->mat0 + (size_t)r * cols, xv, fj->out0 + r, r1 - r, cols);
            return;
        }
        if (take_next > 0u) {
            udma_start(&desc[other * 4u].d1);
        }
        f32_gemv_rows_aligned((const float *)(slot + cur * UDMA_SLOT_BYTES), xv, fj->out0 + r, take, cols);
        r = next;
        take = take_next;
        cur = other;
    }
}

__attribute__((noinline))
static void run_hc_norm_quant_slice(uint32_t tid) {
    const hc_norm_quant_job_t *j = &g_ctx.hc_nq_job;
    uint32_t hs = j->hs;
    size_t off = (size_t)tid * hs;
    const float *x_src = j->h_streams + off;
    const float *w_src = j->weight + off;
    float *out_dst = j->out + off;

    l2fetch_1d(w_src, hs << 2);

    if ((hs & 255u) != 0u
        || (((uintptr_t)x_src | (uintptr_t)out_dst) & 127u) != 0u
        || (j->inject_src != NULL && (((uintptr_t)j->inject_src | (uintptr_t)j->h_streams_mut) & 127u) != 0u)) {
        if (j->inject_src != NULL) {
            uint32_t hs_v = hs >> 5;
            HVX_Vector vw = hvx_splat_f32(j->inject_w[tid]);
            const HVX_Vector *sub_v = (const HVX_Vector *)j->inject_src;
            HVX_Vector *hv = (HVX_Vector *)(j->h_streams_mut + off);
            for (uint32_t v = 0u; v < hs_v; v++) {
                hv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sub_v[v], vw), hv[v]));
            }
        }
        dsp_rmsnorm(x_src, w_src, hs, j->eps, out_dst);
        run_quant_slice(tid);
        return;
    }

    uint32_t nv = hs >> 5;
    HVX_Vector ss_v = Q6_V_vzero();

    if (j->inject_src != NULL) {
        HVX_Vector vw = hvx_splat_f32(j->inject_w[tid]);
        const HVX_Vector *sub_v = (const HVX_Vector *)j->inject_src;
        HVX_Vector *hv = (HVX_Vector *)(j->h_streams_mut + off);
        for (uint32_t i = 0u; i < nv; i++) {
            HVX_Vector vi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sub_v[i], vw), hv[i]));
            hv[i] = vi;
            ss_v = Q6_Vqf32_vadd_Vqf32Vqf32(ss_v, Q6_Vqf32_vmpy_VsfVsf(vi, vi));
        }
    } else {
        const HVX_Vector *xv = (const HVX_Vector *)x_src;
        for (uint32_t i = 0u; i < nv; i++) {
            HVX_Vector vi = xv[i];
            ss_v = Q6_Vqf32_vadd_Vqf32Vqf32(ss_v, Q6_Vqf32_vmpy_VsfVsf(vi, vi));
        }
    }

    float ss = hvx_reduce_qf32_scalar(ss_v);
    HVX_Vector v_inv = hvx_splat_f32(1.0f / dsp_sqrtf(ss / (float)hs + j->eps));
    const HVX_Vector *xv = (const HVX_Vector *)x_src;
    HVX_Vector *ov = (HVX_Vector *)out_dst;
    uint32_t w_al = (((uintptr_t)w_src) & 127u) == 0u;

    if (w_al) {
        const HVX_Vector *wv = (const HVX_Vector *)w_src;
        for (uint32_t i = 0u; i < nv; i++) {
            HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xv[i], v_inv));
            ov[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xi, wv[i]));
        }
    } else {
        for (uint32_t i = 0u; i < nv; i++) {
            HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xv[i], v_inv));
            HVX_Vector wi = hvx_load_unaligned(w_src + (i << 5));
            ov[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xi, wi));
        }
    }

    run_quant_slice(tid);
}

static HVX_Vector g_hvx_settle_buf[MAX_WORKERS][16];
static void run_hvx_settle_slice(uint32_t tid) {
    volatile HVX_Vector *b = g_hvx_settle_buf[tid];
    HVX_Vector one = hvx_splat_f32(1.0f);
    for (uint32_t i = 0; i < 512u; i++) {
        HVX_Vector v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(b[i & 15u], one));
        b[i & 15u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v, one));
    }
}

__attribute__((noinline))
static void run_hc_sigmoid_mix_slice(uint32_t tid) {
    const hc_sigmoid_mix_job_t *hj = &g_ctx.hc_mix_job;
    uint32_t hs = hj->hs;
    uint32_t hc = hj->hc;
    uint32_t nv = hs >> 5;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (nv + nt - 1u) / nt;
    uint32_t v0 = tid * chunk;
    uint32_t v1 = v0 + chunk;
    if (v0 >= nv) return;
    if (v1 > nv) v1 = nv;

    HVX_Vector v_inv_hc = hvx_splat_f32(hj->inv_hc);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector *mv = (HVX_Vector *)hj->mixed_out;

    for (uint32_t v = v0; v < v1; v++) {
        HVX_Vector acc = v_zero;
        for (uint32_t s = 0; s < hc; s++) {
            const HVX_Vector *up_s = (const HVX_Vector *)(hj->up_buf + (size_t)s * hs);
            const HVX_Vector *hn_s = (const HVX_Vector *)(hj->hc_norm_buf + (size_t)s * hs);
            HVX_Vector sg = hvx_sigmoid_fast(up_s[v]);
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(sg, hn_s[v]));
        }
        mv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(acc), v_inv_hc));
    }
}

__attribute__((noinline))
static void run_hc_sigmoid_mix_batch_slice(uint32_t tid) {
    const hc_sigmoid_mix_job_t *hj = &g_ctx.hc_mix_job;
    uint32_t hs = hj->hs;
    uint32_t hc = hj->hc;
    uint32_t hc_hs = hc * hs;
    uint32_t batch = hj->batch;
    uint32_t nv = hs >> 5;
    uint32_t nt = g_ctx.n_threads;

    HVX_Vector v_inv_hc = hvx_splat_f32(hj->inv_hc);
    uint32_t aligned = (((uintptr_t)hj->up_buf | (uintptr_t)hj->hc_norm_buf | (uintptr_t)hj->mixed_out) & 127u) == 0u
        && (hs & 31u) == 0u;

    if (hc == 4u && aligned && batch >= nt) {
        uint32_t chunk_t = (batch + nt - 1u) / nt;
        uint32_t t0 = tid * chunk_t;
        uint32_t t1 = t0 + chunk_t;
        if (t0 >= batch) return;
        if (t1 > batch) t1 = batch;
        uint32_t stream_b = hs * 4u;
        uint32_t full_b = hc_hs * 4u;

        if (full_b <= 32640u) {
            l2fetch_1d(hj->up_buf + (size_t)t0 * hc_hs, full_b);
            l2fetch_1d(hj->hc_norm_buf + (size_t)t0 * hc_hs, full_b);
        } else {
            const float *up0 = hj->up_buf + (size_t)t0 * hc_hs;
            const float *hn0 = hj->hc_norm_buf + (size_t)t0 * hc_hs;
            l2fetch_1d(up0 + (size_t)0u * hs, stream_b);
            l2fetch_1d(up0 + (size_t)1u * hs, stream_b);
            l2fetch_1d(up0 + (size_t)2u * hs, stream_b);
            l2fetch_1d(up0 + (size_t)3u * hs, stream_b);
            l2fetch_1d(hn0 + (size_t)0u * hs, stream_b);
            l2fetch_1d(hn0 + (size_t)1u * hs, stream_b);
            l2fetch_1d(hn0 + (size_t)2u * hs, stream_b);
            l2fetch_1d(hn0 + (size_t)3u * hs, stream_b);
        }

        for (uint32_t t = t0; t < t1; t++) {
            const float *up_t = hj->up_buf + (size_t)t * hc_hs;
            const float *hn_t = hj->hc_norm_buf + (size_t)t * hc_hs;
            const HVX_Vector *up_0 = (const HVX_Vector *)(up_t + (size_t)0u * hs);
            const HVX_Vector *up_1 = (const HVX_Vector *)(up_t + (size_t)1u * hs);
            const HVX_Vector *up_2 = (const HVX_Vector *)(up_t + (size_t)2u * hs);
            const HVX_Vector *up_3 = (const HVX_Vector *)(up_t + (size_t)3u * hs);
            const HVX_Vector *hn_0 = (const HVX_Vector *)(hn_t + (size_t)0u * hs);
            const HVX_Vector *hn_1 = (const HVX_Vector *)(hn_t + (size_t)1u * hs);
            const HVX_Vector *hn_2 = (const HVX_Vector *)(hn_t + (size_t)2u * hs);
            const HVX_Vector *hn_3 = (const HVX_Vector *)(hn_t + (size_t)3u * hs);
            HVX_Vector *mv = (HVX_Vector *)(hj->mixed_out + (size_t)t * hs);

            if (t + 1u < t1) {
                const float *up_n = up_t + hc_hs;
                const float *hn_n = hn_t + hc_hs;
                if (full_b <= 32640u) {
                    l2fetch_1d(up_n, full_b);
                    l2fetch_1d(hn_n, full_b);
                } else {
                    l2fetch_1d(up_n + (size_t)0u * hs, stream_b);
                    l2fetch_1d(up_n + (size_t)1u * hs, stream_b);
                    l2fetch_1d(up_n + (size_t)2u * hs, stream_b);
                    l2fetch_1d(up_n + (size_t)3u * hs, stream_b);
                    l2fetch_1d(hn_n + (size_t)0u * hs, stream_b);
                    l2fetch_1d(hn_n + (size_t)1u * hs, stream_b);
                    l2fetch_1d(hn_n + (size_t)2u * hs, stream_b);
                    l2fetch_1d(hn_n + (size_t)3u * hs, stream_b);
                }
            }

            for (uint32_t v = 0u; v < nv; v++) {
                HVX_Vector acc = Q6_V_vzero();
                acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(hvx_sigmoid_fast(up_0[v]), hn_0[v]));
                acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(hvx_sigmoid_fast(up_1[v]), hn_1[v]));
                acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(hvx_sigmoid_fast(up_2[v]), hn_2[v]));
                acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(hvx_sigmoid_fast(up_3[v]), hn_3[v]));
                mv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(acc), v_inv_hc));
            }
        }
        return;
    }

    uint32_t total = batch * nv;
    uint32_t chunk = (total + nt - 1u) / nt;
    uint32_t idx0 = tid * chunk;
    uint32_t idx1 = idx0 + chunk;
    if (idx0 >= total) return;
    if (idx1 > total) idx1 = total;

    HVX_Vector v_zero = Q6_V_vzero();
    uint32_t t = idx0 / nv;
    uint32_t v = idx0 - t * nv;
    uint32_t idx = idx0;

    while (idx < idx1) {
        uint32_t rem_t = nv - v;
        uint32_t rem = idx1 - idx;
        uint32_t run = (rem_t < rem) ? rem_t : rem;
        const float *up_t = hj->up_buf + (size_t)t * hc_hs;
        const float *hn_t = hj->hc_norm_buf + (size_t)t * hc_hs;
        HVX_Vector *mv = (HVX_Vector *)(hj->mixed_out + (size_t)t * hs);
        if (hc == 4u && aligned) {
            const HVX_Vector *up_0 = (const HVX_Vector *)(up_t + (size_t)0u * hs);
            const HVX_Vector *up_1 = (const HVX_Vector *)(up_t + (size_t)1u * hs);
            const HVX_Vector *up_2 = (const HVX_Vector *)(up_t + (size_t)2u * hs);
            const HVX_Vector *up_3 = (const HVX_Vector *)(up_t + (size_t)3u * hs);
            const HVX_Vector *hn_0 = (const HVX_Vector *)(hn_t + (size_t)0u * hs);
            const HVX_Vector *hn_1 = (const HVX_Vector *)(hn_t + (size_t)1u * hs);
            const HVX_Vector *hn_2 = (const HVX_Vector *)(hn_t + (size_t)2u * hs);
            const HVX_Vector *hn_3 = (const HVX_Vector *)(hn_t + (size_t)3u * hs);
            for (uint32_t k = 0u; k < run; k++) {
                uint32_t vv = v + k;
                HVX_Vector acc = v_zero;
                acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(hvx_sigmoid_fast(up_0[vv]), hn_0[vv]));
                acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(hvx_sigmoid_fast(up_1[vv]), hn_1[vv]));
                acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(hvx_sigmoid_fast(up_2[vv]), hn_2[vv]));
                acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(hvx_sigmoid_fast(up_3[vv]), hn_3[vv]));
                mv[vv] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(acc), v_inv_hc));
            }
        } else {
            for (uint32_t k = 0u; k < run; k++) {
                uint32_t vv = v + k;
                HVX_Vector acc = v_zero;
                for (uint32_t s = 0u; s < hc; s++) {
                    const HVX_Vector *up_s = (const HVX_Vector *)(up_t + (size_t)s * hs);
                    const HVX_Vector *hn_s = (const HVX_Vector *)(hn_t + (size_t)s * hs);
                    HVX_Vector sg = hvx_sigmoid_fast(up_s[vv]);
                    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(sg, hn_s[vv]));
                }
                mv[vv] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(acc), v_inv_hc));
            }
        }
        idx += run;
        v += run;
        if (v == nv) { v = 0u; t++; }
    }
}

static __attribute__((always_inline)) inline HVX_Vector hvx_deal_add_w(HVX_Vector hi, HVX_Vector lo) {
    HVX_VectorPair p = Q6_W_vdeal_VVR(hi, lo, -4);
    return Q6_Vw_vadd_VwVw(Q6_V_lo_W(p), Q6_V_hi_W(p));
}

static __attribute__((always_inline)) inline HVX_Vector hvx_q4_dot8_unpacked_raw(
    HVX_Vector v_lo, HVX_Vector v_hi, HVX_Vector x_lo, HVX_Vector x_hi
) {
    return Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(v_lo, x_lo), v_hi, x_hi);
}

static __attribute__((always_inline)) inline HVX_Vector hvx_q4_dot8_raw(
    HVX_Vector packed, HVX_Vector x_lo, HVX_Vector x_hi, HVX_Vector v_0f
) {
    HVX_Vector v_lo = Q6_V_vand_VV(packed, v_0f);
    HVX_Vector v_hi = Q6_Vub_vlsr_VubR(packed, 4);
    return hvx_q4_dot8_unpacked_raw(v_lo, v_hi, x_lo, x_hi);
}

static __attribute__((always_inline)) inline HVX_Vector hvx_pack32_dots_raw(
    HVX_Vector d0, HVX_Vector d1, HVX_Vector d2, HVX_Vector d3
) {
    HVX_Vector s0 = hvx_deal_add_w(d1, d0);
    HVX_Vector s1 = hvx_deal_add_w(d3, d2);
    return hvx_deal_add_w(s1, s0);
}

static __attribute__((always_inline)) inline void hvx_reduce2_qf32_store(
    HVX_Vector a0, HVX_Vector a1, float *out0, float *out1
) {
    HVX_VectorPair p = Q6_W_vdeal_VVR(a1, a0, -64);
    HVX_Vector s = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 32));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 16));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 8));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 4));
    HVX_Vector sf = Q6_Vsf_equals_Vqf32(s);
    union { int32_t i; float f; } o0, o1;
    o0.i = Q6_R_vextract_VR(sf, 0);
    o1.i = Q6_R_vextract_VR(sf, 64);
    *out0 = o0.f;
    *out1 = o1.f;
}
