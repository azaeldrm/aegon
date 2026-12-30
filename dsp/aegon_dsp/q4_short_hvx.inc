#ifndef AEGON_Q4_SHORT_HVX_INC
#define AEGON_Q4_SHORT_HVX_INC

static uint32_t g_q4_short_fast = 1u;

#ifdef __hexagon__
#define Q4S_BARRIER_PTR(p) __asm__ volatile("" : "+r"(p))
#define Q4S_NO_UNROLL _Pragma("clang loop unroll(disable)")
#else
#define Q4S_BARRIER_PTR(p) do { (void)(p); } while (0)
#define Q4S_NO_UNROLL
#endif

typedef struct {
    const HVX_Vector *x_lo;
    const HVX_Vector *x_hi;
    const HVX_Vector *x_sc;
    const HVX_Vector *x_sum;
} q4s_act_t;

static __attribute__((always_inline)) inline HVX_Vector q4s_rep16_x8(HVX_Vector v, HVX_Vector v_zero) {
    HVX_Vector m16 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 112);
    HVX_Vector a = Q6_V_vand_VV(v, m16);
    HVX_Vector a2 = Q6_V_vor_VV(a, Q6_V_vror_VR(a, 112));
    HVX_Vector a4 = Q6_V_vor_VV(a2, Q6_V_vror_VR(a2, 96));
    return Q6_V_vor_VV(a4, Q6_V_vror_VR(a4, 64));
}

static __attribute__((always_inline)) inline HVX_Vector q4s_rep32_x4(HVX_Vector v, HVX_Vector v_zero) {
    HVX_Vector m32 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 96);
    HVX_Vector a = Q6_V_vand_VV(v, m32);
    HVX_Vector a2 = Q6_V_vor_VV(a, Q6_V_vror_VR(a, 96));
    return Q6_V_vor_VV(a2, Q6_V_vror_VR(a2, 64));
}

static __attribute__((always_inline)) inline HVX_Vector q4s_rep64_x2(HVX_Vector v, HVX_Vector v_zero) {
    HVX_Vector m64 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 64);
    HVX_Vector a = Q6_V_vand_VV(v, m64);
    return Q6_V_vor_VV(a, Q6_V_vror_VR(a, 64));
}

static __attribute__((always_inline)) inline HVX_Vector q4s_fold64(HVX_Vector a0, HVX_Vector a1) {
    HVX_VectorPair p = Q6_W_vdeal_VVR(a1, a0, -64);
    return Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
}

static __attribute__((always_inline)) inline HVX_Vector q4s_fold32(HVX_Vector s01, HVX_Vector s23) {
    HVX_VectorPair p = Q6_W_vdeal_VVR(s23, s01, -32);
    return Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
}

static __attribute__((always_inline)) inline HVX_Vector q4s_fold64_32(
    HVX_Vector a0, HVX_Vector a1, HVX_Vector a2, HVX_Vector a3
) {
    return q4s_fold32(q4s_fold64(a0, a1), q4s_fold64(a2, a3));
}

static __attribute__((always_inline)) inline HVX_Vector q4s_fold16(HVX_Vector q0, HVX_Vector q1) {
    HVX_VectorPair p = Q6_W_vdeal_VVR(q1, q0, -16);
    return Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
}

static __attribute__((always_inline)) inline HVX_Vector q4s_fold8(HVX_Vector o0, HVX_Vector o1) {
    HVX_VectorPair p = Q6_W_vdeal_VVR(o1, o0, -8);
    return Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
}

static __attribute__((always_inline)) inline HVX_Vector q4s_fold4_sf(HVX_Vector h0, HVX_Vector h1) {
    HVX_VectorPair p = Q6_W_vdeal_VVR(h1, h0, -4);
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
}

static __attribute__((always_inline)) inline void q4s_reduce2_store(
    HVX_Vector s01, float *dst, uint32_t count
) {
    HVX_Vector s = Q6_Vqf32_vadd_Vqf32Vqf32(s01, Q6_V_vror_VR(s01, 32));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 16));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 8));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 4));
    HVX_Vector sf = Q6_Vsf_equals_Vqf32(s);
    for (uint32_t i = 0; i < count; i++) {
        union { int32_t i; float f; } u;
        u.i = Q6_R_vextract_VR(sf, (int32_t)(i << 6));
        dst[i] = u.f;
    }
}

static __attribute__((always_inline)) inline void q4s_reduce4_store(
    HVX_Vector q, float *dst, uint32_t count
) {
    HVX_Vector s = Q6_Vqf32_vadd_Vqf32Vqf32(q, Q6_V_vror_VR(q, 16));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 8));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 4));
    HVX_Vector sf = Q6_Vsf_equals_Vqf32(s);
    for (uint32_t i = 0; i < count; i++) {
        union { int32_t i; float f; } u;
        u.i = Q6_R_vextract_VR(sf, (int32_t)(i << 5));
        dst[i] = u.f;
    }
}

static __attribute__((always_inline)) inline void q4s_reduce8_store(
    HVX_Vector o, float *dst, uint32_t count
) {
    HVX_Vector s = Q6_Vqf32_vadd_Vqf32Vqf32(o, Q6_V_vror_VR(o, 8));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 4));
    HVX_Vector sf = Q6_Vsf_equals_Vqf32(s);
    for (uint32_t i = 0; i < count; i++) {
        union { int32_t i; float f; } u;
        u.i = Q6_R_vextract_VR(sf, (int32_t)(i << 4));
        dst[i] = u.f;
    }
}

static __attribute__((always_inline)) inline HVX_Vector q4s_cols256_pack8(
    const HVX_Vector * __restrict qv,
    const uint16_t * __restrict sc_ptr,
    HVX_Vector x_lo0, HVX_Vector x_hi0,
    HVX_Vector v_xsum_rep4, HVX_Vector v_xsc_rep8,
    HVX_Vector v_0f
) {
    HVX_Vector d0 = hvx_q4_dot8_raw(qv[0], x_lo0, x_hi0, v_0f);
    HVX_Vector d1 = hvx_q4_dot8_raw(qv[1], x_lo0, x_hi0, v_0f);
    HVX_Vector d2 = hvx_q4_dot8_raw(qv[2], x_lo0, x_hi0, v_0f);
    HVX_Vector d3 = hvx_q4_dot8_raw(qv[3], x_lo0, x_hi0, v_0f);
    HVX_Vector dots_03 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d0, d1, d2, d3), v_xsum_rep4);

    HVX_Vector d4 = hvx_q4_dot8_raw(qv[4], x_lo0, x_hi0, v_0f);
    HVX_Vector d5 = hvx_q4_dot8_raw(qv[5], x_lo0, x_hi0, v_0f);
    HVX_Vector d6 = hvx_q4_dot8_raw(qv[6], x_lo0, x_hi0, v_0f);
    HVX_Vector d7 = hvx_q4_dot8_raw(qv[7], x_lo0, x_hi0, v_0f);
    HVX_Vector dots_47 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d4, d5, d6, d7), v_xsum_rep4);

    HVX_VectorPair eo = Q6_W_vdeal_VVR(dots_47, dots_03, -4);
    HVX_Vector ws8 = hvx_load_unaligned(sc_ptr);
    HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(ws8, v_xsc_rep8);

    return Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))),
        Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc)))
    );
}

static __attribute__((always_inline)) inline void q4s_gemv_256_impl(
    const uint8_t * __restrict qs_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t r0, uint32_t r1,
    uint32_t do_prefetch,
    uint32_t allow_tail_unaligned,
    HVX_Vector v_tail_mask
) {
    const HVX_Vector * __restrict qv = (const HVX_Vector *)qs_all;
    HVX_Vector x_lo0  = ((const HVX_Vector *)g_ctx.x_lo)[0];
    HVX_Vector x_hi0  = ((const HVX_Vector *)g_ctx.x_hi)[0];
    HVX_Vector x_sum0 = ((const HVX_Vector *)g_ctx.x_sum_x8)[0];
    HVX_Vector x_sc0  = ((const HVX_Vector *)g_ctx.x_sc_hf)[0];
    HVX_Vector v_0f   = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_xsum_rep4 = q4s_rep32_x4(x_sum0, v_zero);
    HVX_Vector v_xsc_rep8  = q4s_rep16_x8(x_sc0, v_zero);

    if (do_prefetch && r0 < r1) {
        uint32_t warm = (r1 - r0) < 64u ? (r1 - r0) : 64u;
        l2fetch_1d(qs_all + (size_t)r0 * 128u, warm << 7);
        l2fetch_1d(sc_all + (size_t)r0 * 8u, warm << 4);
    }

    uint32_t r = r0;
    for (; r + 32u <= r1; r += 32u) {
        if (do_prefetch && r + 64u < r1) {
            uint32_t pf = (r1 - (r + 64u)) < 32u ? (r1 - (r + 64u)) : 32u;
            l2fetch_1d(qs_all + (size_t)(r + 64u) * 128u, pf << 7);
            l2fetch_1d(sc_all + (size_t)(r + 64u) * 8u, pf << 4);
        }
        HVX_Vector o_buf[4];
        const HVX_Vector * __restrict qr = qv + r;
        const uint16_t * __restrict sr = sc_all + ((size_t)r << 3);
        Q4S_NO_UNROLL
        for (uint32_t j = 0; j < 4u; j++) {
            o_buf[j] = q4s_cols256_pack8(
                qr + (j << 3), sr + ((size_t)j << 6),
                x_lo0, x_hi0, v_xsum_rep4, v_xsc_rep8, v_0f
            );
        }
        hvx_store_unaligned(out + r, q4s_fold4_sf(q4s_fold8(o_buf[0], o_buf[1]), q4s_fold8(o_buf[2], o_buf[3])));
    }
    for (; r + 8u <= r1; r += 8u) {
        HVX_Vector o = q4s_cols256_pack8(qv + r, sc_all + ((size_t)r << 3), x_lo0, x_hi0, v_xsum_rep4, v_xsc_rep8, v_0f);
        q4s_reduce8_store(o, out + r, 8u);
    }
    if (allow_tail_unaligned) {
        for (; r < r1; r++) {
            HVX_Vector d0 = hvx_q4_dot8_raw(qv[r], x_lo0, x_hi0, v_0f);
            HVX_Vector dots_lo = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d0, v_zero, v_zero, v_zero), x_sum0);
            HVX_VectorPair eo = Q6_W_vdeal_VVR(v_zero, dots_lo, -4);
            HVX_Vector ws = Q6_V_vand_VV(hvx_load_unaligned(sc_all + ((size_t)r << 3)), v_tail_mask);
            HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(ws, x_sc0);
            HVX_Vector acc = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))),
                Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc)))
            );
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vror_VR(acc, 8));
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vror_VR(acc, 4));
            union { int32_t i; float f; } u;
            u.i = Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(acc), 0);
            out[r] = u.f;
        }
    }
}

__attribute__((noinline))
static void q4s_gemv_256_l2fetch(
    const uint8_t *qs_all, const uint16_t *sc_all, float *out,
    uint32_t r0, uint32_t r1, HVX_Vector v_tail_mask
) {
    q4s_gemv_256_impl(qs_all, sc_all, out, r0, r1, 1u, 1u, v_tail_mask);
}

__attribute__((noinline))
static void q4s_gemv_256_vtcm(
    const uint8_t *qs_sub, const uint16_t *sc_sub, float *out_sub,
    uint32_t n_rows, HVX_Vector v_tail_mask
) {
    q4s_gemv_256_impl(qs_sub, sc_sub, out_sub, 0u, n_rows, 0u, 1u, v_tail_mask);
}

static __attribute__((always_inline)) inline HVX_Vector q4s_cols512_pack4(
    const HVX_Vector * __restrict qv,
    const uint16_t * __restrict sc_ptr,
    HVX_Vector xl0, HVX_Vector xh0, HVX_Vector xl1, HVX_Vector xh1,
    HVX_Vector v_xsum_rep2, HVX_Vector v_xsc_rep4,
    HVX_Vector v_0f, HVX_Vector v_zero
) {
    HVX_Vector s0 = hvx_deal_add_w(hvx_q4_dot8_raw(qv[1], xl1, xh1, v_0f), hvx_q4_dot8_raw(qv[0], xl0, xh0, v_0f));
    HVX_Vector s1 = hvx_deal_add_w(hvx_q4_dot8_raw(qv[3], xl1, xh1, v_0f), hvx_q4_dot8_raw(qv[2], xl0, xh0, v_0f));
    HVX_Vector dots_01 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(s1, s0), v_xsum_rep2);

    HVX_Vector s2 = hvx_deal_add_w(hvx_q4_dot8_raw(qv[5], xl1, xh1, v_0f), hvx_q4_dot8_raw(qv[4], xl0, xh0, v_0f));
    HVX_Vector s3 = hvx_deal_add_w(hvx_q4_dot8_raw(qv[7], xl1, xh1, v_0f), hvx_q4_dot8_raw(qv[6], xl0, xh0, v_0f));
    HVX_Vector dots_23 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(s3, s2), v_xsum_rep2);

    HVX_VectorPair eo = Q6_W_vdeal_VVR(dots_23, dots_01, -4);
    HVX_Vector ws4 = hvx_load_unaligned(sc_ptr);
    HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(ws4, v_xsc_rep4);

    HVX_Vector q = Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))),
        Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc)))
    );
    q = Q6_Vqf32_vadd_Vqf32Vqf32(q, v_zero);
    q = Q6_Vqf32_vadd_Vqf32Vqf32(q, v_zero);
    return q;
}

static __attribute__((always_inline)) inline void q4s_gemv_512_impl(
    const uint8_t * __restrict qs_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t r0, uint32_t r1,
    uint32_t do_prefetch,
    uint32_t allow_tail_unaligned,
    HVX_Vector v_tail_mask
) {
    const HVX_Vector * __restrict qv = (const HVX_Vector *)qs_all;
    const HVX_Vector *x_lo_v = (const HVX_Vector *)g_ctx.x_lo;
    const HVX_Vector *x_hi_v = (const HVX_Vector *)g_ctx.x_hi;
    HVX_Vector xl0 = x_lo_v[0], xh0 = x_hi_v[0];
    HVX_Vector xl1 = x_lo_v[1], xh1 = x_hi_v[1];
    HVX_Vector x_sum0 = ((const HVX_Vector *)g_ctx.x_sum_x8)[0];
    HVX_Vector x_sc0  = ((const HVX_Vector *)g_ctx.x_sc_hf)[0];
    HVX_Vector v_0f   = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_xsum_rep2 = q4s_rep64_x2(x_sum0, v_zero);
    HVX_Vector v_xsc_rep4  = q4s_rep32_x4(x_sc0, v_zero);

    if (do_prefetch && r0 < r1) {
        uint32_t warm = (r1 - r0) < 32u ? (r1 - r0) : 32u;
        l2fetch_1d(qs_all + (size_t)r0 * 256u, warm << 8);
        l2fetch_1d(sc_all + (size_t)r0 * 16u, warm << 5);
    }

    uint32_t r = r0;
    for (; r + 32u <= r1; r += 32u) {
        if (do_prefetch && r + 32u < r1) {
            uint32_t pf = (r1 - (r + 32u)) < 32u ? (r1 - (r + 32u)) : 32u;
            l2fetch_1d(qs_all + (size_t)(r + 32u) * 256u, pf << 8);
            l2fetch_1d(sc_all + (size_t)(r + 32u) * 16u, pf << 5);
        }
        HVX_Vector q_buf[8];
        const HVX_Vector * __restrict qr = qv + ((size_t)r << 1);
        const uint16_t * __restrict sr = sc_all + ((size_t)r << 4);
        Q4S_NO_UNROLL
        for (uint32_t j = 0; j < 8u; j++) {
            q_buf[j] = q4s_cols512_pack4(
                qr + (j << 3), sr + ((size_t)j << 6),
                xl0, xh0, xl1, xh1, v_xsum_rep2, v_xsc_rep4, v_0f, v_zero
            );
        }
        HVX_Vector o0 = q4s_fold16(q_buf[0], q_buf[1]);
        HVX_Vector o1 = q4s_fold16(q_buf[2], q_buf[3]);
        HVX_Vector o2 = q4s_fold16(q_buf[4], q_buf[5]);
        HVX_Vector o3 = q4s_fold16(q_buf[6], q_buf[7]);
        hvx_store_unaligned(out + r, q4s_fold4_sf(q4s_fold8(o0, o1), q4s_fold8(o2, o3)));
    }
    for (; r + 4u <= r1; r += 4u) {
        HVX_Vector q = q4s_cols512_pack4(
            qv + ((size_t)r << 1), sc_all + ((size_t)r << 4),
            xl0, xh0, xl1, xh1, v_xsum_rep2, v_xsc_rep4, v_0f, v_zero
        );
        q4s_reduce4_store(q, out + r, 4u);
    }
    if (allow_tail_unaligned) {
        for (; r < r1; r++) {
            HVX_Vector ws = Q6_V_vand_VV(hvx_load_unaligned(sc_all + ((size_t)r << 4)), v_tail_mask);
            HVX_Vector a = hvx_accum_tail2_first_aligned(qv + ((size_t)r << 1), ws, x_lo_v, x_hi_v, x_sum0, x_sc0, v_0f, v_zero);
            out[r] = hvx_reduce_qf32_scalar(a);
        }
    }
}

__attribute__((noinline))
static void q4s_gemv_512_l2fetch(
    const uint8_t *qs_all, const uint16_t *sc_all, float *out,
    uint32_t r0, uint32_t r1, HVX_Vector v_tail_mask
) {
    q4s_gemv_512_impl(qs_all, sc_all, out, r0, r1, 1u, 1u, v_tail_mask);
}

__attribute__((noinline))
static void q4s_gemv_512_vtcm(
    const uint8_t *qs_sub, const uint16_t *sc_sub, float *out_sub,
    uint32_t n_rows, HVX_Vector v_tail_mask
) {
    q4s_gemv_512_impl(qs_sub, sc_sub, out_sub, 0u, n_rows, 0u, 1u, v_tail_mask);
}

static __attribute__((always_inline)) inline HVX_Vector q4s_cols1024_pack2(
    const HVX_Vector * __restrict qv,
    const uint16_t * __restrict sc_ptr,
    const q4s_act_t * __restrict act,
    HVX_Vector v_xsc_rep2, HVX_Vector x_sum0,
    HVX_Vector v_0f, HVX_Vector v_zero
) {
    Q4S_BARRIER_PTR(act);
    HVX_Vector s0_0, s0_1, s1_0, s1_1;
    {
        HVX_Vector xl = act->x_lo[0], xh = act->x_hi[0];
        s0_0 = hvx_q4_dot8_raw(qv[0], xl, xh, v_0f);
        s0_1 = hvx_q4_dot8_raw(qv[4], xl, xh, v_0f);
    }
    {
        HVX_Vector xl = act->x_lo[1], xh = act->x_hi[1];
        s0_0 = hvx_deal_add_w(hvx_q4_dot8_raw(qv[1], xl, xh, v_0f), s0_0);
        s0_1 = hvx_deal_add_w(hvx_q4_dot8_raw(qv[5], xl, xh, v_0f), s0_1);
    }
    {
        HVX_Vector xl = act->x_lo[2], xh = act->x_hi[2];
        s1_0 = hvx_q4_dot8_raw(qv[2], xl, xh, v_0f);
        s1_1 = hvx_q4_dot8_raw(qv[6], xl, xh, v_0f);
    }
    HVX_Vector dots_0, dots_1;
    {
        HVX_Vector xl = act->x_lo[3], xh = act->x_hi[3];
        s1_0 = hvx_deal_add_w(hvx_q4_dot8_raw(qv[3], xl, xh, v_0f), s1_0);
        dots_0 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(s1_0, s0_0), x_sum0);
        s1_1 = hvx_deal_add_w(hvx_q4_dot8_raw(qv[7], xl, xh, v_0f), s1_1);
        dots_1 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(s1_1, s0_1), x_sum0);
    }

    HVX_VectorPair eo = Q6_W_vdeal_VVR(dots_1, dots_0, -4);
    HVX_Vector ws2 = hvx_load_unaligned(sc_ptr);
    HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(ws2, v_xsc_rep2);

    HVX_Vector s01 = Q6_Vqf32_vadd_Vqf32Vqf32(
        v_zero,
        Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc)))
    );
    s01 = Q6_Vqf32_vadd_Vqf32Vqf32(
        s01,
        Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc)))
    );
    return Q6_Vqf32_vadd_Vqf32Vqf32(s01, v_zero);
}

static __attribute__((always_inline)) inline void q4s_gemv_1024_impl(
    const uint8_t * __restrict qs_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t r0, uint32_t r1,
    uint32_t do_prefetch,
    HVX_Vector v_tail_mask
) {
    const HVX_Vector * __restrict qv = (const HVX_Vector *)qs_all;
    q4s_act_t act = {
        (const HVX_Vector *)g_ctx.x_lo,
        (const HVX_Vector *)g_ctx.x_hi,
        (const HVX_Vector *)g_ctx.x_sc_hf,
        (const HVX_Vector *)g_ctx.x_sum_x8
    };
    HVX_Vector v_0f   = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector x_sum0 = act.x_sum[0];
    HVX_Vector x_sc0  = act.x_sc[0];
    HVX_Vector v_xsc_rep2 = q4s_rep64_x2(x_sc0, v_zero);

    if (do_prefetch && r0 < r1) {
        uint32_t warm = (r1 - r0) < 32u ? (r1 - r0) : 32u;
        l2fetch_1d(qs_all + (size_t)r0 * 512u, warm << 9);
        l2fetch_1d(sc_all + (size_t)r0 * 32u, warm << 6);
    }

    uint32_t r = r0;
    for (; r + 32u <= r1; r += 32u) {
        if (do_prefetch && r + 32u < r1) {
            uint32_t pf = (r1 - (r + 32u)) < 32u ? (r1 - (r + 32u)) : 32u;
            l2fetch_1d(qs_all + (size_t)(r + 32u) * 512u, pf << 9);
            l2fetch_1d(sc_all + (size_t)(r + 32u) * 32u, pf << 6);
        }
        HVX_Vector s_buf[16];
        const HVX_Vector * __restrict qr = qv + ((size_t)r << 2);
        const uint16_t * __restrict sr = sc_all + ((size_t)r << 5);
        Q4S_NO_UNROLL
        for (uint32_t j = 0; j < 16u; j++) {
            s_buf[j] = q4s_cols1024_pack2(qr + (j << 3), sr + ((size_t)j << 6), &act, v_xsc_rep2, x_sum0, v_0f, v_zero);
        }
        HVX_Vector o0 = q4s_fold16(q4s_fold32(s_buf[ 0], s_buf[ 1]), q4s_fold32(s_buf[ 2], s_buf[ 3]));
        HVX_Vector o1 = q4s_fold16(q4s_fold32(s_buf[ 4], s_buf[ 5]), q4s_fold32(s_buf[ 6], s_buf[ 7]));
        HVX_Vector o2 = q4s_fold16(q4s_fold32(s_buf[ 8], s_buf[ 9]), q4s_fold32(s_buf[10], s_buf[11]));
        HVX_Vector o3 = q4s_fold16(q4s_fold32(s_buf[12], s_buf[13]), q4s_fold32(s_buf[14], s_buf[15]));
        hvx_store_unaligned(out + r, q4s_fold4_sf(q4s_fold8(o0, o1), q4s_fold8(o2, o3)));
    }
    for (; r + 2u <= r1; r += 2u) {
        HVX_Vector s = q4s_cols1024_pack2(qv + ((size_t)r << 2), sc_all + ((size_t)r << 5), &act, v_xsc_rep2, x_sum0, v_0f, v_zero);
        q4s_reduce2_store(s, out + r, 2u);
    }
    if (r < r1) {
        HVX_Vector ws = Q6_V_vand_VV(hvx_load_unaligned(sc_all + ((size_t)r << 5)), v_tail_mask);
        HVX_Vector a = hvx_accum_tail4_aligned(v_zero, qv + ((size_t)r << 2), ws, act.x_lo, act.x_hi, x_sum0, x_sc0, v_0f, v_zero);
        out[r] = hvx_reduce_qf32_scalar(a);
    }
}

__attribute__((noinline))
static void q4s_gemv_1024_l2fetch(
    const uint8_t *qs_all, const uint16_t *sc_all, float *out,
    uint32_t r0, uint32_t r1, HVX_Vector v_tail_mask
) {
    q4s_gemv_1024_impl(qs_all, sc_all, out, r0, r1, 1u, v_tail_mask);
}

__attribute__((noinline))
static void q4s_gemv_1024_vtcm(
    const uint8_t *qs_sub, const uint16_t *sc_sub, float *out_sub,
    uint32_t n_rows, HVX_Vector v_tail_mask
) {
    q4s_gemv_1024_impl(qs_sub, sc_sub, out_sub, 0u, n_rows, 0u, v_tail_mask);
}

static __attribute__((always_inline)) inline HVX_Vector q4s_cols2048_4rows(
    const HVX_Vector * __restrict qv,
    const HVX_Vector * __restrict scv,
    const q4s_act_t * __restrict act,
    HVX_Vector v_0f, HVX_Vector v_zero
) {
    Q4S_BARRIER_PTR(act);
    HVX_Vector dl0, dl1, dl2, dl3;
    {
        HVX_Vector s0, s1, s2, s3;
        {
            HVX_Vector xl = act->x_lo[0], xh = act->x_hi[0];
            s0 = hvx_q4_dot8_raw(qv[ 0], xl, xh, v_0f);
            s1 = hvx_q4_dot8_raw(qv[ 8], xl, xh, v_0f);
            s2 = hvx_q4_dot8_raw(qv[16], xl, xh, v_0f);
            s3 = hvx_q4_dot8_raw(qv[24], xl, xh, v_0f);
        }
        {
            HVX_Vector xl = act->x_lo[1], xh = act->x_hi[1];
            s0 = hvx_deal_add_w(hvx_q4_dot8_raw(qv[ 1], xl, xh, v_0f), s0);
            s1 = hvx_deal_add_w(hvx_q4_dot8_raw(qv[ 9], xl, xh, v_0f), s1);
            s2 = hvx_deal_add_w(hvx_q4_dot8_raw(qv[17], xl, xh, v_0f), s2);
            s3 = hvx_deal_add_w(hvx_q4_dot8_raw(qv[25], xl, xh, v_0f), s3);
        }
        HVX_Vector t0, t1, t2, t3;
        {
            HVX_Vector xl = act->x_lo[2], xh = act->x_hi[2];
            t0 = hvx_q4_dot8_raw(qv[ 2], xl, xh, v_0f);
            t1 = hvx_q4_dot8_raw(qv[10], xl, xh, v_0f);
            t2 = hvx_q4_dot8_raw(qv[18], xl, xh, v_0f);
            t3 = hvx_q4_dot8_raw(qv[26], xl, xh, v_0f);
        }
        {
            HVX_Vector xl = act->x_lo[3], xh = act->x_hi[3];
            HVX_Vector x_sum0 = act->x_sum[0];
            dl0 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_raw(qv[ 3], xl, xh, v_0f), t0), s0), x_sum0);
            dl1 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_raw(qv[11], xl, xh, v_0f), t1), s1), x_sum0);
            dl2 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_raw(qv[19], xl, xh, v_0f), t2), s2), x_sum0);
            dl3 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_raw(qv[27], xl, xh, v_0f), t3), s3), x_sum0);
        }
    }
    Q4S_BARRIER_PTR(act);
    HVX_Vector a0, a1, a2, a3;
    {
        HVX_Vector s0, s1, s2, s3;
        {
            HVX_Vector xl = act->x_lo[4], xh = act->x_hi[4];
            s0 = hvx_q4_dot8_raw(qv[ 4], xl, xh, v_0f);
            s1 = hvx_q4_dot8_raw(qv[12], xl, xh, v_0f);
            s2 = hvx_q4_dot8_raw(qv[20], xl, xh, v_0f);
            s3 = hvx_q4_dot8_raw(qv[28], xl, xh, v_0f);
        }
        {
            HVX_Vector xl = act->x_lo[5], xh = act->x_hi[5];
            s0 = hvx_deal_add_w(hvx_q4_dot8_raw(qv[ 5], xl, xh, v_0f), s0);
            s1 = hvx_deal_add_w(hvx_q4_dot8_raw(qv[13], xl, xh, v_0f), s1);
            s2 = hvx_deal_add_w(hvx_q4_dot8_raw(qv[21], xl, xh, v_0f), s2);
            s3 = hvx_deal_add_w(hvx_q4_dot8_raw(qv[29], xl, xh, v_0f), s3);
        }
        HVX_Vector t0, t1, t2, t3;
        {
            HVX_Vector xl = act->x_lo[6], xh = act->x_hi[6];
            t0 = hvx_q4_dot8_raw(qv[ 6], xl, xh, v_0f);
            t1 = hvx_q4_dot8_raw(qv[14], xl, xh, v_0f);
            t2 = hvx_q4_dot8_raw(qv[22], xl, xh, v_0f);
            t3 = hvx_q4_dot8_raw(qv[30], xl, xh, v_0f);
        }
        {
            HVX_Vector xl = act->x_lo[7], xh = act->x_hi[7];
            HVX_Vector x_sum1 = act->x_sum[1];
            HVX_Vector x_sc0  = act->x_sc[0];

            HVX_Vector dh0 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_raw(qv[ 7], xl, xh, v_0f), t0), s0), x_sum1);
            HVX_VectorPair eo0 = Q6_W_vdeal_VVR(dh0, dl0, -4);
            HVX_VectorPair sc0 = Q6_Wqf32_vmpy_VhfVhf(scv[0], x_sc0);
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_zero, Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_lo_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc0))));
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0,     Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_hi_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc0))));

            HVX_Vector dh1 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_raw(qv[15], xl, xh, v_0f), t1), s1), x_sum1);
            HVX_VectorPair eo1 = Q6_W_vdeal_VVR(dh1, dl1, -4);
            HVX_VectorPair sc1 = Q6_Wqf32_vmpy_VhfVhf(scv[1], x_sc0);
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_zero, Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_lo_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc1))));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1,     Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_hi_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc1))));

            HVX_Vector dh2 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_raw(qv[23], xl, xh, v_0f), t2), s2), x_sum1);
            HVX_VectorPair eo2 = Q6_W_vdeal_VVR(dh2, dl2, -4);
            HVX_VectorPair sc2 = Q6_Wqf32_vmpy_VhfVhf(scv[2], x_sc0);
            a2 = Q6_Vqf32_vadd_Vqf32Vqf32(v_zero, Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_lo_W(eo2)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc2))));
            a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2,     Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_hi_W(eo2)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc2))));

            HVX_Vector dh3 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_raw(qv[31], xl, xh, v_0f), t3), s3), x_sum1);
            HVX_VectorPair eo3 = Q6_W_vdeal_VVR(dh3, dl3, -4);
            HVX_VectorPair sc3 = Q6_Wqf32_vmpy_VhfVhf(scv[3], x_sc0);
            a3 = Q6_Vqf32_vadd_Vqf32Vqf32(v_zero, Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_lo_W(eo3)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc3))));
            a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3,     Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_hi_W(eo3)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc3))));
        }
    }
    return q4s_fold64_32(a0, a1, a2, a3);
}

static __attribute__((always_inline)) inline void q4s_gemv_2048_impl(
    const uint8_t * __restrict qs_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t r0, uint32_t r1,
    uint32_t do_prefetch
) {
    const HVX_Vector * __restrict qv  = (const HVX_Vector *)qs_all;
    const HVX_Vector * __restrict scv = (const HVX_Vector *)sc_all;
    q4s_act_t act = {
        (const HVX_Vector *)g_ctx.x_lo,
        (const HVX_Vector *)g_ctx.x_hi,
        (const HVX_Vector *)g_ctx.x_sc_hf,
        (const HVX_Vector *)g_ctx.x_sum_x8
    };
    HVX_Vector v_0f   = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    if (do_prefetch && r0 < r1) {
        uint32_t warm = (r1 - r0) < 16u ? (r1 - r0) : 16u;
        l2fetch_1d(qs_all + (size_t)r0 * 1024u, warm << 10);
        l2fetch_1d(sc_all + (size_t)r0 * 64u, warm << 7);
    }

    uint32_t r = r0;
    for (; r + 32u <= r1; r += 32u) {
        if (do_prefetch && r + 16u < r1) {
            uint32_t pf = (r1 - (r + 16u)) < 32u ? (r1 - (r + 16u)) : 32u;
            l2fetch_1d(qs_all + (size_t)(r + 16u) * 1024u, pf << 10);
            l2fetch_1d(sc_all + (size_t)(r + 16u) * 64u, pf << 7);
        }
        HVX_Vector q_buf[8];
        const HVX_Vector * __restrict qr = qv + ((size_t)r << 3);
        const HVX_Vector * __restrict sr = scv + (size_t)r;
        Q4S_NO_UNROLL
        for (uint32_t j = 0; j < 8u; j++) {
            q_buf[j] = q4s_cols2048_4rows(qr + (j << 5), sr + (j << 2), &act, v_0f, v_zero);
        }
        HVX_Vector o0 = q4s_fold16(q_buf[0], q_buf[1]);
        HVX_Vector o1 = q4s_fold16(q_buf[2], q_buf[3]);
        HVX_Vector o2 = q4s_fold16(q_buf[4], q_buf[5]);
        HVX_Vector o3 = q4s_fold16(q_buf[6], q_buf[7]);
        hvx_store_unaligned(out + r, q4s_fold4_sf(q4s_fold8(o0, o1), q4s_fold8(o2, o3)));
    }
    for (; r + 4u <= r1; r += 4u) {
        HVX_Vector q = q4s_cols2048_4rows(qv + ((size_t)r << 3), scv + (size_t)r, &act, v_0f, v_zero);
        q4s_reduce4_store(q, out + r, 4u);
    }
    for (; r < r1; r++) {
        HVX_Vector a = hvx_accum_sb64_aligned(
            v_zero, qv + ((size_t)r << 3), sc_all + ((size_t)r << 6),
            act.x_lo, act.x_hi, act.x_sum[0], act.x_sum[1], act.x_sc[0], v_0f
        );
        out[r] = hvx_reduce_qf32_scalar(a);
    }
}

__attribute__((noinline))
static void q4s_gemv_2048_l2fetch(
    const uint8_t *qs_all, const uint16_t *sc_all, float *out,
    uint32_t r0, uint32_t r1
) {
    q4s_gemv_2048_impl(qs_all, sc_all, out, r0, r1, 1u);
}

__attribute__((noinline))
static void q4s_gemv_2048_vtcm(
    const uint8_t *qs_sub, const uint16_t *sc_sub, float *out_sub,
    uint32_t n_rows
) {
    q4s_gemv_2048_impl(qs_sub, sc_sub, out_sub, 0u, n_rows, 0u);
}

static __attribute__((always_inline)) inline HVX_Vector q4s_cols_blk64_4rows(
    const HVX_Vector * __restrict qv,
    const HVX_Vector * __restrict scv,
    uint32_t n_blk64,
    const q4s_act_t * __restrict act,
    HVX_Vector v_0f, HVX_Vector v_zero
) {
    uint32_t qv_stride = n_blk64 << 3;
    const HVX_Vector * __restrict q0 = qv;
    const HVX_Vector * __restrict q1 = q0 + qv_stride;
    const HVX_Vector * __restrict q2 = q1 + qv_stride;
    const HVX_Vector * __restrict q3 = q2 + qv_stride;
    const HVX_Vector * __restrict s0 = scv;
    const HVX_Vector * __restrict s1 = s0 + n_blk64;
    const HVX_Vector * __restrict s2 = s1 + n_blk64;
    const HVX_Vector * __restrict s3 = s2 + n_blk64;
    HVX_Vector a0 = v_zero, a1 = v_zero, a2 = v_zero, a3 = v_zero;
    for (uint32_t sb = 0u; sb < n_blk64; sb++) {
        uint32_t b = sb << 3;
        Q4S_BARRIER_PTR(act);
        HVX_Vector dl0, dl1, dl2, dl3;
        {
            HVX_Vector t0, t1, t2, t3;
            {
                HVX_Vector xl = act->x_lo[b + 0u], xh = act->x_hi[b + 0u];
                t0 = hvx_q4_dot8_raw(q0[b + 0u], xl, xh, v_0f);
                t1 = hvx_q4_dot8_raw(q1[b + 0u], xl, xh, v_0f);
                t2 = hvx_q4_dot8_raw(q2[b + 0u], xl, xh, v_0f);
                t3 = hvx_q4_dot8_raw(q3[b + 0u], xl, xh, v_0f);
            }
            {
                HVX_Vector xl = act->x_lo[b + 1u], xh = act->x_hi[b + 1u];
                t0 = hvx_deal_add_w(hvx_q4_dot8_raw(q0[b + 1u], xl, xh, v_0f), t0);
                t1 = hvx_deal_add_w(hvx_q4_dot8_raw(q1[b + 1u], xl, xh, v_0f), t1);
                t2 = hvx_deal_add_w(hvx_q4_dot8_raw(q2[b + 1u], xl, xh, v_0f), t2);
                t3 = hvx_deal_add_w(hvx_q4_dot8_raw(q3[b + 1u], xl, xh, v_0f), t3);
            }
            HVX_Vector u0, u1, u2, u3;
            {
                HVX_Vector xl = act->x_lo[b + 2u], xh = act->x_hi[b + 2u];
                u0 = hvx_q4_dot8_raw(q0[b + 2u], xl, xh, v_0f);
                u1 = hvx_q4_dot8_raw(q1[b + 2u], xl, xh, v_0f);
                u2 = hvx_q4_dot8_raw(q2[b + 2u], xl, xh, v_0f);
                u3 = hvx_q4_dot8_raw(q3[b + 2u], xl, xh, v_0f);
            }
            {
                HVX_Vector xl = act->x_lo[b + 3u], xh = act->x_hi[b + 3u];
                HVX_Vector xs = act->x_sum[sb * 2u];
                dl0 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_raw(q0[b + 3u], xl, xh, v_0f), u0), t0), xs);
                dl1 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_raw(q1[b + 3u], xl, xh, v_0f), u1), t1), xs);
                dl2 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_raw(q2[b + 3u], xl, xh, v_0f), u2), t2), xs);
                dl3 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_raw(q3[b + 3u], xl, xh, v_0f), u3), t3), xs);
            }
        }
        Q4S_BARRIER_PTR(act);
        {
            HVX_Vector t0, t1, t2, t3;
            {
                HVX_Vector xl = act->x_lo[b + 4u], xh = act->x_hi[b + 4u];
                t0 = hvx_q4_dot8_raw(q0[b + 4u], xl, xh, v_0f);
                t1 = hvx_q4_dot8_raw(q1[b + 4u], xl, xh, v_0f);
                t2 = hvx_q4_dot8_raw(q2[b + 4u], xl, xh, v_0f);
                t3 = hvx_q4_dot8_raw(q3[b + 4u], xl, xh, v_0f);
            }
            {
                HVX_Vector xl = act->x_lo[b + 5u], xh = act->x_hi[b + 5u];
                t0 = hvx_deal_add_w(hvx_q4_dot8_raw(q0[b + 5u], xl, xh, v_0f), t0);
                t1 = hvx_deal_add_w(hvx_q4_dot8_raw(q1[b + 5u], xl, xh, v_0f), t1);
                t2 = hvx_deal_add_w(hvx_q4_dot8_raw(q2[b + 5u], xl, xh, v_0f), t2);
                t3 = hvx_deal_add_w(hvx_q4_dot8_raw(q3[b + 5u], xl, xh, v_0f), t3);
            }
            HVX_Vector u0, u1, u2, u3;
            {
                HVX_Vector xl = act->x_lo[b + 6u], xh = act->x_hi[b + 6u];
                u0 = hvx_q4_dot8_raw(q0[b + 6u], xl, xh, v_0f);
                u1 = hvx_q4_dot8_raw(q1[b + 6u], xl, xh, v_0f);
                u2 = hvx_q4_dot8_raw(q2[b + 6u], xl, xh, v_0f);
                u3 = hvx_q4_dot8_raw(q3[b + 6u], xl, xh, v_0f);
            }
            {
                HVX_Vector xl = act->x_lo[b + 7u], xh = act->x_hi[b + 7u];
                HVX_Vector xs = act->x_sum[sb * 2u + 1u];
                HVX_Vector xsc = act->x_sc[sb];

                HVX_Vector dh0 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_raw(q0[b + 7u], xl, xh, v_0f), u0), t0), xs);
                HVX_VectorPair eo0 = Q6_W_vdeal_VVR(dh0, dl0, -4);
                HVX_VectorPair sc0 = Q6_Wqf32_vmpy_VhfVhf(s0[sb], xsc);
                a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_lo_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc0))));
                a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_hi_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc0))));

                HVX_Vector dh1 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_raw(q1[b + 7u], xl, xh, v_0f), u1), t1), xs);
                HVX_VectorPair eo1 = Q6_W_vdeal_VVR(dh1, dl1, -4);
                HVX_VectorPair sc1 = Q6_Wqf32_vmpy_VhfVhf(s1[sb], xsc);
                a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_lo_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc1))));
                a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_hi_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc1))));

                HVX_Vector dh2 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_raw(q2[b + 7u], xl, xh, v_0f), u2), t2), xs);
                HVX_VectorPair eo2 = Q6_W_vdeal_VVR(dh2, dl2, -4);
                HVX_VectorPair sc2 = Q6_Wqf32_vmpy_VhfVhf(s2[sb], xsc);
                a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_lo_W(eo2)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc2))));
                a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_hi_W(eo2)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc2))));

                HVX_Vector dh3 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_raw(q3[b + 7u], xl, xh, v_0f), u3), t3), xs);
                HVX_VectorPair eo3 = Q6_W_vdeal_VVR(dh3, dl3, -4);
                HVX_VectorPair sc3 = Q6_Wqf32_vmpy_VhfVhf(s3[sb], xsc);
                a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_lo_W(eo3)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc3))));
                a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_hi_W(eo3)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc3))));
            }
        }
    }
    return q4s_fold64_32(a0, a1, a2, a3);
}

__attribute__((noinline, unused))
static void q4s_gemv_blk64_vtcm(
    const uint8_t *qs_sub, const uint16_t *sc_sub, float *out_sub,
    uint32_t n_rows, uint32_t n_blk64
) {
    const HVX_Vector * __restrict qv  = (const HVX_Vector *)qs_sub;
    const HVX_Vector * __restrict scv = (const HVX_Vector *)sc_sub;
    uint32_t qv_stride = n_blk64 << 3;
    uint32_t n_groups  = n_blk64 << 6;
    q4s_act_t act = {
        (const HVX_Vector *)g_ctx.x_lo,
        (const HVX_Vector *)g_ctx.x_hi,
        (const HVX_Vector *)g_ctx.x_sc_hf,
        (const HVX_Vector *)g_ctx.x_sum_x8
    };
    HVX_Vector v_0f   = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t r = 0u;
    for (; r + 32u <= n_rows; r += 32u) {
        HVX_Vector q_buf[8];
        const HVX_Vector * __restrict qr = qv + (size_t)r * qv_stride;
        const HVX_Vector * __restrict sr = scv + (size_t)r * n_blk64;
        Q4S_NO_UNROLL
        for (uint32_t j = 0u; j < 8u; j++) {
            q_buf[j] = q4s_cols_blk64_4rows(qr + (size_t)(j << 2) * qv_stride, sr + (size_t)(j << 2) * n_blk64, n_blk64, &act, v_0f, v_zero);
        }
        HVX_Vector o0 = q4s_fold16(q_buf[0], q_buf[1]);
        HVX_Vector o1 = q4s_fold16(q_buf[2], q_buf[3]);
        HVX_Vector o2 = q4s_fold16(q_buf[4], q_buf[5]);
        HVX_Vector o3 = q4s_fold16(q_buf[6], q_buf[7]);
        hvx_store_unaligned(out_sub + r, q4s_fold4_sf(q4s_fold8(o0, o1), q4s_fold8(o2, o3)));
    }
    for (; r + 4u <= n_rows; r += 4u) {
        HVX_Vector q = q4s_cols_blk64_4rows(qv + (size_t)r * qv_stride, scv + (size_t)r * n_blk64, n_blk64, &act, v_0f, v_zero);
        q4s_reduce4_store(q, out_sub + r, 4u);
    }
    for (; r < n_rows; r++) {
        const HVX_Vector *q0 = qv + (size_t)r * qv_stride;
        const uint16_t *s0 = sc_sub + (size_t)r * n_groups;
        HVX_Vector a0 = v_zero;
        for (uint32_t sb = 0u; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            a0 = hvx_accum_sb64_aligned(
                a0, q0 + b, s0 + (sb << 6),
                act.x_lo + b, act.x_hi + b, act.x_sum[sb * 2u], act.x_sum[sb * 2u + 1u], act.x_sc[sb], v_0f
            );
        }
        out_sub[r] = hvx_reduce_qf32_scalar(a0);
    }
}

#endif
