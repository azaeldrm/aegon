#ifndef AEGON_Q4_STRIPE_HVX_INC
#define AEGON_Q4_STRIPE_HVX_INC

#ifdef __hexagon__
#define Q4ST_BARRIER_PTR2(p0, p1) __asm__ volatile("" : "+r"(p0), "+r"(p1))
#define Q4ST_BARRIER_PTR3(p0, p1, p2) __asm__ volatile("" : "+r"(p0), "+r"(p1), "+r"(p2))
#define Q4ST_BARRIER_PTR4(p0, p1, p2, p3) __asm__ volatile("" : "+r"(p0), "+r"(p1), "+r"(p2), "+r"(p3))
#define Q4ST_NO_UNROLL _Pragma("clang loop unroll(disable)")
#else
#define Q4ST_BARRIER_PTR2(p0, p1) do { (void)(p0); (void)(p1); } while (0)
#define Q4ST_BARRIER_PTR3(p0, p1, p2) do { (void)(p0); (void)(p1); (void)(p2); } while (0)
#define Q4ST_BARRIER_PTR4(p0, p1, p2, p3) do { (void)(p0); (void)(p1); (void)(p2); (void)(p3); } while (0)
#define Q4ST_NO_UNROLL
#endif

static inline void q4_stripe_rearrange_row(
    uint8_t *dst_row, const uint8_t *src_row, uint32_t cols
) {
    uint32_t n_hvx = cols >> 8;
    uint32_t n_blk32 = n_hvx >> 2;
    uint32_t tmp[128];

    size_t off = 0u;
    for (uint32_t b = 0u; b < n_blk32; b++) {
        uint32_t s_buf[128];
        __builtin_memcpy(s_buf, src_row + off, 512u);
        for (uint32_t g = 0u; g < 32u; g++) {
            tmp[0u * 32u + g] = s_buf[g * 4u + 0u];
            tmp[1u * 32u + g] = s_buf[g * 4u + 1u];
            tmp[2u * 32u + g] = s_buf[g * 4u + 2u];
            tmp[3u * 32u + g] = s_buf[g * 4u + 3u];
        }
        __builtin_memcpy(dst_row + off, tmp, 512u);
        off += 512u;
    }

    if ((n_hvx & 2u) != 0u) {
        uint32_t s_buf[64];
        __builtin_memcpy(s_buf, src_row + off, 256u);
        for (uint32_t g = 0u; g < 16u; g++) {
            tmp[0u * 16u + g] = s_buf[g * 4u + 0u];
            tmp[1u * 16u + g] = s_buf[g * 4u + 1u];
            tmp[2u * 16u + g] = s_buf[g * 4u + 2u];
            tmp[3u * 16u + g] = s_buf[g * 4u + 3u];
        }
        __builtin_memcpy(dst_row + off, tmp, 256u);
        off += 256u;
    }

    if ((n_hvx & 1u) != 0u) {
        if (dst_row != src_row) {
            __builtin_memcpy(dst_row + off, src_row + off, 128u);
        }
    }
}

static inline void q4_stripe_rearrange_weights(
    uint8_t *dst_qs, const uint8_t *src_qs, uint32_t rows, uint32_t cols
) {
    size_t q_stride = (size_t)(cols >> 1);
    for (uint32_t r = 0u; r < rows; r++) {
        q4_stripe_rearrange_row(dst_qs + (size_t)r * q_stride, src_qs + (size_t)r * q_stride, cols);
    }
}

static __attribute__((always_inline)) inline void q4st_transpose4(
    HVX_Vector r0, HVX_Vector r1, HVX_Vector r2, HVX_Vector r3,
    HVX_Vector *o0, HVX_Vector *o1, HVX_Vector *o2, HVX_Vector *o3
) {
    HVX_VectorPair p0 = Q6_W_vdeal_VVR(r1, r0, -4);
    HVX_VectorPair p1 = Q6_W_vdeal_VVR(r3, r2, -4);
    HVX_VectorPair q0 = Q6_W_vdeal_VVR(Q6_V_lo_W(p1), Q6_V_lo_W(p0), -4);
    HVX_VectorPair q1 = Q6_W_vdeal_VVR(Q6_V_hi_W(p1), Q6_V_hi_W(p0), -4);
    *o0 = Q6_V_lo_W(q0);
    *o1 = Q6_V_lo_W(q1);
    *o2 = Q6_V_hi_W(q0);
    *o3 = Q6_V_hi_W(q1);
}

static __attribute__((always_inline)) inline void q4st_transpose2(
    HVX_Vector r0, HVX_Vector r1,
    HVX_Vector *o0, HVX_Vector *o1
) {
    HVX_VectorPair p = Q6_W_vdeal_VVR(r1, r0, -4);
    HVX_VectorPair q = Q6_W_vdeal_VVR(Q6_V_hi_W(p), Q6_V_lo_W(p), -4);
    *o0 = Q6_V_lo_W(q);
    *o1 = Q6_V_hi_W(q);
}

static inline void q4st_transpose_token_from_lohi(
    HVX_Vector *vout,
    const HVX_Vector *src_lo,
    const HVX_Vector *src_hi,
    uint32_t cols
) {
    uint32_t n_hvx = cols >> 8;
    uint32_t n_blk32 = n_hvx >> 2;
    uint32_t g8_idx = 0u;

    for (uint32_t b = 0u; b < n_blk32; b++) {
        HVX_Vector tl0, tl1, tl2, tl3, th0, th1, th2, th3;
        q4st_transpose4(
            src_lo[g8_idx + 0u], src_lo[g8_idx + 1u], src_lo[g8_idx + 2u], src_lo[g8_idx + 3u],
            &tl0, &tl1, &tl2, &tl3
        );
        q4st_transpose4(
            src_hi[g8_idx + 0u], src_hi[g8_idx + 1u], src_hi[g8_idx + 2u], src_hi[g8_idx + 3u],
            &th0, &th1, &th2, &th3
        );
        HVX_Vector *vo = vout + (g8_idx << 1);
        vo[0] = tl0; vo[1] = th0;
        vo[2] = tl1; vo[3] = th1;
        vo[4] = tl2; vo[5] = th2;
        vo[6] = tl3; vo[7] = th3;
        g8_idx += 4u;
    }

    if ((n_hvx & 2u) != 0u) {
        HVX_Vector tl0, tl1, th0, th1;
        q4st_transpose2(src_lo[g8_idx + 0u], src_lo[g8_idx + 1u], &tl0, &tl1);
        q4st_transpose2(src_hi[g8_idx + 0u], src_hi[g8_idx + 1u], &th0, &th1);
        HVX_Vector *vo = vout + (g8_idx << 1);
        vo[0] = tl0; vo[1] = th0;
        vo[2] = tl1; vo[3] = th1;
        g8_idx += 2u;
    }

    if ((n_hvx & 1u) != 0u) {
        HVX_Vector *vo = vout + (g8_idx << 1);
        vo[0] = src_lo[g8_idx];
        vo[1] = src_hi[g8_idx];
    }
}

static __attribute__((always_inline)) inline HVX_Vector q4st_half_fold2(
    HVX_Vector d0, HVX_Vector d1, HVX_Vector w_sc_01, HVX_Vector x_sc_rep2, HVX_Vector v_zero
) {
    HVX_VectorPair eo = Q6_W_vdeal_VVR(d1, d0, -4);
    HVX_VectorPair sc_p = Q6_Wqf32_vmpy_VhfVhf(w_sc_01, x_sc_rep2);
    HVX_Vector pe = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_p)));
    HVX_Vector po = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_p)));
    return Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(v_zero, pe), po);
}

static __attribute__((always_inline)) inline HVX_Vector q4st_half_fold2_first(
    HVX_Vector d0, HVX_Vector d1, HVX_Vector w_sc_01, HVX_Vector x_sc_rep2
) {
    HVX_VectorPair eo = Q6_W_vdeal_VVR(d1, d0, -4);
    HVX_VectorPair sc_p = Q6_Wqf32_vmpy_VhfVhf(w_sc_01, x_sc_rep2);
    HVX_Vector pe = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_p)));
    HVX_Vector po = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_p)));
    return Q6_Vqf32_vadd_Vqf32Vqf32(pe, po);
}

static __attribute__((always_inline)) inline HVX_Vector q4st_half_fold2_acc(
    HVX_Vector acc, HVX_Vector d0, HVX_Vector d1, HVX_Vector w_sc_01, HVX_Vector x_sc_rep2
) {
    HVX_VectorPair eo = Q6_W_vdeal_VVR(d1, d0, -4);
    HVX_VectorPair sc_p = Q6_Wqf32_vmpy_VhfVhf(w_sc_01, x_sc_rep2);
    HVX_Vector pe = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_p)));
    HVX_Vector po = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_p)));
    return Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(acc, pe), po);
}

static __attribute__((always_inline)) inline HVX_Vector q4st_merge_hi_fold(
    HVX_Vector q0, HVX_Vector q1, HVX_Vector ah0, HVX_Vector ah1, HVX_Vector v_zero
) {
    HVX_VectorPair q_hi = Q6_W_vdeal_VVR(ah1, ah0, -32);
    HVX_Vector q2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q_hi), v_zero), v_zero);
    HVX_Vector q3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(q_hi), v_zero), v_zero);
    return Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vadd_Vqf32Vqf32(q0, q2),
        Q6_Vqf32_vadd_Vqf32Vqf32(q1, q3));
}

static inline HVX_Vector q4st_pack_tail_xsc2(
    const uint16_t *sc0_t, const uint16_t *sc1_t, HVX_Vector v_m0
) {
    HVX_Vector a0 = Q6_V_vand_VV(*(const HVX_Vector *)sc0_t, v_m0);
    HVX_Vector a1 = Q6_V_vand_VV(*(const HVX_Vector *)sc1_t, v_m0);
    HVX_Vector d0 = Q6_V_vor_VV(a0, Q6_V_vror_VR(a0, 96));
    HVX_Vector d1 = Q6_V_vor_VV(a1, Q6_V_vror_VR(a1, 96));
    return Q6_V_vor_VV(d0, Q6_V_vror_VR(d1, 64));
}

static inline HVX_Vector q4st_load_128_safe(const void *p) {
    HVX_Vector v;
    __builtin_memcpy(&v, p, 128u);
    return v;
}

static inline HVX_Vector q4st_load_partial_zero_safe(const void *p, uint32_t n_bytes) {
    uint64_t buf[16];
    __builtin_memset(buf, 0, sizeof(buf));
    __builtin_memcpy(buf, p, n_bytes);
    HVX_Vector v;
    __builtin_memcpy(&v, buf, 128u);
    return v;
}

static inline HVX_Vector q4st_load_32_zero_safe(const void *p) {
    return q4st_load_partial_zero_safe(p, 32u);
}

typedef struct __attribute__((aligned(128))) {
    HVX_Vector sb_meta[16];
    HVX_Vector xt_tail[16];
    HVX_Vector tail_meta[6];
    const HVX_Vector *xt_p8[4];
} q4st_act4_t;

typedef struct __attribute__((aligned(128))) {
    HVX_Vector sb_meta[8];
    HVX_Vector xt_tail[8];
    HVX_Vector tail_meta[3];
    const HVX_Vector *xt_p8[2];
} q4st_act2_t;

typedef struct __attribute__((aligned(128))) {
    HVX_Vector sb_meta[4];
    HVX_Vector xt_tail[4];
    HVX_Vector tail_meta[2];
    const HVX_Vector *xt_p8;
} q4st_act1_t;

typedef struct __attribute__((aligned(128))) {
    HVX_Vector s_buf[4][16];
    HVX_Vector wsa[48];
    union {
        q4st_act4_t a4;
        q4st_act2_t a2;
        q4st_act1_t a1;
    } act;
} q4st_thr_scratch_t;

static inline void q4st_build_act4(
    q4st_act4_t *act,
    const uint8_t *xb_base, size_t xb_stride,
    const uint16_t (*xb_sc)[512], const int32_t (*xb_sum)[512],
    uint32_t t0, uint32_t tail_mode
) {
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_m0 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 96);
    for (uint32_t k = 0u; k < 4u; k++) {
        uint32_t t = t0 + k;
        const HVX_Vector *xt = (const HVX_Vector *)(xb_base + (size_t)t * xb_stride);
        act->xt_p8[k] = xt + 8u;
        act->sb_meta[0u + k] = *(const HVX_Vector *)&xb_sum[t][0];
        act->sb_meta[8u + k] = *(const HVX_Vector *)&xb_sum[t][32];
        HVX_Vector xsc0 = *(const HVX_Vector *)&xb_sc[t][0];
        HVX_VectorPair xp = Q6_W_vdeal_VVR(xsc0, xsc0, -64);
        act->sb_meta[4u + k]  = Q6_V_lo_W(xp);
        act->sb_meta[12u + k] = Q6_V_hi_W(xp);
        if (tail_mode == 1u || tail_mode == 2u) {
            uint32_t xoff = (tail_mode == 1u) ? 16u : 8u;
            uint32_t goff = (tail_mode == 1u) ? 64u : 32u;
            act->xt_tail[2u * k + 0u]      = xt[xoff + 0u];
            act->xt_tail[2u * k + 1u]      = xt[xoff + 1u];
            act->xt_tail[8u + 2u * k + 0u] = xt[xoff + 2u];
            act->xt_tail[8u + 2u * k + 1u] = xt[xoff + 3u];
            act->tail_meta[k] = q4s_rep64_x2(*(const HVX_Vector *)&xb_sum[t][goff], v_zero);
        } else if (tail_mode == 3u) {
            act->xt_tail[0u + k] = *(const HVX_Vector *)&xb_sum[t][64];
            HVX_Vector xsc2 = *(const HVX_Vector *)&xb_sc[t][64];
            act->xt_tail[4u + k] = Q6_V_lo_W(Q6_W_vdeal_VVR(xsc2, xsc2, -64));
        }
    }
    if (tail_mode == 1u) {
        act->tail_meta[4] = q4st_pack_tail_xsc2(&xb_sc[t0 + 0u][64], &xb_sc[t0 + 1u][64], v_m0);
        act->tail_meta[5] = q4st_pack_tail_xsc2(&xb_sc[t0 + 2u][64], &xb_sc[t0 + 3u][64], v_m0);
    } else if (tail_mode == 2u) {
        HVX_Vector sc_t[4];
        for (uint32_t k = 0u; k < 4u; k++) {
            HVX_Vector raw = Q6_V_vror_VR(*(const HVX_Vector *)&xb_sc[t0 + k][0], 64);
            HVX_Vector a = Q6_V_vand_VV(raw, v_m0);
            sc_t[k] = Q6_V_vor_VV(a, Q6_V_vror_VR(a, 96));
        }
        act->tail_meta[4] = Q6_V_vor_VV(sc_t[0], Q6_V_vror_VR(sc_t[1], 64));
        act->tail_meta[5] = Q6_V_vor_VV(sc_t[2], Q6_V_vror_VR(sc_t[3], 64));
    }
}

static inline void q4st_build_act2(
    q4st_act2_t *act,
    const uint8_t *xb_base, size_t xb_stride,
    const uint16_t (*xb_sc)[512], const int32_t (*xb_sum)[512],
    uint32_t t0, uint32_t tail_mode
) {
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_m0 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 96);
    for (uint32_t k = 0u; k < 2u; k++) {
        uint32_t t = t0 + k;
        const HVX_Vector *xt = (const HVX_Vector *)(xb_base + (size_t)t * xb_stride);
        act->xt_p8[k] = xt + 8u;
        act->sb_meta[0u + k] = *(const HVX_Vector *)&xb_sum[t][0];
        act->sb_meta[4u + k] = *(const HVX_Vector *)&xb_sum[t][32];
        HVX_Vector xsc0 = *(const HVX_Vector *)&xb_sc[t][0];
        HVX_VectorPair xp = Q6_W_vdeal_VVR(xsc0, xsc0, -64);
        act->sb_meta[2u + k] = Q6_V_lo_W(xp);
        act->sb_meta[6u + k] = Q6_V_hi_W(xp);
        if (tail_mode == 1u || tail_mode == 2u) {
            uint32_t xoff = (tail_mode == 1u) ? 16u : 8u;
            uint32_t goff = (tail_mode == 1u) ? 64u : 32u;
            act->xt_tail[2u * k + 0u]      = xt[xoff + 0u];
            act->xt_tail[2u * k + 1u]      = xt[xoff + 1u];
            act->xt_tail[4u + 2u * k + 0u] = xt[xoff + 2u];
            act->xt_tail[4u + 2u * k + 1u] = xt[xoff + 3u];
            act->tail_meta[k] = q4s_rep64_x2(*(const HVX_Vector *)&xb_sum[t][goff], v_zero);
        } else if (tail_mode == 3u) {
            act->xt_tail[0u + k] = *(const HVX_Vector *)&xb_sum[t][64];
            HVX_Vector xsc2 = *(const HVX_Vector *)&xb_sc[t][64];
            act->xt_tail[2u + k] = Q6_V_lo_W(Q6_W_vdeal_VVR(xsc2, xsc2, -64));
        }
    }
    if (tail_mode == 1u) {
        act->tail_meta[2] = q4st_pack_tail_xsc2(&xb_sc[t0 + 0u][64], &xb_sc[t0 + 1u][64], v_m0);
    } else if (tail_mode == 2u) {
        HVX_Vector r0 = Q6_V_vand_VV(Q6_V_vror_VR(*(const HVX_Vector *)&xb_sc[t0 + 0u][0], 64), v_m0);
        HVX_Vector r1 = Q6_V_vand_VV(Q6_V_vror_VR(*(const HVX_Vector *)&xb_sc[t0 + 1u][0], 64), v_m0);
        HVX_Vector d0 = Q6_V_vor_VV(r0, Q6_V_vror_VR(r0, 96));
        HVX_Vector d1 = Q6_V_vor_VV(r1, Q6_V_vror_VR(r1, 96));
        act->tail_meta[2] = Q6_V_vor_VV(d0, Q6_V_vror_VR(d1, 64));
    }
}

static inline void q4st_build_act1(
    q4st_act1_t *act,
    const uint8_t *xb_base, size_t xb_stride,
    const uint16_t (*xb_sc)[512], const int32_t (*xb_sum)[512],
    uint32_t t0, uint32_t tail_mode
) {
    HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector *xt = (const HVX_Vector *)(xb_base + (size_t)t0 * xb_stride);
    act->xt_p8 = xt + 8u;
    act->sb_meta[0] = *(const HVX_Vector *)&xb_sum[t0][0];
    act->sb_meta[2] = *(const HVX_Vector *)&xb_sum[t0][32];
    HVX_Vector xsc0 = *(const HVX_Vector *)&xb_sc[t0][0];
    HVX_VectorPair xp = Q6_W_vdeal_VVR(xsc0, xsc0, -64);
    act->sb_meta[1] = Q6_V_lo_W(xp);
    act->sb_meta[3] = Q6_V_hi_W(xp);
    if (tail_mode == 1u || tail_mode == 2u) {
        uint32_t xoff = (tail_mode == 1u) ? 16u : 8u;
        uint32_t goff = (tail_mode == 1u) ? 64u : 32u;
        act->xt_tail[0] = xt[xoff + 0u];
        act->xt_tail[1] = xt[xoff + 1u];
        act->xt_tail[2] = xt[xoff + 2u];
        act->xt_tail[3] = xt[xoff + 3u];
        act->tail_meta[0] = q4s_rep64_x2(*(const HVX_Vector *)&xb_sum[t0][goff], v_zero);
        HVX_Vector raw = (tail_mode == 1u)
            ? *(const HVX_Vector *)&xb_sc[t0][64]
            : Q6_V_vror_VR(*(const HVX_Vector *)&xb_sc[t0][0], 64);
        act->tail_meta[1] = q4s_rep32_x4(raw, v_zero);
    } else if (tail_mode == 3u) {
        act->tail_meta[0] = *(const HVX_Vector *)&xb_sum[t0][64];
        HVX_Vector xsc2 = *(const HVX_Vector *)&xb_sc[t0][64];
        act->tail_meta[1] = Q6_V_lo_W(Q6_W_vdeal_VVR(xsc2, xsc2, -64));
    }
}

#define Q4ST_DOT24_FIRST(QOFF, XOFF) do { \
    HVX_Vector _w0 = q0[QOFF], _w1 = q1[QOFF]; \
    HVX_Vector _l0 = Q6_V_vand_VV(_w0, v_0f), _h0 = Q6_Vub_vlsr_VubR(_w0, 4); \
    HVX_Vector _l1 = Q6_V_vand_VV(_w1, v_0f), _h1 = Q6_Vub_vlsr_VubR(_w1, 4); \
    HVX_Vector _xl, _xh; \
    _xl = xt0[XOFF]; _xh = xt0[(XOFF) + 1]; \
    d00 = Q6_Vw_vrmpy_VubVb(_l0, _xl); d10 = Q6_Vw_vrmpy_VubVb(_l1, _xl); \
    d00 = Q6_Vw_vrmpyacc_VwVubVb(d00, _h0, _xh); d10 = Q6_Vw_vrmpyacc_VwVubVb(d10, _h1, _xh); \
    _xl = xt1[XOFF]; _xh = xt1[(XOFF) + 1]; \
    d01 = Q6_Vw_vrmpy_VubVb(_l0, _xl); d11 = Q6_Vw_vrmpy_VubVb(_l1, _xl); \
    d01 = Q6_Vw_vrmpyacc_VwVubVb(d01, _h0, _xh); d11 = Q6_Vw_vrmpyacc_VwVubVb(d11, _h1, _xh); \
    _xl = xt2[XOFF]; _xh = xt2[(XOFF) + 1]; \
    d02 = Q6_Vw_vrmpy_VubVb(_l0, _xl); d12 = Q6_Vw_vrmpy_VubVb(_l1, _xl); \
    d02 = Q6_Vw_vrmpyacc_VwVubVb(d02, _h0, _xh); d12 = Q6_Vw_vrmpyacc_VwVubVb(d12, _h1, _xh); \
    _xl = xt3[XOFF]; _xh = xt3[(XOFF) + 1]; \
    d03 = Q6_Vw_vrmpy_VubVb(_l0, _xl); d13 = Q6_Vw_vrmpy_VubVb(_l1, _xl); \
    d03 = Q6_Vw_vrmpyacc_VwVubVb(d03, _h0, _xh); d13 = Q6_Vw_vrmpyacc_VwVubVb(d13, _h1, _xh); \
} while (0)

#define Q4ST_DOT24_ACC(QOFF, XOFF) do { \
    HVX_Vector _w0 = q0[QOFF], _w1 = q1[QOFF]; \
    HVX_Vector _l0 = Q6_V_vand_VV(_w0, v_0f), _h0 = Q6_Vub_vlsr_VubR(_w0, 4); \
    HVX_Vector _l1 = Q6_V_vand_VV(_w1, v_0f), _h1 = Q6_Vub_vlsr_VubR(_w1, 4); \
    HVX_Vector _xl, _xh; \
    _xl = xt0[XOFF]; _xh = xt0[(XOFF) + 1]; \
    d00 = Q6_Vw_vrmpyacc_VwVubVb(d00, _l0, _xl); d10 = Q6_Vw_vrmpyacc_VwVubVb(d10, _l1, _xl); \
    d00 = Q6_Vw_vrmpyacc_VwVubVb(d00, _h0, _xh); d10 = Q6_Vw_vrmpyacc_VwVubVb(d10, _h1, _xh); \
    _xl = xt1[XOFF]; _xh = xt1[(XOFF) + 1]; \
    d01 = Q6_Vw_vrmpyacc_VwVubVb(d01, _l0, _xl); d11 = Q6_Vw_vrmpyacc_VwVubVb(d11, _l1, _xl); \
    d01 = Q6_Vw_vrmpyacc_VwVubVb(d01, _h0, _xh); d11 = Q6_Vw_vrmpyacc_VwVubVb(d11, _h1, _xh); \
    _xl = xt2[XOFF]; _xh = xt2[(XOFF) + 1]; \
    d02 = Q6_Vw_vrmpyacc_VwVubVb(d02, _l0, _xl); d12 = Q6_Vw_vrmpyacc_VwVubVb(d12, _l1, _xl); \
    d02 = Q6_Vw_vrmpyacc_VwVubVb(d02, _h0, _xh); d12 = Q6_Vw_vrmpyacc_VwVubVb(d12, _h1, _xh); \
    _xl = xt3[XOFF]; _xh = xt3[(XOFF) + 1]; \
    d03 = Q6_Vw_vrmpyacc_VwVubVb(d03, _l0, _xl); d13 = Q6_Vw_vrmpyacc_VwVubVb(d13, _l1, _xl); \
    d03 = Q6_Vw_vrmpyacc_VwVubVb(d03, _h0, _xh); d13 = Q6_Vw_vrmpyacc_VwVubVb(d13, _h1, _xh); \
} while (0)

#define Q4ST_DOT24T_FIRST(QOFF, TOFF) do { \
    HVX_Vector _w0 = q0[QOFF], _w1 = q1[QOFF]; \
    HVX_Vector _l0 = Q6_V_vand_VV(_w0, v_0f), _h0 = Q6_Vub_vlsr_VubR(_w0, 4); \
    HVX_Vector _l1 = Q6_V_vand_VV(_w1, v_0f), _h1 = Q6_Vub_vlsr_VubR(_w1, 4); \
    HVX_Vector _xl, _xh; \
    _xl = xtt[(TOFF) + 0]; _xh = xtt[(TOFF) + 1]; \
    d00 = Q6_Vw_vrmpy_VubVb(_l0, _xl); d10 = Q6_Vw_vrmpy_VubVb(_l1, _xl); \
    d00 = Q6_Vw_vrmpyacc_VwVubVb(d00, _h0, _xh); d10 = Q6_Vw_vrmpyacc_VwVubVb(d10, _h1, _xh); \
    _xl = xtt[(TOFF) + 2]; _xh = xtt[(TOFF) + 3]; \
    d01 = Q6_Vw_vrmpy_VubVb(_l0, _xl); d11 = Q6_Vw_vrmpy_VubVb(_l1, _xl); \
    d01 = Q6_Vw_vrmpyacc_VwVubVb(d01, _h0, _xh); d11 = Q6_Vw_vrmpyacc_VwVubVb(d11, _h1, _xh); \
    _xl = xtt[(TOFF) + 4]; _xh = xtt[(TOFF) + 5]; \
    d02 = Q6_Vw_vrmpy_VubVb(_l0, _xl); d12 = Q6_Vw_vrmpy_VubVb(_l1, _xl); \
    d02 = Q6_Vw_vrmpyacc_VwVubVb(d02, _h0, _xh); d12 = Q6_Vw_vrmpyacc_VwVubVb(d12, _h1, _xh); \
    _xl = xtt[(TOFF) + 6]; _xh = xtt[(TOFF) + 7]; \
    d03 = Q6_Vw_vrmpy_VubVb(_l0, _xl); d13 = Q6_Vw_vrmpy_VubVb(_l1, _xl); \
    d03 = Q6_Vw_vrmpyacc_VwVubVb(d03, _h0, _xh); d13 = Q6_Vw_vrmpyacc_VwVubVb(d13, _h1, _xh); \
} while (0)

#define Q4ST_DOT24T_ACC(QOFF, TOFF) do { \
    HVX_Vector _w0 = q0[QOFF], _w1 = q1[QOFF]; \
    HVX_Vector _l0 = Q6_V_vand_VV(_w0, v_0f), _h0 = Q6_Vub_vlsr_VubR(_w0, 4); \
    HVX_Vector _l1 = Q6_V_vand_VV(_w1, v_0f), _h1 = Q6_Vub_vlsr_VubR(_w1, 4); \
    HVX_Vector _xl, _xh; \
    _xl = xtt[(TOFF) + 0]; _xh = xtt[(TOFF) + 1]; \
    d00 = Q6_Vw_vrmpyacc_VwVubVb(d00, _l0, _xl); d10 = Q6_Vw_vrmpyacc_VwVubVb(d10, _l1, _xl); \
    d00 = Q6_Vw_vrmpyacc_VwVubVb(d00, _h0, _xh); d10 = Q6_Vw_vrmpyacc_VwVubVb(d10, _h1, _xh); \
    _xl = xtt[(TOFF) + 2]; _xh = xtt[(TOFF) + 3]; \
    d01 = Q6_Vw_vrmpyacc_VwVubVb(d01, _l0, _xl); d11 = Q6_Vw_vrmpyacc_VwVubVb(d11, _l1, _xl); \
    d01 = Q6_Vw_vrmpyacc_VwVubVb(d01, _h0, _xh); d11 = Q6_Vw_vrmpyacc_VwVubVb(d11, _h1, _xh); \
    _xl = xtt[(TOFF) + 4]; _xh = xtt[(TOFF) + 5]; \
    d02 = Q6_Vw_vrmpyacc_VwVubVb(d02, _l0, _xl); d12 = Q6_Vw_vrmpyacc_VwVubVb(d12, _l1, _xl); \
    d02 = Q6_Vw_vrmpyacc_VwVubVb(d02, _h0, _xh); d12 = Q6_Vw_vrmpyacc_VwVubVb(d12, _h1, _xh); \
    _xl = xtt[(TOFF) + 6]; _xh = xtt[(TOFF) + 7]; \
    d03 = Q6_Vw_vrmpyacc_VwVubVb(d03, _l0, _xl); d13 = Q6_Vw_vrmpyacc_VwVubVb(d13, _l1, _xl); \
    d03 = Q6_Vw_vrmpyacc_VwVubVb(d03, _h0, _xh); d13 = Q6_Vw_vrmpyacc_VwVubVb(d13, _h1, _xh); \
} while (0)

#define Q4ST_DOT22_FIRST(QOFF, XOFF) do { \
    HVX_Vector _w0 = q0[QOFF], _w1 = q1[QOFF]; \
    HVX_Vector _l0 = Q6_V_vand_VV(_w0, v_0f), _h0 = Q6_Vub_vlsr_VubR(_w0, 4); \
    HVX_Vector _l1 = Q6_V_vand_VV(_w1, v_0f), _h1 = Q6_Vub_vlsr_VubR(_w1, 4); \
    HVX_Vector _xl, _xh; \
    _xl = xt0[XOFF]; _xh = xt0[(XOFF) + 1]; \
    d00 = Q6_Vw_vrmpy_VubVb(_l0, _xl); d10 = Q6_Vw_vrmpy_VubVb(_l1, _xl); \
    d00 = Q6_Vw_vrmpyacc_VwVubVb(d00, _h0, _xh); d10 = Q6_Vw_vrmpyacc_VwVubVb(d10, _h1, _xh); \
    _xl = xt1[XOFF]; _xh = xt1[(XOFF) + 1]; \
    d01 = Q6_Vw_vrmpy_VubVb(_l0, _xl); d11 = Q6_Vw_vrmpy_VubVb(_l1, _xl); \
    d01 = Q6_Vw_vrmpyacc_VwVubVb(d01, _h0, _xh); d11 = Q6_Vw_vrmpyacc_VwVubVb(d11, _h1, _xh); \
} while (0)

#define Q4ST_DOT22_ACC(QOFF, XOFF) do { \
    HVX_Vector _w0 = q0[QOFF], _w1 = q1[QOFF]; \
    HVX_Vector _l0 = Q6_V_vand_VV(_w0, v_0f), _h0 = Q6_Vub_vlsr_VubR(_w0, 4); \
    HVX_Vector _l1 = Q6_V_vand_VV(_w1, v_0f), _h1 = Q6_Vub_vlsr_VubR(_w1, 4); \
    HVX_Vector _xl, _xh; \
    _xl = xt0[XOFF]; _xh = xt0[(XOFF) + 1]; \
    d00 = Q6_Vw_vrmpyacc_VwVubVb(d00, _l0, _xl); d10 = Q6_Vw_vrmpyacc_VwVubVb(d10, _l1, _xl); \
    d00 = Q6_Vw_vrmpyacc_VwVubVb(d00, _h0, _xh); d10 = Q6_Vw_vrmpyacc_VwVubVb(d10, _h1, _xh); \
    _xl = xt1[XOFF]; _xh = xt1[(XOFF) + 1]; \
    d01 = Q6_Vw_vrmpyacc_VwVubVb(d01, _l0, _xl); d11 = Q6_Vw_vrmpyacc_VwVubVb(d11, _l1, _xl); \
    d01 = Q6_Vw_vrmpyacc_VwVubVb(d01, _h0, _xh); d11 = Q6_Vw_vrmpyacc_VwVubVb(d11, _h1, _xh); \
} while (0)

#define Q4ST_DOT22T_FIRST(QOFF, TOFF) do { \
    HVX_Vector _w0 = q0[QOFF], _w1 = q1[QOFF]; \
    HVX_Vector _l0 = Q6_V_vand_VV(_w0, v_0f), _h0 = Q6_Vub_vlsr_VubR(_w0, 4); \
    HVX_Vector _l1 = Q6_V_vand_VV(_w1, v_0f), _h1 = Q6_Vub_vlsr_VubR(_w1, 4); \
    HVX_Vector _xl, _xh; \
    _xl = xtt[(TOFF) + 0]; _xh = xtt[(TOFF) + 1]; \
    d00 = Q6_Vw_vrmpy_VubVb(_l0, _xl); d10 = Q6_Vw_vrmpy_VubVb(_l1, _xl); \
    d00 = Q6_Vw_vrmpyacc_VwVubVb(d00, _h0, _xh); d10 = Q6_Vw_vrmpyacc_VwVubVb(d10, _h1, _xh); \
    _xl = xtt[(TOFF) + 2]; _xh = xtt[(TOFF) + 3]; \
    d01 = Q6_Vw_vrmpy_VubVb(_l0, _xl); d11 = Q6_Vw_vrmpy_VubVb(_l1, _xl); \
    d01 = Q6_Vw_vrmpyacc_VwVubVb(d01, _h0, _xh); d11 = Q6_Vw_vrmpyacc_VwVubVb(d11, _h1, _xh); \
} while (0)

#define Q4ST_DOT22T_ACC(QOFF, TOFF) do { \
    HVX_Vector _w0 = q0[QOFF], _w1 = q1[QOFF]; \
    HVX_Vector _l0 = Q6_V_vand_VV(_w0, v_0f), _h0 = Q6_Vub_vlsr_VubR(_w0, 4); \
    HVX_Vector _l1 = Q6_V_vand_VV(_w1, v_0f), _h1 = Q6_Vub_vlsr_VubR(_w1, 4); \
    HVX_Vector _xl, _xh; \
    _xl = xtt[(TOFF) + 0]; _xh = xtt[(TOFF) + 1]; \
    d00 = Q6_Vw_vrmpyacc_VwVubVb(d00, _l0, _xl); d10 = Q6_Vw_vrmpyacc_VwVubVb(d10, _l1, _xl); \
    d00 = Q6_Vw_vrmpyacc_VwVubVb(d00, _h0, _xh); d10 = Q6_Vw_vrmpyacc_VwVubVb(d10, _h1, _xh); \
    _xl = xtt[(TOFF) + 2]; _xh = xtt[(TOFF) + 3]; \
    d01 = Q6_Vw_vrmpyacc_VwVubVb(d01, _l0, _xl); d11 = Q6_Vw_vrmpyacc_VwVubVb(d11, _l1, _xl); \
    d01 = Q6_Vw_vrmpyacc_VwVubVb(d01, _h0, _xh); d11 = Q6_Vw_vrmpyacc_VwVubVb(d11, _h1, _xh); \
} while (0)

#define Q4ST_DOT41_FIRST(QOFF, XOFF) do { \
    HVX_Vector _xl = xt0[XOFF], _xh = xt0[(XOFF) + 1]; \
    HVX_Vector _w0 = q0[QOFF], _w1 = q1[QOFF], _w2 = q2[QOFF], _w3 = q3[QOFF]; \
    d0 = Q6_Vw_vrmpy_VubVb(Q6_V_vand_VV(_w0, v_0f), _xl); \
    d1 = Q6_Vw_vrmpy_VubVb(Q6_V_vand_VV(_w1, v_0f), _xl); \
    d2 = Q6_Vw_vrmpy_VubVb(Q6_V_vand_VV(_w2, v_0f), _xl); \
    d3 = Q6_Vw_vrmpy_VubVb(Q6_V_vand_VV(_w3, v_0f), _xl); \
    d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, Q6_Vub_vlsr_VubR(_w0, 4), _xh); \
    d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, Q6_Vub_vlsr_VubR(_w1, 4), _xh); \
    d2 = Q6_Vw_vrmpyacc_VwVubVb(d2, Q6_Vub_vlsr_VubR(_w2, 4), _xh); \
    d3 = Q6_Vw_vrmpyacc_VwVubVb(d3, Q6_Vub_vlsr_VubR(_w3, 4), _xh); \
} while (0)

#define Q4ST_DOT41_ACC(QOFF, XOFF) do { \
    HVX_Vector _xl = xt0[XOFF], _xh = xt0[(XOFF) + 1]; \
    HVX_Vector _w0 = q0[QOFF], _w1 = q1[QOFF], _w2 = q2[QOFF], _w3 = q3[QOFF]; \
    d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, Q6_V_vand_VV(_w0, v_0f), _xl); \
    d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, Q6_V_vand_VV(_w1, v_0f), _xl); \
    d2 = Q6_Vw_vrmpyacc_VwVubVb(d2, Q6_V_vand_VV(_w2, v_0f), _xl); \
    d3 = Q6_Vw_vrmpyacc_VwVubVb(d3, Q6_V_vand_VV(_w3, v_0f), _xl); \
    d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, Q6_Vub_vlsr_VubR(_w0, 4), _xh); \
    d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, Q6_Vub_vlsr_VubR(_w1, 4), _xh); \
    d2 = Q6_Vw_vrmpyacc_VwVubVb(d2, Q6_Vub_vlsr_VubR(_w2, 4), _xh); \
    d3 = Q6_Vw_vrmpyacc_VwVubVb(d3, Q6_Vub_vlsr_VubR(_w3, 4), _xh); \
} while (0)

#define Q4ST_DOT41_PAIR_FIRST(J, XOFF) do { \
    HVX_Vector _xl0 = xt0[(XOFF) + 0], _xh0 = xt0[(XOFF) + 1]; \
    HVX_Vector _xl1 = xt0[(XOFF) + 2], _xh1 = xt0[(XOFF) + 3]; \
    HVX_Vector _w; \
    _w = q0[(J) + 0]; d0 = Q6_Vw_vrmpy_VubVb(Q6_V_vand_VV(_w, v_0f), _xl0); d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, Q6_Vub_vlsr_VubR(_w, 4), _xh0); \
    _w = q1[(J) + 1]; d1 = Q6_Vw_vrmpy_VubVb(Q6_V_vand_VV(_w, v_0f), _xl1); d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, Q6_Vub_vlsr_VubR(_w, 4), _xh1); \
    _w = q2[(J) + 0]; d2 = Q6_Vw_vrmpy_VubVb(Q6_V_vand_VV(_w, v_0f), _xl0); d2 = Q6_Vw_vrmpyacc_VwVubVb(d2, Q6_Vub_vlsr_VubR(_w, 4), _xh0); \
    _w = q3[(J) + 1]; d3 = Q6_Vw_vrmpy_VubVb(Q6_V_vand_VV(_w, v_0f), _xl1); d3 = Q6_Vw_vrmpyacc_VwVubVb(d3, Q6_Vub_vlsr_VubR(_w, 4), _xh1); \
    _w = q0[(J) + 1]; d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, Q6_V_vand_VV(_w, v_0f), _xl1); d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, Q6_Vub_vlsr_VubR(_w, 4), _xh1); \
    _w = q1[(J) + 0]; d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, Q6_V_vand_VV(_w, v_0f), _xl0); d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, Q6_Vub_vlsr_VubR(_w, 4), _xh0); \
    _w = q2[(J) + 1]; d2 = Q6_Vw_vrmpyacc_VwVubVb(d2, Q6_V_vand_VV(_w, v_0f), _xl1); d2 = Q6_Vw_vrmpyacc_VwVubVb(d2, Q6_Vub_vlsr_VubR(_w, 4), _xh1); \
    _w = q3[(J) + 0]; d3 = Q6_Vw_vrmpyacc_VwVubVb(d3, Q6_V_vand_VV(_w, v_0f), _xl0); d3 = Q6_Vw_vrmpyacc_VwVubVb(d3, Q6_Vub_vlsr_VubR(_w, 4), _xh0); \
} while (0)

#define Q4ST_DOT41_PAIR_ACC(J, XOFF) do { \
    HVX_Vector _xl0 = xt0[(XOFF) + 0], _xh0 = xt0[(XOFF) + 1]; \
    HVX_Vector _xl1 = xt0[(XOFF) + 2], _xh1 = xt0[(XOFF) + 3]; \
    HVX_Vector _w; \
    _w = q0[(J) + 0]; d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, Q6_V_vand_VV(_w, v_0f), _xl0); d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, Q6_Vub_vlsr_VubR(_w, 4), _xh0); \
    _w = q1[(J) + 1]; d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, Q6_V_vand_VV(_w, v_0f), _xl1); d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, Q6_Vub_vlsr_VubR(_w, 4), _xh1); \
    _w = q2[(J) + 0]; d2 = Q6_Vw_vrmpyacc_VwVubVb(d2, Q6_V_vand_VV(_w, v_0f), _xl0); d2 = Q6_Vw_vrmpyacc_VwVubVb(d2, Q6_Vub_vlsr_VubR(_w, 4), _xh0); \
    _w = q3[(J) + 1]; d3 = Q6_Vw_vrmpyacc_VwVubVb(d3, Q6_V_vand_VV(_w, v_0f), _xl1); d3 = Q6_Vw_vrmpyacc_VwVubVb(d3, Q6_Vub_vlsr_VubR(_w, 4), _xh1); \
    _w = q0[(J) + 1]; d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, Q6_V_vand_VV(_w, v_0f), _xl1); d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, Q6_Vub_vlsr_VubR(_w, 4), _xh1); \
    _w = q1[(J) + 0]; d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, Q6_V_vand_VV(_w, v_0f), _xl0); d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, Q6_Vub_vlsr_VubR(_w, 4), _xh0); \
    _w = q2[(J) + 1]; d2 = Q6_Vw_vrmpyacc_VwVubVb(d2, Q6_V_vand_VV(_w, v_0f), _xl1); d2 = Q6_Vw_vrmpyacc_VwVubVb(d2, Q6_Vub_vlsr_VubR(_w, 4), _xh1); \
    _w = q3[(J) + 0]; d3 = Q6_Vw_vrmpyacc_VwVubVb(d3, Q6_V_vand_VV(_w, v_0f), _xl0); d3 = Q6_Vw_vrmpyacc_VwVubVb(d3, Q6_Vub_vlsr_VubR(_w, 4), _xh0); \
} while (0)

#define Q4ST_DOT41T_FIRST(QOFF, TOFF) do { \
    HVX_Vector _xl = xtt[TOFF], _xh = xtt[(TOFF) + 1]; \
    HVX_Vector _w0 = q0[QOFF], _w1 = q1[QOFF], _w2 = q2[QOFF], _w3 = q3[QOFF]; \
    d0 = Q6_Vw_vrmpy_VubVb(Q6_V_vand_VV(_w0, v_0f), _xl); \
    d1 = Q6_Vw_vrmpy_VubVb(Q6_V_vand_VV(_w1, v_0f), _xl); \
    d2 = Q6_Vw_vrmpy_VubVb(Q6_V_vand_VV(_w2, v_0f), _xl); \
    d3 = Q6_Vw_vrmpy_VubVb(Q6_V_vand_VV(_w3, v_0f), _xl); \
    d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, Q6_Vub_vlsr_VubR(_w0, 4), _xh); \
    d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, Q6_Vub_vlsr_VubR(_w1, 4), _xh); \
    d2 = Q6_Vw_vrmpyacc_VwVubVb(d2, Q6_Vub_vlsr_VubR(_w2, 4), _xh); \
    d3 = Q6_Vw_vrmpyacc_VwVubVb(d3, Q6_Vub_vlsr_VubR(_w3, 4), _xh); \
} while (0)

#define Q4ST_DOT41T_ACC(QOFF, TOFF) do { \
    HVX_Vector _xl = xtt[TOFF], _xh = xtt[(TOFF) + 1]; \
    HVX_Vector _w0 = q0[QOFF], _w1 = q1[QOFF], _w2 = q2[QOFF], _w3 = q3[QOFF]; \
    d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, Q6_V_vand_VV(_w0, v_0f), _xl); \
    d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, Q6_V_vand_VV(_w1, v_0f), _xl); \
    d2 = Q6_Vw_vrmpyacc_VwVubVb(d2, Q6_V_vand_VV(_w2, v_0f), _xl); \
    d3 = Q6_Vw_vrmpyacc_VwVubVb(d3, Q6_V_vand_VV(_w3, v_0f), _xl); \
    d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, Q6_Vub_vlsr_VubR(_w0, 4), _xh); \
    d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, Q6_Vub_vlsr_VubR(_w1, 4), _xh); \
    d2 = Q6_Vw_vrmpyacc_VwVubVb(d2, Q6_Vub_vlsr_VubR(_w2, 4), _xh); \
    d3 = Q6_Vw_vrmpyacc_VwVubVb(d3, Q6_Vub_vlsr_VubR(_w3, 4), _xh); \
} while (0)

__attribute__((noinline))
static void q4st_2048_2x4_blk32(
    const HVX_Vector * __restrict qv,
    const HVX_Vector * __restrict scv,
    q4st_thr_scratch_t * __restrict scr,
    float * __restrict out, uint32_t out_stride, uint32_t n_blocks32
) {
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector * __restrict sb0 = scr->s_buf[0];
    HVX_Vector * __restrict sb1 = scr->s_buf[1];
    HVX_Vector * __restrict sb2 = scr->s_buf[2];
    HVX_Vector * __restrict sb3 = scr->s_buf[3];
    const HVX_Vector *xt0 = scr->act.a4.xt_p8[0];
    const HVX_Vector *xt1 = scr->act.a4.xt_p8[1];
    const HVX_Vector *xt2 = scr->act.a4.xt_p8[2];
    const HVX_Vector *xt3 = scr->act.a4.xt_p8[3];
    const HVX_Vector *sm  = &scr->act.a4.sb_meta[8];
    Q4ST_BARRIER_PTR2(sm, xt0);

    for (uint32_t blk = 0u; blk < n_blocks32; blk++) {
        HVX_Vector p_dh00, p_dh01, p_dh02, p_dh03, p_dh10, p_dh11, p_dh12, p_dh13;
        HVX_Vector p_al0, p_al1, p_al2, p_al3;
        HVX_Vector p_wshi;

        {
            const HVX_Vector *q0 = qv, *q1 = qv + 8u;
            HVX_VectorPair wsp = Q6_W_vdeal_VVR(scv[1], scv[0], -64);
            HVX_Vector ws_lo = Q6_V_lo_W(wsp);
            p_wshi = Q6_V_hi_W(wsp);
            HVX_Vector d00, d01, d02, d03, d10, d11, d12, d13;
            Q4ST_DOT24_FIRST(0, -8); Q4ST_DOT24_ACC(1, -6); Q4ST_DOT24_ACC(2, -4); Q4ST_DOT24_ACC(3, -2);
            Q4ST_BARRIER_PTR2(q0, q1);
            HVX_Vector dl00 = d00, dl01 = d01, dl02 = d02, dl03 = d03;
            HVX_Vector dl10 = d10, dl11 = d11, dl12 = d12, dl13 = d13;
            Q4ST_DOT24_FIRST(4, 0);
            { HVX_Vector xs = sm[-8]; p_al0 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl00, xs), Q6_Vw_vsub_VwVw(dl10, xs), ws_lo, sm[-4], v_zero); }
            Q4ST_DOT24_ACC(5, 2);
            { HVX_Vector xs = sm[-7]; p_al1 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl01, xs), Q6_Vw_vsub_VwVw(dl11, xs), ws_lo, sm[-3], v_zero); }
            Q4ST_DOT24_ACC(6, 4);
            { HVX_Vector xs = sm[-6]; p_al2 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl02, xs), Q6_Vw_vsub_VwVw(dl12, xs), ws_lo, sm[-2], v_zero); }
            Q4ST_DOT24_ACC(7, 6);
            { HVX_Vector xs = sm[-5]; p_al3 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl03, xs), Q6_Vw_vsub_VwVw(dl13, xs), ws_lo, sm[-1], v_zero); }
            p_dh00 = d00; p_dh01 = d01; p_dh02 = d02; p_dh03 = d03;
            p_dh10 = d10; p_dh11 = d11; p_dh12 = d12; p_dh13 = d13;
        }

        Q4ST_NO_UNROLL
        for (uint32_t g2 = 1u; g2 < 16u; g2++) {
            const HVX_Vector *q0 = qv + g2 * 16u;
            const HVX_Vector *q1 = q0 + 8u;
            HVX_Vector d00, d01, d02, d03, d10, d11, d12, d13;

            Q4ST_DOT24_FIRST(0, -8);
            {
                HVX_Vector xs = sm[0];
                HVX_Vector ah = q4st_half_fold2(Q6_Vw_vsub_VwVw(p_dh00, xs), Q6_Vw_vsub_VwVw(p_dh10, xs), p_wshi, sm[4], v_zero);
                sb0[g2 - 1u] = Q6_Vqf32_vadd_Vqf32Vqf32(p_al0, ah);
            }
            Q4ST_DOT24_ACC(1, -6);
            {
                HVX_Vector xs = sm[1];
                HVX_Vector ah = q4st_half_fold2(Q6_Vw_vsub_VwVw(p_dh01, xs), Q6_Vw_vsub_VwVw(p_dh11, xs), p_wshi, sm[5], v_zero);
                sb1[g2 - 1u] = Q6_Vqf32_vadd_Vqf32Vqf32(p_al1, ah);
            }
            Q4ST_DOT24_ACC(2, -4);
            {
                HVX_Vector xs = sm[2];
                HVX_Vector ah = q4st_half_fold2(Q6_Vw_vsub_VwVw(p_dh02, xs), Q6_Vw_vsub_VwVw(p_dh12, xs), p_wshi, sm[6], v_zero);
                sb2[g2 - 1u] = Q6_Vqf32_vadd_Vqf32Vqf32(p_al2, ah);
            }
            Q4ST_DOT24_ACC(3, -2);
            {
                HVX_Vector xs = sm[3];
                HVX_Vector ah = q4st_half_fold2(Q6_Vw_vsub_VwVw(p_dh03, xs), Q6_Vw_vsub_VwVw(p_dh13, xs), p_wshi, sm[7], v_zero);
                sb3[g2 - 1u] = Q6_Vqf32_vadd_Vqf32Vqf32(p_al3, ah);
            }
            Q4ST_BARRIER_PTR2(q0, q1);

            HVX_Vector dl00 = d00, dl01 = d01, dl02 = d02, dl03 = d03;
            HVX_Vector dl10 = d10, dl11 = d11, dl12 = d12, dl13 = d13;
            HVX_VectorPair wsp = Q6_W_vdeal_VVR(scv[2u * g2 + 1u], scv[2u * g2], -64);
            HVX_Vector ws_lo = Q6_V_lo_W(wsp);
            p_wshi = Q6_V_hi_W(wsp);

            Q4ST_DOT24_FIRST(4, 0);
            { HVX_Vector xs = sm[-8]; p_al0 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl00, xs), Q6_Vw_vsub_VwVw(dl10, xs), ws_lo, sm[-4], v_zero); }
            Q4ST_DOT24_ACC(5, 2);
            { HVX_Vector xs = sm[-7]; p_al1 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl01, xs), Q6_Vw_vsub_VwVw(dl11, xs), ws_lo, sm[-3], v_zero); }
            Q4ST_DOT24_ACC(6, 4);
            { HVX_Vector xs = sm[-6]; p_al2 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl02, xs), Q6_Vw_vsub_VwVw(dl12, xs), ws_lo, sm[-2], v_zero); }
            Q4ST_DOT24_ACC(7, 6);
            { HVX_Vector xs = sm[-5]; p_al3 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl03, xs), Q6_Vw_vsub_VwVw(dl13, xs), ws_lo, sm[-1], v_zero); }
            p_dh00 = d00; p_dh01 = d01; p_dh02 = d02; p_dh03 = d03;
            p_dh10 = d10; p_dh11 = d11; p_dh12 = d12; p_dh13 = d13;
        }

        {
            HVX_Vector ah;
            ah = q4st_half_fold2(Q6_Vw_vsub_VwVw(p_dh00, sm[0]), Q6_Vw_vsub_VwVw(p_dh10, sm[0]), p_wshi, sm[4], v_zero);
            sb0[15] = Q6_Vqf32_vadd_Vqf32Vqf32(p_al0, ah);
            ah = q4st_half_fold2(Q6_Vw_vsub_VwVw(p_dh01, sm[1]), Q6_Vw_vsub_VwVw(p_dh11, sm[1]), p_wshi, sm[5], v_zero);
            sb1[15] = Q6_Vqf32_vadd_Vqf32Vqf32(p_al1, ah);
            ah = q4st_half_fold2(Q6_Vw_vsub_VwVw(p_dh02, sm[2]), Q6_Vw_vsub_VwVw(p_dh12, sm[2]), p_wshi, sm[6], v_zero);
            sb2[15] = Q6_Vqf32_vadd_Vqf32Vqf32(p_al2, ah);
            ah = q4st_half_fold2(Q6_Vw_vsub_VwVw(p_dh03, sm[3]), Q6_Vw_vsub_VwVw(p_dh13, sm[3]), p_wshi, sm[7], v_zero);
            sb3[15] = Q6_Vqf32_vadd_Vqf32Vqf32(p_al3, ah);
        }

        for (uint32_t t = 0u; t < 4u; t++) {
            const HVX_Vector *sb = scr->s_buf[t];
            HVX_Vector o0 = q4s_fold16(q4s_fold32(sb[0], sb[1]),   q4s_fold32(sb[2], sb[3]));
            HVX_Vector o1 = q4s_fold16(q4s_fold32(sb[4], sb[5]),   q4s_fold32(sb[6], sb[7]));
            HVX_Vector o2 = q4s_fold16(q4s_fold32(sb[8], sb[9]),   q4s_fold32(sb[10], sb[11]));
            HVX_Vector o3 = q4s_fold16(q4s_fold32(sb[12], sb[13]), q4s_fold32(sb[14], sb[15]));
            hvx_store_unaligned(out + (size_t)t * out_stride + (blk << 5),
                q4s_fold4_sf(q4s_fold8(o0, o1), q4s_fold8(o2, o3)));
        }
        qv += 256u;
        scv += 32u;
    }
}

__attribute__((noinline))
static void q4st_2048_2x2_blk32(
    const HVX_Vector * __restrict qv,
    const HVX_Vector * __restrict scv,
    q4st_thr_scratch_t * __restrict scr,
    float * __restrict out, uint32_t out_stride, uint32_t n_blocks32
) {
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector * __restrict sb0 = scr->s_buf[0];
    HVX_Vector * __restrict sb1 = scr->s_buf[1];
    const HVX_Vector *xt0 = scr->act.a2.xt_p8[0];
    const HVX_Vector *xt1 = scr->act.a2.xt_p8[1];
    const HVX_Vector *sm  = &scr->act.a2.sb_meta[0];
    Q4ST_BARRIER_PTR2(sm, xt0);

    for (uint32_t blk = 0u; blk < n_blocks32; blk++) {
        HVX_Vector p_dh00, p_dh01, p_dh10, p_dh11;
        HVX_Vector p_al0, p_al1, p_wshi;

        {
            const HVX_Vector *q0 = qv, *q1 = qv + 8u;
            HVX_VectorPair wsp = Q6_W_vdeal_VVR(scv[1], scv[0], -64);
            HVX_Vector ws_lo = Q6_V_lo_W(wsp);
            p_wshi = Q6_V_hi_W(wsp);
            HVX_Vector d00, d01, d10, d11;
            Q4ST_DOT22_FIRST(0, -8); Q4ST_DOT22_ACC(1, -6); Q4ST_DOT22_ACC(2, -4); Q4ST_DOT22_ACC(3, -2);
            Q4ST_BARRIER_PTR2(q0, q1);
            HVX_Vector dl00 = d00, dl01 = d01, dl10 = d10, dl11 = d11;
            Q4ST_DOT22_FIRST(4, 0);
            { HVX_Vector xs = sm[0]; p_al0 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl00, xs), Q6_Vw_vsub_VwVw(dl10, xs), ws_lo, sm[2], v_zero); }
            Q4ST_DOT22_ACC(5, 2);
            Q4ST_DOT22_ACC(6, 4);
            { HVX_Vector xs = sm[1]; p_al1 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl01, xs), Q6_Vw_vsub_VwVw(dl11, xs), ws_lo, sm[3], v_zero); }
            Q4ST_DOT22_ACC(7, 6);
            p_dh00 = d00; p_dh01 = d01; p_dh10 = d10; p_dh11 = d11;
        }

        Q4ST_NO_UNROLL
        for (uint32_t g2 = 1u; g2 < 16u; g2++) {
            const HVX_Vector *q0 = qv + g2 * 16u;
            const HVX_Vector *q1 = q0 + 8u;
            HVX_Vector d00, d01, d10, d11;

            Q4ST_DOT22_FIRST(0, -8);
            {
                HVX_Vector xs = sm[4];
                HVX_Vector ah = q4st_half_fold2(Q6_Vw_vsub_VwVw(p_dh00, xs), Q6_Vw_vsub_VwVw(p_dh10, xs), p_wshi, sm[6], v_zero);
                sb0[g2 - 1u] = Q6_Vqf32_vadd_Vqf32Vqf32(p_al0, ah);
            }
            Q4ST_DOT22_ACC(1, -6);
            Q4ST_DOT22_ACC(2, -4);
            {
                HVX_Vector xs = sm[5];
                HVX_Vector ah = q4st_half_fold2(Q6_Vw_vsub_VwVw(p_dh01, xs), Q6_Vw_vsub_VwVw(p_dh11, xs), p_wshi, sm[7], v_zero);
                sb1[g2 - 1u] = Q6_Vqf32_vadd_Vqf32Vqf32(p_al1, ah);
            }
            Q4ST_DOT22_ACC(3, -2);
            Q4ST_BARRIER_PTR2(q0, q1);

            HVX_Vector dl00 = d00, dl01 = d01, dl10 = d10, dl11 = d11;
            HVX_VectorPair wsp = Q6_W_vdeal_VVR(scv[2u * g2 + 1u], scv[2u * g2], -64);
            HVX_Vector ws_lo = Q6_V_lo_W(wsp);
            p_wshi = Q6_V_hi_W(wsp);

            Q4ST_DOT22_FIRST(4, 0);
            { HVX_Vector xs = sm[0]; p_al0 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl00, xs), Q6_Vw_vsub_VwVw(dl10, xs), ws_lo, sm[2], v_zero); }
            Q4ST_DOT22_ACC(5, 2);
            Q4ST_DOT22_ACC(6, 4);
            { HVX_Vector xs = sm[1]; p_al1 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl01, xs), Q6_Vw_vsub_VwVw(dl11, xs), ws_lo, sm[3], v_zero); }
            Q4ST_DOT22_ACC(7, 6);
            p_dh00 = d00; p_dh01 = d01; p_dh10 = d10; p_dh11 = d11;
        }

        {
            HVX_Vector ah;
            ah = q4st_half_fold2(Q6_Vw_vsub_VwVw(p_dh00, sm[4]), Q6_Vw_vsub_VwVw(p_dh10, sm[4]), p_wshi, sm[6], v_zero);
            sb0[15] = Q6_Vqf32_vadd_Vqf32Vqf32(p_al0, ah);
            ah = q4st_half_fold2(Q6_Vw_vsub_VwVw(p_dh01, sm[5]), Q6_Vw_vsub_VwVw(p_dh11, sm[5]), p_wshi, sm[7], v_zero);
            sb1[15] = Q6_Vqf32_vadd_Vqf32Vqf32(p_al1, ah);
        }

        for (uint32_t t = 0u; t < 2u; t++) {
            const HVX_Vector *sb = scr->s_buf[t];
            HVX_Vector o0 = q4s_fold16(q4s_fold32(sb[0], sb[1]),   q4s_fold32(sb[2], sb[3]));
            HVX_Vector o1 = q4s_fold16(q4s_fold32(sb[4], sb[5]),   q4s_fold32(sb[6], sb[7]));
            HVX_Vector o2 = q4s_fold16(q4s_fold32(sb[8], sb[9]),   q4s_fold32(sb[10], sb[11]));
            HVX_Vector o3 = q4s_fold16(q4s_fold32(sb[12], sb[13]), q4s_fold32(sb[14], sb[15]));
            hvx_store_unaligned(out + (size_t)t * out_stride + (blk << 5),
                q4s_fold4_sf(q4s_fold8(o0, o1), q4s_fold8(o2, o3)));
        }
        qv += 256u;
        scv += 32u;
    }
}

__attribute__((noinline))
static void q4st_2048_4x1_blk32(
    const HVX_Vector * __restrict qv,
    const HVX_Vector * __restrict scv,
    q4st_thr_scratch_t * __restrict scr,
    float * __restrict out, uint32_t n_blocks32
) {
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector * __restrict q_buf = scr->s_buf[0];
    const HVX_Vector *xt0 = scr->act.a1.xt_p8;
    const HVX_Vector *sm  = &scr->act.a1.sb_meta[0];
    Q4ST_BARRIER_PTR2(sm, xt0);

    for (uint32_t blk = 0u; blk < n_blocks32; blk++) {
        HVX_Vector p_dh0, p_dh1, p_dh2, p_dh3;
        HVX_Vector p_al01, p_al23, p_wshi01, p_wshi23;

        {
            const HVX_Vector *q0 = qv, *q1 = qv + 8u, *q2 = qv + 16u, *q3 = qv + 24u;
            HVX_VectorPair wp01 = Q6_W_vdeal_VVR(scv[1], scv[0], -64);
            HVX_VectorPair wp23 = Q6_W_vdeal_VVR(scv[3], scv[2], -64);
            HVX_Vector ws_lo01 = Q6_V_lo_W(wp01); p_wshi01 = Q6_V_hi_W(wp01);
            HVX_Vector ws_lo23 = Q6_V_lo_W(wp23); p_wshi23 = Q6_V_hi_W(wp23);
            HVX_Vector d0, d1, d2, d3;
            Q4ST_DOT41_PAIR_FIRST(0, -8); Q4ST_DOT41_PAIR_ACC(2, -4);
            Q4ST_BARRIER_PTR4(q0, q1, q2, q3);
            HVX_Vector dl0 = d0, dl1 = d1, dl2 = d2, dl3 = d3;
            Q4ST_DOT41_PAIR_FIRST(4, 0);
            { HVX_Vector xs = sm[0]; p_al01 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl0, xs), Q6_Vw_vsub_VwVw(dl1, xs), ws_lo01, sm[1], v_zero); }
            Q4ST_DOT41_PAIR_ACC(6, 4);
            { HVX_Vector xs = sm[0]; p_al23 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl2, xs), Q6_Vw_vsub_VwVw(dl3, xs), ws_lo23, sm[1], v_zero); }
            p_dh0 = d0; p_dh1 = d1; p_dh2 = d2; p_dh3 = d3;
        }

        Q4ST_NO_UNROLL
        for (uint32_t g4 = 1u; g4 < 8u; g4++) {
            const HVX_Vector *q0 = qv + g4 * 32u;
            const HVX_Vector *q1 = q0 + 8u;
            const HVX_Vector *q2 = q0 + 16u;
            const HVX_Vector *q3 = q0 + 24u;
            HVX_Vector d0, d1, d2, d3;
            HVX_Vector s01, s23;

            Q4ST_DOT41_PAIR_FIRST(0, -8);
            {
                HVX_Vector xs = sm[2];
                HVX_Vector ah = q4st_half_fold2(Q6_Vw_vsub_VwVw(p_dh0, xs), Q6_Vw_vsub_VwVw(p_dh1, xs), p_wshi01, sm[3], v_zero);
                s01 = Q6_Vqf32_vadd_Vqf32Vqf32(p_al01, ah);
            }
            Q4ST_DOT41_PAIR_ACC(2, -4);
            {
                HVX_Vector xs = sm[2];
                HVX_Vector ah = q4st_half_fold2(Q6_Vw_vsub_VwVw(p_dh2, xs), Q6_Vw_vsub_VwVw(p_dh3, xs), p_wshi23, sm[3], v_zero);
                s23 = Q6_Vqf32_vadd_Vqf32Vqf32(p_al23, ah);
            }
            q_buf[g4 - 1u] = q4s_fold32(s01, s23);
            Q4ST_BARRIER_PTR4(q0, q1, q2, q3);

            HVX_Vector dl0 = d0, dl1 = d1, dl2 = d2, dl3 = d3;
            HVX_VectorPair wp01 = Q6_W_vdeal_VVR(scv[4u * g4 + 1u], scv[4u * g4 + 0u], -64);
            HVX_VectorPair wp23 = Q6_W_vdeal_VVR(scv[4u * g4 + 3u], scv[4u * g4 + 2u], -64);
            HVX_Vector ws_lo01 = Q6_V_lo_W(wp01); p_wshi01 = Q6_V_hi_W(wp01);
            HVX_Vector ws_lo23 = Q6_V_lo_W(wp23); p_wshi23 = Q6_V_hi_W(wp23);

            Q4ST_DOT41_PAIR_FIRST(4, 0);
            { HVX_Vector xs = sm[0]; p_al01 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl0, xs), Q6_Vw_vsub_VwVw(dl1, xs), ws_lo01, sm[1], v_zero); }
            Q4ST_DOT41_PAIR_ACC(6, 4);
            { HVX_Vector xs = sm[0]; p_al23 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl2, xs), Q6_Vw_vsub_VwVw(dl3, xs), ws_lo23, sm[1], v_zero); }
            p_dh0 = d0; p_dh1 = d1; p_dh2 = d2; p_dh3 = d3;
        }

        {
            HVX_Vector xs = sm[2];
            HVX_Vector ah01 = q4st_half_fold2(Q6_Vw_vsub_VwVw(p_dh0, xs), Q6_Vw_vsub_VwVw(p_dh1, xs), p_wshi01, sm[3], v_zero);
            HVX_Vector ah23 = q4st_half_fold2(Q6_Vw_vsub_VwVw(p_dh2, xs), Q6_Vw_vsub_VwVw(p_dh3, xs), p_wshi23, sm[3], v_zero);
            q_buf[7] = q4s_fold32(Q6_Vqf32_vadd_Vqf32Vqf32(p_al01, ah01), Q6_Vqf32_vadd_Vqf32Vqf32(p_al23, ah23));
        }

        HVX_Vector o0 = q4s_fold16(q_buf[0], q_buf[1]);
        HVX_Vector o1 = q4s_fold16(q_buf[2], q_buf[3]);
        HVX_Vector o2 = q4s_fold16(q_buf[4], q_buf[5]);
        HVX_Vector o3 = q4s_fold16(q_buf[6], q_buf[7]);
        hvx_store_unaligned(out + (blk << 5), q4s_fold4_sf(q4s_fold8(o0, o1), q4s_fold8(o2, o3)));
        qv += 256u;
        scv += 32u;
    }
}

__attribute__((noinline))
static void q4st_2048_rem(
    const uint8_t *qs_base, const uint16_t *sc_base,
    const uint8_t *xb_base, size_t xb_stride,
    const uint16_t (*xb_sc)[512], const int32_t (*xb_sum)[512],
    float *out, uint32_t out_stride, uint32_t r0, uint32_t r1, uint32_t t0, uint32_t rem_t
) {
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    for (uint32_t t = 0u; t < rem_t; t++) {
        uint32_t tok = t0 + t;
        const HVX_Vector *xt = (const HVX_Vector *)(xb_base + (size_t)tok * xb_stride);
        HVX_Vector xs_lo = *(const HVX_Vector *)&xb_sum[tok][0];
        HVX_Vector xs_hi = *(const HVX_Vector *)&xb_sum[tok][32];
        HVX_Vector xsc0  = *(const HVX_Vector *)&xb_sc[tok][0];
        HVX_VectorPair xp = Q6_W_vdeal_VVR(xsc0, xsc0, -64);
        HVX_Vector xsc_lo = Q6_V_lo_W(xp);
        HVX_Vector xsc_hi = Q6_V_hi_W(xp);
        float *dst = out + (size_t)tok * out_stride;

        for (uint32_t r = r0; r < r1; r++) {
            const HVX_Vector *qr = (const HVX_Vector *)(qs_base + (size_t)r * 1024u);
            HVX_Vector ws = q4st_load_128_safe(sc_base + (size_t)r * 64u);
            HVX_VectorPair wsp = Q6_W_vdeal_VVR(ws, ws, -64);
            HVX_Vector dl = Q6_V_vzero(), dh = Q6_V_vzero();
            for (uint32_t j = 0u; j < 4u; j++) {
                HVX_Vector w = qr[j];
                dl = Q6_Vw_vrmpyacc_VwVubVb(dl, Q6_V_vand_VV(w, v_0f), xt[2u * j]);
                dl = Q6_Vw_vrmpyacc_VwVubVb(dl, Q6_Vub_vlsr_VubR(w, 4), xt[2u * j + 1u]);
            }
            for (uint32_t j = 4u; j < 8u; j++) {
                HVX_Vector w = qr[j];
                dh = Q6_Vw_vrmpyacc_VwVubVb(dh, Q6_V_vand_VV(w, v_0f), xt[2u * j]);
                dh = Q6_Vw_vrmpyacc_VwVubVb(dh, Q6_Vub_vlsr_VubR(w, 4), xt[2u * j + 1u]);
            }
            HVX_Vector dl_s = Q6_Vw_vsub_VwVw(dl, xs_lo);
            HVX_Vector dh_s = Q6_Vw_vsub_VwVw(dh, xs_hi);
            HVX_Vector al = q4st_half_fold2(dl_s, dl_s, Q6_V_lo_W(wsp), xsc_lo, v_zero);
            HVX_Vector ah = q4st_half_fold2(dh_s, dh_s, Q6_V_hi_W(wsp), xsc_hi, v_zero);
            HVX_Vector s = Q6_Vqf32_vadd_Vqf32Vqf32(al, ah);
            q4s_reduce2_store(s, dst + r, 1u);
        }
    }
}

__attribute__((noinline))
static void q4st_2560_2x4_blk32(
    const HVX_Vector * __restrict qv,
    const HVX_Vector * __restrict scv,
    q4st_thr_scratch_t * __restrict scr,
    float * __restrict out, uint32_t out_stride, uint32_t n_blocks32
) {
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_m0 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 96);
    HVX_Vector v_m1 = Q6_V_vror_VR(v_m0, 96);
    HVX_Vector v_m2 = Q6_V_vror_VR(v_m0, 64);
    HVX_Vector v_m3 = Q6_V_vror_VR(v_m0, 32);

    const HVX_Vector *xt0 = scr->act.a4.xt_p8[0];
    const HVX_Vector *xt1 = scr->act.a4.xt_p8[1];
    const HVX_Vector *xt2 = scr->act.a4.xt_p8[2];
    const HVX_Vector *xt3 = scr->act.a4.xt_p8[3];
    const HVX_Vector *sm  = &scr->act.a4.sb_meta[8];
    const HVX_Vector *xtt = &scr->act.a4.xt_tail[8];
    const HVX_Vector *tm  = &scr->act.a4.tail_meta[0];
    HVX_Vector * __restrict wsa = scr->wsa;
    HVX_Vector * __restrict tq0 = scr->s_buf[0];
    HVX_Vector * __restrict tq1 = scr->s_buf[1];
    Q4ST_BARRIER_PTR3(sm, xtt, tm);

    for (uint32_t blk = 0u; blk < n_blocks32; blk++) {
        Q4ST_NO_UNROLL
        for (uint32_t k = 0u; k < 8u; k++) {
            const HVX_Vector *sv = scv + k * 5u;
            HVX_Vector s0 = sv[0], s1 = sv[1], s2 = sv[2], s3 = sv[3], s4 = sv[4];
            HVX_Vector ws1 = Q6_V_valign_VVR(s2, s1, 32);
            HVX_Vector ws2 = Q6_V_valign_VVR(s3, s2, 64);
            HVX_Vector ws3 = Q6_V_valign_VVR(s4, s3, 96);
            HVX_VectorPair p01 = Q6_W_vdeal_VVR(ws1, s0, -64);
            HVX_VectorPair p23 = Q6_W_vdeal_VVR(ws3, ws2, -64);
            uint32_t b0 = 6u * k;
            wsa[b0 + 0u] = Q6_V_lo_W(p01); wsa[b0 + 1u] = Q6_V_hi_W(p01);
            wsa[b0 + 3u] = Q6_V_lo_W(p23); wsa[b0 + 4u] = Q6_V_hi_W(p23);
            HVX_Vector t01 = Q6_V_vor_VV(Q6_V_vand_VV(s1, v_m0), Q6_V_vand_VV(s2, v_m1));
            wsa[b0 + 2u] = Q6_V_vor_VV(t01, Q6_V_vror_VR(t01, 64));
            HVX_Vector t23 = Q6_V_vor_VV(Q6_V_vand_VV(s3, v_m2), Q6_V_vand_VV(s4, v_m3));
            wsa[b0 + 5u] = Q6_V_vor_VV(t23, Q6_V_vror_VR(t23, 64));
        }

        HVX_Vector p_q0_01_raw, p_q2_01, p_q13_01;
        HVX_Vector p_al2, p_al3;
        HVX_Vector p_dh02, p_dh12, p_dh03, p_dh13;
        HVX_Vector p_dt0, p_dt1, p_dt2, p_dt3;

        {
            const HVX_Vector *q0 = qv + 4u, *q1 = qv + 14u;
            HVX_Vector d00, d01, d02, d03, d10, d11, d12, d13;
            Q4ST_DOT24_FIRST(-4, -8); Q4ST_DOT24_ACC(-3, -6); Q4ST_DOT24_ACC(-2, -4); Q4ST_DOT24_ACC(-1, -2);
            Q4ST_BARRIER_PTR2(q0, q1);
            HVX_Vector dl00 = d00, dl01 = d01, dl02 = d02, dl03 = d03;
            HVX_Vector dl10 = d10, dl11 = d11, dl12 = d12, dl13 = d13;
            HVX_Vector ws_lo = wsa[0], ws_hi = wsa[1];
            HVX_Vector al0, al1;
            Q4ST_DOT24_FIRST(0, 0);
            { HVX_Vector xs = sm[-8]; al0 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl00, xs), Q6_Vw_vsub_VwVw(dl10, xs), ws_lo, sm[-4], v_zero); }
            Q4ST_DOT24_ACC(1, 2);
            { HVX_Vector xs = sm[-7]; al1 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl01, xs), Q6_Vw_vsub_VwVw(dl11, xs), ws_lo, sm[-3], v_zero); }
            Q4ST_DOT24_ACC(2, 4);
            { HVX_Vector xs = sm[-6]; p_al2 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl02, xs), Q6_Vw_vsub_VwVw(dl12, xs), ws_lo, sm[-2], v_zero); }
            Q4ST_DOT24_ACC(3, 6);
            { HVX_Vector xs = sm[-5]; p_al3 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl03, xs), Q6_Vw_vsub_VwVw(dl13, xs), ws_lo, sm[-1], v_zero); }
            Q4ST_BARRIER_PTR2(q0, q1);
            HVX_Vector dh00 = d00, dh01 = d01;
            p_dh02 = d02; p_dh03 = d03;
            HVX_Vector dh10 = d10, dh11 = d11;
            p_dh12 = d12; p_dh13 = d13;
            HVX_Vector ah0, ah1;
            Q4ST_DOT24T_FIRST(4, -8);
            { HVX_Vector xs = sm[0]; ah0 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dh00, xs), Q6_Vw_vsub_VwVw(dh10, xs), ws_hi, sm[4], v_zero); }
            Q4ST_DOT24T_ACC(5, 0);
            { HVX_Vector xs = sm[1]; ah1 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dh01, xs), Q6_Vw_vsub_VwVw(dh11, xs), ws_hi, sm[5], v_zero); }
            {
                HVX_VectorPair q_lo = Q6_W_vdeal_VVR(al1, al0, -32);
                HVX_VectorPair q_hi = Q6_W_vdeal_VVR(ah1, ah0, -32);
                p_q0_01_raw = Q6_V_lo_W(q_lo);
                HVX_Vector q1_01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(q_lo), v_zero), v_zero);
                p_q2_01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q_hi), v_zero), v_zero);
                HVX_Vector q3_01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(q_hi), v_zero), v_zero);
                p_q13_01 = Q6_Vqf32_vadd_Vqf32Vqf32(q1_01, q3_01);
            }
            {
                HVX_VectorPair p0 = Q6_W_vdeal_VVR(d10, d00, -64); p_dt0 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(p0), Q6_V_hi_W(p0));
                HVX_VectorPair p1 = Q6_W_vdeal_VVR(d11, d01, -64); p_dt1 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(p1), Q6_V_hi_W(p1));
                HVX_VectorPair p2 = Q6_W_vdeal_VVR(d12, d02, -64); p_dt2 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(p2), Q6_V_hi_W(p2));
                HVX_VectorPair p3 = Q6_W_vdeal_VVR(d13, d03, -64); p_dt3 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(p3), Q6_V_hi_W(p3));
            }
        }

        Q4ST_NO_UNROLL
        for (uint32_t g2 = 1u; g2 < 16u; g2++) {
            const HVX_Vector *q0 = qv + g2 * 20u + 4u;
            const HVX_Vector *q1 = q0 + 10u;
            HVX_Vector p_wshi = wsa[3u * (g2 - 1u) + 1u];
            HVX_Vector p_wst  = wsa[3u * (g2 - 1u) + 2u];
            HVX_Vector d00, d01, d02, d03, d10, d11, d12, d13;
            HVX_Vector ah2, ah3;

            Q4ST_DOT24_FIRST(-4, -8);
            {
                HVX_Vector dt0 = Q6_Vw_vsub_VwVw(p_dt0, tm[0]);
                HVX_Vector dt1 = Q6_Vw_vsub_VwVw(p_dt1, tm[1]);
                HVX_VectorPair eo = Q6_W_vdeal_VVR(dt1, dt0, -4);
                HVX_VectorPair sc_p = Q6_Wqf32_vmpy_VhfVhf(p_wst, tm[4]);
                HVX_Vector pe = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_p)));
                HVX_Vector po = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_p)));
                HVX_Vector q0_01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(p_q0_01_raw, pe), po);
                tq0[g2 - 1u] = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(q0_01, p_q2_01), p_q13_01);
            }
            Q4ST_DOT24_ACC(-3, -6);
            { HVX_Vector xs = sm[2]; ah2 = q4st_half_fold2(Q6_Vw_vsub_VwVw(p_dh02, xs), Q6_Vw_vsub_VwVw(p_dh12, xs), p_wshi, sm[6], v_zero); }
            Q4ST_DOT24_ACC(-2, -4);
            { HVX_Vector xs = sm[3]; ah3 = q4st_half_fold2(Q6_Vw_vsub_VwVw(p_dh03, xs), Q6_Vw_vsub_VwVw(p_dh13, xs), p_wshi, sm[7], v_zero); }
            Q4ST_DOT24_ACC(-1, -2);
            {
                HVX_Vector dt2 = Q6_Vw_vsub_VwVw(p_dt2, tm[2]);
                HVX_Vector dt3 = Q6_Vw_vsub_VwVw(p_dt3, tm[3]);
                HVX_VectorPair eo = Q6_W_vdeal_VVR(dt3, dt2, -4);
                HVX_VectorPair sc_p = Q6_Wqf32_vmpy_VhfVhf(p_wst, tm[5]);
                HVX_Vector pe = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_p)));
                HVX_Vector po = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_p)));
                HVX_VectorPair q_lo = Q6_W_vdeal_VVR(p_al3, p_al2, -32);
                HVX_Vector q0_23 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q_lo), pe), po);
                HVX_Vector q1_23 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(q_lo), v_zero), v_zero);
                tq1[g2 - 1u] = q4st_merge_hi_fold(q0_23, q1_23, ah2, ah3, v_zero);
            }
            Q4ST_BARRIER_PTR2(q0, q1);

            HVX_Vector dl00 = d00, dl01 = d01, dl02 = d02, dl03 = d03;
            HVX_Vector dl10 = d10, dl11 = d11, dl12 = d12, dl13 = d13;
            HVX_Vector ws_lo = wsa[3u * g2 + 0u];
            HVX_Vector al0, al1;
            Q4ST_DOT24_FIRST(0, 0);
            { HVX_Vector xs = sm[-8]; al0 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl00, xs), Q6_Vw_vsub_VwVw(dl10, xs), ws_lo, sm[-4], v_zero); }
            Q4ST_DOT24_ACC(1, 2);
            { HVX_Vector xs = sm[-7]; al1 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl01, xs), Q6_Vw_vsub_VwVw(dl11, xs), ws_lo, sm[-3], v_zero); }
            Q4ST_DOT24_ACC(2, 4);
            { HVX_Vector xs = sm[-6]; p_al2 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl02, xs), Q6_Vw_vsub_VwVw(dl12, xs), ws_lo, sm[-2], v_zero); }
            Q4ST_DOT24_ACC(3, 6);
            { HVX_Vector xs = sm[-5]; p_al3 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl03, xs), Q6_Vw_vsub_VwVw(dl13, xs), ws_lo, sm[-1], v_zero); }

            HVX_Vector dh00 = d00, dh01 = d01;
            p_dh02 = d02; p_dh03 = d03;
            HVX_Vector dh10 = d10, dh11 = d11;
            p_dh12 = d12; p_dh13 = d13;
            HVX_Vector ws_hi = wsa[3u * g2 + 1u];
            HVX_Vector ah0, ah1;
            Q4ST_DOT24T_FIRST(4, -8);
            { HVX_Vector xs = sm[0]; ah0 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dh00, xs), Q6_Vw_vsub_VwVw(dh10, xs), ws_hi, sm[4], v_zero); }
            Q4ST_DOT24T_ACC(5, 0);
            { HVX_Vector xs = sm[1]; ah1 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dh01, xs), Q6_Vw_vsub_VwVw(dh11, xs), ws_hi, sm[5], v_zero); }
            {
                HVX_VectorPair q_lo = Q6_W_vdeal_VVR(al1, al0, -32);
                HVX_VectorPair q_hi = Q6_W_vdeal_VVR(ah1, ah0, -32);
                p_q0_01_raw = Q6_V_lo_W(q_lo);
                HVX_Vector q1_01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(q_lo), v_zero), v_zero);
                p_q2_01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q_hi), v_zero), v_zero);
                HVX_Vector q3_01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(q_hi), v_zero), v_zero);
                p_q13_01 = Q6_Vqf32_vadd_Vqf32Vqf32(q1_01, q3_01);
            }
            {
                HVX_VectorPair p0 = Q6_W_vdeal_VVR(d10, d00, -64); p_dt0 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(p0), Q6_V_hi_W(p0));
                HVX_VectorPair p1 = Q6_W_vdeal_VVR(d11, d01, -64); p_dt1 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(p1), Q6_V_hi_W(p1));
                HVX_VectorPair p2 = Q6_W_vdeal_VVR(d12, d02, -64); p_dt2 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(p2), Q6_V_hi_W(p2));
                HVX_VectorPair p3 = Q6_W_vdeal_VVR(d13, d03, -64); p_dt3 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(p3), Q6_V_hi_W(p3));
            }
        }

        {
            HVX_Vector p_wshi = wsa[3u * 15u + 1u];
            HVX_Vector p_wst  = wsa[3u * 15u + 2u];
            {
                HVX_Vector dt0 = Q6_Vw_vsub_VwVw(p_dt0, tm[0]);
                HVX_Vector dt1 = Q6_Vw_vsub_VwVw(p_dt1, tm[1]);
                HVX_VectorPair eo = Q6_W_vdeal_VVR(dt1, dt0, -4);
                HVX_VectorPair sc_p = Q6_Wqf32_vmpy_VhfVhf(p_wst, tm[4]);
                HVX_Vector pe = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_p)));
                HVX_Vector po = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_p)));
                HVX_Vector q0_01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(p_q0_01_raw, pe), po);
                tq0[15] = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(q0_01, p_q2_01), p_q13_01);
            }
            HVX_Vector ah2 = q4st_half_fold2(Q6_Vw_vsub_VwVw(p_dh02, sm[2]), Q6_Vw_vsub_VwVw(p_dh12, sm[2]), p_wshi, sm[6], v_zero);
            HVX_Vector ah3 = q4st_half_fold2(Q6_Vw_vsub_VwVw(p_dh03, sm[3]), Q6_Vw_vsub_VwVw(p_dh13, sm[3]), p_wshi, sm[7], v_zero);
            {
                HVX_Vector dt2 = Q6_Vw_vsub_VwVw(p_dt2, tm[2]);
                HVX_Vector dt3 = Q6_Vw_vsub_VwVw(p_dt3, tm[3]);
                HVX_VectorPair eo = Q6_W_vdeal_VVR(dt3, dt2, -4);
                HVX_VectorPair sc_p = Q6_Wqf32_vmpy_VhfVhf(p_wst, tm[5]);
                HVX_Vector pe = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_p)));
                HVX_Vector po = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_p)));
                HVX_VectorPair q_lo = Q6_W_vdeal_VVR(p_al3, p_al2, -32);
                HVX_Vector q0_23 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q_lo), pe), po);
                HVX_Vector q1_23 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(q_lo), v_zero), v_zero);
                tq1[15] = q4st_merge_hi_fold(q0_23, q1_23, ah2, ah3, v_zero);
            }
        }

        HVX_Vector * __restrict qa = wsa;
        HVX_Vector * __restrict qb = wsa + 8u;
        for (uint32_t pair_t = 0u; pair_t < 2u; pair_t++) {
            const HVX_Vector *tq = scr->s_buf[pair_t];
            for (uint32_t k = 0u; k < 8u; k++) {
                HVX_VectorPair p = Q6_W_vdeal_VVR(tq[2u * k + 1u], tq[2u * k], -64);
                qa[k] = Q6_V_lo_W(p);
                qb[k] = Q6_V_hi_W(p);
            }
            HVX_Vector o0 = q4s_fold16(qa[0], qa[1]), o1 = q4s_fold16(qa[2], qa[3]);
            HVX_Vector o2 = q4s_fold16(qa[4], qa[5]), o3 = q4s_fold16(qa[6], qa[7]);
            hvx_store_unaligned(out + (size_t)(pair_t * 2u + 0u) * out_stride + (blk << 5),
                q4s_fold4_sf(q4s_fold8(o0, o1), q4s_fold8(o2, o3)));
            o0 = q4s_fold16(qb[0], qb[1]); o1 = q4s_fold16(qb[2], qb[3]);
            o2 = q4s_fold16(qb[4], qb[5]); o3 = q4s_fold16(qb[6], qb[7]);
            hvx_store_unaligned(out + (size_t)(pair_t * 2u + 1u) * out_stride + (blk << 5),
                q4s_fold4_sf(q4s_fold8(o0, o1), q4s_fold8(o2, o3)));
        }
        qv += 320u;
        scv += 40u;
    }
}

__attribute__((noinline))
static void q4st_2560_2x2_blk32(
    const HVX_Vector * __restrict qv,
    const HVX_Vector * __restrict scv,
    q4st_thr_scratch_t * __restrict scr,
    float * __restrict out, uint32_t out_stride, uint32_t n_blocks32
) {
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_m0 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 96);
    HVX_Vector v_m1 = Q6_V_vror_VR(v_m0, 96);
    HVX_Vector v_m2 = Q6_V_vror_VR(v_m0, 64);
    HVX_Vector v_m3 = Q6_V_vror_VR(v_m0, 32);
    HVX_Vector * __restrict tmp_q = scr->s_buf[0];
    HVX_Vector * __restrict wsa   = scr->wsa;
    const HVX_Vector *xt0 = scr->act.a2.xt_p8[0];
    const HVX_Vector *xt1 = scr->act.a2.xt_p8[1];
    const HVX_Vector *sm  = &scr->act.a2.sb_meta[0];
    const HVX_Vector *xtt = &scr->act.a2.xt_tail[0];
    const HVX_Vector *tm  = &scr->act.a2.tail_meta[0];
    Q4ST_BARRIER_PTR3(sm, xtt, tm);

    for (uint32_t blk = 0u; blk < n_blocks32; blk++) {
        Q4ST_NO_UNROLL
        for (uint32_t k = 0u; k < 8u; k++) {
            const HVX_Vector *sv = scv + k * 5u;
            HVX_Vector s0 = sv[0], s1 = sv[1], s2 = sv[2], s3 = sv[3], s4 = sv[4];
            HVX_Vector ws1 = Q6_V_valign_VVR(s2, s1, 32);
            HVX_Vector ws2 = Q6_V_valign_VVR(s3, s2, 64);
            HVX_Vector ws3 = Q6_V_valign_VVR(s4, s3, 96);
            HVX_VectorPair p01 = Q6_W_vdeal_VVR(ws1, s0, -64);
            HVX_VectorPair p23 = Q6_W_vdeal_VVR(ws3, ws2, -64);
            uint32_t b0 = 6u * k;
            wsa[b0 + 0u] = Q6_V_lo_W(p01); wsa[b0 + 1u] = Q6_V_hi_W(p01);
            wsa[b0 + 3u] = Q6_V_lo_W(p23); wsa[b0 + 4u] = Q6_V_hi_W(p23);
            HVX_Vector t01 = Q6_V_vor_VV(Q6_V_vand_VV(s1, v_m0), Q6_V_vand_VV(s2, v_m1));
            wsa[b0 + 2u] = Q6_V_vor_VV(t01, Q6_V_vror_VR(t01, 64));
            HVX_Vector t23 = Q6_V_vor_VV(Q6_V_vand_VV(s3, v_m2), Q6_V_vand_VV(s4, v_m3));
            wsa[b0 + 5u] = Q6_V_vor_VV(t23, Q6_V_vror_VR(t23, 64));
        }

        HVX_Vector p_dh00, p_dh01, p_dh10, p_dh11;
        HVX_Vector p_q0_01, p_q1_01;

        {
            const HVX_Vector *q0 = qv + 4u, *q1 = qv + 14u;
            HVX_Vector ws_lo = wsa[0], ws_tail = wsa[2];
            HVX_Vector d00, d01, d10, d11;
            Q4ST_DOT22_FIRST(-4, -8); Q4ST_DOT22_ACC(-3, -6); Q4ST_DOT22_ACC(-2, -4); Q4ST_DOT22_ACC(-1, -2);
            Q4ST_BARRIER_PTR2(q0, q1);

            HVX_Vector dl00 = d00, dl01 = d01, dl10 = d10, dl11 = d11;
            HVX_Vector al0, al1;
            Q4ST_DOT22T_FIRST(4, 0);
            { HVX_Vector xs = sm[0]; al0 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl00, xs), Q6_Vw_vsub_VwVw(dl10, xs), ws_lo, sm[2], v_zero); }
            Q4ST_DOT22T_ACC(5, 4);
            { HVX_Vector xs = sm[1]; al1 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl01, xs), Q6_Vw_vsub_VwVw(dl11, xs), ws_lo, sm[3], v_zero); }
            Q4ST_BARRIER_PTR2(q0, q1);

            HVX_Vector dt00 = d00, dt01 = d01, dt10 = d10, dt11 = d11;
            HVX_VectorPair eo01, sc_p01;
            Q4ST_DOT22_FIRST(0, 0);
            {
                HVX_VectorPair p0 = Q6_W_vdeal_VVR(dt10, dt00, -64);
                HVX_VectorPair p1 = Q6_W_vdeal_VVR(dt11, dt01, -64);
                HVX_Vector dt0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(Q6_V_lo_W(p0), Q6_V_hi_W(p0)), tm[0]);
                HVX_Vector dt1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(Q6_V_lo_W(p1), Q6_V_hi_W(p1)), tm[1]);
                eo01 = Q6_W_vdeal_VVR(dt1, dt0, -4);
                sc_p01 = Q6_Wqf32_vmpy_VhfVhf(ws_tail, tm[2]);
            }
            Q4ST_DOT22_ACC(1, 2);
            Q4ST_DOT22_ACC(2, 4);
            {
                HVX_Vector pe = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_lo_W(eo01)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_p01)));
                HVX_Vector po = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_hi_W(eo01)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_p01)));
                HVX_VectorPair q_lo = Q6_W_vdeal_VVR(al1, al0, -32);
                p_q0_01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q_lo), pe), po);
                p_q1_01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(q_lo), v_zero), v_zero);
            }
            Q4ST_DOT22_ACC(3, 6);
            p_dh00 = d00; p_dh01 = d01; p_dh10 = d10; p_dh11 = d11;
        }

        Q4ST_NO_UNROLL
        for (uint32_t g2 = 1u; g2 < 16u; g2++) {
            const HVX_Vector *q0 = qv + g2 * 20u + 4u;
            const HVX_Vector *q1 = q0 + 10u;
            HVX_Vector p_wshi = wsa[3u * (g2 - 1u) + 1u];
            HVX_Vector d00, d01, d10, d11;
            HVX_Vector ah0, ah1;

            Q4ST_DOT22_FIRST(-4, -8);
            { HVX_Vector xs = sm[4]; ah0 = q4st_half_fold2(Q6_Vw_vsub_VwVw(p_dh00, xs), Q6_Vw_vsub_VwVw(p_dh10, xs), p_wshi, sm[6], v_zero); }
            Q4ST_DOT22_ACC(-3, -6);
            Q4ST_DOT22_ACC(-2, -4);
            { HVX_Vector xs = sm[5]; ah1 = q4st_half_fold2(Q6_Vw_vsub_VwVw(p_dh01, xs), Q6_Vw_vsub_VwVw(p_dh11, xs), p_wshi, sm[7], v_zero); }
            Q4ST_DOT22_ACC(-1, -2);
            tmp_q[g2 - 1u] = q4st_merge_hi_fold(p_q0_01, p_q1_01, ah0, ah1, v_zero);
            Q4ST_BARRIER_PTR2(q0, q1);

            HVX_Vector dl00 = d00, dl01 = d01, dl10 = d10, dl11 = d11;
            HVX_Vector ws_lo = wsa[3u * g2 + 0u], ws_tail = wsa[3u * g2 + 2u];
            HVX_Vector al0, al1;

            Q4ST_DOT22T_FIRST(4, 0);
            { HVX_Vector xs = sm[0]; al0 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl00, xs), Q6_Vw_vsub_VwVw(dl10, xs), ws_lo, sm[2], v_zero); }
            Q4ST_DOT22T_ACC(5, 4);
            { HVX_Vector xs = sm[1]; al1 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl01, xs), Q6_Vw_vsub_VwVw(dl11, xs), ws_lo, sm[3], v_zero); }
            Q4ST_BARRIER_PTR2(q0, q1);

            HVX_Vector dt00 = d00, dt01 = d01, dt10 = d10, dt11 = d11;
            HVX_VectorPair eo01, sc_p01;

            Q4ST_DOT22_FIRST(0, 0);
            {
                HVX_VectorPair p0 = Q6_W_vdeal_VVR(dt10, dt00, -64);
                HVX_VectorPair p1 = Q6_W_vdeal_VVR(dt11, dt01, -64);
                HVX_Vector dt0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(Q6_V_lo_W(p0), Q6_V_hi_W(p0)), tm[0]);
                HVX_Vector dt1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(Q6_V_lo_W(p1), Q6_V_hi_W(p1)), tm[1]);
                eo01 = Q6_W_vdeal_VVR(dt1, dt0, -4);
                sc_p01 = Q6_Wqf32_vmpy_VhfVhf(ws_tail, tm[2]);
            }
            Q4ST_DOT22_ACC(1, 2);
            Q4ST_DOT22_ACC(2, 4);
            {
                HVX_Vector pe = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_lo_W(eo01)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_p01)));
                HVX_Vector po = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_hi_W(eo01)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_p01)));
                HVX_VectorPair q_lo = Q6_W_vdeal_VVR(al1, al0, -32);
                p_q0_01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q_lo), pe), po);
                p_q1_01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(q_lo), v_zero), v_zero);
            }
            Q4ST_DOT22_ACC(3, 6);
            p_dh00 = d00; p_dh01 = d01; p_dh10 = d10; p_dh11 = d11;
        }

        {
            HVX_Vector p_wshi = wsa[3u * 15u + 1u];
            HVX_Vector ah0 = q4st_half_fold2(Q6_Vw_vsub_VwVw(p_dh00, sm[4]), Q6_Vw_vsub_VwVw(p_dh10, sm[4]), p_wshi, sm[6], v_zero);
            HVX_Vector ah1 = q4st_half_fold2(Q6_Vw_vsub_VwVw(p_dh01, sm[5]), Q6_Vw_vsub_VwVw(p_dh11, sm[5]), p_wshi, sm[7], v_zero);
            tmp_q[15] = q4st_merge_hi_fold(p_q0_01, p_q1_01, ah0, ah1, v_zero);
        }

        HVX_Vector * __restrict qa = wsa;
        HVX_Vector * __restrict qb = wsa + 8u;
        for (uint32_t k = 0u; k < 8u; k++) {
            HVX_VectorPair p = Q6_W_vdeal_VVR(tmp_q[2u * k + 1u], tmp_q[2u * k], -64);
            qa[k] = Q6_V_lo_W(p);
            qb[k] = Q6_V_hi_W(p);
        }
        HVX_Vector o0 = q4s_fold16(qa[0], qa[1]), o1 = q4s_fold16(qa[2], qa[3]);
        HVX_Vector o2 = q4s_fold16(qa[4], qa[5]), o3 = q4s_fold16(qa[6], qa[7]);
        hvx_store_unaligned(out + (blk << 5), q4s_fold4_sf(q4s_fold8(o0, o1), q4s_fold8(o2, o3)));
        o0 = q4s_fold16(qb[0], qb[1]); o1 = q4s_fold16(qb[2], qb[3]);
        o2 = q4s_fold16(qb[4], qb[5]); o3 = q4s_fold16(qb[6], qb[7]);
        hvx_store_unaligned(out + out_stride + (blk << 5), q4s_fold4_sf(q4s_fold8(o0, o1), q4s_fold8(o2, o3)));
        qv += 320u;
        scv += 40u;
    }
}

__attribute__((noinline))
static void q4st_2560_4x1_blk32(
    const HVX_Vector * __restrict qv,
    const HVX_Vector * __restrict scv,
    q4st_thr_scratch_t * __restrict scr,
    float * __restrict out, uint32_t n_blocks32
) {
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_m0 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 96);
    HVX_Vector v_m1 = Q6_V_vror_VR(v_m0, 96);
    HVX_Vector v_m2 = Q6_V_vror_VR(v_m0, 64);
    HVX_Vector v_m3 = Q6_V_vror_VR(v_m0, 32);
    HVX_Vector * __restrict q_buf = scr->s_buf[0];
    HVX_Vector * __restrict wsa   = scr->wsa;
    const HVX_Vector *xt0 = scr->act.a1.xt_p8;
    const HVX_Vector *sm  = &scr->act.a1.sb_meta[0];
    const HVX_Vector *xtt = &scr->act.a1.xt_tail[0];
    const HVX_Vector *tm  = &scr->act.a1.tail_meta[0];
    Q4ST_BARRIER_PTR3(sm, xtt, tm);

    for (uint32_t blk = 0u; blk < n_blocks32; blk++) {
        Q4ST_NO_UNROLL
        for (uint32_t k = 0u; k < 8u; k++) {
            const HVX_Vector *sv = scv + k * 5u;
            HVX_Vector s0 = sv[0], s1 = sv[1], s2 = sv[2], s3 = sv[3], s4 = sv[4];
            HVX_Vector ws1 = Q6_V_valign_VVR(s2, s1, 32);
            HVX_Vector ws2 = Q6_V_valign_VVR(s3, s2, 64);
            HVX_Vector ws3 = Q6_V_valign_VVR(s4, s3, 96);
            HVX_VectorPair p01 = Q6_W_vdeal_VVR(ws1, s0, -64);
            HVX_VectorPair p23 = Q6_W_vdeal_VVR(ws3, ws2, -64);
            uint32_t b0 = 5u * k;
            wsa[b0 + 0u] = Q6_V_lo_W(p01); wsa[b0 + 1u] = Q6_V_hi_W(p01);
            wsa[b0 + 2u] = Q6_V_lo_W(p23); wsa[b0 + 3u] = Q6_V_hi_W(p23);
            HVX_Vector t01 = Q6_V_vor_VV(Q6_V_vand_VV(s1, v_m0), Q6_V_vand_VV(s2, v_m1));
            HVX_Vector t23 = Q6_V_vor_VV(Q6_V_vand_VV(s3, v_m2), Q6_V_vand_VV(s4, v_m3));
            wsa[b0 + 4u] = Q6_V_vor_VV(t01, t23);
        }

        HVX_Vector p_dh0, p_dh1, p_dh2, p_dh3;
        HVX_Vector p_q0, p_q1;

        {
            const HVX_Vector *q0 = qv + 4u, *q1 = qv + 14u, *q2 = qv + 24u, *q3 = qv + 34u;
            HVX_Vector ws_lo01 = wsa[0], ws_lo23 = wsa[2], ws_t4 = wsa[4];
            HVX_Vector d0, d1, d2, d3;
            Q4ST_DOT41_FIRST(-4, -8); Q4ST_DOT41_ACC(-3, -6); Q4ST_DOT41_ACC(-2, -4); Q4ST_DOT41_ACC(-1, -2);
            Q4ST_BARRIER_PTR4(q0, q1, q2, q3);

            HVX_Vector dl0 = d0, dl1 = d1, dl2 = d2, dl3 = d3;
            HVX_Vector al01, al23;
            Q4ST_DOT41T_FIRST(4, 0);
            { HVX_Vector xs = sm[0]; al01 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl0, xs), Q6_Vw_vsub_VwVw(dl1, xs), ws_lo01, sm[1], v_zero); }
            Q4ST_DOT41T_ACC(5, 2);
            { HVX_Vector xs = sm[0]; al23 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl2, xs), Q6_Vw_vsub_VwVw(dl3, xs), ws_lo23, sm[1], v_zero); }
            Q4ST_BARRIER_PTR4(q0, q1, q2, q3);

            HVX_Vector dt0 = d0, dt1 = d1, dt2 = d2, dt3 = d3;
            HVX_VectorPair eo, sc_p;
            Q4ST_DOT41_FIRST(0, 0);
            {
                HVX_VectorPair p01 = Q6_W_vdeal_VVR(dt1, dt0, -64);
                HVX_VectorPair p23 = Q6_W_vdeal_VVR(dt3, dt2, -64);
                HVX_Vector d01 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(Q6_V_lo_W(p01), Q6_V_hi_W(p01)), tm[0]);
                HVX_Vector d23 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(Q6_V_lo_W(p23), Q6_V_hi_W(p23)), tm[0]);
                eo = Q6_W_vdeal_VVR(d23, d01, -4);
                sc_p = Q6_Wqf32_vmpy_VhfVhf(ws_t4, tm[1]);
            }
            Q4ST_DOT41_ACC(1, 2);
            Q4ST_DOT41_ACC(2, 4);
            {
                HVX_Vector pe = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_p)));
                HVX_Vector po = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_p)));
                HVX_VectorPair q_lo = Q6_W_vdeal_VVR(al23, al01, -32);
                p_q0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q_lo), pe), po);
                p_q1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(q_lo), v_zero), v_zero);
            }
            Q4ST_DOT41_ACC(3, 6);
            p_dh0 = d0; p_dh1 = d1; p_dh2 = d2; p_dh3 = d3;
        }

        Q4ST_NO_UNROLL
        for (uint32_t g4 = 1u; g4 < 8u; g4++) {
            const HVX_Vector *q0 = qv + g4 * 40u + 4u;
            const HVX_Vector *q1 = q0 + 10u;
            const HVX_Vector *q2 = q0 + 20u;
            const HVX_Vector *q3 = q0 + 30u;
            uint32_t bp = 5u * (g4 - 1u);
            HVX_Vector p_wshi01 = wsa[bp + 1u];
            HVX_Vector p_wshi23 = wsa[bp + 3u];
            HVX_Vector d0, d1, d2, d3;
            HVX_Vector ah01, ah23;

            Q4ST_DOT41_FIRST(-4, -8);
            { HVX_Vector xs = sm[2]; ah01 = q4st_half_fold2(Q6_Vw_vsub_VwVw(p_dh0, xs), Q6_Vw_vsub_VwVw(p_dh1, xs), p_wshi01, sm[3], v_zero); }
            Q4ST_DOT41_ACC(-3, -6);
            Q4ST_DOT41_ACC(-2, -4);
            { HVX_Vector xs = sm[2]; ah23 = q4st_half_fold2(Q6_Vw_vsub_VwVw(p_dh2, xs), Q6_Vw_vsub_VwVw(p_dh3, xs), p_wshi23, sm[3], v_zero); }
            Q4ST_DOT41_ACC(-1, -2);
            q_buf[g4 - 1u] = q4st_merge_hi_fold(p_q0, p_q1, ah01, ah23, v_zero);
            Q4ST_BARRIER_PTR4(q0, q1, q2, q3);

            HVX_Vector dl0 = d0, dl1 = d1, dl2 = d2, dl3 = d3;
            uint32_t bc = 5u * g4;
            HVX_Vector ws_lo01 = wsa[bc + 0u];
            HVX_Vector ws_lo23 = wsa[bc + 2u];
            HVX_Vector ws_t4   = wsa[bc + 4u];
            HVX_Vector al01, al23;

            Q4ST_DOT41T_FIRST(4, 0);
            { HVX_Vector xs = sm[0]; al01 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl0, xs), Q6_Vw_vsub_VwVw(dl1, xs), ws_lo01, sm[1], v_zero); }
            Q4ST_DOT41T_ACC(5, 2);
            { HVX_Vector xs = sm[0]; al23 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl2, xs), Q6_Vw_vsub_VwVw(dl3, xs), ws_lo23, sm[1], v_zero); }
            Q4ST_BARRIER_PTR4(q0, q1, q2, q3);

            HVX_Vector dt0 = d0, dt1 = d1, dt2 = d2, dt3 = d3;
            HVX_VectorPair eo, sc_p;
            Q4ST_DOT41_FIRST(0, 0);
            {
                HVX_VectorPair p01 = Q6_W_vdeal_VVR(dt1, dt0, -64);
                HVX_VectorPair p23 = Q6_W_vdeal_VVR(dt3, dt2, -64);
                HVX_Vector d01 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(Q6_V_lo_W(p01), Q6_V_hi_W(p01)), tm[0]);
                HVX_Vector d23 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(Q6_V_lo_W(p23), Q6_V_hi_W(p23)), tm[0]);
                eo = Q6_W_vdeal_VVR(d23, d01, -4);
                sc_p = Q6_Wqf32_vmpy_VhfVhf(ws_t4, tm[1]);
            }
            Q4ST_DOT41_ACC(1, 2);
            Q4ST_DOT41_ACC(2, 4);
            {
                HVX_Vector pe = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_p)));
                HVX_Vector po = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_p)));
                HVX_VectorPair q_lo = Q6_W_vdeal_VVR(al23, al01, -32);
                p_q0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q_lo), pe), po);
                p_q1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(q_lo), v_zero), v_zero);
            }
            Q4ST_DOT41_ACC(3, 6);
            p_dh0 = d0; p_dh1 = d1; p_dh2 = d2; p_dh3 = d3;
        }

        {
            HVX_Vector xs = sm[2];
            HVX_Vector ah01 = q4st_half_fold2(Q6_Vw_vsub_VwVw(p_dh0, xs), Q6_Vw_vsub_VwVw(p_dh1, xs), wsa[5u * 7u + 1u], sm[3], v_zero);
            HVX_Vector ah23 = q4st_half_fold2(Q6_Vw_vsub_VwVw(p_dh2, xs), Q6_Vw_vsub_VwVw(p_dh3, xs), wsa[5u * 7u + 3u], sm[3], v_zero);
            q_buf[7] = q4st_merge_hi_fold(p_q0, p_q1, ah01, ah23, v_zero);
        }

        HVX_Vector o0 = q4s_fold16(q_buf[0], q_buf[1]);
        HVX_Vector o1 = q4s_fold16(q_buf[2], q_buf[3]);
        HVX_Vector o2 = q4s_fold16(q_buf[4], q_buf[5]);
        HVX_Vector o3 = q4s_fold16(q_buf[6], q_buf[7]);
        hvx_store_unaligned(out + (blk << 5), q4s_fold4_sf(q4s_fold8(o0, o1), q4s_fold8(o2, o3)));
        qv += 320u;
        scv += 40u;
    }
}

__attribute__((noinline))
static void q4st_2560_rem(
    const uint8_t *qs_base, const uint16_t *sc_base,
    const uint8_t *xb_base, size_t xb_stride,
    const uint16_t (*xb_sc)[512], const int32_t (*xb_sum)[512],
    float *out, uint32_t out_stride, uint32_t r0, uint32_t r1, uint32_t t0, uint32_t rem_t
) {
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_m0 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 96);
    for (uint32_t t = 0u; t < rem_t; t++) {
        uint32_t tok = t0 + t;
        const HVX_Vector *xt = (const HVX_Vector *)(xb_base + (size_t)tok * xb_stride);
        HVX_Vector xs_lo = *(const HVX_Vector *)&xb_sum[tok][0];
        HVX_Vector xs_hi = *(const HVX_Vector *)&xb_sum[tok][32];
        HVX_Vector xs_t  = *(const HVX_Vector *)&xb_sum[tok][64];
        HVX_Vector xsc0  = *(const HVX_Vector *)&xb_sc[tok][0];
        HVX_Vector xsc_t = Q6_V_vand_VV(*(const HVX_Vector *)&xb_sc[tok][64], v_m0);
        float *dst = out + (size_t)tok * out_stride;

        for (uint32_t r = r0; r < r1; r++) {
            const HVX_Vector *qr = (const HVX_Vector *)(qs_base + (size_t)r * 1280u);
            const uint16_t *sc_r = sc_base + (size_t)r * 80u;
            HVX_Vector ws0 = q4st_load_128_safe(sc_r);
            HVX_Vector wst = q4st_load_32_zero_safe(sc_r + 64u);

            HVX_Vector dl = Q6_V_vzero(), dh = Q6_V_vzero(), dt = Q6_V_vzero();
            for (uint32_t j = 0u; j < 4u; j++) {
                HVX_Vector w = qr[j];
                dl = Q6_Vw_vrmpyacc_VwVubVb(dl, Q6_V_vand_VV(w, v_0f), xt[2u * j]);
                dl = Q6_Vw_vrmpyacc_VwVubVb(dl, Q6_Vub_vlsr_VubR(w, 4), xt[2u * j + 1u]);
            }
            for (uint32_t j = 4u; j < 8u; j++) {
                HVX_Vector w = qr[j];
                dh = Q6_Vw_vrmpyacc_VwVubVb(dh, Q6_V_vand_VV(w, v_0f), xt[2u * j]);
                dh = Q6_Vw_vrmpyacc_VwVubVb(dh, Q6_Vub_vlsr_VubR(w, 4), xt[2u * j + 1u]);
            }
            for (uint32_t j = 8u; j < 10u; j++) {
                HVX_Vector w = qr[j];
                dt = Q6_Vw_vrmpyacc_VwVubVb(dt, Q6_V_vand_VV(w, v_0f), xt[2u * j]);
                dt = Q6_Vw_vrmpyacc_VwVubVb(dt, Q6_Vub_vlsr_VubR(w, 4), xt[2u * j + 1u]);
            }
            HVX_Vector d0 = Q6_Vw_vsub_VwVw(dl, xs_lo);
            HVX_Vector d1 = Q6_Vw_vsub_VwVw(dh, xs_hi);
            HVX_VectorPair eo0 = Q6_W_vdeal_VVR(d1, d0, -4);
            HVX_VectorPair sc0 = Q6_Wqf32_vmpy_VhfVhf(ws0, xsc0);
            HVX_Vector pe0 = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_lo_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc0)));
            HVX_Vector po0 = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_hi_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc0)));
            HVX_Vector acc = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(v_zero, pe0), po0);

            HVX_VectorPair pt = Q6_W_vdeal_VVR(v_zero, dt, -64);
            HVX_Vector dt_pack = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(Q6_V_lo_W(pt), Q6_V_hi_W(pt)), xs_t);
            HVX_VectorPair eot = Q6_W_vdeal_VVR(v_zero, dt_pack, -4);
            HVX_VectorPair sct = Q6_Wqf32_vmpy_VhfVhf(wst, xsc_t);
            HVX_Vector pet = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_lo_W(eot)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sct)));
            HVX_Vector pot = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_hi_W(eot)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sct)));
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(acc, pet), pot);

            dst[r] = hvx_reduce_qf32_scalar(acc);
        }
    }
}

__attribute__((noinline))
static void q4st_generic_range(
    const uint8_t *qs_base, const uint16_t *sc_base,
    const uint8_t *xb_base, size_t xb_stride,
    const uint16_t (*xb_sc)[512], const int32_t (*xb_sum)[512],
    float *out, uint32_t out_stride, uint32_t r0, uint32_t r1,
    uint32_t cols, uint32_t batch
) {
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    uint32_t n_hvx = cols >> 8;
    uint32_t n_groups = cols >> 5;
    size_t q_stride = (size_t)(cols >> 1);
    uint32_t n_sb64 = n_hvx >> 3;
    uint32_t rem_hvx = n_hvx & 7u;

    for (uint32_t tok = 0u; tok < batch; tok++) {
        const HVX_Vector *xt = (const HVX_Vector *)(xb_base + (size_t)tok * xb_stride);
        float *dst = out + (size_t)tok * out_stride;

        for (uint32_t r = r0; r < r1; r++) {
            const HVX_Vector *qr = (const HVX_Vector *)(qs_base + (size_t)r * q_stride);
            const uint16_t *sc_r = sc_base + (size_t)r * n_groups;
            HVX_Vector acc = v_zero;
            uint32_t h_off = 0u;
            uint32_t g_off = 0u;

            for (uint32_t sb = 0u; sb < n_sb64; sb++) {
                HVX_Vector dl = v_zero, dh = v_zero;
                for (uint32_t j = 0u; j < 4u; j++) {
                    HVX_Vector w = qr[h_off + j];
                    dl = Q6_Vw_vrmpyacc_VwVubVb(dl, Q6_V_vand_VV(w, v_0f), xt[2u * (h_off + j)]);
                    dl = Q6_Vw_vrmpyacc_VwVubVb(dl, Q6_Vub_vlsr_VubR(w, 4), xt[2u * (h_off + j) + 1u]);
                }
                for (uint32_t j = 4u; j < 8u; j++) {
                    HVX_Vector w = qr[h_off + j];
                    dh = Q6_Vw_vrmpyacc_VwVubVb(dh, Q6_V_vand_VV(w, v_0f), xt[2u * (h_off + j)]);
                    dh = Q6_Vw_vrmpyacc_VwVubVb(dh, Q6_Vub_vlsr_VubR(w, 4), xt[2u * (h_off + j) + 1u]);
                }
                HVX_Vector d0 = Q6_Vw_vsub_VwVw(dl, *(const HVX_Vector *)&xb_sum[tok][g_off]);
                HVX_Vector d1 = Q6_Vw_vsub_VwVw(dh, *(const HVX_Vector *)&xb_sum[tok][g_off + 32u]);
                HVX_Vector ws = q4st_load_128_safe(sc_r + g_off);
                HVX_Vector xsc = *(const HVX_Vector *)&xb_sc[tok][g_off];
                HVX_VectorPair eo = Q6_W_vdeal_VVR(d1, d0, -4);
                HVX_VectorPair sc_p = Q6_Wqf32_vmpy_VhfVhf(ws, xsc);
                HVX_Vector pe = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_p)));
                HVX_Vector po = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_p)));
                acc = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(acc, pe), po);
                h_off += 8u;
                g_off += 64u;
            }

            if (rem_hvx > 0u) {
                HVX_Vector d0 = v_zero, d1 = v_zero;
                uint32_t rem_done = 0u;
                if (rem_hvx >= 4u) {
                    for (uint32_t j = 0u; j < 4u; j++) {
                        HVX_Vector w = qr[h_off + j];
                        d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, Q6_V_vand_VV(w, v_0f), xt[2u * (h_off + j)]);
                        d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, Q6_Vub_vlsr_VubR(w, 4), xt[2u * (h_off + j) + 1u]);
                    }
                    rem_done = 4u;
                }
                uint32_t rem2 = rem_hvx - rem_done;
                HVX_Vector dt_lo = v_zero;
                if ((rem2 & 2u) != 0u) {
                    HVX_Vector dt = v_zero;
                    for (uint32_t j = 0u; j < 2u; j++) {
                        HVX_Vector w = qr[h_off + rem_done + j];
                        dt = Q6_Vw_vrmpyacc_VwVubVb(dt, Q6_V_vand_VV(w, v_0f), xt[2u * (h_off + rem_done + j)]);
                        dt = Q6_Vw_vrmpyacc_VwVubVb(dt, Q6_Vub_vlsr_VubR(w, 4), xt[2u * (h_off + rem_done + j) + 1u]);
                    }
                    HVX_VectorPair pt = Q6_W_vdeal_VVR(v_zero, dt, -64);
                    dt_lo = Q6_Vw_vadd_VwVw(Q6_V_lo_W(pt), Q6_V_hi_W(pt));
                    rem_done += 2u;
                }
                if ((rem2 & 1u) != 0u) {
                    HVX_Vector w = qr[h_off + rem_done];
                    HVX_Vector d8 = hvx_q4_dot8_raw(w, xt[2u * (h_off + rem_done)], xt[2u * (h_off + rem_done) + 1u], v_0f);
                    HVX_Vector p8 = hvx_pack32_dots_raw(d8, v_zero, v_zero, v_zero);
                    if ((rem2 & 2u) != 0u) {
                        dt_lo = Q6_V_vor_VV(dt_lo, Q6_V_vror_VR(p8, 64));
                    } else {
                        dt_lo = p8;
                    }
                }
                if (rem_hvx >= 4u) {
                    d1 = dt_lo;
                } else {
                    d0 = dt_lo;
                }
                d0 = Q6_Vw_vsub_VwVw(d0, *(const HVX_Vector *)&xb_sum[tok][g_off]);
                d1 = Q6_Vw_vsub_VwVw(d1, *(const HVX_Vector *)&xb_sum[tok][g_off + 32u]);

                uint64_t sc_pad[16];
                __builtin_memset(sc_pad, 0, sizeof(sc_pad));
                __builtin_memcpy(sc_pad, sc_r + g_off, (size_t)(rem_hvx * 16u));
                HVX_Vector ws;
                __builtin_memcpy(&ws, sc_pad, 128u);
                HVX_Vector xsc = *(const HVX_Vector *)&xb_sc[tok][g_off];

                HVX_VectorPair eo = Q6_W_vdeal_VVR(d1, d0, -4);
                HVX_VectorPair sc_p = Q6_Wqf32_vmpy_VhfVhf(ws, xsc);
                HVX_Vector pe = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_p)));
                HVX_Vector po = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_p)));
                if (n_sb64 == 0u) {
                    acc = Q6_Vqf32_vadd_Vqf32Vqf32(pe, po);
                } else {
                    acc = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(acc, pe), po);
                }
            }
            dst[r] = hvx_reduce_qf32_scalar(acc);
        }
    }
}

static __attribute__((always_inline)) inline void q4st_1536_unpack_scales32(
    const HVX_Vector * __restrict scv, HVX_Vector * __restrict wsa,
    HVX_Vector v_m0, HVX_Vector v_m1
) {
    Q4ST_NO_UNROLL
    for (uint32_t k = 0u; k < 8u; k++) {
        const HVX_Vector *sv = scv + k * 3u;
        HVX_Vector s0 = sv[0], s1 = sv[1], s2 = sv[2];
        HVX_Vector r1_lo = Q6_V_valign_VVR(s1, s0, 96);
        HVX_Vector r2_lo = Q6_V_vror_VR(s1, 64);
        HVX_Vector r3_lo = Q6_V_vror_VR(s2, 32);
        uint32_t b0 = 4u * k;
        wsa[b0 + 0u] = Q6_V_lo_W(Q6_W_vdeal_VVR(r1_lo, s0, -64));
        HVX_Vector t01 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_V_vror_VR(s0, 64), v_m0), Q6_V_vand_VV(s1, v_m1));
        wsa[b0 + 1u] = Q6_V_vor_VV(t01, Q6_V_vror_VR(t01, 64));
        wsa[b0 + 2u] = Q6_V_lo_W(Q6_W_vdeal_VVR(r3_lo, r2_lo, -64));
        HVX_Vector t23 = Q6_V_vor_VV(Q6_V_vand_VV(s2, v_m0), Q6_V_vand_VV(Q6_V_vror_VR(s2, 64), v_m1));
        wsa[b0 + 3u] = Q6_V_vor_VV(t23, Q6_V_vror_VR(t23, 64));
    }
}

__attribute__((noinline))
static void q4st_1536_2x4_blk32(
    const HVX_Vector * __restrict qv,
    const HVX_Vector * __restrict scv,
    q4st_thr_scratch_t * __restrict scr,
    float * __restrict out, uint32_t out_stride, uint32_t n_blocks32
) {
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_m0 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 96);
    HVX_Vector v_m1 = Q6_V_vror_VR(v_m0, 96);

    const HVX_Vector *xt0 = scr->act.a4.xt_p8[0];
    const HVX_Vector *xt1 = scr->act.a4.xt_p8[1];
    const HVX_Vector *xt2 = scr->act.a4.xt_p8[2];
    const HVX_Vector *xt3 = scr->act.a4.xt_p8[3];
    const HVX_Vector *sm  = &scr->act.a4.sb_meta[8];
    const HVX_Vector *xtt = &scr->act.a4.xt_tail[8];
    const HVX_Vector *tm  = &scr->act.a4.tail_meta[0];
    HVX_Vector * __restrict wsa = scr->wsa;
    HVX_Vector * __restrict tq0 = scr->s_buf[0];
    HVX_Vector * __restrict tq1 = scr->s_buf[1];
    Q4ST_BARRIER_PTR3(sm, xtt, tm);

    for (uint32_t blk = 0u; blk < n_blocks32; blk++) {
        q4st_1536_unpack_scales32(scv, wsa, v_m0, v_m1);

        Q4ST_NO_UNROLL
        for (uint32_t g2 = 0u; g2 < 16u; g2++) {
            const HVX_Vector *q0 = qv + g2 * 12u;
            const HVX_Vector *q1 = q0 + 6u;
            HVX_Vector d00, d01, d02, d03, d10, d11, d12, d13;

            Q4ST_DOT24_FIRST(0, -8); Q4ST_DOT24_ACC(1, -6); Q4ST_DOT24_ACC(2, -4); Q4ST_DOT24_ACC(3, -2);
            Q4ST_BARRIER_PTR2(q0, q1);
            HVX_Vector dl00 = d00, dl01 = d01, dl02 = d02, dl03 = d03;
            HVX_Vector dl10 = d10, dl11 = d11, dl12 = d12, dl13 = d13;
            HVX_Vector ws_lo = wsa[2u * g2 + 0u];
            HVX_Vector ws_t  = wsa[2u * g2 + 1u];

            Q4ST_DOT24T_FIRST(4, -8);
            HVX_Vector al0, al1, al2, al3;
            { HVX_Vector xs = sm[-8]; al0 = q4st_half_fold2_first(Q6_Vw_vsub_VwVw(dl00, xs), Q6_Vw_vsub_VwVw(dl10, xs), ws_lo, sm[-4]); }
            { HVX_Vector xs = sm[-7]; al1 = q4st_half_fold2_first(Q6_Vw_vsub_VwVw(dl01, xs), Q6_Vw_vsub_VwVw(dl11, xs), ws_lo, sm[-3]); }
            Q4ST_DOT24T_ACC(5, 0);
            { HVX_Vector xs = sm[-6]; al2 = q4st_half_fold2_first(Q6_Vw_vsub_VwVw(dl02, xs), Q6_Vw_vsub_VwVw(dl12, xs), ws_lo, sm[-2]); }
            { HVX_Vector xs = sm[-5]; al3 = q4st_half_fold2_first(Q6_Vw_vsub_VwVw(dl03, xs), Q6_Vw_vsub_VwVw(dl13, xs), ws_lo, sm[-1]); }

            {
                HVX_VectorPair p0 = Q6_W_vdeal_VVR(d10, d00, -64);
                HVX_VectorPair p1 = Q6_W_vdeal_VVR(d11, d01, -64);
                HVX_Vector dt0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(Q6_V_lo_W(p0), Q6_V_hi_W(p0)), tm[0]);
                HVX_Vector dt1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(Q6_V_lo_W(p1), Q6_V_hi_W(p1)), tm[1]);
                HVX_VectorPair eo = Q6_W_vdeal_VVR(dt1, dt0, -4);
                HVX_VectorPair sc_p = Q6_Wqf32_vmpy_VhfVhf(ws_t, tm[4]);
                HVX_Vector pe = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_p)));
                HVX_Vector po = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_p)));
                HVX_Vector at = Q6_Vqf32_vadd_Vqf32Vqf32(pe, po);
                HVX_VectorPair ql = Q6_W_vdeal_VVR(al1, al0, -32);
                HVX_Vector s0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(ql), at);
                HVX_Vector s1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(ql), v_zero);
                tq0[g2] = Q6_Vqf32_vadd_Vqf32Vqf32(s0, s1);
            }
            {
                HVX_VectorPair p2 = Q6_W_vdeal_VVR(d12, d02, -64);
                HVX_VectorPair p3 = Q6_W_vdeal_VVR(d13, d03, -64);
                HVX_Vector dt2 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(Q6_V_lo_W(p2), Q6_V_hi_W(p2)), tm[2]);
                HVX_Vector dt3 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(Q6_V_lo_W(p3), Q6_V_hi_W(p3)), tm[3]);
                HVX_VectorPair eo = Q6_W_vdeal_VVR(dt3, dt2, -4);
                HVX_VectorPair sc_p = Q6_Wqf32_vmpy_VhfVhf(ws_t, tm[5]);
                HVX_Vector pe = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_p)));
                HVX_Vector po = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_p)));
                HVX_Vector at = Q6_Vqf32_vadd_Vqf32Vqf32(pe, po);
                HVX_VectorPair ql = Q6_W_vdeal_VVR(al3, al2, -32);
                HVX_Vector s0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(ql), at);
                HVX_Vector s1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(ql), v_zero);
                tq1[g2] = Q6_Vqf32_vadd_Vqf32Vqf32(s0, s1);
            }
        }

        HVX_Vector * __restrict qa = wsa;
        HVX_Vector * __restrict qb = wsa + 8u;
        for (uint32_t pair_t = 0u; pair_t < 2u; pair_t++) {
            const HVX_Vector *tq = scr->s_buf[pair_t];
            for (uint32_t k = 0u; k < 8u; k++) {
                HVX_VectorPair p = Q6_W_vdeal_VVR(tq[2u * k + 1u], tq[2u * k], -64);
                qa[k] = Q6_V_lo_W(p); qb[k] = Q6_V_hi_W(p);
            }
            HVX_Vector o0 = q4s_fold16(qa[0], qa[1]), o1 = q4s_fold16(qa[2], qa[3]);
            HVX_Vector o2 = q4s_fold16(qa[4], qa[5]), o3 = q4s_fold16(qa[6], qa[7]);
            hvx_store_unaligned(out + (size_t)(pair_t * 2u + 0u) * out_stride + (blk << 5),
                q4s_fold4_sf(q4s_fold8(o0, o1), q4s_fold8(o2, o3)));
            o0 = q4s_fold16(qb[0], qb[1]); o1 = q4s_fold16(qb[2], qb[3]);
            o2 = q4s_fold16(qb[4], qb[5]); o3 = q4s_fold16(qb[6], qb[7]);
            hvx_store_unaligned(out + (size_t)(pair_t * 2u + 1u) * out_stride + (blk << 5),
                q4s_fold4_sf(q4s_fold8(o0, o1), q4s_fold8(o2, o3)));
        }
        qv += 192u;
        scv += 24u;
    }
}

__attribute__((noinline))
static void q4st_1536_2x2_blk32(
    const HVX_Vector * __restrict qv,
    const HVX_Vector * __restrict scv,
    q4st_thr_scratch_t * __restrict scr,
    float * __restrict out, uint32_t out_stride, uint32_t n_blocks32
) {
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_m0 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 96);
    HVX_Vector v_m1 = Q6_V_vror_VR(v_m0, 96);

    const HVX_Vector *xt0 = scr->act.a2.xt_p8[0];
    const HVX_Vector *xt1 = scr->act.a2.xt_p8[1];
    const HVX_Vector *sm  = &scr->act.a2.sb_meta[0];
    const HVX_Vector *xtt = &scr->act.a2.xt_tail[0];
    const HVX_Vector *tm  = &scr->act.a2.tail_meta[0];
    HVX_Vector * __restrict wsa = scr->wsa;
    HVX_Vector * __restrict tq0 = scr->s_buf[0];
    Q4ST_BARRIER_PTR3(sm, xtt, tm);

    for (uint32_t blk = 0u; blk < n_blocks32; blk++) {
        q4st_1536_unpack_scales32(scv, wsa, v_m0, v_m1);

        Q4ST_NO_UNROLL
        for (uint32_t g2 = 0u; g2 < 16u; g2++) {
            const HVX_Vector *q0 = qv + g2 * 12u;
            const HVX_Vector *q1 = q0 + 6u;
            HVX_Vector d00, d01, d10, d11;

            Q4ST_DOT22_FIRST(0, -8); Q4ST_DOT22_ACC(1, -6); Q4ST_DOT22_ACC(2, -4); Q4ST_DOT22_ACC(3, -2);
            Q4ST_BARRIER_PTR2(q0, q1);
            HVX_Vector dl00 = d00, dl01 = d01, dl10 = d10, dl11 = d11;
            HVX_Vector ws_lo = wsa[2u * g2 + 0u];
            HVX_Vector ws_t  = wsa[2u * g2 + 1u];

            Q4ST_DOT22T_FIRST(4, 0);
            HVX_Vector al0 = q4st_half_fold2_first(Q6_Vw_vsub_VwVw(dl00, sm[0]), Q6_Vw_vsub_VwVw(dl10, sm[0]), ws_lo, sm[2]);
            Q4ST_DOT22T_ACC(5, 4);
            HVX_Vector al1 = q4st_half_fold2_first(Q6_Vw_vsub_VwVw(dl01, sm[1]), Q6_Vw_vsub_VwVw(dl11, sm[1]), ws_lo, sm[3]);

            HVX_VectorPair p0 = Q6_W_vdeal_VVR(d10, d00, -64);
            HVX_VectorPair p1 = Q6_W_vdeal_VVR(d11, d01, -64);
            HVX_Vector dt0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(Q6_V_lo_W(p0), Q6_V_hi_W(p0)), tm[0]);
            HVX_Vector dt1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(Q6_V_lo_W(p1), Q6_V_hi_W(p1)), tm[1]);
            HVX_VectorPair eo = Q6_W_vdeal_VVR(dt1, dt0, -4);
            HVX_VectorPair sc_p = Q6_Wqf32_vmpy_VhfVhf(ws_t, tm[2]);
            HVX_Vector pe = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_p)));
            HVX_Vector po = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_p)));
            HVX_Vector at = Q6_Vqf32_vadd_Vqf32Vqf32(pe, po);
            HVX_VectorPair ql = Q6_W_vdeal_VVR(al1, al0, -32);
            HVX_Vector s0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(ql), at);
            HVX_Vector s1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(ql), v_zero);
            tq0[g2] = Q6_Vqf32_vadd_Vqf32Vqf32(s0, s1);
        }

        HVX_Vector * __restrict qa = wsa;
        HVX_Vector * __restrict qb = wsa + 8u;
        for (uint32_t k = 0u; k < 8u; k++) {
            HVX_VectorPair p = Q6_W_vdeal_VVR(tq0[2u * k + 1u], tq0[2u * k], -64);
            qa[k] = Q6_V_lo_W(p); qb[k] = Q6_V_hi_W(p);
        }
        HVX_Vector o0 = q4s_fold16(qa[0], qa[1]), o1 = q4s_fold16(qa[2], qa[3]);
        HVX_Vector o2 = q4s_fold16(qa[4], qa[5]), o3 = q4s_fold16(qa[6], qa[7]);
        hvx_store_unaligned(out + (blk << 5),
            q4s_fold4_sf(q4s_fold8(o0, o1), q4s_fold8(o2, o3)));
        o0 = q4s_fold16(qb[0], qb[1]); o1 = q4s_fold16(qb[2], qb[3]);
        o2 = q4s_fold16(qb[4], qb[5]); o3 = q4s_fold16(qb[6], qb[7]);
        hvx_store_unaligned(out + (size_t)out_stride + (blk << 5),
            q4s_fold4_sf(q4s_fold8(o0, o1), q4s_fold8(o2, o3)));
        qv += 192u;
        scv += 24u;
    }
}

__attribute__((noinline))
static void q4st_1536_4x1_blk32(
    const HVX_Vector * __restrict qv,
    const HVX_Vector * __restrict scv,
    q4st_thr_scratch_t * __restrict scr,
    float * __restrict out, uint32_t n_blocks32
) {
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_m0 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 96);
    HVX_Vector v_m1 = Q6_V_vror_VR(v_m0, 96);

    const HVX_Vector *xt0 = scr->act.a1.xt_p8;
    const HVX_Vector *sm  = &scr->act.a1.sb_meta[0];
    const HVX_Vector *xtt = &scr->act.a1.xt_tail[0];
    const HVX_Vector *tm  = &scr->act.a1.tail_meta[0];
    HVX_Vector * __restrict wsa = scr->wsa;
    HVX_Vector * __restrict q_buf = scr->s_buf[0];
    Q4ST_BARRIER_PTR3(sm, xtt, tm);

    for (uint32_t blk = 0u; blk < n_blocks32; blk++) {
        q4st_1536_unpack_scales32(scv, wsa, v_m0, v_m1);

        Q4ST_NO_UNROLL
        for (uint32_t g4 = 0u; g4 < 8u; g4++) {
            const HVX_Vector *q0 = qv + g4 * 24u;
            const HVX_Vector *q1 = q0 + 6u;
            const HVX_Vector *q2 = q0 + 12u;
            const HVX_Vector *q3 = q0 + 18u;
            HVX_Vector d0, d1, d2, d3;

            Q4ST_DOT41_FIRST(0, -8); Q4ST_DOT41_ACC(1, -6); Q4ST_DOT41_ACC(2, -4); Q4ST_DOT41_ACC(3, -2);
            Q4ST_BARRIER_PTR4(q0, q1, q2, q3);
            HVX_Vector dl0 = d0, dl1 = d1, dl2 = d2, dl3 = d3;

            Q4ST_DOT41T_FIRST(4, 0);
            HVX_Vector xs_lo = sm[0], xsc_lo = sm[1];
            HVX_Vector al01 = q4st_half_fold2_first(Q6_Vw_vsub_VwVw(dl0, xs_lo), Q6_Vw_vsub_VwVw(dl1, xs_lo), wsa[4u * g4 + 0u], xsc_lo);
            Q4ST_DOT41T_ACC(5, 2);
            HVX_Vector al23 = q4st_half_fold2_first(Q6_Vw_vsub_VwVw(dl2, xs_lo), Q6_Vw_vsub_VwVw(dl3, xs_lo), wsa[4u * g4 + 2u], xsc_lo);

            HVX_VectorPair p01 = Q6_W_vdeal_VVR(d1, d0, -64);
            HVX_VectorPair p23 = Q6_W_vdeal_VVR(d3, d2, -64);
            HVX_Vector dt01 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(Q6_V_lo_W(p01), Q6_V_hi_W(p01)), tm[0]);
            HVX_Vector dt23 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(Q6_V_lo_W(p23), Q6_V_hi_W(p23)), tm[0]);
            HVX_VectorPair eo = Q6_W_vdeal_VVR(dt23, dt01, -4);
            HVX_VectorPair ws_tp = Q6_W_vdeal_VVR(wsa[4u * g4 + 3u], wsa[4u * g4 + 1u], -64);
            HVX_VectorPair sc_p = Q6_Wqf32_vmpy_VhfVhf(Q6_V_lo_W(ws_tp), tm[1]);
            HVX_Vector pe = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_p)));
            HVX_Vector po = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_p)));
            HVX_Vector at = Q6_Vqf32_vadd_Vqf32Vqf32(pe, po);
            HVX_VectorPair ql = Q6_W_vdeal_VVR(al23, al01, -32);
            HVX_Vector s0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(ql), at);
            HVX_Vector s1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(ql), v_zero);
            q_buf[g4] = Q6_Vqf32_vadd_Vqf32Vqf32(s0, s1);
        }

        HVX_Vector o0 = q4s_fold16(q_buf[0], q_buf[1]);
        HVX_Vector o1 = q4s_fold16(q_buf[2], q_buf[3]);
        HVX_Vector o2 = q4s_fold16(q_buf[4], q_buf[5]);
        HVX_Vector o3 = q4s_fold16(q_buf[6], q_buf[7]);
        hvx_store_unaligned(out + (blk << 5), q4s_fold4_sf(q4s_fold8(o0, o1), q4s_fold8(o2, o3)));
        qv += 192u;
        scv += 24u;
    }
}

__attribute__((noinline))
static void q4st_1536_rem(
    const uint8_t *qs_base, const uint16_t *sc_base,
    const uint8_t *xb_base, size_t xb_stride,
    const uint16_t (*xb_sc)[512], const int32_t (*xb_sum)[512],
    float *out, uint32_t out_stride, uint32_t r0, uint32_t r1, uint32_t t0, uint32_t rem_t
) {
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    for (uint32_t t = 0u; t < rem_t; t++) {
        uint32_t tok = t0 + t;
        const HVX_Vector *xt = (const HVX_Vector *)(xb_base + (size_t)tok * xb_stride);
        HVX_Vector xs_lo = *(const HVX_Vector *)&xb_sum[tok][0];
        HVX_Vector xs_hi = *(const HVX_Vector *)&xb_sum[tok][32];
        HVX_Vector xsc0  = *(const HVX_Vector *)&xb_sc[tok][0];
        float *dst = out + (size_t)tok * out_stride;

        for (uint32_t r = r0; r < r1; r++) {
            const HVX_Vector *qr = (const HVX_Vector *)(qs_base + (size_t)r * 768u);
            HVX_Vector dl = v_zero;
            for (uint32_t j = 0u; j < 4u; j++) {
                HVX_Vector w = qr[j];
                dl = Q6_Vw_vrmpyacc_VwVubVb(dl, Q6_V_vand_VV(w, v_0f), xt[2u * j]);
                dl = Q6_Vw_vrmpyacc_VwVubVb(dl, Q6_Vub_vlsr_VubR(w, 4), xt[2u * j + 1u]);
            }
            dl = Q6_Vw_vsub_VwVw(dl, xs_lo);
            HVX_Vector dt_raw = v_zero;
            for (uint32_t j = 0u; j < 2u; j++) {
                HVX_Vector w = qr[4u + j];
                dt_raw = Q6_Vw_vrmpyacc_VwVubVb(dt_raw, Q6_V_vand_VV(w, v_0f), xt[8u + 2u * j]);
                dt_raw = Q6_Vw_vrmpyacc_VwVubVb(dt_raw, Q6_Vub_vlsr_VubR(w, 4), xt[8u + 2u * j + 1u]);
            }
            HVX_VectorPair pt = Q6_W_vdeal_VVR(v_zero, dt_raw, -64);
            HVX_Vector dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(Q6_V_lo_W(pt), Q6_V_hi_W(pt)), xs_hi);
            HVX_Vector ws = q4st_load_partial_zero_safe(sc_base + (size_t)r * 48u, 96u);
            HVX_VectorPair eo = Q6_W_vdeal_VVR(dh, dl, -4);
            HVX_VectorPair sc_p = Q6_Wqf32_vmpy_VhfVhf(ws, xsc0);
            HVX_Vector pe = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_p)));
            HVX_Vector po = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_p)));
            dst[r] = hvx_reduce_qf32_scalar(Q6_Vqf32_vadd_Vqf32Vqf32(pe, po));
        }
    }
}

__attribute__((noinline))
static void q4st_sb64_2x4(
    const uint8_t * __restrict qs_base, const uint16_t * __restrict sc_base,
    const uint8_t * __restrict xb_base, size_t xb_stride,
    const uint16_t (*xb_sc)[512], const int32_t (*xb_sum)[512],
    float * __restrict out, uint32_t out_stride,
    uint32_t r0, uint32_t r1, uint32_t cols, uint32_t t0
) {
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    uint32_t q_vecs_row = cols >> 8;
    uint32_t n_sb64     = cols >> 11;
    uint32_t has_rem32  = (cols >> 10) & 1u;
    uint32_t sc_vecs_2r = 2u * n_sb64 + has_rem32;

    const HVX_Vector *xt0_base = (const HVX_Vector *)(xb_base + (size_t)(t0 + 0u) * xb_stride);
    const HVX_Vector *xt1_base = (const HVX_Vector *)(xb_base + (size_t)(t0 + 1u) * xb_stride);
    const HVX_Vector *xt2_base = (const HVX_Vector *)(xb_base + (size_t)(t0 + 2u) * xb_stride);
    const HVX_Vector *xt3_base = (const HVX_Vector *)(xb_base + (size_t)(t0 + 3u) * xb_stride);

    for (uint32_t r = r0; r + 2u <= r1; r += 2u) {
        const HVX_Vector *q0_row = (const HVX_Vector *)(qs_base + (size_t)r * (size_t)(q_vecs_row << 7));
        const HVX_Vector *q1_row = q0_row + q_vecs_row;
        const HVX_Vector *sv = (const HVX_Vector *)(sc_base + (size_t)r * (size_t)(cols >> 5));
        HVX_Vector al0 = v_zero, al1 = v_zero, al2 = v_zero, al3 = v_zero;
        HVX_Vector ah0 = v_zero, ah1 = v_zero, ah2 = v_zero, ah3 = v_zero;

        Q4ST_NO_UNROLL
        for (uint32_t sb = 0u; sb < n_sb64; sb++) {
            const HVX_Vector *q0 = q0_row + (sb << 3);
            const HVX_Vector *q1 = q1_row + (sb << 3);
            const HVX_Vector *xt0 = xt0_base + (sb << 4) + 8u;
            const HVX_Vector *xt1 = xt1_base + (sb << 4) + 8u;
            const HVX_Vector *xt2 = xt2_base + (sb << 4) + 8u;
            const HVX_Vector *xt3 = xt3_base + (sb << 4) + 8u;
            HVX_Vector s0 = sv[sb];
            HVX_Vector s1 = has_rem32
                ? Q6_V_valign_VVR(sv[n_sb64 + 1u + sb], sv[n_sb64 + sb], 64)
                : sv[n_sb64 + sb];
            HVX_VectorPair wsp = Q6_W_vdeal_VVR(s1, s0, -64);
            HVX_Vector ws_lo = Q6_V_lo_W(wsp);
            HVX_Vector ws_hi = Q6_V_hi_W(wsp);
            uint32_t g_sb = sb << 6;
            HVX_Vector d00, d01, d02, d03, d10, d11, d12, d13;

            Q4ST_DOT24_FIRST(0, -8); Q4ST_DOT24_ACC(1, -6); Q4ST_DOT24_ACC(2, -4); Q4ST_DOT24_ACC(3, -2);
            Q4ST_BARRIER_PTR2(q0, q1);
            HVX_Vector dl00 = d00, dl01 = d01, dl02 = d02, dl03 = d03;
            HVX_Vector dl10 = d10, dl11 = d11, dl12 = d12, dl13 = d13;

            Q4ST_DOT24_FIRST(4, 0);
            {
                HVX_Vector xs = *(const HVX_Vector *)&xb_sum[t0 + 0u][g_sb];
                HVX_Vector xsc = *(const HVX_Vector *)&xb_sc[t0 + 0u][g_sb];
                al0 = q4st_half_fold2_acc(al0, Q6_Vw_vsub_VwVw(dl00, xs), Q6_Vw_vsub_VwVw(dl10, xs), ws_lo, Q6_V_lo_W(Q6_W_vdeal_VVR(xsc, xsc, -64)));
            }
            Q4ST_DOT24_ACC(5, 2);
            {
                HVX_Vector xs = *(const HVX_Vector *)&xb_sum[t0 + 1u][g_sb];
                HVX_Vector xsc = *(const HVX_Vector *)&xb_sc[t0 + 1u][g_sb];
                al1 = q4st_half_fold2_acc(al1, Q6_Vw_vsub_VwVw(dl01, xs), Q6_Vw_vsub_VwVw(dl11, xs), ws_lo, Q6_V_lo_W(Q6_W_vdeal_VVR(xsc, xsc, -64)));
            }
            Q4ST_DOT24_ACC(6, 4);
            {
                HVX_Vector xs = *(const HVX_Vector *)&xb_sum[t0 + 2u][g_sb];
                HVX_Vector xsc = *(const HVX_Vector *)&xb_sc[t0 + 2u][g_sb];
                al2 = q4st_half_fold2_acc(al2, Q6_Vw_vsub_VwVw(dl02, xs), Q6_Vw_vsub_VwVw(dl12, xs), ws_lo, Q6_V_lo_W(Q6_W_vdeal_VVR(xsc, xsc, -64)));
            }
            Q4ST_DOT24_ACC(7, 6);
            {
                HVX_Vector xs = *(const HVX_Vector *)&xb_sum[t0 + 3u][g_sb];
                HVX_Vector xsc = *(const HVX_Vector *)&xb_sc[t0 + 3u][g_sb];
                al3 = q4st_half_fold2_acc(al3, Q6_Vw_vsub_VwVw(dl03, xs), Q6_Vw_vsub_VwVw(dl13, xs), ws_lo, Q6_V_lo_W(Q6_W_vdeal_VVR(xsc, xsc, -64)));
            }

            {
                HVX_Vector xs, xsc;
                xs = *(const HVX_Vector *)&xb_sum[t0 + 0u][g_sb + 32u]; xsc = *(const HVX_Vector *)&xb_sc[t0 + 0u][g_sb];
                ah0 = q4st_half_fold2_acc(ah0, Q6_Vw_vsub_VwVw(d00, xs), Q6_Vw_vsub_VwVw(d10, xs), ws_hi, Q6_V_hi_W(Q6_W_vdeal_VVR(xsc, xsc, -64)));
                xs = *(const HVX_Vector *)&xb_sum[t0 + 1u][g_sb + 32u]; xsc = *(const HVX_Vector *)&xb_sc[t0 + 1u][g_sb];
                ah1 = q4st_half_fold2_acc(ah1, Q6_Vw_vsub_VwVw(d01, xs), Q6_Vw_vsub_VwVw(d11, xs), ws_hi, Q6_V_hi_W(Q6_W_vdeal_VVR(xsc, xsc, -64)));
                xs = *(const HVX_Vector *)&xb_sum[t0 + 2u][g_sb + 32u]; xsc = *(const HVX_Vector *)&xb_sc[t0 + 2u][g_sb];
                ah2 = q4st_half_fold2_acc(ah2, Q6_Vw_vsub_VwVw(d02, xs), Q6_Vw_vsub_VwVw(d12, xs), ws_hi, Q6_V_hi_W(Q6_W_vdeal_VVR(xsc, xsc, -64)));
                xs = *(const HVX_Vector *)&xb_sum[t0 + 3u][g_sb + 32u]; xsc = *(const HVX_Vector *)&xb_sc[t0 + 3u][g_sb];
                ah3 = q4st_half_fold2_acc(ah3, Q6_Vw_vsub_VwVw(d03, xs), Q6_Vw_vsub_VwVw(d13, xs), ws_hi, Q6_V_hi_W(Q6_W_vdeal_VVR(xsc, xsc, -64)));
            }
        }

        if (has_rem32) {
            const HVX_Vector *q0 = q0_row + (n_sb64 << 3);
            const HVX_Vector *q1 = q1_row + (n_sb64 << 3);
            const HVX_Vector *xt0 = xt0_base + (n_sb64 << 4) + 8u;
            const HVX_Vector *xt1 = xt1_base + (n_sb64 << 4) + 8u;
            const HVX_Vector *xt2 = xt2_base + (n_sb64 << 4) + 8u;
            const HVX_Vector *xt3 = xt3_base + (n_sb64 << 4) + 8u;
            HVX_Vector d00, d01, d02, d03, d10, d11, d12, d13;
            Q4ST_DOT24_FIRST(0, -8); Q4ST_DOT24_ACC(1, -6); Q4ST_DOT24_ACC(2, -4); Q4ST_DOT24_ACC(3, -2);
            HVX_Vector ws_rem = Q6_V_lo_W(Q6_W_vdeal_VVR(Q6_V_vror_VR(sv[sc_vecs_2r - 1u], 64), sv[n_sb64], -64));
            uint32_t g_sb = n_sb64 << 6;
            HVX_Vector xs, xsc;
            xs = *(const HVX_Vector *)&xb_sum[t0 + 0u][g_sb]; xsc = *(const HVX_Vector *)&xb_sc[t0 + 0u][g_sb];
            al0 = q4st_half_fold2_acc(al0, Q6_Vw_vsub_VwVw(d00, xs), Q6_Vw_vsub_VwVw(d10, xs), ws_rem, Q6_V_lo_W(Q6_W_vdeal_VVR(xsc, xsc, -64)));
            ah0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(ah0, v_zero), v_zero);
            xs = *(const HVX_Vector *)&xb_sum[t0 + 1u][g_sb]; xsc = *(const HVX_Vector *)&xb_sc[t0 + 1u][g_sb];
            al1 = q4st_half_fold2_acc(al1, Q6_Vw_vsub_VwVw(d01, xs), Q6_Vw_vsub_VwVw(d11, xs), ws_rem, Q6_V_lo_W(Q6_W_vdeal_VVR(xsc, xsc, -64)));
            ah1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(ah1, v_zero), v_zero);
            xs = *(const HVX_Vector *)&xb_sum[t0 + 2u][g_sb]; xsc = *(const HVX_Vector *)&xb_sc[t0 + 2u][g_sb];
            al2 = q4st_half_fold2_acc(al2, Q6_Vw_vsub_VwVw(d02, xs), Q6_Vw_vsub_VwVw(d12, xs), ws_rem, Q6_V_lo_W(Q6_W_vdeal_VVR(xsc, xsc, -64)));
            ah2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(ah2, v_zero), v_zero);
            xs = *(const HVX_Vector *)&xb_sum[t0 + 3u][g_sb]; xsc = *(const HVX_Vector *)&xb_sc[t0 + 3u][g_sb];
            al3 = q4st_half_fold2_acc(al3, Q6_Vw_vsub_VwVw(d03, xs), Q6_Vw_vsub_VwVw(d13, xs), ws_rem, Q6_V_lo_W(Q6_W_vdeal_VVR(xsc, xsc, -64)));
            ah3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(ah3, v_zero), v_zero);
        }

        q4s_reduce2_store(Q6_Vqf32_vadd_Vqf32Vqf32(al0, ah0), out + (size_t)(t0 + 0u) * out_stride + r, 2u);
        q4s_reduce2_store(Q6_Vqf32_vadd_Vqf32Vqf32(al1, ah1), out + (size_t)(t0 + 1u) * out_stride + r, 2u);
        q4s_reduce2_store(Q6_Vqf32_vadd_Vqf32Vqf32(al2, ah2), out + (size_t)(t0 + 2u) * out_stride + r, 2u);
        q4s_reduce2_store(Q6_Vqf32_vadd_Vqf32Vqf32(al3, ah3), out + (size_t)(t0 + 3u) * out_stride + r, 2u);
    }
}

__attribute__((noinline))
static void q4st_sb64_2x2(
    const uint8_t * __restrict qs_base, const uint16_t * __restrict sc_base,
    const uint8_t * __restrict xb_base, size_t xb_stride,
    const uint16_t (*xb_sc)[512], const int32_t (*xb_sum)[512],
    float * __restrict out, uint32_t out_stride,
    uint32_t r0, uint32_t r1, uint32_t cols, uint32_t t0
) {
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    uint32_t q_vecs_row = cols >> 8;
    uint32_t n_sb64     = cols >> 11;
    uint32_t has_rem32  = (cols >> 10) & 1u;
    uint32_t sc_vecs_2r = 2u * n_sb64 + has_rem32;

    const HVX_Vector *xt0_base = (const HVX_Vector *)(xb_base + (size_t)(t0 + 0u) * xb_stride);
    const HVX_Vector *xt1_base = (const HVX_Vector *)(xb_base + (size_t)(t0 + 1u) * xb_stride);

    for (uint32_t r = r0; r + 2u <= r1; r += 2u) {
        const HVX_Vector *q0_row = (const HVX_Vector *)(qs_base + (size_t)r * (size_t)(q_vecs_row << 7));
        const HVX_Vector *q1_row = q0_row + q_vecs_row;
        const HVX_Vector *sv = (const HVX_Vector *)(sc_base + (size_t)r * (size_t)(cols >> 5));
        HVX_Vector al0 = v_zero, al1 = v_zero, ah0 = v_zero, ah1 = v_zero;

        Q4ST_NO_UNROLL
        for (uint32_t sb = 0u; sb < n_sb64; sb++) {
            const HVX_Vector *q0 = q0_row + (sb << 3);
            const HVX_Vector *q1 = q1_row + (sb << 3);
            const HVX_Vector *xt0 = xt0_base + (sb << 4) + 8u;
            const HVX_Vector *xt1 = xt1_base + (sb << 4) + 8u;
            HVX_Vector s0 = sv[sb];
            HVX_Vector s1 = has_rem32
                ? Q6_V_valign_VVR(sv[n_sb64 + 1u + sb], sv[n_sb64 + sb], 64)
                : sv[n_sb64 + sb];
            HVX_VectorPair wsp = Q6_W_vdeal_VVR(s1, s0, -64);
            HVX_Vector ws_lo = Q6_V_lo_W(wsp), ws_hi = Q6_V_hi_W(wsp);
            uint32_t g_sb = sb << 6;
            HVX_Vector d00, d01, d10, d11;

            Q4ST_DOT22_FIRST(0, -8); Q4ST_DOT22_ACC(1, -6); Q4ST_DOT22_ACC(2, -4); Q4ST_DOT22_ACC(3, -2);
            Q4ST_BARRIER_PTR2(q0, q1);
            HVX_Vector dl00 = d00, dl01 = d01, dl10 = d10, dl11 = d11;

            Q4ST_DOT22_FIRST(4, 0);
            {
                HVX_Vector xs = *(const HVX_Vector *)&xb_sum[t0 + 0u][g_sb];
                HVX_Vector xsc = *(const HVX_Vector *)&xb_sc[t0 + 0u][g_sb];
                al0 = q4st_half_fold2_acc(al0, Q6_Vw_vsub_VwVw(dl00, xs), Q6_Vw_vsub_VwVw(dl10, xs), ws_lo, Q6_V_lo_W(Q6_W_vdeal_VVR(xsc, xsc, -64)));
            }
            Q4ST_DOT22_ACC(5, 2); Q4ST_DOT22_ACC(6, 4);
            {
                HVX_Vector xs = *(const HVX_Vector *)&xb_sum[t0 + 1u][g_sb];
                HVX_Vector xsc = *(const HVX_Vector *)&xb_sc[t0 + 1u][g_sb];
                al1 = q4st_half_fold2_acc(al1, Q6_Vw_vsub_VwVw(dl01, xs), Q6_Vw_vsub_VwVw(dl11, xs), ws_lo, Q6_V_lo_W(Q6_W_vdeal_VVR(xsc, xsc, -64)));
            }
            Q4ST_DOT22_ACC(7, 6);
            {
                HVX_Vector xs = *(const HVX_Vector *)&xb_sum[t0 + 0u][g_sb + 32u];
                HVX_Vector xsc = *(const HVX_Vector *)&xb_sc[t0 + 0u][g_sb];
                ah0 = q4st_half_fold2_acc(ah0, Q6_Vw_vsub_VwVw(d00, xs), Q6_Vw_vsub_VwVw(d10, xs), ws_hi, Q6_V_hi_W(Q6_W_vdeal_VVR(xsc, xsc, -64)));
                xs = *(const HVX_Vector *)&xb_sum[t0 + 1u][g_sb + 32u];
                xsc = *(const HVX_Vector *)&xb_sc[t0 + 1u][g_sb];
                ah1 = q4st_half_fold2_acc(ah1, Q6_Vw_vsub_VwVw(d01, xs), Q6_Vw_vsub_VwVw(d11, xs), ws_hi, Q6_V_hi_W(Q6_W_vdeal_VVR(xsc, xsc, -64)));
            }
        }

        if (has_rem32) {
            const HVX_Vector *q0 = q0_row + (n_sb64 << 3);
            const HVX_Vector *q1 = q1_row + (n_sb64 << 3);
            const HVX_Vector *xt0 = xt0_base + (n_sb64 << 4) + 8u;
            const HVX_Vector *xt1 = xt1_base + (n_sb64 << 4) + 8u;
            HVX_Vector d00, d01, d10, d11;
            Q4ST_DOT22_FIRST(0, -8); Q4ST_DOT22_ACC(1, -6); Q4ST_DOT22_ACC(2, -4); Q4ST_DOT22_ACC(3, -2);
            HVX_Vector ws_rem = Q6_V_lo_W(Q6_W_vdeal_VVR(Q6_V_vror_VR(sv[sc_vecs_2r - 1u], 64), sv[n_sb64], -64));
            uint32_t g_sb = n_sb64 << 6;
            HVX_Vector xs, xsc;
            xs = *(const HVX_Vector *)&xb_sum[t0 + 0u][g_sb]; xsc = *(const HVX_Vector *)&xb_sc[t0 + 0u][g_sb];
            al0 = q4st_half_fold2_acc(al0, Q6_Vw_vsub_VwVw(d00, xs), Q6_Vw_vsub_VwVw(d10, xs), ws_rem, Q6_V_lo_W(Q6_W_vdeal_VVR(xsc, xsc, -64)));
            ah0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(ah0, v_zero), v_zero);
            xs = *(const HVX_Vector *)&xb_sum[t0 + 1u][g_sb]; xsc = *(const HVX_Vector *)&xb_sc[t0 + 1u][g_sb];
            al1 = q4st_half_fold2_acc(al1, Q6_Vw_vsub_VwVw(d01, xs), Q6_Vw_vsub_VwVw(d11, xs), ws_rem, Q6_V_lo_W(Q6_W_vdeal_VVR(xsc, xsc, -64)));
            ah1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(ah1, v_zero), v_zero);
        }

        q4s_reduce2_store(Q6_Vqf32_vadd_Vqf32Vqf32(al0, ah0), out + (size_t)(t0 + 0u) * out_stride + r, 2u);
        q4s_reduce2_store(Q6_Vqf32_vadd_Vqf32Vqf32(al1, ah1), out + (size_t)(t0 + 1u) * out_stride + r, 2u);
    }
}

__attribute__((noinline))
static void q4st_sb64_4x1(
    const uint8_t * __restrict qs_base, const uint16_t * __restrict sc_base,
    const uint8_t * __restrict xb_base, size_t xb_stride,
    const uint16_t (*xb_sc)[512], const int32_t (*xb_sum)[512],
    float * __restrict out, uint32_t r0, uint32_t r1, uint32_t cols, uint32_t tok
) {
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    uint32_t q_vecs_row = cols >> 8;
    uint32_t n_sb64     = cols >> 11;
    uint32_t has_rem32  = (cols >> 10) & 1u;
    uint32_t sc_vecs_2r = 2u * n_sb64 + has_rem32;

    const HVX_Vector *xt0_base = (const HVX_Vector *)(xb_base + (size_t)tok * xb_stride);

    for (uint32_t r = r0; r + 4u <= r1; r += 4u) {
        const HVX_Vector *q0_row = (const HVX_Vector *)(qs_base + (size_t)r * (size_t)(q_vecs_row << 7));
        const HVX_Vector *q1_row = q0_row + q_vecs_row;
        const HVX_Vector *q2_row = q1_row + q_vecs_row;
        const HVX_Vector *q3_row = q2_row + q_vecs_row;
        const HVX_Vector *sv01 = (const HVX_Vector *)(sc_base + (size_t)r * (size_t)(cols >> 5));
        const HVX_Vector *sv23 = sv01 + sc_vecs_2r;
        HVX_Vector al01 = v_zero, al23 = v_zero, ah01 = v_zero, ah23 = v_zero;

        Q4ST_NO_UNROLL
        for (uint32_t sb = 0u; sb < n_sb64; sb++) {
            const HVX_Vector *q0 = q0_row + (sb << 3);
            const HVX_Vector *q1 = q1_row + (sb << 3);
            const HVX_Vector *q2 = q2_row + (sb << 3);
            const HVX_Vector *q3 = q3_row + (sb << 3);
            const HVX_Vector *xt0 = xt0_base + (sb << 4) + 8u;
            HVX_Vector s0 = sv01[sb];
            HVX_Vector s1 = has_rem32 ? Q6_V_valign_VVR(sv01[n_sb64 + 1u + sb], sv01[n_sb64 + sb], 64) : sv01[n_sb64 + sb];
            HVX_Vector s2 = sv23[sb];
            HVX_Vector s3 = has_rem32 ? Q6_V_valign_VVR(sv23[n_sb64 + 1u + sb], sv23[n_sb64 + sb], 64) : sv23[n_sb64 + sb];
            HVX_VectorPair wp01 = Q6_W_vdeal_VVR(s1, s0, -64);
            HVX_VectorPair wp23 = Q6_W_vdeal_VVR(s3, s2, -64);
            uint32_t g_sb = sb << 6;
            HVX_Vector xsc = *(const HVX_Vector *)&xb_sc[tok][g_sb];
            HVX_VectorPair xp = Q6_W_vdeal_VVR(xsc, xsc, -64);
            HVX_Vector d0, d1, d2, d3;

            Q4ST_DOT41_FIRST(0, -8); Q4ST_DOT41_ACC(1, -6); Q4ST_DOT41_ACC(2, -4); Q4ST_DOT41_ACC(3, -2);
            Q4ST_BARRIER_PTR4(q0, q1, q2, q3);
            HVX_Vector dl0 = d0, dl1 = d1, dl2 = d2, dl3 = d3;

            Q4ST_DOT41_FIRST(4, 0);
            {
                HVX_Vector xs = *(const HVX_Vector *)&xb_sum[tok][g_sb];
                al01 = q4st_half_fold2_acc(al01, Q6_Vw_vsub_VwVw(dl0, xs), Q6_Vw_vsub_VwVw(dl1, xs), Q6_V_lo_W(wp01), Q6_V_lo_W(xp));
                al23 = q4st_half_fold2_acc(al23, Q6_Vw_vsub_VwVw(dl2, xs), Q6_Vw_vsub_VwVw(dl3, xs), Q6_V_lo_W(wp23), Q6_V_lo_W(xp));
            }
            Q4ST_DOT41_ACC(5, 2); Q4ST_DOT41_ACC(6, 4); Q4ST_DOT41_ACC(7, 6);
            {
                HVX_Vector xs = *(const HVX_Vector *)&xb_sum[tok][g_sb + 32u];
                ah01 = q4st_half_fold2_acc(ah01, Q6_Vw_vsub_VwVw(d0, xs), Q6_Vw_vsub_VwVw(d1, xs), Q6_V_hi_W(wp01), Q6_V_hi_W(xp));
                ah23 = q4st_half_fold2_acc(ah23, Q6_Vw_vsub_VwVw(d2, xs), Q6_Vw_vsub_VwVw(d3, xs), Q6_V_hi_W(wp23), Q6_V_hi_W(xp));
            }
        }

        if (has_rem32) {
            const HVX_Vector *q0 = q0_row + (n_sb64 << 3);
            const HVX_Vector *q1 = q1_row + (n_sb64 << 3);
            const HVX_Vector *q2 = q2_row + (n_sb64 << 3);
            const HVX_Vector *q3 = q3_row + (n_sb64 << 3);
            const HVX_Vector *xt0 = xt0_base + (n_sb64 << 4) + 8u;
            HVX_Vector d0, d1, d2, d3;
            Q4ST_DOT41_FIRST(0, -8); Q4ST_DOT41_ACC(1, -6); Q4ST_DOT41_ACC(2, -4); Q4ST_DOT41_ACC(3, -2);
            HVX_Vector ws01 = Q6_V_lo_W(Q6_W_vdeal_VVR(Q6_V_vror_VR(sv01[sc_vecs_2r - 1u], 64), sv01[n_sb64], -64));
            HVX_Vector ws23 = Q6_V_lo_W(Q6_W_vdeal_VVR(Q6_V_vror_VR(sv23[sc_vecs_2r - 1u], 64), sv23[n_sb64], -64));
            uint32_t g_sb = n_sb64 << 6;
            HVX_Vector xs = *(const HVX_Vector *)&xb_sum[tok][g_sb];
            HVX_Vector xsc = *(const HVX_Vector *)&xb_sc[tok][g_sb];
            HVX_Vector xsc_lo = Q6_V_lo_W(Q6_W_vdeal_VVR(xsc, xsc, -64));
            al01 = q4st_half_fold2_acc(al01, Q6_Vw_vsub_VwVw(d0, xs), Q6_Vw_vsub_VwVw(d1, xs), ws01, xsc_lo);
            al23 = q4st_half_fold2_acc(al23, Q6_Vw_vsub_VwVw(d2, xs), Q6_Vw_vsub_VwVw(d3, xs), ws23, xsc_lo);
            ah01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(ah01, v_zero), v_zero);
            ah23 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(ah23, v_zero), v_zero);
        }

        q4s_reduce2_store(Q6_Vqf32_vadd_Vqf32Vqf32(al01, ah01), out + r + 0u, 2u);
        q4s_reduce2_store(Q6_Vqf32_vadd_Vqf32Vqf32(al23, ah23), out + r + 2u, 2u);
    }
}

__attribute__((noinline))
static void q4st_3072_2x4_blk32(
    const HVX_Vector * __restrict qv,
    const HVX_Vector * __restrict scv,
    q4st_thr_scratch_t * __restrict scr,
    float * __restrict out, uint32_t out_stride, uint32_t n_blocks32
) {
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector * __restrict sb0 = scr->s_buf[0];
    HVX_Vector * __restrict sb1 = scr->s_buf[1];
    HVX_Vector * __restrict sb2 = scr->s_buf[2];
    HVX_Vector * __restrict sb3 = scr->s_buf[3];
    const HVX_Vector *xt0 = scr->act.a4.xt_p8[0];
    const HVX_Vector *xt1 = scr->act.a4.xt_p8[1];
    const HVX_Vector *xt2 = scr->act.a4.xt_p8[2];
    const HVX_Vector *xt3 = scr->act.a4.xt_p8[3];
    const HVX_Vector *sm  = &scr->act.a4.sb_meta[8];
    const HVX_Vector *sm2 = &scr->act.a4.xt_tail[0];
    Q4ST_BARRIER_PTR3(sm, sm2, xt0);

    for (uint32_t blk = 0u; blk < n_blocks32; blk++) {
        HVX_Vector p_d200, p_d201, p_d202, p_d203, p_d210, p_d211, p_d212, p_d213;
        HVX_Vector p_al0, p_al1, p_al2, p_al3;
        HVX_Vector p_ws2;

        {
            const HVX_Vector *q0 = qv, *q1 = qv + 12u;
            HVX_Vector sv0 = scv[0], sv1 = scv[1], sv2 = scv[2];
            HVX_Vector s1 = Q6_V_valign_VVR(sv2, sv1, 64);
            HVX_VectorPair wsp = Q6_W_vdeal_VVR(s1, sv0, -64);
            HVX_Vector ws0 = Q6_V_lo_W(wsp);
            HVX_Vector ws1 = Q6_V_hi_W(wsp);
            p_ws2 = Q6_V_lo_W(Q6_W_vdeal_VVR(Q6_V_vror_VR(sv2, 64), sv1, -64));
            HVX_Vector d00, d01, d02, d03, d10, d11, d12, d13;

            Q4ST_DOT24_FIRST(0, -8); Q4ST_DOT24_ACC(1, -6); Q4ST_DOT24_ACC(2, -4); Q4ST_DOT24_ACC(3, -2);
            Q4ST_BARRIER_PTR2(q0, q1);
            HVX_Vector dl00 = d00, dl01 = d01, dl02 = d02, dl03 = d03;
            HVX_Vector dl10 = d10, dl11 = d11, dl12 = d12, dl13 = d13;

            Q4ST_DOT24_FIRST(4, 0);
            { HVX_Vector xs = sm[-8]; p_al0 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl00, xs), Q6_Vw_vsub_VwVw(dl10, xs), ws0, sm[-4], v_zero); }
            Q4ST_DOT24_ACC(5, 2);
            { HVX_Vector xs = sm[-7]; p_al1 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl01, xs), Q6_Vw_vsub_VwVw(dl11, xs), ws0, sm[-3], v_zero); }
            Q4ST_DOT24_ACC(6, 4);
            { HVX_Vector xs = sm[-6]; p_al2 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl02, xs), Q6_Vw_vsub_VwVw(dl12, xs), ws0, sm[-2], v_zero); }
            Q4ST_DOT24_ACC(7, 6);
            { HVX_Vector xs = sm[-5]; p_al3 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl03, xs), Q6_Vw_vsub_VwVw(dl13, xs), ws0, sm[-1], v_zero); }
            Q4ST_BARRIER_PTR2(q0, q1);
            HVX_Vector dm00 = d00, dm01 = d01, dm02 = d02, dm03 = d03;
            HVX_Vector dm10 = d10, dm11 = d11, dm12 = d12, dm13 = d13;

            Q4ST_DOT24_FIRST(8, 8);
            { HVX_Vector xs = sm[0]; HVX_Vector ah = q4st_half_fold2(Q6_Vw_vsub_VwVw(dm00, xs), Q6_Vw_vsub_VwVw(dm10, xs), ws1, sm[4], v_zero); sb0[0] = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(ah, v_zero), v_zero); }
            Q4ST_DOT24_ACC(9, 10);
            { HVX_Vector xs = sm[1]; HVX_Vector ah = q4st_half_fold2(Q6_Vw_vsub_VwVw(dm01, xs), Q6_Vw_vsub_VwVw(dm11, xs), ws1, sm[5], v_zero); sb1[0] = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(ah, v_zero), v_zero); }
            Q4ST_DOT24_ACC(10, 12);
            { HVX_Vector xs = sm[2]; HVX_Vector ah = q4st_half_fold2(Q6_Vw_vsub_VwVw(dm02, xs), Q6_Vw_vsub_VwVw(dm12, xs), ws1, sm[6], v_zero); sb2[0] = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(ah, v_zero), v_zero); }
            Q4ST_DOT24_ACC(11, 14);
            { HVX_Vector xs = sm[3]; HVX_Vector ah = q4st_half_fold2(Q6_Vw_vsub_VwVw(dm03, xs), Q6_Vw_vsub_VwVw(dm13, xs), ws1, sm[7], v_zero); sb3[0] = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(ah, v_zero), v_zero); }
            p_d200 = d00; p_d201 = d01; p_d202 = d02; p_d203 = d03;
            p_d210 = d10; p_d211 = d11; p_d212 = d12; p_d213 = d13;
        }

        Q4ST_NO_UNROLL
        for (uint32_t g2 = 1u; g2 < 16u; g2++) {
            const HVX_Vector *q0 = qv + g2 * 24u;
            const HVX_Vector *q1 = q0 + 12u;
            HVX_Vector d00, d01, d02, d03, d10, d11, d12, d13;

            Q4ST_DOT24_FIRST(0, -8);
            {
                HVX_Vector xs = sm2[0];
                HVX_Vector al = q4st_half_fold2_acc(p_al0, Q6_Vw_vsub_VwVw(p_d200, xs), Q6_Vw_vsub_VwVw(p_d210, xs), p_ws2, sm2[4]);
                sb0[g2 - 1u] = Q6_Vqf32_vadd_Vqf32Vqf32(al, sb0[g2 - 1u]);
            }
            Q4ST_DOT24_ACC(1, -6);
            {
                HVX_Vector xs = sm2[1];
                HVX_Vector al = q4st_half_fold2_acc(p_al1, Q6_Vw_vsub_VwVw(p_d201, xs), Q6_Vw_vsub_VwVw(p_d211, xs), p_ws2, sm2[5]);
                sb1[g2 - 1u] = Q6_Vqf32_vadd_Vqf32Vqf32(al, sb1[g2 - 1u]);
            }
            Q4ST_DOT24_ACC(2, -4);
            {
                HVX_Vector xs = sm2[2];
                HVX_Vector al = q4st_half_fold2_acc(p_al2, Q6_Vw_vsub_VwVw(p_d202, xs), Q6_Vw_vsub_VwVw(p_d212, xs), p_ws2, sm2[6]);
                sb2[g2 - 1u] = Q6_Vqf32_vadd_Vqf32Vqf32(al, sb2[g2 - 1u]);
            }
            Q4ST_DOT24_ACC(3, -2);
            {
                HVX_Vector xs = sm2[3];
                HVX_Vector al = q4st_half_fold2_acc(p_al3, Q6_Vw_vsub_VwVw(p_d203, xs), Q6_Vw_vsub_VwVw(p_d213, xs), p_ws2, sm2[7]);
                sb3[g2 - 1u] = Q6_Vqf32_vadd_Vqf32Vqf32(al, sb3[g2 - 1u]);
            }
            Q4ST_BARRIER_PTR2(q0, q1);

            HVX_Vector dl00 = d00, dl01 = d01, dl02 = d02, dl03 = d03;
            HVX_Vector dl10 = d10, dl11 = d11, dl12 = d12, dl13 = d13;
            HVX_Vector sv0 = scv[3u * g2 + 0u], sv1 = scv[3u * g2 + 1u], sv2 = scv[3u * g2 + 2u];
            HVX_Vector s1 = Q6_V_valign_VVR(sv2, sv1, 64);
            HVX_VectorPair wsp = Q6_W_vdeal_VVR(s1, sv0, -64);
            HVX_Vector ws0 = Q6_V_lo_W(wsp);
            HVX_Vector ws1 = Q6_V_hi_W(wsp);
            p_ws2 = Q6_V_lo_W(Q6_W_vdeal_VVR(Q6_V_vror_VR(sv2, 64), sv1, -64));

            Q4ST_DOT24_FIRST(4, 0);
            { HVX_Vector xs = sm[-8]; p_al0 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl00, xs), Q6_Vw_vsub_VwVw(dl10, xs), ws0, sm[-4], v_zero); }
            Q4ST_DOT24_ACC(5, 2);
            { HVX_Vector xs = sm[-7]; p_al1 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl01, xs), Q6_Vw_vsub_VwVw(dl11, xs), ws0, sm[-3], v_zero); }
            Q4ST_DOT24_ACC(6, 4);
            { HVX_Vector xs = sm[-6]; p_al2 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl02, xs), Q6_Vw_vsub_VwVw(dl12, xs), ws0, sm[-2], v_zero); }
            Q4ST_DOT24_ACC(7, 6);
            { HVX_Vector xs = sm[-5]; p_al3 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl03, xs), Q6_Vw_vsub_VwVw(dl13, xs), ws0, sm[-1], v_zero); }
            Q4ST_BARRIER_PTR2(q0, q1);
            HVX_Vector dm00 = d00, dm01 = d01, dm02 = d02, dm03 = d03;
            HVX_Vector dm10 = d10, dm11 = d11, dm12 = d12, dm13 = d13;

            Q4ST_DOT24_FIRST(8, 8);
            { HVX_Vector xs = sm[0]; HVX_Vector ah = q4st_half_fold2(Q6_Vw_vsub_VwVw(dm00, xs), Q6_Vw_vsub_VwVw(dm10, xs), ws1, sm[4], v_zero); sb0[g2] = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(ah, v_zero), v_zero); }
            Q4ST_DOT24_ACC(9, 10);
            { HVX_Vector xs = sm[1]; HVX_Vector ah = q4st_half_fold2(Q6_Vw_vsub_VwVw(dm01, xs), Q6_Vw_vsub_VwVw(dm11, xs), ws1, sm[5], v_zero); sb1[g2] = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(ah, v_zero), v_zero); }
            Q4ST_DOT24_ACC(10, 12);
            { HVX_Vector xs = sm[2]; HVX_Vector ah = q4st_half_fold2(Q6_Vw_vsub_VwVw(dm02, xs), Q6_Vw_vsub_VwVw(dm12, xs), ws1, sm[6], v_zero); sb2[g2] = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(ah, v_zero), v_zero); }
            Q4ST_DOT24_ACC(11, 14);
            { HVX_Vector xs = sm[3]; HVX_Vector ah = q4st_half_fold2(Q6_Vw_vsub_VwVw(dm03, xs), Q6_Vw_vsub_VwVw(dm13, xs), ws1, sm[7], v_zero); sb3[g2] = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(ah, v_zero), v_zero); }
            p_d200 = d00; p_d201 = d01; p_d202 = d02; p_d203 = d03;
            p_d210 = d10; p_d211 = d11; p_d212 = d12; p_d213 = d13;
        }

        {
            HVX_Vector al;
            al = q4st_half_fold2_acc(p_al0, Q6_Vw_vsub_VwVw(p_d200, sm2[0]), Q6_Vw_vsub_VwVw(p_d210, sm2[0]), p_ws2, sm2[4]);
            sb0[15] = Q6_Vqf32_vadd_Vqf32Vqf32(al, sb0[15]);
            al = q4st_half_fold2_acc(p_al1, Q6_Vw_vsub_VwVw(p_d201, sm2[1]), Q6_Vw_vsub_VwVw(p_d211, sm2[1]), p_ws2, sm2[5]);
            sb1[15] = Q6_Vqf32_vadd_Vqf32Vqf32(al, sb1[15]);
            al = q4st_half_fold2_acc(p_al2, Q6_Vw_vsub_VwVw(p_d202, sm2[2]), Q6_Vw_vsub_VwVw(p_d212, sm2[2]), p_ws2, sm2[6]);
            sb2[15] = Q6_Vqf32_vadd_Vqf32Vqf32(al, sb2[15]);
            al = q4st_half_fold2_acc(p_al3, Q6_Vw_vsub_VwVw(p_d203, sm2[3]), Q6_Vw_vsub_VwVw(p_d213, sm2[3]), p_ws2, sm2[7]);
            sb3[15] = Q6_Vqf32_vadd_Vqf32Vqf32(al, sb3[15]);
        }

        for (uint32_t t = 0u; t < 4u; t++) {
            const HVX_Vector *sb = scr->s_buf[t];
            HVX_Vector o0 = q4s_fold16(q4s_fold32(sb[0], sb[1]),   q4s_fold32(sb[2], sb[3]));
            HVX_Vector o1 = q4s_fold16(q4s_fold32(sb[4], sb[5]),   q4s_fold32(sb[6], sb[7]));
            HVX_Vector o2 = q4s_fold16(q4s_fold32(sb[8], sb[9]),   q4s_fold32(sb[10], sb[11]));
            HVX_Vector o3 = q4s_fold16(q4s_fold32(sb[12], sb[13]), q4s_fold32(sb[14], sb[15]));
            hvx_store_unaligned(out + (size_t)t * out_stride + (blk << 5),
                q4s_fold4_sf(q4s_fold8(o0, o1), q4s_fold8(o2, o3)));
        }
        qv += 384u;
        scv += 48u;
    }
}

__attribute__((noinline))
static void q4st_3072_2x2_blk32(
    const HVX_Vector * __restrict qv,
    const HVX_Vector * __restrict scv,
    q4st_thr_scratch_t * __restrict scr,
    float * __restrict out, uint32_t out_stride, uint32_t n_blocks32
) {
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector * __restrict sb0 = scr->s_buf[0];
    HVX_Vector * __restrict sb1 = scr->s_buf[1];
    const HVX_Vector *xt0 = scr->act.a2.xt_p8[0];
    const HVX_Vector *xt1 = scr->act.a2.xt_p8[1];
    const HVX_Vector *sm  = &scr->act.a2.sb_meta[0];
    const HVX_Vector *sm2 = &scr->act.a2.xt_tail[0];
    Q4ST_BARRIER_PTR3(sm, sm2, xt0);

    for (uint32_t blk = 0u; blk < n_blocks32; blk++) {
        HVX_Vector p_d200, p_d201, p_d210, p_d211;
        HVX_Vector p_al0, p_al1, p_ah0, p_ah1, p_ws2;

        {
            const HVX_Vector *q0 = qv, *q1 = qv + 12u;
            HVX_Vector sv0 = scv[0], sv1 = scv[1], sv2 = scv[2];
            HVX_Vector s1 = Q6_V_valign_VVR(sv2, sv1, 64);
            HVX_VectorPair wsp = Q6_W_vdeal_VVR(s1, sv0, -64);
            HVX_Vector ws0 = Q6_V_lo_W(wsp);
            HVX_Vector ws1 = Q6_V_hi_W(wsp);
            p_ws2 = Q6_V_lo_W(Q6_W_vdeal_VVR(Q6_V_vror_VR(sv2, 64), sv1, -64));
            HVX_Vector d00, d01, d10, d11;

            Q4ST_DOT22_FIRST(0, -8); Q4ST_DOT22_ACC(1, -6); Q4ST_DOT22_ACC(2, -4); Q4ST_DOT22_ACC(3, -2);
            Q4ST_BARRIER_PTR2(q0, q1);
            HVX_Vector dl00 = d00, dl01 = d01, dl10 = d10, dl11 = d11;

            Q4ST_DOT22_FIRST(4, 0);
            { HVX_Vector xs = sm[0]; p_al0 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl00, xs), Q6_Vw_vsub_VwVw(dl10, xs), ws0, sm[2], v_zero); }
            Q4ST_DOT22_ACC(5, 2);
            Q4ST_DOT22_ACC(6, 4);
            { HVX_Vector xs = sm[1]; p_al1 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl01, xs), Q6_Vw_vsub_VwVw(dl11, xs), ws0, sm[3], v_zero); }
            Q4ST_DOT22_ACC(7, 6);
            Q4ST_BARRIER_PTR2(q0, q1);
            HVX_Vector dm00 = d00, dm01 = d01, dm10 = d10, dm11 = d11;

            Q4ST_DOT22_FIRST(8, 8);
            { HVX_Vector xs = sm[4]; HVX_Vector ah = q4st_half_fold2(Q6_Vw_vsub_VwVw(dm00, xs), Q6_Vw_vsub_VwVw(dm10, xs), ws1, sm[6], v_zero); p_ah0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(ah, v_zero), v_zero); }
            Q4ST_DOT22_ACC(9, 10);
            Q4ST_DOT22_ACC(10, 12);
            { HVX_Vector xs = sm[5]; HVX_Vector ah = q4st_half_fold2(Q6_Vw_vsub_VwVw(dm01, xs), Q6_Vw_vsub_VwVw(dm11, xs), ws1, sm[7], v_zero); p_ah1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(ah, v_zero), v_zero); }
            Q4ST_DOT22_ACC(11, 14);
            p_d200 = d00; p_d201 = d01; p_d210 = d10; p_d211 = d11;
        }

        Q4ST_NO_UNROLL
        for (uint32_t g2 = 1u; g2 < 16u; g2++) {
            const HVX_Vector *q0 = qv + g2 * 24u;
            const HVX_Vector *q1 = q0 + 12u;
            HVX_Vector d00, d01, d10, d11;

            Q4ST_DOT22_FIRST(0, -8);
            {
                HVX_Vector xs = sm2[0];
                HVX_Vector al = q4st_half_fold2_acc(p_al0, Q6_Vw_vsub_VwVw(p_d200, xs), Q6_Vw_vsub_VwVw(p_d210, xs), p_ws2, sm2[2]);
                sb0[g2 - 1u] = Q6_Vqf32_vadd_Vqf32Vqf32(al, p_ah0);
            }
            Q4ST_DOT22_ACC(1, -6);
            Q4ST_DOT22_ACC(2, -4);
            {
                HVX_Vector xs = sm2[1];
                HVX_Vector al = q4st_half_fold2_acc(p_al1, Q6_Vw_vsub_VwVw(p_d201, xs), Q6_Vw_vsub_VwVw(p_d211, xs), p_ws2, sm2[3]);
                sb1[g2 - 1u] = Q6_Vqf32_vadd_Vqf32Vqf32(al, p_ah1);
            }
            Q4ST_DOT22_ACC(3, -2);
            Q4ST_BARRIER_PTR2(q0, q1);

            HVX_Vector dl00 = d00, dl01 = d01, dl10 = d10, dl11 = d11;
            HVX_Vector sv0 = scv[3u * g2 + 0u], sv1 = scv[3u * g2 + 1u], sv2 = scv[3u * g2 + 2u];
            HVX_Vector s1 = Q6_V_valign_VVR(sv2, sv1, 64);
            HVX_VectorPair wsp = Q6_W_vdeal_VVR(s1, sv0, -64);
            HVX_Vector ws0 = Q6_V_lo_W(wsp);
            HVX_Vector ws1 = Q6_V_hi_W(wsp);
            p_ws2 = Q6_V_lo_W(Q6_W_vdeal_VVR(Q6_V_vror_VR(sv2, 64), sv1, -64));

            Q4ST_DOT22_FIRST(4, 0);
            { HVX_Vector xs = sm[0]; p_al0 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl00, xs), Q6_Vw_vsub_VwVw(dl10, xs), ws0, sm[2], v_zero); }
            Q4ST_DOT22_ACC(5, 2);
            Q4ST_DOT22_ACC(6, 4);
            { HVX_Vector xs = sm[1]; p_al1 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl01, xs), Q6_Vw_vsub_VwVw(dl11, xs), ws0, sm[3], v_zero); }
            Q4ST_DOT22_ACC(7, 6);
            Q4ST_BARRIER_PTR2(q0, q1);
            HVX_Vector dm00 = d00, dm01 = d01, dm10 = d10, dm11 = d11;

            Q4ST_DOT22_FIRST(8, 8);
            { HVX_Vector xs = sm[4]; HVX_Vector ah = q4st_half_fold2(Q6_Vw_vsub_VwVw(dm00, xs), Q6_Vw_vsub_VwVw(dm10, xs), ws1, sm[6], v_zero); p_ah0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(ah, v_zero), v_zero); }
            Q4ST_DOT22_ACC(9, 10);
            Q4ST_DOT22_ACC(10, 12);
            { HVX_Vector xs = sm[5]; HVX_Vector ah = q4st_half_fold2(Q6_Vw_vsub_VwVw(dm01, xs), Q6_Vw_vsub_VwVw(dm11, xs), ws1, sm[7], v_zero); p_ah1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(ah, v_zero), v_zero); }
            Q4ST_DOT22_ACC(11, 14);
            p_d200 = d00; p_d201 = d01; p_d210 = d10; p_d211 = d11;
        }

        {
            HVX_Vector al;
            al = q4st_half_fold2_acc(p_al0, Q6_Vw_vsub_VwVw(p_d200, sm2[0]), Q6_Vw_vsub_VwVw(p_d210, sm2[0]), p_ws2, sm2[2]);
            sb0[15] = Q6_Vqf32_vadd_Vqf32Vqf32(al, p_ah0);
            al = q4st_half_fold2_acc(p_al1, Q6_Vw_vsub_VwVw(p_d201, sm2[1]), Q6_Vw_vsub_VwVw(p_d211, sm2[1]), p_ws2, sm2[3]);
            sb1[15] = Q6_Vqf32_vadd_Vqf32Vqf32(al, p_ah1);
        }

        for (uint32_t t = 0u; t < 2u; t++) {
            const HVX_Vector *sb = scr->s_buf[t];
            HVX_Vector o0 = q4s_fold16(q4s_fold32(sb[0], sb[1]),   q4s_fold32(sb[2], sb[3]));
            HVX_Vector o1 = q4s_fold16(q4s_fold32(sb[4], sb[5]),   q4s_fold32(sb[6], sb[7]));
            HVX_Vector o2 = q4s_fold16(q4s_fold32(sb[8], sb[9]),   q4s_fold32(sb[10], sb[11]));
            HVX_Vector o3 = q4s_fold16(q4s_fold32(sb[12], sb[13]), q4s_fold32(sb[14], sb[15]));
            hvx_store_unaligned(out + (size_t)t * out_stride + (blk << 5),
                q4s_fold4_sf(q4s_fold8(o0, o1), q4s_fold8(o2, o3)));
        }
        qv += 384u;
        scv += 48u;
    }
}

__attribute__((noinline))
static void q4st_3072_4x1_blk32(
    const HVX_Vector * __restrict qv,
    const HVX_Vector * __restrict scv,
    q4st_thr_scratch_t * __restrict scr,
    float * __restrict out, uint32_t n_blocks32
) {
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector * __restrict q_buf = scr->s_buf[0];
    const HVX_Vector *xt0 = scr->act.a1.xt_p8;
    const HVX_Vector *sm  = &scr->act.a1.sb_meta[0];
    const HVX_Vector *tm  = &scr->act.a1.tail_meta[0];
    Q4ST_BARRIER_PTR3(sm, tm, xt0);

    for (uint32_t blk = 0u; blk < n_blocks32; blk++) {
        HVX_Vector p_d20, p_d21, p_d22, p_d23;
        HVX_Vector p_al01, p_al23, p_ah01, p_ah23;
        HVX_Vector p_ws2_01, p_ws2_23;

        {
            const HVX_Vector *q0 = qv, *q1 = qv + 12u, *q2 = qv + 24u, *q3 = qv + 36u;
            HVX_Vector s00 = scv[0], s01 = scv[1], s02 = scv[2];
            HVX_Vector s20 = scv[3], s21 = scv[4], s22 = scv[5];
            HVX_VectorPair wp01 = Q6_W_vdeal_VVR(Q6_V_valign_VVR(s02, s01, 64), s00, -64);
            HVX_VectorPair wp23 = Q6_W_vdeal_VVR(Q6_V_valign_VVR(s22, s21, 64), s20, -64);
            HVX_Vector ws0_01 = Q6_V_lo_W(wp01), ws1_01 = Q6_V_hi_W(wp01);
            HVX_Vector ws0_23 = Q6_V_lo_W(wp23), ws1_23 = Q6_V_hi_W(wp23);
            p_ws2_01 = Q6_V_lo_W(Q6_W_vdeal_VVR(Q6_V_vror_VR(s02, 64), s01, -64));
            p_ws2_23 = Q6_V_lo_W(Q6_W_vdeal_VVR(Q6_V_vror_VR(s22, 64), s21, -64));
            HVX_Vector d0, d1, d2, d3;

            Q4ST_DOT41_PAIR_FIRST(0, -8); Q4ST_DOT41_PAIR_ACC(2, -4);
            Q4ST_BARRIER_PTR4(q0, q1, q2, q3);
            HVX_Vector dl0 = d0, dl1 = d1, dl2 = d2, dl3 = d3;

            Q4ST_DOT41_PAIR_FIRST(4, 0);
            { HVX_Vector xs = sm[0]; p_al01 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl0, xs), Q6_Vw_vsub_VwVw(dl1, xs), ws0_01, sm[1], v_zero); }
            Q4ST_DOT41_PAIR_ACC(6, 4);
            { HVX_Vector xs = sm[0]; p_al23 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl2, xs), Q6_Vw_vsub_VwVw(dl3, xs), ws0_23, sm[1], v_zero); }
            Q4ST_BARRIER_PTR4(q0, q1, q2, q3);
            HVX_Vector dm0 = d0, dm1 = d1, dm2 = d2, dm3 = d3;

            Q4ST_DOT41_PAIR_FIRST(8, 8);
            { HVX_Vector xs = sm[2]; HVX_Vector ah = q4st_half_fold2(Q6_Vw_vsub_VwVw(dm0, xs), Q6_Vw_vsub_VwVw(dm1, xs), ws1_01, sm[3], v_zero); p_ah01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(ah, v_zero), v_zero); }
            Q4ST_DOT41_PAIR_ACC(10, 12);
            { HVX_Vector xs = sm[2]; HVX_Vector ah = q4st_half_fold2(Q6_Vw_vsub_VwVw(dm2, xs), Q6_Vw_vsub_VwVw(dm3, xs), ws1_23, sm[3], v_zero); p_ah23 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(ah, v_zero), v_zero); }
            p_d20 = d0; p_d21 = d1; p_d22 = d2; p_d23 = d3;
        }

        Q4ST_NO_UNROLL
        for (uint32_t g4 = 1u; g4 < 8u; g4++) {
            const HVX_Vector *q0 = qv + g4 * 48u;
            const HVX_Vector *q1 = q0 + 12u;
            const HVX_Vector *q2 = q0 + 24u;
            const HVX_Vector *q3 = q0 + 36u;
            HVX_Vector d0, d1, d2, d3;
            HVX_Vector s01_out, s23_out;

            Q4ST_DOT41_PAIR_FIRST(0, -8);
            {
                HVX_Vector xs = tm[0];
                HVX_Vector al = q4st_half_fold2_acc(p_al01, Q6_Vw_vsub_VwVw(p_d20, xs), Q6_Vw_vsub_VwVw(p_d21, xs), p_ws2_01, tm[1]);
                s01_out = Q6_Vqf32_vadd_Vqf32Vqf32(al, p_ah01);
            }
            Q4ST_DOT41_PAIR_ACC(2, -4);
            {
                HVX_Vector xs = tm[0];
                HVX_Vector al = q4st_half_fold2_acc(p_al23, Q6_Vw_vsub_VwVw(p_d22, xs), Q6_Vw_vsub_VwVw(p_d23, xs), p_ws2_23, tm[1]);
                s23_out = Q6_Vqf32_vadd_Vqf32Vqf32(al, p_ah23);
            }
            q_buf[g4 - 1u] = q4s_fold32(s01_out, s23_out);
            Q4ST_BARRIER_PTR4(q0, q1, q2, q3);

            HVX_Vector dl0 = d0, dl1 = d1, dl2 = d2, dl3 = d3;
            const HVX_Vector *sv = scv + g4 * 6u;
            HVX_Vector s00 = sv[0], s01 = sv[1], s02 = sv[2];
            HVX_Vector s20 = sv[3], s21 = sv[4], s22 = sv[5];
            HVX_VectorPair wp01 = Q6_W_vdeal_VVR(Q6_V_valign_VVR(s02, s01, 64), s00, -64);
            HVX_VectorPair wp23 = Q6_W_vdeal_VVR(Q6_V_valign_VVR(s22, s21, 64), s20, -64);
            HVX_Vector ws0_01 = Q6_V_lo_W(wp01), ws1_01 = Q6_V_hi_W(wp01);
            HVX_Vector ws0_23 = Q6_V_lo_W(wp23), ws1_23 = Q6_V_hi_W(wp23);
            p_ws2_01 = Q6_V_lo_W(Q6_W_vdeal_VVR(Q6_V_vror_VR(s02, 64), s01, -64));
            p_ws2_23 = Q6_V_lo_W(Q6_W_vdeal_VVR(Q6_V_vror_VR(s22, 64), s21, -64));

            Q4ST_DOT41_PAIR_FIRST(4, 0);
            { HVX_Vector xs = sm[0]; p_al01 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl0, xs), Q6_Vw_vsub_VwVw(dl1, xs), ws0_01, sm[1], v_zero); }
            Q4ST_DOT41_PAIR_ACC(6, 4);
            { HVX_Vector xs = sm[0]; p_al23 = q4st_half_fold2(Q6_Vw_vsub_VwVw(dl2, xs), Q6_Vw_vsub_VwVw(dl3, xs), ws0_23, sm[1], v_zero); }
            Q4ST_BARRIER_PTR4(q0, q1, q2, q3);
            HVX_Vector dm0 = d0, dm1 = d1, dm2 = d2, dm3 = d3;

            Q4ST_DOT41_PAIR_FIRST(8, 8);
            { HVX_Vector xs = sm[2]; HVX_Vector ah = q4st_half_fold2(Q6_Vw_vsub_VwVw(dm0, xs), Q6_Vw_vsub_VwVw(dm1, xs), ws1_01, sm[3], v_zero); p_ah01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(ah, v_zero), v_zero); }
            Q4ST_DOT41_PAIR_ACC(10, 12);
            { HVX_Vector xs = sm[2]; HVX_Vector ah = q4st_half_fold2(Q6_Vw_vsub_VwVw(dm2, xs), Q6_Vw_vsub_VwVw(dm3, xs), ws1_23, sm[3], v_zero); p_ah23 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(ah, v_zero), v_zero); }
            p_d20 = d0; p_d21 = d1; p_d22 = d2; p_d23 = d3;
        }

        {
            HVX_Vector xs = tm[0];
            HVX_Vector al01 = q4st_half_fold2_acc(p_al01, Q6_Vw_vsub_VwVw(p_d20, xs), Q6_Vw_vsub_VwVw(p_d21, xs), p_ws2_01, tm[1]);
            HVX_Vector al23 = q4st_half_fold2_acc(p_al23, Q6_Vw_vsub_VwVw(p_d22, xs), Q6_Vw_vsub_VwVw(p_d23, xs), p_ws2_23, tm[1]);
            q_buf[7] = q4s_fold32(Q6_Vqf32_vadd_Vqf32Vqf32(al01, p_ah01), Q6_Vqf32_vadd_Vqf32Vqf32(al23, p_ah23));
        }

        HVX_Vector o0 = q4s_fold16(q_buf[0], q_buf[1]);
        HVX_Vector o1 = q4s_fold16(q_buf[2], q_buf[3]);
        HVX_Vector o2 = q4s_fold16(q_buf[4], q_buf[5]);
        HVX_Vector o3 = q4s_fold16(q_buf[6], q_buf[7]);
        hvx_store_unaligned(out + (blk << 5), q4s_fold4_sf(q4s_fold8(o0, o1), q4s_fold8(o2, o3)));
        qv += 384u;
        scv += 48u;
    }
}

__attribute__((noinline))
static void run_q4_stripe_gemm_batch_range_core(
    const uint8_t *qs_base, const uint16_t *sc_base,
    const uint8_t *xb_base, size_t xb_stride,
    const uint16_t (*xb_sc)[512], const int32_t (*xb_sum)[512],
    float *out, uint32_t out_stride,
    uint32_t r0, uint32_t r1, uint32_t cols, uint32_t batch,
    q4st_thr_scratch_t * __restrict scr
) {
    if (r0 >= r1 || batch == 0u) return;

    if (cols == 1536u) {
        uint32_t r_al = r0;
        while (r_al < r1 && ((((uintptr_t)(sc_base + (size_t)r_al * 48u)) & 127u) != 0u)) {
            r_al++;
        }
        if (r_al > r0) {
            q4st_1536_rem(qs_base, sc_base, xb_base, xb_stride, xb_sc, xb_sum, out, out_stride, r0, r_al, 0u, batch);
        }
        uint32_t n_rows = (r1 > r_al) ? (r1 - r_al) : 0u;
        uint32_t n_blk32 = n_rows >> 5;
        uint32_t r_rem = r_al + (n_blk32 << 5);
        const HVX_Vector *qv = (const HVX_Vector *)(qs_base + (size_t)r_al * 768u);
        const HVX_Vector *scv = (const HVX_Vector *)(sc_base + (size_t)r_al * 48u);

        uint32_t t = 0u;
        while (t < batch) {
            uint32_t rem_t = batch - t;
            if (rem_t >= 4u) {
                if (n_blk32 > 0u) {
                    q4st_build_act4(&scr->act.a4, xb_base, xb_stride, xb_sc, xb_sum, t, 2u);
                    q4st_1536_2x4_blk32(qv, scv, scr, out + (size_t)t * out_stride + r_al, out_stride, n_blk32);
                }
                if (r_rem < r1) {
                    q4st_1536_rem(qs_base, sc_base, xb_base, xb_stride, xb_sc, xb_sum, out, out_stride, r_rem, r1, t, 4u);
                }
                t += 4u;
            } else if (rem_t >= 2u) {
                if (n_blk32 > 0u) {
                    q4st_build_act2(&scr->act.a2, xb_base, xb_stride, xb_sc, xb_sum, t, 2u);
                    q4st_1536_2x2_blk32(qv, scv, scr, out + (size_t)t * out_stride + r_al, out_stride, n_blk32);
                }
                if (r_rem < r1) {
                    q4st_1536_rem(qs_base, sc_base, xb_base, xb_stride, xb_sc, xb_sum, out, out_stride, r_rem, r1, t, 2u);
                }
                t += 2u;
            } else {
                if (n_blk32 > 0u) {
                    q4st_build_act1(&scr->act.a1, xb_base, xb_stride, xb_sc, xb_sum, t, 2u);
                    q4st_1536_4x1_blk32(qv, scv, scr, out + (size_t)t * out_stride + r_al, n_blk32);
                }
                if (r_rem < r1) {
                    q4st_1536_rem(qs_base, sc_base, xb_base, xb_stride, xb_sc, xb_sum, out, out_stride, r_rem, r1, t, 1u);
                }
                t += 1u;
            }
        }
        return;
    }

    if (cols == 2048u) {
        uint32_t n_rows = r1 - r0;
        uint32_t n_blk32 = n_rows >> 5;
        uint32_t r_rem = r0 + (n_blk32 << 5);
        const HVX_Vector *qv = (const HVX_Vector *)(qs_base + (size_t)r0 * 1024u);
        const HVX_Vector *scv = (const HVX_Vector *)(sc_base + (size_t)r0 * 64u);
        uint32_t sc_al = (((uintptr_t)scv) & 127u) == 0u;
        if (!sc_al) {
            n_blk32 = 0u;
            r_rem = r0;
        }

        uint32_t t = 0u;
        while (t < batch) {
            uint32_t rem_t = batch - t;
            if (rem_t >= 4u) {
                if (n_blk32 > 0u) {
                    q4st_build_act4(&scr->act.a4, xb_base, xb_stride, xb_sc, xb_sum, t, 0u);
                    q4st_2048_2x4_blk32(qv, scv, scr, out + (size_t)t * out_stride + r0, out_stride, n_blk32);
                }
                if (r_rem < r1) {
                    q4st_2048_rem(qs_base, sc_base, xb_base, xb_stride, xb_sc, xb_sum, out, out_stride, r_rem, r1, t, 4u);
                }
                t += 4u;
            } else if (rem_t >= 2u) {
                if (n_blk32 > 0u) {
                    q4st_build_act2(&scr->act.a2, xb_base, xb_stride, xb_sc, xb_sum, t, 0u);
                    q4st_2048_2x2_blk32(qv, scv, scr, out + (size_t)t * out_stride + r0, out_stride, n_blk32);
                }
                if (r_rem < r1) {
                    q4st_2048_rem(qs_base, sc_base, xb_base, xb_stride, xb_sc, xb_sum, out, out_stride, r_rem, r1, t, 2u);
                }
                t += 2u;
            } else {
                if (n_blk32 > 0u) {
                    q4st_build_act1(&scr->act.a1, xb_base, xb_stride, xb_sc, xb_sum, t, 0u);
                    q4st_2048_4x1_blk32(qv, scv, scr, out + (size_t)t * out_stride + r0, n_blk32);
                }
                if (r_rem < r1) {
                    q4st_2048_rem(qs_base, sc_base, xb_base, xb_stride, xb_sc, xb_sum, out, out_stride, r_rem, r1, t, 1u);
                }
                t += 1u;
            }
        }
        return;
    }

    if (cols == 2560u) {
        uint32_t r_al = r0;
        while (r_al < r1 && ((((uintptr_t)(sc_base + (size_t)r_al * 80u)) & 127u) != 0u)) {
            r_al++;
        }
        if (r_al > r0) {
            q4st_2560_rem(qs_base, sc_base, xb_base, xb_stride, xb_sc, xb_sum, out, out_stride, r0, r_al, 0u, batch);
        }

        uint32_t n_rows = (r1 > r_al) ? (r1 - r_al) : 0u;
        uint32_t n_blk32 = n_rows >> 5;
        uint32_t r_rem = r_al + (n_blk32 << 5);
        const HVX_Vector *qv = (const HVX_Vector *)(qs_base + (size_t)r_al * 1280u);
        const HVX_Vector *scv = (const HVX_Vector *)(sc_base + (size_t)r_al * 80u);

        uint32_t t = 0u;
        while (t < batch) {
            uint32_t rem_t = batch - t;
            if (rem_t >= 4u) {
                if (n_blk32 > 0u) {
                    q4st_build_act4(&scr->act.a4, xb_base, xb_stride, xb_sc, xb_sum, t, 1u);
                    q4st_2560_2x4_blk32(qv, scv, scr, out + (size_t)t * out_stride + r_al, out_stride, n_blk32);
                }
                if (r_rem < r1) {
                    q4st_2560_rem(qs_base, sc_base, xb_base, xb_stride, xb_sc, xb_sum, out, out_stride, r_rem, r1, t, 4u);
                }
                t += 4u;
            } else if (rem_t >= 2u) {
                if (n_blk32 > 0u) {
                    q4st_build_act2(&scr->act.a2, xb_base, xb_stride, xb_sc, xb_sum, t, 1u);
                    q4st_2560_2x2_blk32(qv, scv, scr, out + (size_t)t * out_stride + r_al, out_stride, n_blk32);
                }
                if (r_rem < r1) {
                    q4st_2560_rem(qs_base, sc_base, xb_base, xb_stride, xb_sc, xb_sum, out, out_stride, r_rem, r1, t, 2u);
                }
                t += 2u;
            } else {
                if (n_blk32 > 0u) {
                    q4st_build_act1(&scr->act.a1, xb_base, xb_stride, xb_sc, xb_sum, t, 1u);
                    q4st_2560_4x1_blk32(qv, scv, scr, out + (size_t)t * out_stride + r_al, n_blk32);
                }
                if (r_rem < r1) {
                    q4st_2560_rem(qs_base, sc_base, xb_base, xb_stride, xb_sc, xb_sum, out, out_stride, r_rem, r1, t, 1u);
                }
                t += 1u;
            }
        }
        return;
    }

    if (cols == 3072u) {
        uint32_t r_al = r0;
        while (r_al < r1 && ((((uintptr_t)(sc_base + (size_t)r_al * 96u)) & 127u) != 0u)) {
            r_al++;
        }
        if (r_al > r0) {
            q4st_generic_range(qs_base, sc_base, xb_base, xb_stride, xb_sc, xb_sum, out, out_stride, r0, r_al, cols, batch);
        }

        uint32_t n_rows = (r1 > r_al) ? (r1 - r_al) : 0u;
        uint32_t n_blk32 = n_rows >> 5;
        uint32_t r_rem = r_al + (n_blk32 << 5);
        uint32_t rem_rows = (r1 > r_rem) ? (r1 - r_rem) : 0u;
        uint32_t r_even = r_rem + (rem_rows & ~1u);
        uint32_t r_quad = r_rem + (rem_rows & ~3u);
        const HVX_Vector *qv = (const HVX_Vector *)(qs_base + (size_t)r_al * 1536u);
        const HVX_Vector *scv = (const HVX_Vector *)(sc_base + (size_t)r_al * 96u);

        uint32_t t = 0u;
        while (t < batch) {
            uint32_t rem_t = batch - t;
            if (rem_t >= 4u) {
                if (n_blk32 > 0u) {
                    q4st_build_act4(&scr->act.a4, xb_base, xb_stride, xb_sc, xb_sum, t, 3u);
                    q4st_3072_2x4_blk32(qv, scv, scr, out + (size_t)t * out_stride + r_al, out_stride, n_blk32);
                }
                if (r_even > r_rem) {
                    q4st_sb64_2x4(qs_base, sc_base, xb_base, xb_stride, xb_sc, xb_sum, out, out_stride, r_rem, r_even, cols, t);
                }
                if (r_even < r1) {
                    q4st_generic_range(qs_base, sc_base, xb_base + (size_t)t * xb_stride, xb_stride, &xb_sc[t], &xb_sum[t], out + (size_t)t * out_stride, out_stride, r_even, r1, cols, 4u);
                }
                t += 4u;
            } else if (rem_t >= 2u) {
                if (n_blk32 > 0u) {
                    q4st_build_act2(&scr->act.a2, xb_base, xb_stride, xb_sc, xb_sum, t, 3u);
                    q4st_3072_2x2_blk32(qv, scv, scr, out + (size_t)t * out_stride + r_al, out_stride, n_blk32);
                }
                if (r_even > r_rem) {
                    q4st_sb64_2x2(qs_base, sc_base, xb_base, xb_stride, xb_sc, xb_sum, out, out_stride, r_rem, r_even, cols, t);
                }
                if (r_even < r1) {
                    q4st_generic_range(qs_base, sc_base, xb_base + (size_t)t * xb_stride, xb_stride, &xb_sc[t], &xb_sum[t], out + (size_t)t * out_stride, out_stride, r_even, r1, cols, 2u);
                }
                t += 2u;
            } else {
                if (n_blk32 > 0u) {
                    q4st_build_act1(&scr->act.a1, xb_base, xb_stride, xb_sc, xb_sum, t, 3u);
                    q4st_3072_4x1_blk32(qv, scv, scr, out + (size_t)t * out_stride + r_al, n_blk32);
                }
                if (r_quad > r_rem) {
                    q4st_sb64_4x1(qs_base, sc_base, xb_base, xb_stride, xb_sc, xb_sum, out + (size_t)t * out_stride, r_rem, r_quad, cols, t);
                }
                if (r_quad < r1) {
                    q4st_generic_range(qs_base, sc_base, xb_base + (size_t)t * xb_stride, xb_stride, &xb_sc[t], &xb_sum[t], out + (size_t)t * out_stride, out_stride, r_quad, r1, cols, 1u);
                }
                t += 1u;
            }
        }
        return;
    }

    if (cols >= 4096u && (cols & 1023u) == 0u) {
        uint32_t n_groups = cols >> 5;
        uint32_t r_al = r0;
        while (r_al < r1 && ((((uintptr_t)(sc_base + (size_t)r_al * n_groups)) & 127u) != 0u)) {
            r_al++;
        }
        if (r_al > r0) {
            q4st_generic_range(qs_base, sc_base, xb_base, xb_stride, xb_sc, xb_sum, out, out_stride, r0, r_al, cols, batch);
        }
        uint32_t n_rows = (r1 > r_al) ? (r1 - r_al) : 0u;
        uint32_t r_even = r_al + (n_rows & ~1u);
        uint32_t r_quad = r_al + (n_rows & ~3u);
        if (r_even > r_al) {
            uint32_t t = 0u;
            while (t + 4u <= batch) {
                q4st_sb64_2x4(qs_base, sc_base, xb_base, xb_stride, xb_sc, xb_sum, out, out_stride, r_al, r_even, cols, t);
                t += 4u;
            }
            if (t + 2u <= batch) {
                q4st_sb64_2x2(qs_base, sc_base, xb_base, xb_stride, xb_sc, xb_sum, out, out_stride, r_al, r_even, cols, t);
                t += 2u;
            }
            if (t < batch) {
                if (r_quad > r_al) {
                    q4st_sb64_4x1(qs_base, sc_base, xb_base, xb_stride, xb_sc, xb_sum, out + (size_t)t * out_stride, r_al, r_quad, cols, t);
                }
                if (r_quad < r_even) {
                    q4st_generic_range(qs_base, sc_base, xb_base + (size_t)t * xb_stride, xb_stride, &xb_sc[t], &xb_sum[t], out + (size_t)t * out_stride, out_stride, r_quad, r_even, cols, 1u);
                }
            }
        }
        if (r_even < r1) {
            q4st_generic_range(qs_base, sc_base, xb_base, xb_stride, xb_sc, xb_sum, out, out_stride, r_even, r1, cols, batch);
        }
        return;
    }

    q4st_generic_range(qs_base, sc_base, xb_base, xb_stride, xb_sc, xb_sum, out, out_stride, r0, r1, cols, batch);
}

#endif
