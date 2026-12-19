// ============================================================================
// Fast Bit-Identical Pure-HVX Q2_G32 & Q2_G64 MoE Expert Kernels (Hexagon v75)
//
// Shared verbatim between Hexagon v75 production (`aegon_dsp_skel.c`) and the
// host HVX emulator (`hvx_host_verify.c`).
//
// Design:
//   1. Packed multi-row folds for short-row `down` projections (`cols == 512`
//      and `cols == 1024`): 4 rows (cols=512) or 2 rows (cols=1024) share one
//      deal-add tree, one 128B aligned scale load, and one QF32 scale fold.
//   2. 32-row transpose reduction tree (`vdeal -64/-32/-16/-8/-4` + QF32 add)
//      storing full 32-float vectors instead of `hvx_reduce2_qf32_store` +
//      scalar `vextract` stalls.
//   3. 4-row (G32) and 2-row (G64) shared-activation inner loops for `cols ==
//      2048` (`gate`/`up`) with 128B aligned scale loads (`vshuff(-2)` shared
//      across 2 rows in G64) inside `noinline` leaves with struct-packed args
//      and LICM barriers to eliminate HVX and scalar register spills.
//   4. 100% bit-for-bit identical to `run_q2g32_experts_slice` /
//      `run_q2g64_experts_slice`: preserves exact QF32 pair order AND exact
//      QF32 zero-adds (`vadd(v_zero, p_even)`, 64B/32B zero-folds) so even
//      unnormalised HVX QF32 rounding matches bit-for-bit on real hardware.
// ============================================================================

#ifndef AEGON_Q2_EXPERTS_HVX_INC
#define AEGON_Q2_EXPERTS_HVX_INC

#ifndef AEGON_HVX_HOST_EMU
// Runtime switch: 1 = fast expert kernels (default), 0 = legacy reference.
static uint32_t g_q2_experts_fast = 1u;
#endif

#ifdef __hexagon__
#define Q2E_BARRIER_PTR(p) __asm__ volatile("" : "+r"(p))
#define Q2E_BARRIER_VEC(v) __asm__ volatile("" : "+v"(v))
#define Q2E_NO_UNROLL _Pragma("clang loop unroll(disable)")
#else
#define Q2E_BARRIER_PTR(p) do { (void)(p); } while (0)
#define Q2E_BARRIER_VEC(v) do { (void)(v); } while (0)
#define Q2E_NO_UNROLL
#endif

typedef struct {
    const HVX_Vector *xq0;
    const HVX_Vector *xq1;
    const HVX_Vector *xq2;
    const HVX_Vector *xq3;
    const HVX_Vector *xsc;
    const HVX_Vector *xsum;
} q2e_act_g32_t;

typedef struct {
    const HVX_Vector *xq0;
    const HVX_Vector *xq1;
    const HVX_Vector *xq2;
    const HVX_Vector *xq3;
    const HVX_Vector *xsc;
    const HVX_Vector *xse;
    const HVX_Vector *xso;
} q2e_act_g64_t;

typedef struct {
    const void *qs;
    const void *sc;
    uint32_t qs_bytes;
    uint32_t sc_bytes;
} q2e_next_pf_t;

// ============================================================================
// Common Reduction, Broadcast, and Boundary-Safe Helpers
// ============================================================================

static __attribute__((always_inline)) inline HVX_Vector q2e_make_tail_mask_q2g32(uint32_t rem) {
    HVX_Vector v_all1 = Q6_V_vsplat_R(-1);
    HVX_Vector v_zero = Q6_V_vzero();
    if (rem == 1u) return Q6_V_valign_VVR(v_zero, v_all1, 96);
    if (rem == 2u) return Q6_V_valign_VVR(v_zero, v_all1, 64);
    if (rem == 3u) return Q6_V_valign_VVR(v_zero, v_all1, 32);
    return v_all1;
}

// Replicate bytes [0..31] across all four 32B quarters of a 128B HVX vector.
static __attribute__((always_inline)) inline HVX_Vector q2e_rep32_x4(HVX_Vector v, HVX_Vector v_zero) {
    HVX_Vector m32 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 96);
    HVX_Vector a = Q6_V_vand_VV(v, m32);
    HVX_Vector a2 = Q6_V_vor_VV(a, Q6_V_vror_VR(a, 96));
    return Q6_V_vor_VV(a2, Q6_V_vror_VR(a2, 64));
}

// Replicate bytes [0..63] across both 64B halves of a 128B HVX vector.
static __attribute__((always_inline)) inline HVX_Vector q2e_rep64_x2(HVX_Vector v, HVX_Vector v_zero) {
    HVX_Vector m64 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 64);
    HVX_Vector a = Q6_V_vand_VV(v, m64);
    return Q6_V_vor_VV(a, Q6_V_vror_VR(a, 64));
}

// Exact bit-identical QF32 transpose reduction primitives matching
// hvx_reduce_qf32_scalar (64B -> 32B -> 16B -> 8B -> 4B fold order).
static __attribute__((always_inline)) inline HVX_Vector q2e_fold64(HVX_Vector a0, HVX_Vector a1) {
    HVX_VectorPair p = Q6_W_vdeal_VVR(a1, a0, -64);
    return Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
}

static __attribute__((always_inline)) inline HVX_Vector q2e_fold32(HVX_Vector s01, HVX_Vector s23) {
    HVX_VectorPair p = Q6_W_vdeal_VVR(s23, s01, -32);
    return Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
}

static __attribute__((always_inline)) inline HVX_Vector q2e_fold64_32(
    HVX_Vector a0, HVX_Vector a1, HVX_Vector a2, HVX_Vector a3
) {
    return q2e_fold32(q2e_fold64(a0, a1), q2e_fold64(a2, a3));
}

static __attribute__((always_inline)) inline HVX_Vector q2e_fold16(HVX_Vector q0, HVX_Vector q1) {
    HVX_VectorPair p = Q6_W_vdeal_VVR(q1, q0, -16);
    return Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
}

static __attribute__((always_inline)) inline HVX_Vector q2e_fold8(HVX_Vector o0, HVX_Vector o1) {
    HVX_VectorPair p = Q6_W_vdeal_VVR(o1, o0, -8);
    return Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
}

static __attribute__((always_inline)) inline HVX_Vector q2e_fold4_sf(HVX_Vector h0, HVX_Vector h1) {
    HVX_VectorPair p = Q6_W_vdeal_VVR(h1, h0, -4);
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
}

static __attribute__((always_inline)) inline void q2e_reduce2_store(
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

static __attribute__((always_inline)) inline void q2e_reduce4_store(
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

static __attribute__((always_inline)) inline void q2e_reduce8_store(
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

// Boundary-safe Q2_G32 single-row dot product (zero over-read past scale end,
// unrolled 64-bit copies prevent LLVM from emitting memmove@plt).
static __attribute__((noinline)) float q2e_q2g32_dot_row_safe_raw(
    const HVX_Vector * __restrict qv,
    const uint16_t * __restrict sc_row,
    uint32_t n_hvx,
    const q2e_act_g32_t * __restrict act,
    uint64_t * __restrict sc_pad64
) {
    const HVX_Vector * __restrict xq0 = act->xq0;
    const HVX_Vector * __restrict xq1 = act->xq1;
    const HVX_Vector * __restrict xq2 = act->xq2;
    const HVX_Vector * __restrict xq3 = act->xq3;
    const HVX_Vector * __restrict x_sc_hf_v = act->xsc;
    const HVX_Vector * __restrict x_sum_x3_v = act->xsum;

    uint32_t n_sb = n_hvx >> 2;
    uint32_t rem = n_hvx & 3u;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector acc = v_zero;

    for (uint32_t sb = 0; sb < n_sb; sb++) {
        uint32_t b = sb << 2;
        uint32_t h = sb << 1;
        HVX_Vector d0 = hvx_q2_dot16(qv[b + 0u], xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03);
        HVX_Vector d1 = hvx_q2_dot16(qv[b + 1u], xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03);
        HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
        dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x3_v[h + 0u]);

        HVX_Vector d2 = hvx_q2_dot16(qv[b + 2u], xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03);
        HVX_Vector d3 = hvx_q2_dot16(qv[b + 3u], xq0[b + 3u], xq1[b + 3u], xq2[b + 3u], xq3[b + 3u], v_03);
        HVX_Vector dots_hi = hvx_deal_add_w(d3, d2);
        dots_hi = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_hi, dots_hi), x_sum_x3_v[h + 1u]);

        HVX_Vector w_sc_hf = hvx_load_unaligned(sc_row + (sb << 6));
        acc = hvx_q3_fold64(acc, dots_lo, dots_hi, w_sc_hf, x_sc_hf_v[sb]);
    }
    if (rem > 0u) {
        uint32_t b = n_sb << 2;
        uint32_t h = n_sb << 1;
        HVX_Vector d0 = hvx_q2_dot16(qv[b + 0u], xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03);
        HVX_Vector d1 = (rem >= 2u)
            ? hvx_q2_dot16(qv[b + 1u], xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03)
            : v_zero;
        HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
        dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x3_v[h + 0u]);

        HVX_Vector dots_hi = v_zero;
        if (rem >= 3u) {
            HVX_Vector d2 = hvx_q2_dot16(qv[b + 2u], xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03);
            dots_hi = hvx_deal_add_w(v_zero, d2);
            dots_hi = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_hi, dots_hi), x_sum_x3_v[h + 1u]);
        }

        *(HVX_Vector *)sc_pad64 = v_zero;
        const uint64_t * __restrict s64 = (const uint64_t *)(sc_row + (n_sb << 6));
        sc_pad64[0] = s64[0]; sc_pad64[1] = s64[1];
        sc_pad64[2] = s64[2]; sc_pad64[3] = s64[3];
        if (rem >= 2u) {
            sc_pad64[4] = s64[4]; sc_pad64[5] = s64[5];
            sc_pad64[6] = s64[6]; sc_pad64[7] = s64[7];
        }
        if (rem >= 3u) {
            sc_pad64[8]  = s64[8];  sc_pad64[9]  = s64[9];
            sc_pad64[10] = s64[10]; sc_pad64[11] = s64[11];
        }
        HVX_Vector w_sc_hf = *(const HVX_Vector *)sc_pad64;
        acc = hvx_q3_fold64(acc, dots_lo, dots_hi, w_sc_hf, x_sc_hf_v[n_sb]);
    }
    return hvx_reduce_qf32_scalar(acc);
}

// ============================================================================
// Q2_G32 Fast Expert Compute Leaves
// ============================================================================

// Pack 4 consecutive Q2_G32 rows of cols=512 (1 HVX vec/row, 32B scales/row)
// into 1 aligned 128B scale load + 1 fold64 -> 1 vector (8 lanes/row).
static __attribute__((always_inline)) inline HVX_Vector q2e_q2g32_cols512_pack4(
    const HVX_Vector * __restrict qv,
    HVX_Vector w_sc4,
    HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
    HVX_Vector v_xsc_rep4, HVX_Vector v_xsum_rep2,
    HVX_Vector v_03, HVX_Vector v_zero
) {
    HVX_Vector d0 = hvx_q2_dot16(qv[0], x0, x1, x2, x3, v_03);
    HVX_Vector d1 = hvx_q2_dot16(qv[1], x0, x1, x2, x3, v_03);
    HVX_Vector dots_01 = hvx_deal_add_w(d1, d0);
    dots_01 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_01, dots_01), v_xsum_rep2);

    HVX_Vector d2 = hvx_q2_dot16(qv[2], x0, x1, x2, x3, v_03);
    HVX_Vector d3 = hvx_q2_dot16(qv[3], x0, x1, x2, x3, v_03);
    HVX_Vector dots_23 = hvx_deal_add_w(d3, d2);
    dots_23 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_23, dots_23), v_xsum_rep2);

    HVX_Vector q = hvx_q3_fold64(v_zero, dots_01, dots_23, w_sc4, v_xsc_rep4);
    // Preserve exact 64B and 32B QF32 zero-folds of hvx_reduce_qf32_scalar on hardware.
    q = Q6_Vqf32_vadd_Vqf32Vqf32(q, v_zero);
    q = Q6_Vqf32_vadd_Vqf32Vqf32(q, v_zero);
    return q;
}

__attribute__((noinline))
static void q2e_q2g32_gemv_cols512(
    const HVX_Vector * __restrict qv,
    const uint16_t * __restrict sc_base,
    uint32_t rows,
    const q2e_act_g32_t * __restrict act,
    float * __restrict dst,
    uint64_t * __restrict sc_pad64,
    const q2e_next_pf_t * __restrict next_pf
) {
    const HVX_Vector * __restrict scv = (const HVX_Vector *)sc_base;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector x0 = act->xq0[0], x1 = act->xq1[0], x2 = act->xq2[0], x3 = act->xq3[0];
    HVX_Vector v_xsc_rep4 = q2e_rep32_x4(act->xsc[0], v_zero);
    HVX_Vector v_xsum_rep2 = q2e_rep64_x2(act->xsum[0], v_zero);

    uint32_t r = 0u;
    for (; r + 31u < rows; r += 32u) {
        if (r + 64u < rows) {
            uint32_t pf = (rows - (r + 64u)) < 32u ? (rows - (r + 64u)) : 32u;
            l2fetch_1d(qv + r + 64u, pf << 7);
            l2fetch_1d(sc_base + ((size_t)(r + 64u) << 4), pf << 5);
        } else if (next_pf && next_pf->qs && r + 32u >= rows) {
            l2fetch_1d(next_pf->qs, next_pf->qs_bytes);
            l2fetch_1d(next_pf->sc, next_pf->sc_bytes);
        }
        HVX_Vector q_buf[8];
        const HVX_Vector * __restrict qr = qv + r;
        const HVX_Vector * __restrict sr = scv + (r >> 2);
        Q2E_NO_UNROLL
        for (uint32_t j = 0; j < 8u; j++) {
            q_buf[j] = q2e_q2g32_cols512_pack4(
                qr + (j << 2), sr[j],
                x0, x1, x2, x3, v_xsc_rep4, v_xsum_rep2, v_03, v_zero
            );
        }
        HVX_Vector o0 = q2e_fold16(q_buf[0], q_buf[1]);
        HVX_Vector o1 = q2e_fold16(q_buf[2], q_buf[3]);
        HVX_Vector o2 = q2e_fold16(q_buf[4], q_buf[5]);
        HVX_Vector o3 = q2e_fold16(q_buf[6], q_buf[7]);
        hvx_store_unaligned(dst + r, q2e_fold4_sf(q2e_fold8(o0, o1), q2e_fold8(o2, o3)));
    }
    for (; r + 3u < rows; r += 4u) {
        HVX_Vector q = q2e_q2g32_cols512_pack4(qv + r, scv[r >> 2], x0, x1, x2, x3, v_xsc_rep4, v_xsum_rep2, v_03, v_zero);
        q2e_reduce4_store(q, dst + r, 4u);
    }
    for (; r < rows; r++) {
        dst[r] = q2e_q2g32_dot_row_safe_raw(qv + r, sc_base + ((size_t)r << 4), 1u, act, sc_pad64);
    }
}

// Pack 2 consecutive Q2_G32 rows of cols=1024 (2 HVX vecs/row, 64B scales/row)
// into 1 aligned 128B scale load + 1 fold64 -> 1 vector (16 lanes/row).
static __attribute__((always_inline)) inline HVX_Vector q2e_q2g32_cols1024_pack2(
    const HVX_Vector * __restrict qv,
    HVX_Vector w_sc2,
    const q2e_act_g32_t * __restrict act,
    HVX_Vector v_xsc_rep2, HVX_Vector x_sum0,
    HVX_Vector v_03, HVX_Vector v_zero
) {
    Q2E_BARRIER_PTR(act);
    HVX_Vector d0_0, d0_1;
    {
        HVX_Vector x0 = act->xq0[0], x1 = act->xq1[0], x2 = act->xq2[0], x3 = act->xq3[0];
        d0_0 = hvx_q2_dot16(qv[0], x0, x1, x2, x3, v_03);
        d0_1 = hvx_q2_dot16(qv[2], x0, x1, x2, x3, v_03);
    }
    HVX_Vector dots_0, dots_1;
    {
        HVX_Vector x0 = act->xq0[1], x1 = act->xq1[1], x2 = act->xq2[1], x3 = act->xq3[1];
        dots_0 = hvx_deal_add_w(hvx_q2_dot16(qv[1], x0, x1, x2, x3, v_03), d0_0);
        dots_0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_0, dots_0), x_sum0);
        dots_1 = hvx_deal_add_w(hvx_q2_dot16(qv[3], x0, x1, x2, x3, v_03), d0_1);
        dots_1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_1, dots_1), x_sum0);
    }
    HVX_Vector s01 = hvx_q3_fold64(v_zero, dots_0, dots_1, w_sc2, v_xsc_rep2);
    // Preserve exact 64B QF32 zero-fold of hvx_reduce_qf32_scalar on hardware.
    return Q6_Vqf32_vadd_Vqf32Vqf32(s01, v_zero);
}

__attribute__((noinline))
static void q2e_q2g32_gemv_cols1024(
    const HVX_Vector * __restrict qv,
    const uint16_t * __restrict sc_base,
    uint32_t rows,
    const q2e_act_g32_t * __restrict act,
    float * __restrict dst,
    uint64_t * __restrict sc_pad64,
    const q2e_next_pf_t * __restrict next_pf
) {
    const HVX_Vector * __restrict scv = (const HVX_Vector *)sc_base;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_xsc_rep2 = q2e_rep64_x2(act->xsc[0], v_zero);
    HVX_Vector x_sum0 = act->xsum[0];

    uint32_t r = 0u;
    for (; r + 31u < rows; r += 32u) {
        if (r + 32u < rows) {
            uint32_t pf = (rows - (r + 32u)) < 32u ? (rows - (r + 32u)) : 32u;
            l2fetch_1d(qv + ((size_t)(r + 32u) << 1), pf << 8);
            l2fetch_1d(sc_base + ((size_t)(r + 32u) << 5), pf << 6);
        } else if (next_pf && next_pf->qs) {
            l2fetch_1d(next_pf->qs, next_pf->qs_bytes);
            l2fetch_1d(next_pf->sc, next_pf->sc_bytes);
        }
        HVX_Vector s_buf[16];
        const HVX_Vector * __restrict qr = qv + ((size_t)r << 1);
        const HVX_Vector * __restrict sr = scv + (r >> 1);
        Q2E_NO_UNROLL
        for (uint32_t j = 0; j < 16u; j++) {
            s_buf[j] = q2e_q2g32_cols1024_pack2(qr + (j << 2), sr[j], act, v_xsc_rep2, x_sum0, v_03, v_zero);
        }
        HVX_Vector o0 = q2e_fold16(q2e_fold32(s_buf[ 0], s_buf[ 1]), q2e_fold32(s_buf[ 2], s_buf[ 3]));
        HVX_Vector o1 = q2e_fold16(q2e_fold32(s_buf[ 4], s_buf[ 5]), q2e_fold32(s_buf[ 6], s_buf[ 7]));
        HVX_Vector o2 = q2e_fold16(q2e_fold32(s_buf[ 8], s_buf[ 9]), q2e_fold32(s_buf[10], s_buf[11]));
        HVX_Vector o3 = q2e_fold16(q2e_fold32(s_buf[12], s_buf[13]), q2e_fold32(s_buf[14], s_buf[15]));
        hvx_store_unaligned(dst + r, q2e_fold4_sf(q2e_fold8(o0, o1), q2e_fold8(o2, o3)));
    }
    for (; r + 1u < rows; r += 2u) {
        HVX_Vector s = q2e_q2g32_cols1024_pack2(qv + ((size_t)r << 1), scv[r >> 1], act, v_xsc_rep2, x_sum0, v_03, v_zero);
        q2e_reduce2_store(s, dst + r, 2u);
    }
    if (r < rows) {
        dst[r] = q2e_q2g32_dot_row_safe_raw(qv + ((size_t)r << 1), sc_base + ((size_t)r << 5), 2u, act, sc_pad64);
    }
}

// Compute 4 rows of Q2_G32 cols=2048 (4 HVX vecs/row, 128B aligned scale/row)
// sharing each activation chunk across all 4 rows, reduced to 1 vector (8 lanes/row).
static __attribute__((always_inline)) inline HVX_Vector q2e_q2g32_cols2048_4rows(
    const HVX_Vector * __restrict qv,
    const HVX_Vector * __restrict scv,
    const q2e_act_g32_t * __restrict act,
    HVX_Vector v_03, HVX_Vector v_zero
) {
    Q2E_BARRIER_PTR(act);
    HVX_Vector dl0, dl1, dl2, dl3;
    {
        HVX_Vector x0 = act->xq0[0], x1 = act->xq1[0], x2 = act->xq2[0], x3 = act->xq3[0];
        dl0 = hvx_q2_dot16(qv[ 0], x0, x1, x2, x3, v_03);
        dl1 = hvx_q2_dot16(qv[ 4], x0, x1, x2, x3, v_03);
        dl2 = hvx_q2_dot16(qv[ 8], x0, x1, x2, x3, v_03);
        dl3 = hvx_q2_dot16(qv[12], x0, x1, x2, x3, v_03);
    }
    {
        HVX_Vector x0 = act->xq0[1], x1 = act->xq1[1], x2 = act->xq2[1], x3 = act->xq3[1];
        HVX_Vector x_sum0 = act->xsum[0];
        dl0 = hvx_deal_add_w(hvx_q2_dot16(qv[ 1], x0, x1, x2, x3, v_03), dl0);
        dl0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl0, dl0), x_sum0);
        dl1 = hvx_deal_add_w(hvx_q2_dot16(qv[ 5], x0, x1, x2, x3, v_03), dl1);
        dl1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl1, dl1), x_sum0);
        dl2 = hvx_deal_add_w(hvx_q2_dot16(qv[ 9], x0, x1, x2, x3, v_03), dl2);
        dl2 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl2, dl2), x_sum0);
        dl3 = hvx_deal_add_w(hvx_q2_dot16(qv[13], x0, x1, x2, x3, v_03), dl3);
        dl3 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl3, dl3), x_sum0);
    }
    Q2E_BARRIER_PTR(act);
    HVX_Vector dh0, dh1, dh2, dh3;
    {
        HVX_Vector x0 = act->xq0[2], x1 = act->xq1[2], x2 = act->xq2[2], x3 = act->xq3[2];
        dh0 = hvx_q2_dot16(qv[ 2], x0, x1, x2, x3, v_03);
        dh1 = hvx_q2_dot16(qv[ 6], x0, x1, x2, x3, v_03);
        dh2 = hvx_q2_dot16(qv[10], x0, x1, x2, x3, v_03);
        dh3 = hvx_q2_dot16(qv[14], x0, x1, x2, x3, v_03);
    }
    HVX_Vector a0, a1, a2, a3;
    {
        HVX_Vector x0 = act->xq0[3], x1 = act->xq1[3], x2 = act->xq2[3], x3 = act->xq3[3];
        HVX_Vector x_sum1 = act->xsum[1];
        HVX_Vector x_sc = act->xsc[0];
        dh0 = hvx_deal_add_w(hvx_q2_dot16(qv[ 3], x0, x1, x2, x3, v_03), dh0);
        dh0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh0, dh0), x_sum1);
        a0 = hvx_q3_fold64(v_zero, dl0, dh0, scv[0], x_sc);

        dh1 = hvx_deal_add_w(hvx_q2_dot16(qv[ 7], x0, x1, x2, x3, v_03), dh1);
        dh1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh1, dh1), x_sum1);
        a1 = hvx_q3_fold64(v_zero, dl1, dh1, scv[1], x_sc);

        dh2 = hvx_deal_add_w(hvx_q2_dot16(qv[11], x0, x1, x2, x3, v_03), dh2);
        dh2 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh2, dh2), x_sum1);
        a2 = hvx_q3_fold64(v_zero, dl2, dh2, scv[2], x_sc);

        dh3 = hvx_deal_add_w(hvx_q2_dot16(qv[15], x0, x1, x2, x3, v_03), dh3);
        dh3 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh3, dh3), x_sum1);
        a3 = hvx_q3_fold64(v_zero, dl3, dh3, scv[3], x_sc);
    }
    return q2e_fold64_32(a0, a1, a2, a3);
}

__attribute__((noinline))
static void q2e_q2g32_gemv_cols2048(
    const HVX_Vector * __restrict qv,
    const HVX_Vector * __restrict scv,
    uint32_t rows,
    const q2e_act_g32_t * __restrict act,
    float * __restrict dst,
    const q2e_next_pf_t * __restrict next_pf
) {
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t r = 0u;
    for (; r + 31u < rows; r += 32u) {
        if (r + 32u < rows) {
            uint32_t pf = (rows - (r + 32u)) < 32u ? (rows - (r + 32u)) : 32u;
            l2fetch_1d(qv + ((size_t)(r + 32u) << 2), pf << 9);
            l2fetch_1d(scv + (r + 32u), pf << 7);
        } else if (next_pf && next_pf->qs) {
            l2fetch_1d(next_pf->qs, next_pf->qs_bytes);
            l2fetch_1d(next_pf->sc, next_pf->sc_bytes);
        }
        HVX_Vector q_buf[8];
        const HVX_Vector * __restrict qr = qv + ((size_t)r << 2);
        const HVX_Vector * __restrict sr = scv + r;
        Q2E_NO_UNROLL
        for (uint32_t j = 0; j < 8u; j++) {
            q_buf[j] = q2e_q2g32_cols2048_4rows(
                qr + (j << 4), sr + (j << 2),
                act, v_03, v_zero
            );
        }
        HVX_Vector o0 = q2e_fold16(q_buf[0], q_buf[1]);
        HVX_Vector o1 = q2e_fold16(q_buf[2], q_buf[3]);
        HVX_Vector o2 = q2e_fold16(q_buf[4], q_buf[5]);
        HVX_Vector o3 = q2e_fold16(q_buf[6], q_buf[7]);
        hvx_store_unaligned(dst + r, q2e_fold4_sf(q2e_fold8(o0, o1), q2e_fold8(o2, o3)));
    }
    for (; r + 3u < rows; r += 4u) {
        HVX_Vector q = q2e_q2g32_cols2048_4rows(qv + ((size_t)r << 2), scv + r, act, v_03, v_zero);
        q2e_reduce4_store(q, dst + r, 4u);
    }
    for (; r < rows; r++) {
        const HVX_Vector * __restrict qr = qv + ((size_t)r << 2);
        HVX_Vector d0 = hvx_q2_dot16(qr[0], act->xq0[0], act->xq1[0], act->xq2[0], act->xq3[0], v_03);
        HVX_Vector d1 = hvx_q2_dot16(qr[1], act->xq0[1], act->xq1[1], act->xq2[1], act->xq3[1], v_03);
        HVX_Vector dl = hvx_deal_add_w(d1, d0);
        dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), act->xsum[0]);
        HVX_Vector d2 = hvx_q2_dot16(qr[2], act->xq0[2], act->xq1[2], act->xq2[2], act->xq3[2], v_03);
        HVX_Vector d3 = hvx_q2_dot16(qr[3], act->xq0[3], act->xq1[3], act->xq2[3], act->xq3[3], v_03);
        HVX_Vector dh = hvx_deal_add_w(d3, d2);
        dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), act->xsum[1]);
        HVX_Vector acc = hvx_q3_fold64(v_zero, dl, dh, scv[r], act->xsc[0]);
        dst[r] = hvx_reduce_qf32_scalar(acc);
    }
}

// General Q2_G32 GEMV for arbitrary cols % 512 == 0 with 32-row transpose reduction.
__attribute__((noinline))
static void q2e_q2g32_gemv_gen(
    const uint8_t * __restrict qs,
    const uint16_t * __restrict sc,
    uint32_t rows, uint32_t cols,
    const q2e_act_g32_t * __restrict act,
    float * __restrict dst,
    uint64_t * __restrict sc_pad64,
    const q2e_next_pf_t * __restrict next_pf
) {
    uint32_t q_stride = cols >> 2;
    uint32_t n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1;
    uint32_t n_hvx = cols >> 9;
    uint32_t rem = n_hvx & 3u;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_mask = q2e_make_tail_mask_q2g32(rem);
    const uint8_t *sc_b = (const uint8_t *)sc;

    uint32_t r1_fast = rows;
    if (rem > 0u) {
        uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
        r1_fast = (rows > tail_safe) ? (rows - tail_safe) : 0u;
    }

    uint32_t r = 0u;
    for (; r + 31u < r1_fast; r += 32u) {
        if (r + 32u < rows) {
            uint32_t pf = (rows - (r + 32u)) < 32u ? (rows - (r + 32u)) : 32u;
            l2fetch_1d(qs + (size_t)(r + 32u) * q_stride, pf * q_stride);
            l2fetch_1d(sc_b + (size_t)(r + 32u) * sc_row_bytes, pf * sc_row_bytes);
        } else if (next_pf && next_pf->qs) {
            l2fetch_1d(next_pf->qs, next_pf->qs_bytes);
            l2fetch_1d(next_pf->sc, next_pf->sc_bytes);
        }
        HVX_Vector q_buf[8];
        Q2E_NO_UNROLL
        for (uint32_t j = 0; j < 8u; j++) {
            uint32_t rk = r + (j << 2);
            HVX_Vector a0 = hvx_q2g32_dot_row_mod32((const HVX_Vector *)(qs + (size_t)(rk + 0u) * q_stride), sc_b, (size_t)(rk + 0u) * sc_row_bytes, n_hvx, act->xq0, act->xq1, act->xq2, act->xq3, act->xsc, act->xsum, v_03, v_zero, v_mask);
            HVX_Vector a1 = hvx_q2g32_dot_row_mod32((const HVX_Vector *)(qs + (size_t)(rk + 1u) * q_stride), sc_b, (size_t)(rk + 1u) * sc_row_bytes, n_hvx, act->xq0, act->xq1, act->xq2, act->xq3, act->xsc, act->xsum, v_03, v_zero, v_mask);
            HVX_Vector a2 = hvx_q2g32_dot_row_mod32((const HVX_Vector *)(qs + (size_t)(rk + 2u) * q_stride), sc_b, (size_t)(rk + 2u) * sc_row_bytes, n_hvx, act->xq0, act->xq1, act->xq2, act->xq3, act->xsc, act->xsum, v_03, v_zero, v_mask);
            HVX_Vector a3 = hvx_q2g32_dot_row_mod32((const HVX_Vector *)(qs + (size_t)(rk + 3u) * q_stride), sc_b, (size_t)(rk + 3u) * sc_row_bytes, n_hvx, act->xq0, act->xq1, act->xq2, act->xq3, act->xsc, act->xsum, v_03, v_zero, v_mask);
            q_buf[j] = q2e_fold64_32(a0, a1, a2, a3);
        }
        HVX_Vector o0 = q2e_fold16(q_buf[0], q_buf[1]);
        HVX_Vector o1 = q2e_fold16(q_buf[2], q_buf[3]);
        HVX_Vector o2 = q2e_fold16(q_buf[4], q_buf[5]);
        HVX_Vector o3 = q2e_fold16(q_buf[6], q_buf[7]);
        hvx_store_unaligned(dst + r, q2e_fold4_sf(q2e_fold8(o0, o1), q2e_fold8(o2, o3)));
    }
    for (; r + 3u < r1_fast; r += 4u) {
        HVX_Vector a0 = hvx_q2g32_dot_row_mod32((const HVX_Vector *)(qs + (size_t)(r + 0u) * q_stride), sc_b, (size_t)(r + 0u) * sc_row_bytes, n_hvx, act->xq0, act->xq1, act->xq2, act->xq3, act->xsc, act->xsum, v_03, v_zero, v_mask);
        HVX_Vector a1 = hvx_q2g32_dot_row_mod32((const HVX_Vector *)(qs + (size_t)(r + 1u) * q_stride), sc_b, (size_t)(r + 1u) * sc_row_bytes, n_hvx, act->xq0, act->xq1, act->xq2, act->xq3, act->xsc, act->xsum, v_03, v_zero, v_mask);
        HVX_Vector a2 = hvx_q2g32_dot_row_mod32((const HVX_Vector *)(qs + (size_t)(r + 2u) * q_stride), sc_b, (size_t)(r + 2u) * sc_row_bytes, n_hvx, act->xq0, act->xq1, act->xq2, act->xq3, act->xsc, act->xsum, v_03, v_zero, v_mask);
        HVX_Vector a3 = hvx_q2g32_dot_row_mod32((const HVX_Vector *)(qs + (size_t)(r + 3u) * q_stride), sc_b, (size_t)(r + 3u) * sc_row_bytes, n_hvx, act->xq0, act->xq1, act->xq2, act->xq3, act->xsc, act->xsum, v_03, v_zero, v_mask);
        q2e_reduce4_store(q2e_fold64_32(a0, a1, a2, a3), dst + r, 4u);
    }
    for (; r < rows; r++) {
        dst[r] = q2e_q2g32_dot_row_safe_raw(
            (const HVX_Vector *)(qs + (size_t)r * q_stride),
            sc + (size_t)r * n_groups, n_hvx, act, sc_pad64
        );
    }
}

// ============================================================================
// Q2_G64 Fast Expert Compute Leaves
// ============================================================================

// Pack 4 consecutive Q2_G64 rows of cols=512 (1 HVX vec/row, 16B scales/row)
// into a single 2-level deal-add tree + single fold32 -> 1 vector (8 lanes/row).
static __attribute__((always_inline)) inline HVX_Vector q2e_q2g64_cols512_pack4(
    const HVX_Vector * __restrict qv,
    HVX_Vector w_sc_dup,
    HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
    HVX_Vector v_xsc_rep4, HVX_Vector v_xse_rep4, HVX_Vector v_xso_rep4,
    HVX_Vector v_03, HVX_Vector v_zero
) {
    HVX_Vector dl0, dh0, dl1, dh1, dl2, dh2, dl3, dh3;
    hvx_q2g64_dot8(qv[0], x0, x1, x2, x3, v_03, &dl0, &dh0);
    hvx_q2g64_dot8(qv[1], x0, x1, x2, x3, v_03, &dl1, &dh1);
    HVX_Vector e01 = hvx_deal_add_w(dl1, dl0);
    HVX_Vector o01 = hvx_deal_add_w(dh1, dh0);

    hvx_q2g64_dot8(qv[2], x0, x1, x2, x3, v_03, &dl2, &dh2);
    hvx_q2g64_dot8(qv[3], x0, x1, x2, x3, v_03, &dl3, &dh3);
    HVX_Vector e23 = hvx_deal_add_w(dl3, dl2);
    HVX_Vector o23 = hvx_deal_add_w(dh3, dh2);

    HVX_Vector d_even = hvx_deal_add_w(e23, e01);
    HVX_Vector d_odd  = hvx_deal_add_w(o23, o01);
    d_even = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(d_even, d_even), v_xse_rep4);
    d_odd  = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(d_odd,  d_odd ), v_xso_rep4);

    HVX_Vector q = hvx_q2g64_fold32(v_zero, d_even, d_odd, w_sc_dup, v_xsc_rep4);
    // Preserve exact 64B and 32B QF32 zero-folds of hvx_reduce_qf32_scalar on hardware.
    q = Q6_Vqf32_vadd_Vqf32Vqf32(q, v_zero);
    q = Q6_Vqf32_vadd_Vqf32Vqf32(q, v_zero);
    return q;
}

static __attribute__((always_inline)) inline HVX_Vector q2e_q2g64_cols512_pack8(
    const HVX_Vector * __restrict qv,
    HVX_Vector w_sc64,
    HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
    HVX_Vector v_xsc_rep4, HVX_Vector v_xse_rep4, HVX_Vector v_xso_rep4,
    HVX_Vector v_03, HVX_Vector v_zero
) {
    HVX_VectorPair wp = Q6_W_vshuff_VVR(w_sc64, w_sc64, -2);
    HVX_Vector q0 = q2e_q2g64_cols512_pack4(qv + 0u, Q6_V_lo_W(wp), x0, x1, x2, x3, v_xsc_rep4, v_xse_rep4, v_xso_rep4, v_03, v_zero);
    Q2E_BARRIER_VEC(q0);
    HVX_Vector q1 = q2e_q2g64_cols512_pack4(qv + 4u, Q6_V_hi_W(wp), x0, x1, x2, x3, v_xsc_rep4, v_xse_rep4, v_xso_rep4, v_03, v_zero);
    return q2e_fold16(q0, q1);
}

__attribute__((noinline))
static void q2e_q2g64_gemv_cols512(
    const HVX_Vector * __restrict qv,
    const uint16_t * __restrict sc_base,
    uint32_t rows,
    const q2e_act_g64_t * __restrict act,
    float * __restrict dst,
    uint64_t * __restrict sc_pad64,
    const q2e_next_pf_t * __restrict next_pf
) {
    const HVX_Vector * __restrict scv = (const HVX_Vector *)sc_base;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector x0 = act->xq0[0], x1 = act->xq1[0], x2 = act->xq2[0], x3 = act->xq3[0];
    HVX_Vector v_xsc_rep4 = q2e_rep32_x4(act->xsc[0], v_zero);
    HVX_Vector v_xse_rep4 = q2e_rep32_x4(act->xse[0], v_zero);
    HVX_Vector v_xso_rep4 = q2e_rep32_x4(act->xso[0], v_zero);

    uint32_t r = 0u;
    for (; r + 31u < rows; r += 32u) {
        if (r + 64u < rows) {
            uint32_t pf = (rows - (r + 64u)) < 32u ? (rows - (r + 64u)) : 32u;
            l2fetch_1d(qv + r + 64u, pf << 7);
            l2fetch_1d(sc_base + ((size_t)(r + 64u) << 3), pf << 4);
        } else if (next_pf && next_pf->qs && r + 32u >= rows) {
            l2fetch_1d(next_pf->qs, next_pf->qs_bytes);
            l2fetch_1d(next_pf->sc, next_pf->sc_bytes);
        }
        HVX_Vector o_buf[4];
        const HVX_Vector * __restrict qr = qv + r;
        const HVX_Vector * __restrict sr = scv + (r >> 3);
        Q2E_NO_UNROLL
        for (uint32_t j = 0; j < 4u; j++) {
            o_buf[j] = q2e_q2g64_cols512_pack8(
                qr + (j << 3), sr[j],
                x0, x1, x2, x3, v_xsc_rep4, v_xse_rep4, v_xso_rep4, v_03, v_zero
            );
        }
        hvx_store_unaligned(dst + r, q2e_fold4_sf(q2e_fold8(o_buf[0], o_buf[1]), q2e_fold8(o_buf[2], o_buf[3])));
    }
    for (; r + 7u < rows; r += 8u) {
        HVX_Vector o = q2e_q2g64_cols512_pack8(qv + r, scv[r >> 3], x0, x1, x2, x3, v_xsc_rep4, v_xse_rep4, v_xso_rep4, v_03, v_zero);
        q2e_reduce8_store(o, dst + r, 8u);
    }
    for (; r < rows; r++) {
        dst[r] = hvx_q2g64_dot_row_safe_raw(
            qv + r, sc_base + ((size_t)r << 3), 512u,
            act->xq0, act->xq1, act->xq2, act->xq3, act->xsc, act->xse, act->xso, sc_pad64
        );
    }
}

// Pack 2 consecutive Q2_G64 rows of cols=1024 (2 HVX vecs/row, 32B scales/row)
// into 1 fold32 -> 1 vector (16 lanes/row). 4 rows share 1 aligned 128B scale load + vshuff(-2).
static __attribute__((always_inline)) inline HVX_Vector q2e_q2g64_cols1024_pack2(
    const HVX_Vector * __restrict qv,
    HVX_Vector w_sc_dup,
    const q2e_act_g64_t * __restrict act,
    HVX_Vector v_xsc_rep2, HVX_Vector v_xse_rep2, HVX_Vector v_xso_rep2,
    HVX_Vector v_03, HVX_Vector v_zero
) {
    Q2E_BARRIER_PTR(act);
    HVX_Vector dl0_0, dh0_0, dl0_1, dh0_1;
    {
        HVX_Vector x0 = act->xq0[0], x1 = act->xq1[0], x2 = act->xq2[0], x3 = act->xq3[0];
        hvx_q2g64_dot8(qv[0], x0, x1, x2, x3, v_03, &dl0_0, &dh0_0);
        hvx_q2g64_dot8(qv[2], x0, x1, x2, x3, v_03, &dl0_1, &dh0_1);
    }
    HVX_Vector dl1_0, dh1_0, dl1_1, dh1_1;
    {
        HVX_Vector x0 = act->xq0[1], x1 = act->xq1[1], x2 = act->xq2[1], x3 = act->xq3[1];
        hvx_q2g64_dot8(qv[1], x0, x1, x2, x3, v_03, &dl1_0, &dh1_0);
        hvx_q2g64_dot8(qv[3], x0, x1, x2, x3, v_03, &dl1_1, &dh1_1);
    }
    HVX_Vector e0 = hvx_deal_add_w(dl1_0, dl0_0);
    HVX_Vector e1 = hvx_deal_add_w(dl1_1, dl0_1);
    HVX_Vector d_even = hvx_deal_add_w(e1, e0);
    d_even = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(d_even, d_even), v_xse_rep2);

    HVX_Vector o0 = hvx_deal_add_w(dh1_0, dh0_0);
    HVX_Vector o1 = hvx_deal_add_w(dh1_1, dh0_1);
    HVX_Vector d_odd = hvx_deal_add_w(o1, o0);
    d_odd = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(d_odd, d_odd), v_xso_rep2);

    HVX_Vector s01 = hvx_q2g64_fold32(v_zero, d_even, d_odd, w_sc_dup, v_xsc_rep2);
    // Preserve exact 64B QF32 zero-fold of hvx_reduce_qf32_scalar on hardware.
    return Q6_Vqf32_vadd_Vqf32Vqf32(s01, v_zero);
}

__attribute__((noinline))
static void q2e_q2g64_gemv_cols1024(
    const HVX_Vector * __restrict qv,
    const uint16_t * __restrict sc_base,
    uint32_t rows,
    const q2e_act_g64_t * __restrict act,
    float * __restrict dst,
    uint64_t * __restrict sc_pad64,
    const q2e_next_pf_t * __restrict next_pf
) {
    const HVX_Vector * __restrict scv = (const HVX_Vector *)sc_base;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_xsc_rep2 = q2e_rep64_x2(act->xsc[0], v_zero);
    HVX_Vector v_xse_rep2 = q2e_rep64_x2(act->xse[0], v_zero);
    HVX_Vector v_xso_rep2 = q2e_rep64_x2(act->xso[0], v_zero);

    uint32_t r = 0u;
    for (; r + 31u < rows; r += 32u) {
        if (r + 32u < rows) {
            uint32_t pf = (rows - (r + 32u)) < 32u ? (rows - (r + 32u)) : 32u;
            l2fetch_1d(qv + ((size_t)(r + 32u) << 1), pf << 8);
            l2fetch_1d(sc_base + ((size_t)(r + 32u) << 4), pf << 5);
        } else if (next_pf && next_pf->qs) {
            l2fetch_1d(next_pf->qs, next_pf->qs_bytes);
            l2fetch_1d(next_pf->sc, next_pf->sc_bytes);
        }
        HVX_Vector q_buf[8];
        const HVX_Vector * __restrict qr = qv + ((size_t)r << 1);
        const HVX_Vector * __restrict sr = scv + (r >> 2);
        Q2E_NO_UNROLL
        for (uint32_t j = 0; j < 8u; j++) {
            HVX_VectorPair wp = Q6_W_vshuff_VVR(sr[j], sr[j], -2);
            HVX_Vector s0 = q2e_q2g64_cols1024_pack2(qr + (j << 3) + 0u, Q6_V_lo_W(wp), act, v_xsc_rep2, v_xse_rep2, v_xso_rep2, v_03, v_zero);
            Q2E_BARRIER_VEC(s0);
            HVX_Vector s1 = q2e_q2g64_cols1024_pack2(qr + (j << 3) + 4u, Q6_V_hi_W(wp), act, v_xsc_rep2, v_xse_rep2, v_xso_rep2, v_03, v_zero);
            q_buf[j] = q2e_fold32(s0, s1);
        }
        HVX_Vector o0 = q2e_fold16(q_buf[0], q_buf[1]);
        HVX_Vector o1 = q2e_fold16(q_buf[2], q_buf[3]);
        HVX_Vector o2 = q2e_fold16(q_buf[4], q_buf[5]);
        HVX_Vector o3 = q2e_fold16(q_buf[6], q_buf[7]);
        hvx_store_unaligned(dst + r, q2e_fold4_sf(q2e_fold8(o0, o1), q2e_fold8(o2, o3)));
    }
    for (; r + 3u < rows; r += 4u) {
        HVX_VectorPair wp = Q6_W_vshuff_VVR(scv[r >> 2], scv[r >> 2], -2);
        HVX_Vector s0 = q2e_q2g64_cols1024_pack2(qv + ((size_t)r << 1) + 0u, Q6_V_lo_W(wp), act, v_xsc_rep2, v_xse_rep2, v_xso_rep2, v_03, v_zero);
        HVX_Vector s1 = q2e_q2g64_cols1024_pack2(qv + ((size_t)r << 1) + 4u, Q6_V_hi_W(wp), act, v_xsc_rep2, v_xse_rep2, v_xso_rep2, v_03, v_zero);
        q2e_reduce4_store(q2e_fold32(s0, s1), dst + r, 4u);
    }
    for (; r < rows; r++) {
        dst[r] = hvx_q2g64_dot_row_safe_raw(
            qv + ((size_t)r << 1), sc_base + ((size_t)r << 4), 1024u,
            act->xq0, act->xq1, act->xq2, act->xq3, act->xsc, act->xse, act->xso, sc_pad64
        );
    }
}

// Compute 2 consecutive Q2_G64 rows of cols=2048 (4 HVX vecs/row, 64B scales/row):
// 1 aligned 128B scale load + 1 vshuff(-2) serves both rows, activation loads
// are shared across both rows, and 64B fold reduces immediately to 1 vector.
static __attribute__((always_inline)) inline HVX_Vector q2e_q2g64_cols2048_2rows(
    const HVX_Vector * __restrict qv,
    HVX_Vector w_sc64,
    const q2e_act_g64_t * __restrict act,
    HVX_Vector v_03, HVX_Vector v_zero
) {
    Q2E_BARRIER_PTR(act);
    HVX_Vector dl0_0, dh0_0, dl0_1, dh0_1;
    {
        HVX_Vector x0 = act->xq0[0], x1 = act->xq1[0], x2 = act->xq2[0], x3 = act->xq3[0];
        hvx_q2g64_dot8(qv[0], x0, x1, x2, x3, v_03, &dl0_0, &dh0_0);
        hvx_q2g64_dot8(qv[4], x0, x1, x2, x3, v_03, &dl0_1, &dh0_1);
    }
    HVX_Vector e01_0, o01_0, e01_1, o01_1;
    {
        HVX_Vector x0 = act->xq0[1], x1 = act->xq1[1], x2 = act->xq2[1], x3 = act->xq3[1];
        HVX_Vector dl1_0, dh1_0, dl1_1, dh1_1;
        hvx_q2g64_dot8(qv[1], x0, x1, x2, x3, v_03, &dl1_0, &dh1_0);
        e01_0 = hvx_deal_add_w(dl1_0, dl0_0);
        o01_0 = hvx_deal_add_w(dh1_0, dh0_0);
        hvx_q2g64_dot8(qv[5], x0, x1, x2, x3, v_03, &dl1_1, &dh1_1);
        e01_1 = hvx_deal_add_w(dl1_1, dl0_1);
        o01_1 = hvx_deal_add_w(dh1_1, dh0_1);
    }
    Q2E_BARRIER_PTR(act);
    HVX_Vector dl2_0, dh2_0, dl2_1, dh2_1;
    {
        HVX_Vector x0 = act->xq0[2], x1 = act->xq1[2], x2 = act->xq2[2], x3 = act->xq3[2];
        hvx_q2g64_dot8(qv[2], x0, x1, x2, x3, v_03, &dl2_0, &dh2_0);
        hvx_q2g64_dot8(qv[6], x0, x1, x2, x3, v_03, &dl2_1, &dh2_1);
    }
    HVX_Vector a0, a1;
    {
        HVX_Vector x0 = act->xq0[3], x1 = act->xq1[3], x2 = act->xq2[3], x3 = act->xq3[3];
        HVX_Vector x_se = act->xse[0], x_so = act->xso[0], x_sc = act->xsc[0];
        HVX_VectorPair wp = Q6_W_vshuff_VVR(w_sc64, w_sc64, -2);

        HVX_Vector dl3_0, dh3_0;
        hvx_q2g64_dot8(qv[3], x0, x1, x2, x3, v_03, &dl3_0, &dh3_0);
        HVX_Vector de0 = hvx_deal_add_w(hvx_deal_add_w(dl3_0, dl2_0), e01_0);
        HVX_Vector do0 = hvx_deal_add_w(hvx_deal_add_w(dh3_0, dh2_0), o01_0);
        de0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(de0, de0), x_se);
        do0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(do0, do0), x_so);
        a0 = hvx_q2g64_fold32(v_zero, de0, do0, Q6_V_lo_W(wp), x_sc);

        HVX_Vector dl3_1, dh3_1;
        hvx_q2g64_dot8(qv[7], x0, x1, x2, x3, v_03, &dl3_1, &dh3_1);
        HVX_Vector de1 = hvx_deal_add_w(hvx_deal_add_w(dl3_1, dl2_1), e01_1);
        HVX_Vector do1 = hvx_deal_add_w(hvx_deal_add_w(dh3_1, dh2_1), o01_1);
        de1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(de1, de1), x_se);
        do1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(do1, do1), x_so);
        a1 = hvx_q2g64_fold32(v_zero, de1, do1, Q6_V_hi_W(wp), x_sc);
    }
    return q2e_fold64(a0, a1);
}

__attribute__((noinline))
static void q2e_q2g64_gemv_cols2048(
    const HVX_Vector * __restrict qv,
    const uint16_t * __restrict sc_base,
    uint32_t rows,
    const q2e_act_g64_t * __restrict act,
    float * __restrict dst,
    uint64_t * __restrict sc_pad64,
    const q2e_next_pf_t * __restrict next_pf
) {
    const HVX_Vector * __restrict scv = (const HVX_Vector *)sc_base;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t r = 0u;
    for (; r + 31u < rows; r += 32u) {
        if (r + 32u < rows) {
            uint32_t pf = (rows - (r + 32u)) < 32u ? (rows - (r + 32u)) : 32u;
            l2fetch_1d(qv + ((size_t)(r + 32u) << 2), pf << 9);
            l2fetch_1d(sc_base + ((size_t)(r + 32u) << 5), pf << 6);
        } else if (next_pf && next_pf->qs) {
            l2fetch_1d(next_pf->qs, next_pf->qs_bytes);
            l2fetch_1d(next_pf->sc, next_pf->sc_bytes);
        }
        HVX_Vector s_buf[16];
        const HVX_Vector * __restrict qr = qv + ((size_t)r << 2);
        const HVX_Vector * __restrict sr = scv + (r >> 1);
        Q2E_NO_UNROLL
        for (uint32_t j = 0; j < 16u; j++) {
            s_buf[j] = q2e_q2g64_cols2048_2rows(
                qr + (j << 3), sr[j],
                act, v_03, v_zero
            );
        }
        HVX_Vector o0 = q2e_fold16(q2e_fold32(s_buf[ 0], s_buf[ 1]), q2e_fold32(s_buf[ 2], s_buf[ 3]));
        HVX_Vector o1 = q2e_fold16(q2e_fold32(s_buf[ 4], s_buf[ 5]), q2e_fold32(s_buf[ 6], s_buf[ 7]));
        HVX_Vector o2 = q2e_fold16(q2e_fold32(s_buf[ 8], s_buf[ 9]), q2e_fold32(s_buf[10], s_buf[11]));
        HVX_Vector o3 = q2e_fold16(q2e_fold32(s_buf[12], s_buf[13]), q2e_fold32(s_buf[14], s_buf[15]));
        hvx_store_unaligned(dst + r, q2e_fold4_sf(q2e_fold8(o0, o1), q2e_fold8(o2, o3)));
    }
    for (; r + 1u < rows; r += 2u) {
        HVX_Vector s = q2e_q2g64_cols2048_2rows(qv + ((size_t)r << 2), scv[r >> 1], act, v_03, v_zero);
        q2e_reduce2_store(s, dst + r, 2u);
    }
    if (r < rows) {
        dst[r] = hvx_q2g64_dot_row_safe_raw(
            qv + ((size_t)r << 2), sc_base + ((size_t)r << 5), 2048u,
            act->xq0, act->xq1, act->xq2, act->xq3, act->xsc, act->xse, act->xso, sc_pad64
        );
    }
}

// General Q2_G64 GEMV for arbitrary cols % 512 == 0 with 32-row transpose reduction.
__attribute__((noinline))
static void q2e_q2g64_gemv_gen(
    const uint8_t * __restrict qs,
    const uint16_t * __restrict sc,
    uint32_t rows, uint32_t cols,
    const q2e_act_g64_t * __restrict act,
    float * __restrict dst,
    uint64_t * __restrict sc_pad64,
    const q2e_next_pf_t * __restrict next_pf
) {
    uint32_t q_stride = cols >> 2;
    uint32_t n_groups = cols >> 6;
    uint32_t sc_row_bytes = n_groups << 1;
    uint32_t n_hvx = cols >> 9;
    uint32_t rem = n_hvx & 3u;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_mask = hvx_make_tail_mask_q2g64(rem);
    const uint8_t *sc_b = (const uint8_t *)sc;

    uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
    uint32_t r1_fast = (rows > tail_safe) ? (rows - tail_safe) : 0u;

    uint32_t r = 0u;
    for (; r + 31u < r1_fast; r += 32u) {
        if (r + 32u < rows) {
            uint32_t pf = (rows - (r + 32u)) < 32u ? (rows - (r + 32u)) : 32u;
            l2fetch_1d(qs + (size_t)(r + 32u) * q_stride, pf * q_stride);
            l2fetch_1d(sc_b + (size_t)(r + 32u) * sc_row_bytes, pf * sc_row_bytes);
        } else if (next_pf && next_pf->qs) {
            l2fetch_1d(next_pf->qs, next_pf->qs_bytes);
            l2fetch_1d(next_pf->sc, next_pf->sc_bytes);
        }
        HVX_Vector q_buf[8];
        Q2E_NO_UNROLL
        for (uint32_t j = 0; j < 8u; j++) {
            uint32_t rk = r + (j << 2);
            HVX_Vector a0 = hvx_q2g64_dot_row_mod16((const HVX_Vector *)(qs + (size_t)(rk + 0u) * q_stride), sc_b, (size_t)(rk + 0u) * sc_row_bytes, n_hvx, act->xq0, act->xq1, act->xq2, act->xq3, act->xsc, act->xse, act->xso, v_03, v_zero, v_mask);
            HVX_Vector a1 = hvx_q2g64_dot_row_mod16((const HVX_Vector *)(qs + (size_t)(rk + 1u) * q_stride), sc_b, (size_t)(rk + 1u) * sc_row_bytes, n_hvx, act->xq0, act->xq1, act->xq2, act->xq3, act->xsc, act->xse, act->xso, v_03, v_zero, v_mask);
            HVX_Vector a2 = hvx_q2g64_dot_row_mod16((const HVX_Vector *)(qs + (size_t)(rk + 2u) * q_stride), sc_b, (size_t)(rk + 2u) * sc_row_bytes, n_hvx, act->xq0, act->xq1, act->xq2, act->xq3, act->xsc, act->xse, act->xso, v_03, v_zero, v_mask);
            HVX_Vector a3 = hvx_q2g64_dot_row_mod16((const HVX_Vector *)(qs + (size_t)(rk + 3u) * q_stride), sc_b, (size_t)(rk + 3u) * sc_row_bytes, n_hvx, act->xq0, act->xq1, act->xq2, act->xq3, act->xsc, act->xse, act->xso, v_03, v_zero, v_mask);
            q_buf[j] = q2e_fold64_32(a0, a1, a2, a3);
        }
        HVX_Vector o0 = q2e_fold16(q_buf[0], q_buf[1]);
        HVX_Vector o1 = q2e_fold16(q_buf[2], q_buf[3]);
        HVX_Vector o2 = q2e_fold16(q_buf[4], q_buf[5]);
        HVX_Vector o3 = q2e_fold16(q_buf[6], q_buf[7]);
        hvx_store_unaligned(dst + r, q2e_fold4_sf(q2e_fold8(o0, o1), q2e_fold8(o2, o3)));
    }
    for (; r + 3u < r1_fast; r += 4u) {
        HVX_Vector a0 = hvx_q2g64_dot_row_mod16((const HVX_Vector *)(qs + (size_t)(r + 0u) * q_stride), sc_b, (size_t)(r + 0u) * sc_row_bytes, n_hvx, act->xq0, act->xq1, act->xq2, act->xq3, act->xsc, act->xse, act->xso, v_03, v_zero, v_mask);
        HVX_Vector a1 = hvx_q2g64_dot_row_mod16((const HVX_Vector *)(qs + (size_t)(r + 1u) * q_stride), sc_b, (size_t)(r + 1u) * sc_row_bytes, n_hvx, act->xq0, act->xq1, act->xq2, act->xq3, act->xsc, act->xse, act->xso, v_03, v_zero, v_mask);
        HVX_Vector a2 = hvx_q2g64_dot_row_mod16((const HVX_Vector *)(qs + (size_t)(r + 2u) * q_stride), sc_b, (size_t)(r + 2u) * sc_row_bytes, n_hvx, act->xq0, act->xq1, act->xq2, act->xq3, act->xsc, act->xse, act->xso, v_03, v_zero, v_mask);
        HVX_Vector a3 = hvx_q2g64_dot_row_mod16((const HVX_Vector *)(qs + (size_t)(r + 3u) * q_stride), sc_b, (size_t)(r + 3u) * sc_row_bytes, n_hvx, act->xq0, act->xq1, act->xq2, act->xq3, act->xsc, act->xse, act->xso, v_03, v_zero, v_mask);
        q2e_reduce4_store(q2e_fold64_32(a0, a1, a2, a3), dst + r, 4u);
    }
    for (; r < rows; r++) {
        dst[r] = hvx_q2g64_dot_row_safe_raw(
            (const HVX_Vector *)(qs + (size_t)r * q_stride),
            sc + (size_t)r * n_groups, cols,
            act->xq0, act->xq1, act->xq2, act->xq3, act->xsc, act->xse, act->xso, sc_pad64
        );
    }
}

// ============================================================================
// Shared Single-Expert Drivers (compiled on both Hexagon v75 & host emu)
// ============================================================================

static inline void q2e_dispatch_q2g32_gemv(
    const uint8_t *qs, const uint16_t *sc,
    uint32_t rows, uint32_t cols,
    const q2e_act_g32_t *act,
    float *dst, uint64_t *sc_pad64,
    const q2e_next_pf_t *next_pf
) {
    if (cols == 512u) {
        q2e_q2g32_gemv_cols512((const HVX_Vector *)qs, sc, rows, act, dst, sc_pad64, next_pf);
    } else if (cols == 2048u) {
        q2e_q2g32_gemv_cols2048((const HVX_Vector *)qs, (const HVX_Vector *)sc, rows, act, dst, next_pf);
    } else if (cols == 1024u) {
        q2e_q2g32_gemv_cols1024((const HVX_Vector *)qs, sc, rows, act, dst, sc_pad64, next_pf);
    } else {
        q2e_q2g32_gemv_gen(qs, sc, rows, cols, act, dst, sc_pad64, next_pf);
    }
}

static inline void q2e_dispatch_q2g64_gemv(
    const uint8_t *qs, const uint16_t *sc,
    uint32_t rows, uint32_t cols,
    const q2e_act_g64_t *act,
    float *dst, uint64_t *sc_pad64,
    const q2e_next_pf_t *next_pf
) {
    if (cols == 512u) {
        q2e_q2g64_gemv_cols512((const HVX_Vector *)qs, sc, rows, act, dst, sc_pad64, next_pf);
    } else if (cols == 2048u) {
        q2e_q2g64_gemv_cols2048((const HVX_Vector *)qs, sc, rows, act, dst, sc_pad64, next_pf);
    } else if (cols == 1024u) {
        q2e_q2g64_gemv_cols1024((const HVX_Vector *)qs, sc, rows, act, dst, sc_pad64, next_pf);
    } else {
        q2e_q2g64_gemv_gen(qs, sc, rows, cols, act, dst, sc_pad64, next_pf);
    }
}

static inline void q2e_run_one_q2g32_expert(
    const uint8_t *gate_qs, const uint16_t *gate_sc,
    const uint8_t *up_qs,   const uint16_t *up_sc,
    const uint8_t *down_qs, const uint16_t *down_sc,
    uint32_t hs, uint32_t inter, uint32_t exps_had_log2,
    const q2e_act_g32_t *g_act,
    float *gate_buf, float *up_buf, float *exp_dst,
    uint64_t *sc_pad64,
    const void *next_gate_qs, const void *next_gate_sc
) {
    uint32_t g_q_stride = hs >> 2;
    uint32_t g_sc_row_bytes = (hs >> 5) << 1;
    uint32_t d_q_stride = inter >> 2;
    uint32_t d_n_groups = inter >> 5;
    uint32_t d_sc_row_bytes = d_n_groups << 1;
    uint32_t d_n_hvx = inter >> 9;

    uint32_t g_warm = inter < 32u ? inter : 32u;
    uint32_t d_warm = hs < 64u ? hs : 64u;

    l2fetch_1d(gate_qs, g_warm * g_q_stride);
    l2fetch_1d(gate_sc, g_warm * g_sc_row_bytes);

    q2e_next_pf_t pf_up = { up_qs, up_sc, g_warm * g_q_stride, g_warm * g_sc_row_bytes };
    q2e_dispatch_q2g32_gemv(gate_qs, gate_sc, inter, hs, g_act, gate_buf, sc_pad64, &pf_up);

    q2e_next_pf_t pf_dn = { down_qs, down_sc, d_warm * d_q_stride, d_warm * d_sc_row_bytes };
    q2e_dispatch_q2g32_gemv(up_qs, up_sc, inter, hs, g_act, up_buf, sc_pad64, &pf_dn);

    // Phase 3: Fused SwiGLU + optional FWHT + Q2_G32 quantize (exact match to old Phase 3).
    int8_t in_q0[256] __attribute__((aligned(128)));
    int8_t in_q1[256] __attribute__((aligned(128)));
    int8_t in_q2[256] __attribute__((aligned(128)));
    int8_t in_q3[256] __attribute__((aligned(128)));
    uint16_t in_sc[64] __attribute__((aligned(128)));
    int32_t in_sum[64] __attribute__((aligned(128)));
    hvx_quantize_act_q2g32_range(
        gate_buf, up_buf, 1u, exps_had_log2, 0u, d_n_hvx,
        (HVX_Vector *)in_q0, (HVX_Vector *)in_q1, (HVX_Vector *)in_q2, (HVX_Vector *)in_q3,
        in_sc, in_sum
    );
    uint32_t pad_end = (d_n_groups + 63u) & ~63u;
    for (uint32_t g = d_n_groups; g < pad_end; g++) {
        in_sc[g] = 0u;
        in_sum[g] = 0;
    }

    q2e_act_g32_t d_act = {
        (const HVX_Vector *)in_q0, (const HVX_Vector *)in_q1,
        (const HVX_Vector *)in_q2, (const HVX_Vector *)in_q3,
        (const HVX_Vector *)in_sc, (const HVX_Vector *)in_sum
    };
    q2e_next_pf_t pf_next = { next_gate_qs, next_gate_sc, g_warm * g_q_stride, g_warm * g_sc_row_bytes };
    q2e_dispatch_q2g32_gemv(down_qs, down_sc, hs, inter, &d_act, exp_dst, sc_pad64, &pf_next);
}

static inline void q2e_run_one_q2g64_expert(
    const uint8_t *gate_qs, const uint16_t *gate_sc,
    const uint8_t *up_qs,   const uint16_t *up_sc,
    const uint8_t *down_qs, const uint16_t *down_sc,
    uint32_t hs, uint32_t inter, uint32_t exps_had_log2,
    const q2e_act_g64_t *g_act,
    float *gate_buf, float *up_buf, float *exp_dst,
    uint64_t *sc_pad64,
    const void *next_gate_qs, const void *next_gate_sc
) {
    uint32_t g_q_stride = hs >> 2;
    uint32_t g_sc_row_bytes = (hs >> 6) << 1;
    uint32_t d_q_stride = inter >> 2;
    uint32_t d_sc_row_bytes = (inter >> 6) << 1;
    uint32_t d_n_hvx = inter >> 9;

    uint32_t g_warm = inter < 32u ? inter : 32u;
    uint32_t d_warm = hs < 64u ? hs : 64u;

    l2fetch_1d(gate_qs, g_warm * g_q_stride);
    l2fetch_1d(gate_sc, g_warm * g_sc_row_bytes);

    q2e_next_pf_t pf_up = { up_qs, up_sc, g_warm * g_q_stride, g_warm * g_sc_row_bytes };
    q2e_dispatch_q2g64_gemv(gate_qs, gate_sc, inter, hs, g_act, gate_buf, sc_pad64, &pf_up);

    q2e_next_pf_t pf_dn = { down_qs, down_sc, d_warm * d_q_stride, d_warm * d_sc_row_bytes };
    q2e_dispatch_q2g64_gemv(up_qs, up_sc, inter, hs, g_act, up_buf, sc_pad64, &pf_dn);

    // Phase 3: Fused SwiGLU + optional FWHT + Q2_G64 quantize.
    int8_t in_q0[256] __attribute__((aligned(128)));
    int8_t in_q1[256] __attribute__((aligned(128)));
    int8_t in_q2[256] __attribute__((aligned(128)));
    int8_t in_q3[256] __attribute__((aligned(128)));
    uint16_t in_sc[64] __attribute__((aligned(128)));
    int32_t in_sum_e[32] __attribute__((aligned(128)));
    int32_t in_sum_o[32] __attribute__((aligned(128)));
    hvx_quantize_act_q2g64_range(
        gate_buf, up_buf, 1u, exps_had_log2, 0u, d_n_hvx,
        (HVX_Vector *)in_q0, (HVX_Vector *)in_q1, (HVX_Vector *)in_q2, (HVX_Vector *)in_q3,
        in_sc, in_sum_e, in_sum_o
    );
    hvx_quantize_act_q2g64_pad_tail(inter, in_sc, in_sum_e, in_sum_o);

    q2e_act_g64_t d_act = {
        (const HVX_Vector *)in_q0, (const HVX_Vector *)in_q1,
        (const HVX_Vector *)in_q2, (const HVX_Vector *)in_q3,
        (const HVX_Vector *)in_sc, (const HVX_Vector *)in_sum_e, (const HVX_Vector *)in_sum_o
    };
    q2e_next_pf_t pf_next = { next_gate_qs, next_gate_sc, g_warm * g_q_stride, g_warm * g_sc_row_bytes };
    q2e_dispatch_q2g64_gemv(down_qs, down_sc, hs, inter, &d_act, exp_dst, sc_pad64, &pf_next);
}

// ============================================================================
// DSP Worker Slice Entry Points
// ============================================================================
#ifndef AEGON_HVX_HOST_EMU

__attribute__((noinline))
static void run_q2g32_experts_slice_fast(uint32_t tid) {
    const q2k_experts_job_t *ej = &g_ctx.q2k_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t top_k = ej->top_k;
    uint32_t hs = ej->hs;
    uint32_t inter = ej->inter;

    uint32_t g_sc_off = ((inter * (hs >> 2)) + 127u) & ~127u;
    uint32_t d_sc_off = ((hs * (inter >> 2)) + 127u) & ~127u;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];

    q2e_act_g32_t g_act = {
        (const HVX_Vector *)g_x_q2g[0], (const HVX_Vector *)g_x_q2g[1],
        (const HVX_Vector *)g_x_q2g[2], (const HVX_Vector *)g_x_q2g[3],
        (const HVX_Vector *)g_x_q2g_sc_hf, (const HVX_Vector *)g_x_q2g_sum_x3
    };
    float *gate_buf = g_q4_thr_gate[tid];
    float *up_buf   = g_q4_thr_up[tid];

    for (uint32_t k = tid; k < top_k; k += nt) {
        const uint8_t *base = (const uint8_t *)(uintptr_t)ej->exp_dsp_va[k];
        uint32_t slot = (uint32_t)ej->exp_slot[k];
        float *exp_dst = ej->exp_out_base + (size_t)slot * hs;
        ej->exp_w_base[slot] = ej->top_w[k];

        const uint8_t *gate_qs = base;
        const uint16_t *gate_sc = (const uint16_t *)(base + g_sc_off);
        const uint8_t *up_qs = base + ej->gate_bytes;
        const uint16_t *up_sc = (const uint16_t *)(up_qs + g_sc_off);
        const uint8_t *down_qs = up_qs + ej->up_bytes;
        const uint16_t *down_sc = (const uint16_t *)(down_qs + d_sc_off);

        const uint8_t *next_base = (k + nt < top_k)
            ? (const uint8_t *)(uintptr_t)ej->exp_dsp_va[k + nt]
            : NULL;

        q2e_run_one_q2g32_expert(
            gate_qs, gate_sc, up_qs, up_sc, down_qs, down_sc,
            hs, inter, ej->exps_had_log2,
            &g_act, gate_buf, up_buf, exp_dst, sc_pad64,
            next_base, next_base ? (next_base + g_sc_off) : NULL
        );
    }
}

__attribute__((noinline))
static void run_q2g64_experts_slice_fast(uint32_t tid) {
    const q2k_experts_job_t *ej = &g_ctx.q2k_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t top_k = ej->top_k;
    uint32_t hs = ej->hs;
    uint32_t inter = ej->inter;

    uint32_t g_sc_off = ((inter * (hs >> 2)) + 127u) & ~127u;
    uint32_t d_sc_off = ((hs * (inter >> 2)) + 127u) & ~127u;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];

    q2e_act_g64_t g_act = {
        (const HVX_Vector *)g_ctx.x_q2g64[0], (const HVX_Vector *)g_ctx.x_q2g64[1],
        (const HVX_Vector *)g_ctx.x_q2g64[2], (const HVX_Vector *)g_ctx.x_q2g64[3],
        (const HVX_Vector *)g_ctx.x_q2g64_sc_hf,
        (const HVX_Vector *)g_ctx.x_q2g64_sum_even_x3,
        (const HVX_Vector *)g_ctx.x_q2g64_sum_odd_x3
    };
    float *gate_buf = g_q4_thr_gate[tid];
    float *up_buf   = g_q4_thr_up[tid];

    for (uint32_t k = tid; k < top_k; k += nt) {
        const uint8_t *base = (const uint8_t *)(uintptr_t)ej->exp_dsp_va[k];
        uint32_t slot = (uint32_t)ej->exp_slot[k];
        float *exp_dst = ej->exp_out_base + (size_t)slot * hs;
        ej->exp_w_base[slot] = ej->top_w[k];

        const uint8_t *gate_qs = base;
        const uint16_t *gate_sc = (const uint16_t *)(base + g_sc_off);
        const uint8_t *up_qs = base + ej->gate_bytes;
        const uint16_t *up_sc = (const uint16_t *)(up_qs + g_sc_off);
        const uint8_t *down_qs = up_qs + ej->up_bytes;
        const uint16_t *down_sc = (const uint16_t *)(down_qs + d_sc_off);

        const uint8_t *next_base = (k + nt < top_k)
            ? (const uint8_t *)(uintptr_t)ej->exp_dsp_va[k + nt]
            : NULL;

        q2e_run_one_q2g64_expert(
            gate_qs, gate_sc, up_qs, up_sc, down_qs, down_sc,
            hs, inter, ej->exps_had_log2,
            &g_act, gate_buf, up_buf, exp_dst, sc_pad64,
            next_base, next_base ? (next_base + g_sc_off) : NULL
        );
    }
}

#endif // AEGON_HVX_HOST_EMU

#endif // AEGON_Q2_EXPERTS_HVX_INC
