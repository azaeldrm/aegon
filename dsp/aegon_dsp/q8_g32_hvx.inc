// ============================================================================
// Pure-HVX Q8_G32 GEMV Kernels (Hexagon v75)
//
// Shared verbatim between Hexagon v75 production (`aegon_dsp_skel.c`) and the
// host HVX emulator (`hvx_host_verify.c`).
//
// Weight layout (standard Q8_G32 SoA, zero repacking):
//   - qs_all: [rows, cols] signed int8_t (128B aligned, cols % 256 == 0)
//   - sc_all: [rows, cols / 32] IEEE-754 FP16 (uint16_t)
//
// Activation layout:
//   - g_ctx.x_q8:    [cols] signed int8_t (128B aligned, linear group order)
//   - g_ctx.x_sc_hf: [cols / 32] IEEE-754 FP16 (padded to multiple of 64)
//
// Bit-exactness contract:
//   - Every 32-element group computes the exact int32 dot product via signed
//     Q6_Vw_vrmpy_VbVb + 3-stage Deal-Then-Add (no overflow even at -128*-128).
//   - Narrow rows pack multiple rows per 128B scale fold (8 rows for cols=256,
//     4 rows for cols=512, 2 rows for cols=1024) + 32-row transpose reduction
//     tree, matching the single-row reference oracle bit-for-bit (0 diff bits).
//   - Wide rows (cols >= 2048, multiples of 256) share activation loads across
//     4 rows (cols=2048) or 2 rows (general), matching single-row oracle bit-for-bit.
// ============================================================================

#ifndef AEGON_Q8_G32_HVX_INC
#define AEGON_Q8_G32_HVX_INC

#ifdef __hexagon__
#define Q8_NO_UNROLL _Pragma("clang loop unroll(disable)")
#else
#define Q8_NO_UNROLL
#endif

// Dot 8 consecutive groups (256 int8 weights = 2 HVX vectors) against (x0, x1).
// Returns 1 HVX vector holding 8 groups x 4 adjacent int32 partial sums.
static __attribute__((always_inline)) inline HVX_Vector q8_dot8_raw(
    const HVX_Vector * __restrict qv, HVX_Vector x0, HVX_Vector x1
) {
    return hvx_deal_add_w(Q6_Vw_vrmpy_VbVb(qv[1], x1), Q6_Vw_vrmpy_VbVb(qv[0], x0));
}

// Reduce four 8-group partial-sum vectors into 32 exact int32 group dots in linear order 0..31.
static __attribute__((always_inline)) inline HVX_Vector q8_pack32_dots(
    HVX_Vector s0, HVX_Vector s1, HVX_Vector s2, HVX_Vector s3
) {
    return hvx_deal_add_w(hvx_deal_add_w(s3, s2), hvx_deal_add_w(s1, s0));
}

// Load up to 64 FP16 scales safely into a 128B vector (zero-padded via sc_pad64 when near EOF).
static __attribute__((always_inline)) inline HVX_Vector q8_load_scales_safe(
    const uint16_t * __restrict sc_ptr, uint32_t n_u16, uint64_t * __restrict sc_pad64, HVX_Vector v_zero
) {
    *(HVX_Vector *)sc_pad64 = v_zero;
    __builtin_memcpy(sc_pad64, sc_ptr, (size_t)n_u16 << 1);
    return *(const HVX_Vector *)sc_pad64;
}

// Accumulate one 64-group (2048-col) superblock of a single row into acc (zero HVX spills!).
__attribute__((noinline))
static HVX_Vector q8_sb64_row_leaf(
    const HVX_Vector * __restrict qv,
    const uint16_t * __restrict sc_ptr,
    const HVX_Vector * __restrict xv,
    HVX_Vector xsc,
    HVX_Vector acc
) {
    HVX_Vector s0 = q8_dot8_raw(qv +  0u, xv[ 0], xv[ 1]);
    HVX_Vector s1 = q8_dot8_raw(qv +  2u, xv[ 2], xv[ 3]);
    HVX_Vector s2 = q8_dot8_raw(qv +  4u, xv[ 4], xv[ 5]);
    HVX_Vector s3 = q8_dot8_raw(qv +  6u, xv[ 6], xv[ 7]);
    HVX_Vector dots_lo = q8_pack32_dots(s0, s1, s2, s3);

    HVX_Vector s4 = q8_dot8_raw(qv +  8u, xv[ 8], xv[ 9]);
    HVX_Vector s5 = q8_dot8_raw(qv + 10u, xv[10], xv[11]);
    HVX_Vector s6 = q8_dot8_raw(qv + 12u, xv[12], xv[13]);
    HVX_Vector s7 = q8_dot8_raw(qv + 14u, xv[14], xv[15]);
    HVX_Vector dots_hi = q8_pack32_dots(s4, s5, s6, s7);

    HVX_VectorPair eo = Q6_W_vdeal_VVR(dots_hi, dots_lo, -4);
    HVX_Vector ws = hvx_load_unaligned(sc_ptr);
    HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(ws, xsc);
    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    return acc;
}

// Accumulate a partial tail of rem_g8 in 1..7 groups-of-8 (256..1792 cols) into acc (no HVX[8] array on stack).
__attribute__((noinline))
static HVX_Vector q8_tail_row_leaf(
    const HVX_Vector * __restrict qv,
    const uint16_t * __restrict sc_ptr,
    uint32_t rem_g8,
    const HVX_Vector * __restrict xv,
    HVX_Vector xsc,
    HVX_Vector v_tail_mask,
    uint32_t safe_sc,
    uint64_t *sc_pad64,
    HVX_Vector acc
) {
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector s0 = q8_dot8_raw(qv + 0u, xv[0], xv[1]);
    HVX_Vector s1 = (rem_g8 >= 2u) ? q8_dot8_raw(qv + 2u, xv[2], xv[3]) : v_zero;
    HVX_Vector s2 = (rem_g8 >= 3u) ? q8_dot8_raw(qv + 4u, xv[4], xv[5]) : v_zero;
    HVX_Vector s3 = (rem_g8 >= 4u) ? q8_dot8_raw(qv + 6u, xv[6], xv[7]) : v_zero;
    HVX_Vector dots_lo = q8_pack32_dots(s0, s1, s2, s3);

    HVX_Vector dots_hi = v_zero;
    if (rem_g8 > 4u) {
        HVX_Vector s4 = q8_dot8_raw(qv + 8u, xv[8], xv[9]);
        HVX_Vector s5 = (rem_g8 >= 6u) ? q8_dot8_raw(qv + 10u, xv[10], xv[11]) : v_zero;
        HVX_Vector s6 = (rem_g8 >= 7u) ? q8_dot8_raw(qv + 12u, xv[12], xv[13]) : v_zero;
        dots_hi = q8_pack32_dots(s4, s5, s6, v_zero);
    }

    HVX_VectorPair eo = Q6_W_vdeal_VVR(dots_hi, dots_lo, -4);
    HVX_Vector ws = safe_sc
        ? q8_load_scales_safe(sc_ptr, rem_g8 << 3, sc_pad64, v_zero)
        : Q6_V_vand_VV(hvx_load_unaligned(sc_ptr), v_tail_mask);
    HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(ws, xsc);
    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    return acc;
}

// ============================================================================
// Reference Single-Row HVX Oracle (exact bit-identity baseline for all widths)
// ============================================================================
__attribute__((noinline))
static float q8_gemv_ref_row(
    const uint8_t *qs_row,
    const uint16_t *sc_row,
    uint32_t cols,
    const HVX_Vector *xv,
    const HVX_Vector *xsc_v,
    uint64_t *sc_pad64
) {
    const HVX_Vector *qv = (const HVX_Vector *)qs_row;
    HVX_Vector v_zero = Q6_V_vzero();
    uint32_t n_groups = cols >> 5;

    if (cols == 256u) {
        HVX_Vector s0 = q8_dot8_raw(qv, xv[0], xv[1]);
        HVX_Vector dots_lo = q8_pack32_dots(s0, v_zero, v_zero, v_zero);
        HVX_VectorPair eo = Q6_W_vdeal_VVR(v_zero, dots_lo, -4);
        HVX_Vector ws = q8_load_scales_safe(sc_row, 8u, sc_pad64, v_zero);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(ws, xsc_v[0]);
        HVX_Vector acc = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))),
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc)))
        );
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vror_VR(acc, 8));
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vror_VR(acc, 4));
        union { int32_t i; float f; } u;
        u.i = Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(acc), 0);
        return u.f;
    }
    if (cols == 512u) {
        HVX_Vector s0 = q8_dot8_raw(qv + 0u, xv[0], xv[1]);
        HVX_Vector s1 = q8_dot8_raw(qv + 2u, xv[2], xv[3]);
        HVX_Vector dots_lo = q8_pack32_dots(s0, s1, v_zero, v_zero);
        HVX_VectorPair eo = Q6_W_vdeal_VVR(v_zero, dots_lo, -4);
        HVX_Vector ws = q8_load_scales_safe(sc_row, 16u, sc_pad64, v_zero);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(ws, xsc_v[0]);
        HVX_Vector acc = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))),
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc)))
        );
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vror_VR(acc, 16));
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vror_VR(acc, 8));
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vror_VR(acc, 4));
        union { int32_t i; float f; } u;
        u.i = Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(acc), 0);
        return u.f;
    }
    if (cols == 1024u) {
        HVX_Vector s0 = q8_dot8_raw(qv + 0u, xv[0], xv[1]);
        HVX_Vector s1 = q8_dot8_raw(qv + 2u, xv[2], xv[3]);
        HVX_Vector s2 = q8_dot8_raw(qv + 4u, xv[4], xv[5]);
        HVX_Vector s3 = q8_dot8_raw(qv + 6u, xv[6], xv[7]);
        HVX_Vector dots_lo = q8_pack32_dots(s0, s1, s2, s3);
        HVX_VectorPair eo = Q6_W_vdeal_VVR(v_zero, dots_lo, -4);
        HVX_Vector ws = q8_load_scales_safe(sc_row, 32u, sc_pad64, v_zero);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(ws, xsc_v[0]);
        HVX_Vector acc = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))),
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc)))
        );
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vror_VR(acc, 32));
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vror_VR(acc, 16));
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vror_VR(acc, 8));
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vror_VR(acc, 4));
        union { int32_t i; float f; } u;
        u.i = Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(acc), 0);
        return u.f;
    }

    // cols >= 2048 (multiples of 256): n_blk64 full 64-group blocks + optional rem_g8 in 1..7
    uint32_t n_blk64 = n_groups >> 6;
    uint32_t rem_g8  = (n_groups >> 3) & 7u;
    HVX_Vector acc = v_zero;
    for (uint32_t sb = 0u; sb < n_blk64; sb++) {
        uint32_t vb = sb << 4;
        acc = q8_sb64_row_leaf(qv + vb, sc_row + (sb << 6), xv + vb, xsc_v[sb], acc);
    }
    if (rem_g8 > 0u) {
        uint32_t vb = n_blk64 << 4;
        acc = q8_tail_row_leaf(qv + vb, sc_row + (n_blk64 << 6), rem_g8, xv + vb, xsc_v[n_blk64], v_zero, 1u, sc_pad64, acc);
    }
    return hvx_reduce_qf32_scalar(acc);
}

// ============================================================================
// 1. Q8_G32 cols == 256 (8 groups, 2 vecs/row): 8-Row Packed Fold + 32-Row Tree
// ============================================================================
static __attribute__((always_inline)) inline HVX_Vector q8_cols256_pack8(
    const HVX_Vector * __restrict qv,
    const uint16_t * __restrict sc_ptr,
    HVX_Vector x0, HVX_Vector x1,
    HVX_Vector v_xsc_rep8
) {
    HVX_Vector s0 = q8_dot8_raw(qv +  0u, x0, x1);
    HVX_Vector s1 = q8_dot8_raw(qv +  2u, x0, x1);
    HVX_Vector s2 = q8_dot8_raw(qv +  4u, x0, x1);
    HVX_Vector s3 = q8_dot8_raw(qv +  6u, x0, x1);
    HVX_Vector dots_03 = q8_pack32_dots(s0, s1, s2, s3);

    HVX_Vector s4 = q8_dot8_raw(qv +  8u, x0, x1);
    HVX_Vector s5 = q8_dot8_raw(qv + 10u, x0, x1);
    HVX_Vector s6 = q8_dot8_raw(qv + 12u, x0, x1);
    HVX_Vector s7 = q8_dot8_raw(qv + 14u, x0, x1);
    HVX_Vector dots_47 = q8_pack32_dots(s4, s5, s6, s7);

    HVX_VectorPair eo = Q6_W_vdeal_VVR(dots_47, dots_03, -4);
    HVX_Vector ws8 = hvx_load_unaligned(sc_ptr);
    HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(ws8, v_xsc_rep8);

    return Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))),
        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc)))
    );
}

static __attribute__((always_inline)) inline void q8_gemv_256_impl(
    const uint8_t * __restrict qs_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t r0, uint32_t r1,
    uint32_t do_prefetch,
    uint64_t *sc_pad64
) {
    const HVX_Vector * __restrict qv = (const HVX_Vector *)qs_all;
    const HVX_Vector *xv = (const HVX_Vector *)g_ctx.x_q8;
    HVX_Vector x0 = xv[0];
    HVX_Vector x1 = xv[1];
    HVX_Vector xsc0 = ((const HVX_Vector *)g_ctx.x_sc_hf)[0];
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_xsc_rep8 = q4s_rep16_x8(xsc0, v_zero);

    if (do_prefetch && r0 < r1) {
        uint32_t warm = (r1 - r0) < 64u ? (r1 - r0) : 64u;
        l2fetch_1d(qs_all + ((size_t)r0 << 8), warm << 8);
        l2fetch_1d(sc_all + ((size_t)r0 << 3), warm << 4);
    }

    uint32_t r = r0;
    for (; r + 32u <= r1; r += 32u) {
        if (do_prefetch && r + 64u < r1) {
            uint32_t pf = (r1 - (r + 64u)) < 32u ? (r1 - (r + 64u)) : 32u;
            l2fetch_1d(qs_all + ((size_t)(r + 64u) << 8), pf << 8);
            l2fetch_1d(sc_all + ((size_t)(r + 64u) << 3), pf << 4);
        }
        HVX_Vector o_buf[4];
        const HVX_Vector * __restrict qr = qv + ((size_t)r << 1);
        const uint16_t * __restrict sr = sc_all + ((size_t)r << 3);
        Q8_NO_UNROLL
        for (uint32_t j = 0u; j < 4u; j++) {
            o_buf[j] = q8_cols256_pack8(qr + ((size_t)j << 4), sr + ((size_t)j << 6), x0, x1, v_xsc_rep8);
        }
        hvx_store_unaligned(out + r, q4s_fold4_sf(q4s_fold8(o_buf[0], o_buf[1]), q4s_fold8(o_buf[2], o_buf[3])));
    }
    for (; r + 8u <= r1; r += 8u) {
        HVX_Vector o = q8_cols256_pack8(qv + ((size_t)r << 1), sc_all + ((size_t)r << 3), x0, x1, v_xsc_rep8);
        q4s_reduce8_store(o, out + r, 8u);
    }
    for (; r < r1; r++) {
        out[r] = q8_gemv_ref_row(qs_all + ((size_t)r << 8), sc_all + ((size_t)r << 3), 256u, xv, (const HVX_Vector *)g_ctx.x_sc_hf, sc_pad64);
    }
}

__attribute__((noinline))
static void q8_gemv_256_l2fetch(
    const uint8_t *qs_all, const uint16_t *sc_all, float *out,
    uint32_t r0, uint32_t r1, uint64_t *sc_pad64
) {
    q8_gemv_256_impl(qs_all, sc_all, out, r0, r1, 1u, sc_pad64);
}

__attribute__((noinline))
static void q8_gemv_256_vtcm(
    const uint8_t *qs_sub, const uint16_t *sc_sub, float *out_sub,
    uint32_t n_rows, uint64_t *sc_pad64
) {
    q8_gemv_256_impl(qs_sub, sc_sub, out_sub, 0u, n_rows, 0u, sc_pad64);
}

// ============================================================================
// 2. Q8_G32 cols == 512 (16 groups, 4 vecs/row): 4-Row Packed Fold + 32-Row Tree
// ============================================================================
static __attribute__((always_inline)) inline HVX_Vector q8_cols512_pack4(
    const HVX_Vector * __restrict qv,
    const uint16_t * __restrict sc_ptr,
    HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
    HVX_Vector v_xsc_rep4
) {
    HVX_Vector s0 = q8_dot8_raw(qv +  0u, x0, x1);
    HVX_Vector s1 = q8_dot8_raw(qv +  2u, x2, x3);
    HVX_Vector s2 = q8_dot8_raw(qv +  4u, x0, x1);
    HVX_Vector s3 = q8_dot8_raw(qv +  6u, x2, x3);
    HVX_Vector dots_01 = q8_pack32_dots(s0, s1, s2, s3);

    HVX_Vector s4 = q8_dot8_raw(qv +  8u, x0, x1);
    HVX_Vector s5 = q8_dot8_raw(qv + 10u, x2, x3);
    HVX_Vector s6 = q8_dot8_raw(qv + 12u, x0, x1);
    HVX_Vector s7 = q8_dot8_raw(qv + 14u, x2, x3);
    HVX_Vector dots_23 = q8_pack32_dots(s4, s5, s6, s7);

    HVX_VectorPair eo = Q6_W_vdeal_VVR(dots_23, dots_01, -4);
    HVX_Vector ws4 = hvx_load_unaligned(sc_ptr);
    HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(ws4, v_xsc_rep4);

    return Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))),
        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc)))
    );
}

static __attribute__((always_inline)) inline void q8_gemv_512_impl(
    const uint8_t * __restrict qs_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t r0, uint32_t r1,
    uint32_t do_prefetch,
    uint64_t *sc_pad64
) {
    const HVX_Vector * __restrict qv = (const HVX_Vector *)qs_all;
    const HVX_Vector *xv = (const HVX_Vector *)g_ctx.x_q8;
    HVX_Vector x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
    HVX_Vector xsc0 = ((const HVX_Vector *)g_ctx.x_sc_hf)[0];
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_xsc_rep4 = q4s_rep32_x4(xsc0, v_zero);

    if (do_prefetch && r0 < r1) {
        uint32_t warm = (r1 - r0) < 32u ? (r1 - r0) : 32u;
        l2fetch_1d(qs_all + ((size_t)r0 << 9), warm << 9);
        l2fetch_1d(sc_all + ((size_t)r0 << 4), warm << 5);
    }

    uint32_t r = r0;
    for (; r + 32u <= r1; r += 32u) {
        if (do_prefetch && r + 32u < r1) {
            uint32_t pf = (r1 - (r + 32u)) < 32u ? (r1 - (r + 32u)) : 32u;
            l2fetch_1d(qs_all + ((size_t)(r + 32u) << 9), pf << 9);
            l2fetch_1d(sc_all + ((size_t)(r + 32u) << 4), pf << 5);
        }
        HVX_Vector o_buf[4];
        const HVX_Vector * __restrict qr = qv + ((size_t)r << 2);
        const uint16_t * __restrict sr = sc_all + ((size_t)r << 4);
        Q8_NO_UNROLL
        for (uint32_t j = 0u; j < 4u; j++) {
            HVX_Vector q0 = q8_cols512_pack4(qr + ((size_t)(j * 2u + 0u) << 4), sr + ((size_t)(j * 2u + 0u) << 6), x0, x1, x2, x3, v_xsc_rep4);
            HVX_Vector q1 = q8_cols512_pack4(qr + ((size_t)(j * 2u + 1u) << 4), sr + ((size_t)(j * 2u + 1u) << 6), x0, x1, x2, x3, v_xsc_rep4);
            o_buf[j] = q4s_fold16(q0, q1);
        }
        hvx_store_unaligned(out + r, q4s_fold4_sf(q4s_fold8(o_buf[0], o_buf[1]), q4s_fold8(o_buf[2], o_buf[3])));
    }
    for (; r + 4u <= r1; r += 4u) {
        HVX_Vector q = q8_cols512_pack4(qv + ((size_t)r << 2), sc_all + ((size_t)r << 4), x0, x1, x2, x3, v_xsc_rep4);
        q4s_reduce4_store(q, out + r, 4u);
    }
    for (; r < r1; r++) {
        out[r] = q8_gemv_ref_row(qs_all + ((size_t)r << 9), sc_all + ((size_t)r << 4), 512u, xv, (const HVX_Vector *)g_ctx.x_sc_hf, sc_pad64);
    }
}

__attribute__((noinline))
static void q8_gemv_512_l2fetch(
    const uint8_t *qs_all, const uint16_t *sc_all, float *out,
    uint32_t r0, uint32_t r1, uint64_t *sc_pad64
) {
    q8_gemv_512_impl(qs_all, sc_all, out, r0, r1, 1u, sc_pad64);
}

__attribute__((noinline))
static void q8_gemv_512_vtcm(
    const uint8_t *qs_sub, const uint16_t *sc_sub, float *out_sub,
    uint32_t n_rows, uint64_t *sc_pad64
) {
    q8_gemv_512_impl(qs_sub, sc_sub, out_sub, 0u, n_rows, 0u, sc_pad64);
}

// ============================================================================
// 3. Q8_G32 cols == 1024 (32 groups, 8 vecs/row): 2-Row Packed Fold + 32-Row Tree
// ============================================================================
static __attribute__((always_inline)) inline HVX_Vector q8_cols1024_pack2(
    const HVX_Vector * __restrict qv,
    const uint16_t * __restrict sc_ptr,
    const HVX_Vector * __restrict xv,
    HVX_Vector v_xsc_rep2
) {
    HVX_Vector r0_0 = q8_dot8_raw(qv +  0u, xv[0], xv[1]);
    HVX_Vector r0_1 = q8_dot8_raw(qv +  2u, xv[2], xv[3]);
    HVX_Vector r0_2 = q8_dot8_raw(qv +  4u, xv[4], xv[5]);
    HVX_Vector r0_3 = q8_dot8_raw(qv +  6u, xv[6], xv[7]);
    HVX_Vector dots_0 = q8_pack32_dots(r0_0, r0_1, r0_2, r0_3);

    HVX_Vector r1_0 = q8_dot8_raw(qv +  8u, xv[0], xv[1]);
    HVX_Vector r1_1 = q8_dot8_raw(qv + 10u, xv[2], xv[3]);
    HVX_Vector r1_2 = q8_dot8_raw(qv + 12u, xv[4], xv[5]);
    HVX_Vector r1_3 = q8_dot8_raw(qv + 14u, xv[6], xv[7]);
    HVX_Vector dots_1 = q8_pack32_dots(r1_0, r1_1, r1_2, r1_3);

    HVX_VectorPair eo = Q6_W_vdeal_VVR(dots_1, dots_0, -4);
    HVX_Vector ws2 = hvx_load_unaligned(sc_ptr);
    HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(ws2, v_xsc_rep2);

    return Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))),
        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc)))
    );
}

static __attribute__((always_inline)) inline void q8_gemv_1024_impl(
    const uint8_t * __restrict qs_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t r0, uint32_t r1,
    uint32_t do_prefetch,
    uint64_t *sc_pad64
) {
    const HVX_Vector * __restrict qv = (const HVX_Vector *)qs_all;
    const HVX_Vector *xv = (const HVX_Vector *)g_ctx.x_q8;
    HVX_Vector xsc0 = ((const HVX_Vector *)g_ctx.x_sc_hf)[0];
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_xsc_rep2 = q4s_rep64_x2(xsc0, v_zero);

    if (do_prefetch && r0 < r1) {
        uint32_t warm = (r1 - r0) < 16u ? (r1 - r0) : 16u;
        l2fetch_1d(qs_all + ((size_t)r0 << 10), warm << 10);
        l2fetch_1d(sc_all + ((size_t)r0 << 5), warm << 6);
    }

    uint32_t r = r0;
    for (; r + 32u <= r1; r += 32u) {
        if (do_prefetch && r + 16u < r1) {
            uint32_t pf = (r1 - (r + 16u)) < 32u ? (r1 - (r + 16u)) : 32u;
            l2fetch_1d(qs_all + ((size_t)(r + 16u) << 10), pf << 10);
            l2fetch_1d(sc_all + ((size_t)(r + 16u) << 5), pf << 6);
        }
        HVX_Vector o_buf[4];
        const HVX_Vector * __restrict qr = qv + ((size_t)r << 3);
        const uint16_t * __restrict sr = sc_all + ((size_t)r << 5);
        Q8_NO_UNROLL
        for (uint32_t j = 0u; j < 4u; j++) {
            const HVX_Vector *q8 = qr + ((size_t)j << 6);
            const uint16_t *s8 = sr + ((size_t)j << 8);
            HVX_Vector d0 = q8_cols1024_pack2(q8 +  0u, s8 +   0u, xv, v_xsc_rep2);
            HVX_Vector d1 = q8_cols1024_pack2(q8 + 16u, s8 +  64u, xv, v_xsc_rep2);
            HVX_Vector d2 = q8_cols1024_pack2(q8 + 32u, s8 + 128u, xv, v_xsc_rep2);
            HVX_Vector d3 = q8_cols1024_pack2(q8 + 48u, s8 + 192u, xv, v_xsc_rep2);
            o_buf[j] = q4s_fold16(q4s_fold32(d0, d1), q4s_fold32(d2, d3));
        }
        hvx_store_unaligned(out + r, q4s_fold4_sf(q4s_fold8(o_buf[0], o_buf[1]), q4s_fold8(o_buf[2], o_buf[3])));
    }
    for (; r + 2u <= r1; r += 2u) {
        HVX_Vector d = q8_cols1024_pack2(qv + ((size_t)r << 3), sc_all + ((size_t)r << 5), xv, v_xsc_rep2);
        q4s_reduce2_store(d, out + r, 2u);
    }
    for (; r < r1; r++) {
        out[r] = q8_gemv_ref_row(qs_all + ((size_t)r << 10), sc_all + ((size_t)r << 5), 1024u, xv, (const HVX_Vector *)g_ctx.x_sc_hf, sc_pad64);
    }
}

__attribute__((noinline))
static void q8_gemv_1024_l2fetch(
    const uint8_t *qs_all, const uint16_t *sc_all, float *out,
    uint32_t r0, uint32_t r1, uint64_t *sc_pad64
) {
    q8_gemv_1024_impl(qs_all, sc_all, out, r0, r1, 1u, sc_pad64);
}

__attribute__((noinline))
static void q8_gemv_1024_vtcm(
    const uint8_t *qs_sub, const uint16_t *sc_sub, float *out_sub,
    uint32_t n_rows, uint64_t *sc_pad64
) {
    q8_gemv_1024_impl(qs_sub, sc_sub, out_sub, 0u, n_rows, 0u, sc_pad64);
}

// ============================================================================
// 4. Q8_G32 cols == 2048 (64 groups, 16 vecs/row): 8-Row Fold + 32-Row Tree
// ============================================================================
static __attribute__((always_inline)) inline void q8_gemv_2048_impl(
    const uint8_t * __restrict qs_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t r0, uint32_t r1,
    uint32_t do_prefetch
) {
    const HVX_Vector * __restrict qv = (const HVX_Vector *)qs_all;
    const HVX_Vector *xv = (const HVX_Vector *)g_ctx.x_q8;
    HVX_Vector xsc0 = ((const HVX_Vector *)g_ctx.x_sc_hf)[0];
    HVX_Vector v_zero = Q6_V_vzero();

    if (do_prefetch && r0 < r1) {
        uint32_t warm = (r1 - r0) < 16u ? (r1 - r0) : 16u;
        l2fetch_1d(qs_all + ((size_t)r0 << 11), warm << 11);
        l2fetch_1d(sc_all + ((size_t)r0 << 6), warm << 7);
    }

    uint32_t r = r0;
    for (; r + 32u <= r1; r += 32u) {
        HVX_Vector o_buf[4];
        const HVX_Vector * __restrict qr = qv + ((size_t)r << 4);
        const uint16_t * __restrict sr = sc_all + ((size_t)r << 6);
        Q8_NO_UNROLL
        for (uint32_t j = 0u; j < 4u; j++) {
            uint32_t rj = r + (j << 3);
            if (do_prefetch && rj + 16u < r1) {
                uint32_t pf = (r1 - (rj + 16u)) < 8u ? (r1 - (rj + 16u)) : 8u;
                l2fetch_1d(qs_all + ((size_t)(rj + 16u) << 11), pf << 11);
                l2fetch_1d(sc_all + ((size_t)(rj + 16u) << 6), pf << 7);
            }
            const HVX_Vector *q8 = qr + ((size_t)j << 7);
            const uint16_t *s8 = sr + ((size_t)j << 9);
            HVX_Vector a0 = q8_sb64_row_leaf(q8 +   0u, s8 +   0u, xv, xsc0, v_zero);
            HVX_Vector a1 = q8_sb64_row_leaf(q8 +  16u, s8 +  64u, xv, xsc0, v_zero);
            HVX_Vector a2 = q8_sb64_row_leaf(q8 +  32u, s8 + 128u, xv, xsc0, v_zero);
            HVX_Vector a3 = q8_sb64_row_leaf(q8 +  48u, s8 + 192u, xv, xsc0, v_zero);
            HVX_Vector q0 = q4s_fold64_32(a0, a1, a2, a3);

            HVX_Vector a4 = q8_sb64_row_leaf(q8 +  64u, s8 + 256u, xv, xsc0, v_zero);
            HVX_Vector a5 = q8_sb64_row_leaf(q8 +  80u, s8 + 320u, xv, xsc0, v_zero);
            HVX_Vector a6 = q8_sb64_row_leaf(q8 +  96u, s8 + 384u, xv, xsc0, v_zero);
            HVX_Vector a7 = q8_sb64_row_leaf(q8 + 112u, s8 + 448u, xv, xsc0, v_zero);
            HVX_Vector q1 = q4s_fold64_32(a4, a5, a6, a7);

            o_buf[j] = q4s_fold16(q0, q1);
        }
        hvx_store_unaligned(out + r, q4s_fold4_sf(q4s_fold8(o_buf[0], o_buf[1]), q4s_fold8(o_buf[2], o_buf[3])));
    }
    for (; r + 2u <= r1; r += 2u) {
        HVX_Vector a0 = q8_sb64_row_leaf(qv + ((size_t)r << 4),        sc_all + ((size_t)r << 6),        xv, xsc0, v_zero);
        HVX_Vector a1 = q8_sb64_row_leaf(qv + ((size_t)(r + 1u) << 4), sc_all + ((size_t)(r + 1u) << 6), xv, xsc0, v_zero);
        hvx_reduce2_qf32_store(a0, a1, &out[r], &out[r + 1u]);
    }
    if (r < r1) {
        HVX_Vector a0 = q8_sb64_row_leaf(qv + ((size_t)r << 4), sc_all + ((size_t)r << 6), xv, xsc0, v_zero);
        out[r] = hvx_reduce_qf32_scalar(a0);
    }
}

__attribute__((noinline))
static void q8_gemv_2048_l2fetch(
    const uint8_t *qs_all, const uint16_t *sc_all, float *out,
    uint32_t r0, uint32_t r1
) {
    q8_gemv_2048_impl(qs_all, sc_all, out, r0, r1, 1u);
}

__attribute__((noinline))
static void q8_gemv_2048_vtcm(
    const uint8_t *qs_sub, const uint16_t *sc_sub, float *out_sub,
    uint32_t n_rows
) {
    q8_gemv_2048_impl(qs_sub, sc_sub, out_sub, 0u, n_rows, 0u);
}

// ============================================================================
// 5. Q8_G32 General cols >= 2048 (multiples of 256: 3072, 4096, 5120, 6144, ...)
// ============================================================================
static __attribute__((always_inline)) inline void q8_gemv_gen_impl(
    const uint8_t * __restrict qs_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t rows_total,
    uint32_t r0, uint32_t r1,
    uint32_t cols,
    uint32_t do_prefetch,
    HVX_Vector v_tail_mask,
    uint64_t *sc_pad64
) {
    const HVX_Vector *xv = (const HVX_Vector *)g_ctx.x_q8;
    const HVX_Vector *xsc_v = (const HVX_Vector *)g_ctx.x_sc_hf;
    HVX_Vector v_zero = Q6_V_vzero();
    uint32_t n_groups = cols >> 5;
    uint32_t n_blk64  = n_groups >> 6;
    uint32_t rem_g8   = (n_groups >> 3) & 7u;
    uint32_t q_vecs   = cols >> 7;
    uint32_t pf_rows  = (cols <= 4096u) ? 8u : 4u;

    // On DDR l2fetch with rem_g8 > 0, guard the last rows where a 128B unaligned scale read
    // could reach past the end of sc_all (VTCM tiles always have >= 1024B tail padding).
    uint32_t r1_fast = r1;
    if (do_prefetch && rem_g8 > 0u && r1_fast == rows_total) {
        uint32_t sc_row_bytes = n_groups << 1;
        uint32_t tail_safe = (128u + sc_row_bytes - 1u) / sc_row_bytes;
        uint32_t limit = (rows_total > tail_safe) ? (rows_total - tail_safe) : 0u;
        if (r1_fast > limit) r1_fast = (limit > r0) ? limit : r0;
    }

    if (do_prefetch && r0 < r1) {
        uint32_t warm = (r1 - r0) < pf_rows ? (r1 - r0) : pf_rows;
        l2fetch_1d(qs_all + (size_t)r0 * cols, warm * cols);
        l2fetch_1d(sc_all + (size_t)r0 * n_groups, warm * (n_groups << 1));
    }

    uint32_t r = r0;
    for (; r + 2u <= r1_fast; r += 2u) {
        if (do_prefetch && ((r - r0) & (pf_rows - 1u)) == 0u && r + pf_rows < r1) {
            uint32_t pf = (r1 - (r + pf_rows)) < pf_rows ? (r1 - (r + pf_rows)) : pf_rows;
            l2fetch_1d(qs_all + (size_t)(r + pf_rows) * cols, pf * cols);
            l2fetch_1d(sc_all + (size_t)(r + pf_rows) * n_groups, pf * (n_groups << 1));
        }
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_all + (size_t)r * cols);
        const HVX_Vector *qv1 = qv0 + q_vecs;
        const uint16_t *s0 = sc_all + (size_t)r * n_groups;
        const uint16_t *s1 = s0 + n_groups;
        HVX_Vector a0 = v_zero, a1 = v_zero;
        for (uint32_t sb = 0u; sb < n_blk64; sb++) {
            uint32_t vb = sb << 4;
            const HVX_Vector *xs = xv + vb;
            HVX_Vector xc = xsc_v[sb];
            a0 = q8_sb64_row_leaf(qv0 + vb, s0 + (sb << 6), xs, xc, a0);
            a1 = q8_sb64_row_leaf(qv1 + vb, s1 + (sb << 6), xs, xc, a1);
        }
        if (rem_g8 > 0u) {
            uint32_t vb = n_blk64 << 4;
            const HVX_Vector *xs = xv + vb;
            HVX_Vector xc = xsc_v[n_blk64];
            a0 = q8_tail_row_leaf(qv0 + vb, s0 + (n_blk64 << 6), rem_g8, xs, xc, v_tail_mask, 0u, sc_pad64, a0);
            a1 = q8_tail_row_leaf(qv1 + vb, s1 + (n_blk64 << 6), rem_g8, xs, xc, v_tail_mask, 0u, sc_pad64, a1);
        }
        hvx_reduce2_qf32_store(a0, a1, &out[r], &out[r + 1u]);
    }

    for (; r < r1; r++) {
        out[r] = q8_gemv_ref_row(qs_all + (size_t)r * cols, sc_all + (size_t)r * n_groups, cols, xv, xsc_v, sc_pad64);
    }
}

__attribute__((noinline))
static void q8_gemv_gen_l2fetch(
    const uint8_t *qs_all, const uint16_t *sc_all, float *out,
    uint32_t rows_total, uint32_t r0, uint32_t r1, uint32_t cols,
    HVX_Vector v_tail_mask, uint64_t *sc_pad64
) {
    q8_gemv_gen_impl(qs_all, sc_all, out, rows_total, r0, r1, cols, 1u, v_tail_mask, sc_pad64);
}

__attribute__((noinline))
static void q8_gemv_gen_vtcm(
    const uint8_t *qs_sub, const uint16_t *sc_sub, float *out_sub,
    uint32_t n_rows, uint32_t cols,
    HVX_Vector v_tail_mask, uint64_t *sc_pad64
) {
    q8_gemv_gen_impl(qs_sub, sc_sub, out_sub, n_rows, 0u, n_rows, cols, 0u, v_tail_mask, sc_pad64);
}

// Unified Q8_G32 range dispatcher (shared by DDR l2fetch, VTCM UDMA tiles, and host emulator).
static inline void run_q8_gemv_range_core(
    const uint8_t *qs_all, const uint16_t *sc_all, float *out,
    uint32_t rows_total, uint32_t r0, uint32_t r1, uint32_t cols,
    uint32_t do_pf, HVX_Vector v_tail_mask, uint64_t *sc_pad64
) {
    if (r0 >= r1) return;
    if (do_pf) {
        if (cols == 256u)       q8_gemv_256_l2fetch(qs_all, sc_all, out, r0, r1, sc_pad64);
        else if (cols == 512u)  q8_gemv_512_l2fetch(qs_all, sc_all, out, r0, r1, sc_pad64);
        else if (cols == 1024u) q8_gemv_1024_l2fetch(qs_all, sc_all, out, r0, r1, sc_pad64);
        else if (cols == 2048u) q8_gemv_2048_l2fetch(qs_all, sc_all, out, r0, r1);
        else                    q8_gemv_gen_l2fetch(qs_all, sc_all, out, rows_total, r0, r1, cols, v_tail_mask, sc_pad64);
    } else {
        if (cols == 256u)       q8_gemv_256_vtcm(qs_all, sc_all, out, r1 - r0, sc_pad64);
        else if (cols == 512u)  q8_gemv_512_vtcm(qs_all, sc_all, out, r1 - r0, sc_pad64);
        else if (cols == 1024u) q8_gemv_1024_vtcm(qs_all, sc_all, out, r1 - r0, sc_pad64);
        else if (cols == 2048u) q8_gemv_2048_vtcm(qs_all, sc_all, out, r1 - r0);
        else                    q8_gemv_gen_vtcm(qs_all, sc_all, out, r1 - r0, cols, v_tail_mask, sc_pad64);
    }
}

#endif // AEGON_Q8_G32_HVX_INC
