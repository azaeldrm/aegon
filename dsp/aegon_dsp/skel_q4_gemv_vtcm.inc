__attribute__((noinline))
static void run_q4_gemv_vtcm_rem0(
    const uint8_t * __restrict qs_sub, const uint16_t * __restrict sc_sub, float * __restrict out_sub,
    uint32_t n_rows, uint32_t cols
) {
    if (g_q4_short_fast && cols == 2048u) {
        q4s_gemv_2048_vtcm(qs_sub, sc_sub, out_sub, n_rows);
        return;
    }
    if (g_q4_short_fast && cols >= 4096u) {
        q4s_gemv_blk64_vtcm(qs_sub, sc_sub, out_sub, n_rows, cols >> 11);
        return;
    }
    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    uint32_t n_blk64  = cols >> 11;
    const HVX_Vector * __restrict x_lo_v    = (const HVX_Vector *)g_ctx.x_lo;
    const HVX_Vector * __restrict x_hi_v    = (const HVX_Vector *)g_ctx.x_hi;
    const HVX_Vector * __restrict x_sc_hf_v = (const HVX_Vector *)g_ctx.x_sc_hf;
    const HVX_Vector * __restrict x_sum_v   = (const HVX_Vector *)g_ctx.x_sum_x8;
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t r = 0u;
    for (; r + 1u < n_rows; r += 2u) {
        const HVX_Vector *q0 = (const HVX_Vector *)(qs_sub + (size_t)(r + 0u) * q_stride);
        const HVX_Vector *q1 = (const HVX_Vector *)(qs_sub + (size_t)(r + 1u) * q_stride);
        const uint16_t *s0 = sc_sub + (size_t)(r + 0u) * n_groups;
        const uint16_t *s1 = sc_sub + (size_t)(r + 1u) * n_groups;
        HVX_Vector a0 = v_zero, a1 = v_zero;
        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            HVX_Vector xs_lo = x_sum_v[sb * 2u], xs_hi = x_sum_v[sb * 2u + 1u], xsc = x_sc_hf_v[sb];
            a0 = hvx_accum_sb64_aligned(a0, q0 + b, s0 + (sb << 6), x_lo_v + b, x_hi_v + b, xs_lo, xs_hi, xsc, v_0f);
            a1 = hvx_accum_sb64_aligned(a1, q1 + b, s1 + (sb << 6), x_lo_v + b, x_hi_v + b, xs_lo, xs_hi, xsc, v_0f);
        }
        hvx_reduce2_qf32_store(a0, a1, &out_sub[r + 0u], &out_sub[r + 1u]);
    }
    if (r < n_rows) {
        const HVX_Vector *q0 = (const HVX_Vector *)(qs_sub + (size_t)r * q_stride);
        const uint16_t *s0 = sc_sub + (size_t)r * n_groups;
        HVX_Vector a0 = v_zero;
        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            a0 = hvx_accum_sb64_aligned(a0, q0 + b, s0 + (sb << 6), x_lo_v + b, x_hi_v + b, x_sum_v[sb * 2u], x_sum_v[sb * 2u + 1u], x_sc_hf_v[sb], v_0f);
        }
        out_sub[r] = hvx_reduce_qf32_scalar(a0);
    }
}

__attribute__((noinline))
static void run_q4_gemv_vtcm_rem2(
    const uint8_t * __restrict qs_sub, const uint16_t * __restrict sc_sub, float * __restrict out_sub,
    uint32_t n_rows, uint32_t cols, HVX_Vector v_tail_mask
) {
    if (g_q4_short_fast && cols == 512u) {
        q4s_gemv_512_vtcm(qs_sub, sc_sub, out_sub, n_rows, v_tail_mask);
        return;
    }
    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    uint32_t n_blk64  = cols >> 11;
    uint32_t tb       = n_blk64 << 3;
    const HVX_Vector * __restrict x_lo_v    = (const HVX_Vector *)g_ctx.x_lo;
    const HVX_Vector * __restrict x_hi_v    = (const HVX_Vector *)g_ctx.x_hi;
    const HVX_Vector * __restrict x_sc_hf_v = (const HVX_Vector *)g_ctx.x_sc_hf;
    const HVX_Vector * __restrict x_sum_v   = (const HVX_Vector *)g_ctx.x_sum_x8;
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t r = 0u;
    for (; r + 1u < n_rows; r += 2u) {
#ifdef __hexagon__
        __asm__ volatile("" : "+r"(x_lo_v), "+r"(x_hi_v), "+r"(x_sc_hf_v), "+r"(x_sum_v));
#endif
        const HVX_Vector *q0 = (const HVX_Vector *)(qs_sub + (size_t)(r + 0u) * q_stride);
        const HVX_Vector *q1 = (const HVX_Vector *)(qs_sub + (size_t)(r + 1u) * q_stride);
        const uint16_t *s0 = sc_sub + (size_t)(r + 0u) * n_groups;
        const uint16_t *s1 = sc_sub + (size_t)(r + 1u) * n_groups;
        HVX_Vector a0 = v_zero, a1 = v_zero;
        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            HVX_Vector xs_lo = x_sum_v[sb * 2u], xs_hi = x_sum_v[sb * 2u + 1u], xsc = x_sc_hf_v[sb];
            a0 = hvx_accum_sb64_aligned(a0, q0 + b, s0 + (sb << 6), x_lo_v + b, x_hi_v + b, xs_lo, xs_hi, xsc, v_0f);
            a1 = hvx_accum_sb64_aligned(a1, q1 + b, s1 + (sb << 6), x_lo_v + b, x_hi_v + b, xs_lo, xs_hi, xsc, v_0f);
        }
        HVX_Vector tx_sum = x_sum_v[n_blk64 * 2u];
        HVX_Vector tx_sc  = x_sc_hf_v[n_blk64];
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0 + (n_blk64 << 6)), v_tail_mask);
        HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(s1 + (n_blk64 << 6)), v_tail_mask);
        if (n_blk64 == 0u) {
            a0 = hvx_accum_tail2_first_aligned(q0 + tb, ws0, x_lo_v + tb, x_hi_v + tb, tx_sum, tx_sc, v_0f, v_zero);
            a1 = hvx_accum_tail2_first_aligned(q1 + tb, ws1, x_lo_v + tb, x_hi_v + tb, tx_sum, tx_sc, v_0f, v_zero);
        } else {
            a0 = hvx_accum_tail2_aligned(a0, q0 + tb, ws0, x_lo_v + tb, x_hi_v + tb, tx_sum, tx_sc, v_0f, v_zero);
            a1 = hvx_accum_tail2_aligned(a1, q1 + tb, ws1, x_lo_v + tb, x_hi_v + tb, tx_sum, tx_sc, v_0f, v_zero);
        }
        hvx_reduce2_qf32_store(a0, a1, &out_sub[r + 0u], &out_sub[r + 1u]);
    }
    if (r < n_rows) {
        const HVX_Vector *q0 = (const HVX_Vector *)(qs_sub + (size_t)r * q_stride);
        const uint16_t *s0 = sc_sub + (size_t)r * n_groups;
        HVX_Vector a0 = v_zero;
        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            a0 = hvx_accum_sb64_aligned(a0, q0 + b, s0 + (sb << 6), x_lo_v + b, x_hi_v + b, x_sum_v[sb * 2u], x_sum_v[sb * 2u + 1u], x_sc_hf_v[sb], v_0f);
        }
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0 + (n_blk64 << 6)), v_tail_mask);
        if (n_blk64 == 0u) {
            a0 = hvx_accum_tail2_first_aligned(q0 + tb, ws0, x_lo_v + tb, x_hi_v + tb, x_sum_v[n_blk64 * 2u], x_sc_hf_v[n_blk64], v_0f, v_zero);
        } else {
            a0 = hvx_accum_tail2_aligned(a0, q0 + tb, ws0, x_lo_v + tb, x_hi_v + tb, x_sum_v[n_blk64 * 2u], x_sc_hf_v[n_blk64], v_0f, v_zero);
        }
        out_sub[r] = hvx_reduce_qf32_scalar(a0);
    }
}

__attribute__((noinline))
static void run_q4_gemv_vtcm_rem4(
    const uint8_t * __restrict qs_sub, const uint16_t * __restrict sc_sub, float * __restrict out_sub,
    uint32_t n_rows, uint32_t cols, HVX_Vector v_tail_mask
) {
    if (g_q4_short_fast && cols == 1024u) {
        q4s_gemv_1024_vtcm(qs_sub, sc_sub, out_sub, n_rows, v_tail_mask);
        return;
    }
    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    uint32_t n_blk64  = cols >> 11;
    uint32_t tb       = n_blk64 << 3;
    const HVX_Vector * __restrict x_lo_v    = (const HVX_Vector *)g_ctx.x_lo;
    const HVX_Vector * __restrict x_hi_v    = (const HVX_Vector *)g_ctx.x_hi;
    const HVX_Vector * __restrict x_sc_hf_v = (const HVX_Vector *)g_ctx.x_sc_hf;
    const HVX_Vector * __restrict x_sum_v   = (const HVX_Vector *)g_ctx.x_sum_x8;
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t r = 0u;
    for (; r + 1u < n_rows; r += 2u) {
#ifdef __hexagon__
        __asm__ volatile("" : "+r"(x_lo_v), "+r"(x_hi_v), "+r"(x_sc_hf_v), "+r"(x_sum_v));
#endif
        const HVX_Vector *q0 = (const HVX_Vector *)(qs_sub + (size_t)(r + 0u) * q_stride);
        const HVX_Vector *q1 = (const HVX_Vector *)(qs_sub + (size_t)(r + 1u) * q_stride);
        const uint16_t *s0 = sc_sub + (size_t)(r + 0u) * n_groups;
        const uint16_t *s1 = sc_sub + (size_t)(r + 1u) * n_groups;
        HVX_Vector a0 = v_zero, a1 = v_zero;
        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            HVX_Vector xs_lo = x_sum_v[sb * 2u], xs_hi = x_sum_v[sb * 2u + 1u], xsc = x_sc_hf_v[sb];
            a0 = hvx_accum_sb64_aligned(a0, q0 + b, s0 + (sb << 6), x_lo_v + b, x_hi_v + b, xs_lo, xs_hi, xsc, v_0f);
            a1 = hvx_accum_sb64_aligned(a1, q1 + b, s1 + (sb << 6), x_lo_v + b, x_hi_v + b, xs_lo, xs_hi, xsc, v_0f);
        }
        HVX_Vector tx_sum = x_sum_v[n_blk64 * 2u];
        HVX_Vector tx_sc  = x_sc_hf_v[n_blk64];
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0 + (n_blk64 << 6)), v_tail_mask);
        HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(s1 + (n_blk64 << 6)), v_tail_mask);
        a0 = hvx_accum_tail4_aligned(a0, q0 + tb, ws0, x_lo_v + tb, x_hi_v + tb, tx_sum, tx_sc, v_0f, v_zero);
        a1 = hvx_accum_tail4_aligned(a1, q1 + tb, ws1, x_lo_v + tb, x_hi_v + tb, tx_sum, tx_sc, v_0f, v_zero);
        hvx_reduce2_qf32_store(a0, a1, &out_sub[r + 0u], &out_sub[r + 1u]);
    }
    if (r < n_rows) {
        const HVX_Vector *q0 = (const HVX_Vector *)(qs_sub + (size_t)r * q_stride);
        const uint16_t *s0 = sc_sub + (size_t)r * n_groups;
        HVX_Vector a0 = v_zero;
        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            a0 = hvx_accum_sb64_aligned(a0, q0 + b, s0 + (sb << 6), x_lo_v + b, x_hi_v + b, x_sum_v[sb * 2u], x_sum_v[sb * 2u + 1u], x_sc_hf_v[sb], v_0f);
        }
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0 + (n_blk64 << 6)), v_tail_mask);
        a0 = hvx_accum_tail4_aligned(a0, q0 + tb, ws0, x_lo_v + tb, x_hi_v + tb, x_sum_v[n_blk64 * 2u], x_sc_hf_v[n_blk64], v_0f, v_zero);
        out_sub[r] = hvx_reduce_qf32_scalar(a0);
    }
}

__attribute__((noinline))
static void run_q4_gemv_vtcm_1536(
    const uint8_t * __restrict qs_sub, const uint16_t * __restrict sc_sub, float * __restrict out_sub,
    uint32_t n_rows, HVX_Vector v_tail_mask
) {
    const HVX_Vector * __restrict x_lo_v    = (const HVX_Vector *)g_ctx.x_lo;
    const HVX_Vector * __restrict x_hi_v    = (const HVX_Vector *)g_ctx.x_hi;
    const HVX_Vector * __restrict x_sum_v   = (const HVX_Vector *)g_ctx.x_sum_x8;
    const HVX_Vector * __restrict x_sc_hf_v = (const HVX_Vector *)g_ctx.x_sc_hf;
    HVX_Vector v_0f   = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t r = 0u;
    for (; r + 1u < n_rows; r += 2u) {
#ifdef __hexagon__
        __asm__ volatile("" : "+r"(x_lo_v), "+r"(x_hi_v), "+r"(x_sum_v), "+r"(x_sc_hf_v));
#endif
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_sub + (size_t)r * 768u);
        const HVX_Vector *qv1 = qv0 + 6;
        const uint16_t *s0 = sc_sub + (size_t)r * 48u;
        const uint16_t *s1 = s0 + 48u;

        HVX_Vector x_sum0 = x_sum_v[0];
        HVX_Vector x_sum1 = x_sum_v[1];
        HVX_Vector x_sc0  = x_sc_hf_v[0];

        HVX_Vector d00 = hvx_q4_dot8_raw(qv0[0], x_lo_v[0], x_hi_v[0], v_0f);
        HVX_Vector d01 = hvx_q4_dot8_raw(qv0[1], x_lo_v[1], x_hi_v[1], v_0f);
        HVX_Vector d02 = hvx_q4_dot8_raw(qv0[2], x_lo_v[2], x_hi_v[2], v_0f);
        HVX_Vector d03 = hvx_q4_dot8_raw(qv0[3], x_lo_v[3], x_hi_v[3], v_0f);
        HVX_Vector dl0 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d00, d01, d02, d03), x_sum0);
        HVX_Vector d04 = hvx_q4_dot8_raw(qv0[4], x_lo_v[4], x_hi_v[4], v_0f);
        HVX_Vector d05 = hvx_q4_dot8_raw(qv0[5], x_lo_v[5], x_hi_v[5], v_0f);
        HVX_Vector dh0 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d04, d05, v_zero, v_zero), x_sum1);
        HVX_VectorPair eo0 = Q6_W_vdeal_VVR(dh0, dl0, -4);
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0), v_tail_mask);
        HVX_VectorPair sc0 = Q6_Wqf32_vmpy_VhfVhf(ws0, x_sc0);
        HVX_Vector acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_lo_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc0))),
            Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_hi_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc0)))
        );

#ifdef __hexagon__
        __asm__ volatile("" : "+v"(acc0), "+r"(qv1), "+r"(s1));
#endif

        HVX_Vector d10 = hvx_q4_dot8_raw(qv1[0], x_lo_v[0], x_hi_v[0], v_0f);
        HVX_Vector d11 = hvx_q4_dot8_raw(qv1[1], x_lo_v[1], x_hi_v[1], v_0f);
        HVX_Vector d12 = hvx_q4_dot8_raw(qv1[2], x_lo_v[2], x_hi_v[2], v_0f);
        HVX_Vector d13 = hvx_q4_dot8_raw(qv1[3], x_lo_v[3], x_hi_v[3], v_0f);
        HVX_Vector dl1 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d10, d11, d12, d13), x_sum0);
        HVX_Vector d14 = hvx_q4_dot8_raw(qv1[4], x_lo_v[4], x_hi_v[4], v_0f);
        HVX_Vector d15 = hvx_q4_dot8_raw(qv1[5], x_lo_v[5], x_hi_v[5], v_0f);
        HVX_Vector dh1 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d14, d15, v_zero, v_zero), x_sum1);
        HVX_VectorPair eo1 = Q6_W_vdeal_VVR(dh1, dl1, -4);
        HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(s1), v_tail_mask);
        HVX_VectorPair sc1 = Q6_Wqf32_vmpy_VhfVhf(ws1, x_sc0);
        HVX_Vector acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_lo_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc1))),
            Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_hi_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc1)))
        );

        hvx_reduce2_qf32_store(acc0, acc1, &out_sub[r + 0u], &out_sub[r + 1u]);
    }
    if (r < n_rows) {
        HVX_Vector x_sum0 = x_sum_v[0];
        HVX_Vector x_sum1 = x_sum_v[1];
        HVX_Vector x_sc0  = x_sc_hf_v[0];
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_sub + (size_t)r * 768u);
        const uint16_t *s0 = sc_sub + (size_t)r * 48u;
        HVX_Vector d00 = hvx_q4_dot8_raw(qv0[0], x_lo_v[0], x_hi_v[0], v_0f);
        HVX_Vector d01 = hvx_q4_dot8_raw(qv0[1], x_lo_v[1], x_hi_v[1], v_0f);
        HVX_Vector d02 = hvx_q4_dot8_raw(qv0[2], x_lo_v[2], x_hi_v[2], v_0f);
        HVX_Vector d03 = hvx_q4_dot8_raw(qv0[3], x_lo_v[3], x_hi_v[3], v_0f);
        HVX_Vector dl0 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d00, d01, d02, d03), x_sum0);
        HVX_Vector d04 = hvx_q4_dot8_raw(qv0[4], x_lo_v[4], x_hi_v[4], v_0f);
        HVX_Vector d05 = hvx_q4_dot8_raw(qv0[5], x_lo_v[5], x_hi_v[5], v_0f);
        HVX_Vector dh0 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d04, d05, v_zero, v_zero), x_sum1);
        HVX_VectorPair eo0 = Q6_W_vdeal_VVR(dh0, dl0, -4);
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0), v_tail_mask);
        HVX_VectorPair sc0 = Q6_Wqf32_vmpy_VhfVhf(ws0, x_sc0);
        HVX_Vector acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_lo_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc0))),
            Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw_s22(Q6_V_hi_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc0)))
        );
        out_sub[r] = hvx_reduce_qf32_scalar(acc0);
    }
}

__attribute__((noinline))
static void run_q4_gemv_vtcm_gen(
    const uint8_t * __restrict qs_sub, const uint16_t * __restrict sc_sub, float * __restrict out_sub,
    uint32_t n_rows, uint32_t cols, HVX_Vector v_tail_mask
) {
    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    uint32_t n_hvx    = cols >> 8;
    uint32_t n_blk64  = n_hvx >> 3;
    uint32_t rem_hvx  = n_hvx & 7u;
    const HVX_Vector * __restrict x_lo_v    = (const HVX_Vector *)g_ctx.x_lo;
    const HVX_Vector * __restrict x_hi_v    = (const HVX_Vector *)g_ctx.x_hi;
    const HVX_Vector * __restrict x_sc_hf_v = (const HVX_Vector *)g_ctx.x_sc_hf;
    const HVX_Vector * __restrict x_sum_v   = (const HVX_Vector *)g_ctx.x_sum_x8;
    HVX_Vector v_0f   = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    for (uint32_t r = 0; r < n_rows; r++) {
        const uint8_t *q_row = qs_sub + (size_t)r * q_stride;
        const HVX_Vector *qv = (const HVX_Vector *)q_row;
        const uint16_t *s_row = sc_sub + (size_t)r * n_groups;
        HVX_Vector acc_qf32 = v_zero;
        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            acc_qf32 = hvx_accum_sb64_aligned(
                acc_qf32, qv + b, s_row + (sb << 6),
                x_lo_v + b, x_hi_v + b, x_sum_v[sb * 2u], x_sum_v[sb * 2u + 1u], x_sc_hf_v[sb], v_0f
            );
        }
        uint32_t b = n_blk64 << 3;
        HVX_Vector w_sc_hf = Q6_V_vand_VV(hvx_load_unaligned(s_row + (n_blk64 << 6)), v_tail_mask);
        acc_qf32 = hvx_accum_tail_gen(
            acc_qf32, q_row + (b << 7), w_sc_hf, rem_hvx, 1u, (n_blk64 == 0u),
            x_lo_v + b, x_hi_v + b, x_sum_v[n_blk64 * 2u], x_sum_v[n_blk64 * 2u + 1u], x_sc_hf_v[n_blk64],
            v_0f, v_zero
        );
        if (cols == 256u) {
            acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_V_vror_VR(acc_qf32, 8));
            acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_V_vror_VR(acc_qf32, 4));
            union { int32_t i; float f; } o;
            o.i = Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(acc_qf32), 0);
            out_sub[r] = o.f;
        } else {
            out_sub[r] = hvx_reduce_qf32_scalar(acc_qf32);
        }
    }
}

static void run_q4_gemv_subblock_vtcm(
    const uint8_t * __restrict qs_sub, const uint16_t * __restrict sc_sub, float * __restrict out_sub,
    uint32_t n_rows, uint32_t cols, HVX_Vector v_tail_mask
) {
    uint32_t rem_hvx = (cols >> 8) & 7u;
    if (rem_hvx == 0u) {
        run_q4_gemv_vtcm_rem0(qs_sub, sc_sub, out_sub, n_rows, cols);
    } else if (rem_hvx == 2u) {
        run_q4_gemv_vtcm_rem2(qs_sub, sc_sub, out_sub, n_rows, cols, v_tail_mask);
    } else if (rem_hvx == 4u) {
        run_q4_gemv_vtcm_rem4(qs_sub, sc_sub, out_sub, n_rows, cols, v_tail_mask);
    } else if (cols == 1536u) {
        run_q4_gemv_vtcm_1536(qs_sub, sc_sub, out_sub, n_rows, v_tail_mask);
    } else if (cols == 256u) {
        if (g_q4_short_fast) {
            q4s_gemv_256_vtcm(qs_sub, sc_sub, out_sub, n_rows, v_tail_mask);
        } else {
            run_q4_gemv_soa_256(qs_sub, sc_sub, out_sub, 0u, n_rows, v_tail_mask);
        }
    } else {
        run_q4_gemv_vtcm_gen(qs_sub, sc_sub, out_sub, n_rows, cols, v_tail_mask);
    }
}

static void run_q4_gemv_subblock(
    const uint8_t *qs_sub, const uint16_t *sc_sub, float *out_sub,
    uint32_t n_rows, uint32_t cols, uint32_t fast_safe,
    HVX_Vector v_tail_mask, uint64_t *sc_pad64
) {
    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    uint32_t n_hvx = cols >> 8;
    uint32_t n_blk64 = n_hvx >> 3;
    uint32_t rem_hvx = n_hvx & 7u;
    uint32_t rem_u64 = rem_hvx << 1;

    if (rem_hvx == 0u) {
        if (n_blk64 == 1u) {
            run_q4_gemv_soa_2048(qs_sub, sc_sub, out_sub, 0u, n_rows);
        } else {
            run_q4_gemv_soa_blk64(qs_sub, sc_sub, out_sub, 0u, n_rows, n_blk64);
        }
        return;
    }
    if (fast_safe) {
        if (cols == 2560u) {
            run_q4_gemv_soa_2560(qs_sub, sc_sub, out_sub, 0u, n_rows, v_tail_mask);
            return;
        } else if (cols == 1536u) {
            run_q4_gemv_soa_1536(qs_sub, sc_sub, out_sub, 0u, n_rows, v_tail_mask);
            return;
        } else if (cols == 256u) {
            run_q4_gemv_soa_256(qs_sub, sc_sub, out_sub, 0u, n_rows, v_tail_mask);
            return;
        } else if (cols == 512u && g_q4_short_fast) {
            q4s_gemv_512_l2fetch(qs_sub, sc_sub, out_sub, 0u, n_rows, v_tail_mask);
            return;
        } else if (rem_hvx == 4u) {
            run_q4_gemv_soa_tail4(qs_sub, sc_sub, out_sub, 0u, n_rows, n_blk64, v_tail_mask);
            return;
        }
    }

    const HVX_Vector *x_lo_v = (const HVX_Vector *)g_ctx.x_lo;
    const HVX_Vector *x_hi_v = (const HVX_Vector *)g_ctx.x_hi;
    const HVX_Vector *x_sc_hf_v = (const HVX_Vector *)g_ctx.x_sc_hf;
    const HVX_Vector *x_sum_v = (const HVX_Vector *)g_ctx.x_sum_x8;
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    for (uint32_t r = 0u; r < n_rows; r++) {
        const uint8_t *q_row = qs_sub + (size_t)r * q_stride;
        const HVX_Vector *qv = (const HVX_Vector *)q_row;
        const uint16_t *s_row = sc_sub + (size_t)r * n_groups;
        HVX_Vector acc_qf32 = v_zero;
        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            acc_qf32 = hvx_accum_sb64_aligned(
                acc_qf32, qv + b, s_row + (sb << 6),
                x_lo_v + b, x_hi_v + b, x_sum_v[sb * 2u], x_sum_v[sb * 2u + 1u], x_sc_hf_v[sb], v_0f
            );
        }
        uint32_t b = n_blk64 << 3;
        HVX_Vector w_sc_hf;
        if (fast_safe) {
            w_sc_hf = Q6_V_vand_VV(hvx_load_unaligned(s_row + (n_blk64 << 6)), v_tail_mask);
        } else {
            *(HVX_Vector *)sc_pad64 = v_zero;
            const uint64_t * __restrict s_tail64 = (const uint64_t *)(s_row + (n_blk64 << 6));
            for (uint32_t k = 0; k < rem_u64; k++) sc_pad64[k] = s_tail64[k];
            w_sc_hf = *(const HVX_Vector *)sc_pad64;
        }
        acc_qf32 = hvx_accum_tail_gen(
            acc_qf32, q_row + (b << 7), w_sc_hf, rem_hvx, 1u, (n_blk64 == 0u),
            x_lo_v + b, x_hi_v + b, x_sum_v[n_blk64 * 2u], x_sum_v[n_blk64 * 2u + 1u], x_sc_hf_v[n_blk64],
            v_0f, v_zero
        );
        if (cols == 256u) {
            acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_V_vror_VR(acc_qf32, 8));
            acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_V_vror_VR(acc_qf32, 4));
            union { int32_t i; float f; } o;
            o.i = Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(acc_qf32), 0);
            out_sub[r] = o.f;
        } else {
            out_sub[r] = hvx_reduce_qf32_scalar(acc_qf32);
        }
    }
}

static void hvx_glu_fwht_quant_store_block(
    const float * __restrict g_buf, const float * __restrict u_buf,
    uint32_t g, uint32_t ng,
    uint32_t is_silu, uint32_t dst_dtype, uint32_t dst_had_log2,
    const q2_glu_dst_t * __restrict dst
);
static inline void hvx_glu_pad_dst_tail(uint32_t n_row_groups, uint32_t dst_dtype, const q2_glu_dst_t *dst);

__attribute__((noinline))
static void run_q4_gemv_glu_quant_range(
    const gemv_glu_job_t *gj, uint32_t g_start, uint32_t g_end, uint32_t unit_g, uint32_t tid
) {
    if (g_start >= g_end) return;
    uint32_t rows = gj->rows;
    uint32_t cols = gj->cols;
    uint32_t q_stride = cols >> 1;
    uint32_t n_col_groups = cols >> 5;
    uint32_t sc_row_bytes = n_col_groups * 2u;
    uint32_t rem_hvx = (cols >> 8) & 7u;
    uint32_t rem_u64 = rem_hvx << 1;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_tail_mask = v_zero;
    if (rem_hvx > 0u) {
        *(HVX_Vector *)sc_pad64 = v_zero;
        for (uint32_t k = 0; k < rem_u64; k++) sc_pad64[k] = ~0ULL;
        v_tail_mask = *(const HVX_Vector *)sc_pad64;
    }

    uint32_t r_safe_limit = rows;
    if (rem_hvx > 0u) {
        uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
        r_safe_limit = (rows > tail_safe) ? (rows - tail_safe) : 0u;
    }

    float g128[128] __attribute__((aligned(128)));
    float u128[128] __attribute__((aligned(128)));

    {
        uint32_t first_rows = unit_g << 5;
        uint32_t r_first = g_start << 5;
        l2fetch_1d(gj->gate_qs + (size_t)r_first * q_stride, first_rows * q_stride);
        l2fetch_1d(gj->gate_sc + (size_t)r_first * n_col_groups, first_rows * sc_row_bytes);
    }

    for (uint32_t g = g_start; g < g_end; g += unit_g) {
        uint32_t blk_rows = unit_g << 5;
        uint32_t r_base = g << 5;
        uint32_t fast_safe = (r_base + blk_rows <= r_safe_limit) ? 1u : 0u;
        size_t q_off = (size_t)r_base * q_stride;
        size_t s_off = (size_t)r_base * n_col_groups;

        l2fetch_1d(gj->up_qs + q_off, blk_rows * q_stride);
        l2fetch_1d(gj->up_sc + s_off, blk_rows * sc_row_bytes);
        run_q4_gemv_subblock(gj->gate_qs + q_off, gj->gate_sc + s_off, g128, blk_rows, cols, fast_safe, v_tail_mask, sc_pad64);

        if (g + unit_g < g_end) {
            uint32_t r_next = (g + unit_g) << 5;
            l2fetch_1d(gj->gate_qs + (size_t)r_next * q_stride, blk_rows * q_stride);
            l2fetch_1d(gj->gate_sc + (size_t)r_next * n_col_groups, blk_rows * sc_row_bytes);
        }
        run_q4_gemv_subblock(gj->up_qs + q_off, gj->up_sc + s_off, u128, blk_rows, cols, fast_safe, v_tail_mask, sc_pad64);

        hvx_glu_fwht_quant_store_block(g128, u128, g, unit_g, gj->is_silu, gj->dst_dtype, gj->dst_had_log2, &gj->dst);
    }
}

typedef struct {
    uint32_t active;
    uint32_t use_udma;
} q4_fused_router_job_t;
static q4_fused_router_job_t g_q4_fused_router_job;

__attribute__((noinline))
static void run_q4_gemv_glu_quant_slice(uint32_t tid) {
    if (g_q4_fused_router_job.active) {
        if (g_q4_fused_router_job.use_udma && __atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) == 0u) {
            run_f32_gemv_udma_slice(tid);
        } else {
            run_f32_gemv_slice(tid);
        }
    }
    const gemv_glu_job_t *gj = &g_ctx.glu_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = gj->rows;
    uint32_t n_row_groups = rows >> 5;
    uint32_t unit_g = ((n_row_groups & 3u) == 0u) ? 4u : (((n_row_groups & 1u) == 0u) ? 2u : 1u);
    uint32_t n_units = n_row_groups / unit_g;
    uint32_t chunk_u = (n_units + nt - 1u) / nt;
    uint32_t g0 = (tid * chunk_u) * unit_g;
    uint32_t g1 = ((tid + 1u) * chunk_u) * unit_g;
    if (g0 >= n_row_groups) return;
    if (g1 > n_row_groups) g1 = n_row_groups;

    run_q4_gemv_glu_quant_range(gj, g0, g1, unit_g, tid);
    if (tid == 0u) hvx_glu_pad_dst_tail(n_row_groups, gj->dst_dtype, &gj->dst);
}

__attribute__((noinline))
static void run_q4_gemv_glu_quant_udma_slice(uint32_t tid) {
    if (g_q4_fused_router_job.active) {
        if (g_q4_fused_router_job.use_udma && __atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) == 0u) {
            run_f32_gemv_udma_slice(tid);
        } else {
            run_f32_gemv_slice(tid);
        }
    }
    const gemv_glu_job_t *gj = &g_ctx.glu_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = gj->rows;
    uint32_t cols = gj->cols;
    uint32_t n_row_groups = rows >> 5;
    uint32_t unit_g = ((n_row_groups & 3u) == 0u) ? 4u : (((n_row_groups & 1u) == 0u) ? 2u : 1u);
    uint32_t unit_rows = unit_g << 5;
    uint32_t n_units = n_row_groups / unit_g;
    uint32_t chunk_u = (n_units + nt - 1u) / nt;
    uint32_t g0 = (tid * chunk_u) * unit_g;
    uint32_t g1 = ((tid + 1u) * chunk_u) * unit_g;
    if (g0 >= n_row_groups) return;
    if (g1 > n_row_groups) g1 = n_row_groups;

    uint32_t q_stride     = cols >> 1;
    uint32_t n_col_groups = cols >> 5;
    uint32_t sc_row_bytes = n_col_groups << 1;

    uint32_t sub_rows = (unit_rows < 64u) ? unit_rows : 64u;
    while (sub_rows >= 2u) {
        if (sub_rows * q_stride <= 48u * 1024u
            && sub_rows * sc_row_bytes <= 15u * 1024u) {
            break;
        }
        sub_rows >>= 1;
    }
    _Static_assert(48u * 1024u + 15u * 1024u + 1024u <= 64u * 1024u && 112u * 1024u + 15u * 1024u + 1024u <= UDMA_SLOT_BYTES, "Q4 GLU UDMA VTCM slot partition plus 1024B scale tails exceeds UDMA_SLOT_BYTES");

    if (__atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) != 0u
        || g_ctx.vtcm_bytes < UDMA_VTCM_MIN_BYTES
        || (cols & 255u) != 0u
        || sub_rows < 2u) {
        __atomic_fetch_or(&g_ctx.glu_job.udma_flags, UDMA_STAT_FLAG_FALLBACK, __ATOMIC_RELAXED);
        run_q4_gemv_glu_quant_range(gj, g0, g1, unit_g, tid);
        if (tid == 0u) hvx_glu_pad_dst_tail(n_row_groups, gj->dst_dtype, &gj->dst);
        return;
    }

    uint32_t rem_hvx = (cols >> 8) & 7u;
    uint32_t rem_u64 = rem_hvx << 1;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_tail_mask = v_zero;
    if (rem_hvx > 0u) {
        *(HVX_Vector *)sc_pad64 = v_zero;
        for (uint32_t k = 0; k < rem_u64; k++) sc_pad64[k] = ~0ULL;
        v_tail_mask = *(const HVX_Vector *)sc_pad64;
    }

    uint8_t *slot_buf[2];
    slot_buf[0] = g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES;
    slot_buf[1] = slot_buf[0] + UDMA_SLOT_BYTES;
    udma_desc_slot_t *desc_bank[2];
    desc_bank[0] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 0u;
    desc_bank[1] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 8u;

    uint32_t ctrl_flags = udma_mode_ctrl_flags(gj->udma_mode);
    uint32_t dm_st = 0u;
    uint32_t sw_flags = UDMA_STAT_FLAG_USED;

    float g128[128] __attribute__((aligned(128)));
    float u128[128] __attribute__((aligned(128)));

    uint32_t r0 = g0 << 5;
    uint32_t r1 = g1 << 5;
    if (cols == 2048u && unit_rows == 128u && ((r1 - r0) & 127u) == 0u) {
        _Static_assert(64u * 1024u + 64u * 128u + 1024u <= UDMA_SLOT_BYTES, "Q4 GLU 64-row gate-then-up UDMA tile exceeds UDMA_SLOT_BYTES");
        uint32_t n_phases = ((r1 - r0) >> 6) << 1;
        uint32_t cur = 0u;
        {
            udma_desc_1d_t *d0 = &desc_bank[0][0].d1;
            udma_desc_1d_t *d1 = &desc_bank[0][1].d1;
            udma_build_1d(d0, d1,   gj->gate_qs + (size_t)r0 * q_stride,     slot_buf[0] + 0u,          64u * q_stride,     ctrl_flags);
            udma_build_1d(d1, NULL, gj->gate_sc + (size_t)r0 * n_col_groups, slot_buf[0] + 64u * 1024u, 64u * sc_row_bytes, ctrl_flags);
            udma_desc_clean_nosync(d0);
            udma_desc_clean_nosync(d1);
            udma_desc_sync();
            udma_start(d0);
        }
        for (uint32_t p = 0u; p < n_phases; p++) {
            uint32_t nxt = cur ^ 1u;
            uint32_t blk64 = p >> 1;
            uint32_t is_up = p & 1u;
            uint32_t rp = r0 + (blk64 << 6);
            if (p + 1u < n_phases) {
                uint32_t nb = (p + 1u) >> 1;
                uint32_t nu = (p + 1u) & 1u;
                uint32_t rn = r0 + (nb << 6);
                const uint8_t *nq = nu ? gj->up_qs : gj->gate_qs;
                const uint16_t *ns = nu ? gj->up_sc : gj->gate_sc;
                udma_desc_1d_t *d0 = &desc_bank[nxt][0].d1;
                udma_desc_1d_t *d1 = &desc_bank[nxt][1].d1;
                udma_build_1d(d0, d1,   nq + (size_t)rn * q_stride,     slot_buf[nxt] + 0u,          64u * q_stride,     ctrl_flags);
                udma_build_1d(d1, NULL, ns + (size_t)rn * n_col_groups, slot_buf[nxt] + 64u * 1024u, 64u * sc_row_bytes, ctrl_flags);
                udma_desc_clean_nosync(d0);
                udma_desc_clean_nosync(d1);
                udma_desc_sync();
            }
            uint32_t dm_raw = 0u;
            int rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
            dm_st |= dm_raw;
            if (rc != UDMA_OK) {
                sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
                __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
                run_q4_gemv_glu_quant_range(gj, (rp & ~(unit_rows - 1u)) >> 5, g1, unit_g, tid);
                break;
            }
            if (p + 1u < n_phases) {
                udma_start(&desc_bank[nxt][0].d1);
            }
            float *dst_buf = (is_up ? u128 : g128) + ((blk64 & 1u) << 6);
            run_q4_gemv_subblock_vtcm(
                slot_buf[cur] + 0u, (const uint16_t *)(slot_buf[cur] + 64u * 1024u),
                dst_buf, 64u, cols, v_tail_mask
            );
            if (is_up != 0u && (blk64 & 1u) != 0u) {
                hvx_glu_fwht_quant_store_block(
                    g128, u128, (rp - 64u) >> 5, unit_g,
                    gj->is_silu, gj->dst_dtype, gj->dst_had_log2, &gj->dst
                );
            }
            cur = nxt;
        }
        if (tid == 0u) hvx_glu_pad_dst_tail(n_row_groups, gj->dst_dtype, &gj->dst);
        __atomic_fetch_or(&g_ctx.glu_job.udma_status, dm_st, __ATOMIC_RELAXED);
        __atomic_fetch_or(&g_ctx.glu_job.udma_flags, sw_flags, __ATOMIC_RELAXED);
        return;
    }
    uint32_t cur = 0u;
    uint32_t r_cur = r0;
    uint32_t take_cur = (r1 - r_cur) < sub_rows ? (r1 - r_cur) : sub_rows;
    {
        udma_desc_1d_t *d0 = &desc_bank[0][0].d1;
        udma_desc_1d_t *d1 = &desc_bank[0][1].d1;
        udma_desc_1d_t *d2 = &desc_bank[0][2].d1;
        udma_desc_1d_t *d3 = &desc_bank[0][3].d1;
        udma_build_1d(d0, d1,   gj->gate_qs + (size_t)r_cur * q_stride,     slot_buf[0] + 0u,           take_cur * q_stride,     ctrl_flags);
        udma_build_1d(d1, d2,   gj->gate_sc + (size_t)r_cur * n_col_groups, slot_buf[0] + 48u * 1024u,  take_cur * sc_row_bytes, ctrl_flags);
        udma_build_1d(d2, d3,   gj->up_qs   + (size_t)r_cur * q_stride,     slot_buf[0] + 64u * 1024u,  take_cur * q_stride,     ctrl_flags);
        udma_build_1d(d3, NULL, gj->up_sc   + (size_t)r_cur * n_col_groups, slot_buf[0] + 112u * 1024u, take_cur * sc_row_bytes, ctrl_flags);
        udma_desc_clean_nosync(d0); udma_desc_clean_nosync(d1); udma_desc_clean_nosync(d2); udma_desc_clean_nosync(d3);
        udma_desc_sync();
        udma_start(d0);
    }

    while (r_cur < r1) {
        uint32_t r_next = r_cur + take_cur;
        uint32_t take_next = 0u;
        uint32_t nxt = cur ^ 1u;
        if (r_next < r1) {
            take_next = (r1 - r_next) < sub_rows ? (r1 - r_next) : sub_rows;
            udma_desc_1d_t *d0 = &desc_bank[nxt][0].d1;
            udma_desc_1d_t *d1 = &desc_bank[nxt][1].d1;
            udma_desc_1d_t *d2 = &desc_bank[nxt][2].d1;
            udma_desc_1d_t *d3 = &desc_bank[nxt][3].d1;
            udma_build_1d(d0, d1,   gj->gate_qs + (size_t)r_next * q_stride,     slot_buf[nxt] + 0u,           take_next * q_stride,     ctrl_flags);
            udma_build_1d(d1, d2,   gj->gate_sc + (size_t)r_next * n_col_groups, slot_buf[nxt] + 48u * 1024u,  take_next * sc_row_bytes, ctrl_flags);
            udma_build_1d(d2, d3,   gj->up_qs   + (size_t)r_next * q_stride,     slot_buf[nxt] + 64u * 1024u,  take_next * q_stride,     ctrl_flags);
            udma_build_1d(d3, NULL, gj->up_sc   + (size_t)r_next * n_col_groups, slot_buf[nxt] + 112u * 1024u, take_next * sc_row_bytes, ctrl_flags);
            udma_desc_clean_nosync(d0); udma_desc_clean_nosync(d1); udma_desc_clean_nosync(d2); udma_desc_clean_nosync(d3);
            udma_desc_sync();
        }

        uint32_t dm_raw = 0u;
        int rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
        dm_st |= dm_raw;
        if (rc != UDMA_OK) {
            sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
            __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
            run_q4_gemv_glu_quant_range(gj, (r_cur & ~(unit_rows - 1u)) >> 5, g1, unit_g, tid);
            break;
        }

        if (take_next > 0u) {
            udma_start(&desc_bank[nxt][0].d1);
        }

        uint32_t acc_off = r_cur & (unit_rows - 1u);
        run_q4_gemv_subblock_vtcm(
            slot_buf[cur] + 0u, (const uint16_t *)(slot_buf[cur] + 48u * 1024u),
            g128 + acc_off, take_cur, cols, v_tail_mask
        );
        run_q4_gemv_subblock_vtcm(
            slot_buf[cur] + 64u * 1024u, (const uint16_t *)(slot_buf[cur] + 112u * 1024u),
            u128 + acc_off, take_cur, cols, v_tail_mask
        );
        if (acc_off + take_cur == unit_rows) {
            hvx_glu_fwht_quant_store_block(
                g128, u128, (r_cur + take_cur - unit_rows) >> 5, unit_g,
                gj->is_silu, gj->dst_dtype, gj->dst_had_log2, &gj->dst
            );
        }

        r_cur = r_next;
        take_cur = take_next;
        cur = nxt;
    }

    if (tid == 0u) hvx_glu_pad_dst_tail(n_row_groups, gj->dst_dtype, &gj->dst);
    __atomic_fetch_or(&g_ctx.glu_job.udma_status, dm_st, __ATOMIC_RELAXED);
    __atomic_fetch_or(&g_ctx.glu_job.udma_flags, sw_flags, __ATOMIC_RELAXED);
}

static void run_q4_gemv_fallback_range(
    const gemv_job_t *job, uint32_t r_start, uint32_t r_end,
    HVX_Vector v_tail_mask, uint64_t *sc_pad64
) {
    if (r_start >= r_end) return;
    uint32_t rows = job->rows;
    uint32_t cols = job->cols;
    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1;
    uint32_t rem_hvx = (cols >> 8) & 7u;

    uint32_t r_fast_end = r_end;
    if (rem_hvx > 0u) {
        uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
        uint32_t limit = (rows > tail_safe) ? (rows - tail_safe) : 0u;
        if (r_fast_end > limit) r_fast_end = (limit > r_start) ? limit : r_start;
    }
    if (r_fast_end > r_start) {
        run_q4_gemv_subblock(
            job->qs_all + (size_t)r_start * q_stride,
            job->sc_all + (size_t)r_start * n_groups,
            job->out + r_start,
            r_fast_end - r_start, cols, 1u, v_tail_mask, sc_pad64
        );
    }
    if (r_end > r_fast_end) {
        run_q4_gemv_subblock(
            job->qs_all + (size_t)r_fast_end * q_stride,
            job->sc_all + (size_t)r_fast_end * n_groups,
            job->out + r_fast_end,
            r_end - r_fast_end, cols, 0u, v_tail_mask, sc_pad64
        );
    }
}

static void run_q4_gemv_fallback_top2(
    const gemv_job_t *job, uint32_t r_start, uint32_t r_end,
    HVX_Vector v_tail_mask, uint64_t *sc_pad64,
    aegon_top2_t *st, float *tile_out
) {
    if (r_start >= r_end) return;
    uint32_t rows = job->rows;
    uint32_t cols = job->cols;
    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1;
    uint32_t rem_hvx = (cols >> 8) & 7u;

    uint32_t r_fast_end = r_end;
    if (rem_hvx > 0u) {
        uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
        uint32_t limit = (rows > tail_safe) ? (rows - tail_safe) : 0u;
        if (r_fast_end > limit) r_fast_end = (limit > r_start) ? limit : r_start;
    }

    for (uint32_t r_cur = r_start; r_cur < r_fast_end; ) {
        uint32_t take = r_fast_end - r_cur;
        if (take > AEGON_TOP2_TILE_ROWS) take = AEGON_TOP2_TILE_ROWS;
        run_q4_gemv_subblock(
            job->qs_all + (size_t)r_cur * q_stride,
            job->sc_all + (size_t)r_cur * n_groups,
            tile_out, take, cols, 1u, v_tail_mask, sc_pad64
        );
        aegon_top2_update_slice(st, tile_out, r_cur, take);
        r_cur += take;
    }
    for (uint32_t r_cur = r_fast_end; r_cur < r_end; ) {
        uint32_t take = r_end - r_cur;
        if (take > AEGON_TOP2_TILE_ROWS) take = AEGON_TOP2_TILE_ROWS;
        run_q4_gemv_subblock(
            job->qs_all + (size_t)r_cur * q_stride,
            job->sc_all + (size_t)r_cur * n_groups,
            tile_out, take, cols, 0u, v_tail_mask, sc_pad64
        );
        aegon_top2_update_slice(st, tile_out, r_cur, take);
        r_cur += take;
    }
}

__attribute__((noinline))
static void run_q4_gemv_udma_slice(uint32_t tid) {
    const gemv_job_t *job = &g_ctx.job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = job->rows;
    uint32_t cols = job->cols;
    uint32_t chunk = (rows + nt - 1u) / nt;
    uint32_t r0 = tid * chunk;
    uint32_t r1 = r0 + chunk;
    if (r0 >= rows) return;
    if (r1 > rows) r1 = rows;

    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups * 2u;

    uint32_t max_q_rows = (96u * 1024u) / q_stride;
    uint32_t max_s_rows = (31u * 1024u) / sc_row_bytes;
    _Static_assert(96u * 1024u + 31u * 1024u + 1024u <= UDMA_SLOT_BYTES, "Q4 UDMA VTCM slot partition plus 1024B scale tail exceeds UDMA_SLOT_BYTES");
    uint32_t tile_rows = max_q_rows < max_s_rows ? max_q_rows : max_s_rows;
    uint32_t default_cap = (cols == 256u) ? 512u
        : (cols == 512u) ? 256u
        : (cols == 1024u) ? 128u
        : (cols == 2048u) ? 96u
        : UDMA_DEFAULT_TILE_CAP;
    uint32_t tile_cap = (job->udma_tile_cap && job->udma_tile_cap != UDMA_DEFAULT_TILE_CAP)
        ? job->udma_tile_cap
        : default_cap;
    if (tile_rows > tile_cap) tile_rows = tile_cap;
    if (job->top2_mode != 0u && tile_rows > AEGON_TOP2_TILE_ROWS) tile_rows = AEGON_TOP2_TILE_ROWS;
    if (job->has_out_scale != 0u && tile_rows >= 32u) tile_rows &= ~31u;
    else tile_rows &= ~1u;

    if (__atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) != 0u
        || g_ctx.vtcm_bytes < UDMA_VTCM_MIN_BYTES
        || job->row_stride != 0u
        || (cols & 255u) != 0u
        || tile_rows < 2u) {
        __atomic_fetch_or(&g_ctx.job.udma_flags, UDMA_STAT_FLAG_FALLBACK, __ATOMIC_RELAXED);
        run_q4_gemv_slice(tid);
        return;
    }

    uint32_t rem_hvx = (cols >> 8) & 7u;
    uint32_t rem_u64 = rem_hvx << 1;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_tail_mask = v_zero;
    if (rem_hvx > 0u) {
        *(HVX_Vector *)sc_pad64 = v_zero;
        for (uint32_t k = 0; k < rem_u64; k++) sc_pad64[k] = ~0ULL;
        v_tail_mask = *(const HVX_Vector *)sc_pad64;
    }

    uint8_t *slot_buf[2];
    slot_buf[0] = g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES;
    slot_buf[1] = slot_buf[0] + UDMA_SLOT_BYTES;
    udma_desc_slot_t *desc_bank[2];
    desc_bank[0] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 0u;
    desc_bank[1] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 4u;

    uint32_t ctrl_flags = udma_mode_ctrl_flags(job->udma_mode);
    uint32_t dm_st = 0u;
    uint32_t sw_flags = UDMA_STAT_FLAG_USED;

    uint32_t cur = 0u;
    uint32_t r_cur = r0;
    uint32_t take_cur = (r1 - r_cur) < tile_rows ? (r1 - r_cur) : tile_rows;
    {
        udma_desc_1d_t *dq = &desc_bank[0][0].d1;
        udma_desc_1d_t *ds = &desc_bank[0][1].d1;
        udma_build_1d(dq, ds,   job->qs_all + (size_t)r_cur * q_stride, slot_buf[0] + 0u,          take_cur * q_stride,     ctrl_flags);
        udma_build_1d(ds, NULL, job->sc_all + (size_t)r_cur * n_groups, slot_buf[0] + 96u * 1024u, take_cur * sc_row_bytes, ctrl_flags);
        udma_desc_clean_nosync(dq);
        udma_desc_clean_nosync(ds);
        udma_desc_sync();
        udma_start(dq);
    }

    while (r_cur < r1) {
        uint32_t r_next = r_cur + take_cur;
        uint32_t take_next = 0u;
        uint32_t nxt = cur ^ 1u;
        if (r_next < r1) {
            take_next = (r1 - r_next) < tile_rows ? (r1 - r_next) : tile_rows;
            udma_desc_1d_t *dq = &desc_bank[nxt][0].d1;
            udma_desc_1d_t *ds = &desc_bank[nxt][1].d1;
            udma_build_1d(dq, ds,   job->qs_all + (size_t)r_next * q_stride, slot_buf[nxt] + 0u,          take_next * q_stride,     ctrl_flags);
            udma_build_1d(ds, NULL, job->sc_all + (size_t)r_next * n_groups, slot_buf[nxt] + 96u * 1024u, take_next * sc_row_bytes, ctrl_flags);
            udma_desc_clean_nosync(dq);
            udma_desc_clean_nosync(ds);
            udma_desc_sync();
        }

        uint32_t dm_raw = 0u;
        int rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
        dm_st |= dm_raw;
        if (rc != UDMA_OK) {
            sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
            __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
            if (job->top2_mode != 0u) {
                run_q4_gemv_fallback_top2(job, r_cur, r1, v_tail_mask, sc_pad64, &g_ctx.thr_top2[tid][0], g_top2_tile_out[tid]);
            } else {
                run_q4_gemv_fallback_range(job, r_cur, r1, v_tail_mask, sc_pad64);
                if (job->has_out_scale != 0u) {
                    hvx_vec_scale_inplace(job->out + r_cur, job->out_scale, r1 - r_cur);
                }
            }
            break;
        }

        if (take_next > 0u) {
            udma_start(&desc_bank[nxt][0].d1);
        }

        const uint8_t *qs_tile = slot_buf[cur];
        const uint16_t *sc_tile = (const uint16_t *)(slot_buf[cur] + 96u * 1024u);
        if (job->top2_mode != 0u) {
            float *tile_out = g_top2_tile_out[tid];
            run_q4_gemv_subblock_vtcm(qs_tile, sc_tile, tile_out, take_cur, cols, v_tail_mask);
            aegon_top2_update_slice(&g_ctx.thr_top2[tid][0], tile_out, r_cur, take_cur);
        } else {
            run_q4_gemv_subblock_vtcm(qs_tile, sc_tile, job->out + r_cur, take_cur, cols, v_tail_mask);
            if (job->has_out_scale != 0u) {
                hvx_vec_scale_inplace(job->out + r_cur, job->out_scale, take_cur);
            }
        }

        r_cur = r_next;
        take_cur = take_next;
        cur = nxt;
    }
    __atomic_fetch_or(&g_ctx.job.udma_status, dm_st, __ATOMIC_RELAXED);
    __atomic_fetch_or(&g_ctx.job.udma_flags, sw_flags, __ATOMIC_RELAXED);
}
