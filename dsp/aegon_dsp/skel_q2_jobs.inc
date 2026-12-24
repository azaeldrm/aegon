// Q2_G32 worker jobs.
// Part of aegon_dsp_skel.c, included there in order.

// Pure-HVX quantizer for Q2_G32 quarter-packed format (0.5*scale f16 + 3*sum_x i32) with optional in-register FWHT.
// Never mutates `x` (safe for async MoE hits + finish paths that both read g_q4_mixed_in!).
static void quantize_act_q2g32_had(
    const float *x, uint32_t cols, uint32_t had_log2,
    int8_t *xq0, int8_t *xq1, int8_t *xq2, int8_t *xq3,
    uint16_t *x_sc_hf, int32_t *x_sum_x3
) {
    uint32_t n_groups = cols >> 5;
    uint32_t n_g16 = n_groups >> 4;
    uint32_t x_al = (((uintptr_t)x) & 127u) == 0u;
    HVX_Vector *vq0 = (HVX_Vector *)xq0;
    HVX_Vector *vq1 = (HVX_Vector *)xq1;
    HVX_Vector *vq2 = (HVX_Vector *)xq2;
    HVX_Vector *vq3 = (HVX_Vector *)xq3;
    HVX_Vector v_zero = Q6_V_vzero();

    for (uint32_t g16 = 0; g16 < n_g16; g16++) {
        uint32_t g_base = g16 << 4;
        HVX_Vector acc0 = v_zero, acc1 = v_zero, acc2 = v_zero, acc3 = v_zero;
        for (uint32_t q4 = 0; q4 < 16u; q4 += 4u) {
            uint32_t g0 = g_base + q4;
            HVX_Vector v[4];
            for (uint32_t j = 0; j < 4u; j++) {
                const float *p = x + ((g0 + j) << 5);
                v[j] = x_al ? *(const HVX_Vector *)p : hvx_load_unaligned(p);
            }
            hvx_fwht_apply4(&v[0], &v[1], &v[2], &v[3], had_log2);
            for (uint32_t j = 0; j < 4u; j++) {
                uint32_t g = g0 + j;
                HVX_Vector vb = hvx_quant_group32_q2_vec(v[j], &x_sc_hf[g], &x_sum_x3[g]);
                acc0 = Q6_V_valign_VVR(vb, acc0, 8);
                acc1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 8), acc1, 8);
                acc2 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc2, 8);
                acc3 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 24), acc3, 8);
            }
        }
        vq0[g16] = acc0;
        vq1[g16] = acc1;
        vq2[g16] = acc2;
        vq3[g16] = acc3;
    }

    uint32_t pad_end = (n_groups + 63u) & ~63u;
    for (uint32_t g = n_groups; g < pad_end; g++) {
        x_sc_hf[g] = 0;
        x_sum_x3[g] = 0;
    }
}

static inline void quantize_act_q2g32(
    const float *x, uint32_t cols,
    int8_t *xq0, int8_t *xq1, int8_t *xq2, int8_t *xq3,
    uint16_t *x_sc_hf, int32_t *x_sum_x3
) {
    quantize_act_q2g32_had(x, cols, 0u, xq0, xq1, xq2, xq3, x_sc_hf, x_sum_x3);
}

// Fast-path always_inline Q2_G32 row accumulator (returns unreduced QF32 acc for 2-row reduction!).
// Uses Deal-Then-Add hvx_deal_add_w and masked unaligned scale tail (ZERO sc_pad64 copy, ZERO memmove@plt!).
static __attribute__((always_inline)) inline HVX_Vector hvx_q2g32_dot_row_fast_acc(
    const HVX_Vector * __restrict qv, const uint16_t * __restrict sc_row, uint32_t n_hvx,
    const HVX_Vector * __restrict xq0, const HVX_Vector * __restrict xq1,
    const HVX_Vector * __restrict xq2, const HVX_Vector * __restrict xq3,
    const HVX_Vector * __restrict x_sc_hf_v, const HVX_Vector * __restrict x_sum_x3_v,
    HVX_Vector v_03, HVX_Vector v_zero, HVX_Vector v_tail_mask
) {
    uint32_t n_sb = n_hvx >> 2;
    uint32_t rem = n_hvx & 3u;
    HVX_Vector acc = v_zero;

    for (uint32_t sb = 0; sb < n_sb; sb++) {
        uint32_t b = sb << 2;
        HVX_Vector d0 = hvx_q2_dot16(qv[b + 0u], xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03);
        HVX_Vector d1 = hvx_q2_dot16(qv[b + 1u], xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03);
        HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
        dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x3_v[sb * 2u + 0u]);

        HVX_Vector d2 = hvx_q2_dot16(qv[b + 2u], xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03);
        HVX_Vector d3 = hvx_q2_dot16(qv[b + 3u], xq0[b + 3u], xq1[b + 3u], xq2[b + 3u], xq3[b + 3u], v_03);
        HVX_Vector dots_hi = hvx_deal_add_w(d3, d2);
        dots_hi = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_hi, dots_hi), x_sum_x3_v[sb * 2u + 1u]);

        HVX_VectorPair eo = Q6_W_vdeal_VVR(dots_hi, dots_lo, -4);
        HVX_Vector w_sc_hf = hvx_load_unaligned(sc_row + (sb << 6));
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, x_sc_hf_v[sb]);
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }

    if (rem > 0u) {
        uint32_t b = n_sb << 2;
        HVX_Vector d0 = hvx_q2_dot16(qv[b + 0u], xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03);
        HVX_Vector d1 = (rem >= 2u) ? hvx_q2_dot16(qv[b + 1u], xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03) : v_zero;
        HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
        dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x3_v[n_sb * 2u + 0u]);

        HVX_Vector dots_hi = v_zero;
        if (rem >= 3u) {
            HVX_Vector d2 = hvx_q2_dot16(qv[b + 2u], xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03);
            dots_hi = hvx_deal_add_w(v_zero, d2);
            dots_hi = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_hi, dots_hi), x_sum_x3_v[n_sb * 2u + 1u]);
        }

        HVX_Vector w_sc_hf = Q6_V_vand_VV(hvx_load_unaligned(sc_row + (n_sb << 6)), v_tail_mask);
        HVX_VectorPair eo = Q6_W_vdeal_VVR(dots_hi, dots_lo, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, x_sc_hf_v[n_sb]);
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
    return acc;
}

// Boundary-safe Q2_G32 row dot product for the final 1..2 rows when rem > 0.
// Unrolled 32B scalar copies prevent LLVM LoopIdiomRecognize from emitting memmove@plt!
__attribute__((noinline))
static float hvx_q2g32_dot_row_safe(
    const HVX_Vector * __restrict qv, const uint16_t * __restrict sc_row, uint32_t n_hvx,
    const HVX_Vector * __restrict xq0, const HVX_Vector * __restrict xq1,
    const HVX_Vector * __restrict xq2, const HVX_Vector * __restrict xq3,
    const HVX_Vector * __restrict x_sc_hf_v, const HVX_Vector * __restrict x_sum_x3_v,
    HVX_Vector v_03, HVX_Vector v_zero, uint64_t * __restrict sc_pad64
) {
    uint32_t n_sb = n_hvx >> 2;
    uint32_t rem = n_hvx & 3u;
    HVX_Vector acc = v_zero;

    for (uint32_t sb = 0; sb < n_sb; sb++) {
        uint32_t b = sb << 2;
        HVX_Vector d0 = hvx_q2_dot16(qv[b + 0u], xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03);
        HVX_Vector d1 = hvx_q2_dot16(qv[b + 1u], xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03);
        HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
        dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x3_v[sb * 2u + 0u]);

        HVX_Vector d2 = hvx_q2_dot16(qv[b + 2u], xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03);
        HVX_Vector d3 = hvx_q2_dot16(qv[b + 3u], xq0[b + 3u], xq1[b + 3u], xq2[b + 3u], xq3[b + 3u], v_03);
        HVX_Vector dots_hi = hvx_deal_add_w(d3, d2);
        dots_hi = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_hi, dots_hi), x_sum_x3_v[sb * 2u + 1u]);

        HVX_VectorPair eo = Q6_W_vdeal_VVR(dots_hi, dots_lo, -4);
        HVX_Vector w_sc_hf = hvx_load_unaligned(sc_row + (sb << 6));
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, x_sc_hf_v[sb]);
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }

    if (rem > 0u) {
        uint32_t b = n_sb << 2;
        HVX_Vector d0 = hvx_q2_dot16(qv[b + 0u], xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03);
        HVX_Vector d1 = (rem >= 2u) ? hvx_q2_dot16(qv[b + 1u], xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03) : v_zero;
        HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
        dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x3_v[n_sb * 2u + 0u]);

        HVX_Vector dots_hi = v_zero;
        if (rem >= 3u) {
            HVX_Vector d2 = hvx_q2_dot16(qv[b + 2u], xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03);
            dots_hi = hvx_deal_add_w(v_zero, d2);
            dots_hi = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_hi, dots_hi), x_sum_x3_v[n_sb * 2u + 1u]);
        }

        *(HVX_Vector *)sc_pad64 = v_zero;
        const uint64_t * __restrict s_tail64 = (const uint64_t *)(sc_row + (n_sb << 6));
        sc_pad64[0] = s_tail64[0]; sc_pad64[1] = s_tail64[1];
        sc_pad64[2] = s_tail64[2]; sc_pad64[3] = s_tail64[3];
        if (rem >= 2u) {
            sc_pad64[4] = s_tail64[4]; sc_pad64[5] = s_tail64[5];
            sc_pad64[6] = s_tail64[6]; sc_pad64[7] = s_tail64[7];
        }
        if (rem >= 3u) {
            sc_pad64[8]  = s_tail64[8];  sc_pad64[9]  = s_tail64[9];
            sc_pad64[10] = s_tail64[10]; sc_pad64[11] = s_tail64[11];
        }
        HVX_Vector w_sc_hf = *(const HVX_Vector *)sc_pad64;
        HVX_VectorPair eo = Q6_W_vdeal_VVR(dots_hi, dots_lo, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, x_sc_hf_v[n_sb]);
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
    return hvx_reduce_qf32_scalar(acc);
}

// Helper: execute a row range [r0..r1) of Q2_G32 GEMV via l2fetch.
// Shared by run_q2_g32_gemv_slice and the Q2_G32 UDMA fallback path.
static void run_q2_g32_gemv_range(const q2_g32_job_t *jb, uint32_t r0, uint32_t r1, uint32_t tid) {
    if (r0 >= r1) return;
    uint32_t rows = jb->rows;
    uint32_t cols = jb->cols;

    uint32_t q_stride = cols >> 2;
    uint32_t n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups * 2u;
    uint32_t n_hvx = cols >> 9;
    uint32_t rem = n_hvx & 3u;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];

    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_tail_mask = v_zero;
    if (rem > 0u) {
        *(HVX_Vector *)sc_pad64 = v_zero;
        for (uint32_t k = 0; k < (rem << 2); k++) sc_pad64[k] = ~0ULL;
        v_tail_mask = *(const HVX_Vector *)sc_pad64;
    }

    uint32_t r1_fast = r1;
    if (rem > 0u) {
        uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
        uint32_t limit = (rows > tail_safe) ? (rows - tail_safe) : 0u;
        if (r1_fast > limit) r1_fast = (limit > r0) ? limit : r0;
    }

    const HVX_Vector *xq0 = (const HVX_Vector *)g_x_q2g[0];
    const HVX_Vector *xq1 = (const HVX_Vector *)g_x_q2g[1];
    const HVX_Vector *xq2 = (const HVX_Vector *)g_x_q2g[2];
    const HVX_Vector *xq3 = (const HVX_Vector *)g_x_q2g[3];
    const HVX_Vector *x_sc_hf_v = (const HVX_Vector *)g_x_q2g_sc_hf;
    const HVX_Vector *x_sum_x3_v = (const HVX_Vector *)g_x_q2g_sum_x3;

    // Warmup L2 prefetch for first 16 rows (qs + sc)
    uint32_t warm = (r1 - r0) < 16u ? (r1 - r0) : 16u;
    l2fetch_1d(jb->qs_all + (size_t)r0 * q_stride, warm * q_stride);
    l2fetch_1d(jb->sc_all + (size_t)r0 * n_groups, warm * sc_row_bytes);

    uint32_t r = r0;
    for (; r + 1u < r1_fast; r += 2u) {
        if (((r - r0) & 15u) == 0u && r + 16u < r1) {
            uint32_t pf = (r1 - (r + 16u)) < 16u ? (r1 - (r + 16u)) : 16u;
            l2fetch_1d(jb->qs_all + (size_t)(r + 16u) * q_stride, pf * q_stride);
            l2fetch_1d(jb->sc_all + (size_t)(r + 16u) * n_groups, pf * sc_row_bytes);
        }
        HVX_Vector a0 = hvx_q2g32_dot_row_fast_acc(
            (const HVX_Vector *)(jb->qs_all + (size_t)(r + 0u) * q_stride),
            jb->sc_all + (size_t)(r + 0u) * n_groups,
            n_hvx, xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x3_v, v_03, v_zero, v_tail_mask
        );
        HVX_Vector a1 = hvx_q2g32_dot_row_fast_acc(
            (const HVX_Vector *)(jb->qs_all + (size_t)(r + 1u) * q_stride),
            jb->sc_all + (size_t)(r + 1u) * n_groups,
            n_hvx, xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x3_v, v_03, v_zero, v_tail_mask
        );
        hvx_reduce2_qf32_store(a0, a1, &jb->out[r + 0u], &jb->out[r + 1u]);
    }
    if (r < r1_fast) {
        HVX_Vector a0 = hvx_q2g32_dot_row_fast_acc(
            (const HVX_Vector *)(jb->qs_all + (size_t)r * q_stride),
            jb->sc_all + (size_t)r * n_groups,
            n_hvx, xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x3_v, v_03, v_zero, v_tail_mask
        );
        jb->out[r] = hvx_reduce_qf32_scalar(a0);
        r++;
    }
    for (; r < r1; r++) {
        jb->out[r] = hvx_q2g32_dot_row_safe(
            (const HVX_Vector *)(jb->qs_all + (size_t)r * q_stride),
            jb->sc_all + (size_t)r * n_groups,
            n_hvx, xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x3_v, v_03, v_zero, sc_pad64
        );
    }
}

// 4-HVX Symmetric 2.5 bpw Q2_G32 GEMV (2-row interleaved, Deal-Then-Add, scale prefetch, ZERO memmove@plt!)
__attribute__((noinline))
static void run_q2_g32_gemv_slice(uint32_t tid) {
    const q2_g32_job_t *jb = &g_ctx.q2g_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = jb->rows;
    uint32_t chunk = (rows + nt - 1u) / nt;
    uint32_t r0 = tid * chunk;
    uint32_t r1 = r0 + chunk;
    if (r0 >= rows) return;
    if (r1 > rows) r1 = rows;
    run_q2_g32_gemv_range(jb, r0, r1, tid);
}

// Dedicated VTCM no-l2fetch Q2_G32 tile compute leaf (ZERO l2fetch, ZERO HVX spills!).
// Caller guarantees qs_sub is 128B-aligned in VTCM and sc_sub has >= 256B safe tail padding in VTCM.
__attribute__((noinline))
static void run_q2_g32_gemv_subblock_vtcm(
    const uint8_t * __restrict qs_sub, const uint16_t * __restrict sc_sub,
    float * __restrict out_sub, uint32_t n_rows, uint32_t cols, HVX_Vector v_tail_mask
) {
    uint32_t q_stride = cols >> 2;
    uint32_t n_groups = cols >> 5;
    uint32_t n_hvx    = cols >> 9;

    const HVX_Vector *xq0       = (const HVX_Vector *)g_x_q2g[0];
    const HVX_Vector *xq1       = (const HVX_Vector *)g_x_q2g[1];
    const HVX_Vector *xq2       = (const HVX_Vector *)g_x_q2g[2];
    const HVX_Vector *xq3       = (const HVX_Vector *)g_x_q2g[3];
    const HVX_Vector *x_sc_hf_v = (const HVX_Vector *)g_x_q2g_sc_hf;
    const HVX_Vector *x_sum_x3_v = (const HVX_Vector *)g_x_q2g_sum_x3;
    HVX_Vector v_03   = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t r = 0u;
    for (; r + 1u < n_rows; r += 2u) {
#ifdef __hexagon__
        __asm__ volatile("" : "+r"(xq0), "+r"(xq1), "+r"(xq2), "+r"(xq3), "+r"(x_sc_hf_v), "+r"(x_sum_x3_v));
#endif
        HVX_Vector a0 = hvx_q2g32_dot_row_fast_acc(
            (const HVX_Vector *)(qs_sub + (size_t)(r + 0u) * q_stride),
            sc_sub + (size_t)(r + 0u) * n_groups,
            n_hvx, xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x3_v, v_03, v_zero, v_tail_mask
        );
        HVX_Vector a1 = hvx_q2g32_dot_row_fast_acc(
            (const HVX_Vector *)(qs_sub + (size_t)(r + 1u) * q_stride),
            sc_sub + (size_t)(r + 1u) * n_groups,
            n_hvx, xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x3_v, v_03, v_zero, v_tail_mask
        );
        hvx_reduce2_qf32_store(a0, a1, &out_sub[r + 0u], &out_sub[r + 1u]);
    }
    if (r < n_rows) {
        HVX_Vector a0 = hvx_q2g32_dot_row_fast_acc(
            (const HVX_Vector *)(qs_sub + (size_t)r * q_stride),
            sc_sub + (size_t)r * n_groups,
            n_hvx, xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x3_v, v_03, v_zero, v_tail_mask
        );
        out_sub[r] = hvx_reduce_qf32_scalar(a0);
    }
}

// Hardware User DMA double-buffered LPDDR5X -> 8 MB VTCM Q2_G32 GEMV!
// Per-thread 128 KB ping-pong slot layout:
//   [0  ..  96 KB) : qs (128B aligned)
//   [96 .. 128 KB) : sc (128B aligned, >= 1024 B safe tail padding in VTCM)
__attribute__((noinline))
static void run_q2_g32_gemv_udma_slice(uint32_t tid) {
    const q2_g32_job_t *jb = &g_ctx.q2g_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = jb->rows;
    uint32_t cols = jb->cols;
    uint32_t chunk = (rows + nt - 1u) / nt;
    uint32_t r0 = tid * chunk;
    uint32_t r1 = r0 + chunk;
    if (r0 >= rows) return;
    if (r1 > rows) r1 = rows;

    uint32_t q_stride     = cols >> 2;
    uint32_t n_groups     = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1;

    uint32_t max_q_rows = (96u * 1024u) / q_stride;
    uint32_t max_s_rows = (31u * 1024u) / sc_row_bytes; // leaves >= 1024B safe tail padding
    _Static_assert(96u * 1024u + 31u * 1024u + 1024u <= UDMA_SLOT_BYTES, "Q2 UDMA VTCM slot partition plus 1024B scale tail exceeds UDMA_SLOT_BYTES");
    uint32_t tile_rows  = max_q_rows < max_s_rows ? max_q_rows : max_s_rows;
    uint32_t tile_cap   = jb->udma_tile_cap ? jb->udma_tile_cap : UDMA_DEFAULT_TILE_CAP;
    if (tile_rows > tile_cap) tile_rows = tile_cap;
    tile_rows &= ~1u;

    if (__atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) != 0u
        || g_ctx.vtcm_bytes < UDMA_VTCM_MIN_BYTES
        || (cols & 511u) != 0u
        || tile_rows < 2u) {
        __atomic_fetch_or(&g_ctx.q2g_job.udma_flags, UDMA_STAT_FLAG_FALLBACK, __ATOMIC_RELAXED);
        run_q2_g32_gemv_range(jb, r0, r1, tid);
        return;
    }

    uint32_t n_hvx = cols >> 9;
    uint32_t rem = n_hvx & 3u;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_tail_mask = v_zero;
    if (rem > 0u) {
        *(HVX_Vector *)sc_pad64 = v_zero;
        for (uint32_t k = 0; k < (rem << 2); k++) sc_pad64[k] = ~0ULL;
        v_tail_mask = *(const HVX_Vector *)sc_pad64;
    }

    uint8_t *slot_buf[2];
    slot_buf[0] = g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES;
    slot_buf[1] = slot_buf[0] + UDMA_SLOT_BYTES;
    udma_desc_slot_t *desc_bank[2];
    desc_bank[0] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 0u;
    desc_bank[1] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 4u;

    uint32_t ctrl_flags = udma_mode_ctrl_flags(jb->udma_mode);
    uint32_t dm_st = 0u;
    uint32_t sw_flags = UDMA_STAT_FLAG_USED;

    uint32_t cur = 0u;
    uint32_t r_cur = r0;
    uint32_t take_cur = (r1 - r_cur) < tile_rows ? (r1 - r_cur) : tile_rows;
    {
        udma_desc_1d_t *dq = &desc_bank[0][0].d1;
        udma_desc_1d_t *ds = &desc_bank[0][1].d1;
        udma_build_1d(dq, ds,   jb->qs_all + (size_t)r_cur * q_stride, slot_buf[0] + 0u,          take_cur * q_stride,     ctrl_flags);
        udma_build_1d(ds, NULL, jb->sc_all + (size_t)r_cur * n_groups, slot_buf[0] + 96u * 1024u, take_cur * sc_row_bytes, ctrl_flags);
        udma_desc_publish(dq);
        udma_desc_publish(ds);
        udma_start(dq);
    }

    while (r_cur < r1) {
        uint32_t dm_raw = 0u;
        int rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
        dm_st |= dm_raw;
        if (rc != UDMA_OK) {
            sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
            __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
            run_q2_g32_gemv_range(jb, r_cur, r1, tid);
            break;
        }

        uint32_t r_next = r_cur + take_cur;
        uint32_t take_next = 0u;
        uint32_t nxt = cur ^ 1u;
        if (r_next < r1) {
            take_next = (r1 - r_next) < tile_rows ? (r1 - r_next) : tile_rows;
            udma_desc_1d_t *dq = &desc_bank[nxt][0].d1;
            udma_desc_1d_t *ds = &desc_bank[nxt][1].d1;
            udma_build_1d(dq, ds,   jb->qs_all + (size_t)r_next * q_stride, slot_buf[nxt] + 0u,          take_next * q_stride,     ctrl_flags);
            udma_build_1d(ds, NULL, jb->sc_all + (size_t)r_next * n_groups, slot_buf[nxt] + 96u * 1024u, take_next * sc_row_bytes, ctrl_flags);
            udma_desc_publish(dq);
            udma_desc_publish(ds);
            udma_start(dq);
        }

        run_q2_g32_gemv_subblock_vtcm(
            slot_buf[cur],
            (const uint16_t *)(slot_buf[cur] + 96u * 1024u),
            jb->out + r_cur,
            take_cur, cols, v_tail_mask
        );

        r_cur = r_next;
        take_cur = take_next;
        cur = nxt;
    }

    __atomic_fetch_or(&g_ctx.q2g_job.udma_status, dm_st, __ATOMIC_RELAXED);
    __atomic_fetch_or(&g_ctx.q2g_job.udma_flags, sw_flags, __ATOMIC_RELAXED);
}

// 4-HVX Pure-HVX `.aegon` Q2_G32 MoE Experts (sequential gate->up->down, 2-row interleaved,
// cross-handoff l2fetch, pure-HVX SiLU + quantize, ZERO memmove@plt, ZERO stack bloat!)
__attribute__((noinline))
static void run_q2g32_experts_slice(uint32_t tid) {
    const q2k_experts_job_t *ej = &g_ctx.q2k_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t top_k = ej->top_k;
    uint32_t hs = ej->hs;
    uint32_t inter = ej->inter;

    uint32_t g_q_stride = hs >> 2;
    uint32_t g_n_groups = hs >> 5;
    uint32_t g_sc_row_bytes = g_n_groups * 2u;
    uint32_t g_n_hvx = hs >> 9;
    uint32_t g_rem = g_n_hvx & 3u;
    uint32_t g_sc_off = ((inter * g_q_stride) + 127u) & ~127u;

    uint32_t d_q_stride = inter >> 2;
    uint32_t d_n_groups = inter >> 5;
    uint32_t d_sc_row_bytes = d_n_groups * 2u;
    uint32_t d_n_hvx = inter >> 9;
    uint32_t d_sc_off = ((hs * d_q_stride) + 127u) & ~127u;
    uint32_t d_rem = d_n_hvx & 3u;

    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_zero = Q6_V_vzero();
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    HVX_Vector v_g_mask = v_zero;
    if (g_rem > 0u) {
        *(HVX_Vector *)sc_pad64 = v_zero;
        for (uint32_t j = 0; j < (g_rem << 2); j++) sc_pad64[j] = ~0ULL;
        v_g_mask = *(const HVX_Vector *)sc_pad64;
    }
    uint32_t g_r1_fast = inter;
    if (g_rem > 0u) {
        uint32_t tail_safe = (256u + g_sc_row_bytes - 1u) / g_sc_row_bytes;
        g_r1_fast = (inter > tail_safe) ? (inter - tail_safe) : 0u;
    }

    HVX_Vector v_d_mask = v_zero;
    if (d_rem > 0u) {
        *(HVX_Vector *)sc_pad64 = v_zero;
        for (uint32_t j = 0; j < (d_rem << 2); j++) sc_pad64[j] = ~0ULL;
        v_d_mask = *(const HVX_Vector *)sc_pad64;
    }
    uint32_t d_r1_fast = hs;
    if (d_rem > 0u) {
        uint32_t tail_safe = (256u + d_sc_row_bytes - 1u) / d_sc_row_bytes;
        d_r1_fast = (hs > tail_safe) ? (hs - tail_safe) : 0u;
    }

    const HVX_Vector *gx0 = (const HVX_Vector *)g_x_q2g[0];
    const HVX_Vector *gx1 = (const HVX_Vector *)g_x_q2g[1];
    const HVX_Vector *gx2 = (const HVX_Vector *)g_x_q2g[2];
    const HVX_Vector *gx3 = (const HVX_Vector *)g_x_q2g[3];
    const HVX_Vector *g_xsc = (const HVX_Vector *)g_x_q2g_sc_hf;
    const HVX_Vector *g_xsum = (const HVX_Vector *)g_x_q2g_sum_x3;

    float *gate_buf = g_q4_thr_gate[tid];
    float *up_buf   = g_q4_thr_up[tid];
    int8_t in_q0[256] __attribute__((aligned(128)));
    int8_t in_q1[256] __attribute__((aligned(128)));
    int8_t in_q2[256] __attribute__((aligned(128)));
    int8_t in_q3[256] __attribute__((aligned(128)));
    uint16_t in_sc[64] __attribute__((aligned(128)));
    int32_t in_sum[64] __attribute__((aligned(128)));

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

        // Phase 1: Sequential gate[0..inter] (2-row interleaved + scale prefetch + handoff to up)
        uint32_t g_warm = inter < 16u ? inter : 16u;
        l2fetch_1d(gate_qs, g_warm * g_q_stride);
        l2fetch_1d(gate_sc, g_warm * g_sc_row_bytes);
        uint32_t r = 0u;
        for (; r + 1u < g_r1_fast; r += 2u) {
            if ((r & 15u) == 0u) {
                if (r + 16u < inter) {
                    uint32_t pf = (inter - (r + 16u)) < 16u ? (inter - (r + 16u)) : 16u;
                    l2fetch_1d(gate_qs + (size_t)(r + 16u) * g_q_stride, pf * g_q_stride);
                    l2fetch_1d(gate_sc + (size_t)(r + 16u) * g_n_groups, pf * g_sc_row_bytes);
                } else {
                    l2fetch_1d(up_qs, g_warm * g_q_stride);
                    l2fetch_1d(up_sc, g_warm * g_sc_row_bytes);
                }
            }
            HVX_Vector a0 = hvx_q2g32_dot_row_fast_acc(
                (const HVX_Vector *)(gate_qs + (size_t)(r + 0u) * g_q_stride),
                gate_sc + (size_t)(r + 0u) * g_n_groups,
                g_n_hvx, gx0, gx1, gx2, gx3, g_xsc, g_xsum, v_03, v_zero, v_g_mask
            );
            HVX_Vector a1 = hvx_q2g32_dot_row_fast_acc(
                (const HVX_Vector *)(gate_qs + (size_t)(r + 1u) * g_q_stride),
                gate_sc + (size_t)(r + 1u) * g_n_groups,
                g_n_hvx, gx0, gx1, gx2, gx3, g_xsc, g_xsum, v_03, v_zero, v_g_mask
            );
            hvx_reduce2_qf32_store(a0, a1, &gate_buf[r + 0u], &gate_buf[r + 1u]);
        }
        for (; r < inter; r++) {
            gate_buf[r] = hvx_q2g32_dot_row_safe(
                (const HVX_Vector *)(gate_qs + (size_t)r * g_q_stride),
                gate_sc + (size_t)r * g_n_groups,
                g_n_hvx, gx0, gx1, gx2, gx3, g_xsc, g_xsum, v_03, v_zero, sc_pad64
            );
        }

        // Phase 2: Sequential up[0..inter] (2-row interleaved + scale prefetch + handoff to down)
        uint32_t d_warm = hs < 32u ? hs : 32u;
        r = 0u;
        for (; r + 1u < g_r1_fast; r += 2u) {
            if ((r & 15u) == 0u) {
                if (r + 16u < inter) {
                    uint32_t pf = (inter - (r + 16u)) < 16u ? (inter - (r + 16u)) : 16u;
                    l2fetch_1d(up_qs + (size_t)(r + 16u) * g_q_stride, pf * g_q_stride);
                    l2fetch_1d(up_sc + (size_t)(r + 16u) * g_n_groups, pf * g_sc_row_bytes);
                } else {
                    l2fetch_1d(down_qs, d_warm * d_q_stride);
                    l2fetch_1d(down_sc, d_warm * d_sc_row_bytes);
                }
            }
            HVX_Vector a0 = hvx_q2g32_dot_row_fast_acc(
                (const HVX_Vector *)(up_qs + (size_t)(r + 0u) * g_q_stride),
                up_sc + (size_t)(r + 0u) * g_n_groups,
                g_n_hvx, gx0, gx1, gx2, gx3, g_xsc, g_xsum, v_03, v_zero, v_g_mask
            );
            HVX_Vector a1 = hvx_q2g32_dot_row_fast_acc(
                (const HVX_Vector *)(up_qs + (size_t)(r + 1u) * g_q_stride),
                up_sc + (size_t)(r + 1u) * g_n_groups,
                g_n_hvx, gx0, gx1, gx2, gx3, g_xsc, g_xsum, v_03, v_zero, v_g_mask
            );
            hvx_reduce2_qf32_store(a0, a1, &up_buf[r + 0u], &up_buf[r + 1u]);
        }
        for (; r < inter; r++) {
            up_buf[r] = hvx_q2g32_dot_row_safe(
                (const HVX_Vector *)(up_qs + (size_t)r * g_q_stride),
                up_sc + (size_t)r * g_n_groups,
                g_n_hvx, gx0, gx1, gx2, gx3, g_xsc, g_xsum, v_03, v_zero, sc_pad64
            );
        }

        // Phase 3: Pure-HVX 32-lane SwiGLU + optional FWHT + HVX Q2_G32 quantize
        HVX_Vector *gv = (HVX_Vector *)gate_buf;
        const HVX_Vector *uv = (const HVX_Vector *)up_buf;
        uint32_t inter_v = inter >> 5;
        for (uint32_t v = 0; v < inter_v; v++) {
            gv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_silu_fast(gv[v]), uv[v]));
        }
        quantize_act_q2g32_had(gate_buf, inter, ej->exps_had_log2, in_q0, in_q1, in_q2, in_q3, in_sc, in_sum);
        const HVX_Vector *dx0 = (const HVX_Vector *)in_q0;
        const HVX_Vector *dx1 = (const HVX_Vector *)in_q1;
        const HVX_Vector *dx2 = (const HVX_Vector *)in_q2;
        const HVX_Vector *dx3 = (const HVX_Vector *)in_q3;
        const HVX_Vector *d_xsc = (const HVX_Vector *)in_sc;
        const HVX_Vector *d_xsum = (const HVX_Vector *)in_sum;

        // Phase 4: 2-row interleaved down[0..hs] with scale prefetch & r < d_r1_fast split
        r = 0u;
        for (; r + 1u < d_r1_fast; r += 2u) {
            if ((r & 31u) == 0u && r + 32u < hs) {
                uint32_t pf = (hs - (r + 32u)) < 32u ? (hs - (r + 32u)) : 32u;
                l2fetch_1d(down_qs + (size_t)(r + 32u) * d_q_stride, pf * d_q_stride);
                l2fetch_1d(down_sc + (size_t)(r + 32u) * d_n_groups, pf * d_sc_row_bytes);
            }
            HVX_Vector a0 = hvx_q2g32_dot_row_fast_acc(
                (const HVX_Vector *)(down_qs + (size_t)(r + 0u) * d_q_stride),
                down_sc + (size_t)(r + 0u) * d_n_groups,
                d_n_hvx, dx0, dx1, dx2, dx3, d_xsc, d_xsum, v_03, v_zero, v_d_mask
            );
            HVX_Vector a1 = hvx_q2g32_dot_row_fast_acc(
                (const HVX_Vector *)(down_qs + (size_t)(r + 1u) * d_q_stride),
                down_sc + (size_t)(r + 1u) * d_n_groups,
                d_n_hvx, dx0, dx1, dx2, dx3, d_xsc, d_xsum, v_03, v_zero, v_d_mask
            );
            hvx_reduce2_qf32_store(a0, a1, &exp_dst[r + 0u], &exp_dst[r + 1u]);
        }
        if (r < d_r1_fast) {
            HVX_Vector a0 = hvx_q2g32_dot_row_fast_acc(
                (const HVX_Vector *)(down_qs + (size_t)r * d_q_stride),
                down_sc + (size_t)r * d_n_groups,
                d_n_hvx, dx0, dx1, dx2, dx3, d_xsc, d_xsum, v_03, v_zero, v_d_mask
            );
            exp_dst[r] = hvx_reduce_qf32_scalar(a0);
            r++;
        }
        for (; r < hs; r++) {
            exp_dst[r] = hvx_q2g32_dot_row_safe(
                (const HVX_Vector *)(down_qs + (size_t)r * d_q_stride),
                down_sc + (size_t)r * d_n_groups,
                d_n_hvx, dx0, dx1, dx2, dx3, d_xsc, d_xsum, v_03, v_zero, sc_pad64
            );
        }
    }
}
