#ifndef AEGON_Q4_G32_HVX_INC
#define AEGON_Q4_G32_HVX_INC

// Aligned-only always_inline superblock accumulator (NO aligned_q ternary -> kills LLVM 23 valign downgrade!)
static __attribute__((always_inline)) inline HVX_Vector hvx_accum_sb64_aligned(
    HVX_Vector acc_qf32,
    const HVX_Vector * __restrict qv,
    const uint16_t * __restrict s_ptr,
    const HVX_Vector * __restrict x_lo_v,
    const HVX_Vector * __restrict x_hi_v,
    HVX_Vector x_sum_lo,
    HVX_Vector x_sum_hi,
    HVX_Vector x_sc_hf,
    HVX_Vector v_0f
) {
    HVX_Vector d0 = hvx_q4_dot8_raw(qv[0], x_lo_v[0], x_hi_v[0], v_0f);
    HVX_Vector d1 = hvx_q4_dot8_raw(qv[1], x_lo_v[1], x_hi_v[1], v_0f);
    HVX_Vector d2 = hvx_q4_dot8_raw(qv[2], x_lo_v[2], x_hi_v[2], v_0f);
    HVX_Vector d3 = hvx_q4_dot8_raw(qv[3], x_lo_v[3], x_hi_v[3], v_0f);
    HVX_Vector dots_lo = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d0, d1, d2, d3), x_sum_lo);

    d0 = hvx_q4_dot8_raw(qv[4], x_lo_v[4], x_hi_v[4], v_0f);
    d1 = hvx_q4_dot8_raw(qv[5], x_lo_v[5], x_hi_v[5], v_0f);
    d2 = hvx_q4_dot8_raw(qv[6], x_lo_v[6], x_hi_v[6], v_0f);
    d3 = hvx_q4_dot8_raw(qv[7], x_lo_v[7], x_hi_v[7], v_0f);
    HVX_Vector dots_hi = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d0, d1, d2, d3), x_sum_hi);

    HVX_VectorPair dots_eo = Q6_W_vdeal_VVR(dots_hi, dots_lo, -4);
    HVX_Vector dots_e_sf = Q6_Vsf_equals_Vw(Q6_V_lo_W(dots_eo));
    HVX_Vector dots_o_sf = Q6_Vsf_equals_Vw(Q6_V_hi_W(dots_eo));

    HVX_Vector w_sc_hf = hvx_load_unaligned(s_ptr);
    HVX_VectorPair sc_eo = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, x_sc_hf);
    HVX_Vector sc_e_sf = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_eo));
    HVX_Vector sc_o_sf = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_eo));

    acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_Vqf32_vmpy_VsfVsf(dots_e_sf, sc_e_sf));
    acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_Vqf32_vmpy_VsfVsf(dots_o_sf, sc_o_sf));
    return acc_qf32;
}

// Aligned-only always_inline first-block kernel for cols == 512 (n_blk64 == 0, rem_hvx == 2):
// Exact direct Q6_Vqf32_vadd_Vqf32Vqf32(pe, po) matching hvx_accum_tail_gen(..., is_first=1)!
static __attribute__((always_inline)) inline HVX_Vector hvx_accum_tail2_first_aligned(
    const HVX_Vector * __restrict qv,
    HVX_Vector w_sc_hf,
    const HVX_Vector * __restrict x_lo_v,
    const HVX_Vector * __restrict x_hi_v,
    HVX_Vector x_sum_lo,
    HVX_Vector x_sc_hf,
    HVX_Vector v_0f,
    HVX_Vector v_zero
) {
    HVX_Vector d0 = hvx_q4_dot8_raw(qv[0], x_lo_v[0], x_hi_v[0], v_0f);
    HVX_Vector d1 = hvx_q4_dot8_raw(qv[1], x_lo_v[1], x_hi_v[1], v_0f);
    HVX_Vector dots_lo = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d0, d1, v_zero, v_zero), x_sum_lo);
    HVX_VectorPair dots_eo = Q6_W_vdeal_VVR(v_zero, dots_lo, -4);
    HVX_VectorPair sc_eo = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, x_sc_hf);
    HVX_Vector pe = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(dots_eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_eo)));
    HVX_Vector po = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(dots_eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_eo)));
    return Q6_Vqf32_vadd_Vqf32Vqf32(pe, po);
}

// Generic (possibly unaligned) superblock accumulator for row_stride != 0 fallback only
static inline HVX_Vector hvx_accum_sb64_unaligned(
    HVX_Vector acc_qf32,
    const uint8_t *q_ptr,
    const uint16_t *s_ptr,
    const HVX_Vector *x_lo_v,
    const HVX_Vector *x_hi_v,
    HVX_Vector x_sum_lo,
    HVX_Vector x_sum_hi,
    HVX_Vector x_sc_hf,
    HVX_Vector v_0f
) {
    HVX_Vector d0 = hvx_q4_dot8_raw(hvx_load_unaligned(q_ptr +   0), x_lo_v[0], x_hi_v[0], v_0f);
    HVX_Vector d1 = hvx_q4_dot8_raw(hvx_load_unaligned(q_ptr + 128), x_lo_v[1], x_hi_v[1], v_0f);
    HVX_Vector d2 = hvx_q4_dot8_raw(hvx_load_unaligned(q_ptr + 256), x_lo_v[2], x_hi_v[2], v_0f);
    HVX_Vector d3 = hvx_q4_dot8_raw(hvx_load_unaligned(q_ptr + 384), x_lo_v[3], x_hi_v[3], v_0f);
    HVX_Vector dots_lo = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d0, d1, d2, d3), x_sum_lo);

    d0 = hvx_q4_dot8_raw(hvx_load_unaligned(q_ptr + 512), x_lo_v[4], x_hi_v[4], v_0f);
    d1 = hvx_q4_dot8_raw(hvx_load_unaligned(q_ptr + 640), x_lo_v[5], x_hi_v[5], v_0f);
    d2 = hvx_q4_dot8_raw(hvx_load_unaligned(q_ptr + 768), x_lo_v[6], x_hi_v[6], v_0f);
    d3 = hvx_q4_dot8_raw(hvx_load_unaligned(q_ptr + 896), x_lo_v[7], x_hi_v[7], v_0f);
    HVX_Vector dots_hi = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d0, d1, d2, d3), x_sum_hi);

    HVX_VectorPair dots_eo = Q6_W_vdeal_VVR(dots_hi, dots_lo, -4);
    HVX_Vector dots_e_sf = Q6_Vsf_equals_Vw(Q6_V_lo_W(dots_eo));
    HVX_Vector dots_o_sf = Q6_Vsf_equals_Vw(Q6_V_hi_W(dots_eo));

    HVX_Vector w_sc_hf = hvx_load_unaligned(s_ptr);
    HVX_VectorPair sc_eo = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, x_sc_hf);
    HVX_Vector sc_e_sf = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_eo));
    HVX_Vector sc_o_sf = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_eo));

    acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_Vqf32_vmpy_VsfVsf(dots_e_sf, sc_e_sf));
    acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_Vqf32_vmpy_VsfVsf(dots_o_sf, sc_o_sf));
    return acc_qf32;
}

// Aligned-only always_inline tail for rem_hvx == 2 (exact Gemma 4 E4B / Qwen3.5-4B cols=2560 shape!)
static __attribute__((always_inline)) inline HVX_Vector hvx_accum_tail2_aligned(
    HVX_Vector acc_qf32,
    const HVX_Vector * __restrict qv,
    HVX_Vector w_sc_hf,
    const HVX_Vector * __restrict x_lo_v,
    const HVX_Vector * __restrict x_hi_v,
    HVX_Vector x_sum_lo,
    HVX_Vector x_sc_hf,
    HVX_Vector v_0f,
    HVX_Vector v_zero
) {
    HVX_Vector d0 = hvx_q4_dot8_raw(qv[0], x_lo_v[0], x_hi_v[0], v_0f);
    HVX_Vector d1 = hvx_q4_dot8_raw(qv[1], x_lo_v[1], x_hi_v[1], v_0f);
    HVX_Vector dots_lo = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d0, d1, v_zero, v_zero), x_sum_lo);
    HVX_VectorPair dots_eo = Q6_W_vdeal_VVR(v_zero, dots_lo, -4);
    HVX_Vector dots_e_sf = Q6_Vsf_equals_Vw(Q6_V_lo_W(dots_eo));
    HVX_Vector dots_o_sf = Q6_Vsf_equals_Vw(Q6_V_hi_W(dots_eo));

    HVX_VectorPair sc_eo = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, x_sc_hf);
    HVX_Vector sc_e_sf = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_eo));
    HVX_Vector sc_o_sf = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_eo));

    acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_Vqf32_vmpy_VsfVsf(dots_e_sf, sc_e_sf));
    acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_Vqf32_vmpy_VsfVsf(dots_o_sf, sc_o_sf));
    return acc_qf32;
}

// Aligned-only always_inline tail for rem_hvx == 4 (Qwen3.5-4B ffn_down cols=9216!)
static __attribute__((always_inline)) inline HVX_Vector hvx_accum_tail4_aligned(
    HVX_Vector acc_qf32,
    const HVX_Vector * __restrict qv,
    HVX_Vector w_sc_hf,
    const HVX_Vector * __restrict x_lo_v,
    const HVX_Vector * __restrict x_hi_v,
    HVX_Vector x_sum_lo,
    HVX_Vector x_sc_hf,
    HVX_Vector v_0f,
    HVX_Vector v_zero
) {
    HVX_Vector d0 = hvx_q4_dot8_raw(qv[0], x_lo_v[0], x_hi_v[0], v_0f);
    HVX_Vector d1 = hvx_q4_dot8_raw(qv[1], x_lo_v[1], x_hi_v[1], v_0f);
    HVX_Vector d2 = hvx_q4_dot8_raw(qv[2], x_lo_v[2], x_hi_v[2], v_0f);
    HVX_Vector d3 = hvx_q4_dot8_raw(qv[3], x_lo_v[3], x_hi_v[3], v_0f);
    HVX_Vector dots_lo = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d0, d1, d2, d3), x_sum_lo);
    HVX_VectorPair dots_eo = Q6_W_vdeal_VVR(v_zero, dots_lo, -4);
    HVX_Vector dots_e_sf = Q6_Vsf_equals_Vw(Q6_V_lo_W(dots_eo));
    HVX_Vector dots_o_sf = Q6_Vsf_equals_Vw(Q6_V_hi_W(dots_eo));

    HVX_VectorPair sc_eo = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, x_sc_hf);
    HVX_Vector sc_e_sf = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_eo));
    HVX_Vector sc_o_sf = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_eo));

    acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_Vqf32_vmpy_VsfVsf(dots_e_sf, sc_e_sf));
    acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_Vqf32_vmpy_VsfVsf(dots_o_sf, sc_o_sf));
    return acc_qf32;
}

// Compute 1..7 remaining vectors in pure registers (noinline keeps hot path tiny & zero-spill!)
__attribute__((noinline))
static HVX_Vector hvx_accum_tail_gen(
    HVX_Vector acc_qf32,
    const uint8_t *q_ptr,
    HVX_Vector w_sc_hf,
    uint32_t rem_hvx,
    uint32_t aligned_q,
    uint32_t is_first,
    const HVX_Vector *x_lo_v,
    const HVX_Vector *x_hi_v,
    HVX_Vector x_sum_lo,
    HVX_Vector x_sum_hi,
    HVX_Vector x_sc_hf,
    HVX_Vector v_0f,
    HVX_Vector v_zero
) {
    HVX_Vector d0 = v_zero, d1 = v_zero, d2 = v_zero, d3 = v_zero;
    HVX_Vector dots_hi = v_zero;
    if (aligned_q) {
        const HVX_Vector *qv = (const HVX_Vector *)q_ptr;
        if (rem_hvx >= 1) d0 = hvx_q4_dot8_raw(qv[0], x_lo_v[0], x_hi_v[0], v_0f);
        if (rem_hvx >= 2) d1 = hvx_q4_dot8_raw(qv[1], x_lo_v[1], x_hi_v[1], v_0f);
        if (rem_hvx >= 3) d2 = hvx_q4_dot8_raw(qv[2], x_lo_v[2], x_hi_v[2], v_0f);
        if (rem_hvx >= 4) d3 = hvx_q4_dot8_raw(qv[3], x_lo_v[3], x_hi_v[3], v_0f);
        if (rem_hvx > 4) {
            HVX_Vector d4 = v_zero, d5 = v_zero, d6 = v_zero;
            if (rem_hvx >= 5) d4 = hvx_q4_dot8_raw(qv[4], x_lo_v[4], x_hi_v[4], v_0f);
            if (rem_hvx >= 6) d5 = hvx_q4_dot8_raw(qv[5], x_lo_v[5], x_hi_v[5], v_0f);
            if (rem_hvx >= 7) d6 = hvx_q4_dot8_raw(qv[6], x_lo_v[6], x_hi_v[6], v_0f);
            dots_hi = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d4, d5, d6, v_zero), x_sum_hi);
        }
    } else {
        if (rem_hvx >= 1) d0 = hvx_q4_dot8_raw(hvx_load_unaligned(q_ptr +   0), x_lo_v[0], x_hi_v[0], v_0f);
        if (rem_hvx >= 2) d1 = hvx_q4_dot8_raw(hvx_load_unaligned(q_ptr + 128), x_lo_v[1], x_hi_v[1], v_0f);
        if (rem_hvx >= 3) d2 = hvx_q4_dot8_raw(hvx_load_unaligned(q_ptr + 256), x_lo_v[2], x_hi_v[2], v_0f);
        if (rem_hvx >= 4) d3 = hvx_q4_dot8_raw(hvx_load_unaligned(q_ptr + 384), x_lo_v[3], x_hi_v[3], v_0f);
        if (rem_hvx > 4) {
            HVX_Vector d4 = v_zero, d5 = v_zero, d6 = v_zero;
            if (rem_hvx >= 5) d4 = hvx_q4_dot8_raw(hvx_load_unaligned(q_ptr + 512), x_lo_v[4], x_hi_v[4], v_0f);
            if (rem_hvx >= 6) d5 = hvx_q4_dot8_raw(hvx_load_unaligned(q_ptr + 640), x_lo_v[5], x_hi_v[5], v_0f);
            if (rem_hvx >= 7) d6 = hvx_q4_dot8_raw(hvx_load_unaligned(q_ptr + 768), x_lo_v[6], x_hi_v[6], v_0f);
            dots_hi = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d4, d5, d6, v_zero), x_sum_hi);
        }
    }
    HVX_Vector dots_lo = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d0, d1, d2, d3), x_sum_lo);

    HVX_VectorPair dots_eo = Q6_W_vdeal_VVR(dots_hi, dots_lo, -4);
    HVX_Vector dots_e_sf = Q6_Vsf_equals_Vw(Q6_V_lo_W(dots_eo));
    HVX_Vector dots_o_sf = Q6_Vsf_equals_Vw(Q6_V_hi_W(dots_eo));

    HVX_VectorPair sc_eo = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, x_sc_hf);
    HVX_Vector sc_e_sf = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_eo));
    HVX_Vector sc_o_sf = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_eo));

    HVX_Vector pe = Q6_Vqf32_vmpy_VsfVsf(dots_e_sf, sc_e_sf);
    HVX_Vector po = Q6_Vqf32_vmpy_VsfVsf(dots_o_sf, sc_o_sf);
    if (is_first) {
        return Q6_Vqf32_vadd_Vqf32Vqf32(pe, po);
    }
    acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, pe);
    acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, po);
    return acc_qf32;
}

#include "q4_short_hvx.inc"

// Fast zero-spill specialized path for cols == 1536 (n_blk64 == 0, rem_hvx == 6 — Gemma 4 E2B!)
__attribute__((noinline))
static void run_q4_gemv_soa_1536(
    const uint8_t *qs_all, const uint16_t *sc_all, float *out,
    uint32_t r0, uint32_t r1_fast, HVX_Vector v_tail_mask
) {
    const HVX_Vector *x_lo_v = (const HVX_Vector *)g_ctx.x_lo;
    const HVX_Vector *x_hi_v = (const HVX_Vector *)g_ctx.x_hi;
    HVX_Vector x_sum0 = ((const HVX_Vector *)g_ctx.x_sum_x8)[0];
    HVX_Vector x_sum1 = ((const HVX_Vector *)g_ctx.x_sum_x8)[1];
    HVX_Vector x_sc0  = ((const HVX_Vector *)g_ctx.x_sc_hf)[0];
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    if (r0 < r1_fast) {
        uint32_t warm = (r1_fast - r0) < 8u ? (r1_fast - r0) : 8u;
        l2fetch_1d(qs_all + (size_t)r0 * 768u, warm * 768u);
    }

    uint32_t r = r0;
    for (; r + 2u <= r1_fast; r += 2u) {
        uint32_t dr = r - r0;
        if ((dr & 7u) == 0u && r + 8u < r1_fast) {
            uint32_t pf = (r1_fast - (r + 8u)) < 8u ? (r1_fast - (r + 8u)) : 8u;
            l2fetch_1d(qs_all + (size_t)(r + 8u) * 768u, pf * 768u);
        } else if ((dr & 7u) == 6u && r + 2u < r1_fast) {
            uint32_t pf = (r1_fast - (r + 2u)) < 8u ? (r1_fast - (r + 2u)) : 8u;
            l2fetch_1d(sc_all + (size_t)(r + 2u) * 48u, pf * 96u);
        }
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_all + (size_t)r * 768u);
        const HVX_Vector *qv1 = qv0 + 6;
        const uint16_t *s0 = sc_all + (size_t)r * 48u;
        const uint16_t *s1 = s0 + 48u;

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
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc0))),
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc0)))
        );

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
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc1))),
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc1)))
        );

        hvx_reduce2_qf32_store(acc0, acc1, &out[r + 0u], &out[r + 1u]);
    }
    for (; r < r1_fast; r++) {
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_all + (size_t)r * 768u);
        const uint16_t *s0 = sc_all + (size_t)r * 48u;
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
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc0))),
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc0)))
        );
        out[r] = hvx_reduce_qf32_scalar(acc0);
    }
}

// Fast zero-spill specialized path for cols == 2560 (n_blk64 == 1, rem_hvx == 2) — Gemma 4 E4B & Qwen3.5-4B!
__attribute__((noinline))
static void run_q4_gemv_soa_2560(
    const uint8_t *qs_all, const uint16_t *sc_all, float *out,
    uint32_t r0, uint32_t r1_fast, HVX_Vector v_tail_mask
) {
    const HVX_Vector *x_lo_v = (const HVX_Vector *)g_ctx.x_lo;
    const HVX_Vector *x_hi_v = (const HVX_Vector *)g_ctx.x_hi;
    HVX_Vector x_sum0 = ((const HVX_Vector *)g_ctx.x_sum_x8)[0];
    HVX_Vector x_sum1 = ((const HVX_Vector *)g_ctx.x_sum_x8)[1];
    HVX_Vector x_sum2 = ((const HVX_Vector *)g_ctx.x_sum_x8)[2];
    HVX_Vector x_sc0  = ((const HVX_Vector *)g_ctx.x_sc_hf)[0];
    HVX_Vector x_sc1  = ((const HVX_Vector *)g_ctx.x_sc_hf)[1];
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    if (r0 < r1_fast) {
        uint32_t warm = (r1_fast - r0) < 8u ? (r1_fast - r0) : 8u;
        l2fetch_1d(qs_all + (size_t)r0 * 1280u, warm * 1280u);
    }

    uint32_t r = r0;
    for (; r + 2u <= r1_fast; r += 2u) {
        uint32_t dr = r - r0;
        if ((dr & 7u) == 0u && r + 8u < r1_fast) {
            uint32_t pf = (r1_fast - (r + 8u)) < 8u ? (r1_fast - (r + 8u)) : 8u;
            l2fetch_1d(qs_all + (size_t)(r + 8u) * 1280u, pf * 1280u);
        } else if ((dr & 7u) == 6u && r + 2u < r1_fast) {
            uint32_t pf = (r1_fast - (r + 2u)) < 8u ? (r1_fast - (r + 2u)) : 8u;
            l2fetch_1d(sc_all + (size_t)(r + 2u) * 80u, pf * 160u);
        }
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_all + (size_t)r * 1280u);
        const HVX_Vector *qv1 = qv0 + 10;
        const uint16_t *s0 = sc_all + (size_t)r * 80u;
        const uint16_t *s1 = s0 + 80u;

        HVX_Vector acc0 = hvx_accum_sb64_aligned(v_zero, qv0, s0, x_lo_v, x_hi_v, x_sum0, x_sum1, x_sc0, v_0f);
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0 + 64), v_tail_mask);
        acc0 = hvx_accum_tail2_aligned(acc0, qv0 + 8, ws0, x_lo_v + 8, x_hi_v + 8, x_sum2, x_sc1, v_0f, v_zero);

        HVX_Vector acc1 = hvx_accum_sb64_aligned(v_zero, qv1, s1, x_lo_v, x_hi_v, x_sum0, x_sum1, x_sc0, v_0f);
        HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(s1 + 64), v_tail_mask);
        acc1 = hvx_accum_tail2_aligned(acc1, qv1 + 8, ws1, x_lo_v + 8, x_hi_v + 8, x_sum2, x_sc1, v_0f, v_zero);

        hvx_reduce2_qf32_store(acc0, acc1, &out[r + 0u], &out[r + 1u]);
    }
    for (; r < r1_fast; r++) {
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_all + (size_t)r * 1280u);
        const uint16_t *s0 = sc_all + (size_t)r * 80u;
        HVX_Vector acc0 = hvx_accum_sb64_aligned(v_zero, qv0, s0, x_lo_v, x_hi_v, x_sum0, x_sum1, x_sc0, v_0f);
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0 + 64), v_tail_mask);
        acc0 = hvx_accum_tail2_aligned(acc0, qv0 + 8, ws0, x_lo_v + 8, x_hi_v + 8, x_sum2, x_sc1, v_0f, v_zero);
        out[r] = hvx_reduce_qf32_scalar(acc0);
    }
}

// Fast zero-spill specialized path for cols == 2048 (n_blk64 == 1, rem_hvx == 0 — Qwen3.5-2B & Gemma 4 sliding o_proj!)
__attribute__((noinline))
static void run_q4_gemv_soa_2048(
    const uint8_t *qs_all, const uint16_t *sc_all, float *out,
    uint32_t r0, uint32_t r1
) {
    if (g_q4_short_fast) {
        q4s_gemv_2048_l2fetch(qs_all, sc_all, out, r0, r1);
        return;
    }
    const HVX_Vector *x_lo_v = (const HVX_Vector *)g_ctx.x_lo;
    const HVX_Vector *x_hi_v = (const HVX_Vector *)g_ctx.x_hi;
    HVX_Vector x_sum0 = ((const HVX_Vector *)g_ctx.x_sum_x8)[0];
    HVX_Vector x_sum1 = ((const HVX_Vector *)g_ctx.x_sum_x8)[1];
    HVX_Vector x_sc0  = ((const HVX_Vector *)g_ctx.x_sc_hf)[0];
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    if (r0 < r1) {
        uint32_t warm = (r1 - r0) < 8u ? (r1 - r0) : 8u;
        l2fetch_1d(qs_all + (size_t)r0 * 1024u, warm * 1024u);
    }

    uint32_t r = r0;
    for (; r + 2u <= r1; r += 2u) {
        uint32_t dr = r - r0;
        if ((dr & 7u) == 0u && r + 8u < r1) {
            uint32_t pf = (r1 - (r + 8u)) < 8u ? (r1 - (r + 8u)) : 8u;
            l2fetch_1d(qs_all + (size_t)(r + 8u) * 1024u, pf * 1024u);
        } else if ((dr & 7u) == 6u && r + 2u < r1) {
            uint32_t pf = (r1 - (r + 2u)) < 8u ? (r1 - (r + 2u)) : 8u;
            l2fetch_1d(sc_all + (size_t)(r + 2u) * 64u, pf * 128u);
        }
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_all + (size_t)r * 1024u);
        const HVX_Vector *qv1 = qv0 + 8;
        const uint16_t *s0 = sc_all + (size_t)r * 64u;
        const uint16_t *s1 = s0 + 64u;

        HVX_Vector acc0 = hvx_accum_sb64_aligned(v_zero, qv0, s0, x_lo_v, x_hi_v, x_sum0, x_sum1, x_sc0, v_0f);
        HVX_Vector acc1 = hvx_accum_sb64_aligned(v_zero, qv1, s1, x_lo_v, x_hi_v, x_sum0, x_sum1, x_sc0, v_0f);
        hvx_reduce2_qf32_store(acc0, acc1, &out[r + 0u], &out[r + 1u]);
    }
    for (; r < r1; r++) {
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_all + (size_t)r * 1024u);
        const uint16_t *s0 = sc_all + (size_t)r * 64u;
        HVX_Vector acc0 = hvx_accum_sb64_aligned(v_zero, qv0, s0, x_lo_v, x_hi_v, x_sum0, x_sum1, x_sc0, v_0f);
        out[r] = hvx_reduce_qf32_scalar(acc0);
    }
}

// Fast zero-spill 2-row specialized path for rem_hvx == 0 (cols = 4096, 6144, 8192, 10240)
__attribute__((noinline))
static void run_q4_gemv_soa_blk64(
    const uint8_t *qs_all, const uint16_t *sc_all, float *out,
    uint32_t r0, uint32_t r1, uint32_t n_blk64
) {
    const HVX_Vector *x_lo_v = (const HVX_Vector *)g_ctx.x_lo;
    const HVX_Vector *x_hi_v = (const HVX_Vector *)g_ctx.x_hi;
    const HVX_Vector *x_sc_hf_v = (const HVX_Vector *)g_ctx.x_sc_hf;
    const HVX_Vector *x_sum_v = (const HVX_Vector *)g_ctx.x_sum_x8;
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t q_stride = n_blk64 << 10;
    uint32_t n_groups = n_blk64 << 6;
    if (r0 < r1) {
        uint32_t warm = (r1 - r0) < 4u ? (r1 - r0) : 4u;
        l2fetch_1d(qs_all + (size_t)r0 * q_stride, warm * q_stride);
    }

    uint32_t r = r0;
    for (; r + 2u <= r1; r += 2u) {
        uint32_t dr = r - r0;
        if ((dr & 3u) == 0u && r + 4u < r1) {
            uint32_t pf = (r1 - (r + 4u)) < 4u ? (r1 - (r + 4u)) : 4u;
            l2fetch_1d(qs_all + (size_t)(r + 4u) * q_stride, pf * q_stride);
        } else if ((dr & 3u) == 2u && r + 2u < r1) {
            uint32_t pf = (r1 - (r + 2u)) < 4u ? (r1 - (r + 2u)) : 4u;
            l2fetch_1d(sc_all + (size_t)(r + 2u) * n_groups, pf * (n_groups << 1));
        }
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_all + (size_t)r * q_stride);
        const HVX_Vector *qv1 = qv0 + (n_blk64 << 3);
        const uint16_t *s0 = sc_all + (size_t)r * n_groups;
        const uint16_t *s1 = s0 + n_groups;
        HVX_Vector acc0 = v_zero, acc1 = v_zero;
        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            acc0 = hvx_accum_sb64_aligned(
                acc0, qv0 + b, s0 + (sb << 6),
                x_lo_v + b, x_hi_v + b, x_sum_v[sb * 2], x_sum_v[sb * 2 + 1], x_sc_hf_v[sb], v_0f
            );
        }
        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            acc1 = hvx_accum_sb64_aligned(
                acc1, qv1 + b, s1 + (sb << 6),
                x_lo_v + b, x_hi_v + b, x_sum_v[sb * 2], x_sum_v[sb * 2 + 1], x_sc_hf_v[sb], v_0f
            );
        }
        hvx_reduce2_qf32_store(acc0, acc1, &out[r + 0u], &out[r + 1u]);
    }
    for (; r < r1; r++) {
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_all + (size_t)r * q_stride);
        const uint16_t *s0 = sc_all + (size_t)r * n_groups;
        HVX_Vector acc = v_zero;
        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            acc = hvx_accum_sb64_aligned(
                acc, qv0 + b, s0 + (sb << 6),
                x_lo_v + b, x_hi_v + b, x_sum_v[sb * 2], x_sum_v[sb * 2 + 1], x_sc_hf_v[sb], v_0f
            );
        }
        out[r] = hvx_reduce_qf32_scalar(acc);
    }
}

__attribute__((noinline))
static void run_q4_gemv_soa_tail4(
    const uint8_t *qs_all, const uint16_t *sc_all, float *out,
    uint32_t r0, uint32_t r1_fast, uint32_t n_blk64, HVX_Vector v_tail_mask
) {
    if (g_q4_short_fast && n_blk64 == 0u) {
        q4s_gemv_1024_l2fetch(qs_all, sc_all, out, r0, r1_fast, v_tail_mask);
        return;
    }
    const HVX_Vector *x_lo_v = (const HVX_Vector *)g_ctx.x_lo;
    const HVX_Vector *x_hi_v = (const HVX_Vector *)g_ctx.x_hi;
    const HVX_Vector *x_sc_hf_v = (const HVX_Vector *)g_ctx.x_sc_hf;
    const HVX_Vector *x_sum_v = (const HVX_Vector *)g_ctx.x_sum_x8;
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t q_stride = (n_blk64 << 10) + 512u;
    uint32_t n_groups = (n_blk64 << 6) + 32u;
    uint32_t tb = n_blk64 << 3;
    uint32_t tgb = n_blk64 << 6;
    HVX_Vector xsum_t = x_sum_v[n_blk64 * 2];
    HVX_Vector xsc_t  = x_sc_hf_v[n_blk64];

    if (r0 < r1_fast) {
        uint32_t warm = (r1_fast - r0) < 4u ? (r1_fast - r0) : 4u;
        l2fetch_1d(qs_all + (size_t)r0 * q_stride, warm * q_stride);
    }

    uint32_t r = r0;
    for (; r + 2u <= r1_fast; r += 2u) {
        uint32_t dr = r - r0;
        if ((dr & 3u) == 0u && r + 4u < r1_fast) {
            uint32_t pf = (r1_fast - (r + 4u)) < 4u ? (r1_fast - (r + 4u)) : 4u;
            l2fetch_1d(qs_all + (size_t)(r + 4u) * q_stride, pf * q_stride);
        } else if ((dr & 3u) == 2u && r + 2u < r1_fast) {
            uint32_t pf = (r1_fast - (r + 2u)) < 4u ? (r1_fast - (r + 2u)) : 4u;
            l2fetch_1d(sc_all + (size_t)(r + 2u) * n_groups, pf * (n_groups << 1));
        }
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_all + (size_t)r * q_stride);
        const HVX_Vector *qv1 = qv0 + tb + 4u;
        const uint16_t *s0 = sc_all + (size_t)r * n_groups;
        const uint16_t *s1 = s0 + n_groups;

        HVX_Vector acc0 = v_zero, acc1 = v_zero;
        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            acc0 = hvx_accum_sb64_aligned(
                acc0, qv0 + b, s0 + (sb << 6),
                x_lo_v + b, x_hi_v + b, x_sum_v[sb * 2], x_sum_v[sb * 2 + 1], x_sc_hf_v[sb], v_0f
            );
        }
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0 + tgb), v_tail_mask);
        acc0 = hvx_accum_tail4_aligned(acc0, qv0 + tb, ws0, x_lo_v + tb, x_hi_v + tb, xsum_t, xsc_t, v_0f, v_zero);

        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            acc1 = hvx_accum_sb64_aligned(
                acc1, qv1 + b, s1 + (sb << 6),
                x_lo_v + b, x_hi_v + b, x_sum_v[sb * 2], x_sum_v[sb * 2 + 1], x_sc_hf_v[sb], v_0f
            );
        }
        HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(s1 + tgb), v_tail_mask);
        acc1 = hvx_accum_tail4_aligned(acc1, qv1 + tb, ws1, x_lo_v + tb, x_hi_v + tb, xsum_t, xsc_t, v_0f, v_zero);

        hvx_reduce2_qf32_store(acc0, acc1, &out[r + 0u], &out[r + 1u]);
    }
    for (; r < r1_fast; r++) {
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_all + (size_t)r * q_stride);
        const uint16_t *s0 = sc_all + (size_t)r * n_groups;
        HVX_Vector acc = v_zero;
        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            acc = hvx_accum_sb64_aligned(
                acc, qv0 + b, s0 + (sb << 6),
                x_lo_v + b, x_hi_v + b, x_sum_v[sb * 2], x_sum_v[sb * 2 + 1], x_sc_hf_v[sb], v_0f
            );
        }
        HVX_Vector ws = Q6_V_vand_VV(hvx_load_unaligned(s0 + tgb), v_tail_mask);
        acc = hvx_accum_tail4_aligned(acc, qv0 + tb, ws, x_lo_v + tb, x_hi_v + tb, xsum_t, xsc_t, v_0f, v_zero);
        out[r] = hvx_reduce_qf32_scalar(acc);
    }
}

// Fast zero-spill 4-row packed path for cols == 256 (1 HVX vector = 8 groups, e.g. Gemma 4 ple_proj!)
// Packs all 4 rows into ONE 32-lane int32/QF32 vector (~22 pkts per 4 rows vs 71 previously!).
__attribute__((noinline))
static void run_q4_gemv_soa_256(
    const uint8_t *qs_all, const uint16_t *sc_all, float *out,
    uint32_t r0, uint32_t r1_fast, HVX_Vector v_tail_mask
) {
    if (g_q4_short_fast) {
        q4s_gemv_256_l2fetch(qs_all, sc_all, out, r0, r1_fast, v_tail_mask);
        return;
    }
    HVX_Vector x_lo0  = ((const HVX_Vector *)g_ctx.x_lo)[0];
    HVX_Vector x_hi0  = ((const HVX_Vector *)g_ctx.x_hi)[0];
    HVX_Vector x_sum0 = ((const HVX_Vector *)g_ctx.x_sum_x8)[0];
    HVX_Vector x_sc0  = ((const HVX_Vector *)g_ctx.x_sc_hf)[0];
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector *qv = (const HVX_Vector *)qs_all;

    // Replicate 8-element x_sum0 and x_sc0 4x across all 4 row slots before loop!
    int32_t xsum_buf[32] __attribute__((aligned(128)));
    uint16_t xsc_buf[64] __attribute__((aligned(128)));
    uint64_t m64_buf[16] __attribute__((aligned(128)));
    for (uint32_t k = 0; k < 4u; k++) {
        for (uint32_t g = 0; g < 8u; g++) {
            xsum_buf[k * 8u + g] = g_ctx.x_sum_x8[g];
            xsc_buf[k * 8u + g]  = g_ctx.x_sc_hf[g];
            xsc_buf[(k + 4u) * 8u + g] = 0u;
        }
    }
    for (uint32_t k = 0; k < 8u; k++) m64_buf[k] = ~0ULL;
    for (uint32_t k = 8u; k < 16u; k++) m64_buf[k] = 0ULL;
    HVX_Vector x_sum_rep = *(const HVX_Vector *)xsum_buf;
    HVX_Vector x_sc_rep  = *(const HVX_Vector *)xsc_buf;
    HVX_Vector v_mask_lo64 = *(const HVX_Vector *)m64_buf;

    if (r0 < r1_fast) {
        uint32_t warm = (r1_fast - r0) < 16u ? (r1_fast - r0) : 16u;
        l2fetch_1d(qs_all + (size_t)r0 * 128u, warm * 128u);
    }

    uint32_t r = r0;
    for (; r + 4u <= r1_fast; r += 4u) {
        uint32_t dr = r - r0;
        if ((dr & 15u) == 0u && r + 16u < r1_fast) {
            uint32_t pf = (r1_fast - (r + 16u)) < 16u ? (r1_fast - (r + 16u)) : 16u;
            l2fetch_1d(qs_all + (size_t)(r + 16u) * 128u, pf * 128u);
        } else if ((dr & 15u) == 12u && r + 4u < r1_fast) {
            uint32_t pf = (r1_fast - (r + 4u)) < 16u ? (r1_fast - (r + 4u)) : 16u;
            l2fetch_1d(sc_all + (size_t)(r + 4u) * 8u, pf * 16u);
        }
        HVX_Vector d0 = hvx_q4_dot8_raw(qv[r + 0u], x_lo0, x_hi0, v_0f);
        HVX_Vector d1 = hvx_q4_dot8_raw(qv[r + 1u], x_lo0, x_hi0, v_0f);
        HVX_Vector d2 = hvx_q4_dot8_raw(qv[r + 2u], x_lo0, x_hi0, v_0f);
        HVX_Vector d3 = hvx_q4_dot8_raw(qv[r + 3u], x_lo0, x_hi0, v_0f);

        HVX_Vector dots_all = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d0, d1, d2, d3), x_sum_rep);
        HVX_VectorPair eo = Q6_W_vdeal_VVR(v_zero, dots_all, -4);
        HVX_Vector ws_all = Q6_V_vand_VV(hvx_load_unaligned(sc_all + (size_t)r * 8u), v_mask_lo64);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(ws_all, x_sc_rep);

        HVX_Vector acc = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))),
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc)))
        );
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vror_VR(acc, 8));
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vror_VR(acc, 4));
        HVX_Vector sf = Q6_Vsf_equals_Vqf32(acc);
        union { int32_t i; float f; } o0, o1, o2, o3;
        o0.i = Q6_R_vextract_VR(sf, 0);
        o1.i = Q6_R_vextract_VR(sf, 16);
        o2.i = Q6_R_vextract_VR(sf, 32);
        o3.i = Q6_R_vextract_VR(sf, 48);
        out[r + 0u] = o0.f;
        out[r + 1u] = o1.f;
        out[r + 2u] = o2.f;
        out[r + 3u] = o3.f;
    }
    for (; r < r1_fast; r++) {
        HVX_Vector d0 = hvx_q4_dot8_raw(qv[r], x_lo0, x_hi0, v_0f);
        HVX_Vector dots_lo = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d0, v_zero, v_zero, v_zero), x_sum0);
        HVX_VectorPair dots_eo = Q6_W_vdeal_VVR(v_zero, dots_lo, -4);
        HVX_Vector dots_e_sf = Q6_Vsf_equals_Vw(Q6_V_lo_W(dots_eo));
        HVX_Vector dots_o_sf = Q6_Vsf_equals_Vw(Q6_V_hi_W(dots_eo));

        HVX_Vector w_sc_hf = Q6_V_vand_VV(hvx_load_unaligned(sc_all + (size_t)r * 8u), v_tail_mask);
        HVX_VectorPair sc_eo = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, x_sc0);
        HVX_Vector sc_e_sf = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_eo));
        HVX_Vector sc_o_sf = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_eo));

        HVX_Vector acc = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(dots_e_sf, sc_e_sf),
            Q6_Vqf32_vmpy_VsfVsf(dots_o_sf, sc_o_sf)
        );
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vror_VR(acc, 8));
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vror_VR(acc, 4));
        HVX_Vector sf = Q6_Vsf_equals_Vqf32(acc);
        union { int32_t i; float f; } o;
        o.i = Q6_R_vextract_VR(sf, 0);
        out[r] = o.f;
    }
}


// ============================================================================
// Single-row Q4_G32 GEMV range runner (used by host emulator verification)
// ============================================================================
#ifdef AEGON_HVX_HOST_EMU
static void run_q4_gemv_range_core(
    const uint8_t *qs_all, const uint16_t *sc_all, float *out,
    uint32_t rows, uint32_t r0, uint32_t r1, uint32_t cols, uint64_t *sc_pad64
) {
    const HVX_Vector *x_lo_v = (const HVX_Vector *)g_ctx.x_lo;
    const HVX_Vector *x_hi_v = (const HVX_Vector *)g_ctx.x_hi;
    const HVX_Vector *x_sc_hf_v = (const HVX_Vector *)g_ctx.x_sc_hf;
    const HVX_Vector *x_sum_v = (const HVX_Vector *)g_ctx.x_sum_x8;
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    uint32_t n_hvx = cols >> 8;
    uint32_t n_blk64 = n_hvx >> 3;
    uint32_t rem_hvx = n_hvx & 7u;
    uint32_t rem_u64 = rem_hvx << 1;

    if (rem_hvx == 0u) {
        if (n_blk64 == 1u) run_q4_gemv_soa_2048(qs_all, sc_all, out, r0, r1);
        else               run_q4_gemv_soa_blk64(qs_all, sc_all, out, r0, r1, n_blk64);
        return;
    }

    HVX_Vector v_tail_mask = v_zero;
    *(HVX_Vector *)sc_pad64 = v_zero;
    for (uint32_t k = 0; k < rem_u64; k++) sc_pad64[k] = ~0ULL;
    v_tail_mask = *(const HVX_Vector *)sc_pad64;

    uint32_t r1_fast = r1;
    {
        uint32_t row_sc_bytes = n_groups * 2u;
        uint32_t tail_safe = (256u + row_sc_bytes - 1u) / row_sc_bytes;
        uint32_t limit = (rows > tail_safe) ? (rows - tail_safe) : 0u;
        if (r1_fast > limit) r1_fast = (limit > r0) ? limit : r0;
    }

    uint32_t r = r0;
    if (cols == 2560u && r1_fast > r0) {
        run_q4_gemv_soa_2560(qs_all, sc_all, out, r0, r1_fast, v_tail_mask);
        r = r1_fast;
    } else if (cols == 1536u && r1_fast > r0) {
        run_q4_gemv_soa_1536(qs_all, sc_all, out, r0, r1_fast, v_tail_mask);
        r = r1_fast;
    } else if (cols == 256u && r1_fast > r0) {
        run_q4_gemv_soa_256(qs_all, sc_all, out, r0, r1_fast, v_tail_mask);
        r = r1_fast;
    } else if (cols == 512u && g_q4_short_fast && r1_fast > r0) {
        q4s_gemv_512_l2fetch(qs_all, sc_all, out, r0, r1_fast, v_tail_mask);
        r = r1_fast;
    } else if (rem_hvx == 4u && r1_fast > r0) {
        run_q4_gemv_soa_tail4(qs_all, sc_all, out, r0, r1_fast, n_blk64, v_tail_mask);
        r = r1_fast;
    }

    for (; r < r1; r++) {
        const uint8_t *q_row = qs_all + (size_t)r * q_stride;
        const uint16_t *s_row = sc_all + (size_t)r * n_groups;
        const HVX_Vector *qv = (const HVX_Vector *)q_row;
        HVX_Vector acc_qf32 = v_zero;
        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            acc_qf32 = hvx_accum_sb64_aligned(
                acc_qf32, qv + b, s_row + (sb << 6),
                x_lo_v + b, x_hi_v + b, x_sum_v[sb * 2], x_sum_v[sb * 2 + 1], x_sc_hf_v[sb], v_0f
            );
        }
        uint32_t b = n_blk64 << 3;
        HVX_Vector w_sc_hf;
        if (r < r1_fast) {
            w_sc_hf = Q6_V_vand_VV(hvx_load_unaligned(s_row + (n_blk64 << 6)), v_tail_mask);
        } else {
            *(HVX_Vector *)sc_pad64 = v_zero;
            const uint64_t *s_tail64 = (const uint64_t *)(s_row + (n_blk64 << 6));
            for (uint32_t k = 0; k < rem_u64; k++) sc_pad64[k] = s_tail64[k];
            w_sc_hf = *(const HVX_Vector *)sc_pad64;
        }
        acc_qf32 = hvx_accum_tail_gen(
            acc_qf32, q_row + (b << 7), w_sc_hf, rem_hvx, 1u, (n_blk64 == 0u),
            x_lo_v + b, x_hi_v + b, x_sum_v[n_blk64 * 2], x_sum_v[n_blk64 * 2 + 1], x_sc_hf_v[n_blk64],
            v_0f, v_zero
        );
        if (cols == 256u) {
            acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_V_vror_VR(acc_qf32, 8));
            acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_V_vror_VR(acc_qf32, 4));
            union { int32_t i; float f; } o;
            o.i = Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(acc_qf32), 0);
            out[r] = o.f;
        } else {
            out[r] = hvx_reduce_qf32_scalar(acc_qf32);
        }
    }
}
#endif // AEGON_HVX_HOST_EMU

// ============================================================================
// Bit-Exact Zero-Spill Batched Q4_G32 GEMM Kernels (Full 64-Group Fold!)
//
// Key design:
//   - Exact full-64-group fold (Q6_W_vdeal_VVR(dh, dl, -4)) matching single-row
//     hvx_accum_sb64_aligned bit-for-bit (eliminates the old half32 split that
//     caused both numeric drift vs B=1 AND 2x QF32 work + 18-31 stack spills!).
//   - Zero-spill 2x2 core: 84 pkts / 2 rows = 42.0 pkts/row (0 spills!)
//     For B=4 (or any even B), running 2x2 twice inside the row-pair loop keeps
//     weights hot in L1D/VTCM at 84.0 pkts/row (0 spills), beating 2x4 (90p, 16 sp)
//     and cutting baseline B=4 (121.5p, 19 sp) by -31% and B=2 (89.5p) by -53%!
//   - Exact 2x3 core: 136 pkts / 2 rows = 68.0 pkts/row (-24% vs baseline B=3!).
//   - Exact 4-row-packed cols==256 path matching run_q4_gemv_soa_256 bit-for-bit!
// ============================================================================

static __attribute__((always_inline)) inline void hvx_q4_sb64_2x2(
    HVX_Vector *a00, HVX_Vector *a01,
    HVX_Vector *a10, HVX_Vector *a11,
    const HVX_Vector * __restrict qv0, const HVX_Vector * __restrict qv1,
    const uint16_t * __restrict s0, const uint16_t * __restrict s1,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    HVX_Vector v_0f
) {
    HVX_Vector p0, p1, lo0, hi0, lo1, hi1, xl, xh;
    HVX_Vector d00, d01, d10, d11, s00, s01, s10, s11;

    // k = 0..3 -> dl00, dl01, dl10, dl11
    p0 = qv0[0]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    p1 = qv1[0]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    xl = xt0[0]; xh = xt0[1]; d00 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d10 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
    xl = xt1[0]; xh = xt1[1]; d01 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d11 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);

    p0 = qv0[1]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    p1 = qv1[1]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    xl = xt0[2]; xh = xt0[3]; s00 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d00); s10 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d10);
    xl = xt1[2]; xh = xt1[3]; s01 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d01); s11 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d11);

    p0 = qv0[2]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    p1 = qv1[2]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    xl = xt0[4]; xh = xt0[5]; d00 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d10 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
    xl = xt1[4]; xh = xt1[5]; d01 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d11 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);

    p0 = qv0[3]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    p1 = qv1[3]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    HVX_Vector dl00, dl01, dl10, dl11;
    { HVX_Vector xs = xs0[0]; xl = xt0[6]; xh = xt0[7];
      dl00 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d00), s00), xs);
      dl10 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d10), s10), xs); }
    { HVX_Vector xs = xs1[0]; xl = xt1[6]; xh = xt1[7];
      dl01 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d01), s01), xs);
      dl11 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d11), s11), xs); }

    // k = 4..7 -> dh00, dh01, dh10, dh11 + exact full-64-group fold
    p0 = qv0[4]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    p1 = qv1[4]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    xl = xt0[8]; xh = xt0[9]; d00 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d10 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
    xl = xt1[8]; xh = xt1[9]; d01 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d11 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);

    p0 = qv0[5]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    p1 = qv1[5]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    xl = xt0[10]; xh = xt0[11]; s00 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d00); s10 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d10);
    xl = xt1[10]; xh = xt1[11]; s01 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d01); s11 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d11);

    p0 = qv0[6]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    p1 = qv1[6]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    xl = xt0[12]; xh = xt0[13]; d00 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d10 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
    xl = xt1[12]; xh = xt1[13]; d01 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d11 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);

    p0 = qv0[7]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    p1 = qv1[7]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    HVX_Vector w_sc0 = hvx_load_unaligned(s0);
    HVX_Vector w_sc1 = hvx_load_unaligned(s1);

    { HVX_Vector xs = xs0[1], xc = xc0[0]; xl = xt0[14]; xh = xt0[15];
      HVX_Vector dh0 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d00), s00), xs);
      HVX_VectorPair eo0 = Q6_W_vdeal_VVR(dh0, dl00, -4);
      HVX_VectorPair sc0 = Q6_Wqf32_vmpy_VhfVhf(w_sc0, xc);
      *a00 = Q6_Vqf32_vadd_Vqf32Vqf32(*a00, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc0))));
      *a00 = Q6_Vqf32_vadd_Vqf32Vqf32(*a00, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc0))));
      HVX_Vector dh1 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d10), s10), xs);
      HVX_VectorPair eo1 = Q6_W_vdeal_VVR(dh1, dl10, -4);
      HVX_VectorPair sc1 = Q6_Wqf32_vmpy_VhfVhf(w_sc1, xc);
      *a10 = Q6_Vqf32_vadd_Vqf32Vqf32(*a10, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc1))));
      *a10 = Q6_Vqf32_vadd_Vqf32Vqf32(*a10, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc1)))); }
    { HVX_Vector xs = xs1[1], xc = xc1[0]; xl = xt1[14]; xh = xt1[15];
      HVX_Vector dh0 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d01), s01), xs);
      HVX_VectorPair eo0 = Q6_W_vdeal_VVR(dh0, dl01, -4);
      HVX_VectorPair sc0 = Q6_Wqf32_vmpy_VhfVhf(w_sc0, xc);
      *a01 = Q6_Vqf32_vadd_Vqf32Vqf32(*a01, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc0))));
      *a01 = Q6_Vqf32_vadd_Vqf32Vqf32(*a01, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc0))));
      HVX_Vector dh1 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d11), s11), xs);
      HVX_VectorPair eo1 = Q6_W_vdeal_VVR(dh1, dl11, -4);
      HVX_VectorPair sc1 = Q6_Wqf32_vmpy_VhfVhf(w_sc1, xc);
      *a11 = Q6_Vqf32_vadd_Vqf32Vqf32(*a11, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc1))));
      *a11 = Q6_Vqf32_vadd_Vqf32Vqf32(*a11, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc1)))); }
}

static __attribute__((always_inline)) inline void hvx_q4_sb64_2x3(
    HVX_Vector *a00, HVX_Vector *a01, HVX_Vector *a02,
    HVX_Vector *a10, HVX_Vector *a11, HVX_Vector *a12,
    const HVX_Vector * __restrict qv0, const HVX_Vector * __restrict qv1,
    const uint16_t * __restrict s0, const uint16_t * __restrict s1,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    HVX_Vector v_0f
) {
    HVX_Vector p0, p1, lo0, hi0, lo1, hi1, xl, xh;
    HVX_Vector d00, d01, d02, d10, d11, d12, s00, s01, s02, s10, s11, s12;

    p0 = qv0[0]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    p1 = qv1[0]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    xl = xt0[0]; xh = xt0[1]; d00 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d10 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
    xl = xt1[0]; xh = xt1[1]; d01 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d11 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
    xl = xt2[0]; xh = xt2[1]; d02 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d12 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);

    p0 = qv0[1]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    p1 = qv1[1]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    xl = xt0[2]; xh = xt0[3]; s00 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d00); s10 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d10);
    xl = xt1[2]; xh = xt1[3]; s01 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d01); s11 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d11);
    xl = xt2[2]; xh = xt2[3]; s02 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d02); s12 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d12);

    p0 = qv0[2]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    p1 = qv1[2]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    xl = xt0[4]; xh = xt0[5]; d00 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d10 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
    xl = xt1[4]; xh = xt1[5]; d01 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d11 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
    xl = xt2[4]; xh = xt2[5]; d02 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d12 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);

    p0 = qv0[3]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    p1 = qv1[3]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    HVX_Vector dl00, dl01, dl02, dl10, dl11, dl12;
    { HVX_Vector xs = xs0[0]; xl = xt0[6]; xh = xt0[7];
      dl00 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d00), s00), xs);
      dl10 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d10), s10), xs); }
    { HVX_Vector xs = xs1[0]; xl = xt1[6]; xh = xt1[7];
      dl01 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d01), s01), xs);
      dl11 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d11), s11), xs); }
    { HVX_Vector xs = xs2[0]; xl = xt2[6]; xh = xt2[7];
      dl02 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d02), s02), xs);
      dl12 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d12), s12), xs); }

    p0 = qv0[4]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    p1 = qv1[4]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    xl = xt0[8]; xh = xt0[9]; d00 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d10 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
    xl = xt1[8]; xh = xt1[9]; d01 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d11 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
    xl = xt2[8]; xh = xt2[9]; d02 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d12 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);

    p0 = qv0[5]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    p1 = qv1[5]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    xl = xt0[10]; xh = xt0[11]; s00 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d00); s10 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d10);
    xl = xt1[10]; xh = xt1[11]; s01 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d01); s11 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d11);
    xl = xt2[10]; xh = xt2[11]; s02 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d02); s12 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d12);

    p0 = qv0[6]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    p1 = qv1[6]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    xl = xt0[12]; xh = xt0[13]; d00 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d10 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
    xl = xt1[12]; xh = xt1[13]; d01 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d11 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
    xl = xt2[12]; xh = xt2[13]; d02 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d12 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);

    p0 = qv0[7]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    p1 = qv1[7]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    HVX_Vector w_sc0 = hvx_load_unaligned(s0);
    HVX_Vector w_sc1 = hvx_load_unaligned(s1);

    { HVX_Vector xs = xs0[1], xc = xc0[0]; xl = xt0[14]; xh = xt0[15];
      HVX_Vector dh0 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d00), s00), xs);
      HVX_VectorPair eo0 = Q6_W_vdeal_VVR(dh0, dl00, -4);
      HVX_VectorPair sc0 = Q6_Wqf32_vmpy_VhfVhf(w_sc0, xc);
      *a00 = Q6_Vqf32_vadd_Vqf32Vqf32(*a00, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc0))));
      *a00 = Q6_Vqf32_vadd_Vqf32Vqf32(*a00, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc0))));
      HVX_Vector dh1 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d10), s10), xs);
      HVX_VectorPair eo1 = Q6_W_vdeal_VVR(dh1, dl10, -4);
      HVX_VectorPair sc1 = Q6_Wqf32_vmpy_VhfVhf(w_sc1, xc);
      *a10 = Q6_Vqf32_vadd_Vqf32Vqf32(*a10, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc1))));
      *a10 = Q6_Vqf32_vadd_Vqf32Vqf32(*a10, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc1)))); }
    { HVX_Vector xs = xs1[1], xc = xc1[0]; xl = xt1[14]; xh = xt1[15];
      HVX_Vector dh0 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d01), s01), xs);
      HVX_VectorPair eo0 = Q6_W_vdeal_VVR(dh0, dl01, -4);
      HVX_VectorPair sc0 = Q6_Wqf32_vmpy_VhfVhf(w_sc0, xc);
      *a01 = Q6_Vqf32_vadd_Vqf32Vqf32(*a01, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc0))));
      *a01 = Q6_Vqf32_vadd_Vqf32Vqf32(*a01, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc0))));
      HVX_Vector dh1 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d11), s11), xs);
      HVX_VectorPair eo1 = Q6_W_vdeal_VVR(dh1, dl11, -4);
      HVX_VectorPair sc1 = Q6_Wqf32_vmpy_VhfVhf(w_sc1, xc);
      *a11 = Q6_Vqf32_vadd_Vqf32Vqf32(*a11, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc1))));
      *a11 = Q6_Vqf32_vadd_Vqf32Vqf32(*a11, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc1)))); }
    { HVX_Vector xs = xs2[1], xc = xc2[0]; xl = xt2[14]; xh = xt2[15];
      HVX_Vector dh0 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d02), s02), xs);
      HVX_VectorPair eo0 = Q6_W_vdeal_VVR(dh0, dl02, -4);
      HVX_VectorPair sc0 = Q6_Wqf32_vmpy_VhfVhf(w_sc0, xc);
      *a02 = Q6_Vqf32_vadd_Vqf32Vqf32(*a02, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc0))));
      *a02 = Q6_Vqf32_vadd_Vqf32Vqf32(*a02, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc0))));
      HVX_Vector dh1 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d12), s12), xs);
      HVX_VectorPair eo1 = Q6_W_vdeal_VVR(dh1, dl12, -4);
      HVX_VectorPair sc1 = Q6_Wqf32_vmpy_VhfVhf(w_sc1, xc);
      *a12 = Q6_Vqf32_vadd_Vqf32Vqf32(*a12, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc1))));
      *a12 = Q6_Vqf32_vadd_Vqf32Vqf32(*a12, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc1)))); }
}

static __attribute__((always_inline)) inline void hvx_q4_tail2_2x2(
    HVX_Vector *a00, HVX_Vector *a01,
    HVX_Vector *a10, HVX_Vector *a11,
    const HVX_Vector * __restrict qv0, const HVX_Vector * __restrict qv1,
    HVX_Vector w_sc0, HVX_Vector w_sc1,
    const HVX_Vector * __restrict xt0, HVX_Vector xs0, HVX_Vector xc0,
    const HVX_Vector * __restrict xt1, HVX_Vector xs1, HVX_Vector xc1,
    HVX_Vector v_0f, HVX_Vector v_zero
) {
    HVX_Vector p0 = qv0[0], lo0 = Q6_V_vand_VV(p0, v_0f), hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    HVX_Vector p1 = qv1[0], lo1 = Q6_V_vand_VV(p1, v_0f), hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    HVX_Vector xl, xh, d00, d01, d10, d11;
    xl = xt0[0]; xh = xt0[1]; d00 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d10 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
    xl = xt1[0]; xh = xt1[1]; d01 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d11 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);

    p0 = qv0[1]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    p1 = qv1[1]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    { xl = xt0[2]; xh = xt0[3];
      HVX_Vector dl0 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d00, hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), v_zero, v_zero), xs0);
      HVX_VectorPair eo0 = Q6_W_vdeal_VVR(v_zero, dl0, -4);
      HVX_VectorPair sc0 = Q6_Wqf32_vmpy_VhfVhf(w_sc0, xc0);
      *a00 = Q6_Vqf32_vadd_Vqf32Vqf32(*a00, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc0))));
      *a00 = Q6_Vqf32_vadd_Vqf32Vqf32(*a00, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc0))));
      HVX_Vector dl1 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d10, hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), v_zero, v_zero), xs0);
      HVX_VectorPair eo1 = Q6_W_vdeal_VVR(v_zero, dl1, -4);
      HVX_VectorPair sc1 = Q6_Wqf32_vmpy_VhfVhf(w_sc1, xc0);
      *a10 = Q6_Vqf32_vadd_Vqf32Vqf32(*a10, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc1))));
      *a10 = Q6_Vqf32_vadd_Vqf32Vqf32(*a10, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc1)))); }
    { xl = xt1[2]; xh = xt1[3];
      HVX_Vector dl0 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d01, hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), v_zero, v_zero), xs1);
      HVX_VectorPair eo0 = Q6_W_vdeal_VVR(v_zero, dl0, -4);
      HVX_VectorPair sc0 = Q6_Wqf32_vmpy_VhfVhf(w_sc0, xc1);
      *a01 = Q6_Vqf32_vadd_Vqf32Vqf32(*a01, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc0))));
      *a01 = Q6_Vqf32_vadd_Vqf32Vqf32(*a01, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc0))));
      HVX_Vector dl1 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d11, hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), v_zero, v_zero), xs1);
      HVX_VectorPair eo1 = Q6_W_vdeal_VVR(v_zero, dl1, -4);
      HVX_VectorPair sc1 = Q6_Wqf32_vmpy_VhfVhf(w_sc1, xc1);
      *a11 = Q6_Vqf32_vadd_Vqf32Vqf32(*a11, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc1))));
      *a11 = Q6_Vqf32_vadd_Vqf32Vqf32(*a11, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc1)))); }
}

static __attribute__((always_inline)) inline void hvx_q4_tail2_2x3(
    HVX_Vector *a00, HVX_Vector *a01, HVX_Vector *a02,
    HVX_Vector *a10, HVX_Vector *a11, HVX_Vector *a12,
    const HVX_Vector * __restrict qv0, const HVX_Vector * __restrict qv1,
    HVX_Vector w_sc0, HVX_Vector w_sc1,
    const HVX_Vector * __restrict xt0, HVX_Vector xs0, HVX_Vector xc0,
    const HVX_Vector * __restrict xt1, HVX_Vector xs1, HVX_Vector xc1,
    const HVX_Vector * __restrict xt2, HVX_Vector xs2, HVX_Vector xc2,
    HVX_Vector v_0f, HVX_Vector v_zero
) {
    HVX_Vector p0 = qv0[0], lo0 = Q6_V_vand_VV(p0, v_0f), hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    HVX_Vector p1 = qv1[0], lo1 = Q6_V_vand_VV(p1, v_0f), hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    HVX_Vector xl, xh, d00, d01, d02, d10, d11, d12;
    xl = xt0[0]; xh = xt0[1]; d00 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d10 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
    xl = xt1[0]; xh = xt1[1]; d01 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d11 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
    xl = xt2[0]; xh = xt2[1]; d02 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d12 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);

    p0 = qv0[1]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    p1 = qv1[1]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    { xl = xt0[2]; xh = xt0[3];
      HVX_Vector dl0 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d00, hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), v_zero, v_zero), xs0);
      HVX_VectorPair eo0 = Q6_W_vdeal_VVR(v_zero, dl0, -4);
      HVX_VectorPair sc0 = Q6_Wqf32_vmpy_VhfVhf(w_sc0, xc0);
      *a00 = Q6_Vqf32_vadd_Vqf32Vqf32(*a00, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc0))));
      *a00 = Q6_Vqf32_vadd_Vqf32Vqf32(*a00, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc0))));
      HVX_Vector dl1 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d10, hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), v_zero, v_zero), xs0);
      HVX_VectorPair eo1 = Q6_W_vdeal_VVR(v_zero, dl1, -4);
      HVX_VectorPair sc1 = Q6_Wqf32_vmpy_VhfVhf(w_sc1, xc0);
      *a10 = Q6_Vqf32_vadd_Vqf32Vqf32(*a10, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc1))));
      *a10 = Q6_Vqf32_vadd_Vqf32Vqf32(*a10, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc1)))); }
    { xl = xt1[2]; xh = xt1[3];
      HVX_Vector dl0 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d01, hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), v_zero, v_zero), xs1);
      HVX_VectorPair eo0 = Q6_W_vdeal_VVR(v_zero, dl0, -4);
      HVX_VectorPair sc0 = Q6_Wqf32_vmpy_VhfVhf(w_sc0, xc1);
      *a01 = Q6_Vqf32_vadd_Vqf32Vqf32(*a01, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc0))));
      *a01 = Q6_Vqf32_vadd_Vqf32Vqf32(*a01, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc0))));
      HVX_Vector dl1 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d11, hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), v_zero, v_zero), xs1);
      HVX_VectorPair eo1 = Q6_W_vdeal_VVR(v_zero, dl1, -4);
      HVX_VectorPair sc1 = Q6_Wqf32_vmpy_VhfVhf(w_sc1, xc1);
      *a11 = Q6_Vqf32_vadd_Vqf32Vqf32(*a11, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc1))));
      *a11 = Q6_Vqf32_vadd_Vqf32Vqf32(*a11, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc1)))); }
    { xl = xt2[2]; xh = xt2[3];
      HVX_Vector dl0 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d02, hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), v_zero, v_zero), xs2);
      HVX_VectorPair eo0 = Q6_W_vdeal_VVR(v_zero, dl0, -4);
      HVX_VectorPair sc0 = Q6_Wqf32_vmpy_VhfVhf(w_sc0, xc2);
      *a02 = Q6_Vqf32_vadd_Vqf32Vqf32(*a02, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc0))));
      *a02 = Q6_Vqf32_vadd_Vqf32Vqf32(*a02, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc0))));
      HVX_Vector dl1 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d12, hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), v_zero, v_zero), xs2);
      HVX_VectorPair eo1 = Q6_W_vdeal_VVR(v_zero, dl1, -4);
      HVX_VectorPair sc1 = Q6_Wqf32_vmpy_VhfVhf(w_sc1, xc2);
      *a12 = Q6_Vqf32_vadd_Vqf32Vqf32(*a12, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc1))));
      *a12 = Q6_Vqf32_vadd_Vqf32Vqf32(*a12, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc1)))); }
}

static __attribute__((always_inline)) inline void hvx_q4_tail4_2x2(
    HVX_Vector *a00, HVX_Vector *a01,
    HVX_Vector *a10, HVX_Vector *a11,
    const HVX_Vector * __restrict qv0, const HVX_Vector * __restrict qv1,
    HVX_Vector w_sc0, HVX_Vector w_sc1,
    const HVX_Vector * __restrict xt0, HVX_Vector xs0, HVX_Vector xc0,
    const HVX_Vector * __restrict xt1, HVX_Vector xs1, HVX_Vector xc1,
    HVX_Vector v_0f, HVX_Vector v_zero
) {
    HVX_Vector p0, p1, lo0, hi0, lo1, hi1, xl, xh;
    HVX_Vector d00, d01, d10, d11, s00, s01, s10, s11;

    p0 = qv0[0]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    p1 = qv1[0]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    xl = xt0[0]; xh = xt0[1]; d00 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d10 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
    xl = xt1[0]; xh = xt1[1]; d01 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d11 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);

    p0 = qv0[1]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    p1 = qv1[1]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    xl = xt0[2]; xh = xt0[3]; s00 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d00); s10 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d10);
    xl = xt1[2]; xh = xt1[3]; s01 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d01); s11 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d11);

    p0 = qv0[2]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    p1 = qv1[2]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    xl = xt0[4]; xh = xt0[5]; d00 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d10 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
    xl = xt1[4]; xh = xt1[5]; d01 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d11 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);

    p0 = qv0[3]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    p1 = qv1[3]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    { xl = xt0[6]; xh = xt0[7];
      HVX_Vector dl0 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d00), s00), xs0);
      HVX_VectorPair eo0 = Q6_W_vdeal_VVR(v_zero, dl0, -4);
      HVX_VectorPair sc0 = Q6_Wqf32_vmpy_VhfVhf(w_sc0, xc0);
      *a00 = Q6_Vqf32_vadd_Vqf32Vqf32(*a00, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc0))));
      *a00 = Q6_Vqf32_vadd_Vqf32Vqf32(*a00, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc0))));
      HVX_Vector dl1 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d10), s10), xs0);
      HVX_VectorPair eo1 = Q6_W_vdeal_VVR(v_zero, dl1, -4);
      HVX_VectorPair sc1 = Q6_Wqf32_vmpy_VhfVhf(w_sc1, xc0);
      *a10 = Q6_Vqf32_vadd_Vqf32Vqf32(*a10, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc1))));
      *a10 = Q6_Vqf32_vadd_Vqf32Vqf32(*a10, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc1)))); }
    { xl = xt1[6]; xh = xt1[7];
      HVX_Vector dl0 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d01), s01), xs1);
      HVX_VectorPair eo0 = Q6_W_vdeal_VVR(v_zero, dl0, -4);
      HVX_VectorPair sc0 = Q6_Wqf32_vmpy_VhfVhf(w_sc0, xc1);
      *a01 = Q6_Vqf32_vadd_Vqf32Vqf32(*a01, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc0))));
      *a01 = Q6_Vqf32_vadd_Vqf32Vqf32(*a01, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc0))));
      HVX_Vector dl1 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d11), s11), xs1);
      HVX_VectorPair eo1 = Q6_W_vdeal_VVR(v_zero, dl1, -4);
      HVX_VectorPair sc1 = Q6_Wqf32_vmpy_VhfVhf(w_sc1, xc1);
      *a11 = Q6_Vqf32_vadd_Vqf32Vqf32(*a11, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc1))));
      *a11 = Q6_Vqf32_vadd_Vqf32Vqf32(*a11, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc1)))); }
}

static __attribute__((always_inline)) inline void hvx_q4_tail4_2x3(
    HVX_Vector *a00, HVX_Vector *a01, HVX_Vector *a02,
    HVX_Vector *a10, HVX_Vector *a11, HVX_Vector *a12,
    const HVX_Vector * __restrict qv0, const HVX_Vector * __restrict qv1,
    HVX_Vector w_sc0, HVX_Vector w_sc1,
    const HVX_Vector * __restrict xt0, HVX_Vector xs0, HVX_Vector xc0,
    const HVX_Vector * __restrict xt1, HVX_Vector xs1, HVX_Vector xc1,
    const HVX_Vector * __restrict xt2, HVX_Vector xs2, HVX_Vector xc2,
    HVX_Vector v_0f, HVX_Vector v_zero
) {
    HVX_Vector p0, p1, lo0, hi0, lo1, hi1, xl, xh;
    HVX_Vector d00, d01, d02, d10, d11, d12, s00, s01, s02, s10, s11, s12;

    p0 = qv0[0]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    p1 = qv1[0]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    xl = xt0[0]; xh = xt0[1]; d00 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d10 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
    xl = xt1[0]; xh = xt1[1]; d01 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d11 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
    xl = xt2[0]; xh = xt2[1]; d02 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d12 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);

    p0 = qv0[1]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    p1 = qv1[1]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    xl = xt0[2]; xh = xt0[3]; s00 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d00); s10 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d10);
    xl = xt1[2]; xh = xt1[3]; s01 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d01); s11 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d11);
    xl = xt2[2]; xh = xt2[3]; s02 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d02); s12 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d12);

    p0 = qv0[2]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    p1 = qv1[2]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    xl = xt0[4]; xh = xt0[5]; d00 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d10 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
    xl = xt1[4]; xh = xt1[5]; d01 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d11 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
    xl = xt2[4]; xh = xt2[5]; d02 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d12 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);

    p0 = qv0[3]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    p1 = qv1[3]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    { xl = xt0[6]; xh = xt0[7];
      HVX_Vector dl0 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d00), s00), xs0);
      HVX_VectorPair eo0 = Q6_W_vdeal_VVR(v_zero, dl0, -4);
      HVX_VectorPair sc0 = Q6_Wqf32_vmpy_VhfVhf(w_sc0, xc0);
      *a00 = Q6_Vqf32_vadd_Vqf32Vqf32(*a00, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc0))));
      *a00 = Q6_Vqf32_vadd_Vqf32Vqf32(*a00, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc0))));
      HVX_Vector dl1 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d10), s10), xs0);
      HVX_VectorPair eo1 = Q6_W_vdeal_VVR(v_zero, dl1, -4);
      HVX_VectorPair sc1 = Q6_Wqf32_vmpy_VhfVhf(w_sc1, xc0);
      *a10 = Q6_Vqf32_vadd_Vqf32Vqf32(*a10, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc1))));
      *a10 = Q6_Vqf32_vadd_Vqf32Vqf32(*a10, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc1)))); }
    { xl = xt1[6]; xh = xt1[7];
      HVX_Vector dl0 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d01), s01), xs1);
      HVX_VectorPair eo0 = Q6_W_vdeal_VVR(v_zero, dl0, -4);
      HVX_VectorPair sc0 = Q6_Wqf32_vmpy_VhfVhf(w_sc0, xc1);
      *a01 = Q6_Vqf32_vadd_Vqf32Vqf32(*a01, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc0))));
      *a01 = Q6_Vqf32_vadd_Vqf32Vqf32(*a01, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc0))));
      HVX_Vector dl1 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d11), s11), xs1);
      HVX_VectorPair eo1 = Q6_W_vdeal_VVR(v_zero, dl1, -4);
      HVX_VectorPair sc1 = Q6_Wqf32_vmpy_VhfVhf(w_sc1, xc1);
      *a11 = Q6_Vqf32_vadd_Vqf32Vqf32(*a11, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc1))));
      *a11 = Q6_Vqf32_vadd_Vqf32Vqf32(*a11, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc1)))); }
    { xl = xt2[6]; xh = xt2[7];
      HVX_Vector dl0 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d02), s02), xs2);
      HVX_VectorPair eo0 = Q6_W_vdeal_VVR(v_zero, dl0, -4);
      HVX_VectorPair sc0 = Q6_Wqf32_vmpy_VhfVhf(w_sc0, xc2);
      *a02 = Q6_Vqf32_vadd_Vqf32Vqf32(*a02, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc0))));
      *a02 = Q6_Vqf32_vadd_Vqf32Vqf32(*a02, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc0))));
      HVX_Vector dl1 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d12), s12), xs2);
      HVX_VectorPair eo1 = Q6_W_vdeal_VVR(v_zero, dl1, -4);
      HVX_VectorPair sc1 = Q6_Wqf32_vmpy_VhfVhf(w_sc1, xc2);
      *a12 = Q6_Vqf32_vadd_Vqf32Vqf32(*a12, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc1))));
      *a12 = Q6_Vqf32_vadd_Vqf32Vqf32(*a12, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc1)))); }
}

// Standalone zero-spill 2-row sb64 inner loop cores (2x2 = 42.0 pkts/row 0 spills, 2x3 = 68.0 pkts/row)
__attribute__((noinline))
static void q4_2row_sb64_2x2_core(
    const HVX_Vector * __restrict qv0, const HVX_Vector * __restrict qv1,
    const uint16_t * __restrict s0, const uint16_t * __restrict s1,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    uint32_t n_blk64, HVX_Vector * __restrict out_a
) {
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
    HVX_Vector a00 = v_zero, a01 = v_zero, a10 = v_zero, a11 = v_zero;
    for (uint32_t sb = 0; sb < n_blk64; sb++) {
        uint32_t b = sb << 3, xb = sb << 4;
        hvx_q4_sb64_2x2(&a00, &a01, &a10, &a11, qv0 + b, qv1 + b, s0 + (sb << 6), s1 + (sb << 6),
            xt0 + xb, xs0 + (sb << 1), xc0 + sb, xt1 + xb, xs1 + (sb << 1), xc1 + sb, v_0f);
    }
    out_a[0] = a00; out_a[1] = a01; out_a[2] = a10; out_a[3] = a11;
}

__attribute__((noinline))
static void q4_2row_sb64_2x3_core(
    const HVX_Vector * __restrict qv0, const HVX_Vector * __restrict qv1,
    const uint16_t * __restrict s0, const uint16_t * __restrict s1,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    uint32_t n_blk64, HVX_Vector * __restrict out_a
) {
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
    HVX_Vector a00 = v_zero, a01 = v_zero, a02 = v_zero;
    HVX_Vector a10 = v_zero, a11 = v_zero, a12 = v_zero;
    for (uint32_t sb = 0; sb < n_blk64; sb++) {
        uint32_t b = sb << 3, xb = sb << 4;
        hvx_q4_sb64_2x3(&a00, &a01, &a02, &a10, &a11, &a12, qv0 + b, qv1 + b, s0 + (sb << 6), s1 + (sb << 6),
            xt0 + xb, xs0 + (sb << 1), xc0 + sb, xt1 + xb, xs1 + (sb << 1), xc1 + sb,
            xt2 + xb, xs2 + (sb << 1), xc2 + sb, v_0f);
    }
    out_a[0] = a00; out_a[1] = a01; out_a[2] = a02;
    out_a[3] = a10; out_a[4] = a11; out_a[5] = a12;
}

// Specialized zero-spill 2-row loops for cols == 2560 (n_blk64 == 1, rem_hvx == 2)
__attribute__((noinline))
static void q4_2row_2560_2x2_loop(
    const HVX_Vector * __restrict qv, const uint16_t * __restrict sc,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    HVX_Vector v_tail_mask, uint32_t n_pairs, float * __restrict out, uint32_t rows, uint32_t t0, uint32_t r0
) {
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
    HVX_Vector xs0_2 = xs0[2], xc0_1 = xc0[1];
    HVX_Vector xs1_2 = xs1[2], xc1_1 = xc1[1];
    uint32_t r = r0;
    for (uint32_t p = 0; p < n_pairs; p++, qv += 20u, sc += 160u, r += 2u) {
        const HVX_Vector *qv0 = qv, *qv1 = qv + 10u;
        const uint16_t *s0 = sc, *s1 = sc + 80u;
        HVX_Vector a00 = v_zero, a01 = v_zero, a10 = v_zero, a11 = v_zero;
        hvx_q4_sb64_2x2(&a00, &a01, &a10, &a11, qv0, qv1, s0, s1, xt0, xs0, xc0, xt1, xs1, xc1, v_0f);
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0 + 64u), v_tail_mask);
        HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(s1 + 64u), v_tail_mask);
        hvx_q4_tail2_2x2(&a00, &a01, &a10, &a11, qv0 + 8u, qv1 + 8u, ws0, ws1,
            xt0 + 16u, xs0_2, xc0_1, xt1 + 16u, xs1_2, xc1_1, v_0f, v_zero);
        hvx_reduce2_qf32_store(a00, a01, &out[(size_t)(t0 + 0u) * rows + r + 0u], &out[(size_t)(t0 + 1u) * rows + r + 0u]);
        hvx_reduce2_qf32_store(a10, a11, &out[(size_t)(t0 + 0u) * rows + r + 1u], &out[(size_t)(t0 + 1u) * rows + r + 1u]);
    }
}

__attribute__((noinline))
static void q4_2row_2560_2x3_loop(
    const HVX_Vector * __restrict qv, const uint16_t * __restrict sc,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    HVX_Vector v_tail_mask, uint32_t n_pairs, float * __restrict out, uint32_t rows, uint32_t t0, uint32_t r0
) {
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
    uint32_t r = r0;
    for (uint32_t p = 0; p < n_pairs; p++, qv += 20u, sc += 160u, r += 2u) {
        const HVX_Vector *qv0 = qv, *qv1 = qv + 10u;
        const uint16_t *s0 = sc, *s1 = sc + 80u;
        HVX_Vector a00 = v_zero, a01 = v_zero, a02 = v_zero;
        HVX_Vector a10 = v_zero, a11 = v_zero, a12 = v_zero;
        hvx_q4_sb64_2x3(&a00, &a01, &a02, &a10, &a11, &a12, qv0, qv1, s0, s1,
            xt0, xs0, xc0, xt1, xs1, xc1, xt2, xs2, xc2, v_0f);
#ifndef AEGON_HVX_HOST_EMU
        __asm__ volatile("" : "+r"(qv0), "+r"(qv1), "+r"(s0), "+r"(s1));
#endif
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0 + 64u), v_tail_mask);
        HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(s1 + 64u), v_tail_mask);
        hvx_q4_tail2_2x3(&a00, &a01, &a02, &a10, &a11, &a12, qv0 + 8u, qv1 + 8u, ws0, ws1,
            xt0 + 16u, xs0[2], xc0[1], xt1 + 16u, xs1[2], xc1[1], xt2 + 16u, xs2[2], xc2[1], v_0f, v_zero);
        hvx_reduce4_qf32_store_rem(a00, a01, a02, v_zero, out, rows, t0, r + 0u, 3u);
        hvx_reduce4_qf32_store_rem(a10, a11, a12, v_zero, out, rows, t0, r + 1u, 3u);
    }
}

// Specialized zero-spill 2-row loops for cols == 1536 (n_blk64 == 0, rem_hvx == 6)
// Exact direct Q6_Vqf32_vadd_Vqf32Vqf32(pe, po) (NO v_zero!) matching run_q4_gemv_soa_1536 bit-for-bit!
__attribute__((noinline))
static void q4_2row_1536_2x2_loop(
    const HVX_Vector * __restrict qv, const uint16_t * __restrict sc,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    HVX_Vector v_tail_mask, uint32_t n_pairs, float * __restrict out, uint32_t rows, uint32_t t0, uint32_t r0
) {
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
    uint32_t r = r0;
    for (uint32_t p = 0; p < n_pairs; p++, qv += 12u, sc += 96u, r += 2u) {
        const HVX_Vector *qv0 = qv, *qv1 = qv + 6u;
        HVX_Vector p0, p1, lo0, hi0, lo1, hi1, xl, xh;
        HVX_Vector d00, d01, d10, d11, s00, s01, s10, s11;

        p0 = qv0[0]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
        p1 = qv1[0]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
        xl = xt0[0]; xh = xt0[1]; d00 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d10 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
        xl = xt1[0]; xh = xt1[1]; d01 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d11 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);

        p0 = qv0[1]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
        p1 = qv1[1]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
        xl = xt0[2]; xh = xt0[3]; s00 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d00); s10 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d10);
        xl = xt1[2]; xh = xt1[3]; s01 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d01); s11 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d11);

        p0 = qv0[2]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
        p1 = qv1[2]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
        xl = xt0[4]; xh = xt0[5]; d00 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d10 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
        xl = xt1[4]; xh = xt1[5]; d01 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d11 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);

        p0 = qv0[3]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
        p1 = qv1[3]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
        HVX_Vector dl00, dl01, dl10, dl11;
        { HVX_Vector xs = xs0[0]; xl = xt0[6]; xh = xt0[7];
          dl00 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d00), s00), xs);
          dl10 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d10), s10), xs); }
        { HVX_Vector xs = xs1[0]; xl = xt1[6]; xh = xt1[7];
          dl01 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d01), s01), xs);
          dl11 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d11), s11), xs); }

        p0 = qv0[4]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
        p1 = qv1[4]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
        xl = xt0[8]; xh = xt0[9]; d00 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d10 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
        xl = xt1[8]; xh = xt1[9]; d01 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d11 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);

        p0 = qv0[5]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
        p1 = qv1[5]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
        HVX_Vector w_sc0 = Q6_V_vand_VV(hvx_load_unaligned(sc), v_tail_mask);
        HVX_Vector w_sc1 = Q6_V_vand_VV(hvx_load_unaligned(sc + 48u), v_tail_mask);
        HVX_Vector a00, a01, a10, a11;
        { HVX_Vector xs = xs0[1], xc = xc0[0]; xl = xt0[10]; xh = xt0[11];
          HVX_Vector dh0 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d00, hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), v_zero, v_zero), xs);
          HVX_VectorPair eo0 = Q6_W_vdeal_VVR(dh0, dl00, -4);
          HVX_VectorPair sc0 = Q6_Wqf32_vmpy_VhfVhf(w_sc0, xc);
          a00 = Q6_Vqf32_vadd_Vqf32Vqf32(
              Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc0))),
              Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc0))));
          HVX_Vector dh1 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d10, hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), v_zero, v_zero), xs);
          HVX_VectorPair eo1 = Q6_W_vdeal_VVR(dh1, dl10, -4);
          HVX_VectorPair sc1 = Q6_Wqf32_vmpy_VhfVhf(w_sc1, xc);
          a10 = Q6_Vqf32_vadd_Vqf32Vqf32(
              Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc1))),
              Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc1)))); }
        { HVX_Vector xs = xs1[1], xc = xc1[0]; xl = xt1[10]; xh = xt1[11];
          HVX_Vector dh0 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d01, hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), v_zero, v_zero), xs);
          HVX_VectorPair eo0 = Q6_W_vdeal_VVR(dh0, dl01, -4);
          HVX_VectorPair sc0 = Q6_Wqf32_vmpy_VhfVhf(w_sc0, xc);
          a01 = Q6_Vqf32_vadd_Vqf32Vqf32(
              Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc0))),
              Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc0))));
          HVX_Vector dh1 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d11, hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), v_zero, v_zero), xs);
          HVX_VectorPair eo1 = Q6_W_vdeal_VVR(dh1, dl11, -4);
          HVX_VectorPair sc1 = Q6_Wqf32_vmpy_VhfVhf(w_sc1, xc);
          a11 = Q6_Vqf32_vadd_Vqf32Vqf32(
              Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc1))),
              Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc1)))); }
        hvx_reduce2_qf32_store(a00, a01, &out[(size_t)(t0 + 0u) * rows + r + 0u], &out[(size_t)(t0 + 1u) * rows + r + 0u]);
        hvx_reduce2_qf32_store(a10, a11, &out[(size_t)(t0 + 0u) * rows + r + 1u], &out[(size_t)(t0 + 1u) * rows + r + 1u]);
    }
}

__attribute__((noinline))
static void q4_2row_1536_2x3_loop(
    const HVX_Vector * __restrict qv, const uint16_t * __restrict sc,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    HVX_Vector v_tail_mask, uint32_t n_pairs, float * __restrict out, uint32_t rows, uint32_t t0, uint32_t r0
) {
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
    uint32_t r = r0;
    for (uint32_t p = 0; p < n_pairs; p++, qv += 12u, sc += 96u, r += 2u) {
        const HVX_Vector *qv0 = qv, *qv1 = qv + 6u;
        HVX_Vector p0, p1, lo0, hi0, lo1, hi1, xl, xh;
        HVX_Vector d00, d01, d02, d10, d11, d12, s00, s01, s02, s10, s11, s12;

        p0 = qv0[0]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
        p1 = qv1[0]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
        xl = xt0[0]; xh = xt0[1]; d00 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d10 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
        xl = xt1[0]; xh = xt1[1]; d01 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d11 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
        xl = xt2[0]; xh = xt2[1]; d02 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d12 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);

        p0 = qv0[1]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
        p1 = qv1[1]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
        xl = xt0[2]; xh = xt0[3]; s00 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d00); s10 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d10);
        xl = xt1[2]; xh = xt1[3]; s01 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d01); s11 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d11);
        xl = xt2[2]; xh = xt2[3]; s02 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d02); s12 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d12);

        p0 = qv0[2]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
        p1 = qv1[2]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
        xl = xt0[4]; xh = xt0[5]; d00 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d10 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
        xl = xt1[4]; xh = xt1[5]; d01 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d11 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
        xl = xt2[4]; xh = xt2[5]; d02 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d12 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);

        p0 = qv0[3]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
        p1 = qv1[3]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
        HVX_Vector dl00, dl01, dl02, dl10, dl11, dl12;
        { HVX_Vector xs = xs0[0]; xl = xt0[6]; xh = xt0[7];
          dl00 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d00), s00), xs);
          dl10 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d10), s10), xs); }
        { HVX_Vector xs = xs1[0]; xl = xt1[6]; xh = xt1[7];
          dl01 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d01), s01), xs);
          dl11 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d11), s11), xs); }
        { HVX_Vector xs = xs2[0]; xl = xt2[6]; xh = xt2[7];
          dl02 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d02), s02), xs);
          dl12 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d12), s12), xs); }

        p0 = qv0[4]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
        p1 = qv1[4]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
        xl = xt0[8]; xh = xt0[9]; d00 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d10 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
        xl = xt1[8]; xh = xt1[9]; d01 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d11 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
        xl = xt2[8]; xh = xt2[9]; d02 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d12 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);

        p0 = qv0[5]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
        p1 = qv1[5]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
        HVX_Vector w_sc0 = Q6_V_vand_VV(hvx_load_unaligned(sc), v_tail_mask);
        HVX_Vector w_sc1 = Q6_V_vand_VV(hvx_load_unaligned(sc + 48u), v_tail_mask);
        HVX_Vector a00, a01, a02, a10, a11, a12;
        { HVX_Vector xs = xs0[1], xc = xc0[0]; xl = xt0[10]; xh = xt0[11];
          HVX_Vector dh0 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d00, hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), v_zero, v_zero), xs);
          HVX_VectorPair eo0 = Q6_W_vdeal_VVR(dh0, dl00, -4);
          HVX_VectorPair sc0 = Q6_Wqf32_vmpy_VhfVhf(w_sc0, xc);
          a00 = Q6_Vqf32_vadd_Vqf32Vqf32(
              Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc0))),
              Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc0))));
          HVX_Vector dh1 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d10, hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), v_zero, v_zero), xs);
          HVX_VectorPair eo1 = Q6_W_vdeal_VVR(dh1, dl10, -4);
          HVX_VectorPair sc1 = Q6_Wqf32_vmpy_VhfVhf(w_sc1, xc);
          a10 = Q6_Vqf32_vadd_Vqf32Vqf32(
              Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc1))),
              Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc1)))); }
        { HVX_Vector xs = xs1[1], xc = xc1[0]; xl = xt1[10]; xh = xt1[11];
          HVX_Vector dh0 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d01, hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), v_zero, v_zero), xs);
          HVX_VectorPair eo0 = Q6_W_vdeal_VVR(dh0, dl01, -4);
          HVX_VectorPair sc0 = Q6_Wqf32_vmpy_VhfVhf(w_sc0, xc);
          a01 = Q6_Vqf32_vadd_Vqf32Vqf32(
              Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc0))),
              Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc0))));
          HVX_Vector dh1 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d11, hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), v_zero, v_zero), xs);
          HVX_VectorPair eo1 = Q6_W_vdeal_VVR(dh1, dl11, -4);
          HVX_VectorPair sc1 = Q6_Wqf32_vmpy_VhfVhf(w_sc1, xc);
          a11 = Q6_Vqf32_vadd_Vqf32Vqf32(
              Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc1))),
              Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc1)))); }
        { HVX_Vector xs = xs2[1], xc = xc2[0]; xl = xt2[10]; xh = xt2[11];
          HVX_Vector dh0 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d02, hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), v_zero, v_zero), xs);
          HVX_VectorPair eo0 = Q6_W_vdeal_VVR(dh0, dl02, -4);
          HVX_VectorPair sc0 = Q6_Wqf32_vmpy_VhfVhf(w_sc0, xc);
          a02 = Q6_Vqf32_vadd_Vqf32Vqf32(
              Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc0))),
              Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc0))));
          HVX_Vector dh1 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d12, hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), v_zero, v_zero), xs);
          HVX_VectorPair eo1 = Q6_W_vdeal_VVR(dh1, dl12, -4);
          HVX_VectorPair sc1 = Q6_Wqf32_vmpy_VhfVhf(w_sc1, xc);
          a12 = Q6_Vqf32_vadd_Vqf32Vqf32(
              Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc1))),
              Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc1)))); }
        hvx_reduce4_qf32_store_rem(a00, a01, a02, v_zero, out, rows, t0, r + 0u, 3u);
        hvx_reduce4_qf32_store_rem(a10, a11, a12, v_zero, out, rows, t0, r + 1u, 3u);
    }
}

// Fast exact 2-row batched Q4 GEMM for cols == 512 (n_blk64 == 0, rem_hvx == 2, e.g. Qwen4 shexp_down)
// Exact direct Q6_Vqf32_vadd_Vqf32Vqf32(pe, po) matching hvx_accum_tail_gen(..., is_first=1) bit-for-bit!
__attribute__((noinline))
static void q4_2row_512_2x2_loop(
    const HVX_Vector * __restrict qv, const uint16_t * __restrict sc,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    HVX_Vector v_tail_mask, uint32_t n_pairs, float * __restrict out, uint32_t out_stride, uint32_t t0, uint32_t r0
) {
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
    HVX_Vector x0_l0 = xt0[0], x0_h0 = xt0[1], x0_l1 = xt0[2], x0_h1 = xt0[3];
    HVX_Vector x1_l0 = xt1[0], x1_h0 = xt1[1], x1_l1 = xt1[2], x1_h1 = xt1[3];
    HVX_Vector s0_v = xs0[0], c0_v = xc0[0];
    HVX_Vector s1_v = xs1[0], c1_v = xc1[0];
    uint32_t r = r0;
    for (uint32_t p = 0; p < n_pairs; p++, qv += 4u, sc += 32u, r += 2u) {
        HVX_Vector p0, p1, lo0, hi0, lo1, hi1;
        p0 = qv[0]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
        p1 = qv[2]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
        HVX_Vector d00 = hvx_q4_dot8_unpacked_raw(lo0, hi0, x0_l0, x0_h0);
        HVX_Vector d10 = hvx_q4_dot8_unpacked_raw(lo1, hi1, x0_l0, x0_h0);
        HVX_Vector d01 = hvx_q4_dot8_unpacked_raw(lo0, hi0, x1_l0, x1_h0);
        HVX_Vector d11 = hvx_q4_dot8_unpacked_raw(lo1, hi1, x1_l0, x1_h0);

        p0 = qv[1]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
        p1 = qv[3]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
        HVX_Vector dl00 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d00, hvx_q4_dot8_unpacked_raw(lo0, hi0, x0_l1, x0_h1), v_zero, v_zero), s0_v);
        HVX_Vector dl10 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d10, hvx_q4_dot8_unpacked_raw(lo1, hi1, x0_l1, x0_h1), v_zero, v_zero), s0_v);
        HVX_Vector dl01 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d01, hvx_q4_dot8_unpacked_raw(lo0, hi0, x1_l1, x1_h1), v_zero, v_zero), s1_v);
        HVX_Vector dl11 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d11, hvx_q4_dot8_unpacked_raw(lo1, hi1, x1_l1, x1_h1), v_zero, v_zero), s1_v);

        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(sc), v_tail_mask);
        HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(sc + 16u), v_tail_mask);
        HVX_Vector a00, a01, a10, a11;
        {
            HVX_VectorPair eo = Q6_W_vdeal_VVR(v_zero, dl00, -4);
            HVX_VectorPair sc_eo = Q6_Wqf32_vmpy_VhfVhf(ws0, c0_v);
            a00 = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_eo))),
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_eo))));
        }
        {
            HVX_VectorPair eo = Q6_W_vdeal_VVR(v_zero, dl01, -4);
            HVX_VectorPair sc_eo = Q6_Wqf32_vmpy_VhfVhf(ws0, c1_v);
            a01 = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_eo))),
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_eo))));
        }
        {
            HVX_VectorPair eo = Q6_W_vdeal_VVR(v_zero, dl10, -4);
            HVX_VectorPair sc_eo = Q6_Wqf32_vmpy_VhfVhf(ws1, c0_v);
            a10 = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_eo))),
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_eo))));
        }
        {
            HVX_VectorPair eo = Q6_W_vdeal_VVR(v_zero, dl11, -4);
            HVX_VectorPair sc_eo = Q6_Wqf32_vmpy_VhfVhf(ws1, c1_v);
            a11 = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_eo))),
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_eo))));
        }
        hvx_reduce2_qf32_store(a00, a01, &out[(size_t)(t0 + 0u) * out_stride + r + 0u], &out[(size_t)(t0 + 1u) * out_stride + r + 0u]);
        hvx_reduce2_qf32_store(a10, a11, &out[(size_t)(t0 + 0u) * out_stride + r + 1u], &out[(size_t)(t0 + 1u) * out_stride + r + 1u]);
    }
}

__attribute__((noinline))
static void q4_2row_512_2x3_loop(
    const HVX_Vector * __restrict qv, const uint16_t * __restrict sc,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    HVX_Vector v_tail_mask, uint32_t n_pairs, float * __restrict out, uint32_t out_stride, uint32_t t0, uint32_t r0
) {
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
    uint32_t r = r0;
    for (uint32_t p = 0; p < n_pairs; p++, qv += 4u, sc += 32u, r += 2u) {
        HVX_Vector p0, p1, lo0, hi0, lo1, hi1, xl, xh;
        p0 = qv[0]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
        p1 = qv[2]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
        xl = xt0[0]; xh = xt0[1]; HVX_Vector d00 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d10 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
        xl = xt1[0]; xh = xt1[1]; HVX_Vector d01 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d11 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
        xl = xt2[0]; xh = xt2[1]; HVX_Vector d02 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d12 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);

        p0 = qv[1]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
        p1 = qv[3]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(sc), v_tail_mask);
        HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(sc + 16u), v_tail_mask);
        HVX_Vector a00, a01, a02, a10, a11, a12;
        #define Q4_512_FOLD(XT, XS, XC, D0, D1, A0, A1) do { \
            HVX_Vector _xl = (XT)[2], _xh = (XT)[3], _xs = (XS)[0], _xc = (XC)[0]; \
            HVX_Vector _dl0 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw((D0), hvx_q4_dot8_unpacked_raw(lo0, hi0, _xl, _xh), v_zero, v_zero), _xs); \
            HVX_Vector _dl1 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw((D1), hvx_q4_dot8_unpacked_raw(lo1, hi1, _xl, _xh), v_zero, v_zero), _xs); \
            HVX_VectorPair _eo0 = Q6_W_vdeal_VVR(v_zero, _dl0, -4); \
            HVX_VectorPair _sc0 = Q6_Wqf32_vmpy_VhfVhf(ws0, _xc); \
            (A0) = Q6_Vqf32_vadd_Vqf32Vqf32( \
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(_eo0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(_sc0))), \
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(_eo0)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(_sc0)))); \
            HVX_VectorPair _eo1 = Q6_W_vdeal_VVR(v_zero, _dl1, -4); \
            HVX_VectorPair _sc1 = Q6_Wqf32_vmpy_VhfVhf(ws1, _xc); \
            (A1) = Q6_Vqf32_vadd_Vqf32Vqf32( \
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(_eo1)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(_sc1))), \
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(_eo1)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(_sc1)))); \
        } while (0)
        Q4_512_FOLD(xt0, xs0, xc0, d00, d10, a00, a10);
        Q4_512_FOLD(xt1, xs1, xc1, d01, d11, a01, a11);
        Q4_512_FOLD(xt2, xs2, xc2, d02, d12, a02, a12);
        #undef Q4_512_FOLD
        hvx_reduce4_qf32_store_rem(a00, a01, a02, v_zero, out, out_stride, t0, r + 0u, 3u);
        hvx_reduce4_qf32_store_rem(a10, a11, a12, v_zero, out, out_stride, t0, r + 1u, 3u);
    }
}

// Fast exact 4-row-packed batched Q4 GEMM for cols == 256 (Gemma 4 ple_proj)
// Exact bit-for-bit mirror of run_q4_gemv_soa_256!
__attribute__((noinline))
static void run_q4_gemm_batch_256(
    const uint8_t *qs_all, const uint16_t *sc_all, float *out,
    uint32_t out_stride, uint32_t r0, uint32_t r1_fast, uint32_t batch, HVX_Vector v_tail_mask, uint32_t do_pf
) {
    const int8_t *xb_base = g_ctx.xb_lohi_vtcm;
    const HVX_Vector *qv = (const HVX_Vector *)qs_all;
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
    uint64_t m64_buf[16] __attribute__((aligned(128)));
    for (uint32_t k = 0; k < 8u; k++) m64_buf[k] = ~0ULL;
    for (uint32_t k = 8u; k < 16u; k++) m64_buf[k] = 0ULL;
    HVX_Vector v_mask_lo64 = *(const HVX_Vector *)m64_buf;

    if (do_pf && r0 < r1_fast) {
        uint32_t warm = (r1_fast - r0) < 16u ? (r1_fast - r0) : 16u;
        l2fetch_1d(qs_all + (size_t)r0 * 128u, warm * 128u);
    }

    int32_t xsum_buf[32] __attribute__((aligned(128)));
    uint16_t xsc_buf[64] __attribute__((aligned(128)));

    for (uint32_t t = 0; t < batch; t++) {
        const HVX_Vector *xt = (const HVX_Vector *)(xb_base + (size_t)t * XB_LOHI_STRIDE_BYTES);
        HVX_Vector x_lo0 = xt[0], x_hi0 = xt[1];
        for (uint32_t k = 0; k < 4u; k++) {
            for (uint32_t g = 0; g < 8u; g++) {
                xsum_buf[k * 8u + g] = g_xb_sum[t][g];
                xsc_buf[k * 8u + g]  = g_xb_sc[t][g];
                xsc_buf[(k + 4u) * 8u + g] = 0u;
            }
        }
        HVX_Vector x_sum_rep = *(const HVX_Vector *)xsum_buf;
        HVX_Vector x_sc_rep  = *(const HVX_Vector *)xsc_buf;
        HVX_Vector x_sum0 = ((const HVX_Vector *)g_xb_sum[t])[0];
        HVX_Vector x_sc0  = ((const HVX_Vector *)g_xb_sc[t])[0];
        float *out_t = out + (size_t)t * out_stride;

        uint32_t r = r0;
        for (; r + 4u <= r1_fast; r += 4u) {
            if (do_pf && t == 0u) {
                uint32_t dr = r - r0;
                if ((dr & 15u) == 0u && r + 16u < r1_fast) {
                    uint32_t pf = (r1_fast - (r + 16u)) < 16u ? (r1_fast - (r + 16u)) : 16u;
                    l2fetch_1d(qs_all + (size_t)(r + 16u) * 128u, pf * 128u);
                } else if ((dr & 15u) == 12u && r + 4u < r1_fast) {
                    uint32_t pf = (r1_fast - (r + 4u)) < 16u ? (r1_fast - (r + 4u)) : 16u;
                    l2fetch_1d(sc_all + (size_t)(r + 4u) * 8u, pf * 16u);
                }
            }
            HVX_Vector d0 = hvx_q4_dot8_raw(qv[r + 0u], x_lo0, x_hi0, v_0f);
            HVX_Vector d1 = hvx_q4_dot8_raw(qv[r + 1u], x_lo0, x_hi0, v_0f);
            HVX_Vector d2 = hvx_q4_dot8_raw(qv[r + 2u], x_lo0, x_hi0, v_0f);
            HVX_Vector d3 = hvx_q4_dot8_raw(qv[r + 3u], x_lo0, x_hi0, v_0f);
            HVX_Vector dots_all = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d0, d1, d2, d3), x_sum_rep);
            HVX_VectorPair eo = Q6_W_vdeal_VVR(v_zero, dots_all, -4);
            HVX_Vector ws_all = Q6_V_vand_VV(hvx_load_unaligned(sc_all + (size_t)r * 8u), v_mask_lo64);
            HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(ws_all, x_sc_rep);
            HVX_Vector acc = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))),
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc)))
            );
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vror_VR(acc, 8));
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vror_VR(acc, 4));
            HVX_Vector sf = Q6_Vsf_equals_Vqf32(acc);
            union { int32_t i; float f; } o0, o1, o2, o3;
            o0.i = Q6_R_vextract_VR(sf, 0);
            o1.i = Q6_R_vextract_VR(sf, 16);
            o2.i = Q6_R_vextract_VR(sf, 32);
            o3.i = Q6_R_vextract_VR(sf, 48);
            out_t[r + 0u] = o0.f; out_t[r + 1u] = o1.f; out_t[r + 2u] = o2.f; out_t[r + 3u] = o3.f;
        }
        for (; r < r1_fast; r++) {
            HVX_Vector d0 = hvx_q4_dot8_raw(qv[r], x_lo0, x_hi0, v_0f);
            HVX_Vector dots_lo = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d0, v_zero, v_zero, v_zero), x_sum0);
            HVX_VectorPair eo = Q6_W_vdeal_VVR(v_zero, dots_lo, -4);
            HVX_Vector ws = Q6_V_vand_VV(hvx_load_unaligned(sc_all + (size_t)r * 8u), v_tail_mask);
            HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(ws, x_sc0);
            HVX_Vector acc = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))),
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc)))
            );
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vror_VR(acc, 8));
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vror_VR(acc, 4));
            union { int32_t i; float f; } o;
            o.i = Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(acc), 0);
            out_t[r] = o.f;
        }
    }
}

// Single-token interleaved-VTCM helpers for B==1, odd rows, arbitrary rem_hvx, and safe tails
static inline HVX_Vector hvx_accum_sb64_interleaved(
    HVX_Vector acc_qf32, const HVX_Vector * __restrict qv, const uint16_t * __restrict s_ptr,
    const HVX_Vector * __restrict xt, HVX_Vector x_sum_lo, HVX_Vector x_sum_hi, HVX_Vector x_sc_hf, HVX_Vector v_0f
) {
    HVX_Vector d0 = hvx_q4_dot8_raw(qv[0], xt[0], xt[1], v_0f);
    HVX_Vector d1 = hvx_q4_dot8_raw(qv[1], xt[2], xt[3], v_0f);
    HVX_Vector d2 = hvx_q4_dot8_raw(qv[2], xt[4], xt[5], v_0f);
    HVX_Vector d3 = hvx_q4_dot8_raw(qv[3], xt[6], xt[7], v_0f);
    HVX_Vector dots_lo = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d0, d1, d2, d3), x_sum_lo);

    d0 = hvx_q4_dot8_raw(qv[4], xt[8],  xt[9],  v_0f);
    d1 = hvx_q4_dot8_raw(qv[5], xt[10], xt[11], v_0f);
    d2 = hvx_q4_dot8_raw(qv[6], xt[12], xt[13], v_0f);
    d3 = hvx_q4_dot8_raw(qv[7], xt[14], xt[15], v_0f);
    HVX_Vector dots_hi = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d0, d1, d2, d3), x_sum_hi);

    HVX_VectorPair dots_eo = Q6_W_vdeal_VVR(dots_hi, dots_lo, -4);
    HVX_Vector w_sc_hf = hvx_load_unaligned(s_ptr);
    HVX_VectorPair sc_eo = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, x_sc_hf);
    acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(dots_eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_eo))));
    acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(dots_eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_eo))));
    return acc_qf32;
}

__attribute__((noinline))
static HVX_Vector hvx_accum_tail_gen_interleaved(
    HVX_Vector acc_qf32, const HVX_Vector *qv, HVX_Vector w_sc_hf, uint32_t rem_hvx,
    uint32_t is_first,
    const HVX_Vector *xt, HVX_Vector x_sum_lo, HVX_Vector x_sum_hi, HVX_Vector x_sc_hf,
    HVX_Vector v_0f, HVX_Vector v_zero
) {
    HVX_Vector d0 = v_zero, d1 = v_zero, d2 = v_zero, d3 = v_zero;
    if (rem_hvx >= 1) d0 = hvx_q4_dot8_raw(qv[0], xt[0], xt[1], v_0f);
    if (rem_hvx >= 2) d1 = hvx_q4_dot8_raw(qv[1], xt[2], xt[3], v_0f);
    if (rem_hvx >= 3) d2 = hvx_q4_dot8_raw(qv[2], xt[4], xt[5], v_0f);
    if (rem_hvx >= 4) d3 = hvx_q4_dot8_raw(qv[3], xt[6], xt[7], v_0f);
    HVX_Vector dots_lo = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d0, d1, d2, d3), x_sum_lo);

    HVX_Vector dots_hi = v_zero;
    if (rem_hvx > 4) {
        HVX_Vector d4 = v_zero, d5 = v_zero, d6 = v_zero;
        if (rem_hvx >= 5) d4 = hvx_q4_dot8_raw(qv[4], xt[8],  xt[9],  v_0f);
        if (rem_hvx >= 6) d5 = hvx_q4_dot8_raw(qv[5], xt[10], xt[11], v_0f);
        if (rem_hvx >= 7) d6 = hvx_q4_dot8_raw(qv[6], xt[12], xt[13], v_0f);
        dots_hi = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d4, d5, d6, v_zero), x_sum_hi);
    }
    HVX_VectorPair dots_eo = Q6_W_vdeal_VVR(dots_hi, dots_lo, -4);
    HVX_VectorPair sc_eo = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, x_sc_hf);
    HVX_Vector pe = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(dots_eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_eo)));
    HVX_Vector po = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(dots_eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_eo)));
    if (is_first) {
        return Q6_Vqf32_vadd_Vqf32Vqf32(pe, po);
    }
    acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, pe);
    acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, po);
    return acc_qf32;
}

// Row pairs of the 2560/1536-wide matrices. Kept apart from run_q4_gemm_batch_range_general: its
// 3.6 KB frame on top of the 9-10 KB 2x2/2x3 leaves overflowed the 16 KB FastRPC server stack for
// odd verify batches. Returns the first row left for the per-row path.
__attribute__((noinline))
static uint32_t run_q4_gemm_batch_wide_pairs(
    const uint8_t *qs_all, const uint16_t *sc_all, float *out,
    uint32_t out_stride, uint32_t r0, uint32_t r1_fast,
    uint32_t cols, uint32_t batch, HVX_Vector v_tail_mask, uint32_t do_pf
) {
    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    const int8_t *xb_base = g_ctx.xb_lohi_vtcm;
    uint32_t batch2 = (batch & 1u) ? (batch - 3u) : batch;
    uint32_t has_b3 = batch & 1u;

    uint32_t r_even_end = r0 + ((r1_fast - r0) & ~1u);
    uint32_t chunk_rows = do_pf ? 8u : (r_even_end - r0);
    if (do_pf) {
        uint32_t warm = (r_even_end - r0) < 8u ? (r_even_end - r0) : 8u;
        l2fetch_1d(qs_all + (size_t)r0 * q_stride, warm * q_stride);
        l2fetch_1d(sc_all + (size_t)r0 * n_groups, warm * (n_groups << 1));
    }
    for (uint32_t rc = r0; rc < r_even_end; rc += chunk_rows) {
        uint32_t rc_end = rc + chunk_rows;
        if (rc_end > r_even_end) rc_end = r_even_end;
        uint32_t n_pairs = (rc_end - rc) >> 1;
        if (do_pf && rc_end < r_even_end) {
            uint32_t pf = (r_even_end - rc_end) < 8u ? (r_even_end - rc_end) : 8u;
            l2fetch_1d(qs_all + (size_t)rc_end * q_stride, pf * q_stride);
            l2fetch_1d(sc_all + (size_t)rc_end * n_groups, pf * (n_groups << 1));
        }
        const HVX_Vector *qv = (const HVX_Vector *)(qs_all + (size_t)rc * q_stride);
        const uint16_t *sc = sc_all + (size_t)rc * n_groups;
        for (uint32_t t0 = 0u; t0 < batch2; t0 += 2u) {
            const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 0u) * XB_LOHI_STRIDE_BYTES);
            const HVX_Vector *xt1 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 1u) * XB_LOHI_STRIDE_BYTES);
            const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_sum[t0 + 0u], *xc0 = (const HVX_Vector *)g_xb_sc[t0 + 0u];
            const HVX_Vector *xs1 = (const HVX_Vector *)g_xb_sum[t0 + 1u], *xc1 = (const HVX_Vector *)g_xb_sc[t0 + 1u];
            if (cols == 2560u) q4_2row_2560_2x2_loop(qv, sc, xt0, xs0, xc0, xt1, xs1, xc1, v_tail_mask, n_pairs, out, out_stride, t0, rc);
            else               q4_2row_1536_2x2_loop(qv, sc, xt0, xs0, xc0, xt1, xs1, xc1, v_tail_mask, n_pairs, out, out_stride, t0, rc);
        }
        if (has_b3) {
            uint32_t t0 = batch2;
            const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 0u) * XB_LOHI_STRIDE_BYTES);
            const HVX_Vector *xt1 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 1u) * XB_LOHI_STRIDE_BYTES);
            const HVX_Vector *xt2 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 2u) * XB_LOHI_STRIDE_BYTES);
            const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_sum[t0 + 0u], *xc0 = (const HVX_Vector *)g_xb_sc[t0 + 0u];
            const HVX_Vector *xs1 = (const HVX_Vector *)g_xb_sum[t0 + 1u], *xc1 = (const HVX_Vector *)g_xb_sc[t0 + 1u];
            const HVX_Vector *xs2 = (const HVX_Vector *)g_xb_sum[t0 + 2u], *xc2 = (const HVX_Vector *)g_xb_sc[t0 + 2u];
            if (cols == 2560u) q4_2row_2560_2x3_loop(qv, sc, xt0, xs0, xc0, xt1, xs1, xc1, xt2, xs2, xc2, v_tail_mask, n_pairs, out, out_stride, t0, rc);
            else               q4_2row_1536_2x3_loop(qv, sc, xt0, xs0, xc0, xt1, xs1, xc1, xt2, xs2, xc2, v_tail_mask, n_pairs, out, out_stride, t0, rc);
        }
    }
    return r_even_end;
}

// Core batched Q4_G32 GEMM range runner (shared by DDR l2fetch path, VTCM UDMA tiles, and host emulator).
__attribute__((noinline))
static void run_q4_gemm_batch_range_general(
    const uint8_t *qs_all, const uint16_t *sc_all, float *out,
    uint32_t out_stride, uint32_t r0, uint32_t r1, uint32_t r1_fast,
    uint32_t cols, uint32_t batch, HVX_Vector v_tail_mask, uint64_t *sc_pad64,
    uint32_t tid, uint32_t do_pf
) {
    (void)tid;
    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    uint32_t n_hvx = cols >> 8;
    uint32_t n_blk64 = n_hvx >> 3;
    uint32_t rem_hvx = n_hvx & 7u;
    uint32_t rem_u64 = rem_hvx << 1;
    uint32_t pf_rows = (q_stride <= 2048u) ? 8u : 4u;
    const int8_t *xb_base = g_ctx.xb_lohi_vtcm;

    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t batch2 = (batch == 1u) ? 0u : ((batch & 1u) ? (batch - 3u) : batch);
    uint32_t has_b3 = (batch >= 3u && (batch & 1u)) ? 1u : 0u;
    uint32_t r_start = r0;

    if (batch >= 2u) {
        if (rem_hvx == 0u) {
            uint32_t q_vecs = n_blk64 << 3;
            if (do_pf && r0 < r1) {
                uint32_t warm = (r1 - r0) < pf_rows ? (r1 - r0) : pf_rows;
                l2fetch_1d(qs_all + (size_t)r0 * q_stride, warm * q_stride);
            }
            uint32_t r = r0;
            for (; r + 2u <= r1; r += 2u) {
                if (do_pf) {
                    uint32_t dr = r - r0;
                    if ((dr & (pf_rows - 1u)) == 0u && r + pf_rows < r1) {
                        uint32_t pf = (r1 - (r + pf_rows)) < pf_rows ? (r1 - (r + pf_rows)) : pf_rows;
                        l2fetch_1d(qs_all + (size_t)(r + pf_rows) * q_stride, pf * q_stride);
                    } else if ((dr & (pf_rows - 1u)) == (pf_rows - 2u) && r + 2u < r1) {
                        uint32_t pf = (r1 - (r + 2u)) < pf_rows ? (r1 - (r + 2u)) : pf_rows;
                        l2fetch_1d(sc_all + (size_t)(r + 2u) * n_groups, pf * (n_groups << 1));
                    }
                }
                const HVX_Vector *qv0 = (const HVX_Vector *)(qs_all + (size_t)r * q_stride);
                const HVX_Vector *qv1 = qv0 + q_vecs;
                const uint16_t *s0 = sc_all + (size_t)r * n_groups;
                const uint16_t *s1 = s0 + n_groups;
                for (uint32_t t0 = 0u; t0 < batch2; t0 += 2u) {
                    HVX_Vector acc[4];
                    q4_2row_sb64_2x2_core(qv0, qv1, s0, s1,
                        (const HVX_Vector *)(xb_base + (size_t)(t0 + 0u) * XB_LOHI_STRIDE_BYTES), (const HVX_Vector *)g_xb_sum[t0 + 0u], (const HVX_Vector *)g_xb_sc[t0 + 0u],
                        (const HVX_Vector *)(xb_base + (size_t)(t0 + 1u) * XB_LOHI_STRIDE_BYTES), (const HVX_Vector *)g_xb_sum[t0 + 1u], (const HVX_Vector *)g_xb_sc[t0 + 1u],
                        n_blk64, acc);
                    hvx_reduce2_qf32_store(acc[0], acc[1], &out[(size_t)(t0 + 0u) * out_stride + r + 0u], &out[(size_t)(t0 + 1u) * out_stride + r + 0u]);
                    hvx_reduce2_qf32_store(acc[2], acc[3], &out[(size_t)(t0 + 0u) * out_stride + r + 1u], &out[(size_t)(t0 + 1u) * out_stride + r + 1u]);
                }
                if (has_b3) {
                    uint32_t t0 = batch2;
                    HVX_Vector acc[6];
                    q4_2row_sb64_2x3_core(qv0, qv1, s0, s1,
                        (const HVX_Vector *)(xb_base + (size_t)(t0 + 0u) * XB_LOHI_STRIDE_BYTES), (const HVX_Vector *)g_xb_sum[t0 + 0u], (const HVX_Vector *)g_xb_sc[t0 + 0u],
                        (const HVX_Vector *)(xb_base + (size_t)(t0 + 1u) * XB_LOHI_STRIDE_BYTES), (const HVX_Vector *)g_xb_sum[t0 + 1u], (const HVX_Vector *)g_xb_sc[t0 + 1u],
                        (const HVX_Vector *)(xb_base + (size_t)(t0 + 2u) * XB_LOHI_STRIDE_BYTES), (const HVX_Vector *)g_xb_sum[t0 + 2u], (const HVX_Vector *)g_xb_sc[t0 + 2u],
                        n_blk64, acc);
                    hvx_reduce4_qf32_store_rem(acc[0], acc[1], acc[2], v_zero, out, out_stride, t0, r + 0u, 3u);
                    hvx_reduce4_qf32_store_rem(acc[3], acc[4], acc[5], v_zero, out, out_stride, t0, r + 1u, 3u);
                }
            }
            r_start = r;
        } else if (rem_hvx == 4u && r1_fast >= r0 + 2u) {
            uint32_t q_vecs = (n_blk64 << 3) + 4u;
            uint32_t tb = n_blk64 << 3, txb = n_blk64 << 4, tgb = n_blk64 << 6;
            if (do_pf) {
                uint32_t warm = (r1_fast - r0) < pf_rows ? (r1_fast - r0) : pf_rows;
                l2fetch_1d(qs_all + (size_t)r0 * q_stride, warm * q_stride);
            }
            uint32_t r = r0;
            for (; r + 2u <= r1_fast; r += 2u) {
                if (do_pf) {
                    uint32_t dr = r - r0;
                    if ((dr & (pf_rows - 1u)) == 0u && r + pf_rows < r1_fast) {
                        uint32_t pf = (r1_fast - (r + pf_rows)) < pf_rows ? (r1_fast - (r + pf_rows)) : pf_rows;
                        l2fetch_1d(qs_all + (size_t)(r + pf_rows) * q_stride, pf * q_stride);
                    } else if ((dr & (pf_rows - 1u)) == (pf_rows - 2u) && r + 2u < r1_fast) {
                        uint32_t pf = (r1_fast - (r + 2u)) < pf_rows ? (r1_fast - (r + 2u)) : pf_rows;
                        l2fetch_1d(sc_all + (size_t)(r + 2u) * n_groups, pf * (n_groups << 1));
                    }
                }
                const HVX_Vector *qv0 = (const HVX_Vector *)(qs_all + (size_t)r * q_stride);
                const HVX_Vector *qv1 = qv0 + q_vecs;
                const uint16_t *s0 = sc_all + (size_t)r * n_groups;
                const uint16_t *s1 = s0 + n_groups;
                HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0 + tgb), v_tail_mask);
                HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(s1 + tgb), v_tail_mask);
                for (uint32_t t0 = 0u; t0 < batch2; t0 += 2u) {
                    const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 0u) * XB_LOHI_STRIDE_BYTES);
                    const HVX_Vector *xt1 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 1u) * XB_LOHI_STRIDE_BYTES);
                    const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_sum[t0 + 0u], *xc0 = (const HVX_Vector *)g_xb_sc[t0 + 0u];
                    const HVX_Vector *xs1 = (const HVX_Vector *)g_xb_sum[t0 + 1u], *xc1 = (const HVX_Vector *)g_xb_sc[t0 + 1u];
                    HVX_Vector acc[4] = { v_zero, v_zero, v_zero, v_zero };
                    if (n_blk64 > 0u) {
                        q4_2row_sb64_2x2_core(qv0, qv1, s0, s1, xt0, xs0, xc0, xt1, xs1, xc1, n_blk64, acc);
                    }
                    hvx_q4_tail4_2x2(&acc[0], &acc[1], &acc[2], &acc[3], qv0 + tb, qv1 + tb, ws0, ws1,
                        xt0 + txb, xs0[n_blk64 * 2u], xc0[n_blk64],
                        xt1 + txb, xs1[n_blk64 * 2u], xc1[n_blk64], v_0f, v_zero);
                    hvx_reduce2_qf32_store(acc[0], acc[1], &out[(size_t)(t0 + 0u) * out_stride + r + 0u], &out[(size_t)(t0 + 1u) * out_stride + r + 0u]);
                    hvx_reduce2_qf32_store(acc[2], acc[3], &out[(size_t)(t0 + 0u) * out_stride + r + 1u], &out[(size_t)(t0 + 1u) * out_stride + r + 1u]);
                }
                if (has_b3) {
                    uint32_t t0 = batch2;
                    const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 0u) * XB_LOHI_STRIDE_BYTES);
                    const HVX_Vector *xt1 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 1u) * XB_LOHI_STRIDE_BYTES);
                    const HVX_Vector *xt2 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 2u) * XB_LOHI_STRIDE_BYTES);
                    const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_sum[t0 + 0u], *xc0 = (const HVX_Vector *)g_xb_sc[t0 + 0u];
                    const HVX_Vector *xs1 = (const HVX_Vector *)g_xb_sum[t0 + 1u], *xc1 = (const HVX_Vector *)g_xb_sc[t0 + 1u];
                    const HVX_Vector *xs2 = (const HVX_Vector *)g_xb_sum[t0 + 2u], *xc2 = (const HVX_Vector *)g_xb_sc[t0 + 2u];
                    HVX_Vector acc[6] = { v_zero, v_zero, v_zero, v_zero, v_zero, v_zero };
                    if (n_blk64 > 0u) {
                        q4_2row_sb64_2x3_core(qv0, qv1, s0, s1, xt0, xs0, xc0, xt1, xs1, xc1, xt2, xs2, xc2, n_blk64, acc);
                    }
                    hvx_q4_tail4_2x3(&acc[0], &acc[1], &acc[2], &acc[3], &acc[4], &acc[5], qv0 + tb, qv1 + tb, ws0, ws1,
                        xt0 + txb, xs0[n_blk64 * 2u], xc0[n_blk64],
                        xt1 + txb, xs1[n_blk64 * 2u], xc1[n_blk64],
                        xt2 + txb, xs2[n_blk64 * 2u], xc2[n_blk64], v_0f, v_zero);
                    hvx_reduce4_qf32_store_rem(acc[0], acc[1], acc[2], v_zero, out, out_stride, t0, r + 0u, 3u);
                    hvx_reduce4_qf32_store_rem(acc[3], acc[4], acc[5], v_zero, out, out_stride, t0, r + 1u, 3u);
                }
            }
            r_start = r;
        } else if (cols == 512u && r1_fast >= r0 + 2u) {
            uint32_t r_even_end = r0 + ((r1_fast - r0) & ~1u);
            uint32_t chunk_rows = do_pf ? 16u : (r_even_end - r0);
            if (do_pf) {
                uint32_t warm = (r_even_end - r0) < 16u ? (r_even_end - r0) : 16u;
                l2fetch_1d(qs_all + (size_t)r0 * q_stride, warm * q_stride);
                l2fetch_1d(sc_all + (size_t)r0 * n_groups, warm * (n_groups << 1));
            }
            for (uint32_t rc = r0; rc < r_even_end; rc += chunk_rows) {
                uint32_t rc_end = rc + chunk_rows;
                if (rc_end > r_even_end) rc_end = r_even_end;
                uint32_t n_pairs = (rc_end - rc) >> 1;
                if (do_pf && rc_end < r_even_end) {
                    uint32_t pf = (r_even_end - rc_end) < 16u ? (r_even_end - rc_end) : 16u;
                    l2fetch_1d(qs_all + (size_t)rc_end * q_stride, pf * q_stride);
                    l2fetch_1d(sc_all + (size_t)rc_end * n_groups, pf * (n_groups << 1));
                }
                const HVX_Vector *qv = (const HVX_Vector *)(qs_all + (size_t)rc * q_stride);
                const uint16_t *sc = sc_all + (size_t)rc * n_groups;
                for (uint32_t t0 = 0u; t0 < batch2; t0 += 2u) {
                    const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 0u) * XB_LOHI_STRIDE_BYTES);
                    const HVX_Vector *xt1 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 1u) * XB_LOHI_STRIDE_BYTES);
                    const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_sum[t0 + 0u], *xc0 = (const HVX_Vector *)g_xb_sc[t0 + 0u];
                    const HVX_Vector *xs1 = (const HVX_Vector *)g_xb_sum[t0 + 1u], *xc1 = (const HVX_Vector *)g_xb_sc[t0 + 1u];
                    q4_2row_512_2x2_loop(qv, sc, xt0, xs0, xc0, xt1, xs1, xc1, v_tail_mask, n_pairs, out, out_stride, t0, rc);
                }
                if (has_b3) {
                    uint32_t t0 = batch2;
                    const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 0u) * XB_LOHI_STRIDE_BYTES);
                    const HVX_Vector *xt1 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 1u) * XB_LOHI_STRIDE_BYTES);
                    const HVX_Vector *xt2 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 2u) * XB_LOHI_STRIDE_BYTES);
                    const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_sum[t0 + 0u], *xc0 = (const HVX_Vector *)g_xb_sc[t0 + 0u];
                    const HVX_Vector *xs1 = (const HVX_Vector *)g_xb_sum[t0 + 1u], *xc1 = (const HVX_Vector *)g_xb_sc[t0 + 1u];
                    const HVX_Vector *xs2 = (const HVX_Vector *)g_xb_sum[t0 + 2u], *xc2 = (const HVX_Vector *)g_xb_sc[t0 + 2u];
                    q4_2row_512_2x3_loop(qv, sc, xt0, xs0, xc0, xt1, xs1, xc1, xt2, xs2, xc2, v_tail_mask, n_pairs, out, out_stride, t0, rc);
                }
            }
            r_start = r_even_end;
        } else if (cols == 256u && r1_fast > r0) {
            run_q4_gemm_batch_256(qs_all, sc_all, out, out_stride, r0, r1_fast, batch, v_tail_mask, do_pf);
            r_start = r1_fast;
        }
    }

    // Exact per-row fallback for B==1, odd final row, arbitrary rem_hvx, and boundary-safe tail rows
    for (uint32_t r = r_start; r < r1; r++) {
        if (do_pf) {
            uint32_t dr = r - r_start;
            if ((dr & (pf_rows - 1u)) == 0u && r + pf_rows < r1) {
                uint32_t pf = (r1 - (r + pf_rows)) < pf_rows ? (r1 - (r + pf_rows)) : pf_rows;
                l2fetch_1d(qs_all + (size_t)(r + pf_rows) * q_stride, pf * q_stride);
            } else if ((dr & (pf_rows - 1u)) == (pf_rows - 1u) && r + 1u < r1) {
                uint32_t pf = (r1 - (r + 1u)) < pf_rows ? (r1 - (r + 1u)) : pf_rows;
                l2fetch_1d(sc_all + (size_t)(r + 1u) * n_groups, pf * (n_groups << 1));
            }
        }
        const HVX_Vector *qv = (const HVX_Vector *)(qs_all + (size_t)r * q_stride);
        const uint16_t *s_row = sc_all + (size_t)r * n_groups;

        HVX_Vector w_sc_tail = v_zero;
        if (rem_hvx > 0u) {
            if (r < r1_fast) {
                w_sc_tail = Q6_V_vand_VV(hvx_load_unaligned(s_row + (n_blk64 << 6)), v_tail_mask);
            } else {
                *(HVX_Vector *)sc_pad64 = v_zero;
                const uint64_t *s_tail64 = (const uint64_t *)(s_row + (n_blk64 << 6));
                for (uint32_t k = 0; k < rem_u64; k++) sc_pad64[k] = s_tail64[k];
                w_sc_tail = *(const HVX_Vector *)sc_pad64;
            }
        }
        uint32_t is_first_tail = (n_blk64 == 0u && !(r < r1_fast && rem_hvx == 4u)) ? 1u : 0u;

        for (uint32_t t = 0u; t < batch; t++) {
            const HVX_Vector *xt = (const HVX_Vector *)(xb_base + (size_t)t * XB_LOHI_STRIDE_BYTES);
            const HVX_Vector *xs = (const HVX_Vector *)g_xb_sum[t];
            const HVX_Vector *xc = (const HVX_Vector *)g_xb_sc[t];
            HVX_Vector a = v_zero;
            for (uint32_t sb = 0; sb < n_blk64; sb++) {
                uint32_t b = sb << 3, xb = sb << 4;
                a = hvx_accum_sb64_interleaved(a, qv + b, s_row + (sb << 6), xt + xb, xs[sb * 2], xs[sb * 2 + 1], xc[sb], v_0f);
            }
            if (rem_hvx > 0u) {
                uint32_t b = n_blk64 << 3, xb = n_blk64 << 4;
                a = hvx_accum_tail_gen_interleaved(a, qv + b, w_sc_tail, rem_hvx, is_first_tail, xt + xb, xs[n_blk64 * 2], xs[n_blk64 * 2 + 1], xc[n_blk64], v_0f, v_zero);
            }
            if (cols == 256u) {
                a = Q6_Vqf32_vadd_Vqf32Vqf32(a, Q6_V_vror_VR(a, 8));
                a = Q6_Vqf32_vadd_Vqf32Vqf32(a, Q6_V_vror_VR(a, 4));
                union { int32_t i; float f; } o;
                o.i = Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(a), 0);
                out[(size_t)t * out_stride + r] = o.f;
            } else {
                out[(size_t)t * out_stride + r] = hvx_reduce_qf32_scalar(a);
            }
        }
    }
}

static __attribute__((noinline)) void run_q4_gemm_batch_range_core(
    const uint8_t *qs_all, const uint16_t *sc_all, float *out,
    uint32_t out_stride, uint32_t r0, uint32_t r1, uint32_t r1_fast,
    uint32_t cols, uint32_t batch, HVX_Vector v_tail_mask, uint64_t *sc_pad64,
    uint32_t tid, uint32_t do_pf
) {
    if (batch >= 2u && (cols == 2560u || cols == 1536u) && r1_fast >= r0 + 2u) {
        r0 = run_q4_gemm_batch_wide_pairs(qs_all, sc_all, out, out_stride, r0, r1_fast, cols, batch, v_tail_mask, do_pf);
        if (r0 >= r1) return;
    }
    run_q4_gemm_batch_range_general(qs_all, sc_all, out, out_stride, r0, r1, r1_fast, cols, batch, v_tail_mask, sc_pad64, tid, do_pf);
}

#endif // AEGON_Q4_G32_HVX_INC
