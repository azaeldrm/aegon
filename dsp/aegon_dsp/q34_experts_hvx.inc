// ============================================================================
// Pure-HVX Q3_G32 & Q4_G32 Striped MoE Expert Kernels (Hexagon v75)
//
// Included directly after `q2_experts_hvx.inc` in `aegon_dsp_skel.c`.
// Reuses `run_q4_stripe_gemm_batch_range_core` (q4_stripe_hvx.inc) and
// `run_q3_stripe_gemm_batch_range_core` (q3_stripe_hvx.inc) with:
//   - Single-dispatch 4-HVX work-stealing over all `top_k` experts (B=1) or
//     all `n_groups` unique experts (B=2..32 canonical grouped batch)
//   - 4-HVX row-sliced fallback (32-row aligned splits) for 1..3 experts or
//     non-canonical B>19 prefill — 0-bit identical to work-stealing & B=1!
//   - Mixed Q3_G32 (exp_fmt=7) and Q4_G32 (exp_fmt=6) experts in one model
//     (e.g. MiniCPM5-15B q3m: layers 1,2,26,27 Q4_G32, layers 3..25 Q3_G32),
//     plus independent down_fmt (e.g. LFM2.5-8B inter=1792 with Q4 down).
//   - Zero static BSS growth & < 4 KB worker stack: all per-thread scratch
//     overlays `g_l2_scratch` (544 KB <= 768 KB, unused during expert phase).
// ============================================================================

#ifndef AEGON_Q34_EXPERTS_HVX_INC
#define AEGON_Q34_EXPERTS_HVX_INC

#define EXP_FMT_Q4_PLAIN  4u
#define EXP_FMT_Q3_PLAIN  5u
#define EXP_FMT_Q4_STRIPE 6u
#define EXP_FMT_Q3_STRIPE 7u

// Per-thread scratch layout inside `g_l2_scratch` (768 KB, completely unused
// during Method 9/14/15 and Method 16 op_code==1 expert execution).
// Supports hs <= 2048, inter <= 2048, 4 threads x 4 tokens = 544 KB total.
#define Q34E_MAX_HS         2048u
#define Q34E_MAX_INTER      2048u
#define Q34E_ACT_TOK_BYTES  2048u
#define Q34E_OFF_GATE       (  0u * 1024u) // [4][4][2048] f32 = 128 KB
#define Q34E_OFF_UP         (128u * 1024u) // [4][4][2048] f32 = 128 KB
#define Q34E_OFF_OUT        (256u * 1024u) // [4][4][2048] f32 = 128 KB
#define Q34E_OFF_IN_ACT     (384u * 1024u) // [4][4][2048] u8  =  32 KB
#define Q34E_OFF_IN_SC      (416u * 1024u) // [4][4][512]  u16 =  16 KB
#define Q34E_OFF_IN_SUM     (432u * 1024u) // [4][4][512]  i32 =  32 KB
#define Q34E_OFF_DN_ACT     (464u * 1024u) // [4][4][2048] u8  =  32 KB
#define Q34E_OFF_DN_SC      (496u * 1024u) // [4][4][512]  u16 =  16 KB
#define Q34E_OFF_DN_SUM     (512u * 1024u) // [4][4][512]  i32 =  32 KB
#define Q34E_TOTAL_SCRATCH  (544u * 1024u)
_Static_assert(Q34E_TOTAL_SCRATCH <= sizeof(g_l2_scratch), "Q34 expert scratch exceeds g_l2_scratch");

static inline uint32_t q34e_align128(uint32_t x) {
    return (x + 127u) & ~127u;
}

static inline uint32_t q34e_is_q3_fmt(uint32_t fmt) {
    return (fmt == EXP_FMT_Q3_PLAIN || fmt == EXP_FMT_Q3_STRIPE) ? 1u : 0u;
}

static inline uint32_t q34e_q4_sc_off(uint32_t rows, uint32_t cols) {
    return q34e_align128(rows * (cols >> 1));
}

static inline uint32_t q34e_q3_hi1_off(uint32_t rows, uint32_t cols) {
    return q34e_align128(rows * (cols >> 2));
}

static inline uint32_t q34e_q3_sc_off(uint32_t rows, uint32_t cols) {
    uint32_t hi1 = q34e_q3_hi1_off(rows, cols);
    return q34e_align128(hi1 + rows * (cols >> 3));
}

// Pure-HVX SwiGLU(gate, up) + direct word-striped Q4_G32 quantization for one token.
// Matches `JOB_KIND_Q4_STRIPE_QUANT_B` bit-for-bit across all `cols % 256 == 0`.
static void q34e_swiglu_quant_q4_stripe_tok(
    const float * __restrict gate,
    const float * __restrict up,
    uint32_t cols,
    uint8_t * __restrict dst_act,
    uint16_t * __restrict dst_sc,
    int32_t * __restrict dst_sum
) {
    HVX_Vector *vout = (HVX_Vector *)dst_act;
    uint32_t n_groups = cols >> 5;
    uint32_t n_g16    = cols >> 9;
    uint32_t has_g8   = (cols >> 8) & 1u;
    HVX_Vector v_zero = Q6_V_vzero();

    for (uint32_t g16 = 0u; g16 < n_g16; g16++) {
        HVX_Vector lo0 = v_zero, hi0 = v_zero, lo1 = v_zero, hi1 = v_zero;
        uint32_t g_base = g16 << 4;
        for (uint32_t k = 0u; k < 8u; k++) {
            uint32_t g = g_base + k;
            HVX_Vector gv = *(const HVX_Vector *)(gate + (g << 5));
            HVX_Vector uv = *(const HVX_Vector *)(up   + (g << 5));
            HVX_Vector va = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_silu_fast(gv), uv));
            HVX_Vector vb = hvx_quant_group32_vec(va, &dst_sc[g], NULL, &dst_sum[g]);
            lo0 = Q6_V_valign_VVR(vb, lo0, 16);
            hi0 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), hi0, 16);
        }
        for (uint32_t k = 0u; k < 8u; k++) {
            uint32_t g = g_base + 8u + k;
            HVX_Vector gv = *(const HVX_Vector *)(gate + (g << 5));
            HVX_Vector uv = *(const HVX_Vector *)(up   + (g << 5));
            HVX_Vector va = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_silu_fast(gv), uv));
            HVX_Vector vb = hvx_quant_group32_vec(va, &dst_sc[g], NULL, &dst_sum[g]);
            lo1 = Q6_V_valign_VVR(vb, lo1, 16);
            hi1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), hi1, 16);
        }
        q4st_store_g16(vout, g16, n_g16, lo0, hi0, lo1, hi1);
    }

    if (has_g8) {
        HVX_Vector lo = v_zero, hi = v_zero;
        uint32_t g_base = n_g16 << 4;
        for (uint32_t k = 0u; k < 8u; k++) {
            uint32_t g = g_base + k;
            HVX_Vector gv = *(const HVX_Vector *)(gate + (g << 5));
            HVX_Vector uv = *(const HVX_Vector *)(up   + (g << 5));
            HVX_Vector va = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_silu_fast(gv), uv));
            HVX_Vector vb = hvx_quant_group32_vec(va, &dst_sc[g], NULL, &dst_sum[g]);
            lo = Q6_V_valign_VVR(vb, lo, 16);
            hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), hi, 16);
        }
        vout[(n_g16 << 2) + 0u] = lo;
        vout[(n_g16 << 2) + 1u] = hi;
    }

    uint32_t pad_g = (n_groups + 63u) & ~63u;
    for (uint32_t g = n_groups; g < pad_g; g++) {
        dst_sc[g]  = 0u;
        dst_sum[g] = 0;
    }
}

// Pure-HVX SwiGLU(gate, up) + direct word-striped Q3_G32 quantization for one token.
// Matches `JOB_KIND_Q3_STRIPE_QUANT_B` bit-for-bit across all `cols % 512 == 0`.
static void q34e_swiglu_quant_q3_stripe_tok(
    const float * __restrict gate,
    const float * __restrict up,
    uint32_t cols,
    uint8_t * __restrict dst_act,
    uint16_t * __restrict dst_sc,
    int32_t * __restrict dst_sum_x7
) {
    HVX_Vector *vout = (HVX_Vector *)dst_act;
    uint32_t n_groups = cols >> 5;
    uint32_t n_g16    = cols >> 9;
    HVX_Vector v_zero = Q6_V_vzero();

    for (uint32_t g16 = 0u; g16 < n_g16; g16++) {
        HVX_Vector acc0 = v_zero, acc1 = v_zero, acc2 = v_zero, acc3 = v_zero;
        uint32_t g_base = g16 << 4;
        for (uint32_t k = 0u; k < 16u; k++) {
            uint32_t g = g_base + k;
            HVX_Vector gv = *(const HVX_Vector *)(gate + (g << 5));
            HVX_Vector uv = *(const HVX_Vector *)(up   + (g << 5));
            HVX_Vector va = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_silu_fast(gv), uv));
            HVX_Vector vb = hvx_quant_group32_q3_vec(va, &dst_sc[g], &dst_sum_x7[g]);
            acc0 = Q6_V_valign_VVR(vb, acc0, 8);
            acc1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb,  8), acc1, 8);
            acc2 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc2, 8);
            acc3 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 24), acc3, 8);
        }
        q3st_store_g16(vout, g16, n_g16, acc0, acc1, acc2, acc3);
    }

    uint32_t pad_g = (n_groups + 63u) & ~63u;
    for (uint32_t g = n_groups; g < pad_g; g++) {
        dst_sc[g]     = 0u;
        dst_sum_x7[g] = 0;
    }
}

// Run one striped Q4/Q3 matrix multiply over row slice [r0, r1) for `batch` tokens (`1..4`).
static inline void q34e_run_mat_range(
    uint32_t fmt,
    const uint8_t *base,
    uint32_t rows, uint32_t cols, uint32_t r0, uint32_t r1,
    const uint8_t *xb_base, size_t xb_stride,
    const uint16_t (*xb_sc)[512], const int32_t (*xb_sum)[512],
    float *out, uint32_t out_stride,
    uint32_t batch, uint32_t tid
) {
    if (q34e_is_q3_fmt(fmt)) {
        uint32_t hi_off = q34e_q3_hi1_off(rows, cols);
        uint32_t sc_off = q34e_q3_sc_off(rows, cols);
        run_q3_stripe_gemm_batch_range_core(
            base, base + hi_off, (const uint16_t *)(base + sc_off),
            xb_base, xb_stride, xb_sc, xb_sum,
            &g_q3st_scratch[tid],
            out, out_stride, r0, r1, cols, batch
        );
    } else {
        uint32_t sc_off = q34e_q4_sc_off(rows, cols);
        run_q4_stripe_gemm_batch_range_core(
            base, (const uint16_t *)(base + sc_off),
            xb_base, xb_stride, xb_sc, xb_sum,
            out, out_stride, r0, r1, cols, batch,
            &g_q4st_scratch[tid]
        );
    }
}

// Single-dispatch 4-HVX work-stealing Q3/Q4 striped expert runner for B=1 decode
// (Methods 9, 14, 15). Pre-quantized input lives in VTCM slot 0 (`xb_lohi_st_vtcm`
// or `xb_q3_st_vtcm`).
__attribute__((noinline))
static void run_q34_experts_b1_slice(uint32_t tid) {
    uint32_t top_k      = g_ctx.q2k_job.top_k;
    uint32_t hs         = g_ctx.q2k_job.hs;
    uint32_t inter      = g_ctx.q2k_job.inter;
    uint32_t gate_bytes = g_ctx.q2k_job.gate_bytes;
    uint32_t up_bytes   = g_ctx.q2k_job.up_bytes;
    uint32_t in_fmt     = g_ctx.q2k_job.gate_is_q4k;
    uint32_t dn_fmt     = (g_ctx.q2k_job.down_is_q4k >= EXP_FMT_Q4_PLAIN) ? g_ctx.q2k_job.down_is_q4k : in_fmt;
    uint32_t in_is_q3   = q34e_is_q3_fmt(in_fmt);
    uint32_t dn_is_q3   = q34e_is_q3_fmt(dn_fmt);

    const uint8_t *in_xb  = in_is_q3 ? (const uint8_t *)g_ctx.xb_q3_st_vtcm : (const uint8_t *)g_ctx.xb_lohi_st_vtcm;
    size_t in_stride      = in_is_q3 ? XB_Q3_STRIDE_BYTES : XB_LOHI_STRIDE_BYTES;
    const uint16_t (*in_sc)[512]  = in_is_q3 ? (const uint16_t (*)[512])g_xb_q3_sc     : (const uint16_t (*)[512])g_xb_sc;
    const int32_t  (*in_sum)[512] = in_is_q3 ? (const int32_t  (*)[512])g_xb_q3_sum_x7 : (const int32_t  (*)[512])g_xb_sum;

    float *thr_gate = (float *)(g_l2_scratch + Q34E_OFF_GATE) + (size_t)tid * 4u * Q34E_MAX_INTER;
    float *thr_up   = (float *)(g_l2_scratch + Q34E_OFF_UP)   + (size_t)tid * 4u * Q34E_MAX_INTER;
    uint8_t *dn_act = g_l2_scratch + Q34E_OFF_DN_ACT + (size_t)tid * 4u * Q34E_ACT_TOK_BYTES;
    uint16_t (*dn_sc)[512]  = (uint16_t (*)[512])(g_l2_scratch + Q34E_OFF_DN_SC  + (size_t)tid * 4u * 512u * sizeof(uint16_t));
    int32_t  (*dn_sum)[512] = (int32_t  (*)[512])(g_l2_scratch + Q34E_OFF_DN_SUM + (size_t)tid * 4u * 512u * sizeof(int32_t));

    for (;;) {
        uint32_t k = __atomic_fetch_add(&g_ctx.q2g_batch_job.next_group, 1u, __ATOMIC_RELAXED);
        if (k >= top_k) break;

        uint32_t va = g_ctx.q2k_job.exp_dsp_va[k];
        if (va == 0u) continue;
        const uint8_t *exp_base = (const uint8_t *)(uintptr_t)va;
        const uint8_t *up_base  = exp_base + gate_bytes;
        const uint8_t *dn_base  = up_base  + up_bytes;

        uint32_t slot = (uint32_t)g_ctx.q2k_job.exp_slot[k];
        float *dst = g_ctx.q2k_job.exp_out_base + (size_t)slot * hs;
        g_ctx.q2k_job.exp_w_base[slot] = g_ctx.q2k_job.top_w[k];

        q34e_run_mat_range(in_fmt, exp_base, inter, hs, 0u, inter, in_xb, in_stride, in_sc, in_sum, thr_gate, inter, 1u, tid);
        q34e_run_mat_range(in_fmt, up_base,  inter, hs, 0u, inter, in_xb, in_stride, in_sc, in_sum, thr_up,   inter, 1u, tid);

        if (dn_is_q3) {
            q34e_swiglu_quant_q3_stripe_tok(thr_gate, thr_up, inter, dn_act, dn_sc[0], dn_sum[0]);
        } else {
            q34e_swiglu_quant_q4_stripe_tok(thr_gate, thr_up, inter, dn_act, dn_sc[0], dn_sum[0]);
        }

        q34e_run_mat_range(dn_fmt, dn_base, hs, inter, 0u, hs, dn_act, Q34E_ACT_TOK_BYTES, (const uint16_t (*)[512])dn_sc, (const int32_t (*)[512])dn_sum, dst, hs, 1u, tid);
    }
}

// Single-dispatch 4-HVX work-stealing Q3/Q4 striped expert runner for grouped
// multi-token batches (Method 16 op_code==1, canonical mode, n_groups >= nt).
__attribute__((noinline))
static void run_q34_experts_batch_slice(uint32_t tid) {
    q2g_experts_batch_job_t *jb = &g_ctx.q2g_batch_job;
    const qwen4_exp_group_t *groups = jb->groups;
    uint32_t n_groups   = jb->n_groups;
    uint32_t batch      = jb->batch;
    uint32_t top_k      = jb->top_k;
    uint32_t hs         = jb->hs;
    uint32_t inter      = jb->inter;
    uint32_t gate_bytes = jb->gate_bytes;
    uint32_t up_bytes   = jb->up_bytes;
    uint32_t in_fmt     = jb->is_g64;         // carries exp_fmt (6=Q4_STRIPE, 7=Q3_STRIPE)
    uint32_t dn_fmt     = jb->exps_had_log2;  // carries down_fmt (6 or 7)
    uint32_t in_is_q3   = q34e_is_q3_fmt(in_fmt);
    uint32_t dn_is_q3   = q34e_is_q3_fmt(dn_fmt);

    const uint8_t *src_xb = in_is_q3 ? (const uint8_t *)g_ctx.xb_q3_st_vtcm : (const uint8_t *)g_ctx.xb_lohi_st_vtcm;
    size_t src_stride     = in_is_q3 ? XB_Q3_STRIDE_BYTES : XB_LOHI_STRIDE_BYTES;
    const uint16_t (*src_sc)[512]  = in_is_q3 ? (const uint16_t (*)[512])g_xb_q3_sc     : (const uint16_t (*)[512])g_xb_sc;
    const int32_t  (*src_sum)[512] = in_is_q3 ? (const int32_t  (*)[512])g_xb_q3_sum_x7 : (const int32_t  (*)[512])g_xb_sum;
    uint32_t in_act_vecs = hs >> 7; // hs bytes / 128B (Q4 & Q3 striped act are both 1 byte/col)
    uint32_t in_meta_g   = ((hs >> 5) + 63u) & ~63u;

    float *thr_gate = (float *)(g_l2_scratch + Q34E_OFF_GATE) + (size_t)tid * 4u * Q34E_MAX_INTER;
    float *thr_up   = (float *)(g_l2_scratch + Q34E_OFF_UP)   + (size_t)tid * 4u * Q34E_MAX_INTER;
    float *thr_out  = (float *)(g_l2_scratch + Q34E_OFF_OUT)  + (size_t)tid * 4u * Q34E_MAX_HS;
    uint8_t *in_act = g_l2_scratch + Q34E_OFF_IN_ACT + (size_t)tid * 4u * Q34E_ACT_TOK_BYTES;
    uint16_t (*in_sc)[512]  = (uint16_t (*)[512])(g_l2_scratch + Q34E_OFF_IN_SC  + (size_t)tid * 4u * 512u * sizeof(uint16_t));
    int32_t  (*in_sum)[512] = (int32_t  (*)[512])(g_l2_scratch + Q34E_OFF_IN_SUM + (size_t)tid * 4u * 512u * sizeof(int32_t));
    uint8_t *dn_act = g_l2_scratch + Q34E_OFF_DN_ACT + (size_t)tid * 4u * Q34E_ACT_TOK_BYTES;
    uint16_t (*dn_sc)[512]  = (uint16_t (*)[512])(g_l2_scratch + Q34E_OFF_DN_SC  + (size_t)tid * 4u * 512u * sizeof(uint16_t));
    int32_t  (*dn_sum)[512] = (int32_t  (*)[512])(g_l2_scratch + Q34E_OFF_DN_SUM + (size_t)tid * 4u * 512u * sizeof(int32_t));

    for (;;) {
        uint32_t g = __atomic_fetch_add(&jb->next_group, 1u, __ATOMIC_RELAXED);
        if (g >= n_groups) break;

        const qwen4_exp_group_t *grp = &groups[g];
        uint32_t m_tot = grp->n_toks;
        if (m_tot == 0u || m_tot > batch || grp->exp_dsp_va == 0u) continue;

        const uint8_t *exp_base = (const uint8_t *)(uintptr_t)grp->exp_dsp_va;
        const uint8_t *up_base  = exp_base + gate_bytes;
        const uint8_t *dn_base  = up_base  + up_bytes;

        for (uint32_t j0 = 0u; j0 < m_tot; j0 += 4u) {
            uint32_t mc = (m_tot - j0) < 4u ? (m_tot - j0) : 4u;

            // Gather mc pre-quantized token rows into contiguous 4-slot L1/L2 mini-table
            for (uint32_t c = 0u; c < mc; c++) {
                uint32_t tok = (uint32_t)grp->tok_idx[j0 + c];
                const HVX_Vector *sv = (const HVX_Vector *)(src_xb + (size_t)tok * src_stride);
                HVX_Vector *dv = (HVX_Vector *)(in_act + (size_t)c * Q34E_ACT_TOK_BYTES);
                for (uint32_t v = 0u; v < in_act_vecs; v++) dv[v] = sv[v];
                __builtin_memcpy(in_sc[c],  src_sc[tok],  (size_t)in_meta_g * sizeof(uint16_t));
                __builtin_memcpy(in_sum[c], src_sum[tok], (size_t)in_meta_g * sizeof(int32_t));
            }

            q34e_run_mat_range(in_fmt, exp_base, inter, hs, 0u, inter, in_act, Q34E_ACT_TOK_BYTES, (const uint16_t (*)[512])in_sc, (const int32_t (*)[512])in_sum, thr_gate, inter, mc, tid);
            q34e_run_mat_range(in_fmt, up_base,  inter, hs, 0u, inter, in_act, Q34E_ACT_TOK_BYTES, (const uint16_t (*)[512])in_sc, (const int32_t (*)[512])in_sum, thr_up,   inter, mc, tid);

            for (uint32_t c = 0u; c < mc; c++) {
                if (dn_is_q3) {
                    q34e_swiglu_quant_q3_stripe_tok(
                        thr_gate + (size_t)c * inter, thr_up + (size_t)c * inter, inter,
                        dn_act + (size_t)c * Q34E_ACT_TOK_BYTES, dn_sc[c], dn_sum[c]
                    );
                } else {
                    q34e_swiglu_quant_q4_stripe_tok(
                        thr_gate + (size_t)c * inter, thr_up + (size_t)c * inter, inter,
                        dn_act + (size_t)c * Q34E_ACT_TOK_BYTES, dn_sc[c], dn_sum[c]
                    );
                }
            }

            q34e_run_mat_range(dn_fmt, dn_base, hs, inter, 0u, hs, dn_act, Q34E_ACT_TOK_BYTES, (const uint16_t (*)[512])dn_sc, (const int32_t (*)[512])dn_sum, thr_out, hs, mc, tid);

            for (uint32_t c = 0u; c < mc; c++) {
                uint32_t tok = (uint32_t)grp->tok_idx[j0 + c];
                uint32_t tk  = (uint32_t)grp->tok_k[j0 + c];
                float *dst = jb->exp_out_b + ((size_t)tok * top_k + tk) * hs;
                __builtin_memcpy(dst, thr_out + (size_t)c * hs, (size_t)hs * sizeof(float));
                jb->exp_w_b[(size_t)tok * 16u + tk] = grp->tok_w[j0 + c];
            }
        }
    }
}

// 4-HVX row-sliced Q3/Q4 striped expert GEMM (32-row aligned splits -> 0-bit identical
// to work-stealing and B=1!). Used when n_groups < nt or !use_canonical (e.g. B=20..32).
__attribute__((noinline))
static void run_q34_moe_rows_batch_slice(uint32_t tid) {
    const q2g_moe_rows_batch_job_t *rj = &g_ctx.q2g_rows_b_job;
    uint32_t nt   = g_ctx.n_threads;
    uint32_t rows = rj->rows;
    uint32_t cols = rj->cols;
    uint32_t m    = rj->m;
    uint32_t fmt  = rj->is_g64; // carries exp_fmt (6 or 7)
    // Round chunk to 32 rows so every slice starts on a 32-row block boundary (bit-exact!).
    uint32_t blk32 = (rows + 31u) >> 5;
    uint32_t b_chunk = (blk32 + nt - 1u) / nt;
    uint32_t r0 = (tid * b_chunk) << 5;
    uint32_t r1 = r0 + (b_chunk << 5);
    if (r0 >= rows) return;
    if (r1 > rows) r1 = rows;

    const uint8_t *xb_base = (const uint8_t *)rj->views;
    const uint16_t (*xb_sc)[512]  = (const uint16_t (*)[512])rj->out_ptrs[1];
    const int32_t  (*xb_sum)[512] = (const int32_t  (*)[512])rj->out_ptrs[2];
    float *out = rj->out_ptrs[0];
    uint32_t out_stride = rows;

    q34e_run_mat_range(fmt, rj->qs_all, rows, cols, r0, r1, xb_base, Q34E_ACT_TOK_BYTES, xb_sc, xb_sum, out, out_stride, m, tid);
}

#endif // AEGON_Q34_EXPERTS_HVX_INC
