// ============================================================================
// Pure-HVX Q3_G32 (3.500 bpw 3-plane SoA) MoE Expert Kernels +
// Mixed-Dtype (.aegon Q2_G64 / Q2_G32 / Q3_G32) Dispatch Leaves (Hexagon v75)
//
// Shared verbatim between Hexagon v75 production (`aegon_dsp_skel.c`) and the
// host HVX emulator (`hvx_host_verify.c`). Must be included after
// `q2_hvx.inc`, `q2_experts_hvx.inc`, and `q3_g32_hvx.inc`.
//
// Leaves:
//   1. Per-thread single-token Q3_G32 expert (`q3e_run_one_q3g32_expert`)
//      with cols=512/1024/2048/gen specializations matching `q2_experts_hvx.inc`
//      and sharing the exact same quarter-packed `q2e_act_g32_t` activation
//      format (`xq0..3`, `xsc = f16(0.5*scale)`, `xsum = 7*sum(x_q)`).
//   2. Batched multi-token Q3_G32 row-range GEMM (`hvx_q3g32_moe_rows_m`,
//      m = 1..4) for Method 16 prefill, taking `q2g32_act_view_t[4]` and
//      matching single-token Q3_G32 bit-for-bit across all shapes & slices.
// ============================================================================

#ifndef AEGON_Q3_EXPERTS_HVX_INC
#define AEGON_Q3_EXPERTS_HVX_INC

// 2-bit per-expert dtype encoding (shared with `blk.L.exps_map`,
// `Qwen4MoeStepDesc::up_is_q4k` when `gate_is_q4k == 5`, and
// `Qwen4ExpGroup::n_toks[31:30]` when `Q4P_FLAG_MIXED_DTYPE` is set).
#define AEGON_EXP_DTYPE_Q2_G64 0u
#define AEGON_EXP_DTYPE_Q2_G32 1u
#define AEGON_EXP_DTYPE_Q3_G32 2u
// 3u reserved (Q4_G32)

#define AEGON_GRP_NTOKS(raw) ((uint32_t)(raw) & 0x3FFFFFFFu)
#define AEGON_GRP_DTYPE(raw) (((uint32_t)(raw) >> 30) & 3u)
#define AEGON_GRP_PACK_NTOKS(n, dt) (((uint32_t)(n) & 0x3FFFFFFFu) | (((uint32_t)(dt) & 3u) << 30))

static __attribute__((always_inline)) inline uint32_t aegon_exp_dtype_at(
    uint32_t packed, uint32_t k
) {
    return (packed >> (k << 1)) & 3u;
}

// Exact 128B-aligned matrix byte offsets matching `crates/aegon-core/src/quant.rs`.
static __attribute__((always_inline)) inline void aegon_q2g64_mat_layout(
    uint32_t rows, uint32_t cols, uint32_t *out_sc_off, uint32_t *out_total_bytes
) {
    uint32_t sc_off = ((rows * (cols >> 2)) + 127u) & ~127u;
    uint32_t total  = ((sc_off + rows * ((cols >> 6) << 1)) + 127u) & ~127u;
    *out_sc_off = sc_off;
    *out_total_bytes = total;
}

static __attribute__((always_inline)) inline void aegon_q2g32_mat_layout(
    uint32_t rows, uint32_t cols, uint32_t *out_sc_off, uint32_t *out_total_bytes
) {
    uint32_t sc_off = ((rows * (cols >> 2)) + 127u) & ~127u;
    uint32_t total  = ((sc_off + rows * ((cols >> 5) << 1)) + 127u) & ~127u;
    *out_sc_off = sc_off;
    *out_total_bytes = total;
}

static __attribute__((always_inline)) inline void aegon_q3g32_mat_layout(
    uint32_t rows, uint32_t cols,
    uint32_t *out_hi1_off, uint32_t *out_sc_off, uint32_t *out_total_bytes
) {
    uint32_t hi1_off = ((rows * (cols >> 2)) + 127u) & ~127u;
    uint32_t sc_off  = ((hi1_off + rows * (cols >> 3)) + 127u) & ~127u;
    uint32_t total   = ((sc_off + rows * ((cols >> 5) << 1)) + 127u) & ~127u;
    *out_hi1_off = hi1_off;
    *out_sc_off = sc_off;
    *out_total_bytes = total;
}

typedef struct {
    const void *lo2;
    const void *hi1;
    const void *sc;
    uint32_t lo2_bytes;
    uint32_t hi1_bytes;
    uint32_t sc_bytes;
} q3e_next_pf_t;

// ============================================================================
// Pure-HVX Q3_G32 & Shared Mixed Activation Quantizers
// ============================================================================

static inline void hvx_quantize_act_q3g32_pad_tail(
    uint32_t cols, uint16_t *sc_dst, int32_t *sum_x7_dst
) {
    uint32_t n_groups = cols >> 5;
    uint32_t pad_end = (n_groups + 63u) & ~63u;
    for (uint32_t g = n_groups; g < pad_end; g++) {
        sc_dst[g] = 0u;
        sum_x7_dst[g] = 0;
    }
}

// Pure-HVX single-token Q3_G32 activation quantizer (matches `hvx_quantize_act_q2g32_range`
// bit-for-bit on `vq0..3` & `sc_dst`, writing `7 * sum(x_q)` to `sum_x7_dst`).
static inline void hvx_quantize_act_q3g32_range(
    const float *src0, const float *src1, uint32_t glu_mode, uint32_t had_log2,
    uint32_t b0, uint32_t b1,
    HVX_Vector *vq0, HVX_Vector *vq1, HVX_Vector *vq2, HVX_Vector *vq3,
    uint16_t *sc_dst, int32_t *sum_x7_dst
) {
    uint32_t al = (glu_mode == 0u)
        ? ((((uintptr_t)src0) & 127u) == 0u)
        : ((((uintptr_t)src0 | (uintptr_t)src1) & 127u) == 0u);
    HVX_Vector v_zero = Q6_V_vzero();

    for (uint32_t g16 = b0; g16 < b1; g16++) {
        uint32_t g_base = g16 << 4;
        HVX_Vector acc0 = v_zero, acc1 = v_zero, acc2 = v_zero, acc3 = v_zero;
        for (uint32_t q4 = 0; q4 < 16u; q4 += 4u) {
            uint32_t g0 = g_base + q4;
            HVX_Vector v[4];
            for (uint32_t j = 0; j < 4u; j++) {
                uint32_t g = g0 + j;
                const float *p0 = src0 + (g << 5);
                HVX_Vector x0 = al ? *(const HVX_Vector *)p0 : hvx_load_unaligned(p0);
                if (glu_mode == 0u) {
                    v[j] = x0;
                } else {
                    const float *p1 = src1 + (g << 5);
                    HVX_Vector x1 = al ? *(const HVX_Vector *)p1 : hvx_load_unaligned(p1);
                    v[j] = (glu_mode == 1u)
                        ? Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_silu_fast(x0), x1))
                        : Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_gelu_tanh(x0), x1));
                }
            }
            hvx_fwht_apply4(&v[0], &v[1], &v[2], &v[3], had_log2);
            for (uint32_t j = 0; j < 4u; j++) {
                uint32_t g = g0 + j;
                float scale;
                int32_t s;
                HVX_Vector vb = hvx_quant_group32_core(v[j], &scale, &s);
                sc_dst[g] = f32_to_f16_bits(scale * 0.5f);
                sum_x7_dst[g] = (s << 3) - s;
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
}

// Single-pass shared G32 quantizer emitting `vq0..3`, `sc_dst`, and optionally
// both `sum_x3_dst` (for Q2_G32) and `sum_x7_dst` (for Q3_G32).
static inline void hvx_quantize_act_g32_dual_had(
    const float *x, uint32_t cols, uint32_t had_log2,
    int8_t *xq0, int8_t *xq1, int8_t *xq2, int8_t *xq3,
    uint16_t *x_sc_hf, int32_t *x_sum_x3, int32_t *x_sum_x7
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
                float scale;
                int32_t s;
                HVX_Vector vb = hvx_quant_group32_core(v[j], &scale, &s);
                x_sc_hf[g] = f32_to_f16_bits(scale * 0.5f);
                if (x_sum_x3) x_sum_x3[g] = s * 3;
                if (x_sum_x7) x_sum_x7[g] = (s << 3) - s;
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
        x_sc_hf[g] = 0u;
        if (x_sum_x3) x_sum_x3[g] = 0;
        if (x_sum_x7) x_sum_x7[g] = 0;
    }
}

// Single-pass mixed quantizer for Method 16 prefill: computes FWHT + group32
// quantization ONCE per 32-el group and emits both G64 (for Q2_G64) and
// G32+Q3 (for Q2_G32 & Q3_G32) activation tables simultaneously!
static inline void hvx_quantize_act_mixed_all_had(
    const float *x, uint32_t cols, uint32_t had_log2,
    HVX_Vector *g64_q0, HVX_Vector *g64_q1, HVX_Vector *g64_q2, HVX_Vector *g64_q3,
    uint16_t *g64_sc, int32_t *g64_se, int32_t *g64_so,
    HVX_Vector *g32_q0, HVX_Vector *g32_q1, HVX_Vector *g32_q2, HVX_Vector *g32_q3,
    uint16_t *g32_sc, int32_t *g32_sum_x3, int32_t *g32_sum_x7
) {
    uint32_t n_groups = cols >> 5;
    uint32_t n_g16 = n_groups >> 4;
    uint32_t x_al = (((uintptr_t)x) & 127u) == 0u;
    HVX_Vector v_zero = Q6_V_vzero();

    for (uint32_t g16 = 0; g16 < n_g16; g16++) {
        uint32_t g_base = g16 << 4;
        HVX_Vector a64_0 = v_zero, a64_1 = v_zero, a64_2 = v_zero, a64_3 = v_zero;
        HVX_Vector a32_0 = v_zero, a32_1 = v_zero, a32_2 = v_zero, a32_3 = v_zero;
        for (uint32_t q4 = 0; q4 < 16u; q4 += 4u) {
            uint32_t g0 = g_base + q4;
            HVX_Vector v[4];
            for (uint32_t j = 0; j < 4u; j++) {
                const float *p = x + ((g0 + j) << 5);
                v[j] = x_al ? *(const HVX_Vector *)p : hvx_load_unaligned(p);
            }
            hvx_fwht_apply4(&v[0], &v[1], &v[2], &v[3], had_log2);
            for (uint32_t j = 0; j < 4u; j += 2u) {
                uint32_t ge = g0 + j;
                uint32_t go = ge + 1u;
                uint32_t G = ge >> 1;
                float sce, sco;
                int32_t se, so;
                HVX_Vector vbe = hvx_quant_group32_core(v[j + 0u], &sce, &se);
                HVX_Vector vbo = hvx_quant_group32_core(v[j + 1u], &sco, &so);
                uint16_t hfe = f32_to_f16_bits(sce * 0.5f);
                uint16_t hfo = f32_to_f16_bits(sco * 0.5f);

                g64_sc[ge] = hfe;
                g64_sc[go] = hfo;
                g64_se[G] = se * 3;
                g64_so[G] = so * 3;
                a64_0 = Q6_V_valign_VVR(vbe, a64_0, 16);
                a64_1 = Q6_V_valign_VVR(Q6_V_vror_VR(vbe, 16), a64_1, 16);
                a64_2 = Q6_V_valign_VVR(vbo, a64_2, 16);
                a64_3 = Q6_V_valign_VVR(Q6_V_vror_VR(vbo, 16), a64_3, 16);

                g32_sc[ge] = hfe;
                g32_sc[go] = hfo;
                g32_sum_x3[ge] = se * 3;
                g32_sum_x3[go] = so * 3;
                g32_sum_x7[ge] = (se << 3) - se;
                g32_sum_x7[go] = (so << 3) - so;
                a32_0 = Q6_V_valign_VVR(vbe, a32_0, 8);
                a32_1 = Q6_V_valign_VVR(Q6_V_vror_VR(vbe, 8), a32_1, 8);
                a32_2 = Q6_V_valign_VVR(Q6_V_vror_VR(vbe, 16), a32_2, 8);
                a32_3 = Q6_V_valign_VVR(Q6_V_vror_VR(vbe, 24), a32_3, 8);
                a32_0 = Q6_V_valign_VVR(vbo, a32_0, 8);
                a32_1 = Q6_V_valign_VVR(Q6_V_vror_VR(vbo, 8), a32_1, 8);
                a32_2 = Q6_V_valign_VVR(Q6_V_vror_VR(vbo, 16), a32_2, 8);
                a32_3 = Q6_V_valign_VVR(Q6_V_vror_VR(vbo, 24), a32_3, 8);
            }
        }
        g64_q0[g16] = a64_0; g64_q1[g16] = a64_1; g64_q2[g16] = a64_2; g64_q3[g16] = a64_3;
        g32_q0[g16] = a32_0; g32_q1[g16] = a32_1; g32_q2[g16] = a32_2; g32_q3[g16] = a32_3;
    }

    hvx_quantize_act_q2g64_pad_tail(cols, g64_sc, g64_se, g64_so);
    uint32_t pad_end = (n_groups + 63u) & ~63u;
    for (uint32_t g = n_groups; g < pad_end; g++) {
        g32_sc[g] = 0u;
        g32_sum_x3[g] = 0;
        g32_sum_x7[g] = 0;
    }
}

// ============================================================================
// Leaf 1: Per-Thread Single-Token Q3_G32 Expert Compute Leaves
// ============================================================================

// Boundary-safe Q3_G32 single-row dot product (ZERO OOB reads on hi1 or sc!).
static __attribute__((noinline)) float q3e_q3g32_dot_row_safe_raw(
    const HVX_Vector * __restrict qv,
    const uint8_t * __restrict hi1_row,
    const uint16_t * __restrict sc_row,
    uint32_t n_hvx,
    const q2e_act_g32_t * __restrict act,
    uint64_t * __restrict pad64
) {
    const HVX_Vector * __restrict xq0 = act->xq0;
    const HVX_Vector * __restrict xq1 = act->xq1;
    const HVX_Vector * __restrict xq2 = act->xq2;
    const HVX_Vector * __restrict xq3 = act->xq3;
    const HVX_Vector * __restrict x_sc_hf_v = act->xsc;
    const HVX_Vector * __restrict x_sum_x7_v = act->xsum;

    uint32_t n_sb = n_hvx >> 2;
    uint32_t rem = n_hvx & 3u;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector acc = v_zero;

    for (uint32_t sb = 0; sb < n_sb; sb++) {
        uint32_t b = sb << 2;
        uint32_t h = sb << 1;

        HVX_Vector H0 = hvx_load_tail_u64_safe(hi1_row + ((size_t)h << 7), 16u, pad64, v_zero);
        HVX_VectorPair hp0 = hvx_q3_unpack_hi1(H0, v_0f);
        HVX_Vector d0 = hvx_q3_dot16(qv[b + 0u], Q6_V_lo_W(hp0), xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03, v_04, v_zero);
        HVX_Vector d1 = hvx_q3_dot16(qv[b + 1u], Q6_V_hi_W(hp0), xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03, v_04, v_zero);
        HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
        dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x7_v[h + 0u]);

        HVX_Vector H1 = hvx_load_tail_u64_safe(hi1_row + ((size_t)(h + 1u) << 7), 16u, pad64, v_zero);
        HVX_VectorPair hp1 = hvx_q3_unpack_hi1(H1, v_0f);
        HVX_Vector d2 = hvx_q3_dot16(qv[b + 2u], Q6_V_lo_W(hp1), xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03, v_04, v_zero);
        HVX_Vector d3 = hvx_q3_dot16(qv[b + 3u], Q6_V_hi_W(hp1), xq0[b + 3u], xq1[b + 3u], xq2[b + 3u], xq3[b + 3u], v_03, v_04, v_zero);
        HVX_Vector dots_hi = hvx_deal_add_w(d3, d2);
        dots_hi = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_hi, dots_hi), x_sum_x7_v[h + 1u]);

        HVX_Vector w_sc = hvx_load_tail_u64_safe(sc_row + (sb << 6), 16u, pad64, v_zero);
        acc = hvx_q3_fold64(acc, dots_lo, dots_hi, w_sc, x_sc_hf_v[sb]);
    }
    if (rem > 0u) {
        uint32_t b = n_sb << 2;
        uint32_t h = n_sb << 1;

        HVX_Vector H0 = hvx_load_tail_u64_safe(hi1_row + ((size_t)h << 7), (rem >= 2u) ? 16u : 8u, pad64, v_zero);
        HVX_VectorPair hp0 = hvx_q3_unpack_hi1(H0, v_0f);
        HVX_Vector d0 = hvx_q3_dot16(qv[b + 0u], Q6_V_lo_W(hp0), xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03, v_04, v_zero);
        HVX_Vector d1 = (rem >= 2u)
            ? hvx_q3_dot16(qv[b + 1u], Q6_V_hi_W(hp0), xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03, v_04, v_zero)
            : v_zero;
        HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
        dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x7_v[h + 0u]);

        HVX_Vector dots_hi = v_zero;
        if (rem >= 3u) {
            HVX_Vector H1 = hvx_load_tail_u64_safe(hi1_row + ((size_t)(h + 1u) << 7), 8u, pad64, v_zero);
            HVX_VectorPair hp1 = hvx_q3_unpack_hi1(H1, v_0f);
            HVX_Vector d2 = hvx_q3_dot16(qv[b + 2u], Q6_V_lo_W(hp1), xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03, v_04, v_zero);
            dots_hi = hvx_deal_add_w(v_zero, d2);
            dots_hi = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_hi, dots_hi), x_sum_x7_v[h + 1u]);
        }

        HVX_Vector w_sc = hvx_load_tail_u64_safe(sc_row + (n_sb << 6), rem << 2, pad64, v_zero);
        acc = hvx_q3_fold64(acc, dots_lo, dots_hi, w_sc, x_sc_hf_v[n_sb]);
    }
    return hvx_reduce_qf32_scalar(acc);
}

// Fast unreduced QF32 accumulator for general cols % 512 == 0 (safe for r < r1_fast).
static __attribute__((always_inline)) inline HVX_Vector q3e_q3g32_dot_row_mod32(
    const HVX_Vector * __restrict qv,
    const uint8_t * __restrict hi1_row,
    const uint8_t * __restrict sc_bytes,
    size_t sc_off,
    uint32_t n_hvx,
    const q2e_act_g32_t * __restrict act,
    HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_0f, HVX_Vector v_zero,
    HVX_Vector v_tail_mask
) {
    const HVX_Vector * __restrict xq0 = act->xq0;
    const HVX_Vector * __restrict xq1 = act->xq1;
    const HVX_Vector * __restrict xq2 = act->xq2;
    const HVX_Vector * __restrict xq3 = act->xq3;
    const HVX_Vector * __restrict x_sc_hf_v = act->xsc;
    const HVX_Vector * __restrict x_sum_x7_v = act->xsum;

    uint32_t n_sb = n_hvx >> 2;
    uint32_t rem = n_hvx & 3u;
    HVX_Vector acc = v_zero;

    for (uint32_t sb = 0; sb < n_sb; sb++) {
        uint32_t b = sb << 2;
        uint32_t h = sb << 1;

        HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hvx_load_unaligned(hi1_row + ((size_t)h << 7)), v_0f);
        HVX_Vector d0 = hvx_q3_dot16(qv[b + 0u], Q6_V_lo_W(hp0), xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03, v_04, v_zero);
        HVX_Vector d1 = hvx_q3_dot16(qv[b + 1u], Q6_V_hi_W(hp0), xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03, v_04, v_zero);
        HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
        dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x7_v[h + 0u]);

        HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hvx_load_unaligned(hi1_row + ((size_t)(h + 1u) << 7)), v_0f);
        HVX_Vector d2 = hvx_q3_dot16(qv[b + 2u], Q6_V_lo_W(hp1), xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03, v_04, v_zero);
        HVX_Vector d3 = hvx_q3_dot16(qv[b + 3u], Q6_V_hi_W(hp1), xq0[b + 3u], xq1[b + 3u], xq2[b + 3u], xq3[b + 3u], v_03, v_04, v_zero);
        HVX_Vector dots_hi = hvx_deal_add_w(d3, d2);
        dots_hi = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_hi, dots_hi), x_sum_x7_v[h + 1u]);

        HVX_Vector w_sc = hvx_load_sc_mod32(sc_bytes, sc_off + ((size_t)sb << 7));
        acc = hvx_q3_fold64(acc, dots_lo, dots_hi, w_sc, x_sc_hf_v[sb]);
    }
    if (rem > 0u) {
        uint32_t b = n_sb << 2;
        uint32_t h = n_sb << 1;

        HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hvx_load_unaligned(hi1_row + ((size_t)h << 7)), v_0f);
        HVX_Vector d0 = hvx_q3_dot16(qv[b + 0u], Q6_V_lo_W(hp0), xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03, v_04, v_zero);
        HVX_Vector d1 = (rem >= 2u)
            ? hvx_q3_dot16(qv[b + 1u], Q6_V_hi_W(hp0), xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03, v_04, v_zero)
            : v_zero;
        HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
        dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x7_v[h + 0u]);

        HVX_Vector dots_hi = v_zero;
        if (rem >= 3u) {
            HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hvx_load_unaligned(hi1_row + ((size_t)(h + 1u) << 7)), v_0f);
            HVX_Vector d2 = hvx_q3_dot16(qv[b + 2u], Q6_V_lo_W(hp1), xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03, v_04, v_zero);
            dots_hi = hvx_deal_add_w(v_zero, d2);
            dots_hi = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_hi, dots_hi), x_sum_x7_v[h + 1u]);
        }

        HVX_Vector w_sc = Q6_V_vand_VV(hvx_load_sc_mod32(sc_bytes, sc_off + ((size_t)n_sb << 7)), v_tail_mask);
        acc = hvx_q3_fold64(acc, dots_lo, dots_hi, w_sc, x_sc_hf_v[n_sb]);
    }
    return acc;
}

// Pack 4 consecutive Q3_G32 rows of cols=512 (1 lo2 vec/row, 64B hi1/row ->
// 2 aligned hi1 vecs per 4 rows, 32B scales/row -> 1 aligned 128B scale vec)
// into 1 fold64 -> 1 vector (8 lanes/row).
static __attribute__((always_inline)) inline HVX_Vector q3e_q3g32_cols512_pack4(
    const HVX_Vector * __restrict qv,
    const HVX_Vector * __restrict hv,
    HVX_Vector w_sc4,
    HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
    HVX_Vector v_xsc_rep4, HVX_Vector v_xsum_rep2,
    HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_0f, HVX_Vector v_zero
) {
    HVX_VectorPair hp01 = hvx_q3_unpack_hi1(hv[0], v_0f);
    HVX_Vector d0 = hvx_q3_dot16(qv[0], Q6_V_lo_W(hp01), x0, x1, x2, x3, v_03, v_04, v_zero);
    HVX_Vector d1 = hvx_q3_dot16(qv[1], Q6_V_hi_W(hp01), x0, x1, x2, x3, v_03, v_04, v_zero);
    HVX_Vector dots_01 = hvx_deal_add_w(d1, d0);
    dots_01 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_01, dots_01), v_xsum_rep2);

    HVX_VectorPair hp23 = hvx_q3_unpack_hi1(hv[1], v_0f);
    HVX_Vector d2 = hvx_q3_dot16(qv[2], Q6_V_lo_W(hp23), x0, x1, x2, x3, v_03, v_04, v_zero);
    HVX_Vector d3 = hvx_q3_dot16(qv[3], Q6_V_hi_W(hp23), x0, x1, x2, x3, v_03, v_04, v_zero);
    HVX_Vector dots_23 = hvx_deal_add_w(d3, d2);
    dots_23 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_23, dots_23), v_xsum_rep2);

    HVX_Vector q = hvx_q3_fold64(v_zero, dots_01, dots_23, w_sc4, v_xsc_rep4);
    // Preserve exact 64B and 32B QF32 zero-folds of hvx_reduce_qf32_scalar on hardware.
    q = Q6_Vqf32_vadd_Vqf32Vqf32(q, v_zero);
    q = Q6_Vqf32_vadd_Vqf32Vqf32(q, v_zero);
    return q;
}

__attribute__((noinline))
static void q3e_q3g32_gemv_cols512(
    const HVX_Vector * __restrict qv,
    const uint8_t * __restrict hi1_base,
    const uint16_t * __restrict sc_base,
    uint32_t rows,
    const q2e_act_g32_t * __restrict act,
    float * __restrict dst,
    uint64_t * __restrict pad64,
    const q3e_next_pf_t * __restrict next_pf
) {
    const HVX_Vector * __restrict hv  = (const HVX_Vector *)hi1_base;
    const HVX_Vector * __restrict scv = (const HVX_Vector *)sc_base;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector x0 = act->xq0[0], x1 = act->xq1[0], x2 = act->xq2[0], x3 = act->xq3[0];
    HVX_Vector v_xsc_rep4 = q2e_rep32_x4(act->xsc[0], v_zero);
    HVX_Vector v_xsum_rep2 = q2e_rep64_x2(act->xsum[0], v_zero);

    uint32_t r = 0u;
    for (; r + 31u < rows; r += 32u) {
        if (r + 64u < rows) {
            uint32_t pf = (rows - (r + 64u)) < 32u ? (rows - (r + 64u)) : 32u;
            l2fetch_1d(qv + r + 64u, pf << 7);
            l2fetch_1d(hi1_base + ((size_t)(r + 64u) << 6), pf << 6);
            l2fetch_1d(sc_base + ((size_t)(r + 64u) << 4), pf << 5);
        } else if (next_pf && next_pf->lo2 && r + 32u >= rows) {
            l2fetch_1d(next_pf->lo2, next_pf->lo2_bytes);
            if (next_pf->hi1) l2fetch_1d(next_pf->hi1, next_pf->hi1_bytes);
            l2fetch_1d(next_pf->sc, next_pf->sc_bytes);
        }
        HVX_Vector q_buf[8];
        const HVX_Vector * __restrict qr = qv + r;
        const HVX_Vector * __restrict hr = hv + (r >> 1);
        const HVX_Vector * __restrict sr = scv + (r >> 2);
        Q2E_NO_UNROLL
        for (uint32_t j = 0; j < 8u; j++) {
            q_buf[j] = q3e_q3g32_cols512_pack4(
                qr + (j << 2), hr + (j << 1), sr[j],
                x0, x1, x2, x3, v_xsc_rep4, v_xsum_rep2, v_03, v_04, v_0f, v_zero
            );
        }
        HVX_Vector o0 = q2e_fold16(q_buf[0], q_buf[1]);
        HVX_Vector o1 = q2e_fold16(q_buf[2], q_buf[3]);
        HVX_Vector o2 = q2e_fold16(q_buf[4], q_buf[5]);
        HVX_Vector o3 = q2e_fold16(q_buf[6], q_buf[7]);
        hvx_store_unaligned(dst + r, q2e_fold4_sf(q2e_fold8(o0, o1), q2e_fold8(o2, o3)));
    }
    for (; r + 3u < rows; r += 4u) {
        HVX_Vector q = q3e_q3g32_cols512_pack4(
            qv + r, hv + (r >> 1), scv[r >> 2],
            x0, x1, x2, x3, v_xsc_rep4, v_xsum_rep2, v_03, v_04, v_0f, v_zero
        );
        q2e_reduce4_store(q, dst + r, 4u);
    }
    for (; r < rows; r++) {
        dst[r] = q3e_q3g32_dot_row_safe_raw(
            qv + r, hi1_base + ((size_t)r << 6), sc_base + ((size_t)r << 4), 1u, act, pad64
        );
    }
}

// Pack 2 consecutive Q3_G32 rows of cols=1024 (2 lo2 vecs/row, 1 aligned hi1 vec/row,
// 64B scales/row -> 1 aligned 128B scale vec per 2 rows) into 1 fold64 -> 1 vector (16 lanes/row).
static __attribute__((always_inline)) inline HVX_Vector q3e_q3g32_cols1024_pack2(
    const HVX_Vector * __restrict qv,
    const HVX_Vector * __restrict hv,
    HVX_Vector w_sc2,
    const q2e_act_g32_t * __restrict act,
    HVX_Vector v_xsc_rep2, HVX_Vector x_sum0,
    HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_0f, HVX_Vector v_zero
) {
    Q2E_BARRIER_PTR(act);
    HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv[0], v_0f);
    HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv[1], v_0f);
    HVX_Vector d0_0, d0_1;
    {
        HVX_Vector x0 = act->xq0[0], x1 = act->xq1[0], x2 = act->xq2[0], x3 = act->xq3[0];
        d0_0 = hvx_q3_dot16(qv[0], Q6_V_lo_W(hp0), x0, x1, x2, x3, v_03, v_04, v_zero);
        d0_1 = hvx_q3_dot16(qv[2], Q6_V_lo_W(hp1), x0, x1, x2, x3, v_03, v_04, v_zero);
    }
    HVX_Vector dots_0, dots_1;
    {
        HVX_Vector x0 = act->xq0[1], x1 = act->xq1[1], x2 = act->xq2[1], x3 = act->xq3[1];
        dots_0 = hvx_deal_add_w(hvx_q3_dot16(qv[1], Q6_V_hi_W(hp0), x0, x1, x2, x3, v_03, v_04, v_zero), d0_0);
        dots_0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_0, dots_0), x_sum0);
        dots_1 = hvx_deal_add_w(hvx_q3_dot16(qv[3], Q6_V_hi_W(hp1), x0, x1, x2, x3, v_03, v_04, v_zero), d0_1);
        dots_1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_1, dots_1), x_sum0);
    }
    HVX_Vector s01 = hvx_q3_fold64(v_zero, dots_0, dots_1, w_sc2, v_xsc_rep2);
    // Preserve exact 64B QF32 zero-fold of hvx_reduce_qf32_scalar on hardware.
    return Q6_Vqf32_vadd_Vqf32Vqf32(s01, v_zero);
}

__attribute__((noinline))
static void q3e_q3g32_gemv_cols1024(
    const HVX_Vector * __restrict qv,
    const uint8_t * __restrict hi1_base,
    const uint16_t * __restrict sc_base,
    uint32_t rows,
    const q2e_act_g32_t * __restrict act,
    float * __restrict dst,
    uint64_t * __restrict pad64,
    const q3e_next_pf_t * __restrict next_pf
) {
    const HVX_Vector * __restrict hv  = (const HVX_Vector *)hi1_base;
    const HVX_Vector * __restrict scv = (const HVX_Vector *)sc_base;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_xsc_rep2 = q2e_rep64_x2(act->xsc[0], v_zero);
    HVX_Vector x_sum0 = act->xsum[0];

    uint32_t r = 0u;
    for (; r + 31u < rows; r += 32u) {
        if (r + 32u < rows) {
            uint32_t pf = (rows - (r + 32u)) < 32u ? (rows - (r + 32u)) : 32u;
            l2fetch_1d(qv + ((size_t)(r + 32u) << 1), pf << 8);
            l2fetch_1d(hv + (r + 32u), pf << 7);
            l2fetch_1d(sc_base + ((size_t)(r + 32u) << 5), pf << 6);
        } else if (next_pf && next_pf->lo2) {
            l2fetch_1d(next_pf->lo2, next_pf->lo2_bytes);
            if (next_pf->hi1) l2fetch_1d(next_pf->hi1, next_pf->hi1_bytes);
            l2fetch_1d(next_pf->sc, next_pf->sc_bytes);
        }
        HVX_Vector s_buf[16];
        const HVX_Vector * __restrict qr = qv + ((size_t)r << 1);
        const HVX_Vector * __restrict hr = hv + r;
        const HVX_Vector * __restrict sr = scv + (r >> 1);
        Q2E_NO_UNROLL
        for (uint32_t j = 0; j < 16u; j++) {
            s_buf[j] = q3e_q3g32_cols1024_pack2(
                qr + (j << 2), hr + (j << 1), sr[j],
                act, v_xsc_rep2, x_sum0, v_03, v_04, v_0f, v_zero
            );
        }
        HVX_Vector o0 = q2e_fold16(q2e_fold32(s_buf[ 0], s_buf[ 1]), q2e_fold32(s_buf[ 2], s_buf[ 3]));
        HVX_Vector o1 = q2e_fold16(q2e_fold32(s_buf[ 4], s_buf[ 5]), q2e_fold32(s_buf[ 6], s_buf[ 7]));
        HVX_Vector o2 = q2e_fold16(q2e_fold32(s_buf[ 8], s_buf[ 9]), q2e_fold32(s_buf[10], s_buf[11]));
        HVX_Vector o3 = q2e_fold16(q2e_fold32(s_buf[12], s_buf[13]), q2e_fold32(s_buf[14], s_buf[15]));
        hvx_store_unaligned(dst + r, q2e_fold4_sf(q2e_fold8(o0, o1), q2e_fold8(o2, o3)));
    }
    for (; r + 1u < rows; r += 2u) {
        HVX_Vector s = q3e_q3g32_cols1024_pack2(
            qv + ((size_t)r << 1), hv + r, scv[r >> 1],
            act, v_xsc_rep2, x_sum0, v_03, v_04, v_0f, v_zero
        );
        q2e_reduce2_store(s, dst + r, 2u);
    }
    if (r < rows) {
        dst[r] = q3e_q3g32_dot_row_safe_raw(
            qv + ((size_t)r << 1), hi1_base + ((size_t)r << 7), sc_base + ((size_t)r << 5), 2u, act, pad64
        );
    }
}

// Compute 2 consecutive Q3_G32 rows of cols=2048 (4 lo2 vecs/row, 2 aligned hi1 vecs/row,
// 1 aligned 128B scale vec/row), sharing activation loads across both rows with ZERO spills.
static __attribute__((always_inline)) inline HVX_Vector q3e_q3g32_cols2048_2rows(
    const HVX_Vector * __restrict qv,
    const HVX_Vector * __restrict hv,
    const HVX_Vector * __restrict scv,
    const q2e_act_g32_t * __restrict act,
    HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_0f, HVX_Vector v_zero
) {
    Q2E_BARRIER_PTR(act);
    HVX_Vector dl0, dl1;
    {
        HVX_VectorPair hp0_0 = hvx_q3_unpack_hi1(hv[0], v_0f);
        HVX_VectorPair hp0_1 = hvx_q3_unpack_hi1(hv[2], v_0f);
        HVX_Vector d0_0, d0_1;
        {
            HVX_Vector x0 = act->xq0[0], x1 = act->xq1[0], x2 = act->xq2[0], x3 = act->xq3[0];
            d0_0 = hvx_q3_dot16(qv[0], Q6_V_lo_W(hp0_0), x0, x1, x2, x3, v_03, v_04, v_zero);
            d0_1 = hvx_q3_dot16(qv[4], Q6_V_lo_W(hp0_1), x0, x1, x2, x3, v_03, v_04, v_zero);
        }
        {
            HVX_Vector x0 = act->xq0[1], x1 = act->xq1[1], x2 = act->xq2[1], x3 = act->xq3[1];
            HVX_Vector x_sum0 = act->xsum[0];
            dl0 = hvx_deal_add_w(hvx_q3_dot16(qv[1], Q6_V_hi_W(hp0_0), x0, x1, x2, x3, v_03, v_04, v_zero), d0_0);
            dl0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl0, dl0), x_sum0);
            dl1 = hvx_deal_add_w(hvx_q3_dot16(qv[5], Q6_V_hi_W(hp0_1), x0, x1, x2, x3, v_03, v_04, v_zero), d0_1);
            dl1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl1, dl1), x_sum0);
        }
    }
    Q2E_BARRIER_PTR(act);
    HVX_Vector a0, a1;
    {
        HVX_VectorPair hp1_0 = hvx_q3_unpack_hi1(hv[1], v_0f);
        HVX_VectorPair hp1_1 = hvx_q3_unpack_hi1(hv[3], v_0f);
        HVX_Vector d2_0, d2_1;
        {
            HVX_Vector x0 = act->xq0[2], x1 = act->xq1[2], x2 = act->xq2[2], x3 = act->xq3[2];
            d2_0 = hvx_q3_dot16(qv[2], Q6_V_lo_W(hp1_0), x0, x1, x2, x3, v_03, v_04, v_zero);
            d2_1 = hvx_q3_dot16(qv[6], Q6_V_lo_W(hp1_1), x0, x1, x2, x3, v_03, v_04, v_zero);
        }
        {
            HVX_Vector x0 = act->xq0[3], x1 = act->xq1[3], x2 = act->xq2[3], x3 = act->xq3[3];
            HVX_Vector x_sum1 = act->xsum[1];
            HVX_Vector x_sc = act->xsc[0];
            HVX_Vector dh0 = hvx_deal_add_w(hvx_q3_dot16(qv[3], Q6_V_hi_W(hp1_0), x0, x1, x2, x3, v_03, v_04, v_zero), d2_0);
            dh0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh0, dh0), x_sum1);
            a0 = hvx_q3_fold64(v_zero, dl0, dh0, scv[0], x_sc);

            HVX_Vector dh1 = hvx_deal_add_w(hvx_q3_dot16(qv[7], Q6_V_hi_W(hp1_1), x0, x1, x2, x3, v_03, v_04, v_zero), d2_1);
            dh1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh1, dh1), x_sum1);
            a1 = hvx_q3_fold64(v_zero, dl1, dh1, scv[1], x_sc);
        }
    }
    return q2e_fold64(a0, a1);
}

__attribute__((noinline))
static void q3e_q3g32_gemv_cols2048(
    const HVX_Vector * __restrict qv,
    const HVX_Vector * __restrict hv,
    const HVX_Vector * __restrict scv,
    uint32_t rows,
    const q2e_act_g32_t * __restrict act,
    float * __restrict dst,
    const q3e_next_pf_t * __restrict next_pf
) {
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t r = 0u;
    for (; r + 31u < rows; r += 32u) {
        if (r + 32u < rows) {
            uint32_t pf = (rows - (r + 32u)) < 32u ? (rows - (r + 32u)) : 32u;
            l2fetch_1d(qv + ((size_t)(r + 32u) << 2), pf << 9);
            l2fetch_1d(hv + ((size_t)(r + 32u) << 1), pf << 8);
            l2fetch_1d(scv + (r + 32u), pf << 7);
        } else if (next_pf && next_pf->lo2) {
            l2fetch_1d(next_pf->lo2, next_pf->lo2_bytes);
            if (next_pf->hi1) l2fetch_1d(next_pf->hi1, next_pf->hi1_bytes);
            l2fetch_1d(next_pf->sc, next_pf->sc_bytes);
        }
        HVX_Vector s_buf[16];
        const HVX_Vector * __restrict qr = qv + ((size_t)r << 2);
        const HVX_Vector * __restrict hr = hv + ((size_t)r << 1);
        const HVX_Vector * __restrict sr = scv + r;
        Q2E_NO_UNROLL
        for (uint32_t j = 0; j < 16u; j++) {
            s_buf[j] = q3e_q3g32_cols2048_2rows(
                qr + (j << 3), hr + (j << 2), sr + (j << 1),
                act, v_03, v_04, v_0f, v_zero
            );
        }
        HVX_Vector o0 = q2e_fold16(q2e_fold32(s_buf[ 0], s_buf[ 1]), q2e_fold32(s_buf[ 2], s_buf[ 3]));
        HVX_Vector o1 = q2e_fold16(q2e_fold32(s_buf[ 4], s_buf[ 5]), q2e_fold32(s_buf[ 6], s_buf[ 7]));
        HVX_Vector o2 = q2e_fold16(q2e_fold32(s_buf[ 8], s_buf[ 9]), q2e_fold32(s_buf[10], s_buf[11]));
        HVX_Vector o3 = q2e_fold16(q2e_fold32(s_buf[12], s_buf[13]), q2e_fold32(s_buf[14], s_buf[15]));
        hvx_store_unaligned(dst + r, q2e_fold4_sf(q2e_fold8(o0, o1), q2e_fold8(o2, o3)));
    }
    for (; r + 1u < rows; r += 2u) {
        HVX_Vector s = q3e_q3g32_cols2048_2rows(
            qv + ((size_t)r << 2), hv + ((size_t)r << 1), scv + r,
            act, v_03, v_04, v_0f, v_zero
        );
        q2e_reduce2_store(s, dst + r, 2u);
    }
    if (r < rows) {
        HVX_Vector a = hvx_q3_dot_row_aligned_sb64(
            qv + ((size_t)r << 2), hv + ((size_t)r << 1), scv + r, 1u,
            act->xq0, act->xq1, act->xq2, act->xq3, act->xsc, act->xsum,
            v_03, v_04, v_0f, v_zero
        );
        dst[r] = hvx_reduce_qf32_scalar(a);
    }
}

// General Q3_G32 GEMV for arbitrary cols % 512 == 0 with 32-row transpose reduction.
__attribute__((noinline))
static void q3e_q3g32_gemv_gen(
    const uint8_t * __restrict lo2,
    const uint8_t * __restrict hi1,
    const uint16_t * __restrict sc,
    uint32_t rows, uint32_t cols,
    const q2e_act_g32_t * __restrict act,
    float * __restrict dst,
    uint64_t * __restrict pad64,
    const q3e_next_pf_t * __restrict next_pf
) {
    uint32_t q_stride = cols >> 2;
    uint32_t h_stride = cols >> 3;
    uint32_t n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1;
    uint32_t n_hvx = cols >> 9;
    uint32_t rem = n_hvx & 3u;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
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
            l2fetch_1d(lo2 + (size_t)(r + 32u) * q_stride, pf * q_stride);
            l2fetch_1d(hi1 + (size_t)(r + 32u) * h_stride, pf * h_stride);
            l2fetch_1d(sc_b + (size_t)(r + 32u) * sc_row_bytes, pf * sc_row_bytes);
        } else if (next_pf && next_pf->lo2) {
            l2fetch_1d(next_pf->lo2, next_pf->lo2_bytes);
            if (next_pf->hi1) l2fetch_1d(next_pf->hi1, next_pf->hi1_bytes);
            l2fetch_1d(next_pf->sc, next_pf->sc_bytes);
        }
        HVX_Vector q_buf[8];
        Q2E_NO_UNROLL
        for (uint32_t j = 0; j < 8u; j++) {
            uint32_t rk = r + (j << 2);
            HVX_Vector a0 = q3e_q3g32_dot_row_mod32((const HVX_Vector *)(lo2 + (size_t)(rk + 0u) * q_stride), hi1 + (size_t)(rk + 0u) * h_stride, sc_b, (size_t)(rk + 0u) * sc_row_bytes, n_hvx, act, v_03, v_04, v_0f, v_zero, v_mask);
            HVX_Vector a1 = q3e_q3g32_dot_row_mod32((const HVX_Vector *)(lo2 + (size_t)(rk + 1u) * q_stride), hi1 + (size_t)(rk + 1u) * h_stride, sc_b, (size_t)(rk + 1u) * sc_row_bytes, n_hvx, act, v_03, v_04, v_0f, v_zero, v_mask);
            HVX_Vector a2 = q3e_q3g32_dot_row_mod32((const HVX_Vector *)(lo2 + (size_t)(rk + 2u) * q_stride), hi1 + (size_t)(rk + 2u) * h_stride, sc_b, (size_t)(rk + 2u) * sc_row_bytes, n_hvx, act, v_03, v_04, v_0f, v_zero, v_mask);
            HVX_Vector a3 = q3e_q3g32_dot_row_mod32((const HVX_Vector *)(lo2 + (size_t)(rk + 3u) * q_stride), hi1 + (size_t)(rk + 3u) * h_stride, sc_b, (size_t)(rk + 3u) * sc_row_bytes, n_hvx, act, v_03, v_04, v_0f, v_zero, v_mask);
            q_buf[j] = q2e_fold64_32(a0, a1, a2, a3);
        }
        HVX_Vector o0 = q2e_fold16(q_buf[0], q_buf[1]);
        HVX_Vector o1 = q2e_fold16(q_buf[2], q_buf[3]);
        HVX_Vector o2 = q2e_fold16(q_buf[4], q_buf[5]);
        HVX_Vector o3 = q2e_fold16(q_buf[6], q_buf[7]);
        hvx_store_unaligned(dst + r, q2e_fold4_sf(q2e_fold8(o0, o1), q2e_fold8(o2, o3)));
    }
    for (; r + 3u < r1_fast; r += 4u) {
        HVX_Vector a0 = q3e_q3g32_dot_row_mod32((const HVX_Vector *)(lo2 + (size_t)(r + 0u) * q_stride), hi1 + (size_t)(r + 0u) * h_stride, sc_b, (size_t)(r + 0u) * sc_row_bytes, n_hvx, act, v_03, v_04, v_0f, v_zero, v_mask);
        HVX_Vector a1 = q3e_q3g32_dot_row_mod32((const HVX_Vector *)(lo2 + (size_t)(r + 1u) * q_stride), hi1 + (size_t)(r + 1u) * h_stride, sc_b, (size_t)(r + 1u) * sc_row_bytes, n_hvx, act, v_03, v_04, v_0f, v_zero, v_mask);
        HVX_Vector a2 = q3e_q3g32_dot_row_mod32((const HVX_Vector *)(lo2 + (size_t)(r + 2u) * q_stride), hi1 + (size_t)(r + 2u) * h_stride, sc_b, (size_t)(r + 2u) * sc_row_bytes, n_hvx, act, v_03, v_04, v_0f, v_zero, v_mask);
        HVX_Vector a3 = q3e_q3g32_dot_row_mod32((const HVX_Vector *)(lo2 + (size_t)(r + 3u) * q_stride), hi1 + (size_t)(r + 3u) * h_stride, sc_b, (size_t)(r + 3u) * sc_row_bytes, n_hvx, act, v_03, v_04, v_0f, v_zero, v_mask);
        q2e_reduce4_store(q2e_fold64_32(a0, a1, a2, a3), dst + r, 4u);
    }
    for (; r < rows; r++) {
        dst[r] = q3e_q3g32_dot_row_safe_raw(
            (const HVX_Vector *)(lo2 + (size_t)r * q_stride),
            hi1 + (size_t)r * h_stride,
            sc + (size_t)r * n_groups, n_hvx, act, pad64
        );
    }
}

static inline void q3e_dispatch_q3g32_gemv(
    const uint8_t *lo2, const uint8_t *hi1, const uint16_t *sc,
    uint32_t rows, uint32_t cols,
    const q2e_act_g32_t *act,
    float *dst, uint64_t *pad64,
    const q3e_next_pf_t *next_pf
) {
    if (cols == 512u) {
        q3e_q3g32_gemv_cols512((const HVX_Vector *)lo2, hi1, sc, rows, act, dst, pad64, next_pf);
    } else if (cols == 2048u) {
        q3e_q3g32_gemv_cols2048((const HVX_Vector *)lo2, (const HVX_Vector *)hi1, (const HVX_Vector *)sc, rows, act, dst, next_pf);
    } else if (cols == 1024u) {
        q3e_q3g32_gemv_cols1024((const HVX_Vector *)lo2, hi1, sc, rows, act, dst, pad64, next_pf);
    } else {
        q3e_q3g32_gemv_gen(lo2, hi1, sc, rows, cols, act, dst, pad64, next_pf);
    }
}

static inline void q3e_run_one_q3g32_expert(
    const uint8_t *gate_lo2, const uint8_t *gate_hi1, const uint16_t *gate_sc,
    const uint8_t *up_lo2,   const uint8_t *up_hi1,   const uint16_t *up_sc,
    const uint8_t *down_lo2, const uint8_t *down_hi1, const uint16_t *down_sc,
    uint32_t hs, uint32_t inter, uint32_t exps_had_log2,
    const q2e_act_g32_t *g_act,
    float *gate_buf, float *up_buf, float *exp_dst,
    uint64_t *pad64,
    const q3e_next_pf_t *next_pf
) {
    uint32_t g_q_stride = hs >> 2;
    uint32_t g_h_stride = hs >> 3;
    uint32_t g_sc_row_bytes = (hs >> 5) << 1;
    uint32_t d_q_stride = inter >> 2;
    uint32_t d_h_stride = inter >> 3;
    uint32_t d_sc_row_bytes = (inter >> 5) << 1;
    uint32_t d_n_hvx = inter >> 9;

    uint32_t g_warm = inter < 32u ? inter : 32u;
    uint32_t d_warm = hs < 64u ? hs : 64u;

    l2fetch_1d(gate_lo2, g_warm * g_q_stride);
    l2fetch_1d(gate_hi1, g_warm * g_h_stride);
    l2fetch_1d(gate_sc,  g_warm * g_sc_row_bytes);

    q3e_next_pf_t pf_up = { up_lo2, up_hi1, up_sc, g_warm * g_q_stride, g_warm * g_h_stride, g_warm * g_sc_row_bytes };
    q3e_dispatch_q3g32_gemv(gate_lo2, gate_hi1, gate_sc, inter, hs, g_act, gate_buf, pad64, &pf_up);

    q3e_next_pf_t pf_dn = { down_lo2, down_hi1, down_sc, d_warm * d_q_stride, d_warm * d_h_stride, d_warm * d_sc_row_bytes };
    q3e_dispatch_q3g32_gemv(up_lo2, up_hi1, up_sc, inter, hs, g_act, up_buf, pad64, &pf_dn);

    // Phase 3: Fused SwiGLU + optional FWHT + Q3_G32 quantize (7 * sum(x_q)).
    int8_t in_q0[256] __attribute__((aligned(128)));
    int8_t in_q1[256] __attribute__((aligned(128)));
    int8_t in_q2[256] __attribute__((aligned(128)));
    int8_t in_q3[256] __attribute__((aligned(128)));
    uint16_t in_sc[64] __attribute__((aligned(128)));
    int32_t in_sum[64] __attribute__((aligned(128)));
    hvx_quantize_act_q3g32_range(
        gate_buf, up_buf, 1u, exps_had_log2, 0u, d_n_hvx,
        (HVX_Vector *)in_q0, (HVX_Vector *)in_q1, (HVX_Vector *)in_q2, (HVX_Vector *)in_q3,
        in_sc, in_sum
    );
    hvx_quantize_act_q3g32_pad_tail(inter, in_sc, in_sum);

    q2e_act_g32_t d_act = {
        (const HVX_Vector *)in_q0, (const HVX_Vector *)in_q1,
        (const HVX_Vector *)in_q2, (const HVX_Vector *)in_q3,
        (const HVX_Vector *)in_sc, (const HVX_Vector *)in_sum
    };
    q3e_dispatch_q3g32_gemv(down_lo2, down_hi1, down_sc, hs, inter, &d_act, exp_dst, pad64, next_pf);
}

// ============================================================================
// Leaf 2: Batched Multi-Token Q3_G32 MoE Kernel (m = 1..4) for Method 16
// Exact bit-for-bit match to single-row Q3_G32 for every shape (cols % 512 == 0).
// ============================================================================

static __attribute__((always_inline)) inline void hvx_q3g32_sb64_view_1x2(
    HVX_Vector *a0, HVX_Vector *a1,
    const HVX_Vector * __restrict qv, HVX_Vector H0, HVX_Vector H1, HVX_Vector w_sc,
    const q2g32_act_view_t * __restrict v0, const q2g32_act_view_t * __restrict v1,
    uint32_t sb, HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_0f, HVX_Vector v_zero
) {
    uint32_t b = sb << 2, h = sb << 1;
    HVX_Vector w0, w1, w2, w3;

    HVX_VectorPair hp0 = hvx_q3_unpack_hi1(H0, v_0f);
    hvx_q3_unpack4(qv[0], Q6_V_lo_W(hp0), v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    HVX_Vector d0_0 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, v0->x0[b + 0u], v0->x1[b + 0u], v0->x2[b + 0u], v0->x3[b + 0u]);
    HVX_Vector d0_1 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, v1->x0[b + 0u], v1->x1[b + 0u], v1->x2[b + 0u], v1->x3[b + 0u]);

    hvx_q3_unpack4(qv[1], Q6_V_hi_W(hp0), v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    HVX_Vector dl_0 = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, v0->x0[b + 1u], v0->x1[b + 1u], v0->x2[b + 1u], v0->x3[b + 1u]), d0_0);
    dl_0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl_0, dl_0), v0->xsum[h + 0u]);
    HVX_Vector dl_1 = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, v1->x0[b + 1u], v1->x1[b + 1u], v1->x2[b + 1u], v1->x3[b + 1u]), d0_1);
    dl_1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl_1, dl_1), v1->xsum[h + 0u]);

    HVX_VectorPair hp1 = hvx_q3_unpack_hi1(H1, v_0f);
    hvx_q3_unpack4(qv[2], Q6_V_lo_W(hp1), v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    HVX_Vector d2_0 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, v0->x0[b + 2u], v0->x1[b + 2u], v0->x2[b + 2u], v0->x3[b + 2u]);
    HVX_Vector d2_1 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, v1->x0[b + 2u], v1->x1[b + 2u], v1->x2[b + 2u], v1->x3[b + 2u]);

    hvx_q3_unpack4(qv[3], Q6_V_hi_W(hp1), v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    HVX_Vector dh_0 = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, v0->x0[b + 3u], v0->x1[b + 3u], v0->x2[b + 3u], v0->x3[b + 3u]), d2_0);
    dh_0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh_0, dh_0), v0->xsum[h + 1u]);
    HVX_Vector dh_1 = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, v1->x0[b + 3u], v1->x1[b + 3u], v1->x2[b + 3u], v1->x3[b + 3u]), d2_1);
    dh_1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh_1, dh_1), v1->xsum[h + 1u]);

    *a0 = hvx_q3_fold64(*a0, dl_0, dh_0, w_sc, v0->xsc[sb]);
    *a1 = hvx_q3_fold64(*a1, dl_1, dh_1, w_sc, v1->xsc[sb]);
}

static __attribute__((always_inline)) inline void hvx_q3g32_sb64_view_1x4(
    HVX_Vector *a0, HVX_Vector *a1, HVX_Vector *a2, HVX_Vector *a3,
    const HVX_Vector * __restrict qv, HVX_Vector H0, HVX_Vector H1, HVX_Vector w_sc,
    const q2g32_act_view_t * __restrict v0, const q2g32_act_view_t * __restrict v1,
    const q2g32_act_view_t * __restrict v2, const q2g32_act_view_t * __restrict v3,
    uint32_t sb, HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_0f, HVX_Vector v_zero
) {
    uint32_t b = sb << 2, h = sb << 1;
    HVX_Vector w0, w1, w2, w3;

    HVX_VectorPair hp0 = hvx_q3_unpack_hi1(H0, v_0f);
    hvx_q3_unpack4(qv[0], Q6_V_lo_W(hp0), v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    HVX_Vector d0_0 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, v0->x0[b + 0u], v0->x1[b + 0u], v0->x2[b + 0u], v0->x3[b + 0u]);
    HVX_Vector d0_1 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, v1->x0[b + 0u], v1->x1[b + 0u], v1->x2[b + 0u], v1->x3[b + 0u]);
    HVX_Vector d0_2 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, v2->x0[b + 0u], v2->x1[b + 0u], v2->x2[b + 0u], v2->x3[b + 0u]);
    HVX_Vector d0_3 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, v3->x0[b + 0u], v3->x1[b + 0u], v3->x2[b + 0u], v3->x3[b + 0u]);

    hvx_q3_unpack4(qv[1], Q6_V_hi_W(hp0), v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    HVX_Vector dl_0 = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, v0->x0[b + 1u], v0->x1[b + 1u], v0->x2[b + 1u], v0->x3[b + 1u]), d0_0);
    dl_0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl_0, dl_0), v0->xsum[h + 0u]);
    HVX_Vector dl_1 = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, v1->x0[b + 1u], v1->x1[b + 1u], v1->x2[b + 1u], v1->x3[b + 1u]), d0_1);
    dl_1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl_1, dl_1), v1->xsum[h + 0u]);
    HVX_Vector dl_2 = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, v2->x0[b + 1u], v2->x1[b + 1u], v2->x2[b + 1u], v2->x3[b + 1u]), d0_2);
    dl_2 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl_2, dl_2), v2->xsum[h + 0u]);
    HVX_Vector dl_3 = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, v3->x0[b + 1u], v3->x1[b + 1u], v3->x2[b + 1u], v3->x3[b + 1u]), d0_3);
    dl_3 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl_3, dl_3), v3->xsum[h + 0u]);

    HVX_VectorPair hp1 = hvx_q3_unpack_hi1(H1, v_0f);
    hvx_q3_unpack4(qv[2], Q6_V_lo_W(hp1), v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    HVX_Vector d2_0 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, v0->x0[b + 2u], v0->x1[b + 2u], v0->x2[b + 2u], v0->x3[b + 2u]);
    HVX_Vector d2_1 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, v1->x0[b + 2u], v1->x1[b + 2u], v1->x2[b + 2u], v1->x3[b + 2u]);
    HVX_Vector d2_2 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, v2->x0[b + 2u], v2->x1[b + 2u], v2->x2[b + 2u], v2->x3[b + 2u]);
    HVX_Vector d2_3 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, v3->x0[b + 2u], v3->x1[b + 2u], v3->x2[b + 2u], v3->x3[b + 2u]);

    hvx_q3_unpack4(qv[3], Q6_V_hi_W(hp1), v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    #define Q3V_FOLD4(V, DL, D2, ACC) do { \
        HVX_Vector _dh = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, (V)->x0[b + 3u], (V)->x1[b + 3u], (V)->x2[b + 3u], (V)->x3[b + 3u]), (D2)); \
        _dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(_dh, _dh), (V)->xsum[h + 1u]); \
        *(ACC) = hvx_q3_fold64(*(ACC), (DL), _dh, w_sc, (V)->xsc[sb]); \
    } while (0)
    Q3V_FOLD4(v0, dl_0, d2_0, a0);
    Q3V_FOLD4(v1, dl_1, d2_1, a1);
    Q3V_FOLD4(v2, dl_2, d2_2, a2);
    Q3V_FOLD4(v3, dl_3, d2_3, a3);
    #undef Q3V_FOLD4
}

static __attribute__((always_inline)) inline void hvx_q3g32_tail_view_1x2(
    HVX_Vector *a0, HVX_Vector *a1,
    const HVX_Vector * __restrict qv, uint32_t rem, HVX_Vector H0, HVX_Vector H1, HVX_Vector w_sc,
    const q2g32_act_view_t * __restrict v0, const q2g32_act_view_t * __restrict v1,
    uint32_t n_sb, HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_0f, HVX_Vector v_zero
) {
    uint32_t b = n_sb << 2, h = n_sb << 1;
    HVX_Vector w0, w1, w2, w3;

    HVX_VectorPair hp0 = hvx_q3_unpack_hi1(H0, v_0f);
    hvx_q3_unpack4(qv[0], Q6_V_lo_W(hp0), v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    HVX_Vector d0_0 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, v0->x0[b + 0u], v0->x1[b + 0u], v0->x2[b + 0u], v0->x3[b + 0u]);
    HVX_Vector d0_1 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, v1->x0[b + 0u], v1->x1[b + 0u], v1->x2[b + 0u], v1->x3[b + 0u]);
    HVX_Vector d1_0 = v_zero, d1_1 = v_zero;
    if (rem >= 2u) {
        hvx_q3_unpack4(qv[1], Q6_V_hi_W(hp0), v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
        d1_0 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, v0->x0[b + 1u], v0->x1[b + 1u], v0->x2[b + 1u], v0->x3[b + 1u]);
        d1_1 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, v1->x0[b + 1u], v1->x1[b + 1u], v1->x2[b + 1u], v1->x3[b + 1u]);
    }
    HVX_Vector dl_0 = hvx_deal_add_w(d1_0, d0_0);
    dl_0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl_0, dl_0), v0->xsum[h + 0u]);
    HVX_Vector dl_1 = hvx_deal_add_w(d1_1, d0_1);
    dl_1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl_1, dl_1), v1->xsum[h + 0u]);

    HVX_Vector dh_0 = v_zero, dh_1 = v_zero;
    if (rem >= 3u) {
        HVX_VectorPair hp1 = hvx_q3_unpack_hi1(H1, v_0f);
        hvx_q3_unpack4(qv[2], Q6_V_lo_W(hp1), v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
        dh_0 = hvx_deal_add_w(v_zero, hvx_q3_dot16_unpacked(w0, w1, w2, w3, v0->x0[b + 2u], v0->x1[b + 2u], v0->x2[b + 2u], v0->x3[b + 2u]));
        dh_0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh_0, dh_0), v0->xsum[h + 1u]);
        dh_1 = hvx_deal_add_w(v_zero, hvx_q3_dot16_unpacked(w0, w1, w2, w3, v1->x0[b + 2u], v1->x1[b + 2u], v1->x2[b + 2u], v1->x3[b + 2u]));
        dh_1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh_1, dh_1), v1->xsum[h + 1u]);
    }
    *a0 = hvx_q3_fold64(*a0, dl_0, dh_0, w_sc, v0->xsc[n_sb]);
    *a1 = hvx_q3_fold64(*a1, dl_1, dh_1, w_sc, v1->xsc[n_sb]);
}

static __attribute__((always_inline)) inline void hvx_q3g32_tail_view_1x4(
    HVX_Vector *a0, HVX_Vector *a1, HVX_Vector *a2, HVX_Vector *a3,
    const HVX_Vector * __restrict qv, uint32_t rem, HVX_Vector H0, HVX_Vector H1, HVX_Vector w_sc,
    const q2g32_act_view_t * __restrict v0, const q2g32_act_view_t * __restrict v1,
    const q2g32_act_view_t * __restrict v2, const q2g32_act_view_t * __restrict v3,
    uint32_t n_sb, HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_0f, HVX_Vector v_zero
) {
    uint32_t b = n_sb << 2, h = n_sb << 1;
    HVX_Vector w0, w1, w2, w3;

    HVX_VectorPair hp0 = hvx_q3_unpack_hi1(H0, v_0f);
    hvx_q3_unpack4(qv[0], Q6_V_lo_W(hp0), v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    HVX_Vector d0_0 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, v0->x0[b + 0u], v0->x1[b + 0u], v0->x2[b + 0u], v0->x3[b + 0u]);
    HVX_Vector d0_1 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, v1->x0[b + 0u], v1->x1[b + 0u], v1->x2[b + 0u], v1->x3[b + 0u]);
    HVX_Vector d0_2 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, v2->x0[b + 0u], v2->x1[b + 0u], v2->x2[b + 0u], v2->x3[b + 0u]);
    HVX_Vector d0_3 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, v3->x0[b + 0u], v3->x1[b + 0u], v3->x2[b + 0u], v3->x3[b + 0u]);
    HVX_Vector d1_0 = v_zero, d1_1 = v_zero, d1_2 = v_zero, d1_3 = v_zero;
    if (rem >= 2u) {
        hvx_q3_unpack4(qv[1], Q6_V_hi_W(hp0), v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
        d1_0 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, v0->x0[b + 1u], v0->x1[b + 1u], v0->x2[b + 1u], v0->x3[b + 1u]);
        d1_1 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, v1->x0[b + 1u], v1->x1[b + 1u], v1->x2[b + 1u], v1->x3[b + 1u]);
        d1_2 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, v2->x0[b + 1u], v2->x1[b + 1u], v2->x2[b + 1u], v2->x3[b + 1u]);
        d1_3 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, v3->x0[b + 1u], v3->x1[b + 1u], v3->x2[b + 1u], v3->x3[b + 1u]);
    }
    HVX_Vector dl_0 = hvx_deal_add_w(d1_0, d0_0); dl_0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl_0, dl_0), v0->xsum[h + 0u]);
    HVX_Vector dl_1 = hvx_deal_add_w(d1_1, d0_1); dl_1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl_1, dl_1), v1->xsum[h + 0u]);
    HVX_Vector dl_2 = hvx_deal_add_w(d1_2, d0_2); dl_2 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl_2, dl_2), v2->xsum[h + 0u]);
    HVX_Vector dl_3 = hvx_deal_add_w(d1_3, d0_3); dl_3 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl_3, dl_3), v3->xsum[h + 0u]);

    HVX_Vector dh_0 = v_zero, dh_1 = v_zero, dh_2 = v_zero, dh_3 = v_zero;
    if (rem >= 3u) {
        HVX_VectorPair hp1 = hvx_q3_unpack_hi1(H1, v_0f);
        hvx_q3_unpack4(qv[2], Q6_V_lo_W(hp1), v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
        dh_0 = hvx_deal_add_w(v_zero, hvx_q3_dot16_unpacked(w0, w1, w2, w3, v0->x0[b + 2u], v0->x1[b + 2u], v0->x2[b + 2u], v0->x3[b + 2u]));
        dh_0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh_0, dh_0), v0->xsum[h + 1u]);
        dh_1 = hvx_deal_add_w(v_zero, hvx_q3_dot16_unpacked(w0, w1, w2, w3, v1->x0[b + 2u], v1->x1[b + 2u], v1->x2[b + 2u], v1->x3[b + 2u]));
        dh_1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh_1, dh_1), v1->xsum[h + 1u]);
        dh_2 = hvx_deal_add_w(v_zero, hvx_q3_dot16_unpacked(w0, w1, w2, w3, v2->x0[b + 2u], v2->x1[b + 2u], v2->x2[b + 2u], v2->x3[b + 2u]));
        dh_2 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh_2, dh_2), v2->xsum[h + 1u]);
        dh_3 = hvx_deal_add_w(v_zero, hvx_q3_dot16_unpacked(w0, w1, w2, w3, v3->x0[b + 2u], v3->x1[b + 2u], v3->x2[b + 2u], v3->x3[b + 2u]));
        dh_3 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh_3, dh_3), v3->xsum[h + 1u]);
    }
    *a0 = hvx_q3_fold64(*a0, dl_0, dh_0, w_sc, v0->xsc[n_sb]);
    *a1 = hvx_q3_fold64(*a1, dl_1, dh_1, w_sc, v1->xsc[n_sb]);
    *a2 = hvx_q3_fold64(*a2, dl_2, dh_2, w_sc, v2->xsc[n_sb]);
    *a3 = hvx_q3_fold64(*a3, dl_3, dh_3, w_sc, v3->xsc[n_sb]);
}

// Fast hoisted 2-row x 2-token kernel for MoE Q3_G32 down (cols == 512, n_sb == 0, rem == 1):
// Shares one 128B hi1 unpack across 2 consecutive rows and unpacked weights across 2 tokens!
__attribute__((noinline))
static void hvx_q3g32_moe_512_m2_fast(
    const uint8_t * __restrict lo2_all,
    const uint8_t * __restrict hi1_all,
    const uint16_t * __restrict sc_all,
    uint32_t r0, uint32_t r1_fast, HVX_Vector v_tail_mask,
    const q2g32_act_view_t * __restrict v0, const q2g32_act_view_t * __restrict v1,
    float * __restrict out0, float * __restrict out1, uint32_t do_pf
) {
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector x0_0 = v0->x0[0], x0_1 = v0->x1[0], x0_2 = v0->x2[0], x0_3 = v0->x3[0];
    HVX_Vector x1_0 = v1->x0[0], x1_1 = v1->x1[0], x1_2 = v1->x2[0], x1_3 = v1->x3[0];
    HVX_Vector s0_v = v0->xsum[0], c0_v = v0->xsc[0];
    HVX_Vector s1_v = v1->xsum[0], c1_v = v1->xsc[0];
    const HVX_Vector *qv = (const HVX_Vector *)lo2_all;

    uint32_t r = r0;
    for (; r + 1u < r1_fast; r += 2u) {
        if (do_pf && ((r - r0) & 31u) == 0u && r + 32u < r1_fast) {
            uint32_t pf = (r1_fast - (r + 32u)) < 32u ? (r1_fast - (r + 32u)) : 32u;
            l2fetch_1d(lo2_all + (size_t)(r + 32u) * 128u, pf * 128u);
            l2fetch_1d(hi1_all + (size_t)(r + 32u) * 64u,  pf * 64u);
            l2fetch_1d(sc_all  + (size_t)(r + 32u) * 16u,  pf * 32u);
        }
        HVX_VectorPair hp = hvx_q3_unpack_hi1(hvx_load_unaligned(hi1_all + (size_t)r * 64u), v_0f);
        HVX_Vector w0, w1, w2, w3;

        hvx_q3_unpack4(qv[r + 0u], Q6_V_lo_W(hp), v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(sc_all + (size_t)(r + 0u) * 16u), v_tail_mask);
        HVX_Vector dl00 = hvx_deal_add_w(v_zero, hvx_q3_dot16_unpacked(w0, w1, w2, w3, x0_0, x0_1, x0_2, x0_3));
        dl00 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl00, dl00), s0_v);
        HVX_Vector dl01 = hvx_deal_add_w(v_zero, hvx_q3_dot16_unpacked(w0, w1, w2, w3, x1_0, x1_1, x1_2, x1_3));
        dl01 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl01, dl01), s1_v);
        HVX_Vector a00 = hvx_q3_fold64(v_zero, dl00, v_zero, ws0, c0_v);
        HVX_Vector a01 = hvx_q3_fold64(v_zero, dl01, v_zero, ws0, c1_v);

        hvx_q3_unpack4(qv[r + 1u], Q6_V_hi_W(hp), v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
        HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(sc_all + (size_t)(r + 1u) * 16u), v_tail_mask);
        HVX_Vector dl10 = hvx_deal_add_w(v_zero, hvx_q3_dot16_unpacked(w0, w1, w2, w3, x0_0, x0_1, x0_2, x0_3));
        dl10 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl10, dl10), s0_v);
        HVX_Vector dl11 = hvx_deal_add_w(v_zero, hvx_q3_dot16_unpacked(w0, w1, w2, w3, x1_0, x1_1, x1_2, x1_3));
        dl11 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl11, dl11), s1_v);
        HVX_Vector a10 = hvx_q3_fold64(v_zero, dl10, v_zero, ws1, c0_v);
        HVX_Vector a11 = hvx_q3_fold64(v_zero, dl11, v_zero, ws1, c1_v);

        hvx_reduce2_qf32_store(a00, a01, &out0[r + 0u], &out1[r + 0u]);
        hvx_reduce2_qf32_store(a10, a11, &out0[r + 1u], &out1[r + 1u]);
    }
    if (r < r1_fast) {
        HVX_VectorPair hp = hvx_q3_unpack_hi1(hvx_load_unaligned(hi1_all + (size_t)r * 64u), v_0f);
        HVX_Vector w0, w1, w2, w3;
        hvx_q3_unpack4(qv[r], Q6_V_lo_W(hp), v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(sc_all + (size_t)r * 16u), v_tail_mask);
        HVX_Vector dl00 = hvx_deal_add_w(v_zero, hvx_q3_dot16_unpacked(w0, w1, w2, w3, x0_0, x0_1, x0_2, x0_3));
        dl00 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl00, dl00), s0_v);
        HVX_Vector dl01 = hvx_deal_add_w(v_zero, hvx_q3_dot16_unpacked(w0, w1, w2, w3, x1_0, x1_1, x1_2, x1_3));
        dl01 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl01, dl01), s1_v);
        HVX_Vector a00 = hvx_q3_fold64(v_zero, dl00, v_zero, ws0, c0_v);
        HVX_Vector a01 = hvx_q3_fold64(v_zero, dl01, v_zero, ws0, c1_v);
        hvx_reduce2_qf32_store(a00, a01, &out0[r], &out1[r]);
    }
}

// Multi-token (m = 1..4) exact full-64-fold Q3_G32 row-range GEMM reading from
// `q2g32_act_view_t` (with `xsum = 7 * sum(x_q)`) and writing to `out_ptrs[0..m][r0..r1)`.
__attribute__((noinline))
static void hvx_q3g32_moe_rows_m(
    const uint8_t * __restrict lo2_all,
    const uint8_t * __restrict hi1_all,
    const uint16_t * __restrict sc_all,
    uint32_t rows, uint32_t cols, uint32_t r0, uint32_t r1,
    const q2g32_act_view_t * __restrict views, uint32_t m,
    float * const * __restrict out_ptrs,
    uint64_t * __restrict sc_pad64, uint32_t do_pf
) {
    if (r0 >= r1 || m == 0u || m > 4u) return;
    uint32_t q_stride = cols >> 2;
    uint32_t h_stride = cols >> 3;
    uint32_t n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1;
    uint32_t n_hvx = cols >> 9;
    uint32_t n_sb = n_hvx >> 2;
    uint32_t rem = n_hvx & 3u;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_tail_mask = q2e_make_tail_mask_q2g32(rem);

    uint32_t r1_fast = r1;
    if (rem > 0u && r1_fast == rows) {
        uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
        uint32_t limit = (rows > tail_safe) ? (rows - tail_safe) : 0u;
        if (r1_fast > limit) r1_fast = (limit > r0) ? limit : r0;
    }

    uint32_t pf_rows = (q_stride <= 256u) ? 32u : 16u;
    if (do_pf && r0 < r1) {
        uint32_t warm = (r1 - r0) < pf_rows ? (r1 - r0) : pf_rows;
        l2fetch_1d(lo2_all + (size_t)r0 * q_stride, warm * q_stride);
        l2fetch_1d(hi1_all + (size_t)r0 * h_stride, warm * h_stride);
        l2fetch_1d(sc_all  + (size_t)r0 * n_groups, warm * sc_row_bytes);
    }

    if (m == 1u) {
        const q2g32_act_view_t *v0 = &views[0];
        q2e_act_g32_t act = { v0->x0, v0->x1, v0->x2, v0->x3, v0->xsc, v0->xsum };
        float *out0 = out_ptrs[0];
        const uint8_t *sc_b = (const uint8_t *)sc_all;
        uint32_t r = r0;
        for (; r + 1u < r1_fast; r += 2u) {
            if (do_pf && (((r - r0) & (pf_rows - 1u)) == 0u) && r + pf_rows < r1) {
                uint32_t pf = (r1 - (r + pf_rows)) < pf_rows ? (r1 - (r + pf_rows)) : pf_rows;
                l2fetch_1d(lo2_all + (size_t)(r + pf_rows) * q_stride, pf * q_stride);
                l2fetch_1d(hi1_all + (size_t)(r + pf_rows) * h_stride, pf * h_stride);
                l2fetch_1d(sc_all  + (size_t)(r + pf_rows) * n_groups, pf * sc_row_bytes);
            }
            HVX_Vector a0 = q3e_q3g32_dot_row_mod32(
                (const HVX_Vector *)(lo2_all + (size_t)(r + 0u) * q_stride),
                hi1_all + (size_t)(r + 0u) * h_stride,
                sc_b, (size_t)(r + 0u) * sc_row_bytes,
                n_hvx, &act, v_03, v_04, v_0f, v_zero, v_tail_mask
            );
            HVX_Vector a1 = q3e_q3g32_dot_row_mod32(
                (const HVX_Vector *)(lo2_all + (size_t)(r + 1u) * q_stride),
                hi1_all + (size_t)(r + 1u) * h_stride,
                sc_b, (size_t)(r + 1u) * sc_row_bytes,
                n_hvx, &act, v_03, v_04, v_0f, v_zero, v_tail_mask
            );
            hvx_reduce2_qf32_store(a0, a1, &out0[r + 0u], &out0[r + 1u]);
        }
        for (; r < r1; r++) {
            out0[r] = q3e_q3g32_dot_row_safe_raw(
                (const HVX_Vector *)(lo2_all + (size_t)r * q_stride),
                hi1_all + (size_t)r * h_stride,
                sc_all + (size_t)r * n_groups,
                n_hvx, &act, sc_pad64
            );
        }
        return;
    }

    if (m == 2u) {
        const q2g32_act_view_t *v0 = &views[0], *v1 = &views[1];
        float *out0 = out_ptrs[0], *out1 = out_ptrs[1];
        uint32_t r = r0;
        if (cols == 512u && r1_fast > r0) {
            hvx_q3g32_moe_512_m2_fast(lo2_all, hi1_all, sc_all, r0, r1_fast, v_tail_mask, v0, v1, out0, out1, do_pf);
            r = r1_fast;
        }
        for (; r < r1; r++) {
            if (do_pf && (((r - r0) & (pf_rows - 1u)) == 0u) && r + pf_rows < r1) {
                uint32_t pf = (r1 - (r + pf_rows)) < pf_rows ? (r1 - (r + pf_rows)) : pf_rows;
                l2fetch_1d(lo2_all + (size_t)(r + pf_rows) * q_stride, pf * q_stride);
                l2fetch_1d(hi1_all + (size_t)(r + pf_rows) * h_stride, pf * h_stride);
                l2fetch_1d(sc_all  + (size_t)(r + pf_rows) * n_groups, pf * sc_row_bytes);
            }
            const HVX_Vector *qv = (const HVX_Vector *)(lo2_all + (size_t)r * q_stride);
            const uint8_t *hi1_row = hi1_all + (size_t)r * h_stride;
            const uint16_t *sc_row = sc_all + (size_t)r * n_groups;
            HVX_Vector a0 = v_zero, a1 = v_zero;
            for (uint32_t sb = 0; sb < n_sb; sb++) {
                uint32_t h = sb << 1;
                HVX_Vector H0 = hvx_load_unaligned(hi1_row + ((size_t)h << 7));
                HVX_Vector H1 = hvx_load_unaligned(hi1_row + ((size_t)(h + 1u) << 7));
                HVX_Vector w_sc = hvx_load_unaligned(sc_row + (sb << 6));
                hvx_q3g32_sb64_view_1x2(&a0, &a1, qv + (sb << 2), H0, H1, w_sc, v0, v1, sb, v_03, v_04, v_0f, v_zero);
            }
            if (rem > 0u) {
                uint32_t h = n_sb << 1;
                HVX_Vector H0, H1 = v_zero, ws;
                if (r < r1_fast) {
                    H0 = hvx_load_unaligned(hi1_row + ((size_t)h << 7));
                    if (rem >= 3u) H1 = hvx_load_unaligned(hi1_row + ((size_t)(h + 1u) << 7));
                    ws = Q6_V_vand_VV(hvx_load_unaligned(sc_row + (n_sb << 6)), v_tail_mask);
                } else {
                    H0 = hvx_load_tail_u64_safe(hi1_row + ((size_t)h << 7), (rem >= 2u) ? 16u : 8u, sc_pad64, v_zero);
                    if (rem >= 3u) H1 = hvx_load_tail_u64_safe(hi1_row + ((size_t)(h + 1u) << 7), 8u, sc_pad64, v_zero);
                    ws = hvx_load_tail_u64_safe(sc_row + (n_sb << 6), rem << 2, sc_pad64, v_zero);
                }
                hvx_q3g32_tail_view_1x2(&a0, &a1, qv + (n_sb << 2), rem, H0, H1, ws, v0, v1, n_sb, v_03, v_04, v_0f, v_zero);
            }
            hvx_reduce2_qf32_store(a0, a1, &out0[r], &out1[r]);
        }
        return;
    }

    // m == 3 or m == 4: 1x4 full-64-fold exact kernel sharing every lo2 + hi1 load & unpack!
    const q2g32_act_view_t *v0 = &views[0];
    const q2g32_act_view_t *v1 = &views[1];
    const q2g32_act_view_t *v2 = &views[2];
    const q2g32_act_view_t *v3 = (m == 4u) ? &views[3] : &views[0];
    float *out0 = out_ptrs[0];
    float *out1 = out_ptrs[1];
    float *out2 = out_ptrs[2];
    float *out3 = (m == 4u) ? out_ptrs[3] : NULL;
    for (uint32_t r = r0; r < r1; r++) {
        if (do_pf && (((r - r0) & (pf_rows - 1u)) == 0u) && r + pf_rows < r1) {
            uint32_t pf = (r1 - (r + pf_rows)) < pf_rows ? (r1 - (r + pf_rows)) : pf_rows;
            l2fetch_1d(lo2_all + (size_t)(r + pf_rows) * q_stride, pf * q_stride);
            l2fetch_1d(hi1_all + (size_t)(r + pf_rows) * h_stride, pf * h_stride);
            l2fetch_1d(sc_all  + (size_t)(r + pf_rows) * n_groups, pf * sc_row_bytes);
        }
        const HVX_Vector *qv = (const HVX_Vector *)(lo2_all + (size_t)r * q_stride);
        const uint8_t *hi1_row = hi1_all + (size_t)r * h_stride;
        const uint16_t *sc_row = sc_all + (size_t)r * n_groups;
        HVX_Vector a0 = v_zero, a1 = v_zero, a2 = v_zero, a3 = v_zero;
        for (uint32_t sb = 0; sb < n_sb; sb++) {
            uint32_t h = sb << 1;
            HVX_Vector H0 = hvx_load_unaligned(hi1_row + ((size_t)h << 7));
            HVX_Vector H1 = hvx_load_unaligned(hi1_row + ((size_t)(h + 1u) << 7));
            HVX_Vector w_sc = hvx_load_unaligned(sc_row + (sb << 6));
            hvx_q3g32_sb64_view_1x4(&a0, &a1, &a2, &a3, qv + (sb << 2), H0, H1, w_sc, v0, v1, v2, v3, sb, v_03, v_04, v_0f, v_zero);
        }
        if (rem > 0u) {
            uint32_t h = n_sb << 1;
            HVX_Vector H0, H1 = v_zero, ws;
            if (r < r1_fast) {
                H0 = hvx_load_unaligned(hi1_row + ((size_t)h << 7));
                if (rem >= 3u) H1 = hvx_load_unaligned(hi1_row + ((size_t)(h + 1u) << 7));
                ws = Q6_V_vand_VV(hvx_load_unaligned(sc_row + (n_sb << 6)), v_tail_mask);
            } else {
                H0 = hvx_load_tail_u64_safe(hi1_row + ((size_t)h << 7), (rem >= 2u) ? 16u : 8u, sc_pad64, v_zero);
                if (rem >= 3u) H1 = hvx_load_tail_u64_safe(hi1_row + ((size_t)(h + 1u) << 7), 8u, sc_pad64, v_zero);
                ws = hvx_load_tail_u64_safe(sc_row + (n_sb << 6), rem << 2, sc_pad64, v_zero);
            }
            hvx_q3g32_tail_view_1x4(&a0, &a1, &a2, &a3, qv + (n_sb << 2), rem, H0, H1, ws, v0, v1, v2, v3, n_sb, v_03, v_04, v_0f, v_zero);
        }
        HVX_VectorPair p0 = Q6_W_vdeal_VVR(a1, a0, -64);
        HVX_Vector s01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0), Q6_V_hi_W(p0));
        HVX_VectorPair p1 = Q6_W_vdeal_VVR(a3, a2, -64);
        HVX_Vector s23 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1), Q6_V_hi_W(p1));
        HVX_VectorPair p2 = Q6_W_vdeal_VVR(s23, s01, -32);
        HVX_Vector s = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p2), Q6_V_hi_W(p2));
        s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 16));
        s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 8));
        s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 4));
        HVX_Vector sf = Q6_Vsf_equals_Vqf32(s);
        union { int32_t i; float f; } o0, o1, o2, o3;
        o0.i = Q6_R_vextract_VR(sf, 0);
        o1.i = Q6_R_vextract_VR(sf, 32);
        o2.i = Q6_R_vextract_VR(sf, 64);
        out0[r] = o0.f;
        out1[r] = o1.f;
        out2[r] = o2.f;
        if (m == 4u) {
            o3.i = Q6_R_vextract_VR(sf, 96);
            out3[r] = o3.f;
        }
    }
}

// ============================================================================
// Shared Mixed-Dtype Single-Expert Helper (used by both DSP & host-emu test)
// ============================================================================

static inline void q3e_run_one_mixed_expert(
    const uint8_t *base,
    uint32_t dtype,
    uint32_t hs, uint32_t inter, uint32_t exps_had_log2,
    const q2e_act_g64_t *act_g64,
    const q2e_act_g32_t *act_g32,
    const q2e_act_g32_t *act_q3,
    float *gate_buf, float *up_buf, float *exp_dst,
    uint64_t *pad64,
    const uint8_t *next_base, uint32_t next_dtype
) {
    uint32_t g_warm = inter < 32u ? inter : 32u;
    if (dtype == AEGON_EXP_DTYPE_Q2_G64) {
        uint32_t g_sc_off, g_bytes, d_sc_off, d_bytes;
        aegon_q2g64_mat_layout(inter, hs, &g_sc_off, &g_bytes);
        aegon_q2g64_mat_layout(hs, inter, &d_sc_off, &d_bytes);
        (void)d_bytes;
        const uint8_t *gate_qs = base;
        const uint16_t *gate_sc = (const uint16_t *)(base + g_sc_off);
        const uint8_t *up_qs = base + g_bytes;
        const uint16_t *up_sc = (const uint16_t *)(up_qs + g_sc_off);
        const uint8_t *down_qs = up_qs + g_bytes;
        const uint16_t *down_sc = (const uint16_t *)(down_qs + d_sc_off);
        const void *next_sc = NULL;
        if (next_base) {
            uint32_t ng_hi1 = 0u, ng_sc = 0u, ng_tot = 0u;
            if (next_dtype == AEGON_EXP_DTYPE_Q3_G32) aegon_q3g32_mat_layout(inter, hs, &ng_hi1, &ng_sc, &ng_tot);
            else if (next_dtype == AEGON_EXP_DTYPE_Q2_G32) aegon_q2g32_mat_layout(inter, hs, &ng_sc, &ng_tot);
            else aegon_q2g64_mat_layout(inter, hs, &ng_sc, &ng_tot);
            (void)ng_hi1; (void)ng_tot;
            next_sc = next_base + ng_sc;
        }
        q2e_run_one_q2g64_expert(
            gate_qs, gate_sc, up_qs, up_sc, down_qs, down_sc,
            hs, inter, exps_had_log2,
            act_g64, gate_buf, up_buf, exp_dst, pad64,
            next_base, next_sc
        );
    } else if (dtype == AEGON_EXP_DTYPE_Q2_G32) {
        uint32_t g_sc_off, g_bytes, d_sc_off, d_bytes;
        aegon_q2g32_mat_layout(inter, hs, &g_sc_off, &g_bytes);
        aegon_q2g32_mat_layout(hs, inter, &d_sc_off, &d_bytes);
        (void)d_bytes;
        const uint8_t *gate_qs = base;
        const uint16_t *gate_sc = (const uint16_t *)(base + g_sc_off);
        const uint8_t *up_qs = base + g_bytes;
        const uint16_t *up_sc = (const uint16_t *)(up_qs + g_sc_off);
        const uint8_t *down_qs = up_qs + g_bytes;
        const uint16_t *down_sc = (const uint16_t *)(down_qs + d_sc_off);
        const void *next_sc = NULL;
        if (next_base) {
            uint32_t ng_hi1 = 0u, ng_sc = 0u, ng_tot = 0u;
            if (next_dtype == AEGON_EXP_DTYPE_Q3_G32) aegon_q3g32_mat_layout(inter, hs, &ng_hi1, &ng_sc, &ng_tot);
            else if (next_dtype == AEGON_EXP_DTYPE_Q2_G32) aegon_q2g32_mat_layout(inter, hs, &ng_sc, &ng_tot);
            else aegon_q2g64_mat_layout(inter, hs, &ng_sc, &ng_tot);
            (void)ng_hi1; (void)ng_tot;
            next_sc = next_base + ng_sc;
        }
        q2e_run_one_q2g32_expert(
            gate_qs, gate_sc, up_qs, up_sc, down_qs, down_sc,
            hs, inter, exps_had_log2,
            act_g32, gate_buf, up_buf, exp_dst, pad64,
            next_base, next_sc
        );
    } else {
        uint32_t g_hi1_off, g_sc_off, g_bytes, d_hi1_off, d_sc_off, d_bytes;
        aegon_q3g32_mat_layout(inter, hs, &g_hi1_off, &g_sc_off, &g_bytes);
        aegon_q3g32_mat_layout(hs, inter, &d_hi1_off, &d_sc_off, &d_bytes);
        (void)d_bytes;
        const uint8_t *gate_lo2 = base;
        const uint8_t *gate_hi1 = base + g_hi1_off;
        const uint16_t *gate_sc = (const uint16_t *)(base + g_sc_off);
        const uint8_t *up_lo2 = base + g_bytes;
        const uint8_t *up_hi1 = up_lo2 + g_hi1_off;
        const uint16_t *up_sc = (const uint16_t *)(up_lo2 + g_sc_off);
        const uint8_t *down_lo2 = up_lo2 + g_bytes;
        const uint8_t *down_hi1 = down_lo2 + d_hi1_off;
        const uint16_t *down_sc = (const uint16_t *)(down_lo2 + d_sc_off);
        q3e_next_pf_t pf_next = { NULL, NULL, NULL, 0u, 0u, 0u };
        if (next_base) {
            pf_next.lo2 = next_base;
            pf_next.lo2_bytes = g_warm * (hs >> 2);
            if (next_dtype == AEGON_EXP_DTYPE_Q3_G32) {
                pf_next.hi1 = next_base + g_hi1_off;
                pf_next.hi1_bytes = g_warm * (hs >> 3);
                pf_next.sc = next_base + g_sc_off;
                pf_next.sc_bytes = g_warm * ((hs >> 5) << 1);
            } else if (next_dtype == AEGON_EXP_DTYPE_Q2_G32) {
                uint32_t ng_sc = 0u, ng_tot = 0u;
                aegon_q2g32_mat_layout(inter, hs, &ng_sc, &ng_tot);
                (void)ng_tot;
                pf_next.sc = next_base + ng_sc;
                pf_next.sc_bytes = g_warm * ((hs >> 5) << 1);
            } else {
                uint32_t ng_sc = 0u, ng_tot = 0u;
                aegon_q2g64_mat_layout(inter, hs, &ng_sc, &ng_tot);
                (void)ng_tot;
                pf_next.sc = next_base + ng_sc;
                pf_next.sc_bytes = g_warm * ((hs >> 6) << 1);
            }
        }
        q3e_run_one_q3g32_expert(
            gate_lo2, gate_hi1, gate_sc,
            up_lo2, up_hi1, up_sc,
            down_lo2, down_hi1, down_sc,
            hs, inter, exps_had_log2,
            act_q3, gate_buf, up_buf, exp_dst, pad64,
            next_base ? &pf_next : NULL
        );
    }
}

// ============================================================================
// DSP Worker Slice Entry Points
// ============================================================================
#ifndef AEGON_HVX_HOST_EMU

// Homogeneous Q3_G32 single-token worker (gate_is_q4k == 4).
__attribute__((noinline))
static void run_q3g32_experts_slice(uint32_t tid) {
    const q2k_experts_job_t *ej = &g_ctx.q2k_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t top_k = ej->top_k;
    uint32_t hs = ej->hs;
    uint32_t inter = ej->inter;

    uint32_t g_hi1_off, g_sc_off, g_bytes, d_hi1_off, d_sc_off, d_bytes;
    aegon_q3g32_mat_layout(inter, hs, &g_hi1_off, &g_sc_off, &g_bytes);
    aegon_q3g32_mat_layout(hs, inter, &d_hi1_off, &d_sc_off, &d_bytes);
    (void)d_bytes;
    uint32_t gate_bytes = ej->gate_bytes ? ej->gate_bytes : g_bytes;
    uint32_t up_bytes   = ej->up_bytes   ? ej->up_bytes   : g_bytes;
    uint32_t g_warm = inter < 32u ? inter : 32u;
    uint64_t *pad64 = (uint64_t *)g_ctx.thr_out_v[tid];

    q2e_act_g32_t g_act = {
        (const HVX_Vector *)g_x_q2g[0], (const HVX_Vector *)g_x_q2g[1],
        (const HVX_Vector *)g_x_q2g[2], (const HVX_Vector *)g_x_q2g[3],
        (const HVX_Vector *)g_x_q2g_sc_hf, (const HVX_Vector *)g_x_q2g_sum_x7
    };
    float *gate_buf = g_q4_thr_gate[tid];
    float *up_buf   = g_q4_thr_up[tid];

    for (uint32_t k = tid; k < top_k; k += nt) {
        const uint8_t *base = (const uint8_t *)(uintptr_t)ej->exp_dsp_va[k];
        uint32_t slot = (uint32_t)ej->exp_slot[k];
        float *exp_dst = ej->exp_out_base + (size_t)slot * hs;
        ej->exp_w_base[slot] = ej->top_w[k];

        const uint8_t *gate_lo2 = base;
        const uint8_t *gate_hi1 = base + g_hi1_off;
        const uint16_t *gate_sc = (const uint16_t *)(base + g_sc_off);
        const uint8_t *up_lo2   = base + gate_bytes;
        const uint8_t *up_hi1   = up_lo2 + g_hi1_off;
        const uint16_t *up_sc   = (const uint16_t *)(up_lo2 + g_sc_off);
        const uint8_t *down_lo2 = up_lo2 + up_bytes;
        const uint8_t *down_hi1 = down_lo2 + d_hi1_off;
        const uint16_t *down_sc = (const uint16_t *)(down_lo2 + d_sc_off);

        const uint8_t *next_base = (k + nt < top_k)
            ? (const uint8_t *)(uintptr_t)ej->exp_dsp_va[k + nt]
            : NULL;
        q3e_next_pf_t pf_next = {
            next_base,
            next_base ? (next_base + g_hi1_off) : NULL,
            next_base ? (next_base + g_sc_off)  : NULL,
            g_warm * (hs >> 2),
            g_warm * (hs >> 3),
            g_warm * ((hs >> 5) << 1)
        };

        q3e_run_one_q3g32_expert(
            gate_lo2, gate_hi1, gate_sc,
            up_lo2, up_hi1, up_sc,
            down_lo2, down_hi1, down_sc,
            hs, inter, ej->exps_had_log2,
            &g_act, gate_buf, up_buf, exp_dst, pad64,
            next_base ? &pf_next : NULL
        );
    }
}

// Per-item mixed .aegon single-token worker (gate_is_q4k == 5;
// up_is_q4k packs 16 x 2-bit dtype: 0=Q2_G64, 1=Q2_G32, 2=Q3_G32).
__attribute__((noinline))
static void run_mixed_aegon_experts_slice(uint32_t tid) {
    const q2k_experts_job_t *ej = &g_ctx.q2k_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t top_k = ej->top_k;
    uint32_t hs = ej->hs;
    uint32_t inter = ej->inter;
    uint32_t dtypes_packed = ej->up_is_q4k;
    uint64_t *pad64 = (uint64_t *)g_ctx.thr_out_v[tid];

    q2e_act_g64_t act_g64 = {
        (const HVX_Vector *)g_ctx.x_q2g64[0], (const HVX_Vector *)g_ctx.x_q2g64[1],
        (const HVX_Vector *)g_ctx.x_q2g64[2], (const HVX_Vector *)g_ctx.x_q2g64[3],
        (const HVX_Vector *)g_ctx.x_q2g64_sc_hf,
        (const HVX_Vector *)g_ctx.x_q2g64_sum_even_x3,
        (const HVX_Vector *)g_ctx.x_q2g64_sum_odd_x3
    };
    q2e_act_g32_t act_g32 = {
        (const HVX_Vector *)g_x_q2g[0], (const HVX_Vector *)g_x_q2g[1],
        (const HVX_Vector *)g_x_q2g[2], (const HVX_Vector *)g_x_q2g[3],
        (const HVX_Vector *)g_x_q2g_sc_hf, (const HVX_Vector *)g_x_q2g_sum_x3
    };
    q2e_act_g32_t act_q3 = {
        (const HVX_Vector *)g_x_q2g[0], (const HVX_Vector *)g_x_q2g[1],
        (const HVX_Vector *)g_x_q2g[2], (const HVX_Vector *)g_x_q2g[3],
        (const HVX_Vector *)g_x_q2g_sc_hf, (const HVX_Vector *)g_x_q2g_sum_x7
    };
    float *gate_buf = g_q4_thr_gate[tid];
    float *up_buf   = g_q4_thr_up[tid];

    for (uint32_t k = tid; k < top_k; k += nt) {
        const uint8_t *base = (const uint8_t *)(uintptr_t)ej->exp_dsp_va[k];
        uint32_t slot = (uint32_t)ej->exp_slot[k];
        float *exp_dst = ej->exp_out_base + (size_t)slot * hs;
        ej->exp_w_base[slot] = ej->top_w[k];

        uint32_t dt = aegon_exp_dtype_at(dtypes_packed, k);
        const uint8_t *next_base = (k + nt < top_k)
            ? (const uint8_t *)(uintptr_t)ej->exp_dsp_va[k + nt]
            : NULL;
        uint32_t next_dt = (k + nt < top_k)
            ? aegon_exp_dtype_at(dtypes_packed, k + nt)
            : 0u;

        q3e_run_one_mixed_expert(
            base, dt, hs, inter, ej->exps_had_log2,
            &act_g64, &act_g32, &act_q3,
            gate_buf, up_buf, exp_dst, pad64,
            next_base, next_dt
        );
    }
}

#endif // AEGON_HVX_HOST_EMU

#endif // AEGON_Q3_EXPERTS_HVX_INC
