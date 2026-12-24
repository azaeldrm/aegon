// ============================================================================
// Pure-HVX Q3_G32 (3.500 bpw 3-plane SoA) Kernels for Hexagon v75 (128B HVX)
// - Plane 1: lo2    [rows, cols/4]  (128B aligned; 8B per 32-el group)
// - Plane 2: hi1    [rows, cols/8]  (128B aligned; 4B per 32-el group, nibble-paired)
// - Plane 3: scales [rows, cols/32] (128B aligned; f16 LE)
// - Symmetric 8-level u3 in {0..7}: (u3 - 3.5) * w_sc = (2*u3 - 7) * (0.5 * w_sc)
// - 2-row pairing guarantees 100% 128B aligned vmem() loads on lo2 & hi1 even
//   for cols=1536 & cols=2560; unaligned scales use single-insn vmemu (zero branch).
// - VALU hi-bit unpacking (vadd.b + vavg.ub) cuts VSHIFT pressure in half (6 -> 3).
// ============================================================================

#ifndef AEGON_Q3_G32_HVX_INC
#define AEGON_Q3_G32_HVX_INC

#ifndef AEGON_HVX_PTR_BARRIER6
#ifdef __hexagon__
#define AEGON_HVX_PTR_BARRIER6(a, b, c, d, e, f) \
    __asm__ volatile("" : "+r"(a), "+r"(b), "+r"(c), "+r"(d), "+r"(e), "+r"(f))
#else
#define AEGON_HVX_PTR_BARRIER6(a, b, c, d, e, f) do { } while (0)
#endif
#endif
#ifndef AEGON_HVX_PTR_BARRIER4
#ifdef __hexagon__
#define AEGON_HVX_PTR_BARRIER4(a, b, c, d) \
    __asm__ volatile("" : "+r"(a), "+r"(b), "+r"(c), "+r"(d))
#define AEGON_HVX_PTR_BARRIER3(a, b, c) \
    __asm__ volatile("" : "+r"(a), "+r"(b), "+r"(c))
#define AEGON_HVX_PTR_BARRIER2(a, b) \
    __asm__ volatile("" : "+r"(a), "+r"(b))
#else
#define AEGON_HVX_PTR_BARRIER4(a, b, c, d) do { } while (0)
#define AEGON_HVX_PTR_BARRIER3(a, b, c) do { } while (0)
#define AEGON_HVX_PTR_BARRIER2(a, b) do { } while (0)
#endif
#endif

// Unpack one 128B nibble-paired hi1 vector into two 128B MSB vectors:
//   lo = MSBs for lo2[0..127]  (bytes 0..63 of H interleaved: [lo_nib[0], hi_nib[0], ..., lo_nib[63], hi_nib[63]])
//   hi = MSBs for lo2[128..255] (bytes 64..127 of H interleaved: [lo_nib[64], hi_nib[64], ..., lo_nib[127], hi_nib[127]])
// Uses single-cycle cross-lane Q6_W_vshuff_VVR(h_odd, h_even, -1) (exact inverse of vdeal(..., -1)).
static __attribute__((always_inline)) inline HVX_VectorPair hvx_q3_unpack_hi1(
    HVX_Vector H, HVX_Vector v_0f
) {
    HVX_Vector h_even = Q6_V_vand_VV(H, v_0f);
    HVX_Vector h_odd  = Q6_Vub_vlsr_VubR(H, 4);
    return Q6_W_vshuff_VVR(h_odd, h_even, -1);
}

// Unpack 128B lo2 + 128B hi_b into 4 unsigned 3-bit weight vectors w0..w3 in {0..7}.
// Each byte of hi_b has only bits [3:0] populated (upper nibble guaranteed 0):
//   - hi1 = hi_b + hi_b (VALU, = hi_b << 1)
//   - hi2 = hi1 + hi1   (VALU, = hi_b << 2)
//   - hi_r1 = vavg.ub(hi_b, 0) (VALU, = hi_b >> 1)
// Cuts Slot-2 VSHIFT instructions from 6 down to 3 per 16 groups (strictly below 4 VMPY cycles!).
static __attribute__((always_inline)) inline void hvx_q3_unpack4(
    HVX_Vector p, HVX_Vector hi_b, HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_zero,
    HVX_Vector *w0, HVX_Vector *w1, HVX_Vector *w2, HVX_Vector *w3
) {
    HVX_Vector hi1 = Q6_Vb_vadd_VbVb(hi_b, hi_b);
    HVX_Vector hi2 = Q6_Vb_vadd_VbVb(hi1, hi1);
    HVX_Vector hi_r1 = Q6_Vub_vavg_VubVub(hi_b, v_zero);
    *w0 = Q6_V_vor_VV(Q6_V_vand_VV(p, v_03), Q6_V_vand_VV(hi2, v_04));
    *w1 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p, 2), v_03), Q6_V_vand_VV(hi1, v_04));
    *w2 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p, 4), v_03), Q6_V_vand_VV(hi_b, v_04));
    *w3 = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(p, 6), Q6_V_vand_VV(hi_r1, v_04));
}

// Pure-HVX 16-group (512-weight = 128B lo2) Q3_G32 raw dot product (NO vror!).
static __attribute__((always_inline)) inline HVX_Vector hvx_q3_dot16(
    HVX_Vector p, HVX_Vector hi_b,
    HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
    HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_zero
) {
    HVX_Vector w0, w1, w2, w3;
    hvx_q3_unpack4(p, hi_b, v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    HVX_Vector d = Q6_Vw_vrmpy_VubVb(w0, x0);
    d = Q6_Vw_vrmpyacc_VwVubVb(d, w1, x1);
    d = Q6_Vw_vrmpyacc_VwVubVb(d, w2, x2);
    d = Q6_Vw_vrmpyacc_VwVubVb(d, w3, x3);
    return d;
}

static __attribute__((always_inline)) inline HVX_Vector hvx_q3_dot16_unpacked(
    HVX_Vector w0, HVX_Vector w1, HVX_Vector w2, HVX_Vector w3,
    HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3
) {
    HVX_Vector d = Q6_Vw_vrmpy_VubVb(w0, x0);
    d = Q6_Vw_vrmpyacc_VwVubVb(d, w1, x1);
    d = Q6_Vw_vrmpyacc_VwVubVb(d, w2, x2);
    d = Q6_Vw_vrmpyacc_VwVubVb(d, w3, x3);
    return d;
}

#ifndef AEGON_HVX_HOST_EMU
// 4-thread pure-HVX Q3_G32 quarter-packed activation quantizer (cols % 512 == 0, with optional FWHT).
__attribute__((noinline))
static void run_quant_q3_slice(uint32_t tid) {
    const quant_job_t *qj = &g_ctx.quant_job;
    uint32_t n_groups = qj->cols >> 5;
    uint32_t n_g16 = n_groups >> 4;
    uint32_t had_log2 = qj->had_log2;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (n_g16 + nt - 1u) / nt;
    uint32_t b0 = tid * chunk;
    uint32_t b1 = b0 + chunk;
    if (b1 > n_g16) b1 = n_g16;

    uint32_t x_al = (((uintptr_t)qj->src0) & 127u) == 0u;
    HVX_Vector *vq0 = (HVX_Vector *)g_ctx.x_q3[0];
    HVX_Vector *vq1 = (HVX_Vector *)g_ctx.x_q3[1];
    HVX_Vector *vq2 = (HVX_Vector *)g_ctx.x_q3[2];
    HVX_Vector *vq3 = (HVX_Vector *)g_ctx.x_q3[3];
    uint16_t *sc_dst = g_ctx.x_q3_sc_hf;
    int32_t *sum_dst = g_ctx.x_q3_sum_x7;
    HVX_Vector v_zero = Q6_V_vzero();

    for (uint32_t g16 = b0; g16 < b1; g16++) {
        uint32_t g_base = g16 << 4;
        HVX_Vector acc0 = v_zero, acc1 = v_zero, acc2 = v_zero, acc3 = v_zero;
        for (uint32_t q4 = 0; q4 < 16u; q4 += 4u) {
            uint32_t g0 = g_base + q4;
            HVX_Vector v[4];
            for (uint32_t j = 0; j < 4u; j++) {
                const float *p = qj->src0 + ((g0 + j) << 5);
                v[j] = x_al ? *(const HVX_Vector *)p : hvx_load_unaligned(p);
            }
            hvx_fwht_apply4(&v[0], &v[1], &v[2], &v[3], had_log2);
            for (uint32_t j = 0; j < 4u; j++) {
                uint32_t g = g0 + j;
                HVX_Vector vb = hvx_quant_group32_q3_vec(v[j], &sc_dst[g], &sum_dst[g]);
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

    if (tid == 0) {
        uint32_t pad_end = (n_groups + 63u) & ~63u;
        for (uint32_t g = n_groups; g < pad_end; g++) {
            sc_dst[g] = 0;
            sum_dst[g] = 0;
        }
    }
}

// 4-thread pure-HVX GeGLU/SwiGLU + optional FWHT + Q3_G32 quantization (fallback when gate & up have mixed precision).
__attribute__((noinline))
static void run_glu_quant_q3_slice(uint32_t tid, uint32_t is_silu) {
    const quant_job_t *qj = &g_ctx.quant_job;
    uint32_t n_groups = qj->cols >> 5;
    uint32_t n_g16 = n_groups >> 4;
    uint32_t had_log2 = qj->had_log2;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (n_g16 + nt - 1u) / nt;
    uint32_t b0 = tid * chunk;
    uint32_t b1 = b0 + chunk;
    if (b1 > n_g16) b1 = n_g16;

    uint32_t al = (((uintptr_t)qj->src0 | (uintptr_t)qj->src1) & 127u) == 0u;
    HVX_Vector *vq0 = (HVX_Vector *)g_ctx.x_q3[0];
    HVX_Vector *vq1 = (HVX_Vector *)g_ctx.x_q3[1];
    HVX_Vector *vq2 = (HVX_Vector *)g_ctx.x_q3[2];
    HVX_Vector *vq3 = (HVX_Vector *)g_ctx.x_q3[3];
    uint16_t *sc_dst = g_ctx.x_q3_sc_hf;
    int32_t *sum_dst = g_ctx.x_q3_sum_x7;
    HVX_Vector v_zero = Q6_V_vzero();

    for (uint32_t g16 = b0; g16 < b1; g16++) {
        uint32_t g_base = g16 << 4;
        HVX_Vector acc0 = v_zero, acc1 = v_zero, acc2 = v_zero, acc3 = v_zero;
        for (uint32_t q4 = 0; q4 < 16u; q4 += 4u) {
            uint32_t g0 = g_base + q4;
            HVX_Vector v[4];
            for (uint32_t j = 0; j < 4u; j++) {
                uint32_t g = g0 + j;
                const float *gp = qj->src0 + (g << 5);
                const float *up = qj->src1 + (g << 5);
                HVX_Vector vg = al ? *(const HVX_Vector *)gp : hvx_load_unaligned(gp);
                HVX_Vector vu = al ? *(const HVX_Vector *)up : hvx_load_unaligned(up);
                v[j] = is_silu
                    ? Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_silu_fast(vg), vu))
                    : Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_gelu_tanh(vg), vu));
            }
            hvx_fwht_apply4(&v[0], &v[1], &v[2], &v[3], had_log2);
            for (uint32_t j = 0; j < 4u; j++) {
                uint32_t g = g0 + j;
                HVX_Vector vb = hvx_quant_group32_q3_vec(v[j], &sc_dst[g], &sum_dst[g]);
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

    if (tid == 0) {
        uint32_t pad_end = (n_groups + 63u) & ~63u;
        for (uint32_t g = n_groups; g < pad_end; g++) {
            sc_dst[g] = 0;
            sum_dst[g] = 0;
        }
    }
}
#endif // !AEGON_HVX_HOST_EMU

// ============================================================================
// Pure-HVX Q3_G32 Single-Token GEMV Leaf Kernels (ZERO HVX spills!)
// ============================================================================

#ifndef AEGON_Q3_FOLD64_DEFINED
#define AEGON_Q3_FOLD64_DEFINED
// Helper: fold 64-group superblock (dots_lo, dots_hi) with w_sc_hf into QF32 accumulator.
static __attribute__((always_inline)) inline HVX_Vector hvx_q3_fold64(
    HVX_Vector acc, HVX_Vector dots_lo, HVX_Vector dots_hi,
    HVX_Vector w_sc_hf, HVX_Vector x_sc_hf
) {
    HVX_VectorPair eo = Q6_W_vdeal_VVR(dots_hi, dots_lo, -4);
    HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, x_sc_hf);
    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    return acc;
}
#endif

// Unaligned 128B scale-vector load (shared with q2_hvx.inc; single-instruction vmemu on HVX v75).
#ifndef AEGON_HVX_LOAD_SC_MOD32_DEFINED
#define AEGON_HVX_LOAD_SC_MOD32_DEFINED
static __attribute__((always_inline)) inline HVX_Vector hvx_load_sc_mod32(
    const uint8_t *sc_bytes, size_t off
) {
    return hvx_load_unaligned(sc_bytes + off);
}
#endif

// Single-row Q3_G32 accumulator for cols % 2048 == 0 (100% 128B aligned lo2, hi1, AND scales).
static __attribute__((always_inline)) inline HVX_Vector hvx_q3_dot_row_aligned_sb64(
    const HVX_Vector * __restrict qv,
    const HVX_Vector * __restrict hv,
    const HVX_Vector * __restrict scv,
    uint32_t n_sb,
    const HVX_Vector * __restrict xq0, const HVX_Vector * __restrict xq1,
    const HVX_Vector * __restrict xq2, const HVX_Vector * __restrict xq3,
    const HVX_Vector * __restrict x_sc_hf_v, const HVX_Vector * __restrict x_sum_x7_v,
    HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_0f, HVX_Vector v_zero
) {
    HVX_Vector acc = v_zero;
    for (uint32_t sb = 0; sb < n_sb; sb++) {
        uint32_t b = sb << 2;
        uint32_t h = sb << 1;

        HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv[h + 0u], v_0f);
        HVX_Vector d0 = hvx_q3_dot16(qv[b + 0u], Q6_V_lo_W(hp0), xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03, v_04, v_zero);
        HVX_Vector d1 = hvx_q3_dot16(qv[b + 1u], Q6_V_hi_W(hp0), xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03, v_04, v_zero);
        HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
        dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x7_v[h + 0u]);

        HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv[h + 1u], v_0f);
        HVX_Vector d2 = hvx_q3_dot16(qv[b + 2u], Q6_V_lo_W(hp1), xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03, v_04, v_zero);
        HVX_Vector d3 = hvx_q3_dot16(qv[b + 3u], Q6_V_hi_W(hp1), xq0[b + 3u], xq1[b + 3u], xq2[b + 3u], xq3[b + 3u], v_03, v_04, v_zero);
        HVX_Vector dots_hi = hvx_deal_add_w(d3, d2);
        dots_hi = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_hi, dots_hi), x_sum_x7_v[h + 1u]);

        acc = hvx_q3_fold64(acc, dots_lo, dots_hi, scv[sb], x_sc_hf_v[sb]);
    }
    return acc;
}

// Leaf 1 core: cols % 2048 == 0 (2048, 4096, 6144, 8192, 10240, 12288)
// 2-row lockstep per 64-group superblock: shares every activation load across 2 rows (ZERO spills!).
static __attribute__((always_inline)) inline void run_q3_gemv_2row_even_aligned_impl(
    const uint8_t * __restrict lo2_all,
    const uint8_t * __restrict hi1_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t r0, uint32_t r1, uint32_t cols, uint32_t do_pf
) {
    uint32_t lo2_stride = cols >> 2;
    uint32_t hi1_stride = cols >> 3;
    uint32_t n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1;
    uint32_t n_sb = cols >> 11;

    const HVX_Vector *xq0 = (const HVX_Vector *)g_ctx.x_q3[0];
    const HVX_Vector *xq1 = (const HVX_Vector *)g_ctx.x_q3[1];
    const HVX_Vector *xq2 = (const HVX_Vector *)g_ctx.x_q3[2];
    const HVX_Vector *xq3 = (const HVX_Vector *)g_ctx.x_q3[3];
    const HVX_Vector *x_sc_hf_v = (const HVX_Vector *)g_ctx.x_q3_sc_hf;
    const HVX_Vector *x_sum_x7_v = (const HVX_Vector *)g_ctx.x_q3_sum_x7;

    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t pf_rows = (lo2_stride <= 1024u) ? 16u : 8u;
    if (do_pf && r0 < r1) {
        uint32_t warm = (r1 - r0) < pf_rows ? (r1 - r0) : pf_rows;
        l2fetch_1d(lo2_all + (size_t)r0 * lo2_stride, warm * lo2_stride);
        l2fetch_1d(hi1_all + (size_t)r0 * hi1_stride, warm * hi1_stride);
        l2fetch_1d(sc_all  + (size_t)r0 * n_groups,   warm * sc_row_bytes);
    }

    uint32_t r = r0;
    if (cols == 2048u) {
        for (; r + 1u < r1; r += 2u) {
            if (do_pf && (((r - r0) & 15u) == 0u) && r + 16u < r1) {
                uint32_t pf = (r1 - (r + 16u)) < 16u ? (r1 - (r + 16u)) : 16u;
                l2fetch_1d(lo2_all + (size_t)(r + 16u) * 512u, pf * 512u);
                l2fetch_1d(hi1_all + (size_t)(r + 16u) * 256u, pf * 256u);
                l2fetch_1d(sc_all  + (size_t)(r + 16u) * 64u,  pf * 128u);
            }
            AEGON_HVX_PTR_BARRIER6(xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x7_v);
            HVX_Vector a0 = hvx_q3_dot_row_aligned_sb64(
                (const HVX_Vector *)(lo2_all + (size_t)(r + 0u) * 512u),
                (const HVX_Vector *)(hi1_all + (size_t)(r + 0u) * 256u),
                (const HVX_Vector *)(sc_all  + (size_t)(r + 0u) * 64u),
                1u, xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x7_v, v_03, v_04, v_0f, v_zero
            );
            AEGON_HVX_PTR_BARRIER6(xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x7_v);
            HVX_Vector a1 = hvx_q3_dot_row_aligned_sb64(
                (const HVX_Vector *)(lo2_all + (size_t)(r + 1u) * 512u),
                (const HVX_Vector *)(hi1_all + (size_t)(r + 1u) * 256u),
                (const HVX_Vector *)(sc_all  + (size_t)(r + 1u) * 64u),
                1u, xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x7_v, v_03, v_04, v_0f, v_zero
            );
            hvx_reduce2_qf32_store(a0, a1, &out[r + 0u], &out[r + 1u]);
        }
    } else {
        for (; r + 1u < r1; r += 2u) {
            AEGON_HVX_PTR_BARRIER6(xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x7_v);
            if (do_pf && (((r - r0) & (pf_rows - 1u)) == 0u) && r + pf_rows < r1) {
                uint32_t pf = (r1 - (r + pf_rows)) < pf_rows ? (r1 - (r + pf_rows)) : pf_rows;
                l2fetch_1d(lo2_all + (size_t)(r + pf_rows) * lo2_stride, pf * lo2_stride);
                l2fetch_1d(hi1_all + (size_t)(r + pf_rows) * hi1_stride, pf * hi1_stride);
                l2fetch_1d(sc_all  + (size_t)(r + pf_rows) * n_groups,   pf * sc_row_bytes);
            }
            const HVX_Vector *qv0 = (const HVX_Vector *)(lo2_all + (size_t)(r + 0u) * lo2_stride);
            const HVX_Vector *qv1 = (const HVX_Vector *)(lo2_all + (size_t)(r + 1u) * lo2_stride);
            const HVX_Vector *hv0 = (const HVX_Vector *)(hi1_all + (size_t)(r + 0u) * hi1_stride);
            const HVX_Vector *hv1 = (const HVX_Vector *)(hi1_all + (size_t)(r + 1u) * hi1_stride);
            const HVX_Vector *sc0 = (const HVX_Vector *)(sc_all  + (size_t)(r + 0u) * n_groups);
            const HVX_Vector *sc1 = (const HVX_Vector *)(sc_all  + (size_t)(r + 1u) * n_groups);
            HVX_Vector a0 = v_zero, a1 = v_zero;
            for (uint32_t sb = 0; sb < n_sb; sb++) {
                uint32_t b = sb << 2;
                uint32_t h = sb << 1;

                HVX_VectorPair hp0_0 = hvx_q3_unpack_hi1(hv0[h + 0u], v_0f);
                HVX_VectorPair hp0_1 = hvx_q3_unpack_hi1(hv1[h + 0u], v_0f);
                HVX_Vector x0 = xq0[b + 0u], x1 = xq1[b + 0u], x2 = xq2[b + 0u], x3 = xq3[b + 0u];
                HVX_Vector d0_0 = hvx_q3_dot16(qv0[b + 0u], Q6_V_lo_W(hp0_0), x0, x1, x2, x3, v_03, v_04, v_zero);
                HVX_Vector d0_1 = hvx_q3_dot16(qv1[b + 0u], Q6_V_lo_W(hp0_1), x0, x1, x2, x3, v_03, v_04, v_zero);

                x0 = xq0[b + 1u]; x1 = xq1[b + 1u]; x2 = xq2[b + 1u]; x3 = xq3[b + 1u];
                HVX_Vector d1_0 = hvx_q3_dot16(qv0[b + 1u], Q6_V_hi_W(hp0_0), x0, x1, x2, x3, v_03, v_04, v_zero);
                HVX_Vector d1_1 = hvx_q3_dot16(qv1[b + 1u], Q6_V_hi_W(hp0_1), x0, x1, x2, x3, v_03, v_04, v_zero);

                HVX_Vector xs = x_sum_x7_v[h + 0u];
                HVX_Vector dl0 = hvx_deal_add_w(d1_0, d0_0);
                dl0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl0, dl0), xs);
                HVX_Vector dl1 = hvx_deal_add_w(d1_1, d0_1);
                dl1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl1, dl1), xs);

                HVX_VectorPair hp1_0 = hvx_q3_unpack_hi1(hv0[h + 1u], v_0f);
                HVX_VectorPair hp1_1 = hvx_q3_unpack_hi1(hv1[h + 1u], v_0f);
                x0 = xq0[b + 2u]; x1 = xq1[b + 2u]; x2 = xq2[b + 2u]; x3 = xq3[b + 2u];
                HVX_Vector d2_0 = hvx_q3_dot16(qv0[b + 2u], Q6_V_lo_W(hp1_0), x0, x1, x2, x3, v_03, v_04, v_zero);
                HVX_Vector d2_1 = hvx_q3_dot16(qv1[b + 2u], Q6_V_lo_W(hp1_1), x0, x1, x2, x3, v_03, v_04, v_zero);

                x0 = xq0[b + 3u]; x1 = xq1[b + 3u]; x2 = xq2[b + 3u]; x3 = xq3[b + 3u];
                HVX_Vector d3_0 = hvx_q3_dot16(qv0[b + 3u], Q6_V_hi_W(hp1_0), x0, x1, x2, x3, v_03, v_04, v_zero);
                HVX_Vector d3_1 = hvx_q3_dot16(qv1[b + 3u], Q6_V_hi_W(hp1_1), x0, x1, x2, x3, v_03, v_04, v_zero);

                xs = x_sum_x7_v[h + 1u];
                HVX_Vector dh0 = hvx_deal_add_w(d3_0, d2_0);
                dh0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh0, dh0), xs);
                HVX_Vector dh1 = hvx_deal_add_w(d3_1, d2_1);
                dh1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh1, dh1), xs);

                HVX_Vector xsc = x_sc_hf_v[sb];
                a0 = hvx_q3_fold64(a0, dl0, dh0, sc0[sb], xsc);
                a1 = hvx_q3_fold64(a1, dl1, dh1, sc1[sb], xsc);
            }
            hvx_reduce2_qf32_store(a0, a1, &out[r + 0u], &out[r + 1u]);
        }
    }
    if (r < r1) {
        HVX_Vector a0 = hvx_q3_dot_row_aligned_sb64(
            (const HVX_Vector *)(lo2_all + (size_t)r * lo2_stride),
            (const HVX_Vector *)(hi1_all + (size_t)r * hi1_stride),
            (const HVX_Vector *)(sc_all  + (size_t)r * n_groups),
            n_sb, xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x7_v, v_03, v_04, v_0f, v_zero
        );
        out[r] = hvx_reduce_qf32_scalar(a0);
    }
}

__attribute__((noinline))
static void run_q3_gemv_2row_even_aligned(
    const uint8_t * __restrict lo2_all,
    const uint8_t * __restrict hi1_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t r0, uint32_t r1, uint32_t cols, uint32_t do_pf
) {
    run_q3_gemv_2row_even_aligned_impl(lo2_all, hi1_all, sc_all, out, r0, r1, cols, do_pf);
}

// VTCM no-l2fetch variant (do_pf constant 0 -> ZERO l2fetch instructions emitted!)
__attribute__((noinline))
static void run_q3_gemv_vtcm_even_aligned(
    const uint8_t * __restrict lo2_all,
    const uint8_t * __restrict hi1_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t n_rows, uint32_t cols
) {
    run_q3_gemv_2row_even_aligned_impl(lo2_all, hi1_all, sc_all, out, 0u, n_rows, cols, 0u);
}

// Single-row Q3_G32 accumulator for cols % 2048 == 1024 (rem == 2), using branchless vmemu on scales!
static __attribute__((always_inline)) inline HVX_Vector hvx_q3_dot_row_even_rem2(
    const HVX_Vector * __restrict qv,
    const HVX_Vector * __restrict hv,
    const uint16_t * __restrict sc_row,
    uint32_t n_sb,
    const HVX_Vector * __restrict xq0, const HVX_Vector * __restrict xq1,
    const HVX_Vector * __restrict xq2, const HVX_Vector * __restrict xq3,
    const HVX_Vector * __restrict x_sc_hf_v, const HVX_Vector * __restrict x_sum_x7_v,
    HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_0f, HVX_Vector v_zero, HVX_Vector v_mask64
) {
    HVX_Vector acc = v_zero;
    for (uint32_t sb = 0; sb < n_sb; sb++) {
        uint32_t b = sb << 2;
        uint32_t h = sb << 1;

        HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv[h + 0u], v_0f);
        HVX_Vector d0 = hvx_q3_dot16(qv[b + 0u], Q6_V_lo_W(hp0), xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03, v_04, v_zero);
        HVX_Vector d1 = hvx_q3_dot16(qv[b + 1u], Q6_V_hi_W(hp0), xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03, v_04, v_zero);
        HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
        dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x7_v[h + 0u]);

        HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv[h + 1u], v_0f);
        HVX_Vector d2 = hvx_q3_dot16(qv[b + 2u], Q6_V_lo_W(hp1), xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03, v_04, v_zero);
        HVX_Vector d3 = hvx_q3_dot16(qv[b + 3u], Q6_V_hi_W(hp1), xq0[b + 3u], xq1[b + 3u], xq2[b + 3u], xq3[b + 3u], v_03, v_04, v_zero);
        HVX_Vector dots_hi = hvx_deal_add_w(d3, d2);
        dots_hi = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_hi, dots_hi), x_sum_x7_v[h + 1u]);

        HVX_Vector w_sc = hvx_load_unaligned(sc_row + (sb << 6));
        acc = hvx_q3_fold64(acc, dots_lo, dots_hi, w_sc, x_sc_hf_v[sb]);
    }
    // Tail: 2 lo2 vecs = 1 hi1 vec = 32 groups (64B of scales)
    {
        AEGON_HVX_PTR_BARRIER6(xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x7_v);
        uint32_t b = n_sb << 2;
        uint32_t h = n_sb << 1;
        HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv[h], v_0f);
        HVX_Vector d0 = hvx_q3_dot16(qv[b + 0u], Q6_V_lo_W(hp0), xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03, v_04, v_zero);
        HVX_Vector d1 = hvx_q3_dot16(qv[b + 1u], Q6_V_hi_W(hp0), xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03, v_04, v_zero);
        HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
        dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x7_v[h]);
        HVX_Vector w_sc_tail = Q6_V_vand_VV(hvx_load_unaligned(sc_row + (n_sb << 6)), v_mask64);
        acc = hvx_q3_fold64(acc, dots_lo, v_zero, w_sc_tail, x_sc_hf_v[n_sb]);
    }
    return acc;
}

// Leaf 2 core: cols % 2048 == 1024 (1024, 3072, 5120, 9216) — ZERO HVX spills!
static __attribute__((always_inline)) inline void run_q3_gemv_2row_even_rem2_impl(
    const uint8_t * __restrict lo2_all,
    const uint8_t * __restrict hi1_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t r0, uint32_t r1, uint32_t cols, uint32_t do_pf
) {
    uint32_t lo2_stride = cols >> 2;
    uint32_t hi1_stride = cols >> 3;
    uint32_t n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1;
    uint32_t n_sb = cols >> 11;

    const HVX_Vector *xq0 = (const HVX_Vector *)g_ctx.x_q3[0];
    const HVX_Vector *xq1 = (const HVX_Vector *)g_ctx.x_q3[1];
    const HVX_Vector *xq2 = (const HVX_Vector *)g_ctx.x_q3[2];
    const HVX_Vector *xq3 = (const HVX_Vector *)g_ctx.x_q3[3];
    const HVX_Vector *x_sc_hf_v = (const HVX_Vector *)g_ctx.x_q3_sc_hf;
    const HVX_Vector *x_sum_x7_v = (const HVX_Vector *)g_ctx.x_q3_sum_x7;

    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_mask64 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 64);

    uint32_t pf_rows = (lo2_stride <= 1024u) ? 16u : 8u;
    if (do_pf && r0 < r1) {
        uint32_t warm = (r1 - r0) < pf_rows ? (r1 - r0) : pf_rows;
        l2fetch_1d(lo2_all + (size_t)r0 * lo2_stride, warm * lo2_stride);
        l2fetch_1d(hi1_all + (size_t)r0 * hi1_stride, warm * hi1_stride);
        l2fetch_1d(sc_all  + (size_t)r0 * n_groups,   warm * sc_row_bytes);
    }

    for (uint32_t r = r0; r + 1u < r1; r += 2u) {
        if (do_pf && (((r - r0) & (pf_rows - 1u)) == 0u) && r + pf_rows < r1) {
            uint32_t pf = (r1 - (r + pf_rows)) < pf_rows ? (r1 - (r + pf_rows)) : pf_rows;
            l2fetch_1d(lo2_all + (size_t)(r + pf_rows) * lo2_stride, pf * lo2_stride);
            l2fetch_1d(hi1_all + (size_t)(r + pf_rows) * hi1_stride, pf * hi1_stride);
            l2fetch_1d(sc_all  + (size_t)(r + pf_rows) * n_groups,   pf * sc_row_bytes);
        }
        AEGON_HVX_PTR_BARRIER6(xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x7_v);
        HVX_Vector a0 = hvx_q3_dot_row_even_rem2(
            (const HVX_Vector *)(lo2_all + (size_t)(r + 0u) * lo2_stride),
            (const HVX_Vector *)(hi1_all + (size_t)(r + 0u) * hi1_stride),
            sc_all + (size_t)(r + 0u) * n_groups, n_sb,
            xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x7_v, v_03, v_04, v_0f, v_zero, v_mask64
        );
        AEGON_HVX_PTR_BARRIER6(xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x7_v);
        HVX_Vector a1 = hvx_q3_dot_row_even_rem2(
            (const HVX_Vector *)(lo2_all + (size_t)(r + 1u) * lo2_stride),
            (const HVX_Vector *)(hi1_all + (size_t)(r + 1u) * hi1_stride),
            sc_all + (size_t)(r + 1u) * n_groups, n_sb,
            xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x7_v, v_03, v_04, v_0f, v_zero, v_mask64
        );
        hvx_reduce2_qf32_store(a0, a1, &out[r + 0u], &out[r + 1u]);
    }
}

__attribute__((noinline))
static void run_q3_gemv_2row_even_rem2(
    const uint8_t * __restrict lo2_all,
    const uint8_t * __restrict hi1_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t r0, uint32_t r1, uint32_t cols, HVX_Vector v_tail_mask, uint32_t do_pf
) {
    (void)v_tail_mask;
    run_q3_gemv_2row_even_rem2_impl(lo2_all, hi1_all, sc_all, out, r0, r1, cols, do_pf);
}

__attribute__((noinline))
static void run_q3_gemv_vtcm_even_rem2(
    const uint8_t * __restrict lo2_all,
    const uint8_t * __restrict hi1_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t n_even, uint32_t cols
) {
    run_q3_gemv_2row_even_rem2_impl(lo2_all, hi1_all, sc_all, out, 0u, n_even, cols, 0u);
}

// Specialized zero-spill, single-hardware-loop 2-row Q3_G32 GEMV for cols == 2560 (Gemma 4 E4B & Qwen3.5-4B!).
static __attribute__((always_inline)) inline void run_q3_gemv_2row_2560_impl(
    const uint8_t * __restrict lo2_all,
    const uint8_t * __restrict hi1_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t r0, uint32_t r1, uint32_t do_pf
) {
    const HVX_Vector *xq0 = (const HVX_Vector *)g_ctx.x_q3[0];
    const HVX_Vector *xq1 = (const HVX_Vector *)g_ctx.x_q3[1];
    const HVX_Vector *xq2 = (const HVX_Vector *)g_ctx.x_q3[2];
    const HVX_Vector *xq3 = (const HVX_Vector *)g_ctx.x_q3[3];
    const HVX_Vector *x_sc_hf_v = (const HVX_Vector *)g_ctx.x_q3_sc_hf;
    const HVX_Vector *x_sum_x7_v = (const HVX_Vector *)g_ctx.x_q3_sum_x7;

    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_mask32 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 96);

    if (do_pf && r0 < r1) {
        uint32_t warm = (r1 - r0) < 16u ? (r1 - r0) : 16u;
        l2fetch_1d(lo2_all + (size_t)r0 * 640u, warm * 640u);
        l2fetch_1d(hi1_all + (size_t)r0 * 320u, warm * 320u);
        l2fetch_1d(sc_all  + (size_t)r0 * 80u,  warm * 160u);
    }

    for (uint32_t r = r0; r + 1u < r1; r += 2u) {
        if (do_pf && (((r - r0) & 15u) == 0u) && r + 16u < r1) {
            uint32_t pf = (r1 - (r + 16u)) < 16u ? (r1 - (r + 16u)) : 16u;
            l2fetch_1d(lo2_all + (size_t)(r + 16u) * 640u, pf * 640u);
            l2fetch_1d(hi1_all + (size_t)(r + 16u) * 320u, pf * 320u);
            l2fetch_1d(sc_all  + (size_t)(r + 16u) * 80u,  pf * 160u);
        }
        const HVX_Vector *qv0 = (const HVX_Vector *)(lo2_all + (size_t)r * 640u);
        const HVX_Vector *qv1 = qv0 + 5;
        const HVX_Vector *hv  = (const HVX_Vector *)(hi1_all + (size_t)r * 320u);
        const uint16_t *s0 = sc_all + (size_t)r * 80u;
        const uint16_t *s1 = s0 + 80u;

        // ---- Row r (even) ----
        AEGON_HVX_PTR_BARRIER6(xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x7_v);
        HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv[0], v_0f);
        HVX_Vector d0 = hvx_q3_dot16(qv0[0], Q6_V_lo_W(hp0), xq0[0], xq1[0], xq2[0], xq3[0], v_03, v_04, v_zero);
        HVX_Vector d1 = hvx_q3_dot16(qv0[1], Q6_V_hi_W(hp0), xq0[1], xq1[1], xq2[1], xq3[1], v_03, v_04, v_zero);
        HVX_Vector dl = hvx_deal_add_w(d1, d0);
        dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), x_sum_x7_v[0]);

        HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv[1], v_0f);
        HVX_Vector d2 = hvx_q3_dot16(qv0[2], Q6_V_lo_W(hp1), xq0[2], xq1[2], xq2[2], xq3[2], v_03, v_04, v_zero);
        HVX_Vector d3 = hvx_q3_dot16(qv0[3], Q6_V_hi_W(hp1), xq0[3], xq1[3], xq2[3], xq3[3], v_03, v_04, v_zero);
        HVX_Vector dh = hvx_deal_add_w(d3, d2);
        dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), x_sum_x7_v[1]);

        HVX_Vector a0 = hvx_q3_fold64(v_zero, dl, dh, hvx_load_unaligned(s0), x_sc_hf_v[0]);

        HVX_VectorPair hp2 = hvx_q3_unpack_hi1(hv[2], v_0f);
        HVX_Vector hb_carry = Q6_V_hi_W(hp2);
        d0 = hvx_q3_dot16(qv0[4], Q6_V_lo_W(hp2), xq0[4], xq1[4], xq2[4], xq3[4], v_03, v_04, v_zero);
        dl = hvx_deal_add_w(v_zero, d0);
        dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), x_sum_x7_v[2]);
        a0 = hvx_q3_fold64(a0, dl, v_zero, Q6_V_vand_VV(hvx_load_unaligned(s0 + 64), v_mask32), x_sc_hf_v[1]);

        // ---- Row r+1 (odd) ----
        AEGON_HVX_PTR_BARRIER6(xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x7_v);
        HVX_VectorPair hp3 = hvx_q3_unpack_hi1(hv[3], v_0f);
        d0 = hvx_q3_dot16(qv1[0], hb_carry,       xq0[0], xq1[0], xq2[0], xq3[0], v_03, v_04, v_zero);
        d1 = hvx_q3_dot16(qv1[1], Q6_V_lo_W(hp3), xq0[1], xq1[1], xq2[1], xq3[1], v_03, v_04, v_zero);
        dl = hvx_deal_add_w(d1, d0);
        dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), x_sum_x7_v[0]);

        HVX_VectorPair hp4 = hvx_q3_unpack_hi1(hv[4], v_0f);
        d2 = hvx_q3_dot16(qv1[2], Q6_V_hi_W(hp3), xq0[2], xq1[2], xq2[2], xq3[2], v_03, v_04, v_zero);
        d3 = hvx_q3_dot16(qv1[3], Q6_V_lo_W(hp4), xq0[3], xq1[3], xq2[3], xq3[3], v_03, v_04, v_zero);
        dh = hvx_deal_add_w(d3, d2);
        dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), x_sum_x7_v[1]);

        HVX_Vector a1 = hvx_q3_fold64(v_zero, dl, dh, hvx_load_unaligned(s1), x_sc_hf_v[0]);

        d0 = hvx_q3_dot16(qv1[4], Q6_V_hi_W(hp4), xq0[4], xq1[4], xq2[4], xq3[4], v_03, v_04, v_zero);
        dl = hvx_deal_add_w(v_zero, d0);
        dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), x_sum_x7_v[2]);
        a1 = hvx_q3_fold64(a1, dl, v_zero, Q6_V_vand_VV(hvx_load_unaligned(s1 + 64), v_mask32), x_sc_hf_v[1]);

        hvx_reduce2_qf32_store(a0, a1, &out[r + 0u], &out[r + 1u]);
    }
}

// Leaf 3a core: Zero-spill 2-Row-Paired Q3_G32 GEMV for rem == 1 (cols = 512, 2560, 4608, ...).
static __attribute__((always_inline)) inline void run_q3_gemv_2row_odd_rem1_impl(
    const uint8_t * __restrict lo2_all,
    const uint8_t * __restrict hi1_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t r0, uint32_t r1, uint32_t cols, uint32_t do_pf
) {
    if (cols == 2560u) {
        run_q3_gemv_2row_2560_impl(lo2_all, hi1_all, sc_all, out, r0, r1, do_pf);
        return;
    }

    uint32_t lo2_stride = cols >> 2;
    uint32_t hi1_stride = cols >> 3;
    uint32_t n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1;
    uint32_t n_hvx = cols >> 9;
    uint32_t n_sb = n_hvx >> 2;
    uint32_t m = n_hvx >> 1;

    const HVX_Vector *xq0 = (const HVX_Vector *)g_ctx.x_q3[0];
    const HVX_Vector *xq1 = (const HVX_Vector *)g_ctx.x_q3[1];
    const HVX_Vector *xq2 = (const HVX_Vector *)g_ctx.x_q3[2];
    const HVX_Vector *xq3 = (const HVX_Vector *)g_ctx.x_q3[3];
    const HVX_Vector *x_sc_hf_v = (const HVX_Vector *)g_ctx.x_q3_sc_hf;
    const HVX_Vector *x_sum_x7_v = (const HVX_Vector *)g_ctx.x_q3_sum_x7;

    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_mask32 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 96);

    if (do_pf && r0 < r1) {
        uint32_t warm = (r1 - r0) < 16u ? (r1 - r0) : 16u;
        l2fetch_1d(lo2_all + (size_t)r0 * lo2_stride, warm * lo2_stride);
        l2fetch_1d(hi1_all + (size_t)r0 * hi1_stride, warm * hi1_stride);
        l2fetch_1d(sc_all  + (size_t)r0 * n_groups,   warm * sc_row_bytes);
    }

    for (uint32_t r = r0; r + 1u < r1; r += 2u) {
        if (do_pf && (((r - r0) & 15u) == 0u) && r + 16u < r1) {
            uint32_t pf = (r1 - (r + 16u)) < 16u ? (r1 - (r + 16u)) : 16u;
            l2fetch_1d(lo2_all + (size_t)(r + 16u) * lo2_stride, pf * lo2_stride);
            l2fetch_1d(hi1_all + (size_t)(r + 16u) * hi1_stride, pf * hi1_stride);
            l2fetch_1d(sc_all  + (size_t)(r + 16u) * n_groups,   pf * sc_row_bytes);
        }

        const HVX_Vector *qv0 = (const HVX_Vector *)(lo2_all + (size_t)(r + 0u) * lo2_stride);
        const HVX_Vector *qv1 = (const HVX_Vector *)(lo2_all + (size_t)(r + 1u) * lo2_stride);
        const HVX_Vector *hv_pair = (const HVX_Vector *)(hi1_all + (size_t)r * hi1_stride);
        const uint16_t *s0 = sc_all + (size_t)(r + 0u) * n_groups;
        const uint16_t *s1 = sc_all + (size_t)(r + 1u) * n_groups;

        // ---- Row r (even) ----
        AEGON_HVX_PTR_BARRIER6(xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x7_v);
        HVX_Vector a0 = v_zero;
        for (uint32_t sb = 0; sb < n_sb; sb++) {
            uint32_t b = sb << 2;
            uint32_t h = sb << 1;
            HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv_pair[h + 0u], v_0f);
            HVX_Vector d0 = hvx_q3_dot16(qv0[b + 0u], Q6_V_lo_W(hp0), xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03, v_04, v_zero);
            HVX_Vector d1 = hvx_q3_dot16(qv0[b + 1u], Q6_V_hi_W(hp0), xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03, v_04, v_zero);
            HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
            dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x7_v[h + 0u]);

            HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv_pair[h + 1u], v_0f);
            HVX_Vector d2 = hvx_q3_dot16(qv0[b + 2u], Q6_V_lo_W(hp1), xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03, v_04, v_zero);
            HVX_Vector d3 = hvx_q3_dot16(qv0[b + 3u], Q6_V_hi_W(hp1), xq0[b + 3u], xq1[b + 3u], xq2[b + 3u], xq3[b + 3u], v_03, v_04, v_zero);
            HVX_Vector dots_hi = hvx_deal_add_w(d3, d2);
            dots_hi = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_hi, dots_hi), x_sum_x7_v[h + 1u]);

            a0 = hvx_q3_fold64(a0, dots_lo, dots_hi, hvx_load_unaligned(s0 + (sb << 6)), x_sc_hf_v[sb]);
        }
        HVX_Vector hb_carry;
        {
            AEGON_HVX_PTR_BARRIER6(xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x7_v);
            uint32_t b = n_sb << 2;
            uint32_t h = n_sb << 1;
            HVX_VectorPair hpm = hvx_q3_unpack_hi1(hv_pair[m], v_0f);
            hb_carry = Q6_V_hi_W(hpm);
            HVX_Vector d0 = hvx_q3_dot16(qv0[b + 0u], Q6_V_lo_W(hpm), xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03, v_04, v_zero);
            HVX_Vector dots_lo = hvx_deal_add_w(v_zero, d0);
            dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x7_v[h + 0u]);
            HVX_Vector w_sc = Q6_V_vand_VV(hvx_load_unaligned(s0 + (n_sb << 6)), v_mask32);
            a0 = hvx_q3_fold64(a0, dots_lo, v_zero, w_sc, x_sc_hf_v[n_sb]);
        }

        // ---- Row r+1 (odd) ----
        AEGON_HVX_PTR_BARRIER6(xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x7_v);
        HVX_Vector a1 = v_zero;
        uint32_t hi_idx = m + 1u;
        for (uint32_t sb = 0; sb < n_sb; sb++) {
            uint32_t b = sb << 2;
            uint32_t h = sb << 1;
            HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv_pair[hi_idx + 0u], v_0f);
            HVX_Vector d0 = hvx_q3_dot16(qv1[b + 0u], hb_carry,       xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03, v_04, v_zero);
            HVX_Vector d1 = hvx_q3_dot16(qv1[b + 1u], Q6_V_lo_W(hp0), xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03, v_04, v_zero);
            HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
            dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x7_v[h + 0u]);

            HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv_pair[hi_idx + 1u], v_0f);
            HVX_Vector d2 = hvx_q3_dot16(qv1[b + 2u], Q6_V_hi_W(hp0), xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03, v_04, v_zero);
            HVX_Vector d3 = hvx_q3_dot16(qv1[b + 3u], Q6_V_lo_W(hp1), xq0[b + 3u], xq1[b + 3u], xq2[b + 3u], xq3[b + 3u], v_03, v_04, v_zero);
            hb_carry = Q6_V_hi_W(hp1);
            hi_idx += 2u;

            HVX_Vector dots_hi = hvx_deal_add_w(d3, d2);
            dots_hi = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_hi, dots_hi), x_sum_x7_v[h + 1u]);

            a1 = hvx_q3_fold64(a1, dots_lo, dots_hi, hvx_load_unaligned(s1 + (sb << 6)), x_sc_hf_v[sb]);
        }
        {
            AEGON_HVX_PTR_BARRIER6(xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x7_v);
            uint32_t b = n_sb << 2;
            uint32_t h = n_sb << 1;
            HVX_Vector d0 = hvx_q3_dot16(qv1[b + 0u], hb_carry, xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03, v_04, v_zero);
            HVX_Vector dots_lo = hvx_deal_add_w(v_zero, d0);
            dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x7_v[h + 0u]);
            HVX_Vector w_sc = Q6_V_vand_VV(hvx_load_unaligned(s1 + (n_sb << 6)), v_mask32);
            a1 = hvx_q3_fold64(a1, dots_lo, v_zero, w_sc, x_sc_hf_v[n_sb]);
        }

        hvx_reduce2_qf32_store(a0, a1, &out[r + 0u], &out[r + 1u]);
    }
}

__attribute__((noinline))
static void run_q3_gemv_2row_odd_rem1(
    const uint8_t * __restrict lo2_all,
    const uint8_t * __restrict hi1_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t r0, uint32_t r1, uint32_t cols, uint32_t do_pf
) {
    run_q3_gemv_2row_odd_rem1_impl(lo2_all, hi1_all, sc_all, out, r0, r1, cols, do_pf);
}

__attribute__((noinline))
static void run_q3_gemv_vtcm_odd_rem1(
    const uint8_t * __restrict lo2_all,
    const uint8_t * __restrict hi1_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t n_even, uint32_t cols
) {
    run_q3_gemv_2row_odd_rem1_impl(lo2_all, hi1_all, sc_all, out, 0u, n_even, cols, 0u);
}

// Specialized zero-spill, single-hardware-loop 2-row Q3_G32 GEMV for cols == 1536 (Gemma 4 E2B!).
static __attribute__((always_inline)) inline void run_q3_gemv_2row_1536_impl(
    const uint8_t * __restrict lo2_all,
    const uint8_t * __restrict hi1_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t r0, uint32_t r1, uint32_t do_pf
) {
    const HVX_Vector *xq0 = (const HVX_Vector *)g_ctx.x_q3[0];
    const HVX_Vector *xq1 = (const HVX_Vector *)g_ctx.x_q3[1];
    const HVX_Vector *xq2 = (const HVX_Vector *)g_ctx.x_q3[2];
    const HVX_Vector *xq3 = (const HVX_Vector *)g_ctx.x_q3[3];
    const HVX_Vector *x_sc_hf_v = (const HVX_Vector *)g_ctx.x_q3_sc_hf;
    const HVX_Vector *x_sum_x7_v = (const HVX_Vector *)g_ctx.x_q3_sum_x7;

    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_mask96 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 32);

    if (do_pf && r0 < r1) {
        uint32_t warm = (r1 - r0) < 16u ? (r1 - r0) : 16u;
        l2fetch_1d(lo2_all + (size_t)r0 * 384u, warm * 384u);
        l2fetch_1d(hi1_all + (size_t)r0 * 192u, warm * 192u);
        l2fetch_1d(sc_all  + (size_t)r0 * 48u,  warm * 96u);
    }

    for (uint32_t r = r0; r + 1u < r1; r += 2u) {
        if (do_pf && (((r - r0) & 15u) == 0u) && r + 16u < r1) {
            uint32_t pf = (r1 - (r + 16u)) < 16u ? (r1 - (r + 16u)) : 16u;
            l2fetch_1d(lo2_all + (size_t)(r + 16u) * 384u, pf * 384u);
            l2fetch_1d(hi1_all + (size_t)(r + 16u) * 192u, pf * 192u);
            l2fetch_1d(sc_all  + (size_t)(r + 16u) * 48u,  pf * 96u);
        }
        const HVX_Vector *qv0 = (const HVX_Vector *)(lo2_all + (size_t)r * 384u);
        const HVX_Vector *qv1 = qv0 + 3;
        const HVX_Vector *hv  = (const HVX_Vector *)(hi1_all + (size_t)r * 192u);
        const uint16_t *s0 = sc_all + (size_t)r * 48u;
        const uint16_t *s1 = s0 + 48u;

        // ---- Row r (even) ----
        AEGON_HVX_PTR_BARRIER6(xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x7_v);
        HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv[0], v_0f);
        HVX_Vector d0 = hvx_q3_dot16(qv0[0], Q6_V_lo_W(hp0), xq0[0], xq1[0], xq2[0], xq3[0], v_03, v_04, v_zero);
        HVX_Vector d1 = hvx_q3_dot16(qv0[1], Q6_V_hi_W(hp0), xq0[1], xq1[1], xq2[1], xq3[1], v_03, v_04, v_zero);
        HVX_Vector dl = hvx_deal_add_w(d1, d0);
        dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), x_sum_x7_v[0]);

        HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv[1], v_0f);
        HVX_Vector hb_carry = Q6_V_hi_W(hp1);
        HVX_Vector d2 = hvx_q3_dot16(qv0[2], Q6_V_lo_W(hp1), xq0[2], xq1[2], xq2[2], xq3[2], v_03, v_04, v_zero);
        HVX_Vector dh = hvx_deal_add_w(v_zero, d2);
        dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), x_sum_x7_v[1]);

        HVX_Vector a0 = hvx_q3_fold64(v_zero, dl, dh, Q6_V_vand_VV(hvx_load_unaligned(s0), v_mask96), x_sc_hf_v[0]);

        // ---- Row r+1 (odd) ----
        AEGON_HVX_PTR_BARRIER6(xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x7_v);
        HVX_VectorPair hp2 = hvx_q3_unpack_hi1(hv[2], v_0f);
        d0 = hvx_q3_dot16(qv1[0], hb_carry,       xq0[0], xq1[0], xq2[0], xq3[0], v_03, v_04, v_zero);
        d1 = hvx_q3_dot16(qv1[1], Q6_V_lo_W(hp2), xq0[1], xq1[1], xq2[1], xq3[1], v_03, v_04, v_zero);
        dl = hvx_deal_add_w(d1, d0);
        dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), x_sum_x7_v[0]);

        d2 = hvx_q3_dot16(qv1[2], Q6_V_hi_W(hp2), xq0[2], xq1[2], xq2[2], xq3[2], v_03, v_04, v_zero);
        dh = hvx_deal_add_w(v_zero, d2);
        dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), x_sum_x7_v[1]);

        HVX_Vector a1 = hvx_q3_fold64(v_zero, dl, dh, Q6_V_vand_VV(hvx_load_unaligned(s1), v_mask96), x_sc_hf_v[0]);

        hvx_reduce2_qf32_store(a0, a1, &out[r + 0u], &out[r + 1u]);
    }
}

// Leaf 3b core: Zero-spill 2-Row-Paired Q3_G32 GEMV for rem == 3 (cols = 1536, 3584, ...).
static __attribute__((always_inline)) inline void run_q3_gemv_2row_odd_rem3_impl(
    const uint8_t * __restrict lo2_all,
    const uint8_t * __restrict hi1_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t r0, uint32_t r1, uint32_t cols, uint32_t do_pf
) {
    if (cols == 1536u) {
        run_q3_gemv_2row_1536_impl(lo2_all, hi1_all, sc_all, out, r0, r1, do_pf);
        return;
    }

    uint32_t lo2_stride = cols >> 2;
    uint32_t hi1_stride = cols >> 3;
    uint32_t n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1;
    uint32_t n_hvx = cols >> 9;
    uint32_t n_sb = n_hvx >> 2;
    uint32_t m = n_hvx >> 1;

    const HVX_Vector *xq0 = (const HVX_Vector *)g_ctx.x_q3[0];
    const HVX_Vector *xq1 = (const HVX_Vector *)g_ctx.x_q3[1];
    const HVX_Vector *xq2 = (const HVX_Vector *)g_ctx.x_q3[2];
    const HVX_Vector *xq3 = (const HVX_Vector *)g_ctx.x_q3[3];
    const HVX_Vector *x_sc_hf_v = (const HVX_Vector *)g_ctx.x_q3_sc_hf;
    const HVX_Vector *x_sum_x7_v = (const HVX_Vector *)g_ctx.x_q3_sum_x7;

    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_mask96 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 32);

    if (do_pf && r0 < r1) {
        uint32_t warm = (r1 - r0) < 16u ? (r1 - r0) : 16u;
        l2fetch_1d(lo2_all + (size_t)r0 * lo2_stride, warm * lo2_stride);
        l2fetch_1d(hi1_all + (size_t)r0 * hi1_stride, warm * hi1_stride);
        l2fetch_1d(sc_all  + (size_t)r0 * n_groups,   warm * sc_row_bytes);
    }

    for (uint32_t r = r0; r + 1u < r1; r += 2u) {
        if (do_pf && (((r - r0) & 15u) == 0u) && r + 16u < r1) {
            uint32_t pf = (r1 - (r + 16u)) < 16u ? (r1 - (r + 16u)) : 16u;
            l2fetch_1d(lo2_all + (size_t)(r + 16u) * lo2_stride, pf * lo2_stride);
            l2fetch_1d(hi1_all + (size_t)(r + 16u) * hi1_stride, pf * hi1_stride);
            l2fetch_1d(sc_all  + (size_t)(r + 16u) * n_groups,   pf * sc_row_bytes);
        }

        const HVX_Vector *qv0 = (const HVX_Vector *)(lo2_all + (size_t)(r + 0u) * lo2_stride);
        const HVX_Vector *qv1 = (const HVX_Vector *)(lo2_all + (size_t)(r + 1u) * lo2_stride);
        const HVX_Vector *hv_pair = (const HVX_Vector *)(hi1_all + (size_t)r * hi1_stride);
        const uint16_t *s0 = sc_all + (size_t)(r + 0u) * n_groups;
        const uint16_t *s1 = sc_all + (size_t)(r + 1u) * n_groups;

        // ---- Row r (even) ----
        AEGON_HVX_PTR_BARRIER6(xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x7_v);
        HVX_Vector a0 = v_zero;
        for (uint32_t sb = 0; sb < n_sb; sb++) {
            uint32_t b = sb << 2;
            uint32_t h = sb << 1;
            HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv_pair[h + 0u], v_0f);
            HVX_Vector d0 = hvx_q3_dot16(qv0[b + 0u], Q6_V_lo_W(hp0), xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03, v_04, v_zero);
            HVX_Vector d1 = hvx_q3_dot16(qv0[b + 1u], Q6_V_hi_W(hp0), xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03, v_04, v_zero);
            HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
            dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x7_v[h + 0u]);

            HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv_pair[h + 1u], v_0f);
            HVX_Vector d2 = hvx_q3_dot16(qv0[b + 2u], Q6_V_lo_W(hp1), xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03, v_04, v_zero);
            HVX_Vector d3 = hvx_q3_dot16(qv0[b + 3u], Q6_V_hi_W(hp1), xq0[b + 3u], xq1[b + 3u], xq2[b + 3u], xq3[b + 3u], v_03, v_04, v_zero);
            HVX_Vector dots_hi = hvx_deal_add_w(d3, d2);
            dots_hi = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_hi, dots_hi), x_sum_x7_v[h + 1u]);

            a0 = hvx_q3_fold64(a0, dots_lo, dots_hi, hvx_load_unaligned(s0 + (sb << 6)), x_sc_hf_v[sb]);
        }
        HVX_Vector hb_carry;
        {
            AEGON_HVX_PTR_BARRIER6(xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x7_v);
            uint32_t b = n_sb << 2;
            uint32_t h = n_sb << 1;
            HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv_pair[m - 1u], v_0f);
            HVX_Vector d0 = hvx_q3_dot16(qv0[b + 0u], Q6_V_lo_W(hp0), xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03, v_04, v_zero);
            HVX_Vector d1 = hvx_q3_dot16(qv0[b + 1u], Q6_V_hi_W(hp0), xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03, v_04, v_zero);
            HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
            dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x7_v[h + 0u]);

            HVX_VectorPair hpm = hvx_q3_unpack_hi1(hv_pair[m], v_0f);
            hb_carry = Q6_V_hi_W(hpm);
            HVX_Vector d2 = hvx_q3_dot16(qv0[b + 2u], Q6_V_lo_W(hpm), xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03, v_04, v_zero);
            HVX_Vector dots_hi = hvx_deal_add_w(v_zero, d2);
            dots_hi = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_hi, dots_hi), x_sum_x7_v[h + 1u]);

            HVX_Vector w_sc = Q6_V_vand_VV(hvx_load_unaligned(s0 + (n_sb << 6)), v_mask96);
            a0 = hvx_q3_fold64(a0, dots_lo, dots_hi, w_sc, x_sc_hf_v[n_sb]);
        }

        // ---- Row r+1 (odd) ----
        AEGON_HVX_PTR_BARRIER6(xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x7_v);
        HVX_Vector a1 = v_zero;
        uint32_t hi_idx = m + 1u;
        for (uint32_t sb = 0; sb < n_sb; sb++) {
            uint32_t b = sb << 2;
            uint32_t h = sb << 1;
            HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv_pair[hi_idx + 0u], v_0f);
            HVX_Vector d0 = hvx_q3_dot16(qv1[b + 0u], hb_carry,       xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03, v_04, v_zero);
            HVX_Vector d1 = hvx_q3_dot16(qv1[b + 1u], Q6_V_lo_W(hp0), xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03, v_04, v_zero);
            HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
            dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x7_v[h + 0u]);

            HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv_pair[hi_idx + 1u], v_0f);
            HVX_Vector d2 = hvx_q3_dot16(qv1[b + 2u], Q6_V_hi_W(hp0), xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03, v_04, v_zero);
            HVX_Vector d3 = hvx_q3_dot16(qv1[b + 3u], Q6_V_lo_W(hp1), xq0[b + 3u], xq1[b + 3u], xq2[b + 3u], xq3[b + 3u], v_03, v_04, v_zero);
            hb_carry = Q6_V_hi_W(hp1);
            hi_idx += 2u;

            HVX_Vector dots_hi = hvx_deal_add_w(d3, d2);
            dots_hi = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_hi, dots_hi), x_sum_x7_v[h + 1u]);

            a1 = hvx_q3_fold64(a1, dots_lo, dots_hi, hvx_load_unaligned(s1 + (sb << 6)), x_sc_hf_v[sb]);
        }
        {
            AEGON_HVX_PTR_BARRIER6(xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x7_v);
            uint32_t b = n_sb << 2;
            uint32_t h = n_sb << 1;
            HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv_pair[hi_idx], v_0f);
            HVX_Vector d0 = hvx_q3_dot16(qv1[b + 0u], hb_carry,       xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03, v_04, v_zero);
            HVX_Vector d1 = hvx_q3_dot16(qv1[b + 1u], Q6_V_lo_W(hp0), xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03, v_04, v_zero);
            HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
            dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x7_v[h + 0u]);

            HVX_Vector d2 = hvx_q3_dot16(qv1[b + 2u], Q6_V_hi_W(hp0), xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03, v_04, v_zero);
            HVX_Vector dots_hi = hvx_deal_add_w(v_zero, d2);
            dots_hi = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_hi, dots_hi), x_sum_x7_v[h + 1u]);

            HVX_Vector w_sc = Q6_V_vand_VV(hvx_load_unaligned(s1 + (n_sb << 6)), v_mask96);
            a1 = hvx_q3_fold64(a1, dots_lo, dots_hi, w_sc, x_sc_hf_v[n_sb]);
        }

        hvx_reduce2_qf32_store(a0, a1, &out[r + 0u], &out[r + 1u]);
    }
}

__attribute__((noinline))
static void run_q3_gemv_2row_odd_rem3(
    const uint8_t * __restrict lo2_all,
    const uint8_t * __restrict hi1_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t r0, uint32_t r1, uint32_t cols, uint32_t do_pf
) {
    run_q3_gemv_2row_odd_rem3_impl(lo2_all, hi1_all, sc_all, out, r0, r1, cols, do_pf);
}

__attribute__((noinline))
static void run_q3_gemv_vtcm_odd_rem3(
    const uint8_t * __restrict lo2_all,
    const uint8_t * __restrict hi1_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t n_even, uint32_t cols
) {
    run_q3_gemv_2row_odd_rem3_impl(lo2_all, hi1_all, sc_all, out, 0u, n_even, cols, 0u);
}

static __attribute__((always_inline)) inline void run_q3_gemv_2row_odd_paired(
    const uint8_t * __restrict lo2_all,
    const uint8_t * __restrict hi1_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t r0, uint32_t r1, uint32_t cols, HVX_Vector v_tail_mask, uint32_t do_pf
) {
    (void)v_tail_mask;
    if (((cols >> 9) & 3u) == 1u) {
        run_q3_gemv_2row_odd_rem1(lo2_all, hi1_all, sc_all, out, r0, r1, cols, do_pf);
    } else {
        run_q3_gemv_2row_odd_rem3(lo2_all, hi1_all, sc_all, out, r0, r1, cols, do_pf);
    }
}

// Helper: boundary-safe copy of `n_u64` (<= 16) uint64_t values into 128B-aligned scratch (NO memmove@plt!).
static __attribute__((always_inline)) inline HVX_Vector hvx_load_tail_u64_safe(
    const void *src, uint32_t n_u64, uint64_t * __restrict pad64, HVX_Vector v_zero
) {
    (void)v_zero;
    for (uint32_t i = 0; i < 16u; i++) pad64[i] = 0ULL;
    const uint64_t *s64 = (const uint64_t *)src;
    if (n_u64 >= 4u) {
        pad64[0] = s64[0]; pad64[1] = s64[1]; pad64[2] = s64[2]; pad64[3] = s64[3];
    }
    if (n_u64 >= 8u) {
        pad64[4] = s64[4]; pad64[5] = s64[5]; pad64[6] = s64[6]; pad64[7] = s64[7];
    }
    if (n_u64 >= 12u) {
        pad64[8] = s64[8]; pad64[9] = s64[9]; pad64[10] = s64[10]; pad64[11] = s64[11];
    }
    if (n_u64 >= 16u) {
        pad64[12] = s64[12]; pad64[13] = s64[13]; pad64[14] = s64[14]; pad64[15] = s64[15];
    }
    HVX_Vector out;
    __builtin_memcpy(&out, pad64, sizeof(out));
    return out;
}

// Boundary-safe single-row Q3_G32 dot product for the final 1..2 rows of a matrix (ZERO OOB reads!).
__attribute__((noinline))
static float hvx_q3g32_dot_row_safe(
    const uint8_t * __restrict lo2_row,
    const uint8_t * __restrict hi1_row,
    const uint16_t * __restrict sc_row,
    uint32_t cols, uint64_t * __restrict pad64
) {
    uint32_t n_hvx = cols >> 9;
    uint32_t n_sb = n_hvx >> 2;
    uint32_t rem = n_hvx & 3u;

    const HVX_Vector *qv = (const HVX_Vector *)lo2_row;
    const HVX_Vector *xq0 = (const HVX_Vector *)g_ctx.x_q3[0];
    const HVX_Vector *xq1 = (const HVX_Vector *)g_ctx.x_q3[1];
    const HVX_Vector *xq2 = (const HVX_Vector *)g_ctx.x_q3[2];
    const HVX_Vector *xq3 = (const HVX_Vector *)g_ctx.x_q3[3];
    const HVX_Vector *x_sc_hf_v = (const HVX_Vector *)g_ctx.x_q3_sc_hf;
    const HVX_Vector *x_sum_x7_v = (const HVX_Vector *)g_ctx.x_q3_sum_x7;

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

static __attribute__((always_inline)) inline HVX_Vector hvx_make_tail_mask_q3_pad(
    uint32_t rem, uint64_t * __restrict pad64
) {
    (void)pad64;
    HVX_Vector v_all1 = Q6_V_vsplat_R(-1);
    HVX_Vector v_zero = Q6_V_vzero();
    if (rem == 1u) return Q6_V_valign_VVR(v_zero, v_all1, 96);
    if (rem == 2u) return Q6_V_valign_VVR(v_zero, v_all1, 64);
    if (rem == 3u) return Q6_V_valign_VVR(v_zero, v_all1, 32);
    return v_all1;
}

#ifndef AEGON_HVX_HOST_EMU
static __attribute__((always_inline)) inline HVX_Vector hvx_make_tail_mask_q3(
    uint32_t rem, uint64_t * __restrict pad64
) {
    return hvx_make_tail_mask_q3_pad(rem, pad64);
}
#endif

// Dedicated VTCM no-l2fetch Q3_G32 tile compute dispatcher.
// Caller guarantees lo2_tile, hi1_tile, sc_tile are 128B-aligned in VTCM and
// sc_tile has >= 256B safe tail padding inside the thread's VTCM slot.
static void run_q3_gemv_subblock_vtcm(
    const uint8_t * __restrict lo2_tile,
    const uint8_t * __restrict hi1_tile,
    const uint16_t * __restrict sc_tile,
    float * __restrict out_sub,
    uint32_t n_rows, uint32_t cols, uint64_t * __restrict pad64
) {
    uint32_t rem = (cols >> 9) & 3u;
    if (rem == 0u) {
        run_q3_gemv_vtcm_even_aligned(lo2_tile, hi1_tile, sc_tile, out_sub, n_rows, cols);
        return;
    }
    uint32_t n_even = n_rows & ~1u;
    if (n_even > 0u) {
        if (rem == 2u) {
            run_q3_gemv_vtcm_even_rem2(lo2_tile, hi1_tile, sc_tile, out_sub, n_even, cols);
        } else if (rem == 1u) {
            run_q3_gemv_vtcm_odd_rem1(lo2_tile, hi1_tile, sc_tile, out_sub, n_even, cols);
        } else {
            run_q3_gemv_vtcm_odd_rem3(lo2_tile, hi1_tile, sc_tile, out_sub, n_even, cols);
        }
    }
    if (n_rows & 1u) {
        uint32_t lo2_stride = cols >> 2;
        uint32_t hi1_stride = cols >> 3;
        uint32_t n_groups   = cols >> 5;
        out_sub[n_even] = hvx_q3g32_dot_row_safe(
            lo2_tile + (size_t)n_even * lo2_stride,
            hi1_tile + (size_t)n_even * hi1_stride,
            sc_tile  + (size_t)n_even * n_groups,
            cols, pad64
        );
    }
}

#ifndef AEGON_HVX_HOST_EMU
// Helper: execute a row range [r0..r1) of Q3_G32 GEMV via l2fetch (r0 must be even).
// Shared by both run_q3_g32_gemv_slice and the UDMA fallback path.
static void run_q3_g32_gemv_range(const q3_g32_job_t *jb, uint32_t r0, uint32_t r1, uint32_t tid) {
    if (r0 >= r1) return;
    uint32_t rows = jb->rows;
    uint32_t cols = jb->cols;
    uint32_t lo2_stride = cols >> 2;
    uint32_t hi1_stride = cols >> 3;
    uint32_t n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1;
    uint32_t n_hvx = cols >> 9;
    uint32_t rem = n_hvx & 3u;
    uint64_t *pad64 = (uint64_t *)g_ctx.thr_out_v[tid];

    if (rem == 0u) {
        run_q3_gemv_2row_even_aligned(jb->lo2_all, jb->hi1_all, jb->sc_all, jb->out, r0, r1, cols, 1u);
        return;
    }

    HVX_Vector v_tail_mask = hvx_make_tail_mask_q3_pad(rem, pad64);

    // Reserve safe tail rows at the end of the matrix so 128B scale loads never cross end-of-buffer!
    uint32_t r1_fast = r1;
    {
        uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
        uint32_t limit = (rows > tail_safe) ? (rows - tail_safe) : 0u;
        if (r1_fast > limit) r1_fast = (limit > r0) ? limit : r0;
    }
    uint32_t r1_even = r1_fast & ~1u;
    if (r1_even < r0) r1_even = r0;

    if (r1_even > r0) {
        if (rem == 2u) {
            run_q3_gemv_2row_even_rem2(jb->lo2_all, jb->hi1_all, jb->sc_all, jb->out, r0, r1_even, cols, v_tail_mask, 1u);
        } else {
            run_q3_gemv_2row_odd_paired(jb->lo2_all, jb->hi1_all, jb->sc_all, jb->out, r0, r1_even, cols, v_tail_mask, 1u);
        }
    }
    for (uint32_t r = r1_even; r < r1; r++) {
        jb->out[r] = hvx_q3g32_dot_row_safe(
            jb->lo2_all + (size_t)r * lo2_stride,
            jb->hi1_all + (size_t)r * hi1_stride,
            jb->sc_all  + (size_t)r * n_groups,
            cols, pad64
        );
    }
}

// 4-HVX Symmetric 3.5 bpw Q3_G32 GEMV (2-row paired, 100% aligned lo2 & hi1, ZERO HVX spills!)
__attribute__((noinline))
static void run_q3_g32_gemv_slice(uint32_t tid) {
    const q3_g32_job_t *jb = &g_ctx.q3g_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = jb->rows;

    // Pair-aligned row partitioning so every thread's r0 is EVEN!
    uint32_t pairs = rows >> 1;
    uint32_t chunk_p = (nt == 4u) ? ((pairs + 3u) >> 2) : ((pairs + nt - 1u) / nt);
    uint32_t r0 = (tid * chunk_p) << 1;
    uint32_t r1 = ((tid + 1u) * chunk_p) << 1;
    if (tid + 1u == nt || r1 > rows) r1 = rows;
    if (r0 >= rows) return;

    run_q3_g32_gemv_range(jb, r0, r1, tid);
}

// Hardware User DMA double-buffered LPDDR5X -> 8 MB VTCM Q3_G32 GEMV (3-plane chained descriptors)!
// Per-thread 128 KB ping-pong slot layout:
//   [0  .. 64 KB) : lo2 (128B aligned)
//   [64 .. 96 KB) : hi1 (128B aligned)
//   [96 ..128 KB) : sc  (128B aligned, >= 1024 B safe tail padding in VTCM)
__attribute__((noinline))
static void run_q3_g32_gemv_udma_slice(uint32_t tid) {
    const q3_g32_job_t *jb = &g_ctx.q3g_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = jb->rows;
    uint32_t cols = jb->cols;

    // Pair-aligned row partitioning so every thread's r0 is EVEN (128B aligned hi1 in DDR & VTCM).
    uint32_t pairs = rows >> 1;
    uint32_t chunk_p = (nt == 4u) ? ((pairs + 3u) >> 2) : ((pairs + nt - 1u) / nt);
    uint32_t r0 = (tid * chunk_p) << 1;
    uint32_t r1 = ((tid + 1u) * chunk_p) << 1;
    if (tid + 1u == nt || r1 > rows) r1 = rows;
    if (r0 >= rows) return;

    uint32_t lo2_stride   = cols >> 2;
    uint32_t hi1_stride   = cols >> 3;
    uint32_t n_groups     = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1;

    uint32_t max_lo2_rows = (64u * 1024u) / lo2_stride;
    uint32_t max_hi1_rows = (32u * 1024u) / hi1_stride;
    uint32_t max_sc_rows  = (31u * 1024u) / sc_row_bytes; // leaves >= 1024B safe tail padding in VTCM
    _Static_assert(64u * 1024u + 32u * 1024u + 31u * 1024u + 1024u <= UDMA_SLOT_BYTES, "Q3 UDMA VTCM slot partition plus 1024B scale tail exceeds UDMA_SLOT_BYTES");
    uint32_t tile_rows = max_lo2_rows < max_hi1_rows ? max_lo2_rows : max_hi1_rows;
    if (max_sc_rows < tile_rows) tile_rows = max_sc_rows;
    uint32_t tile_cap = jb->udma_tile_cap ? jb->udma_tile_cap : UDMA_DEFAULT_TILE_CAP;
    if (tile_rows > tile_cap) tile_rows = tile_cap;
    tile_rows &= ~1u; // Keep tile_rows even so every tile's r_cur is even!

    if (__atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) != 0u
        || g_ctx.vtcm_bytes < UDMA_VTCM_MIN_BYTES
        || (cols & 511u) != 0u
        || tile_rows < 2u) {
        __atomic_fetch_or(&g_ctx.q3g_job.udma_flags, UDMA_STAT_FLAG_FALLBACK, __ATOMIC_RELAXED);
        run_q3_g32_gemv_range(jb, r0, r1, tid);
        return;
    }

    uint64_t *pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    uint8_t *slot_buf[2];
    slot_buf[0] = g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES;
    slot_buf[1] = slot_buf[0] + UDMA_SLOT_BYTES;

    udma_desc_slot_t *desc_bank[2];
    desc_bank[0] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 0u;
    desc_bank[1] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 4u;

    uint32_t ctrl_flags = udma_mode_ctrl_flags(jb->udma_mode);
    uint32_t dm_st = 0u;
    uint32_t sw_flags = UDMA_STAT_FLAG_USED;

    // Kick off first tile into slot 0 (3 chained 1D descriptors: lo2 -> hi1 -> sc)
    uint32_t cur = 0u;
    uint32_t r_cur = r0;
    uint32_t take_cur = (r1 - r_cur) < tile_rows ? (r1 - r_cur) : tile_rows;
    {
        udma_desc_1d_t *d_lo = &desc_bank[0][0].d1;
        udma_desc_1d_t *d_hi = &desc_bank[0][1].d1;
        udma_desc_1d_t *d_sc = &desc_bank[0][2].d1;
        udma_build_1d(d_lo, d_hi, jb->lo2_all + (size_t)r_cur * lo2_stride, slot_buf[0] + 0u,             take_cur * lo2_stride,   ctrl_flags);
        udma_build_1d(d_hi, d_sc, jb->hi1_all + (size_t)r_cur * hi1_stride, slot_buf[0] + 64u * 1024u,    take_cur * hi1_stride,   ctrl_flags);
        udma_build_1d(d_sc, NULL, jb->sc_all  + (size_t)r_cur * n_groups,   slot_buf[0] + 96u * 1024u,    take_cur * sc_row_bytes, ctrl_flags);
        udma_desc_publish(d_lo);
        udma_desc_publish(d_hi);
        udma_desc_publish(d_sc);
        udma_start(d_lo);
    }

    while (r_cur < r1) {
        uint32_t dm_raw = 0u;
        int rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
        dm_st |= dm_raw;
        if (rc != UDMA_OK) {
            sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
            __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
            run_q3_g32_gemv_range(jb, r_cur, r1, tid);
            break;
        }

        uint32_t r_next = r_cur + take_cur;
        uint32_t take_next = 0u;
        uint32_t nxt = cur ^ 1u;
        if (r_next < r1) {
            take_next = (r1 - r_next) < tile_rows ? (r1 - r_next) : tile_rows;
            udma_desc_1d_t *d_lo = &desc_bank[nxt][0].d1;
            udma_desc_1d_t *d_hi = &desc_bank[nxt][1].d1;
            udma_desc_1d_t *d_sc = &desc_bank[nxt][2].d1;
            udma_build_1d(d_lo, d_hi, jb->lo2_all + (size_t)r_next * lo2_stride, slot_buf[nxt] + 0u,          take_next * lo2_stride,   ctrl_flags);
            udma_build_1d(d_hi, d_sc, jb->hi1_all + (size_t)r_next * hi1_stride, slot_buf[nxt] + 64u * 1024u, take_next * hi1_stride,   ctrl_flags);
            udma_build_1d(d_sc, NULL, jb->sc_all  + (size_t)r_next * n_groups,   slot_buf[nxt] + 96u * 1024u, take_next * sc_row_bytes, ctrl_flags);
            udma_desc_publish(d_lo);
            udma_desc_publish(d_hi);
            udma_desc_publish(d_sc);
            udma_start(d_lo);
        }

        // Compute current tile directly from VTCM (ZERO l2fetch!) while next tile streams!
        run_q3_gemv_subblock_vtcm(
            slot_buf[cur] + 0u,
            slot_buf[cur] + 64u * 1024u,
            (const uint16_t *)(slot_buf[cur] + 96u * 1024u),
            jb->out + r_cur,
            take_cur, cols, pad64
        );

        r_cur = r_next;
        take_cur = take_next;
        cur = nxt;
    }

    __atomic_fetch_or(&g_ctx.q3g_job.udma_status, dm_st, __ATOMIC_RELAXED);
    __atomic_fetch_or(&g_ctx.q3g_job.udma_flags, sw_flags, __ATOMIC_RELAXED);
}

// ============================================================================
// Fused 4-HVX Q3_G32 Gate+Up+GeGLU/SwiGLU+Quant (1 dispatch -> Q3 or Q4 down!)
// ============================================================================

__attribute__((noinline))
static void run_q3_gemv_subblock(
    const uint8_t * __restrict lo2_all,
    const uint8_t * __restrict hi1_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t r_base, uint32_t blk_rows, uint32_t cols,
    uint32_t fast_safe, HVX_Vector v_tail_mask, uint64_t * __restrict pad64
) {
    uint32_t lo2_stride = cols >> 2;
    uint32_t hi1_stride = cols >> 3;
    uint32_t n_groups = cols >> 5;
    uint32_t n_hvx = cols >> 9;
    uint32_t rem = n_hvx & 3u;
    if (rem == 0u) {
        run_q3_gemv_2row_even_aligned(
            lo2_all + (size_t)r_base * lo2_stride,
            hi1_all + (size_t)r_base * hi1_stride,
            sc_all  + (size_t)r_base * n_groups,
            out, 0u, blk_rows, cols, 1u
        );
        return;
    }
    if (fast_safe) {
        if (rem == 2u) {
            run_q3_gemv_2row_even_rem2(
                lo2_all + (size_t)r_base * lo2_stride,
                hi1_all + (size_t)r_base * hi1_stride,
                sc_all  + (size_t)r_base * n_groups,
                out, 0u, blk_rows, cols, v_tail_mask, 1u
            );
            return;
        }
        run_q3_gemv_2row_odd_paired(
            lo2_all + (size_t)r_base * lo2_stride,
            hi1_all + (size_t)r_base * hi1_stride,
            sc_all  + (size_t)r_base * n_groups,
            out, 0u, blk_rows, cols, v_tail_mask, 1u
        );
        return;
    }
    for (uint32_t r = 0; r < blk_rows; r++) {
        uint32_t rr = r_base + r;
        out[r] = hvx_q3g32_dot_row_safe(
            lo2_all + (size_t)rr * lo2_stride,
            hi1_all + (size_t)rr * hi1_stride,
            sc_all  + (size_t)rr * n_groups,
            cols, pad64
        );
    }
}

// Shared l2fetch Q3_G32 fused gate+up+GLU+FWHT+quant loop over row-groups [g_start..g_end).
__attribute__((noinline))
static void run_q3_gemv_glu_quant_range(
    const q3_gemv_glu_job_t *gj, uint32_t g_start, uint32_t g_end, uint32_t unit_g, uint32_t tid
) {
    if (g_start >= g_end) return;
    uint32_t rows = gj->rows;
    uint32_t cols = gj->cols;
    uint32_t lo2_stride = cols >> 2;
    uint32_t hi1_stride = cols >> 3;
    uint32_t n_col_groups = cols >> 5;
    uint32_t sc_row_bytes = n_col_groups << 1;
    uint32_t rem = (cols >> 9) & 3u;
    uint64_t *pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    HVX_Vector v_tail_mask = (rem > 0u) ? hvx_make_tail_mask_q3(rem, pad64) : Q6_V_vzero();

    uint32_t r_safe_limit = rows;
    if (rem > 0u) {
        uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
        r_safe_limit = (rows > tail_safe) ? (rows - tail_safe) : 0u;
    }

    float g128[128] __attribute__((aligned(128)));
    float u128[128] __attribute__((aligned(128)));

    // Warmup L2 prefetch for first gate block
    {
        uint32_t first_rows = unit_g << 5;
        uint32_t r_first = g_start << 5;
        l2fetch_1d(gj->gate_lo2 + (size_t)r_first * lo2_stride, first_rows * lo2_stride);
        l2fetch_1d(gj->gate_hi1 + (size_t)r_first * hi1_stride, first_rows * hi1_stride);
        l2fetch_1d(gj->gate_sc  + (size_t)r_first * n_col_groups, first_rows * sc_row_bytes);
    }

    for (uint32_t g = g_start; g < g_end; g += unit_g) {
        uint32_t blk_rows = unit_g << 5;
        uint32_t r_base = g << 5;
        uint32_t fast_safe = (r_base + blk_rows <= r_safe_limit) ? 1u : 0u;

        // Cross-handoff prefetch: prefetch up while running gate
        l2fetch_1d(gj->up_lo2 + (size_t)r_base * lo2_stride, blk_rows * lo2_stride);
        l2fetch_1d(gj->up_hi1 + (size_t)r_base * hi1_stride, blk_rows * hi1_stride);
        l2fetch_1d(gj->up_sc  + (size_t)r_base * n_col_groups, blk_rows * sc_row_bytes);
        run_q3_gemv_subblock(gj->gate_lo2, gj->gate_hi1, gj->gate_sc, g128, r_base, blk_rows, cols, fast_safe, v_tail_mask, pad64);

        // Cross-handoff prefetch: prefetch next gate block while running up
        if (g + unit_g < g_end) {
            uint32_t r_next = (g + unit_g) << 5;
            l2fetch_1d(gj->gate_lo2 + (size_t)r_next * lo2_stride, blk_rows * lo2_stride);
            l2fetch_1d(gj->gate_hi1 + (size_t)r_next * hi1_stride, blk_rows * hi1_stride);
            l2fetch_1d(gj->gate_sc  + (size_t)r_next * n_col_groups, blk_rows * sc_row_bytes);
        }
        run_q3_gemv_subblock(gj->up_lo2, gj->up_hi1, gj->up_sc, u128, r_base, blk_rows, cols, fast_safe, v_tail_mask, pad64);

        hvx_glu_fwht_quant_store_block(g128, u128, g, unit_g, gj->is_silu, gj->dst_dtype, gj->dst_had_log2, &gj->dst);
    }
}

__attribute__((noinline))
static void run_q3_gemv_glu_quant_slice(uint32_t tid) {
    const q3_gemv_glu_job_t *gj = &g_ctx.q3_glu_job;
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

    run_q3_gemv_glu_quant_range(gj, g0, g1, unit_g, tid);
    if (tid == 0u) hvx_glu_pad_dst_tail(n_row_groups, gj->dst_dtype, &gj->dst);
}

// Helper: kick a 3-descriptor Q3 matrix tile (lo2 -> hi1 -> sc) into one full 128 KB VTCM slot.
static __attribute__((always_inline)) inline void udma_kick_q3_slot(
    udma_desc_slot_t *bank, uint8_t *slot,
    const uint8_t *lo2_all, const uint8_t *hi1_all, const uint16_t *sc_all,
    uint32_t r_off, uint32_t take,
    uint32_t lo2_stride, uint32_t hi1_stride, uint32_t n_col_groups, uint32_t sc_row_bytes,
    uint32_t ctrl_flags
) {
    udma_desc_1d_t *d_lo = &bank[0].d1;
    udma_desc_1d_t *d_hi = &bank[1].d1;
    udma_desc_1d_t *d_sc = &bank[2].d1;
    udma_build_1d(d_lo, d_hi, lo2_all + (size_t)r_off * lo2_stride,   slot + 0u,          take * lo2_stride,   ctrl_flags);
    udma_build_1d(d_hi, d_sc, hi1_all + (size_t)r_off * hi1_stride,   slot + 64u * 1024u, take * hi1_stride,   ctrl_flags);
    udma_build_1d(d_sc, NULL, sc_all  + (size_t)r_off * n_col_groups, slot + 96u * 1024u, take * sc_row_bytes, ctrl_flags);
    udma_desc_publish(d_lo);
    udma_desc_publish(d_hi);
    udma_desc_publish(d_sc);
    udma_start(d_lo);
}

// Hardware User DMA double-buffered Q3_G32 fused gate+up+GeGLU/SwiGLU+FWHT+quant!
// Alternates full 128 KB slots between gate (slot 0) and up (slot 1) with 3-desc chains:
//   - Doubles tile rows vs split-slot (cols=2560: 32->64 rows; cols=1536/2048: 64->128 rows!)
//   - Halves descriptors per launch (6 -> 3) & eliminates DRAM bank thrashing within a launch
//   - Hides hvx_glu_fwht_quant_store_block behind the next gate tile DMA!
// Per-thread 128 KB ping-pong slot layout (identical to run_q3_g32_gemv_udma_slice):
//   [0  ..  64 KB) : lo2 (128B aligned)
//   [64 ..  96 KB) : hi1 (128B aligned)
//   [96 .. 128 KB) : sc  (128B aligned, >= 1024B safe tail padding in VTCM)
__attribute__((noinline))
static void run_q3_gemv_glu_quant_udma_slice(uint32_t tid) {
    const q3_gemv_glu_job_t *gj = &g_ctx.q3_glu_job;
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

    uint32_t lo2_stride   = cols >> 2;
    uint32_t hi1_stride   = cols >> 3;
    uint32_t n_col_groups = cols >> 5;
    uint32_t sc_row_bytes = n_col_groups << 1;

    // Largest power-of-2 divisor of unit_rows fitting a single matrix in 128 KB (64 KB lo2 / 32 KB hi1 / 31 KB sc).
    uint32_t sub_rows = unit_rows;
    while (sub_rows >= 2u) {
        if (sub_rows * lo2_stride <= 64u * 1024u
            && sub_rows * hi1_stride <= 32u * 1024u
            && sub_rows * sc_row_bytes <= 31u * 1024u) {
            break;
        }
        sub_rows >>= 1;
    }

    if (__atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) != 0u
        || g_ctx.vtcm_bytes < UDMA_VTCM_MIN_BYTES
        || (cols & 511u) != 0u
        || sub_rows < 2u) {
        __atomic_fetch_or(&g_ctx.q3_glu_job.udma_flags, UDMA_STAT_FLAG_FALLBACK, __ATOMIC_RELAXED);
        run_q3_gemv_glu_quant_range(gj, g0, g1, unit_g, tid);
        goto done_pad;
    }

    {
        uint64_t *pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
        uint8_t *slot_gate = g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES;
        uint8_t *slot_up   = slot_gate + UDMA_SLOT_BYTES;

        udma_desc_slot_t *bank_gate = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 0u;
        udma_desc_slot_t *bank_up   = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 4u;

        uint32_t ctrl_flags = udma_mode_ctrl_flags(gj->udma_mode);
        uint32_t dm_st = 0u;
        uint32_t sw_flags = UDMA_STAT_FLAG_USED;

        float g128[128] __attribute__((aligned(128)));
        float u128[128] __attribute__((aligned(128)));

        uint32_t r0 = g0 << 5;
        uint32_t r1 = g1 << 5;
        uint32_t r_cur = r0;
        uint32_t take_cur = (r1 - r_cur) < sub_rows ? (r1 - r_cur) : sub_rows;

        // Kick first gate tile into slot_gate
        udma_kick_q3_slot(
            bank_gate, slot_gate, gj->gate_lo2, gj->gate_hi1, gj->gate_sc,
            r_cur, take_cur, lo2_stride, hi1_stride, n_col_groups, sc_row_bytes, ctrl_flags
        );

        while (r_cur < r1) {
            // 1. Wait for gate(r_cur) -> kick up(r_cur) into slot_up -> compute gate(r_cur)
            uint32_t dm_raw = 0u;
            int rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
            dm_st |= dm_raw;
            if (rc != UDMA_OK) {
                sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
                __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
                run_q3_gemv_glu_quant_range(gj, (r_cur & ~(unit_rows - 1u)) >> 5, g1, unit_g, tid);
                break;
            }
            udma_kick_q3_slot(
                bank_up, slot_up, gj->up_lo2, gj->up_hi1, gj->up_sc,
                r_cur, take_cur, lo2_stride, hi1_stride, n_col_groups, sc_row_bytes, ctrl_flags
            );
            uint32_t acc_off = r_cur & (unit_rows - 1u);
            run_q3_gemv_subblock_vtcm(
                slot_gate + 0u, slot_gate + 64u * 1024u,
                (const uint16_t *)(slot_gate + 96u * 1024u), g128 + acc_off, take_cur, cols, pad64
            );

            // 2. Wait for up(r_cur) -> kick gate(r_next) into slot_gate -> compute up(r_cur) + GLU/quant!
            dm_raw = 0u;
            rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
            dm_st |= dm_raw;
            if (rc != UDMA_OK) {
                sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
                __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
                run_q3_gemv_glu_quant_range(gj, (r_cur & ~(unit_rows - 1u)) >> 5, g1, unit_g, tid);
                break;
            }
            uint32_t r_next = r_cur + take_cur;
            uint32_t take_next = 0u;
            if (r_next < r1) {
                take_next = (r1 - r_next) < sub_rows ? (r1 - r_next) : sub_rows;
                udma_kick_q3_slot(
                    bank_gate, slot_gate, gj->gate_lo2, gj->gate_hi1, gj->gate_sc,
                    r_next, take_next, lo2_stride, hi1_stride, n_col_groups, sc_row_bytes, ctrl_flags
                );
            }
            run_q3_gemv_subblock_vtcm(
                slot_up + 0u, slot_up + 64u * 1024u,
                (const uint16_t *)(slot_up + 96u * 1024u), u128 + acc_off, take_cur, cols, pad64
            );
            if (acc_off + take_cur == unit_rows) {
                hvx_glu_fwht_quant_store_block(
                    g128, u128, (r_cur + take_cur - unit_rows) >> 5, unit_g,
                    gj->is_silu, gj->dst_dtype, gj->dst_had_log2, &gj->dst
                );
            }

            r_cur = r_next;
            take_cur = take_next;
        }

        __atomic_fetch_or(&g_ctx.q3_glu_job.udma_status, dm_st, __ATOMIC_RELAXED);
        __atomic_fetch_or(&g_ctx.q3_glu_job.udma_flags, sw_flags, __ATOMIC_RELAXED);
    }

done_pad:
    if (tid == 0u) hvx_glu_pad_dst_tail(n_row_groups, gj->dst_dtype, &gj->dst);
}
#endif // !AEGON_HVX_HOST_EMU

// ============================================================================
// Batched Multi-Token Q3_G32 Prefill & Speculative Verify GEMM (B = 1..32)
// VTCM quarter-packed layout: xb_q3_vtcm[t * XB_Q3_STRIDE_BYTES + g16 * 512]
//
// Zero-spill full-64-group-fold helpers:
//   - 1x4 (B=4, 8, 16, 32): 101 pkts/sb, 0 HVX spills (down from 121-138 pkts + 7-27 spills!)
//   - 1x3 (B=3 exact):       88 pkts/sb, 0 HVX spills (no wasted 4th token!)
//   - 1x2 (B=2 exact):       66 pkts/sb, 0 HVX spills (no wasted 3rd/4th tokens!)
//   - Note on 2x4: 2-row x 4-token full-64-fold needs 24 regs for a/dl/d_even + 16 regs for
//     w/x/p/h/consts = 40 > 32 HVX regs (spills), while 32-group half-fold needs 128 vrmpy +
//     80 fold = 208 Slot-3 cycles > 202 pkts of 2x zero-spill 1x4.
// ============================================================================

// Full 64-group superblock x 4 tokens -> ONE hvx_q3_fold64 per token, lazy hp1 & w_sc (ZERO spills!)
static __attribute__((always_inline)) inline void hvx_q3_sb64_1x4(
    HVX_Vector *a0, HVX_Vector *a1, HVX_Vector *a2, HVX_Vector *a3,
    const HVX_Vector * __restrict qv_sb,
    const HVX_Vector * __restrict hv_sb,
    uint32_t is_odd_carry, HVX_Vector *hb_carry,
    const uint16_t * __restrict sc_ptr, uint32_t sc_aligned,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    const HVX_Vector * __restrict xt3, const HVX_Vector * __restrict xs3, const HVX_Vector * __restrict xc3,
    uint32_t h_idx, uint32_t sb_idx,
    HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_0f, HVX_Vector v_zero
) {
    (void)v_0f;
    HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv_sb[0], Q6_Vb_vsplat_R(0x0f));
    HVX_Vector hb0 = is_odd_carry ? *hb_carry : Q6_V_lo_W(hp0);
    HVX_Vector hb1 = is_odd_carry ? Q6_V_lo_W(hp0) : Q6_V_hi_W(hp0);
    HVX_Vector w0, w1, w2, w3;
    hvx_q3_unpack4(qv_sb[0], hb0, v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    HVX_Vector d0 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt0[0], xt0[1], xt0[2], xt0[3]);
    HVX_Vector d1 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt1[0], xt1[1], xt1[2], xt1[3]);
    HVX_Vector d2 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt2[0], xt2[1], xt2[2], xt2[3]);
    HVX_Vector d3 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt3[0], xt3[1], xt3[2], xt3[3]);

    hvx_q3_unpack4(qv_sb[1], hb1, v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    HVX_Vector dl0 = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt0[4], xt0[5], xt0[6], xt0[7]), d0);
    dl0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl0, dl0), xs0[h_idx]);
    HVX_Vector dl1 = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt1[4], xt1[5], xt1[6], xt1[7]), d1);
    dl1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl1, dl1), xs1[h_idx]);
    HVX_Vector dl2 = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt2[4], xt2[5], xt2[6], xt2[7]), d2);
    dl2 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl2, dl2), xs2[h_idx]);
    HVX_Vector dl3 = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt3[4], xt3[5], xt3[6], xt3[7]), d3);
    dl3 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl3, dl3), xs3[h_idx]);

    HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv_sb[1], Q6_Vb_vsplat_R(0x0f));
    HVX_Vector hb2 = is_odd_carry ? Q6_V_hi_W(hp0) : Q6_V_lo_W(hp1);
    HVX_Vector hb3 = is_odd_carry ? Q6_V_lo_W(hp1) : Q6_V_hi_W(hp1);
    if (is_odd_carry) *hb_carry = Q6_V_hi_W(hp1);

    hvx_q3_unpack4(qv_sb[2], hb2, v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    d0 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt0[8],  xt0[9],  xt0[10], xt0[11]);
    d1 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt1[8],  xt1[9],  xt1[10], xt1[11]);
    d2 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt2[8],  xt2[9],  xt2[10], xt2[11]);
    d3 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt3[8],  xt3[9],  xt3[10], xt3[11]);

    hvx_q3_unpack4(qv_sb[3], hb3, v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    HVX_Vector w_sc = sc_aligned ? *(const HVX_Vector *)sc_ptr : hvx_load_unaligned(sc_ptr);
    {
        HVX_Vector dh = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt0[12], xt0[13], xt0[14], xt0[15]), d0);
        dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs0[h_idx + 1u]);
        *a0 = hvx_q3_fold64(*a0, dl0, dh, w_sc, xc0[sb_idx]);
    }
    {
        HVX_Vector dh = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt1[12], xt1[13], xt1[14], xt1[15]), d1);
        dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs1[h_idx + 1u]);
        *a1 = hvx_q3_fold64(*a1, dl1, dh, w_sc, xc1[sb_idx]);
    }
    {
        HVX_Vector dh = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt2[12], xt2[13], xt2[14], xt2[15]), d2);
        dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs2[h_idx + 1u]);
        *a2 = hvx_q3_fold64(*a2, dl2, dh, w_sc, xc2[sb_idx]);
    }
    {
        HVX_Vector dh = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt3[12], xt3[13], xt3[14], xt3[15]), d3);
        dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs3[h_idx + 1u]);
        *a3 = hvx_q3_fold64(*a3, dl3, dh, w_sc, xc3[sb_idx]);
    }
}

// Full 64-group superblock x 3 tokens (exact for B=3 SpecVerify!), lazy hp1 & w_sc, ZERO spills!
static __attribute__((always_inline)) inline void hvx_q3_sb64_1x3(
    HVX_Vector *a0, HVX_Vector *a1, HVX_Vector *a2,
    const HVX_Vector * __restrict qv_sb,
    const HVX_Vector * __restrict hv_sb,
    uint32_t is_odd_carry, HVX_Vector *hb_carry,
    const uint16_t * __restrict sc_ptr, uint32_t sc_aligned,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    uint32_t h_idx, uint32_t sb_idx,
    HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_0f, HVX_Vector v_zero
) {
    (void)v_0f;
    HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv_sb[0], Q6_Vb_vsplat_R(0x0f));
    HVX_Vector hb0 = is_odd_carry ? *hb_carry : Q6_V_lo_W(hp0);
    HVX_Vector hb1 = is_odd_carry ? Q6_V_lo_W(hp0) : Q6_V_hi_W(hp0);
    HVX_Vector w0, w1, w2, w3;
    hvx_q3_unpack4(qv_sb[0], hb0, v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    HVX_Vector d0 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt0[0], xt0[1], xt0[2], xt0[3]);
    HVX_Vector d1 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt1[0], xt1[1], xt1[2], xt1[3]);
    HVX_Vector d2 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt2[0], xt2[1], xt2[2], xt2[3]);

    hvx_q3_unpack4(qv_sb[1], hb1, v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    HVX_Vector dl0 = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt0[4], xt0[5], xt0[6], xt0[7]), d0);
    dl0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl0, dl0), xs0[h_idx]);
    HVX_Vector dl1 = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt1[4], xt1[5], xt1[6], xt1[7]), d1);
    dl1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl1, dl1), xs1[h_idx]);
    HVX_Vector dl2 = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt2[4], xt2[5], xt2[6], xt2[7]), d2);
    dl2 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl2, dl2), xs2[h_idx]);

    HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv_sb[1], Q6_Vb_vsplat_R(0x0f));
    HVX_Vector hb2 = is_odd_carry ? Q6_V_hi_W(hp0) : Q6_V_lo_W(hp1);
    HVX_Vector hb3 = is_odd_carry ? Q6_V_lo_W(hp1) : Q6_V_hi_W(hp1);
    if (is_odd_carry) *hb_carry = Q6_V_hi_W(hp1);

    hvx_q3_unpack4(qv_sb[2], hb2, v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    d0 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt0[8],  xt0[9],  xt0[10], xt0[11]);
    d1 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt1[8],  xt1[9],  xt1[10], xt1[11]);
    d2 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt2[8],  xt2[9],  xt2[10], xt2[11]);

    hvx_q3_unpack4(qv_sb[3], hb3, v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    HVX_Vector w_sc = sc_aligned ? *(const HVX_Vector *)sc_ptr : hvx_load_unaligned(sc_ptr);
    {
        HVX_Vector dh = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt0[12], xt0[13], xt0[14], xt0[15]), d0);
        dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs0[h_idx + 1u]);
        *a0 = hvx_q3_fold64(*a0, dl0, dh, w_sc, xc0[sb_idx]);
    }
    {
        HVX_Vector dh = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt1[12], xt1[13], xt1[14], xt1[15]), d1);
        dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs1[h_idx + 1u]);
        *a1 = hvx_q3_fold64(*a1, dl1, dh, w_sc, xc1[sb_idx]);
    }
    {
        HVX_Vector dh = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt2[12], xt2[13], xt2[14], xt2[15]), d2);
        dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs2[h_idx + 1u]);
        *a2 = hvx_q3_fold64(*a2, dl2, dh, w_sc, xc2[sb_idx]);
    }
}

// Full 64-group superblock x 2 tokens (exact for B=2 SpecVerify!), lazy hp1 & w_sc, ZERO spills!
static __attribute__((always_inline)) inline void hvx_q3_sb64_1x2(
    HVX_Vector *a0, HVX_Vector *a1,
    const HVX_Vector * __restrict qv_sb,
    const HVX_Vector * __restrict hv_sb,
    uint32_t is_odd_carry, HVX_Vector *hb_carry,
    const uint16_t * __restrict sc_ptr, uint32_t sc_aligned,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    uint32_t h_idx, uint32_t sb_idx,
    HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_0f, HVX_Vector v_zero
) {
    (void)v_0f;
    HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv_sb[0], Q6_Vb_vsplat_R(0x0f));
    HVX_Vector hb0 = is_odd_carry ? *hb_carry : Q6_V_lo_W(hp0);
    HVX_Vector hb1 = is_odd_carry ? Q6_V_lo_W(hp0) : Q6_V_hi_W(hp0);
    HVX_Vector w0, w1, w2, w3;
    hvx_q3_unpack4(qv_sb[0], hb0, v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    HVX_Vector d0 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt0[0], xt0[1], xt0[2], xt0[3]);
    HVX_Vector d1 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt1[0], xt1[1], xt1[2], xt1[3]);

    hvx_q3_unpack4(qv_sb[1], hb1, v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    HVX_Vector dl0 = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt0[4], xt0[5], xt0[6], xt0[7]), d0);
    dl0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl0, dl0), xs0[h_idx]);
    HVX_Vector dl1 = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt1[4], xt1[5], xt1[6], xt1[7]), d1);
    dl1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl1, dl1), xs1[h_idx]);

    HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv_sb[1], Q6_Vb_vsplat_R(0x0f));
    HVX_Vector hb2 = is_odd_carry ? Q6_V_hi_W(hp0) : Q6_V_lo_W(hp1);
    HVX_Vector hb3 = is_odd_carry ? Q6_V_lo_W(hp1) : Q6_V_hi_W(hp1);
    if (is_odd_carry) *hb_carry = Q6_V_hi_W(hp1);

    hvx_q3_unpack4(qv_sb[2], hb2, v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    d0 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt0[8],  xt0[9],  xt0[10], xt0[11]);
    d1 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt1[8],  xt1[9],  xt1[10], xt1[11]);

    hvx_q3_unpack4(qv_sb[3], hb3, v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    HVX_Vector w_sc = sc_aligned ? *(const HVX_Vector *)sc_ptr : hvx_load_unaligned(sc_ptr);
    {
        HVX_Vector dh = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt0[12], xt0[13], xt0[14], xt0[15]), d0);
        dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs0[h_idx + 1u]);
        *a0 = hvx_q3_fold64(*a0, dl0, dh, w_sc, xc0[sb_idx]);
    }
    {
        HVX_Vector dh = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt1[12], xt1[13], xt1[14], xt1[15]), d1);
        dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs1[h_idx + 1u]);
        *a1 = hvx_q3_fold64(*a1, dl1, dh, w_sc, xc1[sb_idx]);
    }
}

// Tail helpers for rem == 1 (16 groups = 512 cols) across 2, 3, or 4 tokens.
static __attribute__((always_inline)) inline void hvx_q3_tail1_1x4(
    HVX_Vector *a0, HVX_Vector *a1, HVX_Vector *a2, HVX_Vector *a3,
    HVX_Vector p0, HVX_Vector hb0, HVX_Vector w_sc,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    const HVX_Vector * __restrict xt3, const HVX_Vector * __restrict xs3, const HVX_Vector * __restrict xc3,
    uint32_t h_idx, uint32_t sb_idx, HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_zero
) {
    HVX_Vector w0, w1, w2, w3;
    hvx_q3_unpack4(p0, hb0, v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    {
        HVX_Vector dl = hvx_deal_add_w(v_zero, hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt0[0], xt0[1], xt0[2], xt0[3]));
        dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs0[h_idx]);
        *a0 = hvx_q3_fold64(*a0, dl, v_zero, w_sc, xc0[sb_idx]);
    }
    {
        HVX_Vector dl = hvx_deal_add_w(v_zero, hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt1[0], xt1[1], xt1[2], xt1[3]));
        dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs1[h_idx]);
        *a1 = hvx_q3_fold64(*a1, dl, v_zero, w_sc, xc1[sb_idx]);
    }
    {
        HVX_Vector dl = hvx_deal_add_w(v_zero, hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt2[0], xt2[1], xt2[2], xt2[3]));
        dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs2[h_idx]);
        *a2 = hvx_q3_fold64(*a2, dl, v_zero, w_sc, xc2[sb_idx]);
    }
    {
        HVX_Vector dl = hvx_deal_add_w(v_zero, hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt3[0], xt3[1], xt3[2], xt3[3]));
        dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs3[h_idx]);
        *a3 = hvx_q3_fold64(*a3, dl, v_zero, w_sc, xc3[sb_idx]);
    }
}

static __attribute__((always_inline)) inline void hvx_q3_tail1_1x3(
    HVX_Vector *a0, HVX_Vector *a1, HVX_Vector *a2,
    HVX_Vector p0, HVX_Vector hb0, HVX_Vector w_sc,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    uint32_t h_idx, uint32_t sb_idx, HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_zero
) {
    HVX_Vector w0, w1, w2, w3;
    hvx_q3_unpack4(p0, hb0, v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    {
        HVX_Vector dl = hvx_deal_add_w(v_zero, hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt0[0], xt0[1], xt0[2], xt0[3]));
        dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs0[h_idx]);
        *a0 = hvx_q3_fold64(*a0, dl, v_zero, w_sc, xc0[sb_idx]);
    }
    {
        HVX_Vector dl = hvx_deal_add_w(v_zero, hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt1[0], xt1[1], xt1[2], xt1[3]));
        dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs1[h_idx]);
        *a1 = hvx_q3_fold64(*a1, dl, v_zero, w_sc, xc1[sb_idx]);
    }
    {
        HVX_Vector dl = hvx_deal_add_w(v_zero, hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt2[0], xt2[1], xt2[2], xt2[3]));
        dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs2[h_idx]);
        *a2 = hvx_q3_fold64(*a2, dl, v_zero, w_sc, xc2[sb_idx]);
    }
}

static __attribute__((always_inline)) inline void hvx_q3_tail1_1x2(
    HVX_Vector *a0, HVX_Vector *a1,
    HVX_Vector p0, HVX_Vector hb0, HVX_Vector w_sc,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    uint32_t h_idx, uint32_t sb_idx, HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_zero
) {
    HVX_Vector w0, w1, w2, w3;
    hvx_q3_unpack4(p0, hb0, v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    {
        HVX_Vector dl = hvx_deal_add_w(v_zero, hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt0[0], xt0[1], xt0[2], xt0[3]));
        dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs0[h_idx]);
        *a0 = hvx_q3_fold64(*a0, dl, v_zero, w_sc, xc0[sb_idx]);
    }
    {
        HVX_Vector dl = hvx_deal_add_w(v_zero, hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt1[0], xt1[1], xt1[2], xt1[3]));
        dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs1[h_idx]);
        *a1 = hvx_q3_fold64(*a1, dl, v_zero, w_sc, xc1[sb_idx]);
    }
}

// Tail helpers for rem == 2 (32 groups = 1024 cols) across 2, 3, or 4 tokens.
static __attribute__((always_inline)) inline void hvx_q3_tail2_1x4(
    HVX_Vector *a0, HVX_Vector *a1, HVX_Vector *a2, HVX_Vector *a3,
    HVX_Vector p0, HVX_Vector hb0, HVX_Vector p1, HVX_Vector hb1, HVX_Vector w_sc,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    const HVX_Vector * __restrict xt3, const HVX_Vector * __restrict xs3, const HVX_Vector * __restrict xc3,
    uint32_t h_idx, uint32_t sb_idx, HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_zero
) {
    HVX_Vector w0, w1, w2, w3;
    hvx_q3_unpack4(p0, hb0, v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    HVX_Vector d0 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt0[0], xt0[1], xt0[2], xt0[3]);
    HVX_Vector d1 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt1[0], xt1[1], xt1[2], xt1[3]);
    HVX_Vector d2 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt2[0], xt2[1], xt2[2], xt2[3]);
    HVX_Vector d3 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt3[0], xt3[1], xt3[2], xt3[3]);
    hvx_q3_unpack4(p1, hb1, v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    {
        HVX_Vector dl = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt0[4], xt0[5], xt0[6], xt0[7]), d0);
        dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs0[h_idx]);
        *a0 = hvx_q3_fold64(*a0, dl, v_zero, w_sc, xc0[sb_idx]);
    }
    {
        HVX_Vector dl = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt1[4], xt1[5], xt1[6], xt1[7]), d1);
        dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs1[h_idx]);
        *a1 = hvx_q3_fold64(*a1, dl, v_zero, w_sc, xc1[sb_idx]);
    }
    {
        HVX_Vector dl = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt2[4], xt2[5], xt2[6], xt2[7]), d2);
        dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs2[h_idx]);
        *a2 = hvx_q3_fold64(*a2, dl, v_zero, w_sc, xc2[sb_idx]);
    }
    {
        HVX_Vector dl = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt3[4], xt3[5], xt3[6], xt3[7]), d3);
        dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs3[h_idx]);
        *a3 = hvx_q3_fold64(*a3, dl, v_zero, w_sc, xc3[sb_idx]);
    }
}

static __attribute__((always_inline)) inline void hvx_q3_tail2_1x3(
    HVX_Vector *a0, HVX_Vector *a1, HVX_Vector *a2,
    HVX_Vector p0, HVX_Vector hb0, HVX_Vector p1, HVX_Vector hb1, HVX_Vector w_sc,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    uint32_t h_idx, uint32_t sb_idx, HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_zero
) {
    HVX_Vector w0, w1, w2, w3;
    hvx_q3_unpack4(p0, hb0, v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    HVX_Vector d0 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt0[0], xt0[1], xt0[2], xt0[3]);
    HVX_Vector d1 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt1[0], xt1[1], xt1[2], xt1[3]);
    HVX_Vector d2 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt2[0], xt2[1], xt2[2], xt2[3]);
    hvx_q3_unpack4(p1, hb1, v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    {
        HVX_Vector dl = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt0[4], xt0[5], xt0[6], xt0[7]), d0);
        dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs0[h_idx]);
        *a0 = hvx_q3_fold64(*a0, dl, v_zero, w_sc, xc0[sb_idx]);
    }
    {
        HVX_Vector dl = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt1[4], xt1[5], xt1[6], xt1[7]), d1);
        dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs1[h_idx]);
        *a1 = hvx_q3_fold64(*a1, dl, v_zero, w_sc, xc1[sb_idx]);
    }
    {
        HVX_Vector dl = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt2[4], xt2[5], xt2[6], xt2[7]), d2);
        dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs2[h_idx]);
        *a2 = hvx_q3_fold64(*a2, dl, v_zero, w_sc, xc2[sb_idx]);
    }
}

static __attribute__((always_inline)) inline void hvx_q3_tail2_1x2(
    HVX_Vector *a0, HVX_Vector *a1,
    HVX_Vector p0, HVX_Vector hb0, HVX_Vector p1, HVX_Vector hb1, HVX_Vector w_sc,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    uint32_t h_idx, uint32_t sb_idx, HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_zero
) {
    HVX_Vector w0, w1, w2, w3;
    hvx_q3_unpack4(p0, hb0, v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    HVX_Vector d0 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt0[0], xt0[1], xt0[2], xt0[3]);
    HVX_Vector d1 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt1[0], xt1[1], xt1[2], xt1[3]);
    hvx_q3_unpack4(p1, hb1, v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    {
        HVX_Vector dl = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt0[4], xt0[5], xt0[6], xt0[7]), d0);
        dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs0[h_idx]);
        *a0 = hvx_q3_fold64(*a0, dl, v_zero, w_sc, xc0[sb_idx]);
    }
    {
        HVX_Vector dl = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt1[4], xt1[5], xt1[6], xt1[7]), d1);
        dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs1[h_idx]);
        *a1 = hvx_q3_fold64(*a1, dl, v_zero, w_sc, xc1[sb_idx]);
    }
}

// Tail helpers for rem == 3 (48 groups = 1536 cols) across 2, 3, or 4 tokens (ONE hvx_q3_fold64 per token!).
static __attribute__((always_inline)) inline void hvx_q3_tail3_1x4(
    HVX_Vector *a0, HVX_Vector *a1, HVX_Vector *a2, HVX_Vector *a3,
    HVX_Vector p0, HVX_Vector hb0, HVX_Vector p1, HVX_Vector hb1, HVX_Vector p2, HVX_Vector hb2,
    HVX_Vector w_sc,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    const HVX_Vector * __restrict xt3, const HVX_Vector * __restrict xs3, const HVX_Vector * __restrict xc3,
    uint32_t h_idx, uint32_t sb_idx, HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_zero
) {
    HVX_Vector w0, w1, w2, w3;
    hvx_q3_unpack4(p0, hb0, v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    HVX_Vector d0 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt0[0], xt0[1], xt0[2], xt0[3]);
    HVX_Vector d1 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt1[0], xt1[1], xt1[2], xt1[3]);
    HVX_Vector d2 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt2[0], xt2[1], xt2[2], xt2[3]);
    HVX_Vector d3 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt3[0], xt3[1], xt3[2], xt3[3]);

    hvx_q3_unpack4(p1, hb1, v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    HVX_Vector dl0 = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt0[4], xt0[5], xt0[6], xt0[7]), d0);
    dl0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl0, dl0), xs0[h_idx]);
    HVX_Vector dl1 = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt1[4], xt1[5], xt1[6], xt1[7]), d1);
    dl1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl1, dl1), xs1[h_idx]);
    HVX_Vector dl2 = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt2[4], xt2[5], xt2[6], xt2[7]), d2);
    dl2 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl2, dl2), xs2[h_idx]);
    HVX_Vector dl3 = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt3[4], xt3[5], xt3[6], xt3[7]), d3);
    dl3 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl3, dl3), xs3[h_idx]);

    hvx_q3_unpack4(p2, hb2, v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    {
        HVX_Vector dh = hvx_deal_add_w(v_zero, hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt0[8], xt0[9], xt0[10], xt0[11]));
        dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs0[h_idx + 1u]);
        *a0 = hvx_q3_fold64(*a0, dl0, dh, w_sc, xc0[sb_idx]);
    }
    {
        HVX_Vector dh = hvx_deal_add_w(v_zero, hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt1[8], xt1[9], xt1[10], xt1[11]));
        dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs1[h_idx + 1u]);
        *a1 = hvx_q3_fold64(*a1, dl1, dh, w_sc, xc1[sb_idx]);
    }
    {
        HVX_Vector dh = hvx_deal_add_w(v_zero, hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt2[8], xt2[9], xt2[10], xt2[11]));
        dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs2[h_idx + 1u]);
        *a2 = hvx_q3_fold64(*a2, dl2, dh, w_sc, xc2[sb_idx]);
    }
    {
        HVX_Vector dh = hvx_deal_add_w(v_zero, hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt3[8], xt3[9], xt3[10], xt3[11]));
        dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs3[h_idx + 1u]);
        *a3 = hvx_q3_fold64(*a3, dl3, dh, w_sc, xc3[sb_idx]);
    }
}

static __attribute__((always_inline)) inline void hvx_q3_tail3_1x3(
    HVX_Vector *a0, HVX_Vector *a1, HVX_Vector *a2,
    HVX_Vector p0, HVX_Vector hb0, HVX_Vector p1, HVX_Vector hb1, HVX_Vector p2, HVX_Vector hb2,
    HVX_Vector w_sc,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    uint32_t h_idx, uint32_t sb_idx, HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_zero
) {
    HVX_Vector w0, w1, w2, w3;
    hvx_q3_unpack4(p0, hb0, v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    HVX_Vector d0 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt0[0], xt0[1], xt0[2], xt0[3]);
    HVX_Vector d1 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt1[0], xt1[1], xt1[2], xt1[3]);
    HVX_Vector d2 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt2[0], xt2[1], xt2[2], xt2[3]);

    hvx_q3_unpack4(p1, hb1, v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    HVX_Vector dl0 = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt0[4], xt0[5], xt0[6], xt0[7]), d0);
    dl0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl0, dl0), xs0[h_idx]);
    HVX_Vector dl1 = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt1[4], xt1[5], xt1[6], xt1[7]), d1);
    dl1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl1, dl1), xs1[h_idx]);
    HVX_Vector dl2 = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt2[4], xt2[5], xt2[6], xt2[7]), d2);
    dl2 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl2, dl2), xs2[h_idx]);

    hvx_q3_unpack4(p2, hb2, v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    {
        HVX_Vector dh = hvx_deal_add_w(v_zero, hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt0[8], xt0[9], xt0[10], xt0[11]));
        dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs0[h_idx + 1u]);
        *a0 = hvx_q3_fold64(*a0, dl0, dh, w_sc, xc0[sb_idx]);
    }
    {
        HVX_Vector dh = hvx_deal_add_w(v_zero, hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt1[8], xt1[9], xt1[10], xt1[11]));
        dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs1[h_idx + 1u]);
        *a1 = hvx_q3_fold64(*a1, dl1, dh, w_sc, xc1[sb_idx]);
    }
    {
        HVX_Vector dh = hvx_deal_add_w(v_zero, hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt2[8], xt2[9], xt2[10], xt2[11]));
        dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs2[h_idx + 1u]);
        *a2 = hvx_q3_fold64(*a2, dl2, dh, w_sc, xc2[sb_idx]);
    }
}

static __attribute__((always_inline)) inline void hvx_q3_tail3_1x2(
    HVX_Vector *a0, HVX_Vector *a1,
    HVX_Vector p0, HVX_Vector hb0, HVX_Vector p1, HVX_Vector hb1, HVX_Vector p2, HVX_Vector hb2,
    HVX_Vector w_sc,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    uint32_t h_idx, uint32_t sb_idx, HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_zero
) {
    HVX_Vector w0, w1, w2, w3;
    hvx_q3_unpack4(p0, hb0, v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    HVX_Vector d0 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt0[0], xt0[1], xt0[2], xt0[3]);
    HVX_Vector d1 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt1[0], xt1[1], xt1[2], xt1[3]);

    hvx_q3_unpack4(p1, hb1, v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    HVX_Vector dl0 = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt0[4], xt0[5], xt0[6], xt0[7]), d0);
    dl0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl0, dl0), xs0[h_idx]);
    HVX_Vector dl1 = hvx_deal_add_w(hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt1[4], xt1[5], xt1[6], xt1[7]), d1);
    dl1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl1, dl1), xs1[h_idx]);

    hvx_q3_unpack4(p2, hb2, v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    {
        HVX_Vector dh = hvx_deal_add_w(v_zero, hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt0[8], xt0[9], xt0[10], xt0[11]));
        dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs0[h_idx + 1u]);
        *a0 = hvx_q3_fold64(*a0, dl0, dh, w_sc, xc0[sb_idx]);
    }
    {
        HVX_Vector dh = hvx_deal_add_w(v_zero, hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt1[8], xt1[9], xt1[10], xt1[11]));
        dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs1[h_idx + 1u]);
        *a1 = hvx_q3_fold64(*a1, dl1, dh, w_sc, xc1[sb_idx]);
    }
}

// Single-token Q3_G32 row dot reading from VTCM batched buffer xb_q3_vtcm[t] (for batch % 4 == 1 tail).
static __attribute__((always_inline)) inline HVX_Vector hvx_q3_dot16_vtcm(
    HVX_Vector p, HVX_Vector hi_b, const HVX_Vector * __restrict xb4,
    HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_zero
) {
    return hvx_q3_dot16(p, hi_b, xb4[0], xb4[1], xb4[2], xb4[3], v_03, v_04, v_zero);
}

// ============================================================================
// 2-Row-Paired Quarter-at-a-Time Q3_G32 Batched Helpers (2x2, 2x3, 2x4)
// Shares every VTCM activation load across BOTH rows -> 2x fewer loads + dual vrmpy/cycle!
// Bit-for-bit identical hvx_q3_fold64 + hvx_reduce*_qf32_store to single-row GEMV.
// ============================================================================
static __attribute__((always_inline)) inline void hvx_q3_dot16_2x4(
    HVX_Vector p_r0, HVX_Vector hb_r0,
    HVX_Vector p_r1, HVX_Vector hb_r1,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xt1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xt3,
    HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_zero,
    HVX_Vector *d00, HVX_Vector *d01, HVX_Vector *d02, HVX_Vector *d03,
    HVX_Vector *d10, HVX_Vector *d11, HVX_Vector *d12, HVX_Vector *d13
) {
    HVX_Vector w0, w1, x;
    {
        HVX_Vector h0_1 = Q6_Vb_vadd_VbVb(hb_r0, hb_r0);
        HVX_Vector h1_1 = Q6_Vb_vadd_VbVb(hb_r1, hb_r1);
        w0 = Q6_V_vor_VV(Q6_V_vand_VV(p_r0, v_03), Q6_V_vand_VV(Q6_Vb_vadd_VbVb(h0_1, h0_1), v_04));
        w1 = Q6_V_vor_VV(Q6_V_vand_VV(p_r1, v_03), Q6_V_vand_VV(Q6_Vb_vadd_VbVb(h1_1, h1_1), v_04));
        x = xt0[0]; *d00 = Q6_Vw_vrmpy_VubVb(w0, x); *d10 = Q6_Vw_vrmpy_VubVb(w1, x);
        x = xt1[0]; *d01 = Q6_Vw_vrmpy_VubVb(w0, x); *d11 = Q6_Vw_vrmpy_VubVb(w1, x);
        x = xt2[0]; *d02 = Q6_Vw_vrmpy_VubVb(w0, x); *d12 = Q6_Vw_vrmpy_VubVb(w1, x);
        x = xt3[0]; *d03 = Q6_Vw_vrmpy_VubVb(w0, x); *d13 = Q6_Vw_vrmpy_VubVb(w1, x);
        w0 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p_r0, 2), v_03), Q6_V_vand_VV(h0_1, v_04));
        w1 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p_r1, 2), v_03), Q6_V_vand_VV(h1_1, v_04));
        x = xt0[1]; *d00 = Q6_Vw_vrmpyacc_VwVubVb(*d00, w0, x); *d10 = Q6_Vw_vrmpyacc_VwVubVb(*d10, w1, x);
        x = xt1[1]; *d01 = Q6_Vw_vrmpyacc_VwVubVb(*d01, w0, x); *d11 = Q6_Vw_vrmpyacc_VwVubVb(*d11, w1, x);
        x = xt2[1]; *d02 = Q6_Vw_vrmpyacc_VwVubVb(*d02, w0, x); *d12 = Q6_Vw_vrmpyacc_VwVubVb(*d12, w1, x);
        x = xt3[1]; *d03 = Q6_Vw_vrmpyacc_VwVubVb(*d03, w0, x); *d13 = Q6_Vw_vrmpyacc_VwVubVb(*d13, w1, x);
    }
    w0 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p_r0, 4), v_03), Q6_V_vand_VV(hb_r0, v_04));
    w1 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p_r1, 4), v_03), Q6_V_vand_VV(hb_r1, v_04));
    x = xt0[2]; *d00 = Q6_Vw_vrmpyacc_VwVubVb(*d00, w0, x); *d10 = Q6_Vw_vrmpyacc_VwVubVb(*d10, w1, x);
    x = xt1[2]; *d01 = Q6_Vw_vrmpyacc_VwVubVb(*d01, w0, x); *d11 = Q6_Vw_vrmpyacc_VwVubVb(*d11, w1, x);
    x = xt2[2]; *d02 = Q6_Vw_vrmpyacc_VwVubVb(*d02, w0, x); *d12 = Q6_Vw_vrmpyacc_VwVubVb(*d12, w1, x);
    x = xt3[2]; *d03 = Q6_Vw_vrmpyacc_VwVubVb(*d03, w0, x); *d13 = Q6_Vw_vrmpyacc_VwVubVb(*d13, w1, x);
    w0 = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(p_r0, 6), Q6_V_vand_VV(Q6_Vub_vavg_VubVub(hb_r0, v_zero), v_04));
    w1 = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(p_r1, 6), Q6_V_vand_VV(Q6_Vub_vavg_VubVub(hb_r1, v_zero), v_04));
    x = xt0[3]; *d00 = Q6_Vw_vrmpyacc_VwVubVb(*d00, w0, x); *d10 = Q6_Vw_vrmpyacc_VwVubVb(*d10, w1, x);
    x = xt1[3]; *d01 = Q6_Vw_vrmpyacc_VwVubVb(*d01, w0, x); *d11 = Q6_Vw_vrmpyacc_VwVubVb(*d11, w1, x);
    x = xt2[3]; *d02 = Q6_Vw_vrmpyacc_VwVubVb(*d02, w0, x); *d12 = Q6_Vw_vrmpyacc_VwVubVb(*d12, w1, x);
    x = xt3[3]; *d03 = Q6_Vw_vrmpyacc_VwVubVb(*d03, w0, x); *d13 = Q6_Vw_vrmpyacc_VwVubVb(*d13, w1, x);
}

static __attribute__((always_inline)) inline void hvx_q3_dot16_2x3(
    HVX_Vector p_r0, HVX_Vector hb_r0,
    HVX_Vector p_r1, HVX_Vector hb_r1,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xt1,
    const HVX_Vector * __restrict xt2,
    HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_zero,
    HVX_Vector *d00, HVX_Vector *d01, HVX_Vector *d02,
    HVX_Vector *d10, HVX_Vector *d11, HVX_Vector *d12
) {
    HVX_Vector w0, w1, x;
    {
        HVX_Vector h0_1 = Q6_Vb_vadd_VbVb(hb_r0, hb_r0);
        HVX_Vector h1_1 = Q6_Vb_vadd_VbVb(hb_r1, hb_r1);
        w0 = Q6_V_vor_VV(Q6_V_vand_VV(p_r0, v_03), Q6_V_vand_VV(Q6_Vb_vadd_VbVb(h0_1, h0_1), v_04));
        w1 = Q6_V_vor_VV(Q6_V_vand_VV(p_r1, v_03), Q6_V_vand_VV(Q6_Vb_vadd_VbVb(h1_1, h1_1), v_04));
        x = xt0[0]; *d00 = Q6_Vw_vrmpy_VubVb(w0, x); *d10 = Q6_Vw_vrmpy_VubVb(w1, x);
        x = xt1[0]; *d01 = Q6_Vw_vrmpy_VubVb(w0, x); *d11 = Q6_Vw_vrmpy_VubVb(w1, x);
        x = xt2[0]; *d02 = Q6_Vw_vrmpy_VubVb(w0, x); *d12 = Q6_Vw_vrmpy_VubVb(w1, x);
        w0 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p_r0, 2), v_03), Q6_V_vand_VV(h0_1, v_04));
        w1 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p_r1, 2), v_03), Q6_V_vand_VV(h1_1, v_04));
        x = xt0[1]; *d00 = Q6_Vw_vrmpyacc_VwVubVb(*d00, w0, x); *d10 = Q6_Vw_vrmpyacc_VwVubVb(*d10, w1, x);
        x = xt1[1]; *d01 = Q6_Vw_vrmpyacc_VwVubVb(*d01, w0, x); *d11 = Q6_Vw_vrmpyacc_VwVubVb(*d11, w1, x);
        x = xt2[1]; *d02 = Q6_Vw_vrmpyacc_VwVubVb(*d02, w0, x); *d12 = Q6_Vw_vrmpyacc_VwVubVb(*d12, w1, x);
    }
    w0 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p_r0, 4), v_03), Q6_V_vand_VV(hb_r0, v_04));
    w1 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p_r1, 4), v_03), Q6_V_vand_VV(hb_r1, v_04));
    x = xt0[2]; *d00 = Q6_Vw_vrmpyacc_VwVubVb(*d00, w0, x); *d10 = Q6_Vw_vrmpyacc_VwVubVb(*d10, w1, x);
    x = xt1[2]; *d01 = Q6_Vw_vrmpyacc_VwVubVb(*d01, w0, x); *d11 = Q6_Vw_vrmpyacc_VwVubVb(*d11, w1, x);
    x = xt2[2]; *d02 = Q6_Vw_vrmpyacc_VwVubVb(*d02, w0, x); *d12 = Q6_Vw_vrmpyacc_VwVubVb(*d12, w1, x);
    w0 = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(p_r0, 6), Q6_V_vand_VV(Q6_Vub_vavg_VubVub(hb_r0, v_zero), v_04));
    w1 = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(p_r1, 6), Q6_V_vand_VV(Q6_Vub_vavg_VubVub(hb_r1, v_zero), v_04));
    x = xt0[3]; *d00 = Q6_Vw_vrmpyacc_VwVubVb(*d00, w0, x); *d10 = Q6_Vw_vrmpyacc_VwVubVb(*d10, w1, x);
    x = xt1[3]; *d01 = Q6_Vw_vrmpyacc_VwVubVb(*d01, w0, x); *d11 = Q6_Vw_vrmpyacc_VwVubVb(*d11, w1, x);
    x = xt2[3]; *d02 = Q6_Vw_vrmpyacc_VwVubVb(*d02, w0, x); *d12 = Q6_Vw_vrmpyacc_VwVubVb(*d12, w1, x);
}

static __attribute__((always_inline)) inline void hvx_q3_dot16_2x2(
    HVX_Vector p_r0, HVX_Vector hb_r0,
    HVX_Vector p_r1, HVX_Vector hb_r1,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xt1,
    HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_zero,
    HVX_Vector *d00, HVX_Vector *d01,
    HVX_Vector *d10, HVX_Vector *d11
) {
    HVX_Vector w0, w1, x;
    {
        HVX_Vector h0_1 = Q6_Vb_vadd_VbVb(hb_r0, hb_r0);
        HVX_Vector h1_1 = Q6_Vb_vadd_VbVb(hb_r1, hb_r1);
        w0 = Q6_V_vor_VV(Q6_V_vand_VV(p_r0, v_03), Q6_V_vand_VV(Q6_Vb_vadd_VbVb(h0_1, h0_1), v_04));
        w1 = Q6_V_vor_VV(Q6_V_vand_VV(p_r1, v_03), Q6_V_vand_VV(Q6_Vb_vadd_VbVb(h1_1, h1_1), v_04));
        x = xt0[0]; *d00 = Q6_Vw_vrmpy_VubVb(w0, x); *d10 = Q6_Vw_vrmpy_VubVb(w1, x);
        x = xt1[0]; *d01 = Q6_Vw_vrmpy_VubVb(w0, x); *d11 = Q6_Vw_vrmpy_VubVb(w1, x);
        w0 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p_r0, 2), v_03), Q6_V_vand_VV(h0_1, v_04));
        w1 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p_r1, 2), v_03), Q6_V_vand_VV(h1_1, v_04));
        x = xt0[1]; *d00 = Q6_Vw_vrmpyacc_VwVubVb(*d00, w0, x); *d10 = Q6_Vw_vrmpyacc_VwVubVb(*d10, w1, x);
        x = xt1[1]; *d01 = Q6_Vw_vrmpyacc_VwVubVb(*d01, w0, x); *d11 = Q6_Vw_vrmpyacc_VwVubVb(*d11, w1, x);
    }
    w0 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p_r0, 4), v_03), Q6_V_vand_VV(hb_r0, v_04));
    w1 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p_r1, 4), v_03), Q6_V_vand_VV(hb_r1, v_04));
    x = xt0[2]; *d00 = Q6_Vw_vrmpyacc_VwVubVb(*d00, w0, x); *d10 = Q6_Vw_vrmpyacc_VwVubVb(*d10, w1, x);
    x = xt1[2]; *d01 = Q6_Vw_vrmpyacc_VwVubVb(*d01, w0, x); *d11 = Q6_Vw_vrmpyacc_VwVubVb(*d11, w1, x);
    w0 = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(p_r0, 6), Q6_V_vand_VV(Q6_Vub_vavg_VubVub(hb_r0, v_zero), v_04));
    w1 = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(p_r1, 6), Q6_V_vand_VV(Q6_Vub_vavg_VubVub(hb_r1, v_zero), v_04));
    x = xt0[3]; *d00 = Q6_Vw_vrmpyacc_VwVubVb(*d00, w0, x); *d10 = Q6_Vw_vrmpyacc_VwVubVb(*d10, w1, x);
    x = xt1[3]; *d01 = Q6_Vw_vrmpyacc_VwVubVb(*d01, w0, x); *d11 = Q6_Vw_vrmpyacc_VwVubVb(*d11, w1, x);
}

static __attribute__((always_inline)) inline void hvx_q3_half0_2x4(
    const HVX_Vector * __restrict qv0, const HVX_Vector * __restrict qv1,
    HVX_Vector hb0_0, HVX_Vector hb0_1, HVX_Vector hb1_0, HVX_Vector hb1_1,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2,
    const HVX_Vector * __restrict xt3, const HVX_Vector * __restrict xs3,
    uint32_t h_idx, HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_zero,
    HVX_Vector *dl00, HVX_Vector *dl01, HVX_Vector *dl02, HVX_Vector *dl03,
    HVX_Vector *dl10, HVX_Vector *dl11, HVX_Vector *dl12, HVX_Vector *dl13
) {
    HVX_Vector d00, d01, d02, d03, d10, d11, d12, d13;
    HVX_Vector e00, e01, e02, e03, e10, e11, e12, e13, s;
    hvx_q3_dot16_2x4(qv0[0], hb0_0, qv1[0], hb1_0, xt0 + 0u, xt1 + 0u, xt2 + 0u, xt3 + 0u, v_03, v_04, v_zero, &d00,&d01,&d02,&d03, &d10,&d11,&d12,&d13);
    hvx_q3_dot16_2x4(qv0[1], hb0_1, qv1[1], hb1_1, xt0 + 4u, xt1 + 4u, xt2 + 4u, xt3 + 4u, v_03, v_04, v_zero, &e00,&e01,&e02,&e03, &e10,&e11,&e12,&e13);
    s = xs0[h_idx]; *dl00 = hvx_deal_add_w(e00, d00); *dl00 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(*dl00, *dl00), s);
                    *dl10 = hvx_deal_add_w(e10, d10); *dl10 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(*dl10, *dl10), s);
    s = xs1[h_idx]; *dl01 = hvx_deal_add_w(e01, d01); *dl01 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(*dl01, *dl01), s);
                    *dl11 = hvx_deal_add_w(e11, d11); *dl11 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(*dl11, *dl11), s);
    s = xs2[h_idx]; *dl02 = hvx_deal_add_w(e02, d02); *dl02 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(*dl02, *dl02), s);
                    *dl12 = hvx_deal_add_w(e12, d12); *dl12 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(*dl12, *dl12), s);
    s = xs3[h_idx]; *dl03 = hvx_deal_add_w(e03, d03); *dl03 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(*dl03, *dl03), s);
                    *dl13 = hvx_deal_add_w(e13, d13); *dl13 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(*dl13, *dl13), s);
}

static __attribute__((always_inline)) inline void hvx_q3_half1_fold_2x4(
    HVX_Vector *a00, HVX_Vector *a01, HVX_Vector *a02, HVX_Vector *a03,
    HVX_Vector *a10, HVX_Vector *a11, HVX_Vector *a12, HVX_Vector *a13,
    HVX_Vector dl00, HVX_Vector dl01, HVX_Vector dl02, HVX_Vector dl03,
    HVX_Vector dl10, HVX_Vector dl11, HVX_Vector dl12, HVX_Vector dl13,
    const HVX_Vector * __restrict qv0, const HVX_Vector * __restrict qv1,
    HVX_Vector hb0_2, HVX_Vector hb0_3, HVX_Vector hb1_2, HVX_Vector hb1_3,
    const uint16_t * __restrict s0_p, const uint16_t * __restrict s1_p, uint32_t sc_aligned,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    const HVX_Vector * __restrict xt3, const HVX_Vector * __restrict xs3, const HVX_Vector * __restrict xc3,
    uint32_t h_idx, uint32_t sb_idx, HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_zero
) {
    HVX_Vector d00, d01, d02, d03, d10, d11, d12, d13;
    HVX_Vector e00, e01, e02, e03, e10, e11, e12, e13, s, xc;
    hvx_q3_dot16_2x4(qv0[2], hb0_2, qv1[2], hb1_2, xt0 +  8u, xt1 +  8u, xt2 +  8u, xt3 +  8u, v_03, v_04, v_zero, &d00,&d01,&d02,&d03, &d10,&d11,&d12,&d13);
    hvx_q3_dot16_2x4(qv0[3], hb0_3, qv1[3], hb1_3, xt0 + 12u, xt1 + 12u, xt2 + 12u, xt3 + 12u, v_03, v_04, v_zero, &e00,&e01,&e02,&e03, &e10,&e11,&e12,&e13);
    HVX_Vector ws0 = sc_aligned ? *(const HVX_Vector *)s0_p : hvx_load_unaligned(s0_p);
    HVX_Vector ws1 = sc_aligned ? *(const HVX_Vector *)s1_p : hvx_load_unaligned(s1_p);
    s = xs0[h_idx + 1u]; xc = xc0[sb_idx];
    { HVX_Vector dh0 = hvx_deal_add_w(e00, d00); dh0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh0, dh0), s); *a00 = hvx_q3_fold64(*a00, dl00, dh0, ws0, xc);
      HVX_Vector dh1 = hvx_deal_add_w(e10, d10); dh1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh1, dh1), s); *a10 = hvx_q3_fold64(*a10, dl10, dh1, ws1, xc); }
    s = xs1[h_idx + 1u]; xc = xc1[sb_idx];
    { HVX_Vector dh0 = hvx_deal_add_w(e01, d01); dh0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh0, dh0), s); *a01 = hvx_q3_fold64(*a01, dl01, dh0, ws0, xc);
      HVX_Vector dh1 = hvx_deal_add_w(e11, d11); dh1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh1, dh1), s); *a11 = hvx_q3_fold64(*a11, dl11, dh1, ws1, xc); }
    s = xs2[h_idx + 1u]; xc = xc2[sb_idx];
    { HVX_Vector dh0 = hvx_deal_add_w(e02, d02); dh0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh0, dh0), s); *a02 = hvx_q3_fold64(*a02, dl02, dh0, ws0, xc);
      HVX_Vector dh1 = hvx_deal_add_w(e12, d12); dh1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh1, dh1), s); *a12 = hvx_q3_fold64(*a12, dl12, dh1, ws1, xc); }
    s = xs3[h_idx + 1u]; xc = xc3[sb_idx];
    { HVX_Vector dh0 = hvx_deal_add_w(e03, d03); dh0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh0, dh0), s); *a03 = hvx_q3_fold64(*a03, dl03, dh0, ws0, xc);
      HVX_Vector dh1 = hvx_deal_add_w(e13, d13); dh1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh1, dh1), s); *a13 = hvx_q3_fold64(*a13, dl13, dh1, ws1, xc); }
}

static __attribute__((always_inline)) inline void hvx_q3_half0_2x3(
    const HVX_Vector * __restrict qv0, const HVX_Vector * __restrict qv1,
    HVX_Vector hb0_0, HVX_Vector hb0_1, HVX_Vector hb1_0, HVX_Vector hb1_1,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2,
    uint32_t h_idx, HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_zero,
    HVX_Vector *dl00, HVX_Vector *dl01, HVX_Vector *dl02,
    HVX_Vector *dl10, HVX_Vector *dl11, HVX_Vector *dl12
) {
    HVX_Vector d00, d01, d02, d10, d11, d12;
    HVX_Vector e00, e01, e02, e10, e11, e12, s;
    hvx_q3_dot16_2x3(qv0[0], hb0_0, qv1[0], hb1_0, xt0 + 0u, xt1 + 0u, xt2 + 0u, v_03, v_04, v_zero, &d00,&d01,&d02, &d10,&d11,&d12);
    hvx_q3_dot16_2x3(qv0[1], hb0_1, qv1[1], hb1_1, xt0 + 4u, xt1 + 4u, xt2 + 4u, v_03, v_04, v_zero, &e00,&e01,&e02, &e10,&e11,&e12);
    s = xs0[h_idx]; *dl00 = hvx_deal_add_w(e00, d00); *dl00 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(*dl00, *dl00), s);
                    *dl10 = hvx_deal_add_w(e10, d10); *dl10 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(*dl10, *dl10), s);
    s = xs1[h_idx]; *dl01 = hvx_deal_add_w(e01, d01); *dl01 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(*dl01, *dl01), s);
                    *dl11 = hvx_deal_add_w(e11, d11); *dl11 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(*dl11, *dl11), s);
    s = xs2[h_idx]; *dl02 = hvx_deal_add_w(e02, d02); *dl02 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(*dl02, *dl02), s);
                    *dl12 = hvx_deal_add_w(e12, d12); *dl12 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(*dl12, *dl12), s);
}

static __attribute__((always_inline)) inline void hvx_q3_half1_fold_2x3(
    HVX_Vector *a00, HVX_Vector *a01, HVX_Vector *a02,
    HVX_Vector *a10, HVX_Vector *a11, HVX_Vector *a12,
    HVX_Vector dl00, HVX_Vector dl01, HVX_Vector dl02,
    HVX_Vector dl10, HVX_Vector dl11, HVX_Vector dl12,
    const HVX_Vector * __restrict qv0, const HVX_Vector * __restrict qv1,
    HVX_Vector hb0_2, HVX_Vector hb0_3, HVX_Vector hb1_2, HVX_Vector hb1_3,
    const uint16_t * __restrict s0_p, const uint16_t * __restrict s1_p, uint32_t sc_aligned,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    uint32_t h_idx, uint32_t sb_idx, HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_zero
) {
    HVX_Vector d00, d01, d02, d10, d11, d12;
    HVX_Vector e00, e01, e02, e10, e11, e12, s, xc;
    hvx_q3_dot16_2x3(qv0[2], hb0_2, qv1[2], hb1_2, xt0 +  8u, xt1 +  8u, xt2 +  8u, v_03, v_04, v_zero, &d00,&d01,&d02, &d10,&d11,&d12);
    hvx_q3_dot16_2x3(qv0[3], hb0_3, qv1[3], hb1_3, xt0 + 12u, xt1 + 12u, xt2 + 12u, v_03, v_04, v_zero, &e00,&e01,&e02, &e10,&e11,&e12);
    HVX_Vector ws0 = sc_aligned ? *(const HVX_Vector *)s0_p : hvx_load_unaligned(s0_p);
    HVX_Vector ws1 = sc_aligned ? *(const HVX_Vector *)s1_p : hvx_load_unaligned(s1_p);
    s = xs0[h_idx + 1u]; xc = xc0[sb_idx];
    { HVX_Vector dh0 = hvx_deal_add_w(e00, d00); dh0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh0, dh0), s); *a00 = hvx_q3_fold64(*a00, dl00, dh0, ws0, xc);
      HVX_Vector dh1 = hvx_deal_add_w(e10, d10); dh1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh1, dh1), s); *a10 = hvx_q3_fold64(*a10, dl10, dh1, ws1, xc); }
    s = xs1[h_idx + 1u]; xc = xc1[sb_idx];
    { HVX_Vector dh0 = hvx_deal_add_w(e01, d01); dh0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh0, dh0), s); *a01 = hvx_q3_fold64(*a01, dl01, dh0, ws0, xc);
      HVX_Vector dh1 = hvx_deal_add_w(e11, d11); dh1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh1, dh1), s); *a11 = hvx_q3_fold64(*a11, dl11, dh1, ws1, xc); }
    s = xs2[h_idx + 1u]; xc = xc2[sb_idx];
    { HVX_Vector dh0 = hvx_deal_add_w(e02, d02); dh0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh0, dh0), s); *a02 = hvx_q3_fold64(*a02, dl02, dh0, ws0, xc);
      HVX_Vector dh1 = hvx_deal_add_w(e12, d12); dh1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh1, dh1), s); *a12 = hvx_q3_fold64(*a12, dl12, dh1, ws1, xc); }
}

static __attribute__((always_inline)) inline void hvx_q3_half0_2x2(
    const HVX_Vector * __restrict qv0, const HVX_Vector * __restrict qv1,
    HVX_Vector hb0_0, HVX_Vector hb0_1, HVX_Vector hb1_0, HVX_Vector hb1_1,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1,
    uint32_t h_idx, HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_zero,
    HVX_Vector *dl00, HVX_Vector *dl01, HVX_Vector *dl10, HVX_Vector *dl11
) {
    HVX_Vector d00, d01, d10, d11, e00, e01, e10, e11, s;
    hvx_q3_dot16_2x2(qv0[0], hb0_0, qv1[0], hb1_0, xt0 + 0u, xt1 + 0u, v_03, v_04, v_zero, &d00,&d01, &d10,&d11);
    hvx_q3_dot16_2x2(qv0[1], hb0_1, qv1[1], hb1_1, xt0 + 4u, xt1 + 4u, v_03, v_04, v_zero, &e00,&e01, &e10,&e11);
    s = xs0[h_idx]; *dl00 = hvx_deal_add_w(e00, d00); *dl00 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(*dl00, *dl00), s);
                    *dl10 = hvx_deal_add_w(e10, d10); *dl10 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(*dl10, *dl10), s);
    s = xs1[h_idx]; *dl01 = hvx_deal_add_w(e01, d01); *dl01 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(*dl01, *dl01), s);
                    *dl11 = hvx_deal_add_w(e11, d11); *dl11 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(*dl11, *dl11), s);
}

static __attribute__((always_inline)) inline void hvx_q3_half1_fold_2x2(
    HVX_Vector *a00, HVX_Vector *a01, HVX_Vector *a10, HVX_Vector *a11,
    HVX_Vector dl00, HVX_Vector dl01, HVX_Vector dl10, HVX_Vector dl11,
    const HVX_Vector * __restrict qv0, const HVX_Vector * __restrict qv1,
    HVX_Vector hb0_2, HVX_Vector hb0_3, HVX_Vector hb1_2, HVX_Vector hb1_3,
    const uint16_t * __restrict s0_p, const uint16_t * __restrict s1_p, uint32_t sc_aligned,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    uint32_t h_idx, uint32_t sb_idx, HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_zero
) {
    HVX_Vector d00, d01, d10, d11, e00, e01, e10, e11, s, xc;
    hvx_q3_dot16_2x2(qv0[2], hb0_2, qv1[2], hb1_2, xt0 +  8u, xt1 +  8u, v_03, v_04, v_zero, &d00,&d01, &d10,&d11);
    hvx_q3_dot16_2x2(qv0[3], hb0_3, qv1[3], hb1_3, xt0 + 12u, xt1 + 12u, v_03, v_04, v_zero, &e00,&e01, &e10,&e11);
    HVX_Vector ws0 = sc_aligned ? *(const HVX_Vector *)s0_p : hvx_load_unaligned(s0_p);
    HVX_Vector ws1 = sc_aligned ? *(const HVX_Vector *)s1_p : hvx_load_unaligned(s1_p);
    s = xs0[h_idx + 1u]; xc = xc0[sb_idx];
    { HVX_Vector dh0 = hvx_deal_add_w(e00, d00); dh0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh0, dh0), s); *a00 = hvx_q3_fold64(*a00, dl00, dh0, ws0, xc);
      HVX_Vector dh1 = hvx_deal_add_w(e10, d10); dh1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh1, dh1), s); *a10 = hvx_q3_fold64(*a10, dl10, dh1, ws1, xc); }
    s = xs1[h_idx + 1u]; xc = xc1[sb_idx];
    { HVX_Vector dh0 = hvx_deal_add_w(e01, d01); dh0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh0, dh0), s); *a01 = hvx_q3_fold64(*a01, dl01, dh0, ws0, xc);
      HVX_Vector dh1 = hvx_deal_add_w(e11, d11); dh1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh1, dh1), s); *a11 = hvx_q3_fold64(*a11, dl11, dh1, ws1, xc); }
}

static __attribute__((always_inline)) inline void hvx_q3_tail1_2x4(
    HVX_Vector *a00, HVX_Vector *a01, HVX_Vector *a02, HVX_Vector *a03,
    HVX_Vector *a10, HVX_Vector *a11, HVX_Vector *a12, HVX_Vector *a13,
    HVX_Vector p0, HVX_Vector hb0, HVX_Vector p1, HVX_Vector hb1, HVX_Vector ws0, HVX_Vector ws1,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    const HVX_Vector * __restrict xt3, const HVX_Vector * __restrict xs3, const HVX_Vector * __restrict xc3,
    uint32_t h_idx, uint32_t sb_idx, HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_zero
) {
    HVX_Vector d00, d01, d02, d03, d10, d11, d12, d13, s, xc;
    hvx_q3_dot16_2x4(p0, hb0, p1, hb1, xt0, xt1, xt2, xt3, v_03, v_04, v_zero, &d00,&d01,&d02,&d03, &d10,&d11,&d12,&d13);
    s = xs0[h_idx]; xc = xc0[sb_idx];
    { HVX_Vector dl0 = hvx_deal_add_w(v_zero, d00); dl0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl0, dl0), s); *a00 = hvx_q3_fold64(*a00, dl0, v_zero, ws0, xc);
      HVX_Vector dl1 = hvx_deal_add_w(v_zero, d10); dl1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl1, dl1), s); *a10 = hvx_q3_fold64(*a10, dl1, v_zero, ws1, xc); }
    s = xs1[h_idx]; xc = xc1[sb_idx];
    { HVX_Vector dl0 = hvx_deal_add_w(v_zero, d01); dl0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl0, dl0), s); *a01 = hvx_q3_fold64(*a01, dl0, v_zero, ws0, xc);
      HVX_Vector dl1 = hvx_deal_add_w(v_zero, d11); dl1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl1, dl1), s); *a11 = hvx_q3_fold64(*a11, dl1, v_zero, ws1, xc); }
    s = xs2[h_idx]; xc = xc2[sb_idx];
    { HVX_Vector dl0 = hvx_deal_add_w(v_zero, d02); dl0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl0, dl0), s); *a02 = hvx_q3_fold64(*a02, dl0, v_zero, ws0, xc);
      HVX_Vector dl1 = hvx_deal_add_w(v_zero, d12); dl1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl1, dl1), s); *a12 = hvx_q3_fold64(*a12, dl1, v_zero, ws1, xc); }
    s = xs3[h_idx]; xc = xc3[sb_idx];
    { HVX_Vector dl0 = hvx_deal_add_w(v_zero, d03); dl0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl0, dl0), s); *a03 = hvx_q3_fold64(*a03, dl0, v_zero, ws0, xc);
      HVX_Vector dl1 = hvx_deal_add_w(v_zero, d13); dl1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl1, dl1), s); *a13 = hvx_q3_fold64(*a13, dl1, v_zero, ws1, xc); }
}

static __attribute__((always_inline)) inline void hvx_q3_tail1_2x3(
    HVX_Vector *a00, HVX_Vector *a01, HVX_Vector *a02,
    HVX_Vector *a10, HVX_Vector *a11, HVX_Vector *a12,
    HVX_Vector p0, HVX_Vector hb0, HVX_Vector p1, HVX_Vector hb1, HVX_Vector ws0, HVX_Vector ws1,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    uint32_t h_idx, uint32_t sb_idx, HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_zero
) {
    HVX_Vector d00, d01, d02, d10, d11, d12, s, xc;
    hvx_q3_dot16_2x3(p0, hb0, p1, hb1, xt0, xt1, xt2, v_03, v_04, v_zero, &d00,&d01,&d02, &d10,&d11,&d12);
    s = xs0[h_idx]; xc = xc0[sb_idx];
    { HVX_Vector dl0 = hvx_deal_add_w(v_zero, d00); dl0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl0, dl0), s); *a00 = hvx_q3_fold64(*a00, dl0, v_zero, ws0, xc);
      HVX_Vector dl1 = hvx_deal_add_w(v_zero, d10); dl1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl1, dl1), s); *a10 = hvx_q3_fold64(*a10, dl1, v_zero, ws1, xc); }
    s = xs1[h_idx]; xc = xc1[sb_idx];
    { HVX_Vector dl0 = hvx_deal_add_w(v_zero, d01); dl0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl0, dl0), s); *a01 = hvx_q3_fold64(*a01, dl0, v_zero, ws0, xc);
      HVX_Vector dl1 = hvx_deal_add_w(v_zero, d11); dl1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl1, dl1), s); *a11 = hvx_q3_fold64(*a11, dl1, v_zero, ws1, xc); }
    s = xs2[h_idx]; xc = xc2[sb_idx];
    { HVX_Vector dl0 = hvx_deal_add_w(v_zero, d02); dl0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl0, dl0), s); *a02 = hvx_q3_fold64(*a02, dl0, v_zero, ws0, xc);
      HVX_Vector dl1 = hvx_deal_add_w(v_zero, d12); dl1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl1, dl1), s); *a12 = hvx_q3_fold64(*a12, dl1, v_zero, ws1, xc); }
}

static __attribute__((always_inline)) inline void hvx_q3_tail1_2x2(
    HVX_Vector *a00, HVX_Vector *a01,
    HVX_Vector *a10, HVX_Vector *a11,
    HVX_Vector p0, HVX_Vector hb0, HVX_Vector p1, HVX_Vector hb1, HVX_Vector ws0, HVX_Vector ws1,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    uint32_t h_idx, uint32_t sb_idx, HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_zero
) {
    HVX_Vector d00, d01, d10, d11, s, xc;
    hvx_q3_dot16_2x2(p0, hb0, p1, hb1, xt0, xt1, v_03, v_04, v_zero, &d00,&d01, &d10,&d11);
    s = xs0[h_idx]; xc = xc0[sb_idx];
    { HVX_Vector dl0 = hvx_deal_add_w(v_zero, d00); dl0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl0, dl0), s); *a00 = hvx_q3_fold64(*a00, dl0, v_zero, ws0, xc);
      HVX_Vector dl1 = hvx_deal_add_w(v_zero, d10); dl1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl1, dl1), s); *a10 = hvx_q3_fold64(*a10, dl1, v_zero, ws1, xc); }
    s = xs1[h_idx]; xc = xc1[sb_idx];
    { HVX_Vector dl0 = hvx_deal_add_w(v_zero, d01); dl0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl0, dl0), s); *a01 = hvx_q3_fold64(*a01, dl0, v_zero, ws0, xc);
      HVX_Vector dl1 = hvx_deal_add_w(v_zero, d11); dl1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl1, dl1), s); *a11 = hvx_q3_fold64(*a11, dl1, v_zero, ws1, xc); }
}

static __attribute__((always_inline)) inline void hvx_q3_tail2_2x4(
    HVX_Vector *a00, HVX_Vector *a01, HVX_Vector *a02, HVX_Vector *a03,
    HVX_Vector *a10, HVX_Vector *a11, HVX_Vector *a12, HVX_Vector *a13,
    HVX_Vector p0_0, HVX_Vector hb0_0, HVX_Vector p0_1, HVX_Vector hb0_1,
    HVX_Vector p1_0, HVX_Vector hb1_0, HVX_Vector p1_1, HVX_Vector hb1_1,
    HVX_Vector ws0, HVX_Vector ws1,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    const HVX_Vector * __restrict xt3, const HVX_Vector * __restrict xs3, const HVX_Vector * __restrict xc3,
    uint32_t h_idx, uint32_t sb_idx, HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_zero
) {
    HVX_Vector d00, d01, d02, d03, d10, d11, d12, d13;
    HVX_Vector e00, e01, e02, e03, e10, e11, e12, e13, s, xc;
    hvx_q3_dot16_2x4(p0_0, hb0_0, p1_0, hb1_0, xt0 + 0u, xt1 + 0u, xt2 + 0u, xt3 + 0u, v_03, v_04, v_zero, &d00,&d01,&d02,&d03, &d10,&d11,&d12,&d13);
    hvx_q3_dot16_2x4(p0_1, hb0_1, p1_1, hb1_1, xt0 + 4u, xt1 + 4u, xt2 + 4u, xt3 + 4u, v_03, v_04, v_zero, &e00,&e01,&e02,&e03, &e10,&e11,&e12,&e13);
    s = xs0[h_idx]; xc = xc0[sb_idx];
    { HVX_Vector dl0 = hvx_deal_add_w(e00, d00); dl0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl0, dl0), s); *a00 = hvx_q3_fold64(*a00, dl0, v_zero, ws0, xc);
      HVX_Vector dl1 = hvx_deal_add_w(e10, d10); dl1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl1, dl1), s); *a10 = hvx_q3_fold64(*a10, dl1, v_zero, ws1, xc); }
    s = xs1[h_idx]; xc = xc1[sb_idx];
    { HVX_Vector dl0 = hvx_deal_add_w(e01, d01); dl0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl0, dl0), s); *a01 = hvx_q3_fold64(*a01, dl0, v_zero, ws0, xc);
      HVX_Vector dl1 = hvx_deal_add_w(e11, d11); dl1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl1, dl1), s); *a11 = hvx_q3_fold64(*a11, dl1, v_zero, ws1, xc); }
    s = xs2[h_idx]; xc = xc2[sb_idx];
    { HVX_Vector dl0 = hvx_deal_add_w(e02, d02); dl0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl0, dl0), s); *a02 = hvx_q3_fold64(*a02, dl0, v_zero, ws0, xc);
      HVX_Vector dl1 = hvx_deal_add_w(e12, d12); dl1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl1, dl1), s); *a12 = hvx_q3_fold64(*a12, dl1, v_zero, ws1, xc); }
    s = xs3[h_idx]; xc = xc3[sb_idx];
    { HVX_Vector dl0 = hvx_deal_add_w(e03, d03); dl0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl0, dl0), s); *a03 = hvx_q3_fold64(*a03, dl0, v_zero, ws0, xc);
      HVX_Vector dl1 = hvx_deal_add_w(e13, d13); dl1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl1, dl1), s); *a13 = hvx_q3_fold64(*a13, dl1, v_zero, ws1, xc); }
}

static __attribute__((always_inline)) inline void hvx_q3_tail2_2x3(
    HVX_Vector *a00, HVX_Vector *a01, HVX_Vector *a02,
    HVX_Vector *a10, HVX_Vector *a11, HVX_Vector *a12,
    HVX_Vector p0_0, HVX_Vector hb0_0, HVX_Vector p0_1, HVX_Vector hb0_1,
    HVX_Vector p1_0, HVX_Vector hb1_0, HVX_Vector p1_1, HVX_Vector hb1_1,
    HVX_Vector ws0, HVX_Vector ws1,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    uint32_t h_idx, uint32_t sb_idx, HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_zero
) {
    HVX_Vector d00, d01, d02, d10, d11, d12;
    HVX_Vector e00, e01, e02, e10, e11, e12, s, xc;
    hvx_q3_dot16_2x3(p0_0, hb0_0, p1_0, hb1_0, xt0 + 0u, xt1 + 0u, xt2 + 0u, v_03, v_04, v_zero, &d00,&d01,&d02, &d10,&d11,&d12);
    hvx_q3_dot16_2x3(p0_1, hb0_1, p1_1, hb1_1, xt0 + 4u, xt1 + 4u, xt2 + 4u, v_03, v_04, v_zero, &e00,&e01,&e02, &e10,&e11,&e12);
    s = xs0[h_idx]; xc = xc0[sb_idx];
    { HVX_Vector dl0 = hvx_deal_add_w(e00, d00); dl0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl0, dl0), s); *a00 = hvx_q3_fold64(*a00, dl0, v_zero, ws0, xc);
      HVX_Vector dl1 = hvx_deal_add_w(e10, d10); dl1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl1, dl1), s); *a10 = hvx_q3_fold64(*a10, dl1, v_zero, ws1, xc); }
    s = xs1[h_idx]; xc = xc1[sb_idx];
    { HVX_Vector dl0 = hvx_deal_add_w(e01, d01); dl0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl0, dl0), s); *a01 = hvx_q3_fold64(*a01, dl0, v_zero, ws0, xc);
      HVX_Vector dl1 = hvx_deal_add_w(e11, d11); dl1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl1, dl1), s); *a11 = hvx_q3_fold64(*a11, dl1, v_zero, ws1, xc); }
    s = xs2[h_idx]; xc = xc2[sb_idx];
    { HVX_Vector dl0 = hvx_deal_add_w(e02, d02); dl0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl0, dl0), s); *a02 = hvx_q3_fold64(*a02, dl0, v_zero, ws0, xc);
      HVX_Vector dl1 = hvx_deal_add_w(e12, d12); dl1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl1, dl1), s); *a12 = hvx_q3_fold64(*a12, dl1, v_zero, ws1, xc); }
}

static __attribute__((always_inline)) inline void hvx_q3_tail2_2x2(
    HVX_Vector *a00, HVX_Vector *a01,
    HVX_Vector *a10, HVX_Vector *a11,
    HVX_Vector p0_0, HVX_Vector hb0_0, HVX_Vector p0_1, HVX_Vector hb0_1,
    HVX_Vector p1_0, HVX_Vector hb1_0, HVX_Vector p1_1, HVX_Vector hb1_1,
    HVX_Vector ws0, HVX_Vector ws1,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    uint32_t h_idx, uint32_t sb_idx, HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_zero
) {
    HVX_Vector d00, d01, d10, d11, e00, e01, e10, e11, s, xc;
    hvx_q3_dot16_2x2(p0_0, hb0_0, p1_0, hb1_0, xt0 + 0u, xt1 + 0u, v_03, v_04, v_zero, &d00,&d01, &d10,&d11);
    hvx_q3_dot16_2x2(p0_1, hb0_1, p1_1, hb1_1, xt0 + 4u, xt1 + 4u, v_03, v_04, v_zero, &e00,&e01, &e10,&e11);
    s = xs0[h_idx]; xc = xc0[sb_idx];
    { HVX_Vector dl0 = hvx_deal_add_w(e00, d00); dl0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl0, dl0), s); *a00 = hvx_q3_fold64(*a00, dl0, v_zero, ws0, xc);
      HVX_Vector dl1 = hvx_deal_add_w(e10, d10); dl1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl1, dl1), s); *a10 = hvx_q3_fold64(*a10, dl1, v_zero, ws1, xc); }
    s = xs1[h_idx]; xc = xc1[sb_idx];
    { HVX_Vector dl0 = hvx_deal_add_w(e01, d01); dl0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl0, dl0), s); *a01 = hvx_q3_fold64(*a01, dl0, v_zero, ws0, xc);
      HVX_Vector dl1 = hvx_deal_add_w(e11, d11); dl1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl1, dl1), s); *a11 = hvx_q3_fold64(*a11, dl1, v_zero, ws1, xc); }
}

static __attribute__((always_inline)) inline void hvx_q3_tail3_2x4(
    HVX_Vector *a00, HVX_Vector *a01, HVX_Vector *a02, HVX_Vector *a03,
    HVX_Vector *a10, HVX_Vector *a11, HVX_Vector *a12, HVX_Vector *a13,
    const HVX_Vector * __restrict qv0, const HVX_Vector * __restrict qv1,
    HVX_Vector hb0_0, HVX_Vector hb0_1, HVX_Vector hb0_2,
    HVX_Vector hb1_0, HVX_Vector hb1_1, HVX_Vector hb1_2,
    HVX_Vector ws0, HVX_Vector ws1,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    const HVX_Vector * __restrict xt3, const HVX_Vector * __restrict xs3, const HVX_Vector * __restrict xc3,
    uint32_t h_idx, uint32_t sb_idx, HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_zero
) {
    HVX_Vector d00, d01, d02, d03, d10, d11, d12, d13;
    HVX_Vector e00, e01, e02, e03, e10, e11, e12, e13, s, xc;
    hvx_q3_dot16_2x4(qv0[0], hb0_0, qv1[0], hb1_0, xt0 + 0u, xt1 + 0u, xt2 + 0u, xt3 + 0u, v_03, v_04, v_zero, &d00,&d01,&d02,&d03, &d10,&d11,&d12,&d13);
    hvx_q3_dot16_2x4(qv0[1], hb0_1, qv1[1], hb1_1, xt0 + 4u, xt1 + 4u, xt2 + 4u, xt3 + 4u, v_03, v_04, v_zero, &e00,&e01,&e02,&e03, &e10,&e11,&e12,&e13);
    s = xs0[h_idx]; HVX_Vector dl00 = hvx_deal_add_w(e00, d00); dl00 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl00, dl00), s);
                    HVX_Vector dl10 = hvx_deal_add_w(e10, d10); dl10 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl10, dl10), s);
    s = xs1[h_idx]; HVX_Vector dl01 = hvx_deal_add_w(e01, d01); dl01 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl01, dl01), s);
                    HVX_Vector dl11 = hvx_deal_add_w(e11, d11); dl11 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl11, dl11), s);
    s = xs2[h_idx]; HVX_Vector dl02 = hvx_deal_add_w(e02, d02); dl02 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl02, dl02), s);
                    HVX_Vector dl12 = hvx_deal_add_w(e12, d12); dl12 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl12, dl12), s);
    s = xs3[h_idx]; HVX_Vector dl03 = hvx_deal_add_w(e03, d03); dl03 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl03, dl03), s);
                    HVX_Vector dl13 = hvx_deal_add_w(e13, d13); dl13 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl13, dl13), s);

    hvx_q3_dot16_2x4(qv0[2], hb0_2, qv1[2], hb1_2, xt0 + 8u, xt1 + 8u, xt2 + 8u, xt3 + 8u, v_03, v_04, v_zero, &d00,&d01,&d02,&d03, &d10,&d11,&d12,&d13);
    s = xs0[h_idx + 1u]; xc = xc0[sb_idx];
    { HVX_Vector dh0 = hvx_deal_add_w(v_zero, d00); dh0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh0, dh0), s); *a00 = hvx_q3_fold64(*a00, dl00, dh0, ws0, xc);
      HVX_Vector dh1 = hvx_deal_add_w(v_zero, d10); dh1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh1, dh1), s); *a10 = hvx_q3_fold64(*a10, dl10, dh1, ws1, xc); }
    s = xs1[h_idx + 1u]; xc = xc1[sb_idx];
    { HVX_Vector dh0 = hvx_deal_add_w(v_zero, d01); dh0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh0, dh0), s); *a01 = hvx_q3_fold64(*a01, dl01, dh0, ws0, xc);
      HVX_Vector dh1 = hvx_deal_add_w(v_zero, d11); dh1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh1, dh1), s); *a11 = hvx_q3_fold64(*a11, dl11, dh1, ws1, xc); }
    s = xs2[h_idx + 1u]; xc = xc2[sb_idx];
    { HVX_Vector dh0 = hvx_deal_add_w(v_zero, d02); dh0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh0, dh0), s); *a02 = hvx_q3_fold64(*a02, dl02, dh0, ws0, xc);
      HVX_Vector dh1 = hvx_deal_add_w(v_zero, d12); dh1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh1, dh1), s); *a12 = hvx_q3_fold64(*a12, dl12, dh1, ws1, xc); }
    s = xs3[h_idx + 1u]; xc = xc3[sb_idx];
    { HVX_Vector dh0 = hvx_deal_add_w(v_zero, d03); dh0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh0, dh0), s); *a03 = hvx_q3_fold64(*a03, dl03, dh0, ws0, xc);
      HVX_Vector dh1 = hvx_deal_add_w(v_zero, d13); dh1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh1, dh1), s); *a13 = hvx_q3_fold64(*a13, dl13, dh1, ws1, xc); }
}

static __attribute__((always_inline)) inline void hvx_q3_tail3_2x3(
    HVX_Vector *a00, HVX_Vector *a01, HVX_Vector *a02,
    HVX_Vector *a10, HVX_Vector *a11, HVX_Vector *a12,
    const HVX_Vector * __restrict qv0, const HVX_Vector * __restrict qv1,
    HVX_Vector hb0_0, HVX_Vector hb0_1, HVX_Vector hb0_2,
    HVX_Vector hb1_0, HVX_Vector hb1_1, HVX_Vector hb1_2,
    HVX_Vector ws0, HVX_Vector ws1,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    uint32_t h_idx, uint32_t sb_idx, HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_zero
) {
    HVX_Vector d00, d01, d02, d10, d11, d12;
    HVX_Vector e00, e01, e02, e10, e11, e12, s, xc;
    hvx_q3_dot16_2x3(qv0[0], hb0_0, qv1[0], hb1_0, xt0 + 0u, xt1 + 0u, xt2 + 0u, v_03, v_04, v_zero, &d00,&d01,&d02, &d10,&d11,&d12);
    hvx_q3_dot16_2x3(qv0[1], hb0_1, qv1[1], hb1_1, xt0 + 4u, xt1 + 4u, xt2 + 4u, v_03, v_04, v_zero, &e00,&e01,&e02, &e10,&e11,&e12);
    s = xs0[h_idx]; HVX_Vector dl00 = hvx_deal_add_w(e00, d00); dl00 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl00, dl00), s);
                    HVX_Vector dl10 = hvx_deal_add_w(e10, d10); dl10 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl10, dl10), s);
    s = xs1[h_idx]; HVX_Vector dl01 = hvx_deal_add_w(e01, d01); dl01 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl01, dl01), s);
                    HVX_Vector dl11 = hvx_deal_add_w(e11, d11); dl11 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl11, dl11), s);
    s = xs2[h_idx]; HVX_Vector dl02 = hvx_deal_add_w(e02, d02); dl02 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl02, dl02), s);
                    HVX_Vector dl12 = hvx_deal_add_w(e12, d12); dl12 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl12, dl12), s);

    hvx_q3_dot16_2x3(qv0[2], hb0_2, qv1[2], hb1_2, xt0 + 8u, xt1 + 8u, xt2 + 8u, v_03, v_04, v_zero, &d00,&d01,&d02, &d10,&d11,&d12);
    s = xs0[h_idx + 1u]; xc = xc0[sb_idx];
    { HVX_Vector dh0 = hvx_deal_add_w(v_zero, d00); dh0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh0, dh0), s); *a00 = hvx_q3_fold64(*a00, dl00, dh0, ws0, xc);
      HVX_Vector dh1 = hvx_deal_add_w(v_zero, d10); dh1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh1, dh1), s); *a10 = hvx_q3_fold64(*a10, dl10, dh1, ws1, xc); }
    s = xs1[h_idx + 1u]; xc = xc1[sb_idx];
    { HVX_Vector dh0 = hvx_deal_add_w(v_zero, d01); dh0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh0, dh0), s); *a01 = hvx_q3_fold64(*a01, dl01, dh0, ws0, xc);
      HVX_Vector dh1 = hvx_deal_add_w(v_zero, d11); dh1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh1, dh1), s); *a11 = hvx_q3_fold64(*a11, dl11, dh1, ws1, xc); }
    s = xs2[h_idx + 1u]; xc = xc2[sb_idx];
    { HVX_Vector dh0 = hvx_deal_add_w(v_zero, d02); dh0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh0, dh0), s); *a02 = hvx_q3_fold64(*a02, dl02, dh0, ws0, xc);
      HVX_Vector dh1 = hvx_deal_add_w(v_zero, d12); dh1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh1, dh1), s); *a12 = hvx_q3_fold64(*a12, dl12, dh1, ws1, xc); }
}

static __attribute__((always_inline)) inline void hvx_q3_tail3_2x2(
    HVX_Vector *a00, HVX_Vector *a01,
    HVX_Vector *a10, HVX_Vector *a11,
    const HVX_Vector * __restrict qv0, const HVX_Vector * __restrict qv1,
    HVX_Vector hb0_0, HVX_Vector hb0_1, HVX_Vector hb0_2,
    HVX_Vector hb1_0, HVX_Vector hb1_1, HVX_Vector hb1_2,
    HVX_Vector ws0, HVX_Vector ws1,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    uint32_t h_idx, uint32_t sb_idx, HVX_Vector v_03, HVX_Vector v_04, HVX_Vector v_zero
) {
    HVX_Vector d00, d01, d10, d11, e00, e01, e10, e11, s, xc;
    hvx_q3_dot16_2x2(qv0[0], hb0_0, qv1[0], hb1_0, xt0 + 0u, xt1 + 0u, v_03, v_04, v_zero, &d00,&d01, &d10,&d11);
    hvx_q3_dot16_2x2(qv0[1], hb0_1, qv1[1], hb1_1, xt0 + 4u, xt1 + 4u, v_03, v_04, v_zero, &e00,&e01, &e10,&e11);
    s = xs0[h_idx]; HVX_Vector dl00 = hvx_deal_add_w(e00, d00); dl00 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl00, dl00), s);
                    HVX_Vector dl10 = hvx_deal_add_w(e10, d10); dl10 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl10, dl10), s);
    s = xs1[h_idx]; HVX_Vector dl01 = hvx_deal_add_w(e01, d01); dl01 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl01, dl01), s);
                    HVX_Vector dl11 = hvx_deal_add_w(e11, d11); dl11 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl11, dl11), s);

    hvx_q3_dot16_2x2(qv0[2], hb0_2, qv1[2], hb1_2, xt0 + 8u, xt1 + 8u, v_03, v_04, v_zero, &d00,&d01, &d10,&d11);
    s = xs0[h_idx + 1u]; xc = xc0[sb_idx];
    { HVX_Vector dh0 = hvx_deal_add_w(v_zero, d00); dh0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh0, dh0), s); *a00 = hvx_q3_fold64(*a00, dl00, dh0, ws0, xc);
      HVX_Vector dh1 = hvx_deal_add_w(v_zero, d10); dh1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh1, dh1), s); *a10 = hvx_q3_fold64(*a10, dl10, dh1, ws1, xc); }
    s = xs1[h_idx + 1u]; xc = xc1[sb_idx];
    { HVX_Vector dh0 = hvx_deal_add_w(v_zero, d01); dh0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh0, dh0), s); *a01 = hvx_q3_fold64(*a01, dl01, dh0, ws0, xc);
      HVX_Vector dh1 = hvx_deal_add_w(v_zero, d11); dh1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh1, dh1), s); *a11 = hvx_q3_fold64(*a11, dl11, dh1, ws1, xc); }
}

// ----------------------------------------------------------------------------
// Zero-spill 2-row-paired Q3_G32 batched cores (2x2 / 2x3 / 2x4)
// ----------------------------------------------------------------------------
__attribute__((noinline))
static void q3_2row_sb_even_2x4(
    const HVX_Vector * __restrict qv0, const HVX_Vector * __restrict qv1,
    const HVX_Vector * __restrict hv0, const HVX_Vector * __restrict hv1,
    const uint16_t * __restrict s0, const uint16_t * __restrict s1,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0, const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1, const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2, const HVX_Vector * __restrict xt3, const HVX_Vector * __restrict xs3, const HVX_Vector * __restrict xc3,
    uint32_t n_sb, HVX_Vector * __restrict out_a
) {
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03), v_04 = Q6_Vb_vsplat_R(0x04), v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
    HVX_Vector a00 = v_zero, a01 = v_zero, a02 = v_zero, a03 = v_zero;
    HVX_Vector a10 = v_zero, a11 = v_zero, a12 = v_zero, a13 = v_zero;
    for (uint32_t sb = 0; sb < n_sb; sb++) {
        uint32_t b = sb << 2, h = sb << 1, xb = b << 2;
        HVX_Vector dl00, dl01, dl02, dl03, dl10, dl11, dl12, dl13;
        { HVX_VectorPair hp0_0 = hvx_q3_unpack_hi1(hv0[h + 0u], v_0f);
          HVX_VectorPair hp1_0 = hvx_q3_unpack_hi1(hv1[h + 0u], v_0f);
          hvx_q3_half0_2x4(qv0 + b, qv1 + b, Q6_V_lo_W(hp0_0), Q6_V_hi_W(hp0_0), Q6_V_lo_W(hp1_0), Q6_V_hi_W(hp1_0),
              xt0 + xb, xs0, xt1 + xb, xs1, xt2 + xb, xs2, xt3 + xb, xs3, h, v_03, v_04, v_zero, &dl00, &dl01, &dl02, &dl03, &dl10, &dl11, &dl12, &dl13); }
        { HVX_VectorPair hp0_1 = hvx_q3_unpack_hi1(hv0[h + 1u], v_0f);
          HVX_VectorPair hp1_1 = hvx_q3_unpack_hi1(hv1[h + 1u], v_0f);
          hvx_q3_half1_fold_2x4(&a00, &a01, &a02, &a03, &a10, &a11, &a12, &a13, dl00, dl01, dl02, dl03, dl10, dl11, dl12, dl13,
              qv0 + b, qv1 + b, Q6_V_lo_W(hp0_1), Q6_V_hi_W(hp0_1), Q6_V_lo_W(hp1_1), Q6_V_hi_W(hp1_1),
              s0 + (sb << 6), s1 + (sb << 6), 0u,
              xt0 + xb, xs0, xc0, xt1 + xb, xs1, xc1, xt2 + xb, xs2, xc2, xt3 + xb, xs3, xc3, h, sb, v_03, v_04, v_zero); }
    }
    out_a[0] = a00; out_a[4] = a10;
    out_a[1] = a01; out_a[5] = a11;
    out_a[2] = a02; out_a[6] = a12;
    out_a[3] = a03; out_a[7] = a13;
}
__attribute__((noinline))
static void q3_2row_sb_even_2x3(
    const HVX_Vector * __restrict qv0, const HVX_Vector * __restrict qv1,
    const HVX_Vector * __restrict hv0, const HVX_Vector * __restrict hv1,
    const uint16_t * __restrict s0, const uint16_t * __restrict s1,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0, const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1, const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    uint32_t n_sb, HVX_Vector * __restrict out_a
) {
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03), v_04 = Q6_Vb_vsplat_R(0x04), v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
    HVX_Vector a00 = v_zero, a01 = v_zero, a02 = v_zero;
    HVX_Vector a10 = v_zero, a11 = v_zero, a12 = v_zero;
    for (uint32_t sb = 0; sb < n_sb; sb++) {
        uint32_t b = sb << 2, h = sb << 1, xb = b << 2;
        HVX_Vector dl00, dl01, dl02, dl10, dl11, dl12;
        { HVX_VectorPair hp0_0 = hvx_q3_unpack_hi1(hv0[h + 0u], v_0f);
          HVX_VectorPair hp1_0 = hvx_q3_unpack_hi1(hv1[h + 0u], v_0f);
          hvx_q3_half0_2x3(qv0 + b, qv1 + b, Q6_V_lo_W(hp0_0), Q6_V_hi_W(hp0_0), Q6_V_lo_W(hp1_0), Q6_V_hi_W(hp1_0),
              xt0 + xb, xs0, xt1 + xb, xs1, xt2 + xb, xs2, h, v_03, v_04, v_zero, &dl00, &dl01, &dl02, &dl10, &dl11, &dl12); }
        { HVX_VectorPair hp0_1 = hvx_q3_unpack_hi1(hv0[h + 1u], v_0f);
          HVX_VectorPair hp1_1 = hvx_q3_unpack_hi1(hv1[h + 1u], v_0f);
          hvx_q3_half1_fold_2x3(&a00, &a01, &a02, &a10, &a11, &a12, dl00, dl01, dl02, dl10, dl11, dl12,
              qv0 + b, qv1 + b, Q6_V_lo_W(hp0_1), Q6_V_hi_W(hp0_1), Q6_V_lo_W(hp1_1), Q6_V_hi_W(hp1_1),
              s0 + (sb << 6), s1 + (sb << 6), 0u,
              xt0 + xb, xs0, xc0, xt1 + xb, xs1, xc1, xt2 + xb, xs2, xc2, h, sb, v_03, v_04, v_zero); }
    }
    out_a[0] = a00; out_a[3] = a10;
    out_a[1] = a01; out_a[4] = a11;
    out_a[2] = a02; out_a[5] = a12;
}
__attribute__((noinline))
static void q3_2row_sb_even_2x2(
    const HVX_Vector * __restrict qv0, const HVX_Vector * __restrict qv1,
    const HVX_Vector * __restrict hv0, const HVX_Vector * __restrict hv1,
    const uint16_t * __restrict s0, const uint16_t * __restrict s1,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0, const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    uint32_t n_sb, HVX_Vector * __restrict out_a
) {
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03), v_04 = Q6_Vb_vsplat_R(0x04), v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
    HVX_Vector a00 = v_zero, a01 = v_zero;
    HVX_Vector a10 = v_zero, a11 = v_zero;
    for (uint32_t sb = 0; sb < n_sb; sb++) {
        uint32_t b = sb << 2, h = sb << 1, xb = b << 2;
        HVX_Vector dl00, dl01, dl10, dl11;
        { HVX_VectorPair hp0_0 = hvx_q3_unpack_hi1(hv0[h + 0u], v_0f);
          HVX_VectorPair hp1_0 = hvx_q3_unpack_hi1(hv1[h + 0u], v_0f);
          hvx_q3_half0_2x2(qv0 + b, qv1 + b, Q6_V_lo_W(hp0_0), Q6_V_hi_W(hp0_0), Q6_V_lo_W(hp1_0), Q6_V_hi_W(hp1_0),
              xt0 + xb, xs0, xt1 + xb, xs1, h, v_03, v_04, v_zero, &dl00, &dl01, &dl10, &dl11); }
        { HVX_VectorPair hp0_1 = hvx_q3_unpack_hi1(hv0[h + 1u], v_0f);
          HVX_VectorPair hp1_1 = hvx_q3_unpack_hi1(hv1[h + 1u], v_0f);
          hvx_q3_half1_fold_2x2(&a00, &a01, &a10, &a11, dl00, dl01, dl10, dl11,
              qv0 + b, qv1 + b, Q6_V_lo_W(hp0_1), Q6_V_hi_W(hp0_1), Q6_V_lo_W(hp1_1), Q6_V_hi_W(hp1_1),
              s0 + (sb << 6), s1 + (sb << 6), 0u,
              xt0 + xb, xs0, xc0, xt1 + xb, xs1, xc1, h, sb, v_03, v_04, v_zero); }
    }
    out_a[0] = a00; out_a[2] = a10;
    out_a[1] = a01; out_a[3] = a11;
}
__attribute__((noinline))
static void q3_2row_2560_2x4_loop(
    const HVX_Vector * __restrict qv, const HVX_Vector * __restrict hv, const uint16_t * __restrict sc,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0, const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1, const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2, const HVX_Vector * __restrict xt3, const HVX_Vector * __restrict xs3, const HVX_Vector * __restrict xc3,
    uint32_t n_pairs, float * __restrict out, uint32_t rows, uint32_t t0, uint32_t r0
) {
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03), v_04 = Q6_Vb_vsplat_R(0x04), v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
    uint32_t r = r0;
    for (uint32_t p = 0; p < n_pairs; p++, qv += 10u, hv += 5u, sc += 160u, r += 2u) {
        const HVX_Vector *qv0 = qv, *qv1 = qv + 5u;
        const uint16_t *s0 = sc, *s1 = sc + 80u;
        HVX_Vector a00 = v_zero, a01 = v_zero, a02 = v_zero, a03 = v_zero;
        HVX_Vector a10 = v_zero, a11 = v_zero, a12 = v_zero, a13 = v_zero;
        HVX_Vector dl00, dl01, dl02, dl03, dl10, dl11, dl12, dl13;
        // Lazy hi1 unpack: keep ZERO extra HVX_VectorPairs live across half0 / half1_fold!
        { HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv[0], v_0f);
          HVX_VectorPair hp2 = hvx_q3_unpack_hi1(hv[2], v_0f);
          HVX_VectorPair hp3 = hvx_q3_unpack_hi1(hv[3], v_0f);
          hvx_q3_half0_2x4(qv0, qv1, Q6_V_lo_W(hp0), Q6_V_hi_W(hp0), Q6_V_hi_W(hp2), Q6_V_lo_W(hp3),
              xt0, xs0, xt1, xs1, xt2, xs2, xt3, xs3, 0u, v_03, v_04, v_zero, &dl00, &dl01, &dl02, &dl03, &dl10, &dl11, &dl12, &dl13); }
        AEGON_HVX_PTR_BARRIER4(qv0, qv1, hv, s0);
        { HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv[1], v_0f);
          HVX_VectorPair hp3 = hvx_q3_unpack_hi1(hv[3], v_0f);
          HVX_VectorPair hp4 = hvx_q3_unpack_hi1(hv[4], v_0f);
          hvx_q3_half1_fold_2x4(&a00, &a01, &a02, &a03, &a10, &a11, &a12, &a13, dl00, dl01, dl02, dl03, dl10, dl11, dl12, dl13,
              qv0, qv1, Q6_V_lo_W(hp1), Q6_V_hi_W(hp1), Q6_V_hi_W(hp3), Q6_V_lo_W(hp4),
              s0, s1, 0u, xt0, xs0, xc0, xt1, xs1, xc1, xt2, xs2, xc2, xt3, xs3, xc3, 0u, 0u, v_03, v_04, v_zero); }
        AEGON_HVX_PTR_BARRIER4(qv0, qv1, hv, s0);
        { HVX_Vector v_mask32 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 96);
          HVX_VectorPair hp2 = hvx_q3_unpack_hi1(hv[2], v_0f);
          HVX_VectorPair hp4 = hvx_q3_unpack_hi1(hv[4], v_0f);
          HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0 + 64u), v_mask32);
          HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(s1 + 64u), v_mask32);
          hvx_q3_tail1_2x4(&a00, &a01, &a02, &a03, &a10, &a11, &a12, &a13, qv0[4], Q6_V_lo_W(hp2), qv1[4], Q6_V_hi_W(hp4), ws0, ws1,
              xt0 + 16u, xs0, xc0, xt1 + 16u, xs1, xc1, xt2 + 16u, xs2, xc2, xt3 + 16u, xs3, xc3, 2u, 1u, v_03, v_04, v_zero); }
        hvx_reduce4_qf32_store(a00, a01, a02, a03, out, rows, t0, r + 0u);
        hvx_reduce4_qf32_store(a10, a11, a12, a13, out, rows, t0, r + 1u);
    }
}
__attribute__((noinline))
static void q3_2row_2560_2x3_loop(
    const HVX_Vector * __restrict qv, const HVX_Vector * __restrict hv, const uint16_t * __restrict sc,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0, const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1, const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    uint32_t n_pairs, float * __restrict out, uint32_t rows, uint32_t t0, uint32_t r0
) {
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03), v_04 = Q6_Vb_vsplat_R(0x04), v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
    uint32_t r = r0;
    for (uint32_t p = 0; p < n_pairs; p++, qv += 10u, hv += 5u, sc += 160u, r += 2u) {
        const HVX_Vector *qv0 = qv, *qv1 = qv + 5u;
        const uint16_t *s0 = sc, *s1 = sc + 80u;
        HVX_Vector a00 = v_zero, a01 = v_zero, a02 = v_zero;
        HVX_Vector a10 = v_zero, a11 = v_zero, a12 = v_zero;
        HVX_Vector dl00, dl01, dl02, dl10, dl11, dl12;
        // Lazy hi1 unpack: keep ZERO extra HVX_VectorPairs live across half0 / half1_fold!
        { HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv[0], v_0f);
          HVX_VectorPair hp2 = hvx_q3_unpack_hi1(hv[2], v_0f);
          HVX_VectorPair hp3 = hvx_q3_unpack_hi1(hv[3], v_0f);
          hvx_q3_half0_2x3(qv0, qv1, Q6_V_lo_W(hp0), Q6_V_hi_W(hp0), Q6_V_hi_W(hp2), Q6_V_lo_W(hp3),
              xt0, xs0, xt1, xs1, xt2, xs2, 0u, v_03, v_04, v_zero, &dl00, &dl01, &dl02, &dl10, &dl11, &dl12); }
        AEGON_HVX_PTR_BARRIER4(qv0, qv1, hv, s0);
        { HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv[1], v_0f);
          HVX_VectorPair hp3 = hvx_q3_unpack_hi1(hv[3], v_0f);
          HVX_VectorPair hp4 = hvx_q3_unpack_hi1(hv[4], v_0f);
          hvx_q3_half1_fold_2x3(&a00, &a01, &a02, &a10, &a11, &a12, dl00, dl01, dl02, dl10, dl11, dl12,
              qv0, qv1, Q6_V_lo_W(hp1), Q6_V_hi_W(hp1), Q6_V_hi_W(hp3), Q6_V_lo_W(hp4),
              s0, s1, 0u, xt0, xs0, xc0, xt1, xs1, xc1, xt2, xs2, xc2, 0u, 0u, v_03, v_04, v_zero); }
        AEGON_HVX_PTR_BARRIER4(qv0, qv1, hv, s0);
        { HVX_Vector v_mask32 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 96);
          HVX_VectorPair hp2 = hvx_q3_unpack_hi1(hv[2], v_0f);
          HVX_VectorPair hp4 = hvx_q3_unpack_hi1(hv[4], v_0f);
          HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0 + 64u), v_mask32);
          HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(s1 + 64u), v_mask32);
          hvx_q3_tail1_2x3(&a00, &a01, &a02, &a10, &a11, &a12, qv0[4], Q6_V_lo_W(hp2), qv1[4], Q6_V_hi_W(hp4), ws0, ws1,
              xt0 + 16u, xs0, xc0, xt1 + 16u, xs1, xc1, xt2 + 16u, xs2, xc2, 2u, 1u, v_03, v_04, v_zero); }
        hvx_reduce4_qf32_store_rem(a00, a01, a02, v_zero, out, rows, t0, r + 0u, 3u);
        hvx_reduce4_qf32_store_rem(a10, a11, a12, v_zero, out, rows, t0, r + 1u, 3u);
    }
}
__attribute__((noinline))
static void q3_2row_2560_2x2_loop(
    const HVX_Vector * __restrict qv, const HVX_Vector * __restrict hv, const uint16_t * __restrict sc,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0, const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    uint32_t n_pairs, float * __restrict out, uint32_t rows, uint32_t t0, uint32_t r0
) {
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03), v_04 = Q6_Vb_vsplat_R(0x04), v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
    uint32_t r = r0;
    for (uint32_t p = 0; p < n_pairs; p++, qv += 10u, hv += 5u, sc += 160u, r += 2u) {
        const HVX_Vector *qv0 = qv, *qv1 = qv + 5u;
        const uint16_t *s0 = sc, *s1 = sc + 80u;
        HVX_Vector a00 = v_zero, a01 = v_zero;
        HVX_Vector a10 = v_zero, a11 = v_zero;
        HVX_Vector dl00, dl01, dl10, dl11;
        // Lazy hi1 unpack: keep ZERO extra HVX_VectorPairs live across half0 / half1_fold!
        { HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv[0], v_0f);
          HVX_VectorPair hp2 = hvx_q3_unpack_hi1(hv[2], v_0f);
          HVX_VectorPair hp3 = hvx_q3_unpack_hi1(hv[3], v_0f);
          hvx_q3_half0_2x2(qv0, qv1, Q6_V_lo_W(hp0), Q6_V_hi_W(hp0), Q6_V_hi_W(hp2), Q6_V_lo_W(hp3),
              xt0, xs0, xt1, xs1, 0u, v_03, v_04, v_zero, &dl00, &dl01, &dl10, &dl11); }
        AEGON_HVX_PTR_BARRIER4(qv0, qv1, hv, s0);
        { HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv[1], v_0f);
          HVX_VectorPair hp3 = hvx_q3_unpack_hi1(hv[3], v_0f);
          HVX_VectorPair hp4 = hvx_q3_unpack_hi1(hv[4], v_0f);
          hvx_q3_half1_fold_2x2(&a00, &a01, &a10, &a11, dl00, dl01, dl10, dl11,
              qv0, qv1, Q6_V_lo_W(hp1), Q6_V_hi_W(hp1), Q6_V_hi_W(hp3), Q6_V_lo_W(hp4),
              s0, s1, 0u, xt0, xs0, xc0, xt1, xs1, xc1, 0u, 0u, v_03, v_04, v_zero); }
        AEGON_HVX_PTR_BARRIER4(qv0, qv1, hv, s0);
        { HVX_Vector v_mask32 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 96);
          HVX_VectorPair hp2 = hvx_q3_unpack_hi1(hv[2], v_0f);
          HVX_VectorPair hp4 = hvx_q3_unpack_hi1(hv[4], v_0f);
          HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0 + 64u), v_mask32);
          HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(s1 + 64u), v_mask32);
          hvx_q3_tail1_2x2(&a00, &a01, &a10, &a11, qv0[4], Q6_V_lo_W(hp2), qv1[4], Q6_V_hi_W(hp4), ws0, ws1,
              xt0 + 16u, xs0, xc0, xt1 + 16u, xs1, xc1, 2u, 1u, v_03, v_04, v_zero); }
        hvx_reduce2_qf32_store(a00, a01, &out[(size_t)(t0 + 0u) * rows + r + 0u], &out[(size_t)(t0 + 1u) * rows + r + 0u]);
        hvx_reduce2_qf32_store(a10, a11, &out[(size_t)(t0 + 0u) * rows + r + 1u], &out[(size_t)(t0 + 1u) * rows + r + 1u]);
    }
}
__attribute__((noinline))
static void q3_2row_1536_2x4_loop(
    const HVX_Vector * __restrict qv, const HVX_Vector * __restrict hv, const uint16_t * __restrict sc,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0, const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1, const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2, const HVX_Vector * __restrict xt3, const HVX_Vector * __restrict xs3, const HVX_Vector * __restrict xc3,
    uint32_t n_pairs, float * __restrict out, uint32_t rows, uint32_t t0, uint32_t r0
) {
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03), v_04 = Q6_Vb_vsplat_R(0x04), v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
    uint32_t r = r0;
    for (uint32_t p = 0; p < n_pairs; p++, qv += 6u, hv += 3u, sc += 96u, r += 2u) {
        HVX_Vector dl00, dl01, dl02, dl03, dl10, dl11, dl12, dl13;
        // Lazy hi1 unpack: hp0/hp1/hp2 are NOT held live across half0!
        { HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv[0], v_0f);
          HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv[1], v_0f);
          HVX_VectorPair hp2 = hvx_q3_unpack_hi1(hv[2], v_0f);
          hvx_q3_half0_2x4(qv, qv + 3u, Q6_V_lo_W(hp0), Q6_V_hi_W(hp0), Q6_V_hi_W(hp1), Q6_V_lo_W(hp2),
              xt0, xs0, xt1, xs1, xt2, xs2, xt3, xs3, 0u, v_03, v_04, v_zero, &dl00, &dl01, &dl02, &dl03, &dl10, &dl11, &dl12, &dl13); }
        HVX_Vector d00, d01, d02, d03, d10, d11, d12, d13;
        { HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv[1], v_0f);
          HVX_VectorPair hp2 = hvx_q3_unpack_hi1(hv[2], v_0f);
          hvx_q3_dot16_2x4(qv[2], Q6_V_lo_W(hp1), qv[5], Q6_V_hi_W(hp2), xt0 + 8u, xt1 + 8u, xt2 + 8u, xt3 + 8u, v_03, v_04, v_zero, &d00, &d01, &d02, &d03, &d10, &d11, &d12, &d13); }
        HVX_Vector v_mask96 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 32);
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(sc), v_mask96);
        HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(sc + 48u), v_mask96);
        HVX_Vector a00 = v_zero, a01 = v_zero, a02 = v_zero, a03 = v_zero;
        HVX_Vector a10 = v_zero, a11 = v_zero, a12 = v_zero, a13 = v_zero;
        { HVX_Vector s = xs0[1], xc = xc0[0];
          HVX_Vector dh0 = hvx_deal_add_w(v_zero, d00); dh0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh0, dh0), s); a00 = hvx_q3_fold64(v_zero, dl00, dh0, ws0, xc);
          HVX_Vector dh1 = hvx_deal_add_w(v_zero, d10); dh1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh1, dh1), s); a10 = hvx_q3_fold64(v_zero, dl10, dh1, ws1, xc); }
        { HVX_Vector s = xs1[1], xc = xc1[0];
          HVX_Vector dh0 = hvx_deal_add_w(v_zero, d01); dh0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh0, dh0), s); a01 = hvx_q3_fold64(v_zero, dl01, dh0, ws0, xc);
          HVX_Vector dh1 = hvx_deal_add_w(v_zero, d11); dh1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh1, dh1), s); a11 = hvx_q3_fold64(v_zero, dl11, dh1, ws1, xc); }
        { HVX_Vector s = xs2[1], xc = xc2[0];
          HVX_Vector dh0 = hvx_deal_add_w(v_zero, d02); dh0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh0, dh0), s); a02 = hvx_q3_fold64(v_zero, dl02, dh0, ws0, xc);
          HVX_Vector dh1 = hvx_deal_add_w(v_zero, d12); dh1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh1, dh1), s); a12 = hvx_q3_fold64(v_zero, dl12, dh1, ws1, xc); }
        { HVX_Vector s = xs3[1], xc = xc3[0];
          HVX_Vector dh0 = hvx_deal_add_w(v_zero, d03); dh0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh0, dh0), s); a03 = hvx_q3_fold64(v_zero, dl03, dh0, ws0, xc);
          HVX_Vector dh1 = hvx_deal_add_w(v_zero, d13); dh1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh1, dh1), s); a13 = hvx_q3_fold64(v_zero, dl13, dh1, ws1, xc); }
        hvx_reduce4_qf32_store(a00, a01, a02, a03, out, rows, t0, r + 0u);
        hvx_reduce4_qf32_store(a10, a11, a12, a13, out, rows, t0, r + 1u);
    }
}
__attribute__((noinline))
static void q3_2row_1536_2x3_loop(
    const HVX_Vector * __restrict qv, const HVX_Vector * __restrict hv, const uint16_t * __restrict sc,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0, const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1, const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    uint32_t n_pairs, float * __restrict out, uint32_t rows, uint32_t t0, uint32_t r0
) {
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03), v_04 = Q6_Vb_vsplat_R(0x04), v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
    uint32_t r = r0;
    for (uint32_t p = 0; p < n_pairs; p++, qv += 6u, hv += 3u, sc += 96u, r += 2u) {
        HVX_Vector dl00, dl01, dl02, dl10, dl11, dl12;
        // Lazy hi1 unpack: hp0/hp1/hp2 are NOT held live across half0!
        { HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv[0], v_0f);
          HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv[1], v_0f);
          HVX_VectorPair hp2 = hvx_q3_unpack_hi1(hv[2], v_0f);
          hvx_q3_half0_2x3(qv, qv + 3u, Q6_V_lo_W(hp0), Q6_V_hi_W(hp0), Q6_V_hi_W(hp1), Q6_V_lo_W(hp2),
              xt0, xs0, xt1, xs1, xt2, xs2, 0u, v_03, v_04, v_zero, &dl00, &dl01, &dl02, &dl10, &dl11, &dl12); }
        HVX_Vector d00, d01, d02, d10, d11, d12;
        { HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv[1], v_0f);
          HVX_VectorPair hp2 = hvx_q3_unpack_hi1(hv[2], v_0f);
          hvx_q3_dot16_2x3(qv[2], Q6_V_lo_W(hp1), qv[5], Q6_V_hi_W(hp2), xt0 + 8u, xt1 + 8u, xt2 + 8u, v_03, v_04, v_zero, &d00, &d01, &d02, &d10, &d11, &d12); }
        HVX_Vector v_mask96 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 32);
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(sc), v_mask96);
        HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(sc + 48u), v_mask96);
        HVX_Vector a00 = v_zero, a01 = v_zero, a02 = v_zero;
        HVX_Vector a10 = v_zero, a11 = v_zero, a12 = v_zero;
        { HVX_Vector s = xs0[1], xc = xc0[0];
          HVX_Vector dh0 = hvx_deal_add_w(v_zero, d00); dh0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh0, dh0), s); a00 = hvx_q3_fold64(v_zero, dl00, dh0, ws0, xc);
          HVX_Vector dh1 = hvx_deal_add_w(v_zero, d10); dh1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh1, dh1), s); a10 = hvx_q3_fold64(v_zero, dl10, dh1, ws1, xc); }
        { HVX_Vector s = xs1[1], xc = xc1[0];
          HVX_Vector dh0 = hvx_deal_add_w(v_zero, d01); dh0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh0, dh0), s); a01 = hvx_q3_fold64(v_zero, dl01, dh0, ws0, xc);
          HVX_Vector dh1 = hvx_deal_add_w(v_zero, d11); dh1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh1, dh1), s); a11 = hvx_q3_fold64(v_zero, dl11, dh1, ws1, xc); }
        { HVX_Vector s = xs2[1], xc = xc2[0];
          HVX_Vector dh0 = hvx_deal_add_w(v_zero, d02); dh0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh0, dh0), s); a02 = hvx_q3_fold64(v_zero, dl02, dh0, ws0, xc);
          HVX_Vector dh1 = hvx_deal_add_w(v_zero, d12); dh1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh1, dh1), s); a12 = hvx_q3_fold64(v_zero, dl12, dh1, ws1, xc); }
        hvx_reduce4_qf32_store_rem(a00, a01, a02, v_zero, out, rows, t0, r + 0u, 3u);
        hvx_reduce4_qf32_store_rem(a10, a11, a12, v_zero, out, rows, t0, r + 1u, 3u);
    }
}
__attribute__((noinline))
static void q3_2row_1536_2x2_loop(
    const HVX_Vector * __restrict qv, const HVX_Vector * __restrict hv, const uint16_t * __restrict sc,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0, const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    uint32_t n_pairs, float * __restrict out, uint32_t rows, uint32_t t0, uint32_t r0
) {
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03), v_04 = Q6_Vb_vsplat_R(0x04), v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
    uint32_t r = r0;
    for (uint32_t p = 0; p < n_pairs; p++, qv += 6u, hv += 3u, sc += 96u, r += 2u) {
        HVX_Vector dl00, dl01, dl10, dl11;
        // Lazy hi1 unpack: hp0/hp1/hp2 are NOT held live across half0!
        { HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv[0], v_0f);
          HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv[1], v_0f);
          HVX_VectorPair hp2 = hvx_q3_unpack_hi1(hv[2], v_0f);
          hvx_q3_half0_2x2(qv, qv + 3u, Q6_V_lo_W(hp0), Q6_V_hi_W(hp0), Q6_V_hi_W(hp1), Q6_V_lo_W(hp2),
              xt0, xs0, xt1, xs1, 0u, v_03, v_04, v_zero, &dl00, &dl01, &dl10, &dl11); }
        HVX_Vector d00, d01, d10, d11;
        { HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv[1], v_0f);
          HVX_VectorPair hp2 = hvx_q3_unpack_hi1(hv[2], v_0f);
          hvx_q3_dot16_2x2(qv[2], Q6_V_lo_W(hp1), qv[5], Q6_V_hi_W(hp2), xt0 + 8u, xt1 + 8u, v_03, v_04, v_zero, &d00, &d01, &d10, &d11); }
        HVX_Vector v_mask96 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 32);
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(sc), v_mask96);
        HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(sc + 48u), v_mask96);
        HVX_Vector a00 = v_zero, a01 = v_zero;
        HVX_Vector a10 = v_zero, a11 = v_zero;
        { HVX_Vector s = xs0[1], xc = xc0[0];
          HVX_Vector dh0 = hvx_deal_add_w(v_zero, d00); dh0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh0, dh0), s); a00 = hvx_q3_fold64(v_zero, dl00, dh0, ws0, xc);
          HVX_Vector dh1 = hvx_deal_add_w(v_zero, d10); dh1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh1, dh1), s); a10 = hvx_q3_fold64(v_zero, dl10, dh1, ws1, xc); }
        { HVX_Vector s = xs1[1], xc = xc1[0];
          HVX_Vector dh0 = hvx_deal_add_w(v_zero, d01); dh0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh0, dh0), s); a01 = hvx_q3_fold64(v_zero, dl01, dh0, ws0, xc);
          HVX_Vector dh1 = hvx_deal_add_w(v_zero, d11); dh1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh1, dh1), s); a11 = hvx_q3_fold64(v_zero, dl11, dh1, ws1, xc); }
        hvx_reduce2_qf32_store(a00, a01, &out[(size_t)(t0 + 0u) * rows + r + 0u], &out[(size_t)(t0 + 1u) * rows + r + 0u]);
        hvx_reduce2_qf32_store(a10, a11, &out[(size_t)(t0 + 0u) * rows + r + 1u], &out[(size_t)(t0 + 1u) * rows + r + 1u]);
    }
}
__attribute__((noinline))
static void q3_2row_odd_gen_2x4_core(
    const HVX_Vector * __restrict qv0, const HVX_Vector * __restrict qv1,
    const HVX_Vector * __restrict hv_pair,
    const uint16_t * __restrict s0, const uint16_t * __restrict s1,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0, const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1, const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2, const HVX_Vector * __restrict xt3, const HVX_Vector * __restrict xs3, const HVX_Vector * __restrict xc3,
    uint32_t n_sb, uint32_t m, uint32_t rem,
    float * __restrict out, uint32_t rows, uint32_t t0, uint32_t r
) {
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03), v_04 = Q6_Vb_vsplat_R(0x04), v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
    HVX_Vector a00 = v_zero, a01 = v_zero, a02 = v_zero, a03 = v_zero;
    HVX_Vector a10 = v_zero, a11 = v_zero, a12 = v_zero, a13 = v_zero;
    HVX_VectorPair hpm = hvx_q3_unpack_hi1(hv_pair[m], v_0f);
    HVX_Vector hb0_tail = Q6_V_lo_W(hpm);
    HVX_Vector hb1_carry = Q6_V_hi_W(hpm);
    const HVX_Vector *hv1_base = hv_pair + m + 1u;
    for (uint32_t sb = 0; sb < n_sb; sb++) {
        uint32_t b = sb << 2, h = sb << 1, xb = b << 2;
        HVX_Vector dl00, dl01, dl02, dl03, dl10, dl11, dl12, dl13;
        HVX_VectorPair hp1_0 = hvx_q3_unpack_hi1(hv1_base[h + 0u], v_0f);
        { HVX_VectorPair hp0_0 = hvx_q3_unpack_hi1(hv_pair[h + 0u], v_0f);
          hvx_q3_half0_2x4(qv0 + b, qv1 + b, Q6_V_lo_W(hp0_0), Q6_V_hi_W(hp0_0), hb1_carry, Q6_V_lo_W(hp1_0),
              xt0 + xb, xs0, xt1 + xb, xs1, xt2 + xb, xs2, xt3 + xb, xs3, h, v_03, v_04, v_zero, &dl00, &dl01, &dl02, &dl03, &dl10, &dl11, &dl12, &dl13); }
        { HVX_VectorPair hp0_1 = hvx_q3_unpack_hi1(hv_pair[h + 1u], v_0f);
          HVX_VectorPair hp1_1 = hvx_q3_unpack_hi1(hv1_base[h + 1u], v_0f);
          hb1_carry = Q6_V_hi_W(hp1_1);
          hvx_q3_half1_fold_2x4(&a00, &a01, &a02, &a03, &a10, &a11, &a12, &a13, dl00, dl01, dl02, dl03, dl10, dl11, dl12, dl13,
              qv0 + b, qv1 + b, Q6_V_lo_W(hp0_1), Q6_V_hi_W(hp0_1), Q6_V_hi_W(hp1_0), Q6_V_lo_W(hp1_1),
              s0 + (sb << 6), s1 + (sb << 6), 0u,
              xt0 + xb, xs0, xc0, xt1 + xb, xs1, xc1, xt2 + xb, xs2, xc2, xt3 + xb, xs3, xc3, h, sb, v_03, v_04, v_zero); }
    }
    uint32_t b = n_sb << 2, h = n_sb << 1, xb = b << 2;
    if (rem == 1u) {
        HVX_Vector v_mask32 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 96);
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0 + (n_sb << 6)), v_mask32);
        HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(s1 + (n_sb << 6)), v_mask32);
        hvx_q3_tail1_2x4(&a00, &a01, &a02, &a03, &a10, &a11, &a12, &a13, qv0[b], hb0_tail, qv1[b], hb1_carry, ws0, ws1,
            xt0 + xb, xs0, xc0, xt1 + xb, xs1, xc1, xt2 + xb, xs2, xc2, xt3 + xb, xs3, xc3, h, n_sb, v_03, v_04, v_zero);
    } else {
        HVX_Vector v_mask96 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 32);
        HVX_VectorPair hp0_t = hvx_q3_unpack_hi1(hv_pair[m - 1u], v_0f);
        HVX_VectorPair hp1_t = hvx_q3_unpack_hi1(hv1_base[h], v_0f);
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0 + (n_sb << 6)), v_mask96);
        HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(s1 + (n_sb << 6)), v_mask96);
        hvx_q3_tail3_2x4(&a00, &a01, &a02, &a03, &a10, &a11, &a12, &a13, qv0 + b, qv1 + b,
            Q6_V_lo_W(hp0_t), Q6_V_hi_W(hp0_t), hb0_tail,
            hb1_carry, Q6_V_lo_W(hp1_t), Q6_V_hi_W(hp1_t),
            ws0, ws1, xt0 + xb, xs0, xc0, xt1 + xb, xs1, xc1, xt2 + xb, xs2, xc2, xt3 + xb, xs3, xc3, h, n_sb, v_03, v_04, v_zero);
    }
    hvx_reduce4_qf32_store(a00, a01, a02, a03, out, rows, t0, r + 0u);
    hvx_reduce4_qf32_store(a10, a11, a12, a13, out, rows, t0, r + 1u);
}
__attribute__((noinline))
static void q3_2row_odd_gen_2x3_core(
    const HVX_Vector * __restrict qv0, const HVX_Vector * __restrict qv1,
    const HVX_Vector * __restrict hv_pair,
    const uint16_t * __restrict s0, const uint16_t * __restrict s1,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0, const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1, const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    uint32_t n_sb, uint32_t m, uint32_t rem,
    float * __restrict out, uint32_t rows, uint32_t t0, uint32_t r
) {
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03), v_04 = Q6_Vb_vsplat_R(0x04), v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
    HVX_Vector a00 = v_zero, a01 = v_zero, a02 = v_zero;
    HVX_Vector a10 = v_zero, a11 = v_zero, a12 = v_zero;
    HVX_VectorPair hpm = hvx_q3_unpack_hi1(hv_pair[m], v_0f);
    HVX_Vector hb0_tail = Q6_V_lo_W(hpm);
    HVX_Vector hb1_carry = Q6_V_hi_W(hpm);
    const HVX_Vector *hv1_base = hv_pair + m + 1u;
    for (uint32_t sb = 0; sb < n_sb; sb++) {
        uint32_t b = sb << 2, h = sb << 1, xb = b << 2;
        HVX_Vector dl00, dl01, dl02, dl10, dl11, dl12;
        HVX_VectorPair hp1_0 = hvx_q3_unpack_hi1(hv1_base[h + 0u], v_0f);
        { HVX_VectorPair hp0_0 = hvx_q3_unpack_hi1(hv_pair[h + 0u], v_0f);
          hvx_q3_half0_2x3(qv0 + b, qv1 + b, Q6_V_lo_W(hp0_0), Q6_V_hi_W(hp0_0), hb1_carry, Q6_V_lo_W(hp1_0),
              xt0 + xb, xs0, xt1 + xb, xs1, xt2 + xb, xs2, h, v_03, v_04, v_zero, &dl00, &dl01, &dl02, &dl10, &dl11, &dl12); }
        { HVX_VectorPair hp0_1 = hvx_q3_unpack_hi1(hv_pair[h + 1u], v_0f);
          HVX_VectorPair hp1_1 = hvx_q3_unpack_hi1(hv1_base[h + 1u], v_0f);
          hb1_carry = Q6_V_hi_W(hp1_1);
          hvx_q3_half1_fold_2x3(&a00, &a01, &a02, &a10, &a11, &a12, dl00, dl01, dl02, dl10, dl11, dl12,
              qv0 + b, qv1 + b, Q6_V_lo_W(hp0_1), Q6_V_hi_W(hp0_1), Q6_V_hi_W(hp1_0), Q6_V_lo_W(hp1_1),
              s0 + (sb << 6), s1 + (sb << 6), 0u,
              xt0 + xb, xs0, xc0, xt1 + xb, xs1, xc1, xt2 + xb, xs2, xc2, h, sb, v_03, v_04, v_zero); }
    }
    uint32_t b = n_sb << 2, h = n_sb << 1, xb = b << 2;
    if (rem == 1u) {
        HVX_Vector v_mask32 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 96);
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0 + (n_sb << 6)), v_mask32);
        HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(s1 + (n_sb << 6)), v_mask32);
        hvx_q3_tail1_2x3(&a00, &a01, &a02, &a10, &a11, &a12, qv0[b], hb0_tail, qv1[b], hb1_carry, ws0, ws1,
            xt0 + xb, xs0, xc0, xt1 + xb, xs1, xc1, xt2 + xb, xs2, xc2, h, n_sb, v_03, v_04, v_zero);
    } else {
        HVX_Vector v_mask96 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 32);
        HVX_VectorPair hp0_t = hvx_q3_unpack_hi1(hv_pair[m - 1u], v_0f);
        HVX_VectorPair hp1_t = hvx_q3_unpack_hi1(hv1_base[h], v_0f);
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0 + (n_sb << 6)), v_mask96);
        HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(s1 + (n_sb << 6)), v_mask96);
        hvx_q3_tail3_2x3(&a00, &a01, &a02, &a10, &a11, &a12, qv0 + b, qv1 + b,
            Q6_V_lo_W(hp0_t), Q6_V_hi_W(hp0_t), hb0_tail,
            hb1_carry, Q6_V_lo_W(hp1_t), Q6_V_hi_W(hp1_t),
            ws0, ws1, xt0 + xb, xs0, xc0, xt1 + xb, xs1, xc1, xt2 + xb, xs2, xc2, h, n_sb, v_03, v_04, v_zero);
    }
    hvx_reduce4_qf32_store_rem(a00, a01, a02, v_zero, out, rows, t0, r + 0u, 3u);
    hvx_reduce4_qf32_store_rem(a10, a11, a12, v_zero, out, rows, t0, r + 1u, 3u);
}
__attribute__((noinline))
static void q3_2row_odd_gen_2x2_core(
    const HVX_Vector * __restrict qv0, const HVX_Vector * __restrict qv1,
    const HVX_Vector * __restrict hv_pair,
    const uint16_t * __restrict s0, const uint16_t * __restrict s1,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0, const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    uint32_t n_sb, uint32_t m, uint32_t rem,
    float * __restrict out, uint32_t rows, uint32_t t0, uint32_t r
) {
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03), v_04 = Q6_Vb_vsplat_R(0x04), v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
    HVX_Vector a00 = v_zero, a01 = v_zero;
    HVX_Vector a10 = v_zero, a11 = v_zero;
    HVX_VectorPair hpm = hvx_q3_unpack_hi1(hv_pair[m], v_0f);
    HVX_Vector hb0_tail = Q6_V_lo_W(hpm);
    HVX_Vector hb1_carry = Q6_V_hi_W(hpm);
    const HVX_Vector *hv1_base = hv_pair + m + 1u;
    for (uint32_t sb = 0; sb < n_sb; sb++) {
        uint32_t b = sb << 2, h = sb << 1, xb = b << 2;
        HVX_Vector dl00, dl01, dl10, dl11;
        HVX_VectorPair hp1_0 = hvx_q3_unpack_hi1(hv1_base[h + 0u], v_0f);
        { HVX_VectorPair hp0_0 = hvx_q3_unpack_hi1(hv_pair[h + 0u], v_0f);
          hvx_q3_half0_2x2(qv0 + b, qv1 + b, Q6_V_lo_W(hp0_0), Q6_V_hi_W(hp0_0), hb1_carry, Q6_V_lo_W(hp1_0),
              xt0 + xb, xs0, xt1 + xb, xs1, h, v_03, v_04, v_zero, &dl00, &dl01, &dl10, &dl11); }
        { HVX_VectorPair hp0_1 = hvx_q3_unpack_hi1(hv_pair[h + 1u], v_0f);
          HVX_VectorPair hp1_1 = hvx_q3_unpack_hi1(hv1_base[h + 1u], v_0f);
          hb1_carry = Q6_V_hi_W(hp1_1);
          hvx_q3_half1_fold_2x2(&a00, &a01, &a10, &a11, dl00, dl01, dl10, dl11,
              qv0 + b, qv1 + b, Q6_V_lo_W(hp0_1), Q6_V_hi_W(hp0_1), Q6_V_hi_W(hp1_0), Q6_V_lo_W(hp1_1),
              s0 + (sb << 6), s1 + (sb << 6), 0u,
              xt0 + xb, xs0, xc0, xt1 + xb, xs1, xc1, h, sb, v_03, v_04, v_zero); }
    }
    uint32_t b = n_sb << 2, h = n_sb << 1, xb = b << 2;
    if (rem == 1u) {
        HVX_Vector v_mask32 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 96);
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0 + (n_sb << 6)), v_mask32);
        HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(s1 + (n_sb << 6)), v_mask32);
        hvx_q3_tail1_2x2(&a00, &a01, &a10, &a11, qv0[b], hb0_tail, qv1[b], hb1_carry, ws0, ws1,
            xt0 + xb, xs0, xc0, xt1 + xb, xs1, xc1, h, n_sb, v_03, v_04, v_zero);
    } else {
        HVX_Vector v_mask96 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 32);
        HVX_VectorPair hp0_t = hvx_q3_unpack_hi1(hv_pair[m - 1u], v_0f);
        HVX_VectorPair hp1_t = hvx_q3_unpack_hi1(hv1_base[h], v_0f);
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0 + (n_sb << 6)), v_mask96);
        HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(s1 + (n_sb << 6)), v_mask96);
        hvx_q3_tail3_2x2(&a00, &a01, &a10, &a11, qv0 + b, qv1 + b,
            Q6_V_lo_W(hp0_t), Q6_V_hi_W(hp0_t), hb0_tail,
            hb1_carry, Q6_V_lo_W(hp1_t), Q6_V_hi_W(hp1_t),
            ws0, ws1, xt0 + xb, xs0, xc0, xt1 + xb, xs1, xc1, h, n_sb, v_03, v_04, v_zero);
    }
    hvx_reduce2_qf32_store(a00, a01, &out[(size_t)(t0 + 0u) * rows + r + 0u], &out[(size_t)(t0 + 1u) * rows + r + 0u]);
    hvx_reduce2_qf32_store(a10, a11, &out[(size_t)(t0 + 0u) * rows + r + 1u], &out[(size_t)(t0 + 1u) * rows + r + 1u]);
}
__attribute__((noinline))
static void run_q3_gemm_b4_even_aligned(
    const uint8_t * __restrict lo2_all, const uint8_t * __restrict hi1_all, const uint16_t * __restrict sc_all,
    float * __restrict out, uint32_t rows, uint32_t r0, uint32_t r1, uint32_t cols, uint32_t batch4, uint32_t do_pf
) {
    uint32_t lo2_stride = cols >> 2, hi1_stride = cols >> 3, n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1, n_sb = cols >> 11;
    const int8_t *xb_base = g_ctx.xb_q3_vtcm;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03), v_04 = Q6_Vb_vsplat_R(0x04), v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
    uint32_t pf_rows = (lo2_stride <= 1024u) ? 8u : 4u;
    if (do_pf && r0 < r1) {
        uint32_t warm = (r1 - r0) < pf_rows ? (r1 - r0) : pf_rows;
        l2fetch_1d(lo2_all + (size_t)r0 * lo2_stride, warm * lo2_stride);
        l2fetch_1d(hi1_all + (size_t)r0 * hi1_stride, warm * hi1_stride);
        l2fetch_1d(sc_all  + (size_t)r0 * n_groups,   warm * sc_row_bytes);
    }
    uint32_t r = r0;
    for (; r + 1u < r1; r += 2u) {
        if (do_pf && ((r - r0) & (pf_rows - 1u)) == 0u && r + pf_rows < r1) {
            uint32_t pf = (r1 - (r + pf_rows)) < pf_rows ? (r1 - (r + pf_rows)) : pf_rows;
            l2fetch_1d(lo2_all + (size_t)(r + pf_rows) * lo2_stride, pf * lo2_stride);
            l2fetch_1d(hi1_all + (size_t)(r + pf_rows) * hi1_stride, pf * hi1_stride);
            l2fetch_1d(sc_all  + (size_t)(r + pf_rows) * n_groups,   pf * sc_row_bytes);
        }
        const HVX_Vector *qv0 = (const HVX_Vector *)(lo2_all + (size_t)(r + 0u) * lo2_stride);
        const HVX_Vector *qv1 = (const HVX_Vector *)(lo2_all + (size_t)(r + 1u) * lo2_stride);
        const HVX_Vector *hv0 = (const HVX_Vector *)(hi1_all + (size_t)(r + 0u) * hi1_stride);
        const HVX_Vector *hv1 = (const HVX_Vector *)(hi1_all + (size_t)(r + 1u) * hi1_stride);
        const uint16_t *s0 = sc_all + (size_t)(r + 0u) * n_groups;
        const uint16_t *s1 = sc_all + (size_t)(r + 1u) * n_groups;
        for (uint32_t t0 = 0u; t0 < batch4; t0 += 4u) {
            const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 0u) * XB_Q3_STRIDE_BYTES);
            const HVX_Vector *xt1 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 1u) * XB_Q3_STRIDE_BYTES);
            const HVX_Vector *xt2 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 2u) * XB_Q3_STRIDE_BYTES);
            const HVX_Vector *xt3 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 3u) * XB_Q3_STRIDE_BYTES);
            const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 0u], *xc0 = (const HVX_Vector *)g_xb_q3_sc[t0 + 0u];
            const HVX_Vector *xs1 = (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 1u], *xc1 = (const HVX_Vector *)g_xb_q3_sc[t0 + 1u];
            const HVX_Vector *xs2 = (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 2u], *xc2 = (const HVX_Vector *)g_xb_q3_sc[t0 + 2u];
            const HVX_Vector *xs3 = (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 3u], *xc3 = (const HVX_Vector *)g_xb_q3_sc[t0 + 3u];
            HVX_Vector acc[8];
            q3_2row_sb_even_2x4(qv0, qv1, hv0, hv1, s0, s1, xt0, xs0, xc0, xt1, xs1, xc1, xt2, xs2, xc2, xt3, xs3, xc3, n_sb, acc);
            hvx_reduce4_qf32_store(acc[0], acc[1], acc[2], acc[3], out, rows, t0, r + 0u);
            hvx_reduce4_qf32_store(acc[4], acc[5], acc[6], acc[7], out, rows, t0, r + 1u);
        }
    }
    if (r < r1) {
        const HVX_Vector *qv = (const HVX_Vector *)(lo2_all + (size_t)r * lo2_stride);
        const HVX_Vector *hv = (const HVX_Vector *)(hi1_all + (size_t)r * hi1_stride);
        const uint16_t *s_row = sc_all + (size_t)r * n_groups;
        for (uint32_t t0 = 0u; t0 < batch4; t0 += 4u) {
            const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 0u) * XB_Q3_STRIDE_BYTES);
            const HVX_Vector *xt1 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 1u) * XB_Q3_STRIDE_BYTES);
            const HVX_Vector *xt2 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 2u) * XB_Q3_STRIDE_BYTES);
            const HVX_Vector *xt3 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 3u) * XB_Q3_STRIDE_BYTES);
            const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 0u], *xc0 = (const HVX_Vector *)g_xb_q3_sc[t0 + 0u];
            const HVX_Vector *xs1 = (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 1u], *xc1 = (const HVX_Vector *)g_xb_q3_sc[t0 + 1u];
            const HVX_Vector *xs2 = (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 2u], *xc2 = (const HVX_Vector *)g_xb_q3_sc[t0 + 2u];
            const HVX_Vector *xs3 = (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 3u], *xc3 = (const HVX_Vector *)g_xb_q3_sc[t0 + 3u];
            HVX_Vector a0 = v_zero, a1 = v_zero, a2 = v_zero, a3 = v_zero;
            for (uint32_t sb = 0; sb < n_sb; sb++) {
                uint32_t b = sb << 2, h = sb << 1, xb = b << 2;
                hvx_q3_sb64_1x4(&a0, &a1, &a2, &a3, qv + b, hv + h, 0u, NULL, s_row + (sb << 6), 0u,
                    xt0 + xb, xs0, xc0, xt1 + xb, xs1, xc1, xt2 + xb, xs2, xc2, xt3 + xb, xs3, xc3, h, sb, v_03, v_04, v_0f, v_zero);
            }
            hvx_reduce4_qf32_store(a0, a1, a2, a3, out, rows, t0, r);
        }
    }
}

__attribute__((noinline))
static void run_q3_gemm_b3_even_aligned(
    const uint8_t * __restrict lo2_all, const uint8_t * __restrict hi1_all, const uint16_t * __restrict sc_all,
    float * __restrict out, uint32_t rows, uint32_t r0, uint32_t r1, uint32_t cols, uint32_t t0, uint32_t do_pf
) {
    uint32_t lo2_stride = cols >> 2, hi1_stride = cols >> 3, n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1, n_sb = cols >> 11;
    const int8_t *xb_base = g_ctx.xb_q3_vtcm;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03), v_04 = Q6_Vb_vsplat_R(0x04), v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
    uint32_t pf_rows = (lo2_stride <= 1024u) ? 8u : 4u;
    if (do_pf && r0 < r1) {
        uint32_t warm = (r1 - r0) < pf_rows ? (r1 - r0) : pf_rows;
        l2fetch_1d(lo2_all + (size_t)r0 * lo2_stride, warm * lo2_stride);
        l2fetch_1d(hi1_all + (size_t)r0 * hi1_stride, warm * hi1_stride);
        l2fetch_1d(sc_all  + (size_t)r0 * n_groups,   warm * sc_row_bytes);
    }
    const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 0u) * XB_Q3_STRIDE_BYTES);
    const HVX_Vector *xt1 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 1u) * XB_Q3_STRIDE_BYTES);
    const HVX_Vector *xt2 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 2u) * XB_Q3_STRIDE_BYTES);
    const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 0u], *xc0 = (const HVX_Vector *)g_xb_q3_sc[t0 + 0u];
    const HVX_Vector *xs1 = (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 1u], *xc1 = (const HVX_Vector *)g_xb_q3_sc[t0 + 1u];
    const HVX_Vector *xs2 = (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 2u], *xc2 = (const HVX_Vector *)g_xb_q3_sc[t0 + 2u];
    uint32_t r = r0;
    for (; r + 1u < r1; r += 2u) {
        if (do_pf && ((r - r0) & (pf_rows - 1u)) == 0u && r + pf_rows < r1) {
            uint32_t pf = (r1 - (r + pf_rows)) < pf_rows ? (r1 - (r + pf_rows)) : pf_rows;
            l2fetch_1d(lo2_all + (size_t)(r + pf_rows) * lo2_stride, pf * lo2_stride);
            l2fetch_1d(hi1_all + (size_t)(r + pf_rows) * hi1_stride, pf * hi1_stride);
            l2fetch_1d(sc_all  + (size_t)(r + pf_rows) * n_groups,   pf * sc_row_bytes);
        }
        const HVX_Vector *qv0 = (const HVX_Vector *)(lo2_all + (size_t)(r + 0u) * lo2_stride);
        const HVX_Vector *qv1 = (const HVX_Vector *)(lo2_all + (size_t)(r + 1u) * lo2_stride);
        const HVX_Vector *hv0 = (const HVX_Vector *)(hi1_all + (size_t)(r + 0u) * hi1_stride);
        const HVX_Vector *hv1 = (const HVX_Vector *)(hi1_all + (size_t)(r + 1u) * hi1_stride);
        const uint16_t *s0 = sc_all + (size_t)(r + 0u) * n_groups;
        const uint16_t *s1 = sc_all + (size_t)(r + 1u) * n_groups;
        HVX_Vector acc[6];
        q3_2row_sb_even_2x3(qv0, qv1, hv0, hv1, s0, s1, xt0, xs0, xc0, xt1, xs1, xc1, xt2, xs2, xc2, n_sb, acc);
        hvx_reduce4_qf32_store_rem(acc[0], acc[1], acc[2], v_zero, out, rows, t0, r + 0u, 3u);
        hvx_reduce4_qf32_store_rem(acc[3], acc[4], acc[5], v_zero, out, rows, t0, r + 1u, 3u);
    }
    if (r < r1) {
        const HVX_Vector *qv = (const HVX_Vector *)(lo2_all + (size_t)r * lo2_stride);
        const HVX_Vector *hv = (const HVX_Vector *)(hi1_all + (size_t)r * hi1_stride);
        const uint16_t *s_row = sc_all + (size_t)r * n_groups;
        HVX_Vector a0 = v_zero, a1 = v_zero, a2 = v_zero;
        for (uint32_t sb = 0; sb < n_sb; sb++) {
            uint32_t b = sb << 2, h = sb << 1, xb = b << 2;
            hvx_q3_sb64_1x3(&a0, &a1, &a2, qv + b, hv + h, 0u, NULL, s_row + (sb << 6), 0u,
                xt0 + xb, xs0, xc0, xt1 + xb, xs1, xc1, xt2 + xb, xs2, xc2, h, sb, v_03, v_04, v_0f, v_zero);
        }
        hvx_reduce4_qf32_store_rem(a0, a1, a2, v_zero, out, rows, t0, r, 3u);
    }
}

__attribute__((noinline))
static void run_q3_gemm_b2_even_aligned(
    const uint8_t * __restrict lo2_all, const uint8_t * __restrict hi1_all, const uint16_t * __restrict sc_all,
    float * __restrict out, uint32_t rows, uint32_t r0, uint32_t r1, uint32_t cols, uint32_t t0, uint32_t do_pf
) {
    uint32_t lo2_stride = cols >> 2, hi1_stride = cols >> 3, n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1, n_sb = cols >> 11;
    const int8_t *xb_base = g_ctx.xb_q3_vtcm;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03), v_04 = Q6_Vb_vsplat_R(0x04), v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
    uint32_t pf_rows = (lo2_stride <= 1024u) ? 8u : 4u;
    if (do_pf && r0 < r1) {
        uint32_t warm = (r1 - r0) < pf_rows ? (r1 - r0) : pf_rows;
        l2fetch_1d(lo2_all + (size_t)r0 * lo2_stride, warm * lo2_stride);
        l2fetch_1d(hi1_all + (size_t)r0 * hi1_stride, warm * hi1_stride);
        l2fetch_1d(sc_all  + (size_t)r0 * n_groups,   warm * sc_row_bytes);
    }
    const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 0u) * XB_Q3_STRIDE_BYTES);
    const HVX_Vector *xt1 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 1u) * XB_Q3_STRIDE_BYTES);
    const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 0u], *xc0 = (const HVX_Vector *)g_xb_q3_sc[t0 + 0u];
    const HVX_Vector *xs1 = (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 1u], *xc1 = (const HVX_Vector *)g_xb_q3_sc[t0 + 1u];
    uint32_t r = r0;
    for (; r + 1u < r1; r += 2u) {
        if (do_pf && ((r - r0) & (pf_rows - 1u)) == 0u && r + pf_rows < r1) {
            uint32_t pf = (r1 - (r + pf_rows)) < pf_rows ? (r1 - (r + pf_rows)) : pf_rows;
            l2fetch_1d(lo2_all + (size_t)(r + pf_rows) * lo2_stride, pf * lo2_stride);
            l2fetch_1d(hi1_all + (size_t)(r + pf_rows) * hi1_stride, pf * hi1_stride);
            l2fetch_1d(sc_all  + (size_t)(r + pf_rows) * n_groups,   pf * sc_row_bytes);
        }
        const HVX_Vector *qv0 = (const HVX_Vector *)(lo2_all + (size_t)(r + 0u) * lo2_stride);
        const HVX_Vector *qv1 = (const HVX_Vector *)(lo2_all + (size_t)(r + 1u) * lo2_stride);
        const HVX_Vector *hv0 = (const HVX_Vector *)(hi1_all + (size_t)(r + 0u) * hi1_stride);
        const HVX_Vector *hv1 = (const HVX_Vector *)(hi1_all + (size_t)(r + 1u) * hi1_stride);
        const uint16_t *s0 = sc_all + (size_t)(r + 0u) * n_groups;
        const uint16_t *s1 = sc_all + (size_t)(r + 1u) * n_groups;
        HVX_Vector acc[4];
        q3_2row_sb_even_2x2(qv0, qv1, hv0, hv1, s0, s1, xt0, xs0, xc0, xt1, xs1, xc1, n_sb, acc);
        hvx_reduce2_qf32_store(acc[0], acc[1], &out[(size_t)(t0 + 0u) * rows + r + 0u], &out[(size_t)(t0 + 1u) * rows + r + 0u]);
        hvx_reduce2_qf32_store(acc[2], acc[3], &out[(size_t)(t0 + 0u) * rows + r + 1u], &out[(size_t)(t0 + 1u) * rows + r + 1u]);
    }
    if (r < r1) {
        const HVX_Vector *qv = (const HVX_Vector *)(lo2_all + (size_t)r * lo2_stride);
        const HVX_Vector *hv = (const HVX_Vector *)(hi1_all + (size_t)r * hi1_stride);
        const uint16_t *s_row = sc_all + (size_t)r * n_groups;
        HVX_Vector a0 = v_zero, a1 = v_zero;
        for (uint32_t sb = 0; sb < n_sb; sb++) {
            uint32_t b = sb << 2, h = sb << 1, xb = b << 2;
            hvx_q3_sb64_1x2(&a0, &a1, qv + b, hv + h, 0u, NULL, s_row + (sb << 6), 0u,
                xt0 + xb, xs0, xc0, xt1 + xb, xs1, xc1, h, sb, v_03, v_04, v_0f, v_zero);
        }
        hvx_reduce2_qf32_store(a0, a1, &out[(size_t)(t0 + 0u) * rows + r], &out[(size_t)(t0 + 1u) * rows + r]);
    }
}

__attribute__((noinline))
static void run_q3_gemm_b1_even_aligned(
    const uint8_t * __restrict lo2_all,
    const uint8_t * __restrict hi1_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t rows, uint32_t r0, uint32_t r1, uint32_t cols, uint32_t t0
) {
    uint32_t lo2_stride = cols >> 2, hi1_stride = cols >> 3, n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1, n_sb = cols >> 11;
    const int8_t *xb_base = g_ctx.xb_q3_vtcm;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03), v_04 = Q6_Vb_vsplat_R(0x04), v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
    (void)sc_row_bytes;
    const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)t0 * XB_Q3_STRIDE_BYTES);
    const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_q3_sum_x7[t0];
    const HVX_Vector *xc0 = (const HVX_Vector *)g_xb_q3_sc[t0];
    for (uint32_t r = r0; r < r1; r++) {
        const HVX_Vector *qv = (const HVX_Vector *)(lo2_all + (size_t)r * lo2_stride);
        const HVX_Vector *hv = (const HVX_Vector *)(hi1_all + (size_t)r * hi1_stride);
        const uint16_t *s_row = sc_all + (size_t)r * n_groups;
        HVX_Vector a0 = v_zero;
        for (uint32_t sb = 0; sb < n_sb; sb++) {
            uint32_t b = sb << 2, h = sb << 1, xb = b << 2;
            HVX_VectorPair hp0 = hvx_q3_unpack_hi1((hv + h)[0], v_0f);
            HVX_Vector d0 = hvx_q3_dot16((qv)[b + 0u], Q6_V_lo_W(hp0), xt0[xb + 0u], xt0[xb + 1u], xt0[xb + 2u], xt0[xb + 3u], v_03, v_04, v_zero);
            HVX_Vector d1 = hvx_q3_dot16((qv)[b + 1u], Q6_V_hi_W(hp0), xt0[xb + 4u], xt0[xb + 5u], xt0[xb + 6u], xt0[xb + 7u], v_03, v_04, v_zero);
            HVX_Vector dl = hvx_deal_add_w(d1, d0);
            dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs0[h + 0u]);
            HVX_VectorPair hp1 = hvx_q3_unpack_hi1((hv + h)[1], v_0f);
            HVX_Vector d2 = hvx_q3_dot16((qv)[b + 2u], Q6_V_lo_W(hp1), xt0[xb + 8u], xt0[xb + 9u], xt0[xb + 10u], xt0[xb + 11u], v_03, v_04, v_zero);
            HVX_Vector d3 = hvx_q3_dot16((qv)[b + 3u], Q6_V_hi_W(hp1), xt0[xb + 12u], xt0[xb + 13u], xt0[xb + 14u], xt0[xb + 15u], v_03, v_04, v_zero);
            HVX_Vector dh = hvx_deal_add_w(d3, d2);
            dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs0[h + 1u]);
            HVX_Vector w_sc = 1u ? *(const HVX_Vector *)(s_row + (sb << 6)) : hvx_load_unaligned(s_row + (sb << 6));
            a0 = hvx_q3_fold64(a0, dl, dh, w_sc, xc0[sb]);
        }
        out[(size_t)t0 * rows + (r)] = hvx_reduce_qf32_scalar(a0);
    }
}

__attribute__((noinline))
static void run_q3_gemm_batch_even_aligned(
    const uint8_t * __restrict lo2_all, const uint8_t * __restrict hi1_all, const uint16_t * __restrict sc_all,
    float * __restrict out, uint32_t rows, uint32_t r0, uint32_t r1, uint32_t cols, uint32_t batch, uint32_t do_pf
) {
    uint32_t batch4 = batch & ~3u;
    uint32_t rem_t = batch & 3u;
    if (batch4 > 0u) run_q3_gemm_b4_even_aligned(lo2_all, hi1_all, sc_all, out, rows, r0, r1, cols, batch4, do_pf);
    if (rem_t == 2u)      run_q3_gemm_b2_even_aligned(lo2_all, hi1_all, sc_all, out, rows, r0, r1, cols, batch4, batch4 == 0u ? do_pf : 0u);
    else if (rem_t == 3u) run_q3_gemm_b3_even_aligned(lo2_all, hi1_all, sc_all, out, rows, r0, r1, cols, batch4, batch4 == 0u ? do_pf : 0u);
    else if (rem_t == 1u) run_q3_gemm_b1_even_aligned(lo2_all, hi1_all, sc_all, out, rows, r0, r1, cols, batch4);
}
__attribute__((noinline))
static void run_q3_gemm_b4_even_rem2(
    const uint8_t * __restrict lo2_all, const uint8_t * __restrict hi1_all, const uint16_t * __restrict sc_all,
    float * __restrict out, uint32_t rows, uint32_t r0, uint32_t r1, uint32_t cols, uint32_t batch4, uint32_t do_pf
) {
    uint32_t lo2_stride = cols >> 2, hi1_stride = cols >> 3, n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1, n_sb = cols >> 11;
    const int8_t *xb_base = g_ctx.xb_q3_vtcm;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03), v_04 = Q6_Vb_vsplat_R(0x04), v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
    HVX_Vector v_mask64 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 64);
    uint32_t pf_rows = (lo2_stride <= 1024u) ? 8u : 4u;
    if (do_pf && r0 < r1) {
        uint32_t warm = (r1 - r0) < pf_rows ? (r1 - r0) : pf_rows;
        l2fetch_1d(lo2_all + (size_t)r0 * lo2_stride, warm * lo2_stride);
        l2fetch_1d(hi1_all + (size_t)r0 * hi1_stride, warm * hi1_stride);
        l2fetch_1d(sc_all  + (size_t)r0 * n_groups,   warm * sc_row_bytes);
    }
    uint32_t r = r0;
    for (; r + 1u < r1; r += 2u) {
        if (do_pf && ((r - r0) & (pf_rows - 1u)) == 0u && r + pf_rows < r1) {
            uint32_t pf = (r1 - (r + pf_rows)) < pf_rows ? (r1 - (r + pf_rows)) : pf_rows;
            l2fetch_1d(lo2_all + (size_t)(r + pf_rows) * lo2_stride, pf * lo2_stride);
            l2fetch_1d(hi1_all + (size_t)(r + pf_rows) * hi1_stride, pf * hi1_stride);
            l2fetch_1d(sc_all  + (size_t)(r + pf_rows) * n_groups,   pf * sc_row_bytes);
        }
        const HVX_Vector *qv0 = (const HVX_Vector *)(lo2_all + (size_t)(r + 0u) * lo2_stride);
        const HVX_Vector *qv1 = (const HVX_Vector *)(lo2_all + (size_t)(r + 1u) * lo2_stride);
        const HVX_Vector *hv0 = (const HVX_Vector *)(hi1_all + (size_t)(r + 0u) * hi1_stride);
        const HVX_Vector *hv1 = (const HVX_Vector *)(hi1_all + (size_t)(r + 1u) * hi1_stride);
        const uint16_t *s0 = sc_all + (size_t)(r + 0u) * n_groups;
        const uint16_t *s1 = sc_all + (size_t)(r + 1u) * n_groups;
        for (uint32_t t0 = 0u; t0 < batch4; t0 += 4u) {
            const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 0u) * XB_Q3_STRIDE_BYTES);
            const HVX_Vector *xt1 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 1u) * XB_Q3_STRIDE_BYTES);
            const HVX_Vector *xt2 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 2u) * XB_Q3_STRIDE_BYTES);
            const HVX_Vector *xt3 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 3u) * XB_Q3_STRIDE_BYTES);
            const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 0u], *xc0 = (const HVX_Vector *)g_xb_q3_sc[t0 + 0u];
            const HVX_Vector *xs1 = (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 1u], *xc1 = (const HVX_Vector *)g_xb_q3_sc[t0 + 1u];
            const HVX_Vector *xs2 = (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 2u], *xc2 = (const HVX_Vector *)g_xb_q3_sc[t0 + 2u];
            const HVX_Vector *xs3 = (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 3u], *xc3 = (const HVX_Vector *)g_xb_q3_sc[t0 + 3u];
            HVX_Vector acc[8];
            q3_2row_sb_even_2x4(qv0, qv1, hv0, hv1, s0, s1, xt0, xs0, xc0, xt1, xs1, xc1, xt2, xs2, xc2, xt3, xs3, xc3, n_sb, acc);
            {
                uint32_t b = n_sb << 2, h = n_sb << 1, xb = b << 2;
                HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv0[h], v_0f);
                HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv1[h], v_0f);
                HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0 + (n_sb << 6)), v_mask64);
                HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(s1 + (n_sb << 6)), v_mask64);
                hvx_q3_tail2_2x4(&acc[0], &acc[1], &acc[2], &acc[3], &acc[4], &acc[5], &acc[6], &acc[7],
                    qv0[b + 0u], Q6_V_lo_W(hp0), qv0[b + 1u], Q6_V_hi_W(hp0),
                    qv1[b + 0u], Q6_V_lo_W(hp1), qv1[b + 1u], Q6_V_hi_W(hp1),
                    ws0, ws1, xt0 + xb, xs0, xc0, xt1 + xb, xs1, xc1, xt2 + xb, xs2, xc2, xt3 + xb, xs3, xc3, h, n_sb, v_03, v_04, v_zero);
            }
            hvx_reduce4_qf32_store(acc[0], acc[1], acc[2], acc[3], out, rows, t0, r + 0u);
            hvx_reduce4_qf32_store(acc[4], acc[5], acc[6], acc[7], out, rows, t0, r + 1u);
        }
    }
    if (r < r1) {
        const HVX_Vector *qv = (const HVX_Vector *)(lo2_all + (size_t)r * lo2_stride);
        const HVX_Vector *hv = (const HVX_Vector *)(hi1_all + (size_t)r * hi1_stride);
        const uint16_t *s_row = sc_all + (size_t)r * n_groups;
        for (uint32_t t0 = 0u; t0 < batch4; t0 += 4u) {
            const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 0u) * XB_Q3_STRIDE_BYTES);
            const HVX_Vector *xt1 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 1u) * XB_Q3_STRIDE_BYTES);
            const HVX_Vector *xt2 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 2u) * XB_Q3_STRIDE_BYTES);
            const HVX_Vector *xt3 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 3u) * XB_Q3_STRIDE_BYTES);
            const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 0u], *xc0 = (const HVX_Vector *)g_xb_q3_sc[t0 + 0u];
            const HVX_Vector *xs1 = (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 1u], *xc1 = (const HVX_Vector *)g_xb_q3_sc[t0 + 1u];
            const HVX_Vector *xs2 = (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 2u], *xc2 = (const HVX_Vector *)g_xb_q3_sc[t0 + 2u];
            const HVX_Vector *xs3 = (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 3u], *xc3 = (const HVX_Vector *)g_xb_q3_sc[t0 + 3u];
            HVX_Vector a0 = v_zero, a1 = v_zero, a2 = v_zero, a3 = v_zero;
            for (uint32_t sb = 0; sb < n_sb; sb++) {
                uint32_t b = sb << 2, h = sb << 1, xb = b << 2;
                hvx_q3_sb64_1x4(&a0, &a1, &a2, &a3, qv + b, hv + h, 0u, NULL, s_row + (sb << 6), 0u,
                    xt0 + xb, xs0, xc0, xt1 + xb, xs1, xc1, xt2 + xb, xs2, xc2, xt3 + xb, xs3, xc3, h, sb, v_03, v_04, v_0f, v_zero);
            }
            {
                uint32_t b = n_sb << 2, h = n_sb << 1, xb = b << 2;
                HVX_VectorPair hp = hvx_q3_unpack_hi1(hv[h], v_0f);
                HVX_Vector ws = Q6_V_vand_VV(hvx_load_unaligned(s_row + (n_sb << 6)), v_mask64);
                hvx_q3_tail2_1x4(&a0, &a1, &a2, &a3, qv[b + 0u], Q6_V_lo_W(hp), qv[b + 1u], Q6_V_hi_W(hp), ws,
                    xt0 + xb, xs0, xc0, xt1 + xb, xs1, xc1, xt2 + xb, xs2, xc2, xt3 + xb, xs3, xc3, h, n_sb, v_03, v_04, v_zero);
            }
            hvx_reduce4_qf32_store(a0, a1, a2, a3, out, rows, t0, r);
        }
    }
}

__attribute__((noinline))
static void run_q3_gemm_b3_even_rem2(
    const uint8_t * __restrict lo2_all, const uint8_t * __restrict hi1_all, const uint16_t * __restrict sc_all,
    float * __restrict out, uint32_t rows, uint32_t r0, uint32_t r1, uint32_t cols, uint32_t t0, uint32_t do_pf
) {
    uint32_t lo2_stride = cols >> 2, hi1_stride = cols >> 3, n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1, n_sb = cols >> 11;
    const int8_t *xb_base = g_ctx.xb_q3_vtcm;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03), v_04 = Q6_Vb_vsplat_R(0x04), v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
    HVX_Vector v_mask64 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 64);
    uint32_t pf_rows = (lo2_stride <= 1024u) ? 8u : 4u;
    if (do_pf && r0 < r1) {
        uint32_t warm = (r1 - r0) < pf_rows ? (r1 - r0) : pf_rows;
        l2fetch_1d(lo2_all + (size_t)r0 * lo2_stride, warm * lo2_stride);
        l2fetch_1d(hi1_all + (size_t)r0 * hi1_stride, warm * hi1_stride);
        l2fetch_1d(sc_all  + (size_t)r0 * n_groups,   warm * sc_row_bytes);
    }
    const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 0u) * XB_Q3_STRIDE_BYTES);
    const HVX_Vector *xt1 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 1u) * XB_Q3_STRIDE_BYTES);
    const HVX_Vector *xt2 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 2u) * XB_Q3_STRIDE_BYTES);
    const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 0u], *xc0 = (const HVX_Vector *)g_xb_q3_sc[t0 + 0u];
    const HVX_Vector *xs1 = (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 1u], *xc1 = (const HVX_Vector *)g_xb_q3_sc[t0 + 1u];
    const HVX_Vector *xs2 = (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 2u], *xc2 = (const HVX_Vector *)g_xb_q3_sc[t0 + 2u];
    uint32_t r = r0;
    for (; r + 1u < r1; r += 2u) {
        if (do_pf && ((r - r0) & (pf_rows - 1u)) == 0u && r + pf_rows < r1) {
            uint32_t pf = (r1 - (r + pf_rows)) < pf_rows ? (r1 - (r + pf_rows)) : pf_rows;
            l2fetch_1d(lo2_all + (size_t)(r + pf_rows) * lo2_stride, pf * lo2_stride);
            l2fetch_1d(hi1_all + (size_t)(r + pf_rows) * hi1_stride, pf * hi1_stride);
            l2fetch_1d(sc_all  + (size_t)(r + pf_rows) * n_groups,   pf * sc_row_bytes);
        }
        const HVX_Vector *qv0 = (const HVX_Vector *)(lo2_all + (size_t)(r + 0u) * lo2_stride);
        const HVX_Vector *qv1 = (const HVX_Vector *)(lo2_all + (size_t)(r + 1u) * lo2_stride);
        const HVX_Vector *hv0 = (const HVX_Vector *)(hi1_all + (size_t)(r + 0u) * hi1_stride);
        const HVX_Vector *hv1 = (const HVX_Vector *)(hi1_all + (size_t)(r + 1u) * hi1_stride);
        const uint16_t *s0 = sc_all + (size_t)(r + 0u) * n_groups;
        const uint16_t *s1 = sc_all + (size_t)(r + 1u) * n_groups;
        HVX_Vector acc[6];
        q3_2row_sb_even_2x3(qv0, qv1, hv0, hv1, s0, s1, xt0, xs0, xc0, xt1, xs1, xc1, xt2, xs2, xc2, n_sb, acc);
        {
            uint32_t b = n_sb << 2, h = n_sb << 1, xb = b << 2;
            HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv0[h], v_0f);
            HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv1[h], v_0f);
            HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0 + (n_sb << 6)), v_mask64);
            HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(s1 + (n_sb << 6)), v_mask64);
            hvx_q3_tail2_2x3(&acc[0], &acc[1], &acc[2], &acc[3], &acc[4], &acc[5],
                qv0[b + 0u], Q6_V_lo_W(hp0), qv0[b + 1u], Q6_V_hi_W(hp0),
                qv1[b + 0u], Q6_V_lo_W(hp1), qv1[b + 1u], Q6_V_hi_W(hp1),
                ws0, ws1, xt0 + xb, xs0, xc0, xt1 + xb, xs1, xc1, xt2 + xb, xs2, xc2, h, n_sb, v_03, v_04, v_zero);
        }
        hvx_reduce4_qf32_store_rem(acc[0], acc[1], acc[2], v_zero, out, rows, t0, r + 0u, 3u);
        hvx_reduce4_qf32_store_rem(acc[3], acc[4], acc[5], v_zero, out, rows, t0, r + 1u, 3u);
    }
    if (r < r1) {
        const HVX_Vector *qv = (const HVX_Vector *)(lo2_all + (size_t)r * lo2_stride);
        const HVX_Vector *hv = (const HVX_Vector *)(hi1_all + (size_t)r * hi1_stride);
        const uint16_t *s_row = sc_all + (size_t)r * n_groups;
        HVX_Vector a0 = v_zero, a1 = v_zero, a2 = v_zero;
        for (uint32_t sb = 0; sb < n_sb; sb++) {
            uint32_t b = sb << 2, h = sb << 1, xb = b << 2;
            hvx_q3_sb64_1x3(&a0, &a1, &a2, qv + b, hv + h, 0u, NULL, s_row + (sb << 6), 0u,
                xt0 + xb, xs0, xc0, xt1 + xb, xs1, xc1, xt2 + xb, xs2, xc2, h, sb, v_03, v_04, v_0f, v_zero);
        }
            {
                uint32_t b = n_sb << 2, h = n_sb << 1, xb = b << 2;
                HVX_VectorPair hp = hvx_q3_unpack_hi1(hv[h], v_0f);
                HVX_Vector ws = Q6_V_vand_VV(hvx_load_unaligned(s_row + (n_sb << 6)), v_mask64);
                hvx_q3_tail2_1x3(&a0, &a1, &a2, qv[b + 0u], Q6_V_lo_W(hp), qv[b + 1u], Q6_V_hi_W(hp), ws,
                    xt0 + xb, xs0, xc0, xt1 + xb, xs1, xc1, xt2 + xb, xs2, xc2, h, n_sb, v_03, v_04, v_zero);
            }
        hvx_reduce4_qf32_store_rem(a0, a1, a2, v_zero, out, rows, t0, r, 3u);
    }
}

__attribute__((noinline))
static void run_q3_gemm_b2_even_rem2(
    const uint8_t * __restrict lo2_all, const uint8_t * __restrict hi1_all, const uint16_t * __restrict sc_all,
    float * __restrict out, uint32_t rows, uint32_t r0, uint32_t r1, uint32_t cols, uint32_t t0, uint32_t do_pf
) {
    uint32_t lo2_stride = cols >> 2, hi1_stride = cols >> 3, n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1, n_sb = cols >> 11;
    const int8_t *xb_base = g_ctx.xb_q3_vtcm;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03), v_04 = Q6_Vb_vsplat_R(0x04), v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
    HVX_Vector v_mask64 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 64);
    uint32_t pf_rows = (lo2_stride <= 1024u) ? 8u : 4u;
    if (do_pf && r0 < r1) {
        uint32_t warm = (r1 - r0) < pf_rows ? (r1 - r0) : pf_rows;
        l2fetch_1d(lo2_all + (size_t)r0 * lo2_stride, warm * lo2_stride);
        l2fetch_1d(hi1_all + (size_t)r0 * hi1_stride, warm * hi1_stride);
        l2fetch_1d(sc_all  + (size_t)r0 * n_groups,   warm * sc_row_bytes);
    }
    const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 0u) * XB_Q3_STRIDE_BYTES);
    const HVX_Vector *xt1 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 1u) * XB_Q3_STRIDE_BYTES);
    const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 0u], *xc0 = (const HVX_Vector *)g_xb_q3_sc[t0 + 0u];
    const HVX_Vector *xs1 = (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 1u], *xc1 = (const HVX_Vector *)g_xb_q3_sc[t0 + 1u];
    uint32_t r = r0;
    for (; r + 1u < r1; r += 2u) {
        if (do_pf && ((r - r0) & (pf_rows - 1u)) == 0u && r + pf_rows < r1) {
            uint32_t pf = (r1 - (r + pf_rows)) < pf_rows ? (r1 - (r + pf_rows)) : pf_rows;
            l2fetch_1d(lo2_all + (size_t)(r + pf_rows) * lo2_stride, pf * lo2_stride);
            l2fetch_1d(hi1_all + (size_t)(r + pf_rows) * hi1_stride, pf * hi1_stride);
            l2fetch_1d(sc_all  + (size_t)(r + pf_rows) * n_groups,   pf * sc_row_bytes);
        }
        const HVX_Vector *qv0 = (const HVX_Vector *)(lo2_all + (size_t)(r + 0u) * lo2_stride);
        const HVX_Vector *qv1 = (const HVX_Vector *)(lo2_all + (size_t)(r + 1u) * lo2_stride);
        const HVX_Vector *hv0 = (const HVX_Vector *)(hi1_all + (size_t)(r + 0u) * hi1_stride);
        const HVX_Vector *hv1 = (const HVX_Vector *)(hi1_all + (size_t)(r + 1u) * hi1_stride);
        const uint16_t *s0 = sc_all + (size_t)(r + 0u) * n_groups;
        const uint16_t *s1 = sc_all + (size_t)(r + 1u) * n_groups;
        HVX_Vector acc[4];
        q3_2row_sb_even_2x2(qv0, qv1, hv0, hv1, s0, s1, xt0, xs0, xc0, xt1, xs1, xc1, n_sb, acc);
        {
            uint32_t b = n_sb << 2, h = n_sb << 1, xb = b << 2;
            HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv0[h], v_0f);
            HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv1[h], v_0f);
            HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0 + (n_sb << 6)), v_mask64);
            HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(s1 + (n_sb << 6)), v_mask64);
            hvx_q3_tail2_2x2(&acc[0], &acc[1], &acc[2], &acc[3],
                qv0[b + 0u], Q6_V_lo_W(hp0), qv0[b + 1u], Q6_V_hi_W(hp0),
                qv1[b + 0u], Q6_V_lo_W(hp1), qv1[b + 1u], Q6_V_hi_W(hp1),
                ws0, ws1, xt0 + xb, xs0, xc0, xt1 + xb, xs1, xc1, h, n_sb, v_03, v_04, v_zero);
        }
        hvx_reduce2_qf32_store(acc[0], acc[1], &out[(size_t)(t0 + 0u) * rows + r + 0u], &out[(size_t)(t0 + 1u) * rows + r + 0u]);
        hvx_reduce2_qf32_store(acc[2], acc[3], &out[(size_t)(t0 + 0u) * rows + r + 1u], &out[(size_t)(t0 + 1u) * rows + r + 1u]);
    }
    if (r < r1) {
        const HVX_Vector *qv = (const HVX_Vector *)(lo2_all + (size_t)r * lo2_stride);
        const HVX_Vector *hv = (const HVX_Vector *)(hi1_all + (size_t)r * hi1_stride);
        const uint16_t *s_row = sc_all + (size_t)r * n_groups;
        HVX_Vector a0 = v_zero, a1 = v_zero;
        for (uint32_t sb = 0; sb < n_sb; sb++) {
            uint32_t b = sb << 2, h = sb << 1, xb = b << 2;
            hvx_q3_sb64_1x2(&a0, &a1, qv + b, hv + h, 0u, NULL, s_row + (sb << 6), 0u,
                xt0 + xb, xs0, xc0, xt1 + xb, xs1, xc1, h, sb, v_03, v_04, v_0f, v_zero);
        }
            {
                uint32_t b = n_sb << 2, h = n_sb << 1, xb = b << 2;
                HVX_VectorPair hp = hvx_q3_unpack_hi1(hv[h], v_0f);
                HVX_Vector ws = Q6_V_vand_VV(hvx_load_unaligned(s_row + (n_sb << 6)), v_mask64);
                hvx_q3_tail2_1x2(&a0, &a1, qv[b + 0u], Q6_V_lo_W(hp), qv[b + 1u], Q6_V_hi_W(hp), ws,
                    xt0 + xb, xs0, xc0, xt1 + xb, xs1, xc1, h, n_sb, v_03, v_04, v_zero);
            }
        hvx_reduce2_qf32_store(a0, a1, &out[(size_t)(t0 + 0u) * rows + r], &out[(size_t)(t0 + 1u) * rows + r]);
    }
}

__attribute__((noinline))
static void run_q3_gemm_b1_even_rem2(
    const uint8_t * __restrict lo2_all,
    const uint8_t * __restrict hi1_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t rows, uint32_t r0, uint32_t r1, uint32_t cols, uint32_t t0
) {
    uint32_t lo2_stride = cols >> 2, hi1_stride = cols >> 3, n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1, n_sb = cols >> 11;
    const int8_t *xb_base = g_ctx.xb_q3_vtcm;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03), v_04 = Q6_Vb_vsplat_R(0x04), v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
    (void)sc_row_bytes;
    const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)t0 * XB_Q3_STRIDE_BYTES);
    const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_q3_sum_x7[t0];
    const HVX_Vector *xc0 = (const HVX_Vector *)g_xb_q3_sc[t0];
    for (uint32_t r = r0; r < r1; r++) {
        const HVX_Vector *qv = (const HVX_Vector *)(lo2_all + (size_t)r * lo2_stride);
        const HVX_Vector *hv = (const HVX_Vector *)(hi1_all + (size_t)r * hi1_stride);
        const uint16_t *s_row = sc_all + (size_t)r * n_groups;
        HVX_Vector a0 = v_zero;
        for (uint32_t sb = 0; sb < n_sb; sb++) {
            uint32_t b = sb << 2, h = sb << 1, xb = b << 2;
            HVX_VectorPair hp0 = hvx_q3_unpack_hi1((hv + h)[0], v_0f);
            HVX_Vector d0 = hvx_q3_dot16((qv)[b + 0u], Q6_V_lo_W(hp0), xt0[xb + 0u], xt0[xb + 1u], xt0[xb + 2u], xt0[xb + 3u], v_03, v_04, v_zero);
            HVX_Vector d1 = hvx_q3_dot16((qv)[b + 1u], Q6_V_hi_W(hp0), xt0[xb + 4u], xt0[xb + 5u], xt0[xb + 6u], xt0[xb + 7u], v_03, v_04, v_zero);
            HVX_Vector dl = hvx_deal_add_w(d1, d0);
            dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs0[h + 0u]);
            HVX_VectorPair hp1 = hvx_q3_unpack_hi1((hv + h)[1], v_0f);
            HVX_Vector d2 = hvx_q3_dot16((qv)[b + 2u], Q6_V_lo_W(hp1), xt0[xb + 8u], xt0[xb + 9u], xt0[xb + 10u], xt0[xb + 11u], v_03, v_04, v_zero);
            HVX_Vector d3 = hvx_q3_dot16((qv)[b + 3u], Q6_V_hi_W(hp1), xt0[xb + 12u], xt0[xb + 13u], xt0[xb + 14u], xt0[xb + 15u], v_03, v_04, v_zero);
            HVX_Vector dh = hvx_deal_add_w(d3, d2);
            dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs0[h + 1u]);
            HVX_Vector w_sc = 0u ? *(const HVX_Vector *)(s_row + (sb << 6)) : hvx_load_unaligned(s_row + (sb << 6));
            a0 = hvx_q3_fold64(a0, dl, dh, w_sc, xc0[sb]);
        }
        AEGON_HVX_PTR_BARRIER3(xt0, xs0, xc0);
        {
            uint32_t b = n_sb << 2, h = n_sb << 1, xb = b << 2;
            HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv[h], v_0f);
            HVX_Vector d0 = hvx_q3_dot16(qv[b + 0u], Q6_V_lo_W(hp0), xt0[xb + 0u], xt0[xb + 1u], xt0[xb + 2u], xt0[xb + 3u], v_03, v_04, v_zero);
            HVX_Vector d1 = hvx_q3_dot16(qv[b + 1u], Q6_V_hi_W(hp0), xt0[xb + 4u], xt0[xb + 5u], xt0[xb + 6u], xt0[xb + 7u], v_03, v_04, v_zero);
            HVX_Vector dl = hvx_deal_add_w(d1, d0);
            dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs0[h]);
            HVX_Vector w_sc = Q6_V_vand_VV(hvx_load_unaligned(s_row + (n_sb << 6)), Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 64));
            a0 = hvx_q3_fold64(a0, dl, v_zero, w_sc, xc0[n_sb]);
        }
        out[(size_t)t0 * rows + (r)] = hvx_reduce_qf32_scalar(a0);
    }
}

__attribute__((noinline))
static void run_q3_gemm_batch_even_rem2(
    const uint8_t * __restrict lo2_all, const uint8_t * __restrict hi1_all, const uint16_t * __restrict sc_all,
    float * __restrict out, uint32_t rows, uint32_t r0, uint32_t r1, uint32_t cols, uint32_t batch, HVX_Vector v_tail_mask, uint32_t do_pf
) {
    (void)v_tail_mask;
    uint32_t batch4 = batch & ~3u;
    uint32_t rem_t = batch & 3u;
    if (batch4 > 0u) run_q3_gemm_b4_even_rem2(lo2_all, hi1_all, sc_all, out, rows, r0, r1, cols, batch4, do_pf);
    if (rem_t == 2u)      run_q3_gemm_b2_even_rem2(lo2_all, hi1_all, sc_all, out, rows, r0, r1, cols, batch4, batch4 == 0u ? do_pf : 0u);
    else if (rem_t == 3u) run_q3_gemm_b3_even_rem2(lo2_all, hi1_all, sc_all, out, rows, r0, r1, cols, batch4, batch4 == 0u ? do_pf : 0u);
    else if (rem_t == 1u) run_q3_gemm_b1_even_rem2(lo2_all, hi1_all, sc_all, out, rows, r0, r1, cols, batch4);
}

__attribute__((noinline))
static void run_q3_gemm_b1_odd_rem1(
    const uint8_t * __restrict lo2_all,
    const uint8_t * __restrict hi1_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t rows, uint32_t r0, uint32_t r1, uint32_t cols, uint32_t t0
) {
    uint32_t lo2_stride = cols >> 2, hi1_stride = cols >> 3, n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1, n_hvx = cols >> 9, n_sb = n_hvx >> 2, m = n_hvx >> 1;
    const int8_t *xb_base = g_ctx.xb_q3_vtcm;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03), v_04 = Q6_Vb_vsplat_R(0x04), v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
    (void)sc_row_bytes;
    const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)t0 * XB_Q3_STRIDE_BYTES);
    const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_q3_sum_x7[t0];
    const HVX_Vector *xc0 = (const HVX_Vector *)g_xb_q3_sc[t0];
    for (uint32_t r = r0; r + 1u < r1; r += 2u) {
        const HVX_Vector *qv0 = (const HVX_Vector *)(lo2_all + (size_t)(r + 0u) * lo2_stride);
        const HVX_Vector *qv1 = (const HVX_Vector *)(lo2_all + (size_t)(r + 1u) * lo2_stride);
        const HVX_Vector *hv_pair = (const HVX_Vector *)(hi1_all + (size_t)r * hi1_stride);
        const uint16_t *s0 = sc_all + (size_t)(r + 0u) * n_groups;
        const uint16_t *s1 = sc_all + (size_t)(r + 1u) * n_groups;
        // ---- Row r (even) ----
        HVX_Vector a0 = v_zero;
        for (uint32_t sb = 0; sb < n_sb; sb++) {
            uint32_t b = sb << 2, h = sb << 1, xb = b << 2;
            HVX_VectorPair hp0 = hvx_q3_unpack_hi1((hv_pair + h)[0], v_0f);
            HVX_Vector d0 = hvx_q3_dot16((qv0)[b + 0u], Q6_V_lo_W(hp0), xt0[xb + 0u], xt0[xb + 1u], xt0[xb + 2u], xt0[xb + 3u], v_03, v_04, v_zero);
            HVX_Vector d1 = hvx_q3_dot16((qv0)[b + 1u], Q6_V_hi_W(hp0), xt0[xb + 4u], xt0[xb + 5u], xt0[xb + 6u], xt0[xb + 7u], v_03, v_04, v_zero);
            HVX_Vector dl = hvx_deal_add_w(d1, d0);
            dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs0[h + 0u]);
            HVX_VectorPair hp1 = hvx_q3_unpack_hi1((hv_pair + h)[1], v_0f);
            HVX_Vector d2 = hvx_q3_dot16((qv0)[b + 2u], Q6_V_lo_W(hp1), xt0[xb + 8u], xt0[xb + 9u], xt0[xb + 10u], xt0[xb + 11u], v_03, v_04, v_zero);
            HVX_Vector d3 = hvx_q3_dot16((qv0)[b + 3u], Q6_V_hi_W(hp1), xt0[xb + 12u], xt0[xb + 13u], xt0[xb + 14u], xt0[xb + 15u], v_03, v_04, v_zero);
            HVX_Vector dh = hvx_deal_add_w(d3, d2);
            dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs0[h + 1u]);
            HVX_Vector w_sc = 0u ? *(const HVX_Vector *)(s0 + (sb << 6)) : hvx_load_unaligned(s0 + (sb << 6));
            a0 = hvx_q3_fold64(a0, dl, dh, w_sc, xc0[sb]);
        }
        HVX_Vector hb_carry;
        AEGON_HVX_PTR_BARRIER3(xt0, xs0, xc0);
        {
            uint32_t b = n_sb << 2, h = n_sb << 1, xb = b << 2;
            HVX_VectorPair hpm = hvx_q3_unpack_hi1(hv_pair[m], v_0f);
            hb_carry = Q6_V_hi_W(hpm);
            HVX_Vector hb_t = Q6_V_lo_W(hpm);
            HVX_Vector d0 = hvx_q3_dot16(qv0[b + 0u], hb_t, xt0[xb + 0u], xt0[xb + 1u], xt0[xb + 2u], xt0[xb + 3u], v_03, v_04, v_zero);
            HVX_Vector dl = hvx_deal_add_w(v_zero, d0);
            dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs0[h]);
            HVX_Vector w_sc = Q6_V_vand_VV(hvx_load_unaligned(s0 + (n_sb << 6)), Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 96));
            a0 = hvx_q3_fold64(a0, dl, v_zero, w_sc, xc0[n_sb]);
        }
        out[(size_t)t0 * rows + (r + 0u)] = hvx_reduce_qf32_scalar(a0);
        // ---- Row r+1 (odd) ----
        AEGON_HVX_PTR_BARRIER3(xt0, xs0, xc0);
        a0 = v_zero;
        uint32_t hi_idx = m + 1u;
        for (uint32_t sb = 0; sb < n_sb; sb++) {
            uint32_t b = sb << 2, h = sb << 1, xb = b << 2;
            HVX_VectorPair hp0 = hvx_q3_unpack_hi1((hv_pair + hi_idx)[0], v_0f);
            HVX_Vector d0 = hvx_q3_dot16((qv1)[b + 0u], hb_carry,       xt0[xb + 0u], xt0[xb + 1u], xt0[xb + 2u], xt0[xb + 3u], v_03, v_04, v_zero);
            HVX_Vector d1 = hvx_q3_dot16((qv1)[b + 1u], Q6_V_lo_W(hp0), xt0[xb + 4u], xt0[xb + 5u], xt0[xb + 6u], xt0[xb + 7u], v_03, v_04, v_zero);
            HVX_Vector dl = hvx_deal_add_w(d1, d0);
            dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs0[h + 0u]);
            HVX_VectorPair hp1 = hvx_q3_unpack_hi1((hv_pair + hi_idx)[1], v_0f);
            HVX_Vector d2 = hvx_q3_dot16((qv1)[b + 2u], Q6_V_hi_W(hp0), xt0[xb + 8u], xt0[xb + 9u], xt0[xb + 10u], xt0[xb + 11u], v_03, v_04, v_zero);
            HVX_Vector d3 = hvx_q3_dot16((qv1)[b + 3u], Q6_V_lo_W(hp1), xt0[xb + 12u], xt0[xb + 13u], xt0[xb + 14u], xt0[xb + 15u], v_03, v_04, v_zero);
            hb_carry = Q6_V_hi_W(hp1);
            HVX_Vector dh = hvx_deal_add_w(d3, d2);
            dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs0[h + 1u]);
            a0 = hvx_q3_fold64(a0, dl, dh, hvx_load_unaligned(s1 + (sb << 6)), xc0[sb]);
            hi_idx += 2u;
        }
        AEGON_HVX_PTR_BARRIER3(xt0, xs0, xc0);
        {
            uint32_t b = n_sb << 2, h = n_sb << 1, xb = b << 2;
            HVX_Vector hb_t = hb_carry;
            HVX_Vector d0 = hvx_q3_dot16(qv1[b + 0u], hb_t, xt0[xb + 0u], xt0[xb + 1u], xt0[xb + 2u], xt0[xb + 3u], v_03, v_04, v_zero);
            HVX_Vector dl = hvx_deal_add_w(v_zero, d0);
            dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs0[h]);
            HVX_Vector w_sc = Q6_V_vand_VV(hvx_load_unaligned(s1 + (n_sb << 6)), Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 96));
            a0 = hvx_q3_fold64(a0, dl, v_zero, w_sc, xc0[n_sb]);
        }
        out[(size_t)t0 * rows + (r + 1u)] = hvx_reduce_qf32_scalar(a0);
    }
}

__attribute__((noinline))
static void run_q3_gemm_b1_odd_rem3(
    const uint8_t * __restrict lo2_all,
    const uint8_t * __restrict hi1_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t rows, uint32_t r0, uint32_t r1, uint32_t cols, uint32_t t0
) {
    uint32_t lo2_stride = cols >> 2, hi1_stride = cols >> 3, n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1, n_hvx = cols >> 9, n_sb = n_hvx >> 2, m = n_hvx >> 1;
    const int8_t *xb_base = g_ctx.xb_q3_vtcm;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03), v_04 = Q6_Vb_vsplat_R(0x04), v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
    (void)sc_row_bytes;
    const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)t0 * XB_Q3_STRIDE_BYTES);
    const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_q3_sum_x7[t0];
    const HVX_Vector *xc0 = (const HVX_Vector *)g_xb_q3_sc[t0];
    for (uint32_t r = r0; r + 1u < r1; r += 2u) {
        const HVX_Vector *qv0 = (const HVX_Vector *)(lo2_all + (size_t)(r + 0u) * lo2_stride);
        const HVX_Vector *qv1 = (const HVX_Vector *)(lo2_all + (size_t)(r + 1u) * lo2_stride);
        const HVX_Vector *hv_pair = (const HVX_Vector *)(hi1_all + (size_t)r * hi1_stride);
        const uint16_t *s0 = sc_all + (size_t)(r + 0u) * n_groups;
        const uint16_t *s1 = sc_all + (size_t)(r + 1u) * n_groups;
        // ---- Row r (even) ----
        HVX_Vector a0 = v_zero;
        for (uint32_t sb = 0; sb < n_sb; sb++) {
            uint32_t b = sb << 2, h = sb << 1, xb = b << 2;
            HVX_VectorPair hp0 = hvx_q3_unpack_hi1((hv_pair + h)[0], v_0f);
            HVX_Vector d0 = hvx_q3_dot16((qv0)[b + 0u], Q6_V_lo_W(hp0), xt0[xb + 0u], xt0[xb + 1u], xt0[xb + 2u], xt0[xb + 3u], v_03, v_04, v_zero);
            HVX_Vector d1 = hvx_q3_dot16((qv0)[b + 1u], Q6_V_hi_W(hp0), xt0[xb + 4u], xt0[xb + 5u], xt0[xb + 6u], xt0[xb + 7u], v_03, v_04, v_zero);
            HVX_Vector dl = hvx_deal_add_w(d1, d0);
            dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs0[h + 0u]);
            HVX_VectorPair hp1 = hvx_q3_unpack_hi1((hv_pair + h)[1], v_0f);
            HVX_Vector d2 = hvx_q3_dot16((qv0)[b + 2u], Q6_V_lo_W(hp1), xt0[xb + 8u], xt0[xb + 9u], xt0[xb + 10u], xt0[xb + 11u], v_03, v_04, v_zero);
            HVX_Vector d3 = hvx_q3_dot16((qv0)[b + 3u], Q6_V_hi_W(hp1), xt0[xb + 12u], xt0[xb + 13u], xt0[xb + 14u], xt0[xb + 15u], v_03, v_04, v_zero);
            HVX_Vector dh = hvx_deal_add_w(d3, d2);
            dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs0[h + 1u]);
            HVX_Vector w_sc = 0u ? *(const HVX_Vector *)(s0 + (sb << 6)) : hvx_load_unaligned(s0 + (sb << 6));
            a0 = hvx_q3_fold64(a0, dl, dh, w_sc, xc0[sb]);
        }
        HVX_Vector hb_carry;
        AEGON_HVX_PTR_BARRIER3(xt0, xs0, xc0);
        {
            uint32_t b = n_sb << 2, h = n_sb << 1, xb = b << 2;
            HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv_pair[m - 1u], v_0f);
            HVX_VectorPair hpm = hvx_q3_unpack_hi1(hv_pair[m], v_0f);
            hb_carry = Q6_V_hi_W(hpm);
            HVX_Vector hb0 = Q6_V_lo_W(hp0), hb1 = Q6_V_hi_W(hp0), hb2 = Q6_V_lo_W(hpm);
            HVX_Vector d0 = hvx_q3_dot16(qv0[b + 0u], hb0, xt0[xb + 0u], xt0[xb + 1u], xt0[xb + 2u], xt0[xb + 3u], v_03, v_04, v_zero);
            HVX_Vector d1 = hvx_q3_dot16(qv0[b + 1u], hb1, xt0[xb + 4u], xt0[xb + 5u], xt0[xb + 6u], xt0[xb + 7u], v_03, v_04, v_zero);
            HVX_Vector dl = hvx_deal_add_w(d1, d0);
            dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs0[h + 0u]);
            HVX_Vector d2 = hvx_q3_dot16(qv0[b + 2u], hb2, xt0[xb + 8u], xt0[xb + 9u], xt0[xb + 10u], xt0[xb + 11u], v_03, v_04, v_zero);
            HVX_Vector dh = hvx_deal_add_w(v_zero, d2);
            dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs0[h + 1u]);
            HVX_Vector w_sc = Q6_V_vand_VV(hvx_load_unaligned(s0 + (n_sb << 6)), Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 32));
            a0 = hvx_q3_fold64(a0, dl, dh, w_sc, xc0[n_sb]);
        }
        out[(size_t)t0 * rows + (r + 0u)] = hvx_reduce_qf32_scalar(a0);
        // ---- Row r+1 (odd) ----
        AEGON_HVX_PTR_BARRIER3(xt0, xs0, xc0);
        a0 = v_zero;
        uint32_t hi_idx = m + 1u;
        for (uint32_t sb = 0; sb < n_sb; sb++) {
            uint32_t b = sb << 2, h = sb << 1, xb = b << 2;
            HVX_VectorPair hp0 = hvx_q3_unpack_hi1((hv_pair + hi_idx)[0], v_0f);
            HVX_Vector d0 = hvx_q3_dot16((qv1)[b + 0u], hb_carry,       xt0[xb + 0u], xt0[xb + 1u], xt0[xb + 2u], xt0[xb + 3u], v_03, v_04, v_zero);
            HVX_Vector d1 = hvx_q3_dot16((qv1)[b + 1u], Q6_V_lo_W(hp0), xt0[xb + 4u], xt0[xb + 5u], xt0[xb + 6u], xt0[xb + 7u], v_03, v_04, v_zero);
            HVX_Vector dl = hvx_deal_add_w(d1, d0);
            dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs0[h + 0u]);
            HVX_VectorPair hp1 = hvx_q3_unpack_hi1((hv_pair + hi_idx)[1], v_0f);
            HVX_Vector d2 = hvx_q3_dot16((qv1)[b + 2u], Q6_V_hi_W(hp0), xt0[xb + 8u], xt0[xb + 9u], xt0[xb + 10u], xt0[xb + 11u], v_03, v_04, v_zero);
            HVX_Vector d3 = hvx_q3_dot16((qv1)[b + 3u], Q6_V_lo_W(hp1), xt0[xb + 12u], xt0[xb + 13u], xt0[xb + 14u], xt0[xb + 15u], v_03, v_04, v_zero);
            hb_carry = Q6_V_hi_W(hp1);
            HVX_Vector dh = hvx_deal_add_w(d3, d2);
            dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs0[h + 1u]);
            a0 = hvx_q3_fold64(a0, dl, dh, hvx_load_unaligned(s1 + (sb << 6)), xc0[sb]);
            hi_idx += 2u;
        }
        AEGON_HVX_PTR_BARRIER3(xt0, xs0, xc0);
        {
            uint32_t b = n_sb << 2, h = n_sb << 1, xb = b << 2;
            HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv_pair[hi_idx], v_0f);
            HVX_Vector hb0 = hb_carry, hb1 = Q6_V_lo_W(hp0), hb2 = Q6_V_hi_W(hp0);
            HVX_Vector d0 = hvx_q3_dot16(qv1[b + 0u], hb0, xt0[xb + 0u], xt0[xb + 1u], xt0[xb + 2u], xt0[xb + 3u], v_03, v_04, v_zero);
            HVX_Vector d1 = hvx_q3_dot16(qv1[b + 1u], hb1, xt0[xb + 4u], xt0[xb + 5u], xt0[xb + 6u], xt0[xb + 7u], v_03, v_04, v_zero);
            HVX_Vector dl = hvx_deal_add_w(d1, d0);
            dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs0[h + 0u]);
            HVX_Vector d2 = hvx_q3_dot16(qv1[b + 2u], hb2, xt0[xb + 8u], xt0[xb + 9u], xt0[xb + 10u], xt0[xb + 11u], v_03, v_04, v_zero);
            HVX_Vector dh = hvx_deal_add_w(v_zero, d2);
            dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs0[h + 1u]);
            HVX_Vector w_sc = Q6_V_vand_VV(hvx_load_unaligned(s1 + (n_sb << 6)), Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 32));
            a0 = hvx_q3_fold64(a0, dl, dh, w_sc, xc0[n_sb]);
        }
        out[(size_t)t0 * rows + (r + 1u)] = hvx_reduce_qf32_scalar(a0);
    }
}

__attribute__((noinline))
static void run_q3_gemm_batch_2row_odd_paired(
    const uint8_t * __restrict lo2_all, const uint8_t * __restrict hi1_all, const uint16_t * __restrict sc_all,
    float * __restrict out, uint32_t rows, uint32_t r0, uint32_t r1, uint32_t cols, uint32_t batch, HVX_Vector v_tail_mask, uint32_t do_pf
) {
    (void)v_tail_mask;
    uint32_t lo2_stride = cols >> 2, hi1_stride = cols >> 3, n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1, n_hvx = cols >> 9, n_sb = n_hvx >> 2, rem = n_hvx & 3u, m = n_hvx >> 1;
    const int8_t *xb_base = g_ctx.xb_q3_vtcm;
    uint32_t batch4 = batch & ~3u;
    uint32_t rem_t = batch & 3u;

    if (cols == 2560u || cols == 1536u) {
        uint32_t chunk_rows = do_pf ? 16u : (r1 - r0);
        if (do_pf && r0 < r1) {
            uint32_t warm = (r1 - r0) < 16u ? (r1 - r0) : 16u;
            l2fetch_1d(lo2_all + (size_t)r0 * lo2_stride, warm * lo2_stride);
            l2fetch_1d(hi1_all + (size_t)r0 * hi1_stride, warm * hi1_stride);
            l2fetch_1d(sc_all  + (size_t)r0 * n_groups,   warm * sc_row_bytes);
        }
        for (uint32_t rc = r0; rc + 1u < r1; rc += chunk_rows) {
            uint32_t rc_end = rc + chunk_rows;
            if (rc_end > r1) rc_end = r1;
            uint32_t n_pairs = (rc_end - rc) >> 1;
            if (do_pf && rc_end < r1) {
                uint32_t pf = (r1 - rc_end) < 16u ? (r1 - rc_end) : 16u;
                l2fetch_1d(lo2_all + (size_t)rc_end * lo2_stride, pf * lo2_stride);
                l2fetch_1d(hi1_all + (size_t)rc_end * hi1_stride, pf * hi1_stride);
                l2fetch_1d(sc_all  + (size_t)rc_end * n_groups,   pf * sc_row_bytes);
            }
            const HVX_Vector *qv = (const HVX_Vector *)(lo2_all + (size_t)rc * lo2_stride);
            const HVX_Vector *hv = (const HVX_Vector *)(hi1_all + (size_t)rc * hi1_stride);
            const uint16_t   *sc = sc_all + (size_t)rc * n_groups;
            for (uint32_t t0 = 0u; t0 < batch4; t0 += 4u) {
                const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 0u) * XB_Q3_STRIDE_BYTES);
                const HVX_Vector *xt1 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 1u) * XB_Q3_STRIDE_BYTES);
                const HVX_Vector *xt2 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 2u) * XB_Q3_STRIDE_BYTES);
                const HVX_Vector *xt3 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 3u) * XB_Q3_STRIDE_BYTES);
                const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 0u], *xc0 = (const HVX_Vector *)g_xb_q3_sc[t0 + 0u];
                const HVX_Vector *xs1 = (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 1u], *xc1 = (const HVX_Vector *)g_xb_q3_sc[t0 + 1u];
                const HVX_Vector *xs2 = (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 2u], *xc2 = (const HVX_Vector *)g_xb_q3_sc[t0 + 2u];
                const HVX_Vector *xs3 = (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 3u], *xc3 = (const HVX_Vector *)g_xb_q3_sc[t0 + 3u];
                if (cols == 2560u) q3_2row_2560_2x4_loop(qv, hv, sc, xt0, xs0, xc0, xt1, xs1, xc1, xt2, xs2, xc2, xt3, xs3, xc3, n_pairs, out, rows, t0, rc);
                else               q3_2row_1536_2x4_loop(qv, hv, sc, xt0, xs0, xc0, xt1, xs1, xc1, xt2, xs2, xc2, xt3, xs3, xc3, n_pairs, out, rows, t0, rc);
            }
            if (rem_t == 3u) {
                uint32_t t0 = batch4;
                const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 0u) * XB_Q3_STRIDE_BYTES);
                const HVX_Vector *xt1 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 1u) * XB_Q3_STRIDE_BYTES);
                const HVX_Vector *xt2 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 2u) * XB_Q3_STRIDE_BYTES);
                const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 0u], *xc0 = (const HVX_Vector *)g_xb_q3_sc[t0 + 0u];
                const HVX_Vector *xs1 = (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 1u], *xc1 = (const HVX_Vector *)g_xb_q3_sc[t0 + 1u];
                const HVX_Vector *xs2 = (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 2u], *xc2 = (const HVX_Vector *)g_xb_q3_sc[t0 + 2u];
                if (cols == 2560u) q3_2row_2560_2x3_loop(qv, hv, sc, xt0, xs0, xc0, xt1, xs1, xc1, xt2, xs2, xc2, n_pairs, out, rows, t0, rc);
                else               q3_2row_1536_2x3_loop(qv, hv, sc, xt0, xs0, xc0, xt1, xs1, xc1, xt2, xs2, xc2, n_pairs, out, rows, t0, rc);
            } else if (rem_t == 2u) {
                uint32_t t0 = batch4;
                const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 0u) * XB_Q3_STRIDE_BYTES);
                const HVX_Vector *xt1 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 1u) * XB_Q3_STRIDE_BYTES);
                const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 0u], *xc0 = (const HVX_Vector *)g_xb_q3_sc[t0 + 0u];
                const HVX_Vector *xs1 = (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 1u], *xc1 = (const HVX_Vector *)g_xb_q3_sc[t0 + 1u];
                if (cols == 2560u) q3_2row_2560_2x2_loop(qv, hv, sc, xt0, xs0, xc0, xt1, xs1, xc1, n_pairs, out, rows, t0, rc);
                else               q3_2row_1536_2x2_loop(qv, hv, sc, xt0, xs0, xc0, xt1, xs1, xc1, n_pairs, out, rows, t0, rc);
            }
        }
        if (rem_t == 1u) {
            if (rem == 1u) run_q3_gemm_b1_odd_rem1(lo2_all, hi1_all, sc_all, out, rows, r0, r1, cols, batch4);
            else           run_q3_gemm_b1_odd_rem3(lo2_all, hi1_all, sc_all, out, rows, r0, r1, cols, batch4);
        }
        return;
    }

    if (do_pf && r0 < r1) {
        uint32_t warm = (r1 - r0) < 16u ? (r1 - r0) : 16u;
        l2fetch_1d(lo2_all + (size_t)r0 * lo2_stride, warm * lo2_stride);
        l2fetch_1d(hi1_all + (size_t)r0 * hi1_stride, warm * hi1_stride);
        l2fetch_1d(sc_all  + (size_t)r0 * n_groups,   warm * sc_row_bytes);
    }
    for (uint32_t r = r0; r + 1u < r1; r += 2u) {
        if (do_pf && ((r - r0) & 15u) == 0u && r + 16u < r1) {
            uint32_t pf = (r1 - (r + 16u)) < 16u ? (r1 - (r + 16u)) : 16u;
            l2fetch_1d(lo2_all + (size_t)(r + 16u) * lo2_stride, pf * lo2_stride);
            l2fetch_1d(hi1_all + (size_t)(r + 16u) * hi1_stride, pf * hi1_stride);
            l2fetch_1d(sc_all  + (size_t)(r + 16u) * n_groups,   pf * sc_row_bytes);
        }
        const HVX_Vector *qv0 = (const HVX_Vector *)(lo2_all + (size_t)(r + 0u) * lo2_stride);
        const HVX_Vector *qv1 = (const HVX_Vector *)(lo2_all + (size_t)(r + 1u) * lo2_stride);
        const HVX_Vector *hv_pair = (const HVX_Vector *)(hi1_all + (size_t)r * hi1_stride);
        const uint16_t *s0 = sc_all + (size_t)(r + 0u) * n_groups;
        const uint16_t *s1 = sc_all + (size_t)(r + 1u) * n_groups;
        for (uint32_t t0 = 0u; t0 < batch4; t0 += 4u) {
            q3_2row_odd_gen_2x4_core(qv0, qv1, hv_pair, s0, s1,
                (const HVX_Vector *)(xb_base + (size_t)(t0 + 0u) * XB_Q3_STRIDE_BYTES), (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 0u], (const HVX_Vector *)g_xb_q3_sc[t0 + 0u],
                (const HVX_Vector *)(xb_base + (size_t)(t0 + 1u) * XB_Q3_STRIDE_BYTES), (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 1u], (const HVX_Vector *)g_xb_q3_sc[t0 + 1u],
                (const HVX_Vector *)(xb_base + (size_t)(t0 + 2u) * XB_Q3_STRIDE_BYTES), (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 2u], (const HVX_Vector *)g_xb_q3_sc[t0 + 2u],
                (const HVX_Vector *)(xb_base + (size_t)(t0 + 3u) * XB_Q3_STRIDE_BYTES), (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 3u], (const HVX_Vector *)g_xb_q3_sc[t0 + 3u],
                n_sb, m, rem, out, rows, t0, r);
        }
        if (rem_t == 3u) {
            uint32_t t0 = batch4;
            q3_2row_odd_gen_2x3_core(qv0, qv1, hv_pair, s0, s1,
                (const HVX_Vector *)(xb_base + (size_t)(t0 + 0u) * XB_Q3_STRIDE_BYTES), (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 0u], (const HVX_Vector *)g_xb_q3_sc[t0 + 0u],
                (const HVX_Vector *)(xb_base + (size_t)(t0 + 1u) * XB_Q3_STRIDE_BYTES), (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 1u], (const HVX_Vector *)g_xb_q3_sc[t0 + 1u],
                (const HVX_Vector *)(xb_base + (size_t)(t0 + 2u) * XB_Q3_STRIDE_BYTES), (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 2u], (const HVX_Vector *)g_xb_q3_sc[t0 + 2u],
                n_sb, m, rem, out, rows, t0, r);
        } else if (rem_t == 2u) {
            uint32_t t0 = batch4;
            q3_2row_odd_gen_2x2_core(qv0, qv1, hv_pair, s0, s1,
                (const HVX_Vector *)(xb_base + (size_t)(t0 + 0u) * XB_Q3_STRIDE_BYTES), (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 0u], (const HVX_Vector *)g_xb_q3_sc[t0 + 0u],
                (const HVX_Vector *)(xb_base + (size_t)(t0 + 1u) * XB_Q3_STRIDE_BYTES), (const HVX_Vector *)g_xb_q3_sum_x7[t0 + 1u], (const HVX_Vector *)g_xb_q3_sc[t0 + 1u],
                n_sb, m, rem, out, rows, t0, r);
        }
    }
    if (rem_t == 1u) {
        if (rem == 1u) run_q3_gemm_b1_odd_rem1(lo2_all, hi1_all, sc_all, out, rows, r0, r1, cols, batch4);
        else           run_q3_gemm_b1_odd_rem3(lo2_all, hi1_all, sc_all, out, rows, r0, r1, cols, batch4);
    }
}

// Boundary-safe batched Q3_G32 single-row helper for the final 1..2 rows when rem > 0.
__attribute__((noinline))
static void run_q3_gemm_batch_row_safe(
    const uint8_t * __restrict lo2_row,
    const uint8_t * __restrict hi1_row,
    const uint16_t * __restrict sc_row,
    float * __restrict out,
    uint32_t rows, uint32_t r, uint32_t cols, uint32_t batch, uint64_t * __restrict pad64
) {
    uint32_t n_hvx = cols >> 9;
    uint32_t n_sb = n_hvx >> 2;
    uint32_t rem = n_hvx & 3u;
    const HVX_Vector *qv = (const HVX_Vector *)lo2_row;
    const int8_t *xb_base = g_ctx.xb_q3_vtcm;

    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    for (uint32_t t = 0; t < batch; t++) {
        const HVX_Vector *xt = (const HVX_Vector *)(xb_base + (size_t)t * XB_Q3_STRIDE_BYTES);
        const HVX_Vector *xs = (const HVX_Vector *)g_xb_q3_sum_x7[t];
        const HVX_Vector *xc = (const HVX_Vector *)g_xb_q3_sc[t];
        HVX_Vector acc = v_zero;
        for (uint32_t sb = 0; sb < n_sb; sb++) {
            uint32_t b = sb << 2, h = sb << 1, xb = b << 2;
            HVX_Vector H0 = hvx_load_tail_u64_safe(hi1_row + ((size_t)h << 7), 16u, pad64, v_zero);
            HVX_VectorPair hp0 = hvx_q3_unpack_hi1(H0, v_0f);
            HVX_Vector d0 = hvx_q3_dot16_vtcm(qv[b + 0u], Q6_V_lo_W(hp0), xt + xb + 0u, v_03, v_04, v_zero);
            HVX_Vector d1 = hvx_q3_dot16_vtcm(qv[b + 1u], Q6_V_hi_W(hp0), xt + xb + 4u, v_03, v_04, v_zero);
            HVX_Vector dl = hvx_deal_add_w(d1, d0);
            dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs[h + 0u]);

            HVX_Vector H1 = hvx_load_tail_u64_safe(hi1_row + ((size_t)(h + 1u) << 7), 16u, pad64, v_zero);
            HVX_VectorPair hp1 = hvx_q3_unpack_hi1(H1, v_0f);
            HVX_Vector d2 = hvx_q3_dot16_vtcm(qv[b + 2u], Q6_V_lo_W(hp1), xt + xb + 8u, v_03, v_04, v_zero);
            HVX_Vector d3 = hvx_q3_dot16_vtcm(qv[b + 3u], Q6_V_hi_W(hp1), xt + xb + 12u, v_03, v_04, v_zero);
            HVX_Vector dh = hvx_deal_add_w(d3, d2);
            dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs[h + 1u]);

            HVX_Vector w_sc = hvx_load_tail_u64_safe(sc_row + (sb << 6), 16u, pad64, v_zero);
            acc = hvx_q3_fold64(acc, dl, dh, w_sc, xc[sb]);
        }
        if (rem > 0u) {
            uint32_t b = n_sb << 2, h = n_sb << 1, xb = b << 2;
            HVX_Vector H0 = hvx_load_tail_u64_safe(hi1_row + ((size_t)h << 7), (rem >= 2u) ? 16u : 8u, pad64, v_zero);
            HVX_VectorPair hp0 = hvx_q3_unpack_hi1(H0, v_0f);
            HVX_Vector d0 = hvx_q3_dot16_vtcm(qv[b + 0u], Q6_V_lo_W(hp0), xt + xb + 0u, v_03, v_04, v_zero);
            HVX_Vector d1 = (rem >= 2u)
                ? hvx_q3_dot16_vtcm(qv[b + 1u], Q6_V_hi_W(hp0), xt + xb + 4u, v_03, v_04, v_zero)
                : v_zero;
            HVX_Vector dl = hvx_deal_add_w(d1, d0);
            dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs[h + 0u]);

            HVX_Vector dh = v_zero;
            if (rem >= 3u) {
                HVX_Vector H1 = hvx_load_tail_u64_safe(hi1_row + ((size_t)(h + 1u) << 7), 8u, pad64, v_zero);
                HVX_VectorPair hp1 = hvx_q3_unpack_hi1(H1, v_0f);
                HVX_Vector d2 = hvx_q3_dot16_vtcm(qv[b + 2u], Q6_V_lo_W(hp1), xt + xb + 8u, v_03, v_04, v_zero);
                dh = hvx_deal_add_w(v_zero, d2);
                dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs[h + 1u]);
            }
            HVX_Vector w_sc = hvx_load_tail_u64_safe(sc_row + (n_sb << 6), rem << 2, pad64, v_zero);
            acc = hvx_q3_fold64(acc, dl, dh, w_sc, xc[n_sb]);
        }
        out[(size_t)t * rows + r] = hvx_reduce_qf32_scalar(acc);
    }
}

// Core batched Q3_G32 GEMM range runner (shared by DDR l2fetch path and VTCM UDMA tiles).
// Requires `r0` to be EVEN when `rem == 1 || rem == 3` so `hi1_all + r0*hi1_stride` is 128B aligned.
__attribute__((noinline))
static void run_q3_gemm_batch_range_core(
    const uint8_t * __restrict lo2_all,
    const uint8_t * __restrict hi1_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t out_stride, uint32_t r0, uint32_t r1, uint32_t r1_fast,
    uint32_t cols, uint32_t batch, uint64_t * __restrict pad64, uint32_t do_pf
) {
    uint32_t lo2_stride = cols >> 2;
    uint32_t hi1_stride = cols >> 3;
    uint32_t n_groups = cols >> 5;
    uint32_t n_hvx = cols >> 9;
    uint32_t rem = n_hvx & 3u;

    if (rem == 0u) {
        run_q3_gemm_batch_even_aligned(lo2_all, hi1_all, sc_all, out, out_stride, r0, r1, cols, batch, do_pf);
        return;
    }

    HVX_Vector v_tail_mask = hvx_make_tail_mask_q3_pad(rem, pad64);

    if (rem == 2u) {
        if (r1_fast > r0) {
            run_q3_gemm_batch_even_rem2(lo2_all, hi1_all, sc_all, out, out_stride, r0, r1_fast, cols, batch, v_tail_mask, do_pf);
        }
        for (uint32_t r = r1_fast; r < r1; r++) {
            run_q3_gemm_batch_row_safe(
                lo2_all + (size_t)r * lo2_stride,
                hi1_all + (size_t)r * hi1_stride,
                sc_all  + (size_t)r * n_groups,
                out, out_stride, r, cols, batch, pad64
            );
        }
    } else {
        uint32_t r1_even = r1_fast & ~1u;
        if (r1_even < r0) r1_even = r0;
        if (r1_even > r0) {
            run_q3_gemm_batch_2row_odd_paired(lo2_all, hi1_all, sc_all, out, out_stride, r0, r1_even, cols, batch, v_tail_mask, do_pf);
        }
        for (uint32_t r = r1_even; r < r1; r++) {
            run_q3_gemm_batch_row_safe(
                lo2_all + (size_t)r * lo2_stride,
                hi1_all + (size_t)r * hi1_stride,
                sc_all  + (size_t)r * n_groups,
                out, out_stride, r, cols, batch, pad64
            );
        }
    }
}

#ifndef AEGON_HVX_HOST_EMU
__attribute__((noinline))
static void run_q3_gemm_batch_slice(uint32_t tid) {
    const q3_gemm_batch_job_t *jb = &g_ctx.q3_gemm_b_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = jb->rows;
    uint32_t cols = jb->cols;
    uint32_t batch = jb->batch;

    // Pair-aligned row partitioning so every thread's r0 is EVEN!
    uint32_t pairs = rows >> 1;
    uint32_t chunk_p = (pairs + nt - 1u) / nt;
    uint32_t r0 = (tid * chunk_p) << 1;
    uint32_t r1 = ((tid + 1u) * chunk_p) << 1;
    if (tid + 1u == nt || r1 > rows) r1 = rows;
    if (r0 >= rows) return;

    uint32_t n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1;
    uint32_t rem = (cols >> 9) & 3u;
    uint64_t *pad64 = (uint64_t *)g_ctx.thr_out_v[tid];

    uint32_t r1_fast = r1;
    if (rem != 0u) {
        uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
        uint32_t limit = (rows > tail_safe) ? (rows - tail_safe) : 0u;
        if (r1_fast > limit) r1_fast = (limit > r0) ? limit : r0;
    }

    run_q3_gemm_batch_range_core(
        jb->lo2_all, jb->hi1_all, jb->sc_all, jb->out, rows, r0, r1, r1_fast, cols, batch, pad64, 1u
    );
}

// Hardware User DMA (hvx_udma.inc) double-buffered LPDDR5X -> 8 MB VTCM Batched Q3_G32 GEMM (SpecVerify B=2..4+!).
// Per-thread 128 KB VTCM slot layout:
//   [0  .. 64 KB) : lo2 (128B aligned)
//   [64 .. 96 KB) : hi1 (128B aligned, r_cur always EVEN!)
//   [96 ..128 KB) : sc  (128B aligned, >= 1024 B safe tail padding in VTCM)
__attribute__((noinline))
static void run_q3_gemm_batch_udma_slice(uint32_t tid) {
    const q3_gemm_batch_job_t *jb = &g_ctx.q3_gemm_b_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = jb->rows;
    uint32_t cols = jb->cols;
    uint32_t batch = jb->batch;

    // Pair-aligned row partitioning so every thread's r0 is EVEN!
    uint32_t pairs = rows >> 1;
    uint32_t chunk_p = (pairs + nt - 1u) / nt;
    uint32_t r0 = (tid * chunk_p) << 1;
    uint32_t r1 = ((tid + 1u) * chunk_p) << 1;
    if (tid + 1u == nt || r1 > rows) r1 = rows;
    if (r0 >= rows) return;

    uint32_t lo2_stride   = cols >> 2;
    uint32_t hi1_stride   = cols >> 3;
    uint32_t n_groups     = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1;

    uint32_t max_lo2_rows = (64u * 1024u) / lo2_stride;
    uint32_t max_hi1_rows = (32u * 1024u) / hi1_stride;
    uint32_t max_sc_rows  = (31u * 1024u) / sc_row_bytes; // leaves >= 1024B safe tail padding in VTCM
    _Static_assert(64u * 1024u + 32u * 1024u + 31u * 1024u + 1024u <= UDMA_SLOT_BYTES, "Q3 UDMA VTCM slot partition plus 1024B scale tail exceeds UDMA_SLOT_BYTES");
    uint32_t tile_rows = max_lo2_rows < max_hi1_rows ? max_lo2_rows : max_hi1_rows;
    if (max_sc_rows < tile_rows) tile_rows = max_sc_rows;
    uint32_t tile_cap = jb->udma_tile_cap ? jb->udma_tile_cap : UDMA_DEFAULT_TILE_CAP;
    if (tile_rows > tile_cap) tile_rows = tile_cap;
    tile_rows &= ~1u; // Keep tile_rows even so every tile's r_cur is even!

    if (__atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) != 0u
        || g_ctx.vtcm_bytes < UDMA_VTCM_MIN_BYTES
        || (cols & 511u) != 0u
        || tile_rows < 2u) {
        __atomic_fetch_or(&g_ctx.q3_gemm_b_job.udma_flags, UDMA_STAT_FLAG_FALLBACK, __ATOMIC_RELAXED);
        run_q3_gemm_batch_slice(tid);
        return;
    }

    uint64_t *pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    uint8_t *slot_buf[2];
    slot_buf[0] = g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES;
    slot_buf[1] = slot_buf[0] + UDMA_SLOT_BYTES;
    udma_desc_slot_t *desc_bank[2];
    desc_bank[0] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 0u;
    desc_bank[1] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 4u;

    uint32_t ctrl_flags = udma_mode_ctrl_flags(jb->udma_mode);
    uint32_t dm_st = 0u;
    uint32_t sw_flags = UDMA_STAT_FLAG_USED;

    // Kick off first tile into slot 0 (3 chained 1D descriptors: lo2 -> hi1 -> sc)
    uint32_t cur = 0u;
    uint32_t r_cur = r0;
    uint32_t take_cur = (r1 - r_cur) < tile_rows ? (r1 - r_cur) : tile_rows;
    {
        udma_desc_1d_t *d_lo = &desc_bank[0][0].d1;
        udma_desc_1d_t *d_hi = &desc_bank[0][1].d1;
        udma_desc_1d_t *d_sc = &desc_bank[0][2].d1;
        udma_build_1d(d_lo, d_hi, jb->lo2_all + (size_t)r_cur * lo2_stride, slot_buf[0] + 0u,          take_cur * lo2_stride,   ctrl_flags);
        udma_build_1d(d_hi, d_sc, jb->hi1_all + (size_t)r_cur * hi1_stride, slot_buf[0] + 64u * 1024u, take_cur * hi1_stride,   ctrl_flags);
        udma_build_1d(d_sc, NULL, jb->sc_all  + (size_t)r_cur * n_groups,   slot_buf[0] + 96u * 1024u, take_cur * sc_row_bytes, ctrl_flags);
        udma_desc_publish(d_lo);
        udma_desc_publish(d_hi);
        udma_desc_publish(d_sc);
        udma_start(d_lo);
    }

    while (r_cur < r1) {
        uint32_t dm_raw = 0u;
        int rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
        dm_st |= dm_raw;
        if (rc != UDMA_OK) {
            sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
            __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
            uint32_t r1_fast_fb = r1;
            if (((cols >> 9) & 3u) != 0u) {
                uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
                uint32_t limit = (rows > tail_safe) ? (rows - tail_safe) : 0u;
                if (r1_fast_fb > limit) r1_fast_fb = (limit > r_cur) ? limit : r_cur;
            }
            run_q3_gemm_batch_range_core(
                jb->lo2_all, jb->hi1_all, jb->sc_all, jb->out, rows, r_cur, r1, r1_fast_fb,
                cols, batch, pad64, 1u
            );
            break;
        }

        uint32_t r_next = r_cur + take_cur;
        uint32_t take_next = 0u;
        uint32_t nxt = cur ^ 1u;
        if (r_next < r1) {
            take_next = (r1 - r_next) < tile_rows ? (r1 - r_next) : tile_rows;
            udma_desc_1d_t *d_lo = &desc_bank[nxt][0].d1;
            udma_desc_1d_t *d_hi = &desc_bank[nxt][1].d1;
            udma_desc_1d_t *d_sc = &desc_bank[nxt][2].d1;
            udma_build_1d(d_lo, d_hi, jb->lo2_all + (size_t)r_next * lo2_stride, slot_buf[nxt] + 0u,          take_next * lo2_stride,   ctrl_flags);
            udma_build_1d(d_hi, d_sc, jb->hi1_all + (size_t)r_next * hi1_stride, slot_buf[nxt] + 64u * 1024u, take_next * hi1_stride,   ctrl_flags);
            udma_build_1d(d_sc, NULL, jb->sc_all  + (size_t)r_next * n_groups,   slot_buf[nxt] + 96u * 1024u, take_next * sc_row_bytes, ctrl_flags);
            udma_desc_publish(d_lo);
            udma_desc_publish(d_hi);
            udma_desc_publish(d_sc);
            udma_start(d_lo);
        }

        run_q3_gemm_batch_range_core(
            slot_buf[cur] + 0u,
            slot_buf[cur] + 64u * 1024u,
            (const uint16_t *)(slot_buf[cur] + 96u * 1024u),
            jb->out + r_cur, rows, 0u, take_cur, take_cur,
            cols, batch, pad64, 0u
        );

        r_cur = r_next;
        take_cur = take_next;
        cur = nxt;
    }

    __atomic_fetch_or(&g_ctx.q3_gemm_b_job.udma_status, dm_st, __ATOMIC_RELAXED);
    __atomic_fetch_or(&g_ctx.q3_gemm_b_job.udma_flags, sw_flags, __ATOMIC_RELAXED);
}

// 4-thread pure-HVX batched Q3_G32 quantization (with optional SiLU/GeLU + FWHT fusion) into VTCM xb_q3_vtcm!
// mode: 0 = plain quant (src0), 1 = SwiGLU (silu(src0)*src1), 2 = GeGLU (gelu(src0)*src1).
__attribute__((noinline))
static void run_quant_q3_batch_common(uint32_t tid, uint32_t mode) {
    const quant_job_t *qj = &g_ctx.quant_job;
    uint32_t cols = qj->cols;
    uint32_t batch = qj->batch;
    uint32_t had_log2 = qj->had_log2;
    uint32_t n_groups = cols >> 5;
    uint32_t n_g16 = n_groups >> 4;
    uint32_t total = batch * n_g16;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (total + nt - 1u) / nt;
    uint32_t idx0 = tid * chunk;
    uint32_t idx1 = idx0 + chunk;
    if (idx1 > total) idx1 = total;

    uint32_t al = (mode == 0u)
        ? ((((uintptr_t)qj->src0) & 127u) == 0u)
        : ((((uintptr_t)qj->src0 | (uintptr_t)qj->src1) & 127u) == 0u);
    uint32_t t = (n_g16 > 0u) ? (idx0 / n_g16) : 0u;
    uint32_t g16 = (n_g16 > 0u) ? (idx0 - t * n_g16) : 0u;
    HVX_Vector v_zero = Q6_V_vzero();

    for (uint32_t idx = idx0; idx < idx1; idx++) {
        uint32_t g_base = g16 << 4;
        const float *p0 = qj->src0 + (size_t)t * cols + (g_base << 5);
        const float *p1 = (mode != 0u) ? (qj->src1 + (size_t)t * cols + (g_base << 5)) : NULL;
        HVX_Vector acc0 = v_zero, acc1 = v_zero, acc2 = v_zero, acc3 = v_zero;
        for (uint32_t q4 = 0; q4 < 16u; q4 += 4u) {
            HVX_Vector v[4];
            for (uint32_t j = 0; j < 4u; j++) {
                uint32_t k = q4 + j;
                HVX_Vector x0 = al ? ((const HVX_Vector *)p0)[k] : hvx_load_unaligned(p0 + (k << 5));
                if (mode == 0u) {
                    v[j] = x0;
                } else {
                    HVX_Vector x1 = al ? ((const HVX_Vector *)p1)[k] : hvx_load_unaligned(p1 + (k << 5));
                    v[j] = (mode == 1u)
                        ? Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_silu_fast(x0), x1))
                        : Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_gelu_tanh(x0), x1));
                }
            }
            hvx_fwht_apply4(&v[0], &v[1], &v[2], &v[3], had_log2);
            for (uint32_t j = 0; j < 4u; j++) {
                uint32_t g = g_base + q4 + j;
                HVX_Vector vb = hvx_quant_group32_q3_vec(v[j], &g_xb_q3_sc[t][g], &g_xb_q3_sum_x7[t][g]);
                acc0 = Q6_V_valign_VVR(vb, acc0, 8);
                acc1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 8), acc1, 8);
                acc2 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc2, 8);
                acc3 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 24), acc3, 8);
            }
        }
        HVX_Vector *vout = (HVX_Vector *)(g_ctx.xb_q3_vtcm + (size_t)t * XB_Q3_STRIDE_BYTES) + (g16 << 2);
        vout[0] = acc0;
        vout[1] = acc1;
        vout[2] = acc2;
        vout[3] = acc3;
        if (++g16 == n_g16) { g16 = 0; t++; }
    }
    if (tid == 0) {
        uint32_t pad_groups = (n_groups + 63u) & ~63u;
        for (uint32_t bt = 0; bt < batch; bt++) {
            for (uint32_t pg = n_groups; pg < pad_groups; pg++) {
                g_xb_q3_sc[bt][pg] = 0;
                g_xb_q3_sum_x7[bt][pg] = 0;
            }
        }
    }
}
#endif // !AEGON_HVX_HOST_EMU

#endif // AEGON_Q3_G32_HVX_INC
