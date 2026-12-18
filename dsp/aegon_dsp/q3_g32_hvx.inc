// ============================================================================
// Pure-HVX Q3_G32 (3.500 bpw 3-plane SoA) Kernels for Hexagon v75 (128B HVX)
// - Plane 1: lo2    [rows, cols/4]  (128B aligned; 8B per 32-el group)
// - Plane 2: hi1    [rows, cols/8]  (128B aligned; 4B per 32-el group, nibble-paired)
// - Plane 3: scales [rows, cols/32] (128B aligned; f16 LE)
// - Symmetric 8-level u3 in {0..7}: (u3 - 3.5) * w_sc = (2*u3 - 7) * (0.5 * w_sc)
// - 2-row pairing guarantees 100% 128B aligned vmem() loads on lo2 & hi1 with
//   ZERO valign(r) and ZERO vmemu on weights even for cols=1536 & cols=2560!
// ============================================================================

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
// Each byte of hi_b has only bits [3:0] populated (upper nibble guaranteed 0),
// so 16-bit halfword shifts Q6_Vh_vasl_VhR(..., 1/2) have ZERO cross-byte leak!
static __attribute__((always_inline)) inline void hvx_q3_unpack4(
    HVX_Vector p, HVX_Vector hi_b, HVX_Vector v_03, HVX_Vector v_04,
    HVX_Vector *w0, HVX_Vector *w1, HVX_Vector *w2, HVX_Vector *w3
) {
    *w0 = Q6_V_vor_VV(Q6_V_vand_VV(p, v_03), Q6_V_vand_VV(Q6_Vh_vasl_VhR(hi_b, 2), v_04));
    *w1 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p, 2), v_03), Q6_V_vand_VV(Q6_Vh_vasl_VhR(hi_b, 1), v_04));
    *w2 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p, 4), v_03), Q6_V_vand_VV(hi_b, v_04));
    *w3 = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(p, 6), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(hi_b, 1), v_04));
}

// Pure-HVX 16-group (512-weight = 128B lo2) Q3_G32 raw dot product (NO vror!).
static __attribute__((always_inline)) inline HVX_Vector hvx_q3_dot16(
    HVX_Vector p, HVX_Vector hi_b,
    HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
    HVX_Vector v_03, HVX_Vector v_04
) {
    HVX_Vector w0, w1, w2, w3;
    hvx_q3_unpack4(p, hi_b, v_03, v_04, &w0, &w1, &w2, &w3);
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

// ============================================================================
// Pure-HVX Q3_G32 Single-Token GEMV Leaf Kernels (ZERO valign(r), ZERO spills)
// ============================================================================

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

// Single-row Q3_G32 accumulator for cols % 2048 == 0 (100% 128B aligned lo2, hi1, AND scales -> ZERO vmemu!).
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
        HVX_Vector d0 = hvx_q3_dot16(qv[b + 0u], Q6_V_lo_W(hp0), xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03, v_04);
        HVX_Vector d1 = hvx_q3_dot16(qv[b + 1u], Q6_V_hi_W(hp0), xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03, v_04);
        HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
        dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x7_v[h + 0u]);

        HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv[h + 1u], v_0f);
        HVX_Vector d2 = hvx_q3_dot16(qv[b + 2u], Q6_V_lo_W(hp1), xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03, v_04);
        HVX_Vector d3 = hvx_q3_dot16(qv[b + 3u], Q6_V_hi_W(hp1), xq0[b + 3u], xq1[b + 3u], xq2[b + 3u], xq3[b + 3u], v_03, v_04);
        HVX_Vector dots_hi = hvx_deal_add_w(d3, d2);
        dots_hi = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_hi, dots_hi), x_sum_x7_v[h + 1u]);

        acc = hvx_q3_fold64(acc, dots_lo, dots_hi, scv[sb], x_sc_hf_v[sb]);
    }
    return acc;
}

// Leaf 1 core: cols % 2048 == 0 (2048, 4096, 6144, 8192, 10240, 12288) — 100% aligned vmem() on all 3 planes!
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
    for (; r + 1u < r1; r += 2u) {
        if (do_pf && (((r - r0) & (pf_rows - 1u)) == 0u) && r + pf_rows < r1) {
            uint32_t pf = (r1 - (r + pf_rows)) < pf_rows ? (r1 - (r + pf_rows)) : pf_rows;
            l2fetch_1d(lo2_all + (size_t)(r + pf_rows) * lo2_stride, pf * lo2_stride);
            l2fetch_1d(hi1_all + (size_t)(r + pf_rows) * hi1_stride, pf * hi1_stride);
            l2fetch_1d(sc_all  + (size_t)(r + pf_rows) * n_groups,   pf * sc_row_bytes);
        }
        HVX_Vector a0 = hvx_q3_dot_row_aligned_sb64(
            (const HVX_Vector *)(lo2_all + (size_t)(r + 0u) * lo2_stride),
            (const HVX_Vector *)(hi1_all + (size_t)(r + 0u) * hi1_stride),
            (const HVX_Vector *)(sc_all  + (size_t)(r + 0u) * n_groups),
            n_sb, xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x7_v, v_03, v_04, v_0f, v_zero
        );
        HVX_Vector a1 = hvx_q3_dot_row_aligned_sb64(
            (const HVX_Vector *)(lo2_all + (size_t)(r + 1u) * lo2_stride),
            (const HVX_Vector *)(hi1_all + (size_t)(r + 1u) * hi1_stride),
            (const HVX_Vector *)(sc_all  + (size_t)(r + 1u) * n_groups),
            n_sb, xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x7_v, v_03, v_04, v_0f, v_zero
        );
        hvx_reduce2_qf32_store(a0, a1, &out[r + 0u], &out[r + 1u]);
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

// Helper: load 128B of f16 scales from a row whose stride is a multiple of 64B (cols % 1024 == 0, rem == 2)
// without vmemu: even rows are 128B aligned, odd rows start at +64B!
// Uses two aligned vmem() loads + constant valign(#64) for odd rows (ZERO vmemu, ZERO valign(r), ZERO spills!).
static __attribute__((always_inline)) inline HVX_Vector hvx_q3_dot_row_even_rem2(
    const HVX_Vector * __restrict qv,
    const HVX_Vector * __restrict hv,
    const HVX_Vector * __restrict sc_aligned_v,
    uint32_t sc_half_shift, // 0 for even row (128B aligned), 1 for odd row (+64B offset)
    uint32_t n_sb,
    const HVX_Vector * __restrict xq0, const HVX_Vector * __restrict xq1,
    const HVX_Vector * __restrict xq2, const HVX_Vector * __restrict xq3,
    const HVX_Vector * __restrict x_sc_hf_v, const HVX_Vector * __restrict x_sum_x7_v
) {
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector acc = v_zero;
    HVX_Vector sc_prev = sc_half_shift ? sc_aligned_v[0] : v_zero;
    for (uint32_t sb = 0; sb < n_sb; sb++) {
        uint32_t b = sb << 2;
        uint32_t h = sb << 1;

        HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv[h + 0u], v_0f);
        HVX_Vector d0 = hvx_q3_dot16(qv[b + 0u], Q6_V_lo_W(hp0), xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03, v_04);
        HVX_Vector d1 = hvx_q3_dot16(qv[b + 1u], Q6_V_hi_W(hp0), xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03, v_04);
        HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
        dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x7_v[h + 0u]);

        HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv[h + 1u], v_0f);
        HVX_Vector d2 = hvx_q3_dot16(qv[b + 2u], Q6_V_lo_W(hp1), xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03, v_04);
        HVX_Vector d3 = hvx_q3_dot16(qv[b + 3u], Q6_V_hi_W(hp1), xq0[b + 3u], xq1[b + 3u], xq2[b + 3u], xq3[b + 3u], v_03, v_04);
        HVX_Vector dots_hi = hvx_deal_add_w(d3, d2);
        dots_hi = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_hi, dots_hi), x_sum_x7_v[h + 1u]);

        HVX_Vector w_sc;
        if (sc_half_shift) {
            HVX_Vector sc_cur = sc_aligned_v[sb + 1u];
            w_sc = Q6_V_valign_VVR(sc_cur, sc_prev, 64);
            sc_prev = sc_cur;
        } else {
            w_sc = sc_aligned_v[sb];
        }
        acc = hvx_q3_fold64(acc, dots_lo, dots_hi, w_sc, x_sc_hf_v[sb]);
    }
    // Tail: 2 lo2 vecs = 1 hi1 vec = 32 groups (64B of scales)
    {
        uint32_t b = n_sb << 2;
        uint32_t h = n_sb << 1;
        HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv[h], v_0f);
        HVX_Vector d0 = hvx_q3_dot16(qv[b + 0u], Q6_V_lo_W(hp0), xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03, v_04);
        HVX_Vector d1 = hvx_q3_dot16(qv[b + 1u], Q6_V_hi_W(hp0), xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03, v_04);
        HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
        dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x7_v[h]);
        HVX_Vector v_mask = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 64);
        HVX_Vector w_sc_tail = sc_half_shift
            ? Q6_V_vand_VV(Q6_V_vror_VR(sc_prev, 64), v_mask)
            : Q6_V_vand_VV(sc_aligned_v[n_sb], v_mask);
        acc = hvx_q3_fold64(acc, dots_lo, v_zero, w_sc_tail, x_sc_hf_v[n_sb]);
    }
    return acc;
}

// Leaf 2 core: cols % 2048 == 1024 (1024, 3072, 5120, 9216) — 2-row paired, 100% aligned vmem() on ALL 3 planes (ZERO spills!)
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
    uint32_t sc_row_bytes = n_groups << 1; // (2*n_sb + 1) * 64B -> 2 rows = (2*n_sb + 1) * 128B!
    uint32_t n_sb = cols >> 11;

    const HVX_Vector *xq0 = (const HVX_Vector *)g_ctx.x_q3[0];
    const HVX_Vector *xq1 = (const HVX_Vector *)g_ctx.x_q3[1];
    const HVX_Vector *xq2 = (const HVX_Vector *)g_ctx.x_q3[2];
    const HVX_Vector *xq3 = (const HVX_Vector *)g_ctx.x_q3[3];
    const HVX_Vector *x_sc_hf_v = (const HVX_Vector *)g_ctx.x_q3_sc_hf;
    const HVX_Vector *x_sum_x7_v = (const HVX_Vector *)g_ctx.x_q3_sum_x7;

    uint32_t pf_rows = (lo2_stride <= 1024u) ? 16u : 8u;
    if (do_pf && r0 < r1) {
        uint32_t warm = (r1 - r0) < pf_rows ? (r1 - r0) : pf_rows;
        l2fetch_1d(lo2_all + (size_t)r0 * lo2_stride, warm * lo2_stride);
        l2fetch_1d(hi1_all + (size_t)r0 * hi1_stride, warm * hi1_stride);
        l2fetch_1d(sc_all  + (size_t)r0 * n_groups,   warm * sc_row_bytes);
    }

    // r0 is guaranteed EVEN by caller; every pair (r, r+1) has sc_all + r*n_groups 128B aligned!
    for (uint32_t r = r0; r + 1u < r1; r += 2u) {
        // Prevent LLVM LICM from hoisting tail VTCM loads out of the r-loop into stack spills!
        __asm__ volatile("" : "+r"(xq0), "+r"(xq1), "+r"(xq2), "+r"(xq3), "+r"(x_sc_hf_v), "+r"(x_sum_x7_v));
        if (do_pf && (((r - r0) & (pf_rows - 1u)) == 0u) && r + pf_rows < r1) {
            uint32_t pf = (r1 - (r + pf_rows)) < pf_rows ? (r1 - (r + pf_rows)) : pf_rows;
            l2fetch_1d(lo2_all + (size_t)(r + pf_rows) * lo2_stride, pf * lo2_stride);
            l2fetch_1d(hi1_all + (size_t)(r + pf_rows) * hi1_stride, pf * hi1_stride);
            l2fetch_1d(sc_all  + (size_t)(r + pf_rows) * n_groups,   pf * sc_row_bytes);
        }
        const HVX_Vector *sc_pair = (const HVX_Vector *)(sc_all + (size_t)r * n_groups);
        HVX_Vector a0 = hvx_q3_dot_row_even_rem2(
            (const HVX_Vector *)(lo2_all + (size_t)(r + 0u) * lo2_stride),
            (const HVX_Vector *)(hi1_all + (size_t)(r + 0u) * hi1_stride),
            sc_pair, 0u, n_sb,
            xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x7_v
        );
        HVX_Vector a1 = hvx_q3_dot_row_even_rem2(
            (const HVX_Vector *)(lo2_all + (size_t)(r + 1u) * lo2_stride),
            (const HVX_Vector *)(hi1_all + (size_t)(r + 1u) * hi1_stride),
            sc_pair + n_sb, 1u, n_sb,
            xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x7_v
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

// Helper: load aligned 128B scale vector at byte offset `byte_off` from 128B-aligned `sc_base`
// when `byte_off % 32 == 0` (always true for cols % 512 == 0: 16 groups = 32 bytes!).
// Uses ONLY aligned vmem() + compile-time constant valign(#32/#64/#96) -> ZERO vmemu, ZERO valign(r)!
static __attribute__((always_inline)) inline HVX_Vector hvx_load_sc_mod32(
    const uint8_t * __restrict sc_base, size_t byte_off
) {
    const HVX_Vector *sv = (const HVX_Vector *)(sc_base + (byte_off & ~(size_t)127u));
    uint32_t rem = (uint32_t)(byte_off & 127u);
    if (rem == 0u) return sv[0];
    if (rem == 32u) return Q6_V_valign_VVR(sv[1], sv[0], 32);
    if (rem == 64u) return Q6_V_valign_VVR(sv[1], sv[0], 64);
    return Q6_V_valign_VVR(sv[1], sv[0], 96);
}

// Leaf 3a core: Zero-spill 2-Row-Paired Q3_G32 GEMV for rem == 1 (cols = 512, 2560, 4608, ... — Gemma 4 E4B & Qwen3.5-4B!).
// Re-materializes 1-cycle splat constants locally + eliminates rem==1/3 branches -> ZERO HVX spills!
static __attribute__((always_inline)) inline void run_q3_gemv_2row_odd_rem1_impl(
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
    uint32_t n_hvx = cols >> 9;
    uint32_t n_sb = n_hvx >> 2;
    uint32_t m = n_hvx >> 1;

    const HVX_Vector *xq0 = (const HVX_Vector *)g_ctx.x_q3[0];
    const HVX_Vector *xq1 = (const HVX_Vector *)g_ctx.x_q3[1];
    const HVX_Vector *xq2 = (const HVX_Vector *)g_ctx.x_q3[2];
    const HVX_Vector *xq3 = (const HVX_Vector *)g_ctx.x_q3[3];
    const HVX_Vector *x_sc_hf_v = (const HVX_Vector *)g_ctx.x_q3_sc_hf;
    const HVX_Vector *x_sum_x7_v = (const HVX_Vector *)g_ctx.x_q3_sum_x7;
    const uint8_t *sc_bytes = (const uint8_t *)sc_all;

    uint32_t pf_rows = 16u;
    if (do_pf && r0 < r1) {
        uint32_t warm = (r1 - r0) < pf_rows ? (r1 - r0) : pf_rows;
        l2fetch_1d(lo2_all + (size_t)r0 * lo2_stride, warm * lo2_stride);
        l2fetch_1d(hi1_all + (size_t)r0 * hi1_stride, warm * hi1_stride);
        l2fetch_1d(sc_bytes + (size_t)r0 * sc_row_bytes, warm * sc_row_bytes);
    }

    for (uint32_t r = r0; r + 1u < r1; r += 2u) {
        __asm__ volatile("" : "+r"(xq0), "+r"(xq1), "+r"(xq2), "+r"(xq3), "+r"(x_sc_hf_v), "+r"(x_sum_x7_v));
        if (do_pf && (((r - r0) & 15u) == 0u) && r + 16u < r1) {
            uint32_t pf = (r1 - (r + 16u)) < 16u ? (r1 - (r + 16u)) : 16u;
            l2fetch_1d(lo2_all + (size_t)(r + 16u) * lo2_stride, pf * lo2_stride);
            l2fetch_1d(hi1_all + (size_t)(r + 16u) * hi1_stride, pf * hi1_stride);
            l2fetch_1d(sc_bytes + (size_t)(r + 16u) * sc_row_bytes, pf * sc_row_bytes);
        }

        const HVX_Vector *qv0 = (const HVX_Vector *)(lo2_all + (size_t)(r + 0u) * lo2_stride);
        const HVX_Vector *qv1 = (const HVX_Vector *)(lo2_all + (size_t)(r + 1u) * lo2_stride);
        const HVX_Vector *hv_pair = (const HVX_Vector *)(hi1_all + (size_t)r * hi1_stride);
        size_t sc_off0 = (size_t)(r + 0u) * sc_row_bytes;
        size_t sc_off1 = (size_t)(r + 1u) * sc_row_bytes;

        // ---- Row r (even): consumes hv_pair[0..m-1] + hv_pair[m].lo ----
        HVX_Vector a0 = Q6_V_vzero();
        for (uint32_t sb = 0; sb < n_sb; sb++) {
            uint32_t b = sb << 2;
            uint32_t h = sb << 1;
            HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
            HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
            HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
            HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv_pair[h + 0u], v_0f);
            HVX_Vector d0 = hvx_q3_dot16(qv0[b + 0u], Q6_V_lo_W(hp0), xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03, v_04);
            HVX_Vector d1 = hvx_q3_dot16(qv0[b + 1u], Q6_V_hi_W(hp0), xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03, v_04);
            HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
            dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x7_v[h + 0u]);

            HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv_pair[h + 1u], v_0f);
            HVX_Vector d2 = hvx_q3_dot16(qv0[b + 2u], Q6_V_lo_W(hp1), xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03, v_04);
            HVX_Vector d3 = hvx_q3_dot16(qv0[b + 3u], Q6_V_hi_W(hp1), xq0[b + 3u], xq1[b + 3u], xq2[b + 3u], xq3[b + 3u], v_03, v_04);
            HVX_Vector dots_hi = hvx_deal_add_w(d3, d2);
            dots_hi = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_hi, dots_hi), x_sum_x7_v[h + 1u]);

            HVX_Vector w_sc = hvx_load_sc_mod32(sc_bytes, sc_off0 + ((size_t)sb << 7));
            a0 = hvx_q3_fold64(a0, dots_lo, dots_hi, w_sc, x_sc_hf_v[sb]);
        }
        HVX_Vector hb_carry;
        {
            uint32_t b = n_sb << 2;
            uint32_t h = n_sb << 1;
            HVX_Vector v_zero = Q6_V_vzero();
            HVX_VectorPair hpm = hvx_q3_unpack_hi1(hv_pair[m], Q6_Vb_vsplat_R(0x0f));
            hb_carry = Q6_V_hi_W(hpm);
            HVX_Vector d0 = hvx_q3_dot16(qv0[b + 0u], Q6_V_lo_W(hpm), xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], Q6_Vb_vsplat_R(0x03), Q6_Vb_vsplat_R(0x04));
            HVX_Vector dots_lo = hvx_deal_add_w(v_zero, d0);
            dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x7_v[h + 0u]);
            HVX_Vector v_mask = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 96);
            HVX_Vector w_sc = Q6_V_vand_VV(hvx_load_sc_mod32(sc_bytes, sc_off0 + ((size_t)n_sb << 7)), v_mask);
            a0 = hvx_q3_fold64(a0, dots_lo, v_zero, w_sc, x_sc_hf_v[n_sb]);
        }

        // ---- Row r+1 (odd): starts from hb_carry + consumes hv_pair[m+1..2*m] ----
        HVX_Vector a1 = Q6_V_vzero();
        uint32_t hi_idx = m + 1u;
        for (uint32_t sb = 0; sb < n_sb; sb++) {
            uint32_t b = sb << 2;
            uint32_t h = sb << 1;
            HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
            HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
            HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
            HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv_pair[hi_idx + 0u], v_0f);
            HVX_Vector d0 = hvx_q3_dot16(qv1[b + 0u], hb_carry,       xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03, v_04);
            HVX_Vector d1 = hvx_q3_dot16(qv1[b + 1u], Q6_V_lo_W(hp0), xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03, v_04);
            HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
            dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x7_v[h + 0u]);

            HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv_pair[hi_idx + 1u], v_0f);
            HVX_Vector d2 = hvx_q3_dot16(qv1[b + 2u], Q6_V_hi_W(hp0), xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03, v_04);
            HVX_Vector d3 = hvx_q3_dot16(qv1[b + 3u], Q6_V_lo_W(hp1), xq0[b + 3u], xq1[b + 3u], xq2[b + 3u], xq3[b + 3u], v_03, v_04);
            hb_carry = Q6_V_hi_W(hp1);
            hi_idx += 2u;

            HVX_Vector dots_hi = hvx_deal_add_w(d3, d2);
            dots_hi = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_hi, dots_hi), x_sum_x7_v[h + 1u]);

            HVX_Vector w_sc = hvx_load_sc_mod32(sc_bytes, sc_off1 + ((size_t)sb << 7));
            a1 = hvx_q3_fold64(a1, dots_lo, dots_hi, w_sc, x_sc_hf_v[sb]);
        }
        {
            uint32_t b = n_sb << 2;
            uint32_t h = n_sb << 1;
            HVX_Vector v_zero = Q6_V_vzero();
            HVX_Vector d0 = hvx_q3_dot16(qv1[b + 0u], hb_carry, xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], Q6_Vb_vsplat_R(0x03), Q6_Vb_vsplat_R(0x04));
            HVX_Vector dots_lo = hvx_deal_add_w(v_zero, d0);
            dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x7_v[h + 0u]);
            HVX_Vector v_mask = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 96);
            HVX_Vector w_sc = Q6_V_vand_VV(hvx_load_sc_mod32(sc_bytes, sc_off1 + ((size_t)n_sb << 7)), v_mask);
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

// Leaf 3b core: Zero-spill 2-Row-Paired Q3_G32 GEMV for rem == 3 (cols = 1536, 3584, ... — Gemma 4 E2B!).
static __attribute__((always_inline)) inline void run_q3_gemv_2row_odd_rem3_impl(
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
    uint32_t n_hvx = cols >> 9;
    uint32_t n_sb = n_hvx >> 2;
    uint32_t m = n_hvx >> 1;

    const HVX_Vector *xq0 = (const HVX_Vector *)g_ctx.x_q3[0];
    const HVX_Vector *xq1 = (const HVX_Vector *)g_ctx.x_q3[1];
    const HVX_Vector *xq2 = (const HVX_Vector *)g_ctx.x_q3[2];
    const HVX_Vector *xq3 = (const HVX_Vector *)g_ctx.x_q3[3];
    const HVX_Vector *x_sc_hf_v = (const HVX_Vector *)g_ctx.x_q3_sc_hf;
    const HVX_Vector *x_sum_x7_v = (const HVX_Vector *)g_ctx.x_q3_sum_x7;
    const uint8_t *sc_bytes = (const uint8_t *)sc_all;

    uint32_t pf_rows = 16u;
    if (do_pf && r0 < r1) {
        uint32_t warm = (r1 - r0) < pf_rows ? (r1 - r0) : pf_rows;
        l2fetch_1d(lo2_all + (size_t)r0 * lo2_stride, warm * lo2_stride);
        l2fetch_1d(hi1_all + (size_t)r0 * hi1_stride, warm * hi1_stride);
        l2fetch_1d(sc_bytes + (size_t)r0 * sc_row_bytes, warm * sc_row_bytes);
    }

    for (uint32_t r = r0; r + 1u < r1; r += 2u) {
        __asm__ volatile("" : "+r"(xq0), "+r"(xq1), "+r"(xq2), "+r"(xq3), "+r"(x_sc_hf_v), "+r"(x_sum_x7_v));
        if (do_pf && (((r - r0) & 15u) == 0u) && r + 16u < r1) {
            uint32_t pf = (r1 - (r + 16u)) < 16u ? (r1 - (r + 16u)) : 16u;
            l2fetch_1d(lo2_all + (size_t)(r + 16u) * lo2_stride, pf * lo2_stride);
            l2fetch_1d(hi1_all + (size_t)(r + 16u) * hi1_stride, pf * hi1_stride);
            l2fetch_1d(sc_bytes + (size_t)(r + 16u) * sc_row_bytes, pf * sc_row_bytes);
        }

        const HVX_Vector *qv0 = (const HVX_Vector *)(lo2_all + (size_t)(r + 0u) * lo2_stride);
        const HVX_Vector *qv1 = (const HVX_Vector *)(lo2_all + (size_t)(r + 1u) * lo2_stride);
        const HVX_Vector *hv_pair = (const HVX_Vector *)(hi1_all + (size_t)r * hi1_stride);
        size_t sc_off0 = (size_t)(r + 0u) * sc_row_bytes;
        size_t sc_off1 = (size_t)(r + 1u) * sc_row_bytes;

        HVX_Vector a0 = Q6_V_vzero();
        for (uint32_t sb = 0; sb < n_sb; sb++) {
            uint32_t b = sb << 2;
            uint32_t h = sb << 1;
            HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
            HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
            HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
            HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv_pair[h + 0u], v_0f);
            HVX_Vector d0 = hvx_q3_dot16(qv0[b + 0u], Q6_V_lo_W(hp0), xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03, v_04);
            HVX_Vector d1 = hvx_q3_dot16(qv0[b + 1u], Q6_V_hi_W(hp0), xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03, v_04);
            HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
            dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x7_v[h + 0u]);

            HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv_pair[h + 1u], v_0f);
            HVX_Vector d2 = hvx_q3_dot16(qv0[b + 2u], Q6_V_lo_W(hp1), xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03, v_04);
            HVX_Vector d3 = hvx_q3_dot16(qv0[b + 3u], Q6_V_hi_W(hp1), xq0[b + 3u], xq1[b + 3u], xq2[b + 3u], xq3[b + 3u], v_03, v_04);
            HVX_Vector dots_hi = hvx_deal_add_w(d3, d2);
            dots_hi = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_hi, dots_hi), x_sum_x7_v[h + 1u]);

            HVX_Vector w_sc = hvx_load_sc_mod32(sc_bytes, sc_off0 + ((size_t)sb << 7));
            a0 = hvx_q3_fold64(a0, dots_lo, dots_hi, w_sc, x_sc_hf_v[sb]);
        }
        HVX_Vector hb_carry;
        {
            uint32_t b = n_sb << 2;
            uint32_t h = n_sb << 1;
            HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
            HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
            HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
            HVX_Vector v_zero = Q6_V_vzero();
            HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv_pair[m - 1u], v_0f);
            HVX_Vector d0 = hvx_q3_dot16(qv0[b + 0u], Q6_V_lo_W(hp0), xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03, v_04);
            HVX_Vector d1 = hvx_q3_dot16(qv0[b + 1u], Q6_V_hi_W(hp0), xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03, v_04);
            HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
            dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x7_v[h + 0u]);

            HVX_VectorPair hpm = hvx_q3_unpack_hi1(hv_pair[m], v_0f);
            hb_carry = Q6_V_hi_W(hpm);
            HVX_Vector d2 = hvx_q3_dot16(qv0[b + 2u], Q6_V_lo_W(hpm), xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03, v_04);
            HVX_Vector dots_hi = hvx_deal_add_w(v_zero, d2);
            dots_hi = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_hi, dots_hi), x_sum_x7_v[h + 1u]);

            HVX_Vector v_mask = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 32);
            HVX_Vector w_sc = Q6_V_vand_VV(hvx_load_sc_mod32(sc_bytes, sc_off0 + ((size_t)n_sb << 7)), v_mask);
            a0 = hvx_q3_fold64(a0, dots_lo, dots_hi, w_sc, x_sc_hf_v[n_sb]);
        }

        HVX_Vector a1 = Q6_V_vzero();
        uint32_t hi_idx = m + 1u;
        for (uint32_t sb = 0; sb < n_sb; sb++) {
            uint32_t b = sb << 2;
            uint32_t h = sb << 1;
            HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
            HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
            HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
            HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv_pair[hi_idx + 0u], v_0f);
            HVX_Vector d0 = hvx_q3_dot16(qv1[b + 0u], hb_carry,       xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03, v_04);
            HVX_Vector d1 = hvx_q3_dot16(qv1[b + 1u], Q6_V_lo_W(hp0), xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03, v_04);
            HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
            dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x7_v[h + 0u]);

            HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv_pair[hi_idx + 1u], v_0f);
            HVX_Vector d2 = hvx_q3_dot16(qv1[b + 2u], Q6_V_hi_W(hp0), xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03, v_04);
            HVX_Vector d3 = hvx_q3_dot16(qv1[b + 3u], Q6_V_lo_W(hp1), xq0[b + 3u], xq1[b + 3u], xq2[b + 3u], xq3[b + 3u], v_03, v_04);
            hb_carry = Q6_V_hi_W(hp1);
            hi_idx += 2u;

            HVX_Vector dots_hi = hvx_deal_add_w(d3, d2);
            dots_hi = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_hi, dots_hi), x_sum_x7_v[h + 1u]);

            HVX_Vector w_sc = hvx_load_sc_mod32(sc_bytes, sc_off1 + ((size_t)sb << 7));
            a1 = hvx_q3_fold64(a1, dots_lo, dots_hi, w_sc, x_sc_hf_v[sb]);
        }
        {
            uint32_t b = n_sb << 2;
            uint32_t h = n_sb << 1;
            HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
            HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
            HVX_Vector v_zero = Q6_V_vzero();
            HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv_pair[hi_idx], Q6_Vb_vsplat_R(0x0f));
            HVX_Vector d0 = hvx_q3_dot16(qv1[b + 0u], hb_carry,       xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03, v_04);
            HVX_Vector d1 = hvx_q3_dot16(qv1[b + 1u], Q6_V_lo_W(hp0), xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03, v_04);
            HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
            dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x7_v[h + 0u]);

            HVX_Vector d2 = hvx_q3_dot16(qv1[b + 2u], Q6_V_hi_W(hp0), xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03, v_04);
            HVX_Vector dots_hi = hvx_deal_add_w(v_zero, d2);
            dots_hi = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_hi, dots_hi), x_sum_x7_v[h + 1u]);

            HVX_Vector v_mask = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 32);
            HVX_Vector w_sc = Q6_V_vand_VV(hvx_load_sc_mod32(sc_bytes, sc_off1 + ((size_t)n_sb << 7)), v_mask);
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
        HVX_Vector d0 = hvx_q3_dot16(qv[b + 0u], Q6_V_lo_W(hp0), xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03, v_04);
        HVX_Vector d1 = hvx_q3_dot16(qv[b + 1u], Q6_V_hi_W(hp0), xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03, v_04);
        HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
        dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x7_v[h + 0u]);

        HVX_Vector H1 = hvx_load_tail_u64_safe(hi1_row + ((size_t)(h + 1u) << 7), 16u, pad64, v_zero);
        HVX_VectorPair hp1 = hvx_q3_unpack_hi1(H1, v_0f);
        HVX_Vector d2 = hvx_q3_dot16(qv[b + 2u], Q6_V_lo_W(hp1), xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03, v_04);
        HVX_Vector d3 = hvx_q3_dot16(qv[b + 3u], Q6_V_hi_W(hp1), xq0[b + 3u], xq1[b + 3u], xq2[b + 3u], xq3[b + 3u], v_03, v_04);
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
        HVX_Vector d0 = hvx_q3_dot16(qv[b + 0u], Q6_V_lo_W(hp0), xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03, v_04);
        HVX_Vector d1 = (rem >= 2u)
            ? hvx_q3_dot16(qv[b + 1u], Q6_V_hi_W(hp0), xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03, v_04)
            : v_zero;
        HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
        dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x7_v[h + 0u]);

        HVX_Vector dots_hi = v_zero;
        if (rem >= 3u) {
            HVX_Vector H1 = hvx_load_tail_u64_safe(hi1_row + ((size_t)(h + 1u) << 7), 8u, pad64, v_zero);
            HVX_VectorPair hp1 = hvx_q3_unpack_hi1(H1, v_0f);
            HVX_Vector d2 = hvx_q3_dot16(qv[b + 2u], Q6_V_lo_W(hp1), xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03, v_04);
            dots_hi = hvx_deal_add_w(v_zero, d2);
            dots_hi = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_hi, dots_hi), x_sum_x7_v[h + 1u]);
        }
        HVX_Vector w_sc = hvx_load_tail_u64_safe(sc_row + (n_sb << 6), rem << 2, pad64, v_zero);
        acc = hvx_q3_fold64(acc, dots_lo, dots_hi, w_sc, x_sc_hf_v[n_sb]);
    }
    return hvx_reduce_qf32_scalar(acc);
}

static __attribute__((always_inline)) inline HVX_Vector hvx_make_tail_mask_q3(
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

    HVX_Vector v_tail_mask = hvx_make_tail_mask_q3(rem, pad64);

    // Reserve safe tail rows at the end of the matrix so aligned 128B scale loads never cross end-of-buffer!
    uint32_t r1_fast = r1;
    if (r1_fast == rows) {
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

// 4-HVX Symmetric 3.5 bpw Q3_G32 GEMV (2-row paired, 100% aligned vmem() on all 3 planes, ZERO valign(r), ZERO vmemu!)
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
    uint32_t tile_rows = max_lo2_rows < max_hi1_rows ? max_lo2_rows : max_hi1_rows;
    if (max_sc_rows < tile_rows) tile_rows = max_sc_rows;
    if (tile_rows > 64u) tile_rows = 64u;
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
    // r_base is always a multiple of 32 (even!), so lo2_all + r_base*lo2_stride and hi1_all + r_base*hi1_stride are 128B aligned!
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
        // For odd n_hvx (1536, 2560), sc_all + r_base*n_groups is 128B aligned because r_base is a multiple of 32!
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

// Hardware User DMA double-buffered Q3_G32 fused gate+up+GeGLU/SwiGLU+FWHT+quant!
// Streams gate (lo2+hi1+sc) + up (lo2+hi1+sc) for the same row block in ONE 6-desc chained launch.
// Per-thread 128 KB ping-pong slot layout:
//   [0   ..  32 KB) : gate_lo2  (128B aligned)
//   [32  ..  48 KB) : gate_hi1  (128B aligned)
//   [48  ..  64 KB) : gate_sc   (128B aligned, >= 1024B safe tail padding)
//   [64  ..  96 KB) : up_lo2    (128B aligned)
//   [96  .. 112 KB) : up_hi1    (128B aligned)
//   [112 .. 128 KB) : up_sc     (128B aligned, >= 1024B safe tail padding)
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

    // Largest power-of-2 tile rows in {64, 32, 16, 8, 4, 2} fitting gate+up in 128 KB with >= 1024B scale padding.
    uint32_t sub_rows = (unit_rows < 64u) ? unit_rows : 64u;
    while (sub_rows >= 2u) {
        if (sub_rows * lo2_stride <= 32u * 1024u
            && sub_rows * hi1_stride <= 16u * 1024u
            && sub_rows * sc_row_bytes <= 15u * 1024u) {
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
        if (tid == 0u) hvx_glu_pad_dst_tail(n_row_groups, gj->dst_dtype, &gj->dst);
        return;
    }

    uint64_t *pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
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
    uint32_t cur = 0u;
    uint32_t r_cur = r0;
    uint32_t take_cur = (r1 - r_cur) < sub_rows ? (r1 - r_cur) : sub_rows;
    {
        udma_desc_1d_t *d0 = &desc_bank[0][0].d1;
        udma_desc_1d_t *d1 = &desc_bank[0][1].d1;
        udma_desc_1d_t *d2 = &desc_bank[0][2].d1;
        udma_desc_1d_t *d3 = &desc_bank[0][3].d1;
        udma_desc_1d_t *d4 = &desc_bank[0][4].d1;
        udma_desc_1d_t *d5 = &desc_bank[0][5].d1;
        udma_build_1d(d0, d1,   gj->gate_lo2 + (size_t)r_cur * lo2_stride,   slot_buf[0] + 0u,            take_cur * lo2_stride,   ctrl_flags);
        udma_build_1d(d1, d2,   gj->gate_hi1 + (size_t)r_cur * hi1_stride,   slot_buf[0] + 32u * 1024u,   take_cur * hi1_stride,   ctrl_flags);
        udma_build_1d(d2, d3,   gj->gate_sc  + (size_t)r_cur * n_col_groups, slot_buf[0] + 48u * 1024u,   take_cur * sc_row_bytes, ctrl_flags);
        udma_build_1d(d3, d4,   gj->up_lo2   + (size_t)r_cur * lo2_stride,   slot_buf[0] + 64u * 1024u,   take_cur * lo2_stride,   ctrl_flags);
        udma_build_1d(d4, d5,   gj->up_hi1   + (size_t)r_cur * hi1_stride,   slot_buf[0] + 96u * 1024u,   take_cur * hi1_stride,   ctrl_flags);
        udma_build_1d(d5, NULL, gj->up_sc    + (size_t)r_cur * n_col_groups, slot_buf[0] + 112u * 1024u,  take_cur * sc_row_bytes, ctrl_flags);
        udma_desc_publish(d0); udma_desc_publish(d1); udma_desc_publish(d2);
        udma_desc_publish(d3); udma_desc_publish(d4); udma_desc_publish(d5);
        udma_start(d0);
    }

    while (r_cur < r1) {
        uint32_t dm_raw = 0u;
        int rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
        dm_st |= dm_raw;
        if (rc != UDMA_OK) {
            sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
            __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
            run_q3_gemv_glu_quant_range(gj, (r_cur & ~(unit_rows - 1u)) >> 5, g1, unit_g, tid);
            break;
        }

        uint32_t r_next = r_cur + take_cur;
        uint32_t take_next = 0u;
        uint32_t nxt = cur ^ 1u;
        if (r_next < r1) {
            take_next = (r1 - r_next) < sub_rows ? (r1 - r_next) : sub_rows;
            udma_desc_1d_t *d0 = &desc_bank[nxt][0].d1;
            udma_desc_1d_t *d1 = &desc_bank[nxt][1].d1;
            udma_desc_1d_t *d2 = &desc_bank[nxt][2].d1;
            udma_desc_1d_t *d3 = &desc_bank[nxt][3].d1;
            udma_desc_1d_t *d4 = &desc_bank[nxt][4].d1;
            udma_desc_1d_t *d5 = &desc_bank[nxt][5].d1;
            udma_build_1d(d0, d1,   gj->gate_lo2 + (size_t)r_next * lo2_stride,   slot_buf[nxt] + 0u,            take_next * lo2_stride,   ctrl_flags);
            udma_build_1d(d1, d2,   gj->gate_hi1 + (size_t)r_next * hi1_stride,   slot_buf[nxt] + 32u * 1024u,   take_next * hi1_stride,   ctrl_flags);
            udma_build_1d(d2, d3,   gj->gate_sc  + (size_t)r_next * n_col_groups, slot_buf[nxt] + 48u * 1024u,   take_next * sc_row_bytes, ctrl_flags);
            udma_build_1d(d3, d4,   gj->up_lo2   + (size_t)r_next * lo2_stride,   slot_buf[nxt] + 64u * 1024u,   take_next * lo2_stride,   ctrl_flags);
            udma_build_1d(d4, d5,   gj->up_hi1   + (size_t)r_next * hi1_stride,   slot_buf[nxt] + 96u * 1024u,   take_next * hi1_stride,   ctrl_flags);
            udma_build_1d(d5, NULL, gj->up_sc    + (size_t)r_next * n_col_groups, slot_buf[nxt] + 112u * 1024u,  take_next * sc_row_bytes, ctrl_flags);
            udma_desc_publish(d0); udma_desc_publish(d1); udma_desc_publish(d2);
            udma_desc_publish(d3); udma_desc_publish(d4); udma_desc_publish(d5);
            udma_start(d0);
        }

        uint32_t acc_off = r_cur & (unit_rows - 1u);
        run_q3_gemv_subblock_vtcm(
            slot_buf[cur] + 0u, slot_buf[cur] + 32u * 1024u,
            (const uint16_t *)(slot_buf[cur] + 48u * 1024u), g128 + acc_off, take_cur, cols, pad64
        );
        run_q3_gemv_subblock_vtcm(
            slot_buf[cur] + 64u * 1024u, slot_buf[cur] + 96u * 1024u,
            (const uint16_t *)(slot_buf[cur] + 112u * 1024u), u128 + acc_off, take_cur, cols, pad64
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
    __atomic_fetch_or(&g_ctx.q3_glu_job.udma_status, dm_st, __ATOMIC_RELAXED);
    __atomic_fetch_or(&g_ctx.q3_glu_job.udma_flags, sw_flags, __ATOMIC_RELAXED);
}

// ============================================================================
// Batched Multi-Token Q3_G32 Prefill & Speculative Verify GEMM (B = 1..32)
// VTCM quarter-packed layout: xb_q3_vtcm[t * XB_Q3_STRIDE_BYTES + g16 * 512]
// ============================================================================

// Fold 32 groups (2 lo2 vecs + 2 hi_b vecs = 1024 cols) across 4 tokens (re-materializes v_03/v_04 -> ZERO inner-loop spills!).
static __attribute__((always_inline)) inline void hvx_q3_pair32_1x4(
    HVX_Vector *a0, HVX_Vector *a1, HVX_Vector *a2, HVX_Vector *a3,
    HVX_Vector p0, HVX_Vector hb0, HVX_Vector p1, HVX_Vector hb1,
    HVX_Vector w_sc_hf, uint32_t is_hi,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    const HVX_Vector * __restrict xt3, const HVX_Vector * __restrict xs3, const HVX_Vector * __restrict xc3,
    uint32_t sum_idx, uint32_t sc_idx
) {
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
    HVX_Vector w0, w1, w2, w3;
    hvx_q3_unpack4(p0, hb0, v_03, v_04, &w0, &w1, &w2, &w3);
    HVX_Vector d0 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt0[0], xt0[1], xt0[2], xt0[3]);
    HVX_Vector d1 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt1[0], xt1[1], xt1[2], xt1[3]);
    HVX_Vector d2 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt2[0], xt2[1], xt2[2], xt2[3]);
    HVX_Vector d3 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt3[0], xt3[1], xt3[2], xt3[3]);

    hvx_q3_unpack4(p1, hb1, Q6_Vb_vsplat_R(0x03), Q6_Vb_vsplat_R(0x04), &w0, &w1, &w2, &w3);

    #define Q3_FOLD_TOK_PAIR(XT, XS, XC, D_EVEN, ACC) do { \
        HVX_Vector _do = hvx_q3_dot16_unpacked(w0, w1, w2, w3, (XT)[4], (XT)[5], (XT)[6], (XT)[7]); \
        HVX_Vector _dots = hvx_deal_add_w(_do, (D_EVEN)); \
        _dots = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(_dots, _dots), (XS)[sum_idx]); \
        HVX_Vector _vz = Q6_V_vzero(); \
        HVX_VectorPair _eo = is_hi ? Q6_W_vdeal_VVR(_dots, _vz, -4) : Q6_W_vdeal_VVR(_vz, _dots, -4); \
        HVX_VectorPair _sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, (XC)[sc_idx]); \
        *(ACC) = Q6_Vqf32_vadd_Vqf32Vqf32(*(ACC), Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(_eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(_sc)))); \
        *(ACC) = Q6_Vqf32_vadd_Vqf32Vqf32(*(ACC), Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(_eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(_sc)))); \
    } while (0)

    Q3_FOLD_TOK_PAIR(xt0, xs0, xc0, d0, a0);
    Q3_FOLD_TOK_PAIR(xt1, xs1, xc1, d1, a1);
    Q3_FOLD_TOK_PAIR(xt2, xs2, xc2, d2, a2);
    Q3_FOLD_TOK_PAIR(xt3, xs3, xc3, d3, a3);
    #undef Q3_FOLD_TOK_PAIR
}

// Fold 16 groups (1 lo2 vec + 1 hi_b vec = 512 cols) across 4 tokens (for rem == 1 or rem == 3 tails).
static __attribute__((always_inline)) inline void hvx_q3_single16_1x4(
    HVX_Vector *a0, HVX_Vector *a1, HVX_Vector *a2, HVX_Vector *a3,
    HVX_Vector p0, HVX_Vector hb0,
    HVX_Vector w_sc_hf, uint32_t is_hi,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    const HVX_Vector * __restrict xt3, const HVX_Vector * __restrict xs3, const HVX_Vector * __restrict xc3,
    uint32_t sum_idx, uint32_t sc_idx
) {
    HVX_Vector w0, w1, w2, w3;
    hvx_q3_unpack4(p0, hb0, Q6_Vb_vsplat_R(0x03), Q6_Vb_vsplat_R(0x04), &w0, &w1, &w2, &w3);

    #define Q3_FOLD_TOK_SINGLE(XT, XS, XC, ACC) do { \
        HVX_Vector _de = hvx_q3_dot16_unpacked(w0, w1, w2, w3, (XT)[0], (XT)[1], (XT)[2], (XT)[3]); \
        HVX_Vector _vz = Q6_V_vzero(); \
        HVX_Vector _dots = hvx_deal_add_w(_vz, _de); \
        _dots = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(_dots, _dots), (XS)[sum_idx]); \
        HVX_VectorPair _eo = is_hi ? Q6_W_vdeal_VVR(_dots, _vz, -4) : Q6_W_vdeal_VVR(_vz, _dots, -4); \
        HVX_VectorPair _sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, (XC)[sc_idx]); \
        *(ACC) = Q6_Vqf32_vadd_Vqf32Vqf32(*(ACC), Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(_eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(_sc)))); \
        *(ACC) = Q6_Vqf32_vadd_Vqf32Vqf32(*(ACC), Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(_eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(_sc)))); \
    } while (0)

    Q3_FOLD_TOK_SINGLE(xt0, xs0, xc0, a0);
    Q3_FOLD_TOK_SINGLE(xt1, xs1, xc1, a1);
    Q3_FOLD_TOK_SINGLE(xt2, xs2, xc2, a2);
    Q3_FOLD_TOK_SINGLE(xt3, xs3, xc3, a3);
    #undef Q3_FOLD_TOK_SINGLE
}

// Single-token Q3_G32 row dot reading from VTCM batched buffer xb_q3_vtcm[t] (for batch % 4 == 1 tail).
static __attribute__((always_inline)) inline HVX_Vector hvx_q3_dot16_vtcm(
    HVX_Vector p, HVX_Vector hi_b, const HVX_Vector * __restrict xb4,
    HVX_Vector v_03, HVX_Vector v_04
) {
    return hvx_q3_dot16(p, hi_b, xb4[0], xb4[1], xb4[2], xb4[3], v_03, v_04);
}

// Batched Q3_G32 GEMM leaf for cols % 2048 == 0 (2048, 4096, 6144, 10240, 12288)
// Streams each weight row ONCE from LPDDR5X across all B tokens (L1D-hot across 4-token quads!).
__attribute__((noinline))
static void run_q3_gemm_batch_even_aligned(
    const uint8_t * __restrict lo2_all,
    const uint8_t * __restrict hi1_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t rows, uint32_t r0, uint32_t r1, uint32_t cols, uint32_t batch, uint32_t do_pf
) {
    uint32_t lo2_stride = cols >> 2;
    uint32_t hi1_stride = cols >> 3;
    uint32_t n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1;
    uint32_t n_sb = cols >> 11;
    const int8_t *xb_base = g_ctx.xb_q3_vtcm;

    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t pf_rows = (lo2_stride <= 1024u) ? 8u : 4u;
    if (do_pf && r0 < r1) {
        uint32_t warm = (r1 - r0) < pf_rows ? (r1 - r0) : pf_rows;
        l2fetch_1d(lo2_all + (size_t)r0 * lo2_stride, warm * lo2_stride);
        l2fetch_1d(hi1_all + (size_t)r0 * hi1_stride, warm * hi1_stride);
        l2fetch_1d(sc_all  + (size_t)r0 * n_groups,   warm * sc_row_bytes);
    }

    for (uint32_t r = r0; r < r1; r++) {
        if (do_pf && ((r - r0) & (pf_rows - 1u)) == 0u && r + pf_rows < r1) {
            uint32_t pf = (r1 - (r + pf_rows)) < pf_rows ? (r1 - (r + pf_rows)) : pf_rows;
            l2fetch_1d(lo2_all + (size_t)(r + pf_rows) * lo2_stride, pf * lo2_stride);
            l2fetch_1d(hi1_all + (size_t)(r + pf_rows) * hi1_stride, pf * hi1_stride);
            l2fetch_1d(sc_all  + (size_t)(r + pf_rows) * n_groups,   pf * sc_row_bytes);
        }
        const HVX_Vector *qv  = (const HVX_Vector *)(lo2_all + (size_t)r * lo2_stride);
        const HVX_Vector *hv  = (const HVX_Vector *)(hi1_all + (size_t)r * hi1_stride);
        const HVX_Vector *scv = (const HVX_Vector *)(sc_all  + (size_t)r * n_groups);

        uint32_t t0 = 0u;
        for (; t0 + 2u <= batch; t0 += 4u) {
            uint32_t rem_t = batch - t0;
            uint32_t i1 = t0 + 1u;
            uint32_t i2 = (rem_t >= 3u) ? (t0 + 2u) : t0;
            uint32_t i3 = (rem_t >= 4u) ? (t0 + 3u) : t0;
            const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)t0 * XB_Q3_STRIDE_BYTES);
            const HVX_Vector *xt1 = (const HVX_Vector *)(xb_base + (size_t)i1 * XB_Q3_STRIDE_BYTES);
            const HVX_Vector *xt2 = (const HVX_Vector *)(xb_base + (size_t)i2 * XB_Q3_STRIDE_BYTES);
            const HVX_Vector *xt3 = (const HVX_Vector *)(xb_base + (size_t)i3 * XB_Q3_STRIDE_BYTES);
            const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_q3_sum_x7[t0];
            const HVX_Vector *xc0 = (const HVX_Vector *)g_xb_q3_sc[t0];
            const HVX_Vector *xs1 = (const HVX_Vector *)g_xb_q3_sum_x7[i1];
            const HVX_Vector *xc1 = (const HVX_Vector *)g_xb_q3_sc[i1];
            const HVX_Vector *xs2 = (const HVX_Vector *)g_xb_q3_sum_x7[i2];
            const HVX_Vector *xc2 = (const HVX_Vector *)g_xb_q3_sc[i2];
            const HVX_Vector *xs3 = (const HVX_Vector *)g_xb_q3_sum_x7[i3];
            const HVX_Vector *xc3 = (const HVX_Vector *)g_xb_q3_sc[i3];

            HVX_Vector a0 = v_zero, a1 = v_zero, a2 = v_zero, a3 = v_zero;
            for (uint32_t sb = 0; sb < n_sb; sb++) {
                uint32_t b = sb << 2;
                uint32_t h = sb << 1;
                uint32_t xb = b << 2;
                HVX_Vector w_sc = scv[sb];

                HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv[h + 0u], Q6_Vb_vsplat_R(0x0f));
                hvx_q3_pair32_1x4(
                    &a0, &a1, &a2, &a3,
                    qv[b + 0u], Q6_V_lo_W(hp0), qv[b + 1u], Q6_V_hi_W(hp0),
                    w_sc, 0u,
                    xt0 + xb, xs0, xc0, xt1 + xb, xs1, xc1,
                    xt2 + xb, xs2, xc2, xt3 + xb, xs3, xc3,
                    h + 0u, sb
                );

                HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv[h + 1u], Q6_Vb_vsplat_R(0x0f));
                hvx_q3_pair32_1x4(
                    &a0, &a1, &a2, &a3,
                    qv[b + 2u], Q6_V_lo_W(hp1), qv[b + 3u], Q6_V_hi_W(hp1),
                    w_sc, 1u,
                    xt0 + xb + 8u, xs0, xc0, xt1 + xb + 8u, xs1, xc1,
                    xt2 + xb + 8u, xs2, xc2, xt3 + xb + 8u, xs3, xc3,
                    h + 1u, sb
                );
            }
            hvx_reduce4_qf32_store_rem(a0, a1, a2, a3, out, rows, t0, r, rem_t);
        }
        if (t0 < batch) {
            const HVX_Vector *xt = (const HVX_Vector *)(xb_base + (size_t)t0 * XB_Q3_STRIDE_BYTES);
            const HVX_Vector *xs = (const HVX_Vector *)g_xb_q3_sum_x7[t0];
            const HVX_Vector *xc = (const HVX_Vector *)g_xb_q3_sc[t0];
            HVX_Vector acc = v_zero;
            for (uint32_t sb = 0; sb < n_sb; sb++) {
                uint32_t b = sb << 2;
                uint32_t h = sb << 1;
                uint32_t xb = b << 2;
                HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv[h + 0u], v_0f);
                HVX_Vector d0 = hvx_q3_dot16_vtcm(qv[b + 0u], Q6_V_lo_W(hp0), xt + xb + 0u, v_03, v_04);
                HVX_Vector d1 = hvx_q3_dot16_vtcm(qv[b + 1u], Q6_V_hi_W(hp0), xt + xb + 4u, v_03, v_04);
                HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
                dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), xs[h + 0u]);

                HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv[h + 1u], v_0f);
                HVX_Vector d2 = hvx_q3_dot16_vtcm(qv[b + 2u], Q6_V_lo_W(hp1), xt + xb + 8u, v_03, v_04);
                HVX_Vector d3 = hvx_q3_dot16_vtcm(qv[b + 3u], Q6_V_hi_W(hp1), xt + xb + 12u, v_03, v_04);
                HVX_Vector dots_hi = hvx_deal_add_w(d3, d2);
                dots_hi = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_hi, dots_hi), xs[h + 1u]);

                acc = hvx_q3_fold64(acc, dots_lo, dots_hi, scv[sb], xc[sb]);
            }
            out[(size_t)t0 * rows + r] = hvx_reduce_qf32_scalar(acc);
        }
    }
}

// Batched Q3_G32 GEMM leaf for cols % 1024 == 512 (512, 1536, 2560, ...) — 2-row paired, 100% aligned vmem()!
// Processes row pairs (r, r+1) sharing H_mid across all 4-token quads (single DRAM pass per B tokens!).
__attribute__((noinline))
static void run_q3_gemm_batch_2row_odd_paired(
    const uint8_t * __restrict lo2_all,
    const uint8_t * __restrict hi1_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t rows, uint32_t r0, uint32_t r1, uint32_t cols, uint32_t batch, HVX_Vector v_tail_mask, uint32_t do_pf
) {
    uint32_t lo2_stride = cols >> 2;
    uint32_t hi1_stride = cols >> 3;
    uint32_t n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1;
    uint32_t n_hvx = cols >> 9;
    uint32_t n_sb = n_hvx >> 2;
    uint32_t rem = n_hvx & 3u; // 1 or 3
    uint32_t m = n_hvx >> 1;
    const int8_t *xb_base = g_ctx.xb_q3_vtcm;
    const uint8_t *sc_bytes = (const uint8_t *)sc_all;

    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t pf_rows = 8u;
    if (do_pf && r0 < r1) {
        uint32_t warm = (r1 - r0) < pf_rows ? (r1 - r0) : pf_rows;
        l2fetch_1d(lo2_all  + (size_t)r0 * lo2_stride,   warm * lo2_stride);
        l2fetch_1d(hi1_all  + (size_t)r0 * hi1_stride,   warm * hi1_stride);
        l2fetch_1d(sc_bytes + (size_t)r0 * sc_row_bytes, warm * sc_row_bytes);
    }

    for (uint32_t r = r0; r + 1u < r1; r += 2u) {
        if (do_pf && ((r - r0) & 7u) == 0u && r + 8u < r1) {
            uint32_t pf = (r1 - (r + 8u)) < 8u ? (r1 - (r + 8u)) : 8u;
            l2fetch_1d(lo2_all  + (size_t)(r + 8u) * lo2_stride,   pf * lo2_stride);
            l2fetch_1d(hi1_all  + (size_t)(r + 8u) * hi1_stride,   pf * hi1_stride);
            l2fetch_1d(sc_bytes + (size_t)(r + 8u) * sc_row_bytes, pf * sc_row_bytes);
        }
        const HVX_Vector *qv0 = (const HVX_Vector *)(lo2_all + (size_t)(r + 0u) * lo2_stride);
        const HVX_Vector *qv1 = (const HVX_Vector *)(lo2_all + (size_t)(r + 1u) * lo2_stride);
        const HVX_Vector *hv_pair = (const HVX_Vector *)(hi1_all + (size_t)r * hi1_stride);
        size_t sc_off0 = (size_t)(r + 0u) * sc_row_bytes;
        size_t sc_off1 = (size_t)(r + 1u) * sc_row_bytes;

        uint32_t t0 = 0u;
        for (; t0 + 2u <= batch; t0 += 4u) {
            uint32_t rem_t = batch - t0;
            uint32_t i1 = t0 + 1u;
            uint32_t i2 = (rem_t >= 3u) ? (t0 + 2u) : t0;
            uint32_t i3 = (rem_t >= 4u) ? (t0 + 3u) : t0;
            const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)t0 * XB_Q3_STRIDE_BYTES);
            const HVX_Vector *xt1 = (const HVX_Vector *)(xb_base + (size_t)i1 * XB_Q3_STRIDE_BYTES);
            const HVX_Vector *xt2 = (const HVX_Vector *)(xb_base + (size_t)i2 * XB_Q3_STRIDE_BYTES);
            const HVX_Vector *xt3 = (const HVX_Vector *)(xb_base + (size_t)i3 * XB_Q3_STRIDE_BYTES);
            const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_q3_sum_x7[t0];
            const HVX_Vector *xc0 = (const HVX_Vector *)g_xb_q3_sc[t0];
            const HVX_Vector *xs1 = (const HVX_Vector *)g_xb_q3_sum_x7[i1];
            const HVX_Vector *xc1 = (const HVX_Vector *)g_xb_q3_sc[i1];
            const HVX_Vector *xs2 = (const HVX_Vector *)g_xb_q3_sum_x7[i2];
            const HVX_Vector *xc2 = (const HVX_Vector *)g_xb_q3_sc[i2];
            const HVX_Vector *xs3 = (const HVX_Vector *)g_xb_q3_sum_x7[i3];
            const HVX_Vector *xc3 = (const HVX_Vector *)g_xb_q3_sc[i3];

            // ---- Row r (even) ----
            HVX_Vector a0 = v_zero, a1 = v_zero, a2 = v_zero, a3 = v_zero;
            for (uint32_t sb = 0; sb < n_sb; sb++) {
                uint32_t b = sb << 2;
                uint32_t h = sb << 1;
                uint32_t xb = b << 2;
                HVX_Vector w_sc = hvx_load_sc_mod32(sc_bytes, sc_off0 + ((size_t)sb << 7));

                HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv_pair[h + 0u], Q6_Vb_vsplat_R(0x0f));
                hvx_q3_pair32_1x4(
                    &a0, &a1, &a2, &a3,
                    qv0[b + 0u], Q6_V_lo_W(hp0), qv0[b + 1u], Q6_V_hi_W(hp0),
                    w_sc, 0u,
                    xt0 + xb, xs0, xc0, xt1 + xb, xs1, xc1,
                    xt2 + xb, xs2, xc2, xt3 + xb, xs3, xc3,
                    h + 0u, sb
                );
                HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv_pair[h + 1u], Q6_Vb_vsplat_R(0x0f));
                hvx_q3_pair32_1x4(
                    &a0, &a1, &a2, &a3,
                    qv0[b + 2u], Q6_V_lo_W(hp1), qv0[b + 3u], Q6_V_hi_W(hp1),
                    w_sc, 1u,
                    xt0 + xb + 8u, xs0, xc0, xt1 + xb + 8u, xs1, xc1,
                    xt2 + xb + 8u, xs2, xc2, xt3 + xb + 8u, xs3, xc3,
                    h + 1u, sb
                );
            }
            HVX_Vector hb_r1_first;
            {
                uint32_t b = n_sb << 2;
                uint32_t h = n_sb << 1;
                uint32_t xb = b << 2;
                HVX_Vector w_sc = Q6_V_vand_VV(hvx_load_sc_mod32(sc_bytes, sc_off0 + ((size_t)n_sb << 7)), v_tail_mask);
                if (rem == 1u) {
                    HVX_VectorPair hpm = hvx_q3_unpack_hi1(hv_pair[m], Q6_Vb_vsplat_R(0x0f));
                    hb_r1_first = Q6_V_hi_W(hpm);
                    hvx_q3_single16_1x4(
                        &a0, &a1, &a2, &a3, qv0[b + 0u], Q6_V_lo_W(hpm),
                        w_sc, 0u,
                        xt0 + xb, xs0, xc0, xt1 + xb, xs1, xc1,
                        xt2 + xb, xs2, xc2, xt3 + xb, xs3, xc3,
                        h + 0u, n_sb
                    );
                } else {
                    HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv_pair[m - 1u], Q6_Vb_vsplat_R(0x0f));
                    hvx_q3_pair32_1x4(
                        &a0, &a1, &a2, &a3,
                        qv0[b + 0u], Q6_V_lo_W(hp0), qv0[b + 1u], Q6_V_hi_W(hp0),
                        w_sc, 0u,
                        xt0 + xb, xs0, xc0, xt1 + xb, xs1, xc1,
                        xt2 + xb, xs2, xc2, xt3 + xb, xs3, xc3,
                        h + 0u, n_sb
                    );
                    HVX_VectorPair hpm = hvx_q3_unpack_hi1(hv_pair[m], Q6_Vb_vsplat_R(0x0f));
                    hb_r1_first = Q6_V_hi_W(hpm);
                    hvx_q3_single16_1x4(
                        &a0, &a1, &a2, &a3, qv0[b + 2u], Q6_V_lo_W(hpm),
                        w_sc, 1u,
                        xt0 + xb + 8u, xs0, xc0, xt1 + xb + 8u, xs1, xc1,
                        xt2 + xb + 8u, xs2, xc2, xt3 + xb + 8u, xs3, xc3,
                        h + 1u, n_sb
                    );
                }
            }
            hvx_reduce4_qf32_store_rem(a0, a1, a2, a3, out, rows, t0, r + 0u, rem_t);

            // ---- Row r+1 (odd) ----
            a0 = v_zero; a1 = v_zero; a2 = v_zero; a3 = v_zero;
            HVX_Vector hb_carry = hb_r1_first;
            uint32_t hi_idx = m + 1u;
            for (uint32_t sb = 0; sb < n_sb; sb++) {
                uint32_t b = sb << 2;
                uint32_t h = sb << 1;
                uint32_t xb = b << 2;
                HVX_Vector w_sc = hvx_load_sc_mod32(sc_bytes, sc_off1 + ((size_t)sb << 7));

                HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv_pair[hi_idx + 0u], Q6_Vb_vsplat_R(0x0f));
                hvx_q3_pair32_1x4(
                    &a0, &a1, &a2, &a3,
                    qv1[b + 0u], hb_carry, qv1[b + 1u], Q6_V_lo_W(hp0),
                    w_sc, 0u,
                    xt0 + xb, xs0, xc0, xt1 + xb, xs1, xc1,
                    xt2 + xb, xs2, xc2, xt3 + xb, xs3, xc3,
                    h + 0u, sb
                );
                HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv_pair[hi_idx + 1u], Q6_Vb_vsplat_R(0x0f));
                hvx_q3_pair32_1x4(
                    &a0, &a1, &a2, &a3,
                    qv1[b + 2u], Q6_V_hi_W(hp0), qv1[b + 3u], Q6_V_lo_W(hp1),
                    w_sc, 1u,
                    xt0 + xb + 8u, xs0, xc0, xt1 + xb + 8u, xs1, xc1,
                    xt2 + xb + 8u, xs2, xc2, xt3 + xb + 8u, xs3, xc3,
                    h + 1u, sb
                );
                hb_carry = Q6_V_hi_W(hp1);
                hi_idx += 2u;
            }
            {
                uint32_t b = n_sb << 2;
                uint32_t h = n_sb << 1;
                uint32_t xb = b << 2;
                HVX_Vector w_sc = Q6_V_vand_VV(hvx_load_sc_mod32(sc_bytes, sc_off1 + ((size_t)n_sb << 7)), v_tail_mask);
                if (rem == 1u) {
                    hvx_q3_single16_1x4(
                        &a0, &a1, &a2, &a3, qv1[b + 0u], hb_carry,
                        w_sc, 0u,
                        xt0 + xb, xs0, xc0, xt1 + xb, xs1, xc1,
                        xt2 + xb, xs2, xc2, xt3 + xb, xs3, xc3,
                        h + 0u, n_sb
                    );
                } else {
                    HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv_pair[hi_idx], Q6_Vb_vsplat_R(0x0f));
                    hvx_q3_pair32_1x4(
                        &a0, &a1, &a2, &a3,
                        qv1[b + 0u], hb_carry, qv1[b + 1u], Q6_V_lo_W(hp0),
                        w_sc, 0u,
                        xt0 + xb, xs0, xc0, xt1 + xb, xs1, xc1,
                        xt2 + xb, xs2, xc2, xt3 + xb, xs3, xc3,
                        h + 0u, n_sb
                    );
                    hvx_q3_single16_1x4(
                        &a0, &a1, &a2, &a3, qv1[b + 2u], Q6_V_hi_W(hp0),
                        w_sc, 1u,
                        xt0 + xb + 8u, xs0, xc0, xt1 + xb + 8u, xs1, xc1,
                        xt2 + xb + 8u, xs2, xc2, xt3 + xb + 8u, xs3, xc3,
                        h + 1u, n_sb
                    );
                }
            }
            hvx_reduce4_qf32_store_rem(a0, a1, a2, a3, out, rows, t0, r + 1u, rem_t);
        }

        // Trailing single token if batch % 4 == 1
        if (t0 < batch) {
            const HVX_Vector *xt = (const HVX_Vector *)(xb_base + (size_t)t0 * XB_Q3_STRIDE_BYTES);
            const HVX_Vector *xs = (const HVX_Vector *)g_xb_q3_sum_x7[t0];
            const HVX_Vector *xc = (const HVX_Vector *)g_xb_q3_sc[t0];

            HVX_Vector a0 = v_zero;
            for (uint32_t sb = 0; sb < n_sb; sb++) {
                uint32_t b = sb << 2, h = sb << 1, xb = b << 2;
                HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv_pair[h + 0u], v_0f);
                HVX_Vector d0 = hvx_q3_dot16_vtcm(qv0[b + 0u], Q6_V_lo_W(hp0), xt + xb + 0u, v_03, v_04);
                HVX_Vector d1 = hvx_q3_dot16_vtcm(qv0[b + 1u], Q6_V_hi_W(hp0), xt + xb + 4u, v_03, v_04);
                HVX_Vector dl = hvx_deal_add_w(d1, d0);
                dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs[h + 0u]);
                HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv_pair[h + 1u], v_0f);
                HVX_Vector d2 = hvx_q3_dot16_vtcm(qv0[b + 2u], Q6_V_lo_W(hp1), xt + xb + 8u, v_03, v_04);
                HVX_Vector d3 = hvx_q3_dot16_vtcm(qv0[b + 3u], Q6_V_hi_W(hp1), xt + xb + 12u, v_03, v_04);
                HVX_Vector dh = hvx_deal_add_w(d3, d2);
                dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs[h + 1u]);
                a0 = hvx_q3_fold64(a0, dl, dh, hvx_load_sc_mod32(sc_bytes, sc_off0 + ((size_t)sb << 7)), xc[sb]);
            }
            HVX_Vector hb_r1_first;
            {
                uint32_t b = n_sb << 2, h = n_sb << 1, xb = b << 2;
                HVX_Vector dl, dh;
                if (rem == 1u) {
                    HVX_VectorPair hpm = hvx_q3_unpack_hi1(hv_pair[m], v_0f);
                    hb_r1_first = Q6_V_hi_W(hpm);
                    dl = hvx_deal_add_w(v_zero, hvx_q3_dot16_vtcm(qv0[b + 0u], Q6_V_lo_W(hpm), xt + xb, v_03, v_04));
                    dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs[h + 0u]);
                    dh = v_zero;
                } else {
                    HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv_pair[m - 1u], v_0f);
                    HVX_Vector d0 = hvx_q3_dot16_vtcm(qv0[b + 0u], Q6_V_lo_W(hp0), xt + xb + 0u, v_03, v_04);
                    HVX_Vector d1 = hvx_q3_dot16_vtcm(qv0[b + 1u], Q6_V_hi_W(hp0), xt + xb + 4u, v_03, v_04);
                    dl = hvx_deal_add_w(d1, d0);
                    dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs[h + 0u]);
                    HVX_VectorPair hpm = hvx_q3_unpack_hi1(hv_pair[m], v_0f);
                    hb_r1_first = Q6_V_hi_W(hpm);
                    dh = hvx_deal_add_w(v_zero, hvx_q3_dot16_vtcm(qv0[b + 2u], Q6_V_lo_W(hpm), xt + xb + 8u, v_03, v_04));
                    dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs[h + 1u]);
                }
                a0 = hvx_q3_fold64(a0, dl, dh, Q6_V_vand_VV(hvx_load_sc_mod32(sc_bytes, sc_off0 + ((size_t)n_sb << 7)), v_tail_mask), xc[n_sb]);
            }

            HVX_Vector a1 = v_zero;
            HVX_Vector hb_carry = hb_r1_first;
            uint32_t hi_idx = m + 1u;
            for (uint32_t sb = 0; sb < n_sb; sb++) {
                uint32_t b = sb << 2, h = sb << 1, xb = b << 2;
                HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv_pair[hi_idx + 0u], v_0f);
                HVX_Vector d0 = hvx_q3_dot16_vtcm(qv1[b + 0u], hb_carry,       xt + xb + 0u, v_03, v_04);
                HVX_Vector d1 = hvx_q3_dot16_vtcm(qv1[b + 1u], Q6_V_lo_W(hp0), xt + xb + 4u, v_03, v_04);
                HVX_Vector dl = hvx_deal_add_w(d1, d0);
                dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs[h + 0u]);
                HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv_pair[hi_idx + 1u], v_0f);
                HVX_Vector d2 = hvx_q3_dot16_vtcm(qv1[b + 2u], Q6_V_hi_W(hp0), xt + xb + 8u, v_03, v_04);
                HVX_Vector d3 = hvx_q3_dot16_vtcm(qv1[b + 3u], Q6_V_lo_W(hp1), xt + xb + 12u, v_03, v_04);
                hb_carry = Q6_V_hi_W(hp1);
                hi_idx += 2u;
                HVX_Vector dh = hvx_deal_add_w(d3, d2);
                dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs[h + 1u]);
                a1 = hvx_q3_fold64(a1, dl, dh, hvx_load_sc_mod32(sc_bytes, sc_off1 + ((size_t)sb << 7)), xc[sb]);
            }
            {
                uint32_t b = n_sb << 2, h = n_sb << 1, xb = b << 2;
                HVX_Vector dl, dh;
                if (rem == 1u) {
                    dl = hvx_deal_add_w(v_zero, hvx_q3_dot16_vtcm(qv1[b + 0u], hb_carry, xt + xb, v_03, v_04));
                    dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs[h + 0u]);
                    dh = v_zero;
                } else {
                    HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv_pair[hi_idx], v_0f);
                    HVX_Vector d0 = hvx_q3_dot16_vtcm(qv1[b + 0u], hb_carry,       xt + xb + 0u, v_03, v_04);
                    HVX_Vector d1 = hvx_q3_dot16_vtcm(qv1[b + 1u], Q6_V_lo_W(hp0), xt + xb + 4u, v_03, v_04);
                    dl = hvx_deal_add_w(d1, d0);
                    dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs[h + 0u]);
                    dh = hvx_deal_add_w(v_zero, hvx_q3_dot16_vtcm(qv1[b + 2u], Q6_V_hi_W(hp0), xt + xb + 8u, v_03, v_04));
                    dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs[h + 1u]);
                }
                a1 = hvx_q3_fold64(a1, dl, dh, Q6_V_vand_VV(hvx_load_sc_mod32(sc_bytes, sc_off1 + ((size_t)n_sb << 7)), v_tail_mask), xc[n_sb]);
            }
            hvx_reduce2_qf32_store(a0, a1, &out[(size_t)t0 * rows + r + 0u], &out[(size_t)t0 * rows + r + 1u]);
        }
    }
}

// Batched Q3_G32 GEMM leaf for cols % 2048 == 1024 (1024, 3072, 9216) — aligned lo2 & hi1!
__attribute__((noinline))
static void run_q3_gemm_batch_even_rem2(
    const uint8_t * __restrict lo2_all,
    const uint8_t * __restrict hi1_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t rows, uint32_t r0, uint32_t r1, uint32_t cols, uint32_t batch, HVX_Vector v_tail_mask, uint32_t do_pf
) {
    uint32_t lo2_stride = cols >> 2;
    uint32_t hi1_stride = cols >> 3;
    uint32_t n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1;
    uint32_t n_sb = cols >> 11;
    const int8_t *xb_base = g_ctx.xb_q3_vtcm;
    const uint8_t *sc_bytes = (const uint8_t *)sc_all;

    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    for (uint32_t r = r0; r < r1; r++) {
        if (do_pf && ((r - r0) & 3u) == 0u && r + 4u < r1) {
            uint32_t pf = (r1 - (r + 4u)) < 4u ? (r1 - (r + 4u)) : 4u;
            l2fetch_1d(lo2_all  + (size_t)(r + 4u) * lo2_stride,   pf * lo2_stride);
            l2fetch_1d(hi1_all  + (size_t)(r + 4u) * hi1_stride,   pf * hi1_stride);
            l2fetch_1d(sc_bytes + (size_t)(r + 4u) * sc_row_bytes, pf * sc_row_bytes);
        }
        const HVX_Vector *qv = (const HVX_Vector *)(lo2_all + (size_t)r * lo2_stride);
        const HVX_Vector *hv = (const HVX_Vector *)(hi1_all + (size_t)r * hi1_stride);
        size_t sc_off = (size_t)r * sc_row_bytes;

        uint32_t t0 = 0u;
        for (; t0 + 2u <= batch; t0 += 4u) {
            uint32_t rem_t = batch - t0;
            uint32_t i1 = t0 + 1u;
            uint32_t i2 = (rem_t >= 3u) ? (t0 + 2u) : t0;
            uint32_t i3 = (rem_t >= 4u) ? (t0 + 3u) : t0;
            const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)t0 * XB_Q3_STRIDE_BYTES);
            const HVX_Vector *xt1 = (const HVX_Vector *)(xb_base + (size_t)i1 * XB_Q3_STRIDE_BYTES);
            const HVX_Vector *xt2 = (const HVX_Vector *)(xb_base + (size_t)i2 * XB_Q3_STRIDE_BYTES);
            const HVX_Vector *xt3 = (const HVX_Vector *)(xb_base + (size_t)i3 * XB_Q3_STRIDE_BYTES);
            const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_q3_sum_x7[t0];
            const HVX_Vector *xc0 = (const HVX_Vector *)g_xb_q3_sc[t0];
            const HVX_Vector *xs1 = (const HVX_Vector *)g_xb_q3_sum_x7[i1];
            const HVX_Vector *xc1 = (const HVX_Vector *)g_xb_q3_sc[i1];
            const HVX_Vector *xs2 = (const HVX_Vector *)g_xb_q3_sum_x7[i2];
            const HVX_Vector *xc2 = (const HVX_Vector *)g_xb_q3_sc[i2];
            const HVX_Vector *xs3 = (const HVX_Vector *)g_xb_q3_sum_x7[i3];
            const HVX_Vector *xc3 = (const HVX_Vector *)g_xb_q3_sc[i3];

            HVX_Vector a0 = v_zero, a1 = v_zero, a2 = v_zero, a3 = v_zero;
            for (uint32_t sb = 0; sb < n_sb; sb++) {
                uint32_t b = sb << 2, h = sb << 1, xb = b << 2;
                HVX_Vector w_sc = hvx_load_sc_mod32(sc_bytes, sc_off + ((size_t)sb << 7));
                HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv[h + 0u], Q6_Vb_vsplat_R(0x0f));
                hvx_q3_pair32_1x4(
                    &a0, &a1, &a2, &a3, qv[b + 0u], Q6_V_lo_W(hp0), qv[b + 1u], Q6_V_hi_W(hp0),
                    w_sc, 0u, xt0 + xb, xs0, xc0, xt1 + xb, xs1, xc1,
                    xt2 + xb, xs2, xc2, xt3 + xb, xs3, xc3, h + 0u, sb
                );
                HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv[h + 1u], Q6_Vb_vsplat_R(0x0f));
                hvx_q3_pair32_1x4(
                    &a0, &a1, &a2, &a3, qv[b + 2u], Q6_V_lo_W(hp1), qv[b + 3u], Q6_V_hi_W(hp1),
                    w_sc, 1u, xt0 + xb + 8u, xs0, xc0, xt1 + xb + 8u, xs1, xc1,
                    xt2 + xb + 8u, xs2, xc2, xt3 + xb + 8u, xs3, xc3, h + 1u, sb
                );
            }
            {
                uint32_t b = n_sb << 2, h = n_sb << 1, xb = b << 2;
                HVX_Vector w_sc = Q6_V_vand_VV(hvx_load_sc_mod32(sc_bytes, sc_off + ((size_t)n_sb << 7)), v_tail_mask);
                HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv[h], Q6_Vb_vsplat_R(0x0f));
                hvx_q3_pair32_1x4(
                    &a0, &a1, &a2, &a3, qv[b + 0u], Q6_V_lo_W(hp0), qv[b + 1u], Q6_V_hi_W(hp0),
                    w_sc, 0u, xt0 + xb, xs0, xc0, xt1 + xb, xs1, xc1,
                    xt2 + xb, xs2, xc2, xt3 + xb, xs3, xc3, h, n_sb
                );
            }
            hvx_reduce4_qf32_store_rem(a0, a1, a2, a3, out, rows, t0, r, rem_t);
        }
        if (t0 < batch) {
            const HVX_Vector *xt = (const HVX_Vector *)(xb_base + (size_t)t0 * XB_Q3_STRIDE_BYTES);
            const HVX_Vector *xs = (const HVX_Vector *)g_xb_q3_sum_x7[t0];
            const HVX_Vector *xc = (const HVX_Vector *)g_xb_q3_sc[t0];
            HVX_Vector acc = v_zero;
            for (uint32_t sb = 0; sb < n_sb; sb++) {
                uint32_t b = sb << 2, h = sb << 1, xb = b << 2;
                HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv[h + 0u], v_0f);
                HVX_Vector d0 = hvx_q3_dot16_vtcm(qv[b + 0u], Q6_V_lo_W(hp0), xt + xb + 0u, v_03, v_04);
                HVX_Vector d1 = hvx_q3_dot16_vtcm(qv[b + 1u], Q6_V_hi_W(hp0), xt + xb + 4u, v_03, v_04);
                HVX_Vector dl = hvx_deal_add_w(d1, d0);
                dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs[h + 0u]);
                HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hv[h + 1u], v_0f);
                HVX_Vector d2 = hvx_q3_dot16_vtcm(qv[b + 2u], Q6_V_lo_W(hp1), xt + xb + 8u, v_03, v_04);
                HVX_Vector d3 = hvx_q3_dot16_vtcm(qv[b + 3u], Q6_V_hi_W(hp1), xt + xb + 12u, v_03, v_04);
                HVX_Vector dh = hvx_deal_add_w(d3, d2);
                dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs[h + 1u]);
                acc = hvx_q3_fold64(acc, dl, dh, hvx_load_sc_mod32(sc_bytes, sc_off + ((size_t)sb << 7)), xc[sb]);
            }
            {
                uint32_t b = n_sb << 2, h = n_sb << 1, xb = b << 2;
                HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hv[h], v_0f);
                HVX_Vector d0 = hvx_q3_dot16_vtcm(qv[b + 0u], Q6_V_lo_W(hp0), xt + xb + 0u, v_03, v_04);
                HVX_Vector d1 = hvx_q3_dot16_vtcm(qv[b + 1u], Q6_V_hi_W(hp0), xt + xb + 4u, v_03, v_04);
                HVX_Vector dl = hvx_deal_add_w(d1, d0);
                dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs[h]);
                acc = hvx_q3_fold64(acc, dl, v_zero, Q6_V_vand_VV(hvx_load_sc_mod32(sc_bytes, sc_off + ((size_t)n_sb << 7)), v_tail_mask), xc[n_sb]);
            }
            out[(size_t)t0 * rows + r] = hvx_reduce_qf32_scalar(acc);
        }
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
            HVX_Vector d0 = hvx_q3_dot16_vtcm(qv[b + 0u], Q6_V_lo_W(hp0), xt + xb + 0u, v_03, v_04);
            HVX_Vector d1 = hvx_q3_dot16_vtcm(qv[b + 1u], Q6_V_hi_W(hp0), xt + xb + 4u, v_03, v_04);
            HVX_Vector dl = hvx_deal_add_w(d1, d0);
            dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs[h + 0u]);

            HVX_Vector H1 = hvx_load_tail_u64_safe(hi1_row + ((size_t)(h + 1u) << 7), 16u, pad64, v_zero);
            HVX_VectorPair hp1 = hvx_q3_unpack_hi1(H1, v_0f);
            HVX_Vector d2 = hvx_q3_dot16_vtcm(qv[b + 2u], Q6_V_lo_W(hp1), xt + xb + 8u, v_03, v_04);
            HVX_Vector d3 = hvx_q3_dot16_vtcm(qv[b + 3u], Q6_V_hi_W(hp1), xt + xb + 12u, v_03, v_04);
            HVX_Vector dh = hvx_deal_add_w(d3, d2);
            dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs[h + 1u]);

            HVX_Vector w_sc = hvx_load_tail_u64_safe(sc_row + (sb << 6), 16u, pad64, v_zero);
            acc = hvx_q3_fold64(acc, dl, dh, w_sc, xc[sb]);
        }
        if (rem > 0u) {
            uint32_t b = n_sb << 2, h = n_sb << 1, xb = b << 2;
            HVX_Vector H0 = hvx_load_tail_u64_safe(hi1_row + ((size_t)h << 7), (rem >= 2u) ? 16u : 8u, pad64, v_zero);
            HVX_VectorPair hp0 = hvx_q3_unpack_hi1(H0, v_0f);
            HVX_Vector d0 = hvx_q3_dot16_vtcm(qv[b + 0u], Q6_V_lo_W(hp0), xt + xb + 0u, v_03, v_04);
            HVX_Vector d1 = (rem >= 2u)
                ? hvx_q3_dot16_vtcm(qv[b + 1u], Q6_V_hi_W(hp0), xt + xb + 4u, v_03, v_04)
                : v_zero;
            HVX_Vector dl = hvx_deal_add_w(d1, d0);
            dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs[h + 0u]);

            HVX_Vector dh = v_zero;
            if (rem >= 3u) {
                HVX_Vector H1 = hvx_load_tail_u64_safe(hi1_row + ((size_t)(h + 1u) << 7), 8u, pad64, v_zero);
                HVX_VectorPair hp1 = hvx_q3_unpack_hi1(H1, v_0f);
                HVX_Vector d2 = hvx_q3_dot16_vtcm(qv[b + 2u], Q6_V_lo_W(hp1), xt + xb + 8u, v_03, v_04);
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

    HVX_Vector v_tail_mask = hvx_make_tail_mask_q3(rem, pad64);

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
    if (rem != 0u && r1_fast == rows) {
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
    uint32_t tile_rows = max_lo2_rows < max_hi1_rows ? max_lo2_rows : max_hi1_rows;
    if (max_sc_rows < tile_rows) tile_rows = max_sc_rows;
    if (tile_rows > 64u) tile_rows = 64u;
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
            if (((cols >> 9) & 3u) != 0u && r1_fast_fb == rows) {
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

