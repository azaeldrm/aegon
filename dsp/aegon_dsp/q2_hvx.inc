// ============================================================================
// Pure-HVX Q2_G32 (2.50 bpw) & Q2_G64 (2.25 bpw) Dense-Trunk Kernels +
// Fused FWHT Activation Quantizers for Hexagon v75 (128B HVX)
//
// Formats:
//   Q2_G32 (cols % 512 == 0):
//     - qs:     [rows, cols/4]   (128B aligned; 8B per 32-el group)
//     - scales: [rows, cols/32]  (128B aligned; f16 LE)
//     - Shares quarter-packed activation buffer x_q3[0..3] & x_q3_sc_hf with Q3_G32!
//       Uses x_q2_sum_x3 = 3 * sum(x_q) instead of x_q3_sum_x7 = 7 * sum(x_q).
//
//   Q2_G64 (cols % 512 == 0):
//     - qs:     [rows, cols/4]   (128B aligned; 16B per 64-el group)
//       b[0..16]: [1:0]=el j, [3:2]=el j+16, [5:4]=el j+32, [7:6]=el j+48
//     - scales: [rows, cols/64]  (128B aligned; f16 LE)
//     - Uses exact Q8_G32 activation quantization (matches CPU dot_q2_g64_row):
//       x_q2g64[0..3] (16B per 64-el group per quarter), x_q2g64_sc_hf (f16(0.5*x_sc)),
//       x_q2g64_sum_even_x3 (3*sum(x_q[2G])), x_q2g64_sum_odd_x3 (3*sum(x_q[2G+1])).
//     - Weight scale duplication via single-cycle Q6_W_vshuff_VVR(w_sc, w_sc, -2)
//       gives [w0,w0,w1,w1,...,w31,w31], aligning lo/hi of Q6_Wqf32_vmpy_VhfVhf
//       directly with d_even / d_odd (ZERO vdeal in the fold!).
// ============================================================================

#ifndef AEGON_Q2_HVX_INC
#define AEGON_Q2_HVX_INC

#ifndef AEGON_HVX_PTR_BARRIER6
#ifdef __hexagon__
#define AEGON_HVX_PTR_BARRIER6(a, b, c, d, e, f) \
    __asm__ volatile("" : "+r"(a), "+r"(b), "+r"(c), "+r"(d), "+r"(e), "+r"(f))
#else
#define AEGON_HVX_PTR_BARRIER6(a, b, c, d, e, f) do { } while (0)
#endif
#endif

// ============================================================================
// Core HVX Primitives (compiled both on Hexagon v75 and under host HVX emu!)
// ============================================================================

// Pure-HVX 32-element Q8_G32 quantizer for Q2_G32 / Q2_G64:
// Writes f16(0.5 * scale) and 3 * sum(x_q); returns 32 packed int8 bytes in lanes [0..31].
#ifndef AEGON_QUANT_Q2_CORE_DEFINED
#define AEGON_QUANT_Q2_CORE_DEFINED
static __attribute__((always_inline)) inline HVX_Vector hvx_quant_group32_q2_vec(
    HVX_Vector v,
    uint16_t *out_sc_hf_half,
    int32_t *out_sum_x3
) {
    HVX_Vector v_abs = Q6_V_vand_VV(v, Q6_V_vsplat_R(0x7fffffff));
    HVX_Vector m = Q6_Vw_vmax_VwVw(v_abs, Q6_V_vror_VR(v_abs, 64));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 32));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 16));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 8));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 4));
    union { int32_t i; float f; } u_max;
    u_max.i = Q6_R_vextract_VR(m, 0);
    float amax = u_max.f;
    float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
    *out_sc_hf_half = f32_to_f16_bits(scale * 0.5f);

    HVX_Vector v_inv = hvx_splat_f32(inv);
    HVX_Vector v_sc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v, v_inv));
    HVX_Vector v_rnd = Q6_V_vor_VV(
        Q6_V_vand_VV(v_sc, Q6_V_vsplat_R((int32_t)0x80000000u)),
        Q6_V_vsplat_R(0x3f000000)
    );
    HVX_Vector v_q = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_sc, v_rnd)));
    v_q = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(v_q, Q6_V_vsplat_R(127)), Q6_V_vsplat_R(-127));

    HVX_Vector v_s = Q6_Vw_vadd_VwVw(v_q, Q6_V_vror_VR(v_q, 64));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 32));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 16));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 8));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 4));
    int32_t s = Q6_R_vextract_VR(v_s, 0);
    *out_sum_x3 = s * 3;

    HVX_Vector vh = Q6_Vh_vpacke_VwVw(v_q, v_q);
    return Q6_Vb_vpacke_VhVh(vh, vh);
}

// Unified 32-element Q8_G32 quantizer returning (vb, scale, sum) for multi-format consumers.
static __attribute__((always_inline)) inline HVX_Vector hvx_quant_group32_core(
    HVX_Vector v, float *out_scale, int32_t *out_sum
) {
    HVX_Vector v_abs = Q6_V_vand_VV(v, Q6_V_vsplat_R(0x7fffffff));
    HVX_Vector m = Q6_Vw_vmax_VwVw(v_abs, Q6_V_vror_VR(v_abs, 64));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 32));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 16));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 8));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 4));
    union { int32_t i; float f; } u_max;
    u_max.i = Q6_R_vextract_VR(m, 0);
    float amax = u_max.f;
    float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
    *out_scale = scale;

    HVX_Vector v_inv = hvx_splat_f32(inv);
    HVX_Vector v_sc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v, v_inv));
    HVX_Vector v_rnd = Q6_V_vor_VV(
        Q6_V_vand_VV(v_sc, Q6_V_vsplat_R((int32_t)0x80000000u)),
        Q6_V_vsplat_R(0x3f000000)
    );
    HVX_Vector v_q = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_sc, v_rnd)));
    v_q = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(v_q, Q6_V_vsplat_R(127)), Q6_V_vsplat_R(-127));

    HVX_Vector v_s = Q6_Vw_vadd_VwVw(v_q, Q6_V_vror_VR(v_q, 64));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 32));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 16));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 8));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 4));
    *out_sum = Q6_R_vextract_VR(v_s, 0);

    HVX_Vector vh = Q6_Vh_vpacke_VwVw(v_q, v_q);
    return Q6_Vb_vpacke_VhVh(vh, vh);
}
#endif // AEGON_QUANT_Q2_CORE_DEFINED

// Unpack 128B Q2 qs into 4 unsigned 2-bit weight vectors in {0, 1, 2, 3}.
static __attribute__((always_inline)) inline void hvx_q2_unpack4(
    HVX_Vector p, HVX_Vector v_03,
    HVX_Vector *w0, HVX_Vector *w1, HVX_Vector *w2, HVX_Vector *w3
) {
    *w0 = Q6_V_vand_VV(p, v_03);
    *w1 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p, 2), v_03);
    *w2 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p, 4), v_03);
    *w3 = Q6_Vub_vlsr_VubR(p, 6);
}

static __attribute__((always_inline)) inline HVX_Vector hvx_q2_dot16_unpacked(
    HVX_Vector w0, HVX_Vector w1, HVX_Vector w2, HVX_Vector w3,
    HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3
) {
    HVX_Vector d = Q6_Vw_vrmpy_VubVb(w0, x0);
    d = Q6_Vw_vrmpyacc_VwVubVb(d, w1, x1);
    d = Q6_Vw_vrmpyacc_VwVubVb(d, w2, x2);
    d = Q6_Vw_vrmpyacc_VwVubVb(d, w3, x3);
    return d;
}

// Pure-HVX 8-group (512-weight = 128B) Q2_G64 raw dot product:
//   d_lo: 8 even 32-el groups (el 0..31 of each 64-el group), 4 i32 words per group
//   d_hi: 8 odd  32-el groups (el 32..63 of each 64-el group), 4 i32 words per group
static __attribute__((always_inline)) inline void hvx_q2g64_dot8_unpacked(
    HVX_Vector w0, HVX_Vector w1, HVX_Vector w2, HVX_Vector w3,
    HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
    HVX_Vector *d_lo_out, HVX_Vector *d_hi_out
) {
    HVX_Vector dl = Q6_Vw_vrmpy_VubVb(w0, x0);
    dl = Q6_Vw_vrmpyacc_VwVubVb(dl, w1, x1);
    HVX_Vector dh = Q6_Vw_vrmpy_VubVb(w2, x2);
    dh = Q6_Vw_vrmpyacc_VwVubVb(dh, w3, x3);
    *d_lo_out = dl;
    *d_hi_out = dh;
}

static __attribute__((always_inline)) inline void hvx_q2g64_dot8(
    HVX_Vector p,
    HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
    HVX_Vector v_03,
    HVX_Vector *d_lo_out, HVX_Vector *d_hi_out
) {
    HVX_Vector w0, w1, w2, w3;
    hvx_q2_unpack4(p, v_03, &w0, &w1, &w2, &w3);
    hvx_q2g64_dot8_unpacked(w0, w1, w2, w3, x0, x1, x2, x3, d_lo_out, d_hi_out);
}

// Fold 32 Q2_G64 groups (= 64 Q8_G32 groups):
//   w_sc_dup = [w[0], w[0], w[1], w[1], ..., w[31], w[31]] (64 f16 halfwords)
//   x_sc_hf  = [x[0], x[1], x[2], x[3], ..., x[62], x[63]] (64 f16 halfwords = 0.5*x_sc)
//   Q6_Wqf32_vmpy_VhfVhf puts even products (w[G]*x[2G]) in lo -> matches d_even!
//                        puts odd  products (w[G]*x[2G+1]) in hi -> matches d_odd!
static __attribute__((always_inline)) inline HVX_Vector hvx_q2g64_fold32(
    HVX_Vector acc, HVX_Vector d_even, HVX_Vector d_odd,
    HVX_Vector w_sc_dup, HVX_Vector x_sc_hf
) {
    HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_dup, x_sc_hf);
    acc = Q6_Vqf32_vadd_Vqf32Vqf32(
        acc,
        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d_even), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc)))
    );
    acc = Q6_Vqf32_vadd_Vqf32Vqf32(
        acc,
        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d_odd), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc)))
    );
    return acc;
}

// Tail mask for Q2_G64 raw scale vector BEFORE vshuff(-2) duplication:
//   rem == 1 -> keep first 16B (8 f16 scales -> 16 duplicated f16s)
//   rem == 2 -> keep first 32B (16 f16 scales -> 32 duplicated f16s)
//   rem == 3 -> keep first 48B (24 f16 scales -> 48 duplicated f16s)
static __attribute__((always_inline)) inline HVX_Vector hvx_make_tail_mask_q2g64(uint32_t rem) {
    HVX_Vector v_all1 = Q6_V_vsplat_R(-1);
    HVX_Vector v_zero = Q6_V_vzero();
    if (rem == 1u) return Q6_V_valign_VVR(v_zero, v_all1, 112);
    if (rem == 2u) return Q6_V_valign_VVR(v_zero, v_all1, 96);
    if (rem == 3u) return Q6_V_valign_VVR(v_zero, v_all1, 80);
    return v_all1;
}

// Aligned load for Q2_G64 scales at 16-byte-aligned offset from 128B-aligned sc_base.
static __attribute__((always_inline)) inline HVX_Vector hvx_load_sc_mod16(
    const uint8_t * __restrict sc_base, size_t byte_off
) {
    const HVX_Vector *sv = (const HVX_Vector *)(sc_base + (byte_off & ~(size_t)127u));
    uint32_t rem = (uint32_t)(byte_off & 127u);
    if (rem == 0u) return sv[0];
    return Q6_V_valign_VVR(sv[1], sv[0], (int32_t)rem);
}

// Pure-HVX single-row Q2_G64 accumulator (cols % 4096 == 0, 100% aligned vmem() on qs & sc!).
static __attribute__((always_inline)) inline HVX_Vector hvx_q2g64_dot_row_aligned_sb64(
    const HVX_Vector * __restrict qv,
    const HVX_Vector * __restrict scv,
    uint32_t n_sb_pair, // cols / 4096
    const HVX_Vector * __restrict xq0, const HVX_Vector * __restrict xq1,
    const HVX_Vector * __restrict xq2, const HVX_Vector * __restrict xq3,
    const HVX_Vector * __restrict x_sc_hf_v,
    const HVX_Vector * __restrict x_sum_e_v, const HVX_Vector * __restrict x_sum_o_v,
    HVX_Vector v_03, HVX_Vector v_zero
) {
    HVX_Vector acc = v_zero;
    for (uint32_t sp = 0; sp < n_sb_pair; sp++) {
        uint32_t sb0 = sp << 1;
        uint32_t b0 = sb0 << 2;
        HVX_Vector w_sc64 = scv[sp];
        HVX_VectorPair wp = Q6_W_vshuff_VVR(w_sc64, w_sc64, -2);

        // First 2048 weights (32 groups of 64 -> wp.lo)
        {
            HVX_Vector dl0, dh0, dl1, dh1, dl2, dh2, dl3, dh3;
            hvx_q2g64_dot8(qv[b0 + 0u], xq0[b0 + 0u], xq1[b0 + 0u], xq2[b0 + 0u], xq3[b0 + 0u], v_03, &dl0, &dh0);
            hvx_q2g64_dot8(qv[b0 + 1u], xq0[b0 + 1u], xq1[b0 + 1u], xq2[b0 + 1u], xq3[b0 + 1u], v_03, &dl1, &dh1);
            HVX_Vector e01 = hvx_deal_add_w(dl1, dl0);
            HVX_Vector o01 = hvx_deal_add_w(dh1, dh0);
            hvx_q2g64_dot8(qv[b0 + 2u], xq0[b0 + 2u], xq1[b0 + 2u], xq2[b0 + 2u], xq3[b0 + 2u], v_03, &dl2, &dh2);
            hvx_q2g64_dot8(qv[b0 + 3u], xq0[b0 + 3u], xq1[b0 + 3u], xq2[b0 + 3u], xq3[b0 + 3u], v_03, &dl3, &dh3);
            HVX_Vector e23 = hvx_deal_add_w(dl3, dl2);
            HVX_Vector o23 = hvx_deal_add_w(dh3, dh2);
            HVX_Vector d_even = hvx_deal_add_w(e23, e01);
            HVX_Vector d_odd  = hvx_deal_add_w(o23, o01);
            d_even = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(d_even, d_even), x_sum_e_v[sb0]);
            d_odd  = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(d_odd,  d_odd ), x_sum_o_v[sb0]);
            acc = hvx_q2g64_fold32(acc, d_even, d_odd, Q6_V_lo_W(wp), x_sc_hf_v[sb0]);
        }
        // Second 2048 weights (32 groups of 64 -> wp.hi)
        {
            uint32_t sb1 = sb0 + 1u;
            uint32_t b1 = b0 + 4u;
            HVX_Vector dl0, dh0, dl1, dh1, dl2, dh2, dl3, dh3;
            hvx_q2g64_dot8(qv[b1 + 0u], xq0[b1 + 0u], xq1[b1 + 0u], xq2[b1 + 0u], xq3[b1 + 0u], v_03, &dl0, &dh0);
            hvx_q2g64_dot8(qv[b1 + 1u], xq0[b1 + 1u], xq1[b1 + 1u], xq2[b1 + 1u], xq3[b1 + 1u], v_03, &dl1, &dh1);
            HVX_Vector e01 = hvx_deal_add_w(dl1, dl0);
            HVX_Vector o01 = hvx_deal_add_w(dh1, dh0);
            hvx_q2g64_dot8(qv[b1 + 2u], xq0[b1 + 2u], xq1[b1 + 2u], xq2[b1 + 2u], xq3[b1 + 2u], v_03, &dl2, &dh2);
            hvx_q2g64_dot8(qv[b1 + 3u], xq0[b1 + 3u], xq1[b1 + 3u], xq2[b1 + 3u], xq3[b1 + 3u], v_03, &dl3, &dh3);
            HVX_Vector e23 = hvx_deal_add_w(dl3, dl2);
            HVX_Vector o23 = hvx_deal_add_w(dh3, dh2);
            HVX_Vector d_even = hvx_deal_add_w(e23, e01);
            HVX_Vector d_odd  = hvx_deal_add_w(o23, o01);
            d_even = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(d_even, d_even), x_sum_e_v[sb1]);
            d_odd  = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(d_odd,  d_odd ), x_sum_o_v[sb1]);
            acc = hvx_q2g64_fold32(acc, d_even, d_odd, Q6_V_hi_W(wp), x_sc_hf_v[sb1]);
        }
    }
    return acc;
}

// Pure-HVX single-row Q2_G64 accumulator for general cols % 512 == 0 (caller ensures safe scale buffer!).
static __attribute__((always_inline)) inline HVX_Vector hvx_q2g64_dot_row_mod16(
    const HVX_Vector * __restrict qv,
    const uint8_t * __restrict sc_bytes, size_t sc_off,
    uint32_t n_hvx,
    const HVX_Vector * __restrict xq0, const HVX_Vector * __restrict xq1,
    const HVX_Vector * __restrict xq2, const HVX_Vector * __restrict xq3,
    const HVX_Vector * __restrict x_sc_hf_v,
    const HVX_Vector * __restrict x_sum_e_v, const HVX_Vector * __restrict x_sum_o_v,
    HVX_Vector v_03, HVX_Vector v_zero, HVX_Vector v_tail_mask
) {
    uint32_t n_sb = n_hvx >> 2;
    uint32_t rem = n_hvx & 3u;
    HVX_Vector acc = v_zero;

    uint32_t sb = 0u;
    for (; sb + 1u < n_sb; sb += 2u) {
        HVX_Vector w_sc64 = hvx_load_sc_mod16(sc_bytes, sc_off + ((size_t)sb << 6));
        HVX_VectorPair wp = Q6_W_vshuff_VVR(w_sc64, w_sc64, -2);
        {
            uint32_t b = sb << 2;
            HVX_Vector dl0, dh0, dl1, dh1, dl2, dh2, dl3, dh3;
            hvx_q2g64_dot8(qv[b + 0u], xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03, &dl0, &dh0);
            hvx_q2g64_dot8(qv[b + 1u], xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03, &dl1, &dh1);
            HVX_Vector e01 = hvx_deal_add_w(dl1, dl0);
            HVX_Vector o01 = hvx_deal_add_w(dh1, dh0);
            hvx_q2g64_dot8(qv[b + 2u], xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03, &dl2, &dh2);
            hvx_q2g64_dot8(qv[b + 3u], xq0[b + 3u], xq1[b + 3u], xq2[b + 3u], xq3[b + 3u], v_03, &dl3, &dh3);
            HVX_Vector e23 = hvx_deal_add_w(dl3, dl2);
            HVX_Vector o23 = hvx_deal_add_w(dh3, dh2);
            HVX_Vector d_even = hvx_deal_add_w(e23, e01);
            HVX_Vector d_odd  = hvx_deal_add_w(o23, o01);
            d_even = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(d_even, d_even), x_sum_e_v[sb]);
            d_odd  = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(d_odd,  d_odd ), x_sum_o_v[sb]);
            acc = hvx_q2g64_fold32(acc, d_even, d_odd, Q6_V_lo_W(wp), x_sc_hf_v[sb]);
        }
        {
            uint32_t sb1 = sb + 1u;
            uint32_t b = sb1 << 2;
            HVX_Vector dl0, dh0, dl1, dh1, dl2, dh2, dl3, dh3;
            hvx_q2g64_dot8(qv[b + 0u], xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03, &dl0, &dh0);
            hvx_q2g64_dot8(qv[b + 1u], xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03, &dl1, &dh1);
            HVX_Vector e01 = hvx_deal_add_w(dl1, dl0);
            HVX_Vector o01 = hvx_deal_add_w(dh1, dh0);
            hvx_q2g64_dot8(qv[b + 2u], xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03, &dl2, &dh2);
            hvx_q2g64_dot8(qv[b + 3u], xq0[b + 3u], xq1[b + 3u], xq2[b + 3u], xq3[b + 3u], v_03, &dl3, &dh3);
            HVX_Vector e23 = hvx_deal_add_w(dl3, dl2);
            HVX_Vector o23 = hvx_deal_add_w(dh3, dh2);
            HVX_Vector d_even = hvx_deal_add_w(e23, e01);
            HVX_Vector d_odd  = hvx_deal_add_w(o23, o01);
            d_even = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(d_even, d_even), x_sum_e_v[sb1]);
            d_odd  = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(d_odd,  d_odd ), x_sum_o_v[sb1]);
            acc = hvx_q2g64_fold32(acc, d_even, d_odd, Q6_V_hi_W(wp), x_sc_hf_v[sb1]);
        }
    }
    if (sb < n_sb) {
        uint32_t b = sb << 2;
        HVX_Vector w_sc = hvx_load_sc_mod16(sc_bytes, sc_off + ((size_t)sb << 6));
        HVX_VectorPair wp = Q6_W_vshuff_VVR(w_sc, w_sc, -2);
        HVX_Vector dl0, dh0, dl1, dh1, dl2, dh2, dl3, dh3;
        hvx_q2g64_dot8(qv[b + 0u], xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03, &dl0, &dh0);
        hvx_q2g64_dot8(qv[b + 1u], xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03, &dl1, &dh1);
        HVX_Vector e01 = hvx_deal_add_w(dl1, dl0);
        HVX_Vector o01 = hvx_deal_add_w(dh1, dh0);
        hvx_q2g64_dot8(qv[b + 2u], xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03, &dl2, &dh2);
        hvx_q2g64_dot8(qv[b + 3u], xq0[b + 3u], xq1[b + 3u], xq2[b + 3u], xq3[b + 3u], v_03, &dl3, &dh3);
        HVX_Vector e23 = hvx_deal_add_w(dl3, dl2);
        HVX_Vector o23 = hvx_deal_add_w(dh3, dh2);
        HVX_Vector d_even = hvx_deal_add_w(e23, e01);
        HVX_Vector d_odd  = hvx_deal_add_w(o23, o01);
        d_even = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(d_even, d_even), x_sum_e_v[sb]);
        d_odd  = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(d_odd,  d_odd ), x_sum_o_v[sb]);
        acc = hvx_q2g64_fold32(acc, d_even, d_odd, Q6_V_lo_W(wp), x_sc_hf_v[sb]);
    }
    if (rem > 0u) {
        uint32_t b = n_sb << 2;
        HVX_Vector dl0, dh0, dl1 = v_zero, dh1 = v_zero, dl2 = v_zero, dh2 = v_zero;
        hvx_q2g64_dot8(qv[b + 0u], xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03, &dl0, &dh0);
        if (rem >= 2u) {
            hvx_q2g64_dot8(qv[b + 1u], xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03, &dl1, &dh1);
        }
        HVX_Vector e01 = hvx_deal_add_w(dl1, dl0);
        HVX_Vector o01 = hvx_deal_add_w(dh1, dh0);
        HVX_Vector e23 = v_zero, o23 = v_zero;
        if (rem >= 3u) {
            hvx_q2g64_dot8(qv[b + 2u], xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03, &dl2, &dh2);
            e23 = hvx_deal_add_w(v_zero, dl2);
            o23 = hvx_deal_add_w(v_zero, dh2);
        }
        HVX_Vector d_even = hvx_deal_add_w(e23, e01);
        HVX_Vector d_odd  = hvx_deal_add_w(o23, o01);
        d_even = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(d_even, d_even), x_sum_e_v[n_sb]);
        d_odd  = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(d_odd,  d_odd ), x_sum_o_v[n_sb]);

        HVX_Vector w_sc = Q6_V_vand_VV(hvx_load_sc_mod16(sc_bytes, sc_off + ((size_t)n_sb << 6)), v_tail_mask);
        HVX_Vector w_sc_dup = Q6_V_lo_W(Q6_W_vshuff_VVR(w_sc, w_sc, -2));
        acc = hvx_q2g64_fold32(acc, d_even, d_odd, w_sc_dup, x_sc_hf_v[n_sb]);
    }
    return acc;
}

// Boundary-safe Q2_G64 row dot product (ZERO over-read past row end, ZERO memmove@plt!).
static __attribute__((noinline)) float hvx_q2g64_dot_row_safe_raw(
    const HVX_Vector * __restrict qv,
    const uint16_t * __restrict sc_row,
    uint32_t cols,
    const HVX_Vector * __restrict xq0, const HVX_Vector * __restrict xq1,
    const HVX_Vector * __restrict xq2, const HVX_Vector * __restrict xq3,
    const HVX_Vector * __restrict x_sc_hf_v,
    const HVX_Vector * __restrict x_sum_e_v, const HVX_Vector * __restrict x_sum_o_v,
    uint64_t * __restrict pad64
) {
    uint32_t n_hvx = cols >> 9;
    uint32_t n_sb = n_hvx >> 2;
    uint32_t rem = n_hvx & 3u;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector acc = v_zero;

    for (uint32_t sb = 0; sb < n_sb; sb++) {
        uint32_t b = sb << 2;
        HVX_Vector dl0, dh0, dl1, dh1, dl2, dh2, dl3, dh3;
        hvx_q2g64_dot8(qv[b + 0u], xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03, &dl0, &dh0);
        hvx_q2g64_dot8(qv[b + 1u], xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03, &dl1, &dh1);
        HVX_Vector e01 = hvx_deal_add_w(dl1, dl0);
        HVX_Vector o01 = hvx_deal_add_w(dh1, dh0);
        hvx_q2g64_dot8(qv[b + 2u], xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03, &dl2, &dh2);
        hvx_q2g64_dot8(qv[b + 3u], xq0[b + 3u], xq1[b + 3u], xq2[b + 3u], xq3[b + 3u], v_03, &dl3, &dh3);
        HVX_Vector e23 = hvx_deal_add_w(dl3, dl2);
        HVX_Vector o23 = hvx_deal_add_w(dh3, dh2);
        HVX_Vector d_even = hvx_deal_add_w(e23, e01);
        HVX_Vector d_odd  = hvx_deal_add_w(o23, o01);
        d_even = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(d_even, d_even), x_sum_e_v[sb]);
        d_odd  = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(d_odd,  d_odd ), x_sum_o_v[sb]);

        *(HVX_Vector *)pad64 = v_zero;
        const uint64_t * __restrict s64 = (const uint64_t *)(sc_row + (sb << 5));
        pad64[0] = s64[0]; pad64[1] = s64[1]; pad64[2] = s64[2]; pad64[3] = s64[3];
        pad64[4] = s64[4]; pad64[5] = s64[5]; pad64[6] = s64[6]; pad64[7] = s64[7];
        HVX_Vector w_sc = *(const HVX_Vector *)pad64;
        HVX_Vector w_sc_dup = Q6_V_lo_W(Q6_W_vshuff_VVR(w_sc, w_sc, -2));
        acc = hvx_q2g64_fold32(acc, d_even, d_odd, w_sc_dup, x_sc_hf_v[sb]);
    }
    if (rem > 0u) {
        uint32_t b = n_sb << 2;
        HVX_Vector dl0, dh0, dl1 = v_zero, dh1 = v_zero, dl2 = v_zero, dh2 = v_zero;
        hvx_q2g64_dot8(qv[b + 0u], xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03, &dl0, &dh0);
        if (rem >= 2u) {
            hvx_q2g64_dot8(qv[b + 1u], xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03, &dl1, &dh1);
        }
        HVX_Vector e01 = hvx_deal_add_w(dl1, dl0);
        HVX_Vector o01 = hvx_deal_add_w(dh1, dh0);
        HVX_Vector e23 = v_zero, o23 = v_zero;
        if (rem >= 3u) {
            hvx_q2g64_dot8(qv[b + 2u], xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03, &dl2, &dh2);
            e23 = hvx_deal_add_w(v_zero, dl2);
            o23 = hvx_deal_add_w(v_zero, dh2);
        }
        HVX_Vector d_even = hvx_deal_add_w(e23, e01);
        HVX_Vector d_odd  = hvx_deal_add_w(o23, o01);
        d_even = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(d_even, d_even), x_sum_e_v[n_sb]);
        d_odd  = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(d_odd,  d_odd ), x_sum_o_v[n_sb]);

        *(HVX_Vector *)pad64 = v_zero;
        const uint64_t * __restrict s64 = (const uint64_t *)(sc_row + (n_sb << 5));
        pad64[0] = s64[0]; pad64[1] = s64[1];
        if (rem >= 2u) { pad64[2] = s64[2]; pad64[3] = s64[3]; }
        if (rem >= 3u) { pad64[4] = s64[4]; pad64[5] = s64[5]; }
        HVX_Vector w_sc = *(const HVX_Vector *)pad64;
        HVX_Vector w_sc_dup = Q6_V_lo_W(Q6_W_vshuff_VVR(w_sc, w_sc, -2));
        acc = hvx_q2g64_fold32(acc, d_even, d_odd, w_sc_dup, x_sc_hf_v[n_sb]);
    }
    return hvx_reduce_qf32_scalar(acc);
}

// ============================================================================
// Pure-HVX Q2_G32 Single-Row Helpers (shared with host HVX emu!)
// ============================================================================

static __attribute__((always_inline)) inline HVX_Vector hvx_q2g32_dot_row_aligned_sb64(
    const HVX_Vector * __restrict qv,
    const HVX_Vector * __restrict scv,
    uint32_t n_sb,
    const HVX_Vector * __restrict xq0, const HVX_Vector * __restrict xq1,
    const HVX_Vector * __restrict xq2, const HVX_Vector * __restrict xq3,
    const HVX_Vector * __restrict x_sc_hf_v, const HVX_Vector * __restrict x_sum_x3_v,
    HVX_Vector v_03, HVX_Vector v_zero
) {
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

        acc = hvx_q3_fold64(acc, dots_lo, dots_hi, scv[sb], x_sc_hf_v[sb]);
    }
    return acc;
}

static __attribute__((always_inline)) inline HVX_Vector hvx_q2g32_dot_row_mod32(
    const HVX_Vector * __restrict qv,
    const uint8_t * __restrict sc_bytes, size_t sc_off,
    uint32_t n_hvx,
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
        uint32_t h = sb << 1;
        HVX_Vector d0 = hvx_q2_dot16(qv[b + 0u], xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03);
        HVX_Vector d1 = hvx_q2_dot16(qv[b + 1u], xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03);
        HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
        dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x3_v[h + 0u]);

        HVX_Vector d2 = hvx_q2_dot16(qv[b + 2u], xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03);
        HVX_Vector d3 = hvx_q2_dot16(qv[b + 3u], xq0[b + 3u], xq1[b + 3u], xq2[b + 3u], xq3[b + 3u], v_03);
        HVX_Vector dots_hi = hvx_deal_add_w(d3, d2);
        dots_hi = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_hi, dots_hi), x_sum_x3_v[h + 1u]);

        HVX_Vector w_sc = hvx_load_sc_mod32(sc_bytes, sc_off + ((size_t)sb << 7));
        acc = hvx_q3_fold64(acc, dots_lo, dots_hi, w_sc, x_sc_hf_v[sb]);
    }
    if (rem > 0u) {
        uint32_t b = n_sb << 2;
        uint32_t h = n_sb << 1;
        HVX_Vector d0 = hvx_q2_dot16(qv[b + 0u], xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03);
        HVX_Vector d1 = (rem >= 2u) ? hvx_q2_dot16(qv[b + 1u], xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03) : v_zero;
        HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
        dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x3_v[h + 0u]);

        HVX_Vector dots_hi = v_zero;
        if (rem >= 3u) {
            HVX_Vector d2 = hvx_q2_dot16(qv[b + 2u], xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03);
            dots_hi = hvx_deal_add_w(v_zero, d2);
            dots_hi = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_hi, dots_hi), x_sum_x3_v[h + 1u]);
        }
        HVX_Vector w_sc = Q6_V_vand_VV(hvx_load_sc_mod32(sc_bytes, sc_off + ((size_t)n_sb << 7)), v_tail_mask);
        acc = hvx_q3_fold64(acc, dots_lo, dots_hi, w_sc, x_sc_hf_v[n_sb]);
    }
    return acc;
}

// Pure-HVX single-token Q2_G64 activation quantizer (also usable in host HVX emu!).
static inline void hvx_quantize_act_q2g64_range(
    const float *src0, const float *src1, uint32_t glu_mode, uint32_t had_log2,
    uint32_t b0, uint32_t b1,
    HVX_Vector *vq0, HVX_Vector *vq1, HVX_Vector *vq2, HVX_Vector *vq3,
    uint16_t *sc_dst, int32_t *sum_e_dst, int32_t *sum_o_dst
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
            for (uint32_t j = 0; j < 4u; j += 2u) {
                uint32_t ge = g0 + j;
                uint32_t go = ge + 1u;
                uint32_t G = ge >> 1;
                HVX_Vector vbe = hvx_quant_group32_q2_vec(v[j + 0u], &sc_dst[ge], &sum_e_dst[G]);
                HVX_Vector vbo = hvx_quant_group32_q2_vec(v[j + 1u], &sc_dst[go], &sum_o_dst[G]);
                acc0 = Q6_V_valign_VVR(vbe, acc0, 16);
                acc1 = Q6_V_valign_VVR(Q6_V_vror_VR(vbe, 16), acc1, 16);
                acc2 = Q6_V_valign_VVR(vbo, acc2, 16);
                acc3 = Q6_V_valign_VVR(Q6_V_vror_VR(vbo, 16), acc3, 16);
            }
        }
        vq0[g16] = acc0;
        vq1[g16] = acc1;
        vq2[g16] = acc2;
        vq3[g16] = acc3;
    }
}

// Pure-HVX single-token Q2_G32 activation quantizer (also usable in host HVX emu!).
static inline void hvx_quantize_act_q2g32_range(
    const float *src0, const float *src1, uint32_t glu_mode, uint32_t had_log2,
    uint32_t b0, uint32_t b1,
    HVX_Vector *vq0, HVX_Vector *vq1, HVX_Vector *vq2, HVX_Vector *vq3,
    uint16_t *sc_dst, int32_t *sum_x3_dst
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
                HVX_Vector vb = hvx_quant_group32_q2_vec(v[j], &sc_dst[g], &sum_x3_dst[g]);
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

// Zero-pad Q2_G64 scale/sum tails [n_groups..pad_end) to prevent uninitialized/stale NaN/Inf.
static inline void hvx_quantize_act_q2g64_pad_tail(
    uint32_t cols, uint16_t *sc_dst, int32_t *sum_e_dst, int32_t *sum_o_dst
) {
    uint32_t n_groups = cols >> 5;
    uint32_t pad_end = (n_groups + 63u) & ~63u;
    for (uint32_t g = n_groups; g < pad_end; g++) {
        sc_dst[g] = 0u;
    }
    uint32_t n_w = n_groups >> 1;
    uint32_t pad_w = (n_w + 31u) & ~31u;
    for (uint32_t G = n_w; G < pad_w; G++) {
        sum_e_dst[G] = 0;
        sum_o_dst[G] = 0;
    }
}

// ============================================================================
// Exact Full-64-Fold Multi-Token MoE Q2_G32 & Q2_G64 Kernels (m = 1..4)
// Shared verbatim between Hexagon v75 production and host HVX emulator!
// Bit-for-bit identical to single-row hvx_q2g32_dot_row_fast_acc / _safe and
// hvx_q2g64_dot_row_mod16 / _safe_raw across all shapes (cols % 512 == 0).
// ============================================================================

typedef struct {
    const HVX_Vector *x0;
    const HVX_Vector *x1;
    const HVX_Vector *x2;
    const HVX_Vector *x3;
    const HVX_Vector *xsc;
    const HVX_Vector *xsum;
} q2g32_act_view_t;

typedef struct {
    const HVX_Vector *x0;
    const HVX_Vector *x1;
    const HVX_Vector *x2;
    const HVX_Vector *x3;
    const HVX_Vector *xsc;
    const HVX_Vector *xse;
    const HVX_Vector *xso;
} q2g64_act_view_t;

static __attribute__((always_inline)) inline void hvx_q2g32_sb64_view_1x2(
    HVX_Vector *a0, HVX_Vector *a1,
    const HVX_Vector * __restrict qv, HVX_Vector w_sc,
    const q2g32_act_view_t * __restrict v0, const q2g32_act_view_t * __restrict v1,
    uint32_t sb, HVX_Vector v_03
) {
    uint32_t b = sb << 2, h = sb << 1;
    HVX_Vector w0, w1, w2, w3;
    hvx_q2_unpack4(qv[0], v_03, &w0, &w1, &w2, &w3);
    HVX_Vector d0_0 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, v0->x0[b + 0u], v0->x1[b + 0u], v0->x2[b + 0u], v0->x3[b + 0u]);
    HVX_Vector d0_1 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, v1->x0[b + 0u], v1->x1[b + 0u], v1->x2[b + 0u], v1->x3[b + 0u]);

    hvx_q2_unpack4(qv[1], v_03, &w0, &w1, &w2, &w3);
    HVX_Vector dl_0 = hvx_deal_add_w(hvx_q2_dot16_unpacked(w0, w1, w2, w3, v0->x0[b + 1u], v0->x1[b + 1u], v0->x2[b + 1u], v0->x3[b + 1u]), d0_0);
    dl_0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl_0, dl_0), v0->xsum[h + 0u]);
    HVX_Vector dl_1 = hvx_deal_add_w(hvx_q2_dot16_unpacked(w0, w1, w2, w3, v1->x0[b + 1u], v1->x1[b + 1u], v1->x2[b + 1u], v1->x3[b + 1u]), d0_1);
    dl_1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl_1, dl_1), v1->xsum[h + 0u]);

    hvx_q2_unpack4(qv[2], v_03, &w0, &w1, &w2, &w3);
    HVX_Vector d2_0 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, v0->x0[b + 2u], v0->x1[b + 2u], v0->x2[b + 2u], v0->x3[b + 2u]);
    HVX_Vector d2_1 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, v1->x0[b + 2u], v1->x1[b + 2u], v1->x2[b + 2u], v1->x3[b + 2u]);

    hvx_q2_unpack4(qv[3], v_03, &w0, &w1, &w2, &w3);
    HVX_Vector dh_0 = hvx_deal_add_w(hvx_q2_dot16_unpacked(w0, w1, w2, w3, v0->x0[b + 3u], v0->x1[b + 3u], v0->x2[b + 3u], v0->x3[b + 3u]), d2_0);
    dh_0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh_0, dh_0), v0->xsum[h + 1u]);
    HVX_Vector dh_1 = hvx_deal_add_w(hvx_q2_dot16_unpacked(w0, w1, w2, w3, v1->x0[b + 3u], v1->x1[b + 3u], v1->x2[b + 3u], v1->x3[b + 3u]), d2_1);
    dh_1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh_1, dh_1), v1->xsum[h + 1u]);

    *a0 = hvx_q3_fold64(*a0, dl_0, dh_0, w_sc, v0->xsc[sb]);
    *a1 = hvx_q3_fold64(*a1, dl_1, dh_1, w_sc, v1->xsc[sb]);
}

static __attribute__((always_inline)) inline void hvx_q2g32_sb64_view_1x4(
    HVX_Vector *a0, HVX_Vector *a1, HVX_Vector *a2, HVX_Vector *a3,
    const HVX_Vector * __restrict qv, HVX_Vector w_sc,
    const q2g32_act_view_t * __restrict v0, const q2g32_act_view_t * __restrict v1,
    const q2g32_act_view_t * __restrict v2, const q2g32_act_view_t * __restrict v3,
    uint32_t sb, HVX_Vector v_03
) {
    uint32_t b = sb << 2, h = sb << 1;
    HVX_Vector w0, w1, w2, w3;
    hvx_q2_unpack4(qv[0], v_03, &w0, &w1, &w2, &w3);
    HVX_Vector d0_0 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, v0->x0[b + 0u], v0->x1[b + 0u], v0->x2[b + 0u], v0->x3[b + 0u]);
    HVX_Vector d0_1 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, v1->x0[b + 0u], v1->x1[b + 0u], v1->x2[b + 0u], v1->x3[b + 0u]);
    HVX_Vector d0_2 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, v2->x0[b + 0u], v2->x1[b + 0u], v2->x2[b + 0u], v2->x3[b + 0u]);
    HVX_Vector d0_3 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, v3->x0[b + 0u], v3->x1[b + 0u], v3->x2[b + 0u], v3->x3[b + 0u]);

    hvx_q2_unpack4(qv[1], v_03, &w0, &w1, &w2, &w3);
    HVX_Vector dl_0 = hvx_deal_add_w(hvx_q2_dot16_unpacked(w0, w1, w2, w3, v0->x0[b + 1u], v0->x1[b + 1u], v0->x2[b + 1u], v0->x3[b + 1u]), d0_0);
    dl_0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl_0, dl_0), v0->xsum[h + 0u]);
    HVX_Vector dl_1 = hvx_deal_add_w(hvx_q2_dot16_unpacked(w0, w1, w2, w3, v1->x0[b + 1u], v1->x1[b + 1u], v1->x2[b + 1u], v1->x3[b + 1u]), d0_1);
    dl_1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl_1, dl_1), v1->xsum[h + 0u]);
    HVX_Vector dl_2 = hvx_deal_add_w(hvx_q2_dot16_unpacked(w0, w1, w2, w3, v2->x0[b + 1u], v2->x1[b + 1u], v2->x2[b + 1u], v2->x3[b + 1u]), d0_2);
    dl_2 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl_2, dl_2), v2->xsum[h + 0u]);
    HVX_Vector dl_3 = hvx_deal_add_w(hvx_q2_dot16_unpacked(w0, w1, w2, w3, v3->x0[b + 1u], v3->x1[b + 1u], v3->x2[b + 1u], v3->x3[b + 1u]), d0_3);
    dl_3 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl_3, dl_3), v3->xsum[h + 0u]);

    hvx_q2_unpack4(qv[2], v_03, &w0, &w1, &w2, &w3);
    HVX_Vector d2_0 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, v0->x0[b + 2u], v0->x1[b + 2u], v0->x2[b + 2u], v0->x3[b + 2u]);
    HVX_Vector d2_1 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, v1->x0[b + 2u], v1->x1[b + 2u], v1->x2[b + 2u], v1->x3[b + 2u]);
    HVX_Vector d2_2 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, v2->x0[b + 2u], v2->x1[b + 2u], v2->x2[b + 2u], v2->x3[b + 2u]);
    HVX_Vector d2_3 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, v3->x0[b + 2u], v3->x1[b + 2u], v3->x2[b + 2u], v3->x3[b + 2u]);

    hvx_q2_unpack4(qv[3], v_03, &w0, &w1, &w2, &w3);
    #define Q2V_FOLD4(V, DL, D2, ACC) do { \
        HVX_Vector _dh = hvx_deal_add_w(hvx_q2_dot16_unpacked(w0, w1, w2, w3, (V)->x0[b + 3u], (V)->x1[b + 3u], (V)->x2[b + 3u], (V)->x3[b + 3u]), (D2)); \
        _dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(_dh, _dh), (V)->xsum[h + 1u]); \
        *(ACC) = hvx_q3_fold64(*(ACC), (DL), _dh, w_sc, (V)->xsc[sb]); \
    } while (0)
    Q2V_FOLD4(v0, dl_0, d2_0, a0);
    Q2V_FOLD4(v1, dl_1, d2_1, a1);
    Q2V_FOLD4(v2, dl_2, d2_2, a2);
    Q2V_FOLD4(v3, dl_3, d2_3, a3);
    #undef Q2V_FOLD4
}

static __attribute__((always_inline)) inline void hvx_q2g32_tail_view_1x2(
    HVX_Vector *a0, HVX_Vector *a1,
    const HVX_Vector * __restrict qv, uint32_t rem, HVX_Vector w_sc,
    const q2g32_act_view_t * __restrict v0, const q2g32_act_view_t * __restrict v1,
    uint32_t n_sb, HVX_Vector v_03, HVX_Vector v_zero
) {
    uint32_t b = n_sb << 2, h = n_sb << 1;
    HVX_Vector w0, w1, w2, w3;
    hvx_q2_unpack4(qv[0], v_03, &w0, &w1, &w2, &w3);
    HVX_Vector d0_0 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, v0->x0[b + 0u], v0->x1[b + 0u], v0->x2[b + 0u], v0->x3[b + 0u]);
    HVX_Vector d0_1 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, v1->x0[b + 0u], v1->x1[b + 0u], v1->x2[b + 0u], v1->x3[b + 0u]);
    HVX_Vector d1_0 = v_zero, d1_1 = v_zero;
    if (rem >= 2u) {
        hvx_q2_unpack4(qv[1], v_03, &w0, &w1, &w2, &w3);
        d1_0 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, v0->x0[b + 1u], v0->x1[b + 1u], v0->x2[b + 1u], v0->x3[b + 1u]);
        d1_1 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, v1->x0[b + 1u], v1->x1[b + 1u], v1->x2[b + 1u], v1->x3[b + 1u]);
    }
    HVX_Vector dl_0 = hvx_deal_add_w(d1_0, d0_0);
    dl_0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl_0, dl_0), v0->xsum[h + 0u]);
    HVX_Vector dl_1 = hvx_deal_add_w(d1_1, d0_1);
    dl_1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl_1, dl_1), v1->xsum[h + 0u]);

    HVX_Vector dh_0 = v_zero, dh_1 = v_zero;
    if (rem >= 3u) {
        hvx_q2_unpack4(qv[2], v_03, &w0, &w1, &w2, &w3);
        dh_0 = hvx_deal_add_w(v_zero, hvx_q2_dot16_unpacked(w0, w1, w2, w3, v0->x0[b + 2u], v0->x1[b + 2u], v0->x2[b + 2u], v0->x3[b + 2u]));
        dh_0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh_0, dh_0), v0->xsum[h + 1u]);
        dh_1 = hvx_deal_add_w(v_zero, hvx_q2_dot16_unpacked(w0, w1, w2, w3, v1->x0[b + 2u], v1->x1[b + 2u], v1->x2[b + 2u], v1->x3[b + 2u]));
        dh_1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh_1, dh_1), v1->xsum[h + 1u]);
    }
    *a0 = hvx_q3_fold64(*a0, dl_0, dh_0, w_sc, v0->xsc[n_sb]);
    *a1 = hvx_q3_fold64(*a1, dl_1, dh_1, w_sc, v1->xsc[n_sb]);
}

static __attribute__((always_inline)) inline void hvx_q2g32_tail_view_1x4(
    HVX_Vector *a0, HVX_Vector *a1, HVX_Vector *a2, HVX_Vector *a3,
    const HVX_Vector * __restrict qv, uint32_t rem, HVX_Vector w_sc,
    const q2g32_act_view_t * __restrict v0, const q2g32_act_view_t * __restrict v1,
    const q2g32_act_view_t * __restrict v2, const q2g32_act_view_t * __restrict v3,
    uint32_t n_sb, HVX_Vector v_03, HVX_Vector v_zero
) {
    uint32_t b = n_sb << 2, h = n_sb << 1;
    HVX_Vector w0, w1, w2, w3;
    hvx_q2_unpack4(qv[0], v_03, &w0, &w1, &w2, &w3);
    HVX_Vector d0_0 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, v0->x0[b + 0u], v0->x1[b + 0u], v0->x2[b + 0u], v0->x3[b + 0u]);
    HVX_Vector d0_1 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, v1->x0[b + 0u], v1->x1[b + 0u], v1->x2[b + 0u], v1->x3[b + 0u]);
    HVX_Vector d0_2 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, v2->x0[b + 0u], v2->x1[b + 0u], v2->x2[b + 0u], v2->x3[b + 0u]);
    HVX_Vector d0_3 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, v3->x0[b + 0u], v3->x1[b + 0u], v3->x2[b + 0u], v3->x3[b + 0u]);
    HVX_Vector d1_0 = v_zero, d1_1 = v_zero, d1_2 = v_zero, d1_3 = v_zero;
    if (rem >= 2u) {
        hvx_q2_unpack4(qv[1], v_03, &w0, &w1, &w2, &w3);
        d1_0 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, v0->x0[b + 1u], v0->x1[b + 1u], v0->x2[b + 1u], v0->x3[b + 1u]);
        d1_1 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, v1->x0[b + 1u], v1->x1[b + 1u], v1->x2[b + 1u], v1->x3[b + 1u]);
        d1_2 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, v2->x0[b + 1u], v2->x1[b + 1u], v2->x2[b + 1u], v2->x3[b + 1u]);
        d1_3 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, v3->x0[b + 1u], v3->x1[b + 1u], v3->x2[b + 1u], v3->x3[b + 1u]);
    }
    HVX_Vector dl_0 = hvx_deal_add_w(d1_0, d0_0); dl_0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl_0, dl_0), v0->xsum[h + 0u]);
    HVX_Vector dl_1 = hvx_deal_add_w(d1_1, d0_1); dl_1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl_1, dl_1), v1->xsum[h + 0u]);
    HVX_Vector dl_2 = hvx_deal_add_w(d1_2, d0_2); dl_2 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl_2, dl_2), v2->xsum[h + 0u]);
    HVX_Vector dl_3 = hvx_deal_add_w(d1_3, d0_3); dl_3 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl_3, dl_3), v3->xsum[h + 0u]);

    HVX_Vector dh_0 = v_zero, dh_1 = v_zero, dh_2 = v_zero, dh_3 = v_zero;
    if (rem >= 3u) {
        hvx_q2_unpack4(qv[2], v_03, &w0, &w1, &w2, &w3);
        dh_0 = hvx_deal_add_w(v_zero, hvx_q2_dot16_unpacked(w0, w1, w2, w3, v0->x0[b + 2u], v0->x1[b + 2u], v0->x2[b + 2u], v0->x3[b + 2u]));
        dh_0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh_0, dh_0), v0->xsum[h + 1u]);
        dh_1 = hvx_deal_add_w(v_zero, hvx_q2_dot16_unpacked(w0, w1, w2, w3, v1->x0[b + 2u], v1->x1[b + 2u], v1->x2[b + 2u], v1->x3[b + 2u]));
        dh_1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh_1, dh_1), v1->xsum[h + 1u]);
        dh_2 = hvx_deal_add_w(v_zero, hvx_q2_dot16_unpacked(w0, w1, w2, w3, v2->x0[b + 2u], v2->x1[b + 2u], v2->x2[b + 2u], v2->x3[b + 2u]));
        dh_2 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh_2, dh_2), v2->xsum[h + 1u]);
        dh_3 = hvx_deal_add_w(v_zero, hvx_q2_dot16_unpacked(w0, w1, w2, w3, v3->x0[b + 2u], v3->x1[b + 2u], v3->x2[b + 2u], v3->x3[b + 2u]));
        dh_3 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh_3, dh_3), v3->xsum[h + 1u]);
    }
    *a0 = hvx_q3_fold64(*a0, dl_0, dh_0, w_sc, v0->xsc[n_sb]);
    *a1 = hvx_q3_fold64(*a1, dl_1, dh_1, w_sc, v1->xsc[n_sb]);
    *a2 = hvx_q3_fold64(*a2, dl_2, dh_2, w_sc, v2->xsc[n_sb]);
    *a3 = hvx_q3_fold64(*a3, dl_3, dh_3, w_sc, v3->xsc[n_sb]);
}

// Fast hoisted 2-row x 2-token kernel for MoE Q2_G32 down (cols == 512, n_sb == 0, rem == 1):
// Keeps all 12 activation vectors of tok 0 & tok 1 in HVX registers across the entire 2048-row loop!
__attribute__((noinline))
static void hvx_q2g32_moe_512_m2_fast(
    const uint8_t * __restrict qs_all, const uint16_t * __restrict sc_all,
    uint32_t r0, uint32_t r1_fast, HVX_Vector v_tail_mask,
    const q2g32_act_view_t * __restrict v0, const q2g32_act_view_t * __restrict v1,
    float * __restrict out0, float * __restrict out1, uint32_t do_pf
) {
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03), v_zero = Q6_V_vzero();
    HVX_Vector x0_0 = v0->x0[0], x0_1 = v0->x1[0], x0_2 = v0->x2[0], x0_3 = v0->x3[0];
    HVX_Vector x1_0 = v1->x0[0], x1_1 = v1->x1[0], x1_2 = v1->x2[0], x1_3 = v1->x3[0];
    HVX_Vector s0_v = v0->xsum[0], c0_v = v0->xsc[0];
    HVX_Vector s1_v = v1->xsum[0], c1_v = v1->xsc[0];
    const HVX_Vector *qv = (const HVX_Vector *)qs_all;
    uint32_t r = r0;
    for (; r + 1u < r1_fast; r += 2u) {
        if (do_pf && ((r - r0) & 31u) == 0u && r + 32u < r1_fast) {
            uint32_t pf = (r1_fast - (r + 32u)) < 32u ? (r1_fast - (r + 32u)) : 32u;
            l2fetch_1d(qs_all + (size_t)(r + 32u) * 128u, pf * 128u);
            l2fetch_1d(sc_all + (size_t)(r + 32u) * 16u, pf * 32u);
        }
        HVX_Vector w0, w1, w2, w3;
        hvx_q2_unpack4(qv[r + 0u], v_03, &w0, &w1, &w2, &w3);
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(sc_all + (size_t)(r + 0u) * 16u), v_tail_mask);
        HVX_Vector dl00 = hvx_deal_add_w(v_zero, hvx_q2_dot16_unpacked(w0, w1, w2, w3, x0_0, x0_1, x0_2, x0_3));
        dl00 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl00, dl00), s0_v);
        HVX_Vector dl01 = hvx_deal_add_w(v_zero, hvx_q2_dot16_unpacked(w0, w1, w2, w3, x1_0, x1_1, x1_2, x1_3));
        dl01 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl01, dl01), s1_v);
        HVX_Vector a00 = hvx_q3_fold64(v_zero, dl00, v_zero, ws0, c0_v);
        HVX_Vector a01 = hvx_q3_fold64(v_zero, dl01, v_zero, ws0, c1_v);

        hvx_q2_unpack4(qv[r + 1u], v_03, &w0, &w1, &w2, &w3);
        HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(sc_all + (size_t)(r + 1u) * 16u), v_tail_mask);
        HVX_Vector dl10 = hvx_deal_add_w(v_zero, hvx_q2_dot16_unpacked(w0, w1, w2, w3, x0_0, x0_1, x0_2, x0_3));
        dl10 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl10, dl10), s0_v);
        HVX_Vector dl11 = hvx_deal_add_w(v_zero, hvx_q2_dot16_unpacked(w0, w1, w2, w3, x1_0, x1_1, x1_2, x1_3));
        dl11 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl11, dl11), s1_v);
        HVX_Vector a10 = hvx_q3_fold64(v_zero, dl10, v_zero, ws1, c0_v);
        HVX_Vector a11 = hvx_q3_fold64(v_zero, dl11, v_zero, ws1, c1_v);

        hvx_reduce2_qf32_store(a00, a01, &out0[r + 0u], &out1[r + 0u]);
        hvx_reduce2_qf32_store(a10, a11, &out0[r + 1u], &out1[r + 1u]);
    }
    if (r < r1_fast) {
        HVX_Vector w0, w1, w2, w3;
        hvx_q2_unpack4(qv[r], v_03, &w0, &w1, &w2, &w3);
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(sc_all + (size_t)r * 16u), v_tail_mask);
        HVX_Vector dl00 = hvx_deal_add_w(v_zero, hvx_q2_dot16_unpacked(w0, w1, w2, w3, x0_0, x0_1, x0_2, x0_3));
        dl00 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl00, dl00), s0_v);
        HVX_Vector dl01 = hvx_deal_add_w(v_zero, hvx_q2_dot16_unpacked(w0, w1, w2, w3, x1_0, x1_1, x1_2, x1_3));
        dl01 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl01, dl01), s1_v);
        HVX_Vector a00 = hvx_q3_fold64(v_zero, dl00, v_zero, ws0, c0_v);
        HVX_Vector a01 = hvx_q3_fold64(v_zero, dl01, v_zero, ws0, c1_v);
        hvx_reduce2_qf32_store(a00, a01, &out0[r], &out1[r]);
    }
}

// Multi-token (m = 1..4) exact full-64-fold Q2_G32 row-range GEMM reading from SoA views
// and writing directly to `out_ptrs[0..m][r0..r1)`!
// Exact bit-for-bit match to single-row Q2_G32 for every shape (cols % 512 == 0).
__attribute__((noinline))
static void hvx_q2g32_moe_rows_m(
    const uint8_t * __restrict qs_all, const uint16_t * __restrict sc_all,
    uint32_t rows, uint32_t cols, uint32_t r0, uint32_t r1,
    const q2g32_act_view_t * __restrict views, uint32_t m,
    float * const * __restrict out_ptrs,
    uint64_t * __restrict sc_pad64, uint32_t do_pf
) {
    if (r0 >= r1 || m == 0u || m > 4u) return;
    uint32_t q_stride = cols >> 2;
    uint32_t n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1;
    uint32_t n_hvx = cols >> 9;
    uint32_t n_sb = n_hvx >> 2;
    uint32_t rem = n_hvx & 3u;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_tail_mask = v_zero;
    if (rem > 0u) {
        *(HVX_Vector *)sc_pad64 = v_zero;
        for (uint32_t k = 0; k < (rem << 2); k++) sc_pad64[k] = ~0ULL;
        v_tail_mask = *(const HVX_Vector *)sc_pad64;
    }

    uint32_t r1_fast = r1;
    if (rem > 0u && r1_fast == rows) {
        uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
        uint32_t limit = (rows > tail_safe) ? (rows - tail_safe) : 0u;
        if (r1_fast > limit) r1_fast = (limit > r0) ? limit : r0;
    }

    uint32_t pf_rows = (q_stride <= 256u) ? 32u : 16u;
    if (do_pf && r0 < r1) {
        uint32_t warm = (r1 - r0) < pf_rows ? (r1 - r0) : pf_rows;
        l2fetch_1d(qs_all + (size_t)r0 * q_stride, warm * q_stride);
        l2fetch_1d(sc_all + (size_t)r0 * n_groups, warm * sc_row_bytes);
    }

    if (m == 1u) {
        const q2g32_act_view_t *v0 = &views[0];
        float *out0 = out_ptrs[0];
        uint32_t r = r0;
        for (; r + 1u < r1_fast; r += 2u) {
            if (do_pf && (((r - r0) & (pf_rows - 1u)) == 0u) && r + pf_rows < r1) {
                uint32_t pf = (r1 - (r + pf_rows)) < pf_rows ? (r1 - (r + pf_rows)) : pf_rows;
                l2fetch_1d(qs_all + (size_t)(r + pf_rows) * q_stride, pf * q_stride);
                l2fetch_1d(sc_all + (size_t)(r + pf_rows) * n_groups, pf * sc_row_bytes);
            }
            const HVX_Vector *q0 = (const HVX_Vector *)(qs_all + (size_t)(r + 0u) * q_stride);
            const HVX_Vector *q1 = (const HVX_Vector *)(qs_all + (size_t)(r + 1u) * q_stride);
            const uint16_t *s0 = sc_all + (size_t)(r + 0u) * n_groups;
            const uint16_t *s1 = sc_all + (size_t)(r + 1u) * n_groups;
            HVX_Vector a0 = v_zero, a1 = v_zero;
            for (uint32_t sb = 0; sb < n_sb; sb++) {
                uint32_t b = sb << 2, h = sb << 1;
                HVX_Vector d0, d1, d2, d3, dl, dh;
                d0 = hvx_q2_dot16(q0[b + 0u], v0->x0[b + 0u], v0->x1[b + 0u], v0->x2[b + 0u], v0->x3[b + 0u], v_03);
                d1 = hvx_q2_dot16(q0[b + 1u], v0->x0[b + 1u], v0->x1[b + 1u], v0->x2[b + 1u], v0->x3[b + 1u], v_03);
                dl = hvx_deal_add_w(d1, d0); dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), v0->xsum[h + 0u]);
                d2 = hvx_q2_dot16(q0[b + 2u], v0->x0[b + 2u], v0->x1[b + 2u], v0->x2[b + 2u], v0->x3[b + 2u], v_03);
                d3 = hvx_q2_dot16(q0[b + 3u], v0->x0[b + 3u], v0->x1[b + 3u], v0->x2[b + 3u], v0->x3[b + 3u], v_03);
                dh = hvx_deal_add_w(d3, d2); dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), v0->xsum[h + 1u]);
                a0 = hvx_q3_fold64(a0, dl, dh, hvx_load_unaligned(s0 + (sb << 6)), v0->xsc[sb]);

                d0 = hvx_q2_dot16(q1[b + 0u], v0->x0[b + 0u], v0->x1[b + 0u], v0->x2[b + 0u], v0->x3[b + 0u], v_03);
                d1 = hvx_q2_dot16(q1[b + 1u], v0->x0[b + 1u], v0->x1[b + 1u], v0->x2[b + 1u], v0->x3[b + 1u], v_03);
                dl = hvx_deal_add_w(d1, d0); dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), v0->xsum[h + 0u]);
                d2 = hvx_q2_dot16(q1[b + 2u], v0->x0[b + 2u], v0->x1[b + 2u], v0->x2[b + 2u], v0->x3[b + 2u], v_03);
                d3 = hvx_q2_dot16(q1[b + 3u], v0->x0[b + 3u], v0->x1[b + 3u], v0->x2[b + 3u], v0->x3[b + 3u], v_03);
                dh = hvx_deal_add_w(d3, d2); dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), v0->xsum[h + 1u]);
                a1 = hvx_q3_fold64(a1, dl, dh, hvx_load_unaligned(s1 + (sb << 6)), v0->xsc[sb]);
            }
            if (rem > 0u) {
                uint32_t b = n_sb << 2, h = n_sb << 1;
                HVX_Vector d0, d1, dl, dh;
                d0 = hvx_q2_dot16(q0[b + 0u], v0->x0[b + 0u], v0->x1[b + 0u], v0->x2[b + 0u], v0->x3[b + 0u], v_03);
                d1 = (rem >= 2u) ? hvx_q2_dot16(q0[b + 1u], v0->x0[b + 1u], v0->x1[b + 1u], v0->x2[b + 1u], v0->x3[b + 1u], v_03) : v_zero;
                dl = hvx_deal_add_w(d1, d0); dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), v0->xsum[h + 0u]);
                dh = v_zero;
                if (rem >= 3u) {
                    HVX_Vector d2 = hvx_q2_dot16(q0[b + 2u], v0->x0[b + 2u], v0->x1[b + 2u], v0->x2[b + 2u], v0->x3[b + 2u], v_03);
                    dh = hvx_deal_add_w(v_zero, d2); dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), v0->xsum[h + 1u]);
                }
                a0 = hvx_q3_fold64(a0, dl, dh, Q6_V_vand_VV(hvx_load_unaligned(s0 + (n_sb << 6)), v_tail_mask), v0->xsc[n_sb]);

                d0 = hvx_q2_dot16(q1[b + 0u], v0->x0[b + 0u], v0->x1[b + 0u], v0->x2[b + 0u], v0->x3[b + 0u], v_03);
                d1 = (rem >= 2u) ? hvx_q2_dot16(q1[b + 1u], v0->x0[b + 1u], v0->x1[b + 1u], v0->x2[b + 1u], v0->x3[b + 1u], v_03) : v_zero;
                dl = hvx_deal_add_w(d1, d0); dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), v0->xsum[h + 0u]);
                dh = v_zero;
                if (rem >= 3u) {
                    HVX_Vector d2 = hvx_q2_dot16(q1[b + 2u], v0->x0[b + 2u], v0->x1[b + 2u], v0->x2[b + 2u], v0->x3[b + 2u], v_03);
                    dh = hvx_deal_add_w(v_zero, d2); dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), v0->xsum[h + 1u]);
                }
                a1 = hvx_q3_fold64(a1, dl, dh, Q6_V_vand_VV(hvx_load_unaligned(s1 + (n_sb << 6)), v_tail_mask), v0->xsc[n_sb]);
            }
            hvx_reduce2_qf32_store(a0, a1, &out0[r + 0u], &out0[r + 1u]);
        }
        for (; r < r1; r++) {
            const HVX_Vector *q0 = (const HVX_Vector *)(qs_all + (size_t)r * q_stride);
            const uint16_t *s0 = sc_all + (size_t)r * n_groups;
            HVX_Vector a0 = v_zero;
            for (uint32_t sb = 0; sb < n_sb; sb++) {
                uint32_t b = sb << 2, h = sb << 1;
                HVX_Vector d0 = hvx_q2_dot16(q0[b + 0u], v0->x0[b + 0u], v0->x1[b + 0u], v0->x2[b + 0u], v0->x3[b + 0u], v_03);
                HVX_Vector d1 = hvx_q2_dot16(q0[b + 1u], v0->x0[b + 1u], v0->x1[b + 1u], v0->x2[b + 1u], v0->x3[b + 1u], v_03);
                HVX_Vector dl = hvx_deal_add_w(d1, d0); dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), v0->xsum[h + 0u]);
                HVX_Vector d2 = hvx_q2_dot16(q0[b + 2u], v0->x0[b + 2u], v0->x1[b + 2u], v0->x2[b + 2u], v0->x3[b + 2u], v_03);
                HVX_Vector d3 = hvx_q2_dot16(q0[b + 3u], v0->x0[b + 3u], v0->x1[b + 3u], v0->x2[b + 3u], v0->x3[b + 3u], v_03);
                HVX_Vector dh = hvx_deal_add_w(d3, d2); dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), v0->xsum[h + 1u]);
                a0 = hvx_q3_fold64(a0, dl, dh, hvx_load_unaligned(s0 + (sb << 6)), v0->xsc[sb]);
            }
            if (rem > 0u) {
                uint32_t b = n_sb << 2, h = n_sb << 1;
                HVX_Vector d0 = hvx_q2_dot16(q0[b + 0u], v0->x0[b + 0u], v0->x1[b + 0u], v0->x2[b + 0u], v0->x3[b + 0u], v_03);
                HVX_Vector d1 = (rem >= 2u) ? hvx_q2_dot16(q0[b + 1u], v0->x0[b + 1u], v0->x1[b + 1u], v0->x2[b + 1u], v0->x3[b + 1u], v_03) : v_zero;
                HVX_Vector dl = hvx_deal_add_w(d1, d0); dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), v0->xsum[h + 0u]);
                HVX_Vector dh = v_zero;
                if (rem >= 3u) {
                    HVX_Vector d2 = hvx_q2_dot16(q0[b + 2u], v0->x0[b + 2u], v0->x1[b + 2u], v0->x2[b + 2u], v0->x3[b + 2u], v_03);
                    dh = hvx_deal_add_w(v_zero, d2); dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), v0->xsum[h + 1u]);
                }
                HVX_Vector ws;
                if (r < r1_fast) {
                    ws = Q6_V_vand_VV(hvx_load_unaligned(s0 + (n_sb << 6)), v_tail_mask);
                } else {
                    *(HVX_Vector *)sc_pad64 = v_zero;
                    const uint64_t *s64 = (const uint64_t *)(s0 + (n_sb << 6));
                    sc_pad64[0] = s64[0]; sc_pad64[1] = s64[1]; sc_pad64[2] = s64[2]; sc_pad64[3] = s64[3];
                    if (rem >= 2u) { sc_pad64[4] = s64[4]; sc_pad64[5] = s64[5]; sc_pad64[6] = s64[6]; sc_pad64[7] = s64[7]; }
                    if (rem >= 3u) { sc_pad64[8] = s64[8]; sc_pad64[9] = s64[9]; sc_pad64[10] = s64[10]; sc_pad64[11] = s64[11]; }
                    ws = *(const HVX_Vector *)sc_pad64;
                }
                a0 = hvx_q3_fold64(a0, dl, dh, ws, v0->xsc[n_sb]);
            }
            out0[r] = hvx_reduce_qf32_scalar(a0);
        }
        return;
    }

    if (m == 2u) {
        const q2g32_act_view_t *v0 = &views[0], *v1 = &views[1];
        float *out0 = out_ptrs[0], *out1 = out_ptrs[1];
        uint32_t r = r0;
        if (cols == 512u && r1_fast > r0) {
            hvx_q2g32_moe_512_m2_fast(qs_all, sc_all, r0, r1_fast, v_tail_mask, v0, v1, out0, out1, do_pf);
            r = r1_fast;
        }
        for (; r < r1; r++) {
            if (do_pf && (((r - r0) & (pf_rows - 1u)) == 0u) && r + pf_rows < r1) {
                uint32_t pf = (r1 - (r + pf_rows)) < pf_rows ? (r1 - (r + pf_rows)) : pf_rows;
                l2fetch_1d(qs_all + (size_t)(r + pf_rows) * q_stride, pf * q_stride);
                l2fetch_1d(sc_all + (size_t)(r + pf_rows) * n_groups, pf * sc_row_bytes);
            }
            const HVX_Vector *qv = (const HVX_Vector *)(qs_all + (size_t)r * q_stride);
            const uint16_t *sc_row = sc_all + (size_t)r * n_groups;
            HVX_Vector a0 = v_zero, a1 = v_zero;
            for (uint32_t sb = 0; sb < n_sb; sb++) {
                HVX_Vector w_sc = hvx_load_unaligned(sc_row + (sb << 6));
                hvx_q2g32_sb64_view_1x2(&a0, &a1, qv + (sb << 2), w_sc, v0, v1, sb, v_03);
            }
            if (rem > 0u) {
                HVX_Vector ws;
                if (r < r1_fast) {
                    ws = Q6_V_vand_VV(hvx_load_unaligned(sc_row + (n_sb << 6)), v_tail_mask);
                } else {
                    *(HVX_Vector *)sc_pad64 = v_zero;
                    const uint64_t *s64 = (const uint64_t *)(sc_row + (n_sb << 6));
                    sc_pad64[0] = s64[0]; sc_pad64[1] = s64[1]; sc_pad64[2] = s64[2]; sc_pad64[3] = s64[3];
                    if (rem >= 2u) { sc_pad64[4] = s64[4]; sc_pad64[5] = s64[5]; sc_pad64[6] = s64[6]; sc_pad64[7] = s64[7]; }
                    if (rem >= 3u) { sc_pad64[8] = s64[8]; sc_pad64[9] = s64[9]; sc_pad64[10] = s64[10]; sc_pad64[11] = s64[11]; }
                    ws = *(const HVX_Vector *)sc_pad64;
                }
                hvx_q2g32_tail_view_1x2(&a0, &a1, qv + (n_sb << 2), rem, ws, v0, v1, n_sb, v_03, v_zero);
            }
            hvx_reduce2_qf32_store(a0, a1, &out0[r], &out1[r]);
        }
        return;
    }

    // m == 3 or m == 4: 1x4 full-64-fold exact kernel sharing every weight load & unpack!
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
            l2fetch_1d(qs_all + (size_t)(r + pf_rows) * q_stride, pf * q_stride);
            l2fetch_1d(sc_all + (size_t)(r + pf_rows) * n_groups, pf * sc_row_bytes);
        }
        const HVX_Vector *qv = (const HVX_Vector *)(qs_all + (size_t)r * q_stride);
        const uint16_t *sc_row = sc_all + (size_t)r * n_groups;
        HVX_Vector a0 = v_zero, a1 = v_zero, a2 = v_zero, a3 = v_zero;
        for (uint32_t sb = 0; sb < n_sb; sb++) {
            HVX_Vector w_sc = hvx_load_unaligned(sc_row + (sb << 6));
            hvx_q2g32_sb64_view_1x4(&a0, &a1, &a2, &a3, qv + (sb << 2), w_sc, v0, v1, v2, v3, sb, v_03);
        }
        if (rem > 0u) {
            HVX_Vector ws;
            if (r < r1_fast) {
                ws = Q6_V_vand_VV(hvx_load_unaligned(sc_row + (n_sb << 6)), v_tail_mask);
            } else {
                *(HVX_Vector *)sc_pad64 = v_zero;
                const uint64_t *s64 = (const uint64_t *)(sc_row + (n_sb << 6));
                sc_pad64[0] = s64[0]; sc_pad64[1] = s64[1]; sc_pad64[2] = s64[2]; sc_pad64[3] = s64[3];
                if (rem >= 2u) { sc_pad64[4] = s64[4]; sc_pad64[5] = s64[5]; sc_pad64[6] = s64[6]; sc_pad64[7] = s64[7]; }
                if (rem >= 3u) { sc_pad64[8] = s64[8]; sc_pad64[9] = s64[9]; sc_pad64[10] = s64[10]; sc_pad64[11] = s64[11]; }
                ws = *(const HVX_Vector *)sc_pad64;
            }
            hvx_q2g32_tail_view_1x4(&a0, &a1, &a2, &a3, qv + (n_sb << 2), rem, ws, v0, v1, v2, v3, n_sb, v_03, v_zero);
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

// Multi-token (m = 1..4) exact Q2_G64 row-range GEMM reading from SoA views and writing to out_ptrs[0..m]!
__attribute__((noinline))
static void hvx_q2g64_moe_rows_m(
    const uint8_t * __restrict qs_all, const uint16_t * __restrict sc_all,
    uint32_t rows, uint32_t cols, uint32_t r0, uint32_t r1,
    const q2g64_act_view_t * __restrict views, uint32_t m,
    float * const * __restrict out_ptrs,
    uint64_t * __restrict sc_pad64, uint32_t do_pf
) {
    if (r0 >= r1 || m == 0u || m > 4u) return;
    uint32_t q_stride = cols >> 2;
    uint32_t n_w_groups = cols >> 6;
    uint32_t sc_row_bytes = n_w_groups << 1;
    uint32_t n_hvx = cols >> 9;
    uint32_t n_sb = n_hvx >> 2;
    uint32_t rem = n_hvx & 3u;
    const uint8_t *sc_bytes = (const uint8_t *)sc_all;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_tail_mask = hvx_make_tail_mask_q2g64(rem);

    uint32_t r1_fast = r1;
    if ((cols & 4095u) != 0u && r1_fast == rows) {
        uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
        uint32_t limit = (rows > tail_safe) ? (rows - tail_safe) : 0u;
        if (r1_fast > limit) r1_fast = (limit > r0) ? limit : r0;
    }
    uint32_t pf_rows = (q_stride <= 256u) ? 32u : 16u;
    if (do_pf && r0 < r1) {
        uint32_t warm = (r1 - r0) < pf_rows ? (r1 - r0) : pf_rows;
        l2fetch_1d(qs_all + (size_t)r0 * q_stride, warm * q_stride);
        l2fetch_1d(sc_bytes + (size_t)r0 * sc_row_bytes, warm * sc_row_bytes);
    }

    if (m == 1u) {
        const q2g64_act_view_t *v0 = &views[0];
        float *out0 = out_ptrs[0];
        uint32_t r = r0;
        for (; r + 1u < r1_fast; r += 2u) {
            if (do_pf && (((r - r0) & (pf_rows - 1u)) == 0u) && r + pf_rows < r1) {
                uint32_t pf = (r1 - (r + pf_rows)) < pf_rows ? (r1 - (r + pf_rows)) : pf_rows;
                l2fetch_1d(qs_all + (size_t)(r + pf_rows) * q_stride, pf * q_stride);
                l2fetch_1d(sc_bytes + (size_t)(r + pf_rows) * sc_row_bytes, pf * sc_row_bytes);
            }
            HVX_Vector a0 = hvx_q2g64_dot_row_mod16(
                (const HVX_Vector *)(qs_all + (size_t)(r + 0u) * q_stride),
                sc_bytes, (size_t)(r + 0u) * sc_row_bytes, n_hvx,
                v0->x0, v0->x1, v0->x2, v0->x3, v0->xsc, v0->xse, v0->xso, v_03, v_zero, v_tail_mask
            );
            HVX_Vector a1 = hvx_q2g64_dot_row_mod16(
                (const HVX_Vector *)(qs_all + (size_t)(r + 1u) * q_stride),
                sc_bytes, (size_t)(r + 1u) * sc_row_bytes, n_hvx,
                v0->x0, v0->x1, v0->x2, v0->x3, v0->xsc, v0->xse, v0->xso, v_03, v_zero, v_tail_mask
            );
            hvx_reduce2_qf32_store(a0, a1, &out0[r + 0u], &out0[r + 1u]);
        }
        for (; r < r1; r++) {
            out0[r] = hvx_q2g64_dot_row_safe_raw(
                (const HVX_Vector *)(qs_all + (size_t)r * q_stride),
                sc_all + (size_t)r * n_w_groups, cols,
                v0->x0, v0->x1, v0->x2, v0->x3, v0->xsc, v0->xse, v0->xso, sc_pad64
            );
        }
        return;
    }

    // m = 2..4: share weight unpack + scale loads across all m tokens!
    for (uint32_t r = r0; r < r1; r++) {
        if (do_pf && (((r - r0) & (pf_rows - 1u)) == 0u) && r + pf_rows < r1) {
            uint32_t pf = (r1 - (r + pf_rows)) < pf_rows ? (r1 - (r + pf_rows)) : pf_rows;
            l2fetch_1d(qs_all + (size_t)(r + pf_rows) * q_stride, pf * q_stride);
            l2fetch_1d(sc_bytes + (size_t)(r + pf_rows) * sc_row_bytes, pf * sc_row_bytes);
        }
        const HVX_Vector *qv = (const HVX_Vector *)(qs_all + (size_t)r * q_stride);
        const uint16_t *sc_row = sc_all + (size_t)r * n_w_groups;
        size_t sc_off = (size_t)r * sc_row_bytes;
        uint32_t is_fast = (r < r1_fast) ? 1u : 0u;
        HVX_Vector acc[4] = { v_zero, v_zero, v_zero, v_zero };

        for (uint32_t sb = 0; sb < n_sb; sb++) {
            uint32_t b = sb << 2;
            HVX_Vector w_sc;
            if (is_fast) {
                w_sc = hvx_load_sc_mod16(sc_bytes, sc_off + ((size_t)sb << 6));
            } else {
                *(HVX_Vector *)sc_pad64 = v_zero;
                const uint64_t *s64 = (const uint64_t *)(sc_row + (sb << 5));
                for (uint32_t k = 0; k < 8u; k++) sc_pad64[k] = s64[k];
                w_sc = *(const HVX_Vector *)sc_pad64;
            }
            HVX_Vector w_sc_dup = Q6_V_lo_W(Q6_W_vshuff_VVR(w_sc, w_sc, -2));
            HVX_Vector w0, w1, w2, w3;
            HVX_Vector dl0[4], dh0[4], e01[4], o01[4], dl2[4], dh2[4];
            hvx_q2_unpack4(qv[b + 0u], v_03, &w0, &w1, &w2, &w3);
            for (uint32_t t = 0; t < m; t++) hvx_q2g64_dot8_unpacked(w0, w1, w2, w3, views[t].x0[b + 0u], views[t].x1[b + 0u], views[t].x2[b + 0u], views[t].x3[b + 0u], &dl0[t], &dh0[t]);
            hvx_q2_unpack4(qv[b + 1u], v_03, &w0, &w1, &w2, &w3);
            for (uint32_t t = 0; t < m; t++) {
                HVX_Vector tl, th;
                hvx_q2g64_dot8_unpacked(w0, w1, w2, w3, views[t].x0[b + 1u], views[t].x1[b + 1u], views[t].x2[b + 1u], views[t].x3[b + 1u], &tl, &th);
                e01[t] = hvx_deal_add_w(tl, dl0[t]); o01[t] = hvx_deal_add_w(th, dh0[t]);
            }
            hvx_q2_unpack4(qv[b + 2u], v_03, &w0, &w1, &w2, &w3);
            for (uint32_t t = 0; t < m; t++) hvx_q2g64_dot8_unpacked(w0, w1, w2, w3, views[t].x0[b + 2u], views[t].x1[b + 2u], views[t].x2[b + 2u], views[t].x3[b + 2u], &dl2[t], &dh2[t]);
            hvx_q2_unpack4(qv[b + 3u], v_03, &w0, &w1, &w2, &w3);
            for (uint32_t t = 0; t < m; t++) {
                HVX_Vector tl, th;
                hvx_q2g64_dot8_unpacked(w0, w1, w2, w3, views[t].x0[b + 3u], views[t].x1[b + 3u], views[t].x2[b + 3u], views[t].x3[b + 3u], &tl, &th);
                HVX_Vector de = hvx_deal_add_w(hvx_deal_add_w(tl, dl2[t]), e01[t]);
                HVX_Vector do_ = hvx_deal_add_w(hvx_deal_add_w(th, dh2[t]), o01[t]);
                de  = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(de,  de ), views[t].xse[sb]);
                do_ = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(do_, do_), views[t].xso[sb]);
                acc[t] = hvx_q2g64_fold32(acc[t], de, do_, w_sc_dup, views[t].xsc[sb]);
            }
        }
        if (rem > 0u) {
            uint32_t b = n_sb << 2;
            HVX_Vector w_sc;
            if (is_fast) {
                w_sc = Q6_V_vand_VV(hvx_load_sc_mod16(sc_bytes, sc_off + ((size_t)n_sb << 6)), v_tail_mask);
            } else {
                *(HVX_Vector *)sc_pad64 = v_zero;
                const uint64_t *s64 = (const uint64_t *)(sc_row + (n_sb << 5));
                sc_pad64[0] = s64[0]; sc_pad64[1] = s64[1];
                if (rem >= 2u) { sc_pad64[2] = s64[2]; sc_pad64[3] = s64[3]; }
                if (rem >= 3u) { sc_pad64[4] = s64[4]; sc_pad64[5] = s64[5]; }
                w_sc = *(const HVX_Vector *)sc_pad64;
            }
            HVX_Vector w_sc_dup = Q6_V_lo_W(Q6_W_vshuff_VVR(w_sc, w_sc, -2));
            HVX_Vector w0, w1, w2, w3;
            HVX_Vector dl0[4], dh0[4], e01[4], o01[4], e23[4], o23[4];
            hvx_q2_unpack4(qv[b + 0u], v_03, &w0, &w1, &w2, &w3);
            for (uint32_t t = 0; t < m; t++) hvx_q2g64_dot8_unpacked(w0, w1, w2, w3, views[t].x0[b + 0u], views[t].x1[b + 0u], views[t].x2[b + 0u], views[t].x3[b + 0u], &dl0[t], &dh0[t]);
            if (rem >= 2u) {
                hvx_q2_unpack4(qv[b + 1u], v_03, &w0, &w1, &w2, &w3);
                for (uint32_t t = 0; t < m; t++) {
                    HVX_Vector tl, th;
                    hvx_q2g64_dot8_unpacked(w0, w1, w2, w3, views[t].x0[b + 1u], views[t].x1[b + 1u], views[t].x2[b + 1u], views[t].x3[b + 1u], &tl, &th);
                    e01[t] = hvx_deal_add_w(tl, dl0[t]); o01[t] = hvx_deal_add_w(th, dh0[t]);
                }
            } else {
                for (uint32_t t = 0; t < m; t++) { e01[t] = hvx_deal_add_w(v_zero, dl0[t]); o01[t] = hvx_deal_add_w(v_zero, dh0[t]); }
            }
            if (rem >= 3u) {
                hvx_q2_unpack4(qv[b + 2u], v_03, &w0, &w1, &w2, &w3);
                for (uint32_t t = 0; t < m; t++) {
                    HVX_Vector tl, th;
                    hvx_q2g64_dot8_unpacked(w0, w1, w2, w3, views[t].x0[b + 2u], views[t].x1[b + 2u], views[t].x2[b + 2u], views[t].x3[b + 2u], &tl, &th);
                    e23[t] = hvx_deal_add_w(v_zero, tl); o23[t] = hvx_deal_add_w(v_zero, th);
                }
            } else {
                for (uint32_t t = 0; t < m; t++) { e23[t] = v_zero; o23[t] = v_zero; }
            }
            for (uint32_t t = 0; t < m; t++) {
                HVX_Vector de = hvx_deal_add_w(e23[t], e01[t]);
                HVX_Vector do_ = hvx_deal_add_w(o23[t], o01[t]);
                de  = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(de,  de ), views[t].xse[n_sb]);
                do_ = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(do_, do_), views[t].xso[n_sb]);
                acc[t] = hvx_q2g64_fold32(acc[t], de, do_, w_sc_dup, views[t].xsc[n_sb]);
            }
        }
        if (m == 2u) {
            hvx_reduce2_qf32_store(acc[0], acc[1], &out_ptrs[0][r], &out_ptrs[1][r]);
        } else {
            HVX_VectorPair p0 = Q6_W_vdeal_VVR(acc[1], acc[0], -64);
            HVX_Vector s01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0), Q6_V_hi_W(p0));
            HVX_VectorPair p1 = Q6_W_vdeal_VVR(acc[3], acc[2], -64);
            HVX_Vector s23 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1), Q6_V_hi_W(p1));
            HVX_VectorPair p2 = Q6_W_vdeal_VVR(s23, s01, -32);
            HVX_Vector s = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p2), Q6_V_hi_W(p2));
            s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 16));
            s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 8));
            s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 4));
            HVX_Vector sf = Q6_Vsf_equals_Vqf32(s);
            union { int32_t i; float f; } o0, o1, o2, o3;
            o0.i = Q6_R_vextract_VR(sf, 0); out_ptrs[0][r] = o0.f;
            o1.i = Q6_R_vextract_VR(sf, 32); out_ptrs[1][r] = o1.f;
            o2.i = Q6_R_vextract_VR(sf, 64); out_ptrs[2][r] = o2.f;
            if (m == 4u) { o3.i = Q6_R_vextract_VR(sf, 96); out_ptrs[3][r] = o3.f; }
        }
    }
}

#ifndef AEGON_HVX_HOST_EMU

// ============================================================================
// 4-Thread Activation Quantizers (Q2_G32, Q2_G64, Multi-Format + Fused FWHT)
// ============================================================================

__attribute__((noinline))
static void run_quant_q2g32_slice(uint32_t tid, uint32_t glu_mode) {
    const quant_job_t *qj = &g_ctx.quant_job;
    uint32_t n_groups = qj->cols >> 5;
    uint32_t n_g16 = n_groups >> 4;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (n_g16 + nt - 1u) / nt;
    uint32_t b0 = tid * chunk;
    uint32_t b1 = b0 + chunk;
    if (b1 > n_g16) b1 = n_g16;

    hvx_quantize_act_q2g32_range(
        qj->src0, qj->src1, glu_mode, qj->had_log2,
        b0, b1,
        (HVX_Vector *)g_ctx.x_q3[0], (HVX_Vector *)g_ctx.x_q3[1],
        (HVX_Vector *)g_ctx.x_q3[2], (HVX_Vector *)g_ctx.x_q3[3],
        g_ctx.x_q3_sc_hf, g_ctx.x_q2_sum_x3
    );

    if (tid == 0) {
        uint32_t pad_end = (n_groups + 63u) & ~63u;
        for (uint32_t g = n_groups; g < pad_end; g++) {
            g_ctx.x_q3_sc_hf[g] = 0;
            g_ctx.x_q2_sum_x3[g] = 0;
        }
    }
}

__attribute__((noinline))
static void run_quant_q2g64_slice(uint32_t tid, uint32_t glu_mode) {
    const quant_job_t *qj = &g_ctx.quant_job;
    uint32_t n_groups = qj->cols >> 5;
    uint32_t n_g16 = n_groups >> 4;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (n_g16 + nt - 1u) / nt;
    uint32_t b0 = tid * chunk;
    uint32_t b1 = b0 + chunk;
    if (b1 > n_g16) b1 = n_g16;

    hvx_quantize_act_q2g64_range(
        qj->src0, qj->src1, glu_mode, qj->had_log2,
        b0, b1,
        (HVX_Vector *)g_ctx.x_q2g64[0], (HVX_Vector *)g_ctx.x_q2g64[1],
        (HVX_Vector *)g_ctx.x_q2g64[2], (HVX_Vector *)g_ctx.x_q2g64[3],
        g_ctx.x_q2g64_sc_hf, g_ctx.x_q2g64_sum_even_x3, g_ctx.x_q2g64_sum_odd_x3
    );

    if (tid == 0) {
        uint32_t pad_end = (n_groups + 63u) & ~63u;
        for (uint32_t g = n_groups; g < pad_end; g++) {
            g_ctx.x_q2g64_sc_hf[g] = 0;
        }
        uint32_t n_w = n_groups >> 1;
        uint32_t pad_w = (n_w + 31u) & ~31u;
        for (uint32_t G = n_w; G < pad_w; G++) {
            g_ctx.x_q2g64_sum_even_x3[G] = 0;
            g_ctx.x_q2g64_sum_odd_x3[G] = 0;
        }
    }
}

// Unified multi-format single-token quantizer (handles ANY qmask subset of Q4|Q3|Q2G32|Q2G64 + optional GLU + FWHT!).
// mode: 0 = plain (src0), 1 = SwiGLU, 2 = GeGLU.
__attribute__((noinline))
static void run_quant_multi_slice(uint32_t tid, uint32_t mode) {
    const quant_job_t *qj = &g_ctx.quant_job;
    uint32_t qmask = qj->qmask;
    uint32_t had_log2 = qj->had_log2;
    uint32_t cols = qj->cols;
    uint32_t n_groups = cols >> 5;
    uint32_t n_g16 = n_groups >> 4;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (n_g16 + nt - 1u) / nt;
    uint32_t b0 = tid * chunk;
    uint32_t b1 = b0 + chunk;
    if (b1 > n_g16) b1 = n_g16;

    uint32_t al = (mode == 0u)
        ? ((((uintptr_t)qj->src0) & 127u) == 0u)
        : ((((uintptr_t)qj->src0 | (uintptr_t)qj->src1) & 127u) == 0u);
    uint32_t need_q4    = (qmask & QMASK_Q4) != 0u;
    uint32_t need_q4_st = (qmask & QMASK_Q4_STRIPE) != 0u;
    uint32_t need_q4a   = need_q4 || need_q4_st;
    uint32_t need_q3    = (qmask & QMASK_Q3) != 0u;
    uint32_t need_q3_st = (qmask & QMASK_Q3_STRIPE) != 0u;
    uint32_t need_q2g32 = (qmask & QMASK_Q2_G32) != 0u;
    uint32_t need_q3q2  = need_q3 || need_q2g32;
    uint32_t need_q3a   = need_q3q2 || need_q3_st;
    uint32_t need_q2g64 = (qmask & QMASK_Q2_G64) != 0u;

    HVX_Vector *vlo_dst = (HVX_Vector *)g_ctx.x_lo;
    HVX_Vector *vhi_dst = (HVX_Vector *)g_ctx.x_hi;
    HVX_Vector *vq4_st  = g_ctx.xb_lohi_st_vtcm ? (HVX_Vector *)g_ctx.xb_lohi_st_vtcm : NULL;
    HVX_Vector *vq3_0 = (HVX_Vector *)g_ctx.x_q3[0];
    HVX_Vector *vq3_1 = (HVX_Vector *)g_ctx.x_q3[1];
    HVX_Vector *vq3_2 = (HVX_Vector *)g_ctx.x_q3[2];
    HVX_Vector *vq3_3 = (HVX_Vector *)g_ctx.x_q3[3];
    HVX_Vector *vq3_st = g_ctx.xb_q3_st_vtcm ? (HVX_Vector *)g_ctx.xb_q3_st_vtcm : NULL;
    HVX_Vector *vg64_0 = (HVX_Vector *)g_ctx.x_q2g64[0];
    HVX_Vector *vg64_1 = (HVX_Vector *)g_ctx.x_q2g64[1];
    HVX_Vector *vg64_2 = (HVX_Vector *)g_ctx.x_q2g64[2];
    HVX_Vector *vg64_3 = (HVX_Vector *)g_ctx.x_q2g64[3];
    HVX_Vector v_zero = Q6_V_vzero();

    // Handle trailing 256-el (8-group) half-chunk for Q4-only cols % 512 == 256 (e.g. ple_proj)
    if (tid == 0 && need_q4 && !need_q4_st && !need_q3a && !need_q2g64 && (n_groups & 15u) == 8u) {
        uint32_t g_base = n_g16 << 4;
        HVX_Vector acc_lo = v_zero, acc_hi = v_zero;
        for (uint32_t q4 = 0; q4 < 8u; q4 += 4u) {
            uint32_t g0 = g_base + q4;
            HVX_Vector v[4];
            for (uint32_t j = 0; j < 4u; j++) {
                const float *p0 = qj->src0 + ((g0 + j) << 5);
                HVX_Vector x0 = al ? *(const HVX_Vector *)p0 : hvx_load_unaligned(p0);
                if (mode == 0u) {
                    v[j] = x0;
                } else {
                    const float *p1 = qj->src1 + ((g0 + j) << 5);
                    HVX_Vector x1 = al ? *(const HVX_Vector *)p1 : hvx_load_unaligned(p1);
                    v[j] = (mode == 1u)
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
                g_ctx.x_sc_f32[g] = scale;
                g_ctx.x_sc_hf[g] = f32_to_f16_bits(scale);
                g_ctx.x_sum_x8[g] = s * 8;
                acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
            }
        }
        vlo_dst[n_g16 << 1] = acc_lo;
        vhi_dst[n_g16 << 1] = acc_hi;
    }

    for (uint32_t g16 = b0; g16 < b1; g16++) {
        uint32_t g_base = g16 << 4;
        HVX_Vector acc_lo = v_zero, acc_hi = v_zero;
        HVX_Vector lo0_st = v_zero, hi0_st = v_zero, lo1_st = v_zero, hi1_st = v_zero;
        HVX_Vector q3_0 = v_zero, q3_1 = v_zero, q3_2 = v_zero, q3_3 = v_zero;
        HVX_Vector g64_0 = v_zero, g64_1 = v_zero, g64_2 = v_zero, g64_3 = v_zero;

        for (uint32_t q4 = 0; q4 < 16u; q4 += 4u) {
            uint32_t g0 = g_base + q4;
            HVX_Vector v[4];
            for (uint32_t j = 0; j < 4u; j++) {
                const float *p0 = qj->src0 + ((g0 + j) << 5);
                HVX_Vector x0 = al ? *(const HVX_Vector *)p0 : hvx_load_unaligned(p0);
                if (mode == 0u) {
                    v[j] = x0;
                } else {
                    const float *p1 = qj->src1 + ((g0 + j) << 5);
                    HVX_Vector x1 = al ? *(const HVX_Vector *)p1 : hvx_load_unaligned(p1);
                    v[j] = (mode == 1u)
                        ? Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_silu_fast(x0), x1))
                        : Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_gelu_tanh(x0), x1));
                }
            }
            hvx_fwht_apply4(&v[0], &v[1], &v[2], &v[3], had_log2);
            for (uint32_t j = 0; j < 4u; j++) {
                uint32_t k = q4 + j;
                uint32_t g = g0 + j;
                float scale;
                int32_t s;
                HVX_Vector vb = hvx_quant_group32_core(v[j], &scale, &s);
                uint16_t sc_hf   = need_q4a ? f32_to_f16_bits(scale) : 0u;
                uint16_t sc_half = (need_q3a || need_q2g64) ? f32_to_f16_bits(scale * 0.5f) : 0u;
                if (need_q4a) {
                    if (need_q4) {
                        g_ctx.x_sc_f32[g] = scale;
                        g_ctx.x_sc_hf[g] = sc_hf;
                        g_ctx.x_sum_x8[g] = s * 8;
                    }
                    if (need_q4_st) {
                        g_xb_sc[0][g] = sc_hf;
                        g_xb_sum[0][g] = s * 8;
                    }
                    acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                    acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                    if (k == 7u) {
                        if (need_q4) {
                            uint32_t g8 = g16 << 1;
                            vlo_dst[g8] = acc_lo;
                            vhi_dst[g8] = acc_hi;
                        }
                        lo0_st = acc_lo; hi0_st = acc_hi;
                        acc_lo = v_zero; acc_hi = v_zero;
                    } else if (k == 15u) {
                        if (need_q4) {
                            uint32_t g8 = (g16 << 1) + 1u;
                            vlo_dst[g8] = acc_lo;
                            vhi_dst[g8] = acc_hi;
                        }
                        lo1_st = acc_lo; hi1_st = acc_hi;
                    }
                }
                if (need_q3a) {
                    if (need_q3q2) {
                        g_ctx.x_q3_sc_hf[g] = sc_half;
                        if (need_q3) g_ctx.x_q3_sum_x7[g] = s * 7;
                        if (need_q2g32) g_ctx.x_q2_sum_x3[g] = s * 3;
                    }
                    if (need_q3_st) {
                        g_xb_q3_sc[0][g] = sc_half;
                        g_xb_q3_sum_x7[0][g] = s * 7;
                    }
                    q3_0 = Q6_V_valign_VVR(vb, q3_0, 8);
                    q3_1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 8), q3_1, 8);
                    q3_2 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), q3_2, 8);
                    q3_3 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 24), q3_3, 8);
                }
                if (need_q2g64) {
                    g_ctx.x_q2g64_sc_hf[g] = sc_half;
                    if ((g & 1u) == 0u) {
                        g_ctx.x_q2g64_sum_even_x3[g >> 1] = s * 3;
                        g64_0 = Q6_V_valign_VVR(vb, g64_0, 16);
                        g64_1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), g64_1, 16);
                    } else {
                        g_ctx.x_q2g64_sum_odd_x3[g >> 1] = s * 3;
                        g64_2 = Q6_V_valign_VVR(vb, g64_2, 16);
                        g64_3 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), g64_3, 16);
                    }
                }
            }
        }
        if (need_q4_st && vq4_st) {
            q4st_store_g16(vq4_st, g16, n_g16, lo0_st, hi0_st, lo1_st, hi1_st);
        }
        if (need_q3q2) {
            vq3_0[g16] = q3_0; vq3_1[g16] = q3_1; vq3_2[g16] = q3_2; vq3_3[g16] = q3_3;
        }
        if (need_q3_st && vq3_st) {
            q3st_store_g16(vq3_st, g16, n_g16, q3_0, q3_1, q3_2, q3_3);
        }
        if (need_q2g64) {
            vg64_0[g16] = g64_0; vg64_1[g16] = g64_1; vg64_2[g16] = g64_2; vg64_3[g16] = g64_3;
        }
    }

    if (tid == 0) {
        uint32_t pad_end = (n_groups + 63u) & ~63u;
        for (uint32_t g = n_groups; g < pad_end; g++) {
            if (need_q4) { g_ctx.x_sc_f32[g] = 0.0f; g_ctx.x_sc_hf[g] = 0; g_ctx.x_sum_x8[g] = 0; }
            if (need_q4_st) { g_xb_sc[0][g] = 0; g_xb_sum[0][g] = 0; }
            if (need_q3q2) {
                g_ctx.x_q3_sc_hf[g] = 0;
                if (need_q3) g_ctx.x_q3_sum_x7[g] = 0;
                if (need_q2g32) g_ctx.x_q2_sum_x3[g] = 0;
            }
            if (need_q3_st) { g_xb_q3_sc[0][g] = 0; g_xb_q3_sum_x7[0][g] = 0; }
            if (need_q2g64) { g_ctx.x_q2g64_sc_hf[g] = 0; }
        }
        if (need_q2g64) {
            uint32_t n_w = n_groups >> 1;
            uint32_t pad_w = (n_w + 31u) & ~31u;
            for (uint32_t G = n_w; G < pad_w; G++) {
                g_ctx.x_q2g64_sum_even_x3[G] = 0;
                g_ctx.x_q2g64_sum_odd_x3[G] = 0;
            }
        }
    }
}

// 4-thread batched Q2_G32 quantizer into shared VTCM xb_q3_vtcm + g_xb_q3_sc + g_xb_q2_sum_x3 (with FWHT!).
// mode: 0 = plain, 1 = SwiGLU, 2 = GeGLU.
__attribute__((noinline))
static void run_quant_q2g32_batch_common(uint32_t tid, uint32_t mode) {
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
                HVX_Vector vb = hvx_quant_group32_q2_vec(v[j], &g_xb_q3_sc[t][g], &g_xb_q2_sum_x3[t][g]);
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
                g_xb_q2_sum_x3[bt][pg] = 0;
            }
        }
    }
}

// 4-thread batched Q2_G64 quantizer into VTCM xb_q2g64_vtcm (with optional SiLU/GeLU + FWHT!).
// mode: 0 = plain, 1 = SwiGLU, 2 = GeGLU.
__attribute__((noinline))
static void run_quant_q2g64_batch_common(uint32_t tid, uint32_t mode) {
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
            for (uint32_t j = 0; j < 4u; j += 2u) {
                uint32_t ge = g_base + q4 + j;
                uint32_t go = ge + 1u;
                uint32_t G = ge >> 1;
                HVX_Vector vbe = hvx_quant_group32_q2_vec(v[j + 0u], &g_xb_q2g64_sc[t][ge], &g_xb_q2g64_sum_even_x3[t][G]);
                HVX_Vector vbo = hvx_quant_group32_q2_vec(v[j + 1u], &g_xb_q2g64_sc[t][go], &g_xb_q2g64_sum_odd_x3[t][G]);
                acc0 = Q6_V_valign_VVR(vbe, acc0, 16);
                acc1 = Q6_V_valign_VVR(Q6_V_vror_VR(vbe, 16), acc1, 16);
                acc2 = Q6_V_valign_VVR(vbo, acc2, 16);
                acc3 = Q6_V_valign_VVR(Q6_V_vror_VR(vbo, 16), acc3, 16);
            }
        }
        HVX_Vector *vout = (HVX_Vector *)(g_ctx.xb_q2g64_vtcm + (size_t)t * XB_Q2G64_STRIDE_BYTES) + (g16 << 2);
        vout[0] = acc0;
        vout[1] = acc1;
        vout[2] = acc2;
        vout[3] = acc3;
        if (++g16 == n_g16) { g16 = 0; t++; }
    }
    if (tid == 0) {
        uint32_t pad_groups = (n_groups + 63u) & ~63u;
        uint32_t n_w = n_groups >> 1;
        uint32_t pad_w = (n_w + 31u) & ~31u;
        for (uint32_t bt = 0; bt < batch; bt++) {
            for (uint32_t pg = n_groups; pg < pad_groups; pg++) {
                g_xb_q2g64_sc[bt][pg] = 0;
            }
            for (uint32_t G = n_w; G < pad_w; G++) {
                g_xb_q2g64_sum_even_x3[bt][G] = 0;
                g_xb_q2g64_sum_odd_x3[bt][G] = 0;
            }
        }
    }
}

// ============================================================================
// Pure-HVX Q2_G32 Dense-Trunk GEMV (2-row paired, shared x_q3 + x_q2_sum_x3)
// ============================================================================

__attribute__((noinline))
static void run_q2g32_trunk_gemv_2row_aligned(
    const uint8_t * __restrict qs_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t r0, uint32_t r1, uint32_t cols, uint32_t do_pf
) {
    uint32_t q_stride = cols >> 2;
    uint32_t n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1;
    uint32_t n_sb = cols >> 11;

    const HVX_Vector *xq0 = (const HVX_Vector *)g_ctx.x_q3[0];
    const HVX_Vector *xq1 = (const HVX_Vector *)g_ctx.x_q3[1];
    const HVX_Vector *xq2 = (const HVX_Vector *)g_ctx.x_q3[2];
    const HVX_Vector *xq3 = (const HVX_Vector *)g_ctx.x_q3[3];
    const HVX_Vector *x_sc_hf_v = (const HVX_Vector *)g_ctx.x_q3_sc_hf;
    const HVX_Vector *x_sum_x3_v = (const HVX_Vector *)g_ctx.x_q2_sum_x3;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t pf_rows = (q_stride <= 1024u) ? 16u : 8u;
    if (do_pf && r0 < r1) {
        uint32_t warm = (r1 - r0) < pf_rows ? (r1 - r0) : pf_rows;
        l2fetch_1d(qs_all + (size_t)r0 * q_stride, warm * q_stride);
        l2fetch_1d(sc_all + (size_t)r0 * n_groups, warm * sc_row_bytes);
    }

    uint32_t r = r0;
    for (; r + 1u < r1; r += 2u) {
        if (do_pf && (((r - r0) & (pf_rows - 1u)) == 0u) && r + pf_rows < r1) {
            uint32_t pf = (r1 - (r + pf_rows)) < pf_rows ? (r1 - (r + pf_rows)) : pf_rows;
            l2fetch_1d(qs_all + (size_t)(r + pf_rows) * q_stride, pf * q_stride);
            l2fetch_1d(sc_all + (size_t)(r + pf_rows) * n_groups, pf * sc_row_bytes);
        }
        HVX_Vector a0 = hvx_q2g32_dot_row_aligned_sb64(
            (const HVX_Vector *)(qs_all + (size_t)(r + 0u) * q_stride),
            (const HVX_Vector *)(sc_all + (size_t)(r + 0u) * n_groups),
            n_sb, xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x3_v, v_03, v_zero
        );
        HVX_Vector a1 = hvx_q2g32_dot_row_aligned_sb64(
            (const HVX_Vector *)(qs_all + (size_t)(r + 1u) * q_stride),
            (const HVX_Vector *)(sc_all + (size_t)(r + 1u) * n_groups),
            n_sb, xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x3_v, v_03, v_zero
        );
        hvx_reduce2_qf32_store(a0, a1, &out[r + 0u], &out[r + 1u]);
    }
    if (r < r1) {
        HVX_Vector a0 = hvx_q2g32_dot_row_aligned_sb64(
            (const HVX_Vector *)(qs_all + (size_t)r * q_stride),
            (const HVX_Vector *)(sc_all + (size_t)r * n_groups),
            n_sb, xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x3_v, v_03, v_zero
        );
        out[r] = hvx_reduce_qf32_scalar(a0);
    }
}

__attribute__((noinline))
static void run_q2g32_trunk_gemv_2row_mod32(
    const uint8_t * __restrict qs_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t r0, uint32_t r1, uint32_t cols, HVX_Vector v_tail_mask, uint32_t do_pf
) {
    uint32_t q_stride = cols >> 2;
    uint32_t n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1;
    uint32_t n_hvx = cols >> 9;
    const uint8_t *sc_bytes = (const uint8_t *)sc_all;

    const HVX_Vector *xq0 = (const HVX_Vector *)g_ctx.x_q3[0];
    const HVX_Vector *xq1 = (const HVX_Vector *)g_ctx.x_q3[1];
    const HVX_Vector *xq2 = (const HVX_Vector *)g_ctx.x_q3[2];
    const HVX_Vector *xq3 = (const HVX_Vector *)g_ctx.x_q3[3];
    const HVX_Vector *x_sc_hf_v = (const HVX_Vector *)g_ctx.x_q3_sc_hf;
    const HVX_Vector *x_sum_x3_v = (const HVX_Vector *)g_ctx.x_q2_sum_x3;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t pf_rows = (q_stride <= 1024u) ? 16u : 8u;
    if (do_pf && r0 < r1) {
        uint32_t warm = (r1 - r0) < pf_rows ? (r1 - r0) : pf_rows;
        l2fetch_1d(qs_all + (size_t)r0 * q_stride, warm * q_stride);
        l2fetch_1d(sc_bytes + (size_t)r0 * sc_row_bytes, warm * sc_row_bytes);
    }

    uint32_t r = r0;
    for (; r + 1u < r1; r += 2u) {
        AEGON_HVX_PTR_BARRIER6(xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x3_v);
        if (do_pf && (((r - r0) & (pf_rows - 1u)) == 0u) && r + pf_rows < r1) {
            uint32_t pf = (r1 - (r + pf_rows)) < pf_rows ? (r1 - (r + pf_rows)) : pf_rows;
            l2fetch_1d(qs_all + (size_t)(r + pf_rows) * q_stride, pf * q_stride);
            l2fetch_1d(sc_bytes + (size_t)(r + pf_rows) * sc_row_bytes, pf * sc_row_bytes);
        }
        HVX_Vector a0 = hvx_q2g32_dot_row_mod32(
            (const HVX_Vector *)(qs_all + (size_t)(r + 0u) * q_stride),
            sc_bytes, (size_t)(r + 0u) * sc_row_bytes, n_hvx,
            xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x3_v, v_03, v_zero, v_tail_mask
        );
        HVX_Vector a1 = hvx_q2g32_dot_row_mod32(
            (const HVX_Vector *)(qs_all + (size_t)(r + 1u) * q_stride),
            sc_bytes, (size_t)(r + 1u) * sc_row_bytes, n_hvx,
            xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x3_v, v_03, v_zero, v_tail_mask
        );
        hvx_reduce2_qf32_store(a0, a1, &out[r + 0u], &out[r + 1u]);
    }
    if (r < r1) {
        HVX_Vector a0 = hvx_q2g32_dot_row_mod32(
            (const HVX_Vector *)(qs_all + (size_t)r * q_stride),
            sc_bytes, (size_t)r * sc_row_bytes, n_hvx,
            xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x3_v, v_03, v_zero, v_tail_mask
        );
        out[r] = hvx_reduce_qf32_scalar(a0);
    }
}

__attribute__((noinline))
static void run_q2g32_trunk_gemv_slice(uint32_t tid) {
    const q2_g32_job_t *jb = &g_ctx.q2g_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = jb->rows;
    uint32_t cols = jb->cols;

    uint32_t pairs = rows >> 1;
    uint32_t chunk_p = (nt == 4u) ? ((pairs + 3u) >> 2) : ((pairs + nt - 1u) / nt);
    uint32_t r0 = (tid * chunk_p) << 1;
    uint32_t r1 = ((tid + 1u) * chunk_p) << 1;
    if (tid + 1u == nt || r1 > rows) r1 = rows;
    if (r0 >= rows) return;

    uint32_t q_stride = cols >> 2;
    uint32_t n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1;
    uint32_t n_hvx = cols >> 9;
    uint32_t rem = n_hvx & 3u;
    uint64_t *pad64 = (uint64_t *)g_ctx.thr_out_v[tid];

    if (rem == 0u) {
        run_q2g32_trunk_gemv_2row_aligned(jb->qs_all, jb->sc_all, jb->out, r0, r1, cols, 1u);
        return;
    }

    HVX_Vector v_tail_mask = hvx_make_tail_mask_q3(rem, pad64);
    uint32_t r1_fast = r1;
    if (r1_fast == rows) {
        uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
        uint32_t limit = (rows > tail_safe) ? (rows - tail_safe) : 0u;
        if (r1_fast > limit) r1_fast = (limit > r0) ? limit : r0;
    }
    if (r1_fast > r0) {
        run_q2g32_trunk_gemv_2row_mod32(jb->qs_all, jb->sc_all, jb->out, r0, r1_fast, cols, v_tail_mask, 1u);
    }
    const HVX_Vector *xq0 = (const HVX_Vector *)g_ctx.x_q3[0];
    const HVX_Vector *xq1 = (const HVX_Vector *)g_ctx.x_q3[1];
    const HVX_Vector *xq2 = (const HVX_Vector *)g_ctx.x_q3[2];
    const HVX_Vector *xq3 = (const HVX_Vector *)g_ctx.x_q3[3];
    const HVX_Vector *x_sc_hf_v = (const HVX_Vector *)g_ctx.x_q3_sc_hf;
    const HVX_Vector *x_sum_x3_v = (const HVX_Vector *)g_ctx.x_q2_sum_x3;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_zero = Q6_V_vzero();
    for (uint32_t r = r1_fast; r < r1; r++) {
        jb->out[r] = hvx_q2g32_dot_row_safe(
            (const HVX_Vector *)(jb->qs_all + (size_t)r * q_stride),
            jb->sc_all + (size_t)r * n_groups,
            n_hvx, xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x3_v, v_03, v_zero, pad64
        );
    }
}

// ============================================================================
// Pure-HVX Q2_G64 Dense-Trunk GEMV (2-row paired, 100% aligned qs, tail-safe!)
// ============================================================================

__attribute__((noinline))
static void run_q2g64_gemv_2row_aligned(
    const uint8_t * __restrict qs_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t r0, uint32_t r1, uint32_t cols, uint32_t do_pf
) {
    uint32_t q_stride = cols >> 2;
    uint32_t n_w_groups = cols >> 6;
    uint32_t sc_row_bytes = n_w_groups << 1;
    uint32_t n_sb_pair = cols >> 12;

    const HVX_Vector *xq0 = (const HVX_Vector *)g_ctx.x_q2g64[0];
    const HVX_Vector *xq1 = (const HVX_Vector *)g_ctx.x_q2g64[1];
    const HVX_Vector *xq2 = (const HVX_Vector *)g_ctx.x_q2g64[2];
    const HVX_Vector *xq3 = (const HVX_Vector *)g_ctx.x_q2g64[3];
    const HVX_Vector *x_sc_hf_v = (const HVX_Vector *)g_ctx.x_q2g64_sc_hf;
    const HVX_Vector *x_sum_e_v = (const HVX_Vector *)g_ctx.x_q2g64_sum_even_x3;
    const HVX_Vector *x_sum_o_v = (const HVX_Vector *)g_ctx.x_q2g64_sum_odd_x3;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t pf_rows = (q_stride <= 1024u) ? 16u : 8u;
    if (do_pf && r0 < r1) {
        uint32_t warm = (r1 - r0) < pf_rows ? (r1 - r0) : pf_rows;
        l2fetch_1d(qs_all + (size_t)r0 * q_stride, warm * q_stride);
        l2fetch_1d(sc_all + (size_t)r0 * n_w_groups, warm * sc_row_bytes);
    }

    uint32_t r = r0;
    for (; r + 1u < r1; r += 2u) {
        if (do_pf && (((r - r0) & (pf_rows - 1u)) == 0u) && r + pf_rows < r1) {
            uint32_t pf = (r1 - (r + pf_rows)) < pf_rows ? (r1 - (r + pf_rows)) : pf_rows;
            l2fetch_1d(qs_all + (size_t)(r + pf_rows) * q_stride, pf * q_stride);
            l2fetch_1d(sc_all + (size_t)(r + pf_rows) * n_w_groups, pf * sc_row_bytes);
        }
        HVX_Vector a0 = hvx_q2g64_dot_row_aligned_sb64(
            (const HVX_Vector *)(qs_all + (size_t)(r + 0u) * q_stride),
            (const HVX_Vector *)(sc_all + (size_t)(r + 0u) * n_w_groups),
            n_sb_pair, xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_e_v, x_sum_o_v, v_03, v_zero
        );
        HVX_Vector a1 = hvx_q2g64_dot_row_aligned_sb64(
            (const HVX_Vector *)(qs_all + (size_t)(r + 1u) * q_stride),
            (const HVX_Vector *)(sc_all + (size_t)(r + 1u) * n_w_groups),
            n_sb_pair, xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_e_v, x_sum_o_v, v_03, v_zero
        );
        hvx_reduce2_qf32_store(a0, a1, &out[r + 0u], &out[r + 1u]);
    }
    if (r < r1) {
        HVX_Vector a0 = hvx_q2g64_dot_row_aligned_sb64(
            (const HVX_Vector *)(qs_all + (size_t)r * q_stride),
            (const HVX_Vector *)(sc_all + (size_t)r * n_w_groups),
            n_sb_pair, xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_e_v, x_sum_o_v, v_03, v_zero
        );
        out[r] = hvx_reduce_qf32_scalar(a0);
    }
}

__attribute__((noinline))
static void run_q2g64_gemv_2row_mod16(
    const uint8_t * __restrict qs_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t r0, uint32_t r1, uint32_t cols, HVX_Vector v_tail_mask, uint32_t do_pf
) {
    uint32_t q_stride = cols >> 2;
    uint32_t n_w_groups = cols >> 6;
    uint32_t sc_row_bytes = n_w_groups << 1;
    uint32_t n_hvx = cols >> 9;
    const uint8_t *sc_bytes = (const uint8_t *)sc_all;

    const HVX_Vector *xq0 = (const HVX_Vector *)g_ctx.x_q2g64[0];
    const HVX_Vector *xq1 = (const HVX_Vector *)g_ctx.x_q2g64[1];
    const HVX_Vector *xq2 = (const HVX_Vector *)g_ctx.x_q2g64[2];
    const HVX_Vector *xq3 = (const HVX_Vector *)g_ctx.x_q2g64[3];
    const HVX_Vector *x_sc_hf_v = (const HVX_Vector *)g_ctx.x_q2g64_sc_hf;
    const HVX_Vector *x_sum_e_v = (const HVX_Vector *)g_ctx.x_q2g64_sum_even_x3;
    const HVX_Vector *x_sum_o_v = (const HVX_Vector *)g_ctx.x_q2g64_sum_odd_x3;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t pf_rows = (q_stride <= 1024u) ? 16u : 8u;
    if (do_pf && r0 < r1) {
        uint32_t warm = (r1 - r0) < pf_rows ? (r1 - r0) : pf_rows;
        l2fetch_1d(qs_all + (size_t)r0 * q_stride, warm * q_stride);
        l2fetch_1d(sc_bytes + (size_t)r0 * sc_row_bytes, warm * sc_row_bytes);
    }

    uint32_t r = r0;
    for (; r + 1u < r1; r += 2u) {
        AEGON_HVX_PTR_BARRIER6(xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_e_v);
        if (do_pf && (((r - r0) & (pf_rows - 1u)) == 0u) && r + pf_rows < r1) {
            uint32_t pf = (r1 - (r + pf_rows)) < pf_rows ? (r1 - (r + pf_rows)) : pf_rows;
            l2fetch_1d(qs_all + (size_t)(r + pf_rows) * q_stride, pf * q_stride);
            l2fetch_1d(sc_bytes + (size_t)(r + pf_rows) * sc_row_bytes, pf * sc_row_bytes);
        }
        HVX_Vector a0 = hvx_q2g64_dot_row_mod16(
            (const HVX_Vector *)(qs_all + (size_t)(r + 0u) * q_stride),
            sc_bytes, (size_t)(r + 0u) * sc_row_bytes, n_hvx,
            xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_e_v, x_sum_o_v, v_03, v_zero, v_tail_mask
        );
        HVX_Vector a1 = hvx_q2g64_dot_row_mod16(
            (const HVX_Vector *)(qs_all + (size_t)(r + 1u) * q_stride),
            sc_bytes, (size_t)(r + 1u) * sc_row_bytes, n_hvx,
            xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_e_v, x_sum_o_v, v_03, v_zero, v_tail_mask
        );
        hvx_reduce2_qf32_store(a0, a1, &out[r + 0u], &out[r + 1u]);
    }
    if (r < r1) {
        HVX_Vector a0 = hvx_q2g64_dot_row_mod16(
            (const HVX_Vector *)(qs_all + (size_t)r * q_stride),
            sc_bytes, (size_t)r * sc_row_bytes, n_hvx,
            xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_e_v, x_sum_o_v, v_03, v_zero, v_tail_mask
        );
        out[r] = hvx_reduce_qf32_scalar(a0);
    }
}

__attribute__((noinline))
static void run_q2g64_gemv_slice(uint32_t tid) {
    const q2_g32_job_t *jb = &g_ctx.q2g_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = jb->rows;
    uint32_t cols = jb->cols;

    uint32_t pairs = rows >> 1;
    uint32_t chunk_p = (nt == 4u) ? ((pairs + 3u) >> 2) : ((pairs + nt - 1u) / nt);
    uint32_t r0 = (tid * chunk_p) << 1;
    uint32_t r1 = ((tid + 1u) * chunk_p) << 1;
    if (tid + 1u == nt || r1 > rows) r1 = rows;
    if (r0 >= rows) return;

    uint32_t q_stride = cols >> 2;
    uint32_t n_w_groups = cols >> 6;
    uint32_t sc_row_bytes = n_w_groups << 1;
    uint32_t n_hvx = cols >> 9;
    uint32_t rem = n_hvx & 3u;
    uint64_t *pad64 = (uint64_t *)g_ctx.thr_out_v[tid];

    if ((cols & 4095u) == 0u) {
        run_q2g64_gemv_2row_aligned(jb->qs_all, jb->sc_all, jb->out, r0, r1, cols, 1u);
        return;
    }

    HVX_Vector v_tail_mask = hvx_make_tail_mask_q2g64(rem);
    uint32_t r1_fast = r1;
    if (r1_fast == rows) {
        uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
        uint32_t limit = (rows > tail_safe) ? (rows - tail_safe) : 0u;
        if (r1_fast > limit) r1_fast = (limit > r0) ? limit : r0;
    }
    if (r1_fast > r0) {
        run_q2g64_gemv_2row_mod16(jb->qs_all, jb->sc_all, jb->out, r0, r1_fast, cols, v_tail_mask, 1u);
    }
    const HVX_Vector *xq0 = (const HVX_Vector *)g_ctx.x_q2g64[0];
    const HVX_Vector *xq1 = (const HVX_Vector *)g_ctx.x_q2g64[1];
    const HVX_Vector *xq2 = (const HVX_Vector *)g_ctx.x_q2g64[2];
    const HVX_Vector *xq3 = (const HVX_Vector *)g_ctx.x_q2g64[3];
    const HVX_Vector *x_sc_hf_v = (const HVX_Vector *)g_ctx.x_q2g64_sc_hf;
    const HVX_Vector *x_sum_e_v = (const HVX_Vector *)g_ctx.x_q2g64_sum_even_x3;
    const HVX_Vector *x_sum_o_v = (const HVX_Vector *)g_ctx.x_q2g64_sum_odd_x3;
    for (uint32_t r = r1_fast; r < r1; r++) {
        jb->out[r] = hvx_q2g64_dot_row_safe_raw(
            (const HVX_Vector *)(jb->qs_all + (size_t)r * q_stride),
            jb->sc_all + (size_t)r * n_w_groups,
            cols, xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_e_v, x_sum_o_v, pad64
        );
    }
}

// ============================================================================
// Fused 4-HVX Q2_G32 & Q2_G64 Gate + Up + GeGLU/SwiGLU + FWHT + Quant!
// Supports ANY destination dtype (0=Q4, 1=Q3, 2=Q2_G32, 3=Q2_G64) & had_log2 (0,6,7).
// ============================================================================

__attribute__((noinline))
static void hvx_glu_fwht_quant_store_block(
    const float * __restrict g_buf, const float * __restrict u_buf,
    uint32_t g, uint32_t ng,
    uint32_t is_silu, uint32_t dst_dtype, uint32_t dst_had_log2,
    const q2_glu_dst_t * __restrict dst
) {
    // Process in blocks of 4 groups (128 floats) when ng == 4, or 2 groups (64 floats) when ng == 2.
    HVX_Vector v[4];
    for (uint32_t k = 0; k < ng; k++) {
        HVX_Vector vg = *(const HVX_Vector *)(g_buf + (k << 5));
        HVX_Vector vu = *(const HVX_Vector *)(u_buf + (k << 5));
        v[k] = is_silu
            ? Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_silu_fast(vg), vu))
            : Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_gelu_tanh(vg), vu));
    }
    if (ng == 4u) {
        hvx_fwht_apply4(&v[0], &v[1], &v[2], &v[3], dst_had_log2);
    } else if (ng == 2u && dst_had_log2 == 6u) {
        hvx_fwht64_pair(&v[0], &v[1]);
    }

    if (dst_dtype == MAT_DTYPE_Q2_G64) {
        for (uint32_t k = 0; k < ng; k += 2u) {
            uint32_t ge = g + k;
            uint32_t go = ge + 1u;
            uint32_t G = ge >> 1;
            HVX_Vector vbe = hvx_quant_group32_q2_vec(v[k + 0u], &dst->q2g64_sc_hf[ge], &dst->q2g64_sum_e[G]);
            HVX_Vector vbo = hvx_quant_group32_q2_vec(v[k + 1u], &dst->q2g64_sc_hf[go], &dst->q2g64_sum_o[G]);
            hvx_store_group32_lohi(vbe, (uint32_t *)(dst->q2g64[0] + (G << 4)), (uint32_t *)(dst->q2g64[1] + (G << 4)));
            hvx_store_group32_lohi(vbo, (uint32_t *)(dst->q2g64[2] + (G << 4)), (uint32_t *)(dst->q2g64[3] + (G << 4)));
        }
    } else if (dst_dtype == MAT_DTYPE_Q2_G32) {
        for (uint32_t k = 0; k < ng; k++) {
            uint32_t gk = g + k;
            HVX_Vector vb = hvx_quant_group32_q2_vec(v[k], &dst->q3_sc_hf[gk], &dst->q2_sum_x3[gk]);
            hvx_store_group32_q3(
                vb,
                (uint32_t *)(dst->q3[0] + (gk << 3)),
                (uint32_t *)(dst->q3[1] + (gk << 3)),
                (uint32_t *)(dst->q3[2] + (gk << 3)),
                (uint32_t *)(dst->q3[3] + (gk << 3))
            );
        }
    } else if (dst_dtype == MAT_DTYPE_Q3_G32) {
        for (uint32_t k = 0; k < ng; k++) {
            uint32_t gk = g + k;
            HVX_Vector vb = hvx_quant_group32_q3_vec(v[k], &dst->q3_sc_hf[gk], &dst->q3_sum_x7[gk]);
            hvx_store_group32_q3(
                vb,
                (uint32_t *)(dst->q3[0] + (gk << 3)),
                (uint32_t *)(dst->q3[1] + (gk << 3)),
                (uint32_t *)(dst->q3[2] + (gk << 3)),
                (uint32_t *)(dst->q3[3] + (gk << 3))
            );
        }
    } else {
        for (uint32_t k = 0; k < ng; k++) {
            uint32_t gk = g + k;
            HVX_Vector vb = hvx_quant_group32_vec(v[k], &dst->q4_sc_hf[gk], &dst->q4_sc_f32[gk], &dst->q4_sum_x8[gk]);
            hvx_store_group32_lohi(vb, (uint32_t *)(dst->q4_lo + (gk << 4)), (uint32_t *)(dst->q4_hi + (gk << 4)));
        }
    }
}

static inline void hvx_glu_pad_dst_tail(uint32_t n_row_groups, uint32_t dst_dtype, const q2_glu_dst_t *dst) {
    uint32_t pad_end = (n_row_groups + 63u) & ~63u;
    if (dst_dtype == MAT_DTYPE_Q2_G64) {
        for (uint32_t g = n_row_groups; g < pad_end; g++) {
            dst->q2g64_sc_hf[g] = 0;
            __asm__ volatile("" ::: "memory");
        }
        uint32_t n_w = n_row_groups >> 1;
        uint32_t pad_w = (n_w + 31u) & ~31u;
        for (uint32_t G = n_w; G < pad_w; G++) {
            dst->q2g64_sum_e[G] = 0;
            dst->q2g64_sum_o[G] = 0;
            __asm__ volatile("" ::: "memory");
        }
    } else if (dst_dtype == MAT_DTYPE_Q2_G32) {
        for (uint32_t g = n_row_groups; g < pad_end; g++) {
            dst->q3_sc_hf[g] = 0;
            dst->q2_sum_x3[g] = 0;
            __asm__ volatile("" ::: "memory");
        }
    } else if (dst_dtype == MAT_DTYPE_Q3_G32) {
        for (uint32_t g = n_row_groups; g < pad_end; g++) {
            dst->q3_sc_hf[g] = 0;
            dst->q3_sum_x7[g] = 0;
            __asm__ volatile("" ::: "memory");
        }
    } else {
        for (uint32_t g = n_row_groups; g < pad_end; g++) {
            dst->q4_sc_f32[g] = 0.0f;
            dst->q4_sc_hf[g] = 0;
            dst->q4_sum_x8[g] = 0;
            __asm__ volatile("" ::: "memory");
        }
    }
}

__attribute__((noinline))
static void run_q2_gemv_subblock(
    uint32_t is_g64,
    const uint8_t * __restrict qs_all,
    const uint16_t * __restrict sc_all,
    float * __restrict out,
    uint32_t r_base, uint32_t blk_rows, uint32_t cols,
    uint32_t fast_safe, HVX_Vector v_tail_mask, uint64_t * __restrict pad64
) {
    uint32_t q_stride = cols >> 2;
    if (is_g64) {
        uint32_t n_w_groups = cols >> 6;
        uint32_t sc_row_bytes = n_w_groups << 1;
        if ((cols & 4095u) == 0u) {
            run_q2g64_gemv_2row_aligned(
                qs_all + (size_t)r_base * q_stride,
                sc_all + (size_t)r_base * n_w_groups,
                out, 0u, blk_rows, cols, 1u
            );
            return;
        }
        if (fast_safe) {
            const uint8_t *sc_bytes = (const uint8_t *)sc_all;
            const HVX_Vector *xq0 = (const HVX_Vector *)g_ctx.x_q2g64[0];
            const HVX_Vector *xq1 = (const HVX_Vector *)g_ctx.x_q2g64[1];
            const HVX_Vector *xq2 = (const HVX_Vector *)g_ctx.x_q2g64[2];
            const HVX_Vector *xq3 = (const HVX_Vector *)g_ctx.x_q2g64[3];
            const HVX_Vector *x_sc_hf_v = (const HVX_Vector *)g_ctx.x_q2g64_sc_hf;
            const HVX_Vector *x_sum_e_v = (const HVX_Vector *)g_ctx.x_q2g64_sum_even_x3;
            const HVX_Vector *x_sum_o_v = (const HVX_Vector *)g_ctx.x_q2g64_sum_odd_x3;
            HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
            HVX_Vector v_zero = Q6_V_vzero();
            uint32_t n_hvx = cols >> 9;
            for (uint32_t r = 0; r < blk_rows; r += 2u) {
                uint32_t rr0 = r_base + r;
                uint32_t rr1 = rr0 + 1u;
                HVX_Vector a0 = hvx_q2g64_dot_row_mod16(
                    (const HVX_Vector *)(qs_all + (size_t)rr0 * q_stride),
                    sc_bytes, (size_t)rr0 * sc_row_bytes, n_hvx,
                    xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_e_v, x_sum_o_v, v_03, v_zero, v_tail_mask
                );
                HVX_Vector a1 = hvx_q2g64_dot_row_mod16(
                    (const HVX_Vector *)(qs_all + (size_t)rr1 * q_stride),
                    sc_bytes, (size_t)rr1 * sc_row_bytes, n_hvx,
                    xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_e_v, x_sum_o_v, v_03, v_zero, v_tail_mask
                );
                hvx_reduce2_qf32_store(a0, a1, &out[r + 0u], &out[r + 1u]);
            }
            return;
        }
        const HVX_Vector *xq0 = (const HVX_Vector *)g_ctx.x_q2g64[0];
        const HVX_Vector *xq1 = (const HVX_Vector *)g_ctx.x_q2g64[1];
        const HVX_Vector *xq2 = (const HVX_Vector *)g_ctx.x_q2g64[2];
        const HVX_Vector *xq3 = (const HVX_Vector *)g_ctx.x_q2g64[3];
        const HVX_Vector *x_sc_hf_v = (const HVX_Vector *)g_ctx.x_q2g64_sc_hf;
        const HVX_Vector *x_sum_e_v = (const HVX_Vector *)g_ctx.x_q2g64_sum_even_x3;
        const HVX_Vector *x_sum_o_v = (const HVX_Vector *)g_ctx.x_q2g64_sum_odd_x3;
        for (uint32_t r = 0; r < blk_rows; r++) {
            uint32_t rr = r_base + r;
            out[r] = hvx_q2g64_dot_row_safe_raw(
                (const HVX_Vector *)(qs_all + (size_t)rr * q_stride),
                sc_all + (size_t)rr * n_w_groups,
                cols, xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_e_v, x_sum_o_v, pad64
            );
        }
    } else {
        uint32_t n_groups = cols >> 5;
        uint32_t sc_row_bytes = n_groups << 1;
        uint32_t n_hvx = cols >> 9;
        uint32_t rem = n_hvx & 3u;
        if (rem == 0u) {
            run_q2g32_trunk_gemv_2row_aligned(
                qs_all + (size_t)r_base * q_stride,
                sc_all + (size_t)r_base * n_groups,
                out, 0u, blk_rows, cols, 1u
            );
            return;
        }
        if (fast_safe) {
            const uint8_t *sc_bytes = (const uint8_t *)sc_all;
            const HVX_Vector *xq0 = (const HVX_Vector *)g_ctx.x_q3[0];
            const HVX_Vector *xq1 = (const HVX_Vector *)g_ctx.x_q3[1];
            const HVX_Vector *xq2 = (const HVX_Vector *)g_ctx.x_q3[2];
            const HVX_Vector *xq3 = (const HVX_Vector *)g_ctx.x_q3[3];
            const HVX_Vector *x_sc_hf_v = (const HVX_Vector *)g_ctx.x_q3_sc_hf;
            const HVX_Vector *x_sum_x3_v = (const HVX_Vector *)g_ctx.x_q2_sum_x3;
            HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
            HVX_Vector v_zero = Q6_V_vzero();
            for (uint32_t r = 0; r < blk_rows; r += 2u) {
                uint32_t rr0 = r_base + r;
                uint32_t rr1 = rr0 + 1u;
                HVX_Vector a0 = hvx_q2g32_dot_row_mod32(
                    (const HVX_Vector *)(qs_all + (size_t)rr0 * q_stride),
                    sc_bytes, (size_t)rr0 * sc_row_bytes, n_hvx,
                    xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x3_v, v_03, v_zero, v_tail_mask
                );
                HVX_Vector a1 = hvx_q2g32_dot_row_mod32(
                    (const HVX_Vector *)(qs_all + (size_t)rr1 * q_stride),
                    sc_bytes, (size_t)rr1 * sc_row_bytes, n_hvx,
                    xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x3_v, v_03, v_zero, v_tail_mask
                );
                hvx_reduce2_qf32_store(a0, a1, &out[r + 0u], &out[r + 1u]);
            }
            return;
        }
        const HVX_Vector *xq0 = (const HVX_Vector *)g_ctx.x_q3[0];
        const HVX_Vector *xq1 = (const HVX_Vector *)g_ctx.x_q3[1];
        const HVX_Vector *xq2 = (const HVX_Vector *)g_ctx.x_q3[2];
        const HVX_Vector *xq3 = (const HVX_Vector *)g_ctx.x_q3[3];
        const HVX_Vector *x_sc_hf_v = (const HVX_Vector *)g_ctx.x_q3_sc_hf;
        const HVX_Vector *x_sum_x3_v = (const HVX_Vector *)g_ctx.x_q2_sum_x3;
        HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
        HVX_Vector v_zero = Q6_V_vzero();
        for (uint32_t r = 0; r < blk_rows; r++) {
            uint32_t rr = r_base + r;
            out[r] = hvx_q2g32_dot_row_safe(
                (const HVX_Vector *)(qs_all + (size_t)rr * q_stride),
                sc_all + (size_t)rr * n_groups,
                n_hvx, xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x3_v, v_03, v_zero, pad64
            );
        }
    }
}

__attribute__((noinline))
static void run_q2_gemv_glu_quant_slice(uint32_t tid) {
    const q2_gemv_glu_job_t *gj = &g_ctx.q2_glu_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = gj->rows;
    uint32_t cols = gj->cols;
    uint32_t is_g64 = gj->is_g64;
    uint32_t n_row_groups = rows >> 5;
    // Slice in units of 4 groups (128 rows) if rows%128==0, else 2 groups (64 rows).
    uint32_t unit_g = ((n_row_groups & 3u) == 0u) ? 4u : 2u;
    uint32_t n_units = n_row_groups / unit_g;
    uint32_t chunk_u = (n_units + nt - 1u) / nt;
    uint32_t g0 = (tid * chunk_u) * unit_g;
    uint32_t g1 = ((tid + 1u) * chunk_u) * unit_g;
    if (g0 >= n_row_groups) return;
    if (g1 > n_row_groups) g1 = n_row_groups;

    uint32_t q_stride = cols >> 2;
    uint32_t n_sc_cols = is_g64 ? (cols >> 6) : (cols >> 5);
    uint32_t sc_row_bytes = n_sc_cols << 1;
    uint32_t rem = (cols >> 9) & 3u;
    uint64_t *pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    HVX_Vector v_tail_mask = is_g64
        ? hvx_make_tail_mask_q2g64(rem)
        : ((rem > 0u) ? hvx_make_tail_mask_q3(rem, pad64) : Q6_V_vzero());

    uint32_t r_safe_limit = rows;
    uint32_t need_tail_guard = is_g64 ? ((cols & 4095u) != 0u) : (rem > 0u);
    if (need_tail_guard) {
        uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
        r_safe_limit = (rows > tail_safe) ? (rows - tail_safe) : 0u;
    }

    float g128[128] __attribute__((aligned(128)));
    float u128[128] __attribute__((aligned(128)));

    // Warmup L2 prefetch for first gate block
    {
        uint32_t first_rows = unit_g << 5;
        uint32_t r_first = g0 << 5;
        l2fetch_1d(gj->gate_qs + (size_t)r_first * q_stride, first_rows * q_stride);
        l2fetch_1d(gj->gate_sc + (size_t)r_first * n_sc_cols, first_rows * sc_row_bytes);
    }

    for (uint32_t g = g0; g < g1; g += unit_g) {
        uint32_t blk_rows = unit_g << 5;
        uint32_t r_base = g << 5;
        uint32_t fast_safe = (r_base + blk_rows <= r_safe_limit) ? 1u : 0u;

        l2fetch_1d(gj->up_qs + (size_t)r_base * q_stride, blk_rows * q_stride);
        l2fetch_1d(gj->up_sc + (size_t)r_base * n_sc_cols, blk_rows * sc_row_bytes);
        run_q2_gemv_subblock(is_g64, gj->gate_qs, gj->gate_sc, g128, r_base, blk_rows, cols, fast_safe, v_tail_mask, pad64);

        if (g + unit_g < g1) {
            uint32_t r_next = (g + unit_g) << 5;
            l2fetch_1d(gj->gate_qs + (size_t)r_next * q_stride, blk_rows * q_stride);
            l2fetch_1d(gj->gate_sc + (size_t)r_next * n_sc_cols, blk_rows * sc_row_bytes);
        }
        run_q2_gemv_subblock(is_g64, gj->up_qs, gj->up_sc, u128, r_base, blk_rows, cols, fast_safe, v_tail_mask, pad64);

        hvx_glu_fwht_quant_store_block(g128, u128, g, unit_g, gj->is_silu, gj->dst_dtype, gj->dst_had_log2, &gj->dst);
    }

    if (tid == 0) {
        hvx_glu_pad_dst_tail(n_row_groups, gj->dst_dtype, &gj->dst);
    }
}

// ============================================================================
// Batched Multi-Token Q2_G32 & Q2_G64 Prefill / Speculative GEMM (B = 1..32)
// Exact full-64-fold matching single-row hvx_q2g32_dot_row_* bit-for-bit!
// ============================================================================

static __attribute__((always_inline)) inline void hvx_q2g32_sb64_interleaved_1x4(
    HVX_Vector *a0, HVX_Vector *a1, HVX_Vector *a2, HVX_Vector *a3,
    const HVX_Vector * __restrict qv, HVX_Vector w_sc_hf,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    const HVX_Vector * __restrict xt3, const HVX_Vector * __restrict xs3, const HVX_Vector * __restrict xc3,
    uint32_t sum_idx, uint32_t sc_idx
) {
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector w0, w1, w2, w3;

    hvx_q2_unpack4(qv[0], v_03, &w0, &w1, &w2, &w3);
    HVX_Vector d0_0 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, xt0[0], xt0[1], xt0[2], xt0[3]);
    HVX_Vector d0_1 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, xt1[0], xt1[1], xt1[2], xt1[3]);
    HVX_Vector d0_2 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, xt2[0], xt2[1], xt2[2], xt2[3]);
    HVX_Vector d0_3 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, xt3[0], xt3[1], xt3[2], xt3[3]);

    hvx_q2_unpack4(qv[1], v_03, &w0, &w1, &w2, &w3);
    HVX_Vector dl_0 = hvx_deal_add_w(hvx_q2_dot16_unpacked(w0, w1, w2, w3, xt0[4], xt0[5], xt0[6], xt0[7]), d0_0);
    dl_0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl_0, dl_0), xs0[sum_idx + 0u]);
    HVX_Vector dl_1 = hvx_deal_add_w(hvx_q2_dot16_unpacked(w0, w1, w2, w3, xt1[4], xt1[5], xt1[6], xt1[7]), d0_1);
    dl_1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl_1, dl_1), xs1[sum_idx + 0u]);
    HVX_Vector dl_2 = hvx_deal_add_w(hvx_q2_dot16_unpacked(w0, w1, w2, w3, xt2[4], xt2[5], xt2[6], xt2[7]), d0_2);
    dl_2 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl_2, dl_2), xs2[sum_idx + 0u]);
    HVX_Vector dl_3 = hvx_deal_add_w(hvx_q2_dot16_unpacked(w0, w1, w2, w3, xt3[4], xt3[5], xt3[6], xt3[7]), d0_3);
    dl_3 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl_3, dl_3), xs3[sum_idx + 0u]);

    hvx_q2_unpack4(qv[2], v_03, &w0, &w1, &w2, &w3);
    HVX_Vector d2_0 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, xt0[8], xt0[9], xt0[10], xt0[11]);
    HVX_Vector d2_1 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, xt1[8], xt1[9], xt1[10], xt1[11]);
    HVX_Vector d2_2 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, xt2[8], xt2[9], xt2[10], xt2[11]);
    HVX_Vector d2_3 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, xt3[8], xt3[9], xt3[10], xt3[11]);

    hvx_q2_unpack4(qv[3], v_03, &w0, &w1, &w2, &w3);
    #define Q2_SB64_FOLD(XT, XS, XC, DL, D2, ACC) do { \
        HVX_Vector _dh = hvx_deal_add_w(hvx_q2_dot16_unpacked(w0, w1, w2, w3, (XT)[12], (XT)[13], (XT)[14], (XT)[15]), (D2)); \
        _dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(_dh, _dh), (XS)[sum_idx + 1u]); \
        *(ACC) = hvx_q3_fold64(*(ACC), (DL), _dh, w_sc_hf, (XC)[sc_idx]); \
    } while (0)
    Q2_SB64_FOLD(xt0, xs0, xc0, dl_0, d2_0, a0);
    Q2_SB64_FOLD(xt1, xs1, xc1, dl_1, d2_1, a1);
    Q2_SB64_FOLD(xt2, xs2, xc2, dl_2, d2_2, a2);
    Q2_SB64_FOLD(xt3, xs3, xc3, dl_3, d2_3, a3);
    #undef Q2_SB64_FOLD
}

static __attribute__((always_inline)) inline void hvx_q2g32_tail_interleaved_1x4(
    HVX_Vector *a0, HVX_Vector *a1, HVX_Vector *a2, HVX_Vector *a3,
    const HVX_Vector * __restrict qv, uint32_t rem, HVX_Vector w_sc_hf,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    const HVX_Vector * __restrict xt3, const HVX_Vector * __restrict xs3, const HVX_Vector * __restrict xc3,
    uint32_t sum_idx, uint32_t sc_idx
) {
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03), v_zero = Q6_V_vzero();
    HVX_Vector w0, w1, w2, w3;
    hvx_q2_unpack4(qv[0], v_03, &w0, &w1, &w2, &w3);
    HVX_Vector d0_0 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, xt0[0], xt0[1], xt0[2], xt0[3]);
    HVX_Vector d0_1 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, xt1[0], xt1[1], xt1[2], xt1[3]);
    HVX_Vector d0_2 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, xt2[0], xt2[1], xt2[2], xt2[3]);
    HVX_Vector d0_3 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, xt3[0], xt3[1], xt3[2], xt3[3]);
    HVX_Vector d1_0 = v_zero, d1_1 = v_zero, d1_2 = v_zero, d1_3 = v_zero;
    if (rem >= 2u) {
        hvx_q2_unpack4(qv[1], v_03, &w0, &w1, &w2, &w3);
        d1_0 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, xt0[4], xt0[5], xt0[6], xt0[7]);
        d1_1 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, xt1[4], xt1[5], xt1[6], xt1[7]);
        d1_2 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, xt2[4], xt2[5], xt2[6], xt2[7]);
        d1_3 = hvx_q2_dot16_unpacked(w0, w1, w2, w3, xt3[4], xt3[5], xt3[6], xt3[7]);
    }
    HVX_Vector dl_0 = hvx_deal_add_w(d1_0, d0_0); dl_0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl_0, dl_0), xs0[sum_idx + 0u]);
    HVX_Vector dl_1 = hvx_deal_add_w(d1_1, d0_1); dl_1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl_1, dl_1), xs1[sum_idx + 0u]);
    HVX_Vector dl_2 = hvx_deal_add_w(d1_2, d0_2); dl_2 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl_2, dl_2), xs2[sum_idx + 0u]);
    HVX_Vector dl_3 = hvx_deal_add_w(d1_3, d0_3); dl_3 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl_3, dl_3), xs3[sum_idx + 0u]);

    HVX_Vector dh_0 = v_zero, dh_1 = v_zero, dh_2 = v_zero, dh_3 = v_zero;
    if (rem >= 3u) {
        hvx_q2_unpack4(qv[2], v_03, &w0, &w1, &w2, &w3);
        dh_0 = hvx_deal_add_w(v_zero, hvx_q2_dot16_unpacked(w0, w1, w2, w3, xt0[8], xt0[9], xt0[10], xt0[11]));
        dh_0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh_0, dh_0), xs0[sum_idx + 1u]);
        dh_1 = hvx_deal_add_w(v_zero, hvx_q2_dot16_unpacked(w0, w1, w2, w3, xt1[8], xt1[9], xt1[10], xt1[11]));
        dh_1 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh_1, dh_1), xs1[sum_idx + 1u]);
        dh_2 = hvx_deal_add_w(v_zero, hvx_q2_dot16_unpacked(w0, w1, w2, w3, xt2[8], xt2[9], xt2[10], xt2[11]));
        dh_2 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh_2, dh_2), xs2[sum_idx + 1u]);
        dh_3 = hvx_deal_add_w(v_zero, hvx_q2_dot16_unpacked(w0, w1, w2, w3, xt3[8], xt3[9], xt3[10], xt3[11]));
        dh_3 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh_3, dh_3), xs3[sum_idx + 1u]);
    }
    *a0 = hvx_q3_fold64(*a0, dl_0, dh_0, w_sc_hf, xc0[sc_idx]);
    *a1 = hvx_q3_fold64(*a1, dl_1, dh_1, w_sc_hf, xc1[sc_idx]);
    *a2 = hvx_q3_fold64(*a2, dl_2, dh_2, w_sc_hf, xc2[sc_idx]);
    *a3 = hvx_q3_fold64(*a3, dl_3, dh_3, w_sc_hf, xc3[sc_idx]);
}

__attribute__((noinline))
static void run_q2g32_gemm_batch_slice(uint32_t tid) {
    const q4_gemm_batch_job_t *jb = &g_ctx.gemm_b_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = jb->rows;
    uint32_t cols = jb->cols;
    uint32_t batch = jb->batch;
    uint32_t chunk = (rows + nt - 1u) / nt;
    uint32_t r0 = tid * chunk;
    uint32_t r1 = r0 + chunk;
    if (r0 >= rows) return;
    if (r1 > rows) r1 = rows;

    uint32_t q_stride = cols >> 2;
    uint32_t n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1;
    uint32_t n_hvx = cols >> 9;
    uint32_t n_sb = n_hvx >> 2;
    uint32_t rem = n_hvx & 3u;
    const int8_t *xb_base = g_ctx.xb_q3_vtcm;
    const uint8_t *sc_bytes = (const uint8_t *)jb->sc_all;
    uint64_t *pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_tail_mask = (rem > 0u) ? hvx_make_tail_mask_q3(rem, pad64) : Q6_V_vsplat_R(-1);

    uint32_t r1_fast = r1;
    if (rem > 0u && r1_fast == rows) {
        uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
        uint32_t limit = (rows > tail_safe) ? (rows - tail_safe) : 0u;
        if (r1_fast > limit) r1_fast = (limit > r0) ? limit : r0;
    }

    uint32_t pf_rows = (q_stride <= 1024u) ? 8u : 4u;
    if (r0 < r1) {
        uint32_t warm = (r1 - r0) < pf_rows ? (r1 - r0) : pf_rows;
        l2fetch_1d(jb->qs_all + (size_t)r0 * q_stride, warm * q_stride);
        l2fetch_1d(sc_bytes   + (size_t)r0 * sc_row_bytes, warm * sc_row_bytes);
    }

    for (uint32_t r = r0; r < r1; r++) {
        if (((r - r0) & (pf_rows - 1u)) == 0u && r + pf_rows < r1) {
            uint32_t pf = (r1 - (r + pf_rows)) < pf_rows ? (r1 - (r + pf_rows)) : pf_rows;
            l2fetch_1d(jb->qs_all + (size_t)(r + pf_rows) * q_stride, pf * q_stride);
            l2fetch_1d(sc_bytes   + (size_t)(r + pf_rows) * sc_row_bytes, pf * sc_row_bytes);
        }
        const HVX_Vector *qv = (const HVX_Vector *)(jb->qs_all + (size_t)r * q_stride);
        const uint16_t *sc_row = jb->sc_all + (size_t)r * n_groups;
        size_t sc_off = (size_t)r * sc_row_bytes;
        uint32_t is_fast = (r < r1_fast) ? 1u : 0u;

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
            const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_q2_sum_x3[t0];
            const HVX_Vector *xc0 = (const HVX_Vector *)g_xb_q3_sc[t0];
            const HVX_Vector *xs1 = (const HVX_Vector *)g_xb_q2_sum_x3[i1];
            const HVX_Vector *xc1 = (const HVX_Vector *)g_xb_q3_sc[i1];
            const HVX_Vector *xs2 = (const HVX_Vector *)g_xb_q2_sum_x3[i2];
            const HVX_Vector *xc2 = (const HVX_Vector *)g_xb_q3_sc[i2];
            const HVX_Vector *xs3 = (const HVX_Vector *)g_xb_q2_sum_x3[i3];
            const HVX_Vector *xc3 = (const HVX_Vector *)g_xb_q3_sc[i3];

            HVX_Vector a0 = v_zero, a1 = v_zero, a2 = v_zero, a3 = v_zero;
            for (uint32_t sb = 0; sb < n_sb; sb++) {
                uint32_t b = sb << 2, h = sb << 1, xb = b << 2;
                HVX_Vector w_sc = (rem == 0u)
                    ? ((const HVX_Vector *)sc_row)[sb]
                    : hvx_load_sc_mod32(sc_bytes, sc_off + ((size_t)sb << 7));
                hvx_q2g32_sb64_interleaved_1x4(
                    &a0, &a1, &a2, &a3, qv + b, w_sc,
                    xt0 + xb, xs0, xc0, xt1 + xb, xs1, xc1, xt2 + xb, xs2, xc2, xt3 + xb, xs3, xc3,
                    h, sb
                );
            }
            if (rem > 0u) {
                uint32_t b = n_sb << 2, h = n_sb << 1, xb = b << 2;
                HVX_Vector w_sc;
                if (is_fast) {
                    w_sc = Q6_V_vand_VV(hvx_load_sc_mod32(sc_bytes, sc_off + ((size_t)n_sb << 7)), v_tail_mask);
                } else {
                    *(HVX_Vector *)pad64 = v_zero;
                    const uint64_t *s64 = (const uint64_t *)(sc_row + (n_sb << 6));
                    pad64[0] = s64[0]; pad64[1] = s64[1]; pad64[2] = s64[2]; pad64[3] = s64[3];
                    if (rem >= 2u) { pad64[4] = s64[4]; pad64[5] = s64[5]; pad64[6] = s64[6]; pad64[7] = s64[7]; }
                    if (rem >= 3u) { pad64[8] = s64[8]; pad64[9] = s64[9]; pad64[10] = s64[10]; pad64[11] = s64[11]; }
                    w_sc = *(const HVX_Vector *)pad64;
                }
                hvx_q2g32_tail_interleaved_1x4(
                    &a0, &a1, &a2, &a3, qv + b, rem, w_sc,
                    xt0 + xb, xs0, xc0, xt1 + xb, xs1, xc1, xt2 + xb, xs2, xc2, xt3 + xb, xs3, xc3,
                    h, n_sb
                );
            }
            hvx_reduce4_qf32_store_rem(a0, a1, a2, a3, jb->out, rows, t0, r, rem_t);
        }
        if (t0 < batch) {
            const HVX_Vector *xt = (const HVX_Vector *)(xb_base + (size_t)t0 * XB_Q3_STRIDE_BYTES);
            const HVX_Vector *xs = (const HVX_Vector *)g_xb_q2_sum_x3[t0];
            const HVX_Vector *xc = (const HVX_Vector *)g_xb_q3_sc[t0];
            HVX_Vector acc = v_zero;
            for (uint32_t sb = 0; sb < n_sb; sb++) {
                uint32_t b = sb << 2, h = sb << 1, xb = b << 2;
                HVX_Vector d0 = hvx_q2_dot16(qv[b + 0u], xt[xb + 0u], xt[xb + 1u], xt[xb + 2u], xt[xb + 3u], v_03);
                HVX_Vector d1 = hvx_q2_dot16(qv[b + 1u], xt[xb + 4u], xt[xb + 5u], xt[xb + 6u], xt[xb + 7u], v_03);
                HVX_Vector dl = hvx_deal_add_w(d1, d0);
                dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs[h + 0u]);
                HVX_Vector d2 = hvx_q2_dot16(qv[b + 2u], xt[xb + 8u],  xt[xb + 9u],  xt[xb + 10u], xt[xb + 11u], v_03);
                HVX_Vector d3 = hvx_q2_dot16(qv[b + 3u], xt[xb + 12u], xt[xb + 13u], xt[xb + 14u], xt[xb + 15u], v_03);
                HVX_Vector dh = hvx_deal_add_w(d3, d2);
                dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs[h + 1u]);
                HVX_Vector w_sc = (rem == 0u)
                    ? ((const HVX_Vector *)sc_row)[sb]
                    : hvx_load_sc_mod32(sc_bytes, sc_off + ((size_t)sb << 7));
                acc = hvx_q3_fold64(acc, dl, dh, w_sc, xc[sb]);
            }
            if (rem > 0u) {
                uint32_t b = n_sb << 2, h = n_sb << 1, xb = b << 2;
                HVX_Vector d0 = hvx_q2_dot16(qv[b + 0u], xt[xb + 0u], xt[xb + 1u], xt[xb + 2u], xt[xb + 3u], v_03);
                HVX_Vector d1 = (rem >= 2u) ? hvx_q2_dot16(qv[b + 1u], xt[xb + 4u], xt[xb + 5u], xt[xb + 6u], xt[xb + 7u], v_03) : v_zero;
                HVX_Vector dl = hvx_deal_add_w(d1, d0);
                dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs[h + 0u]);
                HVX_Vector dh = v_zero;
                if (rem >= 3u) {
                    HVX_Vector d2 = hvx_q2_dot16(qv[b + 2u], xt[xb + 8u], xt[xb + 9u], xt[xb + 10u], xt[xb + 11u], v_03);
                    dh = hvx_deal_add_w(v_zero, d2);
                    dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs[h + 1u]);
                }
                HVX_Vector w_sc;
                if (is_fast) {
                    w_sc = Q6_V_vand_VV(hvx_load_sc_mod32(sc_bytes, sc_off + ((size_t)n_sb << 7)), v_tail_mask);
                } else {
                    *(HVX_Vector *)pad64 = v_zero;
                    const uint64_t *s64 = (const uint64_t *)(sc_row + (n_sb << 6));
                    pad64[0] = s64[0]; pad64[1] = s64[1]; pad64[2] = s64[2]; pad64[3] = s64[3];
                    if (rem >= 2u) { pad64[4] = s64[4]; pad64[5] = s64[5]; pad64[6] = s64[6]; pad64[7] = s64[7]; }
                    if (rem >= 3u) { pad64[8] = s64[8]; pad64[9] = s64[9]; pad64[10] = s64[10]; pad64[11] = s64[11]; }
                    w_sc = *(const HVX_Vector *)pad64;
                }
                acc = hvx_q3_fold64(acc, dl, dh, w_sc, xc[n_sb]);
            }
            jb->out[(size_t)t0 * rows + r] = hvx_reduce_qf32_scalar(acc);
        }
    }
}

// Batched Q2_G64 1x4 superblock (4 qs vectors = 32 groups of 64 = 2048 weights) across 4 tokens!
static __attribute__((always_inline)) inline void hvx_q2g64_sb32_1x4(
    HVX_Vector *a0, HVX_Vector *a1, HVX_Vector *a2, HVX_Vector *a3,
    HVX_Vector p0, HVX_Vector p1, HVX_Vector p2, HVX_Vector p3,
    HVX_Vector w_sc_dup,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xe0, const HVX_Vector * __restrict xo0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xe1, const HVX_Vector * __restrict xo1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xe2, const HVX_Vector * __restrict xo2, const HVX_Vector * __restrict xc2,
    const HVX_Vector * __restrict xt3, const HVX_Vector * __restrict xe3, const HVX_Vector * __restrict xo3, const HVX_Vector * __restrict xc3,
    uint32_t sb_idx
) {
    HVX_Vector w0, w1, w2, w3;
    HVX_Vector dl0, dh0, dl1, dh1, dl2, dh2, dl3, dh3;
    HVX_Vector e01_0, o01_0, e01_1, o01_1, e01_2, o01_2, e01_3, o01_3;

    // p0
    hvx_q2_unpack4(p0, Q6_Vb_vsplat_R(0x03), &w0, &w1, &w2, &w3);
    hvx_q2g64_dot8_unpacked(w0, w1, w2, w3, xt0[0], xt0[1], xt0[2], xt0[3], &dl0, &dh0);
    hvx_q2g64_dot8_unpacked(w0, w1, w2, w3, xt1[0], xt1[1], xt1[2], xt1[3], &dl1, &dh1);
    hvx_q2g64_dot8_unpacked(w0, w1, w2, w3, xt2[0], xt2[1], xt2[2], xt2[3], &dl2, &dh2);
    hvx_q2g64_dot8_unpacked(w0, w1, w2, w3, xt3[0], xt3[1], xt3[2], xt3[3], &dl3, &dh3);

    // p1 -> combine into e01_*, o01_*
    hvx_q2_unpack4(p1, Q6_Vb_vsplat_R(0x03), &w0, &w1, &w2, &w3);
    {
        HVX_Vector tl, th;
        hvx_q2g64_dot8_unpacked(w0, w1, w2, w3, xt0[4], xt0[5], xt0[6], xt0[7], &tl, &th);
        e01_0 = hvx_deal_add_w(tl, dl0); o01_0 = hvx_deal_add_w(th, dh0);
        hvx_q2g64_dot8_unpacked(w0, w1, w2, w3, xt1[4], xt1[5], xt1[6], xt1[7], &tl, &th);
        e01_1 = hvx_deal_add_w(tl, dl1); o01_1 = hvx_deal_add_w(th, dh1);
        hvx_q2g64_dot8_unpacked(w0, w1, w2, w3, xt2[4], xt2[5], xt2[6], xt2[7], &tl, &th);
        e01_2 = hvx_deal_add_w(tl, dl2); o01_2 = hvx_deal_add_w(th, dh2);
        hvx_q2g64_dot8_unpacked(w0, w1, w2, w3, xt3[4], xt3[5], xt3[6], xt3[7], &tl, &th);
        e01_3 = hvx_deal_add_w(tl, dl3); o01_3 = hvx_deal_add_w(th, dh3);
    }

    // p2
    hvx_q2_unpack4(p2, Q6_Vb_vsplat_R(0x03), &w0, &w1, &w2, &w3);
    hvx_q2g64_dot8_unpacked(w0, w1, w2, w3, xt0[8], xt0[9], xt0[10], xt0[11], &dl0, &dh0);
    hvx_q2g64_dot8_unpacked(w0, w1, w2, w3, xt1[8], xt1[9], xt1[10], xt1[11], &dl1, &dh1);
    hvx_q2g64_dot8_unpacked(w0, w1, w2, w3, xt2[8], xt2[9], xt2[10], xt2[11], &dl2, &dh2);
    hvx_q2g64_dot8_unpacked(w0, w1, w2, w3, xt3[8], xt3[9], xt3[10], xt3[11], &dl3, &dh3);

    // p3 -> combine & fold all 4 tokens!
    hvx_q2_unpack4(p3, Q6_Vb_vsplat_R(0x03), &w0, &w1, &w2, &w3);
    #define Q2G64_FOLD_TOK(XT, XE, XO, XC, DL2, DH2, E01, O01, ACC) do { \
        HVX_Vector _tl, _th; \
        hvx_q2g64_dot8_unpacked(w0, w1, w2, w3, (XT)[12], (XT)[13], (XT)[14], (XT)[15], &_tl, &_th); \
        HVX_Vector _e23 = hvx_deal_add_w(_tl, (DL2)); \
        HVX_Vector _o23 = hvx_deal_add_w(_th, (DH2)); \
        HVX_Vector _de = hvx_deal_add_w(_e23, (E01)); \
        HVX_Vector _do = hvx_deal_add_w(_o23, (O01)); \
        _de = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(_de, _de), (XE)[sb_idx]); \
        _do = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(_do, _do), (XO)[sb_idx]); \
        *(ACC) = hvx_q2g64_fold32(*(ACC), _de, _do, w_sc_dup, (XC)[sb_idx]); \
    } while (0)

    Q2G64_FOLD_TOK(xt0, xe0, xo0, xc0, dl0, dh0, e01_0, o01_0, a0);
    Q2G64_FOLD_TOK(xt1, xe1, xo1, xc1, dl1, dh1, e01_1, o01_1, a1);
    Q2G64_FOLD_TOK(xt2, xe2, xo2, xc2, dl2, dh2, e01_2, o01_2, a2);
    Q2G64_FOLD_TOK(xt3, xe3, xo3, xc3, dl3, dh3, e01_3, o01_3, a3);
    #undef Q2G64_FOLD_TOK
}

// Batched Q2_G64 1x4 tail (rem = 1, 2, or 3 qs vectors) across 4 tokens!
static __attribute__((always_inline)) inline void hvx_q2g64_tail_1x4(
    HVX_Vector *a0, HVX_Vector *a1, HVX_Vector *a2, HVX_Vector *a3,
    const HVX_Vector * __restrict qv_tail, uint32_t rem,
    HVX_Vector w_sc_dup,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xe0, const HVX_Vector * __restrict xo0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xe1, const HVX_Vector * __restrict xo1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xe2, const HVX_Vector * __restrict xo2, const HVX_Vector * __restrict xc2,
    const HVX_Vector * __restrict xt3, const HVX_Vector * __restrict xe3, const HVX_Vector * __restrict xo3, const HVX_Vector * __restrict xc3,
    uint32_t sb_idx
) {
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector w0, w1, w2, w3;
    HVX_Vector dl0, dh0, dl1, dh1, dl2, dh2, dl3, dh3;
    HVX_Vector e01_0, o01_0, e01_1, o01_1, e01_2, o01_2, e01_3, o01_3;

    hvx_q2_unpack4(qv_tail[0], Q6_Vb_vsplat_R(0x03), &w0, &w1, &w2, &w3);
    hvx_q2g64_dot8_unpacked(w0, w1, w2, w3, xt0[0], xt0[1], xt0[2], xt0[3], &dl0, &dh0);
    hvx_q2g64_dot8_unpacked(w0, w1, w2, w3, xt1[0], xt1[1], xt1[2], xt1[3], &dl1, &dh1);
    hvx_q2g64_dot8_unpacked(w0, w1, w2, w3, xt2[0], xt2[1], xt2[2], xt2[3], &dl2, &dh2);
    hvx_q2g64_dot8_unpacked(w0, w1, w2, w3, xt3[0], xt3[1], xt3[2], xt3[3], &dl3, &dh3);

    if (rem >= 2u) {
        hvx_q2_unpack4(qv_tail[1], Q6_Vb_vsplat_R(0x03), &w0, &w1, &w2, &w3);
        HVX_Vector tl, th;
        hvx_q2g64_dot8_unpacked(w0, w1, w2, w3, xt0[4], xt0[5], xt0[6], xt0[7], &tl, &th);
        e01_0 = hvx_deal_add_w(tl, dl0); o01_0 = hvx_deal_add_w(th, dh0);
        hvx_q2g64_dot8_unpacked(w0, w1, w2, w3, xt1[4], xt1[5], xt1[6], xt1[7], &tl, &th);
        e01_1 = hvx_deal_add_w(tl, dl1); o01_1 = hvx_deal_add_w(th, dh1);
        hvx_q2g64_dot8_unpacked(w0, w1, w2, w3, xt2[4], xt2[5], xt2[6], xt2[7], &tl, &th);
        e01_2 = hvx_deal_add_w(tl, dl2); o01_2 = hvx_deal_add_w(th, dh2);
        hvx_q2g64_dot8_unpacked(w0, w1, w2, w3, xt3[4], xt3[5], xt3[6], xt3[7], &tl, &th);
        e01_3 = hvx_deal_add_w(tl, dl3); o01_3 = hvx_deal_add_w(th, dh3);
    } else {
        e01_0 = hvx_deal_add_w(v_zero, dl0); o01_0 = hvx_deal_add_w(v_zero, dh0);
        e01_1 = hvx_deal_add_w(v_zero, dl1); o01_1 = hvx_deal_add_w(v_zero, dh1);
        e01_2 = hvx_deal_add_w(v_zero, dl2); o01_2 = hvx_deal_add_w(v_zero, dh2);
        e01_3 = hvx_deal_add_w(v_zero, dl3); o01_3 = hvx_deal_add_w(v_zero, dh3);
    }

    if (rem >= 3u) {
        hvx_q2_unpack4(qv_tail[2], Q6_Vb_vsplat_R(0x03), &w0, &w1, &w2, &w3);
        #define Q2G64_FOLD_TAIL3(XT, XE, XO, XC, E01, O01, ACC) do { \
            HVX_Vector _tl, _th; \
            hvx_q2g64_dot8_unpacked(w0, w1, w2, w3, (XT)[8], (XT)[9], (XT)[10], (XT)[11], &_tl, &_th); \
            HVX_Vector _e23 = hvx_deal_add_w(v_zero, _tl); \
            HVX_Vector _o23 = hvx_deal_add_w(v_zero, _th); \
            HVX_Vector _de = hvx_deal_add_w(_e23, (E01)); \
            HVX_Vector _do = hvx_deal_add_w(_o23, (O01)); \
            _de = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(_de, _de), (XE)[sb_idx]); \
            _do = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(_do, _do), (XO)[sb_idx]); \
            *(ACC) = hvx_q2g64_fold32(*(ACC), _de, _do, w_sc_dup, (XC)[sb_idx]); \
        } while (0)
        Q2G64_FOLD_TAIL3(xt0, xe0, xo0, xc0, e01_0, o01_0, a0);
        Q2G64_FOLD_TAIL3(xt1, xe1, xo1, xc1, e01_1, o01_1, a1);
        Q2G64_FOLD_TAIL3(xt2, xe2, xo2, xc2, e01_2, o01_2, a2);
        Q2G64_FOLD_TAIL3(xt3, xe3, xo3, xc3, e01_3, o01_3, a3);
        #undef Q2G64_FOLD_TAIL3
    } else {
        #define Q2G64_FOLD_TAIL12(XE, XO, XC, E01, O01, ACC) do { \
            HVX_Vector _de = hvx_deal_add_w(v_zero, (E01)); \
            HVX_Vector _do = hvx_deal_add_w(v_zero, (O01)); \
            _de = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(_de, _de), (XE)[sb_idx]); \
            _do = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(_do, _do), (XO)[sb_idx]); \
            *(ACC) = hvx_q2g64_fold32(*(ACC), _de, _do, w_sc_dup, (XC)[sb_idx]); \
        } while (0)
        Q2G64_FOLD_TAIL12(xe0, xo0, xc0, e01_0, o01_0, a0);
        Q2G64_FOLD_TAIL12(xe1, xo1, xc1, e01_1, o01_1, a1);
        Q2G64_FOLD_TAIL12(xe2, xo2, xc2, e01_2, o01_2, a2);
        Q2G64_FOLD_TAIL12(xe3, xo3, xc3, e01_3, o01_3, a3);
        #undef Q2G64_FOLD_TAIL12
    }
}

__attribute__((noinline))
static void run_q2g64_gemm_batch_slice(uint32_t tid) {
    const q4_gemm_batch_job_t *jb = &g_ctx.gemm_b_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = jb->rows;
    uint32_t cols = jb->cols;
    uint32_t batch = jb->batch;
    uint32_t chunk = (rows + nt - 1u) / nt;
    uint32_t r0 = tid * chunk;
    uint32_t r1 = r0 + chunk;
    if (r0 >= rows) return;
    if (r1 > rows) r1 = rows;

    uint32_t q_stride = cols >> 2;
    uint32_t n_w_groups = cols >> 6;
    uint32_t sc_row_bytes = n_w_groups << 1;
    uint32_t n_hvx = cols >> 9;
    uint32_t n_sb = n_hvx >> 2;
    uint32_t rem = n_hvx & 3u;
    uint32_t is_al4096 = ((cols & 4095u) == 0u);
    const int8_t *xb_base = g_ctx.xb_q2g64_vtcm;
    const uint8_t *sc_bytes = (const uint8_t *)jb->sc_all;
    uint64_t *pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_tail_mask = hvx_make_tail_mask_q2g64(rem);

    uint32_t r1_fast = r1;
    if (!is_al4096 && r1_fast == rows) {
        uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
        uint32_t limit = (rows > tail_safe) ? (rows - tail_safe) : 0u;
        if (r1_fast > limit) r1_fast = (limit > r0) ? limit : r0;
    }

    uint32_t pf_rows = (q_stride <= 1024u) ? 8u : 4u;
    if (r0 < r1) {
        uint32_t warm = (r1 - r0) < pf_rows ? (r1 - r0) : pf_rows;
        l2fetch_1d(jb->qs_all + (size_t)r0 * q_stride, warm * q_stride);
        l2fetch_1d(sc_bytes   + (size_t)r0 * sc_row_bytes, warm * sc_row_bytes);
    }

    for (uint32_t r = r0; r < r1; r++) {
        if (((r - r0) & (pf_rows - 1u)) == 0u && r + pf_rows < r1) {
            uint32_t pf = (r1 - (r + pf_rows)) < pf_rows ? (r1 - (r + pf_rows)) : pf_rows;
            l2fetch_1d(jb->qs_all + (size_t)(r + pf_rows) * q_stride, pf * q_stride);
            l2fetch_1d(sc_bytes   + (size_t)(r + pf_rows) * sc_row_bytes, pf * sc_row_bytes);
        }
        const HVX_Vector *qv = (const HVX_Vector *)(jb->qs_all + (size_t)r * q_stride);
        const uint16_t *sc_row = jb->sc_all + (size_t)r * n_w_groups;
        size_t sc_off = (size_t)r * sc_row_bytes;
        uint32_t is_fast = (r < r1_fast) ? 1u : 0u;

        uint32_t t0 = 0u;
        for (; t0 + 2u <= batch; t0 += 4u) {
            uint32_t rem_t = batch - t0;
            uint32_t i1 = t0 + 1u;
            uint32_t i2 = (rem_t >= 3u) ? (t0 + 2u) : t0;
            uint32_t i3 = (rem_t >= 4u) ? (t0 + 3u) : t0;
            const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)t0 * XB_Q2G64_STRIDE_BYTES);
            const HVX_Vector *xt1 = (const HVX_Vector *)(xb_base + (size_t)i1 * XB_Q2G64_STRIDE_BYTES);
            const HVX_Vector *xt2 = (const HVX_Vector *)(xb_base + (size_t)i2 * XB_Q2G64_STRIDE_BYTES);
            const HVX_Vector *xt3 = (const HVX_Vector *)(xb_base + (size_t)i3 * XB_Q2G64_STRIDE_BYTES);
            const HVX_Vector *xe0 = (const HVX_Vector *)g_xb_q2g64_sum_even_x3[t0];
            const HVX_Vector *xo0 = (const HVX_Vector *)g_xb_q2g64_sum_odd_x3[t0];
            const HVX_Vector *xc0 = (const HVX_Vector *)g_xb_q2g64_sc[t0];
            const HVX_Vector *xe1 = (const HVX_Vector *)g_xb_q2g64_sum_even_x3[i1];
            const HVX_Vector *xo1 = (const HVX_Vector *)g_xb_q2g64_sum_odd_x3[i1];
            const HVX_Vector *xc1 = (const HVX_Vector *)g_xb_q2g64_sc[i1];
            const HVX_Vector *xe2 = (const HVX_Vector *)g_xb_q2g64_sum_even_x3[i2];
            const HVX_Vector *xo2 = (const HVX_Vector *)g_xb_q2g64_sum_odd_x3[i2];
            const HVX_Vector *xc2 = (const HVX_Vector *)g_xb_q2g64_sc[i2];
            const HVX_Vector *xe3 = (const HVX_Vector *)g_xb_q2g64_sum_even_x3[i3];
            const HVX_Vector *xo3 = (const HVX_Vector *)g_xb_q2g64_sum_odd_x3[i3];
            const HVX_Vector *xc3 = (const HVX_Vector *)g_xb_q2g64_sc[i3];

            HVX_Vector a0 = v_zero, a1 = v_zero, a2 = v_zero, a3 = v_zero;
            uint32_t sb = 0u;
            for (; sb + 1u < n_sb; sb += 2u) {
                HVX_Vector w_sc64;
                if (is_al4096) {
                    w_sc64 = ((const HVX_Vector *)sc_row)[sb >> 1];
                } else if (is_fast) {
                    w_sc64 = hvx_load_sc_mod16(sc_bytes, sc_off + ((size_t)sb << 6));
                } else {
                    const uint64_t *s64 = (const uint64_t *)(sc_row + (sb << 5));
                    for (uint32_t k = 0; k < 16u; k++) pad64[k] = s64[k];
                    w_sc64 = *(const HVX_Vector *)pad64;
                }
                HVX_VectorPair wp = Q6_W_vshuff_VVR(w_sc64, w_sc64, -2);
                uint32_t b0 = sb << 2, xb0 = b0 << 2;
                hvx_q2g64_sb32_1x4(
                    &a0, &a1, &a2, &a3,
                    qv[b0 + 0u], qv[b0 + 1u], qv[b0 + 2u], qv[b0 + 3u], Q6_V_lo_W(wp),
                    xt0 + xb0, xe0, xo0, xc0, xt1 + xb0, xe1, xo1, xc1,
                    xt2 + xb0, xe2, xo2, xc2, xt3 + xb0, xe3, xo3, xc3, sb
                );
                uint32_t b1 = (sb + 1u) << 2, xb1 = b1 << 2;
                hvx_q2g64_sb32_1x4(
                    &a0, &a1, &a2, &a3,
                    qv[b1 + 0u], qv[b1 + 1u], qv[b1 + 2u], qv[b1 + 3u], Q6_V_hi_W(wp),
                    xt0 + xb1, xe0, xo0, xc0, xt1 + xb1, xe1, xo1, xc1,
                    xt2 + xb1, xe2, xo2, xc2, xt3 + xb1, xe3, xo3, xc3, sb + 1u
                );
            }
            if (sb < n_sb) {
                HVX_Vector w_sc;
                if (is_fast) {
                    w_sc = hvx_load_sc_mod16(sc_bytes, sc_off + ((size_t)sb << 6));
                } else {
                    *(HVX_Vector *)pad64 = v_zero;
                    const uint64_t *s64 = (const uint64_t *)(sc_row + (sb << 5));
                    pad64[0] = s64[0]; pad64[1] = s64[1]; pad64[2] = s64[2]; pad64[3] = s64[3];
                    pad64[4] = s64[4]; pad64[5] = s64[5]; pad64[6] = s64[6]; pad64[7] = s64[7];
                    w_sc = *(const HVX_Vector *)pad64;
                }
                HVX_Vector w_sc_dup = Q6_V_lo_W(Q6_W_vshuff_VVR(w_sc, w_sc, -2));
                uint32_t b0 = sb << 2, xb0 = b0 << 2;
                hvx_q2g64_sb32_1x4(
                    &a0, &a1, &a2, &a3,
                    qv[b0 + 0u], qv[b0 + 1u], qv[b0 + 2u], qv[b0 + 3u], w_sc_dup,
                    xt0 + xb0, xe0, xo0, xc0, xt1 + xb0, xe1, xo1, xc1,
                    xt2 + xb0, xe2, xo2, xc2, xt3 + xb0, xe3, xo3, xc3, sb
                );
            }
            if (rem > 0u) {
                HVX_Vector w_sc;
                if (is_fast) {
                    w_sc = Q6_V_vand_VV(hvx_load_sc_mod16(sc_bytes, sc_off + ((size_t)n_sb << 6)), v_tail_mask);
                } else {
                    *(HVX_Vector *)pad64 = v_zero;
                    const uint64_t *s64 = (const uint64_t *)(sc_row + (n_sb << 5));
                    pad64[0] = s64[0]; pad64[1] = s64[1];
                    if (rem >= 2u) { pad64[2] = s64[2]; pad64[3] = s64[3]; }
                    if (rem >= 3u) { pad64[4] = s64[4]; pad64[5] = s64[5]; }
                    w_sc = *(const HVX_Vector *)pad64;
                }
                HVX_Vector w_sc_dup = Q6_V_lo_W(Q6_W_vshuff_VVR(w_sc, w_sc, -2));
                uint32_t b = n_sb << 2, xb = b << 2;
                hvx_q2g64_tail_1x4(
                    &a0, &a1, &a2, &a3, qv + b, rem, w_sc_dup,
                    xt0 + xb, xe0, xo0, xc0, xt1 + xb, xe1, xo1, xc1,
                    xt2 + xb, xe2, xo2, xc2, xt3 + xb, xe3, xo3, xc3, n_sb
                );
            }
            hvx_reduce4_qf32_store_rem(a0, a1, a2, a3, jb->out, rows, t0, r, rem_t);
        }
        if (t0 < batch) {
            const HVX_Vector *xt = (const HVX_Vector *)(xb_base + (size_t)t0 * XB_Q2G64_STRIDE_BYTES);
            const HVX_Vector *xe = (const HVX_Vector *)g_xb_q2g64_sum_even_x3[t0];
            const HVX_Vector *xo = (const HVX_Vector *)g_xb_q2g64_sum_odd_x3[t0];
            const HVX_Vector *xc = (const HVX_Vector *)g_xb_q2g64_sc[t0];
            HVX_Vector acc = v_zero;
            for (uint32_t sb = 0; sb < n_sb; sb++) {
                uint32_t b = sb << 2, xb = b << 2;
                HVX_Vector dl0, dh0, dl1, dh1, dl2, dh2, dl3, dh3;
                hvx_q2g64_dot8(qv[b + 0u], xt[xb + 0u],  xt[xb + 1u],  xt[xb + 2u],  xt[xb + 3u],  v_03, &dl0, &dh0);
                hvx_q2g64_dot8(qv[b + 1u], xt[xb + 4u],  xt[xb + 5u],  xt[xb + 6u],  xt[xb + 7u],  v_03, &dl1, &dh1);
                HVX_Vector e01 = hvx_deal_add_w(dl1, dl0);
                HVX_Vector o01 = hvx_deal_add_w(dh1, dh0);
                hvx_q2g64_dot8(qv[b + 2u], xt[xb + 8u],  xt[xb + 9u],  xt[xb + 10u], xt[xb + 11u], v_03, &dl2, &dh2);
                hvx_q2g64_dot8(qv[b + 3u], xt[xb + 12u], xt[xb + 13u], xt[xb + 14u], xt[xb + 15u], v_03, &dl3, &dh3);
                HVX_Vector e23 = hvx_deal_add_w(dl3, dl2);
                HVX_Vector o23 = hvx_deal_add_w(dh3, dh2);
                HVX_Vector d_even = hvx_deal_add_w(e23, e01);
                HVX_Vector d_odd  = hvx_deal_add_w(o23, o01);
                d_even = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(d_even, d_even), xe[sb]);
                d_odd  = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(d_odd,  d_odd ), xo[sb]);

                HVX_Vector w_sc;
                if (is_fast) {
                    w_sc = hvx_load_sc_mod16(sc_bytes, sc_off + ((size_t)sb << 6));
                } else {
                    *(HVX_Vector *)pad64 = v_zero;
                    const uint64_t *s64 = (const uint64_t *)(sc_row + (sb << 5));
                    pad64[0] = s64[0]; pad64[1] = s64[1]; pad64[2] = s64[2]; pad64[3] = s64[3];
                    pad64[4] = s64[4]; pad64[5] = s64[5]; pad64[6] = s64[6]; pad64[7] = s64[7];
                    w_sc = *(const HVX_Vector *)pad64;
                }
                HVX_Vector w_sc_dup = Q6_V_lo_W(Q6_W_vshuff_VVR(w_sc, w_sc, -2));
                acc = hvx_q2g64_fold32(acc, d_even, d_odd, w_sc_dup, xc[sb]);
            }
            if (rem > 0u) {
                uint32_t b = n_sb << 2, xb = b << 2;
                HVX_Vector dl0, dh0, dl1 = v_zero, dh1 = v_zero, dl2 = v_zero, dh2 = v_zero;
                hvx_q2g64_dot8(qv[b + 0u], xt[xb + 0u], xt[xb + 1u], xt[xb + 2u], xt[xb + 3u], v_03, &dl0, &dh0);
                if (rem >= 2u) hvx_q2g64_dot8(qv[b + 1u], xt[xb + 4u], xt[xb + 5u], xt[xb + 6u], xt[xb + 7u], v_03, &dl1, &dh1);
                HVX_Vector e01 = hvx_deal_add_w(dl1, dl0);
                HVX_Vector o01 = hvx_deal_add_w(dh1, dh0);
                HVX_Vector e23 = v_zero, o23 = v_zero;
                if (rem >= 3u) {
                    hvx_q2g64_dot8(qv[b + 2u], xt[xb + 8u], xt[xb + 9u], xt[xb + 10u], xt[xb + 11u], v_03, &dl2, &dh2);
                    e23 = hvx_deal_add_w(v_zero, dl2);
                    o23 = hvx_deal_add_w(v_zero, dh2);
                }
                HVX_Vector d_even = hvx_deal_add_w(e23, e01);
                HVX_Vector d_odd  = hvx_deal_add_w(o23, o01);
                d_even = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(d_even, d_even), xe[n_sb]);
                d_odd  = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(d_odd,  d_odd ), xo[n_sb]);

                HVX_Vector w_sc;
                if (is_fast) {
                    w_sc = Q6_V_vand_VV(hvx_load_sc_mod16(sc_bytes, sc_off + ((size_t)n_sb << 6)), v_tail_mask);
                } else {
                    *(HVX_Vector *)pad64 = v_zero;
                    const uint64_t *s64 = (const uint64_t *)(sc_row + (n_sb << 5));
                    pad64[0] = s64[0]; pad64[1] = s64[1];
                    if (rem >= 2u) { pad64[2] = s64[2]; pad64[3] = s64[3]; }
                    if (rem >= 3u) { pad64[4] = s64[4]; pad64[5] = s64[5]; }
                    w_sc = *(const HVX_Vector *)pad64;
                }
                HVX_Vector w_sc_dup = Q6_V_lo_W(Q6_W_vshuff_VVR(w_sc, w_sc, -2));
                acc = hvx_q2g64_fold32(acc, d_even, d_odd, w_sc_dup, xc[n_sb]);
            }
            jb->out[(size_t)t0 * rows + r] = hvx_reduce_qf32_scalar(acc);
        }
    }
}

// Unified multi-format batched quantizer (ANY qmask subset of Q4|Q3|Q2G32|Q2G64 + optional GLU + FWHT!).
// mode: 0 = plain (src0), 1 = SwiGLU, 2 = GeGLU.
__attribute__((noinline))
static void run_quant_multi_batch_slice(uint32_t tid, uint32_t mode) {
    const quant_job_t *qj = &g_ctx.quant_job;
    uint32_t cols = qj->cols;
    uint32_t batch = qj->batch;
    uint32_t qmask = qj->qmask;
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
    uint32_t need_q4    = (qmask & QMASK_Q4) != 0u;
    uint32_t need_q4_st = (qmask & QMASK_Q4_STRIPE) != 0u;
    uint32_t need_q4a   = need_q4 || need_q4_st;
    uint32_t need_q3    = (qmask & QMASK_Q3) != 0u;
    uint32_t need_q3_st = (qmask & QMASK_Q3_STRIPE) != 0u;
    uint32_t need_q2g32 = (qmask & QMASK_Q2_G32) != 0u;
    uint32_t need_q3q2  = need_q3 || need_q2g32;
    uint32_t need_q3a   = need_q3q2 || need_q3_st;
    uint32_t need_q2g64 = (qmask & QMASK_Q2_G64) != 0u;

    uint32_t t = (n_g16 > 0u) ? (idx0 / n_g16) : 0u;
    uint32_t g16 = (n_g16 > 0u) ? (idx0 - t * n_g16) : 0u;
    HVX_Vector v_zero = Q6_V_vzero();

    for (uint32_t idx = idx0; idx < idx1; idx++) {
        uint32_t g_base = g16 << 4;
        const float *p0 = qj->src0 + (size_t)t * cols + (g_base << 5);
        const float *p1 = (mode != 0u) ? (qj->src1 + (size_t)t * cols + (g_base << 5)) : NULL;
        HVX_Vector *vq4    = (HVX_Vector *)(g_ctx.xb_lohi_vtcm + (size_t)t * XB_LOHI_STRIDE_BYTES);
        HVX_Vector *vq4_st = g_ctx.xb_lohi_st_vtcm ? (HVX_Vector *)(g_ctx.xb_lohi_st_vtcm + (size_t)t * XB_LOHI_STRIDE_BYTES) : NULL;
        HVX_Vector *vq3    = (HVX_Vector *)(g_ctx.xb_q3_vtcm + (size_t)t * XB_Q3_STRIDE_BYTES) + (g16 << 2);
        HVX_Vector *vq3_st = g_ctx.xb_q3_st_vtcm ? (HVX_Vector *)(g_ctx.xb_q3_st_vtcm + (size_t)t * XB_Q3_STRIDE_BYTES) : NULL;
        HVX_Vector *vg64   = (HVX_Vector *)(g_ctx.xb_q2g64_vtcm + (size_t)t * XB_Q2G64_STRIDE_BYTES) + (g16 << 2);

        HVX_Vector acc_lo = v_zero, acc_hi = v_zero;
        HVX_Vector lo0_st = v_zero, hi0_st = v_zero, lo1_st = v_zero, hi1_st = v_zero;
        HVX_Vector q3_0 = v_zero, q3_1 = v_zero, q3_2 = v_zero, q3_3 = v_zero;
        HVX_Vector g64_0 = v_zero, g64_1 = v_zero, g64_2 = v_zero, g64_3 = v_zero;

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
                uint32_t k = q4 + j;
                uint32_t g = g_base + k;
                float scale;
                int32_t s;
                HVX_Vector vb = hvx_quant_group32_core(v[j], &scale, &s);
                uint16_t sc_half = (need_q3a || need_q2g64) ? f32_to_f16_bits(scale * 0.5f) : 0u;
                if (need_q4a) {
                    g_xb_sc[t][g] = f32_to_f16_bits(scale);
                    g_xb_sum[t][g] = s * 8;
                    acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                    acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                    if (k == 7u) {
                        if (need_q4) {
                            uint32_t g8 = g16 << 1;
                            vq4[(g8 << 1) + 0u] = acc_lo;
                            vq4[(g8 << 1) + 1u] = acc_hi;
                        }
                        lo0_st = acc_lo; hi0_st = acc_hi;
                        acc_lo = v_zero; acc_hi = v_zero;
                    } else if (k == 15u) {
                        if (need_q4) {
                            uint32_t g8 = (g16 << 1) + 1u;
                            vq4[(g8 << 1) + 0u] = acc_lo;
                            vq4[(g8 << 1) + 1u] = acc_hi;
                        }
                        lo1_st = acc_lo; hi1_st = acc_hi;
                    }
                }
                if (need_q3a) {
                    g_xb_q3_sc[t][g] = sc_half;
                    if (need_q3 || need_q3_st) g_xb_q3_sum_x7[t][g] = s * 7;
                    if (need_q2g32) g_xb_q2_sum_x3[t][g] = s * 3;
                    q3_0 = Q6_V_valign_VVR(vb, q3_0, 8);
                    q3_1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 8), q3_1, 8);
                    q3_2 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), q3_2, 8);
                    q3_3 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 24), q3_3, 8);
                }
                if (need_q2g64) {
                    g_xb_q2g64_sc[t][g] = sc_half;
                    if ((g & 1u) == 0u) {
                        g_xb_q2g64_sum_even_x3[t][g >> 1] = s * 3;
                        g64_0 = Q6_V_valign_VVR(vb, g64_0, 16);
                        g64_1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), g64_1, 16);
                    } else {
                        g_xb_q2g64_sum_odd_x3[t][g >> 1] = s * 3;
                        g64_2 = Q6_V_valign_VVR(vb, g64_2, 16);
                        g64_3 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), g64_3, 16);
                    }
                }
            }
        }
        if (need_q4_st && vq4_st) {
            q4st_store_g16(vq4_st, g16, n_g16, lo0_st, hi0_st, lo1_st, hi1_st);
        }
        if (need_q3q2) { vq3[0] = q3_0; vq3[1] = q3_1; vq3[2] = q3_2; vq3[3] = q3_3; }
        if (need_q3_st && vq3_st) {
            q3st_store_g16(vq3_st, g16, n_g16, q3_0, q3_1, q3_2, q3_3);
        }
        if (need_q2g64) { vg64[0] = g64_0; vg64[1] = g64_1; vg64[2] = g64_2; vg64[3] = g64_3; }
        if (++g16 == n_g16) { g16 = 0; t++; }
    }
    if (tid == 0 && need_q4 && !need_q4_st && !need_q3a && !need_q2g64 && (n_groups & 15u) == 8u) {
        uint32_t g_base = n_g16 << 4;
        uint32_t g8_tail = n_g16 << 1;
        for (uint32_t bt = 0; bt < batch; bt++) {
            const float *p0 = qj->src0 + (size_t)bt * cols + (g_base << 5);
            const float *p1 = (mode != 0u) ? (qj->src1 + (size_t)bt * cols + (g_base << 5)) : NULL;
            HVX_Vector *vq4 = (HVX_Vector *)(g_ctx.xb_lohi_vtcm + (size_t)bt * XB_LOHI_STRIDE_BYTES);
            HVX_Vector acc_lo = v_zero, acc_hi = v_zero;
            for (uint32_t q4 = 0; q4 < 8u; q4 += 4u) {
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
                    float scale;
                    int32_t s;
                    HVX_Vector vb = hvx_quant_group32_core(v[j], &scale, &s);
                    g_xb_sc[bt][g] = f32_to_f16_bits(scale);
                    g_xb_sum[bt][g] = s * 8;
                    acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                    acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                }
            }
            vq4[(g8_tail << 1) + 0u] = acc_lo;
            vq4[(g8_tail << 1) + 1u] = acc_hi;
        }
    }
    if (tid == 0) {
        uint32_t pad_groups = (n_groups + 63u) & ~63u;
        uint32_t n_w = n_groups >> 1;
        uint32_t pad_w = (n_w + 31u) & ~31u;
        for (uint32_t bt = 0; bt < batch; bt++) {
            for (uint32_t pg = n_groups; pg < pad_groups; pg++) {
                if (need_q4a) { g_xb_sc[bt][pg] = 0; g_xb_sum[bt][pg] = 0; }
                if (need_q3a) {
                    g_xb_q3_sc[bt][pg] = 0;
                    if (need_q3 || need_q3_st) g_xb_q3_sum_x7[bt][pg] = 0;
                    if (need_q2g32) g_xb_q2_sum_x3[bt][pg] = 0;
                }
                if (need_q2g64) { g_xb_q2g64_sc[bt][pg] = 0; }
            }
            if (need_q2g64) {
                for (uint32_t G = n_w; G < pad_w; G++) {
                    g_xb_q2g64_sum_even_x3[bt][G] = 0;
                    g_xb_q2g64_sum_odd_x3[bt][G] = 0;
                }
            }
        }
    }
}

#endif // AEGON_HVX_HOST_EMU

#endif // AEGON_Q2_HVX_INC
