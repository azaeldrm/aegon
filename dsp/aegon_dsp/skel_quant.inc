static __attribute__((always_inline)) inline HVX_Vector hvx_quant_group32_vec(
    HVX_Vector v,
    uint16_t *out_sc_hf,
    float *out_sc_f32,
    int32_t *out_sum_x8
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
    if (out_sc_f32) *out_sc_f32 = scale;
    *out_sc_hf = f32_to_f16_bits(scale);

    HVX_Vector v_inv = hvx_splat_f32(inv);
    HVX_Vector v_sc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v, v_inv));
    HVX_Vector v_rnd = Q6_V_vor_VV(
        Q6_V_vand_VV(v_sc, Q6_V_vsplat_R((int32_t)0x80000000u)),
        Q6_V_vsplat_R(0x3f000000)
    );
    HVX_Vector v_q = aegon_vw_from_vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_sc, v_rnd)));
    v_q = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(v_q, Q6_V_vsplat_R(127)), Q6_V_vsplat_R(-127));

    HVX_Vector v_s = Q6_Vw_vadd_VwVw(v_q, Q6_V_vror_VR(v_q, 64));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 32));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 16));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 8));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 4));
    *out_sum_x8 = Q6_R_vextract_VR(v_s, 0) << 3;

    HVX_Vector vh = Q6_Vh_vpacke_VwVw(v_q, v_q);
    return Q6_Vb_vpacke_VhVh(vh, vh);
}

static __attribute__((always_inline)) inline void hvx_store_group32_lohi(
    HVX_Vector vb, uint32_t *dst_lo32, uint32_t *dst_hi32
) {
    dst_lo32[0] = (uint32_t)Q6_R_vextract_VR(vb, 0);
    dst_lo32[1] = (uint32_t)Q6_R_vextract_VR(vb, 4);
    dst_lo32[2] = (uint32_t)Q6_R_vextract_VR(vb, 8);
    dst_lo32[3] = (uint32_t)Q6_R_vextract_VR(vb, 12);
    dst_hi32[0] = (uint32_t)Q6_R_vextract_VR(vb, 16);
    dst_hi32[1] = (uint32_t)Q6_R_vextract_VR(vb, 20);
    dst_hi32[2] = (uint32_t)Q6_R_vextract_VR(vb, 24);
    dst_hi32[3] = (uint32_t)Q6_R_vextract_VR(vb, 28);
}

static __attribute__((always_inline)) inline void hvx_store_group32_lohi_striped(
    HVX_Vector vb, HVX_Vector *vout_tok, uint32_t gk, uint32_t n_groups
) {
    uint32_t full32 = (n_groups >> 5) << 5;
    uint32_t l0 = (uint32_t)Q6_R_vextract_VR(vb, 0);
    uint32_t l1 = (uint32_t)Q6_R_vextract_VR(vb, 4);
    uint32_t l2 = (uint32_t)Q6_R_vextract_VR(vb, 8);
    uint32_t l3 = (uint32_t)Q6_R_vextract_VR(vb, 12);
    uint32_t h0 = (uint32_t)Q6_R_vextract_VR(vb, 16);
    uint32_t h1 = (uint32_t)Q6_R_vextract_VR(vb, 20);
    uint32_t h2 = (uint32_t)Q6_R_vextract_VR(vb, 24);
    uint32_t h3 = (uint32_t)Q6_R_vextract_VR(vb, 28);
    if (gk < full32) {
        HVX_Vector *vo = vout_tok + ((gk >> 5) << 3);
        uint32_t gi = gk & 31u;
        ((uint32_t *)&vo[0])[gi] = l0; ((uint32_t *)&vo[1])[gi] = h0;
        ((uint32_t *)&vo[2])[gi] = l1; ((uint32_t *)&vo[3])[gi] = h1;
        ((uint32_t *)&vo[4])[gi] = l2; ((uint32_t *)&vo[5])[gi] = h2;
        ((uint32_t *)&vo[6])[gi] = l3; ((uint32_t *)&vo[7])[gi] = h3;
    } else if ((n_groups - full32) >= 16u && gk < full32 + 16u) {
        HVX_Vector *vo = vout_tok + ((n_groups >> 5) << 3);
        uint32_t gi = gk & 15u;
        ((uint32_t *)&vo[0])[ 0u + gi] = l0; ((uint32_t *)&vo[1])[ 0u + gi] = h0;
        ((uint32_t *)&vo[0])[16u + gi] = l1; ((uint32_t *)&vo[1])[16u + gi] = h1;
        ((uint32_t *)&vo[2])[ 0u + gi] = l2; ((uint32_t *)&vo[3])[ 0u + gi] = h2;
        ((uint32_t *)&vo[2])[16u + gi] = l3; ((uint32_t *)&vo[3])[16u + gi] = h3;
    } else {
        uint32_t g8 = gk >> 3, r8 = gk & 7u;
        uint8_t *vbase = (uint8_t *)(vout_tok + (g8 << 1));
        uint32_t *dl = (uint32_t *)(vbase +   0u + (r8 << 4));
        uint32_t *dh = (uint32_t *)(vbase + 128u + (r8 << 4));
        dl[0] = l0; dl[1] = l1; dl[2] = l2; dl[3] = l3;
        dh[0] = h0; dh[1] = h1; dh[2] = h2; dh[3] = h3;
    }
}

__attribute__((noinline))
static void q4st_store_g16(
    HVX_Vector *vq4_st, uint32_t g16, uint32_t n_g16,
    HVX_Vector lo0, HVX_Vector hi0, HVX_Vector lo1, HVX_Vector hi1
) {
    uint32_t n_blk32 = n_g16 >> 1;
    HVX_VectorPair pl = Q6_W_vdeal_VVR(lo1, lo0, -4);
    HVX_VectorPair ph = Q6_W_vdeal_VVR(hi1, hi0, -4);
    if (g16 < (n_blk32 << 1)) {
        uint32_t blk32 = g16 >> 1;
        uint32_t half  = g16 & 1u;
        HVX_VectorPair ql0 = Q6_W_vdeal_VVR(Q6_V_lo_W(pl), Q6_V_lo_W(pl), -4);
        HVX_VectorPair ql1 = Q6_W_vdeal_VVR(Q6_V_hi_W(pl), Q6_V_hi_W(pl), -4);
        HVX_VectorPair qh0 = Q6_W_vdeal_VVR(Q6_V_lo_W(ph), Q6_V_lo_W(ph), -4);
        HVX_VectorPair qh1 = Q6_W_vdeal_VVR(Q6_V_hi_W(ph), Q6_V_hi_W(ph), -4);
        HVX_VectorPred qm = half ? Q6_Q_not_Q(Q6_Q_vsetq_R(64)) : Q6_Q_vsetq_R(64);
        HVX_Vector *vo = vq4_st + (blk32 << 3);
        Q6_vmaskedstoreq_QAV(qm, &vo[0], Q6_V_lo_W(ql0));
        Q6_vmaskedstoreq_QAV(qm, &vo[1], Q6_V_lo_W(qh0));
        Q6_vmaskedstoreq_QAV(qm, &vo[2], Q6_V_lo_W(ql1));
        Q6_vmaskedstoreq_QAV(qm, &vo[3], Q6_V_lo_W(qh1));
        Q6_vmaskedstoreq_QAV(qm, &vo[4], Q6_V_hi_W(ql0));
        Q6_vmaskedstoreq_QAV(qm, &vo[5], Q6_V_hi_W(qh0));
        Q6_vmaskedstoreq_QAV(qm, &vo[6], Q6_V_hi_W(ql1));
        Q6_vmaskedstoreq_QAV(qm, &vo[7], Q6_V_hi_W(qh1));
    } else {
        HVX_VectorPair ql = Q6_W_vdeal_VVR(Q6_V_hi_W(pl), Q6_V_lo_W(pl), -4);
        HVX_VectorPair qh = Q6_W_vdeal_VVR(Q6_V_hi_W(ph), Q6_V_lo_W(ph), -4);
        HVX_Vector *vo = vq4_st + (g16 << 2);
        vo[0] = Q6_V_lo_W(ql);
        vo[1] = Q6_V_lo_W(qh);
        vo[2] = Q6_V_hi_W(ql);
        vo[3] = Q6_V_hi_W(qh);
    }
}

__attribute__((noinline))
static void q3st_store_g16(
    HVX_Vector *vq3_st, uint32_t g16, uint32_t n_g16,
    HVX_Vector q0, HVX_Vector q1, HVX_Vector q2, HVX_Vector q3
) {
    uint32_t n_blk32 = n_g16 >> 1;
    HVX_VectorPair p0 = Q6_W_vdeal_VVR(q0, q0, -4);
    HVX_VectorPair p1 = Q6_W_vdeal_VVR(q1, q1, -4);
    HVX_VectorPair p2 = Q6_W_vdeal_VVR(q2, q2, -4);
    HVX_VectorPair p3 = Q6_W_vdeal_VVR(q3, q3, -4);
    if (g16 < (n_blk32 << 1)) {
        uint32_t blk32 = g16 >> 1;
        uint32_t half  = g16 & 1u;
        HVX_VectorPred qm = half ? Q6_Q_not_Q(Q6_Q_vsetq_R(64)) : Q6_Q_vsetq_R(64);
        HVX_Vector *vo = vq3_st + (blk32 << 3);
        Q6_vmaskedstoreq_QAV(qm, &vo[0], Q6_V_lo_W(p0));
        Q6_vmaskedstoreq_QAV(qm, &vo[1], Q6_V_lo_W(p1));
        Q6_vmaskedstoreq_QAV(qm, &vo[2], Q6_V_lo_W(p2));
        Q6_vmaskedstoreq_QAV(qm, &vo[3], Q6_V_lo_W(p3));
        Q6_vmaskedstoreq_QAV(qm, &vo[4], Q6_V_hi_W(p0));
        Q6_vmaskedstoreq_QAV(qm, &vo[5], Q6_V_hi_W(p1));
        Q6_vmaskedstoreq_QAV(qm, &vo[6], Q6_V_hi_W(p2));
        Q6_vmaskedstoreq_QAV(qm, &vo[7], Q6_V_hi_W(p3));
    } else {
        HVX_Vector *vo = vq3_st + (g16 << 2);
        vo[0] = Q6_V_valign_VVR(Q6_V_hi_W(p0), Q6_V_lo_W(p0), 64);
        vo[1] = Q6_V_valign_VVR(Q6_V_hi_W(p1), Q6_V_lo_W(p1), 64);
        vo[2] = Q6_V_valign_VVR(Q6_V_hi_W(p2), Q6_V_lo_W(p2), 64);
        vo[3] = Q6_V_valign_VVR(Q6_V_hi_W(p3), Q6_V_lo_W(p3), 64);
    }
}

static __attribute__((always_inline)) inline HVX_Vector hvx_quant_group32_q3_vec(
    HVX_Vector v,
    uint16_t *out_sc_hf_half,
    int32_t *out_sum_x7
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
    HVX_Vector v_q = aegon_vw_from_vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_sc, v_rnd)));
    v_q = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(v_q, Q6_V_vsplat_R(127)), Q6_V_vsplat_R(-127));

    HVX_Vector v_s = Q6_Vw_vadd_VwVw(v_q, Q6_V_vror_VR(v_q, 64));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 32));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 16));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 8));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 4));
    int32_t s = Q6_R_vextract_VR(v_s, 0);
    *out_sum_x7 = (s << 3) - s;

    HVX_Vector vh = Q6_Vh_vpacke_VwVw(v_q, v_q);
    return Q6_Vb_vpacke_VhVh(vh, vh);
}

static __attribute__((always_inline)) inline HVX_Vector hvx_quant_group32_dual_vec(
    HVX_Vector v,
    uint16_t *out_q4_sc_hf, float *out_q4_sc_f32, int32_t *out_q4_sum_x8,
    uint16_t *out_q3_sc_hf, int32_t *out_q3_sum_x7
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
    if (out_q4_sc_f32) *out_q4_sc_f32 = scale;
    *out_q4_sc_hf = f32_to_f16_bits(scale);
    *out_q3_sc_hf = f32_to_f16_bits(scale * 0.5f);

    HVX_Vector v_inv = hvx_splat_f32(inv);
    HVX_Vector v_sc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v, v_inv));
    HVX_Vector v_rnd = Q6_V_vor_VV(
        Q6_V_vand_VV(v_sc, Q6_V_vsplat_R((int32_t)0x80000000u)),
        Q6_V_vsplat_R(0x3f000000)
    );
    HVX_Vector v_q = aegon_vw_from_vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_sc, v_rnd)));
    v_q = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(v_q, Q6_V_vsplat_R(127)), Q6_V_vsplat_R(-127));

    HVX_Vector v_s = Q6_Vw_vadd_VwVw(v_q, Q6_V_vror_VR(v_q, 64));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 32));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 16));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 8));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 4));
    int32_t s = Q6_R_vextract_VR(v_s, 0);
    *out_q4_sum_x8 = s << 3;
    *out_q3_sum_x7 = (s << 3) - s;

    HVX_Vector vh = Q6_Vh_vpacke_VwVw(v_q, v_q);
    return Q6_Vb_vpacke_VhVh(vh, vh);
}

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
    HVX_Vector v_q = aegon_vw_from_vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_sc, v_rnd)));
    v_q = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(v_q, Q6_V_vsplat_R(127)), Q6_V_vsplat_R(-127));

    HVX_Vector v_s = Q6_Vw_vadd_VwVw(v_q, Q6_V_vror_VR(v_q, 64));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 32));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 16));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 8));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 4));
    int32_t s = Q6_R_vextract_VR(v_s, 0);
    *out_sum_x3 = (s << 1) + s;

    HVX_Vector vh = Q6_Vh_vpacke_VwVw(v_q, v_q);
    return Q6_Vb_vpacke_VhVh(vh, vh);
}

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
    HVX_Vector v_q = aegon_vw_from_vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_sc, v_rnd)));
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

static __attribute__((always_inline)) inline void hvx_store_group32_q3(
    HVX_Vector vb, uint32_t *q0, uint32_t *q1, uint32_t *q2, uint32_t *q3
) {
    q0[0] = (uint32_t)Q6_R_vextract_VR(vb,  0);
    q0[1] = (uint32_t)Q6_R_vextract_VR(vb,  4);
    q1[0] = (uint32_t)Q6_R_vextract_VR(vb,  8);
    q1[1] = (uint32_t)Q6_R_vextract_VR(vb, 12);
    q2[0] = (uint32_t)Q6_R_vextract_VR(vb, 16);
    q2[1] = (uint32_t)Q6_R_vextract_VR(vb, 20);
    q3[0] = (uint32_t)Q6_R_vextract_VR(vb, 24);
    q3[1] = (uint32_t)Q6_R_vextract_VR(vb, 28);
}

static inline void hvx_quant_group32_raw(
    const float *blk,
    uint32_t *dst_lo32,
    uint32_t *dst_hi32,
    uint16_t *out_sc_hf,
    float *out_sc_f32,
    int32_t *out_sum_x8
) {
    HVX_Vector v = (((uintptr_t)blk) & 127u) == 0u
        ? *(const HVX_Vector *)blk
        : hvx_load_unaligned(blk);
    HVX_Vector vb = hvx_quant_group32_vec(v, out_sc_hf, out_sc_f32, out_sum_x8);
    hvx_store_group32_lohi(vb, dst_lo32, dst_hi32);
}

static inline void quantize_group32_to_vtcm(uint32_t g, const float *blk) {
    hvx_quant_group32_raw(
        blk,
        (uint32_t *)(g_ctx.x_lo + (g << 4)),
        (uint32_t *)(g_ctx.x_hi + (g << 4)),
        &g_ctx.x_sc_hf[g],
        &g_ctx.x_sc_f32[g],
        &g_ctx.x_sum_x8[g]
    );
}

static void quantize_act_to_vtcm(const float *x, uint32_t cols) {
    uint32_t n_groups = cols >> 5;
    uint32_t n_g8 = n_groups >> 3;
    uint32_t x_al = (((uintptr_t)x) & 127u) == 0u;
    HVX_Vector *vlo_dst = (HVX_Vector *)g_ctx.x_lo;
    HVX_Vector *vhi_dst = (HVX_Vector *)g_ctx.x_hi;
    for (uint32_t g8 = 0; g8 < n_g8; g8++) {
        uint32_t g_base = g8 << 3;
        HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
        for (uint32_t k = 0; k < 8u; k++) {
            uint32_t g = g_base + k;
            const float *p = x + (g << 5);
            HVX_Vector v = x_al ? *(const HVX_Vector *)p : hvx_load_unaligned(p);
            HVX_Vector vb = hvx_quant_group32_vec(v, &g_ctx.x_sc_hf[g], &g_ctx.x_sc_f32[g], &g_ctx.x_sum_x8[g]);
            acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
            acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
        }
        vlo_dst[g8] = acc_lo;
        vhi_dst[g8] = acc_hi;
    }
    for (uint32_t g = n_g8 << 3; g < n_groups; g++) {
        quantize_group32_to_vtcm(g, x + (g << 5));
    }
    uint32_t pad_end = (n_groups + 63u) & ~63u;
    for (uint32_t g = n_groups; g < pad_end; g++) {
        g_ctx.x_sc_f32[g] = 0.0f;
        g_ctx.x_sc_hf[g] = 0;
        g_ctx.x_sum_x8[g] = 0;
    }
}

static void run_quant_slice(uint32_t tid) {
    const quant_job_t *qj = &g_ctx.quant_job;
    uint32_t n_groups = qj->cols >> 5;
    uint32_t n_g8 = n_groups >> 3;
    uint32_t nt = g_ctx.n_threads;
    uint32_t x_al = (((uintptr_t)qj->src0) & 127u) == 0u;
    if ((n_groups & 7u) == 0u && n_g8 >= nt) {
        uint32_t chunk = (n_g8 + nt - 1u) / nt;
        uint32_t b0 = tid * chunk;
        uint32_t b1 = b0 + chunk;
        if (b1 > n_g8) b1 = n_g8;
        HVX_Vector *vlo_dst = (HVX_Vector *)g_ctx.x_lo;
        HVX_Vector *vhi_dst = (HVX_Vector *)g_ctx.x_hi;
        for (uint32_t g8 = b0; g8 < b1; g8++) {
            uint32_t g_base = g8 << 3;
            HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
            for (uint32_t k = 0; k < 8u; k++) {
                uint32_t g = g_base + k;
                const float *p = qj->src0 + (g << 5);
                HVX_Vector v = x_al ? *(const HVX_Vector *)p : hvx_load_unaligned(p);
                HVX_Vector vb = hvx_quant_group32_vec(v, &g_ctx.x_sc_hf[g], &g_ctx.x_sc_f32[g], &g_ctx.x_sum_x8[g]);
                acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
            }
            vlo_dst[g8] = acc_lo;
            vhi_dst[g8] = acc_hi;
        }
    } else {
        uint32_t chunk = (n_groups + nt - 1u) / nt;
        uint32_t g0 = tid * chunk;
        uint32_t g1 = g0 + chunk;
        if (g1 > n_groups) g1 = n_groups;
        for (uint32_t g = g0; g < g1; g++) {
            quantize_group32_to_vtcm(g, qj->src0 + (g << 5));
        }
    }
    if (tid == 0) {
        uint32_t pad_end = (n_groups + 63u) & ~63u;
        for (uint32_t g = n_groups; g < pad_end; g++) {
            g_ctx.x_sc_f32[g] = 0.0f;
            g_ctx.x_sc_hf[g] = 0;
            g_ctx.x_sum_x8[g] = 0;
        }
    }
}

static void run_geglu_quant_slice(uint32_t tid) {
    const quant_job_t *qj = &g_ctx.quant_job;
    uint32_t n_groups = qj->cols >> 5;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (n_groups + nt - 1u) / nt;
    uint32_t g0 = tid * chunk;
    uint32_t g1 = g0 + chunk;
    if (g1 > n_groups) g1 = n_groups;
    uint32_t g_al = (((uintptr_t)qj->src0) & 127u) == 0u;
    uint32_t u_al = (((uintptr_t)qj->src1) & 127u) == 0u;
    for (uint32_t g = g0; g < g1; g++) {
        const float *gp = qj->src0 + (g << 5);
        const float *up = qj->src1 + (g << 5);
        HVX_Vector vg = g_al ? *(const HVX_Vector *)gp : hvx_load_unaligned(gp);
        HVX_Vector vu = u_al ? *(const HVX_Vector *)up : hvx_load_unaligned(up);
        HVX_Vector va = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_gelu_tanh(vg), vu));
        HVX_Vector vb = hvx_quant_group32_vec(va, &g_ctx.x_sc_hf[g], &g_ctx.x_sc_f32[g], &g_ctx.x_sum_x8[g]);
        hvx_store_group32_lohi(vb, (uint32_t *)(g_ctx.x_lo + (g << 4)), (uint32_t *)(g_ctx.x_hi + (g << 4)));
    }
    if (tid == 0) {
        uint32_t pad_end = (n_groups + 63u) & ~63u;
        for (uint32_t g = n_groups; g < pad_end; g++) {
            g_ctx.x_sc_f32[g] = 0.0f;
            g_ctx.x_sc_hf[g] = 0;
            g_ctx.x_sum_x8[g] = 0;
        }
    }
}

static void run_swiglu_quant_slice(uint32_t tid) {
    const quant_job_t *qj = &g_ctx.quant_job;
    uint32_t n_groups = qj->cols >> 5;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (n_groups + nt - 1u) / nt;
    uint32_t g0 = tid * chunk;
    uint32_t g1 = g0 + chunk;
    if (g1 > n_groups) g1 = n_groups;
    uint32_t g_al = (((uintptr_t)qj->src0) & 127u) == 0u;
    uint32_t u_al = (((uintptr_t)qj->src1) & 127u) == 0u;
    for (uint32_t g = g0; g < g1; g++) {
        const float *gp = qj->src0 + (g << 5);
        const float *up = qj->src1 + (g << 5);
        HVX_Vector vg = g_al ? *(const HVX_Vector *)gp : hvx_load_unaligned(gp);
        HVX_Vector vu = u_al ? *(const HVX_Vector *)up : hvx_load_unaligned(up);
        HVX_Vector va = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_silu_fast(vg), vu));
        HVX_Vector vb = hvx_quant_group32_vec(va, &g_ctx.x_sc_hf[g], &g_ctx.x_sc_f32[g], &g_ctx.x_sum_x8[g]);
        hvx_store_group32_lohi(vb, (uint32_t *)(g_ctx.x_lo + (g << 4)), (uint32_t *)(g_ctx.x_hi + (g << 4)));
    }
    if (tid == 0) {
        uint32_t pad_end = (n_groups + 63u) & ~63u;
        for (uint32_t g = n_groups; g < pad_end; g++) {
            g_ctx.x_sc_f32[g] = 0.0f;
            g_ctx.x_sc_hf[g] = 0;
            g_ctx.x_sum_x8[g] = 0;
        }
    }
}

static __attribute__((always_inline)) inline void hvx_load_conv4_weights(
    const float *wc_base, HVX_Vector *vw0, HVX_Vector *vw1, HVX_Vector *vw2, HVX_Vector *vw3
) {
    HVX_Vector r0 = hvx_load_unaligned(wc_base +  0);
    HVX_Vector r1 = hvx_load_unaligned(wc_base + 32);
    HVX_Vector r2 = hvx_load_unaligned(wc_base + 64);
    HVX_Vector r3 = hvx_load_unaligned(wc_base + 96);
    HVX_VectorPair p0 = Q6_W_vdeal_VVR(r1, r0, -4);
    HVX_VectorPair p1 = Q6_W_vdeal_VVR(r3, r2, -4);
    HVX_VectorPair q02 = Q6_W_vdeal_VVR(Q6_V_lo_W(p1), Q6_V_lo_W(p0), -4);
    HVX_VectorPair q13 = Q6_W_vdeal_VVR(Q6_V_hi_W(p1), Q6_V_hi_W(p0), -4);
    *vw0 = Q6_V_lo_W(q02);
    *vw2 = Q6_V_hi_W(q02);
    *vw1 = Q6_V_lo_W(q13);
    *vw3 = Q6_V_hi_W(q13);
}

__attribute__((noinline))
static void run_conv_silu_slice(uint32_t tid) {
    const conv_job_t *cj = &g_ctx.conv_job;
    uint32_t dim = cj->qkv_dim;
    uint32_t nt = g_ctx.n_threads;
    uint32_t n_vec = dim >> 5;
    uint32_t chunk_v = (n_vec + nt - 1u) / nt;
    uint32_t c0 = (tid * chunk_v) << 5;
    uint32_t c1 = ((tid + 1u) * chunk_v) << 5;
    if (tid + 1u == nt || c1 > dim) c1 = dim;
    if (c0 >= dim) return;

    const float *x = cj->qkv_in;
    const float *w = cj->conv_w;
    float *h0 = cj->conv_hist;
    float *h1 = cj->conv_hist + dim;
    float *h2 = cj->conv_hist + 2u * dim;
    float *out = cj->conv_out;

    uint32_t c = c0;
    for (; c + 32u <= c1; c += 32u) {
        HVX_Vector vw0, vw1, vw2, vw3;
        hvx_load_conv4_weights(w + (c << 2), &vw0, &vw1, &vw2, &vw3);
        HVX_Vector a0 = hvx_load_unaligned(h0 + c);
        HVX_Vector a1 = hvx_load_unaligned(h1 + c);
        HVX_Vector a2 = hvx_load_unaligned(h2 + c);
        HVX_Vector a3 = (((uintptr_t)(x + c)) & 127u) == 0u ? *(const HVX_Vector *)(x + c) : hvx_load_unaligned(x + c);
        HVX_Vector s = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vw0, a0), Q6_Vqf32_vmpy_VsfVsf(vw1, a1)),
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vw2, a2), Q6_Vqf32_vmpy_VsfVsf(vw3, a3))
        );
        HVX_Vector y = hvx_silu_fast(Q6_Vsf_equals_Vqf32(s));
        if ((((uintptr_t)(out + c)) & 127u) == 0u) *(HVX_Vector *)(out + c) = y;
        else hvx_store_unaligned(out + c, y);
        hvx_store_unaligned(h0 + c, a1);
        hvx_store_unaligned(h1 + c, a2);
        hvx_store_unaligned(h2 + c, a3);
    }
    for (; c < c1; c++) {
        const float *wc = w + (c << 2);
        float a0 = h0[c], a1 = h1[c], a2 = h2[c], a3 = x[c];
        float s = wc[0] * a0 + wc[1] * a1 + wc[2] * a2 + wc[3] * a3;
        out[c] = dsp_silu_fast(s);
        h0[c] = a1; h1[c] = a2; h2[c] = a3;
    }
}

__attribute__((noinline))
static void run_conv_silu_batch_slice(uint32_t tid) {
    const conv_job_t *cj = &g_ctx.conv_job;
    uint32_t dim = cj->qkv_dim;
    uint32_t batch = cj->batch;
    uint32_t nt = g_ctx.n_threads;
    uint32_t n_vec = dim >> 5;
    uint32_t chunk_v = (n_vec + nt - 1u) / nt;
    uint32_t c0 = (tid * chunk_v) << 5;
    uint32_t c1 = ((tid + 1u) * chunk_v) << 5;
    if (tid + 1u == nt || c1 > dim) c1 = dim;
    if (c0 >= dim) return;

    const float *w = cj->conv_w;
    float *h0 = cj->conv_hist;
    float *h1 = cj->conv_hist + dim;
    float *h2 = cj->conv_hist + 2u * dim;
    float *qkv_b = cj->conv_out;
    float *snap_base = cj->snap_conv_base;
    uint32_t snap_stride = cj->snap_conv_stride_f32;
    uint32_t stride = cj->qkv_stride ? cj->qkv_stride : dim;
    uint32_t qkv_al = (((uintptr_t)qkv_b) & 127u) == 0u && (stride & 31u) == 0u;
    uint32_t stride_b = stride * 4u;

    uint32_t c = c0;
    if (batch >= 4u && qkv_al && c0 + 32u <= c1) {
        uint32_t c_end = c0 + ((c1 - c0) & ~31u);
        uint32_t pf_bytes = (c_end - c0) * 4u;
        uint32_t hist_al = ((((uintptr_t)h0) | (dim * 4u)) & 127u) == 0u;
        l2fetch_1d(qkv_b + c0, pf_bytes);
        if (hist_al && snap_base == NULL) {
            for (uint32_t t = 0u; t < batch; t++) {
                if (t + 1u < batch) {
                    l2fetch_1d(qkv_b + (size_t)(t + 1u) * stride + c0, pf_bytes);
                }
                float *qkv_t = qkv_b + (size_t)t * stride;
                for (uint32_t cc = c0; cc < c_end; cc += 32u) {
                    HVX_Vector vw0, vw1, vw2, vw3;
                    hvx_load_conv4_weights(w + (cc << 2), &vw0, &vw1, &vw2, &vw3);
                    HVX_Vector *p0 = (HVX_Vector *)(h0 + cc);
                    HVX_Vector *p1 = (HVX_Vector *)(h1 + cc);
                    HVX_Vector *p2 = (HVX_Vector *)(h2 + cc);
                    HVX_Vector *vp = (HVX_Vector *)(qkv_t + cc);
                    HVX_Vector a0 = *p0;
                    HVX_Vector a1 = *p1;
                    HVX_Vector a2 = *p2;
                    HVX_Vector a3 = *vp;
                    HVX_Vector s = Q6_Vqf32_vadd_Vqf32Vqf32(
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vw0, a0), Q6_Vqf32_vmpy_VsfVsf(vw1, a1)),
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vw2, a2), Q6_Vqf32_vmpy_VsfVsf(vw3, a3))
                    );
                    *vp = hvx_silu_fast(Q6_Vsf_equals_Vqf32(s));
                    *p0 = a1;
                    *p1 = a2;
                    *p2 = a3;
                }
            }
        } else {
            for (uint32_t t = 0u; t < batch; t++) {
                if (t + 1u < batch) {
                    l2fetch_1d(qkv_b + (size_t)(t + 1u) * stride + c0, pf_bytes);
                }
                float *qkv_t = qkv_b + (size_t)t * stride;
                float *sh = (snap_base != NULL && t + 1u < batch)
                    ? (snap_base + (size_t)t * snap_stride)
                    : NULL;
                for (uint32_t cc = c0; cc < c_end; cc += 32u) {
                    HVX_Vector vw0, vw1, vw2, vw3;
                    hvx_load_conv4_weights(w + (cc << 2), &vw0, &vw1, &vw2, &vw3);
                    HVX_Vector a0 = hist_al ? *(const HVX_Vector *)(h0 + cc) : hvx_load_unaligned(h0 + cc);
                    HVX_Vector a1 = hist_al ? *(const HVX_Vector *)(h1 + cc) : hvx_load_unaligned(h1 + cc);
                    HVX_Vector a2 = hist_al ? *(const HVX_Vector *)(h2 + cc) : hvx_load_unaligned(h2 + cc);
                    HVX_Vector *vp = (HVX_Vector *)(qkv_t + cc);
                    HVX_Vector a3 = *vp;
                    HVX_Vector s = Q6_Vqf32_vadd_Vqf32Vqf32(
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vw0, a0), Q6_Vqf32_vmpy_VsfVsf(vw1, a1)),
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vw2, a2), Q6_Vqf32_vmpy_VsfVsf(vw3, a3))
                    );
                    *vp = hvx_silu_fast(Q6_Vsf_equals_Vqf32(s));
                    if (hist_al) {
                        *(HVX_Vector *)(h0 + cc) = a1;
                        *(HVX_Vector *)(h1 + cc) = a2;
                        *(HVX_Vector *)(h2 + cc) = a3;
                    } else {
                        hvx_store_unaligned(h0 + cc, a1);
                        hvx_store_unaligned(h1 + cc, a2);
                        hvx_store_unaligned(h2 + cc, a3);
                    }
                    if (sh != NULL) {
                        hvx_store_unaligned(sh + cc, a1);
                        hvx_store_unaligned(sh + dim + cc, a2);
                        hvx_store_unaligned(sh + 2u * dim + cc, a3);
                    }
                }
            }
        }
        c = c_end;
    } else {
        if (c + 32u <= c1 && batch >= 4u && stride_b <= 65535u) {
            l2fetch_2d(qkv_b + c, 128u, stride_b, batch);
        }
        for (; c + 32u <= c1; c += 32u) {
            if (c + 64u <= c1 && batch >= 4u && stride_b <= 65535u) {
                l2fetch_2d(qkv_b + c + 32u, 128u, stride_b, batch);
            }
            HVX_Vector vw0, vw1, vw2, vw3;
            hvx_load_conv4_weights(w + (c << 2), &vw0, &vw1, &vw2, &vw3);
            HVX_Vector a0 = hvx_load_unaligned(h0 + c);
            HVX_Vector a1 = hvx_load_unaligned(h1 + c);
            HVX_Vector a2 = hvx_load_unaligned(h2 + c);
            if (qkv_al && snap_base == NULL) {
                float *col = qkv_b + c;
                for (uint32_t t = 0u; t < batch; t++) {
                    HVX_Vector *vp = (HVX_Vector *)(col + (size_t)t * stride);
                    HVX_Vector a3 = *vp;
                    HVX_Vector s = Q6_Vqf32_vadd_Vqf32Vqf32(
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vw0, a0), Q6_Vqf32_vmpy_VsfVsf(vw1, a1)),
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vw2, a2), Q6_Vqf32_vmpy_VsfVsf(vw3, a3))
                    );
                    *vp = hvx_silu_fast(Q6_Vsf_equals_Vqf32(s));
                    a0 = a1; a1 = a2; a2 = a3;
                }
            } else if (qkv_al) {
                for (uint32_t t = 0u; t < batch; t++) {
                    HVX_Vector *vp = (HVX_Vector *)(qkv_b + (size_t)t * stride + c);
                    HVX_Vector a3 = *vp;
                    HVX_Vector s = Q6_Vqf32_vadd_Vqf32Vqf32(
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vw0, a0), Q6_Vqf32_vmpy_VsfVsf(vw1, a1)),
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vw2, a2), Q6_Vqf32_vmpy_VsfVsf(vw3, a3))
                    );
                    *vp = hvx_silu_fast(Q6_Vsf_equals_Vqf32(s));
                    a0 = a1; a1 = a2; a2 = a3;
                    if (t + 1u < batch) {
                        float *sh = snap_base + (size_t)t * snap_stride;
                        hvx_store_unaligned(sh + c, a0);
                        hvx_store_unaligned(sh + dim + c, a1);
                        hvx_store_unaligned(sh + 2u * dim + c, a2);
                    }
                }
            } else {
                for (uint32_t t = 0u; t < batch; t++) {
                    float *fp = qkv_b + (size_t)t * stride + c;
                    HVX_Vector a3 = hvx_load_unaligned(fp);
                    HVX_Vector s = Q6_Vqf32_vadd_Vqf32Vqf32(
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vw0, a0), Q6_Vqf32_vmpy_VsfVsf(vw1, a1)),
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vw2, a2), Q6_Vqf32_vmpy_VsfVsf(vw3, a3))
                    );
                    hvx_store_unaligned(fp, hvx_silu_fast(Q6_Vsf_equals_Vqf32(s)));
                    a0 = a1; a1 = a2; a2 = a3;
                    if (__builtin_expect(snap_base != NULL && t + 1u < batch, 0)) {
                        float *sh = snap_base + (size_t)t * snap_stride;
                        hvx_store_unaligned(sh + c, a0);
                        hvx_store_unaligned(sh + dim + c, a1);
                        hvx_store_unaligned(sh + 2u * dim + c, a2);
                    }
                }
            }
            hvx_store_unaligned(h0 + c, a0);
            hvx_store_unaligned(h1 + c, a1);
            hvx_store_unaligned(h2 + c, a2);
        }
    }
    for (; c < c1; c++) {
        const float *wc = w + (c << 2);
        float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
        float a0 = h0[c], a1 = h1[c], a2 = h2[c];
        for (uint32_t t = 0; t < batch; t++) {
            float a3 = qkv_b[(size_t)t * stride + c];
            float s = w0 * a0 + w1 * a1 + w2 * a2 + w3 * a3;
            qkv_b[(size_t)t * stride + c] = dsp_silu_fast(s);
            a0 = a1; a1 = a2; a2 = a3;
            if (__builtin_expect(snap_base != NULL && t + 1u < batch, 0)) {
                float *sh = snap_base + (size_t)t * snap_stride;
                sh[c] = a0;
                sh[dim + c] = a1;
                sh[2u * dim + c] = a2;
            }
        }
        h0[c] = a0; h1[c] = a1; h2[c] = a2;
    }
}

__attribute__((noinline))
static void run_quant_batch_slice(uint32_t tid) {
    const quant_job_t *qj = &g_ctx.quant_job;
    uint32_t cols = qj->cols;
    uint32_t batch = qj->batch;
    uint32_t n_groups = cols >> 5;
    uint32_t n_g8 = n_groups >> 3;
    uint32_t total = batch * n_g8;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (total + nt - 1u) / nt;
    uint32_t idx0 = tid * chunk;
    uint32_t idx1 = idx0 + chunk;
    if (idx1 > total) idx1 = total;

    uint32_t x_al = (((uintptr_t)qj->src0) & 127u) == 0u;
    uint32_t t = (n_g8 > 0u) ? (idx0 / n_g8) : 0u;
    uint32_t g8 = (n_g8 > 0u) ? (idx0 - t * n_g8) : 0u;
    for (uint32_t idx = idx0; idx < idx1; idx++) {
        uint32_t g_base = g8 << 3;
        const float *x_base = qj->src0 + (size_t)t * cols + (g_base << 5);
        HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
        if (x_al) {
            const HVX_Vector *xv = (const HVX_Vector *)x_base;
            for (uint32_t k = 0; k < 8u; k++) {
                uint32_t g = g_base + k;
                HVX_Vector vb = hvx_quant_group32_vec(xv[k], &g_xb_sc[t][g], NULL, &g_xb_sum[t][g]);
                acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
            }
        } else {
            for (uint32_t k = 0; k < 8u; k++) {
                uint32_t g = g_base + k;
                HVX_Vector vb = hvx_quant_group32_vec(hvx_load_unaligned(x_base + (k << 5)), &g_xb_sc[t][g], NULL, &g_xb_sum[t][g]);
                acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
            }
        }
        HVX_Vector *vout = (HVX_Vector *)(g_ctx.xb_lohi_vtcm + (size_t)t * XB_LOHI_STRIDE_BYTES) + (g8 << 1);
        vout[0] = acc_lo;
        vout[1] = acc_hi;
        if (++g8 == n_g8) { g8 = 0; t++; }
    }
    if (tid == 0) {
        uint32_t pad_groups = (n_groups + 63u) & ~63u;
        for (uint32_t bt = 0; bt < batch; bt++) {
            for (uint32_t pg = n_groups; pg < pad_groups; pg++) {
                g_xb_sc[bt][pg] = 0;
                g_xb_sum[bt][pg] = 0;
            }
        }
    }
}

__attribute__((noinline))
static void run_swiglu_quant_batch_slice(uint32_t tid) {
    const quant_job_t *qj = &g_ctx.quant_job;
    uint32_t cols = qj->cols;
    uint32_t batch = qj->batch;
    uint32_t n_groups = cols >> 5;
    uint32_t n_g8 = n_groups >> 3;
    uint32_t total = batch * n_g8;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (total + nt - 1u) / nt;
    uint32_t idx0 = tid * chunk;
    uint32_t idx1 = idx0 + chunk;
    if (idx1 > total) idx1 = total;

    uint32_t al = (((uintptr_t)qj->src0 | (uintptr_t)qj->src1) & 127u) == 0u;
    uint32_t t = (n_g8 > 0u) ? (idx0 / n_g8) : 0u;
    uint32_t g8 = (n_g8 > 0u) ? (idx0 - t * n_g8) : 0u;
    for (uint32_t idx = idx0; idx < idx1; idx++) {
        uint32_t g_base = g8 << 3;
        const float *gb_base = qj->src0 + (size_t)t * cols + (g_base << 5);
        const float *ub_base = qj->src1 + (size_t)t * cols + (g_base << 5);
        HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
        if (al) {
            const HVX_Vector *gv = (const HVX_Vector *)gb_base;
            const HVX_Vector *uv = (const HVX_Vector *)ub_base;
            for (uint32_t k = 0; k < 8u; k++) {
                uint32_t g = g_base + k;
                HVX_Vector va = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_silu_fast(gv[k]), uv[k]));
                HVX_Vector vb = hvx_quant_group32_vec(va, &g_xb_sc[t][g], NULL, &g_xb_sum[t][g]);
                acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
            }
        } else {
            for (uint32_t k = 0; k < 8u; k++) {
                uint32_t g = g_base + k;
                HVX_Vector vg = hvx_load_unaligned(gb_base + (k << 5));
                HVX_Vector vu = hvx_load_unaligned(ub_base + (k << 5));
                HVX_Vector va = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_silu_fast(vg), vu));
                HVX_Vector vb = hvx_quant_group32_vec(va, &g_xb_sc[t][g], NULL, &g_xb_sum[t][g]);
                acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
            }
        }
        HVX_Vector *vout = (HVX_Vector *)(g_ctx.xb_lohi_vtcm + (size_t)t * XB_LOHI_STRIDE_BYTES) + (g8 << 1);
        vout[0] = acc_lo;
        vout[1] = acc_hi;
        if (++g8 == n_g8) { g8 = 0; t++; }
    }
    if (tid == 0) {
        uint32_t pad_groups = (n_groups + 63u) & ~63u;
        for (uint32_t bt = 0; bt < batch; bt++) {
            for (uint32_t pg = n_groups; pg < pad_groups; pg++) {
                g_xb_sc[bt][pg] = 0;
                g_xb_sum[bt][pg] = 0;
            }
        }
    }
}

__attribute__((noinline))
static void run_geglu_quant_batch_slice(uint32_t tid) {
    const quant_job_t *qj = &g_ctx.quant_job;
    uint32_t cols = qj->cols;
    uint32_t batch = qj->batch;
    uint32_t n_groups = cols >> 5;
    uint32_t n_g8 = n_groups >> 3;
    uint32_t total = batch * n_g8;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (total + nt - 1u) / nt;
    uint32_t idx0 = tid * chunk;
    uint32_t idx1 = idx0 + chunk;
    if (idx1 > total) idx1 = total;

    uint32_t al = (((uintptr_t)qj->src0 | (uintptr_t)qj->src1) & 127u) == 0u;
    uint32_t t = (n_g8 > 0u) ? (idx0 / n_g8) : 0u;
    uint32_t g8 = (n_g8 > 0u) ? (idx0 - t * n_g8) : 0u;
    for (uint32_t idx = idx0; idx < idx1; idx++) {
        uint32_t g_base = g8 << 3;
        const float *gb_base = qj->src0 + (size_t)t * cols + (g_base << 5);
        const float *ub_base = qj->src1 + (size_t)t * cols + (g_base << 5);
        HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
        if (al) {
            const HVX_Vector *gv = (const HVX_Vector *)gb_base;
            const HVX_Vector *uv = (const HVX_Vector *)ub_base;
            for (uint32_t k = 0; k < 8u; k++) {
                uint32_t g = g_base + k;
                HVX_Vector va = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_gelu_tanh(gv[k]), uv[k]));
                HVX_Vector vb = hvx_quant_group32_vec(va, &g_xb_sc[t][g], NULL, &g_xb_sum[t][g]);
                acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
            }
        } else {
            for (uint32_t k = 0; k < 8u; k++) {
                uint32_t g = g_base + k;
                HVX_Vector vg = hvx_load_unaligned(gb_base + (k << 5));
                HVX_Vector vu = hvx_load_unaligned(ub_base + (k << 5));
                HVX_Vector va = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_gelu_tanh(vg), vu));
                HVX_Vector vb = hvx_quant_group32_vec(va, &g_xb_sc[t][g], NULL, &g_xb_sum[t][g]);
                acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
            }
        }
        HVX_Vector *vout = (HVX_Vector *)(g_ctx.xb_lohi_vtcm + (size_t)t * XB_LOHI_STRIDE_BYTES) + (g8 << 1);
        vout[0] = acc_lo;
        vout[1] = acc_hi;
        if (++g8 == n_g8) { g8 = 0; t++; }
    }
    if (tid == 0) {
        uint32_t pad_groups = (n_groups + 63u) & ~63u;
        for (uint32_t bt = 0; bt < batch; bt++) {
            for (uint32_t pg = n_groups; pg < pad_groups; pg++) {
                g_xb_sc[bt][pg] = 0;
                g_xb_sum[bt][pg] = 0;
            }
        }
    }
}
