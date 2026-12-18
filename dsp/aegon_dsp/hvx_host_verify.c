// ============================================================================
// Host-side Verification Driver for ACTUAL Hexagon HVX FWHT & Q2 Kernels
//
// Compiles on standard host C (`cc -O2`) using `hvx_host_emu.h`, directly
// `#include`s the production `fwht_hvx.inc` and `q2_hvx.inc` kernels, and
// executes them over binary requests from stdin -> stdout so Rust tests in
// `aegon-hexagon` can verify bit-level agreement with `aegon-core` / `aegon-cpu`.
// ============================================================================
#define AEGON_HVX_HOST_EMU 1
#include "hvx_host_emu.h"
#include "fwht_hvx.inc"
#include "q2_hvx.inc"

#include <stdio.h>
#include <stdlib.h>

// Minimal host-emulator context required by production `q3_g32_hvx.inc` & `q4_g32_hvx.inc`
#define XB_Q3_STRIDE_BYTES   16512u
#define XB_LOHI_STRIDE_BYTES 16512u
#define HOST_MAX_PREFILL_B   32u
#define HOST_MAX_Q3_GROUPS   512u
#define HOST_CANARY_FLOATS   64u
#define HOST_CANARY_BITS     0xDEADBEEFu

static inline void l2fetch_1d(const void *p, uint32_t bytes) {
    (void)p;
    (void)bytes;
}

typedef struct {
    int8_t   *x_q3[4];
    uint16_t *x_q3_sc_hf;
    int32_t  *x_q3_sum_x7;
    int8_t   *xb_q3_vtcm;
    int8_t   *x_lo;
    int8_t   *x_hi;
    uint16_t *x_sc_hf;
    int32_t  *x_sum_x8;
    int8_t   *xb_lohi_vtcm;
} host_q3_ctx_t;

static host_q3_ctx_t g_ctx;
static uint16_t __attribute__((aligned(128))) g_xb_q3_sc[HOST_MAX_PREFILL_B][HOST_MAX_Q3_GROUPS];
static int32_t  __attribute__((aligned(128))) g_xb_q3_sum_x7[HOST_MAX_PREFILL_B][HOST_MAX_Q3_GROUPS];
static uint16_t __attribute__((aligned(128))) g_xb_sc[HOST_MAX_PREFILL_B][HOST_MAX_Q3_GROUPS];
static int32_t  __attribute__((aligned(128))) g_xb_sum[HOST_MAX_PREFILL_B][HOST_MAX_Q3_GROUPS];

#include "q3_g32_hvx.inc"

static __attribute__((always_inline)) inline HVX_Vector hvx_q4_dot8_unpacked_raw(
    HVX_Vector v_lo, HVX_Vector v_hi, HVX_Vector x_lo, HVX_Vector x_hi
) {
    return Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(v_lo, x_lo), v_hi, x_hi);
}

static __attribute__((always_inline)) inline HVX_Vector hvx_q4_dot8_raw(
    HVX_Vector packed, HVX_Vector x_lo, HVX_Vector x_hi, HVX_Vector v_0f
) {
    HVX_Vector v_lo = Q6_V_vand_VV(packed, v_0f);
    HVX_Vector v_hi = Q6_Vub_vlsr_VubR(packed, 4);
    return hvx_q4_dot8_unpacked_raw(v_lo, v_hi, x_lo, x_hi);
}

static __attribute__((always_inline)) inline HVX_Vector hvx_pack32_dots_raw(
    HVX_Vector d0, HVX_Vector d1, HVX_Vector d2, HVX_Vector d3
) {
    HVX_Vector s0 = hvx_deal_add_w(d1, d0);
    HVX_Vector s1 = hvx_deal_add_w(d3, d2);
    return hvx_deal_add_w(s1, s0);
}

#include "q4_g32_hvx.inc"

// Exact production HVX single-group Q4 activation quantizer (matches `aegon_dsp_skel.c`)
static inline HVX_Vector host_quant_group32_q4_vec(
    HVX_Vector v,
    uint16_t *out_sc_hf_half,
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
    *out_sc_hf_half = f32_to_f16_bits(scale);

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
    *out_sum_x8 = s * 8;

    HVX_Vector vh = Q6_Vh_vpacke_VwVw(v_q, v_q);
    return Q6_Vb_vpacke_VhVh(vh, vh);
}

static void host_quantize_act_q4_single(const float *x, uint32_t cols) {
    uint32_t n_groups = cols >> 5;
    uint32_t n_g8 = n_groups >> 3;
    uint32_t pad_g = (n_groups + 63u) & ~63u;
    HVX_Vector *vlo = (HVX_Vector *)g_ctx.x_lo;
    HVX_Vector *vhi = (HVX_Vector *)g_ctx.x_hi;
    HVX_Vector v_zero = Q6_V_vzero();
    for (uint32_t g8 = 0; g8 < n_g8; g8++) {
        uint32_t g_base = g8 << 3;
        HVX_Vector acc_lo = v_zero, acc_hi = v_zero;
        for (uint32_t k = 0; k < 8u; k++) {
            uint32_t g = g_base + k;
            HVX_Vector v = hvx_load_unaligned(x + (g << 5));
            HVX_Vector vb = host_quant_group32_q4_vec(v, &g_ctx.x_sc_hf[g], &g_ctx.x_sum_x8[g]);
            acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
            acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
        }
        vlo[g8] = acc_lo;
        vhi[g8] = acc_hi;
    }
    for (uint32_t g = n_groups; g < pad_g; g++) {
        g_ctx.x_sc_hf[g] = 0;
        g_ctx.x_sum_x8[g] = 0;
    }
}

static void host_quantize_act_q4_batch(const float *x_all, uint32_t batch, uint32_t cols) {
    uint32_t n_groups = cols >> 5;
    uint32_t n_g8 = n_groups >> 3;
    uint32_t pad_g = (n_groups + 63u) & ~63u;
    HVX_Vector v_zero = Q6_V_vzero();
    for (uint32_t t = 0; t < batch; t++) {
        const float *x = x_all + (size_t)t * cols;
        HVX_Vector *vt = (HVX_Vector *)(g_ctx.xb_lohi_vtcm + (size_t)t * XB_LOHI_STRIDE_BYTES);
        for (uint32_t g8 = 0; g8 < n_g8; g8++) {
            uint32_t g_base = g8 << 3;
            HVX_Vector acc_lo = v_zero, acc_hi = v_zero;
            for (uint32_t k = 0; k < 8u; k++) {
                uint32_t g = g_base + k;
                HVX_Vector v = hvx_load_unaligned(x + (g << 5));
                HVX_Vector vb = host_quant_group32_q4_vec(v, &g_xb_sc[t][g], &g_xb_sum[t][g]);
                acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
            }
            vt[(g8 << 1) + 0u] = acc_lo;
            vt[(g8 << 1) + 1u] = acc_hi;
        }
        for (uint32_t g = n_groups; g < pad_g; g++) {
            g_xb_sc[t][g] = 0;
            g_xb_sum[t][g] = 0;
        }
    }
}

// Exact production HVX single-group Q3 activation quantizer (matches `aegon_dsp_skel.c`)
static inline HVX_Vector host_quant_group32_q3_vec(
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
    HVX_Vector v_q = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_sc, v_rnd)));
    v_q = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(v_q, Q6_V_vsplat_R(127)), Q6_V_vsplat_R(-127));

    HVX_Vector v_s = Q6_Vw_vadd_VwVw(v_q, Q6_V_vror_VR(v_q, 64));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 32));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 16));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 8));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 4));
    int32_t s = Q6_R_vextract_VR(v_s, 0);
    *out_sum_x7 = s * 7;

    HVX_Vector vh = Q6_Vh_vpacke_VwVw(v_q, v_q);
    return Q6_Vb_vpacke_VhVh(vh, vh);
}

static void host_quantize_act_q3_single(const float *x, uint32_t cols) {
    uint32_t n_groups = cols >> 5;
    uint32_t n_g16 = n_groups >> 4;
    uint32_t pad_g = (n_groups + 63u) & ~63u;
    HVX_Vector *vq0 = (HVX_Vector *)g_ctx.x_q3[0];
    HVX_Vector *vq1 = (HVX_Vector *)g_ctx.x_q3[1];
    HVX_Vector *vq2 = (HVX_Vector *)g_ctx.x_q3[2];
    HVX_Vector *vq3 = (HVX_Vector *)g_ctx.x_q3[3];
    HVX_Vector v_zero = Q6_V_vzero();
    for (uint32_t g16 = 0; g16 < n_g16; g16++) {
        uint32_t g_base = g16 << 4;
        HVX_Vector acc0 = v_zero, acc1 = v_zero, acc2 = v_zero, acc3 = v_zero;
        for (uint32_t k = 0; k < 16u; k++) {
            uint32_t g = g_base + k;
            HVX_Vector v = hvx_load_unaligned(x + (g << 5));
            HVX_Vector vb = host_quant_group32_q3_vec(v, &g_ctx.x_q3_sc_hf[g], &g_ctx.x_q3_sum_x7[g]);
            acc0 = Q6_V_valign_VVR(vb, acc0, 8);
            acc1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 8), acc1, 8);
            acc2 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc2, 8);
            acc3 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 24), acc3, 8);
        }
        vq0[g16] = acc0;
        vq1[g16] = acc1;
        vq2[g16] = acc2;
        vq3[g16] = acc3;
    }
    for (uint32_t g = n_groups; g < pad_g; g++) {
        g_ctx.x_q3_sc_hf[g] = 0;
        g_ctx.x_q3_sum_x7[g] = 0;
    }
}

static void host_quantize_act_q3_batch(const float *x_all, uint32_t batch, uint32_t cols) {
    uint32_t n_groups = cols >> 5;
    uint32_t n_g16 = n_groups >> 4;
    uint32_t pad_g = (n_groups + 63u) & ~63u;
    HVX_Vector v_zero = Q6_V_vzero();
    for (uint32_t t = 0; t < batch; t++) {
        const float *x = x_all + (size_t)t * cols;
        HVX_Vector *vt = (HVX_Vector *)(g_ctx.xb_q3_vtcm + (size_t)t * XB_Q3_STRIDE_BYTES);
        for (uint32_t g16 = 0; g16 < n_g16; g16++) {
            uint32_t g_base = g16 << 4;
            HVX_Vector acc0 = v_zero, acc1 = v_zero, acc2 = v_zero, acc3 = v_zero;
            for (uint32_t k = 0; k < 16u; k++) {
                uint32_t g = g_base + k;
                HVX_Vector v = hvx_load_unaligned(x + (g << 5));
                HVX_Vector vb = host_quant_group32_q3_vec(v, &g_xb_q3_sc[t][g], &g_xb_q3_sum_x7[t][g]);
                acc0 = Q6_V_valign_VVR(vb, acc0, 8);
                acc1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 8), acc1, 8);
                acc2 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc2, 8);
                acc3 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 24), acc3, 8);
            }
            vt[(g16 << 2) + 0u] = acc0;
            vt[(g16 << 2) + 1u] = acc1;
            vt[(g16 << 2) + 2u] = acc2;
            vt[(g16 << 2) + 3u] = acc3;
        }
        for (uint32_t g = n_groups; g < pad_g; g++) {
            g_xb_q3_sc[t][g] = 0;
            g_xb_q3_sum_x7[t][g] = 0;
        }
    }
}

// ============================================================================
// Pre-change OLD Q3_G32 HVX reference (for old-vs-new bit-identity audit!)
// ============================================================================
static inline void old_hvx_q3_unpack4(
    HVX_Vector p, HVX_Vector hi_b, HVX_Vector v_03, HVX_Vector v_04,
    HVX_Vector *w0, HVX_Vector *w1, HVX_Vector *w2, HVX_Vector *w3
) {
    *w0 = Q6_V_vor_VV(Q6_V_vand_VV(p, v_03), Q6_V_vand_VV(Q6_Vh_vasl_VhR(hi_b, 2), v_04));
    *w1 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p, 2), v_03), Q6_V_vand_VV(Q6_Vh_vasl_VhR(hi_b, 1), v_04));
    *w2 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p, 4), v_03), Q6_V_vand_VV(hi_b, v_04));
    *w3 = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(p, 6), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(hi_b, 1), v_04));
}

static void old_q3_gemv_ref(
    const uint8_t *lo2_all, const uint8_t *hi1_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, float *out
) {
    uint32_t lo2_stride = cols >> 2, hi1_stride = cols >> 3, n_groups = cols >> 5;
    uint32_t n_hvx = cols >> 9, n_sb = n_hvx >> 2, rem = n_hvx & 3u;
    const HVX_Vector *xq0 = (const HVX_Vector *)g_ctx.x_q3[0];
    const HVX_Vector *xq1 = (const HVX_Vector *)g_ctx.x_q3[1];
    const HVX_Vector *xq2 = (const HVX_Vector *)g_ctx.x_q3[2];
    const HVX_Vector *xq3 = (const HVX_Vector *)g_ctx.x_q3[3];
    const HVX_Vector *xsc = (const HVX_Vector *)g_ctx.x_q3_sc_hf;
    const HVX_Vector *xsum = (const HVX_Vector *)g_ctx.x_q3_sum_x7;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03), v_04 = Q6_Vb_vsplat_R(0x04), v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
    for (uint32_t r = 0; r < rows; r++) {
        const HVX_Vector *qv = (const HVX_Vector *)(lo2_all + (size_t)r * lo2_stride);
        const uint8_t *hi_row = hi1_all + (size_t)r * hi1_stride;
        const uint16_t *sc_row = sc_all + (size_t)r * n_groups;
        HVX_Vector acc = v_zero;
        for (uint32_t sb = 0; sb < n_sb; sb++) {
            uint32_t b = sb << 2, h = sb << 1;
            HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hvx_load_unaligned(hi_row + ((size_t)(h + 0u) << 7)), v_0f);
            HVX_Vector w0, w1, w2, w3;
            old_hvx_q3_unpack4(qv[b + 0u], Q6_V_lo_W(hp0), v_03, v_04, &w0, &w1, &w2, &w3);
            HVX_Vector d0 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u]);
            old_hvx_q3_unpack4(qv[b + 1u], Q6_V_hi_W(hp0), v_03, v_04, &w0, &w1, &w2, &w3);
            HVX_Vector d1 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u]);
            HVX_Vector dl = hvx_deal_add_w(d1, d0);
            dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xsum[h + 0u]);

            HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hvx_load_unaligned(hi_row + ((size_t)(h + 1u) << 7)), v_0f);
            old_hvx_q3_unpack4(qv[b + 2u], Q6_V_lo_W(hp1), v_03, v_04, &w0, &w1, &w2, &w3);
            HVX_Vector d2 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u]);
            old_hvx_q3_unpack4(qv[b + 3u], Q6_V_hi_W(hp1), v_03, v_04, &w0, &w1, &w2, &w3);
            HVX_Vector d3 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xq0[b + 3u], xq1[b + 3u], xq2[b + 3u], xq3[b + 3u]);
            HVX_Vector dh = hvx_deal_add_w(d3, d2);
            dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xsum[h + 1u]);
            acc = hvx_q3_fold64(acc, dl, dh, hvx_load_unaligned(sc_row + (sb << 6)), xsc[sb]);
        }
        if (rem > 0u) {
            uint32_t b = n_sb << 2, h = n_sb << 1;
            HVX_Vector h0_pad = v_zero, h1_pad = v_zero;
            memcpy(h0_pad.b, hi_row + ((size_t)h << 7), (rem >= 2u) ? 128u : 64u);
            HVX_VectorPair hp0 = hvx_q3_unpack_hi1(h0_pad, v_0f);
            HVX_Vector w0, w1, w2, w3;
            old_hvx_q3_unpack4(qv[b + 0u], Q6_V_lo_W(hp0), v_03, v_04, &w0, &w1, &w2, &w3);
            HVX_Vector d0 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u]);
            HVX_Vector d1 = v_zero;
            if (rem >= 2u) {
                old_hvx_q3_unpack4(qv[b + 1u], Q6_V_hi_W(hp0), v_03, v_04, &w0, &w1, &w2, &w3);
                d1 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u]);
            }
            HVX_Vector dl = hvx_deal_add_w(d1, d0);
            dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xsum[h + 0u]);
            HVX_Vector dh = v_zero;
            if (rem == 3u) {
                memcpy(h1_pad.b, hi_row + ((size_t)(h + 1u) << 7), 64u);
                HVX_VectorPair hp1 = hvx_q3_unpack_hi1(h1_pad, v_0f);
                old_hvx_q3_unpack4(qv[b + 2u], Q6_V_lo_W(hp1), v_03, v_04, &w0, &w1, &w2, &w3);
                HVX_Vector d2 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u]);
                dh = hvx_deal_add_w(v_zero, d2);
                dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xsum[h + 1u]);
            }
            HVX_Vector w_sc_pad = v_zero;
            memcpy(w_sc_pad.b, sc_row + (n_sb << 6), (size_t)rem * 32u);
            acc = hvx_q3_fold64(acc, dl, dh, w_sc_pad, xsc[n_sb]);
        }
        out[r] = hvx_reduce_qf32_scalar(acc);
    }
}

static void old_q3_gemm_batch_ref(
    const uint8_t *lo2_all, const uint8_t *hi1_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out
) {
    uint32_t lo2_stride = cols >> 2, hi1_stride = cols >> 3, n_groups = cols >> 5;
    uint32_t n_hvx = cols >> 9, n_sb = n_hvx >> 2, rem = n_hvx & 3u;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03), v_04 = Q6_Vb_vsplat_R(0x04), v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
    for (uint32_t t = 0; t < batch; t++) {
        const HVX_Vector *xt = (const HVX_Vector *)(g_ctx.xb_q3_vtcm + (size_t)t * XB_Q3_STRIDE_BYTES);
        const HVX_Vector *xs = (const HVX_Vector *)g_xb_q3_sum_x7[t];
        const HVX_Vector *xc = (const HVX_Vector *)g_xb_q3_sc[t];
        for (uint32_t r = 0; r < rows; r++) {
            const HVX_Vector *qv = (const HVX_Vector *)(lo2_all + (size_t)r * lo2_stride);
            const uint8_t *hi_row = hi1_all + (size_t)r * hi1_stride;
            const uint16_t *sc_row = sc_all + (size_t)r * n_groups;
            HVX_Vector acc = v_zero;
            for (uint32_t sb = 0; sb < n_sb; sb++) {
                uint32_t b = sb << 2, h = sb << 1, xb = b << 2;
                HVX_Vector w_sc = hvx_load_unaligned(sc_row + (sb << 6));
                // Pre-change half-32-fold #1 (is_hi=0)
                HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hvx_load_unaligned(hi_row + ((size_t)(h + 0u) << 7)), v_0f);
                HVX_Vector w0, w1, w2, w3;
                old_hvx_q3_unpack4(qv[b + 0u], Q6_V_lo_W(hp0), v_03, v_04, &w0, &w1, &w2, &w3);
                HVX_Vector d0 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt[xb + 0u], xt[xb + 1u], xt[xb + 2u], xt[xb + 3u]);
                old_hvx_q3_unpack4(qv[b + 1u], Q6_V_hi_W(hp0), v_03, v_04, &w0, &w1, &w2, &w3);
                HVX_Vector d1 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt[xb + 4u], xt[xb + 5u], xt[xb + 6u], xt[xb + 7u]);
                HVX_Vector dl = hvx_deal_add_w(d1, d0);
                dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs[h + 0u]);
                acc = hvx_q3_fold64(acc, dl, v_zero, w_sc, xc[sb]);

                // Pre-change half-32-fold #2 (is_hi=1)
                HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hvx_load_unaligned(hi_row + ((size_t)(h + 1u) << 7)), v_0f);
                old_hvx_q3_unpack4(qv[b + 2u], Q6_V_lo_W(hp1), v_03, v_04, &w0, &w1, &w2, &w3);
                HVX_Vector d2 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt[xb + 8u], xt[xb + 9u], xt[xb + 10u], xt[xb + 11u]);
                old_hvx_q3_unpack4(qv[b + 3u], Q6_V_hi_W(hp1), v_03, v_04, &w0, &w1, &w2, &w3);
                HVX_Vector d3 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt[xb + 12u], xt[xb + 13u], xt[xb + 14u], xt[xb + 15u]);
                HVX_Vector dh = hvx_deal_add_w(d3, d2);
                dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs[h + 1u]);
                acc = hvx_q3_fold64(acc, v_zero, dh, w_sc, xc[sb]);
            }
            if (rem > 0u) {
                uint32_t b = n_sb << 2, h = n_sb << 1, xb = b << 2;
                HVX_Vector w_sc_pad = v_zero;
                memcpy(w_sc_pad.b, sc_row + (n_sb << 6), (size_t)rem * 32u);
                HVX_Vector h0_pad = v_zero;
                memcpy(h0_pad.b, hi_row + ((size_t)h << 7), (rem >= 2u) ? 128u : 64u);
                HVX_VectorPair hp0 = hvx_q3_unpack_hi1(h0_pad, v_0f);
                HVX_Vector w0, w1, w2, w3;
                old_hvx_q3_unpack4(qv[b + 0u], Q6_V_lo_W(hp0), v_03, v_04, &w0, &w1, &w2, &w3);
                HVX_Vector d0 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt[xb + 0u], xt[xb + 1u], xt[xb + 2u], xt[xb + 3u]);
                HVX_Vector d1 = v_zero;
                if (rem >= 2u) {
                    old_hvx_q3_unpack4(qv[b + 1u], Q6_V_hi_W(hp0), v_03, v_04, &w0, &w1, &w2, &w3);
                    d1 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt[xb + 4u], xt[xb + 5u], xt[xb + 6u], xt[xb + 7u]);
                }
                HVX_Vector dl = hvx_deal_add_w(d1, d0);
                dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), xs[h + 0u]);
                acc = hvx_q3_fold64(acc, dl, v_zero, w_sc_pad, xc[n_sb]);
                if (rem == 3u) {
                    HVX_Vector h1_pad = v_zero;
                    memcpy(h1_pad.b, hi_row + ((size_t)(h + 1u) << 7), 64u);
                    HVX_VectorPair hp1 = hvx_q3_unpack_hi1(h1_pad, v_0f);
                    old_hvx_q3_unpack4(qv[b + 2u], Q6_V_lo_W(hp1), v_03, v_04, &w0, &w1, &w2, &w3);
                    HVX_Vector d2 = hvx_q3_dot16_unpacked(w0, w1, w2, w3, xt[xb + 8u], xt[xb + 9u], xt[xb + 10u], xt[xb + 11u]);
                    HVX_Vector dh = hvx_deal_add_w(v_zero, d2);
                    dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), xs[h + 1u]);
                    acc = hvx_q3_fold64(acc, v_zero, dh, w_sc_pad, xc[n_sb]);
                }
            }
            out[(size_t)t * rows + r] = hvx_reduce_qf32_scalar(acc);
        }
    }
}

// Exact `aegon-core` scalar Q3_G32 reference (matches `quantize_matrix_q3_g32` + `q3_g32_gemv`)
static void cpu_q3_g32_gemv_ref(
    const uint8_t *lo2_all, const uint8_t *hi1_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, const float *x, float *out
) {
    uint32_t n_groups = cols >> 5;
    uint32_t lo2_stride = cols >> 2, hi1_stride = cols >> 3;
    int8_t *xq = (int8_t *)malloc(cols);
    float *xsc = (float *)malloc((size_t)n_groups * sizeof(float));
    int32_t *xsum = (int32_t *)malloc((size_t)n_groups * sizeof(int32_t));
    for (uint32_t g = 0; g < n_groups; g++) {
        float amax = 0.0f;
        for (uint32_t i = 0; i < 32u; i++) {
            float a = fabsf(x[g * 32u + i]);
            if (a > amax) amax = a;
        }
        float s = amax > 0.0f ? (amax / 127.0f) : 0.0f;
        float inv = s > 0.0f ? (1.0f / s) : 0.0f;
        xsc[g] = s;
        int32_t sum = 0;
        for (uint32_t i = 0; i < 32u; i++) {
            float qf = x[g * 32u + i] * inv;
            int32_t qi = (int32_t)roundf(qf);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            xq[g * 32u + i] = (int8_t)qi;
            sum += qi;
        }
        xsum[g] = sum;
    }
    for (uint32_t r = 0; r < rows; r++) {
        const uint8_t *lo2_row = lo2_all + (size_t)r * lo2_stride;
        const uint8_t *hi1_row = hi1_all + (size_t)r * hi1_stride;
        const uint16_t *sc_row = sc_all + (size_t)r * n_groups;
        float acc = 0.0f;
        for (uint32_t g = 0; g < n_groups; g++) {
            float wsc = emu_f16_to_f32(sc_row[g]);
            int32_t dot_u3 = 0;
            for (uint32_t k = 0; k < 4u; k++) {
                uint8_t hb = hi1_row[g * 4u + k];
                uint32_t e = 2u * k, o = 2u * k + 1u;
                uint8_t le = lo2_row[g * 8u + e];
                uint8_t lo = lo2_row[g * 8u + o];
                uint8_t he0 = (hb >> 0) & 1u, he1 = (hb >> 1) & 1u, he2 = (hb >> 2) & 1u, he3 = (hb >> 3) & 1u;
                uint8_t ho0 = (hb >> 4) & 1u, ho1 = (hb >> 5) & 1u, ho2 = (hb >> 6) & 1u, ho3 = (hb >> 7) & 1u;
                dot_u3 += (int32_t)((le & 3u) | (he0 << 2)) * (int32_t)xq[g * 32u + e];
                dot_u3 += (int32_t)(((le >> 2) & 3u) | (he1 << 2)) * (int32_t)xq[g * 32u + e + 8u];
                dot_u3 += (int32_t)(((le >> 4) & 3u) | (he2 << 2)) * (int32_t)xq[g * 32u + e + 16u];
                dot_u3 += (int32_t)(((le >> 6) & 3u) | (he3 << 2)) * (int32_t)xq[g * 32u + e + 24u];
                dot_u3 += (int32_t)((lo & 3u) | (ho0 << 2)) * (int32_t)xq[g * 32u + o];
                dot_u3 += (int32_t)(((lo >> 2) & 3u) | (ho1 << 2)) * (int32_t)xq[g * 32u + o + 8u];
                dot_u3 += (int32_t)(((lo >> 4) & 3u) | (ho2 << 2)) * (int32_t)xq[g * 32u + o + 16u];
                dot_u3 += (int32_t)(((lo >> 6) & 3u) | (ho3 << 2)) * (int32_t)xq[g * 32u + o + 24u];
            }
            acc += ((float)dot_u3 - 3.5f * (float)xsum[g]) * wsc * xsc[g];
        }
        out[r] = acc;
    }
    free(xq);
    free(xsc);
    free(xsum);
}

static void host_fill_q3_matrix(
    uint8_t *lo2_all, uint8_t *hi1_all, uint16_t *sc_all,
    uint32_t rows, uint32_t cols
) {
    uint32_t lo2_stride = cols >> 2, hi1_stride = cols >> 3, n_groups = cols >> 5;
    for (uint32_t r = 0; r < rows; r++) {
        uint8_t *lo2_row = lo2_all + (size_t)r * lo2_stride;
        uint8_t *hi1_row = hi1_all + (size_t)r * hi1_stride;
        uint16_t *sc_row = sc_all + (size_t)r * n_groups;
        for (uint32_t g = 0; g < n_groups; g++) {
            float blk[32];
            float amax = 0.0f;
            for (uint32_t i = 0; i < 32u; i++) {
                uint32_t idx = (r * cols + g * 32u + i);
                uint32_t h = (idx * 1664525u + 1013904223u) >> 16;
                float v = ((float)(h & 0xffu) / 128.0f - 1.0f) * 0.08f;
                blk[i] = v;
                float a = fabsf(v);
                if (a > amax) amax = a;
            }
            float base_s = amax / 3.5f;
            uint16_t sc_h = f32_to_f16_bits(base_s);
            float s = emu_f16_to_f32(sc_h);
            sc_row[g] = sc_h;
            uint8_t u3[32];
            float inv = s > 0.0f ? (1.0f / s) : 0.0f;
            for (uint32_t i = 0; i < 32u; i++) {
                float q = roundf(blk[i] * inv + 3.5f);
                if (q < 0.0f) q = 0.0f;
                if (q > 7.0f) q = 7.0f;
                u3[i] = (uint8_t)q;
            }
            for (uint32_t j = 0; j < 8u; j++) {
                lo2_row[g * 8u + j] = (uint8_t)((u3[j] & 3u)
                    | ((u3[j + 8u] & 3u) << 2)
                    | ((u3[j + 16u] & 3u) << 4)
                    | ((u3[j + 24u] & 3u) << 6));
            }
            for (uint32_t k = 0; k < 4u; k++) {
                uint32_t e = 2u * k, o = 2u * k + 1u;
                uint8_t lo_nib = (uint8_t)(((u3[e] >> 2) & 1u)
                    | (((u3[e + 8u] >> 2) & 1u) << 1)
                    | (((u3[e + 16u] >> 2) & 1u) << 2)
                    | (((u3[e + 24u] >> 2) & 1u) << 3));
                uint8_t hi_nib = (uint8_t)(((u3[o] >> 2) & 1u)
                    | (((u3[o + 8u] >> 2) & 1u) << 1)
                    | (((u3[o + 16u] >> 2) & 1u) << 2)
                    | (((u3[o + 24u] >> 2) & 1u) << 3));
                hi1_row[g * 4u + k] = (uint8_t)(lo_nib | (hi_nib << 4));
            }
        }
    }
}

static void host_fill_canary(uint32_t *buf, size_t n_floats) {
    for (size_t i = 0; i < HOST_CANARY_FLOATS; i++) buf[i] = HOST_CANARY_BITS;
    memset(buf + HOST_CANARY_FLOATS, 0, n_floats * sizeof(uint32_t));
    for (size_t i = 0; i < HOST_CANARY_FLOATS; i++) buf[HOST_CANARY_FLOATS + n_floats + i] = HOST_CANARY_BITS;
}

static int host_check_canary(const uint32_t *buf, size_t n_floats, const char *label) {
    for (size_t i = 0; i < HOST_CANARY_FLOATS; i++) {
        if (buf[i] != HOST_CANARY_BITS) {
            fprintf(stderr, "CANARY UNDERFLOW in %s at pre[%zu]=0x%08x\n", label, i, buf[i]);
            return -1;
        }
        if (buf[HOST_CANARY_FLOATS + n_floats + i] != HOST_CANARY_BITS) {
            fprintf(stderr, "CANARY OVERFLOW in %s at post[%zu]=0x%08x\n", label, i, buf[HOST_CANARY_FLOATS + n_floats + i]);
            return -1;
        }
    }
    return 0;
}

static void *xaligned_alloc(size_t align, size_t size) {
    size_t sz = (size + align - 1u) & ~(align - 1u);
    void *p = NULL;
    if (posix_memalign(&p, align, sz ? sz : align) != 0) {
        fprintf(stderr, "posix_memalign failed\n");
        exit(2);
    }
    memset(p, 0, sz ? sz : align);
    return p;
}

static void read_exact(void *buf, size_t n) {
    if (n == 0) return;
    if (fread(buf, 1, n, stdin) != n) {
        fprintf(stderr, "unexpected EOF reading %zu bytes\n", n);
        exit(3);
    }
}

static void write_exact(const void *buf, size_t n) {
    if (n == 0) return;
    if (fwrite(buf, 1, n, stdout) != n) {
        fprintf(stderr, "write failed for %zu bytes\n", n);
        exit(4);
    }
}

// Protocol (little-endian):
//   op == 1 (FWHT):
//     in:  u32 op, u32 cols, u32 had_log2, f32[cols] x
//     out: f32[cols] y
//   op == 2 (Q2_G32 GEMV with fused FWHT, testing aligned + mod32 + safe tail!):
//     in:  u32 op, u32 rows, u32 cols, u32 had_log2, u32 sc_off, u32 mat_bytes,
//          u8[mat_bytes] mat, f32[cols] x
//     out: f32[rows] y
//   op == 3 (Q2_G64 GEMV with fused FWHT, testing aligned + mod16 + safe tail!):
//     in:  u32 op, u32 rows, u32 cols, u32 had_log2, u32 sc_off, u32 mat_bytes,
//          u8[mat_bytes] mat, f32[cols] x
//     out: f32[rows] y
//   op == 6 (Q3_G32 GEMV / Batched GEMM via REAL `q3_g32_hvx.inc` kernels):
//     in:  u32 op, u32 rows, u32 cols, u32 batch, u32 hi1_off, u32 sc_off, u32 mat_bytes,
//          u8[mat_bytes] mat, f32[batch * cols] x
//     out: f32[batch * rows] y
//   CLI `--self-test-q3`:
//     Exhaustively verifies REAL `q3_g32_hvx.inc` (DDR + VTCM) vs pre-change OLD Q3 reference
//     vs `aegon-core` scalar CPU reference across cols {1536, 2560, 6144, 10240, 2048, 1024, 3072, 512, 3584},
//     even & odd row counts, B={1, 2, 3, 4, 8, 32}, with front/back OOB canaries!
static void host_run_q3_gemv_ddr(
    const uint8_t *lo2_all, const uint8_t *hi1_all, const uint16_t *sc_all,
    float *out, uint32_t rows, uint32_t cols, uint64_t *pad64
) {
    uint32_t lo2_stride = cols >> 2, hi1_stride = cols >> 3, n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1;
    uint32_t rem = (cols >> 9) & 3u;
    if (rem == 0u) {
        run_q3_gemv_2row_even_aligned(lo2_all, hi1_all, sc_all, out, 0u, rows, cols, 1u);
        return;
    }
    HVX_Vector v_tail_mask = hvx_make_tail_mask_q3_pad(rem, pad64);
    uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
    uint32_t r1_fast = (rows > tail_safe) ? (rows - tail_safe) : 0u;
    uint32_t r1_even = r1_fast & ~1u;
    if (r1_even > 0u) {
        if (rem == 2u) {
            run_q3_gemv_2row_even_rem2(lo2_all, hi1_all, sc_all, out, 0u, r1_even, cols, v_tail_mask, 1u);
        } else {
            run_q3_gemv_2row_odd_paired(lo2_all, hi1_all, sc_all, out, 0u, r1_even, cols, v_tail_mask, 1u);
        }
    }
    for (uint32_t r = r1_even; r < rows; r++) {
        out[r] = hvx_q3g32_dot_row_safe(
            lo2_all + (size_t)r * lo2_stride,
            hi1_all + (size_t)r * hi1_stride,
            sc_all  + (size_t)r * n_groups,
            cols, pad64
        );
    }
}

static uint32_t host_q3_r1_fast(uint32_t rows, uint32_t cols) {
    uint32_t rem = (cols >> 9) & 3u;
    if (rem == 0u) return rows;
    uint32_t sc_row_bytes = (cols >> 5) << 1;
    uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
    return (rows > tail_safe) ? (rows - tail_safe) : 0u;
}

static int run_q3_self_test(void) {
    const uint32_t cols_list[] = { 1536u, 2560u, 6144u, 9216u, 10240u, 2048u, 4096u, 1024u, 3072u, 512u, 3584u };
    const uint32_t n_cols = (uint32_t)(sizeof(cols_list) / sizeof(cols_list[0]));
    const uint32_t batches[] = { 1u, 2u, 3u, 4u, 5u, 8u, 32u };
    const uint32_t n_batches = (uint32_t)(sizeof(batches) / sizeof(batches[0]));

    // Allocate persistent host-emu activation buffers (max cols = 10240 -> 320 groups, 20 g16)
    for (int q = 0; q < 4; q++) g_ctx.x_q3[q] = (int8_t *)xaligned_alloc(128, 32u * 128u);
    g_ctx.x_q3_sc_hf = (uint16_t *)xaligned_alloc(128, HOST_MAX_Q3_GROUPS * 2u);
    g_ctx.x_q3_sum_x7 = (int32_t *)xaligned_alloc(128, HOST_MAX_Q3_GROUPS * 4u);
    g_ctx.xb_q3_vtcm = (int8_t *)xaligned_alloc(128, (size_t)HOST_MAX_PREFILL_B * XB_Q3_STRIDE_BYTES);

    uint64_t __attribute__((aligned(128))) pad64[16];
    float worst_old_diff = 0.0f;
    float worst_vtcm_diff = 0.0f;
    float worst_cpu_diff = 0.0f;
    uint32_t total_cases = 0u;

    for (uint32_t ci = 0; ci < n_cols; ci++) {
        uint32_t cols = cols_list[ci];
        uint32_t lo2_stride = cols >> 2, hi1_stride = cols >> 3, n_groups = cols >> 5;
        uint32_t sc_row_bytes = n_groups << 1;

        const uint32_t rows_full[] = { 1u, 2u, 3u, 4u, 5u, 7u, 17u, 33u };
        const uint32_t rows_big[]  = { 1u, 2u, 3u, 5u, 17u };
        const uint32_t *rows_list = (cols >= 6144u) ? rows_big : rows_full;
        uint32_t n_rows = (cols >= 6144u) ? 5u : 8u;

        // Deterministic activations for up to 32 tokens
        float *x_all = (float *)xaligned_alloc(128, (size_t)HOST_MAX_PREFILL_B * cols * sizeof(float));
        for (uint32_t t = 0; t < HOST_MAX_PREFILL_B; t++) {
            for (uint32_t c = 0; c < cols; c++) {
                x_all[(size_t)t * cols + c] = sinf((float)c * 0.13f + (float)t * 0.71f) * 0.65f;
            }
        }
        host_quantize_act_q3_batch(x_all, HOST_MAX_PREFILL_B, cols);

        for (uint32_t ri = 0; ri < n_rows; ri++) {
            uint32_t rows = rows_list[ri];
            // Exact tight DDR plane buffers (zero trailing slack -> ASan catches ANY OOB read!)
            size_t lo2_bytes = (size_t)rows * lo2_stride;
            size_t hi1_bytes = (size_t)rows * hi1_stride;
            size_t sc_bytes  = (size_t)rows * sc_row_bytes;
            uint8_t  *lo2_ddr = (uint8_t *)xaligned_alloc(128, lo2_bytes);
            uint8_t  *hi1_ddr = (uint8_t *)xaligned_alloc(128, hi1_bytes);
            uint16_t *sc_ddr  = (uint16_t *)xaligned_alloc(128, sc_bytes);
            host_fill_q3_matrix(lo2_ddr, hi1_ddr, sc_ddr, rows, cols);

            // VTCM padded copies (>= 1024 B tail padding, matching UDMA VTCM slot layout)
            uint8_t  *lo2_vtcm = (uint8_t *)xaligned_alloc(128, lo2_bytes + 1024u);
            uint8_t  *hi1_vtcm = (uint8_t *)xaligned_alloc(128, hi1_bytes + 1024u);
            uint16_t *sc_vtcm  = (uint16_t *)xaligned_alloc(128, sc_bytes + 1024u);
            memcpy(lo2_vtcm, lo2_ddr, lo2_bytes);
            memcpy(hi1_vtcm, hi1_ddr, hi1_bytes);
            memcpy(sc_vtcm,  sc_ddr,  sc_bytes);
            // Poison VTCM tail padding with non-zero bytes to prove v_mask* zeroes unused scale lanes!
            memset(sc_vtcm + (sc_bytes / 2u), 0x5A, 1024u);

            // Exact single-row HVX reference for every token t=0..31 AND CPU scalar reference!
            float *y_single_all = (float *)xaligned_alloc(128, (size_t)HOST_MAX_PREFILL_B * rows * sizeof(float));
            float *y_cpu_all = (float *)xaligned_alloc(128, (size_t)HOST_MAX_PREFILL_B * rows * sizeof(float));
            for (uint32_t t = 0; t < HOST_MAX_PREFILL_B; t++) {
                host_quantize_act_q3_single(x_all + (size_t)t * cols, cols);
                host_run_q3_gemv_ddr(lo2_ddr, hi1_ddr, sc_ddr, y_single_all + (size_t)t * rows, rows, cols, pad64);
                cpu_q3_g32_gemv_ref(lo2_ddr, hi1_ddr, sc_ddr, rows, cols, x_all + (size_t)t * cols, y_cpu_all + (size_t)t * rows);
            }
            host_quantize_act_q3_single(x_all, cols);

            uint32_t *y_new_buf  = (uint32_t *)malloc((HOST_MAX_PREFILL_B * rows + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
            uint32_t *y_vtcm_buf = (uint32_t *)malloc((HOST_MAX_PREFILL_B * rows + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
            float *y_old = (float *)malloc((size_t)HOST_MAX_PREFILL_B * rows * sizeof(float));

            for (uint32_t bi = 0; bi < n_batches; bi++) {
                uint32_t batch = batches[bi];
                if (cols >= 6144u && rows > 5u && batch == 32u) continue;

                size_t n_out = (size_t)batch * rows;
                host_fill_canary(y_new_buf, n_out);
                host_fill_canary(y_vtcm_buf, n_out);
                float *y_new  = (float *)(y_new_buf  + HOST_CANARY_FLOATS);
                float *y_vtcm = (float *)(y_vtcm_buf + HOST_CANARY_FLOATS);

                if (batch == 1u) {
                    host_run_q3_gemv_ddr(lo2_ddr, hi1_ddr, sc_ddr, y_new, rows, cols, pad64);
                    run_q3_gemv_subblock_vtcm(lo2_vtcm, hi1_vtcm, sc_vtcm, y_vtcm, rows, cols, pad64);
                    old_q3_gemv_ref(lo2_ddr, hi1_ddr, sc_ddr, rows, cols, y_old);
                } else {
                    uint32_t r1_fast = host_q3_r1_fast(rows, cols);
                    run_q3_gemm_batch_range_core(lo2_ddr, hi1_ddr, sc_ddr, y_new, rows, 0u, rows, r1_fast, cols, batch, pad64, 1u);
                    run_q3_gemm_batch_range_core(lo2_vtcm, hi1_vtcm, sc_vtcm, y_vtcm, rows, 0u, rows, rows, cols, batch, pad64, 0u);
                    old_q3_gemm_batch_ref(lo2_ddr, hi1_ddr, sc_ddr, rows, cols, batch, y_old);
                }

                char label[128];
                snprintf(label, sizeof(label), "Q3 [%ux%u] B=%u", rows, cols, batch);
                if (host_check_canary(y_new_buf, n_out, label) != 0 ||
                    host_check_canary(y_vtcm_buf, n_out, label) != 0) {
                    return 10;
                }

                // STRICT 0-BIT IDENTITY CHECK: batched DDR & VTCM row t MUST equal single-row HVX bit-for-bit!
                for (size_t i = 0; i < n_out; i++) {
                    uint32_t b_ref, b_ddr, b_vtcm;
                    memcpy(&b_ref,  &y_single_all[i], 4u);
                    memcpy(&b_ddr,  &y_new[i],        4u);
                    memcpy(&b_vtcm, &y_vtcm[i],       4u);
                    if (b_ddr != b_ref || b_vtcm != b_ref) {
                        fprintf(stderr, "BIT-EXACT FAIL %s idx=%zu (t=%zu,r=%zu): single=0x%08x (%.9g) ddr=0x%08x (%.9g) vtcm=0x%08x (%.9g)\n",
                            label, i, i / rows, i % rows, b_ref, y_single_all[i], b_ddr, y_new[i], b_vtcm, y_vtcm[i]);
                        return 12;
                    }
                }

                float max_old = 0.0f, max_vtcm = 0.0f, max_cpu = 0.0f;
                for (size_t i = 0; i < n_out; i++) {
                    float d_old = fabsf(y_new[i] - y_old[i]);
                    float d_vt  = fabsf(y_new[i] - y_vtcm[i]);
                    float d_cpu = fabsf(y_new[i] - y_cpu_all[i]);
                    if (d_old > max_old) max_old = d_old;
                    if (d_vt > max_vtcm) max_vtcm = d_vt;
                    if (d_cpu > max_cpu) max_cpu = d_cpu;
                }
                if (max_old > worst_old_diff) worst_old_diff = max_old;
                if (max_vtcm > worst_vtcm_diff) worst_vtcm_diff = max_vtcm;
                if (max_cpu > worst_cpu_diff) worst_cpu_diff = max_cpu;

                if (max_old > 1e-6f || max_vtcm > 0.0f || max_cpu > 0.0006f) {
                    fprintf(stderr, "FAIL %s: diff_old=%.9f diff_vtcm=%.9f diff_cpu=%.6f\n",
                        label, max_old, max_vtcm, max_cpu);
                    return 11;
                }
                total_cases++;
            }

            free(y_new_buf); free(y_vtcm_buf); free(y_old); free(y_single_all); free(y_cpu_all);
            free(lo2_ddr); free(hi1_ddr); free(sc_ddr);
            free(lo2_vtcm); free(hi1_vtcm); free(sc_vtcm);
        }
        free(x_all);
    }

    // Verify all 4 dense models' exact full shapes (rows x cols) at B = 2, 3, 4 bit-for-bit!
    const uint32_t dense_shapes[][2] = {
        { 2560u, 10240u }, { 10240u, 2560u },
        { 6144u, 1536u },  { 1536u, 6144u },
        { 2048u, 6144u },  { 6144u, 2048u },
        { 9216u, 2560u },  { 2560u, 9216u },
        { 2048u, 2560u },  { 4096u, 2560u }, { 512u, 1536u },
    };
    const uint32_t n_dense = (uint32_t)(sizeof(dense_shapes) / sizeof(dense_shapes[0]));
    for (uint32_t si = 0; si < n_dense; si++) {
        uint32_t rows = dense_shapes[si][0], cols = dense_shapes[si][1];
        uint32_t lo2_stride = cols >> 2, hi1_stride = cols >> 3, n_groups = cols >> 5;
        uint32_t sc_row_bytes = n_groups << 1;
        size_t lo2_bytes = (size_t)rows * lo2_stride;
        size_t hi1_bytes = (size_t)rows * hi1_stride;
        size_t sc_bytes  = (size_t)rows * sc_row_bytes;
        uint8_t  *lo2 = (uint8_t *)xaligned_alloc(128, lo2_bytes);
        uint8_t  *hi1 = (uint8_t *)xaligned_alloc(128, hi1_bytes);
        uint16_t *sc  = (uint16_t *)xaligned_alloc(128, sc_bytes);
        host_fill_q3_matrix(lo2, hi1, sc, rows, cols);

        float *x_all = (float *)xaligned_alloc(128, 4u * (size_t)cols * sizeof(float));
        for (uint32_t t = 0; t < 4u; t++) {
            for (uint32_t c = 0; c < cols; c++) {
                x_all[(size_t)t * cols + c] = sinf((float)c * 0.17f + (float)t * 1.13f) * 0.7f;
            }
        }
        host_quantize_act_q3_batch(x_all, 4u, cols);

        float *y_ref = (float *)xaligned_alloc(128, 4u * (size_t)rows * sizeof(float));
        for (uint32_t t = 0; t < 4u; t++) {
            host_quantize_act_q3_single(x_all + (size_t)t * cols, cols);
            host_run_q3_gemv_ddr(lo2, hi1, sc, y_ref + (size_t)t * rows, rows, cols, pad64);
        }

        uint32_t *y_buf = (uint32_t *)malloc((4u * (size_t)rows + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
        uint32_t r1_fast = host_q3_r1_fast(rows, cols);
        for (uint32_t batch = 2u; batch <= 4u; batch++) {
            size_t n_out = (size_t)batch * rows;
            host_fill_canary(y_buf, n_out);
            float *y = (float *)(y_buf + HOST_CANARY_FLOATS);
            run_q3_gemm_batch_range_core(lo2, hi1, sc, y, rows, 0u, rows, r1_fast, cols, batch, pad64, 1u);
            char label[128];
            snprintf(label, sizeof(label), "Q3_DENSE [%ux%u] B=%u", rows, cols, batch);
            if (host_check_canary(y_buf, n_out, label) != 0) return 10;
            for (size_t i = 0; i < n_out; i++) {
                uint32_t b_ref, b_got;
                memcpy(&b_ref, &y_ref[i], 4u);
                memcpy(&b_got, &y[i], 4u);
                if (b_got != b_ref) {
                    fprintf(stderr, "BIT-EXACT FAIL %s idx=%zu: ref=0x%08x got=0x%08x\n", label, i, b_ref, b_got);
                    return 13;
                }
            }
            total_cases++;
        }
        free(y_buf); free(y_ref); free(x_all); free(lo2); free(hi1); free(sc);
    }

    for (int q = 0; q < 4; q++) free(g_ctx.x_q3[q]);
    free(g_ctx.x_q3_sc_hf);
    free(g_ctx.x_q3_sum_x7);
    free(g_ctx.xb_q3_vtcm);

    printf("Q3_SELF_TEST PASS: %u cases (ALL 0-BIT EXACT vs single-row!) | worst_old_diff=%.9f | worst_vtcm_diff=%.9f | worst_cpu_diff=%.6f | canaries=OK\n",
        total_cases, worst_old_diff, worst_vtcm_diff, worst_cpu_diff);
    return 0;
}

static void host_fill_q4_matrix(uint8_t *qs, uint16_t *sc, uint32_t rows, uint32_t cols) {
    uint32_t q_stride = cols >> 1, n_groups = cols >> 5;
    uint32_t state = 0x9E3779B9u ^ (rows * 2654435761u) ^ (cols * 40503u);
    for (size_t i = 0; i < (size_t)rows * q_stride; i++) {
        state = state * 1664525u + 1013904223u;
        qs[i] = (uint8_t)(state >> 24);
    }
    for (size_t i = 0; i < (size_t)rows * n_groups; i++) {
        state = state * 1664525u + 1013904223u;
        float s = 0.005f + (float)((state >> 16) & 255u) * (0.04f / 255.0f);
        sc[i] = f32_to_f16_bits(s);
    }
}

static uint32_t host_q4_r1_fast(uint32_t rows, uint32_t cols) {
    uint32_t rem_hvx = (cols >> 8) & 7u;
    if (rem_hvx == 0u) return rows;
    uint32_t sc_row_bytes = (cols >> 5) << 1;
    uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
    return (rows > tail_safe) ? (rows - tail_safe) : 0u;
}

static int run_q4_self_test(void) {
    // Covers ALL rem_hvx 0..7 + every dense model column width (including PLE 256!)
    const uint32_t cols_list[] = { 256u, 512u, 768u, 1024u, 1280u, 1536u, 1792u, 2048u, 2560u, 3072u, 4096u, 6144u, 9216u, 10240u };
    const uint32_t n_cols = (uint32_t)(sizeof(cols_list) / sizeof(cols_list[0]));
    const uint32_t batches[] = { 1u, 2u, 3u, 4u, 5u, 8u };
    const uint32_t n_batches = (uint32_t)(sizeof(batches) / sizeof(batches[0]));

    g_ctx.x_lo = (int8_t *)xaligned_alloc(128, 16384u);
    g_ctx.x_hi = (int8_t *)xaligned_alloc(128, 16384u);
    g_ctx.x_sc_hf = (uint16_t *)xaligned_alloc(128, HOST_MAX_Q3_GROUPS * 2u);
    g_ctx.x_sum_x8 = (int32_t *)xaligned_alloc(128, HOST_MAX_Q3_GROUPS * 4u);
    g_ctx.xb_lohi_vtcm = (int8_t *)xaligned_alloc(128, (size_t)HOST_MAX_PREFILL_B * XB_LOHI_STRIDE_BYTES);

    uint64_t __attribute__((aligned(128))) sc_pad64[16];
    uint32_t total_cases = 0u;

    for (uint32_t ci = 0; ci < n_cols; ci++) {
        uint32_t cols = cols_list[ci];
        uint32_t q_stride = cols >> 1, n_groups = cols >> 5;
        uint32_t sc_row_bytes = n_groups << 1;
        uint32_t rem_hvx = (cols >> 8) & 7u;
        uint32_t rem_u64 = rem_hvx << 1;
        HVX_Vector v_tail_mask = Q6_V_vzero();
        if (rem_hvx > 0u) {
            *(HVX_Vector *)sc_pad64 = Q6_V_vzero();
            for (uint32_t k = 0; k < rem_u64; k++) sc_pad64[k] = ~0ULL;
            v_tail_mask = *(const HVX_Vector *)sc_pad64;
        }

        const uint32_t rows_full[] = { 1u, 2u, 3u, 4u, 5u, 7u, 17u, 33u };
        const uint32_t rows_big[]  = { 1u, 2u, 3u, 5u, 17u };
        const uint32_t *rows_list = (cols >= 6144u) ? rows_big : rows_full;
        uint32_t n_rows = (cols >= 6144u) ? 5u : 8u;

        float *x_all = (float *)xaligned_alloc(128, 8u * (size_t)cols * sizeof(float));
        for (uint32_t t = 0; t < 8u; t++) {
            for (uint32_t c = 0; c < cols; c++) {
                x_all[(size_t)t * cols + c] = sinf((float)c * 0.11f + (float)t * 0.83f) * 0.72f;
            }
        }
        host_quantize_act_q4_batch(x_all, 8u, cols);

        for (uint32_t ri = 0; ri < n_rows; ri++) {
            uint32_t rows = rows_list[ri];
            size_t q_bytes = (size_t)rows * q_stride;
            size_t s_bytes = (size_t)rows * sc_row_bytes;
            uint8_t  *qs_ddr = (uint8_t *)xaligned_alloc(128, q_bytes);
            uint16_t *sc_ddr = (uint16_t *)xaligned_alloc(128, s_bytes);
            host_fill_q4_matrix(qs_ddr, sc_ddr, rows, cols);

            uint8_t  *qs_vtcm = (uint8_t *)xaligned_alloc(128, q_bytes + 1024u);
            uint16_t *sc_vtcm = (uint16_t *)xaligned_alloc(128, s_bytes + 1024u);
            memcpy(qs_vtcm, qs_ddr, q_bytes);
            memcpy(sc_vtcm, sc_ddr, s_bytes);
            memset(sc_vtcm + (s_bytes / 2u), 0x5A, 1024u);

            float *y_single_all = (float *)xaligned_alloc(128, 8u * (size_t)rows * sizeof(float));
            for (uint32_t t = 0; t < 8u; t++) {
                host_quantize_act_q4_single(x_all + (size_t)t * cols, cols);
                run_q4_gemv_range_core(qs_ddr, sc_ddr, y_single_all + (size_t)t * rows, rows, 0u, rows, cols, sc_pad64);
            }

            uint32_t *y_ddr_buf  = (uint32_t *)malloc((8u * (size_t)rows + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
            uint32_t *y_vtcm_buf = (uint32_t *)malloc((8u * (size_t)rows + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
            uint32_t r1_fast = host_q4_r1_fast(rows, cols);

            for (uint32_t bi = 0; bi < n_batches; bi++) {
                uint32_t batch = batches[bi];
                size_t n_out = (size_t)batch * rows;
                host_fill_canary(y_ddr_buf, n_out);
                host_fill_canary(y_vtcm_buf, n_out);
                float *y_ddr  = (float *)(y_ddr_buf  + HOST_CANARY_FLOATS);
                float *y_vtcm = (float *)(y_vtcm_buf + HOST_CANARY_FLOATS);

                run_q4_gemm_batch_range_core(qs_ddr, sc_ddr, y_ddr, rows, 0u, rows, r1_fast, cols, batch, v_tail_mask, sc_pad64, 0u, 1u);
                run_q4_gemm_batch_range_core(qs_vtcm, sc_vtcm, y_vtcm, rows, 0u, rows, rows, cols, batch, v_tail_mask, sc_pad64, 0u, 0u);

                char label[128];
                snprintf(label, sizeof(label), "Q4 [%ux%u] B=%u", rows, cols, batch);
                if (host_check_canary(y_ddr_buf, n_out, label) != 0 ||
                    host_check_canary(y_vtcm_buf, n_out, label) != 0) {
                    return 20;
                }
                for (size_t i = 0; i < n_out; i++) {
                    uint32_t b_ref, b_ddr, b_vtcm;
                    memcpy(&b_ref,  &y_single_all[i], 4u);
                    memcpy(&b_ddr,  &y_ddr[i],        4u);
                    memcpy(&b_vtcm, &y_vtcm[i],       4u);
                    if (b_ddr != b_ref || b_vtcm != b_ref) {
                        fprintf(stderr, "BIT-EXACT FAIL %s idx=%zu (t=%zu,r=%zu): single=0x%08x (%.9g) ddr=0x%08x (%.9g) vtcm=0x%08x (%.9g)\n",
                            label, i, i / rows, i % rows, b_ref, y_single_all[i], b_ddr, y_ddr[i], b_vtcm, y_vtcm[i]);
                        return 21;
                    }
                }
                total_cases++;
            }
            free(y_ddr_buf); free(y_vtcm_buf); free(y_single_all);
            free(qs_ddr); free(sc_ddr); free(qs_vtcm); free(sc_vtcm);
        }
        free(x_all);
    }

    // Verify ALL 4 dense models' exact full shapes (including PLE 256 shapes!) at B = 2, 3, 4 bit-for-bit!
    const uint32_t dense_shapes[][2] = {
        { 2560u, 10240u }, { 10240u, 2560u },
        { 6144u, 1536u },  { 1536u, 6144u },
        { 2048u, 6144u },  { 6144u, 2048u },
        { 9216u, 2560u },  { 2560u, 9216u },
        { 2048u, 2560u },  { 4096u, 2560u }, { 512u, 1536u },
        { 1536u, 256u },   { 2560u, 256u },
    };
    const uint32_t n_dense = (uint32_t)(sizeof(dense_shapes) / sizeof(dense_shapes[0]));
    for (uint32_t si = 0; si < n_dense; si++) {
        uint32_t rows = dense_shapes[si][0], cols = dense_shapes[si][1];
        uint32_t q_stride = cols >> 1, n_groups = cols >> 5;
        uint32_t sc_row_bytes = n_groups << 1;
        uint32_t rem_hvx = (cols >> 8) & 7u, rem_u64 = rem_hvx << 1;
        HVX_Vector v_tail_mask = Q6_V_vzero();
        if (rem_hvx > 0u) {
            *(HVX_Vector *)sc_pad64 = Q6_V_vzero();
            for (uint32_t k = 0; k < rem_u64; k++) sc_pad64[k] = ~0ULL;
            v_tail_mask = *(const HVX_Vector *)sc_pad64;
        }
        uint8_t  *qs = (uint8_t *)xaligned_alloc(128, (size_t)rows * q_stride);
        uint16_t *sc = (uint16_t *)xaligned_alloc(128, (size_t)rows * sc_row_bytes);
        host_fill_q4_matrix(qs, sc, rows, cols);

        float *x_all = (float *)xaligned_alloc(128, 4u * (size_t)cols * sizeof(float));
        for (uint32_t t = 0; t < 4u; t++) {
            for (uint32_t c = 0; c < cols; c++) {
                x_all[(size_t)t * cols + c] = sinf((float)c * 0.19f + (float)t * 1.27f) * 0.7f;
            }
        }
        host_quantize_act_q4_batch(x_all, 4u, cols);

        float *y_ref = (float *)xaligned_alloc(128, 4u * (size_t)rows * sizeof(float));
        for (uint32_t t = 0; t < 4u; t++) {
            host_quantize_act_q4_single(x_all + (size_t)t * cols, cols);
            run_q4_gemv_range_core(qs, sc, y_ref + (size_t)t * rows, rows, 0u, rows, cols, sc_pad64);
        }

        uint32_t *y_buf = (uint32_t *)malloc((4u * (size_t)rows + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
        uint32_t r1_fast = host_q4_r1_fast(rows, cols);
        for (uint32_t batch = 2u; batch <= 4u; batch++) {
            size_t n_out = (size_t)batch * rows;
            host_fill_canary(y_buf, n_out);
            float *y = (float *)(y_buf + HOST_CANARY_FLOATS);
            run_q4_gemm_batch_range_core(qs, sc, y, rows, 0u, rows, r1_fast, cols, batch, v_tail_mask, sc_pad64, 0u, 1u);
            char label[128];
            snprintf(label, sizeof(label), "Q4_DENSE [%ux%u] B=%u", rows, cols, batch);
            if (host_check_canary(y_buf, n_out, label) != 0) return 20;
            for (size_t i = 0; i < n_out; i++) {
                uint32_t b_ref, b_got;
                memcpy(&b_ref, &y_ref[i], 4u);
                memcpy(&b_got, &y[i], 4u);
                if (b_got != b_ref) {
                    fprintf(stderr, "BIT-EXACT FAIL %s idx=%zu: ref=0x%08x got=0x%08x\n", label, i, b_ref, b_got);
                    return 22;
                }
            }
            total_cases++;
        }
        free(y_buf); free(y_ref); free(x_all); free(qs); free(sc);
    }

    // Verify fused batched GLU store packing (hvx_store_group32_q3 & hvx_store_group32_lohi per 4-group block)
    // is 100% byte-identical to batched valign packing (run_quant_q3_batch_common & run_quant_batch_slice)!
    {
        uint32_t cols = 2048u, n_groups = cols >> 5;
        float *x_all = (float *)xaligned_alloc(128, 4u * (size_t)cols * sizeof(float));
        for (uint32_t t = 0; t < 4u; t++) {
            for (uint32_t c = 0; c < cols; c++) x_all[(size_t)t * cols + c] = cosf((float)c * 0.23f + (float)t * 0.91f) * 1.1f;
        }
        // Q4 packing check
        host_quantize_act_q4_batch(x_all, 4u, cols);
        int8_t *q4_blk_buf = (int8_t *)xaligned_alloc(128, 4u * XB_LOHI_STRIDE_BYTES);
        for (uint32_t t = 0; t < 4u; t++) {
            uint8_t *base = (uint8_t *)(q4_blk_buf + (size_t)t * XB_LOHI_STRIDE_BYTES);
            for (uint32_t g = 0; g < n_groups; g++) {
                uint16_t sc_h = 0; int32_t sx8 = 0;
                HVX_Vector vb = host_quant_group32_q4_vec(hvx_load_unaligned(x_all + (size_t)t * cols + (g << 5)), &sc_h, &sx8);
                uint32_t g8 = g >> 3, r8 = g & 7u;
                uint8_t *vbase = base + (g8 << 8);
                uint32_t *plo = (uint32_t *)(vbase +   0u + (r8 << 4));
                uint32_t *phi = (uint32_t *)(vbase + 128u + (r8 << 4));
                plo[0] = (uint32_t)Q6_R_vextract_VR(vb, 0);
                plo[1] = (uint32_t)Q6_R_vextract_VR(vb, 4);
                plo[2] = (uint32_t)Q6_R_vextract_VR(vb, 8);
                plo[3] = (uint32_t)Q6_R_vextract_VR(vb, 12);
                phi[0] = (uint32_t)Q6_R_vextract_VR(vb, 16);
                phi[1] = (uint32_t)Q6_R_vextract_VR(vb, 20);
                phi[2] = (uint32_t)Q6_R_vextract_VR(vb, 24);
                phi[3] = (uint32_t)Q6_R_vextract_VR(vb, 28);
                if (sc_h != g_xb_sc[t][g] || sx8 != g_xb_sum[t][g]) {
                    fprintf(stderr, "Q4 GLU pack scale/sum mismatch at t=%u g=%u\n", t, g);
                    return 23;
                }
            }
            if (memcmp(q4_blk_buf + (size_t)t * XB_LOHI_STRIDE_BYTES,
                       g_ctx.xb_lohi_vtcm + (size_t)t * XB_LOHI_STRIDE_BYTES, cols) != 0) {
                fprintf(stderr, "Q4 GLU pack byte mismatch at t=%u\n", t);
                return 24;
            }
        }
        free(q4_blk_buf);
        // Q3 packing check
        g_ctx.xb_q3_vtcm = (int8_t *)xaligned_alloc(128, 4u * XB_Q3_STRIDE_BYTES);
        host_quantize_act_q3_batch(x_all, 4u, cols);
        int8_t *q3_blk_buf = (int8_t *)xaligned_alloc(128, 4u * XB_Q3_STRIDE_BYTES);
        for (uint32_t t = 0; t < 4u; t++) {
            uint8_t *base = (uint8_t *)(q3_blk_buf + (size_t)t * XB_Q3_STRIDE_BYTES);
            for (uint32_t g = 0; g < n_groups; g++) {
                uint16_t sc_h = 0; int32_t sx7 = 0;
                HVX_Vector vb = host_quant_group32_q3_vec(hvx_load_unaligned(x_all + (size_t)t * cols + (g << 5)), &sc_h, &sx7);
                uint32_t g16 = g >> 4, r16 = g & 15u;
                uint8_t *vbase = base + (g16 << 9);
                uint32_t *p0 = (uint32_t *)(vbase +   0u + (r16 << 3));
                uint32_t *p1 = (uint32_t *)(vbase + 128u + (r16 << 3));
                uint32_t *p2 = (uint32_t *)(vbase + 256u + (r16 << 3));
                uint32_t *p3 = (uint32_t *)(vbase + 384u + (r16 << 3));
                p0[0] = (uint32_t)Q6_R_vextract_VR(vb, 0);  p0[1] = (uint32_t)Q6_R_vextract_VR(vb, 4);
                p1[0] = (uint32_t)Q6_R_vextract_VR(vb, 8);  p1[1] = (uint32_t)Q6_R_vextract_VR(vb, 12);
                p2[0] = (uint32_t)Q6_R_vextract_VR(vb, 16); p2[1] = (uint32_t)Q6_R_vextract_VR(vb, 20);
                p3[0] = (uint32_t)Q6_R_vextract_VR(vb, 24); p3[1] = (uint32_t)Q6_R_vextract_VR(vb, 28);
                if (sc_h != g_xb_q3_sc[t][g] || sx7 != g_xb_q3_sum_x7[t][g]) {
                    fprintf(stderr, "Q3 GLU pack scale/sum mismatch at t=%u g=%u\n", t, g);
                    return 25;
                }
            }
            if (memcmp(q3_blk_buf + (size_t)t * XB_Q3_STRIDE_BYTES,
                       g_ctx.xb_q3_vtcm + (size_t)t * XB_Q3_STRIDE_BYTES, cols) != 0) {
                fprintf(stderr, "Q3 GLU pack byte mismatch at t=%u\n", t);
                return 26;
            }
        }
        free(q3_blk_buf); free(g_ctx.xb_q3_vtcm); g_ctx.xb_q3_vtcm = NULL;
        free(x_all);
        total_cases += 2u;
    }

    free(g_ctx.x_lo); free(g_ctx.x_hi);
    free(g_ctx.x_sc_hf); free(g_ctx.x_sum_x8);
    free(g_ctx.xb_lohi_vtcm);

    printf("Q4_SELF_TEST PASS: %u cases (ALL 0-BIT EXACT vs single-row + fused GLU pack exact!) | canaries=OK\n", total_cases);
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "--self-test-q3") == 0) {
        return run_q3_self_test();
    }
    if (argc > 1 && strcmp(argv[1], "--self-test-q4") == 0) {
        return run_q4_self_test();
    }
    uint32_t op = 0;
    if (fread(&op, 4, 1, stdin) != 1) return 1;

    if (op == 1u) {
        uint32_t hdr[2];
        read_exact(hdr, sizeof(hdr));
        uint32_t cols = hdr[0], had_log2 = hdr[1];
        float *x = (float *)xaligned_alloc(128, (size_t)cols * 4u);
        float *y = (float *)xaligned_alloc(128, (size_t)cols * 4u);
        read_exact(x, (size_t)cols * 4u);

        HVX_Vector *xv = (HVX_Vector *)x;
        HVX_Vector *yv = (HVX_Vector *)y;
        uint32_t n_v = cols >> 5;
        if (had_log2 == 7u) {
            for (uint32_t i = 0; i < n_v; i += 4u) {
                HVX_Vector v0 = xv[i], v1 = xv[i + 1u], v2 = xv[i + 2u], v3 = xv[i + 3u];
                hvx_fwht128_quad(&v0, &v1, &v2, &v3);
                yv[i] = v0; yv[i + 1u] = v1; yv[i + 2u] = v2; yv[i + 3u] = v3;
            }
        } else if (had_log2 == 6u) {
            for (uint32_t i = 0; i < n_v; i += 2u) {
                HVX_Vector v0 = xv[i], v1 = xv[i + 1u];
                hvx_fwht64_pair(&v0, &v1);
                yv[i] = v0; yv[i + 1u] = v1;
            }
        } else {
            memcpy(y, x, (size_t)cols * 4u);
        }
        write_exact(y, (size_t)cols * 4u);
        free(x);
        free(y);
        return 0;
    }

    if (op == 2u) {
        uint32_t hdr[5];
        read_exact(hdr, sizeof(hdr));
        uint32_t rows = hdr[0], cols = hdr[1], had_log2 = hdr[2], sc_off = hdr[3], mat_bytes = hdr[4];
        uint8_t *mat = (uint8_t *)xaligned_alloc(128, mat_bytes);
        float *x = (float *)xaligned_alloc(128, (size_t)cols * 4u);
        float *y = (float *)xaligned_alloc(128, (size_t)rows * 4u);
        read_exact(mat, mat_bytes);
        read_exact(x, (size_t)cols * 4u);

        uint32_t n_groups = cols >> 5;
        uint32_t n_g16 = n_groups >> 4;
        uint32_t n_sb = n_g16 >> 2;
        uint32_t rem = n_g16 & 3u;
        uint32_t pad_g = (n_groups + 63u) & ~63u;

        int8_t *xq0 = (int8_t *)xaligned_alloc(128, (size_t)n_g16 * 128u);
        int8_t *xq1 = (int8_t *)xaligned_alloc(128, (size_t)n_g16 * 128u);
        int8_t *xq2 = (int8_t *)xaligned_alloc(128, (size_t)n_g16 * 128u);
        int8_t *xq3 = (int8_t *)xaligned_alloc(128, (size_t)n_g16 * 128u);
        uint16_t *xsc = (uint16_t *)xaligned_alloc(128, (size_t)pad_g * 2u);
        int32_t *xsum = (int32_t *)xaligned_alloc(128, (size_t)pad_g * 4u);

        hvx_quantize_act_q2g32_range(
            x, NULL, 0u, had_log2, 0u, n_g16,
            (HVX_Vector *)xq0, (HVX_Vector *)xq1, (HVX_Vector *)xq2, (HVX_Vector *)xq3,
            xsc, xsum
        );

        uint32_t q_stride = cols >> 2;
        uint32_t sc_row_bytes = n_groups << 1;
        const uint8_t *sc_bytes = mat + sc_off;
        const HVX_Vector *vx0 = (const HVX_Vector *)xq0;
        const HVX_Vector *vx1 = (const HVX_Vector *)xq1;
        const HVX_Vector *vx2 = (const HVX_Vector *)xq2;
        const HVX_Vector *vx3 = (const HVX_Vector *)xq3;
        const HVX_Vector *vxsc = (const HVX_Vector *)xsc;
        const HVX_Vector *vxsum = (const HVX_Vector *)xsum;
        HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
        HVX_Vector v_zero = Q6_V_vzero();
        HVX_Vector v_tail_mask = hvx_make_tail_mask_q3(rem);
        uint32_t tail_safe = (rem == 0u) ? 0u : ((128u + sc_row_bytes - 1u) / sc_row_bytes);
        uint32_t r_fast = (rows > tail_safe) ? (rows - tail_safe) : 0u;

        for (uint32_t r = 0; r < rows; r++) {
            const HVX_Vector *qv = (const HVX_Vector *)(mat + (size_t)r * q_stride);
            HVX_Vector acc;
            if (rem == 0u) {
                const HVX_Vector *scv = (const HVX_Vector *)(sc_bytes + (size_t)r * sc_row_bytes);
                acc = hvx_q2g32_dot_row_aligned_sb64(qv, scv, n_sb, vx0, vx1, vx2, vx3, vxsc, vxsum, v_03, v_zero);
            } else if (r < r_fast) {
                acc = hvx_q2g32_dot_row_mod32(qv, sc_bytes, (size_t)r * sc_row_bytes, n_g16, vx0, vx1, vx2, vx3, vxsc, vxsum, v_03, v_zero, v_tail_mask);
            } else {
                // Safe tail row (no over-read past sc_bytes end)
                acc = v_zero;
                const uint16_t *sc_row = (const uint16_t *)(sc_bytes + (size_t)r * sc_row_bytes);
                for (uint32_t sb = 0; sb < n_sb; sb++) {
                    uint32_t b = sb << 2, h = sb << 1;
                    HVX_Vector d0 = hvx_q2_dot16(qv[b + 0u], vx0[b + 0u], vx1[b + 0u], vx2[b + 0u], vx3[b + 0u], v_03);
                    HVX_Vector d1 = hvx_q2_dot16(qv[b + 1u], vx0[b + 1u], vx1[b + 1u], vx2[b + 1u], vx3[b + 1u], v_03);
                    HVX_Vector dl = hvx_deal_add_w(d1, d0);
                    dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), vxsum[h + 0u]);
                    HVX_Vector d2 = hvx_q2_dot16(qv[b + 2u], vx0[b + 2u], vx1[b + 2u], vx2[b + 2u], vx3[b + 2u], v_03);
                    HVX_Vector d3 = hvx_q2_dot16(qv[b + 3u], vx0[b + 3u], vx1[b + 3u], vx2[b + 3u], vx3[b + 3u], v_03);
                    HVX_Vector dh = hvx_deal_add_w(d3, d2);
                    dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), vxsum[h + 1u]);
                    HVX_Vector w_sc = hvx_load_unaligned(sc_row + (sb << 6));
                    acc = hvx_q3_fold64(acc, dl, dh, w_sc, vxsc[sb]);
                }
                uint32_t b = n_sb << 2, h = n_sb << 1;
                HVX_Vector d0 = hvx_q2_dot16(qv[b + 0u], vx0[b + 0u], vx1[b + 0u], vx2[b + 0u], vx3[b + 0u], v_03);
                HVX_Vector d1 = (rem >= 2u) ? hvx_q2_dot16(qv[b + 1u], vx0[b + 1u], vx1[b + 1u], vx2[b + 1u], vx3[b + 1u], v_03) : v_zero;
                HVX_Vector dl = hvx_deal_add_w(d1, d0);
                dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), vxsum[h + 0u]);
                HVX_Vector dh = v_zero;
                if (rem >= 3u) {
                    HVX_Vector d2 = hvx_q2_dot16(qv[b + 2u], vx0[b + 2u], vx1[b + 2u], vx2[b + 2u], vx3[b + 2u], v_03);
                    dh = hvx_deal_add_w(v_zero, d2);
                    dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), vxsum[h + 1u]);
                }
                HVX_Vector w_sc_pad = v_zero;
                memcpy(w_sc_pad.b, sc_row + (n_sb << 6), (size_t)rem * 32u);
                acc = hvx_q3_fold64(acc, dl, dh, w_sc_pad, vxsc[n_sb]);
            }
            y[r] = hvx_reduce_qf32_scalar(acc);
        }

        write_exact(y, (size_t)rows * 4u);
        free(mat); free(x); free(y);
        free(xq0); free(xq1); free(xq2); free(xq3); free(xsc); free(xsum);
        return 0;
    }

    if (op == 3u) {
        uint32_t hdr[5];
        read_exact(hdr, sizeof(hdr));
        uint32_t rows = hdr[0], cols = hdr[1], had_log2 = hdr[2], sc_off = hdr[3], mat_bytes = hdr[4];
        uint8_t *mat = (uint8_t *)xaligned_alloc(128, mat_bytes);
        float *x = (float *)xaligned_alloc(128, (size_t)cols * 4u);
        float *y = (float *)xaligned_alloc(128, (size_t)rows * 4u);
        read_exact(mat, mat_bytes);
        read_exact(x, (size_t)cols * 4u);

        uint32_t n_groups = cols >> 5;
        uint32_t n_g8 = cols >> 9;
        uint32_t rem = n_g8 & 3u;
        uint32_t pad_g = (n_groups + 63u) & ~63u;

        int8_t *xq0 = (int8_t *)xaligned_alloc(128, (size_t)n_g8 * 128u);
        int8_t *xq1 = (int8_t *)xaligned_alloc(128, (size_t)n_g8 * 128u);
        int8_t *xq2 = (int8_t *)xaligned_alloc(128, (size_t)n_g8 * 128u);
        int8_t *xq3 = (int8_t *)xaligned_alloc(128, (size_t)n_g8 * 128u);
        uint16_t *xsc = (uint16_t *)xaligned_alloc(128, (size_t)pad_g * 2u);
        int32_t *xsum_e = (int32_t *)xaligned_alloc(128, (size_t)(pad_g >> 1) * 4u);
        int32_t *xsum_o = (int32_t *)xaligned_alloc(128, (size_t)(pad_g >> 1) * 4u);

        hvx_quantize_act_q2g64_range(
            x, NULL, 0u, had_log2, 0u, n_g8,
            (HVX_Vector *)xq0, (HVX_Vector *)xq1, (HVX_Vector *)xq2, (HVX_Vector *)xq3,
            xsc, xsum_e, xsum_o
        );

        uint32_t q_stride = cols >> 2;
        uint32_t sc_row_bytes = (cols >> 6) << 1;
        const uint8_t *sc_bytes = mat + sc_off;
        const HVX_Vector *vx0 = (const HVX_Vector *)xq0;
        const HVX_Vector *vx1 = (const HVX_Vector *)xq1;
        const HVX_Vector *vx2 = (const HVX_Vector *)xq2;
        const HVX_Vector *vx3 = (const HVX_Vector *)xq3;
        const HVX_Vector *vxsc = (const HVX_Vector *)xsc;
        const HVX_Vector *vxse = (const HVX_Vector *)xsum_e;
        const HVX_Vector *vxso = (const HVX_Vector *)xsum_o;
        HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
        HVX_Vector v_zero = Q6_V_vzero();
        HVX_Vector v_tail_mask = hvx_make_tail_mask_q2g64(rem);
        uint32_t is_al4096 = ((cols & 4095u) == 0u);
        uint32_t tail_safe = is_al4096 ? 0u : ((256u + sc_row_bytes - 1u) / sc_row_bytes);
        uint32_t r_fast = (rows > tail_safe) ? (rows - tail_safe) : 0u;
        uint64_t __attribute__((aligned(128))) pad64[16];

        for (uint32_t r = 0; r < rows; r++) {
            const HVX_Vector *qv = (const HVX_Vector *)(mat + (size_t)r * q_stride);
            if (is_al4096) {
                const HVX_Vector *scv = (const HVX_Vector *)(sc_bytes + (size_t)r * sc_row_bytes);
                HVX_Vector acc = hvx_q2g64_dot_row_aligned_sb64(qv, scv, cols >> 12, vx0, vx1, vx2, vx3, vxsc, vxse, vxso, v_03, v_zero);
                y[r] = hvx_reduce_qf32_scalar(acc);
            } else if (r < r_fast) {
                HVX_Vector acc = hvx_q2g64_dot_row_mod16(qv, sc_bytes, (size_t)r * sc_row_bytes, n_g8, vx0, vx1, vx2, vx3, vxsc, vxse, vxso, v_03, v_zero, v_tail_mask);
                y[r] = hvx_reduce_qf32_scalar(acc);
            } else {
                y[r] = hvx_q2g64_dot_row_safe_raw(qv, (const uint16_t *)(sc_bytes + (size_t)r * sc_row_bytes), cols, vx0, vx1, vx2, vx3, vxsc, vxse, vxso, pad64);
            }
        }

        write_exact(y, (size_t)rows * 4u);
        free(mat); free(x); free(y);
        free(xq0); free(xq1); free(xq2); free(xq3); free(xsc); free(xsum_e); free(xsum_o);
        return 0;
    }

    // op == 4 (GLU + FWHT + Quant -> Q2_G32 / Q2_G64 Down):
    //   in: u32 op, u32 rows, u32 cols, u32 is_g64, u32 glu_mode (1=SwiGLU,2=GeGLU),
    //       u32 had_log2, u32 sc_off, u32 mat_bytes, u8[mat_bytes] mat, f32[cols] g, f32[cols] u
    //   out: f32[rows] y
    if (op == 4u) {
        uint32_t hdr[7];
        read_exact(hdr, sizeof(hdr));
        uint32_t rows = hdr[0], cols = hdr[1], is_g64 = hdr[2], glu_mode = hdr[3];
        uint32_t had_log2 = hdr[4], sc_off = hdr[5], mat_bytes = hdr[6];
        uint8_t *mat = (uint8_t *)xaligned_alloc(128, mat_bytes);
        float *g = (float *)xaligned_alloc(128, (size_t)cols * 4u);
        float *u = (float *)xaligned_alloc(128, (size_t)cols * 4u);
        float *y = (float *)xaligned_alloc(128, (size_t)rows * 4u);
        read_exact(mat, mat_bytes);
        read_exact(g, (size_t)cols * 4u);
        read_exact(u, (size_t)cols * 4u);

        uint32_t n_groups = cols >> 5;
        uint32_t n_hvx = cols >> 9;
        uint32_t pad_g = (n_groups + 63u) & ~63u;
        int8_t *xq0 = (int8_t *)xaligned_alloc(128, (size_t)n_hvx * 128u);
        int8_t *xq1 = (int8_t *)xaligned_alloc(128, (size_t)n_hvx * 128u);
        int8_t *xq2 = (int8_t *)xaligned_alloc(128, (size_t)n_hvx * 128u);
        int8_t *xq3 = (int8_t *)xaligned_alloc(128, (size_t)n_hvx * 128u);
        uint16_t *xsc = (uint16_t *)xaligned_alloc(128, (size_t)pad_g * 2u);
        uint32_t q_stride = cols >> 2;
        const uint8_t *sc_bytes = mat + sc_off;
        HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
        HVX_Vector v_zero = Q6_V_vzero();
        uint64_t __attribute__((aligned(128))) pad64[16];

        if (is_g64) {
            int32_t *xse = (int32_t *)xaligned_alloc(128, (size_t)(pad_g >> 1) * 4u);
            int32_t *xso = (int32_t *)xaligned_alloc(128, (size_t)(pad_g >> 1) * 4u);
            hvx_quantize_act_q2g64_range(
                g, u, glu_mode, had_log2, 0u, n_hvx,
                (HVX_Vector *)xq0, (HVX_Vector *)xq1, (HVX_Vector *)xq2, (HVX_Vector *)xq3,
                xsc, xse, xso
            );
            uint32_t sc_row_bytes = (cols >> 6) << 1;
            for (uint32_t r = 0; r < rows; r++) {
                y[r] = hvx_q2g64_dot_row_safe_raw(
                    (const HVX_Vector *)(mat + (size_t)r * q_stride),
                    (const uint16_t *)(sc_bytes + (size_t)r * sc_row_bytes),
                    cols,
                    (const HVX_Vector *)xq0, (const HVX_Vector *)xq1,
                    (const HVX_Vector *)xq2, (const HVX_Vector *)xq3,
                    (const HVX_Vector *)xsc, (const HVX_Vector *)xse, (const HVX_Vector *)xso,
                    pad64
                );
            }
            free(xse); free(xso);
        } else {
            int32_t *xsum = (int32_t *)xaligned_alloc(128, (size_t)pad_g * 4u);
            hvx_quantize_act_q2g32_range(
                g, u, glu_mode, had_log2, 0u, n_hvx,
                (HVX_Vector *)xq0, (HVX_Vector *)xq1, (HVX_Vector *)xq2, (HVX_Vector *)xq3,
                xsc, xsum
            );
            uint32_t n_sb = n_hvx >> 2;
            uint32_t rem = n_hvx & 3u;
            uint32_t sc_row_bytes = n_groups << 1;
            for (uint32_t r = 0; r < rows; r++) {
                const HVX_Vector *qv = (const HVX_Vector *)(mat + (size_t)r * q_stride);
                const uint16_t *sc_row = (const uint16_t *)(sc_bytes + (size_t)r * sc_row_bytes);
                HVX_Vector acc = v_zero;
                for (uint32_t sb = 0; sb < n_sb; sb++) {
                    uint32_t b = sb << 2, h = sb << 1;
                    HVX_Vector d0 = hvx_q2_dot16(qv[b + 0u], ((const HVX_Vector *)xq0)[b + 0u], ((const HVX_Vector *)xq1)[b + 0u], ((const HVX_Vector *)xq2)[b + 0u], ((const HVX_Vector *)xq3)[b + 0u], v_03);
                    HVX_Vector d1 = hvx_q2_dot16(qv[b + 1u], ((const HVX_Vector *)xq0)[b + 1u], ((const HVX_Vector *)xq1)[b + 1u], ((const HVX_Vector *)xq2)[b + 1u], ((const HVX_Vector *)xq3)[b + 1u], v_03);
                    HVX_Vector dl = hvx_deal_add_w(d1, d0);
                    dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), ((const HVX_Vector *)xsum)[h + 0u]);
                    HVX_Vector d2 = hvx_q2_dot16(qv[b + 2u], ((const HVX_Vector *)xq0)[b + 2u], ((const HVX_Vector *)xq1)[b + 2u], ((const HVX_Vector *)xq2)[b + 2u], ((const HVX_Vector *)xq3)[b + 2u], v_03);
                    HVX_Vector d3 = hvx_q2_dot16(qv[b + 3u], ((const HVX_Vector *)xq0)[b + 3u], ((const HVX_Vector *)xq1)[b + 3u], ((const HVX_Vector *)xq2)[b + 3u], ((const HVX_Vector *)xq3)[b + 3u], v_03);
                    HVX_Vector dh = hvx_deal_add_w(d3, d2);
                    dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), ((const HVX_Vector *)xsum)[h + 1u]);
                    HVX_Vector w_sc = hvx_load_unaligned(sc_row + (sb << 6));
                    acc = hvx_q3_fold64(acc, dl, dh, w_sc, ((const HVX_Vector *)xsc)[sb]);
                }
                if (rem > 0u) {
                    uint32_t b = n_sb << 2, h = n_sb << 1;
                    HVX_Vector d0 = hvx_q2_dot16(qv[b + 0u], ((const HVX_Vector *)xq0)[b + 0u], ((const HVX_Vector *)xq1)[b + 0u], ((const HVX_Vector *)xq2)[b + 0u], ((const HVX_Vector *)xq3)[b + 0u], v_03);
                    HVX_Vector d1 = (rem >= 2u) ? hvx_q2_dot16(qv[b + 1u], ((const HVX_Vector *)xq0)[b + 1u], ((const HVX_Vector *)xq1)[b + 1u], ((const HVX_Vector *)xq2)[b + 1u], ((const HVX_Vector *)xq3)[b + 1u], v_03) : v_zero;
                    HVX_Vector dl = hvx_deal_add_w(d1, d0);
                    dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), ((const HVX_Vector *)xsum)[h + 0u]);
                    HVX_Vector dh = v_zero;
                    if (rem >= 3u) {
                        HVX_Vector d2 = hvx_q2_dot16(qv[b + 2u], ((const HVX_Vector *)xq0)[b + 2u], ((const HVX_Vector *)xq1)[b + 2u], ((const HVX_Vector *)xq2)[b + 2u], ((const HVX_Vector *)xq3)[b + 2u], v_03);
                        dh = hvx_deal_add_w(v_zero, d2);
                        dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), ((const HVX_Vector *)xsum)[h + 1u]);
                    }
                    HVX_Vector w_sc_pad = v_zero;
                    memcpy(w_sc_pad.b, sc_row + (n_sb << 6), (size_t)rem * 32u);
                    acc = hvx_q3_fold64(acc, dl, dh, w_sc_pad, ((const HVX_Vector *)xsc)[n_sb]);
                }
                y[r] = hvx_reduce_qf32_scalar(acc);
            }
            free(xsum);
        }
        write_exact(y, (size_t)rows * 4u);
        free(mat); free(g); free(u); free(y);
        free(xq0); free(xq1); free(xq2); free(xq3); free(xsc);
        return 0;
    }

    // op == 5 (Full 2-stage Fused Q2 Gate+Up+GLU+FWHT+Quant+Down, mirroring Method 24 op_q2_glu_bench):
    //   in: u32 op, u32 inter, u32 hs, u32 is_g64, u32 is_silu, u32 gu_had, u32 dn_had,
    //       u32 g_sc_off, u32 u_sc_off, u32 d_sc_off,
    //       u32 mg_bytes, u32 mu_bytes, u32 md_bytes,
    //       u8[mg_bytes] mg, u8[mu_bytes] mu, u8[md_bytes] md, f32[hs] x
    //   out: f32[hs] y
    if (op == 5u) {
        uint32_t hdr[12];
        read_exact(hdr, sizeof(hdr));
        uint32_t inter    = hdr[0], hs       = hdr[1], is_g64   = hdr[2], is_silu  = hdr[3];
        uint32_t gu_had   = hdr[4], dn_had   = hdr[5];
        uint32_t g_sc_off = hdr[6], u_sc_off = hdr[7], d_sc_off = hdr[8];
        uint32_t mg_bytes = hdr[9], mu_bytes = hdr[10], md_bytes = hdr[11];

        uint8_t *mg = (uint8_t *)xaligned_alloc(128, mg_bytes);
        uint8_t *mu = (uint8_t *)xaligned_alloc(128, mu_bytes);
        uint8_t *md = (uint8_t *)xaligned_alloc(128, md_bytes);
        float *x    = (float *)xaligned_alloc(128, (size_t)hs * 4u);
        float *gbuf = (float *)xaligned_alloc(128, (size_t)inter * 4u);
        float *ubuf = (float *)xaligned_alloc(128, (size_t)inter * 4u);
        float *y    = (float *)xaligned_alloc(128, (size_t)hs * 4u);
        read_exact(mg, mg_bytes);
        read_exact(mu, mu_bytes);
        read_exact(md, md_bytes);
        read_exact(x, (size_t)hs * 4u);

        uint32_t glu_mode = is_silu ? 1u : 2u;
        HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
        HVX_Vector v_zero = Q6_V_vzero();
        uint64_t __attribute__((aligned(128))) pad64[16];

        // Stage 1: quantize x (with gu_had) and compute gate_buf = mg * x, up_buf = mu * x
        {
            uint32_t n_groups = hs >> 5;
            uint32_t n_hvx = hs >> 9;
            uint32_t pad_g = (n_groups + 63u) & ~63u;
            int8_t *xq0 = (int8_t *)xaligned_alloc(128, (size_t)n_hvx * 128u);
            int8_t *xq1 = (int8_t *)xaligned_alloc(128, (size_t)n_hvx * 128u);
            int8_t *xq2 = (int8_t *)xaligned_alloc(128, (size_t)n_hvx * 128u);
            int8_t *xq3 = (int8_t *)xaligned_alloc(128, (size_t)n_hvx * 128u);
            uint16_t *xsc = (uint16_t *)xaligned_alloc(128, (size_t)pad_g * 2u);
            uint32_t q_stride = hs >> 2;
            if (is_g64) {
                int32_t *xse = (int32_t *)xaligned_alloc(128, (size_t)(pad_g >> 1) * 4u);
                int32_t *xso = (int32_t *)xaligned_alloc(128, (size_t)(pad_g >> 1) * 4u);
                hvx_quantize_act_q2g64_range(
                    x, NULL, 0u, gu_had, 0u, n_hvx,
                    (HVX_Vector *)xq0, (HVX_Vector *)xq1, (HVX_Vector *)xq2, (HVX_Vector *)xq3,
                    xsc, xse, xso
                );
                uint32_t sc_row_bytes = (hs >> 6) << 1;
                for (uint32_t r = 0; r < inter; r++) {
                    gbuf[r] = hvx_q2g64_dot_row_safe_raw(
                        (const HVX_Vector *)(mg + (size_t)r * q_stride),
                        (const uint16_t *)(mg + g_sc_off + (size_t)r * sc_row_bytes),
                        hs,
                        (const HVX_Vector *)xq0, (const HVX_Vector *)xq1,
                        (const HVX_Vector *)xq2, (const HVX_Vector *)xq3,
                        (const HVX_Vector *)xsc, (const HVX_Vector *)xse, (const HVX_Vector *)xso,
                        pad64
                    );
                    ubuf[r] = hvx_q2g64_dot_row_safe_raw(
                        (const HVX_Vector *)(mu + (size_t)r * q_stride),
                        (const uint16_t *)(mu + u_sc_off + (size_t)r * sc_row_bytes),
                        hs,
                        (const HVX_Vector *)xq0, (const HVX_Vector *)xq1,
                        (const HVX_Vector *)xq2, (const HVX_Vector *)xq3,
                        (const HVX_Vector *)xsc, (const HVX_Vector *)xse, (const HVX_Vector *)xso,
                        pad64
                    );
                }
                free(xse); free(xso);
            } else {
                int32_t *xsum = (int32_t *)xaligned_alloc(128, (size_t)pad_g * 4u);
                hvx_quantize_act_q2g32_range(
                    x, NULL, 0u, gu_had, 0u, n_hvx,
                    (HVX_Vector *)xq0, (HVX_Vector *)xq1, (HVX_Vector *)xq2, (HVX_Vector *)xq3,
                    xsc, xsum
                );
                uint32_t n_sb = n_hvx >> 2;
                uint32_t rem = n_hvx & 3u;
                uint32_t sc_row_bytes = n_groups << 1;
                for (uint32_t r = 0; r < inter; r++) {
                    for (uint32_t which = 0; which < 2u; which++) {
                        const uint8_t *m = which ? mu : mg;
                        uint32_t soff = which ? u_sc_off : g_sc_off;
                        const HVX_Vector *qv = (const HVX_Vector *)(m + (size_t)r * q_stride);
                        const uint16_t *sc_row = (const uint16_t *)(m + soff + (size_t)r * sc_row_bytes);
                        HVX_Vector acc = v_zero;
                        for (uint32_t sb = 0; sb < n_sb; sb++) {
                            uint32_t b = sb << 2, h = sb << 1;
                            HVX_Vector d0 = hvx_q2_dot16(qv[b + 0u], ((const HVX_Vector *)xq0)[b + 0u], ((const HVX_Vector *)xq1)[b + 0u], ((const HVX_Vector *)xq2)[b + 0u], ((const HVX_Vector *)xq3)[b + 0u], v_03);
                            HVX_Vector d1 = hvx_q2_dot16(qv[b + 1u], ((const HVX_Vector *)xq0)[b + 1u], ((const HVX_Vector *)xq1)[b + 1u], ((const HVX_Vector *)xq2)[b + 1u], ((const HVX_Vector *)xq3)[b + 1u], v_03);
                            HVX_Vector dl = hvx_deal_add_w(d1, d0);
                            dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), ((const HVX_Vector *)xsum)[h + 0u]);
                            HVX_Vector d2 = hvx_q2_dot16(qv[b + 2u], ((const HVX_Vector *)xq0)[b + 2u], ((const HVX_Vector *)xq1)[b + 2u], ((const HVX_Vector *)xq2)[b + 2u], ((const HVX_Vector *)xq3)[b + 2u], v_03);
                            HVX_Vector d3 = hvx_q2_dot16(qv[b + 3u], ((const HVX_Vector *)xq0)[b + 3u], ((const HVX_Vector *)xq1)[b + 3u], ((const HVX_Vector *)xq2)[b + 3u], ((const HVX_Vector *)xq3)[b + 3u], v_03);
                            HVX_Vector dh = hvx_deal_add_w(d3, d2);
                            dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), ((const HVX_Vector *)xsum)[h + 1u]);
                            HVX_Vector w_sc = hvx_load_unaligned(sc_row + (sb << 6));
                            acc = hvx_q3_fold64(acc, dl, dh, w_sc, ((const HVX_Vector *)xsc)[sb]);
                        }
                        if (rem > 0u) {
                            uint32_t b = n_sb << 2, h = n_sb << 1;
                            HVX_Vector d0 = hvx_q2_dot16(qv[b + 0u], ((const HVX_Vector *)xq0)[b + 0u], ((const HVX_Vector *)xq1)[b + 0u], ((const HVX_Vector *)xq2)[b + 0u], ((const HVX_Vector *)xq3)[b + 0u], v_03);
                            HVX_Vector d1 = (rem >= 2u) ? hvx_q2_dot16(qv[b + 1u], ((const HVX_Vector *)xq0)[b + 1u], ((const HVX_Vector *)xq1)[b + 1u], ((const HVX_Vector *)xq2)[b + 1u], ((const HVX_Vector *)xq3)[b + 1u], v_03) : v_zero;
                            HVX_Vector dl = hvx_deal_add_w(d1, d0);
                            dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), ((const HVX_Vector *)xsum)[h + 0u]);
                            HVX_Vector dh = v_zero;
                            if (rem >= 3u) {
                                HVX_Vector d2 = hvx_q2_dot16(qv[b + 2u], ((const HVX_Vector *)xq0)[b + 2u], ((const HVX_Vector *)xq1)[b + 2u], ((const HVX_Vector *)xq2)[b + 2u], ((const HVX_Vector *)xq3)[b + 2u], v_03);
                                dh = hvx_deal_add_w(v_zero, d2);
                                dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), ((const HVX_Vector *)xsum)[h + 1u]);
                            }
                            HVX_Vector w_sc_pad = v_zero;
                            memcpy(w_sc_pad.b, sc_row + (n_sb << 6), (size_t)rem * 32u);
                            acc = hvx_q3_fold64(acc, dl, dh, w_sc_pad, ((const HVX_Vector *)xsc)[n_sb]);
                        }
                        if (which) ubuf[r] = hvx_reduce_qf32_scalar(acc);
                        else       gbuf[r] = hvx_reduce_qf32_scalar(acc);
                    }
                }
                free(xsum);
            }
            free(xq0); free(xq1); free(xq2); free(xq3); free(xsc);
        }

        // Stage 2: GLU + FWHT(dn_had) + quantize -> down GEMV
        {
            uint32_t n_groups = inter >> 5;
            uint32_t n_hvx = inter >> 9;
            uint32_t pad_g = (n_groups + 63u) & ~63u;
            int8_t *xq0 = (int8_t *)xaligned_alloc(128, (size_t)n_hvx * 128u);
            int8_t *xq1 = (int8_t *)xaligned_alloc(128, (size_t)n_hvx * 128u);
            int8_t *xq2 = (int8_t *)xaligned_alloc(128, (size_t)n_hvx * 128u);
            int8_t *xq3 = (int8_t *)xaligned_alloc(128, (size_t)n_hvx * 128u);
            uint16_t *xsc = (uint16_t *)xaligned_alloc(128, (size_t)pad_g * 2u);
            uint32_t q_stride = inter >> 2;
            if (is_g64) {
                int32_t *xse = (int32_t *)xaligned_alloc(128, (size_t)(pad_g >> 1) * 4u);
                int32_t *xso = (int32_t *)xaligned_alloc(128, (size_t)(pad_g >> 1) * 4u);
                hvx_quantize_act_q2g64_range(
                    gbuf, ubuf, glu_mode, dn_had, 0u, n_hvx,
                    (HVX_Vector *)xq0, (HVX_Vector *)xq1, (HVX_Vector *)xq2, (HVX_Vector *)xq3,
                    xsc, xse, xso
                );
                uint32_t sc_row_bytes = (inter >> 6) << 1;
                for (uint32_t r = 0; r < hs; r++) {
                    y[r] = hvx_q2g64_dot_row_safe_raw(
                        (const HVX_Vector *)(md + (size_t)r * q_stride),
                        (const uint16_t *)(md + d_sc_off + (size_t)r * sc_row_bytes),
                        inter,
                        (const HVX_Vector *)xq0, (const HVX_Vector *)xq1,
                        (const HVX_Vector *)xq2, (const HVX_Vector *)xq3,
                        (const HVX_Vector *)xsc, (const HVX_Vector *)xse, (const HVX_Vector *)xso,
                        pad64
                    );
                }
                free(xse); free(xso);
            } else {
                int32_t *xsum = (int32_t *)xaligned_alloc(128, (size_t)pad_g * 4u);
                hvx_quantize_act_q2g32_range(
                    gbuf, ubuf, glu_mode, dn_had, 0u, n_hvx,
                    (HVX_Vector *)xq0, (HVX_Vector *)xq1, (HVX_Vector *)xq2, (HVX_Vector *)xq3,
                    xsc, xsum
                );
                uint32_t n_sb = n_hvx >> 2;
                uint32_t rem = n_hvx & 3u;
                uint32_t sc_row_bytes = n_groups << 1;
                for (uint32_t r = 0; r < hs; r++) {
                    const HVX_Vector *qv = (const HVX_Vector *)(md + (size_t)r * q_stride);
                    const uint16_t *sc_row = (const uint16_t *)(md + d_sc_off + (size_t)r * sc_row_bytes);
                    HVX_Vector acc = v_zero;
                    for (uint32_t sb = 0; sb < n_sb; sb++) {
                        uint32_t b = sb << 2, h = sb << 1;
                        HVX_Vector d0 = hvx_q2_dot16(qv[b + 0u], ((const HVX_Vector *)xq0)[b + 0u], ((const HVX_Vector *)xq1)[b + 0u], ((const HVX_Vector *)xq2)[b + 0u], ((const HVX_Vector *)xq3)[b + 0u], v_03);
                        HVX_Vector d1 = hvx_q2_dot16(qv[b + 1u], ((const HVX_Vector *)xq0)[b + 1u], ((const HVX_Vector *)xq1)[b + 1u], ((const HVX_Vector *)xq2)[b + 1u], ((const HVX_Vector *)xq3)[b + 1u], v_03);
                        HVX_Vector dl = hvx_deal_add_w(d1, d0);
                        dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), ((const HVX_Vector *)xsum)[h + 0u]);
                        HVX_Vector d2 = hvx_q2_dot16(qv[b + 2u], ((const HVX_Vector *)xq0)[b + 2u], ((const HVX_Vector *)xq1)[b + 2u], ((const HVX_Vector *)xq2)[b + 2u], ((const HVX_Vector *)xq3)[b + 2u], v_03);
                        HVX_Vector d3 = hvx_q2_dot16(qv[b + 3u], ((const HVX_Vector *)xq0)[b + 3u], ((const HVX_Vector *)xq1)[b + 3u], ((const HVX_Vector *)xq2)[b + 3u], ((const HVX_Vector *)xq3)[b + 3u], v_03);
                        HVX_Vector dh = hvx_deal_add_w(d3, d2);
                        dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), ((const HVX_Vector *)xsum)[h + 1u]);
                        HVX_Vector w_sc = hvx_load_unaligned(sc_row + (sb << 6));
                        acc = hvx_q3_fold64(acc, dl, dh, w_sc, ((const HVX_Vector *)xsc)[sb]);
                    }
                    if (rem > 0u) {
                        uint32_t b = n_sb << 2, h = n_sb << 1;
                        HVX_Vector d0 = hvx_q2_dot16(qv[b + 0u], ((const HVX_Vector *)xq0)[b + 0u], ((const HVX_Vector *)xq1)[b + 0u], ((const HVX_Vector *)xq2)[b + 0u], ((const HVX_Vector *)xq3)[b + 0u], v_03);
                        HVX_Vector d1 = (rem >= 2u) ? hvx_q2_dot16(qv[b + 1u], ((const HVX_Vector *)xq0)[b + 1u], ((const HVX_Vector *)xq1)[b + 1u], ((const HVX_Vector *)xq2)[b + 1u], ((const HVX_Vector *)xq3)[b + 1u], v_03) : v_zero;
                        HVX_Vector dl = hvx_deal_add_w(d1, d0);
                        dl = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dl, dl), ((const HVX_Vector *)xsum)[h + 0u]);
                        HVX_Vector dh = v_zero;
                        if (rem >= 3u) {
                            HVX_Vector d2 = hvx_q2_dot16(qv[b + 2u], ((const HVX_Vector *)xq0)[b + 2u], ((const HVX_Vector *)xq1)[b + 2u], ((const HVX_Vector *)xq2)[b + 2u], ((const HVX_Vector *)xq3)[b + 2u], v_03);
                            dh = hvx_deal_add_w(v_zero, d2);
                            dh = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dh, dh), ((const HVX_Vector *)xsum)[h + 1u]);
                        }
                        HVX_Vector w_sc_pad = v_zero;
                        memcpy(w_sc_pad.b, sc_row + (n_sb << 6), (size_t)rem * 32u);
                        acc = hvx_q3_fold64(acc, dl, dh, w_sc_pad, ((const HVX_Vector *)xsc)[n_sb]);
                    }
                    y[r] = hvx_reduce_qf32_scalar(acc);
                }
                free(xsum);
            }
            free(xq0); free(xq1); free(xq2); free(xq3); free(xsc);
        }

        write_exact(y, (size_t)hs * 4u);
        free(mg); free(mu); free(md); free(x); free(gbuf); free(ubuf); free(y);
        return 0;
    }

    // op == 6 (REAL Q3_G32 GEMV / Batched GEMM via `q3_g32_hvx.inc`):
    //   in:  u32 op, u32 rows, u32 cols, u32 batch, u32 hi1_off, u32 sc_off, u32 mat_bytes,
    //        u8[mat_bytes] mat, f32[batch * cols] x
    //   out: f32[batch * rows] y
    if (op == 6u) {
        uint32_t hdr[6];
        read_exact(hdr, sizeof(hdr));
        uint32_t rows = hdr[0], cols = hdr[1], batch = hdr[2];
        uint32_t hi1_off = hdr[3], sc_off = hdr[4], mat_bytes = hdr[5];
        if (rows == 0u || cols < 512u || (cols & 511u) != 0u || batch == 0u || batch > HOST_MAX_PREFILL_B) {
            return 6;
        }
        uint8_t *mat = (uint8_t *)xaligned_alloc(128, mat_bytes);
        float *x = (float *)xaligned_alloc(128, (size_t)batch * cols * sizeof(float));
        size_t n_out = (size_t)batch * rows;
        uint32_t *y_buf = (uint32_t *)malloc((n_out + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
        host_fill_canary(y_buf, n_out);
        float *y = (float *)(y_buf + HOST_CANARY_FLOATS);
        read_exact(mat, mat_bytes);
        read_exact(x, (size_t)batch * cols * sizeof(float));

        for (int q = 0; q < 4; q++) g_ctx.x_q3[q] = (int8_t *)xaligned_alloc(128, 32u * 128u);
        g_ctx.x_q3_sc_hf = (uint16_t *)xaligned_alloc(128, HOST_MAX_Q3_GROUPS * 2u);
        g_ctx.x_q3_sum_x7 = (int32_t *)xaligned_alloc(128, HOST_MAX_Q3_GROUPS * 4u);
        g_ctx.xb_q3_vtcm = (int8_t *)xaligned_alloc(128, (size_t)HOST_MAX_PREFILL_B * XB_Q3_STRIDE_BYTES);
        uint64_t __attribute__((aligned(128))) pad64[16];

        if (batch == 1u) {
            host_quantize_act_q3_single(x, cols);
            host_run_q3_gemv_ddr(mat, mat + hi1_off, (const uint16_t *)(mat + sc_off), y, rows, cols, pad64);
        } else {
            host_quantize_act_q3_batch(x, batch, cols);
            uint32_t r1_fast = host_q3_r1_fast(rows, cols);
            run_q3_gemm_batch_range_core(mat, mat + hi1_off, (const uint16_t *)(mat + sc_off), y, rows, 0u, rows, r1_fast, cols, batch, pad64, 1u);
        }

        int ok = host_check_canary(y_buf, n_out, "op6_q3_g32");
        if (ok == 0) write_exact(y, n_out * sizeof(float));

        for (int q = 0; q < 4; q++) free(g_ctx.x_q3[q]);
        free(g_ctx.x_q3_sc_hf);
        free(g_ctx.x_q3_sum_x7);
        free(g_ctx.xb_q3_vtcm);
        free(mat); free(x); free(y_buf);
        return ok == 0 ? 0 : 7;
    }

    return 5;
}
