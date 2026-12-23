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
static inline void l2fetch_1d(const void *p, uint32_t bytes) {
    (void)p;
    (void)bytes;
}
#include "fwht_hvx.inc"
#include "q2_hvx.inc"
#include "q2_experts_hvx.inc"

#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

// Minimal host-emulator context required by production `q3_g32_hvx.inc` & `q4_g32_hvx.inc`
#define XB_Q3_STRIDE_BYTES   16512u
#define XB_LOHI_STRIDE_BYTES 16512u
#define HOST_MAX_PREFILL_B   32u
#define HOST_MAX_Q3_GROUPS   512u
#define HOST_CANARY_FLOATS   64u
#define HOST_CANARY_BITS     0xDEADBEEFu

typedef struct {
    int8_t   *x_q3[4];
    uint16_t *x_q3_sc_hf;
    int32_t  *x_q3_sum_x7;
    int8_t   *xb_q3_vtcm;
    int8_t   *x_lo;
    int8_t   *x_hi;
    int8_t   *x_q8;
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
#include "q3_experts_hvx.inc"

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
#include "q4_stripe_hvx.inc"
#include "q3_stripe_hvx.inc"
#include "q8_g32_hvx.inc"

static q4st_thr_scratch_t g_host_q4st_scratch __attribute__((aligned(128)));
static q3st_thr_scratch_t g_host_q3st_scratch __attribute__((aligned(128)));
static inline float f16_bits_to_f32(uint16_t h) {
    return emu_f16_to_f32(h);
}
#include "mtp_target_q4.inc"
#define AEGON_HMX_PACK_ONLY 1
#include "hmx_f16.inc"
static hmx_thr_scratch_t g_host_hmx_scratch __attribute__((aligned(128)));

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
    const uint32_t batches[] = { 1u, 2u, 3u, 4u, 5u, 7u, 8u };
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

static void host_fill_q2_matrix(uint8_t *qs, uint16_t *sc, uint32_t rows, uint32_t cols, uint32_t is_g64, uint32_t seed) {
    uint32_t q_stride = cols >> 2;
    uint32_t n_sc = is_g64 ? (cols >> 6) : (cols >> 5);
    uint32_t state = 0x85EBCA6Bu ^ seed ^ (rows * 2654435761u) ^ (cols * 40503u);
    for (size_t i = 0; i < (size_t)rows * q_stride; i++) {
        state = state * 1664525u + 1013904223u;
        qs[i] = (uint8_t)(state >> 24);
    }
    for (size_t i = 0; i < (size_t)rows * n_sc; i++) {
        state = state * 1664525u + 1013904223u;
        float s = 0.008f + (float)((state >> 16) & 255u) * (0.04f / 255.0f);
        sc[i] = f32_to_f16_bits(s);
    }
}

static void host_scalar_fwht_inplace(float *x, uint32_t cols, uint32_t had_log2) {
    if (had_log2 == 0u) return;
    uint32_t blk = 1u << had_log2;
    float norm = 1.0f / sqrtf((float)blk);
    for (uint32_t base = 0; base < cols; base += blk) {
        for (uint32_t step = 1u; step < blk; step <<= 1) {
            for (uint32_t i = base; i < base + blk; i += (step << 1)) {
                for (uint32_t j = 0; j < step; j++) {
                    float a = x[i + j];
                    float b = x[i + j + step];
                    x[i + j]        = a + b;
                    x[i + j + step] = a - b;
                }
            }
        }
        for (uint32_t i = base; i < base + blk; i++) x[i] *= norm;
    }
}

// Independent scalar Q4_G32 reference (matches aegon-core Q8_G32 act + Q4_G32 weights)
static void cpu_q4_g32_gemv_ref(
    const uint8_t *qs, const uint16_t *sc, uint32_t rows, uint32_t cols, const float *x, float *y
) {
    uint32_t q_stride = cols >> 1, n_groups = cols >> 5;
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
            int32_t qi = (int32_t)roundf(x[g * 32u + i] * inv);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            xq[g * 32u + i] = (int8_t)qi;
            sum += qi;
        }
        xsum[g] = sum;
    }
    for (uint32_t r = 0; r < rows; r++) {
        const uint8_t *qr = qs + (size_t)r * q_stride;
        const uint16_t *sr = sc + (size_t)r * n_groups;
        double acc = 0.0;
        for (uint32_t g = 0; g < n_groups; g++) {
            float ws = emu_f16_to_f32(sr[g]);
            const uint8_t *qg = qr + (size_t)g * 16u;
            const int8_t *xg = xq + (size_t)g * 32u;
            int32_t dot_u4 = 0;
            for (uint32_t j = 0; j < 16u; j++) {
                uint8_t b = qg[j];
                dot_u4 += (int32_t)(b & 0x0Fu) * (int32_t)xg[j]
                        + (int32_t)(b >> 4) * (int32_t)xg[16u + j];
            }
            acc += (double)(dot_u4 - 8 * xsum[g]) * (double)ws * (double)xsc[g];
        }
        y[r] = (float)acc;
    }
    free(xq); free(xsc); free(xsum);
}

// Independent scalar reference matching Q2_G32 & Q2_G64 on-disk layout (`aegon-core/src/quant.rs`)
static void cpu_q2_gemv_ref(
    const uint8_t *qs, const uint16_t *sc, uint32_t rows, uint32_t cols,
    uint32_t is_g64, uint32_t had_log2, const float *x_in, float *y
) {
    float *x = (float *)malloc((size_t)cols * sizeof(float));
    memcpy(x, x_in, (size_t)cols * sizeof(float));
    host_scalar_fwht_inplace(x, cols, had_log2);

    uint32_t n_groups = cols >> 5;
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
            int32_t qi = (int32_t)roundf(x[g * 32u + i] * inv);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            xq[g * 32u + i] = (int8_t)qi;
            sum += qi;
        }
        xsum[g] = sum;
    }

    uint32_t q_stride = cols >> 2;
    uint32_t n_sc = is_g64 ? (cols >> 6) : (cols >> 5);
    for (uint32_t r = 0; r < rows; r++) {
        const uint8_t *qr = qs + (size_t)r * q_stride;
        const uint16_t *sr = sc + (size_t)r * n_sc;
        double acc = 0.0;
        if (!is_g64) {
            for (uint32_t g = 0; g < n_groups; g++) {
                float ws = emu_f16_to_f32(sr[g]);
                const uint8_t *qg = qr + (size_t)g * 8u;
                const int8_t *xg = xq + (size_t)g * 32u;
                int32_t dot_u2 = 0;
                for (uint32_t j = 0; j < 8u; j++) {
                    uint8_t b = qg[j];
                    dot_u2 += (int32_t)((b >> 0) & 3u) * (int32_t)xg[ 0u + j]
                            + (int32_t)((b >> 2) & 3u) * (int32_t)xg[ 8u + j]
                            + (int32_t)((b >> 4) & 3u) * (int32_t)xg[16u + j]
                            + (int32_t)((b >> 6) & 3u) * (int32_t)xg[24u + j];
                }
                acc += ((double)dot_u2 - 1.5 * (double)xsum[g]) * (double)ws * (double)xsc[g];
            }
        } else {
            // Q2_G64 packs 64 weights into 16 bytes:
            //   bits 0..1 -> [0..15], bits 2..3 -> [16..31] (even 32-group)
            //   bits 4..5 -> [32..47], bits 6..7 -> [48..63] (odd 32-group)
            for (uint32_t G = 0; G < n_sc; G++) {
                float ws = emu_f16_to_f32(sr[G]);
                const uint8_t *qg = qr + (size_t)G * 16u;
                const int8_t *xe = xq + (size_t)(2u * G + 0u) * 32u;
                const int8_t *xo = xq + (size_t)(2u * G + 1u) * 32u;
                int32_t dot_e = 0, dot_o = 0;
                for (uint32_t j = 0; j < 16u; j++) {
                    uint8_t b = qg[j];
                    dot_e += (int32_t)((b >> 0) & 3u) * (int32_t)xe[ 0u + j]
                           + (int32_t)((b >> 2) & 3u) * (int32_t)xe[16u + j];
                    dot_o += (int32_t)((b >> 4) & 3u) * (int32_t)xo[ 0u + j]
                           + (int32_t)((b >> 6) & 3u) * (int32_t)xo[16u + j];
                }
                acc += ((double)dot_e - 1.5 * (double)xsum[2u * G + 0u]) * (double)ws * (double)xsc[2u * G + 0u];
                acc += ((double)dot_o - 1.5 * (double)xsum[2u * G + 1u]) * (double)ws * (double)xsc[2u * G + 1u];
            }
        }
        y[r] = (float)acc;
    }
    free(x); free(xq); free(xsc); free(xsum);
}

// Canonical HVX MoE rank-order reduction + HC stream injection (exact mirror of aegon_dsp_skel.c)
static void host_hvx_qwen4_moe_reduce_and_inject(
    const float *shexp_out,
    const float *exp_out_base,
    const float *exp_w,
    uint32_t total_top_k,
    const float *ffn_inj,
    float *h_streams,
    uint32_t hs,
    uint32_t hc
) {
    uint32_t hs_v = hs >> 5;
    float tmp_acc[2048] __attribute__((aligned(128)));
    const HVX_Vector *sh_v = (const HVX_Vector *)shexp_out;
    HVX_Vector *acc_v = (HVX_Vector *)tmp_acc;
    for (uint32_t v = 0; v < hs_v; v++) acc_v[v] = sh_v[v];
    for (uint32_t k = 0; k < total_top_k; k++) {
        HVX_Vector vw = hvx_splat_f32(exp_w[k]);
        const HVX_Vector *ev = (const HVX_Vector *)(exp_out_base + (size_t)k * hs);
        for (uint32_t v = 0; v < hs_v; v++) {
            acc_v[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(ev[v], vw), acc_v[v]));
        }
    }
    for (uint32_t s = 0; s < hc; s++) {
        HVX_Vector vw = hvx_splat_f32(ffn_inj[s]);
        HVX_Vector *hv = (HVX_Vector *)(h_streams + (size_t)s * hs);
        for (uint32_t v = 0; v < hs_v; v++) {
            hv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(acc_v[v], vw), hv[v]));
        }
    }
}

static int run_moe_self_test(void) {
    uint32_t total_cases = 0u;
    float worst_q4_cpu = 0.0f;
    float worst_q2g32_cpu = 0.0f;
    float worst_q2g64_cpu = 0.0f;
    uint64_t __attribute__((aligned(128))) pad64[16];

    // Part 1: Q4_G32 Qwen4-35B-A3B shapes + VTCM tail2_first (cols == 512)
    g_ctx.x_lo = (int8_t *)xaligned_alloc(128, 16384u);
    g_ctx.x_hi = (int8_t *)xaligned_alloc(128, 16384u);
    g_ctx.x_sc_hf = (uint16_t *)xaligned_alloc(128, HOST_MAX_Q3_GROUPS * 2u);
    g_ctx.x_sum_x8 = (int32_t *)xaligned_alloc(128, HOST_MAX_Q3_GROUPS * 4u);
    g_ctx.xb_lohi_vtcm = (int8_t *)xaligned_alloc(128, (size_t)HOST_MAX_PREFILL_B * XB_LOHI_STRIDE_BYTES);

    const uint32_t q4_shapes[][2] = {
        { 2048u, 512u }, { 33u, 512u }, { 512u, 2048u },
        { 260u, 8192u }, { 128u, 256u }, { 33u, 256u }, { 128u, 4096u },
    };
    const uint32_t n_q4_shapes = (uint32_t)(sizeof(q4_shapes) / sizeof(q4_shapes[0]));
    for (uint32_t si = 0; si < n_q4_shapes; si++) {
        uint32_t rows = q4_shapes[si][0], cols = q4_shapes[si][1];
        uint32_t q_stride = cols >> 1, n_groups = cols >> 5, sc_row_bytes = n_groups << 1;
        uint32_t rem_hvx = (cols >> 8) & 7u;
        HVX_Vector v_tail_mask = Q6_V_vzero();
        if (rem_hvx > 0u) {
            *(HVX_Vector *)pad64 = Q6_V_vzero();
            for (uint32_t k = 0; k < (rem_hvx << 1); k++) pad64[k] = ~0ULL;
            v_tail_mask = *(const HVX_Vector *)pad64;
        }
        uint8_t  *qs_ddr  = (uint8_t *)xaligned_alloc(128, (size_t)rows * q_stride);
        uint16_t *sc_ddr  = (uint16_t *)xaligned_alloc(128, (size_t)rows * sc_row_bytes);
        uint8_t  *qs_vtcm = (uint8_t *)xaligned_alloc(128, (size_t)rows * q_stride + 1024u);
        uint16_t *sc_vtcm = (uint16_t *)xaligned_alloc(128, (size_t)rows * sc_row_bytes + 1024u);
        host_fill_q4_matrix(qs_ddr, sc_ddr, rows, cols);
        memcpy(qs_vtcm, qs_ddr, (size_t)rows * q_stride);
        memcpy(sc_vtcm, sc_ddr, (size_t)rows * sc_row_bytes);
        memset(sc_vtcm + ((size_t)rows * n_groups), 0xA5, 1024u);

        float *x_all = (float *)xaligned_alloc(128, 4u * (size_t)cols * sizeof(float));
        for (uint32_t t = 0; t < 4u; t++) {
            for (uint32_t c = 0; c < cols; c++) {
                x_all[(size_t)t * cols + c] = cosf((float)c * 0.09f - (float)t * 0.63f) * 0.68f;
            }
        }
        host_quantize_act_q4_batch(x_all, 4u, cols);
        float *y_single = (float *)xaligned_alloc(128, 4u * (size_t)rows * sizeof(float));
        float *y_cpu    = (float *)xaligned_alloc(128, 4u * (size_t)rows * sizeof(float));
        for (uint32_t t = 0; t < 4u; t++) {
            host_quantize_act_q4_single(x_all + (size_t)t * cols, cols);
            run_q4_gemv_range_core(qs_ddr, sc_ddr, y_single + (size_t)t * rows, rows, 0u, rows, cols, pad64);
            cpu_q4_g32_gemv_ref(qs_ddr, sc_ddr, rows, cols, x_all + (size_t)t * cols, y_cpu + (size_t)t * rows);

            if (cols == 512u) {
                HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f), v_zero = Q6_V_vzero();
                const HVX_Vector *xl = (const HVX_Vector *)g_ctx.x_lo;
                const HVX_Vector *xh = (const HVX_Vector *)g_ctx.x_hi;
                HVX_Vector xs = ((const HVX_Vector *)g_ctx.x_sum_x8)[0];
                HVX_Vector xc = ((const HVX_Vector *)g_ctx.x_sc_hf)[0];
                for (uint32_t r = 0; r < rows; r++) {
                    const HVX_Vector *qv = (const HVX_Vector *)(qs_vtcm + (size_t)r * 256u);
                    HVX_Vector ws = Q6_V_vand_VV(hvx_load_unaligned(sc_vtcm + (size_t)r * 16u), v_tail_mask);
                    float got = hvx_reduce_qf32_scalar(hvx_accum_tail2_first_aligned(qv, ws, xl, xh, xs, xc, v_0f, v_zero));
                    uint32_t b_ref, b_got;
                    memcpy(&b_ref, &y_single[(size_t)t * rows + r], 4u);
                    memcpy(&b_got, &got, 4u);
                    if (b_ref != b_got) {
                        fprintf(stderr, "MOE Q4 cols=512 tail2_first FAIL [%ux512] t=%u r=%u: ref=0x%08x got=0x%08x\n",
                            rows, t, r, b_ref, b_got);
                        return 31;
                    }
                }
            }
        }

        uint32_t r1_fast = host_q4_r1_fast(rows, cols);
        uint32_t *y_ddr_buf  = (uint32_t *)malloc((4u * (size_t)rows + 2u * HOST_CANARY_FLOATS) * 4u);
        uint32_t *y_vtcm_buf = (uint32_t *)malloc((4u * (size_t)rows + 2u * HOST_CANARY_FLOATS) * 4u);
        for (uint32_t b = 1u; b <= 4u; b++) {
            size_t n_out = (size_t)b * rows;
            host_fill_canary(y_ddr_buf, n_out);
            host_fill_canary(y_vtcm_buf, n_out);
            float *y_ddr  = (float *)(y_ddr_buf  + HOST_CANARY_FLOATS);
            float *y_vtcm = (float *)(y_vtcm_buf + HOST_CANARY_FLOATS);
            run_q4_gemm_batch_range_core(qs_ddr, sc_ddr, y_ddr, rows, 0u, rows, r1_fast, cols, b, v_tail_mask, pad64, 0u, 1u);
            run_q4_gemm_batch_range_core(qs_vtcm, sc_vtcm, y_vtcm, rows, 0u, rows, rows, cols, b, v_tail_mask, pad64, 0u, 0u);
            if (host_check_canary(y_ddr_buf, n_out, "moe_q4_ddr") != 0 ||
                host_check_canary(y_vtcm_buf, n_out, "moe_q4_vtcm") != 0) return 32;
            for (size_t i = 0; i < n_out; i++) {
                uint32_t b_ref, b_ddr, b_vtcm;
                memcpy(&b_ref,  &y_single[i], 4u);
                memcpy(&b_ddr,  &y_ddr[i],    4u);
                memcpy(&b_vtcm, &y_vtcm[i],   4u);
                if (b_ddr != b_ref || b_vtcm != b_ref) {
                    fprintf(stderr, "MOE Q4 BIT-EXACT FAIL [%ux%u] B=%u idx=%zu: single=0x%08x ddr=0x%08x vtcm=0x%08x\n",
                        rows, cols, b, i, b_ref, b_ddr, b_vtcm);
                    return 33;
                }
                float ce = fabsf(y_ddr[i] - y_cpu[i]);
                if (ce > worst_q4_cpu) worst_q4_cpu = ce;
            }
            total_cases++;
        }
        free(y_ddr_buf); free(y_vtcm_buf); free(y_single); free(y_cpu); free(x_all);
        free(qs_ddr); free(sc_ddr); free(qs_vtcm); free(sc_vtcm);
    }
    free(g_ctx.x_lo); free(g_ctx.x_hi); free(g_ctx.x_sc_hf); free(g_ctx.x_sum_x8); free(g_ctx.xb_lohi_vtcm);
    if (worst_q4_cpu > 0.005f) {
        fprintf(stderr, "MOE Q4 scalar ref diff too large: %.6f\n", worst_q4_cpu);
        return 34;
    }

    // Part 2: Q2_G32 & Q2_G64 Multi-Token MoE Kernels (hvx_q2g{32,64}_moe_rows_m)
    const uint32_t q2_shapes[][2] = {
        { 512u, 2048u }, { 2048u, 512u }, { 1024u, 2048u }, { 2048u, 1024u },
        { 1u, 512u }, { 3u, 512u }, { 5u, 1024u }, { 17u, 2048u }, { 33u, 512u },
    };
    const uint32_t n_q2_shapes = (uint32_t)(sizeof(q2_shapes) / sizeof(q2_shapes[0]));
    const uint32_t hads[2] = { 0u, 6u };

    for (uint32_t is_g64 = 0u; is_g64 <= 1u; is_g64++) {
        for (uint32_t hi = 0u; hi < 2u; hi++) {
            uint32_t had = hads[hi];
            for (uint32_t si = 0; si < n_q2_shapes; si++) {
                uint32_t rows = q2_shapes[si][0], cols = q2_shapes[si][1];
                uint32_t q_stride = cols >> 2;
                uint32_t n_sc = is_g64 ? (cols >> 6) : (cols >> 5);
                uint32_t n_g16 = cols >> 9;
                uint32_t pad_g = ((cols >> 5) + 63u) & ~63u;

                uint8_t  *qs = (uint8_t *)xaligned_alloc(128, (size_t)rows * q_stride);
                uint16_t *sc = (uint16_t *)xaligned_alloc(128, (size_t)rows * n_sc * 2u);
                host_fill_q2_matrix(qs, sc, rows, cols, is_g64, 0x100u * is_g64 + 17u * hi + si);

                float *x_all = (float *)xaligned_alloc(128, 4u * (size_t)cols * sizeof(float));
                for (uint32_t t = 0; t < 4u; t++) {
                    for (uint32_t c = 0; c < cols; c++) {
                        x_all[(size_t)t * cols + c] = sinf((float)c * 0.07f + (float)t * 1.13f + (float)si) * 0.55f;
                    }
                }

                int8_t   *xq[4][4];
                uint16_t *xsc[4];
                int32_t  *xsum[4], *xse[4], *xso[4];
                q2g32_act_view_t v32[4];
                q2g64_act_view_t v64[4];
                for (uint32_t t = 0; t < 4u; t++) {
                    for (uint32_t q = 0; q < 4u; q++) xq[t][q] = (int8_t *)xaligned_alloc(128, (size_t)n_g16 * 128u);
                    xsc[t]  = (uint16_t *)xaligned_alloc(128, (size_t)pad_g * 2u);
                    xsum[t] = (int32_t  *)xaligned_alloc(128, (size_t)pad_g * 4u);
                    xse[t]  = (int32_t  *)xaligned_alloc(128, (size_t)(pad_g >> 1) * 4u);
                    xso[t]  = (int32_t  *)xaligned_alloc(128, (size_t)(pad_g >> 1) * 4u);
                    memset(xsc[t],  0x5A, (size_t)pad_g * 2u);
                    memset(xsum[t], 0x5A, (size_t)pad_g * 4u);
                    memset(xse[t],  0x5A, (size_t)(pad_g >> 1) * 4u);
                    memset(xso[t],  0x5A, (size_t)(pad_g >> 1) * 4u);
                    if (!is_g64) {
                        hvx_quantize_act_q2g32_range(
                            x_all + (size_t)t * cols, NULL, 0u, had, 0u, n_g16,
                            (HVX_Vector *)xq[t][0], (HVX_Vector *)xq[t][1],
                            (HVX_Vector *)xq[t][2], (HVX_Vector *)xq[t][3],
                            xsc[t], xsum[t]
                        );
                        for (uint32_t pg = cols >> 5; pg < pad_g; pg++) { xsc[t][pg] = 0u; xsum[t][pg] = 0; }
                        v32[t].x0 = (const HVX_Vector *)xq[t][0];
                        v32[t].x1 = (const HVX_Vector *)xq[t][1];
                        v32[t].x2 = (const HVX_Vector *)xq[t][2];
                        v32[t].x3 = (const HVX_Vector *)xq[t][3];
                        v32[t].xsc = (const HVX_Vector *)xsc[t];
                        v32[t].xsum = (const HVX_Vector *)xsum[t];
                    } else {
                        hvx_quantize_act_q2g64_range(
                            x_all + (size_t)t * cols, NULL, 0u, had, 0u, n_g16,
                            (HVX_Vector *)xq[t][0], (HVX_Vector *)xq[t][1],
                            (HVX_Vector *)xq[t][2], (HVX_Vector *)xq[t][3],
                            xsc[t], xse[t], xso[t]
                        );
                        hvx_quantize_act_q2g64_pad_tail(cols, xsc[t], xse[t], xso[t]);
                        v64[t].x0  = (const HVX_Vector *)xq[t][0];
                        v64[t].x1  = (const HVX_Vector *)xq[t][1];
                        v64[t].x2  = (const HVX_Vector *)xq[t][2];
                        v64[t].x3  = (const HVX_Vector *)xq[t][3];
                        v64[t].xsc = (const HVX_Vector *)xsc[t];
                        v64[t].xse = (const HVX_Vector *)xse[t];
                        v64[t].xso = (const HVX_Vector *)xso[t];
                    }
                }

                float *y_single[4], *y_cpu[4];
                for (uint32_t t = 0; t < 4u; t++) {
                    y_single[t] = (float *)xaligned_alloc(128, (size_t)rows * 4u);
                    y_cpu[t]    = (float *)xaligned_alloc(128, (size_t)rows * 4u);
                    float *p1[1] = { y_single[t] };
                    if (!is_g64) hvx_q2g32_moe_rows_m(qs, sc, rows, cols, 0u, rows, &v32[t], 1u, p1, pad64, 1u);
                    else         hvx_q2g64_moe_rows_m(qs, sc, rows, cols, 0u, rows, &v64[t], 1u, p1, pad64, 1u);
                    cpu_q2_gemv_ref(qs, sc, rows, cols, is_g64, had, x_all + (size_t)t * cols, y_cpu[t]);
                }

                for (uint32_t m = 1u; m <= 4u; m++) {
                    uint32_t *y_buf[4];
                    float *y_out[4];
                    for (uint32_t c = 0; c < m; c++) {
                        y_buf[c] = (uint32_t *)malloc(((size_t)rows + 2u * HOST_CANARY_FLOATS) * 4u);
                        host_fill_canary(y_buf[c], rows);
                        y_out[c] = (float *)(y_buf[c] + HOST_CANARY_FLOATS);
                    }
                    uint32_t mid = rows >> 1;
                    if (!is_g64) {
                        hvx_q2g32_moe_rows_m(qs, sc, rows, cols, 0u, mid, v32, m, y_out, pad64, 1u);
                        hvx_q2g32_moe_rows_m(qs, sc, rows, cols, mid, rows, v32, m, y_out, pad64, 1u);
                    } else {
                        hvx_q2g64_moe_rows_m(qs, sc, rows, cols, 0u, mid, v64, m, y_out, pad64, 1u);
                        hvx_q2g64_moe_rows_m(qs, sc, rows, cols, mid, rows, v64, m, y_out, pad64, 1u);
                    }
                    for (uint32_t c = 0; c < m; c++) {
                        if (host_check_canary(y_buf[c], rows, "moe_q2_out") != 0) return 35;
                        for (uint32_t r = 0; r < rows; r++) {
                            uint32_t b_ref, b_got;
                            memcpy(&b_ref, &y_single[c][r], 4u);
                            memcpy(&b_got, &y_out[c][r], 4u);
                            if (b_ref != b_got) {
                                fprintf(stderr, "MOE Q2_%s BIT-EXACT FAIL [%ux%u] had=%u m=%u tok=%u r=%u: m1=0x%08x (%.9g) bm=0x%08x (%.9g)\n",
                                    is_g64 ? "G64" : "G32", rows, cols, had, m, c, r,
                                    b_ref, y_single[c][r], b_got, y_out[c][r]);
                                return 36;
                            }
                            float ce = fabsf(y_out[c][r] - y_cpu[c][r]);
                            if (!is_g64) { if (ce > worst_q2g32_cpu) worst_q2g32_cpu = ce; }
                            else         { if (ce > worst_q2g64_cpu) worst_q2g64_cpu = ce; }
                        }
                        free(y_buf[c]);
                    }
                    total_cases++;
                }

                for (uint32_t t = 0; t < 4u; t++) {
                    for (uint32_t q = 0; q < 4u; q++) free(xq[t][q]);
                    free(xsc[t]); free(xsum[t]); free(xse[t]); free(xso[t]);
                    free(y_single[t]); free(y_cpu[t]);
                }
                free(x_all); free(qs); free(sc);
            }
        }
    }
    if (worst_q2g32_cpu > 0.005f || worst_q2g64_cpu > 0.005f) {
        fprintf(stderr, "MOE Q2 scalar ref diff too large: g32=%.6f g64=%.6f\n", worst_q2g32_cpu, worst_q2g64_cpu);
        return 37;
    }

    // Part 3: Full Qwen4-35B-A3B MoE Layer Simulation (hs=2048, hc=4, inter=512, top_k=8, B=4)
    const uint32_t hs = 2048u, hc = 4u, inter = 512u, top_k = 8u, n_exp = 16u, B = 4u;
    for (uint32_t is_g64 = 0u; is_g64 <= 1u; is_g64++) {
        uint32_t g_q_stride = hs >> 2, d_q_stride = inter >> 2;
        uint32_t g_n_sc = is_g64 ? (hs >> 6) : (hs >> 5);
        uint32_t d_n_sc = is_g64 ? (inter >> 6) : (inter >> 5);

        uint8_t  *e_gqs[16], *e_uqs[16], *e_dqs[16];
        uint16_t *e_gsc[16], *e_usc[16], *e_dsc[16];
        for (uint32_t e = 0; e < n_exp; e++) {
            e_gqs[e] = (uint8_t  *)xaligned_alloc(128, (size_t)inter * g_q_stride);
            e_gsc[e] = (uint16_t *)xaligned_alloc(128, (size_t)inter * g_n_sc * 2u);
            e_uqs[e] = (uint8_t  *)xaligned_alloc(128, (size_t)inter * g_q_stride);
            e_usc[e] = (uint16_t *)xaligned_alloc(128, (size_t)inter * g_n_sc * 2u);
            e_dqs[e] = (uint8_t  *)xaligned_alloc(128, (size_t)hs * d_q_stride);
            e_dsc[e] = (uint16_t *)xaligned_alloc(128, (size_t)hs * d_n_sc * 2u);
            host_fill_q2_matrix(e_gqs[e], e_gsc[e], inter, hs, is_g64, 1000u + e * 3u + is_g64 * 999u);
            host_fill_q2_matrix(e_uqs[e], e_usc[e], inter, hs, is_g64, 2000u + e * 3u + is_g64 * 999u);
            host_fill_q2_matrix(e_dqs[e], e_dsc[e], hs, inter, is_g64, 3000u + e * 3u + is_g64 * 999u);
        }

        uint32_t top_idx[4][8];
        float    top_w[4][8];
        for (uint32_t t = 0; t < B; t++) {
            float rl[16];
            for (uint32_t e = 0; e < n_exp; e++) {
                if (e == 0u) rl[e] = 0.25f;
                else if (e == 1u) rl[e] = 0.20f;
                else if (e == 2u || e == 3u) rl[e] = 0.12f;
                else if (e == 6u || e == 7u) rl[e] = (t < 3u) ? 0.09f : 0.02f;
                else rl[e] = 0.01f * (float)(((e * 7u + t * 5u) % 11u) + 1u);
            }
            for (uint32_t k = 0; k < top_k; k++) { top_idx[t][k] = 0u; top_w[t][k] = -1e30f; }
            for (uint32_t e = 0; e < n_exp; e++) {
                float p = rl[e];
                if (p > top_w[t][top_k - 1u]) {
                    uint32_t ins = top_k - 1u;
                    while (ins > 0u && p > top_w[t][ins - 1u]) {
                        top_idx[t][ins] = top_idx[t][ins - 1u];
                        top_w[t][ins] = top_w[t][ins - 1u];
                        ins--;
                    }
                    top_idx[t][ins] = e;
                    top_w[t][ins] = p;
                }
            }
            if (t == 3u) { top_idx[t][6] = 2u; top_idx[t][7] = 2u; }
            float s = 0.0f;
            for (uint32_t k = 0; k < top_k; k++) s += top_w[t][k];
            for (uint32_t k = 0; k < top_k; k++) top_w[t][k] /= s;
        }
        for (uint32_t t = 0; t < B; t++) {
            uint32_t pos2 = 99u, pos3 = 99u;
            for (uint32_t k = 0; k < top_k; k++) {
                if (top_idx[t][k] == 2u && pos2 == 99u) pos2 = k;
                if (top_idx[t][k] == 3u && pos3 == 99u) pos3 = k;
            }
            if (!(pos2 < pos3)) {
                fprintf(stderr, "MOE tie-break determinism FAIL on tok=%u: pos2=%u pos3=%u\n", t, pos2, pos3);
                return 38;
            }
        }

        float *mixed_in  = (float *)xaligned_alloc(128, (size_t)B * hs * 4u);
        float *shexp_out = (float *)xaligned_alloc(128, (size_t)B * hs * 4u);
        float *h_init    = (float *)xaligned_alloc(128, (size_t)B * hc * hs * 4u);
        float ffn_inj[4][4];
        for (uint32_t t = 0; t < B; t++) {
            for (uint32_t d = 0; d < hs; d++) {
                mixed_in[(size_t)t * hs + d]  = sinf((float)d * 0.05f + (float)t * 0.91f) * 0.5f;
                shexp_out[(size_t)t * hs + d] = cosf((float)d * 0.03f - (float)t * 0.47f) * 0.25f;
            }
            for (uint32_t s = 0; s < hc; s++) {
                ffn_inj[t][s] = 0.8f + 0.15f * (float)s + 0.05f * (float)t;
                for (uint32_t d = 0; d < hs; d++) {
                    h_init[((size_t)t * hc + s) * hs + d] = sinf((float)d * 0.02f + (float)s + (float)t) * 0.4f;
                }
            }
        }

        int8_t *mxq[4][4]; uint16_t *mxsc[4]; int32_t *mxsum[4], *mxse[4], *mxso[4];
        q2g32_act_view_t mv32[4]; q2g64_act_view_t mv64[4];
        for (uint32_t t = 0; t < B; t++) {
            for (uint32_t q = 0; q < 4u; q++) mxq[t][q] = (int8_t *)xaligned_alloc(128, 4u * 128u);
            mxsc[t] = (uint16_t *)xaligned_alloc(128, 64u * 2u);
            mxsum[t] = (int32_t *)xaligned_alloc(128, 64u * 4u);
            mxse[t] = (int32_t *)xaligned_alloc(128, 32u * 4u);
            mxso[t] = (int32_t *)xaligned_alloc(128, 32u * 4u);
            if (!is_g64) {
                hvx_quantize_act_q2g32_range(mixed_in + (size_t)t * hs, NULL, 0u, 0u, 0u, 4u,
                    (HVX_Vector *)mxq[t][0], (HVX_Vector *)mxq[t][1], (HVX_Vector *)mxq[t][2], (HVX_Vector *)mxq[t][3],
                    mxsc[t], mxsum[t]);
                mv32[t].x0 = (const HVX_Vector *)mxq[t][0]; mv32[t].x1 = (const HVX_Vector *)mxq[t][1];
                mv32[t].x2 = (const HVX_Vector *)mxq[t][2]; mv32[t].x3 = (const HVX_Vector *)mxq[t][3];
                mv32[t].xsc = (const HVX_Vector *)mxsc[t]; mv32[t].xsum = (const HVX_Vector *)mxsum[t];
            } else {
                hvx_quantize_act_q2g64_range(mixed_in + (size_t)t * hs, NULL, 0u, 0u, 0u, 4u,
                    (HVX_Vector *)mxq[t][0], (HVX_Vector *)mxq[t][1], (HVX_Vector *)mxq[t][2], (HVX_Vector *)mxq[t][3],
                    mxsc[t], mxse[t], mxso[t]);
                hvx_quantize_act_q2g64_pad_tail(hs, mxsc[t], mxse[t], mxso[t]);
                mv64[t].x0 = (const HVX_Vector *)mxq[t][0]; mv64[t].x1 = (const HVX_Vector *)mxq[t][1];
                mv64[t].x2 = (const HVX_Vector *)mxq[t][2]; mv64[t].x3 = (const HVX_Vector *)mxq[t][3];
                mv64[t].xsc = (const HVX_Vector *)mxsc[t]; mv64[t].xse = (const HVX_Vector *)mxse[t]; mv64[t].xso = (const HVX_Vector *)mxso[t];
            }
        }

        float *h_m9    = (float *)xaligned_alloc(128, (size_t)B * hc * hs * 4u);
        float *h_m1415 = (float *)xaligned_alloc(128, (size_t)B * hc * hs * 4u);
        float *h_m16   = (float *)xaligned_alloc(128, (size_t)B * hc * hs * 4u);
        float *h_cpu   = (float *)xaligned_alloc(128, (size_t)B * hc * hs * 4u);
        float *exp_out = (float *)xaligned_alloc(128, (size_t)B * top_k * hs * 4u);
        float exp_w_tbl[4][8];
        float *gbuf = (float *)xaligned_alloc(128, 4u * inter * 4u);
        float *ubuf = (float *)xaligned_alloc(128, 4u * inter * 4u);
        int8_t *dxq[4][4]; uint16_t *dxsc[4]; int32_t *dxsum[4], *dxse[4], *dxso[4];
        for (uint32_t c = 0; c < 4u; c++) {
            for (uint32_t q = 0; q < 4u; q++) dxq[c][q] = (int8_t *)xaligned_alloc(128, 128u);
            dxsc[c] = (uint16_t *)xaligned_alloc(128, 64u * 2u);
            dxsum[c] = (int32_t *)xaligned_alloc(128, 64u * 4u);
            dxse[c] = (int32_t *)xaligned_alloc(128, 32u * 4u);
            dxso[c] = (int32_t *)xaligned_alloc(128, 32u * 4u);
        }

        // (a) Single-token Method 9 (in-order k = 0..7)
        memcpy(h_m9, h_init, (size_t)B * hc * hs * 4u);
        for (uint32_t t = 0; t < B; t++) {
            for (uint32_t k = 0; k < top_k; k++) {
                uint32_t e = top_idx[t][k];
                float *pg[1] = { gbuf }, *pu[1] = { ubuf }, *pd[1] = { exp_out + ((size_t)t * top_k + k) * hs };
                if (!is_g64) {
                    hvx_q2g32_moe_rows_m(e_gqs[e], e_gsc[e], inter, hs, 0u, inter, &mv32[t], 1u, pg, pad64, 1u);
                    hvx_q2g32_moe_rows_m(e_uqs[e], e_usc[e], inter, hs, 0u, inter, &mv32[t], 1u, pu, pad64, 1u);
                    hvx_quantize_act_q2g32_range(gbuf, ubuf, 1u, 0u, 0u, 1u,
                        (HVX_Vector *)dxq[0][0], (HVX_Vector *)dxq[0][1], (HVX_Vector *)dxq[0][2], (HVX_Vector *)dxq[0][3],
                        dxsc[0], dxsum[0]);
                    for (uint32_t pg_i = 16u; pg_i < 64u; pg_i++) { dxsc[0][pg_i] = 0u; dxsum[0][pg_i] = 0; }
                    q2g32_act_view_t dv = { (const HVX_Vector *)dxq[0][0], (const HVX_Vector *)dxq[0][1],
                        (const HVX_Vector *)dxq[0][2], (const HVX_Vector *)dxq[0][3],
                        (const HVX_Vector *)dxsc[0], (const HVX_Vector *)dxsum[0] };
                    hvx_q2g32_moe_rows_m(e_dqs[e], e_dsc[e], hs, inter, 0u, hs, &dv, 1u, pd, pad64, 1u);
                } else {
                    hvx_q2g64_moe_rows_m(e_gqs[e], e_gsc[e], inter, hs, 0u, inter, &mv64[t], 1u, pg, pad64, 1u);
                    hvx_q2g64_moe_rows_m(e_uqs[e], e_usc[e], inter, hs, 0u, inter, &mv64[t], 1u, pu, pad64, 1u);
                    hvx_quantize_act_q2g64_range(gbuf, ubuf, 1u, 0u, 0u, 1u,
                        (HVX_Vector *)dxq[0][0], (HVX_Vector *)dxq[0][1], (HVX_Vector *)dxq[0][2], (HVX_Vector *)dxq[0][3],
                        dxsc[0], dxse[0], dxso[0]);
                    hvx_quantize_act_q2g64_pad_tail(inter, dxsc[0], dxse[0], dxso[0]);
                    q2g64_act_view_t dv = { (const HVX_Vector *)dxq[0][0], (const HVX_Vector *)dxq[0][1],
                        (const HVX_Vector *)dxq[0][2], (const HVX_Vector *)dxq[0][3],
                        (const HVX_Vector *)dxsc[0], (const HVX_Vector *)dxse[0], (const HVX_Vector *)dxso[0] };
                    hvx_q2g64_moe_rows_m(e_dqs[e], e_dsc[e], hs, inter, 0u, hs, &dv, 1u, pd, pad64, 1u);
                }
                exp_w_tbl[t][k] = top_w[t][k];
            }
            host_hvx_qwen4_moe_reduce_and_inject(
                shexp_out + (size_t)t * hs, exp_out + (size_t)t * top_k * hs, exp_w_tbl[t],
                top_k, ffn_inj[t], h_m9 + (size_t)t * hc * hs, hs, hc);
        }

        // (b) Single-token Method 14+15 split under scrambled cache-hit/miss permutation
        const uint32_t perm[8] = { 5u, 1u, 7u, 3u, 6u, 2u, 0u, 4u };
        memcpy(h_m1415, h_init, (size_t)B * hc * hs * 4u);
        memset(exp_out, 0xCC, (size_t)B * top_k * hs * 4u);
        for (uint32_t t = 0; t < B; t++) {
            for (uint32_t pi = 0; pi < top_k; pi++) {
                uint32_t k = perm[pi];
                uint32_t e = top_idx[t][k];
                float *pg[1] = { gbuf }, *pu[1] = { ubuf }, *pd[1] = { exp_out + ((size_t)t * top_k + k) * hs };
                if (!is_g64) {
                    hvx_q2g32_moe_rows_m(e_gqs[e], e_gsc[e], inter, hs, 0u, inter, &mv32[t], 1u, pg, pad64, 1u);
                    hvx_q2g32_moe_rows_m(e_uqs[e], e_usc[e], inter, hs, 0u, inter, &mv32[t], 1u, pu, pad64, 1u);
                    hvx_quantize_act_q2g32_range(gbuf, ubuf, 1u, 0u, 0u, 1u,
                        (HVX_Vector *)dxq[0][0], (HVX_Vector *)dxq[0][1], (HVX_Vector *)dxq[0][2], (HVX_Vector *)dxq[0][3],
                        dxsc[0], dxsum[0]);
                    for (uint32_t pg_i = 16u; pg_i < 64u; pg_i++) { dxsc[0][pg_i] = 0u; dxsum[0][pg_i] = 0; }
                    q2g32_act_view_t dv = { (const HVX_Vector *)dxq[0][0], (const HVX_Vector *)dxq[0][1],
                        (const HVX_Vector *)dxq[0][2], (const HVX_Vector *)dxq[0][3],
                        (const HVX_Vector *)dxsc[0], (const HVX_Vector *)dxsum[0] };
                    hvx_q2g32_moe_rows_m(e_dqs[e], e_dsc[e], hs, inter, 0u, hs, &dv, 1u, pd, pad64, 1u);
                } else {
                    hvx_q2g64_moe_rows_m(e_gqs[e], e_gsc[e], inter, hs, 0u, inter, &mv64[t], 1u, pg, pad64, 1u);
                    hvx_q2g64_moe_rows_m(e_uqs[e], e_usc[e], inter, hs, 0u, inter, &mv64[t], 1u, pu, pad64, 1u);
                    hvx_quantize_act_q2g64_range(gbuf, ubuf, 1u, 0u, 0u, 1u,
                        (HVX_Vector *)dxq[0][0], (HVX_Vector *)dxq[0][1], (HVX_Vector *)dxq[0][2], (HVX_Vector *)dxq[0][3],
                        dxsc[0], dxse[0], dxso[0]);
                    hvx_quantize_act_q2g64_pad_tail(inter, dxsc[0], dxse[0], dxso[0]);
                    q2g64_act_view_t dv = { (const HVX_Vector *)dxq[0][0], (const HVX_Vector *)dxq[0][1],
                        (const HVX_Vector *)dxq[0][2], (const HVX_Vector *)dxq[0][3],
                        (const HVX_Vector *)dxsc[0], (const HVX_Vector *)dxse[0], (const HVX_Vector *)dxso[0] };
                    hvx_q2g64_moe_rows_m(e_dqs[e], e_dsc[e], hs, inter, 0u, hs, &dv, 1u, pd, pad64, 1u);
                }
                exp_w_tbl[t][k] = top_w[t][k];
            }
            host_hvx_qwen4_moe_reduce_and_inject(
                shexp_out + (size_t)t * hs, exp_out + (size_t)t * top_k * hs, exp_w_tbl[t],
                top_k, ffn_inj[t], h_m1415 + (size_t)t * hc * hs, hs, hc);
        }

        // (c) Batched Method 16 grouped by unique expert in REVERSED order (e = 15..0)
        memcpy(h_m16, h_init, (size_t)B * hc * hs * 4u);
        memset(exp_out, 0x33, (size_t)B * top_k * hs * 4u);
        for (int ei = (int)n_exp - 1; ei >= 0; ei--) {
            uint32_t e = (uint32_t)ei;
            uint32_t m_tot = 0u;
            uint32_t g_tok[16], g_k[16];
            float    g_w[16];
            for (uint32_t t = 0; t < B; t++) {
                for (uint32_t k = 0; k < top_k; k++) {
                    if (top_idx[t][k] == e) {
                        g_tok[m_tot] = t; g_k[m_tot] = k; g_w[m_tot] = top_w[t][k]; m_tot++;
                    }
                }
            }
            for (uint32_t j0 = 0; j0 < m_tot; j0 += 4u) {
                uint32_t mc = (m_tot - j0) < 4u ? (m_tot - j0) : 4u;
                float *pg[4], *pu[4], *pd[4];
                for (uint32_t c = 0; c < mc; c++) {
                    pg[c] = gbuf + (size_t)c * inter;
                    pu[c] = ubuf + (size_t)c * inter;
                    pd[c] = exp_out + ((size_t)g_tok[j0 + c] * top_k + g_k[j0 + c]) * hs;
                    exp_w_tbl[g_tok[j0 + c]][g_k[j0 + c]] = g_w[j0 + c];
                }
                if (!is_g64) {
                    q2g32_act_view_t gv[4], dv[4];
                    for (uint32_t c = 0; c < mc; c++) gv[c] = mv32[g_tok[j0 + c]];
                    hvx_q2g32_moe_rows_m(e_gqs[e], e_gsc[e], inter, hs, 0u, inter, gv, mc, pg, pad64, 1u);
                    hvx_q2g32_moe_rows_m(e_uqs[e], e_usc[e], inter, hs, 0u, inter, gv, mc, pu, pad64, 1u);
                    for (uint32_t c = 0; c < mc; c++) {
                        hvx_quantize_act_q2g32_range(pg[c], pu[c], 1u, 0u, 0u, 1u,
                            (HVX_Vector *)dxq[c][0], (HVX_Vector *)dxq[c][1], (HVX_Vector *)dxq[c][2], (HVX_Vector *)dxq[c][3],
                            dxsc[c], dxsum[c]);
                        for (uint32_t pg_i = 16u; pg_i < 64u; pg_i++) { dxsc[c][pg_i] = 0u; dxsum[c][pg_i] = 0; }
                        dv[c].x0 = (const HVX_Vector *)dxq[c][0]; dv[c].x1 = (const HVX_Vector *)dxq[c][1];
                        dv[c].x2 = (const HVX_Vector *)dxq[c][2]; dv[c].x3 = (const HVX_Vector *)dxq[c][3];
                        dv[c].xsc = (const HVX_Vector *)dxsc[c]; dv[c].xsum = (const HVX_Vector *)dxsum[c];
                    }
                    hvx_q2g32_moe_rows_m(e_dqs[e], e_dsc[e], hs, inter, 0u, hs, dv, mc, pd, pad64, 1u);
                } else {
                    q2g64_act_view_t gv[4], dv[4];
                    for (uint32_t c = 0; c < mc; c++) gv[c] = mv64[g_tok[j0 + c]];
                    hvx_q2g64_moe_rows_m(e_gqs[e], e_gsc[e], inter, hs, 0u, inter, gv, mc, pg, pad64, 1u);
                    hvx_q2g64_moe_rows_m(e_uqs[e], e_usc[e], inter, hs, 0u, inter, gv, mc, pu, pad64, 1u);
                    for (uint32_t c = 0; c < mc; c++) {
                        hvx_quantize_act_q2g64_range(pg[c], pu[c], 1u, 0u, 0u, 1u,
                            (HVX_Vector *)dxq[c][0], (HVX_Vector *)dxq[c][1], (HVX_Vector *)dxq[c][2], (HVX_Vector *)dxq[c][3],
                            dxsc[c], dxse[c], dxso[c]);
                        hvx_quantize_act_q2g64_pad_tail(inter, dxsc[c], dxse[c], dxso[c]);
                        dv[c].x0 = (const HVX_Vector *)dxq[c][0]; dv[c].x1 = (const HVX_Vector *)dxq[c][1];
                        dv[c].x2 = (const HVX_Vector *)dxq[c][2]; dv[c].x3 = (const HVX_Vector *)dxq[c][3];
                        dv[c].xsc = (const HVX_Vector *)dxsc[c]; dv[c].xse = (const HVX_Vector *)dxse[c]; dv[c].xso = (const HVX_Vector *)dxso[c];
                    }
                    hvx_q2g64_moe_rows_m(e_dqs[e], e_dsc[e], hs, inter, 0u, hs, dv, mc, pd, pad64, 1u);
                }
            }
        }
        for (uint32_t t = 0; t < B; t++) {
            host_hvx_qwen4_moe_reduce_and_inject(
                shexp_out + (size_t)t * hs, exp_out + (size_t)t * top_k * hs, exp_w_tbl[t],
                top_k, ffn_inj[t], h_m16 + (size_t)t * hc * hs, hs, hc);
        }

        // (d) Independent scalar FP32 MoE layer reference
        memcpy(h_cpu, h_init, (size_t)B * hc * hs * 4u);
        float *cg = (float *)malloc((size_t)inter * 4u);
        float *cu = (float *)malloc((size_t)inter * 4u);
        float *cd = (float *)malloc((size_t)hs * 4u);
        float *cacc = (float *)malloc((size_t)hs * 4u);
        for (uint32_t t = 0; t < B; t++) {
            memcpy(cacc, shexp_out + (size_t)t * hs, (size_t)hs * 4u);
            for (uint32_t k = 0; k < top_k; k++) {
                uint32_t e = top_idx[t][k];
                cpu_q2_gemv_ref(e_gqs[e], e_gsc[e], inter, hs, is_g64, 0u, mixed_in + (size_t)t * hs, cg);
                cpu_q2_gemv_ref(e_uqs[e], e_usc[e], inter, hs, is_g64, 0u, mixed_in + (size_t)t * hs, cu);
                for (uint32_t i = 0; i < inter; i++) {
                    cg[i] = (cg[i] / (1.0f + expf(-cg[i]))) * cu[i];
                }
                cpu_q2_gemv_ref(e_dqs[e], e_dsc[e], hs, inter, is_g64, 0u, cg, cd);
                for (uint32_t d = 0; d < hs; d++) cacc[d] += top_w[t][k] * cd[d];
            }
            for (uint32_t s = 0; s < hc; s++) {
                float *dst = h_cpu + ((size_t)t * hc + s) * hs;
                for (uint32_t d = 0; d < hs; d++) dst[d] += ffn_inj[t][s] * cacc[d];
            }
        }
        free(cg); free(cu); free(cd); free(cacc);

        float worst_layer_cpu = 0.0f;
        size_t tot_f = (size_t)B * hc * hs;
        for (size_t i = 0; i < tot_f; i++) {
            uint32_t b9, b14, b16;
            memcpy(&b9,  &h_m9[i],    4u);
            memcpy(&b14, &h_m1415[i], 4u);
            memcpy(&b16, &h_m16[i],   4u);
            if (b9 != b14 || b9 != b16) {
                fprintf(stderr, "MOE LAYER (%s) BIT-EXACT FAIL idx=%zu: m9=0x%08x m1415=0x%08x m16=0x%08x\n",
                    is_g64 ? "Q2_G64" : "Q2_G32", i, b9, b14, b16);
                return 39;
            }
            float ce = fabsf(h_m16[i] - h_cpu[i]);
            if (ce > worst_layer_cpu) worst_layer_cpu = ce;
        }
        if (worst_layer_cpu > 0.02f) {
            fprintf(stderr, "MOE LAYER (%s) scalar ref diff too large: %.6f\n", is_g64 ? "Q2_G64" : "Q2_G32", worst_layer_cpu);
            return 40;
        }
        total_cases++;

        for (uint32_t c = 0; c < 4u; c++) {
            for (uint32_t q = 0; q < 4u; q++) free(dxq[c][q]);
            free(dxsc[c]); free(dxsum[c]); free(dxse[c]); free(dxso[c]);
        }
        for (uint32_t t = 0; t < B; t++) {
            for (uint32_t q = 0; q < 4u; q++) free(mxq[t][q]);
            free(mxsc[t]); free(mxsum[t]); free(mxse[t]); free(mxso[t]);
        }
        for (uint32_t e = 0; e < n_exp; e++) {
            free(e_gqs[e]); free(e_gsc[e]); free(e_uqs[e]); free(e_usc[e]); free(e_dqs[e]); free(e_dsc[e]);
        }
        free(mixed_in); free(shexp_out); free(h_init);
        free(h_m9); free(h_m1415); free(h_m16); free(h_cpu); free(exp_out); free(gbuf); free(ubuf);
    }

    printf("MOE_SELF_TEST PASS: %u cases (ALL 0-BIT EXACT: Q4 cols=512 + Q2_G32/G64 m=1..4 + full 4x8 MoE layer w/ ties, duplicates & cache-split!) | cpu_q4=%.5f cpu_q2g32=%.5f cpu_q2g64=%.5f\n",
        total_cases, worst_q4_cpu, worst_q2g32_cpu, worst_q2g64_cpu);
    return 0;
}

// Allocate a 128B-aligned buffer whose padded end sits flush against a PROT_NONE guard page.
// Any trailing bytes in [exact_bytes .. padded_bytes) are poisoned with f16 NaN (0x7E00) so
// both vector over-reads (SIGSEGV) and sub-vector scale over-reads (NaN) are caught immediately.
typedef struct {
    void   *map_base;
    size_t  map_len;
    uint8_t *ptr;
} host_guard_buf_t;

static host_guard_buf_t host_alloc_guarded_blob(size_t exact_bytes) {
    long ps = sysconf(_SC_PAGESIZE);
    size_t page_sz = (ps > 0) ? (size_t)ps : 4096u;
    size_t aligned_sz = (exact_bytes + 127u) & ~(size_t)127u;
    if (aligned_sz == 0u) aligned_sz = 128u;
    size_t rw_len = (aligned_sz + page_sz - 1u) & ~(page_sz - 1u);
    size_t total_len = rw_len + page_sz;
    void *m = mmap(NULL, total_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) {
        fprintf(stderr, "mmap(%zu) failed\n", total_len);
        exit(2);
    }
    if (mprotect((uint8_t *)m + rw_len, page_sz, PROT_NONE) != 0) {
        fprintf(stderr, "mprotect guard page failed\n");
        exit(2);
    }
    uint8_t *ptr = (uint8_t *)m + (rw_len - aligned_sz);
    // Poison trailing padding bytes with f16 quiet NaN (0x7E00)
    for (size_t off = exact_bytes; off + 1u < aligned_sz; off += 2u) {
        ptr[off + 0u] = 0x00u;
        ptr[off + 1u] = 0x7Eu;
    }
    host_guard_buf_t g = { m, total_len, ptr };
    return g;
}

static void host_free_guarded_blob(host_guard_buf_t g) {
    if (g.map_base) munmap(g.map_base, g.map_len);
}

// Legacy reference Q2_G32 GEMV matching run_q2g32_experts_slice verbatim (2-row hvx_reduce2_qf32_store).
static void host_old_q2g32_gemv_ref(
    const uint8_t *qs, const uint16_t *sc, uint32_t rows, uint32_t cols,
    const q2e_act_g32_t *act, float *dst, uint64_t *sc_pad64
) {
    uint32_t q_stride = cols >> 2;
    uint32_t n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1;
    uint32_t n_hvx = cols >> 9;
    uint32_t rem = n_hvx & 3u;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_mask = q2e_make_tail_mask_q2g32(rem);
    const uint8_t *sc_b = (const uint8_t *)sc;
    uint32_t r1_fast = rows;
    if (rem > 0u) {
        uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
        r1_fast = (rows > tail_safe) ? (rows - tail_safe) : 0u;
    }
    uint32_t r = 0u;
    for (; r + 1u < r1_fast; r += 2u) {
        HVX_Vector a0 = hvx_q2g32_dot_row_mod32(
            (const HVX_Vector *)(qs + (size_t)(r + 0u) * q_stride),
            sc_b, (size_t)(r + 0u) * sc_row_bytes, n_hvx,
            act->xq0, act->xq1, act->xq2, act->xq3, act->xsc, act->xsum, v_03, v_zero, v_mask
        );
        HVX_Vector a1 = hvx_q2g32_dot_row_mod32(
            (const HVX_Vector *)(qs + (size_t)(r + 1u) * q_stride),
            sc_b, (size_t)(r + 1u) * sc_row_bytes, n_hvx,
            act->xq0, act->xq1, act->xq2, act->xq3, act->xsc, act->xsum, v_03, v_zero, v_mask
        );
        hvx_reduce2_qf32_store(a0, a1, &dst[r + 0u], &dst[r + 1u]);
    }
    if (r < r1_fast) {
        HVX_Vector a0 = hvx_q2g32_dot_row_mod32(
            (const HVX_Vector *)(qs + (size_t)r * q_stride),
            sc_b, (size_t)r * sc_row_bytes, n_hvx,
            act->xq0, act->xq1, act->xq2, act->xq3, act->xsc, act->xsum, v_03, v_zero, v_mask
        );
        dst[r] = hvx_reduce_qf32_scalar(a0);
        r++;
    }
    for (; r < rows; r++) {
        dst[r] = q2e_q2g32_dot_row_safe_raw(
            (const HVX_Vector *)(qs + (size_t)r * q_stride),
            sc + (size_t)r * n_groups, n_hvx, act, sc_pad64
        );
    }
}

// Legacy reference Q2_G64 GEMV matching run_q2g64_experts_slice verbatim (2-row hvx_reduce2_qf32_store).
static void host_old_q2g64_gemv_ref(
    const uint8_t *qs, const uint16_t *sc, uint32_t rows, uint32_t cols,
    const q2e_act_g64_t *act, float *dst, uint64_t *sc_pad64
) {
    uint32_t q_stride = cols >> 2;
    uint32_t n_groups = cols >> 6;
    uint32_t sc_row_bytes = n_groups << 1;
    uint32_t n_hvx = cols >> 9;
    uint32_t rem = n_hvx & 3u;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_mask = hvx_make_tail_mask_q2g64(rem);
    const uint8_t *sc_b = (const uint8_t *)sc;
    uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
    uint32_t r1_fast = (rows > tail_safe) ? (rows - tail_safe) : 0u;
    uint32_t r = 0u;
    for (; r + 1u < r1_fast; r += 2u) {
        HVX_Vector a0 = hvx_q2g64_dot_row_mod16(
            (const HVX_Vector *)(qs + (size_t)(r + 0u) * q_stride),
            sc_b, (size_t)(r + 0u) * sc_row_bytes, n_hvx,
            act->xq0, act->xq1, act->xq2, act->xq3, act->xsc, act->xse, act->xso, v_03, v_zero, v_mask
        );
        HVX_Vector a1 = hvx_q2g64_dot_row_mod16(
            (const HVX_Vector *)(qs + (size_t)(r + 1u) * q_stride),
            sc_b, (size_t)(r + 1u) * sc_row_bytes, n_hvx,
            act->xq0, act->xq1, act->xq2, act->xq3, act->xsc, act->xse, act->xso, v_03, v_zero, v_mask
        );
        hvx_reduce2_qf32_store(a0, a1, &dst[r + 0u], &dst[r + 1u]);
    }
    if (r < r1_fast) {
        HVX_Vector a0 = hvx_q2g64_dot_row_mod16(
            (const HVX_Vector *)(qs + (size_t)r * q_stride),
            sc_b, (size_t)r * sc_row_bytes, n_hvx,
            act->xq0, act->xq1, act->xq2, act->xq3, act->xsc, act->xse, act->xso, v_03, v_zero, v_mask
        );
        dst[r] = hvx_reduce_qf32_scalar(a0);
        r++;
    }
    for (; r < rows; r++) {
        dst[r] = hvx_q2g64_dot_row_safe_raw(
            (const HVX_Vector *)(qs + (size_t)r * q_stride),
            sc + (size_t)r * n_groups, cols,
            act->xq0, act->xq1, act->xq2, act->xq3, act->xsc, act->xse, act->xso, sc_pad64
        );
    }
}

static void host_old_q2g32_expert_ref(
    const uint8_t *gate_qs, const uint16_t *gate_sc,
    const uint8_t *up_qs,   const uint16_t *up_sc,
    const uint8_t *down_qs, const uint16_t *down_sc,
    uint32_t hs, uint32_t inter, uint32_t exps_had_log2,
    const q2e_act_g32_t *g_act,
    float *gate_buf, float *up_buf, float *exp_dst, uint64_t *sc_pad64
) {
    host_old_q2g32_gemv_ref(gate_qs, gate_sc, inter, hs, g_act, gate_buf, sc_pad64);
    host_old_q2g32_gemv_ref(up_qs,   up_sc,   inter, hs, g_act, up_buf,   sc_pad64);

    // Exact legacy Phase 3: separate SiLU*up pass into gate_buf then quantize_act_q2g32_had
    HVX_Vector *gv = (HVX_Vector *)gate_buf;
    const HVX_Vector *uv = (const HVX_Vector *)up_buf;
    for (uint32_t v = 0; v < (inter >> 5); v++) {
        gv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_silu_fast(gv[v]), uv[v]));
    }
    int8_t in_q0[256] __attribute__((aligned(128)));
    int8_t in_q1[256] __attribute__((aligned(128)));
    int8_t in_q2[256] __attribute__((aligned(128)));
    int8_t in_q3[256] __attribute__((aligned(128)));
    uint16_t in_sc[64] __attribute__((aligned(128)));
    int32_t in_sum[64] __attribute__((aligned(128)));
    uint32_t d_n_groups = inter >> 5;
    hvx_quantize_act_q2g32_range(
        gate_buf, NULL, 0u, exps_had_log2, 0u, inter >> 9,
        (HVX_Vector *)in_q0, (HVX_Vector *)in_q1, (HVX_Vector *)in_q2, (HVX_Vector *)in_q3,
        in_sc, in_sum
    );
    uint32_t pad_end = (d_n_groups + 63u) & ~63u;
    for (uint32_t g = d_n_groups; g < pad_end; g++) { in_sc[g] = 0u; in_sum[g] = 0; }
    q2e_act_g32_t d_act = {
        (const HVX_Vector *)in_q0, (const HVX_Vector *)in_q1,
        (const HVX_Vector *)in_q2, (const HVX_Vector *)in_q3,
        (const HVX_Vector *)in_sc, (const HVX_Vector *)in_sum
    };
    host_old_q2g32_gemv_ref(down_qs, down_sc, hs, inter, &d_act, exp_dst, sc_pad64);
}

static void host_old_q2g64_expert_ref(
    const uint8_t *gate_qs, const uint16_t *gate_sc,
    const uint8_t *up_qs,   const uint16_t *up_sc,
    const uint8_t *down_qs, const uint16_t *down_sc,
    uint32_t hs, uint32_t inter, uint32_t exps_had_log2,
    const q2e_act_g64_t *g_act,
    float *gate_buf, float *up_buf, float *exp_dst, uint64_t *sc_pad64
) {
    host_old_q2g64_gemv_ref(gate_qs, gate_sc, inter, hs, g_act, gate_buf, sc_pad64);
    host_old_q2g64_gemv_ref(up_qs,   up_sc,   inter, hs, g_act, up_buf,   sc_pad64);

    int8_t in_q0[256] __attribute__((aligned(128)));
    int8_t in_q1[256] __attribute__((aligned(128)));
    int8_t in_q2[256] __attribute__((aligned(128)));
    int8_t in_q3[256] __attribute__((aligned(128)));
    uint16_t in_sc[64] __attribute__((aligned(128)));
    int32_t in_sum_e[32] __attribute__((aligned(128)));
    int32_t in_sum_o[32] __attribute__((aligned(128)));
    hvx_quantize_act_q2g64_range(
        gate_buf, up_buf, 1u, exps_had_log2, 0u, inter >> 9,
        (HVX_Vector *)in_q0, (HVX_Vector *)in_q1, (HVX_Vector *)in_q2, (HVX_Vector *)in_q3,
        in_sc, in_sum_e, in_sum_o
    );
    hvx_quantize_act_q2g64_pad_tail(inter, in_sc, in_sum_e, in_sum_o);
    q2e_act_g64_t d_act = {
        (const HVX_Vector *)in_q0, (const HVX_Vector *)in_q1,
        (const HVX_Vector *)in_q2, (const HVX_Vector *)in_q3,
        (const HVX_Vector *)in_sc, (const HVX_Vector *)in_sum_e, (const HVX_Vector *)in_sum_o
    };
    host_old_q2g64_gemv_ref(down_qs, down_sc, hs, inter, &d_act, exp_dst, sc_pad64);
}

static void host_fill_q2_matrix_mode(
    uint8_t *qs, uint16_t *sc, uint32_t rows, uint32_t cols,
    uint32_t is_g64, uint32_t mode, uint32_t seed
) {
    uint32_t q_bytes = rows * (cols >> 2);
    uint32_t n_sc = rows * (is_g64 ? (cols >> 6) : (cols >> 5));
    if (mode == 0u) {
        // Standard random normal-magnitude weights
        host_fill_q2_matrix(qs, sc, rows, cols, is_g64, seed);
    } else if (mode == 1u) {
        // All-zero weights & scales
        memset(qs, 0, q_bytes);
        memset(sc, 0, (size_t)n_sc * 2u);
    } else if (mode == 2u) {
        // Extreme alternating scales (large pos/neg, subnormal f16, -0.0, tiny) + 0xFF/0x00 qs
        static const uint16_t ext_sc[8] = {
            0x4C00u, // +16.0
            0xCC00u, // -16.0
            0x0001u, // smallest positive subnormal
            0x8001u, // smallest negative subnormal
            0x8000u, // -0.0
            0x0000u, // +0.0
            0x3C00u, // +1.0
            0xBC00u  // -1.0
        };
        for (uint32_t i = 0; i < q_bytes; i++) {
            qs[i] = ((i + seed) & 1u) ? 0xFFu : 0x00u;
        }
        for (uint32_t g = 0; g < n_sc; g++) {
            sc[g] = ext_sc[(g + seed) & 7u];
        }
    } else {
        // Exact-cancellation & random-bit stress
        uint32_t st = seed ^ 0xA5A55A5Au;
        for (uint32_t i = 0; i < q_bytes; i++) {
            st = st * 1664525u + 1013904223u;
            qs[i] = (uint8_t)(st >> 24);
        }
        for (uint32_t g = 0; g < n_sc; g++) {
            float sign = (g & 1u) ? -1.0f : 1.0f;
            float mag = ((g & 3u) < 2u) ? 4.0f : 0.0005f;
            sc[g] = f32_to_f16_bits(sign * mag);
        }
    }
}

static void host_fill_act_mode(float *x, uint32_t cols, uint32_t mode, uint32_t seed) {
    if (mode == 0u) {
        for (uint32_t i = 0; i < cols; i++) {
            x[i] = sinf((float)(i + seed) * 0.13f) * 0.35f + cosf((float)(i + seed) * 0.037f) * 0.15f;
        }
    } else if (mode == 1u) {
        memset(x, 0, (size_t)cols * sizeof(float));
    } else if (mode == 2u) {
        // Huge outliers + tiny values + alternating signs
        for (uint32_t i = 0; i < cols; i++) {
            if ((i & 31u) == 0u) x[i] = ((i & 32u) ? -120.0f : 120.0f);
            else if ((i & 31u) == 1u) x[i] = ((i & 64u) ? -1e-4f : 1e-4f);
            else x[i] = ((i & 1u) ? -1.0f : 1.0f) * 0.5f;
        }
    } else {
        // Single active lane per group + cancellation pairs
        for (uint32_t i = 0; i < cols; i++) {
            uint32_t lane = i & 31u;
            if (lane == 0u) x[i] = 10.0f;
            else if (lane == 1u) x[i] = -10.0f;
            else x[i] = 0.0f;
        }
    }
}

static int run_q2_experts_self_test(void) {
    uint64_t __attribute__((aligned(128))) pad64[16];
    uint32_t total_cases = 0u;
    float worst_cpu_g32 = 0.0f;
    float worst_cpu_g64 = 0.0f;

    // Part 1: Standalone GEMV bitwise identity + PROT_NONE end-of-mapping guards + CPU tol <= 0.0006
    const uint32_t gemv_cols[] = { 512u, 1024u, 1536u, 2048u, 2560u };
    const uint32_t gemv_rows[] = { 1u, 3u, 4u, 7u, 8u, 9u, 31u, 32u, 33u, 35u, 39u, 64u, 65u };
    for (uint32_t is_g64 = 0u; is_g64 < 2u; is_g64++) {
        for (size_t ci = 0; ci < sizeof(gemv_cols) / sizeof(gemv_cols[0]); ci++) {
            uint32_t cols = gemv_cols[ci];
            uint32_t n_hvx = cols >> 9;
            uint32_t n_g32 = cols >> 5;
            uint32_t pad_g = (n_g32 + 63u) & ~63u;

            float *x = (float *)xaligned_alloc(128, (size_t)cols * sizeof(float));
            int8_t *xq0 = (int8_t *)xaligned_alloc(128, (size_t)n_hvx * 128u);
            int8_t *xq1 = (int8_t *)xaligned_alloc(128, (size_t)n_hvx * 128u);
            int8_t *xq2 = (int8_t *)xaligned_alloc(128, (size_t)n_hvx * 128u);
            int8_t *xq3 = (int8_t *)xaligned_alloc(128, (size_t)n_hvx * 128u);
            uint16_t *xsc = (uint16_t *)xaligned_alloc(128, (size_t)pad_g * 2u);
            int32_t *xsum = (int32_t *)xaligned_alloc(128, (size_t)pad_g * 4u);
            int32_t *xse = (int32_t *)xaligned_alloc(128, (size_t)(pad_g >> 1) * 4u);
            int32_t *xso = (int32_t *)xaligned_alloc(128, (size_t)(pad_g >> 1) * 4u);

            for (size_t ri = 0; ri < sizeof(gemv_rows) / sizeof(gemv_rows[0]); ri++) {
                uint32_t rows = gemv_rows[ri];
                uint32_t q_bytes = rows * (cols >> 2);
                uint32_t sc_off = (q_bytes + 127u) & ~127u;
                uint32_t sc_row_bytes = is_g64 ? ((cols >> 6) << 1) : ((cols >> 5) << 1);
                size_t exact_mat_bytes = (size_t)sc_off + (size_t)rows * sc_row_bytes;

                // Place matrix flush against a PROT_NONE guard page!
                host_guard_buf_t g_mat = host_alloc_guarded_blob(exact_mat_bytes);
                uint8_t *qs = g_mat.ptr;
                uint16_t *sc = (uint16_t *)(g_mat.ptr + sc_off);

                uint32_t *y_new_buf = (uint32_t *)malloc((rows + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
                float *y_old = (float *)malloc((size_t)rows * sizeof(float));
                float *y_cpu = (float *)malloc((size_t)rows * sizeof(float));

                uint32_t n_modes = (rows == 32u || rows == 35u || rows == 64u) ? 4u : 2u;
                for (uint32_t mode = 0u; mode < n_modes; mode++) {
                    uint32_t seed = 100u * is_g64 + 17u * (uint32_t)ci + 7u * (uint32_t)ri + mode;
                    host_fill_q2_matrix_mode(qs, sc, rows, cols, is_g64, mode, seed);
                    host_fill_act_mode(x, cols, mode, seed + 3u);
                    host_fill_canary(y_new_buf, rows);
                    float *y_new = (float *)(y_new_buf + HOST_CANARY_FLOATS);

                    if (!is_g64) {
                        hvx_quantize_act_q2g32_range(
                            x, NULL, 0u, 0u, 0u, n_hvx,
                            (HVX_Vector *)xq0, (HVX_Vector *)xq1, (HVX_Vector *)xq2, (HVX_Vector *)xq3,
                            xsc, xsum
                        );
                        for (uint32_t g = n_g32; g < pad_g; g++) { xsc[g] = 0u; xsum[g] = 0; }
                        q2e_act_g32_t act = {
                            (const HVX_Vector *)xq0, (const HVX_Vector *)xq1,
                            (const HVX_Vector *)xq2, (const HVX_Vector *)xq3,
                            (const HVX_Vector *)xsc, (const HVX_Vector *)xsum
                        };
                        host_old_q2g32_gemv_ref(qs, sc, rows, cols, &act, y_old, pad64);
                        q2e_dispatch_q2g32_gemv(qs, sc, rows, cols, &act, y_new, pad64, NULL);
                    } else {
                        hvx_quantize_act_q2g64_range(
                            x, NULL, 0u, 0u, 0u, n_hvx,
                            (HVX_Vector *)xq0, (HVX_Vector *)xq1, (HVX_Vector *)xq2, (HVX_Vector *)xq3,
                            xsc, xse, xso
                        );
                        hvx_quantize_act_q2g64_pad_tail(cols, xsc, xse, xso);
                        q2e_act_g64_t act = {
                            (const HVX_Vector *)xq0, (const HVX_Vector *)xq1,
                            (const HVX_Vector *)xq2, (const HVX_Vector *)xq3,
                            (const HVX_Vector *)xsc, (const HVX_Vector *)xse, (const HVX_Vector *)xso
                        };
                        host_old_q2g64_gemv_ref(qs, sc, rows, cols, &act, y_old, pad64);
                        q2e_dispatch_q2g64_gemv(qs, sc, rows, cols, &act, y_new, pad64, NULL);
                    }

                    if (host_check_canary(y_new_buf, rows, "q2e_gemv") != 0) return 1;
                    for (uint32_t r = 0; r < rows; r++) {
                        uint32_t b_old, b_new;
                        memcpy(&b_old, &y_old[r], 4);
                        memcpy(&b_new, &y_new[r], 4);
                        if (b_old != b_new) {
                            fprintf(stderr, "Q2E GEMV BIT MISMATCH g64=%u [%ux%u] mode=%u r=%u: old=0x%08x (%g) new=0x%08x (%g)\n",
                                is_g64, rows, cols, mode, r, b_old, y_old[r], b_new, y_new[r]);
                            return 2;
                        }
                    }

                    // Check against independent scalar CPU reference on normal random inputs
                    if (mode == 0u) {
                        cpu_q2_gemv_ref(qs, sc, rows, cols, is_g64, 0u, x, y_cpu);
                        float max_d = 0.0f;
                        for (uint32_t r = 0; r < rows; r++) {
                            float d = fabsf(y_new[r] - y_cpu[r]);
                            if (d > max_d) max_d = d;
                        }
                        if (!is_g64 && max_d > worst_cpu_g32) worst_cpu_g32 = max_d;
                        if (is_g64 && max_d > worst_cpu_g64) worst_cpu_g64 = max_d;
                        if (max_d > 0.0006f) {
                            fprintf(stderr, "Q2E GEMV CPU TOL FAIL g64=%u [%ux%u]: max_diff=%.6f > 0.0006\n",
                                is_g64, rows, cols, max_d);
                            return 3;
                        }
                    }
                    total_cases++;
                }

                free(y_new_buf); free(y_old); free(y_cpu);
                host_free_guarded_blob(g_mat);
            }
            free(x); free(xq0); free(xq1); free(xq2); free(xq3);
            free(xsc); free(xsum); free(xse); free(xso);
        }
    }

    // Part 2: Full single-expert pipelines (gate -> up -> SwiGLU + FWHT + quant -> down)
    // with full concatenated expert blobs flush against PROT_NONE, random & extreme inputs,
    // all Hadamard modes (0, 6, 7), and scratch + output canaries.
    const struct { uint32_t hs; uint32_t inter; } exp_shapes[] = {
        { 2048u, 512u },  // exact Qwen4-35B shape
        { 1024u, 512u },  // cols1024 + cols512
        { 2048u, 1024u }, // cols2048 + cols1024
        { 1536u, 512u },  // gen + cols512
    };
    const uint32_t had_modes[] = { 0u, 6u, 7u };

    for (uint32_t is_g64 = 0u; is_g64 < 2u; is_g64++) {
        for (size_t si = 0; si < sizeof(exp_shapes) / sizeof(exp_shapes[0]); si++) {
            uint32_t hs = exp_shapes[si].hs;
            uint32_t inter = exp_shapes[si].inter;
            uint32_t g_q_bytes = inter * (hs >> 2);
            uint32_t g_sc_off = (g_q_bytes + 127u) & ~127u;
            uint32_t g_sc_bytes = inter * (is_g64 ? ((hs >> 6) << 1) : ((hs >> 5) << 1));
            uint32_t gate_bytes = (g_sc_off + g_sc_bytes + 127u) & ~127u;
            uint32_t up_bytes = gate_bytes;
            uint32_t d_q_bytes = hs * (inter >> 2);
            uint32_t d_sc_off = (d_q_bytes + 127u) & ~127u;
            uint32_t d_sc_bytes = hs * (is_g64 ? ((inter >> 6) << 1) : ((inter >> 5) << 1));
            size_t exact_exp_bytes = (size_t)gate_bytes + (size_t)up_bytes + (size_t)d_sc_off + (size_t)d_sc_bytes;

            host_guard_buf_t g_blob = host_alloc_guarded_blob(exact_exp_bytes);
            uint8_t *base = g_blob.ptr;
            uint8_t *gate_qs = base;
            uint16_t *gate_sc = (uint16_t *)(base + g_sc_off);
            uint8_t *up_qs = base + gate_bytes;
            uint16_t *up_sc = (uint16_t *)(up_qs + g_sc_off);
            uint8_t *down_qs = up_qs + up_bytes;
            uint16_t *down_sc = (uint16_t *)(down_qs + d_sc_off);

            uint32_t g_n_hvx = hs >> 9;
            uint32_t g_n_g32 = hs >> 5;
            uint32_t g_pad_g = (g_n_g32 + 63u) & ~63u;
            float *x = (float *)xaligned_alloc(128, (size_t)hs * sizeof(float));
            int8_t *xq0 = (int8_t *)xaligned_alloc(128, (size_t)g_n_hvx * 128u);
            int8_t *xq1 = (int8_t *)xaligned_alloc(128, (size_t)g_n_hvx * 128u);
            int8_t *xq2 = (int8_t *)xaligned_alloc(128, (size_t)g_n_hvx * 128u);
            int8_t *xq3 = (int8_t *)xaligned_alloc(128, (size_t)g_n_hvx * 128u);
            uint16_t *xsc = (uint16_t *)xaligned_alloc(128, (size_t)g_pad_g * 2u);
            int32_t *xsum = (int32_t *)xaligned_alloc(128, (size_t)g_pad_g * 4u);
            int32_t *xse = (int32_t *)xaligned_alloc(128, (size_t)(g_pad_g >> 1) * 4u);
            int32_t *xso = (int32_t *)xaligned_alloc(128, (size_t)(g_pad_g >> 1) * 4u);

            // Guarded 128B-aligned scratch (gate_buf, up_buf) and output (exp_dst)
            uint32_t *gbuf_c = (uint32_t *)xaligned_alloc(128, (inter + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
            uint32_t *ubuf_c = (uint32_t *)xaligned_alloc(128, (inter + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
            uint32_t *dst_c  = (uint32_t *)xaligned_alloc(128, (hs + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
            float *gbuf_old  = (float *)xaligned_alloc(128, (size_t)inter * sizeof(float));
            float *ubuf_old  = (float *)xaligned_alloc(128, (size_t)inter * sizeof(float));
            float *dst_old   = (float *)xaligned_alloc(128, (size_t)hs * sizeof(float));

            for (size_t hi = 0; hi < sizeof(had_modes) / sizeof(had_modes[0]); hi++) {
                uint32_t had = had_modes[hi];
                uint32_t n_modes = (si == 0u) ? 4u : 2u;
                for (uint32_t mode = 0u; mode < n_modes; mode++) {
                    uint32_t seed = 500u * is_g64 + 41u * (uint32_t)si + 13u * (uint32_t)hi + mode;
                    host_fill_q2_matrix_mode(gate_qs, gate_sc, inter, hs, is_g64, mode, seed + 1u);
                    host_fill_q2_matrix_mode(up_qs,   up_sc,   inter, hs, is_g64, mode, seed + 2u);
                    host_fill_q2_matrix_mode(down_qs, down_sc, hs, inter, is_g64, mode, seed + 3u);
                    host_fill_act_mode(x, hs, mode, seed + 4u);

                    host_fill_canary(gbuf_c, inter);
                    host_fill_canary(ubuf_c, inter);
                    host_fill_canary(dst_c, hs);
                    float *gbuf_new = (float *)(gbuf_c + HOST_CANARY_FLOATS);
                    float *ubuf_new = (float *)(ubuf_c + HOST_CANARY_FLOATS);
                    float *dst_new  = (float *)(dst_c  + HOST_CANARY_FLOATS);

                    if (!is_g64) {
                        hvx_quantize_act_q2g32_range(
                            x, NULL, 0u, had, 0u, g_n_hvx,
                            (HVX_Vector *)xq0, (HVX_Vector *)xq1, (HVX_Vector *)xq2, (HVX_Vector *)xq3,
                            xsc, xsum
                        );
                        for (uint32_t g = g_n_g32; g < g_pad_g; g++) { xsc[g] = 0u; xsum[g] = 0; }
                        q2e_act_g32_t g_act = {
                            (const HVX_Vector *)xq0, (const HVX_Vector *)xq1,
                            (const HVX_Vector *)xq2, (const HVX_Vector *)xq3,
                            (const HVX_Vector *)xsc, (const HVX_Vector *)xsum
                        };
                        host_old_q2g32_expert_ref(gate_qs, gate_sc, up_qs, up_sc, down_qs, down_sc, hs, inter, had, &g_act, gbuf_old, ubuf_old, dst_old, pad64);
                        q2e_run_one_q2g32_expert(gate_qs, gate_sc, up_qs, up_sc, down_qs, down_sc, hs, inter, had, &g_act, gbuf_new, ubuf_new, dst_new, pad64, NULL, NULL);
                    } else {
                        hvx_quantize_act_q2g64_range(
                            x, NULL, 0u, had, 0u, g_n_hvx,
                            (HVX_Vector *)xq0, (HVX_Vector *)xq1, (HVX_Vector *)xq2, (HVX_Vector *)xq3,
                            xsc, xse, xso
                        );
                        hvx_quantize_act_q2g64_pad_tail(hs, xsc, xse, xso);
                        q2e_act_g64_t g_act = {
                            (const HVX_Vector *)xq0, (const HVX_Vector *)xq1,
                            (const HVX_Vector *)xq2, (const HVX_Vector *)xq3,
                            (const HVX_Vector *)xsc, (const HVX_Vector *)xse, (const HVX_Vector *)xso
                        };
                        host_old_q2g64_expert_ref(gate_qs, gate_sc, up_qs, up_sc, down_qs, down_sc, hs, inter, had, &g_act, gbuf_old, ubuf_old, dst_old, pad64);
                        q2e_run_one_q2g64_expert(gate_qs, gate_sc, up_qs, up_sc, down_qs, down_sc, hs, inter, had, &g_act, gbuf_new, ubuf_new, dst_new, pad64, NULL, NULL);
                    }

                    if (host_check_canary(gbuf_c, inter, "q2e_exp_gate_buf") != 0) return 4;
                    if (host_check_canary(ubuf_c, inter, "q2e_exp_up_buf")   != 0) return 4;
                    if (host_check_canary(dst_c,  hs,    "q2e_exp_dst")      != 0) return 4;
                    for (uint32_t r = 0; r < hs; r++) {
                        uint32_t b_old, b_new;
                        memcpy(&b_old, &dst_old[r], 4);
                        memcpy(&b_new, &dst_new[r], 4);
                        if (b_old != b_new) {
                            fprintf(stderr, "Q2E EXPERT BIT MISMATCH g64=%u hs=%u inter=%u had=%u mode=%u r=%u: old=0x%08x (%g) new=0x%08x (%g)\n",
                                is_g64, hs, inter, had, mode, r, b_old, dst_old[r], b_new, dst_new[r]);
                            return 5;
                        }
                    }
                    total_cases++;
                }
            }

            free(x); free(xq0); free(xq1); free(xq2); free(xq3);
            free(xsc); free(xsum); free(xse); free(xso);
            free(gbuf_c); free(ubuf_c); free(dst_c);
            free(gbuf_old); free(ubuf_old); free(dst_old);
            host_free_guarded_blob(g_blob);
        }
    }

    printf("Q2_EXPERTS_SELF_TEST PASS: %u cases (0-BIT EXACT vs legacy + PROT_NONE blob-end guards + canaries | worst_cpu_g32=%.6f worst_cpu_g64=%.6f)\n",
        total_cases, worst_cpu_g32, worst_cpu_g64);
    return 0;
}

static void host_fill_q3_matrix_mode(
    uint8_t *lo2, uint8_t *hi1, uint16_t *sc,
    uint32_t rows, uint32_t cols, uint32_t mode, uint32_t seed
) {
    uint32_t lo2_stride = cols >> 2;
    uint32_t hi1_stride = cols >> 3;
    uint32_t n_groups = cols >> 5;
    size_t lo2_bytes = (size_t)rows * lo2_stride;
    size_t hi1_bytes = (size_t)rows * hi1_stride;
    size_t n_sc = (size_t)rows * n_groups;
    uint32_t st = 0x517CC1B7u ^ (rows * 2654435761u) ^ (cols * 40503u) ^ (seed * 2246822519u);

    if (mode == 1u) {
        memset(lo2, 0, lo2_bytes);
        memset(hi1, 0, hi1_bytes);
        memset(sc, 0, n_sc * 2u);
        return;
    }
    if (mode == 2u) {
        static const uint8_t qpat[4] = { 0x00u, 0xFFu, 0x55u, 0xAAu };
        static const uint16_t spat[8] = {
            0x4C00u, 0xCC00u, 0x0001u, 0x8001u,
            0x8000u, 0x0000u, 0x3C00u, 0xBC00u
        };
        for (size_t i = 0; i < lo2_bytes; i++) { st = st * 1664525u + 1013904223u; lo2[i] = qpat[(st >> 24) & 3u]; }
        for (size_t i = 0; i < hi1_bytes; i++) { st = st * 1664525u + 1013904223u; hi1[i] = qpat[(st >> 24) & 3u]; }
        for (size_t i = 0; i < n_sc; i++)      { st = st * 1664525u + 1013904223u; sc[i] = spat[(st >> 24) & 7u]; }
        return;
    }
    if (mode == 3u) {
        for (uint32_t r = 0; r < rows; r++) {
            uint8_t *lr = lo2 + (size_t)r * lo2_stride;
            uint8_t *hr = hi1 + (size_t)r * hi1_stride;
            uint16_t *sr = sc + (size_t)r * n_groups;
            for (uint32_t g = 0; g < n_groups; g++) {
                st = st * 1664525u + 1013904223u;
                uint8_t lb = (uint8_t)((g & 1u) ? 0xFFu : 0x00u);
                uint8_t hb = (uint8_t)((g & 1u) ? 0xFFu : 0x00u);
                if ((r & 1u) != 0u) { lb ^= 0xFFu; hb ^= 0xFFu; }
                memset(lr + (size_t)g * 8u, lb, 8u);
                memset(hr + (size_t)g * 4u, hb, 4u);
                float mag = 0.01f + (float)((st >> 16) & 63u) * 0.004f;
                sr[g] = f32_to_f16_bits(((g & 1u) == 0u) ? mag : -mag);
            }
        }
        return;
    }
    for (size_t i = 0; i < lo2_bytes; i++) { st = st * 1664525u + 1013904223u; lo2[i] = (uint8_t)(st >> 24); }
    for (size_t i = 0; i < hi1_bytes; i++) { st = st * 1664525u + 1013904223u; hi1[i] = (uint8_t)(st >> 24); }
    for (size_t i = 0; i < n_sc; i++) {
        st = st * 1664525u + 1013904223u;
        float sign = ((st >> 31) & 1u) ? -1.0f : 1.0f;
        float mag = 0.002f + (float)((st >> 16) & 255u) * (0.012f / 255.0f);
        sc[i] = f32_to_f16_bits(sign * mag);
    }
}

static void cpu_q3_g32_gemv_had_ref(
    const uint8_t *lo2_all, const uint8_t *hi1_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t had_log2, const float *x_in, float *out
) {
    float *x = (float *)malloc((size_t)cols * sizeof(float));
    memcpy(x, x_in, (size_t)cols * sizeof(float));
    host_scalar_fwht_inplace(x, cols, had_log2);
    cpu_q3_g32_gemv_ref(lo2_all, hi1_all, sc_all, rows, cols, x, out);
    free(x);
}

static void host_safe_q3g32_gemv_ref(
    const uint8_t *lo2, const uint8_t *hi1, const uint16_t *sc,
    uint32_t rows, uint32_t cols, const q2e_act_g32_t *act, float *dst, uint64_t *pad64
) {
    uint32_t q_stride = cols >> 2;
    uint32_t h_stride = cols >> 3;
    uint32_t n_groups = cols >> 5;
    uint32_t n_hvx = cols >> 9;
    for (uint32_t r = 0; r < rows; r++) {
        dst[r] = q3e_q3g32_dot_row_safe_raw(
            (const HVX_Vector *)(lo2 + (size_t)r * q_stride),
            hi1 + (size_t)r * h_stride,
            sc + (size_t)r * n_groups,
            n_hvx, act, pad64
        );
    }
}

static void host_safe_q3g32_expert_ref(
    const uint8_t *gate_lo2, const uint8_t *gate_hi1, const uint16_t *gate_sc,
    const uint8_t *up_lo2,   const uint8_t *up_hi1,   const uint16_t *up_sc,
    const uint8_t *down_lo2, const uint8_t *down_hi1, const uint16_t *down_sc,
    uint32_t hs, uint32_t inter, uint32_t exps_had_log2,
    const q2e_act_g32_t *g_act,
    float *gate_buf, float *up_buf, float *exp_dst, uint64_t *pad64
) {
    host_safe_q3g32_gemv_ref(gate_lo2, gate_hi1, gate_sc, inter, hs, g_act, gate_buf, pad64);
    host_safe_q3g32_gemv_ref(up_lo2, up_hi1, up_sc, inter, hs, g_act, up_buf, pad64);
    int8_t in_q0[256] __attribute__((aligned(128)));
    int8_t in_q1[256] __attribute__((aligned(128)));
    int8_t in_q2[256] __attribute__((aligned(128)));
    int8_t in_q3[256] __attribute__((aligned(128)));
    uint16_t in_sc[64] __attribute__((aligned(128)));
    int32_t in_sum[64] __attribute__((aligned(128)));
    hvx_quantize_act_q3g32_range(
        gate_buf, up_buf, 1u, exps_had_log2, 0u, inter >> 9,
        (HVX_Vector *)in_q0, (HVX_Vector *)in_q1, (HVX_Vector *)in_q2, (HVX_Vector *)in_q3,
        in_sc, in_sum
    );
    hvx_quantize_act_q3g32_pad_tail(inter, in_sc, in_sum);
    q2e_act_g32_t d_act = {
        (const HVX_Vector *)in_q0, (const HVX_Vector *)in_q1,
        (const HVX_Vector *)in_q2, (const HVX_Vector *)in_q3,
        (const HVX_Vector *)in_sc, (const HVX_Vector *)in_sum
    };
    host_safe_q3g32_gemv_ref(down_lo2, down_hi1, down_sc, hs, inter, &d_act, exp_dst, pad64);
}

static void cpu_q3_g32_expert_ref(
    const uint8_t *gate_lo2, const uint8_t *gate_hi1, const uint16_t *gate_sc,
    const uint8_t *up_lo2,   const uint8_t *up_hi1,   const uint16_t *up_sc,
    const uint8_t *down_lo2, const uint8_t *down_hi1, const uint16_t *down_sc,
    uint32_t hs, uint32_t inter, uint32_t had_log2,
    const float *x, float *exp_dst
) {
    float *cg = (float *)malloc((size_t)inter * sizeof(float));
    float *cu = (float *)malloc((size_t)inter * sizeof(float));
    cpu_q3_g32_gemv_had_ref(gate_lo2, gate_hi1, gate_sc, inter, hs, had_log2, x, cg);
    cpu_q3_g32_gemv_had_ref(up_lo2,   up_hi1,   up_sc,   inter, hs, had_log2, x, cu);
    for (uint32_t i = 0; i < inter; i++) {
        cg[i] = (cg[i] / (1.0f + expf(-cg[i]))) * cu[i];
    }
    cpu_q3_g32_gemv_had_ref(down_lo2, down_hi1, down_sc, hs, inter, had_log2, cg, exp_dst);
    free(cg);
    free(cu);
}

static int run_q3_experts_self_test(void) {
    uint64_t __attribute__((aligned(128))) pad64[16];
    uint32_t total_cases = 0u;
    float worst_gemv_cpu = 0.0f;
    float worst_exp_cpu = 0.0f;
    float worst_moe_cpu = 0.0f;
    float worst_mixed_cpu = 0.0f;

    // Part 1: Standalone Q3_G32 GEMV (`q3e_dispatch_q3g32_gemv`) bitwise identity
    // vs boundary-safe reference + PROT_NONE end-of-mapping guards + CPU tol <= 0.0006.
    const uint32_t gemv_cols[] = { 512u, 1024u, 1536u, 2048u, 2560u };
    const uint32_t gemv_rows[] = { 1u, 3u, 4u, 7u, 8u, 9u, 31u, 32u, 33u, 35u, 39u, 64u, 65u };
    for (size_t ci = 0; ci < sizeof(gemv_cols) / sizeof(gemv_cols[0]); ci++) {
        uint32_t cols = gemv_cols[ci];
        uint32_t n_hvx = cols >> 9;
        uint32_t n_g32 = cols >> 5;
        uint32_t pad_g = (n_g32 + 63u) & ~63u;

        float *x = (float *)xaligned_alloc(128, (size_t)cols * sizeof(float));
        int8_t *xq0 = (int8_t *)xaligned_alloc(128, (size_t)n_hvx * 128u);
        int8_t *xq1 = (int8_t *)xaligned_alloc(128, (size_t)n_hvx * 128u);
        int8_t *xq2 = (int8_t *)xaligned_alloc(128, (size_t)n_hvx * 128u);
        int8_t *xq3 = (int8_t *)xaligned_alloc(128, (size_t)n_hvx * 128u);
        uint16_t *xsc = (uint16_t *)xaligned_alloc(128, (size_t)pad_g * 2u);
        int32_t *xsum = (int32_t *)xaligned_alloc(128, (size_t)pad_g * 4u);

        for (size_t ri = 0; ri < sizeof(gemv_rows) / sizeof(gemv_rows[0]); ri++) {
            uint32_t rows = gemv_rows[ri];
            uint32_t hi1_off, sc_off, total_bytes;
            aegon_q3g32_mat_layout(rows, cols, &hi1_off, &sc_off, &total_bytes);
            (void)total_bytes;
            size_t exact_mat_bytes = (size_t)sc_off + (size_t)rows * ((cols >> 5) << 1);

            host_guard_buf_t g_mat = host_alloc_guarded_blob(exact_mat_bytes);
            uint8_t *lo2 = g_mat.ptr;
            uint8_t *hi1 = g_mat.ptr + hi1_off;
            uint16_t *sc = (uint16_t *)(g_mat.ptr + sc_off);

            uint32_t *y_new_buf = (uint32_t *)malloc((rows + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
            float *y_ref = (float *)malloc((size_t)rows * sizeof(float));
            float *y_cpu = (float *)malloc((size_t)rows * sizeof(float));

            uint32_t n_modes = (rows == 32u || rows == 35u || rows == 64u) ? 4u : 2u;
            for (uint32_t mode = 0u; mode < n_modes; mode++) {
                uint32_t seed = 313u + 17u * (uint32_t)ci + 7u * (uint32_t)ri + mode;
                host_fill_q3_matrix_mode(lo2, hi1, sc, rows, cols, mode, seed);
                host_fill_act_mode(x, cols, mode, seed + 3u);
                host_fill_canary(y_new_buf, rows);
                float *y_new = (float *)(y_new_buf + HOST_CANARY_FLOATS);

                hvx_quantize_act_q3g32_range(
                    x, NULL, 0u, 0u, 0u, n_hvx,
                    (HVX_Vector *)xq0, (HVX_Vector *)xq1, (HVX_Vector *)xq2, (HVX_Vector *)xq3,
                    xsc, xsum
                );
                hvx_quantize_act_q3g32_pad_tail(cols, xsc, xsum);
                q2e_act_g32_t act = {
                    (const HVX_Vector *)xq0, (const HVX_Vector *)xq1,
                    (const HVX_Vector *)xq2, (const HVX_Vector *)xq3,
                    (const HVX_Vector *)xsc, (const HVX_Vector *)xsum
                };

                host_safe_q3g32_gemv_ref(lo2, hi1, sc, rows, cols, &act, y_ref, pad64);
                q3e_dispatch_q3g32_gemv(lo2, hi1, sc, rows, cols, &act, y_new, pad64, NULL);

                if (host_check_canary(y_new_buf, rows, "q3e_gemv") != 0) return 1;
                for (uint32_t r = 0; r < rows; r++) {
                    uint32_t b_ref, b_new;
                    memcpy(&b_ref, &y_ref[r], 4u);
                    memcpy(&b_new, &y_new[r], 4u);
                    if (b_ref != b_new) {
                        fprintf(stderr, "Q3E GEMV BIT MISMATCH [%ux%u] mode=%u r=%u: ref=0x%08x (%g) new=0x%08x (%g)\n",
                            rows, cols, mode, r, b_ref, y_ref[r], b_new, y_new[r]);
                        return 2;
                    }
                }
                if (mode == 0u) {
                    cpu_q3_g32_gemv_ref(lo2, hi1, sc, rows, cols, x, y_cpu);
                    float max_d = 0.0f;
                    for (uint32_t r = 0; r < rows; r++) {
                        float d = fabsf(y_new[r] - y_cpu[r]);
                        if (d > max_d) max_d = d;
                    }
                    if (max_d > worst_gemv_cpu) worst_gemv_cpu = max_d;
                    if (max_d > 0.0006f) {
                        fprintf(stderr, "Q3E GEMV CPU TOL FAIL [%ux%u]: max_diff=%.6f > 0.0006\n", rows, cols, max_d);
                        return 3;
                    }
                }
                total_cases++;
            }

            free(y_new_buf); free(y_ref); free(y_cpu);
            host_free_guarded_blob(g_mat);
        }
        free(x); free(xq0); free(xq1); free(xq2); free(xq3);
        free(xsc); free(xsum);
    }

    // Part 2: Full single-token Q3_G32 expert (`q3e_run_one_q3g32_expert`) across
    // cols=512/1024/2048/1536 and Hadamard 0/6/7 with PROT_NONE guards & scalar parity.
    const struct { uint32_t hs; uint32_t inter; } exp_shapes[] = {
        { 2048u, 512u },
        { 1024u, 512u },
        { 2048u, 1024u },
        { 1536u, 512u },
    };
    const uint32_t had_modes[] = { 0u, 6u, 7u };
    for (size_t si = 0; si < sizeof(exp_shapes) / sizeof(exp_shapes[0]); si++) {
        uint32_t hs = exp_shapes[si].hs;
        uint32_t inter = exp_shapes[si].inter;
        uint32_t g_hi1_off, g_sc_off, g_bytes, d_hi1_off, d_sc_off, d_bytes;
        aegon_q3g32_mat_layout(inter, hs, &g_hi1_off, &g_sc_off, &g_bytes);
        aegon_q3g32_mat_layout(hs, inter, &d_hi1_off, &d_sc_off, &d_bytes);
        (void)d_bytes;
        size_t exact_exp_bytes = (size_t)g_bytes * 2u + (size_t)d_sc_off + (size_t)hs * ((inter >> 5) << 1);

        host_guard_buf_t g_blob = host_alloc_guarded_blob(exact_exp_bytes);
        uint8_t *base = g_blob.ptr;
        uint8_t *gate_lo2 = base;
        uint8_t *gate_hi1 = base + g_hi1_off;
        uint16_t *gate_sc = (uint16_t *)(base + g_sc_off);
        uint8_t *up_lo2   = base + g_bytes;
        uint8_t *up_hi1   = up_lo2 + g_hi1_off;
        uint16_t *up_sc   = (uint16_t *)(up_lo2 + g_sc_off);
        uint8_t *down_lo2 = up_lo2 + g_bytes;
        uint8_t *down_hi1 = down_lo2 + d_hi1_off;
        uint16_t *down_sc = (uint16_t *)(down_lo2 + d_sc_off);

        uint32_t g_n_hvx = hs >> 9;
        uint32_t g_pad_g = ((hs >> 5) + 63u) & ~63u;
        float *x = (float *)xaligned_alloc(128, (size_t)hs * sizeof(float));
        int8_t *xq0 = (int8_t *)xaligned_alloc(128, (size_t)g_n_hvx * 128u);
        int8_t *xq1 = (int8_t *)xaligned_alloc(128, (size_t)g_n_hvx * 128u);
        int8_t *xq2 = (int8_t *)xaligned_alloc(128, (size_t)g_n_hvx * 128u);
        int8_t *xq3 = (int8_t *)xaligned_alloc(128, (size_t)g_n_hvx * 128u);
        uint16_t *xsc = (uint16_t *)xaligned_alloc(128, (size_t)g_pad_g * 2u);
        int32_t *xsum = (int32_t *)xaligned_alloc(128, (size_t)g_pad_g * 4u);

        uint32_t *gbuf_c = (uint32_t *)xaligned_alloc(128, (inter + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
        uint32_t *ubuf_c = (uint32_t *)xaligned_alloc(128, (inter + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
        uint32_t *dst_c  = (uint32_t *)xaligned_alloc(128, (hs + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
        float *gbuf_ref  = (float *)xaligned_alloc(128, (size_t)inter * sizeof(float));
        float *ubuf_ref  = (float *)xaligned_alloc(128, (size_t)inter * sizeof(float));
        float *dst_ref   = (float *)xaligned_alloc(128, (size_t)hs * sizeof(float));
        float *dst_cpu   = (float *)xaligned_alloc(128, (size_t)hs * sizeof(float));

        for (size_t hi = 0; hi < sizeof(had_modes) / sizeof(had_modes[0]); hi++) {
            uint32_t had = had_modes[hi];
            uint32_t n_modes = (si == 0u) ? 4u : 2u;
            for (uint32_t mode = 0u; mode < n_modes; mode++) {
                uint32_t seed = 700u + 41u * (uint32_t)si + 13u * (uint32_t)hi + mode;
                host_fill_q3_matrix_mode(gate_lo2, gate_hi1, gate_sc, inter, hs, mode, seed + 1u);
                host_fill_q3_matrix_mode(up_lo2,   up_hi1,   up_sc,   inter, hs, mode, seed + 2u);
                host_fill_q3_matrix_mode(down_lo2, down_hi1, down_sc, hs, inter, mode, seed + 3u);
                host_fill_act_mode(x, hs, mode, seed + 4u);

                host_fill_canary(gbuf_c, inter);
                host_fill_canary(ubuf_c, inter);
                host_fill_canary(dst_c, hs);
                float *gbuf_new = (float *)(gbuf_c + HOST_CANARY_FLOATS);
                float *ubuf_new = (float *)(ubuf_c + HOST_CANARY_FLOATS);
                float *dst_new  = (float *)(dst_c  + HOST_CANARY_FLOATS);

                hvx_quantize_act_q3g32_range(
                    x, NULL, 0u, had, 0u, g_n_hvx,
                    (HVX_Vector *)xq0, (HVX_Vector *)xq1, (HVX_Vector *)xq2, (HVX_Vector *)xq3,
                    xsc, xsum
                );
                hvx_quantize_act_q3g32_pad_tail(hs, xsc, xsum);
                q2e_act_g32_t g_act = {
                    (const HVX_Vector *)xq0, (const HVX_Vector *)xq1,
                    (const HVX_Vector *)xq2, (const HVX_Vector *)xq3,
                    (const HVX_Vector *)xsc, (const HVX_Vector *)xsum
                };

                host_safe_q3g32_expert_ref(
                    gate_lo2, gate_hi1, gate_sc, up_lo2, up_hi1, up_sc, down_lo2, down_hi1, down_sc,
                    hs, inter, had, &g_act, gbuf_ref, ubuf_ref, dst_ref, pad64
                );
                q3e_run_one_q3g32_expert(
                    gate_lo2, gate_hi1, gate_sc, up_lo2, up_hi1, up_sc, down_lo2, down_hi1, down_sc,
                    hs, inter, had, &g_act, gbuf_new, ubuf_new, dst_new, pad64, NULL
                );

                if (host_check_canary(gbuf_c, inter, "q3e_exp_gate_buf") != 0) return 4;
                if (host_check_canary(ubuf_c, inter, "q3e_exp_up_buf")   != 0) return 4;
                if (host_check_canary(dst_c,  hs,    "q3e_exp_dst")      != 0) return 4;
                for (uint32_t r = 0; r < hs; r++) {
                    uint32_t b_ref, b_new;
                    memcpy(&b_ref, &dst_ref[r], 4u);
                    memcpy(&b_new, &dst_new[r], 4u);
                    if (b_ref != b_new) {
                        fprintf(stderr, "Q3E EXPERT BIT MISMATCH hs=%u inter=%u had=%u mode=%u r=%u: ref=0x%08x (%g) new=0x%08x (%g)\n",
                            hs, inter, had, mode, r, b_ref, dst_ref[r], b_new, dst_new[r]);
                        return 5;
                    }
                }
                if (mode == 0u) {
                    cpu_q3_g32_expert_ref(
                        gate_lo2, gate_hi1, gate_sc, up_lo2, up_hi1, up_sc, down_lo2, down_hi1, down_sc,
                        hs, inter, had, x, dst_cpu
                    );
                    float max_d = 0.0f;
                    for (uint32_t r = 0; r < hs; r++) {
                        float d = fabsf(dst_new[r] - dst_cpu[r]);
                        if (d > max_d) max_d = d;
                    }
                    if (max_d > worst_exp_cpu) worst_exp_cpu = max_d;
                    if (max_d > 0.005f) {
                        fprintf(stderr, "Q3E EXPERT CPU TOL FAIL hs=%u inter=%u had=%u: max_diff=%.6f > 0.005\n",
                            hs, inter, had, max_d);
                        return 6;
                    }
                }
                total_cases++;
            }
        }

        free(x); free(xq0); free(xq1); free(xq2); free(xq3);
        free(xsc); free(xsum);
        free(gbuf_c); free(ubuf_c); free(dst_c);
        free(gbuf_ref); free(ubuf_ref); free(dst_ref); free(dst_cpu);
        host_free_guarded_blob(g_blob);
    }

    // Part 3: Batched multi-token `hvx_q3g32_moe_rows_m` (m = 1..4) across shapes,
    // row-splitting [0..mid) + [mid..rows), PROT_NONE guards, 0-bit match vs single-token.
    const uint32_t b_shapes[][2] = {
        { 512u, 2048u }, { 2048u, 512u }, { 1024u, 2048u }, { 2048u, 1024u },
        { 1u, 512u }, { 3u, 512u }, { 5u, 1024u }, { 17u, 2048u }, { 33u, 512u }, { 35u, 1536u },
    };
    const uint32_t n_b_shapes = (uint32_t)(sizeof(b_shapes) / sizeof(b_shapes[0]));
    const uint32_t b_hads[2] = { 0u, 6u };

    for (uint32_t hi = 0u; hi < 2u; hi++) {
        uint32_t had = b_hads[hi];
        for (uint32_t si = 0u; si < n_b_shapes; si++) {
            uint32_t rows = b_shapes[si][0], cols = b_shapes[si][1];
            uint32_t n_g16 = cols >> 9;
            uint32_t pad_g = ((cols >> 5) + 63u) & ~63u;
            uint32_t hi1_off, sc_off, total_bytes;
            aegon_q3g32_mat_layout(rows, cols, &hi1_off, &sc_off, &total_bytes);
            (void)total_bytes;
            size_t exact_mat_bytes = (size_t)sc_off + (size_t)rows * ((cols >> 5) << 1);

            host_guard_buf_t g_mat = host_alloc_guarded_blob(exact_mat_bytes);
            uint8_t *lo2 = g_mat.ptr;
            uint8_t *hi1 = g_mat.ptr + hi1_off;
            uint16_t *sc = (uint16_t *)(g_mat.ptr + sc_off);
            host_fill_q3_matrix_mode(lo2, hi1, sc, rows, cols, 0u, 0x300u + 17u * hi + si);

            float *x_all = (float *)xaligned_alloc(128, 4u * (size_t)cols * sizeof(float));
            for (uint32_t t = 0; t < 4u; t++) {
                for (uint32_t c = 0; c < cols; c++) {
                    x_all[(size_t)t * cols + c] = sinf((float)c * 0.07f + (float)t * 1.13f + (float)si) * 0.55f;
                }
            }

            int8_t *xq[4][4];
            uint16_t *xsc[4];
            int32_t *xsum[4];
            q2g32_act_view_t views[4];
            for (uint32_t t = 0; t < 4u; t++) {
                for (uint32_t q = 0; q < 4u; q++) xq[t][q] = (int8_t *)xaligned_alloc(128, (size_t)n_g16 * 128u);
                xsc[t]  = (uint16_t *)xaligned_alloc(128, (size_t)pad_g * 2u);
                xsum[t] = (int32_t  *)xaligned_alloc(128, (size_t)pad_g * 4u);
                memset(xsc[t],  0x5A, (size_t)pad_g * 2u);
                memset(xsum[t], 0x5A, (size_t)pad_g * 4u);
                hvx_quantize_act_q3g32_range(
                    x_all + (size_t)t * cols, NULL, 0u, had, 0u, n_g16,
                    (HVX_Vector *)xq[t][0], (HVX_Vector *)xq[t][1],
                    (HVX_Vector *)xq[t][2], (HVX_Vector *)xq[t][3],
                    xsc[t], xsum[t]
                );
                hvx_quantize_act_q3g32_pad_tail(cols, xsc[t], xsum[t]);
                views[t].x0   = (const HVX_Vector *)xq[t][0];
                views[t].x1   = (const HVX_Vector *)xq[t][1];
                views[t].x2   = (const HVX_Vector *)xq[t][2];
                views[t].x3   = (const HVX_Vector *)xq[t][3];
                views[t].xsc  = (const HVX_Vector *)xsc[t];
                views[t].xsum = (const HVX_Vector *)xsum[t];
            }

            float *y_single[4], *y_cpu[4];
            for (uint32_t t = 0; t < 4u; t++) {
                y_single[t] = (float *)xaligned_alloc(128, (size_t)rows * 4u);
                y_cpu[t]    = (float *)xaligned_alloc(128, (size_t)rows * 4u);
                q2e_act_g32_t act = { views[t].x0, views[t].x1, views[t].x2, views[t].x3, views[t].xsc, views[t].xsum };
                q3e_dispatch_q3g32_gemv(lo2, hi1, sc, rows, cols, &act, y_single[t], pad64, NULL);
                cpu_q3_g32_gemv_had_ref(lo2, hi1, sc, rows, cols, had, x_all + (size_t)t * cols, y_cpu[t]);
            }

            for (uint32_t m = 1u; m <= 4u; m++) {
                uint32_t *y_buf[4];
                float *y_out[4];
                for (uint32_t c = 0; c < m; c++) {
                    y_buf[c] = (uint32_t *)malloc(((size_t)rows + 2u * HOST_CANARY_FLOATS) * 4u);
                    host_fill_canary(y_buf[c], rows);
                    y_out[c] = (float *)(y_buf[c] + HOST_CANARY_FLOATS);
                }
                uint32_t mid = rows >> 1;
                hvx_q3g32_moe_rows_m(lo2, hi1, sc, rows, cols, 0u, mid, views, m, y_out, pad64, 1u);
                hvx_q3g32_moe_rows_m(lo2, hi1, sc, rows, cols, mid, rows, views, m, y_out, pad64, 1u);
                for (uint32_t c = 0; c < m; c++) {
                    if (host_check_canary(y_buf[c], rows, "moe_q3_out") != 0) return 7;
                    for (uint32_t r = 0; r < rows; r++) {
                        uint32_t b_ref, b_got;
                        memcpy(&b_ref, &y_single[c][r], 4u);
                        memcpy(&b_got, &y_out[c][r], 4u);
                        if (b_ref != b_got) {
                            fprintf(stderr, "MOE Q3_G32 BIT-EXACT FAIL [%ux%u] had=%u m=%u tok=%u r=%u: single=0x%08x (%g) bm=0x%08x (%g)\n",
                                rows, cols, had, m, c, r, b_ref, y_single[c][r], b_got, y_out[c][r]);
                            return 8;
                        }
                        float ce = fabsf(y_out[c][r] - y_cpu[c][r]);
                        if (ce > worst_moe_cpu) worst_moe_cpu = ce;
                    }
                    free(y_buf[c]);
                }
                total_cases++;
            }

            for (uint32_t t = 0; t < 4u; t++) {
                for (uint32_t q = 0; q < 4u; q++) free(xq[t][q]);
                free(xsc[t]); free(xsum[t]);
                free(y_single[t]); free(y_cpu[t]);
            }
            free(x_all);
            host_free_guarded_blob(g_mat);
        }
    }
    if (worst_moe_cpu > 0.005f) {
        fprintf(stderr, "MOE Q3_G32 scalar ref diff too large: %.6f > 0.005\n", worst_moe_cpu);
        return 9;
    }

    // Part 4: Full Mixed Q2_G64 + Q2_G32 + Q3_G32 MoE Layer Dispatch
    // (hs=2048, hc=4, inter=512, top_k=8, n_exp=16, B=4, had={0, 6}).
    // Verifies:
    //   (a) Single-pass `hvx_quantize_act_mixed_all_had` bit-exact vs standalone quantizers.
    //   (b) Single-token Method 9 (`up_is_q4k` 2-bit packed dtypes -> `q3e_run_one_mixed_expert`)
    //       == Scrambled Method 14+15 == Batched Method 16 (`n_toks[31:30]` packed dtypes) 0-BIT EXACT.
    //   (c) Independent scalar FP32 mixed-dtype MoE layer parity.
    const uint32_t hs = 2048u, hc = 4u, inter = 512u, top_k = 8u, n_exp = 16u, B = 4u;
    const uint32_t exp_dtype[16] = {
        AEGON_EXP_DTYPE_Q3_G32, AEGON_EXP_DTYPE_Q2_G64, AEGON_EXP_DTYPE_Q3_G32, AEGON_EXP_DTYPE_Q2_G32,
        AEGON_EXP_DTYPE_Q2_G64, AEGON_EXP_DTYPE_Q2_G32, AEGON_EXP_DTYPE_Q3_G32, AEGON_EXP_DTYPE_Q2_G64,
        AEGON_EXP_DTYPE_Q2_G64, AEGON_EXP_DTYPE_Q3_G32, AEGON_EXP_DTYPE_Q2_G32, AEGON_EXP_DTYPE_Q2_G64,
        AEGON_EXP_DTYPE_Q3_G32, AEGON_EXP_DTYPE_Q2_G64, AEGON_EXP_DTYPE_Q2_G32, AEGON_EXP_DTYPE_Q3_G32
    };

    host_guard_buf_t e_blobs[16];
    for (uint32_t e = 0; e < n_exp; e++) {
        uint32_t dt = exp_dtype[e];
        if (dt == AEGON_EXP_DTYPE_Q2_G64) {
            uint32_t g_sc, g_tot, d_sc, d_tot;
            aegon_q2g64_mat_layout(inter, hs, &g_sc, &g_tot);
            aegon_q2g64_mat_layout(hs, inter, &d_sc, &d_tot);
            e_blobs[e] = host_alloc_guarded_blob((size_t)g_tot * 2u + (size_t)d_tot);
            uint8_t *b = e_blobs[e].ptr;
            host_fill_q2_matrix(b, (uint16_t *)(b + g_sc), inter, hs, 1u, 1100u + e * 3u);
            host_fill_q2_matrix(b + g_tot, (uint16_t *)(b + g_tot + g_sc), inter, hs, 1u, 2100u + e * 3u);
            host_fill_q2_matrix(b + g_tot * 2u, (uint16_t *)(b + g_tot * 2u + d_sc), hs, inter, 1u, 3100u + e * 3u);
        } else if (dt == AEGON_EXP_DTYPE_Q2_G32) {
            uint32_t g_sc, g_tot, d_sc, d_tot;
            aegon_q2g32_mat_layout(inter, hs, &g_sc, &g_tot);
            aegon_q2g32_mat_layout(hs, inter, &d_sc, &d_tot);
            e_blobs[e] = host_alloc_guarded_blob((size_t)g_tot * 2u + (size_t)d_tot);
            uint8_t *b = e_blobs[e].ptr;
            host_fill_q2_matrix(b, (uint16_t *)(b + g_sc), inter, hs, 0u, 1200u + e * 3u);
            host_fill_q2_matrix(b + g_tot, (uint16_t *)(b + g_tot + g_sc), inter, hs, 0u, 2200u + e * 3u);
            host_fill_q2_matrix(b + g_tot * 2u, (uint16_t *)(b + g_tot * 2u + d_sc), hs, inter, 0u, 3200u + e * 3u);
        } else {
            uint32_t g_hi1, g_sc, g_tot, d_hi1, d_sc, d_tot;
            aegon_q3g32_mat_layout(inter, hs, &g_hi1, &g_sc, &g_tot);
            aegon_q3g32_mat_layout(hs, inter, &d_hi1, &d_sc, &d_tot);
            e_blobs[e] = host_alloc_guarded_blob((size_t)g_tot * 2u + (size_t)d_tot);
            uint8_t *b = e_blobs[e].ptr;
            host_fill_q3_matrix_mode(b, b + g_hi1, (uint16_t *)(b + g_sc), inter, hs, 0u, 1300u + e * 3u);
            host_fill_q3_matrix_mode(b + g_tot, b + g_tot + g_hi1, (uint16_t *)(b + g_tot + g_sc), inter, hs, 0u, 2300u + e * 3u);
            host_fill_q3_matrix_mode(b + g_tot * 2u, b + g_tot * 2u + d_hi1, (uint16_t *)(b + g_tot * 2u + d_sc), hs, inter, 0u, 3300u + e * 3u);
        }
    }

    uint32_t top_idx[4][8] = {
        { 0u, 1u, 2u, 3u, 6u, 7u, 10u, 12u },
        { 1u, 0u, 4u, 5u, 6u, 9u, 11u, 14u },
        { 0u, 2u, 3u, 6u, 8u, 9u, 13u, 15u },
        { 0u, 1u, 2u, 3u, 5u, 7u,  2u,  2u }, // includes duplicate expert!
    };
    float top_w[4][8];
    for (uint32_t t = 0; t < B; t++) {
        float s = 0.0f;
        for (uint32_t k = 0; k < top_k; k++) {
            top_w[t][k] = 0.25f - 0.02f * (float)k + 0.01f * (float)((t + k) & 3u);
            s += top_w[t][k];
        }
        for (uint32_t k = 0; k < top_k; k++) top_w[t][k] /= s;
    }

    float *mixed_in  = (float *)xaligned_alloc(128, (size_t)B * hs * 4u);
    float *shexp_out = (float *)xaligned_alloc(128, (size_t)B * hs * 4u);
    float *h_init    = (float *)xaligned_alloc(128, (size_t)B * hc * hs * 4u);
    float ffn_inj[4][4];
    for (uint32_t t = 0; t < B; t++) {
        for (uint32_t d = 0; d < hs; d++) {
            mixed_in[(size_t)t * hs + d]  = sinf((float)d * 0.05f + (float)t * 0.91f) * 0.5f;
            shexp_out[(size_t)t * hs + d] = cosf((float)d * 0.03f - (float)t * 0.47f) * 0.25f;
        }
        for (uint32_t s = 0; s < hc; s++) {
            ffn_inj[t][s] = 0.8f + 0.15f * (float)s + 0.05f * (float)t;
            for (uint32_t d = 0; d < hs; d++) {
                h_init[((size_t)t * hc + s) * hs + d] = sinf((float)d * 0.02f + (float)s + (float)t) * 0.4f;
            }
        }
    }

    uint8_t *tbl_g64 = (uint8_t *)xaligned_alloc(128, (size_t)B * 2432u);
    uint8_t *tbl_g32 = (uint8_t *)xaligned_alloc(128, (size_t)B * 2688u);
    float *h_m9    = (float *)xaligned_alloc(128, (size_t)B * hc * hs * 4u);
    float *h_m1415 = (float *)xaligned_alloc(128, (size_t)B * hc * hs * 4u);
    float *h_m16   = (float *)xaligned_alloc(128, (size_t)B * hc * hs * 4u);
    float *h_cpu   = (float *)xaligned_alloc(128, (size_t)B * hc * hs * 4u);
    float *exp_out = (float *)xaligned_alloc(128, (size_t)B * top_k * hs * 4u);
    float exp_w_tbl[4][8];
    float *gbuf = (float *)xaligned_alloc(128, 4u * inter * 4u);
    float *ubuf = (float *)xaligned_alloc(128, 4u * inter * 4u);
    uint8_t *dn_scr = (uint8_t *)xaligned_alloc(128, 4u * 2048u);

    for (uint32_t hi = 0u; hi < 2u; hi++) {
        uint32_t had = b_hads[hi];
        for (uint32_t t = 0; t < B; t++) {
            uint8_t *s64 = tbl_g64 + (size_t)t * 2432u;
            uint8_t *s32 = tbl_g32 + (size_t)t * 2688u;
            hvx_quantize_act_mixed_all_had(
                mixed_in + (size_t)t * hs, hs, had,
                (HVX_Vector *)(s64 +    0u), (HVX_Vector *)(s64 +  512u),
                (HVX_Vector *)(s64 + 1024u), (HVX_Vector *)(s64 + 1536u),
                (uint16_t *)(s64 + 2048u), (int32_t *)(s64 + 2176u), (int32_t *)(s64 + 2304u),
                (HVX_Vector *)(s32 +    0u), (HVX_Vector *)(s32 +  512u),
                (HVX_Vector *)(s32 + 1024u), (HVX_Vector *)(s32 + 1536u),
                (uint16_t *)(s32 + 2048u), (int32_t *)(s32 + 2176u), (int32_t *)(s32 + 2432u)
            );
            // Verify single-pass mixed quantizer matches standalone G64/G32/Q3 quantizers bit-for-bit!
            uint8_t ref64[2432] __attribute__((aligned(128)));
            uint8_t ref32[2688] __attribute__((aligned(128)));
            hvx_quantize_act_q2g64_range(
                mixed_in + (size_t)t * hs, NULL, 0u, had, 0u, hs >> 9,
                (HVX_Vector *)(ref64 + 0u), (HVX_Vector *)(ref64 + 512u),
                (HVX_Vector *)(ref64 + 1024u), (HVX_Vector *)(ref64 + 1536u),
                (uint16_t *)(ref64 + 2048u), (int32_t *)(ref64 + 2176u), (int32_t *)(ref64 + 2304u)
            );
            hvx_quantize_act_q2g64_pad_tail(hs, (uint16_t *)(ref64 + 2048u), (int32_t *)(ref64 + 2176u), (int32_t *)(ref64 + 2304u));
            hvx_quantize_act_g32_dual_had(
                mixed_in + (size_t)t * hs, hs, had,
                (int8_t *)(ref32 + 0u), (int8_t *)(ref32 + 512u),
                (int8_t *)(ref32 + 1024u), (int8_t *)(ref32 + 1536u),
                (uint16_t *)(ref32 + 2048u), (int32_t *)(ref32 + 2176u), (int32_t *)(ref32 + 2432u)
            );
            if (memcmp(s64, ref64, 2432u) != 0 || memcmp(s32, ref32, 2688u) != 0) {
                fprintf(stderr, "MIXED QUANT BIT-EXACT FAIL had=%u tok=%u\n", had, t);
                return 10;
            }
        }

        // (a) Single-token Method 9 with 2-bit packed dtypes in `up_is_q4k`
        memcpy(h_m9, h_init, (size_t)B * hc * hs * 4u);
        for (uint32_t t = 0; t < B; t++) {
            const uint8_t *s64 = tbl_g64 + (size_t)t * 2432u;
            const uint8_t *s32 = tbl_g32 + (size_t)t * 2688u;
            q2e_act_g64_t act64 = {
                (const HVX_Vector *)(s64 + 0u), (const HVX_Vector *)(s64 + 512u),
                (const HVX_Vector *)(s64 + 1024u), (const HVX_Vector *)(s64 + 1536u),
                (const HVX_Vector *)(s64 + 2048u), (const HVX_Vector *)(s64 + 2176u), (const HVX_Vector *)(s64 + 2304u)
            };
            q2e_act_g32_t act32 = {
                (const HVX_Vector *)(s32 + 0u), (const HVX_Vector *)(s32 + 512u),
                (const HVX_Vector *)(s32 + 1024u), (const HVX_Vector *)(s32 + 1536u),
                (const HVX_Vector *)(s32 + 2048u), (const HVX_Vector *)(s32 + 2176u)
            };
            q2e_act_g32_t actq3 = {
                (const HVX_Vector *)(s32 + 0u), (const HVX_Vector *)(s32 + 512u),
                (const HVX_Vector *)(s32 + 1024u), (const HVX_Vector *)(s32 + 1536u),
                (const HVX_Vector *)(s32 + 2048u), (const HVX_Vector *)(s32 + 2432u)
            };
            uint32_t packed_dt = 0u;
            for (uint32_t k = 0; k < top_k; k++) packed_dt |= (exp_dtype[top_idx[t][k]] << (k << 1));
            for (uint32_t k = 0; k < top_k; k++) {
                uint32_t e = top_idx[t][k];
                uint32_t dt = aegon_exp_dtype_at(packed_dt, k);
                q3e_run_one_mixed_expert(
                    e_blobs[e].ptr, dt, hs, inter, had,
                    &act64, &act32, &actq3,
                    gbuf, ubuf, exp_out + ((size_t)t * top_k + k) * hs, pad64,
                    NULL, 0u
                );
                exp_w_tbl[t][k] = top_w[t][k];
            }
            host_hvx_qwen4_moe_reduce_and_inject(
                shexp_out + (size_t)t * hs, exp_out + (size_t)t * top_k * hs, exp_w_tbl[t],
                top_k, ffn_inj[t], h_m9 + (size_t)t * hc * hs, hs, hc
            );
        }

        // (b) Async Method 14+15 split in scrambled hit/miss order
        const uint32_t perm[8] = { 5u, 1u, 7u, 3u, 6u, 2u, 0u, 4u };
        memcpy(h_m1415, h_init, (size_t)B * hc * hs * 4u);
        memset(exp_out, 0xCC, (size_t)B * top_k * hs * 4u);
        for (uint32_t t = 0; t < B; t++) {
            const uint8_t *s64 = tbl_g64 + (size_t)t * 2432u;
            const uint8_t *s32 = tbl_g32 + (size_t)t * 2688u;
            q2e_act_g64_t act64 = {
                (const HVX_Vector *)(s64 + 0u), (const HVX_Vector *)(s64 + 512u),
                (const HVX_Vector *)(s64 + 1024u), (const HVX_Vector *)(s64 + 1536u),
                (const HVX_Vector *)(s64 + 2048u), (const HVX_Vector *)(s64 + 2176u), (const HVX_Vector *)(s64 + 2304u)
            };
            q2e_act_g32_t act32 = {
                (const HVX_Vector *)(s32 + 0u), (const HVX_Vector *)(s32 + 512u),
                (const HVX_Vector *)(s32 + 1024u), (const HVX_Vector *)(s32 + 1536u),
                (const HVX_Vector *)(s32 + 2048u), (const HVX_Vector *)(s32 + 2176u)
            };
            q2e_act_g32_t actq3 = {
                (const HVX_Vector *)(s32 + 0u), (const HVX_Vector *)(s32 + 512u),
                (const HVX_Vector *)(s32 + 1024u), (const HVX_Vector *)(s32 + 1536u),
                (const HVX_Vector *)(s32 + 2048u), (const HVX_Vector *)(s32 + 2432u)
            };
            // Hits = perm[0..3], misses = perm[4..7]
            for (uint32_t pass = 0u; pass < 2u; pass++) {
                uint32_t packed_dt = 0u;
                for (uint32_t i = 0; i < 4u; i++) {
                    uint32_t k = perm[pass * 4u + i];
                    packed_dt |= (exp_dtype[top_idx[t][k]] << (i << 1));
                }
                for (uint32_t i = 0; i < 4u; i++) {
                    uint32_t k = perm[pass * 4u + i];
                    uint32_t e = top_idx[t][k];
                    uint32_t dt = aegon_exp_dtype_at(packed_dt, i);
                    q3e_run_one_mixed_expert(
                        e_blobs[e].ptr, dt, hs, inter, had,
                        &act64, &act32, &actq3,
                        gbuf, ubuf, exp_out + ((size_t)t * top_k + k) * hs, pad64,
                        NULL, 0u
                    );
                    exp_w_tbl[t][k] = top_w[t][k];
                }
            }
            host_hvx_qwen4_moe_reduce_and_inject(
                shexp_out + (size_t)t * hs, exp_out + (size_t)t * top_k * hs, exp_w_tbl[t],
                top_k, ffn_inj[t], h_m1415 + (size_t)t * hc * hs, hs, hc
            );
        }

        // (c) Batched Method 16 grouped by unique expert in reversed order with `n_toks[31:30]` dtype packing
        memcpy(h_m16, h_init, (size_t)B * hc * hs * 4u);
        memset(exp_out, 0x33, (size_t)B * top_k * hs * 4u);
        for (int ei = (int)n_exp - 1; ei >= 0; ei--) {
            uint32_t e = (uint32_t)ei;
            uint32_t m_raw = 0u;
            uint32_t g_tok[16], g_k[16];
            float g_w[16];
            for (uint32_t t = 0; t < B; t++) {
                for (uint32_t k = 0; k < top_k; k++) {
                    if (top_idx[t][k] == e) {
                        g_tok[m_raw] = t; g_k[m_raw] = k; g_w[m_raw] = top_w[t][k]; m_raw++;
                    }
                }
            }
            uint32_t packed_ntoks = AEGON_GRP_PACK_NTOKS(m_raw, exp_dtype[e]);
            uint32_t m_tot = AEGON_GRP_NTOKS(packed_ntoks);
            uint32_t dt = AEGON_GRP_DTYPE(packed_ntoks);
            const uint8_t *base = e_blobs[e].ptr;
            for (uint32_t j0 = 0; j0 < m_tot; j0 += 4u) {
                uint32_t mc = (m_tot - j0) < 4u ? (m_tot - j0) : 4u;
                float *pg[4], *pu[4], *pd[4];
                for (uint32_t c = 0; c < mc; c++) {
                    pg[c] = gbuf + (size_t)c * inter;
                    pu[c] = ubuf + (size_t)c * inter;
                    pd[c] = exp_out + ((size_t)g_tok[j0 + c] * top_k + g_k[j0 + c]) * hs;
                    exp_w_tbl[g_tok[j0 + c]][g_k[j0 + c]] = g_w[j0 + c];
                }
                if (dt == AEGON_EXP_DTYPE_Q2_G64) {
                    uint32_t g_sc, g_tot, d_sc, d_tot;
                    aegon_q2g64_mat_layout(inter, hs, &g_sc, &g_tot);
                    aegon_q2g64_mat_layout(hs, inter, &d_sc, &d_tot);
                    (void)d_tot;
                    q2g64_act_view_t gv[4], dv[4];
                    for (uint32_t c = 0; c < mc; c++) {
                        const uint8_t *slot = tbl_g64 + (size_t)g_tok[j0 + c] * 2432u;
                        gv[c].x0 = (const HVX_Vector *)(slot + 0u); gv[c].x1 = (const HVX_Vector *)(slot + 512u);
                        gv[c].x2 = (const HVX_Vector *)(slot + 1024u); gv[c].x3 = (const HVX_Vector *)(slot + 1536u);
                        gv[c].xsc = (const HVX_Vector *)(slot + 2048u);
                        gv[c].xse = (const HVX_Vector *)(slot + 2176u); gv[c].xso = (const HVX_Vector *)(slot + 2304u);
                    }
                    hvx_q2g64_moe_rows_m(base, (const uint16_t *)(base + g_sc), inter, hs, 0u, inter, gv, mc, pg, pad64, 1u);
                    hvx_q2g64_moe_rows_m(base + g_tot, (const uint16_t *)(base + g_tot + g_sc), inter, hs, 0u, inter, gv, mc, pu, pad64, 1u);
                    for (uint32_t c = 0; c < mc; c++) {
                        uint8_t *ds = dn_scr + (size_t)c * 2048u;
                        hvx_quantize_act_q2g64_range(pg[c], pu[c], 1u, had, 0u, inter >> 9,
                            (HVX_Vector *)(ds + 0u), (HVX_Vector *)(ds + 256u),
                            (HVX_Vector *)(ds + 512u), (HVX_Vector *)(ds + 768u),
                            (uint16_t *)(ds + 1024u), (int32_t *)(ds + 1152u), (int32_t *)(ds + 1280u));
                        hvx_quantize_act_q2g64_pad_tail(inter, (uint16_t *)(ds + 1024u), (int32_t *)(ds + 1152u), (int32_t *)(ds + 1280u));
                        dv[c].x0 = (const HVX_Vector *)(ds + 0u); dv[c].x1 = (const HVX_Vector *)(ds + 256u);
                        dv[c].x2 = (const HVX_Vector *)(ds + 512u); dv[c].x3 = (const HVX_Vector *)(ds + 768u);
                        dv[c].xsc = (const HVX_Vector *)(ds + 1024u); dv[c].xse = (const HVX_Vector *)(ds + 1152u); dv[c].xso = (const HVX_Vector *)(ds + 1280u);
                    }
                    hvx_q2g64_moe_rows_m(base + g_tot * 2u, (const uint16_t *)(base + g_tot * 2u + d_sc), hs, inter, 0u, hs, dv, mc, pd, pad64, 1u);
                } else if (dt == AEGON_EXP_DTYPE_Q2_G32) {
                    uint32_t g_sc, g_tot, d_sc, d_tot;
                    aegon_q2g32_mat_layout(inter, hs, &g_sc, &g_tot);
                    aegon_q2g32_mat_layout(hs, inter, &d_sc, &d_tot);
                    (void)d_tot;
                    q2g32_act_view_t gv[4], dv[4];
                    for (uint32_t c = 0; c < mc; c++) {
                        const uint8_t *slot = tbl_g32 + (size_t)g_tok[j0 + c] * 2688u;
                        gv[c].x0 = (const HVX_Vector *)(slot + 0u); gv[c].x1 = (const HVX_Vector *)(slot + 512u);
                        gv[c].x2 = (const HVX_Vector *)(slot + 1024u); gv[c].x3 = (const HVX_Vector *)(slot + 1536u);
                        gv[c].xsc = (const HVX_Vector *)(slot + 2048u); gv[c].xsum = (const HVX_Vector *)(slot + 2176u);
                    }
                    hvx_q2g32_moe_rows_m(base, (const uint16_t *)(base + g_sc), inter, hs, 0u, inter, gv, mc, pg, pad64, 1u);
                    hvx_q2g32_moe_rows_m(base + g_tot, (const uint16_t *)(base + g_tot + g_sc), inter, hs, 0u, inter, gv, mc, pu, pad64, 1u);
                    for (uint32_t c = 0; c < mc; c++) {
                        uint8_t *ds = dn_scr + (size_t)c * 2048u;
                        hvx_quantize_act_q2g32_range(pg[c], pu[c], 1u, had, 0u, inter >> 9,
                            (HVX_Vector *)(ds + 0u), (HVX_Vector *)(ds + 256u),
                            (HVX_Vector *)(ds + 512u), (HVX_Vector *)(ds + 768u),
                            (uint16_t *)(ds + 1024u), (int32_t *)(ds + 1152u));
                        hvx_quantize_act_q3g32_pad_tail(inter, (uint16_t *)(ds + 1024u), (int32_t *)(ds + 1152u));
                        dv[c].x0 = (const HVX_Vector *)(ds + 0u); dv[c].x1 = (const HVX_Vector *)(ds + 256u);
                        dv[c].x2 = (const HVX_Vector *)(ds + 512u); dv[c].x3 = (const HVX_Vector *)(ds + 768u);
                        dv[c].xsc = (const HVX_Vector *)(ds + 1024u); dv[c].xsum = (const HVX_Vector *)(ds + 1152u);
                    }
                    hvx_q2g32_moe_rows_m(base + g_tot * 2u, (const uint16_t *)(base + g_tot * 2u + d_sc), hs, inter, 0u, hs, dv, mc, pd, pad64, 1u);
                } else {
                    uint32_t g_hi1, g_sc, g_tot, d_hi1, d_sc, d_tot;
                    aegon_q3g32_mat_layout(inter, hs, &g_hi1, &g_sc, &g_tot);
                    aegon_q3g32_mat_layout(hs, inter, &d_hi1, &d_sc, &d_tot);
                    (void)d_tot;
                    q2g32_act_view_t gv[4], dv[4];
                    for (uint32_t c = 0; c < mc; c++) {
                        const uint8_t *slot = tbl_g32 + (size_t)g_tok[j0 + c] * 2688u;
                        gv[c].x0 = (const HVX_Vector *)(slot + 0u); gv[c].x1 = (const HVX_Vector *)(slot + 512u);
                        gv[c].x2 = (const HVX_Vector *)(slot + 1024u); gv[c].x3 = (const HVX_Vector *)(slot + 1536u);
                        gv[c].xsc = (const HVX_Vector *)(slot + 2048u); gv[c].xsum = (const HVX_Vector *)(slot + 2432u);
                    }
                    hvx_q3g32_moe_rows_m(base, base + g_hi1, (const uint16_t *)(base + g_sc), inter, hs, 0u, inter, gv, mc, pg, pad64, 1u);
                    hvx_q3g32_moe_rows_m(base + g_tot, base + g_tot + g_hi1, (const uint16_t *)(base + g_tot + g_sc), inter, hs, 0u, inter, gv, mc, pu, pad64, 1u);
                    for (uint32_t c = 0; c < mc; c++) {
                        uint8_t *ds = dn_scr + (size_t)c * 2048u;
                        hvx_quantize_act_q3g32_range(pg[c], pu[c], 1u, had, 0u, inter >> 9,
                            (HVX_Vector *)(ds + 0u), (HVX_Vector *)(ds + 256u),
                            (HVX_Vector *)(ds + 512u), (HVX_Vector *)(ds + 768u),
                            (uint16_t *)(ds + 1024u), (int32_t *)(ds + 1152u));
                        hvx_quantize_act_q3g32_pad_tail(inter, (uint16_t *)(ds + 1024u), (int32_t *)(ds + 1152u));
                        dv[c].x0 = (const HVX_Vector *)(ds + 0u); dv[c].x1 = (const HVX_Vector *)(ds + 256u);
                        dv[c].x2 = (const HVX_Vector *)(ds + 512u); dv[c].x3 = (const HVX_Vector *)(ds + 768u);
                        dv[c].xsc = (const HVX_Vector *)(ds + 1024u); dv[c].xsum = (const HVX_Vector *)(ds + 1152u);
                    }
                    hvx_q3g32_moe_rows_m(base + g_tot * 2u, base + g_tot * 2u + d_hi1, (const uint16_t *)(base + g_tot * 2u + d_sc), hs, inter, 0u, hs, dv, mc, pd, pad64, 1u);
                }
            }
        }
        for (uint32_t t = 0; t < B; t++) {
            host_hvx_qwen4_moe_reduce_and_inject(
                shexp_out + (size_t)t * hs, exp_out + (size_t)t * top_k * hs, exp_w_tbl[t],
                top_k, ffn_inj[t], h_m16 + (size_t)t * hc * hs, hs, hc
            );
        }

        // (d) Independent scalar FP32 mixed-dtype MoE layer reference
        memcpy(h_cpu, h_init, (size_t)B * hc * hs * 4u);
        float *cg = (float *)malloc((size_t)inter * 4u);
        float *cu = (float *)malloc((size_t)inter * 4u);
        float *cd = (float *)malloc((size_t)hs * 4u);
        float *cacc = (float *)malloc((size_t)hs * 4u);
        for (uint32_t t = 0; t < B; t++) {
            memcpy(cacc, shexp_out + (size_t)t * hs, (size_t)hs * 4u);
            for (uint32_t k = 0; k < top_k; k++) {
                uint32_t e = top_idx[t][k];
                uint32_t dt = exp_dtype[e];
                const uint8_t *base = e_blobs[e].ptr;
                if (dt == AEGON_EXP_DTYPE_Q2_G64) {
                    uint32_t g_sc, g_tot, d_sc, d_tot;
                    aegon_q2g64_mat_layout(inter, hs, &g_sc, &g_tot);
                    aegon_q2g64_mat_layout(hs, inter, &d_sc, &d_tot); (void)d_tot;
                    cpu_q2_gemv_ref(base, (const uint16_t *)(base + g_sc), inter, hs, 1u, had, mixed_in + (size_t)t * hs, cg);
                    cpu_q2_gemv_ref(base + g_tot, (const uint16_t *)(base + g_tot + g_sc), inter, hs, 1u, had, mixed_in + (size_t)t * hs, cu);
                    for (uint32_t i = 0; i < inter; i++) cg[i] = (cg[i] / (1.0f + expf(-cg[i]))) * cu[i];
                    cpu_q2_gemv_ref(base + g_tot * 2u, (const uint16_t *)(base + g_tot * 2u + d_sc), hs, inter, 1u, had, cg, cd);
                } else if (dt == AEGON_EXP_DTYPE_Q2_G32) {
                    uint32_t g_sc, g_tot, d_sc, d_tot;
                    aegon_q2g32_mat_layout(inter, hs, &g_sc, &g_tot);
                    aegon_q2g32_mat_layout(hs, inter, &d_sc, &d_tot); (void)d_tot;
                    cpu_q2_gemv_ref(base, (const uint16_t *)(base + g_sc), inter, hs, 0u, had, mixed_in + (size_t)t * hs, cg);
                    cpu_q2_gemv_ref(base + g_tot, (const uint16_t *)(base + g_tot + g_sc), inter, hs, 0u, had, mixed_in + (size_t)t * hs, cu);
                    for (uint32_t i = 0; i < inter; i++) cg[i] = (cg[i] / (1.0f + expf(-cg[i]))) * cu[i];
                    cpu_q2_gemv_ref(base + g_tot * 2u, (const uint16_t *)(base + g_tot * 2u + d_sc), hs, inter, 0u, had, cg, cd);
                } else {
                    uint32_t g_hi1, g_sc, g_tot, d_hi1, d_sc, d_tot;
                    aegon_q3g32_mat_layout(inter, hs, &g_hi1, &g_sc, &g_tot);
                    aegon_q3g32_mat_layout(hs, inter, &d_hi1, &d_sc, &d_tot); (void)d_tot;
                    cpu_q3_g32_expert_ref(
                        base, base + g_hi1, (const uint16_t *)(base + g_sc),
                        base + g_tot, base + g_tot + g_hi1, (const uint16_t *)(base + g_tot + g_sc),
                        base + g_tot * 2u, base + g_tot * 2u + d_hi1, (const uint16_t *)(base + g_tot * 2u + d_sc),
                        hs, inter, had, mixed_in + (size_t)t * hs, cd
                    );
                }
                for (uint32_t d = 0; d < hs; d++) cacc[d] += top_w[t][k] * cd[d];
            }
            for (uint32_t s = 0; s < hc; s++) {
                float *dst = h_cpu + ((size_t)t * hc + s) * hs;
                for (uint32_t d = 0; d < hs; d++) dst[d] += ffn_inj[t][s] * cacc[d];
            }
        }
        free(cg); free(cu); free(cd); free(cacc);

        size_t tot_f = (size_t)B * hc * hs;
        for (size_t i = 0; i < tot_f; i++) {
            uint32_t b9, b14, b16;
            memcpy(&b9,  &h_m9[i],    4u);
            memcpy(&b14, &h_m1415[i], 4u);
            memcpy(&b16, &h_m16[i],   4u);
            if (b9 != b14 || b9 != b16) {
                fprintf(stderr, "MIXED MOE LAYER BIT-EXACT FAIL had=%u idx=%zu: m9=0x%08x (%g) m1415=0x%08x (%g) m16=0x%08x (%g)\n",
                    had, i, b9, h_m9[i], b14, h_m1415[i], b16, h_m16[i]);
                return 11;
            }
            float ce = fabsf(h_m9[i] - h_cpu[i]);
            if (ce > worst_mixed_cpu) worst_mixed_cpu = ce;
        }
        total_cases++;
    }
    if (worst_mixed_cpu > 0.005f) {
        fprintf(stderr, "MIXED MOE LAYER CPU TOL FAIL: %.6f > 0.005\n", worst_mixed_cpu);
        return 12;
    }

    // Indicative host-emulated timing per expert (Q2_G64 vs Q2_G32 vs Q3_G32 at hs=2048, inter=512).
    const uint32_t bench_iters = 4u;
    double us_per_exp[3] = { 0.0, 0.0, 0.0 };
    const uint32_t bench_e[3] = { 1u, 3u, 0u }; // e=1: Q2_G64, e=3: Q2_G32, e=0: Q3_G32
    {
        const uint8_t *s64 = tbl_g64;
        const uint8_t *s32 = tbl_g32;
        q2e_act_g64_t act64 = {
            (const HVX_Vector *)(s64 + 0u), (const HVX_Vector *)(s64 + 512u),
            (const HVX_Vector *)(s64 + 1024u), (const HVX_Vector *)(s64 + 1536u),
            (const HVX_Vector *)(s64 + 2048u), (const HVX_Vector *)(s64 + 2176u), (const HVX_Vector *)(s64 + 2304u)
        };
        q2e_act_g32_t act32 = {
            (const HVX_Vector *)(s32 + 0u), (const HVX_Vector *)(s32 + 512u),
            (const HVX_Vector *)(s32 + 1024u), (const HVX_Vector *)(s32 + 1536u),
            (const HVX_Vector *)(s32 + 2048u), (const HVX_Vector *)(s32 + 2176u)
        };
        q2e_act_g32_t actq3 = {
            (const HVX_Vector *)(s32 + 0u), (const HVX_Vector *)(s32 + 512u),
            (const HVX_Vector *)(s32 + 1024u), (const HVX_Vector *)(s32 + 1536u),
            (const HVX_Vector *)(s32 + 2048u), (const HVX_Vector *)(s32 + 2432u)
        };
        for (uint32_t dt = 0u; dt < 3u; dt++) {
            struct timespec ts0, ts1;
            clock_gettime(CLOCK_MONOTONIC, &ts0);
            for (uint32_t it = 0u; it < bench_iters; it++) {
                q3e_run_one_mixed_expert(
                    e_blobs[bench_e[dt]].ptr, dt, hs, inter, 6u,
                    &act64, &act32, &actq3,
                    gbuf, ubuf, exp_out, pad64, NULL, 0u
                );
            }
            clock_gettime(CLOCK_MONOTONIC, &ts1);
            double ns = (double)(ts1.tv_sec - ts0.tv_sec) * 1e9 + (double)(ts1.tv_nsec - ts0.tv_nsec);
            us_per_exp[dt] = (ns / (double)bench_iters) * 1e-3;
        }
    }

    for (uint32_t e = 0; e < n_exp; e++) host_free_guarded_blob(e_blobs[e]);
    free(mixed_in); free(shexp_out); free(h_init);
    free(tbl_g64); free(tbl_g32);
    free(h_m9); free(h_m1415); free(h_m16); free(h_cpu);
    free(exp_out); free(gbuf); free(ubuf); free(dn_scr);

    printf("Q3_EXPERTS_SELF_TEST PASS: %u cases (0-BIT EXACT single/batched/mixed M9==M14+15==M16 + PROT_NONE guards + canaries | cpu_gemv=%.6f cpu_exp=%.6f cpu_moe=%.6f cpu_mixed=%.6f | host_emu_us/exp Q2_G64=%.0f Q2_G32=%.0f Q3_G32=%.0f ratio_q3/q2g32=%.2fx)\n",
        total_cases, worst_gemv_cpu, worst_exp_cpu, worst_moe_cpu, worst_mixed_cpu,
        us_per_exp[0], us_per_exp[1], us_per_exp[2],
        us_per_exp[1] > 0.0 ? (us_per_exp[2] / us_per_exp[1]) : 0.0);
    return 0;
}

static void host_fill_q4_matrix_mode(
    uint8_t *qs, uint16_t *sc, uint32_t rows, uint32_t cols, uint32_t mode, uint32_t seed
) {
    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    size_t q_bytes = (size_t)rows * q_stride;
    size_t n_sc = (size_t)rows * n_groups;
    uint32_t st = 0x9E3779B9u ^ (rows * 2654435761u) ^ (cols * 40503u) ^ (seed * 2246822519u);

    if (mode == 1u) {
        // All-zero weights & scales
        memset(qs, 0, q_bytes);
        memset(sc, 0, n_sc * 2u);
        return;
    }
    if (mode == 2u) {
        // Extreme nibbles (0x00, 0xFF, 0x0F, 0xF0) & extreme/subnormal/-0.0 f16 scales
        static const uint8_t qpat[4] = { 0x00u, 0xFFu, 0x0Fu, 0xF0u };
        static const uint16_t spat[8] = {
            0x4C00u, // +16.0
            0xCC00u, // -16.0
            0x0001u, // min subnormal
            0x8001u, // -min subnormal
            0x8000u, // -0.0
            0x0000u, // +0.0
            0x3C00u, // +1.0
            0xBC00u  // -1.0
        };
        for (size_t i = 0; i < q_bytes; i++) {
            st = st * 1664525u + 1013904223u;
            qs[i] = qpat[(st >> 24) & 3u];
        }
        for (size_t i = 0; i < n_sc; i++) {
            st = st * 1664525u + 1013904223u;
            sc[i] = spat[(st >> 24) & 7u];
        }
        return;
    }
    if (mode == 3u) {
        // Exact cancellation pairs: adjacent groups mirror sign/magnitude to stress QF32 cancellation
        for (uint32_t r = 0; r < rows; r++) {
            uint8_t *qr = qs + (size_t)r * q_stride;
            uint16_t *sr = sc + (size_t)r * n_groups;
            for (uint32_t g = 0; g < n_groups; g++) {
                st = st * 1664525u + 1013904223u;
                uint8_t b = (uint8_t)((g & 1u) ? 0xEEu : 0x11u);
                if ((r & 1u) != 0u) b ^= 0xFFu;
                memset(qr + (size_t)g * 16u, b, 16u);
                float mag = 0.01f + (float)((st >> 16) & 63u) * 0.004f;
                sr[g] = f32_to_f16_bits(((g & 1u) == 0u) ? mag : -mag);
            }
        }
        return;
    }
    // mode == 0: normal random Q4 weights & mixed-sign finite f16 scales
    for (size_t i = 0; i < q_bytes; i++) {
        st = st * 1664525u + 1013904223u;
        qs[i] = (uint8_t)(st >> 24);
    }
    for (size_t i = 0; i < n_sc; i++) {
        st = st * 1664525u + 1013904223u;
        float sign = ((st >> 31) & 1u) ? -1.0f : 1.0f;
        float mag = 0.002f + (float)((st >> 16) & 255u) * (0.012f / 255.0f);
        sc[i] = f32_to_f16_bits(sign * mag);
    }
}

static int run_q4_short_self_test(void) {
    uint32_t saved_fast = g_q4_short_fast;
    g_ctx.x_lo     = (int8_t *)xaligned_alloc(128, 16384u);
    g_ctx.x_hi     = (int8_t *)xaligned_alloc(128, 16384u);
    g_ctx.x_sc_hf  = (uint16_t *)xaligned_alloc(128, HOST_MAX_Q3_GROUPS * 2u);
    g_ctx.x_sum_x8 = (int32_t *)xaligned_alloc(128, HOST_MAX_Q3_GROUPS * 4u);

    uint64_t __attribute__((aligned(128))) sc_pad64[16];
    uint32_t total_cases = 0u;
    float worst_cpu_diff = 0.0f;

    // Part 1: l2fetch path (`run_q4_gemv_range_core`) across all target short widths + non-target
    // widths, odd & boundary row counts, sub-ranges [r0..r1), PROT_NONE blob guards, canaries,
    // and 4 input modes (normal, all-zero, extreme, cancellation).
    const uint32_t cols_list[] = { 256u, 512u, 1024u, 2048u, 1536u, 2560u };
    const uint32_t rows_list[] = {
        1u, 2u, 3u, 4u, 5u, 7u, 8u, 9u, 15u, 16u, 17u,
        31u, 32u, 33u, 35u, 39u, 40u, 63u, 64u, 65u, 97u, 128u
    };

    for (size_t ci = 0; ci < sizeof(cols_list) / sizeof(cols_list[0]); ci++) {
        uint32_t cols = cols_list[ci];
        uint32_t q_stride = cols >> 1;
        uint32_t n_groups = cols >> 5;
        uint32_t sc_row_bytes = n_groups << 1;
        uint32_t rem_hvx = (cols >> 8) & 7u;
        uint32_t rem_u64 = rem_hvx << 1;
        HVX_Vector v_tail_mask = Q6_V_vzero();
        if (rem_hvx > 0u) {
            *(HVX_Vector *)sc_pad64 = Q6_V_vzero();
            for (uint32_t k = 0; k < rem_u64; k++) sc_pad64[k] = ~0ULL;
            v_tail_mask = *(const HVX_Vector *)sc_pad64;
        }

        float *x = (float *)xaligned_alloc(128, (size_t)cols * sizeof(float));

        for (size_t ri = 0; ri < sizeof(rows_list) / sizeof(rows_list[0]); ri++) {
            uint32_t rows = rows_list[ri];
            size_t q_bytes = (size_t)rows * q_stride;
            size_t sc_bytes = (size_t)rows * sc_row_bytes;
            size_t exact_mat_bytes = q_bytes + sc_bytes;

            // Flush against PROT_NONE guard page with f16 NaN (0x7E00) tail poison!
            host_guard_buf_t g_mat = host_alloc_guarded_blob(exact_mat_bytes);
            uint8_t *qs = g_mat.ptr;
            uint16_t *sc = (uint16_t *)(g_mat.ptr + q_bytes);

            // Also prepare VTCM-padded copy (+1024B NaN-poisoned tail) for target short widths
            uint8_t *qs_vtcm = (uint8_t *)xaligned_alloc(128, q_bytes + 1024u);
            uint16_t *sc_vtcm = (uint16_t *)xaligned_alloc(128, sc_bytes + 1024u);

            uint32_t *y_old_buf  = (uint32_t *)malloc((rows + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
            uint32_t *y_new_buf  = (uint32_t *)malloc((rows + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
            uint32_t *y_vtcm_buf = (uint32_t *)malloc((rows + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
            float *y_cpu = (float *)malloc((size_t)rows * sizeof(float));

            uint32_t n_modes = (rows == 32u || rows == 35u || rows == 65u || rows == 97u) ? 4u : 2u;
            for (uint32_t mode = 0u; mode < n_modes; mode++) {
                uint32_t seed = 37u * (uint32_t)ci + 13u * (uint32_t)ri + mode;
                host_fill_q4_matrix_mode(qs, sc, rows, cols, mode, seed);
                host_fill_act_mode(x, cols, mode, seed + 5u);
                host_quantize_act_q4_single(x, cols);

                memcpy(qs_vtcm, qs, q_bytes);
                memcpy(sc_vtcm, sc, sc_bytes);
                for (size_t off = sc_bytes; off + 1u < sc_bytes + 1024u; off += 2u) {
                    ((uint8_t *)sc_vtcm)[off + 0u] = 0x00u;
                    ((uint8_t *)sc_vtcm)[off + 1u] = 0x7Eu;
                }

                // Sub-ranges [r0..r1) including full range and unaligned/odd slices
                uint32_t ranges[5][2];
                uint32_t n_ranges = 0u;
                ranges[n_ranges][0] = 0u; ranges[n_ranges][1] = rows; n_ranges++;
                if (rows >= 2u) { ranges[n_ranges][0] = 1u; ranges[n_ranges][1] = rows; n_ranges++; }
                if (rows >= 5u) { ranges[n_ranges][0] = 1u; ranges[n_ranges][1] = rows - 2u; n_ranges++; }
                if (rows >= 17u) { ranges[n_ranges][0] = 7u; ranges[n_ranges][1] = rows - 3u; n_ranges++; }
                if (rows >= 40u) { ranges[n_ranges][0] = 5u; ranges[n_ranges][1] = 39u; n_ranges++; }

                for (uint32_t rgi = 0u; rgi < n_ranges; rgi++) {
                    uint32_t r0 = ranges[rgi][0];
                    uint32_t r1 = ranges[rgi][1];
                    host_fill_canary(y_old_buf, rows);
                    host_fill_canary(y_new_buf, rows);
                    // Fill untouched slots [0..r0) and [r1..rows) with canary sentinel too
                    for (uint32_t k = 0; k < rows; k++) {
                        y_old_buf[HOST_CANARY_FLOATS + k] = HOST_CANARY_BITS;
                        y_new_buf[HOST_CANARY_FLOATS + k] = HOST_CANARY_BITS;
                    }
                    float *y_old = (float *)(y_old_buf + HOST_CANARY_FLOATS);
                    float *y_new = (float *)(y_new_buf + HOST_CANARY_FLOATS);

                    g_q4_short_fast = 0u;
                    run_q4_gemv_range_core(qs, sc, y_old, rows, r0, r1, cols, sc_pad64);
                    g_q4_short_fast = 1u;
                    run_q4_gemv_range_core(qs, sc, y_new, rows, r0, r1, cols, sc_pad64);

                    if (host_check_canary(y_old_buf, rows, "q4s_l2_old") != 0 ||
                        host_check_canary(y_new_buf, rows, "q4s_l2_new") != 0) {
                        g_q4_short_fast = saved_fast;
                        return 1;
                    }
                    // Verify untouched rows outside [r0..r1) were not modified
                    for (uint32_t k = 0; k < rows; k++) {
                        if (k < r0 || k >= r1) {
                            if (y_new_buf[HOST_CANARY_FLOATS + k] != HOST_CANARY_BITS) {
                                fprintf(stderr, "Q4S OOB SLICE WRITE [%ux%u] range=[%u..%u) row=%u: 0x%08x\n",
                                    rows, cols, r0, r1, k, y_new_buf[HOST_CANARY_FLOATS + k]);
                                g_q4_short_fast = saved_fast;
                                return 2;
                            }
                            continue;
                        }
                        uint32_t b_old = y_old_buf[HOST_CANARY_FLOATS + k];
                        uint32_t b_new = y_new_buf[HOST_CANARY_FLOATS + k];
                        if (b_old != b_new) {
                            fprintf(stderr, "Q4S L2 BIT MISMATCH [%ux%u] range=[%u..%u) mode=%u r=%u: old=0x%08x (%g) new=0x%08x (%g)\n",
                                rows, cols, r0, r1, mode, k, b_old, y_old[k], b_new, y_new[k]);
                            g_q4_short_fast = saved_fast;
                            return 3;
                        }
                    }

                    if (mode == 0u && rgi == 0u) {
                        cpu_q4_g32_gemv_ref(qs, sc, rows, cols, x, y_cpu);
                        float max_d = 0.0f;
                        for (uint32_t r = 0; r < rows; r++) {
                            float d = fabsf(y_new[r] - y_cpu[r]);
                            if (d > max_d) max_d = d;
                        }
                        if (max_d > worst_cpu_diff) worst_cpu_diff = max_d;
                        if (max_d > 0.0006f) {
                            fprintf(stderr, "Q4S CPU TOL FAIL [%ux%u]: max_diff=%.6f > 0.0006\n",
                                rows, cols, max_d);
                            g_q4_short_fast = saved_fast;
                            return 4;
                        }
                    }
                    total_cases++;
                }

                // Part 2: Direct VTCM leaf verification for all 4 target short widths
                if (cols == 256u || cols == 512u || cols == 1024u || cols == 2048u) {
                    host_fill_canary(y_old_buf, rows);
                    host_fill_canary(y_vtcm_buf, rows);
                    float *y_old = (float *)(y_old_buf + HOST_CANARY_FLOATS);
                    float *y_vtcm = (float *)(y_vtcm_buf + HOST_CANARY_FLOATS);
                    const HVX_Vector *qv_vtcm = (const HVX_Vector *)qs_vtcm;
                    const HVX_Vector *x_lo_v = (const HVX_Vector *)g_ctx.x_lo;
                    const HVX_Vector *x_hi_v = (const HVX_Vector *)g_ctx.x_hi;
                    const HVX_Vector *x_sc_v = (const HVX_Vector *)g_ctx.x_sc_hf;
                    const HVX_Vector *x_sum_v = (const HVX_Vector *)g_ctx.x_sum_x8;
                    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
                    HVX_Vector v_zero = Q6_V_vzero();

                    g_q4_short_fast = 0u;
                    if (cols == 256u) {
                        run_q4_gemv_soa_256(qs_vtcm, sc_vtcm, y_old, 0u, rows, v_tail_mask);
                        q4s_gemv_256_vtcm(qs_vtcm, sc_vtcm, y_vtcm, rows, v_tail_mask);
                    } else if (cols == 512u) {
                        for (uint32_t r = 0; r < rows; r++) {
                            HVX_Vector ws = Q6_V_vand_VV(hvx_load_unaligned(sc_vtcm + ((size_t)r << 4)), v_tail_mask);
                            HVX_Vector a = hvx_accum_tail2_first_aligned(
                                qv_vtcm + ((size_t)r << 1), ws, x_lo_v, x_hi_v, x_sum_v[0], x_sc_v[0], v_0f, v_zero
                            );
                            y_old[r] = hvx_reduce_qf32_scalar(a);
                        }
                        q4s_gemv_512_vtcm(qs_vtcm, sc_vtcm, y_vtcm, rows, v_tail_mask);
                    } else if (cols == 1024u) {
                        for (uint32_t r = 0; r < rows; r++) {
                            HVX_Vector ws = Q6_V_vand_VV(hvx_load_unaligned(sc_vtcm + ((size_t)r << 5)), v_tail_mask);
                            HVX_Vector a = hvx_accum_tail4_aligned(
                                v_zero, qv_vtcm + ((size_t)r << 2), ws, x_lo_v, x_hi_v, x_sum_v[0], x_sc_v[0], v_0f, v_zero
                            );
                            y_old[r] = hvx_reduce_qf32_scalar(a);
                        }
                        q4s_gemv_1024_vtcm(qs_vtcm, sc_vtcm, y_vtcm, rows, v_tail_mask);
                    } else {
                        run_q4_gemv_soa_2048(qs_vtcm, sc_vtcm, y_old, 0u, rows);
                        q4s_gemv_2048_vtcm(qs_vtcm, sc_vtcm, y_vtcm, rows);
                    }
                    g_q4_short_fast = 1u;

                    if (host_check_canary(y_vtcm_buf, rows, "q4s_vtcm") != 0) {
                        g_q4_short_fast = saved_fast;
                        return 5;
                    }
                    for (uint32_t r = 0; r < rows; r++) {
                        uint32_t b_old = y_old_buf[HOST_CANARY_FLOATS + r];
                        uint32_t b_new = y_vtcm_buf[HOST_CANARY_FLOATS + r];
                        if (b_old != b_new) {
                            fprintf(stderr, "Q4S VTCM BIT MISMATCH [%ux%u] mode=%u r=%u: old=0x%08x (%g) new=0x%08x (%g)\n",
                                rows, cols, mode, r, b_old, y_old[r], b_new, y_vtcm[r]);
                            g_q4_short_fast = saved_fast;
                            return 6;
                        }
                    }
                    total_cases++;
                }
            }

            free(y_old_buf); free(y_new_buf); free(y_vtcm_buf); free(y_cpu);
            free(qs_vtcm); free(sc_vtcm);
            host_free_guarded_blob(g_mat);
        }
        free(x);
    }

    // Part 3: Exact production target shapes with 4-thread slice simulation + PROT_NONE guard page!
    const struct { uint32_t rows; uint32_t cols; } prod_shapes[] = {
        { 2048u, 512u },  // shared-expert down
        { 8192u, 256u },  // hc_up
        { 512u, 2048u },  // shared-expert gate/up + attn k/v
        { 2048u, 1024u }, // tail4 n_blk64=0
    };
    for (size_t si = 0; si < sizeof(prod_shapes) / sizeof(prod_shapes[0]); si++) {
        uint32_t rows = prod_shapes[si].rows;
        uint32_t cols = prod_shapes[si].cols;
        size_t q_bytes = (size_t)rows * (cols >> 1);
        size_t sc_bytes = (size_t)rows * ((cols >> 5) << 1);
        host_guard_buf_t g_mat = host_alloc_guarded_blob(q_bytes + sc_bytes);
        uint8_t *qs = g_mat.ptr;
        uint16_t *sc = (uint16_t *)(g_mat.ptr + q_bytes);
        float *x = (float *)xaligned_alloc(128, (size_t)cols * sizeof(float));
        host_fill_q4_matrix_mode(qs, sc, rows, cols, 0u, 777u + (uint32_t)si);
        host_fill_act_mode(x, cols, 0u, 888u + (uint32_t)si);
        host_quantize_act_q4_single(x, cols);

        uint32_t *y_old_buf = (uint32_t *)malloc((rows + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
        uint32_t *y_new_buf = (uint32_t *)malloc((rows + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
        float *y_cpu = (float *)malloc((size_t)rows * sizeof(float));
        host_fill_canary(y_old_buf, rows);
        host_fill_canary(y_new_buf, rows);
        float *y_old = (float *)(y_old_buf + HOST_CANARY_FLOATS);
        float *y_new = (float *)(y_new_buf + HOST_CANARY_FLOATS);

        uint32_t chunk = (rows + 3u) / 4u;
        for (uint32_t tid = 0u; tid < 4u; tid++) {
            uint32_t r0 = tid * chunk;
            uint32_t r1 = r0 + chunk;
            if (r0 >= rows) break;
            if (r1 > rows) r1 = rows;
            g_q4_short_fast = 0u;
            run_q4_gemv_range_core(qs, sc, y_old, rows, r0, r1, cols, sc_pad64);
            g_q4_short_fast = 1u;
            run_q4_gemv_range_core(qs, sc, y_new, rows, r0, r1, cols, sc_pad64);
        }
        if (host_check_canary(y_old_buf, rows, "q4s_prod_old") != 0 ||
            host_check_canary(y_new_buf, rows, "q4s_prod_new") != 0) {
            g_q4_short_fast = saved_fast;
            return 7;
        }
        for (uint32_t r = 0; r < rows; r++) {
            uint32_t b_old = y_old_buf[HOST_CANARY_FLOATS + r];
            uint32_t b_new = y_new_buf[HOST_CANARY_FLOATS + r];
            if (b_old != b_new) {
                fprintf(stderr, "Q4S PROD BIT MISMATCH [%ux%u] r=%u: old=0x%08x new=0x%08x\n",
                    rows, cols, r, b_old, b_new);
                g_q4_short_fast = saved_fast;
                return 8;
            }
        }
        cpu_q4_g32_gemv_ref(qs, sc, rows, cols, x, y_cpu);
        float max_d = 0.0f;
        for (uint32_t r = 0; r < rows; r++) {
            float d = fabsf(y_new[r] - y_cpu[r]);
            if (d > max_d) max_d = d;
        }
        if (max_d > worst_cpu_diff) worst_cpu_diff = max_d;
        if (max_d > 0.0006f) {
            fprintf(stderr, "Q4S PROD CPU TOL FAIL [%ux%u]: max_diff=%.6f > 0.0006\n", rows, cols, max_d);
            g_q4_short_fast = saved_fast;
            return 9;
        }
        total_cases++;
        free(y_old_buf); free(y_new_buf); free(y_cpu); free(x);
        host_free_guarded_blob(g_mat);
    }

    free(g_ctx.x_lo);
    free(g_ctx.x_hi);
    free(g_ctx.x_sc_hf);
    free(g_ctx.x_sum_x8);
    g_q4_short_fast = saved_fast;

    printf("Q4_SHORT_SELF_TEST PASS: %u cases (0-BIT EXACT vs legacy l2fetch & VTCM + PROT_NONE guards + canaries | worst_cpu_diff=%.6f)\n",
        total_cases, worst_cpu_diff);
    return 0;
}

static int run_q4_stripe_self_test(void) {
    uint32_t saved_fast = g_q4_short_fast;
    g_ctx.x_lo         = (int8_t *)xaligned_alloc(128, 16384u);
    g_ctx.x_hi         = (int8_t *)xaligned_alloc(128, 16384u);
    g_ctx.x_sc_hf      = (uint16_t *)xaligned_alloc(128, HOST_MAX_Q3_GROUPS * 2u);
    g_ctx.x_sum_x8     = (int32_t *)xaligned_alloc(128, HOST_MAX_Q3_GROUPS * 4u);
    g_ctx.xb_lohi_vtcm = (int8_t *)xaligned_alloc(128, (size_t)HOST_MAX_PREFILL_B * XB_LOHI_STRIDE_BYTES);

    uint64_t __attribute__((aligned(128))) sc_pad64[16];
    uint32_t total_checks = 0u;
    uint64_t total_values = 0ULL;

    // 1. Unit test q4_stripe_rearrange_weights (in-place vs out-of-place & exact layout)
    {
        const uint32_t u_cols[] = { 256u, 512u, 1024u, 1536u, 2048u, 2560u, 4096u };
        for (size_t ci = 0; ci < sizeof(u_cols) / sizeof(u_cols[0]); ci++) {
            uint32_t cols = u_cols[ci];
            uint32_t rows = 5u;
            size_t q_stride = (size_t)(cols >> 1);
            size_t q_bytes = (size_t)rows * q_stride;
            uint8_t *src = (uint8_t *)xaligned_alloc(128, q_bytes);
            uint8_t *out_oop = (uint8_t *)xaligned_alloc(128, q_bytes);
            uint8_t *out_ip  = (uint8_t *)xaligned_alloc(128, q_bytes);
            for (size_t i = 0; i < q_bytes; i++) {
                src[i] = (uint8_t)(((i * 73u + ci * 19u + 7u) ^ (i >> 3)) & 0xFFu);
            }
            memcpy(out_ip, src, q_bytes);
            q4_stripe_rearrange_weights(out_oop, src, rows, cols);
            q4_stripe_rearrange_weights(out_ip, out_ip, rows, cols);
            if (memcmp(out_oop, out_ip, q_bytes) != 0) {
                fprintf(stderr, "Q4_STRIPE rearrange in-place != out-of-place for cols=%u\n", cols);
                return 1;
            }
            // Spot-check word mapping for block 0 and tail2
            uint32_t n_hvx = cols >> 8;
            uint32_t n_blk32 = n_hvx >> 2;
            for (uint32_t r = 0u; r < rows; r++) {
                const uint32_t *su = (const uint32_t *)(src + (size_t)r * q_stride);
                const uint32_t *du = (const uint32_t *)(out_oop + (size_t)r * q_stride);
                for (uint32_t b = 0u; b < n_blk32; b++) {
                    for (uint32_t g = 0u; g < 32u; g++) {
                        for (uint32_t w = 0u; w < 4u; w++) {
                            if (du[b * 128u + w * 32u + g] != su[b * 128u + g * 4u + w]) {
                                fprintf(stderr, "Q4_STRIPE rearrange blk32 mismatch cols=%u r=%u b=%u g=%u w=%u\n", cols, r, b, g, w);
                                return 2;
                            }
                        }
                    }
                }
                if ((n_hvx & 2u) != 0u) {
                    size_t off_u = (size_t)n_blk32 * 128u;
                    for (uint32_t g = 0u; g < 16u; g++) {
                        for (uint32_t w = 0u; w < 4u; w++) {
                            if (du[off_u + w * 16u + g] != su[off_u + g * 4u + w]) {
                                fprintf(stderr, "Q4_STRIPE rearrange tail2 mismatch cols=%u r=%u g=%u w=%u\n", cols, r, g, w);
                                return 3;
                            }
                        }
                    }
                }
            }
            free(src); free(out_oop); free(out_ip);
        }
    }

    // 2. Bit-exact kernel checks vs legacy B=1 across target shapes, odd rows, extreme inputs,
    //    4-thread unaligned slices, VTCM-style 64-row tiles, PROT_NONE guard pages, and canaries.
    typedef struct {
        uint32_t rows;
        uint32_t cols;
        uint32_t n_modes;
        uint32_t test_4thr;
    } stripe_case_t;

    const stripe_case_t cases[] = {
        // Primary gate shapes (full sizes!)
        { 10240u, 2560u, 2u, 1u },
        {  6144u, 2048u, 2u, 1u },
        // Odd & boundary row counts on cols=2560 and cols=2048 (all 4 extreme/random modes!)
        {     1u, 2560u, 4u, 1u },
        {     2u, 2560u, 4u, 1u },
        {     5u, 2560u, 4u, 1u },
        {    17u, 2560u, 4u, 1u },
        {    31u, 2560u, 4u, 1u },
        {    32u, 2560u, 4u, 1u },
        {    33u, 2560u, 4u, 1u },
        {    63u, 2560u, 4u, 1u },
        {    64u, 2560u, 4u, 1u },
        {    65u, 2560u, 4u, 1u },
        {    97u, 2560u, 4u, 1u },
        {     1u, 2048u, 4u, 1u },
        {     2u, 2048u, 4u, 1u },
        {    17u, 2048u, 4u, 1u },
        {    31u, 2048u, 4u, 1u },
        {    32u, 2048u, 4u, 1u },
        {    33u, 2048u, 4u, 1u },
        {    63u, 2048u, 4u, 1u },
        {    64u, 2048u, 4u, 1u },
        {    65u, 2048u, 4u, 1u },
        {    97u, 2048u, 4u, 1u },
        // Dedicated cols == 1536 (Gemma 4 E2B)
        {     1u, 1536u, 4u, 1u },
        {    17u, 1536u, 4u, 1u },
        {    32u, 1536u, 4u, 1u },
        {    33u, 1536u, 4u, 1u },
        {    64u, 1536u, 4u, 1u },
        {    65u, 1536u, 4u, 1u },
        {    97u, 1536u, 4u, 1u },
        // Dedicated wide sb64 (+ optional rem32 for 9216) down-proj & o_proj widths
        {    17u, 4096u, 2u, 1u },
        {    48u, 4096u, 2u, 1u },
        {    65u, 4096u, 2u, 1u },
        {    17u, 6144u, 2u, 1u },
        {    33u, 6144u, 2u, 1u },
        {    17u, 9216u, 2u, 1u },
        {    20u, 9216u, 2u, 1u },
        {    33u, 9216u, 2u, 1u },
        {    18u, 10240u, 2u, 1u },
        {    33u, 10240u, 2u, 1u },
        {    16u, 12288u, 2u, 1u },
        {    33u, 12288u, 2u, 1u },
        // Extensibility widths via generic striped fallback
        {    17u,  256u, 2u, 1u },
        {    33u,  512u, 2u, 1u },
        {    33u, 1024u, 2u, 1u },
    };

    const uint32_t max_b = 8u;
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        uint32_t rows = cases[ci].rows;
        uint32_t cols = cases[ci].cols;
        uint32_t n_modes = cases[ci].n_modes;
        size_t q_stride = (size_t)(cols >> 1);
        uint32_t n_groups = cols >> 5;
        size_t sc_row_bytes = (size_t)n_groups * 2u;
        size_t q_bytes = (size_t)rows * q_stride;
        size_t sc_bytes = (size_t)rows * sc_row_bytes;

        // Separate PROT_NONE-guarded allocations for BOTH qs and sc (catches any 1B over-read!)
        host_guard_buf_t g_qs_leg = host_alloc_guarded_blob(q_bytes);
        host_guard_buf_t g_sc     = host_alloc_guarded_blob(sc_bytes);
        host_guard_buf_t g_qs_str = host_alloc_guarded_blob(q_bytes);
        uint8_t  *qs_leg = g_qs_leg.ptr;
        uint16_t *sc_all = (uint16_t *)g_sc.ptr;
        uint8_t  *qs_str = g_qs_str.ptr;

        float *x_all = (float *)xaligned_alloc(128, (size_t)max_b * cols * sizeof(float));
        float *y_ref = (float *)malloc((size_t)max_b * rows * sizeof(float));
        uint32_t *y_out_buf = (uint32_t *)malloc(((size_t)max_b * rows + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));

        for (uint32_t mode = 0u; mode < n_modes; mode++) {
            uint32_t seed = 101u * (uint32_t)ci + 17u * mode + 3u;
            if (mode == 0u) {
                // Random weights & activations
                host_fill_q4_matrix_mode(qs_leg, sc_all, rows, cols, 0u, seed);
                for (uint32_t t = 0u; t < max_b; t++) {
                    host_fill_act_mode(x_all + (size_t)t * cols, cols, 0u, seed + 13u * t + 1u);
                }
            } else if (mode == 1u) {
                // Extreme: nibbles 0, x = +127 (all positive saturation), large & small scales
                memset(qs_leg, 0x00, q_bytes);
                for (size_t i = 0; i < (size_t)rows * n_groups; i++) {
                    float s = ((i & 3u) == 0u) ? 0.0f : ((((i + seed) & 1u) ? 1.0f : -1.0f) * (0.01f * (float)((i % 7u) + 1u)));
                    sc_all[i] = f32_to_f16_bits(s);
                }
                for (uint32_t t = 0u; t < max_b; t++) {
                    for (uint32_t c = 0u; c < cols; c++) {
                        x_all[(size_t)t * cols + c] = 127.0f * (float)(t + 1u);
                    }
                }
            } else if (mode == 2u) {
                // Extreme: nibbles 15, x = -127 (all negative saturation), mixed + zero scales
                memset(qs_leg, 0xFF, q_bytes);
                for (size_t i = 0; i < (size_t)rows * n_groups; i++) {
                    float s = ((i % 5u) == 0u) ? 0.0f : (((i & 1u) ? -0.25f : 0.125f));
                    sc_all[i] = f32_to_f16_bits(s);
                }
                for (uint32_t t = 0u; t < max_b; t++) {
                    for (uint32_t c = 0u; c < cols; c++) {
                        x_all[(size_t)t * cols + c] = -127.0f * (float)(t + 1u);
                    }
                }
            } else {
                // Extreme alternating: nibbles 0/15, x = +-127 alternating, some zero activation groups & zero scales
                for (size_t i = 0; i < q_bytes; i++) {
                    qs_leg[i] = ((i ^ (i >> 4) ^ seed) & 1u) ? 0x0Fu : 0xF0u;
                }
                for (size_t i = 0; i < (size_t)rows * n_groups; i++) {
                    float s = ((i % 11u) == 0u) ? 0.0f : (((i & 2u) ? 0.5f : -0.375f));
                    sc_all[i] = f32_to_f16_bits(s);
                }
                for (uint32_t t = 0u; t < max_b; t++) {
                    for (uint32_t c = 0u; c < cols; c++) {
                        uint32_t g = c >> 5;
                        if (((g + t) % 7u) == 0u) {
                            x_all[(size_t)t * cols + c] = 0.0f;
                        } else {
                            x_all[(size_t)t * cols + c] = (((c + t) & 1u) ? 127.0f : -127.0f);
                        }
                    }
                }
            }

            q4_stripe_rearrange_weights(qs_str, qs_leg, rows, cols);

            // Poison xb_lohi_vtcm with canary byte 0xA5 before filling each token
            memset(g_ctx.xb_lohi_vtcm, 0xA5, (size_t)max_b * XB_LOHI_STRIDE_BYTES);
            uint32_t pad_g = (n_groups + 63u) & ~63u;
            for (uint32_t t = 0u; t < max_b; t++) {
                host_quantize_act_q4_single(x_all + (size_t)t * cols, cols);
                // Legacy B=1 reference (g_q4_short_fast = 0)
                g_q4_short_fast = 0u;
                run_q4_gemv_range_core(qs_leg, sc_all, y_ref + (size_t)t * rows, rows, 0u, rows, cols, sc_pad64);
                // Copy exact scales/sums & transpose activations into striped xb_lohi_vtcm
                memcpy(g_xb_sc[t], g_ctx.x_sc_hf, (size_t)pad_g * sizeof(uint16_t));
                memcpy(g_xb_sum[t], g_ctx.x_sum_x8, (size_t)pad_g * sizeof(int32_t));
                HVX_Vector *vout = (HVX_Vector *)(g_ctx.xb_lohi_vtcm + (size_t)t * XB_LOHI_STRIDE_BYTES);
                q4st_transpose_token_from_lohi(vout, (const HVX_Vector *)g_ctx.x_lo, (const HVX_Vector *)g_ctx.x_hi, cols);
            }

            // Test batches B = 1, 2, 3, 4 (plus B = 5, 8 prefill loop on key widths)
            const uint32_t q4_batches[] = { 1u, 2u, 3u, 4u, 5u, 8u };
            for (size_t bi = 0; bi < sizeof(q4_batches) / sizeof(q4_batches[0]); bi++) {
                uint32_t batch = q4_batches[bi];
                if (batch > 4u && (rows > 65u || (cols != 2560u && cols != 2048u && cols != 1536u && cols != 4096u && cols != 9216u))) {
                    continue;
                }
                size_t n_out = (size_t)batch * rows;
                // (a) Full-range guarded DDR call
                host_fill_canary(y_out_buf, n_out);
                float *y_out = (float *)(y_out_buf + HOST_CANARY_FLOATS);
                run_q4_stripe_gemm_batch_range_core(
                    qs_str, sc_all,
                    (const uint8_t *)g_ctx.xb_lohi_vtcm, XB_LOHI_STRIDE_BYTES,
                    g_xb_sc, g_xb_sum,
                    y_out, rows, 0u, rows, cols, batch, &g_host_q4st_scratch
                );
                char lbl[128];
                snprintf(lbl, sizeof(lbl), "Q4_STRIPE_FULL [%ux%u] m=%u B=%u", rows, cols, mode, batch);
                if (host_check_canary(y_out_buf, n_out, lbl) != 0) {
                    g_q4_short_fast = saved_fast;
                    return 10;
                }
                for (size_t i = 0; i < n_out; i++) {
                    uint32_t b_ref, b_got;
                    memcpy(&b_ref, &y_ref[i], 4u);
                    memcpy(&b_got, &y_out[i], 4u);
                    if (b_ref != b_got) {
                        fprintf(stderr, "%s BIT MISMATCH idx=%zu (t=%zu r=%zu): ref=%.8g (0x%08x) got=%.8g (0x%08x)\n",
                            lbl, i, i / rows, i % rows, y_ref[i], b_ref, y_out[i], b_got);
                        g_q4_short_fast = saved_fast;
                        return 11;
                    }
                }
                total_checks++;
                total_values += (uint64_t)n_out;

                // (b) 4-thread slice + 64-row VTCM tile simulation (exercises unaligned r0 & UDMA tiles!)
                if (cases[ci].test_4thr) {
                    host_fill_canary(y_out_buf, n_out);
                    uint32_t nt = 4u;
                    uint32_t chunk = (rows + nt - 1u) / nt;
                    for (uint32_t tid = 0u; tid < nt; tid++) {
                        uint32_t r0 = tid * chunk;
                        uint32_t r1 = r0 + chunk;
                        if (r0 >= rows) continue;
                        if (r1 > rows) r1 = rows;
                        // Alternate: mode even -> direct DDR unaligned slice; mode odd -> 64-row VTCM tile copy
                        if ((mode & 1u) == 0u) {
                            run_q4_stripe_gemm_batch_range_core(
                                qs_str, sc_all,
                                (const uint8_t *)g_ctx.xb_lohi_vtcm, XB_LOHI_STRIDE_BYTES,
                                g_xb_sc, g_xb_sum,
                                y_out, rows, r0, r1, cols, batch, &g_host_q4st_scratch
                            );
                        } else {
                            uint32_t r_cur = r0;
                            while (r_cur < r1) {
                                uint32_t take = (r1 - r_cur) < 64u ? (r1 - r_cur) : 64u;
                                host_guard_buf_t g_tq = host_alloc_guarded_blob((size_t)take * q_stride);
                                host_guard_buf_t g_ts = host_alloc_guarded_blob((size_t)take * sc_row_bytes);
                                memcpy(g_tq.ptr, qs_str + (size_t)r_cur * q_stride, (size_t)take * q_stride);
                                memcpy(g_ts.ptr, sc_all + (size_t)r_cur * n_groups, (size_t)take * sc_row_bytes);
                                run_q4_stripe_gemm_batch_range_core(
                                    g_tq.ptr, (const uint16_t *)g_ts.ptr,
                                    (const uint8_t *)g_ctx.xb_lohi_vtcm, XB_LOHI_STRIDE_BYTES,
                                    g_xb_sc, g_xb_sum,
                                    y_out + r_cur, rows, 0u, take, cols, batch, &g_host_q4st_scratch
                                );
                                host_free_guarded_blob(g_tq);
                                host_free_guarded_blob(g_ts);
                                r_cur += take;
                            }
                        }
                    }
                    snprintf(lbl, sizeof(lbl), "Q4_STRIPE_4THR [%ux%u] m=%u B=%u", rows, cols, mode, batch);
                    if (host_check_canary(y_out_buf, n_out, lbl) != 0) {
                        g_q4_short_fast = saved_fast;
                        return 12;
                    }
                    for (size_t i = 0; i < n_out; i++) {
                        uint32_t b_ref, b_got;
                        memcpy(&b_ref, &y_ref[i], 4u);
                        memcpy(&b_got, &y_out[i], 4u);
                        if (b_ref != b_got) {
                            fprintf(stderr, "%s BIT MISMATCH idx=%zu (t=%zu r=%zu): ref=%.8g (0x%08x) got=%.8g (0x%08x)\n",
                                lbl, i, i / rows, i % rows, y_ref[i], b_ref, y_out[i], b_got);
                            g_q4_short_fast = saved_fast;
                            return 13;
                        }
                    }
                    total_checks++;
                    total_values += (uint64_t)n_out;
                }
            }

            // Verify activation VTCM padding canaries were never overwritten
            size_t used_act_bytes = (size_t)(cols >> 8) * 256u;
            for (uint32_t t = 0u; t < max_b; t++) {
                const uint8_t *tok_buf = (const uint8_t *)(g_ctx.xb_lohi_vtcm + (size_t)t * XB_LOHI_STRIDE_BYTES);
                for (size_t b = used_act_bytes; b < XB_LOHI_STRIDE_BYTES; b++) {
                    if (tok_buf[b] != 0xA5u) {
                        fprintf(stderr, "Q4_STRIPE ACT CANARY CORRUPT [%ux%u] t=%u byte=%zu: 0x%02x\n",
                            rows, cols, t, b, tok_buf[b]);
                        g_q4_short_fast = saved_fast;
                        return 14;
                    }
                }
            }
        }

        host_free_guarded_blob(g_qs_leg);
        host_free_guarded_blob(g_sc);
        host_free_guarded_blob(g_qs_str);
        free(x_all);
        free(y_ref);
        free(y_out_buf);
    }

    g_q4_short_fast = saved_fast;
    free(g_ctx.x_lo);
    free(g_ctx.x_hi);
    free(g_ctx.x_sc_hf);
    free(g_ctx.x_sum_x8);
    free(g_ctx.xb_lohi_vtcm);
    printf("PASS: q4_stripe_hvx self-test (%u checks, %llu outputs verified, 0 differing bits, PROT_NONE & canaries clean)\n",
        total_checks, (unsigned long long)total_values);
    return 0;
}

static uint64_t q3st_rng_next(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static int run_q3_stripe_self_test(void) {
    uint64_t rng = 0x51a3f29c84d7e013ULL;
    uint32_t total_checks = 0u;
    uint64_t total_values = 0u;

    // 1. Unit test q3_stripe_rearrange_weights (in-place vs out-of-place & exact layout)
    {
        const uint32_t test_cols[] = { 512u, 1024u, 1536u, 2048u, 2560u, 4096u, 6144u, 9216u, 10240u };
        for (size_t ci = 0; ci < sizeof(test_cols) / sizeof(test_cols[0]); ci++) {
            uint32_t cols = test_cols[ci];
            uint32_t rows = 5u;
            size_t lo_s = (size_t)(cols >> 2), hi_s = (size_t)(cols >> 3);
            uint8_t *src_lo = (uint8_t *)xaligned_alloc(128, rows * lo_s);
            uint8_t *src_hi = (uint8_t *)xaligned_alloc(128, rows * hi_s);
            uint8_t *oop_lo = (uint8_t *)xaligned_alloc(128, rows * lo_s);
            uint8_t *oop_hi = (uint8_t *)xaligned_alloc(128, rows * hi_s);
            uint8_t *ip_lo  = (uint8_t *)xaligned_alloc(128, rows * lo_s);
            uint8_t *ip_hi  = (uint8_t *)xaligned_alloc(128, rows * hi_s);
            for (size_t i = 0; i < rows * lo_s; i++) src_lo[i] = (uint8_t)q3st_rng_next(&rng);
            for (size_t i = 0; i < rows * hi_s; i++) src_hi[i] = (uint8_t)q3st_rng_next(&rng);
            memcpy(ip_lo, src_lo, rows * lo_s);
            memcpy(ip_hi, src_hi, rows * hi_s);
            q3_stripe_rearrange_weights(oop_lo, oop_hi, src_lo, src_hi, rows, cols);
            q3_stripe_rearrange_weights(ip_lo, ip_hi, ip_lo, ip_hi, rows, cols);
            if (memcmp(oop_lo, ip_lo, rows * lo_s) != 0 || memcmp(oop_hi, ip_hi, rows * hi_s) != 0) {
                fprintf(stderr, "Q3_STRIPE REARRANGE IN-PLACE MISMATCH cols=%u\n", cols);
                return 1;
            }
            uint32_t n_g16 = cols >> 9, n_blk32 = n_g16 >> 1;
            for (uint32_t r = 0u; r < rows; r++) {
                const uint32_t *sl = (const uint32_t *)(src_lo + r * lo_s);
                const uint32_t *dl = (const uint32_t *)(oop_lo + r * lo_s);
                const uint16_t *sh = (const uint16_t *)(src_hi + r * hi_s);
                const uint16_t *dh = (const uint16_t *)(oop_hi + r * hi_s);
                for (uint32_t b = 0u; b < n_blk32; b++) {
                    for (uint32_t g = 0u; g < 32u; g++) {
                        for (uint32_t w = 0u; w < 2u; w++) {
                            if (dl[b * 64u + w * 32u + g] != sl[b * 64u + g * 2u + w]
                                || dh[b * 64u + w * 32u + g] != sh[b * 64u + g * 2u + w]) {
                                fprintf(stderr, "Q3_STRIPE LAYOUT MISMATCH cols=%u r=%u b=%u g=%u w=%u\n", cols, r, b, g, w);
                                return 2;
                            }
                        }
                    }
                }
                if (n_g16 & 1u) {
                    for (uint32_t g = 0u; g < 16u; g++) {
                        for (uint32_t w = 0u; w < 2u; w++) {
                            if (dl[n_blk32 * 64u + w * 16u + g] != sl[n_blk32 * 64u + g * 2u + w]
                                || dh[n_blk32 * 64u + w * 16u + g] != sh[n_blk32 * 64u + g * 2u + w]) {
                                fprintf(stderr, "Q3_STRIPE TAIL16 MISMATCH cols=%u r=%u g=%u w=%u\n", cols, r, g, w);
                                return 3;
                            }
                        }
                    }
                }
            }
            free(src_lo); free(src_hi); free(oop_lo); free(oop_hi); free(ip_lo); free(ip_hi);
            total_checks++;
        }
    }

    // 2. Allocate Q3 host context buffers (matching production layout)
    for (int q = 0; q < 4; q++) g_ctx.x_q3[q] = (int8_t *)xaligned_alloc(128, 32u * 128u);
    g_ctx.x_q3_sc_hf  = (uint16_t *)xaligned_alloc(128, HOST_MAX_Q3_GROUPS * sizeof(uint16_t));
    g_ctx.x_q3_sum_x7 = (int32_t *)xaligned_alloc(128, HOST_MAX_Q3_GROUPS * sizeof(int32_t));
    g_ctx.xb_q3_vtcm  = (int8_t *)xaligned_alloc(128, (size_t)HOST_MAX_PREFILL_B * XB_Q3_STRIDE_BYTES);
    uint8_t *xb_st_vtcm = (uint8_t *)xaligned_alloc(128, (size_t)HOST_MAX_PREFILL_B * XB_Q3_STRIDE_BYTES);
    uint64_t pad64[16] __attribute__((aligned(128)));

    // 3. Exhaustive shape + batch + mode + PROT_NONE guard-page + canary verification
    typedef struct { uint32_t rows, cols; } q3st_shape_t;
    const q3st_shape_t shapes[] = {
        {   1u, 2560u }, {  17u, 2560u }, {  32u, 2560u }, {  33u, 2560u }, {  64u, 2560u }, {  65u, 2560u }, {  97u, 2560u }, { 128u, 2560u },
        {   1u, 2048u }, {  17u, 2048u }, {  32u, 2048u }, {  33u, 2048u }, {  64u, 2048u }, {  65u, 2048u }, {  97u, 2048u }, { 128u, 2048u },
        {   1u, 1536u }, {  17u, 1536u }, {  32u, 1536u }, {  33u, 1536u }, {  64u, 1536u }, {  65u, 1536u }, {  97u, 1536u }, { 128u, 1536u },
        {  17u,  512u }, {  65u,  512u },
        {  17u, 1024u }, {  65u, 1024u },
        {  17u, 3072u }, {  48u, 4096u }, {  65u, 4096u },
        {  33u, 6144u }, {  40u, 6144u },
        {  17u, 9216u }, {  28u, 9216u }, {  33u, 9216u },
        {  24u, 10240u }, {  33u, 10240u },
        {  20u, 12288u }, {  33u, 12288u },
    };
    const uint32_t batches[] = { 1u, 2u, 3u, 4u, 5u, 7u, 8u };

    for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); si++) {
        uint32_t rows = shapes[si].rows;
        uint32_t cols = shapes[si].cols;
        uint32_t lo_s = cols >> 2, hi_s = cols >> 3, n_g = cols >> 5;
        size_t lo_bytes = (size_t)rows * lo_s;
        size_t hi_bytes = (size_t)rows * hi_s;
        size_t sc_bytes = (size_t)rows * n_g * sizeof(uint16_t);

        host_guard_buf_t g_lo_leg = host_alloc_guarded_blob(lo_bytes);
        host_guard_buf_t g_hi_leg = host_alloc_guarded_blob(hi_bytes);
        host_guard_buf_t g_sc     = host_alloc_guarded_blob(sc_bytes);
        host_guard_buf_t g_lo_str = host_alloc_guarded_blob(lo_bytes);
        host_guard_buf_t g_hi_str = host_alloc_guarded_blob(hi_bytes);

        uint8_t  *lo_leg = g_lo_leg.ptr;
        uint8_t  *hi_leg = g_hi_leg.ptr;
        uint16_t *sc_w   = (uint16_t *)g_sc.ptr;
        uint8_t  *lo_str = g_lo_str.ptr;
        uint8_t  *hi_str = g_hi_str.ptr;

        uint32_t max_b = 8u;
        float *x_all = (float *)xaligned_alloc(128, (size_t)max_b * cols * sizeof(float));
        float *y_ref = (float *)xaligned_alloc(128, (size_t)max_b * rows * sizeof(float));
        size_t n_out_max = (size_t)max_b * rows;
        uint32_t *y_out_buf = (uint32_t *)xaligned_alloc(128, (n_out_max + 64u) * sizeof(uint32_t));
        float *y_out = (float *)(y_out_buf + 32u);

        uint32_t n_patterns = (rows <= 65u && (cols == 2560u || cols == 2048u || cols == 1536u)) ? 2u : 1u;
        for (uint32_t pat = 0u; pat < n_patterns; pat++) {
            if (pat == 0u) {
                for (size_t i = 0; i < lo_bytes; i++) lo_leg[i] = (uint8_t)q3st_rng_next(&rng);
                for (size_t i = 0; i < hi_bytes; i++) hi_leg[i] = (uint8_t)q3st_rng_next(&rng);
                for (size_t i = 0; i < (size_t)rows * n_g; i++) {
                    float s = (((float)(q3st_rng_next(&rng) % 2001u) / 1000.0f) - 1.0f) * 0.25f;
                    sc_w[i] = f32_to_f16_bits(s);
                }
                for (size_t i = 0; i < (size_t)max_b * cols; i++) {
                    x_all[i] = (((float)(q3st_rng_next(&rng) % 4001u) / 2000.0f) - 1.0f) * 3.5f;
                }
            } else {
                // Extreme pattern: alternating 0x00 / 0xFF weights, 0 / large scales, +/- extreme activations
                for (size_t i = 0; i < lo_bytes; i++) lo_leg[i] = (i & 1u) ? 0xFFu : 0x00u;
                for (size_t i = 0; i < hi_bytes; i++) hi_leg[i] = (i & 2u) ? 0xFFu : 0x00u;
                for (size_t i = 0; i < (size_t)rows * n_g; i++) {
                    sc_w[i] = ((i % 7u) == 0u) ? 0u : f32_to_f16_bits(((i & 1u) ? -1.5f : 1.5f));
                }
                for (size_t i = 0; i < (size_t)max_b * cols; i++) {
                    x_all[i] = ((i % 11u) == 0u) ? 0.0f : ((i & 1u) ? 127.0f : -127.0f);
                }
            }

            q3_stripe_rearrange_weights(lo_str, hi_str, lo_leg, hi_leg, rows, cols);

            // Compute legacy B=1 reference for every token
            for (uint32_t t = 0u; t < max_b; t++) {
                host_quantize_act_q3_single(x_all + (size_t)t * cols, cols);
                host_run_q3_gemv_ddr(lo_leg, hi_leg, sc_w, y_ref + (size_t)t * rows, rows, cols, pad64);
            }

            // Quantize batched Q3 activations + transpose into striped xb_st_vtcm with 0xA5 canaries
            memset(g_ctx.xb_q3_vtcm, 0xA5, (size_t)max_b * XB_Q3_STRIDE_BYTES);
            memset(xb_st_vtcm,       0xA5, (size_t)max_b * XB_Q3_STRIDE_BYTES);
            host_quantize_act_q3_batch(x_all, max_b, cols);
            for (uint32_t t = 0u; t < max_b; t++) {
                q3st_transpose_token_from_q3(
                    (const uint8_t *)(g_ctx.xb_q3_vtcm + (size_t)t * XB_Q3_STRIDE_BYTES),
                    xb_st_vtcm + (size_t)t * XB_Q3_STRIDE_BYTES,
                    cols
                );
            }
            // Also verify in-place transpose equivalence on token 0
            {
                uint8_t *ip_chk = (uint8_t *)xaligned_alloc(128, XB_Q3_STRIDE_BYTES);
                memcpy(ip_chk, g_ctx.xb_q3_vtcm, XB_Q3_STRIDE_BYTES);
                q3st_transpose_token_from_q3(ip_chk, ip_chk, cols);
                size_t used_b = (size_t)(cols >> 9) * 512u;
                if (memcmp(ip_chk, xb_st_vtcm, used_b) != 0) {
                    fprintf(stderr, "Q3_STRIPE ACT IN-PLACE TRANSPOSE MISMATCH cols=%u\n", cols);
                    return 4;
                }
                free(ip_chk);
            }

            for (size_t bi = 0; bi < sizeof(batches) / sizeof(batches[0]); bi++) {
                uint32_t batch = batches[bi];
                if (cols >= 4096u && batch > 4u) continue;
                size_t n_out = (size_t)batch * rows;

                // Mode 0: full range [0, rows)
                // Mode 1: 4-thread unaligned slices (chunk = (rows+3)/4)
                // Mode 2: 64-row VTCM tile loop
                for (uint32_t mode = 0u; mode < 3u; mode++) {
                    for (uint32_t c = 0u; c < 32u; c++) {
                        y_out_buf[c] = 0xDEADBEEFu;
                        y_out_buf[32u + n_out + c] = 0xDEADBEEFu;
                    }
                    memset(y_out, 0xCC, n_out * sizeof(float));

                    if (mode == 0u) {
                        run_q3_stripe_gemm_batch_range_core(
                            lo_str, hi_str, sc_w, xb_st_vtcm, XB_Q3_STRIDE_BYTES,
                            g_xb_q3_sc, g_xb_q3_sum_x7, &g_host_q3st_scratch,
                            y_out, rows, 0u, rows, cols, batch
                        );
                    } else if (mode == 1u) {
                        uint32_t chunk = (rows + 3u) / 4u;
                        for (uint32_t tid = 0u; tid < 4u; tid++) {
                            uint32_t r0 = tid * chunk;
                            uint32_t r1 = r0 + chunk;
                            if (r0 >= rows) continue;
                            if (r1 > rows) r1 = rows;
                            run_q3_stripe_gemm_batch_range_core(
                                lo_str, hi_str, sc_w, xb_st_vtcm, XB_Q3_STRIDE_BYTES,
                                g_xb_q3_sc, g_xb_q3_sum_x7, &g_host_q3st_scratch,
                                y_out, rows, r0, r1, cols, batch
                            );
                        }
                    } else {
                        uint32_t tile = 64u;
                        uint8_t  *t_lo = (uint8_t *)xaligned_alloc(128, (size_t)tile * lo_s);
                        uint8_t  *t_hi = (uint8_t *)xaligned_alloc(128, (size_t)tile * hi_s);
                        uint16_t *t_sc = (uint16_t *)xaligned_alloc(128, (size_t)tile * n_g * sizeof(uint16_t));
                        for (uint32_t r = 0u; r < rows; r += tile) {
                            uint32_t take = (rows - r) < tile ? (rows - r) : tile;
                            memcpy(t_lo, lo_str + (size_t)r * lo_s, (size_t)take * lo_s);
                            memcpy(t_hi, hi_str + (size_t)r * hi_s, (size_t)take * hi_s);
                            memcpy(t_sc, sc_w   + (size_t)r * n_g,  (size_t)take * n_g * sizeof(uint16_t));
                            run_q3_stripe_gemm_batch_range_core(
                                t_lo, t_hi, t_sc, xb_st_vtcm, XB_Q3_STRIDE_BYTES,
                                g_xb_q3_sc, g_xb_q3_sum_x7, &g_host_q3st_scratch,
                                y_out + r, rows, 0u, take, cols, batch
                            );
                        }
                        free(t_lo); free(t_hi); free(t_sc);
                    }

                    for (uint32_t c = 0u; c < 32u; c++) {
                        if (y_out_buf[c] != 0xDEADBEEFu || y_out_buf[32u + n_out + c] != 0xDEADBEEFu) {
                            fprintf(stderr, "Q3_STRIPE OUT CANARY CORRUPT [%ux%u] B=%u mode=%u pat=%u\n",
                                rows, cols, batch, mode, pat);
                            return 10;
                        }
                    }

                    for (uint32_t t = 0u; t < batch; t++) {
                        for (uint32_t r = 0u; r < rows; r++) {
                            uint32_t b_ref, b_got;
                            memcpy(&b_ref, &y_ref[(size_t)t * rows + r], 4);
                            memcpy(&b_got, &y_out[(size_t)t * rows + r], 4);
                            if (b_ref != b_got) {
                                fprintf(stderr,
                                    "Q3_STRIPE BIT MISMATCH [%ux%u] B=%u mode=%u pat=%u tok=%u row=%u: ref=%.8f (0x%08x) got=%.8f (0x%08x)\n",
                                    rows, cols, batch, mode, pat, t, r,
                                    y_ref[(size_t)t * rows + r], b_ref, y_out[(size_t)t * rows + r], b_got);
                                return 11;
                            }
                        }
                    }
                    total_checks++;
                    total_values += (uint64_t)n_out;
                }
            }

            size_t used_act_bytes = (size_t)(cols >> 9) * 512u;
            for (uint32_t t = 0u; t < max_b; t++) {
                const uint8_t *tok_buf = xb_st_vtcm + (size_t)t * XB_Q3_STRIDE_BYTES;
                for (size_t b = used_act_bytes; b < XB_Q3_STRIDE_BYTES; b++) {
                    if (tok_buf[b] != 0xA5u) {
                        fprintf(stderr, "Q3_STRIPE ACT CANARY CORRUPT [%ux%u] t=%u byte=%zu: 0x%02x\n",
                            rows, cols, t, b, tok_buf[b]);
                        return 12;
                    }
                }
            }
        }

        host_free_guarded_blob(g_lo_leg);
        host_free_guarded_blob(g_hi_leg);
        host_free_guarded_blob(g_sc);
        host_free_guarded_blob(g_lo_str);
        host_free_guarded_blob(g_hi_str);
        free(x_all);
        free(y_ref);
        free(y_out_buf);
    }

    for (int q = 0; q < 4; q++) free(g_ctx.x_q3[q]);
    free(g_ctx.x_q3_sc_hf);
    free(g_ctx.x_q3_sum_x7);
    free(g_ctx.xb_q3_vtcm);
    free(xb_st_vtcm);
    printf("PASS: q3_stripe_hvx self-test (%u checks, %llu outputs verified, 0 differing bits, PROT_NONE & canaries clean)\n",
        total_checks, (unsigned long long)total_values);
    return 0;
}

static void host_quantize_act_q8_single(const float *x, uint32_t cols) {
    uint32_t n_groups = cols >> 5;
    uint32_t n_g4 = n_groups >> 2;
    uint32_t pad_g = (n_groups + 63u) & ~63u;
    HVX_Vector *vq8 = (HVX_Vector *)g_ctx.x_q8;
    for (uint32_t g4 = 0u; g4 < n_g4; g4++) {
        uint32_t gb = g4 << 2;
        HVX_Vector acc_q8 = Q6_V_vzero();
        for (uint32_t k = 0u; k < 4u; k++) {
            uint32_t g = gb + k;
            HVX_Vector v = hvx_load_unaligned(x + (g << 5));
            HVX_Vector vb = host_quant_group32_q4_vec(v, &g_ctx.x_sc_hf[g], &g_ctx.x_sum_x8[g]);
            acc_q8 = Q6_V_valign_VVR(vb, acc_q8, 32);
        }
        vq8[g4] = acc_q8;
    }
    for (uint32_t g = n_groups; g < pad_g; g++) {
        g_ctx.x_sc_hf[g] = 0u;
        g_ctx.x_sum_x8[g] = 0;
    }
}

static void cpu_q8_g32_gemv_ref_from_quant(
    const int8_t *qs, const uint16_t *sc, uint32_t rows, uint32_t cols,
    const int8_t *xq, const float *xsc_f32, float *y_out, float *l1_out
) {
    uint32_t n_groups = cols >> 5;
    for (uint32_t r = 0u; r < rows; r++) {
        const int8_t *wq = qs + (size_t)r * cols;
        const uint16_t *ws = sc + (size_t)r * n_groups;
        float acc = 0.0f;
        float l1  = 0.0f;
        for (uint32_t g = 0u; g < n_groups; g++) {
            int32_t dot = 0;
            const int8_t *wg = wq + (g << 5);
            const int8_t *xg = xq + (g << 5);
            for (uint32_t j = 0u; j < 32u; j++) {
                dot += (int32_t)wg[j] * (int32_t)xg[j];
            }
            float term = (float)dot * (emu_f16_to_f32(ws[g]) * xsc_f32[g]);
            acc += term;
            l1  += fabsf(term);
        }
        y_out[r] = acc;
        if (l1_out) l1_out[r] = l1;
    }
}

static int run_q8_self_test(void) {
    g_ctx.x_q8 = (int8_t *)xaligned_alloc(128, 16384u);
    g_ctx.x_sc_hf = (uint16_t *)xaligned_alloc(128, 1024u * sizeof(uint16_t));
    g_ctx.x_sum_x8 = (int32_t *)xaligned_alloc(128, 1024u * sizeof(int32_t));
    uint64_t __attribute__((aligned(128))) sc_pad64[16];

    const uint32_t widths[] = { 256u, 512u, 1024u, 2048u, 3072u, 4096u, 5120u, 6144u };
    const uint32_t row_counts[] = { 1u, 2u, 3u, 7u, 8u, 9u, 15u, 31u, 32u, 33u, 39u, 65u };
    uint32_t total_cases = 0u;
    float worst_cpu_diff = 0.0f;

    // Part 1: Exhaustive width x odd/even row count x normal/extreme (-128/127) modes + PROT_NONE guards
    for (size_t wi = 0; wi < sizeof(widths) / sizeof(widths[0]); wi++) {
        uint32_t cols = widths[wi];
        uint32_t n_groups = cols >> 5;
        uint32_t rem_g8 = (cols >> 8) & 7u;
        HVX_Vector v_tail_mask = Q6_V_vzero();
        if (rem_g8 > 0u) {
            *(HVX_Vector *)sc_pad64 = Q6_V_vzero();
            for (uint32_t k = 0u; k < (rem_g8 << 1); k++) sc_pad64[k] = ~0ULL;
            v_tail_mask = *(const HVX_Vector *)sc_pad64;
        }

        float *x = (float *)xaligned_alloc(128, (size_t)cols * sizeof(float));
        float *xsc_f32 = (float *)malloc((size_t)n_groups * sizeof(float));

        for (size_t ri = 0; ri < sizeof(row_counts) / sizeof(row_counts[0]); ri++) {
            uint32_t rows = row_counts[ri];
            size_t qs_bytes = (size_t)rows * cols;
            size_t sc_off = (qs_bytes + 127u) & ~(size_t)127u;
            size_t sc_bytes = (size_t)rows * n_groups * sizeof(uint16_t);
            size_t mat_bytes = sc_off + sc_bytes;

            host_guard_buf_t g_mat = host_alloc_guarded_blob(mat_bytes);
            uint8_t *qs = g_mat.ptr;
            uint16_t *sc = (uint16_t *)(g_mat.ptr + sc_off);

            uint8_t *qs_vtcm = (uint8_t *)xaligned_alloc(128, (qs_bytes + 127u) & ~(size_t)127u);
            uint16_t *sc_vtcm = (uint16_t *)xaligned_alloc(128, sc_bytes + 1024u);

            uint32_t *y_ref_buf  = (uint32_t *)malloc((rows + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
            uint32_t *y_l2_buf   = (uint32_t *)malloc((rows + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
            uint32_t *y_vtcm_buf = (uint32_t *)malloc((rows + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
            float *y_cpu         = (float *)malloc((size_t)rows * sizeof(float));
            float *y_l1          = (float *)malloc((size_t)rows * sizeof(float));

            // mode 0 = normal random, mode 1 = extreme -128 weights x -128/+127 acts, mode 2 = alternating -128/+127
            for (uint32_t mode = 0u; mode < 3u; mode++) {
                uint64_t rng = 0x9E3779B97F4A7C15ULL ^ ((uint64_t)cols << 20) ^ ((uint64_t)rows << 8) ^ mode;
                for (size_t i = 0; i < qs_bytes; i++) {
                    if (mode == 0u) {
                        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                        qs[i] = (uint8_t)((int8_t)((int)(rng % 255u) - 127));
                    } else if (mode == 1u) {
                        qs[i] = (uint8_t)(int8_t)-128;
                    } else {
                        qs[i] = ((i & 1u) == 0u) ? (uint8_t)(int8_t)-128 : (uint8_t)(int8_t)127;
                    }
                }
                for (size_t i = 0; i < (size_t)rows * n_groups; i++) {
                    if (mode == 0u) {
                        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                        float s = (((rng & 1u) ? -1.0f : 1.0f) * (0.002f + (float)((rng >> 8) & 255u) * 0.0004f));
                        sc[i] = f32_to_f16_bits(s);
                    } else if (mode == 1u) {
                        // Exact power-of-2 scales -> exact integer dot check (even at -128 * -128)!
                        sc[i] = f32_to_f16_bits(((i & 3u) == 0u) ? -0.0078125f : 0.0078125f);
                    } else {
                        sc[i] = f32_to_f16_bits(((i & 1u) == 0u) ? 0.015625f : -0.00390625f);
                    }
                }
                memcpy(qs_vtcm, qs, qs_bytes);
                memset(sc_vtcm, 0, sc_bytes + 1024u);
                memcpy(sc_vtcm, sc, sc_bytes);

                if (mode == 0u) {
                    for (uint32_t c = 0u; c < cols; c++) {
                        x[c] = sinf((float)c * 0.13f + (float)wi) * 0.8f + cosf((float)c * 0.037f) * 0.35f;
                    }
                    host_quantize_act_q8_single(x, cols);
                    for (uint32_t g = 0u; g < n_groups; g++) {
                        float amax = 0.0f;
                        for (uint32_t j = 0u; j < 32u; j++) {
                            float a = fabsf(x[(g << 5) + j]);
                            if (a > amax) amax = a;
                        }
                        xsc_f32[g] = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
                    }
                } else {
                    // Direct extreme int8 activations including -128 to prove zero vrmpy overflow!
                    for (uint32_t c = 0u; c < cols; c++) {
                        g_ctx.x_q8[c] = (mode == 1u) ? (int8_t)-128 : (((c & 2u) == 0u) ? (int8_t)-128 : (int8_t)127);
                    }
                    uint32_t pad_g = (n_groups + 63u) & ~63u;
                    for (uint32_t g = 0u; g < n_groups; g++) {
                        float s = (mode == 1u) ? 0.0078125f : (((g & 1u) == 0u) ? 0.0078125f : -0.0078125f);
                        g_ctx.x_sc_hf[g] = f32_to_f16_bits(s);
                        xsc_f32[g] = s;
                    }
                    for (uint32_t g = n_groups; g < pad_g; g++) g_ctx.x_sc_hf[g] = 0u;
                }

                // Reference single-row HVX oracle
                host_fill_canary(y_ref_buf, rows);
                float *y_ref = (float *)(y_ref_buf + HOST_CANARY_FLOATS);
                for (uint32_t r = 0u; r < rows; r++) {
                    y_ref[r] = q8_gemv_ref_row(
                        qs + (size_t)r * cols, sc + (size_t)r * n_groups, cols,
                        (const HVX_Vector *)g_ctx.x_q8, (const HVX_Vector *)g_ctx.x_sc_hf, sc_pad64
                    );
                }
                if (host_check_canary(y_ref_buf, rows, "q8_ref") != 0) return 1;

                // Test slices [0..rows) and non-zero sub-slice [r0..r1)
                uint32_t ranges[2][2] = { { 0u, rows }, { rows / 3u, rows } };
                uint32_t n_ranges = (rows >= 3u) ? 2u : 1u;
                for (uint32_t rgi = 0u; rgi < n_ranges; rgi++) {
                    uint32_t r0 = ranges[rgi][0], r1 = ranges[rgi][1];
                    host_fill_canary(y_l2_buf, rows);
                    for (uint32_t k = 0u; k < rows; k++) y_l2_buf[HOST_CANARY_FLOATS + k] = HOST_CANARY_BITS;
                    float *y_l2 = (float *)(y_l2_buf + HOST_CANARY_FLOATS);

                    run_q8_gemv_range_core(qs, sc, y_l2, rows, r0, r1, cols, 1u, v_tail_mask, sc_pad64);
                    if (host_check_canary(y_l2_buf, rows, "q8_l2") != 0) return 2;
                    for (uint32_t k = 0u; k < rows; k++) {
                        if (k < r0 || k >= r1) {
                            if (y_l2_buf[HOST_CANARY_FLOATS + k] != HOST_CANARY_BITS) {
                                fprintf(stderr, "Q8 OOB SLICE WRITE [%ux%u] [%u..%u) row=%u\n", rows, cols, r0, r1, k);
                                return 3;
                            }
                            continue;
                        }
                        if (y_l2_buf[HOST_CANARY_FLOATS + k] != y_ref_buf[HOST_CANARY_FLOATS + k]) {
                            fprintf(stderr, "Q8 L2 BIT MISMATCH [%ux%u] mode=%u r=%u: ref=0x%08x (%g) l2=0x%08x (%g)\n",
                                rows, cols, mode, k,
                                y_ref_buf[HOST_CANARY_FLOATS + k], y_ref[k],
                                y_l2_buf[HOST_CANARY_FLOATS + k], y_l2[k]);
                            return 4;
                        }
                    }
                    total_cases++;
                }

                // VTCM path (0-bit exact vs ref)
                host_fill_canary(y_vtcm_buf, rows);
                float *y_vtcm = (float *)(y_vtcm_buf + HOST_CANARY_FLOATS);
                run_q8_gemv_range_core(qs_vtcm, sc_vtcm, y_vtcm, rows, 0u, rows, cols, 0u, v_tail_mask, sc_pad64);
                if (host_check_canary(y_vtcm_buf, rows, "q8_vtcm") != 0) return 5;
                for (uint32_t r = 0u; r < rows; r++) {
                    if (y_vtcm_buf[HOST_CANARY_FLOATS + r] != y_ref_buf[HOST_CANARY_FLOATS + r]) {
                        fprintf(stderr, "Q8 VTCM BIT MISMATCH [%ux%u] mode=%u r=%u: ref=0x%08x (%g) vtcm=0x%08x (%g)\n",
                            rows, cols, mode, r,
                            y_ref_buf[HOST_CANARY_FLOATS + r], y_ref[r],
                            y_vtcm_buf[HOST_CANARY_FLOATS + r], y_vtcm[r]);
                        return 6;
                    }
                }

                // CPU scalar reference check:
                // - mode 1/2 (power-of-2 scales + extreme -128/127): 0 differing bits vs CPU scalar!
                // - mode 0 (random): exact f16(x_sc) within 1e-5 of L1 norm, and f32(x_sc) within 0.00055 of L1 norm
                cpu_q8_g32_gemv_ref_from_quant((const int8_t *)qs, sc, rows, cols, g_ctx.x_q8, xsc_f32, y_cpu, y_l1);
                for (uint32_t r = 0u; r < rows; r++) {
                    float d = fabsf(y_vtcm[r] - y_cpu[r]);
                    if (mode == 0u) {
                        float rel = d / (1.0f + y_l1[r]);
                        if (rel > worst_cpu_diff) worst_cpu_diff = rel;
                        if (rel > 0.00055f) {
                            fprintf(stderr, "Q8 CPU TOL FAIL [%ux%u] r=%u: hvx=%g cpu=%g diff=%g l1=%g rel=%g\n",
                                rows, cols, r, y_vtcm[r], y_cpu[r], d, y_l1[r], rel);
                            return 7;
                        }
                    } else {
                        // Power-of-2 scales and exact integer dots: must match CPU scalar bit-for-bit!
                        uint32_t b_cpu, b_hvx;
                        memcpy(&b_cpu, &y_cpu[r], 4u);
                        memcpy(&b_hvx, &y_vtcm[r], 4u);
                        if (b_cpu != b_hvx) {
                            fprintf(stderr, "Q8 EXTREME EXACT FAIL [%ux%u] mode=%u r=%u: hvx=0x%08x (%g) cpu=0x%08x (%g)\n",
                                rows, cols, mode, r, b_hvx, y_vtcm[r], b_cpu, y_cpu[r]);
                            return 8;
                        }
                    }
                }
                if (mode == 0u) {
                    // Exact f16(x_sc) used by HVX Q6_Wqf32_vmpy_VhfVhf -> pure float associativity (< 1e-5 of L1 norm)
                    float xsc_hf_as_f32[256];
                    for (uint32_t g = 0u; g < n_groups; g++) xsc_hf_as_f32[g] = emu_f16_to_f32(g_ctx.x_sc_hf[g]);
                    cpu_q8_g32_gemv_ref_from_quant((const int8_t *)qs, sc, rows, cols, g_ctx.x_q8, xsc_hf_as_f32, y_cpu, NULL);
                    for (uint32_t r = 0u; r < rows; r++) {
                        float rel = fabsf(y_vtcm[r] - y_cpu[r]) / (1.0f + y_l1[r]);
                        if (rel > 1e-5f) {
                            fprintf(stderr, "Q8 CPU F16SC TOL FAIL [%ux%u] r=%u: hvx=%g cpu_f16sc=%g l1=%g rel=%g\n",
                                rows, cols, r, y_vtcm[r], y_cpu[r], y_l1[r], rel);
                            return 7;
                        }
                    }
                }
                total_cases++;
            }

            free(y_ref_buf); free(y_l2_buf); free(y_vtcm_buf); free(y_cpu); free(y_l1);
            free(qs_vtcm); free(sc_vtcm);
            host_free_guarded_blob(g_mat);
        }
        free(x);
        free(xsc_f32);
    }

    // Part 2: All 14 production Gemma 4 E2B/E4B & Qwen3.5-2B drafter shapes with 4-thread slice simulation
    const struct { uint32_t rows; uint32_t cols; } prod_shapes[] = {
        {  128u,  256u }, { 1024u,  256u }, { 1536u,  256u }, { 2048u,  256u },
        { 2560u,  256u }, { 4096u,  256u }, {  256u, 1024u }, {  256u, 2048u },
        {  512u, 2048u }, { 2048u, 2048u }, { 4096u, 2048u }, { 6144u, 2048u },
        {  256u, 3072u }, { 2048u, 4096u }, {  256u, 5120u }, { 2048u, 6144u },
    };
    for (size_t si = 0; si < sizeof(prod_shapes) / sizeof(prod_shapes[0]); si++) {
        uint32_t rows = prod_shapes[si].rows;
        uint32_t cols = prod_shapes[si].cols;
        uint32_t n_groups = cols >> 5;
        uint32_t rem_g8 = (cols >> 8) & 7u;
        HVX_Vector v_tail_mask = Q6_V_vzero();
        if (rem_g8 > 0u) {
            *(HVX_Vector *)sc_pad64 = Q6_V_vzero();
            for (uint32_t k = 0u; k < (rem_g8 << 1); k++) sc_pad64[k] = ~0ULL;
            v_tail_mask = *(const HVX_Vector *)sc_pad64;
        }
        size_t qs_bytes = (size_t)rows * cols;
        size_t sc_off = (qs_bytes + 127u) & ~(size_t)127u;
        size_t sc_bytes = (size_t)rows * n_groups * sizeof(uint16_t);
        host_guard_buf_t g_mat = host_alloc_guarded_blob(sc_off + sc_bytes);
        uint8_t *qs = g_mat.ptr;
        uint16_t *sc = (uint16_t *)(g_mat.ptr + sc_off);

        uint64_t rng = 0x517CC1B727220A95ULL ^ ((uint64_t)si << 32);
        for (size_t i = 0; i < qs_bytes; i++) {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            qs[i] = (uint8_t)(int8_t)((int)(rng % 256u) - 128);
        }
        for (size_t i = 0; i < (size_t)rows * n_groups; i++) {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            sc[i] = f32_to_f16_bits(((rng & 1u) ? -1.0f : 1.0f) * (0.001f + (float)((rng >> 8) & 255u) * 0.0002f));
        }

        float *x = (float *)xaligned_alloc(128, (size_t)cols * sizeof(float));
        for (uint32_t c = 0u; c < cols; c++) x[c] = sinf((float)c * 0.11f + (float)si) * 0.7f;
        host_quantize_act_q8_single(x, cols);

        uint32_t *y_ref_buf = (uint32_t *)malloc((rows + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
        uint32_t *y_4t_buf  = (uint32_t *)malloc((rows + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
        host_fill_canary(y_ref_buf, rows);
        host_fill_canary(y_4t_buf, rows);
        float *y_ref = (float *)(y_ref_buf + HOST_CANARY_FLOATS);
        float *y_4t  = (float *)(y_4t_buf + HOST_CANARY_FLOATS);

        for (uint32_t r = 0u; r < rows; r++) {
            y_ref[r] = q8_gemv_ref_row(
                qs + (size_t)r * cols, sc + (size_t)r * n_groups, cols,
                (const HVX_Vector *)g_ctx.x_q8, (const HVX_Vector *)g_ctx.x_sc_hf, sc_pad64
            );
        }
        uint32_t chunk = (rows + 3u) / 4u;
        for (uint32_t tid = 0u; tid < 4u; tid++) {
            uint32_t r0 = tid * chunk;
            uint32_t r1 = r0 + chunk;
            if (r0 >= rows) continue;
            if (r1 > rows) r1 = rows;
            run_q8_gemv_range_core(qs, sc, y_4t, rows, r0, r1, cols, 1u, v_tail_mask, sc_pad64);
        }
        if (host_check_canary(y_4t_buf, rows, "q8_prod_4t") != 0) return 9;
        for (uint32_t r = 0u; r < rows; r++) {
            if (y_4t_buf[HOST_CANARY_FLOATS + r] != y_ref_buf[HOST_CANARY_FLOATS + r]) {
                fprintf(stderr, "Q8 PROD 4T MISMATCH [%ux%u] r=%u\n", rows, cols, r);
                return 10;
            }
        }
        total_cases++;
        free(x); free(y_ref_buf); free(y_4t_buf);
        host_free_guarded_blob(g_mat);
    }

    free(g_ctx.x_q8);
    free(g_ctx.x_sc_hf);
    free(g_ctx.x_sum_x8);

    printf("Q8_G32_SELF_TEST PASS: %u cases (0-BIT EXACT l2fetch & VTCM vs HVX ref + exact -128/127 int8 dots + PROT_NONE guards + canaries | worst_cpu_f32_diff=%.6f)\n",
        total_cases, worst_cpu_diff);
    return 0;
}

// Verbatim Stage 1C striped row rearrange (matching trees/wire/dsp/aegon_dsp/q4_stripe_hvx.inc)
static void host_q4_stripe_rearrange_row(uint8_t *dst_row, const uint8_t *src_row, uint32_t cols) {
    uint32_t n_hvx   = cols >> 8;
    uint32_t n_blk32 = n_hvx >> 2;
    size_t off = 0u;
    for (uint32_t b = 0u; b < n_blk32; b++) {
        uint32_t s[128], tmp[128];
        memcpy(s, src_row + off, 512u);
        for (uint32_t g = 0u; g < 32u; g++) {
            tmp[0u * 32u + g] = s[g * 4u + 0u];
            tmp[1u * 32u + g] = s[g * 4u + 1u];
            tmp[2u * 32u + g] = s[g * 4u + 2u];
            tmp[3u * 32u + g] = s[g * 4u + 3u];
        }
        memcpy(dst_row + off, tmp, 512u);
        off += 512u;
    }
    if ((n_hvx & 2u) != 0u) {
        uint32_t s[64], tmp[64];
        memcpy(s, src_row + off, 256u);
        for (uint32_t g = 0u; g < 16u; g++) {
            tmp[0u * 16u + g] = s[g * 4u + 0u];
            tmp[1u * 16u + g] = s[g * 4u + 1u];
            tmp[2u * 16u + g] = s[g * 4u + 2u];
            tmp[3u * 16u + g] = s[g * 4u + 3u];
        }
        memcpy(dst_row + off, tmp, 256u);
        off += 256u;
    }
    if ((n_hvx & 1u) != 0u) {
        memcpy(dst_row + off, src_row + off, 128u);
    }
}

static int run_mtp_target_q4_self_test(void) {
    g_ctx.x_lo = (int8_t *)xaligned_alloc(128, 8192u);
    g_ctx.x_hi = (int8_t *)xaligned_alloc(128, 8192u);
    g_ctx.x_sc_hf = (uint16_t *)xaligned_alloc(128, 1024u * sizeof(uint16_t));
    g_ctx.x_sum_x8 = (int32_t *)xaligned_alloc(128, 1024u * sizeof(int32_t));
    uint64_t __attribute__((aligned(128))) sc_pad64[16];
    uint8_t __attribute__((aligned(128))) unstripe_buf[2048];

    // All real target lm_head widths (1536=E2B, 2048=Qwen2B, 2560=E4B/Qwen4B) + 8-group tail widths
    const uint32_t widths[] = { 256u, 512u, 768u, 1536u, 2048u, 2560u, 3072u };
    const uint32_t rows = 19u;
    uint32_t checks = 0u;

    for (size_t wi = 0; wi < sizeof(widths) / sizeof(widths[0]); wi++) {
        uint32_t cols = widths[wi];
        uint32_t q_stride = cols >> 1;
        uint32_t n_groups = cols >> 5;
        uint8_t  *qs_leg = (uint8_t  *)xaligned_alloc(128, (size_t)rows * q_stride);
        uint8_t  *qs_str = (uint8_t  *)xaligned_alloc(128, (size_t)rows * q_stride);
        uint16_t *sc_all = (uint16_t *)xaligned_alloc(128, (size_t)rows * n_groups * sizeof(uint16_t) + 256u);
        memset(sc_all, 0, (size_t)rows * n_groups * sizeof(uint16_t) + 256u);

        uint64_t rng = 0xD1B54A32D192ED03ULL ^ ((uint64_t)cols << 16);
        for (size_t i = 0; i < (size_t)rows * q_stride; i++) {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            qs_leg[i] = (uint8_t)(rng & 0xffu);
        }
        for (size_t i = 0; i < (size_t)rows * n_groups; i++) {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            float s = (((rng & 1u) ? -1.0f : 1.0f) * (0.002f + (float)((rng >> 8) & 255u) * 0.0003f));
            sc_all[i] = f32_to_f16_bits(s);
        }
        for (uint32_t r = 0u; r < rows; r++) {
            host_q4_stripe_rearrange_row(qs_str + (size_t)r * q_stride, qs_leg + (size_t)r * q_stride, cols);
        }

        // 1. Dequantize row (both scale_mult = 1.0 and sqrt(cols)) -> 0 differing bits
        float *e_leg = (float *)malloc((size_t)cols * sizeof(float));
        float *e_str = (float *)malloc((size_t)cols * sizeof(float));
        float scales[2] = { 1.0f, sqrtf((float)cols) };
        for (int si = 0; si < 2; si++) {
            for (uint32_t r = 0u; r < rows; r++) {
                mtp_dequant_q4_target_row(qs_leg, sc_all, r, cols, MTP_Q4_LAYOUT_LEGACY,  scales[si], e_leg);
                mtp_dequant_q4_target_row(qs_str, sc_all, r, cols, MTP_Q4_LAYOUT_STRIPED, scales[si], e_str);
                for (uint32_t c = 0u; c < cols; c++) {
                    uint32_t b0, b1;
                    memcpy(&b0, &e_leg[c], 4u);
                    memcpy(&b1, &e_str[c], 4u);
                    if (b0 != b1) {
                        fprintf(stderr, "MTP TARGET DEQUANT MISMATCH cols=%u r=%u c=%u: leg=0x%08x str=0x%08x\n",
                            cols, r, c, b0, b1);
                        return 1;
                    }
                }
                checks++;
            }
        }

        // 2. Shortlist / gather dot product (JOB_KIND_Q4_GATHER_ROWS path) -> 0 differing bits
        float *x = (float *)xaligned_alloc(128, (size_t)cols * sizeof(float));
        for (uint32_t c = 0u; c < cols; c++) x[c] = sinf((float)c * 0.13f + (float)wi) * 0.7f;
        host_quantize_act_q4_single(x, cols);

        for (uint32_t r = 0u; r < rows; r++) {
            float y_leg = 0.0f, y_str = 0.0f;
            run_q4_gemv_range_core(qs_leg + (size_t)r * q_stride, sc_all + (size_t)r * n_groups, &y_leg, 1u, 0u, 1u, cols, sc_pad64);
            mtp_q4_unstripe_row(unstripe_buf, qs_str + (size_t)r * q_stride, cols);
            run_q4_gemv_range_core(unstripe_buf, sc_all + (size_t)r * n_groups, &y_str, 1u, 0u, 1u, cols, sc_pad64);
            uint32_t b0, b1;
            memcpy(&b0, &y_leg, 4u);
            memcpy(&b1, &y_str, 4u);
            if (b0 != b1) {
                fprintf(stderr, "MTP TARGET DOT MISMATCH cols=%u r=%u: leg=0x%08x str=0x%08x\n",
                    cols, r, b0, b1);
                return 2;
            }
            checks++;
        }

        free(x); free(e_leg); free(e_str);
        free(qs_leg); free(qs_str); free(sc_all);
    }

    free(g_ctx.x_lo); free(g_ctx.x_hi); free(g_ctx.x_sc_hf); free(g_ctx.x_sum_x8);
    printf("MTP_TARGET_Q4_SELF_TEST PASS: %u checks across 7 widths (256..3072), 0 differing bits (legacy == striped)\n", checks);
    return 0;
}

static void host_rmsnorm_f32(const float *x, const float *w, uint32_t n, float eps, float *out) {
    float ss = 0.0f;
    for (uint32_t i = 0u; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (uint32_t i = 0u; i < n; i++) out[i] = x[i] * inv * (w ? w[i] : 1.0f);
}

static void host_rope_head_f32(float *q, uint32_t rot, const float *cos_t, const float *sin_t) {
    uint32_t half = rot >> 1;
    for (uint32_t i = 0u; i < half; i++) {
        float x0 = q[i];
        float x1 = q[i + half];
        q[i]        = x0 * cos_t[i] - x1 * sin_t[i];
        q[i + half] = x1 * cos_t[i] + x0 * sin_t[i];
    }
}

static void host_unpack_vhf_row(const uint8_t *vhf, uint32_t hd, float *dst) {
    for (uint32_t b = 0u; b < (hd >> 6); b++) {
        const uint8_t *s128 = vhf + (size_t)b * 128u;
        float *d64 = dst + (size_t)b * 64u;
        for (uint32_t k = 0u; k < 32u; k++) {
            uint32_t w;
            memcpy(&w, s128 + (k << 2), 4u);
            d64[k]       = emu_f16_to_f32((uint16_t)(w & 0xffffu));
            d64[32u + k] = emu_f16_to_f32((uint16_t)(w >> 16));
        }
    }
}

static void host_pack_vhf_row(const float *src, uint32_t hd, uint8_t *vhf) {
    for (uint32_t b = 0u; b < (hd >> 6); b++) {
        const float *s64 = src + (size_t)b * 64u;
        uint8_t *d128 = vhf + (size_t)b * 128u;
        for (uint32_t k = 0u; k < 32u; k++) {
            uint16_t lo = f32_to_f16_bits(s64[k]);
            uint16_t hi = f32_to_f16_bits(s64[32u + k]);
            uint32_t w = (uint32_t)lo | ((uint32_t)hi << 16);
            memcpy(d128 + (k << 2), &w, 4u);
        }
    }
}

static void host_run_q8_gemv_hvx(
    const uint8_t *qs, const uint16_t *sc, uint32_t rows, uint32_t cols, float *out, uint64_t *sc_pad64
) {
    uint32_t rem_g8 = (cols >> 8) & 7u;
    HVX_Vector v_tail_mask = Q6_V_vzero();
    if (rem_g8 > 0u) {
        *(HVX_Vector *)sc_pad64 = Q6_V_vzero();
        for (uint32_t k = 0u; k < (rem_g8 << 1); k++) sc_pad64[k] = ~0ULL;
        v_tail_mask = *(const HVX_Vector *)sc_pad64;
    }
    run_q8_gemv_range_core(qs, sc, out, rows, 0u, rows, cols, 1u, v_tail_mask, sc_pad64);
}

static void host_run_q4_target_rows(
    const uint8_t *qs_all, const uint16_t *sc_all, uint32_t rows, uint32_t cols,
    uint32_t layout, const uint32_t *row_ids, uint32_t n_ids, float *out, uint64_t *sc_pad64
) {
    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    if (layout == MTP_Q4_LAYOUT_STRIPED) {
        uint32_t pad_g = (n_groups + 63u) & ~63u;
        memcpy(g_xb_sc[0], g_ctx.x_sc_hf, (size_t)pad_g * sizeof(uint16_t));
        memcpy(g_xb_sum[0], g_ctx.x_sum_x8, (size_t)pad_g * sizeof(int32_t));
        q4st_transpose_token_from_lohi(
            (HVX_Vector *)g_ctx.xb_lohi_vtcm,
            (const HVX_Vector *)g_ctx.x_lo,
            (const HVX_Vector *)g_ctx.x_hi,
            cols
        );
        if (!row_ids) {
            run_q4_stripe_gemm_batch_range_core(
                qs_all, sc_all,
                (const uint8_t *)g_ctx.xb_lohi_vtcm, XB_LOHI_STRIDE_BYTES,
                (const uint16_t (*)[512])g_xb_sc, (const int32_t (*)[512])g_xb_sum,
                out, rows, 0u, rows, cols, 1u, &g_host_q4st_scratch
            );
        } else {
            for (uint32_t i = 0u; i < n_ids; i++) {
                uint32_t r = row_ids[i];
                if (r >= rows) { out[i] = -INFINITY; continue; }
                q4st_generic_range(
                    qs_all + (size_t)r * q_stride, sc_all + (size_t)r * n_groups,
                    (const uint8_t *)g_ctx.xb_lohi_vtcm, XB_LOHI_STRIDE_BYTES,
                    (const uint16_t (*)[512])g_xb_sc, (const int32_t (*)[512])g_xb_sum,
                    &out[i], 1u, 0u, 1u, cols, 1u
                );
            }
        }
        return;
    }
    uint32_t count = row_ids ? n_ids : rows;
    for (uint32_t i = 0u; i < count; i++) {
        uint32_t r = row_ids ? row_ids[i] : i;
        if (r >= rows) { out[i] = -INFINITY; continue; }
        run_q4_gemv_range_core(
            qs_all + (size_t)r * q_stride,
            sc_all + (size_t)r * n_groups,
            &out[i], 1u, 0u, 1u, cols, sc_pad64
        );
    }
}

typedef struct {
    uint32_t is_sliding;
    uint32_t head_dim;
    float    layer_scalar;
    uint32_t in_ln_off;
    uint32_t q_qs_off;
    uint32_t q_sc_off;
    uint32_t q_norm_off;
    uint32_t o_qs_off;
    uint32_t o_sc_off;
    uint32_t post_attn_ln_off;
    uint32_t pre_ffn_ln_off;
    uint32_t gate_qs_off;
    uint32_t gate_sc_off;
    uint32_t up_qs_off;
    uint32_t up_sc_off;
    uint32_t down_qs_off;
    uint32_t down_sc_off;
    uint32_t post_ffn_ln_off;
} host_g4_layer_t;

typedef struct {
    uint32_t lm_head_layout;
    uint32_t use_ordered_embeddings;
    uint32_t bh;
    uint32_t h;
    uint32_t inter;
    uint32_t num_layers;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t global_head_dim;
    uint32_t sliding_window;
    uint32_t vocab_size;
    uint32_t num_centroids;
    uint32_t top_k;
    uint32_t per_centroid;
    uint32_t k_max;
    uint32_t last_token;
    uint32_t kv_len;
    uint32_t sw_kv_cap;
    uint32_t fl_kv_cap;
    uint32_t sw_k_off;
    uint32_t sw_v_off;
    uint32_t fl_k_off;
    uint32_t fl_v_off;
    float    rms_norm_eps;
    float    embed_scale;
    uint32_t slab_bytes;
    uint32_t head_bytes;
    uint32_t head_sc_off;
    uint32_t token_ordering_off;
    uint32_t lm_bytes;
    uint32_t lm_sc_off;
    uint32_t kv_bytes;
    uint32_t pre_qs_off;
    uint32_t pre_sc_off;
    uint32_t post_qs_off;
    uint32_t post_sc_off;
    uint32_t final_norm_off;
    uint32_t centroids_qs_off;
    uint32_t centroids_sc_off;
    host_g4_layer_t layers[8];
} host_g4_op7_hdr_t;

typedef struct {
    uint32_t lm_head_layout;
    uint32_t hs;
    uint32_t inter;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t rotary_dim;
    uint32_t vocab_size;
    uint32_t shortlist_n;
    uint32_t kv_capacity;
    uint32_t kv_len0;
    uint32_t n_commit;
    uint32_t k_max;
    uint32_t n_extra;
    uint32_t last_token;
    float    rms_norm_eps;
    uint32_t slab_bytes;
    uint32_t lm_bytes;
    uint32_t lm_sc_off;
    uint32_t kv_bytes;
    uint32_t kv_v_off;
    uint32_t pre_fc_norm_e_off;
    uint32_t pre_fc_norm_h_off;
    uint32_t input_ln_off;
    uint32_t q_norm_off;
    uint32_t k_norm_off;
    uint32_t post_attn_ln_off;
    uint32_t final_norm_off;
    uint32_t fc_qs_off;
    uint32_t fc_sc_off;
    uint32_t q_qs_off;
    uint32_t q_sc_off;
    uint32_t k_qs_off;
    uint32_t k_sc_off;
    uint32_t v_qs_off;
    uint32_t v_sc_off;
    uint32_t o_qs_off;
    uint32_t o_sc_off;
    uint32_t gate_qs_off;
    uint32_t gate_sc_off;
    uint32_t up_qs_off;
    uint32_t up_sc_off;
    uint32_t down_qs_off;
    uint32_t down_sc_off;
} host_q35_op8_hdr_t;

static int run_hmx_f16_self_test(void) {
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    #define HMX_NEXT_U32() (rng ^= rng >> 12, rng ^= rng << 25, rng ^= rng >> 27, (uint32_t)((rng * 2685821657736338717ULL) >> 32))

    // 1. Bit-exact weight expansion test: plain & striped, full & K-chunked, all 16 nibbles + random scales
    const uint32_t test_cols[] = { 256u, 512u, 768u, 1024u, 1536u, 1792u, 2048u };
    const uint32_t rows = 64u;
    for (size_t ci = 0; ci < sizeof(test_cols) / sizeof(test_cols[0]); ci++) {
        uint32_t cols = test_cols[ci];
        uint32_t n_groups = cols >> 5;
        size_t q_stride = (size_t)(cols >> 1);
        uint8_t *qs_plain = (uint8_t *)xaligned_alloc(128, (size_t)rows * q_stride);
        uint8_t *qs_stripe = (uint8_t *)xaligned_alloc(128, (size_t)rows * q_stride);
        uint16_t *sc_all = (uint16_t *)xaligned_alloc(128, (size_t)rows * n_groups * sizeof(uint16_t));

        for (uint32_t r = 0u; r < rows; r++) {
            for (size_t i = 0; i < q_stride; i++) {
                if (r < 32u && i < 16u) {
                    // Exhaustively cover all 16 low and 16 high nibble values across rows & bytes
                    uint8_t lo = (uint8_t)((r + i) & 15u);
                    uint8_t hi = (uint8_t)((r * 3u + i + 7u) & 15u);
                    qs_plain[(size_t)r * q_stride + i] = (uint8_t)((hi << 4) | lo);
                } else {
                    qs_plain[(size_t)r * q_stride + i] = (uint8_t)(HMX_NEXT_U32() & 0xffu);
                }
            }
            for (uint32_t g = 0u; g < n_groups; g++) {
                uint32_t u = HMX_NEXT_U32();
                if ((u & 31u) == 0u) {
                    sc_all[(size_t)r * n_groups + g] = 0x0000u; // exact 0 scale
                } else {
                    // Normal f16 scale in roughly [-16, 16] with random sign, exp in [6..18], random mantissa
                    uint16_t sign = (uint16_t)((u & 1u) << 15);
                    uint16_t exp = (uint16_t)(6u + ((u >> 1) % 13u));
                    uint16_t mant = (uint16_t)((u >> 8) & 0x3ffu);
                    sc_all[(size_t)r * n_groups + g] = (uint16_t)(sign | (exp << 10) | mant);
                }
            }
        }
        q4_stripe_rearrange_weights(qs_stripe, qs_plain, rows, cols);

        // Test both full-K and K-chunked (when cols > 1024)
        uint32_t k_chunk = (cols > 1024u) ? 1024u : cols;
        for (uint32_t chunked = 0u; chunked < (cols > 1024u ? 2u : 1u); chunked++) {
            uint32_t step_k = chunked ? k_chunk : cols;
            for (uint32_t r0 = 0u; r0 < rows; r0 += 32u) {
                for (uint32_t k0 = 0u; k0 < cols; k0 += step_k) {
                    uint32_t k_len = (cols - k0 > step_k) ? step_k : (cols - k0);
                    uint32_t kt = k_len >> 5;
                    size_t tile_halfs = (size_t)kt * 1024u;
                    uint16_t *ref_tiles = (uint16_t *)xaligned_alloc(128, tile_halfs * 2u);
                    uint16_t *got_plain = (uint16_t *)xaligned_alloc(128, tile_halfs * 2u);
                    uint16_t *got_stripe = (uint16_t *)xaligned_alloc(128, tile_halfs * 2u);

                    // Scalar reference from plain Q4_G32
                    for (uint32_t g_rel = 0u; g_rel < kt; g_rel++) {
                        uint32_t g = (k0 >> 5) + g_rel;
                        for (uint32_t o = 0u; o < 32u; o++) {
                            uint32_t r = r0 + o;
                            float sc = emu_f16_to_f32(sc_all[(size_t)r * n_groups + g]);
                            const uint8_t *qb = qs_plain + (size_t)r * q_stride + (size_t)g * 16u;
                            for (uint32_t kk = 0u; kk < 32u; kk++) {
                                uint8_t nib = (kk < 16u) ? (qb[kk] & 0x0fu) : (qb[kk - 16u] >> 4);
                                int q = (int)nib - 8;
                                uint16_t h = emu_f32_to_f16_bits((float)q * sc);
                                size_t idx = (size_t)g_rel * 1024u + (size_t)(kk >> 1) * 64u + 2u * o + (kk & 1u);
                                ref_tiles[idx] = h;
                            }
                        }
                    }

                    hmx_expand_q4_32rows_kchunk(got_plain, qs_plain, sc_all, r0, cols, k0, k_len, 0u, &g_host_hmx_scratch);
                    hmx_expand_q4_32rows_kchunk(got_stripe, qs_stripe, sc_all, r0, cols, k0, k_len, 1u, &g_host_hmx_scratch);

                    for (size_t i = 0; i < tile_halfs; i++) {
                        if (got_plain[i] != ref_tiles[i]) {
                            fprintf(stderr, "FAIL hmx_f16 plain weight mismatch cols=%u r0=%u k0=%u idx=%zu got=0x%04x ref=0x%04x\n",
                                cols, r0, k0, i, got_plain[i], ref_tiles[i]);
                            return 1;
                        }
                        if (got_stripe[i] != ref_tiles[i]) {
                            fprintf(stderr, "FAIL hmx_f16 stripe weight mismatch cols=%u r0=%u k0=%u idx=%zu got=0x%04x ref=0x%04x\n",
                                cols, r0, k0, i, got_stripe[i], ref_tiles[i]);
                            return 1;
                        }
                    }

                    free(ref_tiles);
                    free(got_plain);
                    free(got_stripe);
                }
            }
        }
        free(qs_plain);
        free(qs_stripe);
        free(sc_all);
    }

    // 2. Bit-exact activation pack test (various B, extreme row magnitudes, zero-padding)
    const uint32_t test_batches[] = { 1u, 7u, 31u, 32u, 33u, 64u, 97u, 128u };
    for (size_t bi = 0; bi < sizeof(test_batches) / sizeof(test_batches[0]); bi++) {
        uint32_t batch = test_batches[bi];
        uint32_t cols = 512u;
        uint32_t k0 = (bi & 1u) ? 256u : 0u;
        uint32_t k_len = 256u;
        uint32_t kt = k_len >> 5;
        uint32_t na = (batch + 31u) >> 5;

        float *x_all = (float *)xaligned_alloc(128, (size_t)batch * cols * sizeof(float));
        for (uint32_t t = 0u; t < batch; t++) {
            float mag = 1.0f;
            if (t % 6u == 0u)      mag = 0.0f;       // all-zero row
            else if (t % 6u == 1u) mag = 1e-6f;      // tiny values
            else if (t % 6u == 2u) mag = 1.5e5f;     // would overflow FP16 without pow2 norm!
            else if (t % 6u == 3u) mag = 4.0f;       // exact power of 2
            else if (t % 6u == 4u) mag = 0.0137f;
            else                   mag = 123.45f;
            for (uint32_t k = 0u; k < cols; k++) {
                float s = ((float)(int32_t)(HMX_NEXT_U32() & 0xffffu) / 32768.0f) - 1.0f;
                x_all[(size_t)t * cols + k] = s * mag;
            }
        }

        size_t act_halfs = (size_t)na * kt * 1024u;
        uint16_t *got_act = (uint16_t *)xaligned_alloc(128, act_halfs * 2u);
        uint16_t *ref_act = (uint16_t *)xaligned_alloc(128, act_halfs * 2u);
        float got_sc[HMX_MAX_BATCH];
        float ref_sc[HMX_MAX_BATCH];
        memset(got_act, 0xaa, act_halfs * 2u);
        memset(ref_act, 0x00, act_halfs * 2u);

        for (uint32_t ta = 0u; ta < na; ta++) {
            for (uint32_t p = 0u; p < 16u; p++) {
                hmx_pack_act_pair_kchunk(
                    got_act + (size_t)ta * kt * 1024u,
                    x_all, batch, cols, k0, k_len, ta * 32u + p * 2u, p, got_sc
                );
            }
        }

        // Scalar reference for activations
        for (uint32_t ta = 0u; ta < na; ta++) {
            for (uint32_t s = 0u; s < 32u; s++) {
                uint32_t t = ta * 32u + s;
                if (t >= batch) {
                    ref_sc[t] = 1.0f;
                    continue;
                }
                float max_a = 0.0f;
                for (uint32_t kk = 0u; kk < k_len; kk++) {
                    float a = fabsf(x_all[(size_t)t * cols + k0 + kk]);
                    if (a > max_a) max_a = a;
                }
                float inv_s = 1.0f, fwd_s = 1.0f;
                uint32_t mu;
                memcpy(&mu, &max_a, 4);
                mu &= 0x7fffffffu;
                if (mu != 0u && ((mu >> 23) & 0xffu) != 0xffu) {
                    int32_t exp;
                    uint32_t be = (mu >> 23) & 0xffu;
                    if (be == 0u) {
                        uint32_t m = mu & 0x7fffffu;
                        exp = -126;
                        while ((m & 0x400000u) == 0u) { m <<= 1; exp--; }
                    } else {
                        exp = (int32_t)be - 127;
                    }
                    int32_t es = exp + 1;
                    if (es > 126) es = 126;
                    if (es < -125) es = -125;
                    uint32_t fu = (uint32_t)(es + 127) << 23;
                    uint32_t iu = (uint32_t)(-es + 127) << 23;
                    memcpy(&fwd_s, &fu, 4);
                    memcpy(&inv_s, &iu, 4);
                }
                ref_sc[t] = fwd_s;
                for (uint32_t kk = 0u; kk < k_len; kk++) {
                    float v = x_all[(size_t)t * cols + k0 + kk] * inv_s;
                    if (fabsf(v) > 1.0f) {
                        fprintf(stderr, "FAIL hmx_f16 act norm exceeded 1.0: t=%u v=%g\n", t, v);
                        return 1;
                    }
                    uint16_t h = emu_f32_to_f16_bits(v);
                    size_t idx = (size_t)ta * kt * 1024u + (size_t)(kk >> 5) * 1024u + (size_t)(s >> 1) * 64u + 2u * (kk & 31u) + (s & 1u);
                    ref_act[idx] = h;
                }
            }
        }

        for (uint32_t t = 0u; t < na * 32u; t++) {
            uint32_t gb, rb;
            memcpy(&gb, &got_sc[t], 4);
            memcpy(&rb, &ref_sc[t], 4);
            if (gb != rb) {
                fprintf(stderr, "FAIL hmx_f16 act scale mismatch B=%u t=%u got=0x%08x ref=0x%08x\n", batch, t, gb, rb);
                return 1;
            }
        }
        for (size_t i = 0; i < act_halfs; i++) {
            if (got_act[i] != ref_act[i]) {
                fprintf(stderr, "FAIL hmx_f16 act tile mismatch B=%u idx=%zu got=0x%04x ref=0x%04x\n", batch, i, got_act[i], ref_act[i]);
                return 1;
            }
        }
        free(x_all);
        free(got_act);
        free(ref_act);
    }

    // 3. Bit-exact output unpack test (overwrite & accumulate, aligned & unaligned)
    for (size_t bi = 0; bi < sizeof(test_batches) / sizeof(test_batches[0]); bi++) {
        uint32_t batch = test_batches[bi];
        uint32_t na = (batch + 31u) >> 5;
        uint32_t out_rows = 96u;
        uint16_t *tiles = (uint16_t *)xaligned_alloc(128, (size_t)na * 1024u * 2u);
        float *got_raw = (float *)xaligned_alloc(128, ((size_t)batch * out_rows + 16u) * sizeof(float));
        float *ref_raw = (float *)xaligned_alloc(128, ((size_t)batch * out_rows + 16u) * sizeof(float));
        float tok_sc[HMX_MAX_BATCH];

        for (uint32_t t = 0u; t < na * 32u; t++) {
            int32_t e = (int32_t)(HMX_NEXT_U32() % 41u) - 20;
            uint32_t u = (uint32_t)(e + 127) << 23;
            memcpy(&tok_sc[t], &u, 4);
        }

        for (uint32_t unaligned = 0u; unaligned < 2u; unaligned++) {
            float *got_out = got_raw + (unaligned ? 3u : 0u);
            float *ref_out = ref_raw + (unaligned ? 3u : 0u);
            for (size_t i = 0; i < (size_t)batch * out_rows; i++) {
                got_out[i] = ref_out[i] = ((float)(int32_t)(HMX_NEXT_U32() & 0xfffu) - 2048.0f) * 0.01f;
            }

            for (uint32_t acc = 0u; acc < 2u; acc++) {
                for (uint32_t r0 = 0u; r0 < out_rows; r0 += 32u) {
                    for (size_t i = 0; i < (size_t)na * 1024u; i++) {
                        uint32_t u = HMX_NEXT_U32();
                        uint16_t sign = (uint16_t)((u & 1u) << 15);
                        uint16_t exp = (uint16_t)(1u + ((u >> 1) % 24u));
                        uint16_t mant = (uint16_t)((u >> 8) & 0x3ffu);
                        tiles[i] = (uint16_t)(sign | (exp << 10) | mant);
                    }
                    hmx_unpack_out_32rows(tiles, got_out, tok_sc, r0, out_rows, batch, na, acc);
                    for (uint32_t ta = 0u; ta < na; ta++) {
                        for (uint32_t s = 0u; s < 32u; s++) {
                            uint32_t t = ta * 32u + s;
                            if (t >= batch) continue;
                            for (uint32_t c = 0u; c < 32u; c++) {
                                size_t tidx = (size_t)ta * 1024u + (size_t)(s >> 1) * 64u + 2u * c + (s & 1u);
                                float val = emu_f16_to_f32(tiles[tidx]) * tok_sc[t];
                                if (acc) ref_out[(size_t)t * out_rows + r0 + c] += val;
                                else     ref_out[(size_t)t * out_rows + r0 + c]  = val;
                            }
                        }
                    }
                }
                for (size_t i = 0; i < (size_t)batch * out_rows; i++) {
                    uint32_t gb, rb;
                    memcpy(&gb, &got_out[i], 4);
                    memcpy(&rb, &ref_out[i], 4);
                    if (gb != rb) {
                        fprintf(stderr, "FAIL hmx_f16 out unpack mismatch B=%u acc=%u unal=%u idx=%zu got=0x%08x ref=0x%08x\n",
                            batch, acc, unaligned, i, gb, rb);
                        return 1;
                    }
                }
            }
        }
        free(tiles);
        free(got_raw);
        free(ref_raw);
    }

    // 4. End-to-end simulated HMX GEMM (HVX pack/expand/unpack + exact FP16 HMX tile model vs f64 ref)
    {
        const uint32_t e2e_rows = 64u, e2e_cols = 512u, e2e_batch = 37u;
        const uint32_t na = (e2e_batch + 31u) >> 5;
        const uint32_t kt = e2e_cols >> 5;
        const size_t q_stride = (size_t)(e2e_cols >> 1);
        const uint32_t n_groups = e2e_cols >> 5;

        uint8_t *qs_plain = (uint8_t *)xaligned_alloc(128, (size_t)e2e_rows * q_stride);
        uint8_t *qs_stripe = (uint8_t *)xaligned_alloc(128, (size_t)e2e_rows * q_stride);
        uint16_t *sc_all = (uint16_t *)xaligned_alloc(128, (size_t)e2e_rows * n_groups * 2u);
        float *x_all = (float *)xaligned_alloc(128, (size_t)e2e_batch * e2e_cols * 4u);
        uint16_t *act_tiles = (uint16_t *)xaligned_alloc(128, (size_t)na * kt * 2048u);
        uint16_t *wgt_tiles = (uint16_t *)xaligned_alloc(128, (size_t)kt * 2048u);
        uint16_t *out_tiles = (uint16_t *)xaligned_alloc(128, (size_t)na * 2048u);
        float *y_got = (float *)xaligned_alloc(128, (size_t)e2e_batch * e2e_rows * 4u);
        float tok_sc[HMX_MAX_BATCH];

        for (size_t i = 0; i < (size_t)e2e_rows * q_stride; i++) qs_plain[i] = (uint8_t)(HMX_NEXT_U32() & 0xffu);
        for (size_t i = 0; i < (size_t)e2e_rows * n_groups; i++) {
            float sc = 0.01f + (float)(HMX_NEXT_U32() & 0xffu) * 0.0005f;
            sc_all[i] = emu_f32_to_f16_bits(sc);
        }
        q4_stripe_rearrange_weights(qs_stripe, qs_plain, e2e_rows, e2e_cols);
        for (uint32_t t = 0u; t < e2e_batch; t++) {
            float rs = (t == 5u) ? 50000.0f : (0.5f + 0.1f * (float)(t & 7u));
            for (uint32_t k = 0u; k < e2e_cols; k++) {
                x_all[(size_t)t * e2e_cols + k] = rs * (((float)(int32_t)(HMX_NEXT_U32() & 0xffffu) / 32768.0f) - 1.0f);
            }
        }

        for (uint32_t ta = 0u; ta < na; ta++) {
            for (uint32_t p = 0u; p < 16u; p++) {
                hmx_pack_act_pair_kchunk(act_tiles + (size_t)ta * kt * 1024u, x_all, e2e_batch, e2e_cols, 0u, e2e_cols, ta * 32u + p * 2u, p, tok_sc);
            }
        }
        for (uint32_t r0 = 0u; r0 < e2e_rows; r0 += 32u) {
            hmx_expand_q4_32rows_kchunk(wgt_tiles, qs_stripe, sc_all, r0, e2e_cols, 0u, e2e_cols, 1u, &g_host_hmx_scratch);
            for (uint32_t ta = 0u; ta < na; ta++) {
                for (uint32_t s = 0u; s < 32u; s++) {
                    for (uint32_t o = 0u; o < 32u; o++) {
                        double acc = 0.0;
                        for (uint32_t g = 0u; g < kt; g++) {
                            for (uint32_t kk = 0u; kk < 32u; kk++) {
                                size_t aidx = (size_t)ta * kt * 1024u + (size_t)g * 1024u + (size_t)(s >> 1) * 64u + 2u * kk + (s & 1u);
                                size_t widx = (size_t)g * 1024u + (size_t)(kk >> 1) * 64u + 2u * o + (kk & 1u);
                                acc += (double)emu_f16_to_f32(act_tiles[aidx]) * (double)emu_f16_to_f32(wgt_tiles[widx]);
                            }
                        }
                        size_t oidx = (size_t)ta * 1024u + (size_t)(s >> 1) * 64u + 2u * o + (s & 1u);
                        out_tiles[oidx] = emu_f32_to_f16_bits((float)acc);
                    }
                }
            }
            hmx_unpack_out_32rows(out_tiles, y_got, tok_sc, r0, e2e_rows, e2e_batch, na, 0u);
        }

        double sum_sq_err = 0.0, sum_sq_ref = 0.0;
        for (uint32_t t = 0u; t < e2e_batch; t++) {
            for (uint32_t r = 0u; r < e2e_rows; r++) {
                double ref = 0.0;
                for (uint32_t g = 0u; g < n_groups; g++) {
                    double sc = (double)emu_f16_to_f32(sc_all[(size_t)r * n_groups + g]);
                    const uint8_t *qb = qs_plain + (size_t)r * q_stride + (size_t)g * 16u;
                    for (uint32_t j = 0u; j < 16u; j++) {
                        int ql = (int)(qb[j] & 0x0fu) - 8;
                        int qh = (int)(qb[j] >> 4) - 8;
                        ref += ((double)ql * sc) * (double)x_all[(size_t)t * e2e_cols + g * 32u + j];
                        ref += ((double)qh * sc) * (double)x_all[(size_t)t * e2e_cols + g * 32u + 16u + j];
                    }
                }
                double d = (double)y_got[(size_t)t * e2e_rows + r] - ref;
                sum_sq_err += d * d;
                sum_sq_ref += ref * ref;
            }
        }
        double rel_rms = sqrt(sum_sq_err / sum_sq_ref);
        if (!(rel_rms < 2e-3)) {
            fprintf(stderr, "FAIL hmx_f16 e2e rel_rms=%g >= 2e-3\n", rel_rms);
            return 1;
        }
        free(qs_plain); free(qs_stripe); free(sc_all); free(x_all);
        free(act_tiles); free(wgt_tiles); free(out_tiles); free(y_got);
    }

    #undef HMX_NEXT_U32
    printf("PASS: hmx_f16 self-test (plain+striped weights, act pow2 norm, out unpack, e2e)\n");
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "--self-test-q3") == 0) {
        return run_q3_self_test();
    }
    if (argc > 1 && strcmp(argv[1], "--self-test-q4") == 0) {
        return run_q4_self_test();
    }
    if (argc > 1 && strcmp(argv[1], "--self-test-moe") == 0) {
        return run_moe_self_test();
    }
    if (argc > 1 && strcmp(argv[1], "--self-test-q2-experts") == 0) {
        return run_q2_experts_self_test();
    }
    if (argc > 1 && strcmp(argv[1], "--self-test-q3-experts") == 0) {
        return run_q3_experts_self_test();
    }
    if (argc > 1 && strcmp(argv[1], "--self-test-q4-short") == 0) {
        return run_q4_short_self_test();
    }
    if (argc > 1 && strcmp(argv[1], "--self-test-q4-stripe") == 0) {
        return run_q4_stripe_self_test();
    }
    if (argc > 1 && strcmp(argv[1], "--self-test-q3-stripe") == 0) {
        return run_q3_stripe_self_test();
    }
    if (argc > 1 && strcmp(argv[1], "--self-test-q8") == 0) {
        return run_q8_self_test();
    }
    if (argc > 1 && strcmp(argv[1], "--self-test-mtp-target") == 0) {
        return run_mtp_target_q4_self_test();
    }
    if (argc > 1 && strcmp(argv[1], "--self-test-hmx-f16") == 0) {
        return run_hmx_f16_self_test();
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

    // op == 7: Full Gemma 4 Assistant NPU drafter round on host HVX emulator
    // (real Q8_G32 HVX kernels + cluster-ordered head + mtp_target_q4.inc + Vhf FP16 KV)
    if (op == 7u) {
        host_g4_op7_hdr_t H;
        read_exact(&H, sizeof(H));
        uint8_t *slab = (uint8_t *)xaligned_alloc(128, H.slab_bytes);
        uint8_t *head = (uint8_t *)xaligned_alloc(128, H.head_bytes);
        uint8_t *lm   = (uint8_t *)xaligned_alloc(128, H.lm_bytes);
        uint8_t *kv   = (uint8_t *)xaligned_alloc(128, H.kv_bytes ? H.kv_bytes : 128u);
        float *cur_h  = (float *)xaligned_alloc(128, (size_t)H.bh * 4u);
        float *rope   = (float *)xaligned_alloc(128, (size_t)(H.head_dim + H.global_head_dim) * 4u);
        read_exact(slab, H.slab_bytes);
        read_exact(head, H.head_bytes);
        read_exact(lm, H.lm_bytes);
        if (H.kv_bytes > 0u) read_exact(kv, H.kv_bytes);
        read_exact(cur_h, (size_t)H.bh * 4u);
        read_exact(rope, (size_t)(H.head_dim + H.global_head_dim) * 4u);

        g_ctx.x_q8 = (int8_t *)xaligned_alloc(128, 16384u);
        g_ctx.x_sc_hf = (uint16_t *)xaligned_alloc(128, 1024u * 2u);
        g_ctx.x_sum_x8 = (int32_t *)xaligned_alloc(128, 1024u * 4u);
        uint64_t __attribute__((aligned(128))) sc_pad64[16];

        uint32_t max_hd = H.head_dim > H.global_head_dim ? H.head_dim : H.global_head_dim;
        float *concat_buf = (float *)xaligned_alloc(128, (size_t)H.bh * 8u);
        float *h_buf      = (float *)xaligned_alloc(128, (size_t)H.h * 4u);
        float *norm_buf   = (float *)xaligned_alloc(128, (size_t)H.h * 4u);
        float *q_buf      = (float *)xaligned_alloc(128, (size_t)H.num_heads * max_hd * 4u);
        float *attn_out   = (float *)xaligned_alloc(128, (size_t)H.num_heads * max_hd * 4u);
        float *o_buf      = (float *)xaligned_alloc(128, (size_t)H.h * 4u);
        float *gate_buf   = (float *)xaligned_alloc(128, (size_t)H.inter * 4u);
        float *up_buf     = (float *)xaligned_alloc(128, (size_t)H.inter * 4u);
        float *down_buf   = (float *)xaligned_alloc(128, (size_t)H.h * 4u);
        float *k_tmp      = (float *)xaligned_alloc(128, (size_t)max_hd * 4u);
        float *v_tmp      = (float *)xaligned_alloc(128, (size_t)max_hd * 4u);
        float *scores     = (float *)malloc((size_t)(H.kv_len + 1u) * 4u);
        float *cent_sc    = (float *)malloc((size_t)(H.num_centroids + 1u) * 4u);
        uint32_t *c_ids   = (uint32_t *)malloc((size_t)(H.top_k + 1u) * 4u);
        uint32_t max_cand = H.use_ordered_embeddings ? (H.top_k * H.per_centroid) : H.vocab_size;
        float *cand_log   = (float *)malloc((size_t)max_cand * 4u);

        const uint16_t *lm_sc   = (const uint16_t *)(lm + H.lm_sc_off);
        const uint16_t *head_sc = (const uint16_t *)(head + H.head_sc_off);
        const uint32_t *tok_ord = (const uint32_t *)(slab + H.token_ordering_off);
        const float *cos_s = rope;
        const float *sin_s = cos_s + (H.head_dim >> 1);
        const float *cos_f = sin_s + (H.head_dim >> 1);
        const float *sin_f = cos_f + (H.global_head_dim >> 1);

        uint32_t eff_win = (H.sliding_window > 0u && H.sliding_window < H.sw_kv_cap) ? H.sliding_window : H.sw_kv_cap;
        uint32_t sw_start = (H.kv_len > eff_win) ? (H.kv_len - eff_win) : 0u;
        uint32_t sw_seq   = H.kv_len - sw_start;

        uint32_t out_toks[16] = {0};
        float    out_probs[16] = {0};
        uint32_t tok = H.last_token;

        for (uint32_t step = 0u; step < H.k_max; step++) {
            mtp_dequant_q4_target_row(lm, lm_sc, tok, H.bh, H.lm_head_layout, H.embed_scale, concat_buf);
            memcpy(concat_buf + H.bh, cur_h, (size_t)H.bh * 4u);
            host_quantize_act_q8_single(concat_buf, 2u * H.bh);
            host_run_q8_gemv_hvx(slab + H.pre_qs_off, (const uint16_t *)(slab + H.pre_sc_off), H.h, 2u * H.bh, h_buf, sc_pad64);

            for (uint32_t li = 0u; li < H.num_layers; li++) {
                const host_g4_layer_t *L = &H.layers[li];
                uint32_t hd = L->head_dim;
                uint32_t q_dim = H.num_heads * hd;

                host_rmsnorm_f32(h_buf, (const float *)(slab + L->in_ln_off), H.h, H.rms_norm_eps, norm_buf);
                host_quantize_act_q8_single(norm_buf, H.h);
                host_run_q8_gemv_hvx(slab + L->q_qs_off, (const uint16_t *)(slab + L->q_sc_off), q_dim, H.h, q_buf, sc_pad64);

                const float *q_nw  = (const float *)(slab + L->q_norm_off);
                const float *cos_t = L->is_sliding ? cos_s : cos_f;
                const float *sin_t = L->is_sliding ? sin_s : sin_f;
                for (uint32_t head_i = 0u; head_i < H.num_heads; head_i++) {
                    float *qh = q_buf + (size_t)head_i * hd;
                    host_rmsnorm_f32(qh, q_nw, hd, H.rms_norm_eps, qh);
                    host_rope_head_f32(qh, hd, cos_t, sin_t);
                }

                uint32_t seq_len   = L->is_sliding ? sw_seq   : H.kv_len;
                uint32_t start_pos = L->is_sliding ? sw_start : 0u;
                uint32_t kv_cap    = L->is_sliding ? H.sw_kv_cap : H.fl_kv_cap;
                const uint8_t *kk  = kv + (L->is_sliding ? H.sw_k_off : H.fl_k_off);
                const uint8_t *kvv = kv + (L->is_sliding ? H.sw_v_off : H.fl_v_off);
                uint32_t gqa = H.num_heads / H.num_kv_heads;

                memset(attn_out, 0, (size_t)q_dim * 4u);
                if (seq_len > 0u) {
                    for (uint32_t head_i = 0u; head_i < H.num_heads; head_i++) {
                        uint32_t kvh = head_i / gqa;
                        const float *qh = q_buf + (size_t)head_i * hd;
                        float *oh = attn_out + (size_t)head_i * hd;
                        float max_s = -INFINITY;
                        for (uint32_t t = 0u; t < seq_len; t++) {
                            uint32_t abs_p = start_pos + t;
                            uint32_t slot = L->is_sliding ? (abs_p % kv_cap) : abs_p;
                            host_unpack_vhf_row(kk + ((size_t)kvh * kv_cap + slot) * hd * 2u, hd, k_tmp);
                            float dot = 0.0f;
                            for (uint32_t d = 0u; d < hd; d++) dot += qh[d] * k_tmp[d];
                            scores[t] = dot;
                            if (dot > max_s) max_s = dot;
                        }
                        float sum_e = 0.0f;
                        for (uint32_t t = 0u; t < seq_len; t++) {
                            scores[t] = expf(scores[t] - max_s);
                            sum_e += scores[t];
                        }
                        float inv_s = 1.0f / sum_e;
                        for (uint32_t t = 0u; t < seq_len; t++) {
                            float w = scores[t] * inv_s;
                            uint32_t abs_p = start_pos + t;
                            uint32_t slot = L->is_sliding ? (abs_p % kv_cap) : abs_p;
                            host_unpack_vhf_row(kvv + ((size_t)kvh * kv_cap + slot) * hd * 2u, hd, v_tmp);
                            for (uint32_t d = 0u; d < hd; d++) oh[d] += w * v_tmp[d];
                        }
                    }
                }

                host_quantize_act_q8_single(attn_out, q_dim);
                host_run_q8_gemv_hvx(slab + L->o_qs_off, (const uint16_t *)(slab + L->o_sc_off), H.h, q_dim, o_buf, sc_pad64);
                host_rmsnorm_f32(o_buf, (const float *)(slab + L->post_attn_ln_off), H.h, H.rms_norm_eps, norm_buf);
                for (uint32_t i = 0u; i < H.h; i++) h_buf[i] += norm_buf[i];

                host_rmsnorm_f32(h_buf, (const float *)(slab + L->pre_ffn_ln_off), H.h, H.rms_norm_eps, norm_buf);
                host_quantize_act_q8_single(norm_buf, H.h);
                host_run_q8_gemv_hvx(slab + L->gate_qs_off, (const uint16_t *)(slab + L->gate_sc_off), H.inter, H.h, gate_buf, sc_pad64);
                host_run_q8_gemv_hvx(slab + L->up_qs_off,   (const uint16_t *)(slab + L->up_sc_off),   H.inter, H.h, up_buf,   sc_pad64);
                for (uint32_t i = 0u; i < H.inter; i++) {
                    float g = gate_buf[i];
                    float inner = 0.7978845608f * (g + 0.044715f * g * g * g);
                    gate_buf[i] = 0.5f * g * (1.0f + tanhf(inner)) * up_buf[i];
                }
                host_quantize_act_q8_single(gate_buf, H.inter);
                host_run_q8_gemv_hvx(slab + L->down_qs_off, (const uint16_t *)(slab + L->down_sc_off), H.h, H.inter, down_buf, sc_pad64);
                host_rmsnorm_f32(down_buf, (const float *)(slab + L->post_ffn_ln_off), H.h, H.rms_norm_eps, norm_buf);
                for (uint32_t i = 0u; i < H.h; i++) h_buf[i] += norm_buf[i];
                if (L->layer_scalar != 1.0f) {
                    for (uint32_t i = 0u; i < H.h; i++) h_buf[i] *= L->layer_scalar;
                }
            }

            host_rmsnorm_f32(h_buf, (const float *)(slab + H.final_norm_off), H.h, H.rms_norm_eps, norm_buf);
            host_quantize_act_q8_single(norm_buf, H.h);

            uint32_t best_tok = 0u;
            float best_val = -INFINITY;
            uint32_t n_cand = 0u;
            if (H.use_ordered_embeddings) {
                uint32_t k_cent = H.top_k < H.num_centroids ? H.top_k : H.num_centroids;
                host_run_q8_gemv_hvx(slab + H.centroids_qs_off, (const uint16_t *)(slab + H.centroids_sc_off), H.num_centroids, H.h, cent_sc, sc_pad64);
                // Top-k centroid selection
                for (uint32_t i = 0u; i < k_cent; i++) c_ids[i] = i;
                for (uint32_t c = k_cent; c < H.num_centroids; c++) {
                    uint32_t mp = 0u;
                    for (uint32_t j = 1u; j < k_cent; j++) {
                        if (cent_sc[c_ids[j]] < cent_sc[c_ids[mp]] || (cent_sc[c_ids[j]] == cent_sc[c_ids[mp]] && c_ids[j] > c_ids[mp])) mp = j;
                    }
                    if (cent_sc[c] > cent_sc[c_ids[mp]] || (cent_sc[c] == cent_sc[c_ids[mp]] && c < c_ids[mp])) c_ids[mp] = c;
                }
                for (uint32_t ci = 0u; ci < k_cent; ci++) {
                    uint32_t cid = c_ids[ci];
                    size_t r_off = (size_t)cid * H.per_centroid;
                    host_run_q8_gemv_hvx(
                        head + (r_off << 8), head_sc + (r_off << 3),
                        H.per_centroid, 256u, cand_log + (size_t)ci * H.per_centroid, sc_pad64
                    );
                    for (uint32_t j = 0u; j < H.per_centroid; j++) {
                        float v = cand_log[(size_t)ci * H.per_centroid + j];
                        uint32_t tid_tok = tok_ord[r_off + j];
                        if (v > best_val || (v == best_val && tid_tok < best_tok)) {
                            best_val = v;
                            best_tok = tid_tok;
                        }
                    }
                }
                n_cand = k_cent * H.per_centroid;
            } else {
                host_run_q8_gemv_hvx(head, head_sc, H.vocab_size, H.h, cand_log, sc_pad64);
                n_cand = H.vocab_size;
                for (uint32_t i = 0u; i < n_cand; i++) {
                    if (cand_log[i] > best_val) { best_val = cand_log[i]; best_tok = i; }
                }
            }
            float sum_e = 0.0f;
            for (uint32_t i = 0u; i < n_cand; i++) {
                float d = cand_log[i] - best_val;
                if (d > -20.0f) sum_e += expf(d);
            }
            out_toks[step]  = best_tok;
            out_probs[step] = sum_e > 0.0f ? (1.0f / sum_e) : 0.0f;
            if (step + 1u < H.k_max) {
                host_run_q8_gemv_hvx(slab + H.post_qs_off, (const uint16_t *)(slab + H.post_sc_off), H.bh, H.h, cur_h, sc_pad64);
                tok = best_tok;
            }
        }

        write_exact(&H.k_max, 4u);
        write_exact(out_toks, (size_t)H.k_max * 4u);
        write_exact(out_probs, (size_t)H.k_max * 4u);

        free(slab); free(head); free(lm); free(kv); free(cur_h); free(rope);
        free(g_ctx.x_q8); free(g_ctx.x_sc_hf); free(g_ctx.x_sum_x8);
        free(concat_buf); free(h_buf); free(norm_buf); free(q_buf); free(attn_out);
        free(o_buf); free(gate_buf); free(up_buf); free(down_buf); free(k_tmp); free(v_tmp);
        free(scores); free(cent_sc); free(c_ids); free(cand_log);
        return 0;
    }

    // op == 8: Full Qwen3.5 Q8_G32 NPU commit + draft round on host HVX emulator
    if (op == 8u) {
        host_q35_op8_hdr_t H;
        read_exact(&H, sizeof(H));
        uint8_t *slab = (uint8_t *)xaligned_alloc(128, H.slab_bytes);
        uint8_t *lm   = (uint8_t *)xaligned_alloc(128, H.lm_bytes);
        uint8_t *kv   = (uint8_t *)xaligned_alloc(128, H.kv_bytes);
        uint32_t need_h  = H.n_commit + (H.k_max > 0u ? 1u : 0u);
        uint32_t need_cs = H.n_commit + H.k_max;
        uint32_t *ctoks  = (uint32_t *)malloc((size_t)(H.n_commit ? H.n_commit : 1u) * 4u);
        float *hiddens   = (float *)xaligned_alloc(128, (size_t)(need_h ? need_h : 1u) * H.hs * 4u);
        float *rope_cs   = (float *)xaligned_alloc(128, (size_t)(need_cs ? need_cs : 1u) * 128u * 4u);
        uint32_t *eids   = (uint32_t *)malloc((size_t)(H.n_extra ? H.n_extra : 1u) * 4u);

        read_exact(slab, H.slab_bytes);
        read_exact(lm, H.lm_bytes);
        read_exact(kv, H.kv_bytes);
        if (H.n_commit > 0u) read_exact(ctoks, (size_t)H.n_commit * 4u);
        if (need_h > 0u)     read_exact(hiddens, (size_t)need_h * H.hs * 4u);
        if (need_cs > 0u)    read_exact(rope_cs, (size_t)need_cs * 128u * 4u);
        if (H.n_extra > 0u)  read_exact(eids, (size_t)H.n_extra * 4u);

        g_ctx.x_q8         = (int8_t *)xaligned_alloc(128, 16384u);
        g_ctx.x_lo         = (int8_t *)xaligned_alloc(128, 8192u);
        g_ctx.x_hi         = (int8_t *)xaligned_alloc(128, 8192u);
        g_ctx.x_sc_hf      = (uint16_t *)xaligned_alloc(128, 1024u * 2u);
        g_ctx.x_sum_x8     = (int32_t *)xaligned_alloc(128, 1024u * 4u);
        g_ctx.xb_lohi_vtcm = (int8_t *)xaligned_alloc(128, XB_LOHI_STRIDE_BYTES);
        uint64_t __attribute__((aligned(128))) sc_pad64[16];

        uint32_t q_dim  = H.num_heads * H.head_dim;
        uint32_t kv_dim = H.num_kv_heads * H.head_dim;
        const uint16_t *lm_sc = (const uint16_t *)(lm + H.lm_sc_off);
        uint8_t *kv_k = kv;
        uint8_t *kv_v = kv + H.kv_v_off;

        float *cur_h      = (float *)xaligned_alloc(128, (size_t)H.hs * 4u);
        float *nxt_h      = (float *)xaligned_alloc(128, (size_t)H.hs * 4u);
        float *embed_buf  = (float *)xaligned_alloc(128, (size_t)H.hs * 4u);
        float *concat_buf = (float *)xaligned_alloc(128, (size_t)H.hs * 8u);
        float *x_buf      = (float *)xaligned_alloc(128, (size_t)H.hs * 4u);
        float *norm_tmp   = (float *)xaligned_alloc(128, (size_t)H.hs * 4u);
        float *qg_buf     = (float *)xaligned_alloc(128, (size_t)q_dim * 8u);
        float *q_buf      = (float *)xaligned_alloc(128, (size_t)q_dim * 4u);
        float *g_attn     = (float *)xaligned_alloc(128, (size_t)q_dim * 4u);
        float *k_buf      = (float *)xaligned_alloc(128, (size_t)kv_dim * 4u);
        float *v_buf      = (float *)xaligned_alloc(128, (size_t)kv_dim * 4u);
        float *attn_out   = (float *)xaligned_alloc(128, (size_t)q_dim * 4u);
        float *o_buf      = (float *)xaligned_alloc(128, (size_t)H.hs * 4u);
        float *mlp_gate   = (float *)xaligned_alloc(128, (size_t)H.inter * 4u);
        float *mlp_up     = (float *)xaligned_alloc(128, (size_t)H.inter * 4u);
        float *mlp_down   = (float *)xaligned_alloc(128, (size_t)H.hs * 4u);
        float *k_tmp      = (float *)xaligned_alloc(128, (size_t)H.head_dim * 4u);
        float *v_tmp      = (float *)xaligned_alloc(128, (size_t)H.head_dim * 4u);
        float *scores     = (float *)malloc((size_t)(H.kv_capacity + 1u) * 4u);
        float *pre_log    = (float *)malloc((size_t)H.shortlist_n * 4u);
        float *ext_log    = (float *)malloc((size_t)(H.n_extra ? H.n_extra : 1u) * 4u);

        uint32_t kv_len = H.kv_len0;
        for (uint32_t c = 0u; c < H.n_commit; c++) {
            mtp_dequant_q4_target_row(lm, lm_sc, ctoks[c], H.hs, H.lm_head_layout, 1.0f, embed_buf);
            host_rmsnorm_f32(embed_buf, (const float *)(slab + H.pre_fc_norm_e_off), H.hs, H.rms_norm_eps, concat_buf);
            host_rmsnorm_f32(hiddens + (size_t)c * H.hs, (const float *)(slab + H.pre_fc_norm_h_off), H.hs, H.rms_norm_eps, concat_buf + H.hs);
            host_quantize_act_q8_single(concat_buf, 2u * H.hs);
            host_run_q8_gemv_hvx(slab + H.fc_qs_off, (const uint16_t *)(slab + H.fc_sc_off), H.hs, 2u * H.hs, x_buf, sc_pad64);
            host_rmsnorm_f32(x_buf, (const float *)(slab + H.input_ln_off), H.hs, H.rms_norm_eps, norm_tmp);
            host_quantize_act_q8_single(norm_tmp, H.hs);
            host_run_q8_gemv_hvx(slab + H.k_qs_off, (const uint16_t *)(slab + H.k_sc_off), kv_dim, H.hs, k_buf, sc_pad64);
            host_run_q8_gemv_hvx(slab + H.v_qs_off, (const uint16_t *)(slab + H.v_sc_off), kv_dim, H.hs, v_buf, sc_pad64);
            const float *cos_t = rope_cs + (size_t)c * 128u;
            const float *sin_t = cos_t + 64u;
            for (uint32_t head_i = 0u; head_i < H.num_kv_heads; head_i++) {
                float *kh = k_buf + (size_t)head_i * H.head_dim;
                host_rmsnorm_f32(kh, (const float *)(slab + H.k_norm_off), H.head_dim, H.rms_norm_eps, kh);
                host_rope_head_f32(kh, H.rotary_dim, cos_t, sin_t);
                host_pack_vhf_row(kh, H.head_dim, kv_k + ((size_t)head_i * H.kv_capacity + kv_len) * H.head_dim * 2u);
                host_pack_vhf_row(v_buf + (size_t)head_i * H.head_dim, H.head_dim, kv_v + ((size_t)head_i * H.kv_capacity + kv_len) * H.head_dim * 2u);
            }
            kv_len += 1u;
        }

        uint32_t out_toks[16] = {0};
        float out_probs[16] = {0};
        uint32_t committed_kv = kv_len;
        if (H.k_max > 0u) {
            memcpy(cur_h, hiddens + (size_t)H.n_commit * H.hs, (size_t)H.hs * 4u);
            uint32_t tok = H.last_token;
            committed_kv = kv_len + 1u;
            float attn_scale = 1.0f / sqrtf((float)H.head_dim);
            uint32_t gqa = H.num_heads / H.num_kv_heads;

            for (uint32_t step = 0u; step < H.k_max; step++) {
                mtp_dequant_q4_target_row(lm, lm_sc, tok, H.hs, H.lm_head_layout, 1.0f, embed_buf);
                host_rmsnorm_f32(embed_buf, (const float *)(slab + H.pre_fc_norm_e_off), H.hs, H.rms_norm_eps, concat_buf);
                host_rmsnorm_f32(cur_h, (const float *)(slab + H.pre_fc_norm_h_off), H.hs, H.rms_norm_eps, concat_buf + H.hs);
                host_quantize_act_q8_single(concat_buf, 2u * H.hs);
                host_run_q8_gemv_hvx(slab + H.fc_qs_off, (const uint16_t *)(slab + H.fc_sc_off), H.hs, 2u * H.hs, x_buf, sc_pad64);

                host_rmsnorm_f32(x_buf, (const float *)(slab + H.input_ln_off), H.hs, H.rms_norm_eps, norm_tmp);
                host_quantize_act_q8_single(norm_tmp, H.hs);
                host_run_q8_gemv_hvx(slab + H.q_qs_off, (const uint16_t *)(slab + H.q_sc_off), q_dim * 2u, H.hs, qg_buf, sc_pad64);
                host_run_q8_gemv_hvx(slab + H.k_qs_off, (const uint16_t *)(slab + H.k_sc_off), kv_dim, H.hs, k_buf, sc_pad64);
                host_run_q8_gemv_hvx(slab + H.v_qs_off, (const uint16_t *)(slab + H.v_sc_off), kv_dim, H.hs, v_buf, sc_pad64);

                const float *cos_t = rope_cs + (size_t)(H.n_commit + step) * 128u;
                const float *sin_t = cos_t + 64u;
                for (uint32_t head_i = 0u; head_i < H.num_heads; head_i++) {
                    const float *qs = qg_buf + (size_t)head_i * (H.head_dim * 2u);
                    memcpy(g_attn + (size_t)head_i * H.head_dim, qs + H.head_dim, (size_t)H.head_dim * 4u);
                    float *qd = q_buf + (size_t)head_i * H.head_dim;
                    host_rmsnorm_f32(qs, (const float *)(slab + H.q_norm_off), H.head_dim, H.rms_norm_eps, qd);
                    host_rope_head_f32(qd, H.rotary_dim, cos_t, sin_t);
                }
                for (uint32_t head_i = 0u; head_i < H.num_kv_heads; head_i++) {
                    float *kh = k_buf + (size_t)head_i * H.head_dim;
                    host_rmsnorm_f32(kh, (const float *)(slab + H.k_norm_off), H.head_dim, H.rms_norm_eps, kh);
                    host_rope_head_f32(kh, H.rotary_dim, cos_t, sin_t);
                    host_pack_vhf_row(kh, H.head_dim, kv_k + ((size_t)head_i * H.kv_capacity + kv_len) * H.head_dim * 2u);
                    host_pack_vhf_row(v_buf + (size_t)head_i * H.head_dim, H.head_dim, kv_v + ((size_t)head_i * H.kv_capacity + kv_len) * H.head_dim * 2u);
                }
                kv_len += 1u;

                memset(attn_out, 0, (size_t)q_dim * 4u);
                for (uint32_t head_i = 0u; head_i < H.num_heads; head_i++) {
                    uint32_t kvh = head_i / gqa;
                    const float *qh = q_buf + (size_t)head_i * H.head_dim;
                    float *oh = attn_out + (size_t)head_i * H.head_dim;
                    float max_s = -INFINITY;
                    for (uint32_t t = 0u; t < kv_len; t++) {
                        host_unpack_vhf_row(kv_k + ((size_t)kvh * H.kv_capacity + t) * H.head_dim * 2u, H.head_dim, k_tmp);
                        float dot = 0.0f;
                        for (uint32_t d = 0u; d < H.head_dim; d++) dot += qh[d] * k_tmp[d];
                        scores[t] = dot * attn_scale;
                        if (scores[t] > max_s) max_s = scores[t];
                    }
                    float sum_e = 0.0f;
                    for (uint32_t t = 0u; t < kv_len; t++) {
                        scores[t] = expf(scores[t] - max_s);
                        sum_e += scores[t];
                    }
                    float inv_s = 1.0f / sum_e;
                    for (uint32_t t = 0u; t < kv_len; t++) {
                        float w = scores[t] * inv_s;
                        host_unpack_vhf_row(kv_v + ((size_t)kvh * H.kv_capacity + t) * H.head_dim * 2u, H.head_dim, v_tmp);
                        for (uint32_t d = 0u; d < H.head_dim; d++) oh[d] += w * v_tmp[d];
                    }
                    const float *gh = g_attn + (size_t)head_i * H.head_dim;
                    for (uint32_t d = 0u; d < H.head_dim; d++) oh[d] *= 1.0f / (1.0f + expf(-gh[d]));
                }

                host_quantize_act_q8_single(attn_out, q_dim);
                host_run_q8_gemv_hvx(slab + H.o_qs_off, (const uint16_t *)(slab + H.o_sc_off), H.hs, q_dim, o_buf, sc_pad64);
                for (uint32_t i = 0u; i < H.hs; i++) x_buf[i] += o_buf[i];
                host_rmsnorm_f32(x_buf, (const float *)(slab + H.post_attn_ln_off), H.hs, H.rms_norm_eps, norm_tmp);
                host_quantize_act_q8_single(norm_tmp, H.hs);
                host_run_q8_gemv_hvx(slab + H.gate_qs_off, (const uint16_t *)(slab + H.gate_sc_off), H.inter, H.hs, mlp_gate, sc_pad64);
                host_run_q8_gemv_hvx(slab + H.up_qs_off,   (const uint16_t *)(slab + H.up_sc_off),   H.inter, H.hs, mlp_up,   sc_pad64);
                for (uint32_t i = 0u; i < H.inter; i++) mlp_gate[i] = (mlp_gate[i] / (1.0f + expf(-mlp_gate[i]))) * mlp_up[i];
                host_quantize_act_q8_single(mlp_gate, H.inter);
                host_run_q8_gemv_hvx(slab + H.down_qs_off, (const uint16_t *)(slab + H.down_sc_off), H.hs, H.inter, mlp_down, sc_pad64);
                for (uint32_t i = 0u; i < H.hs; i++) x_buf[i] += mlp_down[i];
                host_rmsnorm_f32(x_buf, (const float *)(slab + H.final_norm_off), H.hs, H.rms_norm_eps, nxt_h);

                // Target Q4_G32 shortlist [0..shortlist_n) + extra_ids (legacy or striped!)
                host_quantize_act_q4_single(nxt_h, H.hs);
                host_run_q4_target_rows(lm, lm_sc, H.shortlist_n, H.hs, H.lm_head_layout, NULL, 0u, pre_log, sc_pad64);
                if (H.n_extra > 0u) {
                    host_run_q4_target_rows(lm, lm_sc, H.vocab_size, H.hs, H.lm_head_layout, eids, H.n_extra, ext_log, sc_pad64);
                }
                uint32_t best_tok = 0u;
                float best_val = -INFINITY;
                for (uint32_t i = 0u; i < H.shortlist_n; i++) {
                    if (pre_log[i] > best_val) { best_val = pre_log[i]; best_tok = i; }
                }
                for (uint32_t i = 0u; i < H.n_extra; i++) {
                    uint32_t r = eids[i];
                    if (r < H.shortlist_n || r >= H.vocab_size) continue;
                    if (ext_log[i] > best_val || (ext_log[i] == best_val && r < best_tok)) { best_val = ext_log[i]; best_tok = r; }
                }
                float sum_e = 0.0f;
                for (uint32_t i = 0u; i < H.shortlist_n; i++) {
                    float d = pre_log[i] - best_val;
                    if (d > -20.0f) sum_e += expf(d);
                }
                for (uint32_t i = 0u; i < H.n_extra; i++) {
                    uint32_t r = eids[i];
                    if (r < H.shortlist_n || r >= H.vocab_size) continue;
                    float d = ext_log[i] - best_val;
                    if (d > -20.0f) sum_e += expf(d);
                }
                out_toks[step]  = best_tok;
                out_probs[step] = sum_e > 0.0f ? (1.0f / sum_e) : 0.0f;
                tok = best_tok;
                float *tmp = cur_h; cur_h = nxt_h; nxt_h = tmp;
            }
        }

        write_exact(&H.k_max, 4u);
        write_exact(&committed_kv, 4u);
        if (H.k_max > 0u) {
            write_exact(out_toks, (size_t)H.k_max * 4u);
            write_exact(out_probs, (size_t)H.k_max * 4u);
        }
        write_exact(kv, H.kv_bytes);

        free(slab); free(lm); free(kv); free(ctoks); free(hiddens); free(rope_cs); free(eids);
        free(g_ctx.x_q8); free(g_ctx.x_lo); free(g_ctx.x_hi); free(g_ctx.x_sc_hf); free(g_ctx.x_sum_x8); free(g_ctx.xb_lohi_vtcm);
        free(cur_h); free(nxt_h); free(embed_buf); free(concat_buf); free(x_buf); free(norm_tmp);
        free(qg_buf); free(q_buf); free(g_attn); free(k_buf); free(v_buf); free(attn_out);
        free(o_buf); free(mlp_gate); free(mlp_up); free(mlp_down); free(k_tmp); free(v_tmp);
        free(scores); free(pre_log); free(ext_log);
        return 0;
    }

    return 5;
}
