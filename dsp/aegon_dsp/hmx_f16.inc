// HMX provenance:
//   All declarations, constants, tile layouts, and instruction sequences in
//   this file come exclusively from public clean-room sources (no proprietary
//   vendor SDK headers were read or used):
//   - FastRPC scalars/args: qualcomm/fastrpc inc/remote.h @ cee3789f (BSD-3)
//     and Aegon's existing DSP skeleton ABI.
//   - Power request layout (type at +0, payload at +8; {bool power_up} for
//     HVX/HMX): Aegon dsp/aegon_dsp and qualcomm/hexagon-mlir HMXPower.h
//     (BSD-3).
//   - HMX power type 13 and compute_resource_{attr_init,attr_set_hmx_param,
//     acquire,release,hmx_lock,hmx_unlock} signatures (attr >= 160 B, 256 B
//     zeroed buffer; 100000 us acquire timeout): oxstack/oxe
//     npu/oxn/dsp/open_abi/resources.h @ fd0f0088 (MIT), google/XNNPACK
//     (BSD-3), and qualcomm/hexagon-mlir HexagonAPI.cpp (BSD-3).
//   - FP16 HMX tile layouts, activation Rt = ((chunk_kt - 1) << 11) | 0x77c
//     (max 32 croutons per :deep packet), weight Rt = 2048 * chunk_kt - 1,
//     and bias scale 0x3c00 (f16 1.0): Qualcomm public Hexagon HMX
//     Programmer's Reference Manual 80-N2040-62 Rev AA.
//   - HMX instruction syntax (bias = mxmem2, mxclracc.hf, activation.hf =
//     mxmem:deep, weight.hf = mxmem, mxmem:after.hf = acc): upstream LLVM
//     a3d24e4a (Apache-2.0).

#ifndef AEGON_HMX_F16_INC
#define AEGON_HMX_F16_INC

#include <stdint.h>
#include <stddef.h>

#define HMX_TILE_BYTES          2048u
#define HMX_MAX_BATCH           128u
#define HMX_PREFILL_MIN_B       16u
#define HMX_MAX_COLS            16384u
#define HMX_MAX_NA              (HMX_MAX_BATCH / 32u)
#define HMX_MAX_RING_SLOTS      8u
#define HMX_MIN_RING_SLOTS      4u
#define HMX_WAIT_TIMEOUT_TICKS  3840000ULL

#define HMX_STEP_OK             0u
#define HMX_STEP_DISABLED       1u
#define HMX_STEP_NOT_COMPILED   2u
#define HMX_STEP_VTCM_SMALL     3u
#define HMX_STEP_NO_SYMS        4u
#define HMX_STEP_POWER_UP       5u
#define HMX_STEP_ATTR_INIT      6u
#define HMX_STEP_SET_PARAM      7u
#define HMX_STEP_ACQUIRE        8u
#define HMX_STEP_RUNTIME_OFF    9u

#define HMX_ACT_GELU_TANH       0u
#define HMX_ACT_SILU            1u
#define HMX_DTYPE_F32_RM        99u

typedef struct __attribute__((aligned(128))) {
    HVX_Vector trans_a[32];
    HVX_Vector trans_b[32];
    HVX_Vector trans_hi[32];
    HVX_Vector sc_raw[4];
    HVX_Vector v_sc[32];
} hmx_thr_scratch_t;
_Static_assert((HMX_MAX_BATCH & 31u) == 0u, "HMX_MAX_BATCH must be a multiple of 32");
_Static_assert((HMX_MAX_COLS & 1023u) == 0u, "HMX_MAX_COLS must be a multiple of 1024 for striped blk32");
_Static_assert(HMX_MIN_RING_SLOTS <= HMX_MAX_RING_SLOTS, "HMX_MIN_RING_SLOTS must not exceed HMX_MAX_RING_SLOTS");
#ifdef VTCM_HMX_SIZE
_Static_assert((VTCM_HMX_SIZE % HMX_TILE_BYTES) == 0u, "VTCM_HMX_SIZE must be a whole number of HMX tiles");
#endif

static const union {
    uint16_t h[64];
    HVX_Vector v;
} g_hmx_q4_f16_lut __attribute__((aligned(128))) = { .h = {
    0xC800u, 0xC800u,
    0xC700u, 0xC700u,
    0xC600u, 0xC600u,
    0xC500u, 0xC500u,
    0xC400u, 0xC400u,
    0xC200u, 0xC200u,
    0xC000u, 0xC000u,
    0xBC00u, 0xBC00u,
    0x0000u, 0x0000u,
    0x3C00u, 0x3C00u,
    0x4000u, 0x4000u,
    0x4200u, 0x4200u,
    0x4400u, 0x4400u,
    0x4500u, 0x4500u,
    0x4600u, 0x4600u,
    0x4700u, 0x4700u,
    0xC800u, 0xC800u, 0xC700u, 0xC700u, 0xC600u, 0xC600u, 0xC500u, 0xC500u,
    0xC400u, 0xC400u, 0xC200u, 0xC200u, 0xC000u, 0xC000u, 0xBC00u, 0xBC00u,
    0x0000u, 0x0000u, 0x3C00u, 0x3C00u, 0x4000u, 0x4000u, 0x4200u, 0x4200u,
    0x4400u, 0x4400u, 0x4500u, 0x4500u, 0x4600u, 0x4600u, 0x4700u, 0x4700u
} };
_Static_assert(sizeof(g_hmx_q4_f16_lut) == 128u, "g_hmx_q4_f16_lut must be one 128B HVX vector");

#ifndef AEGON_HMX_PACK_ONLY
static const union {
    uint16_t h[64];
    HVX_Vector v;
} g_hmx_q3_f16_lut __attribute__((aligned(128))) = { .h = {
    0xC300u, 0xC300u,
    0xC100u, 0xC100u,
    0xBE00u, 0xBE00u,
    0xB800u, 0xB800u,
    0x3800u, 0x3800u,
    0x3E00u, 0x3E00u,
    0x4100u, 0x4100u,
    0x4300u, 0x4300u,
    0x0000u, 0x0000u,
    0x0000u, 0x0000u,
    0x0000u, 0x0000u,
    0x0000u, 0x0000u,
    0x0000u, 0x0000u,
    0x0000u, 0x0000u,
    0x0000u, 0x0000u,
    0x0000u, 0x0000u,
    0xC300u, 0xC300u, 0xC100u, 0xC100u, 0xBE00u, 0xBE00u, 0xB800u, 0xB800u,
    0x3800u, 0x3800u, 0x3E00u, 0x3E00u, 0x4100u, 0x4100u, 0x4300u, 0x4300u,
    0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u,
    0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u
} };
_Static_assert(sizeof(g_hmx_q3_f16_lut) == 128u, "g_hmx_q3_f16_lut must be one 128B HVX vector");
#endif

static __attribute__((noinline)) void hmx_transpose_scales_32x8(
    const uint16_t * __restrict sc_all,
    uint32_t r0,
    uint32_t n_groups,
    uint32_t g0,
    HVX_Vector * __restrict sc_raw,
    HVX_Vector * __restrict v_sc_out
) {
    static const uint8_t k_row_perm[8] = { 0u, 8u, 16u, 24u, 4u, 12u, 20u, 28u };
    const uint16_t *base = sc_all + (size_t)r0 * n_groups + g0;
    if ((((uintptr_t)base) & 7u) == 0u) {
        uint64_t *dst64 = (uint64_t *)sc_raw;
        const size_t stride64 = (size_t)n_groups >> 2;
        const uint64_t *base64 = (const uint64_t *)base;
        for (uint32_t q = 0u; q < 4u; q++) {
            uint64_t *dq = dst64 + (size_t)q * 16u;
            for (uint32_t j = 0u; j < 8u; j++) {
                uint32_t o = (uint32_t)k_row_perm[j] + q;
                const uint64_t *src = base64 + (size_t)o * stride64;
                dq[2u * j + 0u] = src[0];
                dq[2u * j + 1u] = src[1];
            }
        }
    } else {
        uint16_t *dst16 = (uint16_t *)sc_raw;
        for (uint32_t q = 0u; q < 4u; q++) {
            uint16_t *dq = dst16 + (size_t)q * 64u;
            for (uint32_t j = 0u; j < 8u; j++) {
                uint32_t o = (uint32_t)k_row_perm[j] + q;
                const uint16_t *src = base + (size_t)o * n_groups;
                for (uint32_t k = 0u; k < 8u; k++) dq[8u * j + k] = src[k];
            }
        }
    }

    HVX_Vector s0 = sc_raw[0];
    HVX_Vector s1 = sc_raw[1];
    HVX_Vector s2 = sc_raw[2];
    HVX_Vector s3 = sc_raw[3];

    HVX_VectorPair a  = Q6_W_vshuff_VVR(s1, s0, -2);
    HVX_VectorPair b  = Q6_W_vshuff_VVR(s3, s2, -2);
    HVX_VectorPair c0 = Q6_W_vshuff_VVR(Q6_V_lo_W(b), Q6_V_lo_W(a), -4);
    HVX_VectorPair c1 = Q6_W_vshuff_VVR(Q6_V_hi_W(b), Q6_V_hi_W(a), -4);
    HVX_VectorPair d0 = Q6_W_vshuff_VVR(Q6_V_lo_W(c1), Q6_V_lo_W(c0), -8);
    HVX_VectorPair d1 = Q6_W_vshuff_VVR(Q6_V_hi_W(c1), Q6_V_hi_W(c0), -8);
    HVX_VectorPair e0 = Q6_W_vshuff_VVR(Q6_V_hi_W(d0), Q6_V_lo_W(d0), -16);
    HVX_VectorPair e1 = Q6_W_vshuff_VVR(Q6_V_hi_W(d1), Q6_V_lo_W(d1), -16);
    HVX_VectorPair f0 = Q6_W_vshuff_VVR(Q6_V_lo_W(e1), Q6_V_lo_W(e0), -32);
    HVX_VectorPair f1 = Q6_W_vshuff_VVR(Q6_V_hi_W(e1), Q6_V_hi_W(e0), -32);

    HVX_VectorPair g01 = Q6_W_vshuff_VVR(Q6_V_lo_W(f0), Q6_V_lo_W(f0), -2);
    HVX_VectorPair g23 = Q6_W_vshuff_VVR(Q6_V_hi_W(f0), Q6_V_hi_W(f0), -2);
    HVX_VectorPair g45 = Q6_W_vshuff_VVR(Q6_V_lo_W(f1), Q6_V_lo_W(f1), -2);
    HVX_VectorPair g67 = Q6_W_vshuff_VVR(Q6_V_hi_W(f1), Q6_V_hi_W(f1), -2);

    v_sc_out[0] = Q6_V_lo_W(g01);
    v_sc_out[1] = Q6_V_hi_W(g01);
    v_sc_out[2] = Q6_V_lo_W(g23);
    v_sc_out[3] = Q6_V_hi_W(g23);
    v_sc_out[4] = Q6_V_lo_W(g45);
    v_sc_out[5] = Q6_V_hi_W(g45);
    v_sc_out[6] = Q6_V_lo_W(g67);
    v_sc_out[7] = Q6_V_hi_W(g67);
}

static __attribute__((noinline)) void hmx_transpose_32x128_stage12(
    const uint8_t * __restrict qs_base,
    size_t q_stride,
    HVX_Vector * __restrict trans_a,
    HVX_Vector * __restrict trans_b
) {
    const uint32_t aligned = ((((uintptr_t)qs_base) | q_stride) & 127u) == 0u;
    const uint8_t *p = qs_base;
    if (aligned) {
#ifdef __hexagon__
        _Pragma("clang loop unroll(disable)")
#endif
        for (uint32_t i = 0u; i < 16u; i++) {
            HVX_Vector v0 = *(const HVX_Vector *)p;
            p += q_stride;
            HVX_Vector v1 = *(const HVX_Vector *)p;
            p += q_stride;
            HVX_VectorPair pr = Q6_W_vshuff_VVR(v1, v0, -2);
            trans_a[i]       = Q6_V_lo_W(pr);
            trans_a[16u + i] = Q6_V_hi_W(pr);
        }
    } else {
#ifdef __hexagon__
        _Pragma("clang loop unroll(disable)")
#endif
        for (uint32_t i = 0u; i < 16u; i++) {
            HVX_Vector v0 = hvx_load_unaligned(p);
            p += q_stride;
            HVX_Vector v1 = hvx_load_unaligned(p);
            p += q_stride;
            HVX_VectorPair pr = Q6_W_vshuff_VVR(v1, v0, -2);
            trans_a[i]       = Q6_V_lo_W(pr);
            trans_a[16u + i] = Q6_V_hi_W(pr);
        }
    }
    for (uint32_t half = 0u; half < 2u; half++) {
        const HVX_Vector *a_h = trans_a + half * 16u;
        HVX_Vector *b_h = trans_b + half * 16u;
#ifdef __hexagon__
        _Pragma("clang loop unroll(disable)")
#endif
        for (uint32_t i = 0u; i < 8u; i++) {
            HVX_VectorPair pr = Q6_W_vshuff_VVR(a_h[2u * i + 1u], a_h[2u * i], -4);
            b_h[i]      = Q6_V_lo_W(pr);
            b_h[8u + i] = Q6_V_hi_W(pr);
        }
    }
}

static __attribute__((always_inline)) inline void hmx_expand_tvec_4out(
    HVX_Vector t,
    HVX_Vector v_0f,
    HVX_Vector v_lut,
    HVX_Vector v_sc,
    HVX_Vector * __restrict dst_v,
    uint32_t p0
) {
    HVX_Vector t_lo = Q6_V_vand_VV(t, v_0f);
    HVX_Vector t_hi = Q6_Vub_vlsr_VubR(t, 4);
    HVX_VectorPair sh = Q6_W_vshuff_VVR(t_hi, t_lo, -1);
    HVX_VectorPair w0 = Q6_Wh_vlut16_VbVhI(Q6_V_lo_W(sh), v_lut, 0);
    HVX_VectorPair w1 = Q6_Wh_vlut16_VbVhI(Q6_V_hi_W(sh), v_lut, 0);

    dst_v[p0 + 0u] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(w0), v_sc));
    dst_v[p0 + 8u] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(w0), v_sc));
    dst_v[p0 + 1u] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(w1), v_sc));
    dst_v[p0 + 9u] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(w1), v_sc));
}

static __attribute__((noinline)) void hmx_expand_q4_plain_8g(
    HVX_Vector * __restrict dst_tiles_v,
    const uint8_t * __restrict qs_base,
    size_t q_stride,
    const uint16_t * __restrict sc_all,
    uint32_t r0,
    uint32_t n_groups,
    uint32_t g0,
    hmx_thr_scratch_t * __restrict scr
) {
    hmx_transpose_scales_32x8(sc_all, r0, n_groups, g0, scr->sc_raw, scr->v_sc);
    hmx_transpose_32x128_stage12(qs_base, q_stride, scr->trans_a, scr->trans_b);

    const HVX_Vector v_0f  = Q6_Vb_vsplat_R(0x0f);
    const HVX_Vector v_lut = g_hmx_q4_f16_lut.v;

    for (uint32_t qtr = 0u; qtr < 4u; qtr++) {
        const HVX_Vector *b_q = scr->trans_b + qtr * 8u;
        HVX_VectorPair p0 = Q6_W_vshuff_VVR(b_q[1], b_q[0], -8);
        HVX_VectorPair p1 = Q6_W_vshuff_VVR(b_q[3], b_q[2], -8);
        HVX_VectorPair p2 = Q6_W_vshuff_VVR(b_q[5], b_q[4], -8);
        HVX_VectorPair p3 = Q6_W_vshuff_VVR(b_q[7], b_q[6], -8);

        {
            uint32_t gg = qtr * 2u;
            HVX_Vector v_sc = scr->v_sc[gg];
            HVX_Vector *tile_v = dst_tiles_v + gg * 16u;
            HVX_VectorPair e0 = Q6_W_vshuff_VVR(Q6_V_lo_W(p1), Q6_V_lo_W(p0), -16);
            HVX_VectorPair e1 = Q6_W_vshuff_VVR(Q6_V_lo_W(p3), Q6_V_lo_W(p2), -16);
            HVX_VectorPair t01 = Q6_W_vshuff_VVR(Q6_V_lo_W(e1), Q6_V_lo_W(e0), -32);
            HVX_VectorPair t23 = Q6_W_vshuff_VVR(Q6_V_hi_W(e1), Q6_V_hi_W(e0), -32);
            hmx_expand_tvec_4out(Q6_V_lo_W(t01), v_0f, v_lut, v_sc, tile_v, 0u);
            hmx_expand_tvec_4out(Q6_V_hi_W(t01), v_0f, v_lut, v_sc, tile_v, 2u);
            hmx_expand_tvec_4out(Q6_V_lo_W(t23), v_0f, v_lut, v_sc, tile_v, 4u);
            hmx_expand_tvec_4out(Q6_V_hi_W(t23), v_0f, v_lut, v_sc, tile_v, 6u);
        }
        {
            uint32_t gg = qtr * 2u + 1u;
            HVX_Vector v_sc = scr->v_sc[gg];
            HVX_Vector *tile_v = dst_tiles_v + gg * 16u;
            HVX_VectorPair e0 = Q6_W_vshuff_VVR(Q6_V_hi_W(p1), Q6_V_hi_W(p0), -16);
            HVX_VectorPair e1 = Q6_W_vshuff_VVR(Q6_V_hi_W(p3), Q6_V_hi_W(p2), -16);
            HVX_VectorPair t01 = Q6_W_vshuff_VVR(Q6_V_lo_W(e1), Q6_V_lo_W(e0), -32);
            HVX_VectorPair t23 = Q6_W_vshuff_VVR(Q6_V_hi_W(e1), Q6_V_hi_W(e0), -32);
            hmx_expand_tvec_4out(Q6_V_lo_W(t01), v_0f, v_lut, v_sc, tile_v, 0u);
            hmx_expand_tvec_4out(Q6_V_hi_W(t01), v_0f, v_lut, v_sc, tile_v, 2u);
            hmx_expand_tvec_4out(Q6_V_lo_W(t23), v_0f, v_lut, v_sc, tile_v, 4u);
            hmx_expand_tvec_4out(Q6_V_hi_W(t23), v_0f, v_lut, v_sc, tile_v, 6u);
        }
    }
}

static __attribute__((noinline)) void hmx_expand_q4_stripe_blk32(
    HVX_Vector * __restrict dst_tiles_v,
    const uint8_t * __restrict qs_base,
    size_t q_stride,
    const uint16_t * __restrict sc_all,
    uint32_t r0,
    uint32_t n_groups,
    uint32_t g0,
    hmx_thr_scratch_t * __restrict scr
) {
    for (uint32_t c = 0u; c < 4u; c++) {
        hmx_transpose_scales_32x8(sc_all, r0, n_groups, g0 + c * 8u, scr->sc_raw, scr->v_sc + c * 8u);
    }

    const HVX_Vector v_0f  = Q6_Vb_vsplat_R(0x0f);
    const HVX_Vector v_lut = g_hmx_q4_f16_lut.v;

#ifdef __hexagon__
    _Pragma("clang loop unroll(disable)")
#endif
    for (uint32_t w = 0u; w < 4u; w++) {
        uint32_t p0 = w * 2u;
        hmx_transpose_32x128_stage12(qs_base + (size_t)w * 128u, q_stride, scr->trans_a, scr->trans_b);

        for (uint32_t qtr = 0u; qtr < 4u; qtr++) {
            const HVX_Vector *b_q = scr->trans_b + qtr * 8u;
            HVX_VectorPair p_0 = Q6_W_vshuff_VVR(b_q[1], b_q[0], -8);
            HVX_VectorPair p_1 = Q6_W_vshuff_VVR(b_q[3], b_q[2], -8);
            HVX_VectorPair p_2 = Q6_W_vshuff_VVR(b_q[5], b_q[4], -8);
            HVX_VectorPair p_3 = Q6_W_vshuff_VVR(b_q[7], b_q[6], -8);

            {
                uint32_t gb = qtr * 8u;
                HVX_VectorPair e0 = Q6_W_vshuff_VVR(Q6_V_lo_W(p_1), Q6_V_lo_W(p_0), -16);
                HVX_VectorPair e1 = Q6_W_vshuff_VVR(Q6_V_lo_W(p_3), Q6_V_lo_W(p_2), -16);
                HVX_VectorPair t01 = Q6_W_vshuff_VVR(Q6_V_lo_W(e1), Q6_V_lo_W(e0), -32);
                HVX_VectorPair t23 = Q6_W_vshuff_VVR(Q6_V_hi_W(e1), Q6_V_hi_W(e0), -32);
                hmx_expand_tvec_4out(Q6_V_lo_W(t01), v_0f, v_lut, scr->v_sc[gb + 0u], dst_tiles_v + (gb + 0u) * 16u, p0);
                hmx_expand_tvec_4out(Q6_V_hi_W(t01), v_0f, v_lut, scr->v_sc[gb + 1u], dst_tiles_v + (gb + 1u) * 16u, p0);
                hmx_expand_tvec_4out(Q6_V_lo_W(t23), v_0f, v_lut, scr->v_sc[gb + 2u], dst_tiles_v + (gb + 2u) * 16u, p0);
                hmx_expand_tvec_4out(Q6_V_hi_W(t23), v_0f, v_lut, scr->v_sc[gb + 3u], dst_tiles_v + (gb + 3u) * 16u, p0);
            }
            {
                uint32_t gb = qtr * 8u + 4u;
                HVX_VectorPair e0 = Q6_W_vshuff_VVR(Q6_V_hi_W(p_1), Q6_V_hi_W(p_0), -16);
                HVX_VectorPair e1 = Q6_W_vshuff_VVR(Q6_V_hi_W(p_3), Q6_V_hi_W(p_2), -16);
                HVX_VectorPair t01 = Q6_W_vshuff_VVR(Q6_V_lo_W(e1), Q6_V_lo_W(e0), -32);
                HVX_VectorPair t23 = Q6_W_vshuff_VVR(Q6_V_hi_W(e1), Q6_V_hi_W(e0), -32);
                hmx_expand_tvec_4out(Q6_V_lo_W(t01), v_0f, v_lut, scr->v_sc[gb + 0u], dst_tiles_v + (gb + 0u) * 16u, p0);
                hmx_expand_tvec_4out(Q6_V_hi_W(t01), v_0f, v_lut, scr->v_sc[gb + 1u], dst_tiles_v + (gb + 1u) * 16u, p0);
                hmx_expand_tvec_4out(Q6_V_lo_W(t23), v_0f, v_lut, scr->v_sc[gb + 2u], dst_tiles_v + (gb + 2u) * 16u, p0);
                hmx_expand_tvec_4out(Q6_V_hi_W(t23), v_0f, v_lut, scr->v_sc[gb + 3u], dst_tiles_v + (gb + 3u) * 16u, p0);
            }
        }
    }
}

static __attribute__((noinline)) void hmx_expand_q4_stripe_tail16(
    HVX_Vector * __restrict dst_tiles_v,
    const uint8_t * __restrict qs_base,
    size_t q_stride,
    const uint16_t * __restrict sc_all,
    uint32_t r0,
    uint32_t n_groups,
    uint32_t g0,
    hmx_thr_scratch_t * __restrict scr
) {
    hmx_transpose_scales_32x8(sc_all, r0, n_groups, g0 + 0u, scr->sc_raw, scr->v_sc + 0u);
    hmx_transpose_scales_32x8(sc_all, r0, n_groups, g0 + 8u, scr->sc_raw, scr->v_sc + 8u);

    const HVX_Vector v_0f  = Q6_Vb_vsplat_R(0x0f);
    const HVX_Vector v_lut = g_hmx_q4_f16_lut.v;

#ifdef __hexagon__
    _Pragma("clang loop unroll(disable)")
#endif
    for (uint32_t v_idx = 0u; v_idx < 2u; v_idx++) {
        hmx_transpose_32x128_stage12(qs_base + (size_t)v_idx * 128u, q_stride, scr->trans_a, scr->trans_b);

        for (uint32_t qtr = 0u; qtr < 4u; qtr++) {
            uint32_t w = v_idx * 2u + (qtr >> 1);
            uint32_t p0 = w * 2u;
            uint32_t gb0 = (qtr & 1u) * 8u;

            const HVX_Vector *b_q = scr->trans_b + qtr * 8u;
            HVX_VectorPair p_0 = Q6_W_vshuff_VVR(b_q[1], b_q[0], -8);
            HVX_VectorPair p_1 = Q6_W_vshuff_VVR(b_q[3], b_q[2], -8);
            HVX_VectorPair p_2 = Q6_W_vshuff_VVR(b_q[5], b_q[4], -8);
            HVX_VectorPair p_3 = Q6_W_vshuff_VVR(b_q[7], b_q[6], -8);

            {
                uint32_t gb = gb0;
                HVX_VectorPair e0 = Q6_W_vshuff_VVR(Q6_V_lo_W(p_1), Q6_V_lo_W(p_0), -16);
                HVX_VectorPair e1 = Q6_W_vshuff_VVR(Q6_V_lo_W(p_3), Q6_V_lo_W(p_2), -16);
                HVX_VectorPair t01 = Q6_W_vshuff_VVR(Q6_V_lo_W(e1), Q6_V_lo_W(e0), -32);
                HVX_VectorPair t23 = Q6_W_vshuff_VVR(Q6_V_hi_W(e1), Q6_V_hi_W(e0), -32);
                hmx_expand_tvec_4out(Q6_V_lo_W(t01), v_0f, v_lut, scr->v_sc[gb + 0u], dst_tiles_v + (gb + 0u) * 16u, p0);
                hmx_expand_tvec_4out(Q6_V_hi_W(t01), v_0f, v_lut, scr->v_sc[gb + 1u], dst_tiles_v + (gb + 1u) * 16u, p0);
                hmx_expand_tvec_4out(Q6_V_lo_W(t23), v_0f, v_lut, scr->v_sc[gb + 2u], dst_tiles_v + (gb + 2u) * 16u, p0);
                hmx_expand_tvec_4out(Q6_V_hi_W(t23), v_0f, v_lut, scr->v_sc[gb + 3u], dst_tiles_v + (gb + 3u) * 16u, p0);
            }
            {
                uint32_t gb = gb0 + 4u;
                HVX_VectorPair e0 = Q6_W_vshuff_VVR(Q6_V_hi_W(p_1), Q6_V_hi_W(p_0), -16);
                HVX_VectorPair e1 = Q6_W_vshuff_VVR(Q6_V_hi_W(p_3), Q6_V_hi_W(p_2), -16);
                HVX_VectorPair t01 = Q6_W_vshuff_VVR(Q6_V_lo_W(e1), Q6_V_lo_W(e0), -32);
                HVX_VectorPair t23 = Q6_W_vshuff_VVR(Q6_V_hi_W(e1), Q6_V_hi_W(e0), -32);
                hmx_expand_tvec_4out(Q6_V_lo_W(t01), v_0f, v_lut, scr->v_sc[gb + 0u], dst_tiles_v + (gb + 0u) * 16u, p0);
                hmx_expand_tvec_4out(Q6_V_hi_W(t01), v_0f, v_lut, scr->v_sc[gb + 1u], dst_tiles_v + (gb + 1u) * 16u, p0);
                hmx_expand_tvec_4out(Q6_V_lo_W(t23), v_0f, v_lut, scr->v_sc[gb + 2u], dst_tiles_v + (gb + 2u) * 16u, p0);
                hmx_expand_tvec_4out(Q6_V_hi_W(t23), v_0f, v_lut, scr->v_sc[gb + 3u], dst_tiles_v + (gb + 3u) * 16u, p0);
            }
        }
    }
}

static __attribute__((noinline)) void hmx_expand_q4_32rows_kchunk(
    void * __restrict dst_tiles,
    const uint8_t * __restrict qs_all,
    const uint16_t * __restrict sc_all,
    uint32_t r0,
    uint32_t cols,
    uint32_t k0,
    uint32_t k_len,
    uint32_t striped,
    hmx_thr_scratch_t * __restrict scr
) {
    const size_t q_stride = (size_t)(cols >> 1);
    const uint32_t n_groups = cols >> 5;
    const uint32_t g_start = k0 >> 5;
    const uint32_t n_hvx = k_len >> 8;
    const uint8_t *qs_r0 = qs_all + (size_t)r0 * q_stride + (size_t)(k0 >> 1);
    HVX_Vector *dst_v = (HVX_Vector *)dst_tiles;

    if (!striped) {
        for (uint32_t h = 0u; h < n_hvx; h++) {
            hmx_expand_q4_plain_8g(
                dst_v + (size_t)h * (8u * 16u),
                qs_r0 + (size_t)h * 128u,
                q_stride, sc_all, r0, n_groups, g_start + h * 8u, scr
            );
        }
        return;
    }

    uint32_t n_blk32 = n_hvx >> 2;
    size_t byte_off = 0u;
    uint32_t g_cur = g_start;
    uint32_t t_cur = 0u;

    for (uint32_t b = 0u; b < n_blk32; b++) {
        hmx_expand_q4_stripe_blk32(
            dst_v + (size_t)t_cur * 16u,
            qs_r0 + byte_off,
            q_stride, sc_all, r0, n_groups, g_cur, scr
        );
        byte_off += 512u;
        g_cur += 32u;
        t_cur += 32u;
    }
    if ((n_hvx & 2u) != 0u) {
        hmx_expand_q4_stripe_tail16(
            dst_v + (size_t)t_cur * 16u,
            qs_r0 + byte_off,
            q_stride, sc_all, r0, n_groups, g_cur, scr
        );
        byte_off += 256u;
        g_cur += 16u;
        t_cur += 16u;
    }
    if ((n_hvx & 1u) != 0u) {
        hmx_expand_q4_plain_8g(
            dst_v + (size_t)t_cur * 16u,
            qs_r0 + byte_off,
            q_stride, sc_all, r0, n_groups, g_cur, scr
        );
    }
}

#ifndef AEGON_HMX_PACK_ONLY
static __attribute__((noinline)) void hmx_transpose_32x128_q3_hi1_stage12(
    const uint8_t * __restrict hi_base,
    size_t hi_stride,
    uint32_t hi_half,
    uint32_t safe64,
    HVX_Vector * __restrict trans_a,
    HVX_Vector * __restrict trans_b
) {
    const HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    const uint32_t aligned = (!safe64) && ((((uintptr_t)hi_base) | hi_stride) & 127u) == 0u;
    const uint8_t *p = hi_base;

    if (safe64) {
        uint8_t *tmp0 = (uint8_t *)&trans_b[0];
        uint8_t *tmp1 = (uint8_t *)&trans_b[1];
        __builtin_memset(tmp0 + 64u, 0, 64u);
        __builtin_memset(tmp1 + 64u, 0, 64u);
#ifdef __hexagon__
        _Pragma("clang loop unroll(disable)")
#endif
        for (uint32_t i = 0u; i < 16u; i++) {
            __builtin_memcpy(tmp0, p, 64u);
            p += hi_stride;
            __builtin_memcpy(tmp1, p, 64u);
            p += hi_stride;
            HVX_VectorPair hu0 = hvx_q3_unpack_hi1(trans_b[0], v_0f);
            HVX_VectorPair hu1 = hvx_q3_unpack_hi1(trans_b[1], v_0f);
            HVX_VectorPair pr = Q6_W_vshuff_VVR(Q6_V_lo_W(hu1), Q6_V_lo_W(hu0), -2);
            trans_a[i]       = Q6_V_lo_W(pr);
            trans_a[16u + i] = Q6_V_hi_W(pr);
        }
    } else if (aligned) {
#ifdef __hexagon__
        _Pragma("clang loop unroll(disable)")
#endif
        for (uint32_t i = 0u; i < 16u; i++) {
            HVX_VectorPair hu0 = hvx_q3_unpack_hi1(*(const HVX_Vector *)p, v_0f);
            p += hi_stride;
            HVX_VectorPair hu1 = hvx_q3_unpack_hi1(*(const HVX_Vector *)p, v_0f);
            p += hi_stride;
            HVX_Vector v0 = hi_half ? Q6_V_hi_W(hu0) : Q6_V_lo_W(hu0);
            HVX_Vector v1 = hi_half ? Q6_V_hi_W(hu1) : Q6_V_lo_W(hu1);
            HVX_VectorPair pr = Q6_W_vshuff_VVR(v1, v0, -2);
            trans_a[i]       = Q6_V_lo_W(pr);
            trans_a[16u + i] = Q6_V_hi_W(pr);
        }
    } else {
#ifdef __hexagon__
        _Pragma("clang loop unroll(disable)")
#endif
        for (uint32_t i = 0u; i < 16u; i++) {
            HVX_VectorPair hu0 = hvx_q3_unpack_hi1(hvx_load_unaligned(p), v_0f);
            p += hi_stride;
            HVX_VectorPair hu1 = hvx_q3_unpack_hi1(hvx_load_unaligned(p), v_0f);
            p += hi_stride;
            HVX_Vector v0 = hi_half ? Q6_V_hi_W(hu0) : Q6_V_lo_W(hu0);
            HVX_Vector v1 = hi_half ? Q6_V_hi_W(hu1) : Q6_V_lo_W(hu1);
            HVX_VectorPair pr = Q6_W_vshuff_VVR(v1, v0, -2);
            trans_a[i]       = Q6_V_lo_W(pr);
            trans_a[16u + i] = Q6_V_hi_W(pr);
        }
    }

    for (uint32_t half = 0u; half < 2u; half++) {
        const HVX_Vector *a_h = trans_a + half * 16u;
        HVX_Vector *b_h = trans_b + half * 16u;
#ifdef __hexagon__
        _Pragma("clang loop unroll(disable)")
#endif
        for (uint32_t i = 0u; i < 8u; i++) {
            HVX_VectorPair pr = Q6_W_vshuff_VVR(a_h[2u * i + 1u], a_h[2u * i], -4);
            b_h[i]      = Q6_V_lo_W(pr);
            b_h[8u + i] = Q6_V_hi_W(pr);
        }
    }
}

static __attribute__((noinline)) void hmx_transpose_qtr_8v(
    const HVX_Vector * __restrict b_q,
    HVX_Vector * __restrict out8
) {
    HVX_VectorPair p0 = Q6_W_vshuff_VVR(b_q[1], b_q[0], -8);
    HVX_VectorPair p1 = Q6_W_vshuff_VVR(b_q[3], b_q[2], -8);
    HVX_VectorPair p2 = Q6_W_vshuff_VVR(b_q[5], b_q[4], -8);
    HVX_VectorPair p3 = Q6_W_vshuff_VVR(b_q[7], b_q[6], -8);

    HVX_VectorPair e0  = Q6_W_vshuff_VVR(Q6_V_lo_W(p1), Q6_V_lo_W(p0), -16);
    HVX_VectorPair e1  = Q6_W_vshuff_VVR(Q6_V_lo_W(p3), Q6_V_lo_W(p2), -16);
    HVX_VectorPair t01 = Q6_W_vshuff_VVR(Q6_V_lo_W(e1), Q6_V_lo_W(e0), -32);
    HVX_VectorPair t23 = Q6_W_vshuff_VVR(Q6_V_hi_W(e1), Q6_V_hi_W(e0), -32);
    out8[0] = Q6_V_lo_W(t01);
    out8[1] = Q6_V_hi_W(t01);
    out8[2] = Q6_V_lo_W(t23);
    out8[3] = Q6_V_hi_W(t23);

    HVX_VectorPair e2  = Q6_W_vshuff_VVR(Q6_V_hi_W(p1), Q6_V_hi_W(p0), -16);
    HVX_VectorPair e3  = Q6_W_vshuff_VVR(Q6_V_hi_W(p3), Q6_V_hi_W(p2), -16);
    HVX_VectorPair t45 = Q6_W_vshuff_VVR(Q6_V_lo_W(e3), Q6_V_lo_W(e2), -32);
    HVX_VectorPair t67 = Q6_W_vshuff_VVR(Q6_V_hi_W(e3), Q6_V_hi_W(e2), -32);
    out8[4] = Q6_V_lo_W(t45);
    out8[5] = Q6_V_hi_W(t45);
    out8[6] = Q6_V_lo_W(t67);
    out8[7] = Q6_V_hi_W(t67);
}

static __attribute__((always_inline)) inline void hmx_expand_q3_tvec_8out(
    HVX_Vector t_lo,
    HVX_Vector t_hi,
    HVX_Vector v_03,
    HVX_Vector v_04,
    HVX_Vector v_zero,
    HVX_Vector v_lut,
    HVX_Vector v_sc,
    HVX_Vector * __restrict dst_v,
    uint32_t p0
) {
    HVX_Vector w0, w1, w2, w3;
    hvx_q3_unpack4(t_lo, t_hi, v_03, v_04, v_zero, &w0, &w1, &w2, &w3);
    HVX_VectorPair sh02 = Q6_W_vshuff_VVR(w2, w0, -1);
    HVX_VectorPair sh13 = Q6_W_vshuff_VVR(w3, w1, -1);
    HVX_VectorPair f0 = Q6_Wh_vlut16_VbVhI(Q6_V_lo_W(sh02), v_lut, 0);
    HVX_VectorPair f1 = Q6_Wh_vlut16_VbVhI(Q6_V_hi_W(sh02), v_lut, 0);
    HVX_VectorPair f2 = Q6_Wh_vlut16_VbVhI(Q6_V_lo_W(sh13), v_lut, 0);
    HVX_VectorPair f3 = Q6_Wh_vlut16_VbVhI(Q6_V_hi_W(sh13), v_lut, 0);

    dst_v[p0 + 0u]  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(f0), v_sc));
    dst_v[p0 + 8u]  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(f0), v_sc));
    dst_v[p0 + 1u]  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(f1), v_sc));
    dst_v[p0 + 9u]  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(f1), v_sc));
    dst_v[p0 + 4u]  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(f2), v_sc));
    dst_v[p0 + 12u] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(f2), v_sc));
    dst_v[p0 + 5u]  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(f3), v_sc));
    dst_v[p0 + 13u] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(f3), v_sc));
}

static __attribute__((noinline)) void hmx_expand_q3_plain_16g(
    HVX_Vector * __restrict dst_tiles_v,
    const uint8_t * __restrict lo2_base,
    size_t lo2_stride,
    const uint8_t * __restrict hi1_base,
    size_t hi1_stride,
    uint32_t hi_half,
    uint32_t safe64,
    const uint16_t * __restrict sc_all,
    uint32_t r0,
    uint32_t n_groups,
    uint32_t g0,
    hmx_thr_scratch_t * __restrict scr
) {
    hmx_transpose_scales_32x8(sc_all, r0, n_groups, g0 + 0u, scr->sc_raw, scr->v_sc + 0u);
    hmx_transpose_scales_32x8(sc_all, r0, n_groups, g0 + 8u, scr->sc_raw, scr->v_sc + 8u);
    hmx_transpose_32x128_stage12(lo2_base, lo2_stride, scr->trans_a, scr->trans_b);
    hmx_transpose_32x128_q3_hi1_stage12(hi1_base, hi1_stride, hi_half, safe64, scr->trans_a, scr->trans_hi);

    const HVX_Vector v_03   = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_04   = Q6_Vb_vsplat_R(0x04);
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_lut  = g_hmx_q3_f16_lut.v;

#ifdef __hexagon__
    _Pragma("clang loop unroll(disable)")
#endif
    for (uint32_t qtr = 0u; qtr < 4u; qtr++) {
        hmx_transpose_qtr_8v(scr->trans_b  + qtr * 8u, scr->trans_a + 0u);
        hmx_transpose_qtr_8v(scr->trans_hi + qtr * 8u, scr->trans_a + 8u);
#ifdef __hexagon__
        _Pragma("clang loop unroll(disable)")
#endif
        for (uint32_t k = 0u; k < 8u; k++) {
            uint32_t gg = qtr * 4u + (k >> 1);
            uint32_t p0 = (k & 1u) * 2u;
            hmx_expand_q3_tvec_8out(
                scr->trans_a[k], scr->trans_a[8u + k],
                v_03, v_04, v_zero, v_lut,
                scr->v_sc[gg], dst_tiles_v + gg * 16u, p0
            );
        }
    }
}

static __attribute__((noinline)) void hmx_expand_q3_stripe_blk32(
    HVX_Vector * __restrict dst_tiles_v,
    const uint8_t * __restrict lo2_base,
    size_t lo2_stride,
    const uint8_t * __restrict hi1_base,
    size_t hi1_stride,
    const uint16_t * __restrict sc_all,
    uint32_t r0,
    uint32_t n_groups,
    uint32_t g0,
    hmx_thr_scratch_t * __restrict scr
) {
    for (uint32_t c = 0u; c < 4u; c++) {
        hmx_transpose_scales_32x8(sc_all, r0, n_groups, g0 + c * 8u, scr->sc_raw, scr->v_sc + c * 8u);
    }

    const HVX_Vector v_03   = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_04   = Q6_Vb_vsplat_R(0x04);
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_lut  = g_hmx_q3_f16_lut.v;

#ifdef __hexagon__
    _Pragma("clang loop unroll(disable)")
#endif
    for (uint32_t w = 0u; w < 2u; w++) {
        uint32_t p0 = w * 2u;
        hmx_transpose_32x128_stage12(lo2_base + (size_t)w * 128u, lo2_stride, scr->trans_a, scr->trans_b);
        hmx_transpose_32x128_q3_hi1_stage12(hi1_base, hi1_stride, w, 0u, scr->trans_a, scr->trans_hi);

#ifdef __hexagon__
        _Pragma("clang loop unroll(disable)")
#endif
        for (uint32_t qtr = 0u; qtr < 4u; qtr++) {
            hmx_transpose_qtr_8v(scr->trans_b  + qtr * 8u, scr->trans_a + 0u);
            hmx_transpose_qtr_8v(scr->trans_hi + qtr * 8u, scr->trans_a + 8u);
#ifdef __hexagon__
            _Pragma("clang loop unroll(disable)")
#endif
            for (uint32_t k = 0u; k < 8u; k++) {
                uint32_t gb = qtr * 8u + k;
                hmx_expand_q3_tvec_8out(
                    scr->trans_a[k], scr->trans_a[8u + k],
                    v_03, v_04, v_zero, v_lut,
                    scr->v_sc[gb], dst_tiles_v + gb * 16u, p0
                );
            }
        }
    }
}

static __attribute__((noinline)) void hmx_expand_q3_stripe_tail16(
    HVX_Vector * __restrict dst_tiles_v,
    const uint8_t * __restrict lo2_base,
    size_t lo2_stride,
    const uint8_t * __restrict hi1_base,
    size_t hi1_stride,
    const uint16_t * __restrict sc_all,
    uint32_t r0,
    uint32_t n_groups,
    uint32_t g0,
    hmx_thr_scratch_t * __restrict scr
) {
    hmx_transpose_scales_32x8(sc_all, r0, n_groups, g0 + 0u, scr->sc_raw, scr->v_sc + 0u);
    hmx_transpose_scales_32x8(sc_all, r0, n_groups, g0 + 8u, scr->sc_raw, scr->v_sc + 8u);
    hmx_transpose_32x128_stage12(lo2_base, lo2_stride, scr->trans_a, scr->trans_b);
    hmx_transpose_32x128_q3_hi1_stage12(hi1_base, hi1_stride, 0u, 1u, scr->trans_a, scr->trans_hi);

    const HVX_Vector v_03   = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_04   = Q6_Vb_vsplat_R(0x04);
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_lut  = g_hmx_q3_f16_lut.v;

#ifdef __hexagon__
    _Pragma("clang loop unroll(disable)")
#endif
    for (uint32_t qtr = 0u; qtr < 4u; qtr++) {
        uint32_t p0  = (qtr >> 1) * 2u;
        uint32_t gb0 = (qtr & 1u) * 8u;
        hmx_transpose_qtr_8v(scr->trans_b  + qtr * 8u, scr->trans_a + 0u);
        hmx_transpose_qtr_8v(scr->trans_hi + qtr * 8u, scr->trans_a + 8u);
#ifdef __hexagon__
        _Pragma("clang loop unroll(disable)")
#endif
        for (uint32_t k = 0u; k < 8u; k++) {
            uint32_t gb = gb0 + k;
            hmx_expand_q3_tvec_8out(
                scr->trans_a[k], scr->trans_a[8u + k],
                v_03, v_04, v_zero, v_lut,
                scr->v_sc[gb], dst_tiles_v + gb * 16u, p0
            );
        }
    }
}

static __attribute__((noinline)) void hmx_expand_q3_32rows_kchunk(
    void * __restrict dst_tiles,
    const uint8_t * __restrict lo2_all,
    const uint8_t * __restrict hi1_all,
    const uint16_t * __restrict sc_all,
    uint32_t r0,
    uint32_t cols,
    uint32_t k0,
    uint32_t k_len,
    uint32_t striped,
    hmx_thr_scratch_t * __restrict scr
) {
    const size_t lo2_stride = (size_t)(cols >> 2);
    const size_t hi1_stride = (size_t)(cols >> 3);
    const uint32_t n_groups = cols >> 5;
    const uint32_t g_start = k0 >> 5;
    const uint32_t n_g16 = k_len >> 9;
    const uint8_t *lo2_r0 = lo2_all + (size_t)r0 * lo2_stride + (size_t)(k0 >> 2);
    const uint8_t *hi1_r0 = hi1_all + (size_t)r0 * hi1_stride + (size_t)(k0 >> 3);
    HVX_Vector *dst_v = (HVX_Vector *)dst_tiles;

    uint32_t n_blk32 = n_g16 >> 1;
    if (!striped) {
        for (uint32_t b = 0u; b < n_blk32; b++) {
            uint32_t g16_0 = b * 2u;
            uint32_t g16_1 = g16_0 + 1u;
            hmx_expand_q3_plain_16g(
                dst_v + (size_t)g16_0 * (16u * 16u),
                lo2_r0 + (size_t)g16_0 * 128u, lo2_stride,
                hi1_r0 + (size_t)b * 128u, hi1_stride, 0u, 0u,
                sc_all, r0, n_groups, g_start + g16_0 * 16u, scr
            );
            hmx_expand_q3_plain_16g(
                dst_v + (size_t)g16_1 * (16u * 16u),
                lo2_r0 + (size_t)g16_1 * 128u, lo2_stride,
                hi1_r0 + (size_t)b * 128u, hi1_stride, 1u, 0u,
                sc_all, r0, n_groups, g_start + g16_1 * 16u, scr
            );
        }
        if ((n_g16 & 1u) != 0u) {
            uint32_t g16_last = n_g16 - 1u;
            hmx_expand_q3_plain_16g(
                dst_v + (size_t)g16_last * (16u * 16u),
                lo2_r0 + (size_t)g16_last * 128u, lo2_stride,
                hi1_r0 + (size_t)n_blk32 * 128u, hi1_stride, 0u, 1u,
                sc_all, r0, n_groups, g_start + g16_last * 16u, scr
            );
        }
        return;
    }

    size_t lo_off = 0u;
    size_t hi_off = 0u;
    uint32_t g_cur = g_start;
    uint32_t t_cur = 0u;
    for (uint32_t b = 0u; b < n_blk32; b++) {
        hmx_expand_q3_stripe_blk32(
            dst_v + (size_t)t_cur * 16u,
            lo2_r0 + lo_off, lo2_stride,
            hi1_r0 + hi_off, hi1_stride,
            sc_all, r0, n_groups, g_cur, scr
        );
        lo_off += 256u;
        hi_off += 128u;
        g_cur += 32u;
        t_cur += 32u;
    }
    if ((n_g16 & 1u) != 0u) {
        hmx_expand_q3_stripe_tail16(
            dst_v + (size_t)t_cur * 16u,
            lo2_r0 + lo_off, lo2_stride,
            hi1_r0 + hi_off, hi1_stride,
            sc_all, r0, n_groups, g_cur, scr
        );
    }
}

#if defined(__hexagon__) && defined(__HMX__)
#define AEGON_HMX_COMPILED 1
#else
#define AEGON_HMX_COMPILED 0
#endif

#if AEGON_HMX_COMPILED || (defined(AEGON_HMX_HOST_SIM) && !defined(__hexagon__))
#define AEGON_HMX_ACTIVE 1
#else
#define AEGON_HMX_ACTIVE 0
#endif

#if AEGON_HMX_ACTIVE
static const int16_t g_fitq_centre_x2[16] = {
    3, 2, 15, 30, 30, 30, 45, 45, 38, 42, 57, 57, 229, 195, 240, 256
};

static __attribute__((noinline)) void hmx_transpose_32x32_bytes_to_hmx(
    HVX_Vector * __restrict a,
    HVX_Vector * __restrict b,
    int16_t centre_x2,
    uint16_t half_wscale_hf,
    HVX_Vector * __restrict dst_tile_v
) {
    for (uint32_t j = 0u; j < 4u; j++) {
        HVX_VectorPair p = Q6_W_vshuff_VVR(a[2u * j + 1u], a[2u * j], -2);
        b[2u * j]      = Q6_V_lo_W(p);
        b[2u * j + 1u] = Q6_V_hi_W(p);
    }
    for (uint32_t o4 = 0u; o4 < 2u; o4++) {
        uint32_t base = o4 * 4u;
        for (uint32_t o1 = 0u; o1 < 2u; o1++) {
            HVX_VectorPair p = Q6_W_vshuff_VVR(b[base + 2u + o1], b[base + o1], -4);
            a[base + o1]      = Q6_V_lo_W(p);
            a[base + 2u + o1] = Q6_V_hi_W(p);
        }
    }
    for (uint32_t m = 0u; m < 4u; m++) {
        HVX_VectorPair p = Q6_W_vshuff_VVR(a[4u + m], a[m], -8);
        b[m]      = Q6_V_lo_W(p);
        b[4u + m] = Q6_V_hi_W(p);
    }
    for (uint32_t p3 = 0u; p3 < 2u; p3++) {
        uint32_t base = p3 * 4u;
        for (uint32_t o1 = 0u; o1 < 2u; o1++) {
            HVX_VectorPair p = Q6_W_vshuff_VVR(b[base + 2u + o1], b[base + o1], -2);
            a[base + o1]      = Q6_V_lo_W(p);
            a[base + 2u + o1] = Q6_V_hi_W(p);
        }
    }
    for (uint32_t j = 0u; j < 4u; j++) {
        HVX_VectorPair p = Q6_W_vshuff_VVR(a[2u * j + 1u], a[2u * j], -4);
        b[2u * j]      = Q6_V_lo_W(p);
        b[2u * j + 1u] = Q6_V_hi_W(p);
    }
    HVX_Vector v_cx2 = Q6_Vh_vsplat_R((int32_t)centre_x2);
    HVX_Vector v_ws  = Q6_Vh_vsplat_R((int32_t)half_wscale_hf);
    for (uint32_t g = 0u; g < 8u; g++) {
        HVX_VectorPair u = Q6_Wuh_vunpack_Vub(b[g]);
        HVX_Vector lo = Q6_Vh_vsub_VhVh(Q6_Vh_vasl_VhR(Q6_V_lo_W(u), 1), v_cx2);
        HVX_Vector hi = Q6_Vh_vsub_VhVh(Q6_Vh_vasl_VhR(Q6_V_hi_W(u), 1), v_cx2);
        dst_tile_v[2u * g + 0u] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(aegon_vhf_from_vh_s10(lo), v_ws));
        dst_tile_v[2u * g + 1u] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(aegon_vhf_from_vh_s10(hi), v_ws));
    }
}

static const union {
    uint32_t u[32];
    HVX_Vector v;
} g_hmx_fitq_k0_vec __attribute__((aligned(128))) = { .u = {
    (uint32_t)FITQ_K0_0, (uint32_t)FITQ_K0_1, (uint32_t)FITQ_K0_2, (uint32_t)FITQ_K0_3,
    (uint32_t)FITQ_K0_0, (uint32_t)FITQ_K0_1, (uint32_t)FITQ_K0_2, (uint32_t)FITQ_K0_3,
    (uint32_t)FITQ_K0_0, (uint32_t)FITQ_K0_1, (uint32_t)FITQ_K0_2, (uint32_t)FITQ_K0_3,
    (uint32_t)FITQ_K0_0, (uint32_t)FITQ_K0_1, (uint32_t)FITQ_K0_2, (uint32_t)FITQ_K0_3,
    (uint32_t)FITQ_K0_0, (uint32_t)FITQ_K0_1, (uint32_t)FITQ_K0_2, (uint32_t)FITQ_K0_3,
    (uint32_t)FITQ_K0_0, (uint32_t)FITQ_K0_1, (uint32_t)FITQ_K0_2, (uint32_t)FITQ_K0_3,
    (uint32_t)FITQ_K0_0, (uint32_t)FITQ_K0_1, (uint32_t)FITQ_K0_2, (uint32_t)FITQ_K0_3,
    (uint32_t)FITQ_K0_0, (uint32_t)FITQ_K0_1, (uint32_t)FITQ_K0_2, (uint32_t)FITQ_K0_3,
} };

static const union {
    uint32_t u[32];
    HVX_Vector v;
} g_hmx_fitq_k1_vec __attribute__((aligned(128))) = { .u = {
    (uint32_t)FITQ_K1_0, (uint32_t)FITQ_K1_1, (uint32_t)FITQ_K1_2, (uint32_t)FITQ_K1_3,
    (uint32_t)FITQ_K1_0, (uint32_t)FITQ_K1_1, (uint32_t)FITQ_K1_2, (uint32_t)FITQ_K1_3,
    (uint32_t)FITQ_K1_0, (uint32_t)FITQ_K1_1, (uint32_t)FITQ_K1_2, (uint32_t)FITQ_K1_3,
    (uint32_t)FITQ_K1_0, (uint32_t)FITQ_K1_1, (uint32_t)FITQ_K1_2, (uint32_t)FITQ_K1_3,
    (uint32_t)FITQ_K1_0, (uint32_t)FITQ_K1_1, (uint32_t)FITQ_K1_2, (uint32_t)FITQ_K1_3,
    (uint32_t)FITQ_K1_0, (uint32_t)FITQ_K1_1, (uint32_t)FITQ_K1_2, (uint32_t)FITQ_K1_3,
    (uint32_t)FITQ_K1_0, (uint32_t)FITQ_K1_1, (uint32_t)FITQ_K1_2, (uint32_t)FITQ_K1_3,
    (uint32_t)FITQ_K1_0, (uint32_t)FITQ_K1_1, (uint32_t)FITQ_K1_2, (uint32_t)FITQ_K1_3,
} };

static __attribute__((always_inline)) inline uint32_t hmx_fitq_sh(
    uint32_t prev, uint32_t curr, uint32_t sh
) {
    return (prev << (32u - sh)) | (curr >> sh);
}

static __attribute__((always_inline)) inline void hmx_fitq_unpack_st_ks8(
    const uint32_t * __restrict w,
    uint32_t * __restrict st,
    uint32_t wc
) {
    uint32_t prev = w[wc - 1u];
    FITQ_NO_UNROLL
    for (uint32_t g = 0u; g < wc; g++) {
        uint32_t curr = w[g];
        st[4u * g + 0u] = (prev << 8)  | (curr >> 24);
        st[4u * g + 1u] = (prev << 16) | (curr >> 16);
        st[4u * g + 2u] = (prev << 24) | (curr >> 8);
        st[4u * g + 3u] = curr;
        prev = curr;
    }
}

static __attribute__((always_inline)) inline void hmx_fitq_unpack_st_ks12(
    const uint32_t * __restrict w,
    uint32_t * __restrict st,
    uint32_t wc
) {
    uint32_t ng = wc / 3u;
    FITQ_NO_UNROLL
    for (uint32_t h = 0u; h < ng; h++) {
        const uint32_t *wh = w + h * 3u;
        uint32_t wm1 = w[h == 0u ? (wc - 1u) : (h * 3u - 1u)];
        uint32_t w0 = wh[0], w1 = wh[1], w2 = wh[2];
        uint32_t *o = st + h * 8u;
        o[0] = hmx_fitq_sh(wm1, w0, 20u);
        o[1] = hmx_fitq_sh(wm1, w0, 8u);
        o[2] = hmx_fitq_sh(w0, w1, 28u);
        o[3] = hmx_fitq_sh(w0, w1, 16u);
        o[4] = hmx_fitq_sh(w0, w1, 4u);
        o[5] = hmx_fitq_sh(w1, w2, 24u);
        o[6] = hmx_fitq_sh(w1, w2, 12u);
        o[7] = w2;
    }
}

static __attribute__((always_inline)) inline void hmx_fitq_unpack_st_ks10(
    const uint32_t * __restrict w,
    uint32_t * __restrict st,
    uint32_t wc
) {
    uint32_t ng = wc / 5u;
    FITQ_NO_UNROLL
    for (uint32_t h = 0u; h < ng; h++) {
        const uint32_t *wh = w + h * 5u;
        uint32_t wm1 = w[h == 0u ? (wc - 1u) : (h * 5u - 1u)];
        uint32_t w0 = wh[0], w1 = wh[1], w2 = wh[2], w3 = wh[3], w4 = wh[4];
        uint32_t *o = st + h * 16u;
        o[0]  = hmx_fitq_sh(wm1, w0, 22u);
        o[1]  = hmx_fitq_sh(wm1, w0, 12u);
        o[2]  = hmx_fitq_sh(wm1, w0, 2u);
        o[3]  = hmx_fitq_sh(w0, w1, 24u);
        o[4]  = hmx_fitq_sh(w0, w1, 14u);
        o[5]  = hmx_fitq_sh(w0, w1, 4u);
        o[6]  = hmx_fitq_sh(w1, w2, 26u);
        o[7]  = hmx_fitq_sh(w1, w2, 16u);
        o[8]  = hmx_fitq_sh(w1, w2, 6u);
        o[9]  = hmx_fitq_sh(w2, w3, 28u);
        o[10] = hmx_fitq_sh(w2, w3, 18u);
        o[11] = hmx_fitq_sh(w2, w3, 8u);
        o[12] = hmx_fitq_sh(w3, w4, 30u);
        o[13] = hmx_fitq_sh(w3, w4, 20u);
        o[14] = hmx_fitq_sh(w3, w4, 10u);
        o[15] = w4;
    }
}

static __attribute__((always_inline)) inline void hmx_fitq_unpack_st_ks6(
    const uint32_t * __restrict w,
    uint32_t * __restrict st
) {
    const uint32_t m24 = 0x00FFFFFFu;
    FITQ_NO_UNROLL
    for (uint32_t h = 0u; h < 4u; h++) {
        const uint32_t *wh = w + h * 3u;
        uint32_t wm1 = w[h == 0u ? 11u : (h * 3u - 1u)];
        uint32_t w0 = wh[0], w1 = wh[1], w2 = wh[2];
        uint32_t *o = st + h * 16u;
        o[0]  = hmx_fitq_sh(wm1, w0, 26u) & m24;
        o[1]  = hmx_fitq_sh(wm1, w0, 20u) & m24;
        o[2]  = hmx_fitq_sh(wm1, w0, 14u) & m24;
        o[3]  = hmx_fitq_sh(wm1, w0, 8u)  & m24;
        o[4]  = (w0 >> 2) & m24;
        o[5]  = hmx_fitq_sh(w0, w1, 28u) & m24;
        o[6]  = hmx_fitq_sh(w0, w1, 22u) & m24;
        o[7]  = hmx_fitq_sh(w0, w1, 16u) & m24;
        o[8]  = hmx_fitq_sh(w0, w1, 10u) & m24;
        o[9]  = (w1 >> 4) & m24;
        o[10] = hmx_fitq_sh(w1, w2, 30u) & m24;
        o[11] = hmx_fitq_sh(w1, w2, 24u) & m24;
        o[12] = hmx_fitq_sh(w1, w2, 18u) & m24;
        o[13] = hmx_fitq_sh(w1, w2, 12u) & m24;
        o[14] = (w2 >> 6) & m24;
        o[15] = w2 & m24;
    }
}

static __attribute__((always_inline)) inline void hmx_fitq_unpack_st_ks7(
    const uint32_t * __restrict w,
    uint32_t * __restrict st
) {
    FITQ_NO_UNROLL
    for (uint32_t h = 0u; h < 2u; h++) {
        const uint32_t *wh = w + h * 7u;
        uint32_t p = w[h == 0u ? 13u : 6u];
        uint32_t c = wh[0];
        uint32_t *o = st + h * 32u;
        o[0]  = hmx_fitq_sh(p, c, 25u); o[1]  = hmx_fitq_sh(p, c, 18u);
        o[2]  = hmx_fitq_sh(p, c, 11u); o[3]  = hmx_fitq_sh(p, c, 4u);
        p = c; c = wh[1];
        o[4]  = hmx_fitq_sh(p, c, 29u); o[5]  = hmx_fitq_sh(p, c, 22u);
        o[6]  = hmx_fitq_sh(p, c, 15u); o[7]  = hmx_fitq_sh(p, c, 8u);
        uint32_t n = wh[2];
        o[8]  = hmx_fitq_sh(p, c, 1u);  o[9]  = hmx_fitq_sh(c, n, 26u);
        o[10] = hmx_fitq_sh(c, n, 19u); o[11] = hmx_fitq_sh(c, n, 12u);
        p = c; c = n; n = wh[3];
        o[12] = hmx_fitq_sh(p, c, 5u);  o[13] = hmx_fitq_sh(c, n, 30u);
        o[14] = hmx_fitq_sh(c, n, 23u); o[15] = hmx_fitq_sh(c, n, 16u);
        p = c; c = n; n = wh[4];
        o[16] = hmx_fitq_sh(p, c, 9u);  o[17] = hmx_fitq_sh(p, c, 2u);
        o[18] = hmx_fitq_sh(c, n, 27u); o[19] = hmx_fitq_sh(c, n, 20u);
        p = c; c = n; n = wh[5];
        o[20] = hmx_fitq_sh(p, c, 13u); o[21] = hmx_fitq_sh(p, c, 6u);
        o[22] = hmx_fitq_sh(c, n, 31u); o[23] = hmx_fitq_sh(c, n, 24u);
        p = c; c = n; n = wh[6];
        o[24] = hmx_fitq_sh(p, c, 17u); o[25] = hmx_fitq_sh(p, c, 10u);
        o[26] = hmx_fitq_sh(p, c, 3u);  o[27] = hmx_fitq_sh(c, n, 28u);
        p = c; c = n;
        o[28] = hmx_fitq_sh(p, c, 21u); o[29] = hmx_fitq_sh(p, c, 14u);
        o[30] = hmx_fitq_sh(p, c, 7u);  o[31] = c;
    }
}

static __attribute__((noinline)) void hmx_fitq_decode_tile_hvx(
    uint32_t code_id,
    const uint32_t * __restrict words,
    uint32_t * __restrict st_buf,
    uint32_t * __restrict fw_buf,
    HVX_Vector * __restrict q_lo,
    HVX_Vector * __restrict q_hi
) {
    HVX_Vector k0 = g_hmx_fitq_k0_vec.v;
    HVX_Vector m0f = Q6_V_vsplat_R(0x0F0F0F0F);

    if (code_id <= 1u) {
        if (code_id == 0u) hmx_fitq_unpack_st_ks8(words, st_buf, 4u);
        else               hmx_fitq_unpack_st_ks12(words, st_buf, 6u);
        HVX_Vector st_v = *(const HVX_Vector *)st_buf;
        HVX_Vector a = fitq_hash_u32(st_v, k0);
        if (code_id == 1u) {
            a = Q6_Vw_vsub_VwVw(a, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(a, 1), Q6_V_vsplat_R(0x55555555)));
        }
        HVX_Vector m03 = Q6_V_vsplat_R(0x03030303);
        HVX_Vector w0 = Q6_V_vand_VV(a, m03);
        HVX_Vector w1 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(a, 2), m03);
        HVX_Vector w2 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(a, 4), m03);
        HVX_Vector w3 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(a, 6), m03);
        HVX_VectorPair p01 = Q6_W_vshuff_VVR(w1, w0, -4);
        HVX_VectorPair p23 = Q6_W_vshuff_VVR(w3, w2, -4);
        HVX_VectorPair q = Q6_W_vshuff_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), -8);
        *q_lo = Q6_V_lo_W(q);
        *q_hi = Q6_V_hi_W(q);
        return;
    }

    if (code_id <= 4u) {
        if (code_id == 2u)      hmx_fitq_unpack_st_ks8(words, st_buf, 8u);
        else if (code_id == 3u) hmx_fitq_unpack_st_ks10(words, st_buf, 10u);
        else                    hmx_fitq_unpack_st_ks12(words, st_buf, 12u);
        HVX_Vector st_v = *(const HVX_Vector *)st_buf;
        HVX_Vector a = fitq_hash_u32(st_v, k0);
        HVX_Vector w0, w1;
        if (code_id == 2u) {
            w0 = Q6_V_vand_VV(a, m0f);
            w1 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(a, 4), m0f);
        } else {
            HVX_Vector b = fitq_hash_u32(st_v, g_hmx_fitq_k1_vec.v);
            w0 = fitq_fold_q2(a, m0f);
            w1 = fitq_fold_q2(b, m0f);
        }
        HVX_VectorPair q = Q6_W_vshuff_VVR(w1, w0, -4);
        *q_lo = Q6_V_lo_W(q);
        *q_hi = Q6_V_hi_W(q);
        return;
    }

    switch (code_id) {
        case 5u:  hmx_fitq_unpack_st_ks7(words, st_buf); break;
        case 6u:
        case 8u:
        case 10u:
        case 12u:
        case 14u: hmx_fitq_unpack_st_ks8(words, st_buf, 16u); break;
        case 7u:
        case 11u: hmx_fitq_unpack_st_ks10(words, st_buf, 20u); break;
        default:  hmx_fitq_unpack_st_ks6(words, st_buf); break;
    }

    const fitq_code_meta_t *cm = &g_fitq_codes[code_id];
    uint32_t fam = cm->family;
    uint32_t f_bits = cm->f_bits;
    if (f_bits > 0u) {
        uint32_t wc = (64u * (uint32_t)cm->ks_c + 31u) >> 5;
        const uint32_t *pw = words + wc;
        if (f_bits == 1u) {
            FITQ_NO_UNROLL
            for (uint32_t g = 0u; g < 8u; g++) {
                uint32_t u = pw[g];
                fw_buf[8u * g + 0u] = u & 0x01010101u;
                fw_buf[8u * g + 1u] = (u >> 1) & 0x01010101u;
                fw_buf[8u * g + 2u] = (u >> 2) & 0x01010101u;
                fw_buf[8u * g + 3u] = (u >> 3) & 0x01010101u;
                fw_buf[8u * g + 4u] = (u >> 4) & 0x01010101u;
                fw_buf[8u * g + 5u] = (u >> 5) & 0x01010101u;
                fw_buf[8u * g + 6u] = (u >> 6) & 0x01010101u;
                fw_buf[8u * g + 7u] = (u >> 7) & 0x01010101u;
            }
        } else if (f_bits == 2u) {
            FITQ_NO_UNROLL
            for (uint32_t g = 0u; g < 16u; g++) {
                uint32_t u = pw[g];
                fw_buf[4u * g + 0u] = u & 0x03030303u;
                fw_buf[4u * g + 1u] = (u >> 2) & 0x03030303u;
                fw_buf[4u * g + 2u] = (u >> 4) & 0x03030303u;
                fw_buf[4u * g + 3u] = (u >> 6) & 0x03030303u;
            }
        } else if (f_bits == 3u) {
            FITQ_NO_UNROLL
            for (uint32_t g = 0u; g < 8u; g++) {
                uint32_t u0 = pw[3u * g + 0u];
                uint32_t u1 = pw[3u * g + 1u];
                uint32_t u2 = pw[3u * g + 2u];
                fw_buf[8u * g + 0u] = u0 & 0x07070707u;
                fw_buf[8u * g + 1u] = (u0 >> 3) & 0x07070707u;
                fw_buf[8u * g + 2u] = u1 & 0x07070707u;
                fw_buf[8u * g + 3u] = (u1 >> 3) & 0x07070707u;
                fw_buf[8u * g + 4u] = u2 & 0x07070707u;
                fw_buf[8u * g + 5u] = (u2 >> 3) & 0x07070707u;
                fw_buf[8u * g + 6u] = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                fw_buf[8u * g + 7u] = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
            }
        } else {
            FITQ_NO_UNROLL
            for (uint32_t g = 0u; g < 32u; g++) {
                uint32_t u = pw[g];
                fw_buf[2u * g + 0u] = u & 0x0F0F0F0Fu;
                fw_buf[2u * g + 1u] = (u >> 4) & 0x0F0F0F0Fu;
            }
        }
    }

    const HVX_Vector *stv = (const HVX_Vector *)st_buf;
    HVX_Vector st_lo = stv[0];
    HVX_Vector st_hi = stv[1];
    HVX_Vector a0 = fitq_hash_u32(st_lo, k0);
    HVX_Vector a1 = fitq_hash_u32(st_hi, k0);
    HVX_Vector c0, c1;
    if (fam == 3u) {
        c0 = fitq_fold_q2(a0, m0f);
        c1 = fitq_fold_q2(a1, m0f);
    } else {
        HVX_Vector k1 = g_hmx_fitq_k1_vec.v;
        HVX_Vector b0 = fitq_hash_u32(st_lo, k1);
        HVX_Vector b1 = fitq_hash_u32(st_hi, k1);
        if (fam == 4u) {
            c0 = fitq_fold_q3(a0, b0, m0f);
            c1 = fitq_fold_q3(a1, b1, m0f);
        } else {
            c0 = fitq_fold_q4(a0, b0, m0f);
            c1 = fitq_fold_q4(a1, b1, m0f);
        }
    }

    if (f_bits > 0u) {
        const HVX_Vector *fwv = (const HVX_Vector *)fw_buf;
        HVX_Vector fw0 = fwv[0];
        HVX_Vector fw1 = fwv[1];
        if (code_id == 8u) {
            c0 = Q6_Vb_vadd_VbVb(c0, Q6_Vw_vasl_VwR(fw0, 3));
            c1 = Q6_Vb_vadd_VbVb(c1, Q6_Vw_vasl_VwR(fw1, 3));
        } else if (code_id <= 11u) {
            c0 = Q6_Vb_vadd_VbVb(c0, Q6_Vw_vasl_VwR(fw0, 2));
            c1 = Q6_Vb_vadd_VbVb(c1, Q6_Vw_vasl_VwR(fw1, 2));
        } else if (code_id == 12u) {
            c0 = fitq_combine_sc4_d7(c0, fw0);
            c1 = fitq_combine_sc4_d7(c1, fw1);
        } else {
            c0 = fitq_combine_sc3_d4(c0, fw0);
            c1 = fitq_combine_sc3_d4(c1, fw1);
        }
    }
    *q_lo = c0;
    *q_hi = c1;
}

static __attribute__((noinline)) void hmx_expand_fitq_32rows_kchunk(
    void * __restrict dst_tiles,
    const uint8_t * __restrict rec,
    uint32_t r0,
    uint32_t cols,
    uint32_t k0,
    uint32_t k_len,
    hmx_thr_scratch_t * __restrict scr
) {
    const fitq_matrix_hdr_t *hdr = (const fitq_matrix_hdr_t *)rec;
    const uint32_t *words = (const uint32_t *)rec;
    const uint32_t *streams = words + hdr->streams_off_w;
    uint32_t code_id = hdr->code_id;
    uint32_t kt = k_len >> 5;
    HVX_Vector *dst_v = (HVX_Vector *)dst_tiles;
    uint8_t *buf32 = (uint8_t *)scr->trans_a;

    if (code_id == FITQ_PLAIN8_CODE_ID) {
        const uint8_t *u8 = (const uint8_t *)streams;
        int16_t centre_x2 = 256;
        uint16_t half_ws = 0x2000u;
        for (uint32_t g = 0u; g < kt; g++) {
            uint32_t kk0 = k0 + (g << 5);
            for (uint32_t o = 0u; o < 32u; o++) {
                __builtin_memcpy(buf32 + o * 32u, u8 + (size_t)(r0 + o) * cols + kk0, 32u);
            }
            hmx_transpose_32x32_bytes_to_hmx(
                scr->trans_a, scr->trans_b, centre_x2, half_ws, dst_v + (size_t)g * 16u
            );
        }
        return;
    }

    if (code_id >= 15u) return;

    int16_t centre_x2 = g_fitq_centre_x2[code_id];
    uint16_t half_ws = f32_to_f16_bits(0.5f * fitq_f32_from_bits(hdr->unit_bits));
    uint32_t nt_n = hdr->rows >> 4;
    uint32_t nt_k = cols >> 4;
    uint32_t w_words = g_fitq_codes[code_id].words_per_tile;
    uint32_t t_lo = r0 >> 4;
    uint32_t t0 = t_lo & ~31u;
    uint32_t lane_lo = t_lo & 31u;
    uint32_t lane_hi = lane_lo + 1u;
    uint32_t g_tiles = (nt_n - t0 < 32u) ? (nt_n - t0) : 32u;
    size_t grp_word_off = (size_t)t0 * nt_k * w_words;
    uint32_t pair_ok = (lane_hi < g_tiles) && ((lane_lo & 1u) == 0u) && ((g_tiles & 1u) == 0u)
        && ((((uintptr_t)(streams + grp_word_off)) & 7u) == 0u);

    uint32_t *st_buf = (uint32_t *)(scr->trans_hi + 0u);
    uint32_t *fw_buf = (uint32_t *)(scr->trans_hi + 2u);
    uint32_t *tw_lo  = (uint32_t *)(scr->trans_hi + 4u);
    uint32_t *tw_hi  = (uint32_t *)(scr->trans_hi + 6u);
    HVX_Vector *q_lo_0 = scr->trans_hi + 8u;
    HVX_Vector *q_hi_0 = scr->trans_hi + 10u;
    HVX_Vector *q_lo_1 = scr->trans_hi + 12u;
    HVX_Vector *q_hi_1 = scr->trans_hi + 14u;

    for (uint32_t g = 0u; g < kt; g++) {
        uint32_t kt0 = (k0 >> 4) + (g << 1);
        if (g + 1u < kt) {
            uint32_t pf_bytes = 2u * w_words * g_tiles * 4u;
            const uint32_t *pf_p = streams + grp_word_off + (size_t)(kt0 + 2u) * w_words * g_tiles;
            fitq_l2fetch_bytes(pf_p, pf_bytes);
        }
        for (uint32_t ch = 0u; ch < 2u; ch++) {
            const uint32_t *base = streams + grp_word_off + (size_t)(kt0 + ch) * w_words * g_tiles + lane_lo;
            if (pair_ok) {
                FITQ_NO_UNROLL
                for (uint32_t w = 0u; w < w_words; w++) {
                    uint64_t p;
                    __builtin_memcpy(&p, base + (size_t)w * g_tiles, 8u);
                    tw_lo[w] = (uint32_t)p;
                    tw_hi[w] = (uint32_t)(p >> 32);
                }
            } else {
                for (uint32_t w = 0u; w < w_words; w++) {
                    tw_lo[w] = base[(size_t)w * g_tiles];
                    tw_hi[w] = (lane_hi < g_tiles) ? base[(size_t)w * g_tiles + 1u] : 0u;
                }
            }
            hmx_fitq_decode_tile_hvx(code_id, tw_lo, st_buf, fw_buf, &q_lo_0[ch], &q_hi_0[ch]);
            hmx_fitq_decode_tile_hvx(code_id, tw_hi, st_buf, fw_buf, &q_lo_1[ch], &q_hi_1[ch]);
        }
        {
            HVX_VectorPair pl = Q6_W_vshuff_VVR(q_lo_0[1], q_lo_0[0], -16);
            HVX_VectorPair ph = Q6_W_vshuff_VVR(q_hi_0[1], q_hi_0[0], -16);
            scr->trans_a[0] = Q6_V_lo_W(pl);
            scr->trans_a[1] = Q6_V_hi_W(pl);
            scr->trans_a[2] = Q6_V_lo_W(ph);
            scr->trans_a[3] = Q6_V_hi_W(ph);
        }
        {
            HVX_VectorPair pl = Q6_W_vshuff_VVR(q_lo_1[1], q_lo_1[0], -16);
            HVX_VectorPair ph = Q6_W_vshuff_VVR(q_hi_1[1], q_hi_1[0], -16);
            scr->trans_a[4] = Q6_V_lo_W(pl);
            scr->trans_a[5] = Q6_V_hi_W(pl);
            scr->trans_a[6] = Q6_V_lo_W(ph);
            scr->trans_a[7] = Q6_V_hi_W(ph);
        }
        hmx_transpose_32x32_bytes_to_hmx(
            scr->trans_a, scr->trans_b, centre_x2, half_ws, dst_v + (size_t)g * 16u
        );
    }
}
#endif

static __attribute__((noinline)) void hmx_expand_f32_32rows_kchunk(
    void * __restrict dst_tiles,
    const float * __restrict w_f32,
    uint32_t r0,
    uint32_t cols,
    uint32_t k0,
    uint32_t k_len,
    hmx_thr_scratch_t * __restrict scr
) {
    const uint32_t kt = k_len >> 5;
    const HVX_Vector vz = Q6_V_vzero();
    HVX_Vector * __restrict a = scr->trans_a;
    HVX_Vector * __restrict b = scr->trans_b;
    HVX_Vector * __restrict dst_v = (HVX_Vector *)dst_tiles;
    const float *row_base = w_f32 + (size_t)r0 * cols + k0;
    const uint32_t aligned = ((((uintptr_t)row_base) | ((size_t)cols * 4u)) & 127u) == 0u;

#ifdef __hexagon__
    _Pragma("clang loop unroll(disable)")
#endif
    for (uint32_t g = 0u; g < kt; g++) {
        const float *p = row_base + (size_t)g * 32u;
        if (aligned) {
#ifdef __hexagon__
            _Pragma("clang loop unroll(disable)")
#endif
            for (uint32_t i = 0u; i < 16u; i++) {
                HVX_Vector r_even = *(const HVX_Vector *)p;
                p += cols;
                HVX_Vector r_odd = *(const HVX_Vector *)p;
                p += cols;
                HVX_Vector q0 = Q6_Vqf32_vadd_VsfVsf(r_even, vz);
                HVX_Vector q1 = Q6_Vqf32_vadd_VsfVsf(r_odd, vz);
                a[i] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
            }
        } else {
#ifdef __hexagon__
            _Pragma("clang loop unroll(disable)")
#endif
            for (uint32_t i = 0u; i < 16u; i++) {
                HVX_Vector r_even = hvx_load_unaligned(p);
                p += cols;
                HVX_Vector r_odd = hvx_load_unaligned(p);
                p += cols;
                HVX_Vector q0 = Q6_Vqf32_vadd_VsfVsf(r_even, vz);
                HVX_Vector q1 = Q6_Vqf32_vadd_VsfVsf(r_odd, vz);
                a[i] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
            }
        }

#ifdef __hexagon__
        _Pragma("clang loop unroll(disable)")
#endif
        for (uint32_t i = 0u; i < 8u; i++) {
            HVX_VectorPair pr = Q6_W_vshuff_VVR(a[2u * i + 1u], a[2u * i], -4);
            b[i]      = Q6_V_lo_W(pr);
            b[8u + i] = Q6_V_hi_W(pr);
        }
#ifdef __hexagon__
        _Pragma("clang loop unroll(disable)")
#endif
        for (uint32_t h = 0u; h < 2u; h++) {
            uint32_t base = h * 8u;
#ifdef __hexagon__
            _Pragma("clang loop unroll(disable)")
#endif
            for (uint32_t j = 0u; j < 4u; j++) {
                HVX_VectorPair pr = Q6_W_vshuff_VVR(b[base + 2u * j + 1u], b[base + 2u * j], -8);
                a[base + j]      = Q6_V_lo_W(pr);
                a[base + 4u + j] = Q6_V_hi_W(pr);
            }
        }
#ifdef __hexagon__
        _Pragma("clang loop unroll(disable)")
#endif
        for (uint32_t q = 0u; q < 4u; q++) {
            uint32_t base = q * 4u;
#ifdef __hexagon__
            _Pragma("clang loop unroll(disable)")
#endif
            for (uint32_t j = 0u; j < 2u; j++) {
                HVX_VectorPair pr = Q6_W_vshuff_VVR(a[base + 2u * j + 1u], a[base + 2u * j], -16);
                b[base + j]      = Q6_V_lo_W(pr);
                b[base + 2u + j] = Q6_V_hi_W(pr);
            }
        }
        HVX_Vector *tile_v = dst_v + (size_t)g * 16u;
#ifdef __hexagon__
        _Pragma("clang loop unroll(disable)")
#endif
        for (uint32_t o = 0u; o < 8u; o++) {
            HVX_VectorPair pr = Q6_W_vshuff_VVR(b[2u * o + 1u], b[2u * o], -32);
            HVX_Vector e0 = Q6_V_lo_W(pr);
            HVX_Vector e1 = Q6_V_hi_W(pr);
            tile_v[2u * o + 0u] = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(e0, 64), e0, -2));
            tile_v[2u * o + 1u] = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(e1, 64), e1, -2));
        }
    }
}

static inline void hmx_expand_mat_32rows_kchunk(
    uint32_t dtype,
    void * __restrict dst_tiles,
    const uint8_t * __restrict qs_all,
    const uint8_t * __restrict hi_all,
    const uint16_t * __restrict sc_all,
    uint32_t r0,
    uint32_t cols,
    uint32_t k0,
    uint32_t k_len,
    uint32_t striped,
    hmx_thr_scratch_t * __restrict scr
) {
    if (dtype == HMX_DTYPE_F32_RM) {
        hmx_expand_f32_32rows_kchunk(dst_tiles, (const float *)qs_all, r0, cols, k0, k_len, scr);
        return;
    }
#if AEGON_HMX_ACTIVE
    if (dtype == MAT_DTYPE_FITQ) {
        hmx_expand_fitq_32rows_kchunk(dst_tiles, qs_all, r0, cols, k0, k_len, scr);
    } else
#endif
    if (dtype == MAT_DTYPE_Q3_G32) {
        hmx_expand_q3_32rows_kchunk(dst_tiles, qs_all, hi_all, sc_all, r0, cols, k0, k_len, striped, scr);
    } else {
        hmx_expand_q4_32rows_kchunk(dst_tiles, qs_all, sc_all, r0, cols, k0, k_len, striped, scr);
    }
}
#endif

static inline float hmx_compute_row_pow2_scale(
    const float * __restrict row,
    uint32_t k_len,
    float * __restrict out_inv_scale
) {
    const HVX_Vector v_abs_mask = Q6_V_vsplat_R(0x7fffffff);
    HVX_Vector vmax = Q6_V_vzero();
    uint32_t n_v = k_len >> 5;
    if ((((uintptr_t)row) & 127u) == 0u) {
        const HVX_Vector *rv = (const HVX_Vector *)row;
        for (uint32_t i = 0u; i < n_v; i++) {
            HVX_Vector a = Q6_V_vand_VV(rv[i], v_abs_mask);
            vmax = Q6_Vsf_vmax_VsfVsf(vmax, a);
        }
    } else {
        for (uint32_t i = 0u; i < n_v; i++) {
            HVX_Vector a = Q6_V_vand_VV(hvx_load_unaligned(row + (size_t)i * 32u), v_abs_mask);
            vmax = Q6_Vsf_vmax_VsfVsf(vmax, a);
        }
    }
    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vror_VR(vmax, 64));
    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vror_VR(vmax, 32));
    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vror_VR(vmax, 16));
    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vror_VR(vmax, 8));
    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vror_VR(vmax, 4));
    uint32_t max_u = (uint32_t)Q6_R_vextract_VR(vmax, 0) & 0x7fffffffu;

    uint32_t biased_exp = (max_u >> 23) & 0xffu;
    if (max_u == 0u || biased_exp == 0xffu) {
        *out_inv_scale = 1.0f;
        return 1.0f;
    }
    int32_t exp;
    if (biased_exp == 0u) {
        uint32_t m = max_u & 0x7fffffu;
        exp = -126;
        while ((m & 0x400000u) == 0u) { m <<= 1; exp--; }
    } else {
        exp = (int32_t)biased_exp - 127;
    }
    int32_t e_scale = exp + 1;
    if (e_scale > 126)  e_scale = 126;
    if (e_scale < -125) e_scale = -125;

    union { uint32_t u; float f; } fwd, inv;
    fwd.u = (uint32_t)(e_scale + 127) << 23;
    inv.u = (uint32_t)(-e_scale + 127) << 23;
    *out_inv_scale = inv.f;
    return fwd.f;
}

static __attribute__((noinline)) void hmx_pack_act_pair_kchunk(
    void * __restrict act_ta_base,
    const float * __restrict x_all,
    uint32_t batch,
    uint32_t cols,
    uint32_t k0,
    uint32_t k_len,
    uint32_t t0,
    uint32_t p,
    float * __restrict tok_scales
) {
    const uint32_t kt = k_len >> 5;
    const uint32_t t1 = t0 + 1u;
    HVX_Vector *dst_base = (HVX_Vector *)act_ta_base;

    if (t0 >= batch) {
        tok_scales[t0] = 1.0f;
        tok_scales[t1] = 1.0f;
        HVX_Vector vz = Q6_V_vzero();
        for (uint32_t g = 0u; g < kt; g++) {
            dst_base[(size_t)g * 16u + p] = vz;
        }
        return;
    }

    const float *r0 = x_all + (size_t)t0 * cols + k0;
    float inv0 = 1.0f;
    tok_scales[t0] = hmx_compute_row_pow2_scale(r0, k_len, &inv0);
    HVX_Vector v_inv0 = hvx_splat_f32(inv0);

    if (t1 >= batch) {
        tok_scales[t1] = 1.0f;
        HVX_Vector vz = Q6_V_vzero();
        for (uint32_t g = 0u; g < kt; g++) {
            HVX_Vector x0 = hvx_load_unaligned(r0 + (size_t)g * 32u);
            HVX_Vector q0 = Q6_Vqf32_vmpy_VsfVsf(x0, v_inv0);
            dst_base[(size_t)g * 16u + p] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vz, q0));
        }
        return;
    }

    const float *r1 = x_all + (size_t)t1 * cols + k0;
    float inv1 = 1.0f;
    tok_scales[t1] = hmx_compute_row_pow2_scale(r1, k_len, &inv1);
    HVX_Vector v_inv1 = hvx_splat_f32(inv1);

    const uint32_t aligned = ((((uintptr_t)r0) | ((uintptr_t)r1)) & 127u) == 0u;
    if (aligned) {
        const HVX_Vector *v0 = (const HVX_Vector *)r0;
        const HVX_Vector *v1 = (const HVX_Vector *)r1;
        for (uint32_t g = 0u; g < kt; g++) {
            HVX_Vector q0 = Q6_Vqf32_vmpy_VsfVsf(v0[g], v_inv0);
            HVX_Vector q1 = Q6_Vqf32_vmpy_VsfVsf(v1[g], v_inv1);
            dst_base[(size_t)g * 16u + p] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
        }
    } else {
        for (uint32_t g = 0u; g < kt; g++) {
            HVX_Vector x0 = hvx_load_unaligned(r0 + (size_t)g * 32u);
            HVX_Vector x1 = hvx_load_unaligned(r1 + (size_t)g * 32u);
            HVX_Vector q0 = Q6_Vqf32_vmpy_VsfVsf(x0, v_inv0);
            HVX_Vector q1 = Q6_Vqf32_vmpy_VsfVsf(x1, v_inv1);
            dst_base[(size_t)g * 16u + p] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
        }
    }
}

static __attribute__((noinline)) void hmx_unpack_out_32rows(
    const void * __restrict out_tiles,
    float * __restrict out,
    const float * __restrict tok_scales,
    uint32_t r0,
    uint32_t rows,
    uint32_t batch,
    uint32_t na,
    uint32_t accumulate
) {
    const HVX_Vector v_one_hf = Q6_Vh_vsplat_R(0x3c00);
    const HVX_Vector *tiles_v = (const HVX_Vector *)out_tiles;
    const uint32_t out_aligned = ((((uintptr_t)out) | ((size_t)rows * 4u)) & 127u) == 0u;

    for (uint32_t ta = 0u; ta < na; ta++) {
        const HVX_Vector *tv = tiles_v + (size_t)ta * 16u;
        uint32_t t_base = ta * 32u;
        for (uint32_t p = 0u; p < 16u; p++) {
            uint32_t t0 = t_base + p * 2u;
            if (t0 >= batch) break;
            uint32_t t1 = t0 + 1u;

            HVX_VectorPair qf = Q6_Wqf32_vmpy_VhfVhf(tv[p], v_one_hf);
            HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(qf));
            HVX_Vector y0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0, hvx_splat_f32(tok_scales[t0])));
            float *d0 = out + (size_t)t0 * rows + r0;

            if (accumulate) {
                HVX_Vector prev0 = out_aligned ? *(const HVX_Vector *)d0 : hvx_load_unaligned(d0);
                y0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(prev0, y0));
            }
            if (out_aligned) *(HVX_Vector *)d0 = y0;
            else             hvx_store_unaligned(d0, y0);

            if (t1 < batch) {
                HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(qf));
                HVX_Vector y1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1, hvx_splat_f32(tok_scales[t1])));
                float *d1 = out + (size_t)t1 * rows + r0;
                if (accumulate) {
                    HVX_Vector prev1 = out_aligned ? *(const HVX_Vector *)d1 : hvx_load_unaligned(d1);
                    y1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(prev1, y1));
                }
                if (out_aligned) *(HVX_Vector *)d1 = y1;
                else             hvx_store_unaligned(d1, y1);
            }
        }
    }
}

#ifndef AEGON_HMX_PACK_ONLY
static __attribute__((noinline)) void hmx_unpack_out_fitq_32rows(
    const void * __restrict out_tiles,
    float * __restrict out,
    const float * __restrict tok_scales,
    const float * __restrict s_row,
    float srow_post_scale,
    uint32_t r0,
    uint32_t rows,
    uint32_t batch,
    uint32_t na,
    uint32_t accumulate,
    uint32_t apply_srow
) {
    const HVX_Vector v_one_hf = Q6_Vh_vsplat_R(0x3c00);
    const HVX_Vector *tiles_v = (const HVX_Vector *)out_tiles;
    const uint32_t out_aligned = ((((uintptr_t)out) | ((size_t)rows * 4u)) & 127u) == 0u;
    HVX_Vector v_sr = Q6_V_vzero();
    if (apply_srow) {
        const float *srp = s_row + r0;
        v_sr = ((((uintptr_t)srp) & 127u) == 0u) ? *(const HVX_Vector *)srp : hvx_load_unaligned(srp);
        if (srow_post_scale != 1.0f) {
            v_sr = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sr, hvx_splat_f32(srow_post_scale)));
        }
    }

    for (uint32_t ta = 0u; ta < na; ta++) {
        const HVX_Vector *tv = tiles_v + (size_t)ta * 16u;
        uint32_t t_base = ta * 32u;
        for (uint32_t p = 0u; p < 16u; p++) {
            uint32_t t0 = t_base + p * 2u;
            if (t0 >= batch) break;
            uint32_t t1 = t0 + 1u;

            HVX_VectorPair qf = Q6_Wqf32_vmpy_VhfVhf(tv[p], v_one_hf);
            HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(qf));
            HVX_Vector y0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0, hvx_splat_f32(tok_scales[t0])));
            float *d0 = out + (size_t)t0 * rows + r0;

            if (accumulate) {
                HVX_Vector prev0 = out_aligned ? *(const HVX_Vector *)d0 : hvx_load_unaligned(d0);
                y0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(prev0, y0));
            }
            if (apply_srow) {
                y0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(y0, v_sr));
            }
            if (out_aligned) *(HVX_Vector *)d0 = y0;
            else             hvx_store_unaligned(d0, y0);

            if (t1 < batch) {
                HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(qf));
                HVX_Vector y1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1, hvx_splat_f32(tok_scales[t1])));
                float *d1 = out + (size_t)t1 * rows + r0;
                if (accumulate) {
                    HVX_Vector prev1 = out_aligned ? *(const HVX_Vector *)d1 : hvx_load_unaligned(d1);
                    y1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(prev1, y1));
                }
                if (apply_srow) {
                    y1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(y1, v_sr));
                }
                if (out_aligned) *(HVX_Vector *)d1 = y1;
                else             hvx_store_unaligned(d1, y1);
            }
        }
    }
}
#endif

#ifndef AEGON_HMX_PACK_ONLY

#if defined(AEGON_HMX_HOST_SIM) && !defined(__hexagon__)
static volatile int32_t g_hmx_sim_fail_after = -1;
static volatile int32_t g_hmx_udma_sim_fail_after = -1;
static volatile int32_t g_hmx_udma_sim_fail_block = -1;
static volatile uint32_t g_hmx_udma_sim_used = 0u;
static uint8_t g_hmx_udma_sim_buf[MAX_WORKERS][UDMA_THR_BUF_BYTES] __attribute__((aligned(128)));
#endif

static uint32_t g_hmx_next_use_udma = 0u;
static volatile uint32_t g_hmx_udma_tripped = 0u;

#define HMX_UDMA_GEMM_MAX_COLS     6144u
#define HMX_UDMA_GEMM_QS_BYTES     (32u * (HMX_UDMA_GEMM_MAX_COLS / 2u))
#define HMX_UDMA_GEMM_SC_BYTES     (32u * (HMX_UDMA_GEMM_MAX_COLS / 32u) * 2u)
#define HMX_UDMA_GEMM_SC_OFF       (96u * 1024u)
#define HMX_UDMA_GEMM_SLOT_END     (HMX_UDMA_GEMM_SC_OFF + HMX_UDMA_GEMM_SC_BYTES)

#define HMX_UDMA_FUSED_MAX_HS      3072u
#define HMX_UDMA_FUSED_QS_BYTES    (32u * (HMX_UDMA_FUSED_MAX_HS / 2u))
#define HMX_UDMA_FUSED_SC_BYTES    (32u * (HMX_UDMA_FUSED_MAX_HS / 32u) * 2u)
#define HMX_UDMA_FUSED_G_QS_OFF    0u
#define HMX_UDMA_FUSED_G_SC_OFF    (48u * 1024u)
#define HMX_UDMA_FUSED_U_QS_OFF    (56u * 1024u)
#define HMX_UDMA_FUSED_U_SC_OFF    (104u * 1024u)
#define HMX_UDMA_FUSED_SLOT_END    (HMX_UDMA_FUSED_U_SC_OFF + HMX_UDMA_FUSED_SC_BYTES)

_Static_assert((HMX_UDMA_GEMM_SC_OFF & 127u) == 0u, "HMX UDMA GEMM sc offset 128B aligned");
_Static_assert(HMX_UDMA_GEMM_QS_BYTES <= HMX_UDMA_GEMM_SC_OFF, "HMX UDMA GEMM qs fits before sc");
_Static_assert(HMX_UDMA_GEMM_SLOT_END <= UDMA_SLOT_BYTES, "HMX UDMA GEMM slot fits UDMA_SLOT_BYTES");
_Static_assert(2u * HMX_UDMA_GEMM_SLOT_END <= UDMA_THR_BUF_BYTES, "HMX UDMA GEMM ping-pong fits UDMA_THR_BUF_BYTES");

_Static_assert((HMX_UDMA_FUSED_G_SC_OFF & 127u) == 0u, "HMX UDMA fused gate sc 128B aligned");
_Static_assert((HMX_UDMA_FUSED_U_QS_OFF & 127u) == 0u, "HMX UDMA fused up qs 128B aligned");
_Static_assert((HMX_UDMA_FUSED_U_SC_OFF & 127u) == 0u, "HMX UDMA fused up sc 128B aligned");
_Static_assert(HMX_UDMA_FUSED_QS_BYTES <= HMX_UDMA_FUSED_G_SC_OFF, "HMX UDMA fused gate qs fits");
_Static_assert(HMX_UDMA_FUSED_G_SC_OFF + HMX_UDMA_FUSED_SC_BYTES <= HMX_UDMA_FUSED_U_QS_OFF, "HMX UDMA fused gate sc fits");
_Static_assert(HMX_UDMA_FUSED_U_QS_OFF + HMX_UDMA_FUSED_QS_BYTES <= HMX_UDMA_FUSED_U_SC_OFF, "HMX UDMA fused up qs fits");
_Static_assert(HMX_UDMA_FUSED_SLOT_END <= UDMA_SLOT_BYTES, "HMX UDMA fused slot fits UDMA_SLOT_BYTES");
_Static_assert(2u * HMX_UDMA_FUSED_SLOT_END <= UDMA_THR_BUF_BYTES, "HMX UDMA fused ping-pong fits UDMA_THR_BUF_BYTES");
_Static_assert(2u * 4u <= UDMA_DESC_SLOTS_PER_THR, "HMX UDMA ping-pong descriptors fit UDMA_DESC_SLOTS_PER_THR");
#ifdef VTCM_HMX_OFF
_Static_assert(VTCM_UDMA_BUF_OFF + VTCM_UDMA_BUF_SIZE <= VTCM_HMX_OFF, "VTCM overlap: udma_buf -> hmx");
#endif

static inline void hmx_spin_pause(void) {
#ifdef __hexagon__
    __asm__ volatile("pause(#16)");
#elif defined(AEGON_HMX_HOST_SIM)
    sched_yield();
#endif
}

#if AEGON_HMX_COMPILED
__attribute__((weak)) extern void *dlsym(void *h, const char *n);
__attribute__((weak)) extern void *dlopen(const char *f, int m);

__attribute__((weak)) extern int      w_cr_attr_init(void *attr) __asm__("compute_resource_attr_init");
__attribute__((weak)) extern int      w_cr_attr_init_v2(void *attr, unsigned sz, unsigned ver) __asm__("compute_resource_attr_init_v2");
__attribute__((weak)) extern int      w_cr_attr_set_hmx_param(void *attr, uint8_t enable) __asm__("compute_resource_attr_set_hmx_param");
__attribute__((weak)) extern unsigned w_cr_acquire(void *attr, unsigned timeout_us) __asm__("compute_resource_acquire");
__attribute__((weak)) extern int      w_cr_release(unsigned ctx) __asm__("compute_resource_release");
__attribute__((weak)) extern int      w_cr_hmx_lock(unsigned ctx) __asm__("compute_resource_hmx_lock");
__attribute__((weak)) extern int      w_cr_hmx_unlock(unsigned ctx) __asm__("compute_resource_hmx_unlock");

static int      (*p_cr_attr_init)(void *attr);
static int      (*p_cr_attr_init_v2)(void *attr, unsigned sz, unsigned ver);
static int      (*p_cr_attr_set_hmx_param)(void *attr, uint8_t enable);
static unsigned (*p_cr_acquire)(void *attr, unsigned timeout_us);
static int      (*p_cr_release)(unsigned ctx);
static int      (*p_cr_hmx_lock)(unsigned ctx);
static int      (*p_cr_hmx_unlock)(unsigned ctx);
#endif

typedef struct {
    volatile uint32_t ok;
    uint32_t attn_enabled;
    uint32_t step;
    int32_t  last_rc;
    uint32_t ctx_id;
    uint32_t powered;
    uint32_t pwr_used;
    uint32_t syms_resolved;
    uint32_t op_locked;
    uint64_t pwr_ctx[2];
    uint8_t *vtcm_base;
    uint32_t vtcm_bytes;
} hmx_state_t;

static hmx_state_t g_hmx;
static hmx_thr_scratch_t g_hmx_thr_scratch[MAX_WORKERS] __attribute__((aligned(128)));

typedef struct {
    const float    *x_all;
    uint32_t        batch;
    uint32_t        cols;
    uint32_t        rot_in;
    const uint32_t *in_signs;
    uint32_t        packed_k0;
    uint32_t        packed_k_len;
    uint32_t        packed_valid;
    float tok_scales[HMX_MAX_BATCH] __attribute__((aligned(128)));
} hmx_act_cache_t;

static hmx_act_cache_t g_hmx_act;
static float g_hmx_fitq_act_rot[MAX_WORKERS][HMX_MAX_COLS] __attribute__((aligned(128)));

#define HMX_SLOT_FREE       0u
#define HMX_SLOT_WGT_READY  1u
#define HMX_SLOT_OUT_READY  2u
#define HMX_SLOT_CONVERTING 3u

typedef struct {
    const float    *x_all;
    const uint8_t  *qs_all;
    const uint8_t  *hi_all;
    const uint16_t *sc_all;
    float          *out;
    uint32_t        dtype;
    uint32_t        rows;
    uint32_t        cols;
    uint32_t        batch;
    uint32_t        striped;
    uint32_t        k0;
    uint32_t        k_len;
    uint32_t        na;
    uint32_t        kt;
    uint32_t        n_blocks;
    uint32_t        n_slots;
    uint32_t        accumulate;
    const float    *fitq_srow;
    float           fitq_srow_post_scale;
    uint32_t        fitq_apply_srow;
    uint32_t        fitq_rot_in;
    const uint32_t *fitq_in_signs;
    const float    *fused_ple_src;
    uint8_t        *fused_dst_act_vtcm;
    uint32_t        fused_dst_kt;
    uint32_t        fused_relu2;
    uint32_t        use_udma;
#if defined(AEGON_HMX_HOST_SIM) && !defined(__hexagon__)
    uint32_t        sim_fail_block;
#endif

    uint8_t        *bias_vtcm;
    uint8_t        *act_vtcm;
    uint8_t        *ring_vtcm;
    uint32_t        slot_wgt_bytes;
    uint32_t        slot_out_bytes;
    uint32_t        slot_stride_bytes;

    volatile uint32_t next_block __attribute__((aligned(64)));
    volatile uint32_t abort_flag __attribute__((aligned(64)));
    volatile uint32_t hmx_done   __attribute__((aligned(64)));
    volatile uint32_t slot_state[HMX_MAX_RING_SLOTS]    __attribute__((aligned(64)));
    volatile uint32_t slot_block[HMX_MAX_RING_SLOTS]    __attribute__((aligned(64)));
    volatile uint32_t slot_expected[HMX_MAX_RING_SLOTS] __attribute__((aligned(64)));
} hmx_gemm_job_t;

static hmx_gemm_job_t g_hmx_job __attribute__((aligned(128)));

static inline int hmx_is_ready(void) {
    return __atomic_load_n(&g_hmx.ok, __ATOMIC_ACQUIRE) != 0u;
}

static inline uint64_t hmx_pack_init_out(void) {
    uint32_t hi = (g_hmx.step & 0xffu)
        | ((g_hmx.ok ? 1u : 0u) << 8)
        | ((g_hmx.powered ? 1u : 0u) << 9);
    return ((uint64_t)hi << 32) | (uint64_t)(uint32_t)g_hmx.last_rc;
}

#if AEGON_HMX_COMPILED
static uint32_t hmx_resolve_syms(void) {
    if (!g_hmx.syms_resolved) {
#if __HVX_ARCH__ < 75
        p_cr_attr_init          = w_cr_attr_init;
        p_cr_attr_init_v2       = w_cr_attr_init_v2;
        p_cr_attr_set_hmx_param = w_cr_attr_set_hmx_param;
        p_cr_acquire            = w_cr_acquire;
        p_cr_release            = w_cr_release;
        p_cr_hmx_lock           = w_cr_hmx_lock;
        p_cr_hmx_unlock         = w_cr_hmx_unlock;
        if (dlsym && (!p_cr_attr_init || !p_cr_attr_set_hmx_param || !p_cr_acquire
            || !p_cr_release || !p_cr_hmx_lock || !p_cr_hmx_unlock)) {
            void *p_;
            if (!p_cr_attr_init)          { p_ = dlsym(0, "compute_resource_attr_init");          __builtin_memcpy(&p_cr_attr_init, &p_, sizeof(p_cr_attr_init)); }
            if (!p_cr_attr_init_v2)       { p_ = dlsym(0, "compute_resource_attr_init_v2");       __builtin_memcpy(&p_cr_attr_init_v2, &p_, sizeof(p_cr_attr_init_v2)); }
            if (!p_cr_attr_set_hmx_param) { p_ = dlsym(0, "compute_resource_attr_set_hmx_param"); __builtin_memcpy(&p_cr_attr_set_hmx_param, &p_, sizeof(p_cr_attr_set_hmx_param)); }
            if (!p_cr_acquire)            { p_ = dlsym(0, "compute_resource_acquire");            __builtin_memcpy(&p_cr_acquire, &p_, sizeof(p_cr_acquire)); }
            if (!p_cr_release)            { p_ = dlsym(0, "compute_resource_release");            __builtin_memcpy(&p_cr_release, &p_, sizeof(p_cr_release)); }
            if (!p_cr_hmx_lock)           { p_ = dlsym(0, "compute_resource_hmx_lock");           __builtin_memcpy(&p_cr_hmx_lock, &p_, sizeof(p_cr_hmx_lock)); }
            if (!p_cr_hmx_unlock)         { p_ = dlsym(0, "compute_resource_hmx_unlock");         __builtin_memcpy(&p_cr_hmx_unlock, &p_, sizeof(p_cr_hmx_unlock)); }
        }
#else
        void *self = dlopen ? dlopen(0, 2) : NULL;
#define HMX_RES(ptr, weak_sym, sym_name) do { \
        if (weak_sym) { ptr = weak_sym; } \
        else if (dlsym) { \
            void *p_ = dlsym(0, sym_name); \
            if (!p_ && self) p_ = dlsym(self, sym_name); \
            __builtin_memcpy(&ptr, &p_, sizeof(ptr)); \
        } \
    } while (0)
        HMX_RES(p_cr_attr_init,          w_cr_attr_init,          "compute_resource_attr_init");
        HMX_RES(p_cr_attr_init_v2,       w_cr_attr_init_v2,       "compute_resource_attr_init_v2");
        HMX_RES(p_cr_attr_set_hmx_param, w_cr_attr_set_hmx_param, "compute_resource_attr_set_hmx_param");
        HMX_RES(p_cr_acquire,            w_cr_acquire,            "compute_resource_acquire");
        HMX_RES(p_cr_release,            w_cr_release,            "compute_resource_release");
        HMX_RES(p_cr_hmx_lock,           w_cr_hmx_lock,           "compute_resource_hmx_lock");
        HMX_RES(p_cr_hmx_unlock,         w_cr_hmx_unlock,         "compute_resource_hmx_unlock");
#undef HMX_RES
#endif
        g_hmx.syms_resolved = 1u;
    }
    uint32_t mask = 0u;
    if (HAP_power_set)           mask |= 1u << 0;
    if (p_cr_attr_init)          mask |= 1u << 1;
    if (p_cr_attr_set_hmx_param) mask |= 1u << 2;
    if (p_cr_acquire)            mask |= 1u << 3;
    if (p_cr_release)            mask |= 1u << 4;
    if (p_cr_hmx_lock)           mask |= 1u << 5;
    if (p_cr_hmx_unlock)         mask |= 1u << 6;
    return mask;
}

static int hmx_power_req(uint32_t up) {
    uint64_t req[32];
    for (uint32_t i = 0u; i < 32u; i++) ((volatile uint64_t *)req)[i] = 0ULL;
    ((volatile uint32_t *)req)[0] = 13u;
    ((volatile uint8_t *)req)[8]  = (uint8_t)(up ? 1u : 0u);
    g_hmx.pwr_used = 1u;
    return HAP_power_set ? HAP_power_set(g_hmx.pwr_ctx, req) : -1000;
}
#endif

static void hmx_release_op_lock(void) {
#if AEGON_HMX_COMPILED
    if (g_hmx.op_locked) {
        if (g_hmx.ctx_id && p_cr_hmx_unlock) {
            (void)p_cr_hmx_unlock(g_hmx.ctx_id);
        }
        g_hmx.op_locked = 0u;
    }
#if __HVX_ARCH__ < 75
    if (g_hmx.ctx_id && p_cr_release) {
        (void)p_cr_release(g_hmx.ctx_id);
    }
    g_hmx.ctx_id = 0u;
    if (g_hmx.powered) {
        (void)hmx_power_req(0u);
        g_hmx.powered = 0u;
    }
    g_hmx_act.packed_valid = 0u;
#endif
#endif
}

static void hmx_close(void) {
    __atomic_store_n(&g_hmx.ok, 0u, __ATOMIC_RELEASE);
    hmx_release_op_lock();
#if AEGON_HMX_COMPILED
    if (g_hmx.ctx_id && p_cr_release) {
        (void)p_cr_release(g_hmx.ctx_id);
    }
    g_hmx.ctx_id = 0u;
    if (g_hmx.powered) {
        (void)hmx_power_req(0u);
        g_hmx.powered = 0u;
    }
    if (g_hmx.pwr_used && HAP_power_destroy) {
        (void)HAP_power_destroy(g_hmx.pwr_ctx);
        g_hmx.pwr_used = 0u;
    }
#endif
    g_hmx.vtcm_base = NULL;
    g_hmx.vtcm_bytes = 0u;
    g_hmx_act.packed_valid = 0u;
}

static void hmx_open(uint32_t flags) {
    uint32_t enable = flags & 1u;
    uint32_t attn_disable = (flags >> 1) & 1u;
    if (!enable) {
        hmx_close();
        g_hmx.attn_enabled = 0u;
        g_hmx.step = HMX_STEP_DISABLED;
        g_hmx.last_rc = 0;
        return;
    }
    g_hmx.attn_enabled = attn_disable ? 0u : 1u;
    if (__atomic_load_n(&g_hmx.ok, __ATOMIC_ACQUIRE) != 0u) {
        return;
    }
#if defined(AEGON_HMX_HOST_SIM) && !defined(__hexagon__)
    uint32_t sim_hmx_off = 0u;
    if (!g_ctx.vtcm_base) {
        g_hmx.step = HMX_STEP_VTCM_SMALL;
        g_hmx.last_rc = (int32_t)g_ctx.vtcm_bytes;
        __atomic_store_n(&g_hmx.ok, 0u, __ATOMIC_RELEASE);
        return;
    } else if (g_ctx.vtcm_bytes >= VTCM_HMX_END_BYTES) {
        sim_hmx_off = VTCM_HMX_OFF;
    } else if (g_ctx.vtcm_bytes >= VTCM_HMX_4M_END_BYTES && g_ctx.vtcm_bytes < VTCM_STRIPE_END_BYTES) {
        sim_hmx_off = VTCM_HMX_4M_OFF;
    } else {
        g_hmx.step = HMX_STEP_VTCM_SMALL;
        g_hmx.last_rc = (int32_t)g_ctx.vtcm_bytes;
        __atomic_store_n(&g_hmx.ok, 0u, __ATOMIC_RELEASE);
        return;
    }
    g_hmx.ctx_id = 0x53494d31u;
    g_hmx.powered = 1u;
    g_hmx.vtcm_base = (uint8_t *)g_ctx.vtcm_base + sim_hmx_off;
    g_hmx.vtcm_bytes = g_ctx.vtcm_bytes - sim_hmx_off;
    volatile uint32_t *bv = (volatile uint32_t *)g_hmx.vtcm_base;
    for (uint32_t i = 0u; i < 32u; i++)  bv[i] = 0x3c00u;
    for (uint32_t i = 32u; i < 512u; i++) bv[i] = 0u;
    g_hmx.step = HMX_STEP_OK;
    g_hmx.last_rc = 0;
    __atomic_store_n(&g_hmx.ok, 1u, __ATOMIC_RELEASE);
    return;
#elif !AEGON_HMX_COMPILED
    g_hmx.step = HMX_STEP_NOT_COMPILED;
    g_hmx.last_rc = 0;
    __atomic_store_n(&g_hmx.ok, 0u, __ATOMIC_RELEASE);
    return;
#else
#if __HVX_ARCH__ < 75
    uint32_t hmx_off = 0u;
    if (!g_ctx.vtcm_base) {
        g_hmx.step = HMX_STEP_VTCM_SMALL;
        g_hmx.last_rc = (int32_t)g_ctx.vtcm_bytes;
        __atomic_store_n(&g_hmx.ok, 0u, __ATOMIC_RELEASE);
        return;
    } else if (g_ctx.vtcm_bytes >= VTCM_HMX_END_BYTES) {
        hmx_off = VTCM_HMX_OFF;
    } else if (g_ctx.vtcm_bytes >= VTCM_HMX_4M_END_BYTES && g_ctx.vtcm_bytes < VTCM_STRIPE_END_BYTES) {
        hmx_off = VTCM_HMX_4M_OFF;
    } else {
        g_hmx.step = HMX_STEP_VTCM_SMALL;
        g_hmx.last_rc = (int32_t)g_ctx.vtcm_bytes;
        __atomic_store_n(&g_hmx.ok, 0u, __ATOMIC_RELEASE);
        return;
    }
#else
    if (!g_ctx.vtcm_base || g_ctx.vtcm_bytes < VTCM_HMX_END_BYTES) {
        g_hmx.step = HMX_STEP_VTCM_SMALL;
        g_hmx.last_rc = (int32_t)g_ctx.vtcm_bytes;
        __atomic_store_n(&g_hmx.ok, 0u, __ATOMIC_RELEASE);
        return;
    }
#endif
    uint32_t smask = hmx_resolve_syms();
    if ((smask & 0x7fu) != 0x7fu) {
        g_hmx.step = HMX_STEP_NO_SYMS;
        g_hmx.last_rc = (int32_t)smask;
        __atomic_store_n(&g_hmx.ok, 0u, __ATOMIC_RELEASE);
        return;
    }

    int rc = hmx_power_req(1u);
    if (rc != 0) {
        g_hmx.step = HMX_STEP_POWER_UP;
        g_hmx.last_rc = rc;
        hmx_close();
        return;
    }
    g_hmx.powered = 1u;

    uint64_t attr[32];
    for (uint32_t i = 0u; i < 32u; i++) ((volatile uint64_t *)attr)[i] = 0ULL;

    rc = p_cr_attr_init(attr);
    if (rc != 0) {
        g_hmx.step = HMX_STEP_ATTR_INIT;
        g_hmx.last_rc = rc;
        hmx_close();
        return;
    }

    rc = p_cr_attr_set_hmx_param(attr, 1u);
    if (rc != 0) {
        g_hmx.step = HMX_STEP_SET_PARAM;
        g_hmx.last_rc = rc;
        hmx_close();
        return;
    }

    unsigned ctx = p_cr_acquire(attr, 100000u);
    if (ctx == 0u) {
        g_hmx.step = HMX_STEP_ACQUIRE;
        g_hmx.last_rc = 0;
        hmx_close();
        return;
    }

#if __HVX_ARCH__ < 75
    (void)p_cr_release(ctx);
    (void)hmx_power_req(0u);
    g_hmx.ctx_id = 0u;
    g_hmx.powered = 0u;
    g_hmx.vtcm_base = (uint8_t *)g_ctx.vtcm_base + hmx_off;
    g_hmx.vtcm_bytes = g_ctx.vtcm_bytes - hmx_off;

    volatile uint32_t *bv = (volatile uint32_t *)g_hmx.vtcm_base;
    for (uint32_t i = 0u; i < 512u; i++) bv[i] = 0u;
#else
    g_hmx.ctx_id = ctx;
    g_hmx.vtcm_base = (uint8_t *)g_ctx.vtcm_base + VTCM_HMX_OFF;
    g_hmx.vtcm_bytes = g_ctx.vtcm_bytes - VTCM_HMX_OFF;

    volatile uint32_t *bv = (volatile uint32_t *)g_hmx.vtcm_base;
    for (uint32_t i = 0u; i < 32u; i++)  bv[i] = 0x3c00u;
    for (uint32_t i = 32u; i < 512u; i++) bv[i] = 0u;
#endif
    thread_handoff_sync();

    g_hmx.step = HMX_STEP_OK;
    g_hmx.last_rc = (int32_t)ctx;
    __atomic_store_n(&g_hmx.ok, 1u, __ATOMIC_RELEASE);
#endif
}

#if AEGON_HMX_COMPILED && (__HVX_ARCH__ < 75)
static __attribute__((noinline)) int hmx_acquire_and_lock_legacy(void) {
    if (!p_cr_attr_init || !p_cr_attr_set_hmx_param || !p_cr_acquire || !p_cr_release || !p_cr_hmx_lock) {
        g_hmx.step = HMX_STEP_RUNTIME_OFF;
        g_hmx.last_rc = -1;
        __atomic_store_n(&g_hmx.ok, 0u, __ATOMIC_RELEASE);
        return 0;
    }
    int prc = hmx_power_req(1u);
    if (prc != 0) {
        g_hmx.step = HMX_STEP_RUNTIME_OFF;
        g_hmx.last_rc = prc;
        __atomic_store_n(&g_hmx.ok, 0u, __ATOMIC_RELEASE);
        return 0;
    }
    g_hmx.powered = 1u;
    uint64_t attr[32];
    for (uint32_t i = 0u; i < 32u; i++) ((volatile uint64_t *)attr)[i] = 0ULL;
    int rc = p_cr_attr_init(attr);
    if (rc == 0) rc = p_cr_attr_set_hmx_param(attr, 1u);
    unsigned ctx = (rc == 0) ? p_cr_acquire(attr, 100000u) : 0u;
    if (ctx == 0u) {
        (void)hmx_power_req(0u);
        g_hmx.powered = 0u;
        g_hmx.step = HMX_STEP_RUNTIME_OFF;
        g_hmx.last_rc = rc;
        __atomic_store_n(&g_hmx.ok, 0u, __ATOMIC_RELEASE);
        return 0;
    }
    rc = p_cr_hmx_lock(ctx);
    if (rc != 0) {
        (void)p_cr_release(ctx);
        (void)hmx_power_req(0u);
        g_hmx.powered = 0u;
        g_hmx.step = HMX_STEP_RUNTIME_OFF;
        g_hmx.last_rc = rc;
        __atomic_store_n(&g_hmx.ok, 0u, __ATOMIC_RELEASE);
        return 0;
    }
    g_hmx.ctx_id = ctx;
    g_hmx.op_locked = 1u;
    g_hmx_act.packed_valid = 0u;
    volatile uint32_t *bv = (volatile uint32_t *)g_hmx.vtcm_base;
    for (uint32_t i = 0u; i < 512u; i++) bv[i] = 0u;
    thread_handoff_sync();
    return 1;
}
#endif

static inline int hmx_ensure_locked(void) {
#if AEGON_HMX_COMPILED
    if (__atomic_load_n(&g_hmx.ok, __ATOMIC_ACQUIRE) == 0u) return 0;
    if (g_hmx.op_locked) return 1;
#if __HVX_ARCH__ < 75
    return hmx_acquire_and_lock_legacy();
#else
    if (!g_hmx.ctx_id || !p_cr_hmx_lock) {
        g_hmx.step = HMX_STEP_RUNTIME_OFF;
        g_hmx.last_rc = -1;
        __atomic_store_n(&g_hmx.ok, 0u, __ATOMIC_RELEASE);
        return 0;
    }
    int rc = p_cr_hmx_lock(g_hmx.ctx_id);
    if (rc != 0) {
        g_hmx.step = HMX_STEP_RUNTIME_OFF;
        g_hmx.last_rc = rc;
        __atomic_store_n(&g_hmx.ok, 0u, __ATOMIC_RELEASE);
        return 0;
    }
    g_hmx.op_locked = 1u;
    return 1;
#endif
#elif defined(AEGON_HMX_HOST_SIM) && !defined(__hexagon__)
    if (__atomic_load_n(&g_hmx.ok, __ATOMIC_ACQUIRE) == 0u) return 0;
    g_hmx.op_locked = 1u;
    return 1;
#else
    return 0;
#endif
}

#if AEGON_HMX_COMPILED
static __attribute__((always_inline)) inline void hmx_f16_mul_tiles(
    const void *act_ptr,
    const void *wgt_ptr,
    uint32_t kt,
    const void *bias_ptr,
    void *out_ptr
) {
    uint32_t act_addr  = (uint32_t)(uintptr_t)act_ptr;
    uint32_t wgt_addr  = (uint32_t)(uintptr_t)wgt_ptr;
    uint32_t bias_addr = (uint32_t)(uintptr_t)bias_ptr;
    uint32_t out_addr  = (uint32_t)(uintptr_t)out_ptr;
    __asm__ volatile("bias = mxmem2(%0)" :: "r"(bias_addr) : "memory");
    __asm__ volatile("mxclracc.hf" ::: "memory");
    uint32_t rem = kt;
    while (rem > 0u) {
        uint32_t chunk = (rem > 32u) ? 32u : rem;
        uint32_t art = ((chunk - 1u) << 11) | 0x77cu;
        uint32_t wrt = chunk * HMX_TILE_BYTES - 1u;
        __asm__ volatile(
            "{ activation.hf = mxmem(%0,%1):deep\n"
            "  weight.hf = mxmem(%2,%3) }"
            :: "r"(act_addr), "r"(art), "r"(wgt_addr), "r"(wrt)
            : "memory"
        );
        act_addr += chunk * HMX_TILE_BYTES;
        wgt_addr += chunk * HMX_TILE_BYTES;
        rem -= chunk;
    }
    __asm__ volatile("mxmem(%0,%1):after.hf = acc" :: "r"(out_addr), "r"(0u) : "memory");
}

static inline void hmx_wait_tile(const void *out_ptr) {
    (void)*(const volatile uint32_t *)((const uint8_t *)out_ptr + HMX_TILE_BYTES - 4u);
    thread_handoff_sync();
}

static inline void hmx_publish_output(hmx_gemm_job_t *j, uint32_t s) {
    const uint8_t *out_p0 = j->ring_vtcm + (size_t)s * j->slot_stride_bytes + j->slot_wgt_bytes;
    hmx_wait_tile(out_p0 + (size_t)(j->na - 1u) * HMX_TILE_BYTES);
    __atomic_store_n(&j->slot_state[s], HMX_SLOT_OUT_READY, __ATOMIC_RELEASE);
}
#elif defined(AEGON_HMX_HOST_SIM) && !defined(__hexagon__)
static void hmx_f16_mul_tiles(
    const void *act_ptr,
    const void *wgt_ptr,
    uint32_t kt,
    const void *bias_ptr,
    void *out_ptr
) {
    (void)bias_ptr;
    const uint16_t *act_base = (const uint16_t *)act_ptr;
    const uint16_t *wgt_base = (const uint16_t *)wgt_ptr;
    uint16_t *out_h = (uint16_t *)out_ptr;
    float acc[32][32];
    for (uint32_t r = 0u; r < 32u; r++) {
        for (uint32_t o = 0u; o < 32u; o++) acc[r][o] = 0.0f;
    }
    for (uint32_t g = 0u; g < kt; g++) {
        const uint16_t *a_tile = act_base + (size_t)g * 1024u;
        const uint16_t *w_tile = wgt_base + (size_t)g * 1024u;
        float a_f[32][32];
        float w_f[32][32];
        for (uint32_t p = 0u; p < 16u; p++) {
            const uint16_t *ap = a_tile + p * 64u;
            uint32_t r0 = p * 2u;
            uint32_t r1 = r0 + 1u;
            for (uint32_t kk = 0u; kk < 32u; kk++) {
                a_f[r0][kk] = emu_f16_to_f32(ap[2u * kk + 0u]);
                a_f[r1][kk] = emu_f16_to_f32(ap[2u * kk + 1u]);
            }
        }
        for (uint32_t kk = 0u; kk < 32u; kk++) {
            const uint16_t *wk = w_tile + (kk >> 1) * 64u + (kk & 1u);
            for (uint32_t o = 0u; o < 32u; o++) {
                w_f[o][kk] = emu_f16_to_f32(wk[2u * o]);
            }
        }
        for (uint32_t r = 0u; r < 32u; r++) {
            for (uint32_t o = 0u; o < 32u; o++) {
                float sum = acc[r][o];
                for (uint32_t kk = 0u; kk < 32u; kk++) {
                    sum += a_f[r][kk] * w_f[o][kk];
                }
                acc[r][o] = sum;
            }
        }
    }
    for (uint32_t p = 0u; p < 16u; p++) {
        uint16_t *op = out_h + p * 64u;
        uint32_t r0 = p * 2u;
        uint32_t r1 = r0 + 1u;
        for (uint32_t o = 0u; o < 32u; o++) {
            op[2u * o + 0u] = f32_to_f16_bits(acc[r0][o]);
            op[2u * o + 1u] = f32_to_f16_bits(acc[r1][o]);
        }
    }
}

static inline void hmx_wait_tile(const void *out_ptr) {
    (void)out_ptr;
}

static inline void hmx_publish_output(hmx_gemm_job_t *j, uint32_t s) {
    __atomic_store_n(&j->slot_state[s], HMX_SLOT_OUT_READY, __ATOMIC_RELEASE);
}
#endif

static inline void hmx_plan_vtcm(
    uint32_t cols, uint32_t na, uint32_t avail_bytes,
    uint32_t *out_k_chunk, uint32_t *out_n_slots
) {
    uint32_t usable = (avail_bytes > HMX_TILE_BYTES) ? (avail_bytes - HMX_TILE_BYTES) : 0u;
    uint32_t k_chunk = cols;

    uint32_t kt = k_chunk >> 5;
    uint32_t act_b = na * kt * HMX_TILE_BYTES;
    uint32_t slot_b = (kt + na) * HMX_TILE_BYTES;
    if (act_b + HMX_MIN_RING_SLOTS * slot_b > usable) {
        uint32_t max_kt = (usable / HMX_TILE_BYTES > HMX_MIN_RING_SLOTS * na)
            ? ((usable / HMX_TILE_BYTES - HMX_MIN_RING_SLOTS * na) / (na + HMX_MIN_RING_SLOTS))
            : 0u;
        k_chunk = (max_kt & ~31u) << 5;
        if (k_chunk < 1024u) k_chunk = 1024u;
        if (k_chunk > cols)  k_chunk = cols;
        kt = k_chunk >> 5;
        act_b = na * kt * HMX_TILE_BYTES;
        slot_b = (kt + na) * HMX_TILE_BYTES;
    }

    uint32_t n_slots = (usable > act_b && slot_b > 0u) ? ((usable - act_b) / slot_b) : 0u;
    if (n_slots > HMX_MAX_RING_SLOTS) n_slots = HMX_MAX_RING_SLOTS;
    *out_k_chunk = k_chunk;
    *out_n_slots = n_slots;
}

static __attribute__((noinline)) void run_hmx_pack_act_slice(uint32_t tid) {
    const hmx_gemm_job_t *j = &g_hmx_job;
    uint32_t total_pairs = j->na * 16u;
    for (uint32_t idx = tid; idx < total_pairs; idx += g_ctx.n_threads) {
        uint32_t ta = idx >> 4;
        uint32_t p  = idx & 15u;
        uint32_t t0 = ta * 32u + p * 2u;
        hmx_pack_act_pair_kchunk(
            j->act_vtcm + (size_t)ta * j->kt * HMX_TILE_BYTES,
            j->x_all, j->batch, j->cols, j->k0, j->k_len, t0, p,
            g_hmx_act.tok_scales
        );
    }
}

static __attribute__((noinline)) void hmx_pack_fitq_act_pair_kchunk(
    void * __restrict act_ta_base,
    const float * __restrict x_all,
    float * __restrict rot_buf,
    uint32_t batch,
    uint32_t cols,
    uint32_t k0,
    uint32_t k_len,
    uint32_t rot_in,
    const uint32_t * __restrict in_signs,
    uint32_t t0,
    uint32_t p,
    float * __restrict tok_scales
) {
    if (rot_in <= 1u) {
        hmx_pack_act_pair_kchunk(act_ta_base, x_all, batch, cols, k0, k_len, t0, p, tok_scales);
        return;
    }
    const uint32_t kt = k_len >> 5;
    const uint32_t t1 = t0 + 1u;
    HVX_Vector *dst_base = (HVX_Vector *)act_ta_base;
    HVX_Vector vz = Q6_V_vzero();

    if (t0 >= batch) {
        tok_scales[t0] = 1.0f;
        tok_scales[t1] = 1.0f;
        for (uint32_t g = 0u; g < kt; g++) {
            dst_base[(size_t)g * 16u + p] = vz;
        }
        return;
    }

    fitq_fwht_transform_f32(x_all + (size_t)t0 * cols + k0, rot_buf, k_len, rot_in, in_signs, k0, 1u);
    float inv0 = 1.0f;
    tok_scales[t0] = hmx_compute_row_pow2_scale(rot_buf, k_len, &inv0);
    HVX_Vector v_inv0 = hvx_splat_f32(inv0);
    const HVX_Vector *rv = (const HVX_Vector *)rot_buf;
    for (uint32_t g = 0u; g < kt; g++) {
        HVX_Vector q0 = Q6_Vqf32_vmpy_VsfVsf(rv[g], v_inv0);
        dst_base[(size_t)g * 16u + p] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vz, q0));
    }

    if (t1 >= batch) {
        tok_scales[t1] = 1.0f;
        return;
    }

    fitq_fwht_transform_f32(x_all + (size_t)t1 * cols + k0, rot_buf, k_len, rot_in, in_signs, k0, 1u);
    float inv1 = 1.0f;
    tok_scales[t1] = hmx_compute_row_pow2_scale(rot_buf, k_len, &inv1);
    HVX_Vector v_inv1 = hvx_splat_f32(inv1);
    HVX_Vector m_lo = Q6_V_vsplat_R(0x0000FFFF);
    HVX_Vector m_hi = Q6_V_vsplat_R((int32_t)0xFFFF0000u);
    for (uint32_t g = 0u; g < kt; g++) {
        HVX_Vector q1 = Q6_Vqf32_vmpy_VsfVsf(rv[g], v_inv1);
        HVX_Vector h1 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, vz));
        HVX_Vector prev = dst_base[(size_t)g * 16u + p];
        dst_base[(size_t)g * 16u + p] = Q6_V_vor_VV(Q6_V_vand_VV(prev, m_lo), Q6_V_vand_VV(h1, m_hi));
    }
}

static __attribute__((noinline)) void run_hmx_pack_fitq_act_slice(uint32_t tid) {
    const hmx_gemm_job_t *j = &g_hmx_job;
    uint32_t total_pairs = j->na * 16u;
    float *rot_buf = g_hmx_fitq_act_rot[tid];
    for (uint32_t idx = tid; idx < total_pairs; idx += g_ctx.n_threads) {
        uint32_t ta = idx >> 4;
        uint32_t p  = idx & 15u;
        uint32_t t0 = ta * 32u + p * 2u;
        hmx_pack_fitq_act_pair_kchunk(
            j->act_vtcm + (size_t)ta * j->kt * HMX_TILE_BYTES,
            j->x_all, rot_buf, j->batch, j->cols, j->k0, j->k_len,
            j->fitq_rot_in, j->fitq_in_signs, t0, p,
            g_hmx_act.tok_scales
        );
    }
}

static int8_t g_hmx_fused_blk_exp[HMX_MAX_COLS / 32u][HMX_MAX_BATCH] __attribute__((aligned(128)));
static float  g_hmx_fused_gu_scales[HMX_MAX_BATCH] __attribute__((aligned(128)));

typedef struct {
    const uint8_t  *gate_qs;
    const uint8_t  *gate_hi;
    const uint16_t *gate_sc;
    const uint8_t  *up_qs;
    const uint8_t  *up_hi;
    const uint16_t *up_sc;
    uint32_t        gate_dtype;
    uint32_t        up_dtype;
    uint32_t        gate_striped;
    uint32_t        up_striped;
    uint32_t        act_kind;
    uint32_t        hs;
    uint32_t        inter;
    uint32_t        batch;
    uint32_t        k0;
    uint32_t        k_len;
    uint32_t        na;
    uint32_t        kt_gu;
    uint32_t        kt_dn;
    uint32_t        n_blocks;
    uint32_t        n_slots;
    uint32_t        use_udma;
#if defined(AEGON_HMX_HOST_SIM) && !defined(__hexagon__)
    uint32_t        sim_fail_block;
#endif
    uint8_t        *bias_vtcm;
    uint8_t        *gu_act_vtcm;
    uint8_t        *down_act_vtcm;
    uint8_t        *ring_vtcm;
    uint32_t        slot_wgt_half_bytes;
    uint32_t        slot_out_half_bytes;
    uint32_t        slot_stride_bytes;

    volatile uint32_t next_block __attribute__((aligned(64)));
    volatile uint32_t abort_flag __attribute__((aligned(64)));
    volatile uint32_t hmx_done   __attribute__((aligned(64)));
    volatile uint32_t slot_state[HMX_MAX_RING_SLOTS]    __attribute__((aligned(64)));
    volatile uint32_t slot_block[HMX_MAX_RING_SLOTS]    __attribute__((aligned(64)));
    volatile uint32_t slot_expected[HMX_MAX_RING_SLOTS] __attribute__((aligned(64)));
} hmx_fused_mlp_job_t;

static hmx_fused_mlp_job_t g_hmx_fused_job __attribute__((aligned(128)));

static inline int8_t hmx_vec32_pow2_exp(HVX_Vector v, float * __restrict out_inv) {
    HVX_Vector vmax = Q6_V_vand_VV(v, Q6_V_vsplat_R(0x7fffffff));
    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vror_VR(vmax, 64));
    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vror_VR(vmax, 32));
    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vror_VR(vmax, 16));
    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vror_VR(vmax, 8));
    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vror_VR(vmax, 4));
    uint32_t max_u = (uint32_t)Q6_R_vextract_VR(vmax, 0) & 0x7fffffffu;
    if (max_u == 0u) {
        *out_inv = 1.0f;
        return (int8_t)-128;
    }
    uint32_t biased_exp = (max_u >> 23) & 0xffu;
    if (biased_exp == 0xffu) {
        *out_inv = 1.0f;
        return (int8_t)0;
    }
    int32_t exp;
    if (biased_exp == 0u) {
        uint32_t m = max_u & 0x7fffffu;
        exp = -126;
        while ((m & 0x400000u) == 0u) { m <<= 1; exp--; }
    } else {
        exp = (int32_t)biased_exp - 127;
    }
    int32_t e_scale = exp + 1;
    if (e_scale > 126)  e_scale = 126;
    if (e_scale < -125) e_scale = -125;
    union { uint32_t u; float f; } inv;
    inv.u = (uint32_t)(-e_scale + 127) << 23;
    *out_inv = inv.f;
    return (int8_t)e_scale;
}

static __attribute__((noinline)) void hmx_fused_geglu_pack_32cols(
    const void * __restrict out_gate,
    const void * __restrict out_up,
    const float * __restrict gu_tok_scales,
    uint8_t * __restrict down_act_vtcm,
    uint32_t b,
    uint32_t batch,
    uint32_t na,
    uint32_t kt_dn
) {
    const HVX_Vector v_one_hf = Q6_Vh_vsplat_R(0x3c00);
    const HVX_Vector vz = Q6_V_vzero();
    const HVX_Vector *tg_all = (const HVX_Vector *)out_gate;
    const HVX_Vector *tu_all = (const HVX_Vector *)out_up;
    int8_t *blk_exp = g_hmx_fused_blk_exp[b];

    for (uint32_t ta = 0u; ta < na; ta++) {
        const HVX_Vector *tg = tg_all + (size_t)ta * 16u;
        const HVX_Vector *tu = tu_all + (size_t)ta * 16u;
        HVX_Vector *dst = (HVX_Vector *)(down_act_vtcm + ((size_t)ta * kt_dn + b) * HMX_TILE_BYTES);
        uint32_t t_base = ta * 32u;

        for (uint32_t p = 0u; p < 16u; p++) {
            uint32_t t0 = t_base + p * 2u;
            if (t0 >= batch) {
                dst[p] = vz;
                continue;
            }
            uint32_t t1 = t0 + 1u;

            HVX_VectorPair qg = Q6_Wqf32_vmpy_VhfVhf(tg[p], v_one_hf);
            HVX_VectorPair qu = Q6_Wqf32_vmpy_VhfVhf(tu[p], v_one_hf);

            HVX_Vector v_s0 = hvx_splat_f32(gu_tok_scales[t0]);
            HVX_Vector g0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(qg)), v_s0));
            HVX_Vector u0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(qu)), v_s0));
            HVX_Vector a0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_gelu_tanh(g0), u0));
            float inv0 = 1.0f;
            blk_exp[t0] = hmx_vec32_pow2_exp(a0, &inv0);
            HVX_Vector qa0 = Q6_Vqf32_vmpy_VsfVsf(a0, hvx_splat_f32(inv0));

            HVX_Vector qa1 = vz;
            if (t1 < batch) {
                HVX_Vector v_s1 = hvx_splat_f32(gu_tok_scales[t1]);
                HVX_Vector g1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(qg)), v_s1));
                HVX_Vector u1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(qu)), v_s1));
                HVX_Vector a1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_gelu_tanh(g1), u1));
                float inv1 = 1.0f;
                blk_exp[t1] = hmx_vec32_pow2_exp(a1, &inv1);
                qa1 = Q6_Vqf32_vmpy_VsfVsf(a1, hvx_splat_f32(inv1));
            }
            dst[p] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(qa1, qa0));
        }
    }
}

static __attribute__((noinline)) void hmx_fused_swiglu_pack_32cols(
    const void * __restrict out_gate,
    const void * __restrict out_up,
    const float * __restrict gu_tok_scales,
    uint8_t * __restrict down_act_vtcm,
    uint32_t b,
    uint32_t batch,
    uint32_t na,
    uint32_t kt_dn
) {
    const HVX_Vector v_one_hf = Q6_Vh_vsplat_R(0x3c00);
    const HVX_Vector vz = Q6_V_vzero();
    const HVX_Vector *tg_all = (const HVX_Vector *)out_gate;
    const HVX_Vector *tu_all = (const HVX_Vector *)out_up;
    int8_t *blk_exp = g_hmx_fused_blk_exp[b];

    for (uint32_t ta = 0u; ta < na; ta++) {
        const HVX_Vector *tg = tg_all + (size_t)ta * 16u;
        const HVX_Vector *tu = tu_all + (size_t)ta * 16u;
        HVX_Vector *dst = (HVX_Vector *)(down_act_vtcm + ((size_t)ta * kt_dn + b) * HMX_TILE_BYTES);
        uint32_t t_base = ta * 32u;

        for (uint32_t p = 0u; p < 16u; p++) {
            uint32_t t0 = t_base + p * 2u;
            if (t0 >= batch) {
                dst[p] = vz;
                continue;
            }
            uint32_t t1 = t0 + 1u;

            HVX_VectorPair qg = Q6_Wqf32_vmpy_VhfVhf(tg[p], v_one_hf);
            HVX_VectorPair qu = Q6_Wqf32_vmpy_VhfVhf(tu[p], v_one_hf);

            HVX_Vector v_s0 = hvx_splat_f32(gu_tok_scales[t0]);
            HVX_Vector g0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(qg)), v_s0));
            HVX_Vector u0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(qu)), v_s0));
            HVX_Vector a0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_silu_fast(g0), u0));
            float inv0 = 1.0f;
            blk_exp[t0] = hmx_vec32_pow2_exp(a0, &inv0);
            HVX_Vector qa0 = Q6_Vqf32_vmpy_VsfVsf(a0, hvx_splat_f32(inv0));

            HVX_Vector qa1 = vz;
            if (t1 < batch) {
                HVX_Vector v_s1 = hvx_splat_f32(gu_tok_scales[t1]);
                HVX_Vector g1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(qg)), v_s1));
                HVX_Vector u1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(qu)), v_s1));
                HVX_Vector a1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_silu_fast(g1), u1));
                float inv1 = 1.0f;
                blk_exp[t1] = hmx_vec32_pow2_exp(a1, &inv1);
                qa1 = Q6_Vqf32_vmpy_VsfVsf(a1, hvx_splat_f32(inv1));
            }
            dst[p] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(qa1, qa0));
        }
    }
}

static __attribute__((noinline)) void hmx_fused_ple_geglu_pack_32cols(
    const void * __restrict out_gate,
    const float * __restrict ple_l,
    const float * __restrict pg_tok_scales,
    uint8_t * __restrict proj_act_vtcm,
    uint32_t b,
    uint32_t ple_dim,
    uint32_t batch,
    uint32_t na,
    uint32_t kt_proj
) {
    const HVX_Vector v_one_hf = Q6_Vh_vsplat_R(0x3c00);
    const HVX_Vector vz = Q6_V_vzero();
    const HVX_Vector *tg_all = (const HVX_Vector *)out_gate;
    const uint32_t ple_aligned = ((((uintptr_t)ple_l) | ((size_t)ple_dim * 4u)) & 127u) == 0u;
    const uint32_t r0 = b * 32u;
    int8_t *blk_exp = g_hmx_fused_blk_exp[b];

    for (uint32_t ta = 0u; ta < na; ta++) {
        const HVX_Vector *tg = tg_all + (size_t)ta * 16u;
        HVX_Vector *dst = (HVX_Vector *)(proj_act_vtcm + ((size_t)ta * kt_proj + b) * HMX_TILE_BYTES);
        uint32_t t_base = ta * 32u;

        for (uint32_t p = 0u; p < 16u; p++) {
            uint32_t t0 = t_base + p * 2u;
            if (t0 >= batch) {
                dst[p] = vz;
                continue;
            }
            uint32_t t1 = t0 + 1u;

            HVX_VectorPair qg = Q6_Wqf32_vmpy_VhfVhf(tg[p], v_one_hf);

            HVX_Vector v_s0 = hvx_splat_f32(pg_tok_scales[t0]);
            HVX_Vector g0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(qg)), v_s0));
            const float *pl0 = ple_l + (size_t)t0 * ple_dim + r0;
            HVX_Vector u0 = ple_aligned ? *(const HVX_Vector *)pl0 : hvx_load_unaligned(pl0);
            HVX_Vector a0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_gelu_tanh(g0), u0));
            float inv0 = 1.0f;
            blk_exp[t0] = hmx_vec32_pow2_exp(a0, &inv0);
            HVX_Vector qa0 = Q6_Vqf32_vmpy_VsfVsf(a0, hvx_splat_f32(inv0));

            HVX_Vector qa1 = vz;
            if (t1 < batch) {
                HVX_Vector v_s1 = hvx_splat_f32(pg_tok_scales[t1]);
                HVX_Vector g1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(qg)), v_s1));
                const float *pl1 = ple_l + (size_t)t1 * ple_dim + r0;
                HVX_Vector u1 = ple_aligned ? *(const HVX_Vector *)pl1 : hvx_load_unaligned(pl1);
                HVX_Vector a1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_gelu_tanh(g1), u1));
                float inv1 = 1.0f;
                blk_exp[t1] = hmx_vec32_pow2_exp(a1, &inv1);
                qa1 = Q6_Vqf32_vmpy_VsfVsf(a1, hvx_splat_f32(inv1));
            }
            dst[p] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(qa1, qa0));
        }
    }
}

static __attribute__((noinline)) void hmx_fused_relu2_pack_32cols(
    const void * __restrict out_up,
    const float * __restrict up_tok_scales,
    uint8_t * __restrict down_act_vtcm,
    uint32_t b,
    uint32_t batch,
    uint32_t na,
    uint32_t kt_dn
) {
    const HVX_Vector v_one_hf = Q6_Vh_vsplat_R(0x3c00);
    const HVX_Vector vz = Q6_V_vzero();
    const HVX_Vector *tu_all = (const HVX_Vector *)out_up;
    int8_t *blk_exp = g_hmx_fused_blk_exp[b];

    for (uint32_t ta = 0u; ta < na; ta++) {
        const HVX_Vector *tu = tu_all + (size_t)ta * 16u;
        HVX_Vector *dst = (HVX_Vector *)(down_act_vtcm + ((size_t)ta * kt_dn + b) * HMX_TILE_BYTES);
        uint32_t t_base = ta * 32u;

        for (uint32_t p = 0u; p < 16u; p++) {
            uint32_t t0 = t_base + p * 2u;
            if (t0 >= batch) {
                dst[p] = vz;
                continue;
            }
            uint32_t t1 = t0 + 1u;

            HVX_VectorPair qu = Q6_Wqf32_vmpy_VhfVhf(tu[p], v_one_hf);

            HVX_Vector v_s0 = hvx_splat_f32(up_tok_scales[t0]);
            HVX_Vector u0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(qu)), v_s0));
            HVX_Vector r0 = Q6_Vsf_vmax_VsfVsf(u0, vz);
            HVX_Vector a0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r0, r0));
            float inv0 = 1.0f;
            blk_exp[t0] = hmx_vec32_pow2_exp(a0, &inv0);
            HVX_Vector qa0 = Q6_Vqf32_vmpy_VsfVsf(a0, hvx_splat_f32(inv0));

            HVX_Vector qa1 = vz;
            if (t1 < batch) {
                HVX_Vector v_s1 = hvx_splat_f32(up_tok_scales[t1]);
                HVX_Vector u1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(qu)), v_s1));
                HVX_Vector r1 = Q6_Vsf_vmax_VsfVsf(u1, vz);
                HVX_Vector a1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r1, r1));
                float inv1 = 1.0f;
                blk_exp[t1] = hmx_vec32_pow2_exp(a1, &inv1);
                qa1 = Q6_Vqf32_vmpy_VsfVsf(a1, hvx_splat_f32(inv1));
            }
            dst[p] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(qa1, qa0));
        }
    }
}

static __attribute__((noinline)) void run_hmx_fused_rescale_act_slice(uint32_t tid) {
    const hmx_fused_mlp_job_t *j = &g_hmx_fused_job;
    const uint32_t total_pairs = j->na * 16u;
    const uint32_t batch = j->batch;
    const uint32_t kt_dn = j->kt_dn;
    const HVX_Vector vz = Q6_V_vzero();

    for (uint32_t idx = tid; idx < total_pairs; idx += g_ctx.n_threads) {
        uint32_t ta = idx >> 4;
        uint32_t p  = idx & 15u;
        uint32_t t0 = ta * 32u + p * 2u;
        uint32_t t1 = t0 + 1u;

        if (t0 >= batch) {
            g_hmx_act.tok_scales[t0] = 1.0f;
            g_hmx_act.tok_scales[t1] = 1.0f;
            continue;
        }
        uint32_t has_t1 = (t1 < batch) ? 1u : 0u;

        int32_t emax0 = -128;
        int32_t emax1 = -128;
        for (uint32_t g = 0u; g < kt_dn; g++) {
            int32_t e0 = (int32_t)g_hmx_fused_blk_exp[g][t0];
            if (e0 > emax0) emax0 = e0;
            if (has_t1) {
                int32_t e1 = (int32_t)g_hmx_fused_blk_exp[g][t1];
                if (e1 > emax1) emax1 = e1;
            }
        }

        if (emax0 == -128) {
            g_hmx_act.tok_scales[t0] = 1.0f;
        } else {
            union { uint32_t u; float f; } s0;
            s0.u = (uint32_t)(emax0 + 127) << 23;
            g_hmx_act.tok_scales[t0] = s0.f;
        }
        if (has_t1 && emax1 != -128) {
            union { uint32_t u; float f; } s1;
            s1.u = (uint32_t)(emax1 + 127) << 23;
            g_hmx_act.tok_scales[t1] = s1.f;
        } else {
            g_hmx_act.tok_scales[t1] = 1.0f;
        }

        HVX_Vector *act_ta = (HVX_Vector *)(j->down_act_vtcm + (size_t)ta * kt_dn * HMX_TILE_BYTES);
        for (uint32_t g = 0u; g < kt_dn; g++) {
            int32_t e0 = (int32_t)g_hmx_fused_blk_exp[g][t0];
            uint16_t h0;
            if (e0 == -128) {
                h0 = 0x3c00u;
            } else {
                int32_t d0 = emax0 - e0;
                h0 = (d0 <= 14) ? (uint16_t)((15 - d0) << 10) : 0x0000u;
            }

            uint16_t h1 = 0x3c00u;
            if (has_t1) {
                int32_t e1 = (int32_t)g_hmx_fused_blk_exp[g][t1];
                if (e1 != -128) {
                    int32_t d1 = emax1 - e1;
                    h1 = (d1 <= 14) ? (uint16_t)((15 - d1) << 10) : 0x0000u;
                }
            }

            if (h0 == 0x3c00u && h1 == 0x3c00u) continue;
            if (h0 == 0x0000u && h1 == 0x0000u) {
                act_ta[(size_t)g * 16u + p] = vz;
                continue;
            }
            HVX_Vector v_mul = Q6_V_vsplat_R((int32_t)(((uint32_t)h1 << 16) | (uint32_t)h0));
            HVX_Vector v = act_ta[(size_t)g * 16u + p];
            act_ta[(size_t)g * 16u + p] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v, v_mul));
        }
    }
}

static inline int hmx_try_convert_one_slot(hmx_gemm_job_t *j) {
    for (uint32_t s = 0u; s < j->n_slots; s++) {
        uint32_t expected = HMX_SLOT_OUT_READY;
        if (__atomic_compare_exchange_n(
                &j->slot_state[s], &expected, HMX_SLOT_CONVERTING,
                0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
            uint32_t b = __atomic_load_n(&j->slot_block[s], __ATOMIC_ACQUIRE);
            const uint8_t *slot_ptr = j->ring_vtcm + (size_t)s * j->slot_stride_bytes;
            const uint8_t *out_ptr = slot_ptr + j->slot_wgt_bytes;
            if (j->fused_ple_src) {
                hmx_fused_ple_geglu_pack_32cols(
                    out_ptr, j->fused_ple_src, g_hmx_act.tok_scales,
                    j->fused_dst_act_vtcm, b, j->rows, j->batch, j->na, j->fused_dst_kt
                );
            } else if (j->fused_relu2) {
                hmx_fused_relu2_pack_32cols(
                    out_ptr, g_hmx_fused_gu_scales,
                    j->fused_dst_act_vtcm, b, j->batch, j->na, j->fused_dst_kt
                );
            } else if (j->dtype == MAT_DTYPE_FITQ) {
                hmx_unpack_out_fitq_32rows(
                    out_ptr, j->out, g_hmx_act.tok_scales,
                    j->fitq_srow, j->fitq_srow_post_scale,
                    b * 32u, j->rows, j->batch, j->na,
                    j->accumulate, j->fitq_apply_srow
                );
            } else {
                hmx_unpack_out_32rows(
                    out_ptr, j->out, g_hmx_act.tok_scales,
                    b * 32u, j->rows, j->batch, j->na, j->accumulate
                );
            }
            thread_handoff_sync();
            __atomic_store_n(&j->slot_expected[s], b + j->n_slots, __ATOMIC_RELEASE);
            __atomic_store_n(&j->slot_state[s], HMX_SLOT_FREE, __ATOMIC_RELEASE);
            return 1;
        }
    }
    return 0;
}

static inline void hmx_trip_timeout(hmx_gemm_job_t *j) {
    __atomic_store_n(&j->abort_flag, 1u, __ATOMIC_RELEASE);
    g_hmx.step = HMX_STEP_RUNTIME_OFF;
    g_hmx.last_rc = -110;
    __atomic_store_n(&g_hmx.ok, 0u, __ATOMIC_RELEASE);
}

static inline void hmx_l2fetch_mat_block(
    uint32_t dtype,
    const uint8_t *qs_all, const uint8_t *hi_all, const uint16_t *sc_all,
    uint32_t r0, uint32_t cols, uint32_t k0, uint32_t k_len
) {
    if (dtype == HMX_DTYPE_F32_RM) {
        const uint32_t f_stride = cols * 4u;
        const uint32_t f_width  = k_len * 4u;
        if (f_stride <= 32768u && f_width <= 32768u) {
            l2fetch_2d(qs_all + ((size_t)r0 * cols + k0) * 4u, f_width, f_stride, 32u);
        }
        return;
    }
    if (dtype == MAT_DTYPE_FITQ) {
        const fitq_matrix_hdr_t *hdr = (const fitq_matrix_hdr_t *)qs_all;
        const uint32_t *words = (const uint32_t *)qs_all;
        const uint32_t *streams = words + hdr->streams_off_w;
        if (hdr->code_id == FITQ_PLAIN8_CODE_ID) {
            l2fetch_2d((const uint8_t *)streams + (size_t)r0 * cols + k0, k_len, cols, 32u);
        } else if (hdr->code_id < 15u) {
            uint32_t w_words = g_fitq_codes[hdr->code_id].words_per_tile;
            uint32_t nt_n = hdr->rows >> 4;
            uint32_t nt_k = cols >> 4;
            uint32_t t0 = ((r0 >> 4) >> 5) << 5;
            uint32_t g_tiles = (nt_n - t0 < 32u) ? (nt_n - t0) : 32u;
            uint32_t kt0 = k0 >> 4;
            uint32_t k_tiles = k_len >> 4;
            uint32_t pf_kt = (k_tiles < 2u) ? k_tiles : 2u;
            const uint32_t *p = streams + (size_t)t0 * nt_k * w_words + (size_t)kt0 * w_words * g_tiles;
            uint32_t bytes = pf_kt * w_words * g_tiles * 4u;
            fitq_l2fetch_bytes(p, bytes);
        }
        return;
    }
    const uint32_t s_stride = (cols >> 5) * 2u;
    const uint32_t s_width  = (k_len >> 5) * 2u;
    if (dtype == MAT_DTYPE_Q3_G32) {
        const uint32_t lo_stride = cols >> 2;
        const uint32_t lo_width  = k_len >> 2;
        const uint32_t hi_stride = cols >> 3;
        const uint32_t hi_width  = k_len >> 3;
        l2fetch_2d(qs_all + (size_t)r0 * lo_stride + (size_t)(k0 >> 2), lo_width, lo_stride, 32u);
        l2fetch_2d(hi_all + (size_t)r0 * hi_stride + (size_t)(k0 >> 3), hi_width, hi_stride, 32u);
    } else {
        const uint32_t q_stride = cols >> 1;
        const uint32_t q_width  = k_len >> 1;
        l2fetch_2d(qs_all + (size_t)r0 * q_stride + (size_t)(k0 >> 1), q_width, q_stride, 32u);
    }
    l2fetch_2d((const uint8_t *)sc_all + (size_t)r0 * s_stride + (size_t)(k0 >> 5) * 2u, s_width, s_stride, 32u);
}

static inline int hmx_wait_slot_free(hmx_gemm_job_t *j, uint32_t b, uint32_t s) {
    uint64_t t_start = read_utimer();
    while (__atomic_load_n(&j->slot_state[s], __ATOMIC_ACQUIRE) != HMX_SLOT_FREE
           || __atomic_load_n(&j->slot_expected[s], __ATOMIC_ACQUIRE) != b) {
        if (__atomic_load_n(&j->abort_flag, __ATOMIC_ACQUIRE) != 0u) return 0;
        if (hmx_try_convert_one_slot(j)) continue;
        if (read_utimer() - t_start > HMX_WAIT_TIMEOUT_TICKS) {
            hmx_trip_timeout(j);
            return 0;
        }
        hmx_spin_pause();
    }
    return 1;
}

#if AEGON_HMX_ACTIVE
static __attribute__((noinline)) int hmx_t0_try_help_one_block(
    hmx_gemm_job_t *j, uint32_t cur_b, hmx_thr_scratch_t *scr
) {
    uint32_t nb = __atomic_load_n(&j->next_block, __ATOMIC_ACQUIRE);
    if (nb >= j->n_blocks || nb >= cur_b + j->n_slots) return 0;
    uint32_t hs = nb % j->n_slots;
    if (__atomic_load_n(&j->slot_state[hs], __ATOMIC_ACQUIRE) != HMX_SLOT_FREE
        || __atomic_load_n(&j->slot_expected[hs], __ATOMIC_ACQUIRE) != nb) {
        return 0;
    }
    if (!__atomic_compare_exchange_n(&j->next_block, &nb, nb + 1u, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
        return 0;
    }

    uint8_t *dst_slot = j->ring_vtcm + (size_t)hs * j->slot_stride_bytes;
    hmx_l2fetch_mat_block(j->dtype, j->qs_all, j->hi_all, j->sc_all, nb * 32u, j->cols, j->k0, j->k_len);
    hmx_expand_mat_32rows_kchunk(
        j->dtype, dst_slot, j->qs_all, j->hi_all, j->sc_all, nb * 32u,
        j->cols, j->k0, j->k_len, j->striped, scr
    );
    thread_handoff_sync();
    __atomic_store_n(&j->slot_block[hs], nb, __ATOMIC_RELEASE);
    __atomic_store_n(&j->slot_state[hs], HMX_SLOT_WGT_READY, __ATOMIC_RELEASE);
    return 1;
}
#endif

static inline uint32_t hmx_udma_was_tripped(void) {
    return __atomic_load_n(&g_hmx_udma_tripped, __ATOMIC_ACQUIRE);
}

static inline uint32_t hmx_udma_hw_ready(void) {
#ifdef __hexagon__
    return (__atomic_load_n(&g_udma_ok, __ATOMIC_ACQUIRE) != 0u
        && __atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) == 0u
        && g_ctx.udma_buf_vtcm != NULL
        && g_ctx.udma_desc_vtcm != NULL
        && g_ctx.vtcm_bytes >= UDMA_VTCM_MIN_BYTES) ? 1u : 0u;
#elif defined(AEGON_HMX_HOST_SIM)
    return (__atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) == 0u) ? 1u : 0u;
#else
    return 0u;
#endif
}

static inline uint32_t hmx_udma_can_stage_gemm(const hmx_gemm_job_t *j) {
    return (j->use_udma != 0u
        && j->dtype == MAT_DTYPE_Q4_G32
        && j->k0 == 0u
        && j->k_len == j->cols
        && j->cols <= HMX_UDMA_GEMM_MAX_COLS
        && hmx_udma_hw_ready()) ? 1u : 0u;
}

static inline uint32_t hmx_udma_can_stage_fused(const hmx_fused_mlp_job_t *j) {
    return (j->use_udma != 0u
        && j->gate_dtype == MAT_DTYPE_Q4_G32
        && j->up_dtype == MAT_DTYPE_Q4_G32
        && j->hs <= HMX_UDMA_FUSED_MAX_HS
        && hmx_udma_hw_ready()) ? 1u : 0u;
}

static inline uint8_t *hmx_udma_thr_buf(uint32_t tid) {
#ifdef __hexagon__
    return g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES;
#elif defined(AEGON_HMX_HOST_SIM)
    return g_hmx_udma_sim_buf[tid];
#else
    (void)tid;
    return NULL;
#endif
}

static inline void hmx_udma_start_gemm_block(
    const hmx_gemm_job_t *j,
    uint32_t b,
    uint8_t *slot_buf,
    udma_desc_slot_t *desc_bank,
    uint32_t ctrl_flags
) {
    size_t q_stride = (size_t)(j->cols >> 1);
    size_t sc_groups = (size_t)(j->cols >> 5);
    uint32_t q_bytes = (uint32_t)(32u * q_stride);
    uint32_t s_bytes = (uint32_t)(32u * sc_groups * 2u);
    uint32_t r0 = b * 32u;
    const uint8_t *qs_src = j->qs_all + (size_t)r0 * q_stride;
    const uint16_t *sc_src = j->sc_all + (size_t)r0 * sc_groups;
#ifdef __hexagon__
    udma_desc_1d_t *dq = &desc_bank[0].d1;
    udma_desc_1d_t *ds = &desc_bank[1].d1;
    udma_build_1d(dq, ds,   qs_src, slot_buf + 0u,                   q_bytes, ctrl_flags);
    udma_build_1d(ds, NULL, sc_src, slot_buf + HMX_UDMA_GEMM_SC_OFF, s_bytes, ctrl_flags);
    udma_desc_publish(dq);
    udma_desc_publish(ds);
    udma_start(dq);
#elif defined(AEGON_HMX_HOST_SIM)
    (void)desc_bank;
    (void)ctrl_flags;
    __builtin_memcpy(slot_buf + 0u, qs_src, q_bytes);
    __builtin_memcpy(slot_buf + HMX_UDMA_GEMM_SC_OFF, sc_src, s_bytes);
    __atomic_fetch_add(&g_hmx_udma_sim_used, 1u, __ATOMIC_RELAXED);
#else
    (void)desc_bank; (void)ctrl_flags; (void)qs_src; (void)sc_src; (void)q_bytes; (void)s_bytes; (void)slot_buf;
#endif
}

static inline void hmx_udma_start_fused_block(
    const hmx_fused_mlp_job_t *j,
    uint32_t b,
    uint8_t *slot_buf,
    udma_desc_slot_t *desc_bank,
    uint32_t ctrl_flags
) {
    size_t q_stride = (size_t)(j->hs >> 1);
    size_t sc_groups = (size_t)(j->hs >> 5);
    uint32_t q_bytes = (uint32_t)(32u * q_stride);
    uint32_t s_bytes = (uint32_t)(32u * sc_groups * 2u);
    uint32_t r0 = j->k0 + b * 32u;
    const uint8_t  *g_qs = j->gate_qs + (size_t)r0 * q_stride;
    const uint16_t *g_sc = j->gate_sc + (size_t)r0 * sc_groups;
    const uint8_t  *u_qs = j->up_qs   + (size_t)r0 * q_stride;
    const uint16_t *u_sc = j->up_sc   + (size_t)r0 * sc_groups;
#ifdef __hexagon__
    udma_desc_1d_t *d0 = &desc_bank[0].d1;
    udma_desc_1d_t *d1 = &desc_bank[1].d1;
    udma_desc_1d_t *d2 = &desc_bank[2].d1;
    udma_desc_1d_t *d3 = &desc_bank[3].d1;
    udma_build_1d(d0, d1,   g_qs, slot_buf + HMX_UDMA_FUSED_G_QS_OFF, q_bytes, ctrl_flags);
    udma_build_1d(d1, d2,   g_sc, slot_buf + HMX_UDMA_FUSED_G_SC_OFF, s_bytes, ctrl_flags);
    udma_build_1d(d2, d3,   u_qs, slot_buf + HMX_UDMA_FUSED_U_QS_OFF, q_bytes, ctrl_flags);
    udma_build_1d(d3, NULL, u_sc, slot_buf + HMX_UDMA_FUSED_U_SC_OFF, s_bytes, ctrl_flags);
    udma_desc_publish(d0);
    udma_desc_publish(d1);
    udma_desc_publish(d2);
    udma_desc_publish(d3);
    udma_start(d0);
#elif defined(AEGON_HMX_HOST_SIM)
    (void)desc_bank;
    (void)ctrl_flags;
    __builtin_memcpy(slot_buf + HMX_UDMA_FUSED_G_QS_OFF, g_qs, q_bytes);
    __builtin_memcpy(slot_buf + HMX_UDMA_FUSED_G_SC_OFF, g_sc, s_bytes);
    __builtin_memcpy(slot_buf + HMX_UDMA_FUSED_U_QS_OFF, u_qs, q_bytes);
    __builtin_memcpy(slot_buf + HMX_UDMA_FUSED_U_SC_OFF, u_sc, s_bytes);
    __atomic_fetch_add(&g_hmx_udma_sim_used, 1u, __ATOMIC_RELAXED);
#else
    (void)desc_bank; (void)ctrl_flags; (void)g_qs; (void)g_sc; (void)u_qs; (void)u_sc; (void)q_bytes; (void)s_bytes; (void)slot_buf;
#endif
}

static inline int hmx_udma_wait_or_halt(uint32_t *inflight, uint32_t b_cur) {
    if (!*inflight) return UDMA_OK;
    *inflight = 0u;
#ifdef __hexagon__
    (void)b_cur;
    uint32_t st = 0u;
    int rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &st);
    if (rc != UDMA_OK) {
        if (rc == UDMA_ERR_DM) {
            (void)udma_pause();
        }
        __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
        __atomic_store_n(&g_hmx_udma_tripped, 1u, __ATOMIC_RELEASE);
    }
    return rc;
#elif defined(AEGON_HMX_HOST_SIM)
    int32_t fb = __atomic_load_n(&g_hmx_udma_sim_fail_block, __ATOMIC_ACQUIRE);
    if (fb >= 0 && b_cur == (uint32_t)fb) {
        if (__atomic_compare_exchange_n(
                &g_hmx_udma_sim_fail_block, &fb, -1,
                0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
            __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
            __atomic_store_n(&g_hmx_udma_tripped, 1u, __ATOMIC_RELEASE);
            return UDMA_ERR_TIMEOUT;
        }
    }
    int32_t cur = __atomic_load_n(&g_hmx_udma_sim_fail_after, __ATOMIC_ACQUIRE);
    while (cur >= 0) {
        int32_t nxt = (cur == 0) ? -1 : (cur - 1);
        if (__atomic_compare_exchange_n(
                &g_hmx_udma_sim_fail_after, &cur, nxt,
                0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            if (cur == 0) {
                __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
                __atomic_store_n(&g_hmx_udma_tripped, 1u, __ATOMIC_RELEASE);
                return UDMA_ERR_TIMEOUT;
            }
            break;
        }
    }
    return UDMA_OK;
#else
    (void)b_cur;
    return UDMA_OK;
#endif
}

#if AEGON_HMX_ACTIVE
static __attribute__((noinline)) void run_hmx_q4_gemm_b_udma_worker(
    hmx_gemm_job_t *j, hmx_thr_scratch_t *scr, uint32_t tid
) {
    const uint32_t n_blocks = j->n_blocks;
    const uint32_t n_slots  = j->n_slots;
    uint8_t *slot_buf[2];
    slot_buf[0] = hmx_udma_thr_buf(tid);
    slot_buf[1] = slot_buf[0] + UDMA_SLOT_BYTES;
    udma_desc_slot_t *desc_bank[2] = { NULL, NULL };
#ifdef __hexagon__
    desc_bank[0] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 0u;
    desc_bank[1] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 4u;
#endif
    uint32_t ctrl_flags = udma_mode_ctrl_flags(g_udma_default_mode);
    uint32_t inflight = 0u;
    uint32_t p = 0u;

    uint32_t b_cur = __atomic_fetch_add(&j->next_block, 1u, __ATOMIC_ACQ_REL);
    if (b_cur < n_blocks) {
        hmx_udma_start_gemm_block(j, b_cur, slot_buf[0], desc_bank[0], ctrl_flags);
        inflight = 1u;
    }

    while (b_cur < n_blocks) {
        if (__atomic_load_n(&j->abort_flag, __ATOMIC_ACQUIRE) != 0u) {
            (void)hmx_udma_wait_or_halt(&inflight, b_cur);
            return;
        }
        (void)hmx_try_convert_one_slot(j);

        if (hmx_udma_wait_or_halt(&inflight, b_cur) != UDMA_OK) {
            hmx_l2fetch_mat_block(j->dtype, j->qs_all, j->hi_all, j->sc_all, b_cur * 32u, j->cols, j->k0, j->k_len);
            break;
        }

        uint32_t b_next = __atomic_fetch_add(&j->next_block, 1u, __ATOMIC_ACQ_REL);
        uint32_t next_p = p ^ 1u;
        uint32_t use_next = (b_next < n_blocks
            && __atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) == 0u) ? 1u : 0u;
        if (use_next) {
            hmx_udma_start_gemm_block(j, b_next, slot_buf[next_p], desc_bank[next_p], ctrl_flags);
            inflight = 1u;
        } else if (b_next < n_blocks) {
            hmx_l2fetch_mat_block(j->dtype, j->qs_all, j->hi_all, j->sc_all, b_next * 32u, j->cols, j->k0, j->k_len);
        }

        uint32_t s = b_cur % n_slots;
        if (!hmx_wait_slot_free(j, b_cur, s)) {
            (void)hmx_udma_wait_or_halt(&inflight, b_next);
            return;
        }

        uint8_t *slot_ptr = j->ring_vtcm + (size_t)s * j->slot_stride_bytes;
        hmx_expand_q4_32rows_kchunk(
            slot_ptr,
            slot_buf[p],
            (const uint16_t *)(slot_buf[p] + HMX_UDMA_GEMM_SC_OFF),
            0u, j->cols, 0u, j->cols, j->striped, scr
        );
        thread_handoff_sync();
        __atomic_store_n(&j->slot_block[s], b_cur, __ATOMIC_RELEASE);
        __atomic_store_n(&j->slot_state[s], HMX_SLOT_WGT_READY, __ATOMIC_RELEASE);

        b_cur = b_next;
        p = next_p;
        if (!use_next) break;
    }

    while (b_cur < n_blocks) {
        if (__atomic_load_n(&j->abort_flag, __ATOMIC_ACQUIRE) != 0u) return;
        (void)hmx_try_convert_one_slot(j);

        uint32_t b_next = __atomic_fetch_add(&j->next_block, 1u, __ATOMIC_ACQ_REL);
        if (b_next < n_blocks) {
            hmx_l2fetch_mat_block(j->dtype, j->qs_all, j->hi_all, j->sc_all, b_next * 32u, j->cols, j->k0, j->k_len);
        }

        uint32_t s = b_cur % n_slots;
        if (!hmx_wait_slot_free(j, b_cur, s)) return;

        uint8_t *slot_ptr = j->ring_vtcm + (size_t)s * j->slot_stride_bytes;
        hmx_expand_mat_32rows_kchunk(
            j->dtype, slot_ptr, j->qs_all, j->hi_all, j->sc_all, b_cur * 32u,
            j->cols, j->k0, j->k_len, j->striped, scr
        );
        thread_handoff_sync();
        __atomic_store_n(&j->slot_block[s], b_cur, __ATOMIC_RELEASE);
        __atomic_store_n(&j->slot_state[s], HMX_SLOT_WGT_READY, __ATOMIC_RELEASE);

        b_cur = b_next;
    }

    uint64_t t_drain = read_utimer();
    for (;;) {
        if (__atomic_load_n(&j->abort_flag, __ATOMIC_ACQUIRE) != 0u) return;
        if (hmx_try_convert_one_slot(j)) {
            t_drain = read_utimer();
            continue;
        }
        if (__atomic_load_n(&j->hmx_done, __ATOMIC_ACQUIRE) != 0u) {
            uint32_t any_pending = 0u;
            for (uint32_t s = 0u; s < n_slots; s++) {
                if (__atomic_load_n(&j->slot_state[s], __ATOMIC_ACQUIRE) == HMX_SLOT_OUT_READY) {
                    any_pending = 1u;
                    break;
                }
            }
            if (!any_pending) break;
        }
        if (read_utimer() - t_drain > HMX_WAIT_TIMEOUT_TICKS) {
            hmx_trip_timeout(j);
            return;
        }
        hmx_spin_pause();
    }
}
#endif

static __attribute__((noinline)) void run_hmx_q4_gemm_b_slice(uint32_t tid) {
    hmx_gemm_job_t *j = &g_hmx_job;
    hmx_thr_scratch_t *scr = &g_hmx_thr_scratch[tid];
    const uint32_t n_blocks = j->n_blocks;
    const uint32_t n_slots  = j->n_slots;

#if !AEGON_HMX_ACTIVE
    (void)scr;
    (void)n_blocks;
    (void)n_slots;
    if (tid == 0u) __atomic_store_n(&j->abort_flag, 1u, __ATOMIC_RELEASE);
    return;
#else
    if (g_ctx.n_threads <= 1u) {
        uint8_t *wgt_ptr = j->ring_vtcm;
        uint8_t *out_ptr = wgt_ptr + j->slot_wgt_bytes;
        const uint8_t *bias_p = j->bias_vtcm;
        const uint8_t *act_p0 = j->act_vtcm;
        size_t act_step = (size_t)j->kt * HMX_TILE_BYTES;

        if (n_blocks > 0u) {
            hmx_l2fetch_mat_block(j->dtype, j->qs_all, j->hi_all, j->sc_all, 0u, j->cols, j->k0, j->k_len);
        }

        for (uint32_t b = 0u; b < n_blocks; b++) {
#if defined(AEGON_HMX_HOST_SIM) && !defined(__hexagon__)
            if (b == j->sim_fail_block) {
                g_hmx.step = HMX_STEP_RUNTIME_OFF;
                __atomic_store_n(&g_hmx.ok, 0u, __ATOMIC_RELEASE);
                __atomic_store_n(&j->abort_flag, 1u, __ATOMIC_RELEASE);
                return;
            }
#endif
            if (b + 1u < n_blocks) {
                hmx_l2fetch_mat_block(j->dtype, j->qs_all, j->hi_all, j->sc_all, (b + 1u) * 32u, j->cols, j->k0, j->k_len);
            }
            hmx_expand_mat_32rows_kchunk(
                j->dtype, wgt_ptr, j->qs_all, j->hi_all, j->sc_all, b * 32u,
                j->cols, j->k0, j->k_len, j->striped, scr
            );
            thread_handoff_sync();
            for (uint32_t ta = 0u; ta < j->na; ta++) {
                hmx_f16_mul_tiles(
                    act_p0 + (size_t)ta * act_step, wgt_ptr, j->kt, bias_p,
                    out_ptr + (size_t)ta * HMX_TILE_BYTES
                );
            }
            hmx_wait_tile(out_ptr + (size_t)(j->na - 1u) * HMX_TILE_BYTES);
            if (j->fused_ple_src) {
                hmx_fused_ple_geglu_pack_32cols(
                    out_ptr, j->fused_ple_src, g_hmx_act.tok_scales,
                    j->fused_dst_act_vtcm, b, j->rows, j->batch, j->na, j->fused_dst_kt
                );
            } else if (j->fused_relu2) {
                hmx_fused_relu2_pack_32cols(
                    out_ptr, g_hmx_fused_gu_scales,
                    j->fused_dst_act_vtcm, b, j->batch, j->na, j->fused_dst_kt
                );
            } else if (j->dtype == MAT_DTYPE_FITQ) {
                hmx_unpack_out_fitq_32rows(
                    out_ptr, j->out, g_hmx_act.tok_scales,
                    j->fitq_srow, j->fitq_srow_post_scale,
                    b * 32u, j->rows, j->batch, j->na,
                    j->accumulate, j->fitq_apply_srow
                );
            } else {
                hmx_unpack_out_32rows(
                    out_ptr, j->out, g_hmx_act.tok_scales,
                    b * 32u, j->rows, j->batch, j->na, j->accumulate
                );
            }
        }
        return;
    }

    if (tid == 0u) {
        const uint8_t *bias_p   = j->bias_vtcm;
        const uint8_t *act_p0   = j->act_vtcm;
        const size_t   act_step = (size_t)j->kt * HMX_TILE_BYTES;

        uint32_t pending = HMX_MAX_RING_SLOTS;
        for (uint32_t b = 0u; b < n_blocks; b++) {
#if defined(AEGON_HMX_HOST_SIM) && !defined(__hexagon__)
            if (b == j->sim_fail_block) {
                g_hmx.step = HMX_STEP_RUNTIME_OFF;
                __atomic_store_n(&g_hmx.ok, 0u, __ATOMIC_RELEASE);
                __atomic_store_n(&j->abort_flag, 1u, __ATOMIC_RELEASE);
                return;
            }
#endif
            uint32_t s = b % n_slots;
            uint64_t t_start = read_utimer();
            while (__atomic_load_n(&j->slot_state[s], __ATOMIC_ACQUIRE) != HMX_SLOT_WGT_READY
                   || __atomic_load_n(&j->slot_block[s], __ATOMIC_ACQUIRE) != b) {
                if (__atomic_load_n(&j->abort_flag, __ATOMIC_ACQUIRE) != 0u) {
                    return;
                }
                if (pending < HMX_MAX_RING_SLOTS) {
                    hmx_publish_output(j, pending);
                    pending = HMX_MAX_RING_SLOTS;
                    continue;
                }
                if (hmx_try_convert_one_slot(j)) {
                    t_start = read_utimer();
                    continue;
                }
                if (hmx_t0_try_help_one_block(j, b, scr)) {
                    t_start = read_utimer();
                    continue;
                }
                if (read_utimer() - t_start > HMX_WAIT_TIMEOUT_TICKS) {
                    hmx_trip_timeout(j);
                    return;
                }
                hmx_spin_pause();
            }
            thread_handoff_sync();

            uint8_t *slot_ptr = j->ring_vtcm + (size_t)s * j->slot_stride_bytes;
            uint8_t *out_p0   = slot_ptr + j->slot_wgt_bytes;
            for (uint32_t ta = 0u; ta < j->na; ta++) {
                hmx_f16_mul_tiles(
                    act_p0 + (size_t)ta * act_step, slot_ptr, j->kt, bias_p,
                    out_p0 + (size_t)ta * HMX_TILE_BYTES
                );
            }
            if (pending < HMX_MAX_RING_SLOTS) hmx_publish_output(j, pending);
            pending = s;
        }
        if (pending < HMX_MAX_RING_SLOTS) hmx_publish_output(j, pending);

        __atomic_store_n(&j->hmx_done, 1u, __ATOMIC_RELEASE);
        while (hmx_try_convert_one_slot(j)) {}
        return;
    }

    if (j->use_udma && hmx_udma_can_stage_gemm(j)) {
        run_hmx_q4_gemm_b_udma_worker(j, scr, tid);
        return;
    }

    uint32_t b_cur = __atomic_fetch_add(&j->next_block, 1u, __ATOMIC_ACQ_REL);
    if (b_cur < n_blocks) {
        hmx_l2fetch_mat_block(j->dtype, j->qs_all, j->hi_all, j->sc_all, b_cur * 32u, j->cols, j->k0, j->k_len);
    }

    while (b_cur < n_blocks) {
        if (__atomic_load_n(&j->abort_flag, __ATOMIC_ACQUIRE) != 0u) return;
        (void)hmx_try_convert_one_slot(j);

        uint32_t b_next = __atomic_fetch_add(&j->next_block, 1u, __ATOMIC_ACQ_REL);
        if (b_next < n_blocks) {
            hmx_l2fetch_mat_block(j->dtype, j->qs_all, j->hi_all, j->sc_all, b_next * 32u, j->cols, j->k0, j->k_len);
        }

        uint32_t s = b_cur % n_slots;
        if (!hmx_wait_slot_free(j, b_cur, s)) return;

        uint8_t *slot_ptr = j->ring_vtcm + (size_t)s * j->slot_stride_bytes;
        hmx_expand_mat_32rows_kchunk(
            j->dtype, slot_ptr, j->qs_all, j->hi_all, j->sc_all, b_cur * 32u,
            j->cols, j->k0, j->k_len, j->striped, scr
        );
        thread_handoff_sync();
        __atomic_store_n(&j->slot_block[s], b_cur, __ATOMIC_RELEASE);
        __atomic_store_n(&j->slot_state[s], HMX_SLOT_WGT_READY, __ATOMIC_RELEASE);

        b_cur = b_next;
    }

    uint64_t t_drain = read_utimer();
    for (;;) {
        if (__atomic_load_n(&j->abort_flag, __ATOMIC_ACQUIRE) != 0u) return;
        if (hmx_try_convert_one_slot(j)) {
            t_drain = read_utimer();
            continue;
        }
        if (__atomic_load_n(&j->hmx_done, __ATOMIC_ACQUIRE) != 0u) {
            uint32_t any_pending = 0u;
            for (uint32_t s = 0u; s < n_slots; s++) {
                if (__atomic_load_n(&j->slot_state[s], __ATOMIC_ACQUIRE) == HMX_SLOT_OUT_READY) {
                    any_pending = 1u;
                    break;
                }
            }
            if (!any_pending) break;
        }
        if (read_utimer() - t_drain > HMX_WAIT_TIMEOUT_TICKS) {
            hmx_trip_timeout(j);
            return;
        }
        hmx_spin_pause();
    }
#endif
}

static __attribute__((noinline)) void run_hmx_bench_wexp_slice(uint32_t tid) {
    hmx_gemm_job_t *j = &g_hmx_job;
    hmx_thr_scratch_t *scr = &g_hmx_thr_scratch[tid];
    uint8_t *dst = j->ring_vtcm + (size_t)(tid % j->n_slots) * j->slot_stride_bytes;
    const uint32_t n_blocks = j->n_blocks;

    uint32_t b_cur = __atomic_fetch_add(&j->next_block, 1u, __ATOMIC_ACQ_REL);
    if (b_cur < n_blocks) {
        hmx_l2fetch_mat_block(j->dtype, j->qs_all, j->hi_all, j->sc_all, b_cur * 32u, j->cols, j->k0, j->k_len);
    }

    while (b_cur < n_blocks) {
        uint32_t b_next = __atomic_fetch_add(&j->next_block, 1u, __ATOMIC_ACQ_REL);
        if (b_next < n_blocks) {
            hmx_l2fetch_mat_block(j->dtype, j->qs_all, j->hi_all, j->sc_all, b_next * 32u, j->cols, j->k0, j->k_len);
        }
        hmx_expand_mat_32rows_kchunk(
            j->dtype, dst, j->qs_all, j->hi_all, j->sc_all, b_cur * 32u,
            j->cols, j->k0, j->k_len, j->striped, scr
        );
        b_cur = b_next;
    }
}

static __attribute__((noinline)) void run_hmx_bench_outcvt_slice(uint32_t tid) {
    hmx_gemm_job_t *j = &g_hmx_job;
    const uint8_t *src = j->ring_vtcm + j->slot_wgt_bytes;
    for (uint32_t b = tid; b < j->n_blocks; b += g_ctx.n_threads) {
        hmx_unpack_out_32rows(
            src, j->out, g_hmx_act.tok_scales,
            b * 32u, j->rows, j->batch, j->na, 0u
        );
    }
}

static inline int hmx_can_handle(uint32_t rows, uint32_t cols, uint32_t batch) {
    if (__atomic_load_n(&g_hmx.ok, __ATOMIC_ACQUIRE) == 0u) return 0;
    if (rows == 0u || (rows & 31u) != 0u) return 0;
    if (cols == 0u || cols > HMX_MAX_COLS || (cols & 255u) != 0u) return 0;
    if (batch == 0u || batch > HMX_MAX_BATCH) return 0;
    if (!g_hmx.vtcm_base || g_hmx.vtcm_bytes < HMX_TILE_BYTES * 8u) return 0;
    return 1;
}

static inline int hmx_can_handle_dtype(uint32_t dtype, uint32_t rows, uint32_t cols, uint32_t batch) {
    if (dtype == MAT_DTYPE_Q4_G32 || dtype == HMX_DTYPE_F32_RM) {
        return hmx_can_handle(rows, cols, batch);
    }
    if (dtype == MAT_DTYPE_Q3_G32) {
        return ((cols & 511u) == 0u) && hmx_can_handle(rows, cols, batch);
    }
    return 0;
}

static inline int hmx_mat_eligible(
    uint32_t dtype, uint32_t had_log2, uint32_t rows, uint32_t cols, uint32_t batch
) {
    if (had_log2 != 0u || batch < HMX_PREFILL_MIN_B) return 0;
    return hmx_can_handle_dtype(dtype, rows, cols, batch);
}

static inline void hmx_setup_kchunk_job(
    hmx_gemm_job_t *j,
    const float *x_all, const uint8_t *qs_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out, uint32_t striped,
    uint32_t k0, uint32_t k_len, uint32_t n_slots, uint32_t accumulate
) {
    uint32_t na = (batch + 31u) >> 5;
    uint32_t kt = k_len >> 5;
    uint32_t act_bytes = na * kt * HMX_TILE_BYTES;
    uint32_t slot_wgt_bytes = kt * HMX_TILE_BYTES;
    uint32_t slot_out_bytes = na * HMX_TILE_BYTES;

    j->x_all             = x_all;
    j->qs_all            = qs_all;
    j->hi_all            = NULL;
    j->sc_all            = sc_all;
    j->out               = out;
    j->dtype             = MAT_DTYPE_Q4_G32;
    j->rows              = rows;
    j->cols              = cols;
    j->batch             = batch;
    j->striped           = striped;
    j->k0                = k0;
    j->k_len             = k_len;
    j->na                = na;
    j->kt                = kt;
    j->n_blocks          = rows >> 5;
    j->n_slots           = n_slots;
    j->accumulate        = accumulate;
    j->fitq_srow         = NULL;
    j->fitq_srow_post_scale = 1.0f;
    j->fitq_apply_srow   = 0u;
    j->fitq_rot_in       = 1u;
    j->fitq_in_signs     = NULL;
    j->fused_ple_src     = NULL;
    j->fused_dst_act_vtcm = NULL;
    j->fused_dst_kt      = 0u;
    j->fused_relu2       = 0u;
    j->use_udma          = 0u;
#if defined(AEGON_HMX_HOST_SIM) && !defined(__hexagon__)
    j->sim_fail_block    = 0xffffffffu;
#endif
    j->bias_vtcm         = g_hmx.vtcm_base;
    j->act_vtcm          = g_hmx.vtcm_base + HMX_TILE_BYTES;
    j->ring_vtcm         = j->act_vtcm + act_bytes;
    j->slot_wgt_bytes    = slot_wgt_bytes;
    j->slot_out_bytes    = slot_out_bytes;
    j->slot_stride_bytes = slot_wgt_bytes + slot_out_bytes;
    j->next_block        = 0u;
    j->abort_flag        = 0u;
    j->hmx_done          = 0u;
    for (uint32_t s = 0u; s < HMX_MAX_RING_SLOTS; s++) {
        j->slot_state[s]    = HMX_SLOT_FREE;
        j->slot_block[s]    = 0xffffffffu;
        j->slot_expected[s] = s;
    }
}

static inline void hmx_invalidate_act_cache(void) {
    g_hmx_act.packed_valid = 0u;
    g_hmx_act.x_all = NULL;
    g_hmx_act.in_signs = NULL;
    g_hmx_act.rot_in = 1u;
}

static inline int hmx_fitq_unit_f16_ok(const fitq_matrix_hdr_t *hdr) {
    if (!hdr) return 0;
    if (hdr->code_id == FITQ_PLAIN8_CODE_ID) return 1;
    float unit = fitq_f32_from_bits(hdr->unit_bits);
    float half_u = 0.5f * unit;
    if (!(half_u >= 6.103515625e-5f) || !(half_u * 510.0f <= 65504.0f)) return 0;
    return 1;
}

static void hmx_prepare_act_f32(const float *x_all, uint32_t batch, uint32_t cols) {
    g_hmx_act.x_all = x_all;
    g_hmx_act.batch = batch;
    g_hmx_act.cols = cols;
    g_hmx_act.rot_in = 1u;
    g_hmx_act.in_signs = NULL;
    g_hmx_act.packed_valid = 0u;

    if (__atomic_load_n(&g_hmx.ok, __ATOMIC_ACQUIRE) == 0u) return;
    if (!x_all || batch == 0u || batch > HMX_MAX_BATCH || cols == 0u || cols > HMX_MAX_COLS || (cols & 255u) != 0u) return;

    uint32_t na = (batch + 31u) >> 5;
    uint32_t k_chunk = 0u, n_slots = 0u;
    hmx_plan_vtcm(cols, na, g_hmx.vtcm_bytes, &k_chunk, &n_slots);
    if (n_slots == 0u || k_chunk != cols) return;

    hmx_setup_kchunk_job(&g_hmx_job, x_all, NULL, NULL, 32u, cols, batch, NULL, 0u, 0u, cols, n_slots, 0u);
    g_ctx.job_kind = JOB_KIND_HMX_PACK_ACT;
    dispatch_current_job();
    g_hmx_act.packed_k0 = 0u;
    g_hmx_act.packed_k_len = cols;
    g_hmx_act.packed_valid = 1u;
}

static int dispatch_hmx_mat_gemm_b_ex(
    uint32_t dtype,
    const uint8_t *qs_all, const uint8_t *hi_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out,
    uint32_t striped
) {
    uint32_t use_udma = g_hmx_next_use_udma;
    g_hmx_next_use_udma = 0u;
    if (!hmx_can_handle_dtype(dtype, rows, cols, batch)) return 0;
    if (dtype == MAT_DTYPE_Q3_G32 && !hi_all) return 0;
    if (!g_hmx_act.x_all || g_hmx_act.batch != batch || g_hmx_act.cols != cols) return 0;
    if (g_hmx_act.rot_in != 1u) {
        g_hmx_act.packed_valid = 0u;
        g_hmx_act.rot_in = 1u;
        g_hmx_act.in_signs = NULL;
    }
#if defined(__hexagon__) && (__HVX_ARCH__ < 75)
    uint32_t na = (batch + 31u) >> 5;
    uint32_t k_chunk = 0u, n_slots = 0u;
    hmx_plan_vtcm(cols, na, g_hmx.vtcm_bytes, &k_chunk, &n_slots);
    if (n_slots == 0u) return 0;
    if (!hmx_ensure_locked()) return 0;
#else
    if (!hmx_ensure_locked()) return 0;

    uint32_t na = (batch + 31u) >> 5;
    uint32_t k_chunk = 0u, n_slots = 0u;
    hmx_plan_vtcm(cols, na, g_hmx.vtcm_bytes, &k_chunk, &n_slots);
    if (n_slots == 0u) return 0;
#endif

#if defined(AEGON_HMX_HOST_SIM) && !defined(__hexagon__)
    uint32_t fail_this_dispatch = 0u;
    if (g_hmx_sim_fail_after >= 0) {
        if (g_hmx_sim_fail_after == 0) {
            fail_this_dispatch = 1u;
            g_hmx_sim_fail_after = -1;
        } else {
            g_hmx_sim_fail_after--;
        }
    }
#endif

    for (uint32_t k0 = 0u; k0 < cols; k0 += k_chunk) {
        uint32_t k_len = cols - k0;
        if (k_len > k_chunk) k_len = k_chunk;

        hmx_setup_kchunk_job(
            &g_hmx_job, g_hmx_act.x_all, qs_all, sc_all,
            rows, cols, batch, out, striped,
            k0, k_len, n_slots, (k0 > 0u) ? 1u : 0u
        );
        g_hmx_job.dtype    = dtype;
        g_hmx_job.hi_all   = hi_all;
        g_hmx_job.use_udma = use_udma;
#if defined(AEGON_HMX_HOST_SIM) && !defined(__hexagon__)
        if (fail_this_dispatch && k0 == 0u) {
            g_hmx_job.sim_fail_block = (g_hmx_job.n_blocks > 1u) ? 1u : 0u;
        }
#endif

        if (!(g_hmx_act.packed_valid && g_hmx_act.packed_k0 == k0 && g_hmx_act.packed_k_len == k_len)) {
            g_ctx.job_kind = JOB_KIND_HMX_PACK_ACT;
            dispatch_current_job();
            g_hmx_act.packed_k0 = k0;
            g_hmx_act.packed_k_len = k_len;
            g_hmx_act.packed_valid = 1u;
        }

        g_ctx.job_kind = JOB_KIND_HMX_Q4_GEMM_B;
        dispatch_current_job();
        if (g_hmx_job.abort_flag != 0u) {
            g_hmx_act.packed_valid = 0u;
            return -1;
        }
    }
    return 1;
}

static inline int dispatch_hmx_mat_gemm_b(
    uint32_t dtype,
    const uint8_t *qs_all, const uint8_t *hi_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out,
    uint32_t striped
) {
    return dispatch_hmx_mat_gemm_b_ex(dtype, qs_all, hi_all, sc_all, rows, cols, batch, out, striped) > 0;
}

static inline int hmx_f32_eligible(uint32_t rows, uint32_t cols, uint32_t batch) {
    return batch >= HMX_PREFILL_MIN_B
        && (rows & 31u) == 0u
        && (cols & 31u) == 0u
        && hmx_can_handle(rows, cols, batch);
}

static __attribute__((noinline, unused)) int dispatch_hmx_f32_gemm_b(
    const float *w_f32, const float *x_f32,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out
) {
    g_hmx_next_use_udma = 0u;
    if (!w_f32 || !x_f32 || !out) return 0;
    if (!hmx_f32_eligible(rows, cols, batch)) return 0;
    if ((((uintptr_t)w_f32 | (uintptr_t)x_f32 | (uintptr_t)out) & 127u) != 0u) return 0;
#if defined(__hexagon__) && (__HVX_ARCH__ < 75)
    uint32_t na = (batch + 31u) >> 5;
    uint32_t k_chunk = 0u, n_slots = 0u;
    hmx_plan_vtcm(cols, na, g_hmx.vtcm_bytes, &k_chunk, &n_slots);
    if (n_slots == 0u || k_chunk == 0u) return 0;
    if (!hmx_ensure_locked()) return 0;
#else
    if (!hmx_ensure_locked()) return 0;

    uint32_t na = (batch + 31u) >> 5;
    uint32_t k_chunk = 0u, n_slots = 0u;
    hmx_plan_vtcm(cols, na, g_hmx.vtcm_bytes, &k_chunk, &n_slots);
    if (n_slots == 0u || k_chunk == 0u) return 0;
#endif

    for (uint32_t k0 = 0u; k0 < cols; k0 += k_chunk) {
        uint32_t k_len = cols - k0;
        if (k_len > k_chunk) k_len = k_chunk;

        hmx_setup_kchunk_job(
            &g_hmx_job, x_f32, (const uint8_t *)w_f32, NULL,
            rows, cols, batch, out, 0u,
            k0, k_len, n_slots, (k0 > 0u) ? 1u : 0u
        );
        g_hmx_job.dtype    = HMX_DTYPE_F32_RM;
        g_hmx_job.use_udma = 0u;

        int act_hit = g_hmx_act.packed_valid
            && g_hmx_act.x_all == x_f32
            && g_hmx_act.batch == batch
            && g_hmx_act.cols == cols
            && g_hmx_act.rot_in == 1u
            && g_hmx_act.packed_k0 == k0
            && g_hmx_act.packed_k_len == k_len;
        if (!act_hit) {
            g_ctx.job_kind = JOB_KIND_HMX_PACK_ACT;
            dispatch_current_job();
            g_hmx_act.x_all = x_f32;
            g_hmx_act.batch = batch;
            g_hmx_act.cols = cols;
            g_hmx_act.rot_in = 1u;
            g_hmx_act.in_signs = NULL;
            g_hmx_act.packed_k0 = k0;
            g_hmx_act.packed_k_len = k_len;
            g_hmx_act.packed_valid = 1u;
        }

        g_ctx.job_kind = JOB_KIND_HMX_Q4_GEMM_B;
        dispatch_current_job();
        if (g_hmx_job.abort_flag != 0u) {
            g_hmx_act.packed_valid = 0u;
            return -1;
        }
    }
    return 1;
}

static inline void hmx_plan_vtcm_fitq(
    uint32_t cols, uint32_t na, uint32_t avail_bytes, uint32_t rot_in,
    uint32_t *out_k_chunk, uint32_t *out_n_slots
) {
    uint32_t k_chunk = 0u, n_slots = 0u;
    hmx_plan_vtcm(cols, na, avail_bytes, &k_chunk, &n_slots);
    if (rot_in > 1024u && k_chunk > 0u && (k_chunk % rot_in) != 0u) {
        uint32_t rounded = (k_chunk / rot_in) * rot_in;
        if (rounded == 0u) {
            if (cols < rot_in || (cols % rot_in) != 0u) {
                *out_k_chunk = 0u;
                *out_n_slots = 0u;
                return;
            }
            rounded = rot_in;
        }
        uint32_t usable = (avail_bytes > HMX_TILE_BYTES) ? (avail_bytes - HMX_TILE_BYTES) : 0u;
        uint32_t kt = rounded >> 5;
        uint32_t act_b = na * kt * HMX_TILE_BYTES;
        uint32_t slot_b = (kt + na) * HMX_TILE_BYTES;
        uint32_t fit_slots = (usable > act_b && slot_b > 0u) ? ((usable - act_b) / slot_b) : 0u;
        if (fit_slots > HMX_MAX_RING_SLOTS) fit_slots = HMX_MAX_RING_SLOTS;
        if (fit_slots == 0u) {
            *out_k_chunk = 0u;
            *out_n_slots = 0u;
            return;
        }
        k_chunk = rounded;
        n_slots = fit_slots;
    }
    *out_k_chunk = k_chunk;
    *out_n_slots = n_slots;
}

static inline int hmx_fitq_signs_match(
    const uint32_t *a, const uint32_t *b, uint32_t cols, uint32_t rot_in
) {
    if (rot_in <= 1u) return 1;
    if (a == b) return 1;
    if (!a || !b) return 0;
    return __builtin_memcmp(a, b, (size_t)((cols + 31u) >> 5) * 4u) == 0;
}

static __attribute__((noinline)) int dispatch_hmx_fitq_gemm_b(
    const uint8_t *rec, const float *x_all,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out
) {
    g_hmx_next_use_udma = 0u;
    if (!rec || !x_all || !out) return 0;
    if (!hmx_can_handle(rows, cols, batch)) return 0;
    const fitq_matrix_hdr_t *hdr = (const fitq_matrix_hdr_t *)rec;
    if (!fitq_dense_hdr_valid(hdr, rows, cols) || !hmx_fitq_unit_f16_ok(hdr)) return 0;
#if defined(__hexagon__) && (__HVX_ARCH__ < 75)
    uint32_t na = (batch + 31u) >> 5;
    uint32_t k_chunk = 0u, n_slots = 0u;
    hmx_plan_vtcm_fitq(cols, na, g_hmx.vtcm_bytes, hdr->rot_in, &k_chunk, &n_slots);
    if (n_slots == 0u || k_chunk == 0u) return 0;
    if (hdr->rot_in > 1u && (k_chunk % hdr->rot_in) != 0u) return 0;
    if (!hmx_ensure_locked()) return 0;
#else
    if (!hmx_ensure_locked()) return 0;

    uint32_t na = (batch + 31u) >> 5;
    uint32_t k_chunk = 0u, n_slots = 0u;
    hmx_plan_vtcm_fitq(cols, na, g_hmx.vtcm_bytes, hdr->rot_in, &k_chunk, &n_slots);
    if (n_slots == 0u || k_chunk == 0u) return 0;
    if (hdr->rot_in > 1u && (k_chunk % hdr->rot_in) != 0u) return 0;
#endif

    const uint32_t *words = (const uint32_t *)rec;
    const float *s_row = (const float *)(words + hdr->srow_off_w);
    const uint32_t *in_signs = (hdr->rot_in > 1u) ? (words + hdr->in_signs_off_w) : NULL;
    const uint32_t *out_signs = (hdr->rot_out > 1u) ? (words + hdr->out_signs_off_w) : NULL;
    float post_scale = (hdr->code_id == FITQ_PLAIN8_CODE_ID) ? 64.0f : 1.0f;

#if defined(AEGON_HMX_HOST_SIM) && !defined(__hexagon__)
    uint32_t fail_this_dispatch = 0u;
    if (g_hmx_sim_fail_after >= 0) {
        if (g_hmx_sim_fail_after == 0) {
            fail_this_dispatch = 1u;
            g_hmx_sim_fail_after = -1;
        } else {
            g_hmx_sim_fail_after--;
        }
    }
#endif

    for (uint32_t k0 = 0u; k0 < cols; k0 += k_chunk) {
        uint32_t k_len = cols - k0;
        if (k_len > k_chunk) k_len = k_chunk;
        uint32_t is_last = (k0 + k_len == cols) ? 1u : 0u;

        hmx_setup_kchunk_job(
            &g_hmx_job, x_all, rec, NULL,
            rows, cols, batch, out, 0u,
            k0, k_len, n_slots, (k0 > 0u) ? 1u : 0u
        );
        g_hmx_job.dtype                = MAT_DTYPE_FITQ;
        g_hmx_job.fitq_srow            = s_row;
        g_hmx_job.fitq_srow_post_scale = post_scale;
        g_hmx_job.fitq_apply_srow      = is_last;
        g_hmx_job.fitq_rot_in          = hdr->rot_in;
        g_hmx_job.fitq_in_signs        = in_signs;
        g_hmx_job.use_udma             = 0u;
#if defined(AEGON_HMX_HOST_SIM) && !defined(__hexagon__)
        if (fail_this_dispatch && k0 == 0u) {
            g_hmx_job.sim_fail_block = (g_hmx_job.n_blocks > 1u) ? 1u : 0u;
        }
#endif

        int act_hit = g_hmx_act.packed_valid
            && g_hmx_act.x_all == x_all
            && g_hmx_act.batch == batch
            && g_hmx_act.cols == cols
            && g_hmx_act.rot_in == hdr->rot_in
            && g_hmx_act.packed_k0 == k0
            && g_hmx_act.packed_k_len == k_len
            && hmx_fitq_signs_match(g_hmx_act.in_signs, in_signs, cols, hdr->rot_in);
        if (!act_hit) {
            g_ctx.job_kind = (hdr->rot_in > 1u) ? JOB_KIND_HMX_FITQ_PACK_ACT : JOB_KIND_HMX_PACK_ACT;
            dispatch_current_job();
            g_hmx_act.x_all = x_all;
            g_hmx_act.batch = batch;
            g_hmx_act.cols = cols;
            g_hmx_act.rot_in = hdr->rot_in;
            g_hmx_act.in_signs = in_signs;
            g_hmx_act.packed_k0 = k0;
            g_hmx_act.packed_k_len = k_len;
            g_hmx_act.packed_valid = 1u;
        }

        g_ctx.job_kind = JOB_KIND_HMX_Q4_GEMM_B;
        dispatch_current_job();
        if (g_hmx_job.abort_flag != 0u) {
            g_hmx_act.packed_valid = 0u;
            return -1;
        }
    }

    if (hdr->rot_out > 1u) {
        g_ctx.job_kind = JOB_KIND_FITQ_DENSE_FWHT_OUT;
        g_ctx.fitq_fwht_out_job.out_b     = out;
        g_ctx.fitq_fwht_out_job.out_signs = out_signs;
        g_ctx.fitq_fwht_out_job.rows      = rows;
        g_ctx.fitq_fwht_out_job.batch     = batch;
        g_ctx.fitq_fwht_out_job.rot_out   = hdr->rot_out;
        dispatch_current_job();
    }
    return 1;
}

static inline int dispatch_q4_hmx_gemm_b(
    const uint8_t *qs_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out,
    uint32_t striped
) {
    return dispatch_hmx_mat_gemm_b(MAT_DTYPE_Q4_G32, qs_all, NULL, sc_all, rows, cols, batch, out, striped);
}

static inline int dispatch_q4_hmx_gemm_b_udma(
    const uint8_t *qs_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out,
    uint32_t striped
) {
    g_hmx_next_use_udma = 1u;
    return dispatch_hmx_mat_gemm_b(MAT_DTYPE_Q4_G32, qs_all, NULL, sc_all, rows, cols, batch, out, striped);
}

static inline int dispatch_q3_hmx_gemm_b(
    const uint8_t *qs_all, const uint8_t *hi_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out,
    uint32_t striped
) {
    return dispatch_hmx_mat_gemm_b(MAT_DTYPE_Q3_G32, qs_all, hi_all, sc_all, rows, cols, batch, out, striped);
}

static void hmx_bench_breakdown(
    const float *x_all, const uint8_t *qs_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out, uint32_t striped,
    uint64_t *stats16
) {
    for (uint32_t i = 0u; i < 16u; i++) stats16[i] = 0ULL;

#if defined(__hexagon__) && (__HVX_ARCH__ < 75)
    if (!hmx_can_handle(rows, cols, batch)) {
        stats16[2] = ((uint64_t)(g_hmx.step & 0xffu) << 40);
        return;
    }

    uint32_t na = (batch + 31u) >> 5;
    uint32_t k_chunk = 0u, n_slots = 0u;
    hmx_plan_vtcm(cols, na, g_hmx.vtcm_bytes, &k_chunk, &n_slots);
    if (n_slots == 0u) return;
    if (!hmx_ensure_locked()) {
        stats16[2] = ((uint64_t)(g_hmx.step & 0xffu) << 40);
        return;
    }
#else
    if (!hmx_can_handle(rows, cols, batch) || !hmx_ensure_locked()) {
        stats16[2] = ((uint64_t)(g_hmx.step & 0xffu) << 40);
        return;
    }

    uint32_t na = (batch + 31u) >> 5;
    uint32_t k_chunk = 0u, n_slots = 0u;
    hmx_plan_vtcm(cols, na, g_hmx.vtcm_bytes, &k_chunk, &n_slots);
    if (n_slots == 0u) return;
#endif
    uint32_t k_chunks = (cols + k_chunk - 1u) / k_chunk;

    uint64_t c0 = read_upcycle(), t0 = read_utimer();
    for (uint32_t k0 = 0u; k0 < cols; k0 += k_chunk) {
        uint32_t k_len = (cols - k0 > k_chunk) ? k_chunk : (cols - k0);
        hmx_setup_kchunk_job(&g_hmx_job, x_all, qs_all, sc_all, rows, cols, batch, out, striped, k0, k_len, n_slots, 0u);
        g_ctx.job_kind = JOB_KIND_HMX_PACK_ACT;
        dispatch_current_job();
    }
    stats16[4] = read_utimer() - t0;
    stats16[3] = read_upcycle() - c0;

    c0 = read_upcycle(); t0 = read_utimer();
    for (uint32_t k0 = 0u; k0 < cols; k0 += k_chunk) {
        uint32_t k_len = (cols - k0 > k_chunk) ? k_chunk : (cols - k0);
        hmx_setup_kchunk_job(&g_hmx_job, x_all, qs_all, sc_all, rows, cols, batch, out, striped, k0, k_len, n_slots, 0u);
        g_ctx.job_kind = JOB_KIND_HMX_BENCH_WEXP;
        dispatch_current_job();
    }
    stats16[6] = read_utimer() - t0;
    stats16[5] = read_upcycle() - c0;

#if AEGON_HMX_ACTIVE
    {
        uint32_t n_blocks = rows >> 5;
        const uint8_t *bias_p = g_hmx.vtcm_base;
        c0 = read_upcycle(); t0 = read_utimer();
        for (uint32_t k0 = 0u; k0 < cols; k0 += k_chunk) {
            uint32_t k_len = (cols - k0 > k_chunk) ? k_chunk : (cols - k0);
            uint32_t kt = k_len >> 5;
            const uint8_t *act_p0 = g_hmx.vtcm_base + HMX_TILE_BYTES;
            size_t act_step = (size_t)kt * HMX_TILE_BYTES;
            const uint8_t *wgt_p = act_p0 + (size_t)na * act_step;
            uint8_t *out_p0 = (uint8_t *)wgt_p + (size_t)kt * HMX_TILE_BYTES;
            thread_handoff_sync();
            for (uint32_t b = 0u; b < n_blocks; b++) {
                for (uint32_t ta = 0u; ta < na; ta++) {
                    hmx_f16_mul_tiles(
                        act_p0 + (size_t)ta * act_step, wgt_p, kt, bias_p,
                        out_p0 + (size_t)ta * HMX_TILE_BYTES
                    );
                }
            }
            hmx_wait_tile(out_p0 + (size_t)(na - 1u) * HMX_TILE_BYTES);
        }
        stats16[8] = read_utimer() - t0;
        stats16[7] = read_upcycle() - c0;
    }
#endif

    c0 = read_upcycle(); t0 = read_utimer();
    for (uint32_t k0 = 0u; k0 < cols; k0 += k_chunk) {
        uint32_t k_len = (cols - k0 > k_chunk) ? k_chunk : (cols - k0);
        hmx_setup_kchunk_job(&g_hmx_job, x_all, qs_all, sc_all, rows, cols, batch, out, striped, k0, k_len, n_slots, 0u);
        g_ctx.job_kind = JOB_KIND_HMX_BENCH_OUTCVT;
        dispatch_current_job();
    }
    stats16[10] = read_utimer() - t0;
    stats16[9]  = read_upcycle() - c0;

    g_hmx_act.packed_valid = 0u;
    c0 = read_upcycle(); t0 = read_utimer();
    hmx_prepare_act_f32(x_all, batch, cols);
    int ran = dispatch_q4_hmx_gemm_b(qs_all, sc_all, rows, cols, batch, out, striped);
    stats16[1] = read_utimer() - t0;
    stats16[0] = read_upcycle() - c0;
    stats16[2] = (uint64_t)(ran ? 1u : 0u)
        | ((uint64_t)(n_slots & 0xffu) << 32)
        | ((uint64_t)(g_hmx.step & 0xffu) << 40)
        | ((uint64_t)(k_chunks & 0xffu) << 48);
}

static inline void hmx_fused_trip_timeout(hmx_fused_mlp_job_t *j) {
    __atomic_store_n(&j->abort_flag, 1u, __ATOMIC_RELEASE);
    g_hmx.step = HMX_STEP_RUNTIME_OFF;
    g_hmx.last_rc = -110;
    __atomic_store_n(&g_hmx.ok, 0u, __ATOMIC_RELEASE);
}

static inline void hmx_fused_publish_output(hmx_fused_mlp_job_t *j, uint32_t s) {
#if AEGON_HMX_COMPILED
    const uint8_t *slot_p = j->ring_vtcm + (size_t)s * j->slot_stride_bytes;
    const uint8_t *out_g  = slot_p + (size_t)2u * j->slot_wgt_half_bytes;
    const uint8_t *out_u  = out_g + j->slot_out_half_bytes;
    hmx_wait_tile(out_g + (size_t)(j->na - 1u) * HMX_TILE_BYTES);
    hmx_wait_tile(out_u + (size_t)(j->na - 1u) * HMX_TILE_BYTES);
#endif
    __atomic_store_n(&j->slot_state[s], HMX_SLOT_OUT_READY, __ATOMIC_RELEASE);
}

static inline int hmx_fused_try_convert_one_slot(hmx_fused_mlp_job_t *j) {
    for (uint32_t s = 0u; s < j->n_slots; s++) {
        uint32_t expected = HMX_SLOT_OUT_READY;
        if (__atomic_compare_exchange_n(
                &j->slot_state[s], &expected, HMX_SLOT_CONVERTING,
                0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
            uint32_t b = __atomic_load_n(&j->slot_block[s], __ATOMIC_ACQUIRE);
            const uint8_t *slot_p = j->ring_vtcm + (size_t)s * j->slot_stride_bytes;
            const uint8_t *out_g  = slot_p + (size_t)2u * j->slot_wgt_half_bytes;
            const uint8_t *out_u  = out_g + j->slot_out_half_bytes;
            if (j->act_kind == HMX_ACT_SILU) {
                hmx_fused_swiglu_pack_32cols(
                    out_g, out_u, g_hmx_fused_gu_scales,
                    j->down_act_vtcm, b, j->batch, j->na, j->kt_dn
                );
            } else {
                hmx_fused_geglu_pack_32cols(
                    out_g, out_u, g_hmx_fused_gu_scales,
                    j->down_act_vtcm, b, j->batch, j->na, j->kt_dn
                );
            }
            thread_handoff_sync();
            __atomic_store_n(&j->slot_expected[s], b + j->n_slots, __ATOMIC_RELEASE);
            __atomic_store_n(&j->slot_state[s], HMX_SLOT_FREE, __ATOMIC_RELEASE);
            return 1;
        }
    }
    return 0;
}

static inline int hmx_fused_wait_slot_free(hmx_fused_mlp_job_t *j, uint32_t b, uint32_t s) {
    uint64_t t_start = read_utimer();
    while (__atomic_load_n(&j->slot_state[s], __ATOMIC_ACQUIRE) != HMX_SLOT_FREE
           || __atomic_load_n(&j->slot_expected[s], __ATOMIC_ACQUIRE) != b) {
        if (__atomic_load_n(&j->abort_flag, __ATOMIC_ACQUIRE) != 0u) return 0;
        if (hmx_fused_try_convert_one_slot(j)) continue;
        if (read_utimer() - t_start > HMX_WAIT_TIMEOUT_TICKS) {
            hmx_fused_trip_timeout(j);
            return 0;
        }
        hmx_spin_pause();
    }
    return 1;
}

#if AEGON_HMX_ACTIVE
static __attribute__((noinline)) int hmx_fused_t0_try_help_one_block(
    hmx_fused_mlp_job_t *j, uint32_t cur_b, hmx_thr_scratch_t *scr
) {
    uint32_t nb = __atomic_load_n(&j->next_block, __ATOMIC_ACQUIRE);
    if (nb >= j->n_blocks || nb >= cur_b + j->n_slots) return 0;
    uint32_t hs_s = nb % j->n_slots;
    if (__atomic_load_n(&j->slot_state[hs_s], __ATOMIC_ACQUIRE) != HMX_SLOT_FREE
        || __atomic_load_n(&j->slot_expected[hs_s], __ATOMIC_ACQUIRE) != nb) {
        return 0;
    }
    if (!__atomic_compare_exchange_n(&j->next_block, &nb, nb + 1u, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
        return 0;
    }

    uint32_t r0 = j->k0 + nb * 32u;
    uint8_t *slot_p = j->ring_vtcm + (size_t)hs_s * j->slot_stride_bytes;
    hmx_l2fetch_mat_block(j->gate_dtype, j->gate_qs, j->gate_hi, j->gate_sc, r0, j->hs, 0u, j->hs);
    hmx_l2fetch_mat_block(j->up_dtype,   j->up_qs,   j->up_hi,   j->up_sc,   r0, j->hs, 0u, j->hs);
    hmx_expand_mat_32rows_kchunk(j->gate_dtype, slot_p, j->gate_qs, j->gate_hi, j->gate_sc, r0, j->hs, 0u, j->hs, j->gate_striped, scr);
    hmx_expand_mat_32rows_kchunk(j->up_dtype, slot_p + j->slot_wgt_half_bytes, j->up_qs, j->up_hi, j->up_sc, r0, j->hs, 0u, j->hs, j->up_striped, scr);
    thread_handoff_sync();
    __atomic_store_n(&j->slot_block[hs_s], nb, __ATOMIC_RELEASE);
    __atomic_store_n(&j->slot_state[hs_s], HMX_SLOT_WGT_READY, __ATOMIC_RELEASE);
    return 1;
}
#endif

#if AEGON_HMX_ACTIVE
static __attribute__((noinline)) void run_hmx_fused_gu_udma_worker(
    hmx_fused_mlp_job_t *j, hmx_thr_scratch_t *scr, uint32_t tid
) {
    const uint32_t n_blocks = j->n_blocks;
    const uint32_t n_slots  = j->n_slots;
    uint8_t *slot_buf[2];
    slot_buf[0] = hmx_udma_thr_buf(tid);
    slot_buf[1] = slot_buf[0] + UDMA_SLOT_BYTES;
    udma_desc_slot_t *desc_bank[2] = { NULL, NULL };
#ifdef __hexagon__
    desc_bank[0] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 0u;
    desc_bank[1] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 4u;
#endif
    uint32_t ctrl_flags = udma_mode_ctrl_flags(g_udma_default_mode);
    uint32_t inflight = 0u;
    uint32_t p = 0u;

    uint32_t b_cur = __atomic_fetch_add(&j->next_block, 1u, __ATOMIC_ACQ_REL);
    if (b_cur < n_blocks) {
        hmx_udma_start_fused_block(j, b_cur, slot_buf[0], desc_bank[0], ctrl_flags);
        inflight = 1u;
    }

    while (b_cur < n_blocks) {
        if (__atomic_load_n(&j->abort_flag, __ATOMIC_ACQUIRE) != 0u) {
            (void)hmx_udma_wait_or_halt(&inflight, b_cur);
            return;
        }
        (void)hmx_fused_try_convert_one_slot(j);

        if (hmx_udma_wait_or_halt(&inflight, b_cur) != UDMA_OK) {
            uint32_t r0 = j->k0 + b_cur * 32u;
            hmx_l2fetch_mat_block(j->gate_dtype, j->gate_qs, j->gate_hi, j->gate_sc, r0, j->hs, 0u, j->hs);
            hmx_l2fetch_mat_block(j->up_dtype,   j->up_qs,   j->up_hi,   j->up_sc,   r0, j->hs, 0u, j->hs);
            break;
        }

        uint32_t b_next = __atomic_fetch_add(&j->next_block, 1u, __ATOMIC_ACQ_REL);
        uint32_t next_p = p ^ 1u;
        uint32_t use_next = (b_next < n_blocks
            && __atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) == 0u) ? 1u : 0u;
        if (use_next) {
            hmx_udma_start_fused_block(j, b_next, slot_buf[next_p], desc_bank[next_p], ctrl_flags);
            inflight = 1u;
        } else if (b_next < n_blocks) {
            uint32_t rn = j->k0 + b_next * 32u;
            hmx_l2fetch_mat_block(j->gate_dtype, j->gate_qs, j->gate_hi, j->gate_sc, rn, j->hs, 0u, j->hs);
            hmx_l2fetch_mat_block(j->up_dtype,   j->up_qs,   j->up_hi,   j->up_sc,   rn, j->hs, 0u, j->hs);
        }

        uint32_t s = b_cur % n_slots;
        if (!hmx_fused_wait_slot_free(j, b_cur, s)) {
            (void)hmx_udma_wait_or_halt(&inflight, b_next);
            return;
        }

        uint8_t *slot_p = j->ring_vtcm + (size_t)s * j->slot_stride_bytes;
        hmx_expand_q4_32rows_kchunk(
            slot_p,
            slot_buf[p] + HMX_UDMA_FUSED_G_QS_OFF,
            (const uint16_t *)(slot_buf[p] + HMX_UDMA_FUSED_G_SC_OFF),
            0u, j->hs, 0u, j->hs, j->gate_striped, scr
        );
        hmx_expand_q4_32rows_kchunk(
            slot_p + j->slot_wgt_half_bytes,
            slot_buf[p] + HMX_UDMA_FUSED_U_QS_OFF,
            (const uint16_t *)(slot_buf[p] + HMX_UDMA_FUSED_U_SC_OFF),
            0u, j->hs, 0u, j->hs, j->up_striped, scr
        );
        thread_handoff_sync();
        __atomic_store_n(&j->slot_block[s], b_cur, __ATOMIC_RELEASE);
        __atomic_store_n(&j->slot_state[s], HMX_SLOT_WGT_READY, __ATOMIC_RELEASE);

        b_cur = b_next;
        p = next_p;
        if (!use_next) break;
    }

    while (b_cur < n_blocks) {
        if (__atomic_load_n(&j->abort_flag, __ATOMIC_ACQUIRE) != 0u) return;
        (void)hmx_fused_try_convert_one_slot(j);

        uint32_t b_next = __atomic_fetch_add(&j->next_block, 1u, __ATOMIC_ACQ_REL);
        if (b_next < n_blocks) {
            uint32_t rn = j->k0 + b_next * 32u;
            hmx_l2fetch_mat_block(j->gate_dtype, j->gate_qs, j->gate_hi, j->gate_sc, rn, j->hs, 0u, j->hs);
            hmx_l2fetch_mat_block(j->up_dtype,   j->up_qs,   j->up_hi,   j->up_sc,   rn, j->hs, 0u, j->hs);
        }

        uint32_t s = b_cur % n_slots;
        if (!hmx_fused_wait_slot_free(j, b_cur, s)) return;

        uint32_t r0 = j->k0 + b_cur * 32u;
        uint8_t *slot_p = j->ring_vtcm + (size_t)s * j->slot_stride_bytes;
        hmx_expand_mat_32rows_kchunk(j->gate_dtype, slot_p, j->gate_qs, j->gate_hi, j->gate_sc, r0, j->hs, 0u, j->hs, j->gate_striped, scr);
        hmx_expand_mat_32rows_kchunk(j->up_dtype, slot_p + j->slot_wgt_half_bytes, j->up_qs, j->up_hi, j->up_sc, r0, j->hs, 0u, j->hs, j->up_striped, scr);
        thread_handoff_sync();
        __atomic_store_n(&j->slot_block[s], b_cur, __ATOMIC_RELEASE);
        __atomic_store_n(&j->slot_state[s], HMX_SLOT_WGT_READY, __ATOMIC_RELEASE);

        b_cur = b_next;
    }

    uint64_t t_drain = read_utimer();
    for (;;) {
        if (__atomic_load_n(&j->abort_flag, __ATOMIC_ACQUIRE) != 0u) return;
        if (hmx_fused_try_convert_one_slot(j)) {
            t_drain = read_utimer();
            continue;
        }
        if (__atomic_load_n(&j->hmx_done, __ATOMIC_ACQUIRE) != 0u) {
            uint32_t any_pending = 0u;
            for (uint32_t s = 0u; s < n_slots; s++) {
                if (__atomic_load_n(&j->slot_state[s], __ATOMIC_ACQUIRE) == HMX_SLOT_OUT_READY) {
                    any_pending = 1u;
                    break;
                }
            }
            if (!any_pending) break;
        }
        if (read_utimer() - t_drain > HMX_WAIT_TIMEOUT_TICKS) {
            hmx_fused_trip_timeout(j);
            return;
        }
        hmx_spin_pause();
    }
}
#endif

static __attribute__((noinline)) void run_hmx_fused_gu_geglu_slice(uint32_t tid) {
    hmx_fused_mlp_job_t *j = &g_hmx_fused_job;
    hmx_thr_scratch_t *scr = &g_hmx_thr_scratch[tid];
    const uint32_t n_blocks = j->n_blocks;
    const uint32_t n_slots  = j->n_slots;

#if !AEGON_HMX_ACTIVE
    (void)scr; (void)n_blocks; (void)n_slots;
    if (tid == 0u) __atomic_store_n(&j->abort_flag, 1u, __ATOMIC_RELEASE);
    return;
#else
    if (g_ctx.n_threads <= 1u) {
        uint8_t *wgt_g = j->ring_vtcm;
        uint8_t *wgt_u = wgt_g + j->slot_wgt_half_bytes;
        uint8_t *out_g = wgt_u + j->slot_wgt_half_bytes;
        uint8_t *out_u = out_g + j->slot_out_half_bytes;
        const uint8_t *bias_p = j->bias_vtcm;
        const uint8_t *act_p0 = j->gu_act_vtcm;
        size_t act_step = (size_t)j->kt_gu * HMX_TILE_BYTES;

        if (n_blocks > 0u) {
            hmx_l2fetch_mat_block(j->gate_dtype, j->gate_qs, j->gate_hi, j->gate_sc, j->k0, j->hs, 0u, j->hs);
            hmx_l2fetch_mat_block(j->up_dtype,   j->up_qs,   j->up_hi,   j->up_sc,   j->k0, j->hs, 0u, j->hs);
        }
        for (uint32_t b = 0u; b < n_blocks; b++) {
#if defined(AEGON_HMX_HOST_SIM) && !defined(__hexagon__)
            if (b == j->sim_fail_block) {
                g_hmx.step = HMX_STEP_RUNTIME_OFF;
                __atomic_store_n(&g_hmx.ok, 0u, __ATOMIC_RELEASE);
                __atomic_store_n(&j->abort_flag, 1u, __ATOMIC_RELEASE);
                return;
            }
#endif
            if (b + 1u < n_blocks) {
                uint32_t rn = j->k0 + (b + 1u) * 32u;
                hmx_l2fetch_mat_block(j->gate_dtype, j->gate_qs, j->gate_hi, j->gate_sc, rn, j->hs, 0u, j->hs);
                hmx_l2fetch_mat_block(j->up_dtype,   j->up_qs,   j->up_hi,   j->up_sc,   rn, j->hs, 0u, j->hs);
            }
            uint32_t r0 = j->k0 + b * 32u;
            hmx_expand_mat_32rows_kchunk(j->gate_dtype, wgt_g, j->gate_qs, j->gate_hi, j->gate_sc, r0, j->hs, 0u, j->hs, j->gate_striped, scr);
            hmx_expand_mat_32rows_kchunk(j->up_dtype,   wgt_u, j->up_qs,   j->up_hi,   j->up_sc,   r0, j->hs, 0u, j->hs, j->up_striped,   scr);
            thread_handoff_sync();
            for (uint32_t ta = 0u; ta < j->na; ta++) {
                hmx_f16_mul_tiles(act_p0 + (size_t)ta * act_step, wgt_g, j->kt_gu, bias_p, out_g + (size_t)ta * HMX_TILE_BYTES);
            }
            for (uint32_t ta = 0u; ta < j->na; ta++) {
                hmx_f16_mul_tiles(act_p0 + (size_t)ta * act_step, wgt_u, j->kt_gu, bias_p, out_u + (size_t)ta * HMX_TILE_BYTES);
            }
            hmx_wait_tile(out_g + (size_t)(j->na - 1u) * HMX_TILE_BYTES);
            hmx_wait_tile(out_u + (size_t)(j->na - 1u) * HMX_TILE_BYTES);
            if (j->act_kind == HMX_ACT_SILU) {
                hmx_fused_swiglu_pack_32cols(
                    out_g, out_u, g_hmx_fused_gu_scales,
                    j->down_act_vtcm, b, j->batch, j->na, j->kt_dn
                );
            } else {
                hmx_fused_geglu_pack_32cols(
                    out_g, out_u, g_hmx_fused_gu_scales,
                    j->down_act_vtcm, b, j->batch, j->na, j->kt_dn
                );
            }
        }
        return;
    }

    if (tid == 0u) {
        const uint8_t *bias_p   = j->bias_vtcm;
        const uint8_t *act_p0   = j->gu_act_vtcm;
        const size_t   act_step = (size_t)j->kt_gu * HMX_TILE_BYTES;

        uint32_t pending = HMX_MAX_RING_SLOTS;
        for (uint32_t b = 0u; b < n_blocks; b++) {
#if defined(AEGON_HMX_HOST_SIM) && !defined(__hexagon__)
            if (b == j->sim_fail_block) {
                g_hmx.step = HMX_STEP_RUNTIME_OFF;
                __atomic_store_n(&g_hmx.ok, 0u, __ATOMIC_RELEASE);
                __atomic_store_n(&j->abort_flag, 1u, __ATOMIC_RELEASE);
                return;
            }
#endif
            uint32_t s = b % n_slots;
            uint64_t t_start = read_utimer();
            while (__atomic_load_n(&j->slot_state[s], __ATOMIC_ACQUIRE) != HMX_SLOT_WGT_READY
                   || __atomic_load_n(&j->slot_block[s], __ATOMIC_ACQUIRE) != b) {
                if (__atomic_load_n(&j->abort_flag, __ATOMIC_ACQUIRE) != 0u) return;
                if (pending < HMX_MAX_RING_SLOTS) {
                    hmx_fused_publish_output(j, pending);
                    pending = HMX_MAX_RING_SLOTS;
                    continue;
                }
                if (hmx_fused_try_convert_one_slot(j)) {
                    t_start = read_utimer();
                    continue;
                }
                if (hmx_fused_t0_try_help_one_block(j, b, scr)) {
                    t_start = read_utimer();
                    continue;
                }
                if (read_utimer() - t_start > HMX_WAIT_TIMEOUT_TICKS) {
                    hmx_fused_trip_timeout(j);
                    return;
                }
                hmx_spin_pause();
            }
            thread_handoff_sync();

            uint8_t *slot_p = j->ring_vtcm + (size_t)s * j->slot_stride_bytes;
            uint8_t *wgt_g  = slot_p;
            uint8_t *wgt_u  = wgt_g + j->slot_wgt_half_bytes;
            uint8_t *out_g  = wgt_u + j->slot_wgt_half_bytes;
            uint8_t *out_u  = out_g + j->slot_out_half_bytes;
            for (uint32_t ta = 0u; ta < j->na; ta++) {
                hmx_f16_mul_tiles(act_p0 + (size_t)ta * act_step, wgt_g, j->kt_gu, bias_p, out_g + (size_t)ta * HMX_TILE_BYTES);
            }
            for (uint32_t ta = 0u; ta < j->na; ta++) {
                hmx_f16_mul_tiles(act_p0 + (size_t)ta * act_step, wgt_u, j->kt_gu, bias_p, out_u + (size_t)ta * HMX_TILE_BYTES);
            }
            if (pending < HMX_MAX_RING_SLOTS) hmx_fused_publish_output(j, pending);
            pending = s;
        }
        if (pending < HMX_MAX_RING_SLOTS) hmx_fused_publish_output(j, pending);

        __atomic_store_n(&j->hmx_done, 1u, __ATOMIC_RELEASE);
        while (hmx_fused_try_convert_one_slot(j)) {}
        return;
    }

    if (j->use_udma && hmx_udma_can_stage_fused(j)) {
        run_hmx_fused_gu_udma_worker(j, scr, tid);
        return;
    }

    uint32_t b_cur = __atomic_fetch_add(&j->next_block, 1u, __ATOMIC_ACQ_REL);
    if (b_cur < n_blocks) {
        uint32_t r0 = j->k0 + b_cur * 32u;
        hmx_l2fetch_mat_block(j->gate_dtype, j->gate_qs, j->gate_hi, j->gate_sc, r0, j->hs, 0u, j->hs);
        hmx_l2fetch_mat_block(j->up_dtype,   j->up_qs,   j->up_hi,   j->up_sc,   r0, j->hs, 0u, j->hs);
    }

    while (b_cur < n_blocks) {
        if (__atomic_load_n(&j->abort_flag, __ATOMIC_ACQUIRE) != 0u) return;
        (void)hmx_fused_try_convert_one_slot(j);

        uint32_t b_next = __atomic_fetch_add(&j->next_block, 1u, __ATOMIC_ACQ_REL);
        if (b_next < n_blocks) {
            uint32_t rn = j->k0 + b_next * 32u;
            hmx_l2fetch_mat_block(j->gate_dtype, j->gate_qs, j->gate_hi, j->gate_sc, rn, j->hs, 0u, j->hs);
            hmx_l2fetch_mat_block(j->up_dtype,   j->up_qs,   j->up_hi,   j->up_sc,   rn, j->hs, 0u, j->hs);
        }

        uint32_t s = b_cur % n_slots;
        if (!hmx_fused_wait_slot_free(j, b_cur, s)) return;

        uint32_t r0 = j->k0 + b_cur * 32u;
        uint8_t *slot_p = j->ring_vtcm + (size_t)s * j->slot_stride_bytes;
        hmx_expand_mat_32rows_kchunk(j->gate_dtype, slot_p, j->gate_qs, j->gate_hi, j->gate_sc, r0, j->hs, 0u, j->hs, j->gate_striped, scr);
        hmx_expand_mat_32rows_kchunk(j->up_dtype, slot_p + j->slot_wgt_half_bytes, j->up_qs, j->up_hi, j->up_sc, r0, j->hs, 0u, j->hs, j->up_striped, scr);
        thread_handoff_sync();
        __atomic_store_n(&j->slot_block[s], b_cur, __ATOMIC_RELEASE);
        __atomic_store_n(&j->slot_state[s], HMX_SLOT_WGT_READY, __ATOMIC_RELEASE);

        b_cur = b_next;
    }

    uint64_t t_drain = read_utimer();
    for (;;) {
        if (__atomic_load_n(&j->abort_flag, __ATOMIC_ACQUIRE) != 0u) return;
        if (hmx_fused_try_convert_one_slot(j)) {
            t_drain = read_utimer();
            continue;
        }
        if (__atomic_load_n(&j->hmx_done, __ATOMIC_ACQUIRE) != 0u) {
            uint32_t any_pending = 0u;
            for (uint32_t s = 0u; s < n_slots; s++) {
                if (__atomic_load_n(&j->slot_state[s], __ATOMIC_ACQUIRE) == HMX_SLOT_OUT_READY) {
                    any_pending = 1u;
                    break;
                }
            }
            if (!any_pending) break;
        }
        if (read_utimer() - t_drain > HMX_WAIT_TIMEOUT_TICKS) {
            hmx_fused_trip_timeout(j);
            return;
        }
        hmx_spin_pause();
    }
#endif
}

static inline int hmx_plan_fused_mlp_vtcm(
    uint32_t hs, uint32_t inter, uint32_t na, uint32_t avail_bytes,
    uint32_t *out_k_chunk, uint32_t *out_n_slots_gu, uint32_t *out_n_slots_dn, uint32_t *out_single_chunk
) {
    uint32_t avail_tiles = avail_bytes / HMX_TILE_BYTES;
    uint32_t kt_gu = hs >> 5;
    uint32_t kt_inter = inter >> 5;
    uint32_t slot_gu = 2u * (kt_gu + na);

    uint32_t fixed_gu_1 = 1u + na * kt_inter + na * kt_gu;
    uint32_t fixed_dn_1 = 1u + na * kt_inter;
    uint32_t slot_dn_1  = kt_inter + na;
    if (fixed_gu_1 + HMX_MIN_RING_SLOTS * slot_gu <= avail_tiles
        && fixed_dn_1 + HMX_MIN_RING_SLOTS * slot_dn_1 <= avail_tiles) {
        uint32_t s_gu = (avail_tiles - fixed_gu_1) / slot_gu;
        uint32_t s_dn = (avail_tiles - fixed_dn_1) / slot_dn_1;
        if (s_gu > HMX_MAX_RING_SLOTS) s_gu = HMX_MAX_RING_SLOTS;
        if (s_dn > HMX_MAX_RING_SLOTS) s_dn = HMX_MAX_RING_SLOTS;
        *out_k_chunk      = inter;
        *out_n_slots_gu   = s_gu;
        *out_n_slots_dn   = s_dn;
        *out_single_chunk = 1u;
        return 1;
    }

    uint32_t base_gu = 1u + na * kt_gu;
    if (base_gu + HMX_MIN_RING_SLOTS * slot_gu >= avail_tiles) return 0;
    if (base_gu + HMX_MIN_RING_SLOTS * na >= avail_tiles) return 0;

    uint32_t max_kt_gu = (avail_tiles - base_gu - HMX_MIN_RING_SLOTS * slot_gu) / na;
    uint32_t max_kt_dn = (avail_tiles - base_gu - HMX_MIN_RING_SLOTS * na) / (na + HMX_MIN_RING_SLOTS);
    uint32_t max_kt = (max_kt_gu < max_kt_dn) ? max_kt_gu : max_kt_dn;
    max_kt &= ~31u;
    if (max_kt < 32u) return 0;

    uint32_t k_chunk_max = max_kt << 5;
    if (k_chunk_max > inter) k_chunk_max = inter;
    uint32_t n_chunks = (inter + k_chunk_max - 1u) / k_chunk_max;
    uint32_t balanced = (((inter + n_chunks - 1u) / n_chunks) + 1023u) & ~1023u;
    uint32_t k_chunk = (balanced <= k_chunk_max) ? balanced : k_chunk_max;
    uint32_t kt_c = k_chunk >> 5;
    uint32_t fixed = base_gu + na * kt_c;
    if (fixed >= avail_tiles) return 0;

    uint32_t rem = avail_tiles - fixed;
    uint32_t s_gu = rem / slot_gu;
    uint32_t s_dn = rem / (kt_c + na);
    if (s_gu < HMX_MIN_RING_SLOTS || s_dn < HMX_MIN_RING_SLOTS) return 0;
    if (s_gu > HMX_MAX_RING_SLOTS) s_gu = HMX_MAX_RING_SLOTS;
    if (s_dn > HMX_MAX_RING_SLOTS) s_dn = HMX_MAX_RING_SLOTS;
    *out_k_chunk      = k_chunk;
    *out_n_slots_gu   = s_gu;
    *out_n_slots_dn   = s_dn;
    *out_single_chunk = 0u;
    return 1;
}

static __attribute__((noinline)) int dispatch_hmx_fused_mlp_b(
    const float *norm_b,
    uint32_t act_kind,
    uint32_t gate_dtype, const uint8_t *gate_qs, const uint8_t *gate_hi, const uint16_t *gate_sc, uint32_t gate_striped,
    uint32_t up_dtype,   const uint8_t *up_qs,   const uint8_t *up_hi,   const uint16_t *up_sc,   uint32_t up_striped,
    uint32_t down_dtype, const uint8_t *down_qs, const uint8_t *down_hi, const uint16_t *down_sc, uint32_t down_striped,
    uint32_t hs, uint32_t inter, uint32_t batch,
    float *mlp_o_b,
    uint64_t *acc_gu, uint64_t *acc_act, uint64_t *acc_down
) {
    uint32_t use_udma = g_hmx_next_use_udma;
    g_hmx_next_use_udma = 0u;
    if (!hmx_can_handle_dtype(gate_dtype, inter, hs, batch)
        || !hmx_can_handle_dtype(up_dtype, inter, hs, batch)
        || !hmx_can_handle_dtype(down_dtype, hs, inter, batch)) {
        return 0;
    }
    if ((gate_dtype == MAT_DTYPE_Q3_G32 && !gate_hi)
        || (up_dtype == MAT_DTYPE_Q3_G32 && !up_hi)
        || (down_dtype == MAT_DTYPE_Q3_G32 && !down_hi)) {
        return 0;
    }
#if defined(__hexagon__) && (__HVX_ARCH__ < 75)
    const uint32_t na = (batch + 31u) >> 5;
    const uint32_t kt_gu = hs >> 5;
    uint32_t k_chunk = 0u, n_slots_gu = 0u, n_slots_dn = 0u, single_chunk = 0u;
    if (!hmx_plan_fused_mlp_vtcm(hs, inter, na, g_hmx.vtcm_bytes, &k_chunk, &n_slots_gu, &n_slots_dn, &single_chunk)) {
        return 0;
    }
    if (!hmx_ensure_locked()) return 0;
#else
    if (!hmx_ensure_locked()) return 0;

    const uint32_t na = (batch + 31u) >> 5;
    const uint32_t kt_gu = hs >> 5;
    uint32_t k_chunk = 0u, n_slots_gu = 0u, n_slots_dn = 0u, single_chunk = 0u;
    if (!hmx_plan_fused_mlp_vtcm(hs, inter, na, g_hmx.vtcm_bytes, &k_chunk, &n_slots_gu, &n_slots_dn, &single_chunk)) {
        return 0;
    }
#endif

    g_hmx_act.packed_valid = 0u;
    g_hmx_act.x_all = NULL;

    uint8_t *bias_vtcm = g_hmx.vtcm_base;
    uint8_t *down_act_vtcm;
    uint8_t *gu_act_vtcm;
    uint8_t *gu_ring_vtcm;
    uint8_t *down_ring_vtcm;
    if (single_chunk) {
        down_act_vtcm  = bias_vtcm + HMX_TILE_BYTES;
        gu_act_vtcm    = down_act_vtcm + (size_t)na * (k_chunk >> 5) * HMX_TILE_BYTES;
        gu_ring_vtcm   = gu_act_vtcm + (size_t)na * kt_gu * HMX_TILE_BYTES;
        down_ring_vtcm = gu_act_vtcm;
    } else {
        gu_act_vtcm    = bias_vtcm + HMX_TILE_BYTES;
        down_act_vtcm  = gu_act_vtcm + (size_t)na * kt_gu * HMX_TILE_BYTES;
        gu_ring_vtcm   = down_act_vtcm + (size_t)na * (k_chunk >> 5) * HMX_TILE_BYTES;
        down_ring_vtcm = gu_ring_vtcm;
    }

    uint64_t tp0 = read_utimer();
    hmx_setup_kchunk_job(&g_hmx_job, norm_b, NULL, NULL, 32u, hs, batch, NULL, 0u, 0u, hs, 1u, 0u);
    g_hmx_job.act_vtcm = gu_act_vtcm;
    g_ctx.job_kind = JOB_KIND_HMX_PACK_ACT;
    dispatch_current_job();
    for (uint32_t t = 0u; t < batch; t++) g_hmx_fused_gu_scales[t] = g_hmx_act.tok_scales[t];
    if (acc_gu) *acc_gu += read_utimer() - tp0;

#if defined(AEGON_HMX_HOST_SIM) && !defined(__hexagon__)
    uint32_t fail_gu_dispatch = 0u;
    if (g_hmx_sim_fail_after >= 0) {
        if (g_hmx_sim_fail_after == 0) {
            fail_gu_dispatch = 1u;
            g_hmx_sim_fail_after = -1;
        } else {
            g_hmx_sim_fail_after--;
        }
    }
    uint32_t fail_dn_dispatch = 0u;
    if (!fail_gu_dispatch && g_hmx_sim_fail_after >= 0) {
        if (g_hmx_sim_fail_after == 0) {
            fail_dn_dispatch = 1u;
            g_hmx_sim_fail_after = -1;
        } else {
            g_hmx_sim_fail_after--;
        }
    }
#endif

    for (uint32_t k0 = 0u; k0 < inter; k0 += k_chunk) {
        uint32_t k_len = inter - k0;
        if (k_len > k_chunk) k_len = k_chunk;
        uint32_t kt_dn = k_len >> 5;

        uint64_t t0 = read_utimer();
        hmx_fused_mlp_job_t *fj = &g_hmx_fused_job;
        fj->gate_qs             = gate_qs;
        fj->gate_hi             = gate_hi;
        fj->gate_sc             = gate_sc;
        fj->up_qs               = up_qs;
        fj->up_hi               = up_hi;
        fj->up_sc               = up_sc;
        fj->gate_dtype          = gate_dtype;
        fj->up_dtype            = up_dtype;
        fj->gate_striped        = gate_striped;
        fj->up_striped          = up_striped;
        fj->act_kind            = act_kind;
        fj->hs                  = hs;
        fj->inter               = inter;
        fj->batch               = batch;
        fj->k0                  = k0;
        fj->k_len               = k_len;
        fj->na                  = na;
        fj->kt_gu               = kt_gu;
        fj->kt_dn               = kt_dn;
        fj->n_blocks            = kt_dn;
        fj->n_slots             = n_slots_gu;
        fj->use_udma            = use_udma;
#if defined(AEGON_HMX_HOST_SIM) && !defined(__hexagon__)
        fj->sim_fail_block      = (fail_gu_dispatch && k0 == 0u) ? ((kt_dn > 1u) ? 1u : 0u) : 0xffffffffu;
#endif
        fj->bias_vtcm           = bias_vtcm;
        fj->gu_act_vtcm         = gu_act_vtcm;
        fj->down_act_vtcm       = down_act_vtcm;
        fj->ring_vtcm           = gu_ring_vtcm;
        fj->slot_wgt_half_bytes = kt_gu * HMX_TILE_BYTES;
        fj->slot_out_half_bytes = na * HMX_TILE_BYTES;
        fj->slot_stride_bytes   = 2u * (kt_gu + na) * HMX_TILE_BYTES;
        fj->next_block          = 0u;
        fj->abort_flag          = 0u;
        fj->hmx_done            = 0u;
        for (uint32_t s = 0u; s < HMX_MAX_RING_SLOTS; s++) {
            fj->slot_state[s]    = HMX_SLOT_FREE;
            fj->slot_block[s]    = 0xffffffffu;
            fj->slot_expected[s] = s;
        }

        g_ctx.job_kind = JOB_KIND_HMX_FUSED_GU_GEGLU;
        dispatch_current_job();
        uint64_t t1 = read_utimer();
        if (acc_gu) *acc_gu += t1 - t0;
        if (fj->abort_flag != 0u) {
            return 0;
        }

        g_ctx.job_kind = JOB_KIND_HMX_FUSED_RESCALE_ACT;
        dispatch_current_job();
        uint64_t t2 = read_utimer();
        if (acc_act) *acc_act += t2 - t1;

        hmx_setup_kchunk_job(
            &g_hmx_job, NULL, down_qs, down_sc,
            hs, inter, batch, mlp_o_b, down_striped,
            k0, k_len, n_slots_dn, (k0 > 0u) ? 1u : 0u
        );
        g_hmx_job.dtype     = down_dtype;
        g_hmx_job.hi_all    = down_hi;
        g_hmx_job.act_vtcm  = down_act_vtcm;
        g_hmx_job.ring_vtcm = down_ring_vtcm;
        g_hmx_job.use_udma  = use_udma;
#if defined(AEGON_HMX_HOST_SIM) && !defined(__hexagon__)
        if (fail_dn_dispatch && k0 == 0u) {
            g_hmx_job.sim_fail_block = (g_hmx_job.n_blocks > 1u) ? 1u : 0u;
        }
#endif
        g_ctx.job_kind = JOB_KIND_HMX_Q4_GEMM_B;
        dispatch_current_job();
        if (acc_down) *acc_down += read_utimer() - t2;
        if (g_hmx_job.abort_flag != 0u) {
            return 0;
        }
    }
    return 1;
}

static inline int dispatch_q4_hmx_fused_mlp_b(
    const float *norm_b,
    const uint8_t *gate_qs, const uint16_t *gate_sc, uint32_t gate_striped,
    const uint8_t *up_qs,   const uint16_t *up_sc,   uint32_t up_striped,
    const uint8_t *down_qs, const uint16_t *down_sc, uint32_t down_striped,
    uint32_t hs, uint32_t inter, uint32_t batch,
    float *mlp_o_b,
    uint64_t *acc_gu, uint64_t *acc_geglu, uint64_t *acc_down
) {
    return dispatch_hmx_fused_mlp_b(
        norm_b, HMX_ACT_GELU_TANH,
        MAT_DTYPE_Q4_G32, gate_qs, NULL, gate_sc, gate_striped,
        MAT_DTYPE_Q4_G32, up_qs,   NULL, up_sc,   up_striped,
        MAT_DTYPE_Q4_G32, down_qs, NULL, down_sc, down_striped,
        hs, inter, batch, mlp_o_b, acc_gu, acc_geglu, acc_down
    );
}

static inline int dispatch_q4_hmx_fused_swiglu_mlp_b(
    const float *norm_b,
    const uint8_t *gate_qs, const uint16_t *gate_sc, uint32_t gate_striped,
    const uint8_t *up_qs,   const uint16_t *up_sc,   uint32_t up_striped,
    const uint8_t *down_qs, const uint16_t *down_sc, uint32_t down_striped,
    uint32_t hs, uint32_t inter, uint32_t batch,
    float *mlp_o_b,
    uint64_t *acc_gu, uint64_t *acc_act, uint64_t *acc_down
) {
    return dispatch_hmx_fused_mlp_b(
        norm_b, HMX_ACT_SILU,
        MAT_DTYPE_Q4_G32, gate_qs, NULL, gate_sc, gate_striped,
        MAT_DTYPE_Q4_G32, up_qs,   NULL, up_sc,   up_striped,
        MAT_DTYPE_Q4_G32, down_qs, NULL, down_sc, down_striped,
        hs, inter, batch, mlp_o_b, acc_gu, acc_act, acc_down
    );
}

static inline int dispatch_q4_hmx_fused_swiglu_mlp_b_udma(
    const float *norm_b,
    const uint8_t *gate_qs, const uint16_t *gate_sc, uint32_t gate_striped,
    const uint8_t *up_qs,   const uint16_t *up_sc,   uint32_t up_striped,
    const uint8_t *down_qs, const uint16_t *down_sc, uint32_t down_striped,
    uint32_t hs, uint32_t inter, uint32_t batch,
    float *mlp_o_b,
    uint64_t *acc_gu, uint64_t *acc_act, uint64_t *acc_down
) {
    g_hmx_next_use_udma = 1u;
    return dispatch_hmx_fused_mlp_b(
        norm_b, HMX_ACT_SILU,
        MAT_DTYPE_Q4_G32, gate_qs, NULL, gate_sc, gate_striped,
        MAT_DTYPE_Q4_G32, up_qs,   NULL, up_sc,   up_striped,
        MAT_DTYPE_Q4_G32, down_qs, NULL, down_sc, down_striped,
        hs, inter, batch, mlp_o_b, acc_gu, acc_act, acc_down
    );
}

static __attribute__((noinline)) int dispatch_hmx_fused_ple_b(
    const float *h_b,
    const float *ple_l,
    uint32_t pg_dtype, const uint8_t *pg_qs, const uint8_t *pg_hi, const uint16_t *pg_sc, uint32_t pg_striped,
    uint32_t pp_dtype, const uint8_t *pp_qs, const uint8_t *pp_hi, const uint16_t *pp_sc, uint32_t pp_striped,
    uint32_t hs, uint32_t ple_dim, uint32_t batch,
    float *ple_proj_b
) {
    if (!hmx_can_handle_dtype(pg_dtype, ple_dim, hs, batch)
        || !hmx_can_handle_dtype(pp_dtype, hs, ple_dim, batch)) {
        return 0;
    }
    if ((pg_dtype == MAT_DTYPE_Q3_G32 && !pg_hi)
        || (pp_dtype == MAT_DTYPE_Q3_G32 && !pp_hi)) {
        return 0;
    }
#if defined(__hexagon__) && (__HVX_ARCH__ < 75)
    const uint32_t na = (batch + 31u) >> 5;
    const uint32_t kt_pg = hs >> 5;
    const uint32_t kt_pp = ple_dim >> 5;
    const uint32_t avail_tiles = g_hmx.vtcm_bytes / HMX_TILE_BYTES;
    const uint32_t fixed_pg = 1u + na * kt_pp + na * kt_pg;
    const uint32_t fixed_pp = 1u + na * kt_pp;
    const uint32_t slot_pg = kt_pg + na;
    const uint32_t slot_pp = kt_pp + na;
    if (fixed_pg + HMX_MIN_RING_SLOTS * slot_pg > avail_tiles) return 0;
    if (fixed_pp + HMX_MIN_RING_SLOTS * slot_pp > avail_tiles) return 0;
    if (!hmx_ensure_locked()) return 0;
#else
    if (!hmx_ensure_locked()) return 0;

    const uint32_t na = (batch + 31u) >> 5;
    const uint32_t kt_pg = hs >> 5;
    const uint32_t kt_pp = ple_dim >> 5;
    const uint32_t avail_tiles = g_hmx.vtcm_bytes / HMX_TILE_BYTES;
    const uint32_t fixed_pg = 1u + na * kt_pp + na * kt_pg;
    const uint32_t fixed_pp = 1u + na * kt_pp;
    const uint32_t slot_pg = kt_pg + na;
    const uint32_t slot_pp = kt_pp + na;
    if (fixed_pg + HMX_MIN_RING_SLOTS * slot_pg > avail_tiles) return 0;
    if (fixed_pp + HMX_MIN_RING_SLOTS * slot_pp > avail_tiles) return 0;
#endif

    uint32_t n_slots_pg = (avail_tiles - fixed_pg) / slot_pg;
    uint32_t n_slots_pp = (avail_tiles - fixed_pp) / slot_pp;
    if (n_slots_pg > HMX_MAX_RING_SLOTS) n_slots_pg = HMX_MAX_RING_SLOTS;
    if (n_slots_pp > HMX_MAX_RING_SLOTS) n_slots_pp = HMX_MAX_RING_SLOTS;

    g_hmx_act.packed_valid = 0u;
    g_hmx_act.x_all = NULL;

    uint8_t *bias_vtcm     = g_hmx.vtcm_base;
    uint8_t *proj_act_vtcm = bias_vtcm + HMX_TILE_BYTES;
    uint8_t *pg_act_vtcm   = proj_act_vtcm + (size_t)na * kt_pp * HMX_TILE_BYTES;
    uint8_t *pg_ring_vtcm  = pg_act_vtcm + (size_t)na * kt_pg * HMX_TILE_BYTES;

    hmx_setup_kchunk_job(&g_hmx_job, h_b, NULL, NULL, 32u, hs, batch, NULL, 0u, 0u, hs, 1u, 0u);
    g_hmx_job.act_vtcm = pg_act_vtcm;
    g_ctx.job_kind = JOB_KIND_HMX_PACK_ACT;
    dispatch_current_job();

#if defined(AEGON_HMX_HOST_SIM) && !defined(__hexagon__)
    uint32_t fail_pg = 0u, fail_pp = 0u;
    if (g_hmx_sim_fail_after >= 0) {
        if (g_hmx_sim_fail_after == 0) { fail_pg = 1u; g_hmx_sim_fail_after = -1; }
        else { g_hmx_sim_fail_after--; }
    }
    if (!fail_pg && g_hmx_sim_fail_after >= 0) {
        if (g_hmx_sim_fail_after == 0) { fail_pp = 1u; g_hmx_sim_fail_after = -1; }
        else { g_hmx_sim_fail_after--; }
    }
#endif

    hmx_setup_kchunk_job(
        &g_hmx_job, h_b, pg_qs, pg_sc,
        ple_dim, hs, batch, NULL, pg_striped,
        0u, hs, n_slots_pg, 0u
    );
    g_hmx_job.dtype              = pg_dtype;
    g_hmx_job.hi_all             = pg_hi;
    g_hmx_job.act_vtcm           = pg_act_vtcm;
    g_hmx_job.ring_vtcm          = pg_ring_vtcm;
    g_hmx_job.fused_ple_src      = ple_l;
    g_hmx_job.fused_dst_act_vtcm = proj_act_vtcm;
    g_hmx_job.fused_dst_kt       = kt_pp;
#if defined(AEGON_HMX_HOST_SIM) && !defined(__hexagon__)
    if (fail_pg) g_hmx_job.sim_fail_block = (g_hmx_job.n_blocks > 1u) ? 1u : 0u;
#endif
    g_ctx.job_kind = JOB_KIND_HMX_Q4_GEMM_B;
    dispatch_current_job();
    if (g_hmx_job.abort_flag != 0u) return 0;

    g_hmx_fused_job.down_act_vtcm = proj_act_vtcm;
    g_hmx_fused_job.batch         = batch;
    g_hmx_fused_job.na            = na;
    g_hmx_fused_job.kt_dn         = kt_pp;
    g_ctx.job_kind = JOB_KIND_HMX_FUSED_RESCALE_ACT;
    dispatch_current_job();

    hmx_setup_kchunk_job(
        &g_hmx_job, NULL, pp_qs, pp_sc,
        hs, ple_dim, batch, ple_proj_b, pp_striped,
        0u, ple_dim, n_slots_pp, 0u
    );
    g_hmx_job.dtype     = pp_dtype;
    g_hmx_job.hi_all    = pp_hi;
    g_hmx_job.act_vtcm  = proj_act_vtcm;
    g_hmx_job.ring_vtcm = pg_act_vtcm;
#if defined(AEGON_HMX_HOST_SIM) && !defined(__hexagon__)
    if (fail_pp) g_hmx_job.sim_fail_block = (g_hmx_job.n_blocks > 1u) ? 1u : 0u;
#endif
    g_ctx.job_kind = JOB_KIND_HMX_Q4_GEMM_B;
    dispatch_current_job();
    return (g_hmx_job.abort_flag == 0u) ? 1 : 0;
}

static inline int dispatch_q4_hmx_fused_ple_b(
    const float *h_b,
    const float *ple_l,
    const uint8_t *pg_qs, const uint16_t *pg_sc, uint32_t pg_striped,
    const uint8_t *pp_qs, const uint16_t *pp_sc, uint32_t pp_striped,
    uint32_t hs, uint32_t ple_dim, uint32_t batch,
    float *ple_proj_b
) {
    return dispatch_hmx_fused_ple_b(
        h_b, ple_l,
        MAT_DTYPE_Q4_G32, pg_qs, NULL, pg_sc, pg_striped,
        MAT_DTYPE_Q4_G32, pp_qs, NULL, pp_sc, pp_striped,
        hs, ple_dim, batch, ple_proj_b
    );
}

static inline int hmx_plan_fused_relu2_mlp_vtcm(
    uint32_t hs, uint32_t inter, uint32_t na, uint32_t avail_bytes,
    uint32_t *out_k_chunk, uint32_t *out_n_slots_up, uint32_t *out_n_slots_dn, uint32_t *out_single_chunk
) {
    uint32_t avail_tiles = avail_bytes / HMX_TILE_BYTES;
    uint32_t kt_up = hs >> 5;
    uint32_t kt_inter = inter >> 5;
    uint32_t slot_up = kt_up + na;

    uint32_t fixed_up_1 = 1u + na * kt_inter + na * kt_up;
    uint32_t fixed_dn_1 = 1u + na * kt_inter;
    uint32_t slot_dn_1  = kt_inter + na;
    if (fixed_up_1 + HMX_MIN_RING_SLOTS * slot_up <= avail_tiles
        && fixed_dn_1 + HMX_MIN_RING_SLOTS * slot_dn_1 <= avail_tiles) {
        uint32_t s_up = (avail_tiles - fixed_up_1) / slot_up;
        uint32_t s_dn = (avail_tiles - fixed_dn_1) / slot_dn_1;
        if (s_up > HMX_MAX_RING_SLOTS) s_up = HMX_MAX_RING_SLOTS;
        if (s_dn > HMX_MAX_RING_SLOTS) s_dn = HMX_MAX_RING_SLOTS;
        *out_k_chunk      = inter;
        *out_n_slots_up   = s_up;
        *out_n_slots_dn   = s_dn;
        *out_single_chunk = 1u;
        return 1;
    }

    uint32_t base_up = 1u + na * kt_up;
    if (base_up + HMX_MIN_RING_SLOTS * slot_up >= avail_tiles) return 0;
    if (base_up + HMX_MIN_RING_SLOTS * na >= avail_tiles) return 0;

    uint32_t max_kt_up = (avail_tiles - base_up - HMX_MIN_RING_SLOTS * slot_up) / na;
    uint32_t max_kt_dn = (avail_tiles - base_up - HMX_MIN_RING_SLOTS * na) / (na + HMX_MIN_RING_SLOTS);
    uint32_t max_kt = (max_kt_up < max_kt_dn) ? max_kt_up : max_kt_dn;
    max_kt &= ~31u;
    if (max_kt < 32u) return 0;

    uint32_t k_chunk_max = max_kt << 5;
    if (k_chunk_max > inter) k_chunk_max = inter;
    uint32_t n_chunks = (inter + k_chunk_max - 1u) / k_chunk_max;
    uint32_t balanced = (((inter + n_chunks - 1u) / n_chunks) + 1023u) & ~1023u;
    uint32_t k_chunk = (balanced <= k_chunk_max) ? balanced : k_chunk_max;
    uint32_t kt_c = k_chunk >> 5;
    uint32_t fixed = base_up + na * kt_c;
    if (fixed >= avail_tiles) return 0;

    uint32_t rem = avail_tiles - fixed;
    uint32_t s_up = rem / slot_up;
    uint32_t s_dn = rem / (kt_c + na);
    if (s_up < HMX_MIN_RING_SLOTS || s_dn < HMX_MIN_RING_SLOTS) return 0;
    if (s_up > HMX_MAX_RING_SLOTS) s_up = HMX_MAX_RING_SLOTS;
    if (s_dn > HMX_MAX_RING_SLOTS) s_dn = HMX_MAX_RING_SLOTS;
    *out_k_chunk      = k_chunk;
    *out_n_slots_up   = s_up;
    *out_n_slots_dn   = s_dn;
    *out_single_chunk = 0u;
    return 1;
}

static __attribute__((noinline)) int dispatch_q4_hmx_fused_relu2_mlp_b(
    const float *x_f32,
    const uint8_t *up_qs, const uint16_t *up_sc, uint32_t up_striped,
    const uint8_t *down_qs, const uint16_t *down_sc, uint32_t down_striped,
    uint32_t hs, uint32_t inter, uint32_t batch,
    float *out_f32,
    uint64_t *acc_up, uint64_t *acc_act, uint64_t *acc_down
) {
    if (!hmx_can_handle(inter, hs, batch) || !hmx_can_handle(hs, inter, batch)) return 0;
#if defined(__hexagon__) && (__HVX_ARCH__ < 75)
    const uint32_t na = (batch + 31u) >> 5;
    const uint32_t kt_up = hs >> 5;
    uint32_t k_chunk = 0u, n_slots_up = 0u, n_slots_dn = 0u, single_chunk = 0u;
    if (!hmx_plan_fused_relu2_mlp_vtcm(hs, inter, na, g_hmx.vtcm_bytes, &k_chunk, &n_slots_up, &n_slots_dn, &single_chunk)) {
        return 0;
    }
    if (!hmx_ensure_locked()) return 0;
#else
    if (!hmx_ensure_locked()) return 0;

    const uint32_t na = (batch + 31u) >> 5;
    const uint32_t kt_up = hs >> 5;
    uint32_t k_chunk = 0u, n_slots_up = 0u, n_slots_dn = 0u, single_chunk = 0u;
    if (!hmx_plan_fused_relu2_mlp_vtcm(hs, inter, na, g_hmx.vtcm_bytes, &k_chunk, &n_slots_up, &n_slots_dn, &single_chunk)) {
        return 0;
    }
#endif

    g_hmx_act.packed_valid = 0u;
    g_hmx_act.x_all = NULL;

    uint8_t *bias_vtcm = g_hmx.vtcm_base;
    uint8_t *down_act_vtcm;
    uint8_t *up_act_vtcm;
    uint8_t *up_ring_vtcm;
    uint8_t *down_ring_vtcm;
    if (single_chunk) {
        down_act_vtcm  = bias_vtcm + HMX_TILE_BYTES;
        up_act_vtcm    = down_act_vtcm + (size_t)na * (k_chunk >> 5) * HMX_TILE_BYTES;
        up_ring_vtcm   = up_act_vtcm + (size_t)na * kt_up * HMX_TILE_BYTES;
        down_ring_vtcm = up_act_vtcm;
    } else {
        up_act_vtcm    = bias_vtcm + HMX_TILE_BYTES;
        down_act_vtcm  = up_act_vtcm + (size_t)na * kt_up * HMX_TILE_BYTES;
        up_ring_vtcm   = down_act_vtcm + (size_t)na * (k_chunk >> 5) * HMX_TILE_BYTES;
        down_ring_vtcm = up_ring_vtcm;
    }

    uint64_t tp0 = read_utimer();
    hmx_setup_kchunk_job(&g_hmx_job, x_f32, NULL, NULL, 32u, hs, batch, NULL, 0u, 0u, hs, 1u, 0u);
    g_hmx_job.act_vtcm = up_act_vtcm;
    g_ctx.job_kind = JOB_KIND_HMX_PACK_ACT;
    dispatch_current_job();
    for (uint32_t t = 0u; t < batch; t++) g_hmx_fused_gu_scales[t] = g_hmx_act.tok_scales[t];
    if (acc_up) *acc_up += read_utimer() - tp0;

#if defined(AEGON_HMX_HOST_SIM) && !defined(__hexagon__)
    uint32_t fail_up_dispatch = 0u;
    if (g_hmx_sim_fail_after >= 0) {
        if (g_hmx_sim_fail_after == 0) {
            fail_up_dispatch = 1u;
            g_hmx_sim_fail_after = -1;
        } else {
            g_hmx_sim_fail_after--;
        }
    }
    uint32_t fail_dn_dispatch = 0u;
    if (!fail_up_dispatch && g_hmx_sim_fail_after >= 0) {
        if (g_hmx_sim_fail_after == 0) {
            fail_dn_dispatch = 1u;
            g_hmx_sim_fail_after = -1;
        } else {
            g_hmx_sim_fail_after--;
        }
    }
#endif

    for (uint32_t k0 = 0u; k0 < inter; k0 += k_chunk) {
        uint32_t k_len = inter - k0;
        if (k_len > k_chunk) k_len = k_chunk;
        uint32_t kt_dn = k_len >> 5;

        uint64_t t0 = read_utimer();
        const uint8_t *up_qs_c = up_qs + (size_t)k0 * (size_t)(hs >> 1);
        const uint16_t *up_sc_c = up_sc + (size_t)k0 * (size_t)(hs >> 5);
        hmx_setup_kchunk_job(
            &g_hmx_job, NULL, up_qs_c, up_sc_c,
            k_len, hs, batch, NULL, up_striped,
            0u, hs, n_slots_up, 0u
        );
        g_hmx_job.act_vtcm           = up_act_vtcm;
        g_hmx_job.ring_vtcm          = up_ring_vtcm;
        g_hmx_job.fused_relu2        = 1u;
        g_hmx_job.fused_dst_act_vtcm = down_act_vtcm;
        g_hmx_job.fused_dst_kt       = kt_dn;
#if defined(AEGON_HMX_HOST_SIM) && !defined(__hexagon__)
        if (fail_up_dispatch && k0 == 0u) {
            g_hmx_job.sim_fail_block = (g_hmx_job.n_blocks > 1u) ? 1u : 0u;
        }
#endif
        g_ctx.job_kind = JOB_KIND_HMX_Q4_GEMM_B;
        dispatch_current_job();
        uint64_t t1 = read_utimer();
        if (acc_up) *acc_up += t1 - t0;
        if (g_hmx_job.abort_flag != 0u) {
            return 0;
        }

        g_hmx_fused_job.down_act_vtcm = down_act_vtcm;
        g_hmx_fused_job.batch         = batch;
        g_hmx_fused_job.na            = na;
        g_hmx_fused_job.kt_dn         = kt_dn;
        g_ctx.job_kind = JOB_KIND_HMX_FUSED_RESCALE_ACT;
        dispatch_current_job();
        uint64_t t2 = read_utimer();
        if (acc_act) *acc_act += t2 - t1;

        hmx_setup_kchunk_job(
            &g_hmx_job, NULL, down_qs, down_sc,
            hs, inter, batch, out_f32, down_striped,
            k0, k_len, n_slots_dn, (k0 > 0u) ? 1u : 0u
        );
        g_hmx_job.act_vtcm  = down_act_vtcm;
        g_hmx_job.ring_vtcm = down_ring_vtcm;
#if defined(AEGON_HMX_HOST_SIM) && !defined(__hexagon__)
        if (fail_dn_dispatch && k0 == 0u) {
            g_hmx_job.sim_fail_block = (g_hmx_job.n_blocks > 1u) ? 1u : 0u;
        }
#endif
        g_ctx.job_kind = JOB_KIND_HMX_Q4_GEMM_B;
        dispatch_current_job();
        if (acc_down) *acc_down += read_utimer() - t2;
        if (g_hmx_job.abort_flag != 0u) {
            return 0;
        }
    }
    return 1;
}

#if AEGON_HMX_ACTIVE
#define HMX_FITQ_MOE_MAX_M    32u
#define HMX_FITQ_MOE_MAX_K    2048u
#define HMX_FITQ_MOE_MAX_KT   (HMX_FITQ_MOE_MAX_K / 32u)
#define HMX_FITQ_MOE_BIAS_OFF (0u)
#define HMX_FITQ_MOE_ACT_OFF  (HMX_TILE_BYTES)
#define HMX_FITQ_MOE_ACT_MAX  (HMX_FITQ_MOE_MAX_KT * HMX_TILE_BYTES)
#define HMX_FITQ_MOE_WGT_OFF  (HMX_FITQ_MOE_ACT_OFF + HMX_FITQ_MOE_ACT_MAX)
#define HMX_FITQ_MOE_WGT_MAX  (64u * 16u * HMX_TILE_BYTES)
#define HMX_FITQ_MOE_OUT_OFF  (HMX_FITQ_MOE_WGT_OFF + HMX_FITQ_MOE_WGT_MAX)
#define HMX_FITQ_MOE_OUT_MAX  (64u * HMX_TILE_BYTES)
#define HMX_FITQ_MOE_GU_OFF   (HMX_FITQ_MOE_OUT_OFF + HMX_FITQ_MOE_OUT_MAX)
#define HMX_FITQ_MOE_GU_MAX   (32u * 4096u * 4u)
#define HMX_FITQ_MOE_QKT_OFF  (HMX_FITQ_MOE_GU_OFF + HMX_FITQ_MOE_GU_MAX)
#define HMX_FITQ_MOE_QKT_STR  (64u * 128u)
#define HMX_FITQ_MOE_QKT_MAX  (MAX_WORKERS * HMX_FITQ_MOE_QKT_STR)
#define HMX_FITQ_MOE_TAIL_OFF (HMX_FITQ_MOE_QKT_OFF + HMX_FITQ_MOE_QKT_MAX)
#define HMX_FITQ_MOE_TAIL_STR (48u * 128u)
#define HMX_FITQ_MOE_TAIL_MAX (MAX_WORKERS * HMX_FITQ_MOE_TAIL_STR)
#define HMX_FITQ_MOE_ROT_OFF  (HMX_FITQ_MOE_TAIL_OFF + HMX_FITQ_MOE_TAIL_MAX)
#define HMX_FITQ_MOE_ROT_STR  (HMX_FITQ_MOE_MAX_K * 4u)
#define HMX_FITQ_MOE_ROT_MAX  (MAX_WORKERS * HMX_FITQ_MOE_ROT_STR)
#define HMX_FITQ_MOE_VTCM_REQ (HMX_FITQ_MOE_ROT_OFF + HMX_FITQ_MOE_ROT_MAX)

_Static_assert(HMX_FITQ_MOE_VTCM_REQ <= VTCM_HMX_SIZE, "HMX FITQ MoE VTCM exceeds VTCM_HMX_SIZE");

static __attribute__((always_inline)) inline void hmx_emit_fitq_kpair_16tiles(
    const HVX_Vector * __restrict s_in,
    HVX_Vector v_cx2,
    HVX_Vector v_ws,
    uint32_t n_rb,
    uint32_t kt_stride,
    uint32_t kp,
    HVX_Vector * __restrict dst_tiles
) {
    HVX_Vector a[8], b[8];
    for (uint32_t j = 0u; j < 4u; j++) {
        HVX_VectorPair p = Q6_W_vshuff_VVR(s_in[2u * j + 1u], s_in[2u * j], -2);
        a[2u * j + 0u] = Q6_V_lo_W(p);
        a[2u * j + 1u] = Q6_V_hi_W(p);
    }
    for (uint32_t j = 0u; j < 4u; j++) {
        HVX_VectorPair p = Q6_W_vshuff_VVR(a[2u * j + 1u], a[2u * j], -2);
        b[2u * j + 0u] = Q6_V_lo_W(p);
        b[2u * j + 1u] = Q6_V_hi_W(p);
    }
    for (uint32_t h = 0u; h < 2u; h++) {
        uint32_t base = h * 4u;
        for (uint32_t o = 0u; o < 2u; o++) {
            HVX_VectorPair p = Q6_W_vshuff_VVR(b[base + 2u + o], b[base + o], -8);
            a[base + 2u * o + 0u] = Q6_V_lo_W(p);
            a[base + 2u * o + 1u] = Q6_V_hi_W(p);
        }
    }
    for (uint32_t m = 0u; m < 4u; m++) {
        HVX_VectorPair p = Q6_W_vshuff_VVR(a[4u + m], a[m], -16);
        b[2u * m + 0u] = Q6_V_lo_W(p);
        b[2u * m + 1u] = Q6_V_hi_W(p);
    }
    uint32_t n_pairs = (n_rb + 1u) >> 1;
    for (uint32_t q = 0u; q < n_pairs; q++) {
        HVX_VectorPair up = Q6_Wuh_vunpack_Vub(b[q]);
        HVX_Vector lo = Q6_Vh_vsub_VhVh(Q6_Vh_vasl_VhR(Q6_V_lo_W(up), 1), v_cx2);
        HVX_Vector hi = Q6_Vh_vsub_VhVh(Q6_Vh_vasl_VhR(Q6_V_hi_W(up), 1), v_cx2);
        uint32_t rb0 = 2u * q;
        dst_tiles[(size_t)rb0 * kt_stride + kp] = Q6_Vhf_equals_Vqf16(
            Q6_Vqf16_vmpy_VhfVhf(aegon_vhf_from_vh_s10(lo), v_ws)
        );
        if (rb0 + 1u < n_rb) {
            dst_tiles[(size_t)(rb0 + 1u) * kt_stride + kp] = Q6_Vhf_equals_Vqf16(
                Q6_Vqf16_vmpy_VhfVhf(aegon_vhf_from_vh_s10(hi), v_ws)
            );
        }
    }
}

static __attribute__((noinline)) void hmx_transpose_qkt_to_hmx_half(
    const HVX_Vector * __restrict q_kt,
    int16_t centre_x2,
    uint16_t half_ws,
    uint32_t n_rb,
    uint32_t kt_stride,
    uint32_t kp_base,
    HVX_Vector * __restrict dst_tiles
) {
    HVX_Vector v_cx2 = Q6_Vh_vsplat_R((int32_t)centre_x2);
    HVX_Vector v_ws  = Q6_Vh_vsplat_R((int32_t)half_ws);
    HVX_Vector ev[8], od[8];
    for (uint32_t kb = 0u; kb < 4u; kb++) {
        for (uint32_t m = 0u; m < 8u; m++) {
            HVX_VectorPair d = Q6_W_vdeal_VVR(
                q_kt[(2u * m + 1u) * 4u + kb],
                q_kt[(2u * m + 0u) * 4u + kb],
                -2
            );
            ev[m] = Q6_V_lo_W(d);
            od[m] = Q6_V_hi_W(d);
        }
        hmx_emit_fitq_kpair_16tiles(ev, v_cx2, v_ws, n_rb, kt_stride, kp_base + 2u * kb + 0u, dst_tiles);
        hmx_emit_fitq_kpair_16tiles(od, v_cx2, v_ws, n_rb, kt_stride, kp_base + 2u * kb + 1u, dst_tiles);
    }
}

static __attribute__((noinline)) void hmx_expand_fitq_grp512_k32(
    uint32_t code_id,
    const HVX_Vector * __restrict st_kt0,
    const HVX_Vector * __restrict st_kt1,
    uint32_t w_words,
    int16_t centre_x2,
    uint16_t half_ws,
    uint32_t n_rb,
    uint32_t kt_stride,
    HVX_Vector * __restrict q_kt_scr,
    HVX_Vector * __restrict dst_tiles
) {
    (void)w_words;
    fitq_decode_kt_u8(code_id, st_kt0, q_kt_scr);
    hmx_transpose_qkt_to_hmx_half(q_kt_scr, centre_x2, half_ws, n_rb, kt_stride, 0u, dst_tiles);
    fitq_decode_kt_u8(code_id, st_kt1, q_kt_scr);
    hmx_transpose_qkt_to_hmx_half(q_kt_scr, centre_x2, half_ws, n_rb, kt_stride, 8u, dst_tiles);
}

static inline float hmx_pow2_scale_from_amax(float amax, float * __restrict out_inv_scale) {
    union { float f; uint32_t u; } ua;
    ua.f = amax;
    uint32_t max_u = ua.u & 0x7fffffffu;
    uint32_t biased_exp = (max_u >> 23) & 0xffu;
    if (max_u == 0u || biased_exp == 0xffu) {
        *out_inv_scale = 1.0f;
        return 1.0f;
    }
    int32_t exp;
    if (biased_exp == 0u) {
        uint32_t m = max_u & 0x7fffffu;
        exp = -126;
        while ((m & 0x400000u) == 0u) { m <<= 1; exp--; }
    } else {
        exp = (int32_t)biased_exp - 127;
    }
    int32_t e_scale = exp + 1;
    if (e_scale > 126)  e_scale = 126;
    if (e_scale < -125) e_scale = -125;
    union { uint32_t u; float f; } fwd, inv;
    fwd.u = (uint32_t)(e_scale + 127) << 23;
    inv.u = (uint32_t)(-e_scale + 127) << 23;
    *out_inv_scale = inv.f;
    return fwd.f;
}

static __attribute__((noinline)) void hmx_pack_fitq_a8_pair(
    void * __restrict act_vtcm,
    const uint8_t * __restrict a8_table,
    uint32_t a8_stride,
    uint32_t q_b,
    uint32_t k_len,
    const uint16_t * __restrict tok_idx,
    uint32_t mc,
    uint32_t p,
    float * __restrict tok_scales
) {
    uint32_t j0 = p * 2u;
    uint32_t j1 = j0 + 1u;
    uint32_t kt = k_len >> 5;
    uint32_t n_blk = k_len >> 7;
    HVX_Vector *dst = (HVX_Vector *)act_vtcm;
    HVX_Vector vz = Q6_V_vzero();

    if (j0 >= mc) {
        tok_scales[j0] = 1.0f;
        tok_scales[j1] = 1.0f;
        for (uint32_t g = 0u; g < kt; g++) {
            dst[(size_t)g * 16u + p] = vz;
        }
        return;
    }

    const uint8_t *s0 = a8_table + (size_t)tok_idx[j0] * a8_stride;
    const HVX_Vector *q0v = (const HVX_Vector *)s0;
    const float *sc0 = (const float *)(s0 + q_b);
    float amax0 = 0.0f;
    for (uint32_t b = 0u; b < n_blk; b++) {
        float a = sc0[b];
        if (a < 0.0f) a = -a;
        if (a > amax0) amax0 = a;
    }
    float inv0 = 1.0f;
    tok_scales[j0] = hmx_pow2_scale_from_amax(amax0 * 127.0f, &inv0);

    if (j1 >= mc) {
        tok_scales[j1] = 1.0f;
        for (uint32_t b = 0u; b < n_blk; b++) {
            HVX_Vector vmul0 = hvx_splat_f32(sc0[b] * inv0);
            HVX_VectorPair h0 = Q6_Wh_vunpack_Vb(q0v[b]);
            HVX_VectorPair w0a = Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(h0));
            HVX_VectorPair w0b = Q6_Wuw_vunpack_Vuh(Q6_V_hi_W(h0));
            HVX_Vector i0[4] = {
                Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(Q6_V_lo_W(w0a), 16), 16),
                Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(Q6_V_hi_W(w0a), 16), 16),
                Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(Q6_V_lo_W(w0b), 16), 16),
                Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(Q6_V_hi_W(w0b), 16), 16),
            };
            uint32_t gb = b << 2;
            for (uint32_t c = 0u; c < 4u; c++) {
                HVX_Vector qf0 = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw(i0[c]), vmul0);
                dst[(size_t)(gb + c) * 16u + p] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vz, qf0));
            }
        }
        return;
    }

    const uint8_t *s1 = a8_table + (size_t)tok_idx[j1] * a8_stride;
    const HVX_Vector *q1v = (const HVX_Vector *)s1;
    const float *sc1 = (const float *)(s1 + q_b);
    float amax1 = 0.0f;
    for (uint32_t b = 0u; b < n_blk; b++) {
        float a = sc1[b];
        if (a < 0.0f) a = -a;
        if (a > amax1) amax1 = a;
    }
    float inv1 = 1.0f;
    tok_scales[j1] = hmx_pow2_scale_from_amax(amax1 * 127.0f, &inv1);

    for (uint32_t b = 0u; b < n_blk; b++) {
        HVX_Vector vmul0 = hvx_splat_f32(sc0[b] * inv0);
        HVX_Vector vmul1 = hvx_splat_f32(sc1[b] * inv1);
        HVX_VectorPair h0 = Q6_Wh_vunpack_Vb(q0v[b]);
        HVX_VectorPair h1 = Q6_Wh_vunpack_Vb(q1v[b]);
        HVX_VectorPair w0a = Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(h0));
        HVX_VectorPair w0b = Q6_Wuw_vunpack_Vuh(Q6_V_hi_W(h0));
        HVX_VectorPair w1a = Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(h1));
        HVX_VectorPair w1b = Q6_Wuw_vunpack_Vuh(Q6_V_hi_W(h1));
        HVX_Vector i0[4] = {
            Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(Q6_V_lo_W(w0a), 16), 16),
            Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(Q6_V_hi_W(w0a), 16), 16),
            Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(Q6_V_lo_W(w0b), 16), 16),
            Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(Q6_V_hi_W(w0b), 16), 16),
        };
        HVX_Vector i1[4] = {
            Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(Q6_V_lo_W(w1a), 16), 16),
            Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(Q6_V_hi_W(w1a), 16), 16),
            Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(Q6_V_lo_W(w1b), 16), 16),
            Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(Q6_V_hi_W(w1b), 16), 16),
        };
        uint32_t gb = b << 2;
        for (uint32_t c = 0u; c < 4u; c++) {
            HVX_Vector qf0 = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw(i0[c]), vmul0);
            HVX_Vector qf1 = Q6_Vqf32_vmpy_VsfVsf(aegon_vsf_from_vw(i1[c]), vmul1);
            dst[(size_t)(gb + c) * 16u + p] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(qf1, qf0));
        }
    }
}

typedef struct {
    uint32_t mode;
    uint32_t mc;
    uint32_t hs;
    uint32_t inter;
    uint32_t gu_n;
    uint32_t top_k;
    uint32_t shared_gu;
    uint32_t a8_stride;
    uint32_t q_b;
    uint32_t gu_rot_in;
    uint32_t gu_rot_out;
    uint32_t dn_rot_in;
    uint32_t dn_rot_out;
    uint32_t code_id;
    uint32_t rows;
    uint32_t cols;
    uint32_t grp0;
    uint32_t n_grps;
    uint32_t rb_base;
    uint32_t n_rb;
    uint32_t kt;
    int16_t  centre_x2;
    uint16_t half_ws;
    uint32_t is_dn;
    uint32_t direct_accum;
    const uint8_t  *a8_table;
    const float    *mixed_in_b;
    const uint32_t *gu_in_signs;
    const uint32_t *gu_out_signs;
    const uint32_t *dn_in_signs;
    const uint32_t *dn_out_signs;
    const uint32_t *streams;
    const float    *s_row;
    float          *exp_out_b;
    float          *shexp_out_b;
    uint16_t        tok_idx[HMX_FITQ_MOE_MAX_M];
    uint8_t         tok_k[HMX_FITQ_MOE_MAX_M];
    float           tok_w[HMX_FITQ_MOE_MAX_M];
    float           tok_scales[HMX_FITQ_MOE_MAX_M];
    uint8_t        *vtcm_base;
} hmx_fitq_moe_job_t;

static hmx_fitq_moe_job_t g_hmx_fitq_moe_job __attribute__((aligned(128)));

static __attribute__((noinline)) void hmx_fitq_moe_pack_f32_pair(
    void * __restrict act_vtcm,
    const float * __restrict r0,
    const float * __restrict r1,
    uint32_t k_len,
    uint32_t j0,
    uint32_t mc,
    uint32_t p,
    float * __restrict tok_scales
) {
    uint32_t j1 = j0 + 1u;
    uint32_t kt = k_len >> 5;
    HVX_Vector *dst = (HVX_Vector *)act_vtcm;
    HVX_Vector vz = Q6_V_vzero();
    if (j0 >= mc || !r0) {
        tok_scales[j0] = 1.0f;
        tok_scales[j1] = 1.0f;
        for (uint32_t g = 0u; g < kt; g++) dst[(size_t)g * 16u + p] = vz;
        return;
    }
    float inv0 = 1.0f;
    tok_scales[j0] = hmx_compute_row_pow2_scale(r0, k_len, &inv0);
    HVX_Vector v_inv0 = hvx_splat_f32(inv0);
    const HVX_Vector *v0 = (const HVX_Vector *)r0;
    if (j1 >= mc || !r1) {
        tok_scales[j1] = 1.0f;
        for (uint32_t g = 0u; g < kt; g++) {
            HVX_Vector q0 = Q6_Vqf32_vmpy_VsfVsf(v0[g], v_inv0);
            dst[(size_t)g * 16u + p] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vz, q0));
        }
        return;
    }
    float inv1 = 1.0f;
    tok_scales[j1] = hmx_compute_row_pow2_scale(r1, k_len, &inv1);
    HVX_Vector v_inv1 = hvx_splat_f32(inv1);
    const HVX_Vector *v1 = (const HVX_Vector *)r1;
    for (uint32_t g = 0u; g < kt; g++) {
        HVX_Vector q0 = Q6_Vqf32_vmpy_VsfVsf(v0[g], v_inv0);
        HVX_Vector q1 = Q6_Vqf32_vmpy_VsfVsf(v1[g], v_inv1);
        dst[(size_t)g * 16u + p] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
    }
}

static __attribute__((noinline)) void run_hmx_fitq_moe_pack_slice(uint32_t tid) {
    hmx_fitq_moe_job_t *j = &g_hmx_fitq_moe_job;
    uint32_t nt = g_ctx.n_threads;
    uint8_t *act_vtcm = j->vtcm_base + HMX_FITQ_MOE_ACT_OFF;
    float *gu_out_vtcm = (float *)(j->vtcm_base + HMX_FITQ_MOE_GU_OFF);
    float *rot_buf = (float *)(j->vtcm_base + HMX_FITQ_MOE_ROT_OFF + (size_t)tid * HMX_FITQ_MOE_ROT_STR);

    if (j->mode == 0u) {
        if (j->shared_gu) {
            for (uint32_t p = tid; p < 16u; p += nt) {
                hmx_pack_fitq_a8_pair(
                    act_vtcm, j->a8_table, j->a8_stride, j->q_b, j->hs,
                    j->tok_idx, j->mc, p, j->tok_scales
                );
            }
        } else {
            uint32_t hs = j->hs;
            uint32_t kt = hs >> 5;
            HVX_Vector *dst = (HVX_Vector *)act_vtcm;
            HVX_Vector vz = Q6_V_vzero();
            for (uint32_t p = tid; p < 16u; p += nt) {
                uint32_t j0 = p * 2u;
                uint32_t j1 = j0 + 1u;
                if (j0 >= j->mc) {
                    j->tok_scales[j0] = 1.0f;
                    j->tok_scales[j1] = 1.0f;
                    for (uint32_t g = 0u; g < kt; g++) dst[(size_t)g * 16u + p] = vz;
                    continue;
                }
                const float *x0 = j->mixed_in_b + (size_t)j->tok_idx[j0] * hs;
                if (j->gu_rot_in > 1u) {
                    fitq_fwht_transform_f32(x0, rot_buf, hs, j->gu_rot_in, j->gu_in_signs, 0u, 1u);
                    x0 = rot_buf;
                }
                float inv0 = 1.0f;
                j->tok_scales[j0] = hmx_compute_row_pow2_scale(x0, hs, &inv0);
                HVX_Vector v_inv0 = hvx_splat_f32(inv0);
                if (j1 >= j->mc) {
                    j->tok_scales[j1] = 1.0f;
                    for (uint32_t g = 0u; g < kt; g++) {
                        HVX_Vector a0 = hvx_load_unaligned(x0 + (size_t)g * 32u);
                        HVX_Vector q0 = Q6_Vqf32_vmpy_VsfVsf(a0, v_inv0);
                        dst[(size_t)g * 16u + p] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vz, q0));
                    }
                    continue;
                }
                float *buf0 = gu_out_vtcm + (size_t)j0 * hs;
                if (j->gu_rot_in > 1u) {
                    __builtin_memcpy(buf0, rot_buf, (size_t)hs * 4u);
                    x0 = buf0;
                }
                const float *x1 = j->mixed_in_b + (size_t)j->tok_idx[j1] * hs;
                if (j->gu_rot_in > 1u) {
                    fitq_fwht_transform_f32(x1, rot_buf, hs, j->gu_rot_in, j->gu_in_signs, 0u, 1u);
                    x1 = rot_buf;
                }
                float inv1 = 1.0f;
                j->tok_scales[j1] = hmx_compute_row_pow2_scale(x1, hs, &inv1);
                HVX_Vector v_inv1 = hvx_splat_f32(inv1);
                for (uint32_t g = 0u; g < kt; g++) {
                    HVX_Vector a0 = hvx_load_unaligned(x0 + (size_t)g * 32u);
                    HVX_Vector a1 = hvx_load_unaligned(x1 + (size_t)g * 32u);
                    HVX_Vector q0 = Q6_Vqf32_vmpy_VsfVsf(a0, v_inv0);
                    HVX_Vector q1 = Q6_Vqf32_vmpy_VsfVsf(a1, v_inv1);
                    dst[(size_t)g * 16u + p] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
                }
            }
        }
        return;
    }

    if (j->mode == 1u) {
        uint32_t inter = j->inter;
        uint32_t inter_v = inter >> 5;
        uint32_t gu_n = j->gu_n;
        for (uint32_t p = tid; p < 16u; p += nt) {
            uint32_t j0 = p * 2u;
            uint32_t j1 = j0 + 1u;
            float *r0 = NULL;
            float *r1 = NULL;
            if (j0 < j->mc) {
                float *g0 = gu_out_vtcm + (size_t)j0 * gu_n;
                if (j->gu_rot_out > 1u) {
                    fitq_fwht_transform_f32(g0, g0, inter, j->gu_rot_out, j->gu_out_signs, 0u, 0u);
                    fitq_fwht_transform_f32(g0 + inter, g0 + inter, inter, j->gu_rot_out, j->gu_out_signs, inter, 0u);
                }
                fitq_silu_mul_f32_hvx((HVX_Vector *)g0, (const HVX_Vector *)(g0 + inter), inter_v);
                if (j->dn_rot_in > 1u) {
                    fitq_fwht_transform_f32(g0, g0, inter, j->dn_rot_in, j->dn_in_signs, 0u, 1u);
                }
                r0 = g0;
            }
            if (j1 < j->mc) {
                float *g1 = gu_out_vtcm + (size_t)j1 * gu_n;
                if (j->gu_rot_out > 1u) {
                    fitq_fwht_transform_f32(g1, g1, inter, j->gu_rot_out, j->gu_out_signs, 0u, 0u);
                    fitq_fwht_transform_f32(g1 + inter, g1 + inter, inter, j->gu_rot_out, j->gu_out_signs, inter, 0u);
                }
                fitq_silu_mul_f32_hvx((HVX_Vector *)g1, (const HVX_Vector *)(g1 + inter), inter_v);
                if (j->dn_rot_in > 1u) {
                    fitq_fwht_transform_f32(g1, g1, inter, j->dn_rot_in, j->dn_in_signs, 0u, 1u);
                }
                r1 = g1;
            }
            hmx_fitq_moe_pack_f32_pair(act_vtcm, r0, r1, inter, j0, j->mc, p, j->tok_scales);
        }
        return;
    }

    if (j->mode == 2u) {
        uint32_t hs = j->hs;
        uint32_t top_k = j->top_k;
        for (uint32_t idx = tid; idx < j->mc; idx += nt) {
            uint32_t tok = (uint32_t)j->tok_idx[idx];
            uint32_t tk = (uint32_t)j->tok_k[idx];
            float *d_out = j->exp_out_b + ((size_t)tok * top_k + tk) * hs;
            fitq_fwht_transform_f32(d_out, d_out, hs, j->dn_rot_out, j->dn_out_signs, 0u, 0u);
        }
    }
}

static __attribute__((noinline)) void run_hmx_fitq_moe_expand_slice(uint32_t tid) {
    hmx_fitq_moe_job_t *j = &g_hmx_fitq_moe_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t code_id = j->code_id;
    uint32_t w_words = g_fitq_codes[code_id].words_per_tile;
    uint32_t nt_n = j->rows >> 4;
    uint32_t nt_k = j->cols >> 4;
    uint32_t kt = j->kt;
    uint32_t kt_stride = kt * 16u;
    uint32_t n_grps = j->n_grps;
    uint32_t total = n_grps * kt;
    HVX_Vector *q_kt_scr = (HVX_Vector *)(j->vtcm_base + HMX_FITQ_MOE_QKT_OFF + (size_t)tid * HMX_FITQ_MOE_QKT_STR);
    HVX_Vector *tail_scr = (HVX_Vector *)(j->vtcm_base + HMX_FITQ_MOE_TAIL_OFF + (size_t)tid * HMX_FITQ_MOE_TAIL_STR);
    HVX_Vector *wgt_vtcm = (HVX_Vector *)(j->vtcm_base + HMX_FITQ_MOE_WGT_OFF);

    for (uint32_t work = tid; work < total; work += nt) {
        uint32_t lg = work / kt;
        uint32_t g_k = work - lg * kt;
        uint32_t grp = j->grp0 + lg;
        uint32_t t0 = grp * 32u;
        uint32_t rem_tiles = (nt_n - t0 < 32u) ? (nt_n - t0) : 32u;
        uint32_t n_rb_g = (rem_tiles + 1u) >> 1;
        uint32_t kt0 = g_k * 2u;
        HVX_Vector *dst_g = wgt_vtcm + ((size_t)(lg * 16u) * kt + g_k) * 16u;

        if (rem_tiles == 32u) {
            const HVX_Vector *grp_st = (const HVX_Vector *)(j->streams + (size_t)t0 * nt_k * w_words);
            const HVX_Vector *st0 = grp_st + (size_t)kt0 * w_words;
            const HVX_Vector *st1 = grp_st + (size_t)(kt0 + 1u) * w_words;
            hmx_expand_fitq_grp512_k32(
                code_id, st0, st1, w_words,
                j->centre_x2, j->half_ws, n_rb_g, kt_stride, q_kt_scr, dst_g
            );
        } else {
            const uint32_t *tail_st = j->streams + (size_t)t0 * nt_k * w_words;
            for (uint32_t ch = 0u; ch < 2u; ch++) {
                const uint32_t *src_kt = tail_st + (size_t)(kt0 + ch) * w_words * rem_tiles;
                for (uint32_t w = 0u; w < w_words; w++) {
                    uint32_t *dw = (uint32_t *)&tail_scr[w];
                    __builtin_memcpy(dw, src_kt + (size_t)w * rem_tiles, (size_t)rem_tiles * sizeof(uint32_t));
                    __builtin_memset(dw + rem_tiles, 0, (size_t)(32u - rem_tiles) * sizeof(uint32_t));
                }
                fitq_decode_kt_u8(code_id, tail_scr, q_kt_scr);
                hmx_transpose_qkt_to_hmx_half(
                    q_kt_scr, j->centre_x2, j->half_ws, n_rb_g, kt_stride, ch * 8u, dst_g
                );
            }
        }
    }
}

static __attribute__((noinline)) void run_hmx_fitq_moe_unpack_slice(uint32_t tid) {
    hmx_fitq_moe_job_t *j = &g_hmx_fitq_moe_job;
    uint32_t nt = g_ctx.n_threads;
    const HVX_Vector *out_vtcm = (const HVX_Vector *)(j->vtcm_base + HMX_FITQ_MOE_OUT_OFF);
    float *gu_out_vtcm = (float *)(j->vtcm_base + HMX_FITQ_MOE_GU_OFF);
    const HVX_Vector v_one_hf = Q6_Vh_vsplat_R(0x3c00);
    uint32_t n_rb = j->n_rb;
    uint32_t mc = j->mc;
    uint32_t is_dn = j->is_dn;
    uint32_t gu_n = j->gu_n;
    uint32_t hs = j->hs;
    uint32_t top_k = j->top_k;

    for (uint32_t rb = tid; rb < n_rb; rb += nt) {
        uint32_t r0 = (j->rb_base + rb) * 32u;
        const float *srp = j->s_row + r0;
        HVX_Vector v_sr = ((((uintptr_t)srp) & 127u) == 0u) ? *(const HVX_Vector *)srp : hvx_load_unaligned(srp);
        const HVX_Vector *tv = out_vtcm + (size_t)rb * 16u;
        for (uint32_t p = 0u; p < 16u; p++) {
            uint32_t j0 = p * 2u;
            if (j0 >= mc) break;
            uint32_t j1 = j0 + 1u;
            HVX_VectorPair qf = Q6_Wqf32_vmpy_VhfVhf(tv[p], v_one_hf);
            HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(qf));
            HVX_Vector y0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0, hvx_splat_f32(j->tok_scales[j0])));
            y0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(y0, v_sr));
            if (is_dn && j->direct_accum) {
                float *d0 = j->shexp_out_b + (size_t)j->tok_idx[j0] * hs + r0;
                HVX_Vector dv0 = ((((uintptr_t)d0) & 127u) == 0u) ? *(const HVX_Vector *)d0 : hvx_load_unaligned(d0);
                dv0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(y0, hvx_splat_f32(j->tok_w[j0])), dv0));
                if ((((uintptr_t)d0) & 127u) == 0u) *(HVX_Vector *)d0 = dv0;
                else hvx_store_unaligned(d0, dv0);
            } else {
                float *d0 = is_dn
                    ? (j->exp_out_b + ((size_t)j->tok_idx[j0] * top_k + j->tok_k[j0]) * hs + r0)
                    : (gu_out_vtcm + (size_t)j0 * gu_n + r0);
                if ((((uintptr_t)d0) & 127u) == 0u) *(HVX_Vector *)d0 = y0;
                else hvx_store_unaligned(d0, y0);
            }
            if (j1 < mc) {
                HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(qf));
                HVX_Vector y1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1, hvx_splat_f32(j->tok_scales[j1])));
                y1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(y1, v_sr));
                if (is_dn && j->direct_accum) {
                    float *d1 = j->shexp_out_b + (size_t)j->tok_idx[j1] * hs + r0;
                    HVX_Vector dv1 = ((((uintptr_t)d1) & 127u) == 0u) ? *(const HVX_Vector *)d1 : hvx_load_unaligned(d1);
                    dv1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(y1, hvx_splat_f32(j->tok_w[j1])), dv1));
                    if ((((uintptr_t)d1) & 127u) == 0u) *(HVX_Vector *)d1 = dv1;
                    else hvx_store_unaligned(d1, dv1);
                } else {
                    float *d1 = is_dn
                        ? (j->exp_out_b + ((size_t)j->tok_idx[j1] * top_k + j->tok_k[j1]) * hs + r0)
                        : (gu_out_vtcm + (size_t)j1 * gu_n + r0);
                    if ((((uintptr_t)d1) & 127u) == 0u) *(HVX_Vector *)d1 = y1;
                    else hvx_store_unaligned(d1, y1);
                }
            }
        }
    }
}

static __attribute__((noinline)) void hmx_fitq_moe_run_mat(
    uint32_t code_id,
    uint32_t rows,
    uint32_t cols,
    const uint32_t *streams,
    const float *s_row,
    uint32_t unit_bits,
    uint32_t is_dn
) {
    hmx_fitq_moe_job_t *j = &g_hmx_fitq_moe_job;
    uint32_t kt = cols >> 5;
    uint32_t n_grp_tot = (rows + 511u) >> 9;
    uint32_t max_rb_wgt = (HMX_FITQ_MOE_WGT_MAX / HMX_TILE_BYTES) / kt;
    uint32_t grps_per_pass = max_rb_wgt >> 4;
    if (grps_per_pass == 0u) grps_per_pass = 1u;
    if (grps_per_pass > 4u) grps_per_pass = 4u;

    j->code_id = code_id;
    j->rows = rows;
    j->cols = cols;
    j->kt = kt;
    j->centre_x2 = g_fitq_centre_x2[code_id];
    j->half_ws = f32_to_f16_bits(0.5f * fitq_f32_from_bits(unit_bits));
    j->streams = streams;
    j->s_row = s_row;
    j->is_dn = is_dn;

    const uint8_t *bias_ptr = j->vtcm_base + HMX_FITQ_MOE_BIAS_OFF;
    const uint8_t *act_ptr = j->vtcm_base + HMX_FITQ_MOE_ACT_OFF;
    const uint8_t *wgt_base = j->vtcm_base + HMX_FITQ_MOE_WGT_OFF;
    uint8_t *out_base = j->vtcm_base + HMX_FITQ_MOE_OUT_OFF;

    for (uint32_t grp0 = 0u; grp0 < n_grp_tot; grp0 += grps_per_pass) {
        uint32_t n_grps = n_grp_tot - grp0;
        if (n_grps > grps_per_pass) n_grps = grps_per_pass;
        uint32_t rb_base = grp0 * 16u;
        uint32_t n_rb_tot = rows >> 5;
        uint32_t n_rb = n_rb_tot - rb_base;
        if (n_rb > n_grps * 16u) n_rb = n_grps * 16u;

        j->grp0 = grp0;
        j->n_grps = n_grps;
        j->rb_base = rb_base;
        j->n_rb = n_rb;

        g_ctx.job_kind = JOB_KIND_HMX_FITQ_MOE_EXPAND;
        dispatch_current_job();

        for (uint32_t rb = 0u; rb < n_rb; rb++) {
            const uint8_t *wgt_ptr = wgt_base + (size_t)rb * kt * HMX_TILE_BYTES;
            uint8_t *out_ptr = out_base + (size_t)rb * HMX_TILE_BYTES;
            hmx_f16_mul_tiles(act_ptr, wgt_ptr, kt, bias_ptr, out_ptr);
        }
        if (n_rb > 0u) {
            hmx_wait_tile(out_base + (size_t)(n_rb - 1u) * HMX_TILE_BYTES);
        }

        g_ctx.job_kind = JOB_KIND_HMX_FITQ_MOE_UNPACK;
        dispatch_current_job();
    }
}

static inline int hmx_fitq_moe_eligible(
    const uint8_t *rec,
    uint32_t hs,
    uint32_t inter
) {
    if (!rec) return 0;
    const fitq_expert_hdr_t *hdr = (const fitq_expert_hdr_t *)rec;
    if (hdr->magic != FITQ_EXPERT_MAGIC) return 0;
    if (hdr->hs != hs || hdr->inter != inter) return 0;
    if (hdr->gu_code_id > 14u || hdr->dn_code_id > 14u) return 0;
    if ((hs & 127u) != 0u || (inter & 127u) != 0u) return 0;
    if (hs == 0u || hs > HMX_FITQ_MOE_MAX_K || inter == 0u || inter > HMX_FITQ_MOE_MAX_K) return 0;
    uint32_t gu_n = 2u * inter;
    if ((gu_n & 31u) != 0u || (hs & 31u) != 0u) return 0;
    const uint32_t *words = (const uint32_t *)rec;
    const uint32_t *gu_st = words + hdr->gu_streams_off_w;
    const float *gu_sr = (const float *)(words + hdr->gu_srow_off_w);
    const uint32_t *dn_st = words + hdr->dn_streams_off_w;
    const float *dn_sr = (const float *)(words + hdr->dn_srow_off_w);
    if ((((uintptr_t)gu_st | (uintptr_t)gu_sr | (uintptr_t)dn_st | (uintptr_t)dn_sr) & 127u) != 0u) {
        return 0;
    }
    return 1;
}

static __attribute__((noinline)) void fitq_run_expert_blob_hmx(
    const uint8_t *rec,
    uint32_t valid,
    const uint16_t *tok_idx_all,
    const uint8_t *tok_k_all,
    const float *tok_w_all,
    uint32_t top_k,
    uint32_t hs,
    uint32_t inter,
    uint32_t shared_gu,
    const uint8_t *a8_table,
    const float *mixed_in_b,
    float *exp_out_b,
    float *shexp_out_b
) {
    const fitq_expert_hdr_t *hdr = (const fitq_expert_hdr_t *)rec;
    const uint32_t *words = (const uint32_t *)rec;
    uint32_t gu_n = 2u * inter;
    hmx_fitq_moe_job_t *j = &g_hmx_fitq_moe_job;
    j->hs = hs;
    j->inter = inter;
    j->gu_n = gu_n;
    j->top_k = top_k;
    j->shared_gu = shared_gu && (a8_table != NULL);
    j->a8_stride = (uint32_t)fitq_a8_tok_stride(hs);
    j->q_b = (hs + 127u) & ~127u;
    j->gu_rot_in = hdr->gu_rot_in;
    j->gu_rot_out = hdr->gu_rot_out;
    j->dn_rot_in = hdr->dn_rot_in;
    j->dn_rot_out = hdr->dn_rot_out;
    j->direct_accum = (exp_out_b == NULL) ? 1u : 0u;
    j->a8_table = a8_table;
    j->mixed_in_b = mixed_in_b;
    j->gu_in_signs = (hdr->gu_rot_in > 1u) ? (words + hdr->gu_in_signs_off_w) : NULL;
    j->gu_out_signs = (hdr->gu_rot_out > 1u) ? (words + hdr->gu_out_signs_off_w) : NULL;
    j->dn_in_signs = (hdr->dn_rot_in > 1u) ? (words + hdr->dn_in_signs_off_w) : NULL;
    j->dn_out_signs = (hdr->dn_rot_out > 1u) ? (words + hdr->dn_out_signs_off_w) : NULL;
    j->exp_out_b = exp_out_b;
    j->shexp_out_b = shexp_out_b;
    j->vtcm_base = (uint8_t *)g_hmx.vtcm_base;

    const uint32_t *gu_st = words + hdr->gu_streams_off_w;
    const float *gu_sr = (const float *)(words + hdr->gu_srow_off_w);
    const uint32_t *dn_st = words + hdr->dn_streams_off_w;
    const float *dn_sr = (const float *)(words + hdr->dn_srow_off_w);

    for (uint32_t j0 = 0u; j0 < valid; j0 += HMX_FITQ_MOE_MAX_M) {
        uint32_t mc = valid - j0;
        if (mc > HMX_FITQ_MOE_MAX_M) mc = HMX_FITQ_MOE_MAX_M;
        j->mc = mc;
        for (uint32_t k = 0u; k < mc; k++) {
            j->tok_idx[k] = tok_idx_all[j0 + k];
            j->tok_k[k] = tok_k_all[j0 + k];
            j->tok_w[k] = tok_w_all ? tok_w_all[j0 + k] : 0.0f;
        }

        j->mode = 0u;
        g_ctx.job_kind = JOB_KIND_HMX_FITQ_MOE_PACK;
        dispatch_current_job();

        hmx_fitq_moe_run_mat(hdr->gu_code_id, gu_n, hs, gu_st, gu_sr, hdr->gu_unit_bits, 0u);

        j->mode = 1u;
        g_ctx.job_kind = JOB_KIND_HMX_FITQ_MOE_PACK;
        dispatch_current_job();

        hmx_fitq_moe_run_mat(hdr->dn_code_id, hs, inter, dn_st, dn_sr, hdr->dn_unit_bits, 1u);

        if (!j->direct_accum && hdr->dn_rot_out > 1u) {
            j->mode = 2u;
            g_ctx.job_kind = JOB_KIND_HMX_FITQ_MOE_PACK;
            dispatch_current_job();
        }
    }
}

static inline int hmx_fitq_moe_ready(void) {
    return (__atomic_load_n(&g_hmx.ok, __ATOMIC_ACQUIRE) != 0u)
        && (g_hmx.vtcm_base != NULL)
        && (g_hmx.vtcm_bytes >= HMX_FITQ_MOE_VTCM_REQ);
}
#else
static __attribute__((noinline)) void run_hmx_fitq_moe_pack_slice(uint32_t tid) { (void)tid; }
static __attribute__((noinline)) void run_hmx_fitq_moe_expand_slice(uint32_t tid) { (void)tid; }
static __attribute__((noinline)) void run_hmx_fitq_moe_unpack_slice(uint32_t tid) { (void)tid; }
#endif

#endif
#endif
