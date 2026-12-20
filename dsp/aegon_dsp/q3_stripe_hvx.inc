// ============================================================================
// Pure-HVX 2-Way Striped Q3_G32 Matrix-Multiply Kernels (B = 1..32)
// ============================================================================
//
// Weight layout (0 extra bytes vs plain Q3_G32; scales untouched):
//   For cols >= 512, cols % 512 == 0:
//     n_g16   = cols / 512      (number of 16-group = 512-weight blocks per row)
//     n_blk32 = n_g16 / 2       (number of 32-group = 1024-weight blocks per row)
//     has_t16 = n_g16 & 1       (optional trailing 16-group = 512-weight tail)
//
//   Each 32-group block (256 B lo2 = 64 u32, 128 B hi1 = 64 u16):
//     Plain Q3_G32 stores 2 consecutive 16-group blocks (g = 0..31, word w in {0,1}):
//       src_lo2_u32[g * 2 + w],  src_hi1_u16[g * 2 + w]
//     Striped Q3_G32 transposes word-index to outer dimension:
//       dst_lo2_u32[w * 32 + g] = src_lo2_u32[g * 2 + w]   (vec 0 = w0, vec 1 = w1)
//       dst_hi1_u16[w * 32 + g] = src_hi1_u16[g * 2 + w]   (lo half = w0, hi half = w1)
//     So hvx_q3_unpack_hi1(H_striped, v_0f) yields .lo = hb for lo2[0] and
//     .hi = hb for lo2[1] with zero extra shuffles.
//
//   Optional 16-group tail (128 B lo2 = 32 u32, 64 B hi1 = 32 u16):
//     dst_lo2_u32[w * 16 + g] = src_lo2_u32[g * 2 + w]     (g in 0..15, w in 0..1)
//     dst_hi1_u16[w * 16 + g] = src_hi1_u16[g * 2 + w]     (g in 0..15, w in 0..1)
//     Across any 2 consecutive rows (r0, r1), hi1 is an exact integer number of
//     128B vectors (5 for cols=2560, 3 for cols=1536) and hvx_q3_unpack_hi1
//     splits them with zero valign.
//
// Activation layout (in-place in xb_q3_vtcm, same byte stride XB_Q3_STRIDE_BYTES):
//   Each 32-group block (8 vecs): 4 quarters of w0 (g=0..31), then 4 quarters of w1.
//   Optional 16-group tail (4 vecs): 4 quarters of [w0(g=0..15) | w1(g=0..15)].
//
// Stack discipline:
//   All 32-row accumulator/scale/activation buffers live in caller-provided
//   128B-aligned static per-thread `q3st_thr_scratch_t` so the deepest worker
//   stack stays well below 4 KB.
// ============================================================================

#ifndef AEGON_Q3_STRIPE_HVX_INC
#define AEGON_Q3_STRIPE_HVX_INC

#include <stdint.h>
#include <stddef.h>

#ifdef __hexagon__
#define Q3ST_NO_UNROLL _Pragma("clang loop unroll(disable)")
#define Q3ST_BARRIER_PTR2(a, b) __asm__ volatile("" : "+r"(a), "+r"(b))
#define Q3ST_BARRIER_PTR3(a, b, c) __asm__ volatile("" : "+r"(a), "+r"(b), "+r"(c))
#define Q3ST_BARRIER_PTR4(a, b, c, d) __asm__ volatile("" : "+r"(a), "+r"(b), "+r"(c), "+r"(d))
#else
#define Q3ST_NO_UNROLL
#define Q3ST_BARRIER_PTR2(a, b) do { (void)(a); (void)(b); } while (0)
#define Q3ST_BARRIER_PTR3(a, b, c) do { (void)(a); (void)(b); (void)(c); } while (0)
#define Q3ST_BARRIER_PTR4(a, b, c, d) do { (void)(a); (void)(b); (void)(c); (void)(d); } while (0)
#endif

// ============================================================================
// 1. Scalar Load-Time Weight Rearrangement (In-Place Safe, Scales Untouched)
// ============================================================================

static inline void q3_stripe_rearrange_row(
    uint8_t *dst_lo2, uint8_t *dst_hi1,
    const uint8_t *src_lo2, const uint8_t *src_hi1,
    uint32_t cols
) {
    uint32_t n_g16   = cols >> 9;
    uint32_t n_blk32 = n_g16 >> 1;
    uint32_t has_t16 = n_g16 & 1u;

    uint32_t tmp_lo2[64];
    uint16_t tmp_hi1[64];

    for (uint32_t b = 0u; b < n_blk32; b++) {
        const uint8_t *s_lo = src_lo2 + (size_t)b * 256u;
        const uint8_t *s_hi = src_hi1 + (size_t)b * 128u;
        uint32_t in_lo[64];
        uint16_t in_hi[64];
        __builtin_memcpy(in_lo, s_lo, 256u);
        __builtin_memcpy(in_hi, s_hi, 128u);
        for (uint32_t g = 0u; g < 32u; g++) {
            tmp_lo2[0u  + g] = in_lo[g * 2u + 0u];
            tmp_lo2[32u + g] = in_lo[g * 2u + 1u];
            tmp_hi1[0u  + g] = in_hi[g * 2u + 0u];
            tmp_hi1[32u + g] = in_hi[g * 2u + 1u];
        }
        __builtin_memcpy(dst_lo2 + (size_t)b * 256u, tmp_lo2, 256u);
        __builtin_memcpy(dst_hi1 + (size_t)b * 128u, tmp_hi1, 128u);
    }

    if (has_t16) {
        const uint8_t *s_lo = src_lo2 + (size_t)n_blk32 * 256u;
        const uint8_t *s_hi = src_hi1 + (size_t)n_blk32 * 128u;
        uint32_t in_lo[32];
        uint16_t in_hi[32];
        __builtin_memcpy(in_lo, s_lo, 128u);
        __builtin_memcpy(in_hi, s_hi, 64u);
        for (uint32_t g = 0u; g < 16u; g++) {
            tmp_lo2[0u  + g] = in_lo[g * 2u + 0u];
            tmp_lo2[16u + g] = in_lo[g * 2u + 1u];
            tmp_hi1[0u  + g] = in_hi[g * 2u + 0u];
            tmp_hi1[16u + g] = in_hi[g * 2u + 1u];
        }
        __builtin_memcpy(dst_lo2 + (size_t)n_blk32 * 256u, tmp_lo2, 128u);
        __builtin_memcpy(dst_hi1 + (size_t)n_blk32 * 128u, tmp_hi1, 64u);
    }
}

static inline void q3_stripe_rearrange_weights(
    uint8_t *dst_lo2, uint8_t *dst_hi1,
    const uint8_t *src_lo2, const uint8_t *src_hi1,
    uint32_t rows, uint32_t cols
) {
    size_t lo2_stride = (size_t)(cols >> 2);
    size_t hi1_stride = (size_t)(cols >> 3);
    for (uint32_t r = 0u; r < rows; r++) {
        q3_stripe_rearrange_row(
            dst_lo2 + (size_t)r * lo2_stride,
            dst_hi1 + (size_t)r * hi1_stride,
            src_lo2 + (size_t)r * lo2_stride,
            src_hi1 + (size_t)r * hi1_stride,
            cols
        );
    }
}

// ============================================================================
// 2. HVX Activation Transpose Helpers (Plain g16 -> Striped blk32 / tail16)
// ============================================================================

static __attribute__((always_inline)) inline void q3st_transpose_blk32(
    const HVX_Vector *src_g16_a, const HVX_Vector *src_g16_b, HVX_Vector *dst_8
) {
    for (uint32_t q = 0u; q < 4u; q++) {
        HVX_VectorPair p = Q6_W_vdeal_VVR(src_g16_b[q], src_g16_a[q], -4);
        dst_8[0u + q] = Q6_V_lo_W(p);
        dst_8[4u + q] = Q6_V_hi_W(p);
    }
}

static __attribute__((always_inline)) inline void q3st_transpose_tail16(
    const HVX_Vector *src_g16, HVX_Vector *dst_4
) {
    for (uint32_t q = 0u; q < 4u; q++) {
        HVX_VectorPair p = Q6_W_vdeal_VVR(src_g16[q], src_g16[q], -4);
        dst_4[q] = Q6_V_valign_VVR(Q6_V_hi_W(p), Q6_V_lo_W(p), 64);
    }
}

static inline void q3st_transpose_token_from_q3(
    const uint8_t *src_q3, uint8_t *dst_st, uint32_t cols
) {
    uint32_t n_g16   = cols >> 9;
    uint32_t n_blk32 = n_g16 >> 1;
    const HVX_Vector *sv = (const HVX_Vector *)src_q3;
    HVX_Vector *dv = (HVX_Vector *)dst_st;
    for (uint32_t b = 0u; b < n_blk32; b++) {
        q3st_transpose_blk32(sv + b * 8u, sv + b * 8u + 4u, dv + b * 8u);
    }
    if (n_g16 & 1u) {
        q3st_transpose_tail16(sv + n_blk32 * 8u, dv + n_blk32 * 8u);
    }
}

// ============================================================================
// 3. Shared HVX Folding & Safe Tail-Load Helpers
// ============================================================================

static __attribute__((always_inline)) inline HVX_Vector q3st_fold32(HVX_Vector s0, HVX_Vector s1) {
    HVX_VectorPair p = Q6_W_vdeal_VVR(s1, s0, -32);
    return Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
}
static __attribute__((always_inline)) inline HVX_Vector q3st_fold16(HVX_Vector q0, HVX_Vector q1) {
    HVX_VectorPair p = Q6_W_vdeal_VVR(q1, q0, -16);
    return Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
}
static __attribute__((always_inline)) inline HVX_Vector q3st_fold8(HVX_Vector o0, HVX_Vector o1) {
    HVX_VectorPair p = Q6_W_vdeal_VVR(o1, o0, -8);
    return Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
}
static __attribute__((always_inline)) inline HVX_Vector q3st_fold4_sf(HVX_Vector h0, HVX_Vector h1) {
    HVX_VectorPair p = Q6_W_vdeal_VVR(h1, h0, -4);
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
}

static __attribute__((always_inline)) inline HVX_Vector q3st_half_fold2(
    HVX_Vector d0, HVX_Vector d1, HVX_Vector w_sc_01, HVX_Vector x_sc_rep2, HVX_Vector v_zero
) {
    HVX_VectorPair eo = Q6_W_vdeal_VVR(d1, d0, -4);
    HVX_VectorPair sc_p = Q6_Wqf32_vmpy_VhfVhf(w_sc_01, x_sc_rep2);
    HVX_Vector pe = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_p)));
    HVX_Vector po = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_p)));
    return Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(v_zero, pe), po);
}

static __attribute__((always_inline)) inline HVX_Vector q3st_merge_hi_fold(
    HVX_Vector q0, HVX_Vector q1, HVX_Vector ah0, HVX_Vector ah1, HVX_Vector v_zero
) {
    HVX_VectorPair q_hi = Q6_W_vdeal_VVR(ah1, ah0, -32);
    HVX_Vector q2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q_hi), v_zero), v_zero);
    HVX_Vector q3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(q_hi), v_zero), v_zero);
    return Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(q0, q2), Q6_Vqf32_vadd_Vqf32Vqf32(q1, q3));
}

static __attribute__((always_inline)) inline void q3st_reduce2_store(
    HVX_Vector s, float *out, uint32_t count
) {
    HVX_Vector q = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 32));
    HVX_Vector o = Q6_Vqf32_vadd_Vqf32Vqf32(q, Q6_V_vror_VR(q, 16));
    HVX_Vector h = Q6_Vqf32_vadd_Vqf32Vqf32(o, Q6_V_vror_VR(o, 8));
    HVX_Vector f = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(h, Q6_V_vror_VR(h, 4)));
    union { int32_t i; float f; } u0;
    u0.i = Q6_R_vextract_VR(f, 0);
    out[0] = u0.f;
    if (count > 1u) {
        union { int32_t i; float f; } u1;
        u1.i = Q6_R_vextract_VR(f, 64);
        out[1] = u1.f;
    }
}

static __attribute__((always_inline)) inline HVX_Vector q3st_load_partial_safe(
    const void *ptr, uint32_t n_bytes
) {
    uint64_t tmp[16] __attribute__((aligned(128)));
    *(HVX_Vector *)tmp = Q6_V_vzero();
    __builtin_memcpy(tmp, ptr, n_bytes);
    return *(const HVX_Vector *)tmp;
}

#define Q3ST_SUB2X(d, xs) Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw((d), (d)), (xs))

// ============================================================================
// 4. Per-Thread Static Scratch Struct (128B aligned, keeps worker stack < 4 KB)
// ============================================================================

typedef struct __attribute__((aligned(128))) {
    HVX_Vector sb_meta[16];     // [0..3]: x_sum_lo, [4..7]: x_sc_lo, [8..11]: x_sum_hi, [12..15]: x_sc_hi
    HVX_Vector xt_tail[16];     // [0..15]: 4 quarters x 4 tokens (q0[t0..3], q1[t0..3], q2[t0..3], q3[t0..3])
    HVX_Vector tail_meta[6];    // [0..3]: x_sum_t_dup2[0..3], [4]: x_sc_t01, [5]: x_sc_t23
    const HVX_Vector *xt_p8[4]; // xt[t] + 8 ([-8..+7] covers j=0..3 x 4 quarters = 16 vecs)
} q3st_act4_t;

typedef struct __attribute__((aligned(128))) {
    HVX_Vector sb_meta[8];      // [0..1]: x_sum_lo, [2..3]: x_sc_lo, [4..5]: x_sum_hi, [6..7]: x_sc_hi
    HVX_Vector xt_tail[8];      // [0..7]: 4 quarters x 2 tokens (q0[t0..1], q1[t0..1], q2[t0..1], q3[t0..1])
    HVX_Vector tail_meta[3];    // [0..1]: x_sum_t_dup2[0..1], [2]: x_sc_t01
    const HVX_Vector *xt_p8[2]; // xt[t] + 8
} q3st_act2_t;

typedef struct __attribute__((aligned(128))) {
    HVX_Vector sb_meta[4];      // [0]: x_sum_lo, [1]: x_sc_lo, [2]: x_sum_hi, [3]: x_sc_hi
    HVX_Vector xt_tail[4];      // [0..3]: 4 quarters of tail16
    HVX_Vector tail_meta[2];    // [0]: x_sum_t_dup2, [1]: x_sc_t_dup4
    const HVX_Vector *xt_p8;    // xt + 8
} q3st_act1_t;

typedef struct __attribute__((aligned(128))) {
    HVX_Vector s_buf[4][16];    // 8 KB
    HVX_Vector wsa[48];         // 6 KB
    union {
        q3st_act4_t a4;
        q3st_act2_t a2;
        q3st_act1_t a1;
    } act;                      // ~5 KB
} q3st_thr_scratch_t;

// ============================================================================
// 5. Core Q3 3-Bit Unpack + Dot Macros (2x4, 2x2, 4x1)
// ============================================================================

#define Q3ST_DOT24_Q01_FIRST(P0, HB0, P1, HB1, XOFF) do { \
    HVX_Vector _h0_1 = Q6_Vb_vadd_VbVb((HB0), (HB0)); \
    HVX_Vector _h1_1 = Q6_Vb_vadd_VbVb((HB1), (HB1)); \
    HVX_Vector _w0 = Q6_V_vor_VV(Q6_V_vand_VV((P0), v_03), Q6_V_vand_VV(Q6_Vb_vadd_VbVb(_h0_1, _h0_1), v_04)); \
    HVX_Vector _w1 = Q6_V_vor_VV(Q6_V_vand_VV((P1), v_03), Q6_V_vand_VV(Q6_Vb_vadd_VbVb(_h1_1, _h1_1), v_04)); \
    HVX_Vector _x; \
    _x = xt0[(XOFF)+0]; d00 = Q6_Vw_vrmpy_VubVb(_w0, _x); d10 = Q6_Vw_vrmpy_VubVb(_w1, _x); \
    _x = xt1[(XOFF)+0]; d01 = Q6_Vw_vrmpy_VubVb(_w0, _x); d11 = Q6_Vw_vrmpy_VubVb(_w1, _x); \
    _x = xt2[(XOFF)+0]; d02 = Q6_Vw_vrmpy_VubVb(_w0, _x); d12 = Q6_Vw_vrmpy_VubVb(_w1, _x); \
    _x = xt3[(XOFF)+0]; d03 = Q6_Vw_vrmpy_VubVb(_w0, _x); d13 = Q6_Vw_vrmpy_VubVb(_w1, _x); \
    _w0 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR((P0), 2), v_03), Q6_V_vand_VV(_h0_1, v_04)); \
    _w1 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR((P1), 2), v_03), Q6_V_vand_VV(_h1_1, v_04)); \
    _x = xt0[(XOFF)+1]; d00 = Q6_Vw_vrmpyacc_VwVubVb(d00, _w0, _x); d10 = Q6_Vw_vrmpyacc_VwVubVb(d10, _w1, _x); \
    _x = xt1[(XOFF)+1]; d01 = Q6_Vw_vrmpyacc_VwVubVb(d01, _w0, _x); d11 = Q6_Vw_vrmpyacc_VwVubVb(d11, _w1, _x); \
    _x = xt2[(XOFF)+1]; d02 = Q6_Vw_vrmpyacc_VwVubVb(d02, _w0, _x); d12 = Q6_Vw_vrmpyacc_VwVubVb(d12, _w1, _x); \
    _x = xt3[(XOFF)+1]; d03 = Q6_Vw_vrmpyacc_VwVubVb(d03, _w0, _x); d13 = Q6_Vw_vrmpyacc_VwVubVb(d13, _w1, _x); \
} while (0)

#define Q3ST_DOT24_Q01_ACC(P0, HB0, P1, HB1, XOFF) do { \
    HVX_Vector _h0_1 = Q6_Vb_vadd_VbVb((HB0), (HB0)); \
    HVX_Vector _h1_1 = Q6_Vb_vadd_VbVb((HB1), (HB1)); \
    HVX_Vector _w0 = Q6_V_vor_VV(Q6_V_vand_VV((P0), v_03), Q6_V_vand_VV(Q6_Vb_vadd_VbVb(_h0_1, _h0_1), v_04)); \
    HVX_Vector _w1 = Q6_V_vor_VV(Q6_V_vand_VV((P1), v_03), Q6_V_vand_VV(Q6_Vb_vadd_VbVb(_h1_1, _h1_1), v_04)); \
    HVX_Vector _x; \
    _x = xt0[(XOFF)+0]; d00 = Q6_Vw_vrmpyacc_VwVubVb(d00, _w0, _x); d10 = Q6_Vw_vrmpyacc_VwVubVb(d10, _w1, _x); \
    _x = xt1[(XOFF)+0]; d01 = Q6_Vw_vrmpyacc_VwVubVb(d01, _w0, _x); d11 = Q6_Vw_vrmpyacc_VwVubVb(d11, _w1, _x); \
    _x = xt2[(XOFF)+0]; d02 = Q6_Vw_vrmpyacc_VwVubVb(d02, _w0, _x); d12 = Q6_Vw_vrmpyacc_VwVubVb(d12, _w1, _x); \
    _x = xt3[(XOFF)+0]; d03 = Q6_Vw_vrmpyacc_VwVubVb(d03, _w0, _x); d13 = Q6_Vw_vrmpyacc_VwVubVb(d13, _w1, _x); \
    _w0 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR((P0), 2), v_03), Q6_V_vand_VV(_h0_1, v_04)); \
    _w1 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR((P1), 2), v_03), Q6_V_vand_VV(_h1_1, v_04)); \
    _x = xt0[(XOFF)+1]; d00 = Q6_Vw_vrmpyacc_VwVubVb(d00, _w0, _x); d10 = Q6_Vw_vrmpyacc_VwVubVb(d10, _w1, _x); \
    _x = xt1[(XOFF)+1]; d01 = Q6_Vw_vrmpyacc_VwVubVb(d01, _w0, _x); d11 = Q6_Vw_vrmpyacc_VwVubVb(d11, _w1, _x); \
    _x = xt2[(XOFF)+1]; d02 = Q6_Vw_vrmpyacc_VwVubVb(d02, _w0, _x); d12 = Q6_Vw_vrmpyacc_VwVubVb(d12, _w1, _x); \
    _x = xt3[(XOFF)+1]; d03 = Q6_Vw_vrmpyacc_VwVubVb(d03, _w0, _x); d13 = Q6_Vw_vrmpyacc_VwVubVb(d13, _w1, _x); \
} while (0)

#define Q3ST_DOT24_Q23_ACC(P0, HB0, P1, HB1, XOFF) do { \
    HVX_Vector _w0 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR((P0), 4), v_03), Q6_V_vand_VV((HB0), v_04)); \
    HVX_Vector _w1 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR((P1), 4), v_03), Q6_V_vand_VV((HB1), v_04)); \
    HVX_Vector _x; \
    _x = xt0[(XOFF)+2]; d00 = Q6_Vw_vrmpyacc_VwVubVb(d00, _w0, _x); d10 = Q6_Vw_vrmpyacc_VwVubVb(d10, _w1, _x); \
    _x = xt1[(XOFF)+2]; d01 = Q6_Vw_vrmpyacc_VwVubVb(d01, _w0, _x); d11 = Q6_Vw_vrmpyacc_VwVubVb(d11, _w1, _x); \
    _x = xt2[(XOFF)+2]; d02 = Q6_Vw_vrmpyacc_VwVubVb(d02, _w0, _x); d12 = Q6_Vw_vrmpyacc_VwVubVb(d12, _w1, _x); \
    _x = xt3[(XOFF)+2]; d03 = Q6_Vw_vrmpyacc_VwVubVb(d03, _w0, _x); d13 = Q6_Vw_vrmpyacc_VwVubVb(d13, _w1, _x); \
    _w0 = Q6_V_vor_VV(Q6_Vub_vlsr_VubR((P0), 6), Q6_V_vand_VV(Q6_Vub_vavg_VubVub((HB0), v_zero), v_04)); \
    _w1 = Q6_V_vor_VV(Q6_Vub_vlsr_VubR((P1), 6), Q6_V_vand_VV(Q6_Vub_vavg_VubVub((HB1), v_zero), v_04)); \
    _x = xt0[(XOFF)+3]; d00 = Q6_Vw_vrmpyacc_VwVubVb(d00, _w0, _x); d10 = Q6_Vw_vrmpyacc_VwVubVb(d10, _w1, _x); \
    _x = xt1[(XOFF)+3]; d01 = Q6_Vw_vrmpyacc_VwVubVb(d01, _w0, _x); d11 = Q6_Vw_vrmpyacc_VwVubVb(d11, _w1, _x); \
    _x = xt2[(XOFF)+3]; d02 = Q6_Vw_vrmpyacc_VwVubVb(d02, _w0, _x); d12 = Q6_Vw_vrmpyacc_VwVubVb(d12, _w1, _x); \
    _x = xt3[(XOFF)+3]; d03 = Q6_Vw_vrmpyacc_VwVubVb(d03, _w0, _x); d13 = Q6_Vw_vrmpyacc_VwVubVb(d13, _w1, _x); \
} while (0)

#define Q3ST_DOTT24_Q01_FIRST(P0, HB0, P1, HB1) do { \
    HVX_Vector _h0_1 = Q6_Vb_vadd_VbVb((HB0), (HB0)); \
    HVX_Vector _h1_1 = Q6_Vb_vadd_VbVb((HB1), (HB1)); \
    HVX_Vector _w0 = Q6_V_vor_VV(Q6_V_vand_VV((P0), v_03), Q6_V_vand_VV(Q6_Vb_vadd_VbVb(_h0_1, _h0_1), v_04)); \
    HVX_Vector _w1 = Q6_V_vor_VV(Q6_V_vand_VV((P1), v_03), Q6_V_vand_VV(Q6_Vb_vadd_VbVb(_h1_1, _h1_1), v_04)); \
    HVX_Vector _x; \
    _x = xtt[-8]; d00 = Q6_Vw_vrmpy_VubVb(_w0, _x); d10 = Q6_Vw_vrmpy_VubVb(_w1, _x); \
    _x = xtt[-7]; d01 = Q6_Vw_vrmpy_VubVb(_w0, _x); d11 = Q6_Vw_vrmpy_VubVb(_w1, _x); \
    _x = xtt[-6]; d02 = Q6_Vw_vrmpy_VubVb(_w0, _x); d12 = Q6_Vw_vrmpy_VubVb(_w1, _x); \
    _x = xtt[-5]; d03 = Q6_Vw_vrmpy_VubVb(_w0, _x); d13 = Q6_Vw_vrmpy_VubVb(_w1, _x); \
    _w0 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR((P0), 2), v_03), Q6_V_vand_VV(_h0_1, v_04)); \
    _w1 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR((P1), 2), v_03), Q6_V_vand_VV(_h1_1, v_04)); \
    _x = xtt[-4]; d00 = Q6_Vw_vrmpyacc_VwVubVb(d00, _w0, _x); d10 = Q6_Vw_vrmpyacc_VwVubVb(d10, _w1, _x); \
    _x = xtt[-3]; d01 = Q6_Vw_vrmpyacc_VwVubVb(d01, _w0, _x); d11 = Q6_Vw_vrmpyacc_VwVubVb(d11, _w1, _x); \
    _x = xtt[-2]; d02 = Q6_Vw_vrmpyacc_VwVubVb(d02, _w0, _x); d12 = Q6_Vw_vrmpyacc_VwVubVb(d12, _w1, _x); \
    _x = xtt[-1]; d03 = Q6_Vw_vrmpyacc_VwVubVb(d03, _w0, _x); d13 = Q6_Vw_vrmpyacc_VwVubVb(d13, _w1, _x); \
} while (0)

#define Q3ST_DOTT24_Q23_ACC(P0, HB0, P1, HB1) do { \
    HVX_Vector _w0 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR((P0), 4), v_03), Q6_V_vand_VV((HB0), v_04)); \
    HVX_Vector _w1 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR((P1), 4), v_03), Q6_V_vand_VV((HB1), v_04)); \
    HVX_Vector _x; \
    _x = xtt[0]; d00 = Q6_Vw_vrmpyacc_VwVubVb(d00, _w0, _x); d10 = Q6_Vw_vrmpyacc_VwVubVb(d10, _w1, _x); \
    _x = xtt[1]; d01 = Q6_Vw_vrmpyacc_VwVubVb(d01, _w0, _x); d11 = Q6_Vw_vrmpyacc_VwVubVb(d11, _w1, _x); \
    _x = xtt[2]; d02 = Q6_Vw_vrmpyacc_VwVubVb(d02, _w0, _x); d12 = Q6_Vw_vrmpyacc_VwVubVb(d12, _w1, _x); \
    _x = xtt[3]; d03 = Q6_Vw_vrmpyacc_VwVubVb(d03, _w0, _x); d13 = Q6_Vw_vrmpyacc_VwVubVb(d13, _w1, _x); \
    _w0 = Q6_V_vor_VV(Q6_Vub_vlsr_VubR((P0), 6), Q6_V_vand_VV(Q6_Vub_vavg_VubVub((HB0), v_zero), v_04)); \
    _w1 = Q6_V_vor_VV(Q6_Vub_vlsr_VubR((P1), 6), Q6_V_vand_VV(Q6_Vub_vavg_VubVub((HB1), v_zero), v_04)); \
    _x = xtt[4]; d00 = Q6_Vw_vrmpyacc_VwVubVb(d00, _w0, _x); d10 = Q6_Vw_vrmpyacc_VwVubVb(d10, _w1, _x); \
    _x = xtt[5]; d01 = Q6_Vw_vrmpyacc_VwVubVb(d01, _w0, _x); d11 = Q6_Vw_vrmpyacc_VwVubVb(d11, _w1, _x); \
    _x = xtt[6]; d02 = Q6_Vw_vrmpyacc_VwVubVb(d02, _w0, _x); d12 = Q6_Vw_vrmpyacc_VwVubVb(d12, _w1, _x); \
    _x = xtt[7]; d03 = Q6_Vw_vrmpyacc_VwVubVb(d03, _w0, _x); d13 = Q6_Vw_vrmpyacc_VwVubVb(d13, _w1, _x); \
} while (0)

#define Q3ST_DOT22_FIRST(P0, HB0, P1, HB1, XOFF) do { \
    HVX_Vector _h0_1 = Q6_Vb_vadd_VbVb((HB0), (HB0)); \
    HVX_Vector _h1_1 = Q6_Vb_vadd_VbVb((HB1), (HB1)); \
    HVX_Vector _w0 = Q6_V_vor_VV(Q6_V_vand_VV((P0), v_03), Q6_V_vand_VV(Q6_Vb_vadd_VbVb(_h0_1, _h0_1), v_04)); \
    HVX_Vector _w1 = Q6_V_vor_VV(Q6_V_vand_VV((P1), v_03), Q6_V_vand_VV(Q6_Vb_vadd_VbVb(_h1_1, _h1_1), v_04)); \
    HVX_Vector _x; \
    _x = xt0[(XOFF)+0]; d00 = Q6_Vw_vrmpy_VubVb(_w0, _x); d10 = Q6_Vw_vrmpy_VubVb(_w1, _x); \
    _x = xt1[(XOFF)+0]; d01 = Q6_Vw_vrmpy_VubVb(_w0, _x); d11 = Q6_Vw_vrmpy_VubVb(_w1, _x); \
    _w0 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR((P0), 2), v_03), Q6_V_vand_VV(_h0_1, v_04)); \
    _w1 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR((P1), 2), v_03), Q6_V_vand_VV(_h1_1, v_04)); \
    _x = xt0[(XOFF)+1]; d00 = Q6_Vw_vrmpyacc_VwVubVb(d00, _w0, _x); d10 = Q6_Vw_vrmpyacc_VwVubVb(d10, _w1, _x); \
    _x = xt1[(XOFF)+1]; d01 = Q6_Vw_vrmpyacc_VwVubVb(d01, _w0, _x); d11 = Q6_Vw_vrmpyacc_VwVubVb(d11, _w1, _x); \
    _w0 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR((P0), 4), v_03), Q6_V_vand_VV((HB0), v_04)); \
    _w1 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR((P1), 4), v_03), Q6_V_vand_VV((HB1), v_04)); \
    _x = xt0[(XOFF)+2]; d00 = Q6_Vw_vrmpyacc_VwVubVb(d00, _w0, _x); d10 = Q6_Vw_vrmpyacc_VwVubVb(d10, _w1, _x); \
    _x = xt1[(XOFF)+2]; d01 = Q6_Vw_vrmpyacc_VwVubVb(d01, _w0, _x); d11 = Q6_Vw_vrmpyacc_VwVubVb(d11, _w1, _x); \
    _w0 = Q6_V_vor_VV(Q6_Vub_vlsr_VubR((P0), 6), Q6_V_vand_VV(Q6_Vub_vavg_VubVub((HB0), v_zero), v_04)); \
    _w1 = Q6_V_vor_VV(Q6_Vub_vlsr_VubR((P1), 6), Q6_V_vand_VV(Q6_Vub_vavg_VubVub((HB1), v_zero), v_04)); \
    _x = xt0[(XOFF)+3]; d00 = Q6_Vw_vrmpyacc_VwVubVb(d00, _w0, _x); d10 = Q6_Vw_vrmpyacc_VwVubVb(d10, _w1, _x); \
    _x = xt1[(XOFF)+3]; d01 = Q6_Vw_vrmpyacc_VwVubVb(d01, _w0, _x); d11 = Q6_Vw_vrmpyacc_VwVubVb(d11, _w1, _x); \
} while (0)

#define Q3ST_DOT22_ACC(P0, HB0, P1, HB1, XOFF) do { \
    HVX_Vector _h0_1 = Q6_Vb_vadd_VbVb((HB0), (HB0)); \
    HVX_Vector _h1_1 = Q6_Vb_vadd_VbVb((HB1), (HB1)); \
    HVX_Vector _w0 = Q6_V_vor_VV(Q6_V_vand_VV((P0), v_03), Q6_V_vand_VV(Q6_Vb_vadd_VbVb(_h0_1, _h0_1), v_04)); \
    HVX_Vector _w1 = Q6_V_vor_VV(Q6_V_vand_VV((P1), v_03), Q6_V_vand_VV(Q6_Vb_vadd_VbVb(_h1_1, _h1_1), v_04)); \
    HVX_Vector _x; \
    _x = xt0[(XOFF)+0]; d00 = Q6_Vw_vrmpyacc_VwVubVb(d00, _w0, _x); d10 = Q6_Vw_vrmpyacc_VwVubVb(d10, _w1, _x); \
    _x = xt1[(XOFF)+0]; d01 = Q6_Vw_vrmpyacc_VwVubVb(d01, _w0, _x); d11 = Q6_Vw_vrmpyacc_VwVubVb(d11, _w1, _x); \
    _w0 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR((P0), 2), v_03), Q6_V_vand_VV(_h0_1, v_04)); \
    _w1 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR((P1), 2), v_03), Q6_V_vand_VV(_h1_1, v_04)); \
    _x = xt0[(XOFF)+1]; d00 = Q6_Vw_vrmpyacc_VwVubVb(d00, _w0, _x); d10 = Q6_Vw_vrmpyacc_VwVubVb(d10, _w1, _x); \
    _x = xt1[(XOFF)+1]; d01 = Q6_Vw_vrmpyacc_VwVubVb(d01, _w0, _x); d11 = Q6_Vw_vrmpyacc_VwVubVb(d11, _w1, _x); \
    _w0 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR((P0), 4), v_03), Q6_V_vand_VV((HB0), v_04)); \
    _w1 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR((P1), 4), v_03), Q6_V_vand_VV((HB1), v_04)); \
    _x = xt0[(XOFF)+2]; d00 = Q6_Vw_vrmpyacc_VwVubVb(d00, _w0, _x); d10 = Q6_Vw_vrmpyacc_VwVubVb(d10, _w1, _x); \
    _x = xt1[(XOFF)+2]; d01 = Q6_Vw_vrmpyacc_VwVubVb(d01, _w0, _x); d11 = Q6_Vw_vrmpyacc_VwVubVb(d11, _w1, _x); \
    _w0 = Q6_V_vor_VV(Q6_Vub_vlsr_VubR((P0), 6), Q6_V_vand_VV(Q6_Vub_vavg_VubVub((HB0), v_zero), v_04)); \
    _w1 = Q6_V_vor_VV(Q6_Vub_vlsr_VubR((P1), 6), Q6_V_vand_VV(Q6_Vub_vavg_VubVub((HB1), v_zero), v_04)); \
    _x = xt0[(XOFF)+3]; d00 = Q6_Vw_vrmpyacc_VwVubVb(d00, _w0, _x); d10 = Q6_Vw_vrmpyacc_VwVubVb(d10, _w1, _x); \
    _x = xt1[(XOFF)+3]; d01 = Q6_Vw_vrmpyacc_VwVubVb(d01, _w0, _x); d11 = Q6_Vw_vrmpyacc_VwVubVb(d11, _w1, _x); \
} while (0)

#define Q3ST_DOTT22_FIRST(P0, HB0, P1, HB1) do { \
    HVX_Vector _h0_1 = Q6_Vb_vadd_VbVb((HB0), (HB0)); \
    HVX_Vector _h1_1 = Q6_Vb_vadd_VbVb((HB1), (HB1)); \
    HVX_Vector _w0 = Q6_V_vor_VV(Q6_V_vand_VV((P0), v_03), Q6_V_vand_VV(Q6_Vb_vadd_VbVb(_h0_1, _h0_1), v_04)); \
    HVX_Vector _w1 = Q6_V_vor_VV(Q6_V_vand_VV((P1), v_03), Q6_V_vand_VV(Q6_Vb_vadd_VbVb(_h1_1, _h1_1), v_04)); \
    HVX_Vector _x; \
    _x = xtt[0]; d00 = Q6_Vw_vrmpy_VubVb(_w0, _x); d10 = Q6_Vw_vrmpy_VubVb(_w1, _x); \
    _x = xtt[1]; d01 = Q6_Vw_vrmpy_VubVb(_w0, _x); d11 = Q6_Vw_vrmpy_VubVb(_w1, _x); \
    _w0 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR((P0), 2), v_03), Q6_V_vand_VV(_h0_1, v_04)); \
    _w1 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR((P1), 2), v_03), Q6_V_vand_VV(_h1_1, v_04)); \
    _x = xtt[2]; d00 = Q6_Vw_vrmpyacc_VwVubVb(d00, _w0, _x); d10 = Q6_Vw_vrmpyacc_VwVubVb(d10, _w1, _x); \
    _x = xtt[3]; d01 = Q6_Vw_vrmpyacc_VwVubVb(d01, _w0, _x); d11 = Q6_Vw_vrmpyacc_VwVubVb(d11, _w1, _x); \
    _w0 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR((P0), 4), v_03), Q6_V_vand_VV((HB0), v_04)); \
    _w1 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR((P1), 4), v_03), Q6_V_vand_VV((HB1), v_04)); \
    _x = xtt[4]; d00 = Q6_Vw_vrmpyacc_VwVubVb(d00, _w0, _x); d10 = Q6_Vw_vrmpyacc_VwVubVb(d10, _w1, _x); \
    _x = xtt[5]; d01 = Q6_Vw_vrmpyacc_VwVubVb(d01, _w0, _x); d11 = Q6_Vw_vrmpyacc_VwVubVb(d11, _w1, _x); \
    _w0 = Q6_V_vor_VV(Q6_Vub_vlsr_VubR((P0), 6), Q6_V_vand_VV(Q6_Vub_vavg_VubVub((HB0), v_zero), v_04)); \
    _w1 = Q6_V_vor_VV(Q6_Vub_vlsr_VubR((P1), 6), Q6_V_vand_VV(Q6_Vub_vavg_VubVub((HB1), v_zero), v_04)); \
    _x = xtt[6]; d00 = Q6_Vw_vrmpyacc_VwVubVb(d00, _w0, _x); d10 = Q6_Vw_vrmpyacc_VwVubVb(d10, _w1, _x); \
    _x = xtt[7]; d01 = Q6_Vw_vrmpyacc_VwVubVb(d01, _w0, _x); d11 = Q6_Vw_vrmpyacc_VwVubVb(d11, _w1, _x); \
} while (0)

#define Q3ST_DOT41_STEP_FIRST(P0, HB0, P1, HB1, P2, HB2, P3, HB3, XBASE, XOFF) do { \
    HVX_Vector _x0 = (XBASE)[(XOFF)+0], _x1 = (XBASE)[(XOFF)+1], _x2 = (XBASE)[(XOFF)+2], _x3 = (XBASE)[(XOFF)+3]; \
    HVX_Vector _w0, _w1, _w2, _w3; \
    hvx_q3_unpack4((P0), (HB0), v_03, v_04, v_zero, &_w0, &_w1, &_w2, &_w3); \
    d0 = hvx_q3_dot16_unpacked(_w0, _w1, _w2, _w3, _x0, _x1, _x2, _x3); \
    hvx_q3_unpack4((P1), (HB1), v_03, v_04, v_zero, &_w0, &_w1, &_w2, &_w3); \
    d1 = hvx_q3_dot16_unpacked(_w0, _w1, _w2, _w3, _x0, _x1, _x2, _x3); \
    hvx_q3_unpack4((P2), (HB2), v_03, v_04, v_zero, &_w0, &_w1, &_w2, &_w3); \
    d2 = hvx_q3_dot16_unpacked(_w0, _w1, _w2, _w3, _x0, _x1, _x2, _x3); \
    hvx_q3_unpack4((P3), (HB3), v_03, v_04, v_zero, &_w0, &_w1, &_w2, &_w3); \
    d3 = hvx_q3_dot16_unpacked(_w0, _w1, _w2, _w3, _x0, _x1, _x2, _x3); \
} while (0)

#define Q3ST_DOT41_STEP_ACC(P0, HB0, P1, HB1, P2, HB2, P3, HB3, XBASE, XOFF) do { \
    HVX_Vector _x0 = (XBASE)[(XOFF)+0], _x1 = (XBASE)[(XOFF)+1], _x2 = (XBASE)[(XOFF)+2], _x3 = (XBASE)[(XOFF)+3]; \
    HVX_Vector _w0, _w1, _w2, _w3; \
    hvx_q3_unpack4((P0), (HB0), v_03, v_04, v_zero, &_w0, &_w1, &_w2, &_w3); \
    d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, _w0, _x0); d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, _w1, _x1); \
    d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, _w2, _x2); d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, _w3, _x3); \
    hvx_q3_unpack4((P1), (HB1), v_03, v_04, v_zero, &_w0, &_w1, &_w2, &_w3); \
    d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, _w0, _x0); d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, _w1, _x1); \
    d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, _w2, _x2); d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, _w3, _x3); \
    hvx_q3_unpack4((P2), (HB2), v_03, v_04, v_zero, &_w0, &_w1, &_w2, &_w3); \
    d2 = Q6_Vw_vrmpyacc_VwVubVb(d2, _w0, _x0); d2 = Q6_Vw_vrmpyacc_VwVubVb(d2, _w1, _x1); \
    d2 = Q6_Vw_vrmpyacc_VwVubVb(d2, _w2, _x2); d2 = Q6_Vw_vrmpyacc_VwVubVb(d2, _w3, _x3); \
    hvx_q3_unpack4((P3), (HB3), v_03, v_04, v_zero, &_w0, &_w1, &_w2, &_w3); \
    d3 = Q6_Vw_vrmpyacc_VwVubVb(d3, _w0, _x0); d3 = Q6_Vw_vrmpyacc_VwVubVb(d3, _w1, _x1); \
    d3 = Q6_Vw_vrmpyacc_VwVubVb(d3, _w2, _x2); d3 = Q6_Vw_vrmpyacc_VwVubVb(d3, _w3, _x3); \
} while (0)

// ============================================================================
// 6. Dedicated cols == 2560 Kernels (B=4 2x4, B=2 2x2, B=1 4x1 + Remainder)
// ============================================================================

static __attribute__((always_inline)) inline void q3st_2560_unpack_scales32(
    const HVX_Vector * __restrict scv, HVX_Vector * __restrict wsa,
    HVX_Vector v_m0, HVX_Vector v_m1, HVX_Vector v_m2, HVX_Vector v_m3
) {
    Q3ST_NO_UNROLL
    for (uint32_t k = 0u; k < 8u; k++) {
        const HVX_Vector *sv = scv + k * 5u;
        HVX_Vector s0 = sv[0], s1 = sv[1], s2 = sv[2], s3 = sv[3], s4 = sv[4];
        HVX_Vector ws1 = Q6_V_valign_VVR(s2, s1, 32);
        HVX_Vector ws2 = Q6_V_valign_VVR(s3, s2, 64);
        HVX_Vector ws3 = Q6_V_valign_VVR(s4, s3, 96);
        HVX_VectorPair p01 = Q6_W_vdeal_VVR(ws1, s0, -64);
        HVX_VectorPair p23 = Q6_W_vdeal_VVR(ws3, ws2, -64);
        uint32_t b0 = 6u * k;
        wsa[b0 + 0u] = Q6_V_lo_W(p01); wsa[b0 + 1u] = Q6_V_hi_W(p01);
        wsa[b0 + 3u] = Q6_V_lo_W(p23); wsa[b0 + 4u] = Q6_V_hi_W(p23);
        HVX_Vector t01 = Q6_V_vor_VV(Q6_V_vand_VV(s1, v_m0), Q6_V_vand_VV(s2, v_m1));
        wsa[b0 + 2u] = Q6_V_vor_VV(t01, Q6_V_vror_VR(t01, 64));
        HVX_Vector t23 = Q6_V_vor_VV(Q6_V_vand_VV(s3, v_m2), Q6_V_vand_VV(s4, v_m3));
        wsa[b0 + 5u] = Q6_V_vor_VV(t23, Q6_V_vror_VR(t23, 64));
    }
}

__attribute__((noinline))
static void q3st_2560_2x4_blk32(
    const HVX_Vector * __restrict qv,
    const HVX_Vector * __restrict hv,
    const HVX_Vector * __restrict scv,
    q3st_thr_scratch_t * __restrict scr,
    float * __restrict out, uint32_t out_stride, uint32_t n_blocks32, uint32_t store_t3
) {
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_m0 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 96);
    HVX_Vector v_m1 = Q6_V_vror_VR(v_m0, 96);
    HVX_Vector v_m2 = Q6_V_vror_VR(v_m0, 64);
    HVX_Vector v_m3 = Q6_V_vror_VR(v_m0, 32);

    const HVX_Vector *xt0 = scr->act.a4.xt_p8[0];
    const HVX_Vector *xt1 = scr->act.a4.xt_p8[1];
    const HVX_Vector *xt2 = scr->act.a4.xt_p8[2];
    const HVX_Vector *xt3 = scr->act.a4.xt_p8[3];
    const HVX_Vector *sm  = &scr->act.a4.sb_meta[8];
    const HVX_Vector *xtt = &scr->act.a4.xt_tail[8];
    const HVX_Vector *tm  = &scr->act.a4.tail_meta[0];
    HVX_Vector * __restrict wsa = scr->wsa;
    HVX_Vector * __restrict tq0 = scr->s_buf[0];
    HVX_Vector * __restrict tq1 = scr->s_buf[1];
    Q3ST_BARRIER_PTR3(sm, xtt, tm);

    for (uint32_t blk = 0u; blk < n_blocks32; blk++) {
        q3st_2560_unpack_scales32(scv, wsa, v_m0, v_m1, v_m2, v_m3);

        // Phase order Half 0 -> Tail -> Half 1 keeps only 4 live QF32 regs across phases!
        Q3ST_NO_UNROLL
        for (uint32_t g2 = 0u; g2 < 16u; g2++) {
            const HVX_Vector *q0 = qv + g2 * 10u;
            const HVX_Vector *q1 = q0 + 5u;
            const HVX_Vector *hp = hv + g2 * 5u;
            HVX_Vector d00, d01, d02, d03, d10, d11, d12, d13;

            HVX_VectorPair u0 = hvx_q3_unpack_hi1(hp[0], v_0f);
            HVX_VectorPair u2 = hvx_q3_unpack_hi1(hp[2], v_0f);
            HVX_VectorPair u3 = hvx_q3_unpack_hi1(hp[3], v_0f);
            HVX_Vector hb_r0_t = Q6_V_lo_W(u2);
            HVX_Vector hb_r1_b1w0 = Q6_V_hi_W(u3);
            {
                HVX_Vector p0 = q0[0], p1 = q1[0];
                HVX_Vector h0 = Q6_V_lo_W(u0), h1 = Q6_V_hi_W(u2);
                Q3ST_DOT24_Q01_FIRST(p0, h0, p1, h1, -8);
                Q3ST_DOT24_Q23_ACC(p0, h0, p1, h1, -8);
            }
            {
                HVX_Vector p0 = q0[1], p1 = q1[1];
                HVX_Vector h0 = Q6_V_hi_W(u0), h1 = Q6_V_lo_W(u3);
                Q3ST_DOT24_Q01_ACC(p0, h0, p1, h1, -4);
                Q3ST_DOT24_Q23_ACC(p0, h0, p1, h1, -4);
            }
            HVX_Vector q0_01, q1_01, q0_23, q1_23;
            {
                HVX_Vector ws_lo = wsa[3u * g2 + 0u];
                HVX_Vector xs;
                xs = sm[-8]; HVX_Vector al0 = q3st_half_fold2(Q3ST_SUB2X(d00, xs), Q3ST_SUB2X(d10, xs), ws_lo, sm[-4], v_zero);
                xs = sm[-7]; HVX_Vector al1 = q3st_half_fold2(Q3ST_SUB2X(d01, xs), Q3ST_SUB2X(d11, xs), ws_lo, sm[-3], v_zero);
                HVX_VectorPair ql01 = Q6_W_vdeal_VVR(al1, al0, -32);
                q0_01 = Q6_V_lo_W(ql01);
                q1_01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(ql01), v_zero), v_zero);
                xs = sm[-6]; HVX_Vector al2 = q3st_half_fold2(Q3ST_SUB2X(d02, xs), Q3ST_SUB2X(d12, xs), ws_lo, sm[-2], v_zero);
                xs = sm[-5]; HVX_Vector al3 = q3st_half_fold2(Q3ST_SUB2X(d03, xs), Q3ST_SUB2X(d13, xs), ws_lo, sm[-1], v_zero);
                HVX_VectorPair ql23 = Q6_W_vdeal_VVR(al3, al2, -32);
                q0_23 = Q6_V_lo_W(ql23);
                q1_23 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(ql23), v_zero), v_zero);
            }
            Q3ST_BARRIER_PTR2(q0, q1);

            HVX_VectorPair u4 = hvx_q3_unpack_hi1(hp[4], v_0f);
            HVX_Vector hb_r1_b1w1 = Q6_V_lo_W(u4);
            {
                HVX_Vector p0 = q0[4], p1 = q1[4];
                HVX_Vector h1 = Q6_V_hi_W(u4);
                Q3ST_DOTT24_Q01_FIRST(p0, hb_r0_t, p1, h1);
                Q3ST_DOTT24_Q23_ACC(p0, hb_r0_t, p1, h1);
            }
            {
                HVX_Vector ws_t = wsa[3u * g2 + 2u];
                {
                    HVX_VectorPair p0 = Q6_W_vdeal_VVR(d10, d00, -64);
                    HVX_VectorPair p1 = Q6_W_vdeal_VVR(d11, d01, -64);
                    HVX_Vector dt0 = Q3ST_SUB2X(Q6_Vw_vadd_VwVw(Q6_V_lo_W(p0), Q6_V_hi_W(p0)), tm[0]);
                    HVX_Vector dt1 = Q3ST_SUB2X(Q6_Vw_vadd_VwVw(Q6_V_lo_W(p1), Q6_V_hi_W(p1)), tm[1]);
                    HVX_VectorPair eo = Q6_W_vdeal_VVR(dt1, dt0, -4);
                    HVX_VectorPair sc_p = Q6_Wqf32_vmpy_VhfVhf(ws_t, tm[4]);
                    HVX_Vector pe = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_p)));
                    HVX_Vector po = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_p)));
                    q0_01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(q0_01, pe), po);
                }
                {
                    HVX_VectorPair p2 = Q6_W_vdeal_VVR(d12, d02, -64);
                    HVX_VectorPair p3 = Q6_W_vdeal_VVR(d13, d03, -64);
                    HVX_Vector dt2 = Q3ST_SUB2X(Q6_Vw_vadd_VwVw(Q6_V_lo_W(p2), Q6_V_hi_W(p2)), tm[2]);
                    HVX_Vector dt3 = Q3ST_SUB2X(Q6_Vw_vadd_VwVw(Q6_V_lo_W(p3), Q6_V_hi_W(p3)), tm[3]);
                    HVX_VectorPair eo = Q6_W_vdeal_VVR(dt3, dt2, -4);
                    HVX_VectorPair sc_p = Q6_Wqf32_vmpy_VhfVhf(ws_t, tm[5]);
                    HVX_Vector pe = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_p)));
                    HVX_Vector po = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_p)));
                    q0_23 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(q0_23, pe), po);
                }
            }
            Q3ST_BARRIER_PTR2(q0, q1);

            HVX_VectorPair u1 = hvx_q3_unpack_hi1(hp[1], v_0f);
            {
                HVX_Vector p0 = q0[2], p1 = q1[2];
                HVX_Vector h0 = Q6_V_lo_W(u1);
                Q3ST_DOT24_Q01_FIRST(p0, h0, p1, hb_r1_b1w0, 0);
                Q3ST_DOT24_Q23_ACC(p0, h0, p1, hb_r1_b1w0, 0);
            }
            {
                HVX_Vector p0 = q0[3], p1 = q1[3];
                HVX_Vector h0 = Q6_V_hi_W(u1);
                Q3ST_DOT24_Q01_ACC(p0, h0, p1, hb_r1_b1w1, 4);
                Q3ST_DOT24_Q23_ACC(p0, h0, p1, hb_r1_b1w1, 4);
            }
            {
                HVX_Vector ws_hi = wsa[3u * g2 + 1u];
                HVX_Vector xs;
                xs = sm[0]; HVX_Vector ah0 = q3st_half_fold2(Q3ST_SUB2X(d00, xs), Q3ST_SUB2X(d10, xs), ws_hi, sm[4], v_zero);
                xs = sm[1]; HVX_Vector ah1 = q3st_half_fold2(Q3ST_SUB2X(d01, xs), Q3ST_SUB2X(d11, xs), ws_hi, sm[5], v_zero);
                tq0[g2] = q3st_merge_hi_fold(q0_01, q1_01, ah0, ah1, v_zero);
                xs = sm[2]; HVX_Vector ah2 = q3st_half_fold2(Q3ST_SUB2X(d02, xs), Q3ST_SUB2X(d12, xs), ws_hi, sm[6], v_zero);
                xs = sm[3]; HVX_Vector ah3 = q3st_half_fold2(Q3ST_SUB2X(d03, xs), Q3ST_SUB2X(d13, xs), ws_hi, sm[7], v_zero);
                tq1[g2] = q3st_merge_hi_fold(q0_23, q1_23, ah2, ah3, v_zero);
            }
        }

        HVX_Vector * __restrict qa = wsa;
        HVX_Vector * __restrict qb = wsa + 8u;
        for (uint32_t pair_t = 0u; pair_t < 2u; pair_t++) {
            const HVX_Vector *tq = scr->s_buf[pair_t];
            for (uint32_t k = 0u; k < 8u; k++) {
                HVX_VectorPair p = Q6_W_vdeal_VVR(tq[2u * k + 1u], tq[2u * k], -64);
                qa[k] = Q6_V_lo_W(p); qb[k] = Q6_V_hi_W(p);
            }
            HVX_Vector o0 = q3st_fold16(qa[0], qa[1]), o1 = q3st_fold16(qa[2], qa[3]);
            HVX_Vector o2 = q3st_fold16(qa[4], qa[5]), o3 = q3st_fold16(qa[6], qa[7]);
            hvx_store_unaligned(out + (size_t)(pair_t * 2u + 0u) * out_stride + (blk << 5),
                q3st_fold4_sf(q3st_fold8(o0, o1), q3st_fold8(o2, o3)));
            if (store_t3 || pair_t == 0u) {
                o0 = q3st_fold16(qb[0], qb[1]); o1 = q3st_fold16(qb[2], qb[3]);
                o2 = q3st_fold16(qb[4], qb[5]); o3 = q3st_fold16(qb[6], qb[7]);
                hvx_store_unaligned(out + (size_t)(pair_t * 2u + 1u) * out_stride + (blk << 5),
                    q3st_fold4_sf(q3st_fold8(o0, o1), q3st_fold8(o2, o3)));
            }
        }
        qv += 160u;
        hv += 80u;
        scv += 40u;
    }
}

__attribute__((noinline))
static void q3st_2560_2x2_blk32(
    const HVX_Vector * __restrict qv,
    const HVX_Vector * __restrict hv,
    const HVX_Vector * __restrict scv,
    q3st_thr_scratch_t * __restrict scr,
    float * __restrict out, uint32_t out_stride, uint32_t n_blocks32
) {
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_m0 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 96);
    HVX_Vector v_m1 = Q6_V_vror_VR(v_m0, 96);
    HVX_Vector v_m2 = Q6_V_vror_VR(v_m0, 64);
    HVX_Vector v_m3 = Q6_V_vror_VR(v_m0, 32);

    const HVX_Vector *xt0 = scr->act.a2.xt_p8[0];
    const HVX_Vector *xt1 = scr->act.a2.xt_p8[1];
    const HVX_Vector *sm  = &scr->act.a2.sb_meta[0];
    const HVX_Vector *xtt = &scr->act.a2.xt_tail[0];
    const HVX_Vector *tm  = &scr->act.a2.tail_meta[0];
    HVX_Vector * __restrict wsa = scr->wsa;
    HVX_Vector * __restrict tq0 = scr->s_buf[0];
    Q3ST_BARRIER_PTR3(sm, xtt, tm);

    for (uint32_t blk = 0u; blk < n_blocks32; blk++) {
        q3st_2560_unpack_scales32(scv, wsa, v_m0, v_m1, v_m2, v_m3);

        Q3ST_NO_UNROLL
        for (uint32_t g2 = 0u; g2 < 16u; g2++) {
            const HVX_Vector *q0 = qv + g2 * 10u;
            const HVX_Vector *q1 = q0 + 5u;
            const HVX_Vector *hp = hv + g2 * 5u;
            HVX_Vector d00, d01, d10, d11;

            HVX_VectorPair u0 = hvx_q3_unpack_hi1(hp[0], v_0f);
            HVX_VectorPair u2 = hvx_q3_unpack_hi1(hp[2], v_0f);
            HVX_VectorPair u3 = hvx_q3_unpack_hi1(hp[3], v_0f);
            HVX_Vector hb_r0_t = Q6_V_lo_W(u2);
            HVX_Vector hb_r1_b1w0 = Q6_V_hi_W(u3);
            Q3ST_DOT22_FIRST(q0[0], Q6_V_lo_W(u0), q1[0], Q6_V_hi_W(u2), -8);
            Q3ST_DOT22_ACC(q0[1], Q6_V_hi_W(u0), q1[1], Q6_V_lo_W(u3), -4);
            HVX_Vector ws_lo = wsa[3u * g2 + 0u];
            HVX_Vector al0 = q3st_half_fold2(Q3ST_SUB2X(d00, sm[0]), Q3ST_SUB2X(d10, sm[0]), ws_lo, sm[2], v_zero);
            HVX_Vector al1 = q3st_half_fold2(Q3ST_SUB2X(d01, sm[1]), Q3ST_SUB2X(d11, sm[1]), ws_lo, sm[3], v_zero);
            HVX_VectorPair ql01 = Q6_W_vdeal_VVR(al1, al0, -32);
            HVX_Vector q0_01 = Q6_V_lo_W(ql01);
            HVX_Vector q1_01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(ql01), v_zero), v_zero);
            Q3ST_BARRIER_PTR2(q0, q1);

            HVX_VectorPair u4 = hvx_q3_unpack_hi1(hp[4], v_0f);
            HVX_Vector hb_r1_b1w1 = Q6_V_lo_W(u4);
            Q3ST_DOTT22_FIRST(q0[4], hb_r0_t, q1[4], Q6_V_hi_W(u4));
            {
                HVX_Vector ws_t = wsa[3u * g2 + 2u];
                HVX_VectorPair p0 = Q6_W_vdeal_VVR(d10, d00, -64);
                HVX_VectorPair p1 = Q6_W_vdeal_VVR(d11, d01, -64);
                HVX_Vector dt0 = Q3ST_SUB2X(Q6_Vw_vadd_VwVw(Q6_V_lo_W(p0), Q6_V_hi_W(p0)), tm[0]);
                HVX_Vector dt1 = Q3ST_SUB2X(Q6_Vw_vadd_VwVw(Q6_V_lo_W(p1), Q6_V_hi_W(p1)), tm[1]);
                HVX_VectorPair eo = Q6_W_vdeal_VVR(dt1, dt0, -4);
                HVX_VectorPair sc_p = Q6_Wqf32_vmpy_VhfVhf(ws_t, tm[2]);
                HVX_Vector pe = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_p)));
                HVX_Vector po = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_p)));
                q0_01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(q0_01, pe), po);
            }
            Q3ST_BARRIER_PTR2(q0, q1);

            HVX_VectorPair u1 = hvx_q3_unpack_hi1(hp[1], v_0f);
            Q3ST_DOT22_FIRST(q0[2], Q6_V_lo_W(u1), q1[2], hb_r1_b1w0, 0);
            Q3ST_DOT22_ACC(q0[3], Q6_V_hi_W(u1), q1[3], hb_r1_b1w1, 4);
            HVX_Vector ws_hi = wsa[3u * g2 + 1u];
            HVX_Vector ah0 = q3st_half_fold2(Q3ST_SUB2X(d00, sm[4]), Q3ST_SUB2X(d10, sm[4]), ws_hi, sm[6], v_zero);
            HVX_Vector ah1 = q3st_half_fold2(Q3ST_SUB2X(d01, sm[5]), Q3ST_SUB2X(d11, sm[5]), ws_hi, sm[7], v_zero);
            tq0[g2] = q3st_merge_hi_fold(q0_01, q1_01, ah0, ah1, v_zero);
        }

        HVX_Vector * __restrict qa = wsa;
        HVX_Vector * __restrict qb = wsa + 8u;
        for (uint32_t k = 0u; k < 8u; k++) {
            HVX_VectorPair p = Q6_W_vdeal_VVR(tq0[2u * k + 1u], tq0[2u * k], -64);
            qa[k] = Q6_V_lo_W(p); qb[k] = Q6_V_hi_W(p);
        }
        HVX_Vector o0 = q3st_fold16(qa[0], qa[1]), o1 = q3st_fold16(qa[2], qa[3]);
        HVX_Vector o2 = q3st_fold16(qa[4], qa[5]), o3 = q3st_fold16(qa[6], qa[7]);
        hvx_store_unaligned(out + (blk << 5),
            q3st_fold4_sf(q3st_fold8(o0, o1), q3st_fold8(o2, o3)));
        o0 = q3st_fold16(qb[0], qb[1]); o1 = q3st_fold16(qb[2], qb[3]);
        o2 = q3st_fold16(qb[4], qb[5]); o3 = q3st_fold16(qb[6], qb[7]);
        hvx_store_unaligned(out + (size_t)out_stride + (blk << 5),
            q3st_fold4_sf(q3st_fold8(o0, o1), q3st_fold8(o2, o3)));

        qv += 160u;
        hv += 80u;
        scv += 40u;
    }
}

__attribute__((noinline))
static void q3st_2560_4x1_blk32(
    const HVX_Vector * __restrict qv,
    const HVX_Vector * __restrict hv,
    const HVX_Vector * __restrict scv,
    q3st_thr_scratch_t * __restrict scr,
    float * __restrict out, uint32_t n_blocks32
) {
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_m0 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 96);
    HVX_Vector v_m1 = Q6_V_vror_VR(v_m0, 96);
    HVX_Vector v_m2 = Q6_V_vror_VR(v_m0, 64);
    HVX_Vector v_m3 = Q6_V_vror_VR(v_m0, 32);

    const HVX_Vector *xt0 = scr->act.a1.xt_p8;
    const HVX_Vector *sm  = &scr->act.a1.sb_meta[0];
    const HVX_Vector *xtt = &scr->act.a1.xt_tail[0];
    const HVX_Vector *tm  = &scr->act.a1.tail_meta[0];
    HVX_Vector * __restrict wsa = scr->wsa;
    HVX_Vector * __restrict q_buf = scr->s_buf[0];
    Q3ST_BARRIER_PTR3(sm, xtt, tm);

    for (uint32_t blk = 0u; blk < n_blocks32; blk++) {
        q3st_2560_unpack_scales32(scv, wsa, v_m0, v_m1, v_m2, v_m3);

        Q3ST_NO_UNROLL
        for (uint32_t g4 = 0u; g4 < 8u; g4++) {
            const HVX_Vector *q0 = qv + g4 * 20u;
            const HVX_Vector *q1 = q0 + 5u;
            const HVX_Vector *q2 = q0 + 10u;
            const HVX_Vector *q3 = q0 + 15u;
            const HVX_Vector *hp = hv + g4 * 10u;
            HVX_Vector d0, d1, d2, d3;

            // Half 0 (j=0..1)
            HVX_VectorPair u0 = hvx_q3_unpack_hi1(hp[0], v_0f);
            HVX_VectorPair u2 = hvx_q3_unpack_hi1(hp[2], v_0f);
            HVX_VectorPair u3 = hvx_q3_unpack_hi1(hp[3], v_0f);
            HVX_VectorPair u5 = hvx_q3_unpack_hi1(hp[5], v_0f);
            HVX_VectorPair u7 = hvx_q3_unpack_hi1(hp[7], v_0f);
            HVX_VectorPair u8 = hvx_q3_unpack_hi1(hp[8], v_0f);
            HVX_Vector hb_r0_t = Q6_V_lo_W(u2), hb_r1_b1w0 = Q6_V_hi_W(u3);
            HVX_Vector hb_r2_t = Q6_V_lo_W(u7), hb_r3_b1w0 = Q6_V_hi_W(u8);
            Q3ST_DOT41_STEP_FIRST(q0[0], Q6_V_lo_W(u0), q1[0], Q6_V_hi_W(u2), q2[0], Q6_V_lo_W(u5), q3[0], Q6_V_hi_W(u7), xt0, -8);
            Q3ST_DOT41_STEP_ACC(q0[1], Q6_V_hi_W(u0), q1[1], Q6_V_lo_W(u3), q2[1], Q6_V_hi_W(u5), q3[1], Q6_V_lo_W(u8), xt0, -4);
            HVX_Vector xs_lo = sm[0], xsc_lo = sm[1];
            HVX_Vector al01 = q3st_half_fold2(Q3ST_SUB2X(d0, xs_lo), Q3ST_SUB2X(d1, xs_lo), wsa[6u * g4 + 0u], xsc_lo, v_zero);
            HVX_Vector al23 = q3st_half_fold2(Q3ST_SUB2X(d2, xs_lo), Q3ST_SUB2X(d3, xs_lo), wsa[6u * g4 + 3u], xsc_lo, v_zero);
            HVX_VectorPair ql = Q6_W_vdeal_VVR(al23, al01, -32);
            HVX_Vector q0_v = Q6_V_lo_W(ql);
            HVX_Vector q1_v = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(ql), v_zero), v_zero);
            Q3ST_BARRIER_PTR4(q0, q1, q2, q3);

            // Tail (j=4)
            HVX_VectorPair u4 = hvx_q3_unpack_hi1(hp[4], v_0f);
            HVX_VectorPair u9 = hvx_q3_unpack_hi1(hp[9], v_0f);
            HVX_Vector hb_r1_b1w1 = Q6_V_lo_W(u4), hb_r3_b1w1 = Q6_V_lo_W(u9);
            Q3ST_DOT41_STEP_FIRST(q0[4], hb_r0_t, q1[4], Q6_V_hi_W(u4), q2[4], hb_r2_t, q3[4], Q6_V_hi_W(u9), xtt, 0);
            {
                HVX_VectorPair p01 = Q6_W_vdeal_VVR(d1, d0, -64);
                HVX_VectorPair p23 = Q6_W_vdeal_VVR(d3, d2, -64);
                HVX_Vector dt01 = Q3ST_SUB2X(Q6_Vw_vadd_VwVw(Q6_V_lo_W(p01), Q6_V_hi_W(p01)), tm[0]);
                HVX_Vector dt23 = Q3ST_SUB2X(Q6_Vw_vadd_VwVw(Q6_V_lo_W(p23), Q6_V_hi_W(p23)), tm[0]);
                HVX_VectorPair eo = Q6_W_vdeal_VVR(dt23, dt01, -4);
                HVX_VectorPair ws_tp = Q6_W_vdeal_VVR(wsa[6u * g4 + 5u], wsa[6u * g4 + 2u], -64);
                HVX_VectorPair sc_p = Q6_Wqf32_vmpy_VhfVhf(Q6_V_lo_W(ws_tp), tm[1]);
                HVX_Vector pe = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_p)));
                HVX_Vector po = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_p)));
                q0_v = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(q0_v, pe), po);
            }
            Q3ST_BARRIER_PTR4(q0, q1, q2, q3);

            // Half 1 (j=2..3)
            HVX_VectorPair u1 = hvx_q3_unpack_hi1(hp[1], v_0f);
            HVX_VectorPair u6 = hvx_q3_unpack_hi1(hp[6], v_0f);
            Q3ST_DOT41_STEP_FIRST(q0[2], Q6_V_lo_W(u1), q1[2], hb_r1_b1w0, q2[2], Q6_V_lo_W(u6), q3[2], hb_r3_b1w0, xt0, 0);
            Q3ST_DOT41_STEP_ACC(q0[3], Q6_V_hi_W(u1), q1[3], hb_r1_b1w1, q2[3], Q6_V_hi_W(u6), q3[3], hb_r3_b1w1, xt0, 4);
            HVX_Vector xs_hi = sm[2], xsc_hi = sm[3];
            HVX_Vector ah01 = q3st_half_fold2(Q3ST_SUB2X(d0, xs_hi), Q3ST_SUB2X(d1, xs_hi), wsa[6u * g4 + 1u], xsc_hi, v_zero);
            HVX_Vector ah23 = q3st_half_fold2(Q3ST_SUB2X(d2, xs_hi), Q3ST_SUB2X(d3, xs_hi), wsa[6u * g4 + 4u], xsc_hi, v_zero);
            q_buf[g4] = q3st_merge_hi_fold(q0_v, q1_v, ah01, ah23, v_zero);
        }

        HVX_Vector o0 = q3st_fold16(q_buf[0], q_buf[1]);
        HVX_Vector o1 = q3st_fold16(q_buf[2], q_buf[3]);
        HVX_Vector o2 = q3st_fold16(q_buf[4], q_buf[5]);
        HVX_Vector o3 = q3st_fold16(q_buf[6], q_buf[7]);
        hvx_store_unaligned(out + (blk << 5), q3st_fold4_sf(q3st_fold8(o0, o1), q3st_fold8(o2, o3)));
        qv += 160u;
        hv += 80u;
        scv += 40u;
    }
}

__attribute__((noinline))
static void q3st_2560_rem(
    const uint8_t *lo2_base, const uint8_t *hi1_base, const uint16_t *sc_base,
    const uint8_t *xb_base, size_t xb_stride,
    const uint16_t (*xb_sc)[512], const int32_t (*xb_sum_x7)[512],
    float *out, uint32_t out_stride, uint32_t r0, uint32_t r1, uint32_t t0, uint32_t rem_t
) {
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    for (uint32_t t = 0u; t < rem_t; t++) {
        uint32_t tok = t0 + t;
        const HVX_Vector *xt = (const HVX_Vector *)(xb_base + (size_t)tok * xb_stride);
        HVX_Vector xs_lo = *(const HVX_Vector *)&xb_sum_x7[tok][0];
        HVX_Vector xs_hi = *(const HVX_Vector *)&xb_sum_x7[tok][32];
        HVX_Vector xs_t  = *(const HVX_Vector *)&xb_sum_x7[tok][64];
        HVX_Vector xs_t2 = Q6_V_lo_W(Q6_W_vdeal_VVR(xs_t, xs_t, -64));
        HVX_Vector xsc0  = *(const HVX_Vector *)&xb_sc[tok][0];
        HVX_VectorPair xp0 = Q6_W_vdeal_VVR(xsc0, xsc0, -64);
        HVX_Vector xsc_lo = Q6_V_lo_W(xp0);
        HVX_Vector xsc_hi = Q6_V_hi_W(xp0);
        HVX_Vector xsc_t_raw = *(const HVX_Vector *)&xb_sc[tok][64];
        HVX_Vector xsc_t_32 = Q6_V_vand_VV(xsc_t_raw, Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 96));
        HVX_Vector xsc_t64  = Q6_V_vor_VV(xsc_t_32, Q6_V_vror_VR(xsc_t_32, 96));
        HVX_Vector xsc_t128 = Q6_V_vor_VV(xsc_t64, Q6_V_vror_VR(xsc_t64, 64));
        float *dst = out + (size_t)tok * out_stride;

        for (uint32_t r = r0; r < r1; r++) {
            const HVX_Vector *qr = (const HVX_Vector *)(lo2_base + (size_t)r * 640u);
            const uint8_t *hr = hi1_base + (size_t)r * 320u;
            const uint16_t *sr = sc_base + (size_t)r * 80u;
            HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hvx_load_unaligned(hr + 0u), v_0f);
            HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hvx_load_unaligned(hr + 128u), v_0f);
            HVX_VectorPair hpt = hvx_q3_unpack_hi1(q3st_load_partial_safe(hr + 256u, 64u), v_0f);

            HVX_Vector dl = hvx_q3_dot16(qr[0], Q6_V_lo_W(hp0), xt[0], xt[1], xt[2], xt[3], v_03, v_04, v_zero);
            dl = Q6_Vw_vadd_VwVw(dl, hvx_q3_dot16(qr[1], Q6_V_hi_W(hp0), xt[4], xt[5], xt[6], xt[7], v_03, v_04, v_zero));
            HVX_Vector dh = hvx_q3_dot16(qr[2], Q6_V_lo_W(hp1), xt[8], xt[9], xt[10], xt[11], v_03, v_04, v_zero);
            dh = Q6_Vw_vadd_VwVw(dh, hvx_q3_dot16(qr[3], Q6_V_hi_W(hp1), xt[12], xt[13], xt[14], xt[15], v_03, v_04, v_zero));
            HVX_Vector dt_raw = hvx_q3_dot16(qr[4], Q6_V_lo_W(hpt), xt[16], xt[17], xt[18], xt[19], v_03, v_04, v_zero);

            HVX_Vector ws0 = hvx_load_unaligned(sr);
            HVX_VectorPair wsp = Q6_W_vdeal_VVR(ws0, ws0, -64);
            HVX_Vector ws_t_32 = q3st_load_partial_safe(sr + 64u, 32u);
            HVX_Vector ws_t64  = Q6_V_vor_VV(ws_t_32, Q6_V_vror_VR(ws_t_32, 96));
            HVX_Vector ws_t128 = Q6_V_vor_VV(ws_t64, Q6_V_vror_VR(ws_t64, 64));

            HVX_Vector dl_s = Q3ST_SUB2X(dl, xs_lo);
            HVX_Vector dh_s = Q3ST_SUB2X(dh, xs_hi);
            HVX_Vector al = q3st_half_fold2(dl_s, dl_s, Q6_V_lo_W(wsp), xsc_lo, v_zero);
            HVX_Vector ah = q3st_half_fold2(dh_s, dh_s, Q6_V_hi_W(wsp), xsc_hi, v_zero);

            HVX_VectorPair pt = Q6_W_vdeal_VVR(dt_raw, dt_raw, -64);
            HVX_Vector dt = Q3ST_SUB2X(Q6_Vw_vadd_VwVw(Q6_V_lo_W(pt), Q6_V_hi_W(pt)), xs_t2);
            HVX_VectorPair eo = Q6_W_vdeal_VVR(dt, dt, -4);
            HVX_VectorPair sc_p = Q6_Wqf32_vmpy_VhfVhf(ws_t128, xsc_t128);
            HVX_Vector pe = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_p)));
            HVX_Vector po = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_p)));

            HVX_VectorPair q_lo = Q6_W_vdeal_VVR(al, al, -32);
            HVX_Vector q0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q_lo), pe), po);
            HVX_Vector q1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(q_lo), v_zero), v_zero);
            HVX_Vector q = q3st_merge_hi_fold(q0, q1, ah, ah, v_zero);
            HVX_Vector o = Q6_Vqf32_vadd_Vqf32Vqf32(q, Q6_V_vror_VR(q, 16));
            HVX_Vector h = Q6_Vqf32_vadd_Vqf32Vqf32(o, Q6_V_vror_VR(o, 8));
            HVX_Vector f = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(h, Q6_V_vror_VR(h, 4)));
            union { int32_t i; float f; } u;
            u.i = Q6_R_vextract_VR(f, 0);
            dst[r] = u.f;
        }
    }
}

// ============================================================================
// 7. Dedicated cols == 2048 Kernels (B=4 2x4, B=2 2x2, B=1 4x1 + Remainder)
// ============================================================================

__attribute__((noinline))
static void q3st_2048_2x4_blk32(
    const HVX_Vector * __restrict qv,
    const HVX_Vector * __restrict hv,
    const HVX_Vector * __restrict scv,
    q3st_thr_scratch_t * __restrict scr,
    float * __restrict out, uint32_t out_stride, uint32_t n_blocks32
) {
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    const HVX_Vector *xt0 = scr->act.a4.xt_p8[0];
    const HVX_Vector *xt1 = scr->act.a4.xt_p8[1];
    const HVX_Vector *xt2 = scr->act.a4.xt_p8[2];
    const HVX_Vector *xt3 = scr->act.a4.xt_p8[3];
    const HVX_Vector *sm  = &scr->act.a4.sb_meta[8];
    HVX_Vector * __restrict sb0 = scr->s_buf[0];
    HVX_Vector * __restrict sb1 = scr->s_buf[1];
    HVX_Vector * __restrict sb2 = scr->s_buf[2];
    HVX_Vector * __restrict sb3 = scr->s_buf[3];
    Q3ST_BARRIER_PTR2(sm, xt0);

    for (uint32_t blk = 0u; blk < n_blocks32; blk++) {
        Q3ST_NO_UNROLL
        for (uint32_t g2 = 0u; g2 < 16u; g2++) {
            const HVX_Vector *q0 = qv + g2 * 8u;
            const HVX_Vector *q1 = q0 + 4u;
            const HVX_Vector *hp = hv + g2 * 4u;
            HVX_VectorPair wsp = Q6_W_vdeal_VVR(scv[2u * g2 + 1u], scv[2u * g2], -64);
            HVX_Vector ws_lo = Q6_V_lo_W(wsp);
            HVX_Vector ws_hi = Q6_V_hi_W(wsp);
            HVX_Vector d00, d01, d02, d03, d10, d11, d12, d13;

            // Half 0 (j=0..1)
            HVX_VectorPair u0 = hvx_q3_unpack_hi1(hp[0], v_0f);
            HVX_VectorPair u2 = hvx_q3_unpack_hi1(hp[2], v_0f);
            {
                HVX_Vector p0 = q0[0], p1 = q1[0], h0 = Q6_V_lo_W(u0), h1 = Q6_V_lo_W(u2);
                Q3ST_DOT24_Q01_FIRST(p0, h0, p1, h1, -8);
                Q3ST_DOT24_Q23_ACC(p0, h0, p1, h1, -8);
            }
            {
                HVX_Vector p0 = q0[1], p1 = q1[1], h0 = Q6_V_hi_W(u0), h1 = Q6_V_hi_W(u2);
                Q3ST_DOT24_Q01_ACC(p0, h0, p1, h1, -4);
                Q3ST_DOT24_Q23_ACC(p0, h0, p1, h1, -4);
            }
            HVX_Vector al0, al1, al2, al3;
            {
                HVX_Vector xs;
                xs = sm[-8]; al0 = q3st_half_fold2(Q3ST_SUB2X(d00, xs), Q3ST_SUB2X(d10, xs), ws_lo, sm[-4], v_zero);
                xs = sm[-7]; al1 = q3st_half_fold2(Q3ST_SUB2X(d01, xs), Q3ST_SUB2X(d11, xs), ws_lo, sm[-3], v_zero);
                xs = sm[-6]; al2 = q3st_half_fold2(Q3ST_SUB2X(d02, xs), Q3ST_SUB2X(d12, xs), ws_lo, sm[-2], v_zero);
                xs = sm[-5]; al3 = q3st_half_fold2(Q3ST_SUB2X(d03, xs), Q3ST_SUB2X(d13, xs), ws_lo, sm[-1], v_zero);
            }
            Q3ST_BARRIER_PTR2(q0, q1);

            // Half 1 (j=2..3)
            HVX_VectorPair u1 = hvx_q3_unpack_hi1(hp[1], v_0f);
            HVX_VectorPair u3 = hvx_q3_unpack_hi1(hp[3], v_0f);
            {
                HVX_Vector p0 = q0[2], p1 = q1[2], h0 = Q6_V_lo_W(u1), h1 = Q6_V_lo_W(u3);
                Q3ST_DOT24_Q01_FIRST(p0, h0, p1, h1, 0);
                Q3ST_DOT24_Q23_ACC(p0, h0, p1, h1, 0);
            }
            {
                HVX_Vector p0 = q0[3], p1 = q1[3], h0 = Q6_V_hi_W(u1), h1 = Q6_V_hi_W(u3);
                Q3ST_DOT24_Q01_ACC(p0, h0, p1, h1, 4);
                Q3ST_DOT24_Q23_ACC(p0, h0, p1, h1, 4);
            }
            {
                HVX_Vector xs, ah;
                xs = sm[0]; ah = q3st_half_fold2(Q3ST_SUB2X(d00, xs), Q3ST_SUB2X(d10, xs), ws_hi, sm[4], v_zero);
                sb0[g2] = Q6_Vqf32_vadd_Vqf32Vqf32(al0, ah);
                xs = sm[1]; ah = q3st_half_fold2(Q3ST_SUB2X(d01, xs), Q3ST_SUB2X(d11, xs), ws_hi, sm[5], v_zero);
                sb1[g2] = Q6_Vqf32_vadd_Vqf32Vqf32(al1, ah);
                xs = sm[2]; ah = q3st_half_fold2(Q3ST_SUB2X(d02, xs), Q3ST_SUB2X(d12, xs), ws_hi, sm[6], v_zero);
                sb2[g2] = Q6_Vqf32_vadd_Vqf32Vqf32(al2, ah);
                xs = sm[3]; ah = q3st_half_fold2(Q3ST_SUB2X(d03, xs), Q3ST_SUB2X(d13, xs), ws_hi, sm[7], v_zero);
                sb3[g2] = Q6_Vqf32_vadd_Vqf32Vqf32(al3, ah);
            }
        }

        for (uint32_t t = 0u; t < 4u; t++) {
            const HVX_Vector *sb = scr->s_buf[t];
            HVX_Vector o0 = q3st_fold16(q3st_fold32(sb[0], sb[1]),   q3st_fold32(sb[2], sb[3]));
            HVX_Vector o1 = q3st_fold16(q3st_fold32(sb[4], sb[5]),   q3st_fold32(sb[6], sb[7]));
            HVX_Vector o2 = q3st_fold16(q3st_fold32(sb[8], sb[9]),   q3st_fold32(sb[10], sb[11]));
            HVX_Vector o3 = q3st_fold16(q3st_fold32(sb[12], sb[13]), q3st_fold32(sb[14], sb[15]));
            hvx_store_unaligned(out + (size_t)t * out_stride + (blk << 5),
                q3st_fold4_sf(q3st_fold8(o0, o1), q3st_fold8(o2, o3)));
        }
        qv += 128u;
        hv += 64u;
        scv += 32u;
    }
}

__attribute__((noinline))
static void q3st_2048_2x2_blk32(
    const HVX_Vector * __restrict qv,
    const HVX_Vector * __restrict hv,
    const HVX_Vector * __restrict scv,
    q3st_thr_scratch_t * __restrict scr,
    float * __restrict out, uint32_t out_stride, uint32_t n_blocks32
) {
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    const HVX_Vector *xt0 = scr->act.a2.xt_p8[0];
    const HVX_Vector *xt1 = scr->act.a2.xt_p8[1];
    const HVX_Vector *sm  = &scr->act.a2.sb_meta[0];
    HVX_Vector * __restrict sb0 = scr->s_buf[0];
    HVX_Vector * __restrict sb1 = scr->s_buf[1];
    Q3ST_BARRIER_PTR2(sm, xt0);

    for (uint32_t blk = 0u; blk < n_blocks32; blk++) {
        Q3ST_NO_UNROLL
        for (uint32_t g2 = 0u; g2 < 16u; g2++) {
            const HVX_Vector *q0 = qv + g2 * 8u;
            const HVX_Vector *q1 = q0 + 4u;
            const HVX_Vector *hp = hv + g2 * 4u;
            HVX_VectorPair wsp = Q6_W_vdeal_VVR(scv[2u * g2 + 1u], scv[2u * g2], -64);
            HVX_Vector ws_lo = Q6_V_lo_W(wsp), ws_hi = Q6_V_hi_W(wsp);
            HVX_Vector d00, d01, d10, d11;

            HVX_VectorPair u0 = hvx_q3_unpack_hi1(hp[0], v_0f);
            HVX_VectorPair u2 = hvx_q3_unpack_hi1(hp[2], v_0f);
            Q3ST_DOT22_FIRST(q0[0], Q6_V_lo_W(u0), q1[0], Q6_V_lo_W(u2), -8);
            Q3ST_DOT22_ACC(q0[1], Q6_V_hi_W(u0), q1[1], Q6_V_hi_W(u2), -4);
            HVX_Vector al0 = q3st_half_fold2(Q3ST_SUB2X(d00, sm[0]), Q3ST_SUB2X(d10, sm[0]), ws_lo, sm[2], v_zero);
            HVX_Vector al1 = q3st_half_fold2(Q3ST_SUB2X(d01, sm[1]), Q3ST_SUB2X(d11, sm[1]), ws_lo, sm[3], v_zero);
            Q3ST_BARRIER_PTR2(q0, q1);

            HVX_VectorPair u1 = hvx_q3_unpack_hi1(hp[1], v_0f);
            HVX_VectorPair u3 = hvx_q3_unpack_hi1(hp[3], v_0f);
            Q3ST_DOT22_FIRST(q0[2], Q6_V_lo_W(u1), q1[2], Q6_V_lo_W(u3), 0);
            Q3ST_DOT22_ACC(q0[3], Q6_V_hi_W(u1), q1[3], Q6_V_hi_W(u3), 4);
            HVX_Vector ah0 = q3st_half_fold2(Q3ST_SUB2X(d00, sm[4]), Q3ST_SUB2X(d10, sm[4]), ws_hi, sm[6], v_zero);
            HVX_Vector ah1 = q3st_half_fold2(Q3ST_SUB2X(d01, sm[5]), Q3ST_SUB2X(d11, sm[5]), ws_hi, sm[7], v_zero);
            sb0[g2] = Q6_Vqf32_vadd_Vqf32Vqf32(al0, ah0);
            sb1[g2] = Q6_Vqf32_vadd_Vqf32Vqf32(al1, ah1);
        }

        for (uint32_t t = 0u; t < 2u; t++) {
            const HVX_Vector *sb = scr->s_buf[t];
            HVX_Vector o0 = q3st_fold16(q3st_fold32(sb[0], sb[1]),   q3st_fold32(sb[2], sb[3]));
            HVX_Vector o1 = q3st_fold16(q3st_fold32(sb[4], sb[5]),   q3st_fold32(sb[6], sb[7]));
            HVX_Vector o2 = q3st_fold16(q3st_fold32(sb[8], sb[9]),   q3st_fold32(sb[10], sb[11]));
            HVX_Vector o3 = q3st_fold16(q3st_fold32(sb[12], sb[13]), q3st_fold32(sb[14], sb[15]));
            hvx_store_unaligned(out + (size_t)t * out_stride + (blk << 5),
                q3st_fold4_sf(q3st_fold8(o0, o1), q3st_fold8(o2, o3)));
        }
        qv += 128u;
        hv += 64u;
        scv += 32u;
    }
}

__attribute__((noinline))
static void q3st_2048_4x1_blk32(
    const HVX_Vector * __restrict qv,
    const HVX_Vector * __restrict hv,
    const HVX_Vector * __restrict scv,
    q3st_thr_scratch_t * __restrict scr,
    float * __restrict out, uint32_t n_blocks32
) {
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    const HVX_Vector *xt0 = scr->act.a1.xt_p8;
    const HVX_Vector *sm  = &scr->act.a1.sb_meta[0];
    HVX_Vector * __restrict q_buf = scr->s_buf[0];
    Q3ST_BARRIER_PTR2(sm, xt0);

    for (uint32_t blk = 0u; blk < n_blocks32; blk++) {
        Q3ST_NO_UNROLL
        for (uint32_t g4 = 0u; g4 < 8u; g4++) {
            const HVX_Vector *q0 = qv + g4 * 16u;
            const HVX_Vector *q1 = q0 + 4u;
            const HVX_Vector *q2 = q0 + 8u;
            const HVX_Vector *q3 = q0 + 12u;
            const HVX_Vector *hp = hv + g4 * 8u;
            HVX_VectorPair wp01 = Q6_W_vdeal_VVR(scv[4u * g4 + 1u], scv[4u * g4 + 0u], -64);
            HVX_VectorPair wp23 = Q6_W_vdeal_VVR(scv[4u * g4 + 3u], scv[4u * g4 + 2u], -64);
            HVX_Vector d0, d1, d2, d3;

            HVX_VectorPair u0 = hvx_q3_unpack_hi1(hp[0], v_0f);
            HVX_VectorPair u2 = hvx_q3_unpack_hi1(hp[2], v_0f);
            HVX_VectorPair u4 = hvx_q3_unpack_hi1(hp[4], v_0f);
            HVX_VectorPair u6 = hvx_q3_unpack_hi1(hp[6], v_0f);
            Q3ST_DOT41_STEP_FIRST(q0[0], Q6_V_lo_W(u0), q1[0], Q6_V_lo_W(u2), q2[0], Q6_V_lo_W(u4), q3[0], Q6_V_lo_W(u6), xt0, -8);
            Q3ST_DOT41_STEP_ACC(q0[1], Q6_V_hi_W(u0), q1[1], Q6_V_hi_W(u2), q2[1], Q6_V_hi_W(u4), q3[1], Q6_V_hi_W(u6), xt0, -4);
            HVX_Vector xs_lo = sm[0], xsc_lo = sm[1];
            HVX_Vector al01 = q3st_half_fold2(Q3ST_SUB2X(d0, xs_lo), Q3ST_SUB2X(d1, xs_lo), Q6_V_lo_W(wp01), xsc_lo, v_zero);
            HVX_Vector al23 = q3st_half_fold2(Q3ST_SUB2X(d2, xs_lo), Q3ST_SUB2X(d3, xs_lo), Q6_V_lo_W(wp23), xsc_lo, v_zero);
            Q3ST_BARRIER_PTR4(q0, q1, q2, q3);

            HVX_VectorPair u1 = hvx_q3_unpack_hi1(hp[1], v_0f);
            HVX_VectorPair u3 = hvx_q3_unpack_hi1(hp[3], v_0f);
            HVX_VectorPair u5 = hvx_q3_unpack_hi1(hp[5], v_0f);
            HVX_VectorPair u7 = hvx_q3_unpack_hi1(hp[7], v_0f);
            Q3ST_DOT41_STEP_FIRST(q0[2], Q6_V_lo_W(u1), q1[2], Q6_V_lo_W(u3), q2[2], Q6_V_lo_W(u5), q3[2], Q6_V_lo_W(u7), xt0, 0);
            Q3ST_DOT41_STEP_ACC(q0[3], Q6_V_hi_W(u1), q1[3], Q6_V_hi_W(u3), q2[3], Q6_V_hi_W(u5), q3[3], Q6_V_hi_W(u7), xt0, 4);
            HVX_Vector xs_hi = sm[2], xsc_hi = sm[3];
            HVX_Vector ah01 = q3st_half_fold2(Q3ST_SUB2X(d0, xs_hi), Q3ST_SUB2X(d1, xs_hi), Q6_V_hi_W(wp01), xsc_hi, v_zero);
            HVX_Vector ah23 = q3st_half_fold2(Q3ST_SUB2X(d2, xs_hi), Q3ST_SUB2X(d3, xs_hi), Q6_V_hi_W(wp23), xsc_hi, v_zero);
            q_buf[g4] = q3st_fold32(Q6_Vqf32_vadd_Vqf32Vqf32(al01, ah01), Q6_Vqf32_vadd_Vqf32Vqf32(al23, ah23));
        }

        HVX_Vector o0 = q3st_fold16(q_buf[0], q_buf[1]);
        HVX_Vector o1 = q3st_fold16(q_buf[2], q_buf[3]);
        HVX_Vector o2 = q3st_fold16(q_buf[4], q_buf[5]);
        HVX_Vector o3 = q3st_fold16(q_buf[6], q_buf[7]);
        hvx_store_unaligned(out + (blk << 5), q3st_fold4_sf(q3st_fold8(o0, o1), q3st_fold8(o2, o3)));
        qv += 128u;
        hv += 64u;
        scv += 32u;
    }
}

__attribute__((noinline))
static void q3st_2048_rem(
    const uint8_t *lo2_base, const uint8_t *hi1_base, const uint16_t *sc_base,
    const uint8_t *xb_base, size_t xb_stride,
    const uint16_t (*xb_sc)[512], const int32_t (*xb_sum_x7)[512],
    float *out, uint32_t out_stride, uint32_t r0, uint32_t r1, uint32_t t0, uint32_t rem_t
) {
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    for (uint32_t t = 0u; t < rem_t; t++) {
        uint32_t tok = t0 + t;
        const HVX_Vector *xt = (const HVX_Vector *)(xb_base + (size_t)tok * xb_stride);
        HVX_Vector xs_lo = *(const HVX_Vector *)&xb_sum_x7[tok][0];
        HVX_Vector xs_hi = *(const HVX_Vector *)&xb_sum_x7[tok][32];
        HVX_Vector xsc0  = *(const HVX_Vector *)&xb_sc[tok][0];
        HVX_VectorPair xp = Q6_W_vdeal_VVR(xsc0, xsc0, -64);
        HVX_Vector xsc_lo = Q6_V_lo_W(xp);
        HVX_Vector xsc_hi = Q6_V_hi_W(xp);
        float *dst = out + (size_t)tok * out_stride;

        for (uint32_t r = r0; r < r1; r++) {
            const HVX_Vector *qr = (const HVX_Vector *)(lo2_base + (size_t)r * 512u);
            const HVX_Vector *hr = (const HVX_Vector *)(hi1_base + (size_t)r * 256u);
            HVX_Vector ws = hvx_load_unaligned(sc_base + (size_t)r * 64u);
            HVX_VectorPair wsp = Q6_W_vdeal_VVR(ws, ws, -64);
            HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hr[0], v_0f);
            HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hr[1], v_0f);
            HVX_Vector dl = hvx_q3_dot16(qr[0], Q6_V_lo_W(hp0), xt[0], xt[1], xt[2], xt[3], v_03, v_04, v_zero);
            dl = Q6_Vw_vadd_VwVw(dl, hvx_q3_dot16(qr[1], Q6_V_hi_W(hp0), xt[4], xt[5], xt[6], xt[7], v_03, v_04, v_zero));
            HVX_Vector dh = hvx_q3_dot16(qr[2], Q6_V_lo_W(hp1), xt[8], xt[9], xt[10], xt[11], v_03, v_04, v_zero);
            dh = Q6_Vw_vadd_VwVw(dh, hvx_q3_dot16(qr[3], Q6_V_hi_W(hp1), xt[12], xt[13], xt[14], xt[15], v_03, v_04, v_zero));
            HVX_Vector dl_s = Q3ST_SUB2X(dl, xs_lo);
            HVX_Vector dh_s = Q3ST_SUB2X(dh, xs_hi);
            HVX_Vector al = q3st_half_fold2(dl_s, dl_s, Q6_V_lo_W(wsp), xsc_lo, v_zero);
            HVX_Vector ah = q3st_half_fold2(dh_s, dh_s, Q6_V_hi_W(wsp), xsc_hi, v_zero);
            HVX_Vector s = Q6_Vqf32_vadd_Vqf32Vqf32(al, ah);
            q3st_reduce2_store(s, dst + r, 1u);
        }
    }
}

// ============================================================================
// 8. Dedicated cols == 1536 Kernels (B=4 2x4, B=2 2x2, B=1 4x1 + Remainder)
// ============================================================================
// 48 groups/row = 1 blk32 (groups 0..31) + 1 tail16 (groups 32..47).
// Scales: 96 B/row -> 4 rows = 384 B = 3 exact aligned vectors sv[0..2] (0 over-read).
// hi1: 192 B/row -> 2 rows = 384 B = 3 exact aligned vectors hp[0..2]:
//   hp[0] -> (r0_b0_w0, r0_b0_w1), hp[1] -> (r0_t, r1_b0_w0), hp[2] -> (r1_b0_w1, r1_t).

static __attribute__((always_inline)) inline void q3st_1536_unpack_scales32(
    const HVX_Vector * __restrict scv, HVX_Vector * __restrict wsa,
    HVX_Vector v_m0, HVX_Vector v_m1
) {
    Q3ST_NO_UNROLL
    for (uint32_t k = 0u; k < 8u; k++) {
        const HVX_Vector *sv = scv + k * 3u;
        HVX_Vector s0 = sv[0], s1 = sv[1], s2 = sv[2];
        HVX_Vector r1_lo = Q6_V_valign_VVR(s1, s0, 96);
        HVX_Vector r2_lo = Q6_V_vror_VR(s1, 64);
        HVX_Vector r3_lo = Q6_V_vror_VR(s2, 32);
        uint32_t b0 = 4u * k;
        wsa[b0 + 0u] = Q6_V_lo_W(Q6_W_vdeal_VVR(r1_lo, s0, -64));
        HVX_Vector t01 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_V_vror_VR(s0, 64), v_m0), Q6_V_vand_VV(s1, v_m1));
        wsa[b0 + 1u] = Q6_V_vor_VV(t01, Q6_V_vror_VR(t01, 64));
        wsa[b0 + 2u] = Q6_V_lo_W(Q6_W_vdeal_VVR(r3_lo, r2_lo, -64));
        HVX_Vector t23 = Q6_V_vor_VV(Q6_V_vand_VV(s2, v_m0), Q6_V_vand_VV(Q6_V_vror_VR(s2, 64), v_m1));
        wsa[b0 + 3u] = Q6_V_vor_VV(t23, Q6_V_vror_VR(t23, 64));
    }
}

__attribute__((noinline))
static void q3st_1536_2x4_blk32(
    const HVX_Vector * __restrict qv,
    const HVX_Vector * __restrict hv,
    const HVX_Vector * __restrict scv,
    q3st_thr_scratch_t * __restrict scr,
    float * __restrict out, uint32_t out_stride, uint32_t n_blocks32, uint32_t store_t3
) {
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_m0 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 96);
    HVX_Vector v_m1 = Q6_V_vror_VR(v_m0, 96);

    const HVX_Vector *xt0 = scr->act.a4.xt_p8[0];
    const HVX_Vector *xt1 = scr->act.a4.xt_p8[1];
    const HVX_Vector *xt2 = scr->act.a4.xt_p8[2];
    const HVX_Vector *xt3 = scr->act.a4.xt_p8[3];
    const HVX_Vector *sm  = &scr->act.a4.sb_meta[8];
    const HVX_Vector *xtt = &scr->act.a4.xt_tail[8];
    const HVX_Vector *tm  = &scr->act.a4.tail_meta[0];
    HVX_Vector * __restrict wsa = scr->wsa;
    HVX_Vector * __restrict tq0 = scr->s_buf[0];
    HVX_Vector * __restrict tq1 = scr->s_buf[1];
    Q3ST_BARRIER_PTR3(sm, xtt, tm);

    for (uint32_t blk = 0u; blk < n_blocks32; blk++) {
        q3st_1536_unpack_scales32(scv, wsa, v_m0, v_m1);

        Q3ST_NO_UNROLL
        for (uint32_t g2 = 0u; g2 < 16u; g2++) {
            const HVX_Vector *q0 = qv + g2 * 6u;
            const HVX_Vector *q1 = q0 + 3u;
            const HVX_Vector *hp = hv + g2 * 3u;
            HVX_Vector d00, d01, d02, d03, d10, d11, d12, d13;

            HVX_VectorPair u0 = hvx_q3_unpack_hi1(hp[0], v_0f);
            HVX_VectorPair u1 = hvx_q3_unpack_hi1(hp[1], v_0f);
            HVX_VectorPair u2 = hvx_q3_unpack_hi1(hp[2], v_0f);
            HVX_Vector hb_r0_t = Q6_V_lo_W(u1);
            HVX_Vector hb_r1_t = Q6_V_hi_W(u2);
            {
                HVX_Vector p0 = q0[0], p1 = q1[0], h0 = Q6_V_lo_W(u0), h1 = Q6_V_hi_W(u1);
                Q3ST_DOT24_Q01_FIRST(p0, h0, p1, h1, -8);
                Q3ST_DOT24_Q23_ACC(p0, h0, p1, h1, -8);
            }
            {
                HVX_Vector p0 = q0[1], p1 = q1[1], h0 = Q6_V_hi_W(u0), h1 = Q6_V_lo_W(u2);
                Q3ST_DOT24_Q01_ACC(p0, h0, p1, h1, -4);
                Q3ST_DOT24_Q23_ACC(p0, h0, p1, h1, -4);
            }
            HVX_Vector q0_01, q1_01, q0_23, q1_23;
            {
                HVX_Vector ws_lo = wsa[2u * g2 + 0u];
                HVX_Vector xs;
                xs = sm[-8]; HVX_Vector al0 = q3st_half_fold2(Q3ST_SUB2X(d00, xs), Q3ST_SUB2X(d10, xs), ws_lo, sm[-4], v_zero);
                xs = sm[-7]; HVX_Vector al1 = q3st_half_fold2(Q3ST_SUB2X(d01, xs), Q3ST_SUB2X(d11, xs), ws_lo, sm[-3], v_zero);
                HVX_VectorPair ql01 = Q6_W_vdeal_VVR(al1, al0, -32);
                q0_01 = Q6_V_lo_W(ql01); q1_01 = Q6_V_hi_W(ql01);
                xs = sm[-6]; HVX_Vector al2 = q3st_half_fold2(Q3ST_SUB2X(d02, xs), Q3ST_SUB2X(d12, xs), ws_lo, sm[-2], v_zero);
                xs = sm[-5]; HVX_Vector al3 = q3st_half_fold2(Q3ST_SUB2X(d03, xs), Q3ST_SUB2X(d13, xs), ws_lo, sm[-1], v_zero);
                HVX_VectorPair ql23 = Q6_W_vdeal_VVR(al3, al2, -32);
                q0_23 = Q6_V_lo_W(ql23); q1_23 = Q6_V_hi_W(ql23);
            }
            Q3ST_BARRIER_PTR2(q0, q1);

            {
                HVX_Vector p0 = q0[2], p1 = q1[2];
                Q3ST_DOTT24_Q01_FIRST(p0, hb_r0_t, p1, hb_r1_t);
                Q3ST_DOTT24_Q23_ACC(p0, hb_r0_t, p1, hb_r1_t);
            }
            HVX_Vector ws_t = wsa[2u * g2 + 1u];
            {
                HVX_VectorPair p0 = Q6_W_vdeal_VVR(d10, d00, -64);
                HVX_VectorPair p1 = Q6_W_vdeal_VVR(d11, d01, -64);
                HVX_Vector dt0 = Q3ST_SUB2X(Q6_Vw_vadd_VwVw(Q6_V_lo_W(p0), Q6_V_hi_W(p0)), tm[0]);
                HVX_Vector dt1 = Q3ST_SUB2X(Q6_Vw_vadd_VwVw(Q6_V_lo_W(p1), Q6_V_hi_W(p1)), tm[1]);
                HVX_VectorPair eo = Q6_W_vdeal_VVR(dt1, dt0, -4);
                HVX_VectorPair sc_p = Q6_Wqf32_vmpy_VhfVhf(ws_t, tm[4]);
                HVX_Vector pe = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_p)));
                HVX_Vector po = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_p)));
                HVX_Vector at = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(v_zero, pe), po);
                HVX_Vector s0 = Q6_Vqf32_vadd_Vqf32Vqf32(q0_01, at);
                HVX_Vector s1 = Q6_Vqf32_vadd_Vqf32Vqf32(q1_01, v_zero);
                tq0[g2] = Q6_Vqf32_vadd_Vqf32Vqf32(s0, s1);
            }
            {
                HVX_VectorPair p2 = Q6_W_vdeal_VVR(d12, d02, -64);
                HVX_VectorPair p3 = Q6_W_vdeal_VVR(d13, d03, -64);
                HVX_Vector dt2 = Q3ST_SUB2X(Q6_Vw_vadd_VwVw(Q6_V_lo_W(p2), Q6_V_hi_W(p2)), tm[2]);
                HVX_Vector dt3 = Q3ST_SUB2X(Q6_Vw_vadd_VwVw(Q6_V_lo_W(p3), Q6_V_hi_W(p3)), tm[3]);
                HVX_VectorPair eo = Q6_W_vdeal_VVR(dt3, dt2, -4);
                HVX_VectorPair sc_p = Q6_Wqf32_vmpy_VhfVhf(ws_t, tm[5]);
                HVX_Vector pe = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_p)));
                HVX_Vector po = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_p)));
                HVX_Vector at = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(v_zero, pe), po);
                HVX_Vector s0 = Q6_Vqf32_vadd_Vqf32Vqf32(q0_23, at);
                HVX_Vector s1 = Q6_Vqf32_vadd_Vqf32Vqf32(q1_23, v_zero);
                tq1[g2] = Q6_Vqf32_vadd_Vqf32Vqf32(s0, s1);
            }
        }

        HVX_Vector * __restrict qa = wsa;
        HVX_Vector * __restrict qb = wsa + 8u;
        for (uint32_t pair_t = 0u; pair_t < 2u; pair_t++) {
            const HVX_Vector *tq = scr->s_buf[pair_t];
            for (uint32_t k = 0u; k < 8u; k++) {
                HVX_VectorPair p = Q6_W_vdeal_VVR(tq[2u * k + 1u], tq[2u * k], -64);
                qa[k] = Q6_V_lo_W(p); qb[k] = Q6_V_hi_W(p);
            }
            HVX_Vector o0 = q3st_fold16(qa[0], qa[1]), o1 = q3st_fold16(qa[2], qa[3]);
            HVX_Vector o2 = q3st_fold16(qa[4], qa[5]), o3 = q3st_fold16(qa[6], qa[7]);
            hvx_store_unaligned(out + (size_t)(pair_t * 2u + 0u) * out_stride + (blk << 5),
                q3st_fold4_sf(q3st_fold8(o0, o1), q3st_fold8(o2, o3)));
            if (store_t3 || pair_t == 0u) {
                o0 = q3st_fold16(qb[0], qb[1]); o1 = q3st_fold16(qb[2], qb[3]);
                o2 = q3st_fold16(qb[4], qb[5]); o3 = q3st_fold16(qb[6], qb[7]);
                hvx_store_unaligned(out + (size_t)(pair_t * 2u + 1u) * out_stride + (blk << 5),
                    q3st_fold4_sf(q3st_fold8(o0, o1), q3st_fold8(o2, o3)));
            }
        }
        qv += 96u;
        hv += 48u;
        scv += 24u;
    }
}

__attribute__((noinline))
static void q3st_1536_2x2_blk32(
    const HVX_Vector * __restrict qv,
    const HVX_Vector * __restrict hv,
    const HVX_Vector * __restrict scv,
    q3st_thr_scratch_t * __restrict scr,
    float * __restrict out, uint32_t out_stride, uint32_t n_blocks32
) {
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_m0 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 96);
    HVX_Vector v_m1 = Q6_V_vror_VR(v_m0, 96);

    const HVX_Vector *xt0 = scr->act.a2.xt_p8[0];
    const HVX_Vector *xt1 = scr->act.a2.xt_p8[1];
    const HVX_Vector *sm  = &scr->act.a2.sb_meta[0];
    const HVX_Vector *xtt = &scr->act.a2.xt_tail[0];
    const HVX_Vector *tm  = &scr->act.a2.tail_meta[0];
    HVX_Vector * __restrict wsa = scr->wsa;
    HVX_Vector * __restrict tq0 = scr->s_buf[0];
    Q3ST_BARRIER_PTR3(sm, xtt, tm);

    for (uint32_t blk = 0u; blk < n_blocks32; blk++) {
        q3st_1536_unpack_scales32(scv, wsa, v_m0, v_m1);

        Q3ST_NO_UNROLL
        for (uint32_t g2 = 0u; g2 < 16u; g2++) {
            const HVX_Vector *q0 = qv + g2 * 6u;
            const HVX_Vector *q1 = q0 + 3u;
            const HVX_Vector *hp = hv + g2 * 3u;
            HVX_Vector d00, d01, d10, d11;

            HVX_VectorPair u0 = hvx_q3_unpack_hi1(hp[0], v_0f);
            HVX_VectorPair u1 = hvx_q3_unpack_hi1(hp[1], v_0f);
            HVX_VectorPair u2 = hvx_q3_unpack_hi1(hp[2], v_0f);
            Q3ST_DOT22_FIRST(q0[0], Q6_V_lo_W(u0), q1[0], Q6_V_hi_W(u1), -8);
            Q3ST_DOT22_ACC(q0[1], Q6_V_hi_W(u0), q1[1], Q6_V_lo_W(u2), -4);
            HVX_Vector ws_lo = wsa[2u * g2 + 0u];
            HVX_Vector al0 = q3st_half_fold2(Q3ST_SUB2X(d00, sm[0]), Q3ST_SUB2X(d10, sm[0]), ws_lo, sm[2], v_zero);
            HVX_Vector al1 = q3st_half_fold2(Q3ST_SUB2X(d01, sm[1]), Q3ST_SUB2X(d11, sm[1]), ws_lo, sm[3], v_zero);
            HVX_VectorPair ql01 = Q6_W_vdeal_VVR(al1, al0, -32);
            Q3ST_BARRIER_PTR2(q0, q1);

            Q3ST_DOTT22_FIRST(q0[2], Q6_V_lo_W(u1), q1[2], Q6_V_hi_W(u2));
            HVX_Vector ws_t = wsa[2u * g2 + 1u];
            HVX_VectorPair p0 = Q6_W_vdeal_VVR(d10, d00, -64);
            HVX_VectorPair p1 = Q6_W_vdeal_VVR(d11, d01, -64);
            HVX_Vector dt0 = Q3ST_SUB2X(Q6_Vw_vadd_VwVw(Q6_V_lo_W(p0), Q6_V_hi_W(p0)), tm[0]);
            HVX_Vector dt1 = Q3ST_SUB2X(Q6_Vw_vadd_VwVw(Q6_V_lo_W(p1), Q6_V_hi_W(p1)), tm[1]);
            HVX_VectorPair eo = Q6_W_vdeal_VVR(dt1, dt0, -4);
            HVX_VectorPair sc_p = Q6_Wqf32_vmpy_VhfVhf(ws_t, tm[2]);
            HVX_Vector pe = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_p)));
            HVX_Vector po = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_p)));
            HVX_Vector at = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(v_zero, pe), po);
            HVX_Vector s0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(ql01), at);
            HVX_Vector s1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(ql01), v_zero);
            tq0[g2] = Q6_Vqf32_vadd_Vqf32Vqf32(s0, s1);
        }

        HVX_Vector * __restrict qa = wsa;
        HVX_Vector * __restrict qb = wsa + 8u;
        for (uint32_t k = 0u; k < 8u; k++) {
            HVX_VectorPair p = Q6_W_vdeal_VVR(tq0[2u * k + 1u], tq0[2u * k], -64);
            qa[k] = Q6_V_lo_W(p); qb[k] = Q6_V_hi_W(p);
        }
        HVX_Vector o0 = q3st_fold16(qa[0], qa[1]), o1 = q3st_fold16(qa[2], qa[3]);
        HVX_Vector o2 = q3st_fold16(qa[4], qa[5]), o3 = q3st_fold16(qa[6], qa[7]);
        hvx_store_unaligned(out + (blk << 5),
            q3st_fold4_sf(q3st_fold8(o0, o1), q3st_fold8(o2, o3)));
        o0 = q3st_fold16(qb[0], qb[1]); o1 = q3st_fold16(qb[2], qb[3]);
        o2 = q3st_fold16(qb[4], qb[5]); o3 = q3st_fold16(qb[6], qb[7]);
        hvx_store_unaligned(out + (size_t)out_stride + (blk << 5),
            q3st_fold4_sf(q3st_fold8(o0, o1), q3st_fold8(o2, o3)));

        qv += 96u;
        hv += 48u;
        scv += 24u;
    }
}

__attribute__((noinline))
static void q3st_1536_4x1_blk32(
    const HVX_Vector * __restrict qv,
    const HVX_Vector * __restrict hv,
    const HVX_Vector * __restrict scv,
    q3st_thr_scratch_t * __restrict scr,
    float * __restrict out, uint32_t n_blocks32
) {
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_m0 = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 96);
    HVX_Vector v_m1 = Q6_V_vror_VR(v_m0, 96);

    const HVX_Vector *xt0 = scr->act.a1.xt_p8;
    const HVX_Vector *sm  = &scr->act.a1.sb_meta[0];
    const HVX_Vector *xtt = &scr->act.a1.xt_tail[0];
    const HVX_Vector *tm  = &scr->act.a1.tail_meta[0];
    HVX_Vector * __restrict wsa = scr->wsa;
    HVX_Vector * __restrict q_buf = scr->s_buf[0];
    Q3ST_BARRIER_PTR3(sm, xtt, tm);

    for (uint32_t blk = 0u; blk < n_blocks32; blk++) {
        q3st_1536_unpack_scales32(scv, wsa, v_m0, v_m1);

        Q3ST_NO_UNROLL
        for (uint32_t g4 = 0u; g4 < 8u; g4++) {
            const HVX_Vector *q0 = qv + g4 * 12u;
            const HVX_Vector *q1 = q0 + 3u;
            const HVX_Vector *q2 = q0 + 6u;
            const HVX_Vector *q3 = q0 + 9u;
            const HVX_Vector *hp = hv + g4 * 6u;
            HVX_Vector d0, d1, d2, d3;

            HVX_VectorPair u0 = hvx_q3_unpack_hi1(hp[0], v_0f);
            HVX_VectorPair u1 = hvx_q3_unpack_hi1(hp[1], v_0f);
            HVX_VectorPair u2 = hvx_q3_unpack_hi1(hp[2], v_0f);
            HVX_VectorPair u3 = hvx_q3_unpack_hi1(hp[3], v_0f);
            HVX_VectorPair u4 = hvx_q3_unpack_hi1(hp[4], v_0f);
            HVX_VectorPair u5 = hvx_q3_unpack_hi1(hp[5], v_0f);
            Q3ST_DOT41_STEP_FIRST(q0[0], Q6_V_lo_W(u0), q1[0], Q6_V_hi_W(u1), q2[0], Q6_V_lo_W(u3), q3[0], Q6_V_hi_W(u4), xt0, -8);
            Q3ST_DOT41_STEP_ACC(q0[1], Q6_V_hi_W(u0), q1[1], Q6_V_lo_W(u2), q2[1], Q6_V_hi_W(u3), q3[1], Q6_V_lo_W(u5), xt0, -4);
            HVX_Vector xs_lo = sm[0], xsc_lo = sm[1];
            HVX_Vector al01 = q3st_half_fold2(Q3ST_SUB2X(d0, xs_lo), Q3ST_SUB2X(d1, xs_lo), wsa[4u * g4 + 0u], xsc_lo, v_zero);
            HVX_Vector al23 = q3st_half_fold2(Q3ST_SUB2X(d2, xs_lo), Q3ST_SUB2X(d3, xs_lo), wsa[4u * g4 + 2u], xsc_lo, v_zero);
            HVX_VectorPair ql = Q6_W_vdeal_VVR(al23, al01, -32);
            Q3ST_BARRIER_PTR4(q0, q1, q2, q3);

            Q3ST_DOT41_STEP_FIRST(q0[2], Q6_V_lo_W(u1), q1[2], Q6_V_hi_W(u2), q2[2], Q6_V_lo_W(u4), q3[2], Q6_V_hi_W(u5), xtt, 0);
            HVX_VectorPair p01 = Q6_W_vdeal_VVR(d1, d0, -64);
            HVX_VectorPair p23 = Q6_W_vdeal_VVR(d3, d2, -64);
            HVX_Vector dt01 = Q3ST_SUB2X(Q6_Vw_vadd_VwVw(Q6_V_lo_W(p01), Q6_V_hi_W(p01)), tm[0]);
            HVX_Vector dt23 = Q3ST_SUB2X(Q6_Vw_vadd_VwVw(Q6_V_lo_W(p23), Q6_V_hi_W(p23)), tm[0]);
            HVX_VectorPair eo = Q6_W_vdeal_VVR(dt23, dt01, -4);
            HVX_VectorPair ws_tp = Q6_W_vdeal_VVR(wsa[4u * g4 + 3u], wsa[4u * g4 + 1u], -64);
            HVX_VectorPair sc_p = Q6_Wqf32_vmpy_VhfVhf(Q6_V_lo_W(ws_tp), tm[1]);
            HVX_Vector pe = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_p)));
            HVX_Vector po = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_p)));
            HVX_Vector at = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(v_zero, pe), po);
            HVX_Vector s0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(ql), at);
            HVX_Vector s1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(ql), v_zero);
            q_buf[g4] = Q6_Vqf32_vadd_Vqf32Vqf32(s0, s1);
        }

        HVX_Vector o0 = q3st_fold16(q_buf[0], q_buf[1]);
        HVX_Vector o1 = q3st_fold16(q_buf[2], q_buf[3]);
        HVX_Vector o2 = q3st_fold16(q_buf[4], q_buf[5]);
        HVX_Vector o3 = q3st_fold16(q_buf[6], q_buf[7]);
        hvx_store_unaligned(out + (blk << 5), q3st_fold4_sf(q3st_fold8(o0, o1), q3st_fold8(o2, o3)));
        qv += 96u;
        hv += 48u;
        scv += 24u;
    }
}

__attribute__((noinline))
static void q3st_1536_rem(
    const uint8_t *lo2_base, const uint8_t *hi1_base, const uint16_t *sc_base,
    const uint8_t *xb_base, size_t xb_stride,
    const uint16_t (*xb_sc)[512], const int32_t (*xb_sum_x7)[512],
    float *out, uint32_t out_stride, uint32_t r0, uint32_t r1, uint32_t t0, uint32_t rem_t
) {
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    for (uint32_t t = 0u; t < rem_t; t++) {
        uint32_t tok = t0 + t;
        const HVX_Vector *xt = (const HVX_Vector *)(xb_base + (size_t)tok * xb_stride);
        HVX_Vector xs_lo = *(const HVX_Vector *)&xb_sum_x7[tok][0];
        HVX_Vector xs_hi = *(const HVX_Vector *)&xb_sum_x7[tok][32];
        HVX_Vector xsc0  = *(const HVX_Vector *)&xb_sc[tok][0];
        float *dst = out + (size_t)tok * out_stride;

        for (uint32_t r = r0; r < r1; r++) {
            const HVX_Vector *qr = (const HVX_Vector *)(lo2_base + (size_t)r * 384u);
            const uint8_t *hr = hi1_base + (size_t)r * 192u;
            const uint16_t *sr = sc_base + (size_t)r * 48u;
            HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hvx_load_unaligned(hr + 0u), v_0f);
            HVX_VectorPair hpt = hvx_q3_unpack_hi1(q3st_load_partial_safe(hr + 128u, 64u), v_0f);

            HVX_Vector dl = hvx_q3_dot16(qr[0], Q6_V_lo_W(hp0), xt[0], xt[1], xt[2], xt[3], v_03, v_04, v_zero);
            dl = Q6_Vw_vadd_VwVw(dl, hvx_q3_dot16(qr[1], Q6_V_hi_W(hp0), xt[4], xt[5], xt[6], xt[7], v_03, v_04, v_zero));
            dl = Q3ST_SUB2X(dl, xs_lo);

            HVX_Vector dt_raw = hvx_q3_dot16(qr[2], Q6_V_lo_W(hpt), xt[8], xt[9], xt[10], xt[11], v_03, v_04, v_zero);
            HVX_VectorPair pt = Q6_W_vdeal_VVR(v_zero, dt_raw, -64);
            HVX_Vector dh = Q6_Vw_vadd_VwVw(Q6_V_lo_W(pt), Q6_V_hi_W(pt));
            // dh[0..15] = dot(g=32..47), dh[16..31] = 0; xs_hi[16..31] == 0 (tail padded)
            dh = Q3ST_SUB2X(dh, xs_hi);

            HVX_Vector ws = q3st_load_partial_safe(sr, 96u);
            HVX_Vector acc = hvx_q3_fold64(v_zero, dl, dh, ws, xsc0);
            dst[r] = hvx_reduce_qf32_scalar(acc);
        }
    }
}

// ============================================================================
// 9. Generic Fallback (Any cols >= 512, cols % 512 == 0, Guard-Page Safe)
// ============================================================================

__attribute__((noinline))
static void q3st_generic_range(
    const uint8_t *lo2_base, const uint8_t *hi1_base, const uint16_t *sc_base,
    const uint8_t *xb_base, size_t xb_stride,
    const uint16_t (*xb_sc)[512], const int32_t (*xb_sum_x7)[512],
    float *out, uint32_t out_stride,
    uint32_t r0, uint32_t r1, uint32_t cols, uint32_t batch
) {
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_04 = Q6_Vb_vsplat_R(0x04);
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t lo2_stride = cols >> 2;
    uint32_t hi1_stride = cols >> 3;
    uint32_t n_groups   = cols >> 5;
    uint32_t n_g16      = cols >> 9;
    uint32_t n_sb64     = n_g16 >> 2;
    uint32_t rem_g16    = n_g16 & 3u;
    uint32_t rem_sc_bytes = rem_g16 << 5; // 0, 32, 64, 96

    for (uint32_t t = 0u; t < batch; t++) {
        const HVX_Vector *xt = (const HVX_Vector *)(xb_base + (size_t)t * xb_stride);
        const HVX_Vector *xsc_v = (const HVX_Vector *)xb_sc[t];
        const HVX_Vector *xsum_v = (const HVX_Vector *)xb_sum_x7[t];
        float *dst = out + (size_t)t * out_stride;

        for (uint32_t r = r0; r < r1; r++) {
            const HVX_Vector *qr = (const HVX_Vector *)(lo2_base + (size_t)r * lo2_stride);
            const uint8_t *hr = hi1_base + (size_t)r * hi1_stride;
            const uint16_t *sr = sc_base + (size_t)r * n_groups;
            HVX_Vector acc = v_zero;

            for (uint32_t sb = 0u; sb < n_sb64; sb++) {
                uint32_t q_off = sb << 2;
                uint32_t x_off = sb << 4;
                HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hvx_load_unaligned(hr + (size_t)(sb * 2u + 0u) * 128u), v_0f);
                HVX_VectorPair hp1 = hvx_q3_unpack_hi1(hvx_load_unaligned(hr + (size_t)(sb * 2u + 1u) * 128u), v_0f);

                HVX_Vector dl = hvx_q3_dot16(qr[q_off + 0u], Q6_V_lo_W(hp0), xt[x_off + 0u], xt[x_off + 1u], xt[x_off + 2u], xt[x_off + 3u], v_03, v_04, v_zero);
                dl = Q6_Vw_vadd_VwVw(dl, hvx_q3_dot16(qr[q_off + 1u], Q6_V_hi_W(hp0), xt[x_off + 4u], xt[x_off + 5u], xt[x_off + 6u], xt[x_off + 7u], v_03, v_04, v_zero));
                dl = Q3ST_SUB2X(dl, xsum_v[sb * 2u + 0u]);

                HVX_Vector dh = hvx_q3_dot16(qr[q_off + 2u], Q6_V_lo_W(hp1), xt[x_off + 8u], xt[x_off + 9u], xt[x_off + 10u], xt[x_off + 11u], v_03, v_04, v_zero);
                dh = Q6_Vw_vadd_VwVw(dh, hvx_q3_dot16(qr[q_off + 3u], Q6_V_hi_W(hp1), xt[x_off + 12u], xt[x_off + 13u], xt[x_off + 14u], xt[x_off + 15u], v_03, v_04, v_zero));
                dh = Q3ST_SUB2X(dh, xsum_v[sb * 2u + 1u]);

                HVX_Vector ws = hvx_load_unaligned(sr + (sb << 6));
                acc = hvx_q3_fold64(acc, dl, dh, ws, xsc_v[sb]);
            }

            if (rem_g16 > 0u) {
                uint32_t q_off = n_sb64 << 2;
                uint32_t x_off = n_sb64 << 4;
                const uint8_t *ht = hr + (size_t)(n_sb64 * 2u) * 128u;
                HVX_Vector dl = v_zero, dh = v_zero;

                if (rem_g16 == 1u) {
                    HVX_VectorPair hpt = hvx_q3_unpack_hi1(q3st_load_partial_safe(ht, 64u), v_0f);
                    HVX_Vector dt_raw = hvx_q3_dot16(qr[q_off], Q6_V_lo_W(hpt), xt[x_off + 0u], xt[x_off + 1u], xt[x_off + 2u], xt[x_off + 3u], v_03, v_04, v_zero);
                    HVX_VectorPair pt = Q6_W_vdeal_VVR(v_zero, dt_raw, -64);
                    dl = Q3ST_SUB2X(Q6_Vw_vadd_VwVw(Q6_V_lo_W(pt), Q6_V_hi_W(pt)), xsum_v[n_sb64 * 2u + 0u]);
                } else if (rem_g16 == 2u) {
                    HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hvx_load_unaligned(ht), v_0f);
                    dl = hvx_q3_dot16(qr[q_off + 0u], Q6_V_lo_W(hp0), xt[x_off + 0u], xt[x_off + 1u], xt[x_off + 2u], xt[x_off + 3u], v_03, v_04, v_zero);
                    dl = Q6_Vw_vadd_VwVw(dl, hvx_q3_dot16(qr[q_off + 1u], Q6_V_hi_W(hp0), xt[x_off + 4u], xt[x_off + 5u], xt[x_off + 6u], xt[x_off + 7u], v_03, v_04, v_zero));
                    dl = Q3ST_SUB2X(dl, xsum_v[n_sb64 * 2u + 0u]);
                } else {
                    // rem_g16 == 3
                    HVX_VectorPair hp0 = hvx_q3_unpack_hi1(hvx_load_unaligned(ht), v_0f);
                    HVX_VectorPair hpt = hvx_q3_unpack_hi1(q3st_load_partial_safe(ht + 128u, 64u), v_0f);
                    dl = hvx_q3_dot16(qr[q_off + 0u], Q6_V_lo_W(hp0), xt[x_off + 0u], xt[x_off + 1u], xt[x_off + 2u], xt[x_off + 3u], v_03, v_04, v_zero);
                    dl = Q6_Vw_vadd_VwVw(dl, hvx_q3_dot16(qr[q_off + 1u], Q6_V_hi_W(hp0), xt[x_off + 4u], xt[x_off + 5u], xt[x_off + 6u], xt[x_off + 7u], v_03, v_04, v_zero));
                    dl = Q3ST_SUB2X(dl, xsum_v[n_sb64 * 2u + 0u]);
                    HVX_Vector dt_raw = hvx_q3_dot16(qr[q_off + 2u], Q6_V_lo_W(hpt), xt[x_off + 8u], xt[x_off + 9u], xt[x_off + 10u], xt[x_off + 11u], v_03, v_04, v_zero);
                    HVX_VectorPair pt = Q6_W_vdeal_VVR(v_zero, dt_raw, -64);
                    dh = Q3ST_SUB2X(Q6_Vw_vadd_VwVw(Q6_V_lo_W(pt), Q6_V_hi_W(pt)), xsum_v[n_sb64 * 2u + 1u]);
                }
                HVX_Vector ws = q3st_load_partial_safe(sr + (n_sb64 << 6), rem_sc_bytes);
                acc = hvx_q3_fold64(acc, dl, dh, ws, xsc_v[n_sb64]);
            }
            dst[r] = hvx_reduce_qf32_scalar(acc);
        }
    }
}

// ============================================================================
// 10. Top-Level Striped Q3_G32 Range Core Dispatcher (B = 1..32)
// ============================================================================

static __attribute__((always_inline)) inline void q3st_pack_act4(
    q3st_act4_t * __restrict a4,
    const uint8_t *xb_base, size_t xb_stride,
    const uint16_t (*xb_sc)[512], const int32_t (*xb_sum_x7)[512],
    uint32_t t0, uint32_t take_t, uint32_t cols
) {
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_m32  = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 96);
    for (uint32_t k = 0u; k < 4u; k++) {
        uint32_t tok = t0 + ((k < take_t) ? k : (take_t - 1u));
        const HVX_Vector *xt = (const HVX_Vector *)(xb_base + (size_t)tok * xb_stride);
        a4->xt_p8[k] = xt + 8u;
        a4->sb_meta[0u + k] = *(const HVX_Vector *)&xb_sum_x7[tok][0];
        HVX_Vector xsc0 = *(const HVX_Vector *)&xb_sc[tok][0];
        HVX_VectorPair xp0 = Q6_W_vdeal_VVR(xsc0, xsc0, -64);
        a4->sb_meta[4u + k] = Q6_V_lo_W(xp0);
        if (cols >= 2048u) {
            a4->sb_meta[8u + k]  = *(const HVX_Vector *)&xb_sum_x7[tok][32];
            a4->sb_meta[12u + k] = Q6_V_hi_W(xp0);
        }
        if (cols == 2560u || cols == 1536u) {
            uint32_t t_xoff = (cols == 2560u) ? 16u : 8u;
            uint32_t t_goff = (cols == 2560u) ? 64u : 32u;
            for (uint32_t q = 0u; q < 4u; q++) {
                a4->xt_tail[q * 4u + k] = xt[t_xoff + q];
            }
            HVX_Vector xs_t = *(const HVX_Vector *)&xb_sum_x7[tok][t_goff];
            a4->tail_meta[k] = Q6_V_lo_W(Q6_W_vdeal_VVR(xs_t, xs_t, -64));
        }
    }
    if (cols == 2560u || cols == 1536u) {
        HVX_Vector sc_t[4];
        for (uint32_t k = 0u; k < 4u; k++) {
            uint32_t tok = t0 + ((k < take_t) ? k : (take_t - 1u));
            HVX_Vector raw = (cols == 2560u)
                ? *(const HVX_Vector *)&xb_sc[tok][64]
                : Q6_V_vror_VR(*(const HVX_Vector *)&xb_sc[tok][0], 64);
            HVX_Vector s32 = Q6_V_vand_VV(raw, v_m32);
            sc_t[k] = Q6_V_vor_VV(s32, Q6_V_vror_VR(s32, 96));
        }
        a4->tail_meta[4] = Q6_V_vor_VV(sc_t[0], Q6_V_vror_VR(sc_t[1], 64));
        a4->tail_meta[5] = Q6_V_vor_VV(sc_t[2], Q6_V_vror_VR(sc_t[3], 64));
    }
}

static __attribute__((always_inline)) inline void q3st_pack_act2(
    q3st_act2_t * __restrict a2,
    const uint8_t *xb_base, size_t xb_stride,
    const uint16_t (*xb_sc)[512], const int32_t (*xb_sum_x7)[512],
    uint32_t t0, uint32_t cols
) {
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_m32  = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 96);
    HVX_Vector sc_t[2];
    for (uint32_t k = 0u; k < 2u; k++) {
        uint32_t tok = t0 + k;
        const HVX_Vector *xt = (const HVX_Vector *)(xb_base + (size_t)tok * xb_stride);
        a2->xt_p8[k] = xt + 8u;
        a2->sb_meta[0u + k] = *(const HVX_Vector *)&xb_sum_x7[tok][0];
        HVX_Vector xsc0 = *(const HVX_Vector *)&xb_sc[tok][0];
        HVX_VectorPair xp0 = Q6_W_vdeal_VVR(xsc0, xsc0, -64);
        a2->sb_meta[2u + k] = Q6_V_lo_W(xp0);
        if (cols >= 2048u) {
            a2->sb_meta[4u + k] = *(const HVX_Vector *)&xb_sum_x7[tok][32];
            a2->sb_meta[6u + k] = Q6_V_hi_W(xp0);
        }
        if (cols == 2560u || cols == 1536u) {
            uint32_t t_xoff = (cols == 2560u) ? 16u : 8u;
            uint32_t t_goff = (cols == 2560u) ? 64u : 32u;
            for (uint32_t q = 0u; q < 4u; q++) {
                a2->xt_tail[q * 2u + k] = xt[t_xoff + q];
            }
            HVX_Vector xs_t = *(const HVX_Vector *)&xb_sum_x7[tok][t_goff];
            a2->tail_meta[k] = Q6_V_lo_W(Q6_W_vdeal_VVR(xs_t, xs_t, -64));
            HVX_Vector raw = (cols == 2560u)
                ? *(const HVX_Vector *)&xb_sc[tok][64]
                : Q6_V_vror_VR(*(const HVX_Vector *)&xb_sc[tok][0], 64);
            HVX_Vector s32 = Q6_V_vand_VV(raw, v_m32);
            sc_t[k] = Q6_V_vor_VV(s32, Q6_V_vror_VR(s32, 96));
        }
    }
    if (cols == 2560u || cols == 1536u) {
        a2->tail_meta[2] = Q6_V_vor_VV(sc_t[0], Q6_V_vror_VR(sc_t[1], 64));
    }
}

static __attribute__((always_inline)) inline void q3st_pack_act1(
    q3st_act1_t * __restrict a1,
    const uint8_t *xb_base, size_t xb_stride,
    const uint16_t (*xb_sc)[512], const int32_t (*xb_sum_x7)[512],
    uint32_t tok, uint32_t cols
) {
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_m32  = Q6_V_valign_VVR(v_zero, Q6_V_vsplat_R(-1), 96);
    const HVX_Vector *xt = (const HVX_Vector *)(xb_base + (size_t)tok * xb_stride);
    a1->xt_p8 = xt + 8u;
    a1->sb_meta[0] = *(const HVX_Vector *)&xb_sum_x7[tok][0];
    HVX_Vector xsc0 = *(const HVX_Vector *)&xb_sc[tok][0];
    HVX_VectorPair xp0 = Q6_W_vdeal_VVR(xsc0, xsc0, -64);
    a1->sb_meta[1] = Q6_V_lo_W(xp0);
    if (cols >= 2048u) {
        a1->sb_meta[2] = *(const HVX_Vector *)&xb_sum_x7[tok][32];
        a1->sb_meta[3] = Q6_V_hi_W(xp0);
    }
    if (cols == 2560u || cols == 1536u) {
        uint32_t t_xoff = (cols == 2560u) ? 16u : 8u;
        uint32_t t_goff = (cols == 2560u) ? 64u : 32u;
        for (uint32_t q = 0u; q < 4u; q++) a1->xt_tail[q] = xt[t_xoff + q];
        HVX_Vector xs_t = *(const HVX_Vector *)&xb_sum_x7[tok][t_goff];
        a1->tail_meta[0] = Q6_V_lo_W(Q6_W_vdeal_VVR(xs_t, xs_t, -64));
        HVX_Vector raw = (cols == 2560u)
            ? *(const HVX_Vector *)&xb_sc[tok][64]
            : Q6_V_vror_VR(*(const HVX_Vector *)&xb_sc[tok][0], 64);
        HVX_Vector s32 = Q6_V_vand_VV(raw, v_m32);
        HVX_Vector s64 = Q6_V_vor_VV(s32, Q6_V_vror_VR(s32, 96));
        a1->tail_meta[1] = Q6_V_vor_VV(s64, Q6_V_vror_VR(s64, 64));
    }
}

__attribute__((noinline))
static void run_q3_stripe_gemm_batch_range_core(
    const uint8_t * __restrict lo2_base,
    const uint8_t * __restrict hi1_base,
    const uint16_t * __restrict sc_base,
    const uint8_t * __restrict xb_base, size_t xb_stride,
    const uint16_t (*xb_sc)[512], const int32_t (*xb_sum_x7)[512],
    q3st_thr_scratch_t * __restrict scr,
    float * __restrict out, uint32_t out_stride,
    uint32_t r0, uint32_t r1, uint32_t cols, uint32_t batch
) {
    if (r0 >= r1 || batch == 0u) return;

    if (cols != 2560u && cols != 2048u && cols != 1536u) {
        q3st_generic_range(lo2_base, hi1_base, sc_base, xb_base, xb_stride, xb_sc, xb_sum_x7, out, out_stride, r0, r1, cols, batch);
        return;
    }

    uint32_t lo2_stride = cols >> 2;
    uint32_t hi1_stride = cols >> 3;
    uint32_t n_groups   = cols >> 5;

    // Align r0 so lo2, hi1, and sc pointers are 128-byte aligned for blk32 fast paths
    uint32_t r_bulk = r0;
    while (r_bulk < r1 && (r_bulk - r0) < 4u) {
        uintptr_t p_lo = (uintptr_t)(lo2_base + (size_t)r_bulk * lo2_stride);
        uintptr_t p_hi = (uintptr_t)(hi1_base + (size_t)r_bulk * hi1_stride);
        uintptr_t p_sc = (uintptr_t)(sc_base  + (size_t)r_bulk * n_groups);
        if (((p_lo | p_hi | p_sc) & 127u) == 0u) break;
        r_bulk++;
    }
    if (r_bulk > r0) {
        if (cols == 2560u) q3st_2560_rem(lo2_base, hi1_base, sc_base, xb_base, xb_stride, xb_sc, xb_sum_x7, out, out_stride, r0, r_bulk, 0u, batch);
        else if (cols == 2048u) q3st_2048_rem(lo2_base, hi1_base, sc_base, xb_base, xb_stride, xb_sc, xb_sum_x7, out, out_stride, r0, r_bulk, 0u, batch);
        else q3st_1536_rem(lo2_base, hi1_base, sc_base, xb_base, xb_stride, xb_sc, xb_sum_x7, out, out_stride, r0, r_bulk, 0u, batch);
    }

    uint32_t n_rem = r1 - r_bulk;
    uint32_t n_blocks32 = 0u;
    if (n_rem >= 32u) {
        uintptr_t p_lo = (uintptr_t)(lo2_base + (size_t)r_bulk * lo2_stride);
        uintptr_t p_hi = (uintptr_t)(hi1_base + (size_t)r_bulk * hi1_stride);
        uintptr_t p_sc = (uintptr_t)(sc_base  + (size_t)r_bulk * n_groups);
        if (((p_lo | p_hi | p_sc) & 127u) == 0u) {
            n_blocks32 = n_rem >> 5;
        }
    }

    if (n_blocks32 > 0u) {
        const HVX_Vector *qv  = (const HVX_Vector *)(lo2_base + (size_t)r_bulk * lo2_stride);
        const HVX_Vector *hv  = (const HVX_Vector *)(hi1_base + (size_t)r_bulk * hi1_stride);
        const HVX_Vector *scv = (const HVX_Vector *)(sc_base  + (size_t)r_bulk * n_groups);
        uint32_t t = 0u;
        if (cols == 2560u || cols == 1536u) {
            // For cols=2560/1536, 2x4 (single hi1+scale unpack) beats 2x2+4x1 by ~17-23%,
            // so route B=3 and any B%4==3 tail through 2x4 with slot 3 repeating tok2 and store_t3=0.
            while (t + 3u <= batch) {
                uint32_t take_t = (t + 4u <= batch) ? 4u : 3u;
                q3st_pack_act4(&scr->act.a4, xb_base, xb_stride, xb_sc, xb_sum_x7, t, take_t, cols);
                float *out_t = out + (size_t)t * out_stride + r_bulk;
                if (cols == 2560u) q3st_2560_2x4_blk32(qv, hv, scv, scr, out_t, out_stride, n_blocks32, (take_t == 4u) ? 1u : 0u);
                else q3st_1536_2x4_blk32(qv, hv, scv, scr, out_t, out_stride, n_blocks32, (take_t == 4u) ? 1u : 0u);
                t += take_t;
            }
        } else {
            while (t + 4u <= batch) {
                q3st_pack_act4(&scr->act.a4, xb_base, xb_stride, xb_sc, xb_sum_x7, t, 4u, cols);
                float *out_t = out + (size_t)t * out_stride + r_bulk;
                q3st_2048_2x4_blk32(qv, hv, scv, scr, out_t, out_stride, n_blocks32);
                t += 4u;
            }
        }
        if (t + 2u <= batch) {
            q3st_pack_act2(&scr->act.a2, xb_base, xb_stride, xb_sc, xb_sum_x7, t, cols);
            float *out_t = out + (size_t)t * out_stride + r_bulk;
            if (cols == 2560u) q3st_2560_2x2_blk32(qv, hv, scv, scr, out_t, out_stride, n_blocks32);
            else if (cols == 2048u) q3st_2048_2x2_blk32(qv, hv, scv, scr, out_t, out_stride, n_blocks32);
            else q3st_1536_2x2_blk32(qv, hv, scv, scr, out_t, out_stride, n_blocks32);
            t += 2u;
        }
        if (t < batch) {
            q3st_pack_act1(&scr->act.a1, xb_base, xb_stride, xb_sc, xb_sum_x7, t, cols);
            float *out_t = out + (size_t)t * out_stride + r_bulk;
            if (cols == 2560u) q3st_2560_4x1_blk32(qv, hv, scv, scr, out_t, n_blocks32);
            else if (cols == 2048u) q3st_2048_4x1_blk32(qv, hv, scv, scr, out_t, n_blocks32);
            else q3st_1536_4x1_blk32(qv, hv, scv, scr, out_t, n_blocks32);
        }
    }

    uint32_t r_tail = r_bulk + (n_blocks32 << 5);
    if (r_tail < r1) {
        if (cols == 2560u) q3st_2560_rem(lo2_base, hi1_base, sc_base, xb_base, xb_stride, xb_sc, xb_sum_x7, out, out_stride, r_tail, r1, 0u, batch);
        else if (cols == 2048u) q3st_2048_rem(lo2_base, hi1_base, sc_base, xb_base, xb_stride, xb_sc, xb_sum_x7, out, out_stride, r_tail, r1, 0u, batch);
        else q3st_1536_rem(lo2_base, hi1_base, sc_base, xb_base, xb_stride, xb_sc, xb_sum_x7, out, out_stride, r_tail, r1, 0u, batch);
    }
}

#endif // AEGON_Q3_STRIPE_HVX_INC
