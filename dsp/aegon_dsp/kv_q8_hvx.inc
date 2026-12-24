// ============================================================================
// Pure-HVX Q8_G32 KV Cache Store & Online-Softmax GQA Attention (Hexagon v75)
//
// Included directly by `aegon_dsp_skel.c` (and compiled under host HVX emu).
// Zero proprietary SDKs, zero HMX, zero libm/division helper calls in loops.
//
// Format (head-major Q8_G32, matching COMMON.md and aegon_core::handoff):
//   One K or V tensor (n_kv heads, cap slots, hd in {64, 128, 256, 512}):
//     offset 0                                : int8_t   q[n_kv][cap][hd]
//     offset SC = align128(n_kv * cap * hd)   : uint16_t sc[n_kv][cap][hd / 32]
//   Quantize per 32-element group:
//     amax = max|x| (f32)
//     q    = round_half_away(clamp(x / amax, -1, 1) * 127) in [-127, 127]
//     sc   = ieee_f16_rne(amax)
//     amax == 0 => q = 0, sc = 0
//   Dequantize:
//     x    = q * (f32(sc) / 127.0f)
//
// Bit-exactness invariant:
//   - Block size B = KV_Q8_BLK_B (128) depends ONLY on seq_len, never on g_sz,
//     thread count, or batch size.
//   - Every head in a lockstep GQA group (g_sz in {1, 2, 4, 5}) executes the
//     exact same K-dot reduction tree, running-max softmax, i16 weight quant,
//     and i32 V accumulation, guaranteeing 0-bit identical output across
//     g_sz, thread splits, batch splits, and ring alignments.
// ============================================================================

#ifndef AEGON_KV_Q8_HVX_INC
#define AEGON_KV_Q8_HVX_INC

#define KV_FMT_F32 0u
#define KV_FMT_F16 1u
#define KV_FMT_Q8  2u

#define KV_Q8_MAX_CAP  65536u
#define KV_FP_MAX_CAP  16384u
#define KV_Q8_BLK_B    128u

static __attribute__((always_inline)) inline uint32_t kv_q8_valid_hd(uint32_t hd) {
    return (hd == 64u || hd == 128u || hd == 256u || hd == 512u) ? 1u : 0u;
}

static __attribute__((always_inline)) inline size_t kv_q8_scale_offset(
    uint32_t n_kv, uint32_t cap, uint32_t hd
) {
    size_t q_bytes = (size_t)n_kv * (size_t)cap * (size_t)hd;
    return (q_bytes + 127u) & ~(size_t)127u;
}

static __attribute__((always_inline)) inline size_t kv_q8_tensor_bytes(
    uint32_t n_kv, uint32_t cap, uint32_t hd
) {
    return kv_q8_scale_offset(n_kv, cap, hd)
         + (size_t)n_kv * (size_t)cap * (size_t)(hd >> 5) * 2u;
}

static __attribute__((always_inline)) inline uint32_t kv_max_capacity_for_fmt(uint32_t kv_fmt) {
    return (kv_fmt == KV_FMT_Q8) ? KV_Q8_MAX_CAP : KV_FP_MAX_CAP;
}

// Exact IEEE-754 binary16 round-to-nearest-even in pure integer ops (normals,
// subnormals down to 2^-25, overflow -> Inf, zero, NaN). Immune to HVX FTZ.
static __attribute__((always_inline)) inline uint16_t kv_f32_to_f16_rne(float x) {
    union { float f; uint32_t u; } v = { x };
    uint32_t bits = v.u;
    uint32_t sign = bits & 0x80000000u;
    uint32_t f    = bits ^ sign;
    uint32_t o;
    if (f >= ((127u + 16u) << 23)) {
        o = (f > (255u << 23)) ? 0x7e00u : 0x7c00u;
    } else if (f < (113u << 23)) {
        if (f < (102u << 23)) {
            o = 0u;
        } else {
            uint32_t exp   = f >> 23;
            uint32_t mant  = (f & 0x7fffffu) | 0x800000u;
            uint32_t shift = 126u - exp; // 14..24
            uint32_t q     = mant >> shift;
            uint32_t half  = 1u << (shift - 1u);
            uint32_t rem   = mant & ((1u << shift) - 1u);
            if (rem > half || (rem == half && (q & 1u))) q++;
            o = q;
        }
    } else {
        uint32_t mant_odd = (f >> 13) & 1u;
        uint32_t f2 = f + (((15u - 127u) << 23) + 0xfffu);
        o = (f2 + mant_odd) >> 13;
    }
    return (uint16_t)(o | (sign >> 16));
}

static __attribute__((always_inline)) inline HVX_Vector kv_q8_deal_add_w(
    HVX_Vector hi, HVX_Vector lo
) {
    HVX_VectorPair p = Q6_W_vdeal_VVR(hi, lo, -4);
    return Q6_Vw_vadd_VwVw(Q6_V_lo_W(p), Q6_V_hi_W(p));
}

static __attribute__((always_inline)) inline HVX_Vector kv_q8_pack32_dots(
    HVX_Vector s0, HVX_Vector s1, HVX_Vector s2, HVX_Vector s3
) {
    return kv_q8_deal_add_w(kv_q8_deal_add_w(s3, s2), kv_q8_deal_add_w(s1, s0));
}

// Cold-path exact scalar fallback for extreme amax (< 2^-100 or >= 2^104) where
// HVX f32 arithmetic could FTZ subnormals or overflow 1/amax.
__attribute__((noinline))
static HVX_Vector kv_q8_quant_group32_extreme(HVX_Vector vx, uint32_t amax_bits) {
    float xf[32] __attribute__((aligned(128)));
    int32_t qi[32] __attribute__((aligned(128)));
    __builtin_memcpy(xf, &vx, 128u);
    union { uint32_t u; float f; } um;
    um.u = amax_bits;
    float prescale = (amax_bits < 0x0d800000u) ? 18446744073709551616.0f : (1.0f / 18446744073709551616.0f);
    float amax_s = um.f * prescale;
    float inv = (amax_s > 0.0f) ? (1.0f / amax_s) : 0.0f;
    for (uint32_t i = 0u; i < 32u; i++) {
        float n = (xf[i] * prescale) * inv;
        if (n > 1.0f) n = 1.0f;
        else if (n < -1.0f) n = -1.0f;
        float s = n * 127.0f;
        int32_t q;
        if (s >= 0.5f) q = (int32_t)(s + 0.5f);
        else if (s <= -0.5f) q = (int32_t)(s - 0.5f);
        else q = 0;
        if (q > 127) q = 127;
        else if (q < -127) q = -127;
        qi[i] = q;
    }
    HVX_Vector out;
    __builtin_memcpy(&out, qi, 128u);
    return out;
}

// Quantize one 32-element f32 vector into 32 int32 lanes in [-127, 127] using
// exact round-half-away and returning exact f32 amax.
static __attribute__((always_inline)) inline HVX_Vector kv_q8_quant_group32_i32(
    HVX_Vector vx, float *out_amax
) {
    HVX_Vector v_abs_mask = Q6_V_vsplat_R(0x7fffffff);
    HVX_Vector v_abs = Q6_V_vand_VV(vx, v_abs_mask);
    HVX_Vector m = Q6_Vw_vmax_VwVw(v_abs, Q6_V_vror_VR(v_abs, 64));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 32));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 16));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 8));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 4));
    uint32_t amax_bits = (uint32_t)Q6_R_vextract_VR(m, 0);
    union { uint32_t u; float f; } um;
    um.u = amax_bits;
    *out_amax = um.f;
    if (__builtin_expect(amax_bits == 0u, 0)) {
        return Q6_V_vzero();
    }
    if (__builtin_expect(amax_bits < 0x0d800000u || amax_bits >= 0x73800000u, 0)) {
        return kv_q8_quant_group32_extreme(vx, amax_bits);
    }
    float inv = 1.0f / um.f;
    HVX_Vector v_inv = hvx_splat_f32(inv);
    HVX_Vector v_norm = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx, v_inv));
    v_norm = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmin_VsfVsf(v_norm, hvx_splat_f32(1.0f)), hvx_splat_f32(-1.0f));
    HVX_Vector v_sc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_norm, hvx_splat_f32(127.0f)));
    HVX_Vector v_half = Q6_V_vsplat_R(0x3f000000);
    HVX_Vector v_abs_sc = Q6_V_vand_VV(v_sc, v_abs_mask);
    HVX_Vector v_rnd = Q6_V_vor_VV(
        Q6_V_vand_VV(v_sc, Q6_V_vsplat_R((int32_t)0x80000000u)),
        v_half
    );
    HVX_Vector v_q = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_sc, v_rnd)));
    // Exact guard for |v_sc| == 0.49999997f (0x3effffff) where +0.5f rounds up to 1.0f
    v_q = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(v_half, v_abs_sc), Q6_V_vzero(), v_q);
    v_q = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(v_q, Q6_V_vsplat_R(127)), Q6_V_vsplat_R(-127));
    return v_q;
}

// ============================================================================
// Public KV Quantizer: hvx_store_f32_as_kv_q8(src, q_dst, sc_dst, hd)
//
// - hd in {64, 128, 256, 512}
// - Exact round-half-away i8 values in [-127, 127] and exact IEEE FP16 RNE scales.
// - For hd == 64: uses hardware byte-enabled masked store (Q6_vmaskedstoreq_QAV)
//   so the neighboring 64B slot in the same 128B vector is never read or written
//   (safe under concurrent multi-threaded writes to adjacent slots/heads).
// ============================================================================
// Must stay out of line: its ~2.4 KB HVX spill area would otherwise be part of the slab bodies'
// frames, which stay live under the 9-10 KB GEMM leaves on the 16 KB FastRPC server thread.
__attribute__((noinline))
static void hvx_store_f32_as_kv_q8(
    const float *src, int8_t *q_dst, uint16_t *sc_dst, uint32_t hd
) {
    uint32_t src_al = (((uintptr_t)src) & 127u) == 0u;
    if (hd == 64u) {
        HVX_Vector v0 = src_al ? ((const HVX_Vector *)src)[0] : hvx_load_unaligned(src + 0u);
        HVX_Vector v1 = src_al ? ((const HVX_Vector *)src)[1] : hvx_load_unaligned(src + 32u);
        float a0, a1;
        HVX_Vector q0 = kv_q8_quant_group32_i32(v0, &a0);
        HVX_Vector q1 = kv_q8_quant_group32_i32(v1, &a1);
        sc_dst[0] = kv_f32_to_f16_rne(a0);
        sc_dst[1] = kv_f32_to_f16_rne(a1);
        HVX_Vector h01 = Q6_Vh_vpacke_VwVw(q1, q0);
        // Duplicate [q0, q1] into BOTH [0..63] and [64..127] so either 64B half can store directly
        HVX_Vector b01 = Q6_Vb_vpacke_VhVh(h01, h01);
        uintptr_t addr = (uintptr_t)q_dst;
        if ((addr & 63u) == 0u) {
            HVX_VectorPred q64 = Q6_Q_vsetq_R(64);
            if ((addr & 64u) == 0u) {
                Q6_vmaskedstoreq_QAV(q64, (void *)addr, b01);
            } else {
                Q6_vmaskedstoreq_QAV(Q6_Q_not_Q(q64), (void *)(addr - 64u), b01);
            }
        } else {
            int8_t tmp[128] __attribute__((aligned(128)));
            *(HVX_Vector *)tmp = b01;
            __builtin_memcpy(q_dst, tmp, 64u);
        }
        return;
    }

    uint32_t n_vec128 = hd >> 7;
    uint32_t dst_al = (((uintptr_t)q_dst) & 127u) == 0u;
    for (uint32_t blk = 0u; blk < n_vec128; blk++) {
        uint32_t g0 = blk << 2;
        HVX_Vector v0 = src_al ? ((const HVX_Vector *)src)[g0 + 0u] : hvx_load_unaligned(src + ((g0 + 0u) << 5));
        HVX_Vector v1 = src_al ? ((const HVX_Vector *)src)[g0 + 1u] : hvx_load_unaligned(src + ((g0 + 1u) << 5));
        HVX_Vector v2 = src_al ? ((const HVX_Vector *)src)[g0 + 2u] : hvx_load_unaligned(src + ((g0 + 2u) << 5));
        HVX_Vector v3 = src_al ? ((const HVX_Vector *)src)[g0 + 3u] : hvx_load_unaligned(src + ((g0 + 3u) << 5));
        float a0, a1, a2, a3;
        HVX_Vector q0 = kv_q8_quant_group32_i32(v0, &a0);
        HVX_Vector q1 = kv_q8_quant_group32_i32(v1, &a1);
        HVX_Vector q2 = kv_q8_quant_group32_i32(v2, &a2);
        HVX_Vector q3 = kv_q8_quant_group32_i32(v3, &a3);
        sc_dst[g0 + 0u] = kv_f32_to_f16_rne(a0);
        sc_dst[g0 + 1u] = kv_f32_to_f16_rne(a1);
        sc_dst[g0 + 2u] = kv_f32_to_f16_rne(a2);
        sc_dst[g0 + 3u] = kv_f32_to_f16_rne(a3);
        HVX_Vector h01 = Q6_Vh_vpacke_VwVw(q1, q0);
        HVX_Vector h23 = Q6_Vh_vpacke_VwVw(q3, q2);
        HVX_Vector b0123 = Q6_Vb_vpacke_VhVh(h23, h01);
        if (dst_al) {
            ((HVX_Vector *)q_dst)[blk] = b0123;
        } else {
            __builtin_memcpy(q_dst + (blk << 7), &b0123, 128u);
        }
    }
}

// Store one head's K and V rows at `hs_idx` (= head * kv_cap + slot). Out of line so callers keep
// no per-tensor pointers live in their own frames.
__attribute__((noinline))
static void kv_q8_store_kv_row(
    void *kv_k, void *kv_v, const float *k_f32, const float *v_f32,
    size_t hs_idx, uint32_t n_kv, uint32_t kv_cap, uint32_t hd
) {
    size_t sc_off  = kv_q8_scale_offset(n_kv, kv_cap, hd);
    size_t sc_idx  = hs_idx * (hd >> 5);
    hvx_store_f32_as_kv_q8(k_f32, (int8_t *)kv_k + hs_idx * hd, (uint16_t *)((uint8_t *)kv_k + sc_off) + sc_idx, hd);
    hvx_store_f32_as_kv_q8(v_f32, (int8_t *)kv_v + hs_idx * hd, (uint16_t *)((uint8_t *)kv_v + sc_off) + sc_idx, hd);
}

// Copy ring slot `s` (all heads) of a Q8 KV tensor into a compact [n_kv][hd] + scales snapshot.
__attribute__((noinline))
static void kv_q8_save_slot(
    uint8_t *dst, const void *kv, uint32_t s, uint32_t n_kv, uint32_t kv_cap, uint32_t hd
) {
    uint32_t n_grp = hd >> 5;
    const int8_t   *q  = (const int8_t *)kv;
    const uint16_t *sc = (const uint16_t *)((const uint8_t *)kv + kv_q8_scale_offset(n_kv, kv_cap, hd));
    uint16_t *dst_sc   = (uint16_t *)(dst + ((((size_t)n_kv * hd) + 127u) & ~(size_t)127u));
    for (uint32_t head = 0u; head < n_kv; head++) {
        size_t src_idx = (size_t)head * kv_cap + s;
        __builtin_memcpy(dst + (size_t)head * hd, q + src_idx * hd, (size_t)hd);
        __builtin_memcpy(dst_sc + (size_t)head * n_grp, sc + src_idx * n_grp, (size_t)n_grp * 2u);
    }
}

// ============================================================================
// Attention Helpers: Safe FP16 Scale Load, K-Dot Folding, Softmax, V-Accum
// ============================================================================

static __attribute__((always_inline)) inline HVX_Vector kv_q8_load_sc64(
    const uint16_t * __restrict sc_ptr
) {
    return hvx_load_unaligned(sc_ptr);
}

static __attribute__((always_inline)) inline void kv_q8_store_tail_f32(
    float * __restrict dst, const float * __restrict src, uint32_t n
) {
    volatile uint32_t *du = (volatile uint32_t *)dst;
    const uint32_t *su = (const uint32_t *)src;
    for (uint32_t i = 0u; i < n; i++) du[i] = su[i];
}

static __attribute__((always_inline)) inline float kv_q8_expf_scalar(float x) {
    HVX_Vector ve = hvx_expf_fast(hvx_splat_f32(x));
    union { int32_t i; float f; } u;
    u.i = Q6_R_vextract_VR(ve, 0);
    return u.f;
}

// Fold 64 group dot products (dots_lo = groups 0..31, dots_hi = groups 32..63)
// with pre-converted even/odd K scales and pre-tiled even/odd Q float scales,
// reducing into `n_write` token scores (up to 64 / (hd/32)) stored at `dst`.
static __attribute__((always_inline)) inline void kv_q8_fold64_store(
    HVX_Vector dots_lo,
    HVX_Vector dots_hi,
    HVX_Vector k_sc_e,
    HVX_Vector k_sc_o,
    HVX_Vector q_sc_e,
    HVX_Vector q_sc_o,
    uint32_t hd,
    float * __restrict dst,
    uint32_t n_write,
    float * __restrict tmp_f32
) {
    HVX_VectorPair eo = Q6_W_vdeal_VVR(dots_hi, dots_lo, -4);
    HVX_Vector sce = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(k_sc_e, q_sc_e));
    HVX_Vector sco = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(k_sc_o, q_sc_o));
    HVX_Vector pe  = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), sce);
    HVX_Vector po  = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), sco);
    HVX_Vector s   = Q6_Vqf32_vadd_Vqf32Vqf32(pe, po);

    if (hd == 64u) {
        HVX_Vector sf = Q6_Vsf_equals_Vqf32(s);
        if (n_write == 32u) {
            *(HVX_Vector *)dst = sf;
        } else {
            *(HVX_Vector *)tmp_f32 = sf;
            kv_q8_store_tail_f32(dst, tmp_f32, n_write);
        }
    } else if (hd == 128u) {
        HVX_VectorPair p = Q6_W_vdeal_VVR(s, s, -4);
        HVX_Vector sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
        if (n_write == 16u && (((uintptr_t)dst) & 63u) == 0u) {
            HVX_VectorPred q64 = Q6_Q_vsetq_R(64);
            uintptr_t a = (uintptr_t)dst;
            if ((a & 64u) == 0u) {
                Q6_vmaskedstoreq_QAV(q64, (void *)a, sf);
            } else {
                Q6_vmaskedstoreq_QAV(Q6_Q_not_Q(q64), (void *)(a - 64u), Q6_V_vror_VR(sf, 64));
            }
        } else {
            *(HVX_Vector *)tmp_f32 = sf;
            kv_q8_store_tail_f32(dst, tmp_f32, n_write);
        }
    } else if (hd == 256u) {
        HVX_VectorPair p0 = Q6_W_vdeal_VVR(s, s, -4);
        HVX_Vector r0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0), Q6_V_hi_W(p0));
        HVX_VectorPair p1 = Q6_W_vdeal_VVR(r0, r0, -4);
        HVX_Vector sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1), Q6_V_hi_W(p1)));
        *(HVX_Vector *)tmp_f32 = sf;
        if (n_write == 8u) {
            dst[0] = tmp_f32[0]; dst[1] = tmp_f32[1]; dst[2] = tmp_f32[2]; dst[3] = tmp_f32[3];
            dst[4] = tmp_f32[4]; dst[5] = tmp_f32[5]; dst[6] = tmp_f32[6]; dst[7] = tmp_f32[7];
        } else {
            kv_q8_store_tail_f32(dst, tmp_f32, n_write);
        }
    } else {
        // hd == 512: 4 tokens x 8 group-pairs -> 3-stage binary tree
        HVX_VectorPair p0 = Q6_W_vdeal_VVR(s, s, -4);
        HVX_Vector r0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0), Q6_V_hi_W(p0));
        HVX_VectorPair p1 = Q6_W_vdeal_VVR(r0, r0, -4);
        HVX_Vector r1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1), Q6_V_hi_W(p1));
        HVX_VectorPair p2 = Q6_W_vdeal_VVR(r1, r1, -4);
        HVX_Vector sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p2), Q6_V_hi_W(p2)));
        *(HVX_Vector *)tmp_f32 = sf;
        if (n_write == 4u) {
            dst[0] = tmp_f32[0]; dst[1] = tmp_f32[1]; dst[2] = tmp_f32[2]; dst[3] = tmp_f32[3];
        } else {
            kv_q8_store_tail_f32(dst, tmp_f32, n_write);
        }
    }
}

// ============================================================================
// K-Dot Inner Loops (16 consecutive 128B K vectors = 64 groups -> 2 x dots32)
// Loads k_sc AFTER integer vrmpy passes so Q + dot accumulators stay in HVX
// registers with ZERO vector spills!
// ============================================================================

static __attribute__((always_inline)) inline HVX_Vector kv_q8_k8_1vec_1h(
    const HVX_Vector * __restrict kv, HVX_Vector q0
) {
    HVX_Vector s0 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(kv[1], q0), Q6_Vw_vrmpy_VbVb(kv[0], q0));
    HVX_Vector s1 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(kv[3], q0), Q6_Vw_vrmpy_VbVb(kv[2], q0));
    HVX_Vector s2 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(kv[5], q0), Q6_Vw_vrmpy_VbVb(kv[4], q0));
    HVX_Vector s3 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(kv[7], q0), Q6_Vw_vrmpy_VbVb(kv[6], q0));
    return kv_q8_pack32_dots(s0, s1, s2, s3);
}

// Aligned 16-K-vector K-dot chunk for hd == 64 or hd == 128 (g_sz in {1,2,4,5}).
__attribute__((noinline))
static void kv_q8_k_chunk16_1vec(
    const HVX_Vector * __restrict kv,
    const uint16_t * __restrict k_sc_ptr,
    const HVX_Vector (* __restrict q_i8)[4],
    const HVX_Vector * __restrict q_sc_e,
    const HVX_Vector * __restrict q_sc_o,
    uint32_t g_sz,
    uint32_t hd,
    float (* __restrict blk_p)[KV_Q8_BLK_B],
    uint32_t t_off,
    uint32_t n_write,
    float * __restrict tmp_f32
) {
    HVX_Vector v_one_hf = Q6_Vh_vsplat_R(0x3c00);

    if (g_sz == 4u) {
        HVX_Vector q0 = q_i8[0][0], q1 = q_i8[1][0], q2 = q_i8[2][0], q3 = q_i8[3][0];
        HVX_Vector lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3;
        {
            HVX_Vector k0 = kv[0], k1 = kv[1];
            HVX_Vector s00 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q0), Q6_Vw_vrmpy_VbVb(k0, q0));
            HVX_Vector s01 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q1), Q6_Vw_vrmpy_VbVb(k0, q1));
            HVX_Vector s02 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q2), Q6_Vw_vrmpy_VbVb(k0, q2));
            HVX_Vector s03 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q3), Q6_Vw_vrmpy_VbVb(k0, q3));
            k0 = kv[2]; k1 = kv[3];
            HVX_Vector p00 = kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q0), Q6_Vw_vrmpy_VbVb(k0, q0)), s00);
            HVX_Vector p01 = kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q1), Q6_Vw_vrmpy_VbVb(k0, q1)), s01);
            HVX_Vector p02 = kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q2), Q6_Vw_vrmpy_VbVb(k0, q2)), s02);
            HVX_Vector p03 = kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q3), Q6_Vw_vrmpy_VbVb(k0, q3)), s03);
            k0 = kv[4]; k1 = kv[5];
            s00 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q0), Q6_Vw_vrmpy_VbVb(k0, q0));
            s01 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q1), Q6_Vw_vrmpy_VbVb(k0, q1));
            s02 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q2), Q6_Vw_vrmpy_VbVb(k0, q2));
            s03 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q3), Q6_Vw_vrmpy_VbVb(k0, q3));
            k0 = kv[6]; k1 = kv[7];
            lo0 = kv_q8_deal_add_w(kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q0), Q6_Vw_vrmpy_VbVb(k0, q0)), s00), p00);
            lo1 = kv_q8_deal_add_w(kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q1), Q6_Vw_vrmpy_VbVb(k0, q1)), s01), p01);
            lo2 = kv_q8_deal_add_w(kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q2), Q6_Vw_vrmpy_VbVb(k0, q2)), s02), p02);
            lo3 = kv_q8_deal_add_w(kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q3), Q6_Vw_vrmpy_VbVb(k0, q3)), s03), p03);
        }
        {
            HVX_Vector k0 = kv[8], k1 = kv[9];
            HVX_Vector s00 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q0), Q6_Vw_vrmpy_VbVb(k0, q0));
            HVX_Vector s01 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q1), Q6_Vw_vrmpy_VbVb(k0, q1));
            HVX_Vector s02 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q2), Q6_Vw_vrmpy_VbVb(k0, q2));
            HVX_Vector s03 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q3), Q6_Vw_vrmpy_VbVb(k0, q3));
            k0 = kv[10]; k1 = kv[11];
            HVX_Vector p00 = kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q0), Q6_Vw_vrmpy_VbVb(k0, q0)), s00);
            HVX_Vector p01 = kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q1), Q6_Vw_vrmpy_VbVb(k0, q1)), s01);
            HVX_Vector p02 = kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q2), Q6_Vw_vrmpy_VbVb(k0, q2)), s02);
            HVX_Vector p03 = kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q3), Q6_Vw_vrmpy_VbVb(k0, q3)), s03);
            k0 = kv[12]; k1 = kv[13];
            s00 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q0), Q6_Vw_vrmpy_VbVb(k0, q0));
            s01 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q1), Q6_Vw_vrmpy_VbVb(k0, q1));
            s02 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q2), Q6_Vw_vrmpy_VbVb(k0, q2));
            s03 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q3), Q6_Vw_vrmpy_VbVb(k0, q3));
            k0 = kv[14]; k1 = kv[15];
            hi0 = kv_q8_deal_add_w(kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q0), Q6_Vw_vrmpy_VbVb(k0, q0)), s00), p00);
            hi1 = kv_q8_deal_add_w(kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q1), Q6_Vw_vrmpy_VbVb(k0, q1)), s01), p01);
            hi2 = kv_q8_deal_add_w(kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q2), Q6_Vw_vrmpy_VbVb(k0, q2)), s02), p02);
            hi3 = kv_q8_deal_add_w(kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q3), Q6_Vw_vrmpy_VbVb(k0, q3)), s03), p03);
        }
        HVX_Vector k_sc_hf = kv_q8_load_sc64(k_sc_ptr);
        HVX_VectorPair k_sc_eo = Q6_Wqf32_vmpy_VhfVhf(k_sc_hf, v_one_hf);
        HVX_Vector k_sc_e = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(k_sc_eo));
        HVX_Vector k_sc_o = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(k_sc_eo));
        kv_q8_fold64_store(lo0, hi0, k_sc_e, k_sc_o, q_sc_e[0], q_sc_o[0], hd, blk_p[0] + t_off, n_write, tmp_f32);
        kv_q8_fold64_store(lo1, hi1, k_sc_e, k_sc_o, q_sc_e[1], q_sc_o[1], hd, blk_p[1] + t_off, n_write, tmp_f32);
        kv_q8_fold64_store(lo2, hi2, k_sc_e, k_sc_o, q_sc_e[2], q_sc_o[2], hd, blk_p[2] + t_off, n_write, tmp_f32);
        kv_q8_fold64_store(lo3, hi3, k_sc_e, k_sc_o, q_sc_e[3], q_sc_o[3], hd, blk_p[3] + t_off, n_write, tmp_f32);
    } else if (g_sz == 5u) {
        HVX_Vector q0 = q_i8[0][0], q1 = q_i8[1][0], q2 = q_i8[2][0], q3 = q_i8[3][0], q4 = q_i8[4][0];
        HVX_Vector lo0, lo1, lo2, lo3, lo4, hi0, hi1, hi2, hi3, hi4;
        for (uint32_t half = 0u; half < 2u; half++) {
            const HVX_Vector *kh = kv + (half << 3);
            HVX_Vector k0 = kh[0], k1 = kh[1];
            HVX_Vector s00 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q0), Q6_Vw_vrmpy_VbVb(k0, q0));
            HVX_Vector s01 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q1), Q6_Vw_vrmpy_VbVb(k0, q1));
            HVX_Vector s02 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q2), Q6_Vw_vrmpy_VbVb(k0, q2));
            HVX_Vector s03 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q3), Q6_Vw_vrmpy_VbVb(k0, q3));
            HVX_Vector s04 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q4), Q6_Vw_vrmpy_VbVb(k0, q4));
            k0 = kh[2]; k1 = kh[3];
            HVX_Vector p00 = kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q0), Q6_Vw_vrmpy_VbVb(k0, q0)), s00);
            HVX_Vector p01 = kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q1), Q6_Vw_vrmpy_VbVb(k0, q1)), s01);
            HVX_Vector p02 = kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q2), Q6_Vw_vrmpy_VbVb(k0, q2)), s02);
            HVX_Vector p03 = kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q3), Q6_Vw_vrmpy_VbVb(k0, q3)), s03);
            HVX_Vector p04 = kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q4), Q6_Vw_vrmpy_VbVb(k0, q4)), s04);
            k0 = kh[4]; k1 = kh[5];
            s00 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q0), Q6_Vw_vrmpy_VbVb(k0, q0));
            s01 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q1), Q6_Vw_vrmpy_VbVb(k0, q1));
            s02 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q2), Q6_Vw_vrmpy_VbVb(k0, q2));
            s03 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q3), Q6_Vw_vrmpy_VbVb(k0, q3));
            s04 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q4), Q6_Vw_vrmpy_VbVb(k0, q4));
            k0 = kh[6]; k1 = kh[7];
            HVX_Vector d0 = kv_q8_deal_add_w(kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q0), Q6_Vw_vrmpy_VbVb(k0, q0)), s00), p00);
            HVX_Vector d1 = kv_q8_deal_add_w(kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q1), Q6_Vw_vrmpy_VbVb(k0, q1)), s01), p01);
            HVX_Vector d2 = kv_q8_deal_add_w(kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q2), Q6_Vw_vrmpy_VbVb(k0, q2)), s02), p02);
            HVX_Vector d3 = kv_q8_deal_add_w(kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q3), Q6_Vw_vrmpy_VbVb(k0, q3)), s03), p03);
            HVX_Vector d4 = kv_q8_deal_add_w(kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q4), Q6_Vw_vrmpy_VbVb(k0, q4)), s04), p04);
            if (half == 0u) { lo0 = d0; lo1 = d1; lo2 = d2; lo3 = d3; lo4 = d4; }
            else            { hi0 = d0; hi1 = d1; hi2 = d2; hi3 = d3; hi4 = d4; }
        }
        HVX_Vector k_sc_hf = kv_q8_load_sc64(k_sc_ptr);
        HVX_VectorPair k_sc_eo = Q6_Wqf32_vmpy_VhfVhf(k_sc_hf, v_one_hf);
        HVX_Vector k_sc_e = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(k_sc_eo));
        HVX_Vector k_sc_o = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(k_sc_eo));
        kv_q8_fold64_store(lo0, hi0, k_sc_e, k_sc_o, q_sc_e[0], q_sc_o[0], hd, blk_p[0] + t_off, n_write, tmp_f32);
        kv_q8_fold64_store(lo1, hi1, k_sc_e, k_sc_o, q_sc_e[1], q_sc_o[1], hd, blk_p[1] + t_off, n_write, tmp_f32);
        kv_q8_fold64_store(lo2, hi2, k_sc_e, k_sc_o, q_sc_e[2], q_sc_o[2], hd, blk_p[2] + t_off, n_write, tmp_f32);
        kv_q8_fold64_store(lo3, hi3, k_sc_e, k_sc_o, q_sc_e[3], q_sc_o[3], hd, blk_p[3] + t_off, n_write, tmp_f32);
        kv_q8_fold64_store(lo4, hi4, k_sc_e, k_sc_o, q_sc_e[4], q_sc_o[4], hd, blk_p[4] + t_off, n_write, tmp_f32);
    } else if (g_sz == 2u) {
        HVX_Vector q0 = q_i8[0][0], q1 = q_i8[1][0];
        HVX_Vector lo0 = kv_q8_k8_1vec_1h(kv + 0u, q0);
        HVX_Vector lo1 = kv_q8_k8_1vec_1h(kv + 0u, q1);
        HVX_Vector hi0 = kv_q8_k8_1vec_1h(kv + 8u, q0);
        HVX_Vector hi1 = kv_q8_k8_1vec_1h(kv + 8u, q1);
        HVX_Vector k_sc_hf = kv_q8_load_sc64(k_sc_ptr);
        HVX_VectorPair k_sc_eo = Q6_Wqf32_vmpy_VhfVhf(k_sc_hf, v_one_hf);
        HVX_Vector k_sc_e = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(k_sc_eo));
        HVX_Vector k_sc_o = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(k_sc_eo));
        kv_q8_fold64_store(lo0, hi0, k_sc_e, k_sc_o, q_sc_e[0], q_sc_o[0], hd, blk_p[0] + t_off, n_write, tmp_f32);
        kv_q8_fold64_store(lo1, hi1, k_sc_e, k_sc_o, q_sc_e[1], q_sc_o[1], hd, blk_p[1] + t_off, n_write, tmp_f32);
    } else {
        HVX_Vector k_sc_hf = kv_q8_load_sc64(k_sc_ptr);
        HVX_VectorPair k_sc_eo = Q6_Wqf32_vmpy_VhfVhf(k_sc_hf, v_one_hf);
        HVX_Vector k_sc_e = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(k_sc_eo));
        HVX_Vector k_sc_o = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(k_sc_eo));
        for (uint32_t h = 0u; h < g_sz; h++) {
            HVX_Vector q0 = q_i8[h][0];
            HVX_Vector lo = kv_q8_k8_1vec_1h(kv + 0u, q0);
            HVX_Vector hi = kv_q8_k8_1vec_1h(kv + 8u, q0);
            kv_q8_fold64_store(lo, hi, k_sc_e, k_sc_o, q_sc_e[h], q_sc_o[h], hd, blk_p[h] + t_off, n_write, tmp_f32);
        }
    }
}

// Offset-64B K-dot chunk for hd == 64 (16 pairs of tokens starting at +64B mod 128).
// Uses carry-valign across aligned 128B loads ka[0..16] -> 1 aligned load per 128 KV bytes!
__attribute__((noinline))
static void kv_q8_k_chunk16_hd64_off64(
    const HVX_Vector * __restrict ka,
    const uint16_t * __restrict k_sc_ptr,
    const HVX_Vector (* __restrict q_i8)[4],
    const HVX_Vector * __restrict q_sc_e,
    const HVX_Vector * __restrict q_sc_o,
    uint32_t g_sz,
    float (* __restrict blk_p)[KV_Q8_BLK_B],
    uint32_t t_off,
    uint32_t n_write,
    float * __restrict tmp_f32
) {
    HVX_Vector v_one_hf = Q6_Vh_vsplat_R(0x3c00);

    HVX_Vector dots_lo[5], dots_hi[5];
    HVX_Vector v_prev = ka[0];
    for (uint32_t half = 0u; half < 2u; half++) {
        HVX_Vector p0[5], p1[5];
        for (uint32_t qtr = 0u; qtr < 2u; qtr++) {
            uint32_t base = (half << 3) + (qtr << 2);
            HVX_Vector n0 = ka[base + 1u];
            HVX_Vector n1 = ka[base + 2u];
            HVX_Vector n2 = ka[base + 3u];
            HVX_Vector n3 = ka[base + 4u];
            HVX_Vector k0 = Q6_V_valign_VVR(n0, v_prev, 64);
            HVX_Vector k1 = Q6_V_valign_VVR(n1, n0, 64);
            HVX_Vector k2 = Q6_V_valign_VVR(n2, n1, 64);
            HVX_Vector k3 = Q6_V_valign_VVR(n3, n2, 64);
            v_prev = n3;
            for (uint32_t h = 0u; h < g_sz; h++) {
                HVX_Vector qh = q_i8[h][0];
                HVX_Vector s0 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, qh), Q6_Vw_vrmpy_VbVb(k0, qh));
                HVX_Vector s1 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k3, qh), Q6_Vw_vrmpy_VbVb(k2, qh));
                if (qtr == 0u) p0[h] = kv_q8_deal_add_w(s1, s0);
                else           p1[h] = kv_q8_deal_add_w(s1, s0);
            }
        }
        for (uint32_t h = 0u; h < g_sz; h++) {
            if (half == 0u) dots_lo[h] = kv_q8_deal_add_w(p1[h], p0[h]);
            else            dots_hi[h] = kv_q8_deal_add_w(p1[h], p0[h]);
        }
    }
    HVX_Vector k_sc_hf = kv_q8_load_sc64(k_sc_ptr);
    HVX_VectorPair k_sc_eo = Q6_Wqf32_vmpy_VhfVhf(k_sc_hf, v_one_hf);
    HVX_Vector k_sc_e = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(k_sc_eo));
    HVX_Vector k_sc_o = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(k_sc_eo));
    for (uint32_t h = 0u; h < g_sz; h++) {
        kv_q8_fold64_store(dots_lo[h], dots_hi[h], k_sc_e, k_sc_o, q_sc_e[h], q_sc_o[h], 64u, blk_p[h] + t_off, n_write, tmp_f32);
    }
}

// 16-K-vector K-dot chunk for hd == 256 (8 tokens x 2 K vecs/tok = 64 groups).
__attribute__((noinline))
static void kv_q8_k_chunk16_hd256(
    const HVX_Vector * __restrict kv,
    const uint16_t * __restrict k_sc_ptr,
    const HVX_Vector (* __restrict q_i8)[4],
    const HVX_Vector * __restrict q_sc_e,
    const HVX_Vector * __restrict q_sc_o,
    uint32_t g_sz,
    float (* __restrict blk_p)[KV_Q8_BLK_B],
    uint32_t t_off,
    uint32_t n_write,
    float * __restrict tmp_f32
) {
    HVX_Vector v_one_hf = Q6_Vh_vsplat_R(0x3c00);

    if (g_sz == 4u) {
        HVX_Vector q00 = q_i8[0][0], q01 = q_i8[0][1];
        HVX_Vector q10 = q_i8[1][0], q11 = q_i8[1][1];
        HVX_Vector q20 = q_i8[2][0], q21 = q_i8[2][1];
        HVX_Vector q30 = q_i8[3][0], q31 = q_i8[3][1];
        HVX_Vector lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3;
        {
            HVX_Vector k0 = kv[0], k1 = kv[1];
            HVX_Vector s00 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q01), Q6_Vw_vrmpy_VbVb(k0, q00));
            HVX_Vector s01 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q11), Q6_Vw_vrmpy_VbVb(k0, q10));
            HVX_Vector s02 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q21), Q6_Vw_vrmpy_VbVb(k0, q20));
            HVX_Vector s03 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q31), Q6_Vw_vrmpy_VbVb(k0, q30));
            k0 = kv[2]; k1 = kv[3];
            HVX_Vector p00 = kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q01), Q6_Vw_vrmpy_VbVb(k0, q00)), s00);
            HVX_Vector p01 = kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q11), Q6_Vw_vrmpy_VbVb(k0, q10)), s01);
            HVX_Vector p02 = kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q21), Q6_Vw_vrmpy_VbVb(k0, q20)), s02);
            HVX_Vector p03 = kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q31), Q6_Vw_vrmpy_VbVb(k0, q30)), s03);
            k0 = kv[4]; k1 = kv[5];
            s00 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q01), Q6_Vw_vrmpy_VbVb(k0, q00));
            s01 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q11), Q6_Vw_vrmpy_VbVb(k0, q10));
            s02 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q21), Q6_Vw_vrmpy_VbVb(k0, q20));
            s03 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q31), Q6_Vw_vrmpy_VbVb(k0, q30));
            k0 = kv[6]; k1 = kv[7];
            lo0 = kv_q8_deal_add_w(kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q01), Q6_Vw_vrmpy_VbVb(k0, q00)), s00), p00);
            lo1 = kv_q8_deal_add_w(kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q11), Q6_Vw_vrmpy_VbVb(k0, q10)), s01), p01);
            lo2 = kv_q8_deal_add_w(kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q21), Q6_Vw_vrmpy_VbVb(k0, q20)), s02), p02);
            lo3 = kv_q8_deal_add_w(kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q31), Q6_Vw_vrmpy_VbVb(k0, q30)), s03), p03);
        }
        {
            HVX_Vector k0 = kv[8], k1 = kv[9];
            HVX_Vector s00 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q01), Q6_Vw_vrmpy_VbVb(k0, q00));
            HVX_Vector s01 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q11), Q6_Vw_vrmpy_VbVb(k0, q10));
            HVX_Vector s02 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q21), Q6_Vw_vrmpy_VbVb(k0, q20));
            HVX_Vector s03 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q31), Q6_Vw_vrmpy_VbVb(k0, q30));
            k0 = kv[10]; k1 = kv[11];
            HVX_Vector p00 = kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q01), Q6_Vw_vrmpy_VbVb(k0, q00)), s00);
            HVX_Vector p01 = kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q11), Q6_Vw_vrmpy_VbVb(k0, q10)), s01);
            HVX_Vector p02 = kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q21), Q6_Vw_vrmpy_VbVb(k0, q20)), s02);
            HVX_Vector p03 = kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q31), Q6_Vw_vrmpy_VbVb(k0, q30)), s03);
            k0 = kv[12]; k1 = kv[13];
            s00 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q01), Q6_Vw_vrmpy_VbVb(k0, q00));
            s01 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q11), Q6_Vw_vrmpy_VbVb(k0, q10));
            s02 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q21), Q6_Vw_vrmpy_VbVb(k0, q20));
            s03 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q31), Q6_Vw_vrmpy_VbVb(k0, q30));
            k0 = kv[14]; k1 = kv[15];
            hi0 = kv_q8_deal_add_w(kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q01), Q6_Vw_vrmpy_VbVb(k0, q00)), s00), p00);
            hi1 = kv_q8_deal_add_w(kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q11), Q6_Vw_vrmpy_VbVb(k0, q10)), s01), p01);
            hi2 = kv_q8_deal_add_w(kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q21), Q6_Vw_vrmpy_VbVb(k0, q20)), s02), p02);
            hi3 = kv_q8_deal_add_w(kv_q8_deal_add_w(kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q31), Q6_Vw_vrmpy_VbVb(k0, q30)), s03), p03);
        }
        HVX_Vector k_sc_hf = kv_q8_load_sc64(k_sc_ptr);
        HVX_VectorPair k_sc_eo = Q6_Wqf32_vmpy_VhfVhf(k_sc_hf, v_one_hf);
        HVX_Vector k_sc_e = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(k_sc_eo));
        HVX_Vector k_sc_o = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(k_sc_eo));
        kv_q8_fold64_store(lo0, hi0, k_sc_e, k_sc_o, q_sc_e[0], q_sc_o[0], 256u, blk_p[0] + t_off, n_write, tmp_f32);
        kv_q8_fold64_store(lo1, hi1, k_sc_e, k_sc_o, q_sc_e[1], q_sc_o[1], 256u, blk_p[1] + t_off, n_write, tmp_f32);
        kv_q8_fold64_store(lo2, hi2, k_sc_e, k_sc_o, q_sc_e[2], q_sc_o[2], 256u, blk_p[2] + t_off, n_write, tmp_f32);
        kv_q8_fold64_store(lo3, hi3, k_sc_e, k_sc_o, q_sc_e[3], q_sc_o[3], 256u, blk_p[3] + t_off, n_write, tmp_f32);
    } else {
        HVX_Vector k_sc_hf = kv_q8_load_sc64(k_sc_ptr);
        HVX_VectorPair k_sc_eo = Q6_Wqf32_vmpy_VhfVhf(k_sc_hf, v_one_hf);
        HVX_Vector k_sc_e = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(k_sc_eo));
        HVX_Vector k_sc_o = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(k_sc_eo));
        for (uint32_t h = 0u; h < g_sz; h++) {
            HVX_Vector qa = q_i8[h][0], qb = q_i8[h][1];
            HVX_Vector s0 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(kv[ 1], qb), Q6_Vw_vrmpy_VbVb(kv[ 0], qa));
            HVX_Vector s1 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(kv[ 3], qb), Q6_Vw_vrmpy_VbVb(kv[ 2], qa));
            HVX_Vector s2 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(kv[ 5], qb), Q6_Vw_vrmpy_VbVb(kv[ 4], qa));
            HVX_Vector s3 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(kv[ 7], qb), Q6_Vw_vrmpy_VbVb(kv[ 6], qa));
            HVX_Vector lo = kv_q8_pack32_dots(s0, s1, s2, s3);
            HVX_Vector s4 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(kv[ 9], qb), Q6_Vw_vrmpy_VbVb(kv[ 8], qa));
            HVX_Vector s5 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(kv[11], qb), Q6_Vw_vrmpy_VbVb(kv[10], qa));
            HVX_Vector s6 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(kv[13], qb), Q6_Vw_vrmpy_VbVb(kv[12], qa));
            HVX_Vector s7 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(kv[15], qb), Q6_Vw_vrmpy_VbVb(kv[14], qa));
            HVX_Vector hi = kv_q8_pack32_dots(s4, s5, s6, s7);
            kv_q8_fold64_store(lo, hi, k_sc_e, k_sc_o, q_sc_e[h], q_sc_o[h], 256u, blk_p[h] + t_off, n_write, tmp_f32);
        }
    }
}

// 16-K-vector K-dot chunk for hd == 512 (4 tokens x 4 K vecs/tok = 64 groups).
__attribute__((noinline))
static void kv_q8_k_chunk16_hd512(
    const HVX_Vector * __restrict kv,
    const uint16_t * __restrict k_sc_ptr,
    const HVX_Vector (* __restrict q_i8)[4],
    const HVX_Vector * __restrict q_sc_e,
    const HVX_Vector * __restrict q_sc_o,
    uint32_t g_sz,
    float (* __restrict blk_p)[KV_Q8_BLK_B],
    uint32_t t_off,
    uint32_t n_write,
    float * __restrict tmp_f32
) {
    HVX_Vector v_one_hf = Q6_Vh_vsplat_R(0x3c00);

    HVX_Vector dots_lo[5], dots_hi[5];
    for (uint32_t half = 0u; half < 2u; half++) {
        const HVX_Vector *kh = kv + (half << 3);
        HVX_Vector p0[5], p1[5];
        for (uint32_t tok = 0u; tok < 2u; tok++) {
            HVX_Vector k0 = kh[(tok << 2) + 0u];
            HVX_Vector k1 = kh[(tok << 2) + 1u];
            HVX_Vector k2 = kh[(tok << 2) + 2u];
            HVX_Vector k3 = kh[(tok << 2) + 3u];
            for (uint32_t h = 0u; h < g_sz; h++) {
                HVX_Vector s0 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k1, q_i8[h][1]), Q6_Vw_vrmpy_VbVb(k0, q_i8[h][0]));
                HVX_Vector s1 = kv_q8_deal_add_w(Q6_Vw_vrmpy_VbVb(k3, q_i8[h][3]), Q6_Vw_vrmpy_VbVb(k2, q_i8[h][2]));
                if (tok == 0u) p0[h] = kv_q8_deal_add_w(s1, s0);
                else           p1[h] = kv_q8_deal_add_w(s1, s0);
            }
        }
        for (uint32_t h = 0u; h < g_sz; h++) {
            if (half == 0u) dots_lo[h] = kv_q8_deal_add_w(p1[h], p0[h]);
            else            dots_hi[h] = kv_q8_deal_add_w(p1[h], p0[h]);
        }
    }
    HVX_Vector k_sc_hf = kv_q8_load_sc64(k_sc_ptr);
    HVX_VectorPair k_sc_eo = Q6_Wqf32_vmpy_VhfVhf(k_sc_hf, v_one_hf);
    HVX_Vector k_sc_e = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(k_sc_eo));
    HVX_Vector k_sc_o = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(k_sc_eo));
    for (uint32_t h = 0u; h < g_sz; h++) {
        kv_q8_fold64_store(dots_lo[h], dots_hi[h], k_sc_e, k_sc_o, q_sc_e[h], q_sc_o[h], 512u, blk_p[h] + t_off, n_write, tmp_f32);
    }
}

// ============================================================================
// V-Accumulation Leaf Kernels (int16 weights x widened int16 V -> int32 pairs)
//
// Zero-shuffle even/odd group pairing:
//   Input vb has 4 32-byte groups [A, B, C, D].
//   1. vp = Q6_Wh_vunpack_Vb(vb)         -> lo=[A(32h), B(32h)], hi=[C(32h), D(32h)]
//   2. d  = Q6_W_vdeal_VVR(hi, lo, -64)  -> lo=[A(32h), C(32h)], hi=[B(32h), D(32h)]
//   3. ve = Q6_W_vshuff_VVR(hi, lo, -2)  -> lo=[A0,B0,A1,B1,...,A31,B31],
//                                           hi=[C0,D0,C1,D1,...,C31,D31]
//   Done ONCE per 128B V load and shared across all g_sz heads!
//   Then for each head, ONE 32-bit word load `u = (wB << 16) | wA` splatted via
//   `Q6_V_vsplat_R(u)` feeds `Q6_Ww_vmpyacc_WwVhVh(acc, ve.lo, vsplat(u))`,
//   producing `acc.lo = linear A*wA [0..31]` and `acc.hi = linear B*wB [0..31]`
//   directly with ZERO bitsplit, ZERO vmux, and ZERO end-of-block vshuff!
// ============================================================================

static __attribute__((always_inline)) inline HVX_VectorPair kv_q8_v_widen_pair(HVX_Vector vb) {
    HVX_VectorPair vp = Q6_Wh_vunpack_Vb(vb);
    HVX_VectorPair d  = Q6_W_vdeal_VVR(Q6_V_hi_W(vp), Q6_V_lo_W(vp), -64);
    return Q6_W_vshuff_VVR(Q6_V_hi_W(d), Q6_V_lo_W(d), -2);
}

static __attribute__((always_inline)) inline void kv_q8_v_flush_pair64(
    HVX_VectorPair acc, HVX_Vector v_deq, HVX_Vector *out_v0, HVX_Vector *out_v1
) {
    HVX_Vector f0 = Q6_Vsf_equals_Vw(Q6_V_lo_W(acc));
    HVX_Vector f1 = Q6_Vsf_equals_Vw(Q6_V_hi_W(acc));
    *out_v0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(f0, v_deq), *out_v0));
    *out_v1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(f1, v_deq), *out_v1));
}

// One 128-element V slice (for hd in {128, 256, 512}) over `n_act` active tokens.
__attribute__((noinline))
static void kv_q8_v_slice128(
    const int8_t * __restrict v_q_head,
    const uint32_t * __restrict act_slot,
    const uint32_t * __restrict act_tok,
    uint32_t n_act,
    uint32_t dense_contig,
    uint32_t slot_start,
    uint32_t hd,
    uint32_t sl,
    const int16_t * __restrict w_i16_base,
    uint32_t w_head_stride,
    const float * __restrict w_deq,
    const uint32_t * __restrict head_active,
    uint32_t g_sz,
    HVX_Vector (* __restrict out_acc)[16]
) {
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_VectorPair z_pair = Q6_W_vcombine_VV(v_zero, v_zero);
    uint32_t n_groups = hd >> 5;
    uint32_t g_off = sl << 2;
    size_t sl_byte_off = (size_t)sl << 7;
    const int8_t *v_contig = v_q_head + (size_t)slot_start * hd + sl_byte_off;

    if (g_sz == 4u) {
        HVX_VectorPair a0l = z_pair, a0h = z_pair;
        HVX_VectorPair a1l = z_pair, a1h = z_pair;
        HVX_VectorPair a2l = z_pair, a2h = z_pair;
        HVX_VectorPair a3l = z_pair, a3h = z_pair;
        const int16_t *w0_b = w_i16_base + (size_t)0u * w_head_stride + g_off;
        const int16_t *w1_b = w_i16_base + (size_t)1u * w_head_stride + g_off;
        const int16_t *w2_b = w_i16_base + (size_t)2u * w_head_stride + g_off;
        const int16_t *w3_b = w_i16_base + (size_t)3u * w_head_stride + g_off;

        if (dense_contig) {
            for (uint32_t k = 0u; k < n_act; k++) {
                HVX_VectorPair ve = kv_q8_v_widen_pair(*(const HVX_Vector *)(v_contig + (size_t)k * hd));
                HVX_Vector vlo = Q6_V_lo_W(ve);
                HVX_Vector vhi = Q6_V_hi_W(ve);
                size_t wo = (size_t)k * n_groups;
                const int32_t *p0 = (const int32_t *)(w0_b + wo);
                const int32_t *p1 = (const int32_t *)(w1_b + wo);
                const int32_t *p2 = (const int32_t *)(w2_b + wo);
                const int32_t *p3 = (const int32_t *)(w3_b + wo);
                a0l = Q6_Ww_vmpyacc_WwVhVh(a0l, vlo, Q6_V_vsplat_R(p0[0]));
                a0h = Q6_Ww_vmpyacc_WwVhVh(a0h, vhi, Q6_V_vsplat_R(p0[1]));
                a1l = Q6_Ww_vmpyacc_WwVhVh(a1l, vlo, Q6_V_vsplat_R(p1[0]));
                a1h = Q6_Ww_vmpyacc_WwVhVh(a1h, vhi, Q6_V_vsplat_R(p1[1]));
                a2l = Q6_Ww_vmpyacc_WwVhVh(a2l, vlo, Q6_V_vsplat_R(p2[0]));
                a2h = Q6_Ww_vmpyacc_WwVhVh(a2h, vhi, Q6_V_vsplat_R(p2[1]));
                a3l = Q6_Ww_vmpyacc_WwVhVh(a3l, vlo, Q6_V_vsplat_R(p3[0]));
                a3h = Q6_Ww_vmpyacc_WwVhVh(a3h, vhi, Q6_V_vsplat_R(p3[1]));
            }
        } else {
            for (uint32_t k = 0u; k < n_act; k++) {
                HVX_VectorPair ve = kv_q8_v_widen_pair(*(const HVX_Vector *)(v_q_head + (size_t)act_slot[k] * hd + sl_byte_off));
                HVX_Vector vlo = Q6_V_lo_W(ve);
                HVX_Vector vhi = Q6_V_hi_W(ve);
                size_t wo = (size_t)act_tok[k] * n_groups;
                const int32_t *p0 = (const int32_t *)(w0_b + wo);
                const int32_t *p1 = (const int32_t *)(w1_b + wo);
                const int32_t *p2 = (const int32_t *)(w2_b + wo);
                const int32_t *p3 = (const int32_t *)(w3_b + wo);
                a0l = Q6_Ww_vmpyacc_WwVhVh(a0l, vlo, Q6_V_vsplat_R(p0[0]));
                a0h = Q6_Ww_vmpyacc_WwVhVh(a0h, vhi, Q6_V_vsplat_R(p0[1]));
                a1l = Q6_Ww_vmpyacc_WwVhVh(a1l, vlo, Q6_V_vsplat_R(p1[0]));
                a1h = Q6_Ww_vmpyacc_WwVhVh(a1h, vhi, Q6_V_vsplat_R(p1[1]));
                a2l = Q6_Ww_vmpyacc_WwVhVh(a2l, vlo, Q6_V_vsplat_R(p2[0]));
                a2h = Q6_Ww_vmpyacc_WwVhVh(a2h, vhi, Q6_V_vsplat_R(p2[1]));
                a3l = Q6_Ww_vmpyacc_WwVhVh(a3l, vlo, Q6_V_vsplat_R(p3[0]));
                a3h = Q6_Ww_vmpyacc_WwVhVh(a3h, vhi, Q6_V_vsplat_R(p3[1]));
            }
        }
        uint32_t ov = sl << 2;
        if (head_active[0]) { HVX_Vector vs = hvx_splat_f32(w_deq[0]); kv_q8_v_flush_pair64(a0l, vs, &out_acc[0][ov+0u], &out_acc[0][ov+1u]); kv_q8_v_flush_pair64(a0h, vs, &out_acc[0][ov+2u], &out_acc[0][ov+3u]); }
        if (head_active[1]) { HVX_Vector vs = hvx_splat_f32(w_deq[1]); kv_q8_v_flush_pair64(a1l, vs, &out_acc[1][ov+0u], &out_acc[1][ov+1u]); kv_q8_v_flush_pair64(a1h, vs, &out_acc[1][ov+2u], &out_acc[1][ov+3u]); }
        if (head_active[2]) { HVX_Vector vs = hvx_splat_f32(w_deq[2]); kv_q8_v_flush_pair64(a2l, vs, &out_acc[2][ov+0u], &out_acc[2][ov+1u]); kv_q8_v_flush_pair64(a2h, vs, &out_acc[2][ov+2u], &out_acc[2][ov+3u]); }
        if (head_active[3]) { HVX_Vector vs = hvx_splat_f32(w_deq[3]); kv_q8_v_flush_pair64(a3l, vs, &out_acc[3][ov+0u], &out_acc[3][ov+1u]); kv_q8_v_flush_pair64(a3h, vs, &out_acc[3][ov+2u], &out_acc[3][ov+3u]); }
    } else if (g_sz == 5u) {
        HVX_VectorPair a0l = z_pair, a0h = z_pair;
        HVX_VectorPair a1l = z_pair, a1h = z_pair;
        HVX_VectorPair a2l = z_pair, a2h = z_pair;
        HVX_VectorPair a3l = z_pair, a3h = z_pair;
        HVX_VectorPair a4l = z_pair, a4h = z_pair;
        const int16_t *w0_b = w_i16_base + (size_t)0u * w_head_stride + g_off;
        const int16_t *w1_b = w_i16_base + (size_t)1u * w_head_stride + g_off;
        const int16_t *w2_b = w_i16_base + (size_t)2u * w_head_stride + g_off;
        const int16_t *w3_b = w_i16_base + (size_t)3u * w_head_stride + g_off;
        const int16_t *w4_b = w_i16_base + (size_t)4u * w_head_stride + g_off;
        for (uint32_t k = 0u; k < n_act; k++) {
            const int8_t *vp_ptr = dense_contig
                ? (v_contig + (size_t)k * hd)
                : (v_q_head + (size_t)act_slot[k] * hd + sl_byte_off);
            HVX_VectorPair ve = kv_q8_v_widen_pair(*(const HVX_Vector *)vp_ptr);
            HVX_Vector vlo = Q6_V_lo_W(ve);
            HVX_Vector vhi = Q6_V_hi_W(ve);
            size_t wo = (size_t)(dense_contig ? k : act_tok[k]) * n_groups;
            const int32_t *p0 = (const int32_t *)(w0_b + wo);
            const int32_t *p1 = (const int32_t *)(w1_b + wo);
            const int32_t *p2 = (const int32_t *)(w2_b + wo);
            const int32_t *p3 = (const int32_t *)(w3_b + wo);
            const int32_t *p4 = (const int32_t *)(w4_b + wo);
            a0l = Q6_Ww_vmpyacc_WwVhVh(a0l, vlo, Q6_V_vsplat_R(p0[0]));
            a0h = Q6_Ww_vmpyacc_WwVhVh(a0h, vhi, Q6_V_vsplat_R(p0[1]));
            a1l = Q6_Ww_vmpyacc_WwVhVh(a1l, vlo, Q6_V_vsplat_R(p1[0]));
            a1h = Q6_Ww_vmpyacc_WwVhVh(a1h, vhi, Q6_V_vsplat_R(p1[1]));
            a2l = Q6_Ww_vmpyacc_WwVhVh(a2l, vlo, Q6_V_vsplat_R(p2[0]));
            a2h = Q6_Ww_vmpyacc_WwVhVh(a2h, vhi, Q6_V_vsplat_R(p2[1]));
            a3l = Q6_Ww_vmpyacc_WwVhVh(a3l, vlo, Q6_V_vsplat_R(p3[0]));
            a3h = Q6_Ww_vmpyacc_WwVhVh(a3h, vhi, Q6_V_vsplat_R(p3[1]));
            a4l = Q6_Ww_vmpyacc_WwVhVh(a4l, vlo, Q6_V_vsplat_R(p4[0]));
            a4h = Q6_Ww_vmpyacc_WwVhVh(a4h, vhi, Q6_V_vsplat_R(p4[1]));
        }
        uint32_t ov = sl << 2;
        if (head_active[0]) { HVX_Vector vs = hvx_splat_f32(w_deq[0]); kv_q8_v_flush_pair64(a0l, vs, &out_acc[0][ov+0u], &out_acc[0][ov+1u]); kv_q8_v_flush_pair64(a0h, vs, &out_acc[0][ov+2u], &out_acc[0][ov+3u]); }
        if (head_active[1]) { HVX_Vector vs = hvx_splat_f32(w_deq[1]); kv_q8_v_flush_pair64(a1l, vs, &out_acc[1][ov+0u], &out_acc[1][ov+1u]); kv_q8_v_flush_pair64(a1h, vs, &out_acc[1][ov+2u], &out_acc[1][ov+3u]); }
        if (head_active[2]) { HVX_Vector vs = hvx_splat_f32(w_deq[2]); kv_q8_v_flush_pair64(a2l, vs, &out_acc[2][ov+0u], &out_acc[2][ov+1u]); kv_q8_v_flush_pair64(a2h, vs, &out_acc[2][ov+2u], &out_acc[2][ov+3u]); }
        if (head_active[3]) { HVX_Vector vs = hvx_splat_f32(w_deq[3]); kv_q8_v_flush_pair64(a3l, vs, &out_acc[3][ov+0u], &out_acc[3][ov+1u]); kv_q8_v_flush_pair64(a3h, vs, &out_acc[3][ov+2u], &out_acc[3][ov+3u]); }
        if (head_active[4]) { HVX_Vector vs = hvx_splat_f32(w_deq[4]); kv_q8_v_flush_pair64(a4l, vs, &out_acc[4][ov+0u], &out_acc[4][ov+1u]); kv_q8_v_flush_pair64(a4h, vs, &out_acc[4][ov+2u], &out_acc[4][ov+3u]); }
    } else if (g_sz == 2u) {
        HVX_VectorPair a0l = z_pair, a0h = z_pair;
        HVX_VectorPair a1l = z_pair, a1h = z_pair;
        const int16_t *w0_b = w_i16_base + (size_t)0u * w_head_stride + g_off;
        const int16_t *w1_b = w_i16_base + (size_t)1u * w_head_stride + g_off;
        if (dense_contig) {
            for (uint32_t k = 0u; k < n_act; k++) {
                HVX_VectorPair ve = kv_q8_v_widen_pair(*(const HVX_Vector *)(v_contig + (size_t)k * hd));
                HVX_Vector vlo = Q6_V_lo_W(ve);
                HVX_Vector vhi = Q6_V_hi_W(ve);
                size_t wo = (size_t)k * n_groups;
                const int32_t *p0 = (const int32_t *)(w0_b + wo);
                const int32_t *p1 = (const int32_t *)(w1_b + wo);
                a0l = Q6_Ww_vmpyacc_WwVhVh(a0l, vlo, Q6_V_vsplat_R(p0[0]));
                a0h = Q6_Ww_vmpyacc_WwVhVh(a0h, vhi, Q6_V_vsplat_R(p0[1]));
                a1l = Q6_Ww_vmpyacc_WwVhVh(a1l, vlo, Q6_V_vsplat_R(p1[0]));
                a1h = Q6_Ww_vmpyacc_WwVhVh(a1h, vhi, Q6_V_vsplat_R(p1[1]));
            }
        } else {
            for (uint32_t k = 0u; k < n_act; k++) {
                HVX_VectorPair ve = kv_q8_v_widen_pair(*(const HVX_Vector *)(v_q_head + (size_t)act_slot[k] * hd + sl_byte_off));
                HVX_Vector vlo = Q6_V_lo_W(ve);
                HVX_Vector vhi = Q6_V_hi_W(ve);
                size_t wo = (size_t)act_tok[k] * n_groups;
                const int32_t *p0 = (const int32_t *)(w0_b + wo);
                const int32_t *p1 = (const int32_t *)(w1_b + wo);
                a0l = Q6_Ww_vmpyacc_WwVhVh(a0l, vlo, Q6_V_vsplat_R(p0[0]));
                a0h = Q6_Ww_vmpyacc_WwVhVh(a0h, vhi, Q6_V_vsplat_R(p0[1]));
                a1l = Q6_Ww_vmpyacc_WwVhVh(a1l, vlo, Q6_V_vsplat_R(p1[0]));
                a1h = Q6_Ww_vmpyacc_WwVhVh(a1h, vhi, Q6_V_vsplat_R(p1[1]));
            }
        }
        uint32_t ov = sl << 2;
        if (head_active[0]) { HVX_Vector vs = hvx_splat_f32(w_deq[0]); kv_q8_v_flush_pair64(a0l, vs, &out_acc[0][ov+0u], &out_acc[0][ov+1u]); kv_q8_v_flush_pair64(a0h, vs, &out_acc[0][ov+2u], &out_acc[0][ov+3u]); }
        if (head_active[1]) { HVX_Vector vs = hvx_splat_f32(w_deq[1]); kv_q8_v_flush_pair64(a1l, vs, &out_acc[1][ov+0u], &out_acc[1][ov+1u]); kv_q8_v_flush_pair64(a1h, vs, &out_acc[1][ov+2u], &out_acc[1][ov+3u]); }
    } else {
        HVX_VectorPair a0l = z_pair, a0h = z_pair;
        const int16_t *w0_b = w_i16_base + g_off;
        if (dense_contig) {
            for (uint32_t k = 0u; k < n_act; k++) {
                HVX_VectorPair ve = kv_q8_v_widen_pair(*(const HVX_Vector *)(v_contig + (size_t)k * hd));
                size_t wo = (size_t)k * n_groups;
                const int32_t *p0 = (const int32_t *)(w0_b + wo);
                a0l = Q6_Ww_vmpyacc_WwVhVh(a0l, Q6_V_lo_W(ve), Q6_V_vsplat_R(p0[0]));
                a0h = Q6_Ww_vmpyacc_WwVhVh(a0h, Q6_V_hi_W(ve), Q6_V_vsplat_R(p0[1]));
            }
        } else {
            for (uint32_t k = 0u; k < n_act; k++) {
                HVX_VectorPair ve = kv_q8_v_widen_pair(*(const HVX_Vector *)(v_q_head + (size_t)act_slot[k] * hd + sl_byte_off));
                size_t wo = (size_t)act_tok[k] * n_groups;
                const int32_t *p0 = (const int32_t *)(w0_b + wo);
                a0l = Q6_Ww_vmpyacc_WwVhVh(a0l, Q6_V_lo_W(ve), Q6_V_vsplat_R(p0[0]));
                a0h = Q6_Ww_vmpyacc_WwVhVh(a0h, Q6_V_hi_W(ve), Q6_V_vsplat_R(p0[1]));
            }
        }
        uint32_t ov = sl << 2;
        if (head_active[0]) { HVX_Vector vs = hvx_splat_f32(w_deq[0]); kv_q8_v_flush_pair64(a0l, vs, &out_acc[0][ov+0u], &out_acc[0][ov+1u]); kv_q8_v_flush_pair64(a0h, vs, &out_acc[0][ov+2u], &out_acc[0][ov+3u]); }
    }
}

// V accumulation for hd == 64 (64 bytes/token -> 2 tokens per aligned 128B V load!).
__attribute__((noinline))
static void kv_q8_v_hd64(
    const int8_t * __restrict v_q_head,
    const uint32_t * __restrict act_slot,
    const uint32_t * __restrict act_tok,
    uint32_t n_act,
    uint32_t dense_contig,
    uint32_t slot_start,
    const int16_t * __restrict w_i16_base,
    uint32_t w_head_stride,
    const float * __restrict w_deq,
    const uint32_t * __restrict head_active,
    uint32_t g_sz,
    HVX_Vector (* __restrict out_acc)[16]
) {
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_VectorPair z_pair = Q6_W_vcombine_VV(v_zero, v_zero);

    HVX_VectorPair acc[5];
    for (uint32_t h = 0u; h < g_sz; h++) acc[h] = z_pair;

    const int32_t *p0 = (const int32_t *)(w_i16_base + (size_t)0u * w_head_stride);
    const int32_t *p1 = (const int32_t *)(w_i16_base + (size_t)1u * w_head_stride);
    const int32_t *p2 = (const int32_t *)(w_i16_base + (size_t)2u * w_head_stride);
    const int32_t *p3 = (const int32_t *)(w_i16_base + (size_t)3u * w_head_stride);
    const int32_t *p4 = (const int32_t *)(w_i16_base + (size_t)4u * w_head_stride);

    if (dense_contig && n_act >= 2u) {
        const int8_t *vp0 = v_q_head + (size_t)slot_start * 64u;
        uint32_t n_pairs = n_act >> 1;
        uint32_t off64 = (((uintptr_t)vp0) & 64u) != 0u;
        const HVX_Vector *va = (const HVX_Vector *)((uintptr_t)vp0 & ~(uintptr_t)127u);
        HVX_Vector v_prev = off64 ? va[0] : v_zero;

        if (g_sz == 5u) {
            HVX_VectorPair a0 = z_pair, a1 = z_pair, a2 = z_pair, a3 = z_pair, a4 = z_pair;
            for (uint32_t pr = 0u; pr < n_pairs; pr++) {
                HVX_Vector vb;
                if (off64) { HVX_Vector vn = va[pr + 1u]; vb = Q6_V_valign_VVR(vn, v_prev, 64); v_prev = vn; }
                else       { vb = va[pr]; }
                HVX_VectorPair ve = kv_q8_v_widen_pair(vb);
                HVX_Vector vt0 = Q6_V_lo_W(ve);
                HVX_Vector vt1 = Q6_V_hi_W(ve);
                uint32_t t0 = pr << 1;
                a0 = Q6_Ww_vmpyacc_WwVhVh(a0, vt0, Q6_V_vsplat_R(p0[t0]));
                a1 = Q6_Ww_vmpyacc_WwVhVh(a1, vt0, Q6_V_vsplat_R(p1[t0]));
                a2 = Q6_Ww_vmpyacc_WwVhVh(a2, vt0, Q6_V_vsplat_R(p2[t0]));
                a3 = Q6_Ww_vmpyacc_WwVhVh(a3, vt0, Q6_V_vsplat_R(p3[t0]));
                a4 = Q6_Ww_vmpyacc_WwVhVh(a4, vt0, Q6_V_vsplat_R(p4[t0]));
                a0 = Q6_Ww_vmpyacc_WwVhVh(a0, vt1, Q6_V_vsplat_R(p0[t0 + 1u]));
                a1 = Q6_Ww_vmpyacc_WwVhVh(a1, vt1, Q6_V_vsplat_R(p1[t0 + 1u]));
                a2 = Q6_Ww_vmpyacc_WwVhVh(a2, vt1, Q6_V_vsplat_R(p2[t0 + 1u]));
                a3 = Q6_Ww_vmpyacc_WwVhVh(a3, vt1, Q6_V_vsplat_R(p3[t0 + 1u]));
                a4 = Q6_Ww_vmpyacc_WwVhVh(a4, vt1, Q6_V_vsplat_R(p4[t0 + 1u]));
            }
            acc[0] = a0; acc[1] = a1; acc[2] = a2; acc[3] = a3; acc[4] = a4;
        } else if (g_sz == 4u) {
            HVX_VectorPair a0 = z_pair, a1 = z_pair, a2 = z_pair, a3 = z_pair;
            for (uint32_t pr = 0u; pr < n_pairs; pr++) {
                HVX_Vector vb;
                if (off64) { HVX_Vector vn = va[pr + 1u]; vb = Q6_V_valign_VVR(vn, v_prev, 64); v_prev = vn; }
                else       { vb = va[pr]; }
                HVX_VectorPair ve = kv_q8_v_widen_pair(vb);
                HVX_Vector vt0 = Q6_V_lo_W(ve);
                HVX_Vector vt1 = Q6_V_hi_W(ve);
                uint32_t t0 = pr << 1;
                a0 = Q6_Ww_vmpyacc_WwVhVh(a0, vt0, Q6_V_vsplat_R(p0[t0]));
                a1 = Q6_Ww_vmpyacc_WwVhVh(a1, vt0, Q6_V_vsplat_R(p1[t0]));
                a2 = Q6_Ww_vmpyacc_WwVhVh(a2, vt0, Q6_V_vsplat_R(p2[t0]));
                a3 = Q6_Ww_vmpyacc_WwVhVh(a3, vt0, Q6_V_vsplat_R(p3[t0]));
                a0 = Q6_Ww_vmpyacc_WwVhVh(a0, vt1, Q6_V_vsplat_R(p0[t0 + 1u]));
                a1 = Q6_Ww_vmpyacc_WwVhVh(a1, vt1, Q6_V_vsplat_R(p1[t0 + 1u]));
                a2 = Q6_Ww_vmpyacc_WwVhVh(a2, vt1, Q6_V_vsplat_R(p2[t0 + 1u]));
                a3 = Q6_Ww_vmpyacc_WwVhVh(a3, vt1, Q6_V_vsplat_R(p3[t0 + 1u]));
            }
            acc[0] = a0; acc[1] = a1; acc[2] = a2; acc[3] = a3;
        } else if (g_sz == 2u) {
            HVX_VectorPair a0 = z_pair, a1 = z_pair;
            for (uint32_t pr = 0u; pr < n_pairs; pr++) {
                HVX_Vector vb;
                if (off64) { HVX_Vector vn = va[pr + 1u]; vb = Q6_V_valign_VVR(vn, v_prev, 64); v_prev = vn; }
                else       { vb = va[pr]; }
                HVX_VectorPair ve = kv_q8_v_widen_pair(vb);
                HVX_Vector vt0 = Q6_V_lo_W(ve);
                HVX_Vector vt1 = Q6_V_hi_W(ve);
                uint32_t t0 = pr << 1;
                a0 = Q6_Ww_vmpyacc_WwVhVh(a0, vt0, Q6_V_vsplat_R(p0[t0]));
                a1 = Q6_Ww_vmpyacc_WwVhVh(a1, vt0, Q6_V_vsplat_R(p1[t0]));
                a0 = Q6_Ww_vmpyacc_WwVhVh(a0, vt1, Q6_V_vsplat_R(p0[t0 + 1u]));
                a1 = Q6_Ww_vmpyacc_WwVhVh(a1, vt1, Q6_V_vsplat_R(p1[t0 + 1u]));
            }
            acc[0] = a0; acc[1] = a1;
        } else {
            HVX_VectorPair a0 = z_pair;
            for (uint32_t pr = 0u; pr < n_pairs; pr++) {
                HVX_Vector vb;
                if (off64) { HVX_Vector vn = va[pr + 1u]; vb = Q6_V_valign_VVR(vn, v_prev, 64); v_prev = vn; }
                else       { vb = va[pr]; }
                HVX_VectorPair ve = kv_q8_v_widen_pair(vb);
                uint32_t t0 = pr << 1;
                a0 = Q6_Ww_vmpyacc_WwVhVh(a0, Q6_V_lo_W(ve), Q6_V_vsplat_R(p0[t0]));
                a0 = Q6_Ww_vmpyacc_WwVhVh(a0, Q6_V_hi_W(ve), Q6_V_vsplat_R(p0[t0 + 1u]));
            }
            acc[0] = a0;
        }
        // Optional odd trailing token
        if (n_act & 1u) {
            uint32_t k = n_act - 1u;
            uintptr_t a = (uintptr_t)(vp0 + (size_t)k * 64u);
            HVX_VectorPair ve = kv_q8_v_widen_pair(*(const HVX_Vector *)(a & ~(uintptr_t)127u));
            HVX_Vector vt = ((a & 64u) == 0u) ? Q6_V_lo_W(ve) : Q6_V_hi_W(ve);
            for (uint32_t h = 0u; h < g_sz; h++) {
                const int32_t *ph = (const int32_t *)(w_i16_base + (size_t)h * w_head_stride);
                acc[h] = Q6_Ww_vmpyacc_WwVhVh(acc[h], vt, Q6_V_vsplat_R(ph[k]));
            }
        }
    } else {
        for (uint32_t k = 0u; k < n_act; k++) {
            uint32_t s = dense_contig ? (slot_start + k) : act_slot[k];
            uint32_t t = dense_contig ? k : act_tok[k];
            uintptr_t a = (uintptr_t)(v_q_head + (size_t)s * 64u);
            HVX_VectorPair ve = kv_q8_v_widen_pair(*(const HVX_Vector *)(a & ~(uintptr_t)127u));
            HVX_Vector vt = ((a & 64u) == 0u) ? Q6_V_lo_W(ve) : Q6_V_hi_W(ve);
            for (uint32_t h = 0u; h < g_sz; h++) {
                const int32_t *ph = (const int32_t *)(w_i16_base + (size_t)h * w_head_stride);
                acc[h] = Q6_Ww_vmpyacc_WwVhVh(acc[h], vt, Q6_V_vsplat_R(ph[t]));
            }
        }
    }

    for (uint32_t h = 0u; h < g_sz; h++) {
        if (head_active[h]) {
            HVX_Vector vs = hvx_splat_f32(w_deq[h]);
            kv_q8_v_flush_pair64(acc[h], vs, &out_acc[h][0], &out_acc[h][1]);
        }
    }
}

// ============================================================================
// Public Lockstep GQA Attention Kernel: hvx_attn_gqa_q8(...)
//
// Scratch layout inside `scores` (16384 floats = 65536 bytes, 128B aligned):
//   +0     .. +2560  (2560 B): float      blk_p[5][128]
//   +2560  .. +10752 (8192 B): float      v_sc_blk[128 * 16]
//   +10752 .. +11264  (512 B): float      v_sc_tok_max[128]
//   +11264 .. +31744 (20480 B): int16_t   w_i16_blk[5][128 * 16]
//   +31744 .. +41984 (10240 B): HVX_Vector out_acc[5][16]
//   +41984 .. +44544 (2560 B): HVX_Vector q_i8[5][4]
//   +44544 .. +45824 (1280 B): HVX_Vector q_sc_e[5], q_sc_o[5]
//   +45824 .. +47872 (2048 B): HVX_Vector k_tail_tmp[16]
//   +47872 .. +48000  (128 B): uint16_t   sc_pad[64]
//   +48000 .. +48512  (512 B): uint32_t   act_slot[128]
//   +48512 .. +49024  (512 B): uint32_t   act_tok[128]
//   +49024 .. +49152  (128 B): float      tmp_f32[32]
//   Total = 49152 bytes <= 65536 bytes (16384 floats).
// ============================================================================
// Attention stages. Each one stays out of line so that its HVX spill area is released before the
// next stage (or a K/V kernel) runs: hvx_attn_gqa_q8 runs on the 16 KB FastRPC server thread, up to
// ~7 KB below the RPC entry. crates/aegon-hexagon/tests/dsp_stack.rs guards the total.
__attribute__((noinline))
static void kv_q8_attn_quant_q(
    const float *q_base,
    uint32_t hd,
    uint32_t g_sz,
    float q_scale_mul,
    HVX_Vector (* __restrict q_i8)[4],
    HVX_Vector * __restrict q_sc_e,
    HVX_Vector * __restrict q_sc_o
) {
    uint32_t n_groups = hd >> 5;
    for (uint32_t h = 0u; h < g_sz; h++) {
        const float *qh = q_base + (size_t)h * hd;
        uint32_t q_al = (((uintptr_t)qh) & 127u) == 0u;
        float qs_e[32] __attribute__((aligned(128)));
        float qs_o[32] __attribute__((aligned(128)));
        uint32_t half_g = n_groups >> 1;

        if (hd == 64u) {
            HVX_Vector v0 = q_al ? ((const HVX_Vector *)qh)[0] : hvx_load_unaligned(qh + 0u);
            HVX_Vector v1 = q_al ? ((const HVX_Vector *)qh)[1] : hvx_load_unaligned(qh + 32u);
            float a0, a1;
            HVX_Vector iq0 = kv_q8_quant_group32_i32(v0, &a0);
            HVX_Vector iq1 = kv_q8_quant_group32_i32(v1, &a1);
            HVX_Vector h01 = Q6_Vh_vpacke_VwVw(iq1, iq0);
            q_i8[h][0] = Q6_Vb_vpacke_VhVh(h01, h01);
            q_sc_e[h] = hvx_splat_f32(a0 * q_scale_mul);
            q_sc_o[h] = hvx_splat_f32(a1 * q_scale_mul);
        } else {
            uint32_t n_v128 = hd >> 7;
            for (uint32_t blk = 0u; blk < n_v128; blk++) {
                uint32_t g0 = blk << 2;
                HVX_Vector v0 = q_al ? ((const HVX_Vector *)qh)[g0 + 0u] : hvx_load_unaligned(qh + ((g0 + 0u) << 5));
                HVX_Vector v1 = q_al ? ((const HVX_Vector *)qh)[g0 + 1u] : hvx_load_unaligned(qh + ((g0 + 1u) << 5));
                HVX_Vector v2 = q_al ? ((const HVX_Vector *)qh)[g0 + 2u] : hvx_load_unaligned(qh + ((g0 + 2u) << 5));
                HVX_Vector v3 = q_al ? ((const HVX_Vector *)qh)[g0 + 3u] : hvx_load_unaligned(qh + ((g0 + 3u) << 5));
                float a0, a1, a2, a3;
                HVX_Vector iq0 = kv_q8_quant_group32_i32(v0, &a0);
                HVX_Vector iq1 = kv_q8_quant_group32_i32(v1, &a1);
                HVX_Vector iq2 = kv_q8_quant_group32_i32(v2, &a2);
                HVX_Vector iq3 = kv_q8_quant_group32_i32(v3, &a3);
                HVX_Vector h01 = Q6_Vh_vpacke_VwVw(iq1, iq0);
                HVX_Vector h23 = Q6_Vh_vpacke_VwVw(iq3, iq2);
                q_i8[h][blk] = Q6_Vb_vpacke_VhVh(h23, h01);
                uint32_t p = blk << 1;
                qs_e[p + 0u] = a0 * q_scale_mul;
                qs_o[p + 0u] = a1 * q_scale_mul;
                qs_e[p + 1u] = a2 * q_scale_mul;
                qs_o[p + 1u] = a3 * q_scale_mul;
            }
            for (uint32_t i = half_g; i < 32u; i++) {
                qs_e[i] = qs_e[i - half_g];
                qs_o[i] = qs_o[i - half_g];
            }
            __builtin_memcpy(&q_sc_e[h], qs_e, 128u);
            __builtin_memcpy(&q_sc_o[h], qs_o, 128u);
        }
    }
}

__attribute__((noinline))
static uint32_t kv_q8_attn_softmax_blk(
    float (* __restrict blk_p)[KV_Q8_BLK_B],
    uint32_t blk_len,
    uint32_t g_sz,
    uint32_t n_vec_f32,
    uint32_t is_first,
    float * __restrict run_max,
    float * __restrict run_sum,
    HVX_Vector (* __restrict out_acc)[16],
    uint32_t * __restrict head_active
) {
    HVX_Vector v_zero = Q6_V_vzero();
    uint32_t any_active = 0u;
    uint32_t blk_vec32 = blk_len >> 5;
    uint32_t blk_rem32 = blk_len & 31u;
    uint32_t blk_pad32 = (blk_len + 31u) & ~31u;
    for (uint32_t h = 0u; h < g_sz; h++) {
        float *sc_h = blk_p[h];
        for (uint32_t t = blk_len; t < blk_pad32; t++) sc_h[t] = -1e30f;
        HVX_Vector vmax = hvx_splat_f32(-1e30f);
        for (uint32_t v = 0u; v < (blk_pad32 >> 5); v++) {
            vmax = Q6_Vsf_vmax_VsfVsf(vmax, ((const HVX_Vector *)sc_h)[v]);
        }
        vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vror_VR(vmax, 64));
        vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vror_VR(vmax, 32));
        vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vror_VR(vmax, 16));
        vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vror_VR(vmax, 8));
        vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vror_VR(vmax, 4));
        union { int32_t i; float f; } umx;
        umx.i = Q6_R_vextract_VR(vmax, 0);
        float blk_max = umx.f;
        float old_max = run_max[h];
        float new_max = (is_first || blk_max > old_max) ? blk_max : old_max;
        if (!is_first && new_max > old_max) {
            float alpha = kv_q8_expf_scalar(old_max - new_max);
            run_sum[h] *= alpha;
            HVX_Vector v_alpha = hvx_splat_f32(alpha);
            for (uint32_t v = 0u; v < n_vec_f32; v++) {
                out_acc[h][v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(out_acc[h][v], v_alpha));
            }
        }
        run_max[h] = new_max;
        if (blk_max - new_max <= -88.0f) {
            head_active[h] = 0u;
            continue;
        }
        head_active[h] = 1u;
        any_active = 1u;
        HVX_Vector v_neg_max = hvx_splat_f32(-new_max);
        HVX_Vector v_sum = v_zero;
        HVX_Vector *sv = (HVX_Vector *)sc_h;
        for (uint32_t v = 0u; v < blk_vec32; v++) {
            HVX_Vector ep = hvx_expf_fast(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(sv[v], v_neg_max)));
            sv[v] = ep;
            v_sum = Q6_Vqf32_vadd_Vqf32Vsf(v_sum, ep);
        }
        if (blk_rem32 > 0u) {
            HVX_Vector ep = hvx_expf_fast(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(sv[blk_vec32], v_neg_max)));
            HVX_VectorPred q_rem = Q6_Q_vsetq_R((int32_t)(blk_rem32 << 2));
            ep = Q6_V_vmux_QVV(q_rem, ep, v_zero);
            sv[blk_vec32] = ep;
            v_sum = Q6_Vqf32_vadd_Vqf32Vsf(v_sum, ep);
        }
        run_sum[h] += hvx_reduce_qf32_scalar(v_sum);
    }
    return any_active;
}

__attribute__((noinline))
static uint32_t kv_q8_attn_v_weights(
    const uint16_t *v_sc_head,
    uint32_t slot_blk,
    uint32_t blk_len,
    uint32_t kv_cap,
    uint32_t is_sliding,
    uint32_t hd,
    uint32_t toks_shift,
    uint32_t g_sz,
    uint32_t w_head_stride,
    float (*blk_p)[KV_Q8_BLK_B],
    float *v_sc_blk,
    float *v_sc_tok_max,
    int16_t *w_i16_base,
    HVX_Vector *k_tail_tmp,
    uint16_t *sc_pad,
    float *tmp_f32,
    uint32_t *head_active,
    float *w_deq
) {
    HVX_Vector v_zero     = Q6_V_vzero();
    HVX_Vector v_one_hf   = Q6_Vh_vsplat_R(0x3c00);
    uint32_t n_groups     = hd >> 5;
    uint32_t toks_per_64g = 1u << toks_shift;
    uint32_t blk_pad32    = (blk_len + 31u) & ~31u;

    {
        uint32_t sc_done = 0u;
        uint32_t s_cur = slot_blk;
        uint32_t t_done = 0u;
        while (t_done < blk_len) {
            uint32_t rem_t = blk_len - t_done;
            uint32_t n_st = (rem_t < toks_per_64g) ? rem_t : toks_per_64g;
            uint32_t contig = (n_st == toks_per_64g) && (!is_sliding || (s_cur + toks_per_64g <= kv_cap));
            HVX_Vector vhf;
            if (contig) {
                const uint16_t *sp = v_sc_head + (size_t)s_cur * n_groups;
                vhf = kv_q8_load_sc64(sp);
                s_cur += toks_per_64g;
                if (is_sliding && s_cur == kv_cap) s_cur = 0u;
            } else {
                *(HVX_Vector *)sc_pad = v_zero;
                for (uint32_t j = 0u; j < n_st; j++) {
                    __builtin_memcpy(sc_pad + (size_t)j * n_groups, v_sc_head + (size_t)s_cur * n_groups, (size_t)n_groups * 2u);
                    if (++s_cur == kv_cap && is_sliding) s_cur = 0u;
                }
                vhf = *(const HVX_Vector *)sc_pad;
            }
            HVX_VectorPair eo = Q6_Wqf32_vmpy_VhfVhf(vhf, v_one_hf);
            HVX_VectorPair lin = Q6_W_vshuff_VVR(
                Q6_Vsf_equals_Vqf32(Q6_V_hi_W(eo)),
                Q6_Vsf_equals_Vqf32(Q6_V_lo_W(eo)),
                -4
            );
            HVX_Vector *dst = (HVX_Vector *)(v_sc_blk + sc_done);
            dst[0] = Q6_V_lo_W(lin);
            dst[1] = Q6_V_hi_W(lin);
            sc_done += 64u;
            t_done += n_st;
        }
        if ((sc_done & 127u) != 0u) {
            HVX_Vector *dst = (HVX_Vector *)(v_sc_blk + sc_done);
            dst[0] = v_zero;
            dst[1] = v_zero;
        }
    }
    // Compute v_sc_tok_max[0..blk_len-1] = max_g v_sc_blk[t * n_groups + g] (zero udiv!)
    {
        uint32_t n_chunks = (blk_len + toks_per_64g - 1u) >> toks_shift;
        for (uint32_t c = 0u; c < n_chunks; c++) {
            const HVX_Vector *sv = (const HVX_Vector *)(v_sc_blk + (c << 6));
            HVX_VectorPair p0 = Q6_W_vdeal_VVR(sv[1], sv[0], -4);
            HVX_Vector m = Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(p0), Q6_V_hi_W(p0));
            if (hd == 64u) {
                ((HVX_Vector *)v_sc_tok_max)[c] = m;
            } else {
                HVX_VectorPair p1 = Q6_W_vdeal_VVR(m, m, -4);
                m = Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(p1), Q6_V_hi_W(p1));
                if (hd == 128u) {
                    *(HVX_Vector *)tmp_f32 = m;
                    __builtin_memcpy(v_sc_tok_max + (c << 4), tmp_f32, 64u);
                } else {
                    HVX_VectorPair p2 = Q6_W_vdeal_VVR(m, m, -4);
                    m = Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(p2), Q6_V_hi_W(p2));
                    if (hd == 256u) {
                        *(HVX_Vector *)tmp_f32 = m;
                        __builtin_memcpy(v_sc_tok_max + (c << 3), tmp_f32, 32u);
                    } else {
                        HVX_VectorPair p3 = Q6_W_vdeal_VVR(m, m, -4);
                        m = Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(p3), Q6_V_hi_W(p3));
                        *(HVX_Vector *)tmp_f32 = m;
                        __builtin_memcpy(v_sc_tok_max + (c << 2), tmp_f32, 16u);
                    }
                }
            }
        }
        for (uint32_t t = blk_len; t < blk_pad32; t++) v_sc_tok_max[t] = 0.0f;
    }
    // Quantize w_i16[h][t][g] = round(p[h][t] * v_sc[t][g] * (32767 / w_max[h]))
    uint32_t any_v_active = 0u;
    HVX_Vector v_half_f = hvx_splat_f32(0.5f);
    HVX_Vector v_i32767 = Q6_V_vsplat_R(32767);
    for (uint32_t h = 0u; h < g_sz; h++) {
        int16_t *wh = w_i16_base + (size_t)h * w_head_stride;
        if (!head_active[h]) {
            uint32_t nv_w = (blk_pad32 * n_groups + 63u) >> 6;
            HVX_Vector *wv = (HVX_Vector *)wh;
            for (uint32_t v = 0u; v < nv_w; v++) wv[v] = v_zero;
            continue;
        }
        const HVX_Vector *pv = (const HVX_Vector *)blk_p[h];
        const HVX_Vector *sm = (const HVX_Vector *)v_sc_tok_max;
        HVX_Vector wm = v_zero;
        for (uint32_t v = 0u; v < (blk_pad32 >> 5); v++) {
            HVX_Vector prod = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(pv[v], sm[v]));
            wm = Q6_Vsf_vmax_VsfVsf(wm, prod);
        }
        wm = Q6_Vsf_vmax_VsfVsf(wm, Q6_V_vror_VR(wm, 64));
        wm = Q6_Vsf_vmax_VsfVsf(wm, Q6_V_vror_VR(wm, 32));
        wm = Q6_Vsf_vmax_VsfVsf(wm, Q6_V_vror_VR(wm, 16));
        wm = Q6_Vsf_vmax_VsfVsf(wm, Q6_V_vror_VR(wm, 8));
        wm = Q6_Vsf_vmax_VsfVsf(wm, Q6_V_vror_VR(wm, 4));
        union { int32_t i; float f; } uwm;
        uwm.i = Q6_R_vextract_VR(wm, 0);
        float w_max = uwm.f;
        if (w_max <= 0.0f) {
            head_active[h] = 0u;
            uint32_t nv_w = (blk_pad32 * n_groups + 63u) >> 6;
            HVX_Vector *wv = (HVX_Vector *)wh;
            for (uint32_t v = 0u; v < nv_w; v++) wv[v] = v_zero;
            continue;
        }
        any_v_active = 1u;
        w_deq[h] = w_max * (1.0f / (32767.0f * 127.0f));
        float p_pre = 1.0f;
        float wm_eff = w_max;
        if (__builtin_expect(w_max < 7.888609052210118e-31f, 0)) {
            p_pre = 18446744073709551616.0f;
            wm_eff = w_max * p_pre;
        }
        float w_inv_f = 32767.0f / wm_eff;
        HVX_Vector v_winv = hvx_splat_f32(w_inv_f);
        HVX_Vector v_pre  = hvx_splat_f32(p_pre);
        HVX_Vector *w_dst = (HVX_Vector *)wh;
        const HVX_Vector *scv = (const HVX_Vector *)v_sc_blk;
        uint32_t n_pvec = blk_pad32 >> 5;
        if (hd == 64u) {
            for (uint32_t v = 0u; v < n_pvec; v++) {
                HVX_Vector ps = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(pv[v], v_pre));
                ps = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ps, v_winv));
                HVX_VectorPair dup = Q6_W_vshuff_VVR(ps, ps, -4);
                HVX_Vector f0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(dup), scv[(v << 1) + 0u]), v_half_f));
                HVX_Vector f1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(dup), scv[(v << 1) + 1u]), v_half_f));
                HVX_Vector i0 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_equals_Vsf(f0), v_zero), v_i32767);
                HVX_Vector i1 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_equals_Vsf(f1), v_zero), v_i32767);
                w_dst[v] = Q6_Vh_vpacke_VwVw(i1, i0);
            }
        } else if (hd == 128u) {
            for (uint32_t v = 0u; v < n_pvec; v++) {
                HVX_Vector ps = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(pv[v], v_pre));
                ps = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ps, v_winv));
                HVX_VectorPair d1 = Q6_W_vshuff_VVR(ps, ps, -4);
                HVX_VectorPair d2a = Q6_W_vshuff_VVR(Q6_V_lo_W(d1), Q6_V_lo_W(d1), -4);
                HVX_VectorPair d2b = Q6_W_vshuff_VVR(Q6_V_hi_W(d1), Q6_V_hi_W(d1), -4);
                uint32_t sb_i = v << 2;
                HVX_Vector f0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(d2a), scv[sb_i + 0u]), v_half_f));
                HVX_Vector f1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(d2a), scv[sb_i + 1u]), v_half_f));
                HVX_Vector f2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(d2b), scv[sb_i + 2u]), v_half_f));
                HVX_Vector f3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(d2b), scv[sb_i + 3u]), v_half_f));
                HVX_Vector i0 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_equals_Vsf(f0), v_zero), v_i32767);
                HVX_Vector i1 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_equals_Vsf(f1), v_zero), v_i32767);
                HVX_Vector i2 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_equals_Vsf(f2), v_zero), v_i32767);
                HVX_Vector i3 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_equals_Vsf(f3), v_zero), v_i32767);
                w_dst[(v << 1) + 0u] = Q6_Vh_vpacke_VwVw(i1, i0);
                w_dst[(v << 1) + 1u] = Q6_Vh_vpacke_VwVw(i3, i2);
            }
        } else {
            uint32_t out_idx = 0u;
            uint32_t sc_idx = 0u;
            float *p_tile = (float *)k_tail_tmp; // reuse 2KB k_tail_tmp (dead during V phase)
            for (uint32_t t = 0u; t < blk_len; t += toks_per_64g) {
                uint32_t nt = blk_len - t;
                if (nt > toks_per_64g) nt = toks_per_64g;
                for (uint32_t j = 0u; j < nt; j++) {
                    float ps_j = (blk_p[h][t + j] * p_pre) * w_inv_f;
                    float *dst_j = p_tile + j * n_groups;
                    for (uint32_t g = 0u; g < n_groups; g++) dst_j[g] = ps_j;
                }
                for (uint32_t j = nt * n_groups; j < 64u; j++) p_tile[j] = 0.0f;
                HVX_Vector f0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(((const HVX_Vector *)p_tile)[0], scv[sc_idx + 0u]), v_half_f));
                HVX_Vector f1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(((const HVX_Vector *)p_tile)[1], scv[sc_idx + 1u]), v_half_f));
                HVX_Vector i0 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_equals_Vsf(f0), v_zero), v_i32767);
                HVX_Vector i1 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_equals_Vsf(f1), v_zero), v_i32767);
                w_dst[out_idx++] = Q6_Vh_vpacke_VwVw(i1, i0);
                sc_idx += 2u;
            }
        }
    }
    return any_v_active;
}

__attribute__((noinline))
static void kv_q8_attn_finalize(
    HVX_Vector (*out_acc)[16],
    const float *run_sum,
    const float *gate_base,
    float *out_base,
    uint32_t g_sz,
    uint32_t hd
) {
    uint32_t n_vec_f32 = hd >> 5;
    for (uint32_t h = 0u; h < g_sz; h++) {
        float inv_sum = (run_sum[h] > 0.0f) ? (1.0f / run_sum[h]) : 0.0f;
        HVX_Vector v_inv = hvx_splat_f32(inv_sum);
        HVX_Vector *oh = (HVX_Vector *)(out_base + (size_t)h * hd);
        const HVX_Vector *gh = gate_base ? (const HVX_Vector *)(gate_base + (size_t)h * hd) : NULL;
        for (uint32_t v = 0u; v < n_vec_f32; v++) {
            HVX_Vector ov = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(out_acc[h][v], v_inv));
            if (gh) ov = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ov, hvx_sigmoid_fast(gh[v])));
            oh[v] = ov;
        }
    }
}

__attribute__((noinline))
static void hvx_attn_gqa_q8(
    const float *q_base,
    const int8_t *k_q_head,
    const uint16_t *k_sc_head,
    const int8_t *v_q_head,
    const uint16_t *v_sc_head,
    const float *gate_base,
    float *out_base,
    float *scores,
    float attn_scale,
    uint32_t g_sz,
    uint32_t hd,
    uint32_t kv_cap,
    uint32_t is_sliding,
    uint32_t start_pos,
    uint32_t seq_len
) {
    if (seq_len == 0u) return;

    uint8_t *sb = (uint8_t *)scores;
    float (*blk_p)[KV_Q8_BLK_B] = (float (*)[KV_Q8_BLK_B])(sb + 0u);
    float *v_sc_blk             = (float *)(sb + 2560u);
    float *v_sc_tok_max         = (float *)(sb + 10752u);
    int16_t *w_i16_base         = (int16_t *)(sb + 11264u);
    HVX_Vector (*out_acc)[16]   = (HVX_Vector (*)[16])(sb + 31744u);
    HVX_Vector (*q_i8)[4]       = (HVX_Vector (*)[4])(sb + 41984u);
    HVX_Vector *q_sc_e          = (HVX_Vector *)(sb + 44544u);
    HVX_Vector *q_sc_o          = (HVX_Vector *)(sb + 45184u);
    HVX_Vector *k_tail_tmp      = (HVX_Vector *)(sb + 45824u);
    uint16_t *sc_pad            = (uint16_t *)(sb + 47872u);
    uint32_t *act_slot          = (uint32_t *)(sb + 48000u);
    uint32_t *act_tok           = (uint32_t *)(sb + 48512u);
    float *tmp_f32              = (float *)(sb + 49024u);
    _Static_assert(5u * KV_Q8_BLK_B * sizeof(float) <= 2560u, "kv_q8 scratch overlap: blk_p -> v_sc_blk");
    _Static_assert(2560u + KV_Q8_BLK_B * 16u * sizeof(float) <= 10752u, "kv_q8 scratch overlap: v_sc_blk -> v_sc_tok_max");
    _Static_assert(10752u + KV_Q8_BLK_B * sizeof(float) <= 11264u, "kv_q8 scratch overlap: v_sc_tok_max -> w_i16_base");
    _Static_assert(11264u + 5u * KV_Q8_BLK_B * 16u * sizeof(int16_t) <= 31744u, "kv_q8 scratch overlap: w_i16_base -> out_acc");
    _Static_assert((31744u & 127u) == 0u && (41984u & 127u) == 0u && (44544u & 127u) == 0u && (45184u & 127u) == 0u && (45824u & 127u) == 0u, "kv_q8 HVX_Vector scratch offsets must be 128B aligned");
    _Static_assert(31744u + 5u * 16u * sizeof(HVX_Vector) <= 41984u, "kv_q8 scratch overlap: out_acc -> q_i8");
    _Static_assert(41984u + 5u * 4u * sizeof(HVX_Vector) <= 44544u, "kv_q8 scratch overlap: q_i8 -> q_sc_e");
    _Static_assert(44544u + 5u * sizeof(HVX_Vector) <= 45184u, "kv_q8 scratch overlap: q_sc_e -> q_sc_o");
    _Static_assert(45184u + 5u * sizeof(HVX_Vector) <= 45824u, "kv_q8 scratch overlap: q_sc_o -> k_tail_tmp");
    _Static_assert(45824u + 16u * sizeof(HVX_Vector) <= 47872u, "kv_q8 scratch overlap: k_tail_tmp -> sc_pad");
    _Static_assert(47872u + 64u * sizeof(uint16_t) <= 48000u, "kv_q8 scratch overlap: sc_pad -> act_slot");
    _Static_assert(48000u + KV_Q8_BLK_B * sizeof(uint32_t) <= 48512u, "kv_q8 scratch overlap: act_slot -> act_tok");
    _Static_assert(48512u + KV_Q8_BLK_B * sizeof(uint32_t) <= 49024u, "kv_q8 scratch overlap: act_tok -> tmp_f32");
    _Static_assert(49024u + 32u * sizeof(float) <= 16384u * sizeof(float), "kv_q8 scratch exceeds 64 KB per-thread scores buffer");

    HVX_Vector v_zero   = Q6_V_vzero();
    uint32_t n_groups   = hd >> 5;           // 2, 4, 8, 16
    uint32_t n_vec_f32  = hd >> 5;           // 2, 4, 8, 16
    uint32_t toks_shift = (hd == 64u) ? 5u : ((hd == 128u) ? 4u : ((hd == 256u) ? 3u : 2u));
    uint32_t toks_per_64g = 1u << toks_shift; // 32, 16, 8, 4 (zero udiv!)
    uint32_t w_head_stride = KV_Q8_BLK_B * n_groups;

    // 1. Quantize all g_sz Q heads once per call to i8 per 32-el group + tiled FP32 scales
    float run_max[5], run_sum[5];
    for (uint32_t h = 0u; h < g_sz; h++) {
        run_max[h] = -1e30f;
        run_sum[h] = 0.0f;
        for (uint32_t v = 0u; v < n_vec_f32; v++) out_acc[h][v] = v_zero;
    }
    kv_q8_attn_quant_q(q_base, hd, g_sz, attn_scale * (1.0f / 16129.0f), q_i8, q_sc_e, q_sc_o); // 1 / (127 * 127)

    uint32_t slot_blk = start_pos;
    if (is_sliding && kv_cap > 0u) {
        if ((kv_cap & (kv_cap - 1u)) == 0u) slot_blk &= (kv_cap - 1u);
        else { while (slot_blk >= kv_cap) slot_blk -= kv_cap; }
    }

    // Initial K + k_sc prefetch for block 0
    {
        uint32_t pf0 = (seq_len < KV_Q8_BLK_B) ? seq_len : KV_Q8_BLK_B;
        if (is_sliding && slot_blk + pf0 > kv_cap) pf0 = kv_cap - slot_blk;
        uint32_t pf_k_toks = (hd == 512u && pf0 > 32u) ? 32u : pf0;
        l2fetch_1d(k_q_head + (size_t)slot_blk * hd, pf_k_toks * hd);
        l2fetch_1d(k_sc_head + (size_t)slot_blk * n_groups, pf0 * n_groups * 2u);
    }

    // 2. Main block loop: B = 128 tokens per block
    for (uint32_t t_blk = 0u; t_blk < seq_len; t_blk += KV_Q8_BLK_B) {
        uint32_t blk_len = seq_len - t_blk;
        if (blk_len > KV_Q8_BLK_B) blk_len = KV_Q8_BLK_B;

        // Prefetch next block's K & k_sc (respecting ring wrap)
        if (t_blk + KV_Q8_BLK_B < seq_len) {
            uint32_t nxt_len = seq_len - (t_blk + KV_Q8_BLK_B);
            if (nxt_len > KV_Q8_BLK_B) nxt_len = KV_Q8_BLK_B;
            uint32_t nxt_slot = slot_blk + KV_Q8_BLK_B;
            if (is_sliding) { while (nxt_slot >= kv_cap) nxt_slot -= kv_cap; }
            uint32_t pf_n = nxt_len;
            if (is_sliding && nxt_slot + pf_n > kv_cap) pf_n = kv_cap - nxt_slot;
            uint32_t pf_k = (hd == 512u && pf_n > 32u) ? 32u : pf_n;
            l2fetch_1d(k_q_head + (size_t)nxt_slot * hd, pf_k * hd);
            l2fetch_1d(k_sc_head + (size_t)nxt_slot * n_groups, pf_n * n_groups * 2u);
        }

        // ---- Phase A: K * Q^T for this block ----
        uint32_t slot = slot_blk;
        uint32_t t_in = 0u;
        while (t_in < blk_len) {
            uint32_t rem = blk_len - t_in;
            uint32_t n_step = (rem < toks_per_64g) ? rem : toks_per_64g;
            uint32_t is_full_contig = (n_step == toks_per_64g)
                && (!is_sliding || (slot + toks_per_64g <= kv_cap));

            if (hd == 512u && (t_in & 31u) == 0u && t_in + 32u < blk_len) {
                uint32_t pfs = slot + 32u;
                if (is_sliding && pfs >= kv_cap) pfs -= kv_cap;
                uint32_t pfn = blk_len - (t_in + 32u);
                if (pfn > 32u) pfn = 32u;
                if (is_sliding && pfs + pfn > kv_cap) pfn = kv_cap - pfs;
                l2fetch_1d(k_q_head + (size_t)pfs * 512u, pfn * 512u);
            }

            if (is_full_contig) {
                const int8_t *kp = k_q_head + (size_t)slot * hd;
                const uint16_t *sp = k_sc_head + (size_t)slot * n_groups;
                if (hd == 64u) {
                    if ((((uintptr_t)kp) & 64u) == 0u) {
                        kv_q8_k_chunk16_1vec(
                            (const HVX_Vector *)kp, sp,
                            q_i8, q_sc_e, q_sc_o, g_sz, 64u, blk_p, t_in, 32u, tmp_f32
                        );
                    } else {
                        const HVX_Vector *ka = (const HVX_Vector *)((uintptr_t)kp & ~(uintptr_t)127u);
                        kv_q8_k_chunk16_hd64_off64(
                            ka, sp,
                            q_i8, q_sc_e, q_sc_o, g_sz, blk_p, t_in, 32u, tmp_f32
                        );
                    }
                } else if (hd == 128u) {
                    kv_q8_k_chunk16_1vec(
                        (const HVX_Vector *)kp, sp,
                        q_i8, q_sc_e, q_sc_o, g_sz, 128u, blk_p, t_in, 16u, tmp_f32
                    );
                } else if (hd == 256u) {
                    kv_q8_k_chunk16_hd256(
                        (const HVX_Vector *)kp, sp,
                        q_i8, q_sc_e, q_sc_o, g_sz, blk_p, t_in, 8u, tmp_f32
                    );
                } else {
                    kv_q8_k_chunk16_hd512(
                        (const HVX_Vector *)kp, sp,
                        q_i8, q_sc_e, q_sc_o, g_sz, blk_p, t_in, 4u, tmp_f32
                    );
                }
                slot += toks_per_64g;
                if (is_sliding && slot == kv_cap) slot = 0u;
            } else {
                for (uint32_t v = 0u; v < 16u; v++) k_tail_tmp[v] = v_zero;
                *(HVX_Vector *)sc_pad = v_zero;
                int8_t *kt_bytes = (int8_t *)k_tail_tmp;
                for (uint32_t j = 0u; j < n_step; j++) {
                    __builtin_memcpy(kt_bytes + (size_t)j * hd, k_q_head + (size_t)slot * hd, hd);
                    __builtin_memcpy(sc_pad + (size_t)j * n_groups, k_sc_head + (size_t)slot * n_groups, (size_t)n_groups * 2u);
                    if (++slot == kv_cap && is_sliding) slot = 0u;
                }
                if (hd <= 128u) {
                    kv_q8_k_chunk16_1vec(
                        k_tail_tmp, sc_pad,
                        q_i8, q_sc_e, q_sc_o, g_sz, hd, blk_p, t_in, n_step, tmp_f32
                    );
                } else if (hd == 256u) {
                    kv_q8_k_chunk16_hd256(
                        k_tail_tmp, sc_pad,
                        q_i8, q_sc_e, q_sc_o, g_sz, blk_p, t_in, n_step, tmp_f32
                    );
                } else {
                    kv_q8_k_chunk16_hd512(
                        k_tail_tmp, sc_pad,
                        q_i8, q_sc_e, q_sc_o, g_sz, blk_p, t_in, n_step, tmp_f32
                    );
                }
            }
            t_in += n_step;
        }

        // ---- Phase B: Online Softmax with Running Max ----
        uint32_t head_active[5] = { 0u, 0u, 0u, 0u, 0u };
        uint32_t any_active = kv_q8_attn_softmax_blk(
            blk_p, blk_len, g_sz, n_vec_f32, t_blk == 0u, run_max, run_sum, out_acc, head_active
        );

        if (!any_active) {
            slot_blk += blk_len;
            if (is_sliding && slot_blk >= kv_cap) slot_blk -= kv_cap;
            continue;
        }

        // ---- Phase C: Load/Convert V Scales & Quantize V Weights to i16 ----
        uint32_t blk_wraps = (is_sliding && (slot_blk + blk_len > kv_cap)) ? 1u : 0u;

        if (!blk_wraps) {
            uint32_t pf_v = (hd == 512u && blk_len > 64u) ? 64u : blk_len;
            l2fetch_1d(v_q_head + (size_t)slot_blk * hd, pf_v * hd);
        } else {
            uint32_t n1 = kv_cap - slot_blk;
            uint32_t n2 = blk_len - n1;
            l2fetch_1d(v_q_head + (size_t)slot_blk * hd, n1 * hd);
            l2fetch_1d(v_q_head, n2 * hd);
        }

        float w_deq[5] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        uint32_t any_v_active = kv_q8_attn_v_weights(
            v_sc_head, slot_blk, blk_len, kv_cap, is_sliding, hd, toks_shift, g_sz, w_head_stride,
            blk_p, v_sc_blk, v_sc_tok_max, w_i16_base, k_tail_tmp, sc_pad, tmp_f32, head_active, w_deq
        );

        if (!any_v_active) {
            slot_blk += blk_len;
            if (is_sliding && slot_blk >= kv_cap) slot_blk -= kv_cap;
            continue;
        }

        // Build active token list (skipping any token whose quantized weights are 0 across all g_sz heads)
        uint32_t n_act = 0u;
        {
            uint32_t s_cur = slot_blk;
            uint32_t words_per_tok = n_groups >> 1;
            for (uint32_t t = 0u; t < blk_len; t++) {
                uint32_t any_nz = 0u;
                for (uint32_t h = 0u; h < g_sz; h++) {
                    const uint32_t *wp = (const uint32_t *)(w_i16_base + (size_t)h * w_head_stride + (size_t)t * n_groups);
                    for (uint32_t w = 0u; w < words_per_tok; w++) any_nz |= wp[w];
                }
                if (any_nz != 0u) {
                    act_slot[n_act] = s_cur;
                    act_tok[n_act] = t;
                    n_act++;
                }
                if (++s_cur == kv_cap && is_sliding) s_cur = 0u;
            }
        }

        // ---- Phase D: V Accumulation ----
        if (n_act > 0u) {
            uint32_t dense_contig = (!blk_wraps && n_act == blk_len) ? 1u : 0u;
            if (hd == 64u) {
                kv_q8_v_hd64(
                    v_q_head, act_slot, act_tok, n_act, dense_contig, slot_blk,
                    w_i16_base, w_head_stride, w_deq, head_active, g_sz, out_acc
                );
            } else {
                uint32_t n_slices = hd >> 7;
                for (uint32_t sl = 0u; sl < n_slices; sl++) {
                    if (hd == 512u && sl == 1u && !blk_wraps && blk_len > 64u) {
                        l2fetch_1d(v_q_head + (size_t)(slot_blk + 64u) * 512u, (blk_len - 64u) * 512u);
                    }
                    kv_q8_v_slice128(
                        v_q_head, act_slot, act_tok, n_act, dense_contig, slot_blk,
                        hd, sl, w_i16_base, w_head_stride, w_deq, head_active, g_sz, out_acc
                    );
                }
            }
        }

        slot_blk += blk_len;
        if (is_sliding && slot_blk >= kv_cap) slot_blk -= kv_cap;
    }

    // 3. Finalize: out *= (1 / run_sum) + optional sigmoid output gate
    kv_q8_attn_finalize(out_acc, run_sum, gate_base, out_base, g_sz, hd);
}

#endif // AEGON_KV_Q8_HVX_INC
