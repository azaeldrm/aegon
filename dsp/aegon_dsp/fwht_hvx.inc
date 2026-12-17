// ============================================================================
// Pure-HVX Fast Walsh-Hadamard Transform (FWHT) for Hexagon v75 (128B HVX)
//
// Implements the canonical normalized block-diagonal Sylvester FWHT (B = 64, 128)
// matching aegon_core::quant::fwht_inplace:
//   for h in [1, 2, 4, ..., B/2]:
//     for i in (0..B).step_by(2*h):
//       for j in i..i+h:
//         (a, b) = (x[j], x[j+h]); x[j] = a + b; x[j+h] = a - b;
//   multiply all by 1 / sqrt(B).
//
// Mathematical key (zero VTCM / zero LUT / 2 HVX regs for B=64):
//   Let (v0, v1) hold x[0..63] (index bits (reg, l4, l3, l2, l1, l0)).
//   Each Q6_W_vdeal_VVR(v1, v0, -4) rotates the 6-bit index right by 1,
//   splitting even/odd along bit s into (lo, hi) for stage s = 0..5.
//   After all 6 stages, 6 right-rotations restore exact canonical order!
//   B = 128 runs two 64-element unscaled transforms on (v0, v1) and (v2, v3),
//   followed by the h=64 stage across (v0, v2) and (v1, v3) with 1/sqrt(128).
// ============================================================================

#ifndef AEGON_FWHT_HVX_INC
#define AEGON_FWHT_HVX_INC

// 64-element unscaled canonical Sylvester FWHT in 2 HVX registers (6 stages).
static __attribute__((always_inline)) inline void hvx_fwht64_unscaled(
    HVX_Vector *v0_io, HVX_Vector *v1_io
) {
    HVX_Vector a = *v0_io;
    HVX_Vector b = *v1_io;
    #define AEGON_FWHT_STAGE() do { \
        HVX_VectorPair _p = Q6_W_vdeal_VVR(b, a, -4); \
        HVX_Vector _e = Q6_V_lo_W(_p); \
        HVX_Vector _o = Q6_V_hi_W(_p); \
        a = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(_e, _o)); \
        b = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(_e, _o)); \
    } while (0)
    AEGON_FWHT_STAGE(); // h = 1  (bit 0)
    AEGON_FWHT_STAGE(); // h = 2  (bit 1)
    AEGON_FWHT_STAGE(); // h = 4  (bit 2)
    AEGON_FWHT_STAGE(); // h = 8  (bit 3)
    AEGON_FWHT_STAGE(); // h = 16 (bit 4)
    AEGON_FWHT_STAGE(); // h = 32 (bit 5)
    #undef AEGON_FWHT_STAGE
    *v0_io = a;
    *v1_io = b;
}

// Normalized B = 64 FWHT (scale = 1/sqrt(64) = 0.125f, exact power of 2).
static __attribute__((always_inline)) inline void hvx_fwht64_pair(
    HVX_Vector *v0_io, HVX_Vector *v1_io
) {
    hvx_fwht64_unscaled(v0_io, v1_io);
    HVX_Vector v_sc = hvx_splat_f32(0.125f);
    *v0_io = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(*v0_io, v_sc));
    *v1_io = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(*v1_io, v_sc));
}

// Normalized B = 128 FWHT (scale = 1/sqrt(128) = 0.08838834764831845f) in 4 HVX regs.
static __attribute__((always_inline)) inline void hvx_fwht128_quad(
    HVX_Vector *v0_io, HVX_Vector *v1_io, HVX_Vector *v2_io, HVX_Vector *v3_io
) {
    hvx_fwht64_unscaled(v0_io, v1_io);
    hvx_fwht64_unscaled(v2_io, v3_io);
    HVX_Vector a0 = *v0_io;
    HVX_Vector a1 = *v1_io;
    HVX_Vector b0 = *v2_io;
    HVX_Vector b1 = *v3_io;
    HVX_Vector v_sc = hvx_splat_f32(0.08838834764831845f);
    HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a0, b0));
    HVX_Vector d0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a0, b0));
    HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a1, b1));
    HVX_Vector d1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a1, b1));
    *v0_io = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0, v_sc));
    *v1_io = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1, v_sc));
    *v2_io = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(d0, v_sc));
    *v3_io = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(d1, v_sc));
}

// Convenience: rotate 128 floats (4 HVX vectors) according to had_log2 (0, 6, or 7).
static __attribute__((always_inline)) inline void hvx_fwht_apply4(
    HVX_Vector *v0, HVX_Vector *v1, HVX_Vector *v2, HVX_Vector *v3, uint32_t had_log2
) {
    if (had_log2 == 6u) {
        hvx_fwht64_pair(v0, v1);
        hvx_fwht64_pair(v2, v3);
    } else if (had_log2 == 7u) {
        hvx_fwht128_quad(v0, v1, v2, v3);
    }
}

// Standalone 4-HVX FWHT worker slice (for Method 20 bench / oracle).
// Supports src == dst (in-place) or out-of-place, cols % (1 << had_log2) == 0, batch >= 1.
#ifndef AEGON_HVX_HOST_EMU
__attribute__((noinline))
static void run_fwht_slice(uint32_t tid) {
    const fwht_job_t *fj = &g_ctx.fwht_job;
    uint32_t had_log2 = fj->had_log2;
    uint32_t total_f32 = fj->cols * fj->batch;
    uint32_t nt = g_ctx.n_threads;
    uint32_t src_al = (((uintptr_t)fj->src) & 127u) == 0u;
    uint32_t dst_al = (((uintptr_t)fj->dst) & 127u) == 0u;

    if (had_log2 == 6u) {
        uint32_t n_blk = total_f32 >> 6;
        uint32_t chunk = (n_blk + nt - 1u) / nt;
        uint32_t b0 = tid * chunk;
        uint32_t b1 = b0 + chunk;
        if (b1 > n_blk) b1 = n_blk;
        for (uint32_t b = b0; b < b1; b++) {
            const float *sp = fj->src + ((size_t)b << 6);
            float *dp = fj->dst + ((size_t)b << 6);
            HVX_Vector v0 = src_al ? ((const HVX_Vector *)sp)[0] : hvx_load_unaligned(sp + 0u);
            HVX_Vector v1 = src_al ? ((const HVX_Vector *)sp)[1] : hvx_load_unaligned(sp + 32u);
            hvx_fwht64_pair(&v0, &v1);
            if (dst_al) {
                ((HVX_Vector *)dp)[0] = v0;
                ((HVX_Vector *)dp)[1] = v1;
            } else {
                hvx_store_unaligned(dp + 0u, v0);
                hvx_store_unaligned(dp + 32u, v1);
            }
        }
    } else if (had_log2 == 7u) {
        uint32_t n_blk = total_f32 >> 7;
        uint32_t chunk = (n_blk + nt - 1u) / nt;
        uint32_t b0 = tid * chunk;
        uint32_t b1 = b0 + chunk;
        if (b1 > n_blk) b1 = n_blk;
        for (uint32_t b = b0; b < b1; b++) {
            const float *sp = fj->src + ((size_t)b << 7);
            float *dp = fj->dst + ((size_t)b << 7);
            HVX_Vector v0 = src_al ? ((const HVX_Vector *)sp)[0] : hvx_load_unaligned(sp + 0u);
            HVX_Vector v1 = src_al ? ((const HVX_Vector *)sp)[1] : hvx_load_unaligned(sp + 32u);
            HVX_Vector v2 = src_al ? ((const HVX_Vector *)sp)[2] : hvx_load_unaligned(sp + 64u);
            HVX_Vector v3 = src_al ? ((const HVX_Vector *)sp)[3] : hvx_load_unaligned(sp + 96u);
            hvx_fwht128_quad(&v0, &v1, &v2, &v3);
            if (dst_al) {
                ((HVX_Vector *)dp)[0] = v0;
                ((HVX_Vector *)dp)[1] = v1;
                ((HVX_Vector *)dp)[2] = v2;
                ((HVX_Vector *)dp)[3] = v3;
            } else {
                hvx_store_unaligned(dp + 0u, v0);
                hvx_store_unaligned(dp + 32u, v1);
                hvx_store_unaligned(dp + 64u, v2);
                hvx_store_unaligned(dp + 96u, v3);
            }
        }
    } else if (fj->src != fj->dst) {
        uint32_t n_vec = total_f32 >> 5;
        uint32_t chunk = (n_vec + nt - 1u) / nt;
        uint32_t b0 = tid * chunk;
        uint32_t b1 = b0 + chunk;
        if (b1 > n_vec) b1 = n_vec;
        for (uint32_t v = b0; v < b1; v++) {
            const float *sp = fj->src + ((size_t)v << 5);
            float *dp = fj->dst + ((size_t)v << 5);
            HVX_Vector x = src_al ? *(const HVX_Vector *)sp : hvx_load_unaligned(sp);
            if (dst_al) *(HVX_Vector *)dp = x;
            else hvx_store_unaligned(dp, x);
        }
    }
}
#endif // AEGON_HVX_HOST_EMU

#endif // AEGON_FWHT_HVX_INC
