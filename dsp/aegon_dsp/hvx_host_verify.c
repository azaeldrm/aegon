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

#include "host_verify/common.inc"
#include "host_verify/q3_q4_tests.inc"
#include "host_verify/moe_test.inc"
#include "host_verify/q2_experts_test.inc"
#include "host_verify/q3_experts_test.inc"
#include "host_verify/stripe_short_tests.inc"
#include "host_verify/q8_mtp_tests.inc"
#include "host_verify/hmx_f16_test.inc"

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
