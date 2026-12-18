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
int main(void) {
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

    return 5;
}
