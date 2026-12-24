// Q4_G32 GEMV and GEMM worker jobs, and the GGUF Q2_K/Q4_K experts.
// Part of aegon_dsp_skel.c, included there in order.

static void run_q4_gemv_fallback_top2(
    const gemv_job_t *job, uint32_t r_start, uint32_t r_end,
    HVX_Vector v_tail_mask, uint64_t *sc_pad64,
    aegon_top2_t *st, float *tile_out
);

// Pure-HVX Q4_G32 GEMV dispatcher: ZERO stack spills, ZERO memcpy, ZERO store-load stalls!
static void run_q4_gemv_slice(uint32_t tid) {
    const gemv_job_t *job = &g_ctx.job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = job->rows;
    uint32_t cols = job->cols;
    uint32_t chunk = (rows + nt - 1u) / nt;
    uint32_t r0 = tid * chunk;
    uint32_t r1 = r0 + chunk;
    if (r0 >= rows) return;
    if (r1 > rows) r1 = rows;

    const HVX_Vector *x_lo_v = (const HVX_Vector *)g_ctx.x_lo;
    const HVX_Vector *x_hi_v = (const HVX_Vector *)g_ctx.x_hi;
    const HVX_Vector *x_sc_hf_v = (const HVX_Vector *)g_ctx.x_sc_hf;
    const HVX_Vector *x_sum_v = (const HVX_Vector *)g_ctx.x_sum_x8;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];

    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    uint32_t n_hvx = cols >> 8;
    uint32_t n_blk64 = n_hvx >> 3;
    uint32_t rem_hvx = n_hvx & 7u;
    uint32_t rem_u64 = rem_hvx << 1;
    uint32_t row_stride = job->row_stride;
    uint32_t aligned_q = (row_stride == 0) ? 1u : 0u;

    if (job->top2_mode != 0u) {
        HVX_Vector v_tm = v_zero;
        if (rem_hvx > 0u) {
            *(HVX_Vector *)sc_pad64 = v_zero;
            for (uint32_t k = 0; k < rem_u64; k++) sc_pad64[k] = ~0ULL;
            v_tm = *(const HVX_Vector *)sc_pad64;
        }
        run_q4_gemv_fallback_top2(job, r0, r1, v_tm, sc_pad64, &g_ctx.thr_top2[tid][0], g_top2_tile_out[tid]);
        return;
    }

    if (row_stride == 0 && rem_hvx == 0u) {
        if (n_blk64 == 1u) {
            run_q4_gemv_soa_2048(job->qs_all, job->sc_all, job->out, r0, r1);
        } else {
            run_q4_gemv_soa_blk64(job->qs_all, job->sc_all, job->out, r0, r1, n_blk64);
        }
        return;
    }

    HVX_Vector v_tail_mask = v_zero;
    if (rem_hvx > 0) {
        *(HVX_Vector *)sc_pad64 = v_zero;
        for (uint32_t k = 0; k < rem_u64; k++) sc_pad64[k] = ~0ULL;
        v_tail_mask = *(const HVX_Vector *)sc_pad64;
    }

    uint32_t r1_fast = r1;
    if (rem_hvx > 0) {
        uint32_t row_sc_bytes = n_groups * 2u;
        uint32_t tail_safe = (256u + row_sc_bytes - 1u) / row_sc_bytes;
        uint32_t limit = (rows > tail_safe) ? (rows - tail_safe) : 0u;
        if (r1_fast > limit) r1_fast = (limit > r0) ? limit : r0;
    }

    uint32_t r = r0;
    if (row_stride == 0 && cols == 2560u && r1_fast > r0) {
        run_q4_gemv_soa_2560(job->qs_all, job->sc_all, job->out, r0, r1_fast, v_tail_mask);
        r = r1_fast;
    } else if (row_stride == 0 && cols == 1536u && r1_fast > r0) {
        run_q4_gemv_soa_1536(job->qs_all, job->sc_all, job->out, r0, r1_fast, v_tail_mask);
        r = r1_fast;
    } else if (row_stride == 0 && cols == 256u && r1_fast > r0) {
        run_q4_gemv_soa_256(job->qs_all, job->sc_all, job->out, r0, r1_fast, v_tail_mask);
        r = r1_fast;
    } else if (row_stride == 0 && cols == 512u && g_q4_short_fast && r1_fast > r0) {
        q4s_gemv_512_l2fetch(job->qs_all, job->sc_all, job->out, r0, r1_fast, v_tail_mask);
        r = r1_fast;
    } else if (row_stride == 0 && rem_hvx == 4u && r1_fast > r0) {
        run_q4_gemv_soa_tail4(job->qs_all, job->sc_all, job->out, r0, r1_fast, n_blk64, v_tail_mask);
        r = r1_fast;
    }

    for (; r < r1; r++) {
        const uint8_t *q_row;
        const uint16_t *s_row;
        if (row_stride == 0) {
            q_row = job->qs_all + (size_t)r * q_stride;
            s_row = job->sc_all + (size_t)r * n_groups;
        } else {
            const uint8_t *base = job->qs_all + (size_t)r * row_stride;
            q_row = base;
            s_row = (const uint16_t *)(base + q_stride);
        }

        HVX_Vector acc_qf32 = v_zero;
        if (aligned_q) {
            const HVX_Vector *qv = (const HVX_Vector *)q_row;
            for (uint32_t sb = 0; sb < n_blk64; sb++) {
                uint32_t b = sb << 3;
                acc_qf32 = hvx_accum_sb64_aligned(
                    acc_qf32, qv + b, s_row + (sb << 6),
                    x_lo_v + b, x_hi_v + b, x_sum_v[sb * 2], x_sum_v[sb * 2 + 1], x_sc_hf_v[sb], v_0f
                );
            }
        } else {
            for (uint32_t sb = 0; sb < n_blk64; sb++) {
                uint32_t b = sb << 3;
                acc_qf32 = hvx_accum_sb64_unaligned(
                    acc_qf32, q_row + (b << 7), s_row + (sb << 6),
                    x_lo_v + b, x_hi_v + b, x_sum_v[sb * 2], x_sum_v[sb * 2 + 1], x_sc_hf_v[sb], v_0f
                );
            }
        }

        if (rem_hvx > 0) {
            uint32_t b = n_blk64 << 3;
            HVX_Vector w_sc_hf;
            if (r < r1_fast) {
                w_sc_hf = Q6_V_vand_VV(hvx_load_unaligned(s_row + (n_blk64 << 6)), v_tail_mask);
            } else {
                *(HVX_Vector *)sc_pad64 = v_zero;
                const uint64_t *s_tail64 = (const uint64_t *)(s_row + (n_blk64 << 6));
                for (uint32_t k = 0; k < rem_u64; k++) sc_pad64[k] = s_tail64[k];
                w_sc_hf = *(const HVX_Vector *)sc_pad64;
            }
            acc_qf32 = hvx_accum_tail_gen(
                acc_qf32, q_row + (b << 7), w_sc_hf, rem_hvx, aligned_q, (n_blk64 == 0u),
                x_lo_v + b, x_hi_v + b, x_sum_v[n_blk64 * 2], x_sum_v[n_blk64 * 2 + 1], x_sc_hf_v[n_blk64],
                v_0f, v_zero
            );
        }

        if (cols == 256u) {
            acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_V_vror_VR(acc_qf32, 8));
            acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_V_vror_VR(acc_qf32, 4));
            union { int32_t i; float f; } o;
            o.i = Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(acc_qf32), 0);
            job->out[r] = o.f;
        } else {
            job->out[r] = hvx_reduce_qf32_scalar(acc_qf32);
        }
    }
}

static inline float dsp_f16_to_f32_reg(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    uint32_t u;
    if (e == 0u) {
        if (m == 0u) {
            u = s;
        } else {
            int32_t exp = 1;
            while ((m & 0x400u) == 0u) { m <<= 1; exp--; }
            m &= 0x3ffu;
            u = s | ((uint32_t)(exp + 112) << 23) | (m << 13);
        }
    } else if (e == 31u) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    union { uint32_t u; float f; } v = { u };
    return v.f;
}

// Quantize float x[0..cols] (cols multiple of 512) into HVX-native Q2_K superblock-pair format.
static void quantize_act_q2k(
    const float *x, uint32_t cols,
    HVX_Vector *x_vec_out, HVX_Vector *x_sc_out, HVX_Vector *x_msum_out
) {
    uint32_t n_groups = cols >> 5;
    int8_t q_lin[2048];
    float  sc_g[64];
    int32_t sum16[128];

    for (uint32_t g = 0; g < n_groups; g++) {
        const float *blk = x + (g << 5);
        float amax = 0.0f;
        for (uint32_t i = 0; i < 32; i++) {
            float v = blk[i];
            if (v < 0.0f) v = -v;
            if (v > amax) amax = v;
        }
        float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
        float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
        sc_g[g] = scale;
        int8_t *dst = q_lin + (g << 5);
        int32_t s0 = 0, s1 = 0;
        for (uint32_t i = 0; i < 16; i++) {
            float v0 = blk[i] * inv;
            int32_t q0 = (int32_t)(v0 >= 0.0f ? (v0 + 0.5f) : (v0 - 0.5f));
            if (q0 > 127) q0 = 127;
            if (q0 < -127) q0 = -127;
            dst[i] = (int8_t)q0;
            s0 += q0;

            float v1 = blk[i + 16] * inv;
            int32_t q1 = (int32_t)(v1 >= 0.0f ? (v1 + 0.5f) : (v1 - 0.5f));
            if (q1 > 127) q1 = 127;
            if (q1 < -127) q1 = -127;
            dst[i + 16] = (int8_t)q1;
            s1 += q1;
        }
        sum16[g * 2u + 0u] = s0;
        sum16[g * 2u + 1u] = s1;
    }

    uint32_t n_pairs = cols >> 9; // cols / 512
    for (uint32_t p = 0; p < n_pairs; p++) {
        uint32_t g_sb0 = (p * 2u) * 8u;
        uint32_t g_sb1 = (p * 2u + 1u) * 8u;
        float *sc_dst = (float *)&x_sc_out[p];
        float *ms_dst = (float *)&x_msum_out[p];
        for (uint32_t j = 0; j < 4; j++) {
            uint32_t g00 = g_sb0 + j;
            uint32_t g01 = g_sb0 + 4u + j;
            uint32_t g10 = g_sb1 + j;
            uint32_t g11 = g_sb1 + 4u + j;

            int8_t *xv = (int8_t *)&x_vec_out[p * 4u + j];
            __builtin_memcpy(xv +  0, q_lin + (g00 << 5), 32);
            __builtin_memcpy(xv + 32, q_lin + (g01 << 5), 32);
            __builtin_memcpy(xv + 64, q_lin + (g10 << 5), 32);
            __builtin_memcpy(xv + 96, q_lin + (g11 << 5), 32);

            uint32_t lane = j * 8u;
            sc_dst[lane + 0u] = sc_g[g00]; sc_dst[lane + 1u] = sc_g[g00];
            sc_dst[lane + 2u] = sc_g[g01]; sc_dst[lane + 3u] = sc_g[g01];
            sc_dst[lane + 4u] = sc_g[g10]; sc_dst[lane + 5u] = sc_g[g10];
            sc_dst[lane + 6u] = sc_g[g11]; sc_dst[lane + 7u] = sc_g[g11];

            ms_dst[lane + 0u] = (float)sum16[g00 * 2u + 0u] * sc_g[g00];
            ms_dst[lane + 1u] = (float)sum16[g00 * 2u + 1u] * sc_g[g00];
            ms_dst[lane + 2u] = (float)sum16[g01 * 2u + 0u] * sc_g[g01];
            ms_dst[lane + 3u] = (float)sum16[g01 * 2u + 1u] * sc_g[g01];
            ms_dst[lane + 4u] = (float)sum16[g10 * 2u + 0u] * sc_g[g10];
            ms_dst[lane + 5u] = (float)sum16[g10 * 2u + 1u] * sc_g[g10];
            ms_dst[lane + 6u] = (float)sum16[g11 * 2u + 0u] * sc_g[g11];
            ms_dst[lane + 7u] = (float)sum16[g11 * 2u + 1u] * sc_g[g11];
        }
    }
}

// Pure-HVX lossless Q2_K row dot product (Deal-Then-Add + Q6_Vub_vlsr_VubR!)
static inline float hvx_q2k_dot_row(
    const uint8_t *row_bytes,
    uint32_t n_pairs,
    const HVX_Vector *x_vec,
    const HVX_Vector *x_sc,
    const HVX_Vector *x_msum,
    HVX_VectorPred q_lo64,
    HVX_VectorPred q_sb1,
    HVX_Vector v_03,
    HVX_Vector v_0f_w,
    HVX_Vector v_zero
) {
    HVX_Vector acc = v_zero;
    uint16_t sc_ord[64] __attribute__((aligned(128)));

    for (uint32_t p = 0; p < n_pairs; p++) {
        const uint8_t *blk0 = row_bytes + (size_t)(p * 2u) * 84u;
        const uint8_t *blk1 = blk0 + 84u;

        HVX_Vector raw0 = hvx_load_unaligned(blk0 + 16);
        HVX_Vector raw1 = hvx_load_unaligned(blk1 + 16);
        HVX_Vector v_qs = Q6_V_vmux_QVV(q_lo64, raw0, Q6_V_vror_VR(raw1, 64));

        HVX_Vector w0 = Q6_V_vand_VV(v_qs, v_03);
        HVX_Vector w1 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_qs, 2), v_03);
        HVX_Vector w2 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_qs, 4), v_03);
        HVX_Vector w3 = Q6_Vub_vlsr_VubR(v_qs, 6);

        const HVX_Vector *xp = x_vec + (p << 2);
        HVX_Vector d0 = Q6_Vw_vrmpy_VubVb(w0, xp[0]);
        HVX_Vector d1 = Q6_Vw_vrmpy_VubVb(w1, xp[1]);
        HVX_Vector d2 = Q6_Vw_vrmpy_VubVb(w2, xp[2]);
        HVX_Vector d3 = Q6_Vw_vrmpy_VubVb(w3, xp[3]);
        HVX_Vector dots32 = hvx_pack32_dots_raw(d0, d1, d2, d3);

        const uint16_t *s0_16 = (const uint16_t *)blk0;
        const uint16_t *s1_16 = (const uint16_t *)blk1;
        sc_ord[0]  = s0_16[0]; sc_ord[1]  = s0_16[4]; sc_ord[2]  = s1_16[0]; sc_ord[3]  = s1_16[4];
        sc_ord[4]  = s0_16[1]; sc_ord[5]  = s0_16[5]; sc_ord[6]  = s1_16[1]; sc_ord[7]  = s1_16[5];
        sc_ord[8]  = s0_16[2]; sc_ord[9]  = s0_16[6]; sc_ord[10] = s1_16[2]; sc_ord[11] = s1_16[6];
        sc_ord[12] = s0_16[3]; sc_ord[13] = s0_16[7]; sc_ord[14] = s1_16[3]; sc_ord[15] = s1_16[7];

        HVX_Vector sc_raw = *(const HVX_Vector *)sc_ord;
        HVX_Vector sc_uh = Q6_V_lo_W(Q6_Wuh_vunpack_Vub(sc_raw));
        HVX_Vector sc_uw = Q6_V_lo_W(Q6_Wuw_vunpack_Vuh(sc_uh));
        HVX_Vector sc_sf = Q6_Vsf_equals_Vw(Q6_V_vand_VV(sc_uw, v_0f_w));
        HVX_Vector mn_sf = Q6_Vsf_equals_Vw(Q6_Vw_vasr_VwR(sc_uw, 4));

        HVX_Vector v_d  = Q6_V_vmux_QVV(q_sb1, hvx_splat_f32(dsp_f16_to_f32_reg(*(const uint16_t *)(blk1 + 80))), hvx_splat_f32(dsp_f16_to_f32_reg(*(const uint16_t *)(blk0 + 80))));
        HVX_Vector v_dm = Q6_V_vmux_QVV(q_sb1, hvx_splat_f32(dsp_f16_to_f32_reg(*(const uint16_t *)(blk1 + 82))), hvx_splat_f32(dsp_f16_to_f32_reg(*(const uint16_t *)(blk0 + 82))));

        HVX_Vector dots_xsc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(dots32), x_sc[p]));
        HVX_Vector d_sc     = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_d, sc_sf));
        HVX_Vector dm_mn    = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_dm, mn_sf));

        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(d_sc, dots_xsc));
        acc = Q6_Vqf32_vsub_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(dm_mn, x_msum[p]));
    }
    return hvx_reduce_qf32_scalar(acc);
}

// Quantize float x[0..cols] (cols multiple of 256) into HVX-native Q4_K superblock layout.
static void quantize_act_q4k(
    const float *x, uint32_t cols,
    HVX_Vector *x_lo_out, HVX_Vector *x_hi_out, float *x_sc_out, float *x_msum_out
) {
    uint32_t n_groups = cols >> 5;
    int8_t q_lin[2048];
    for (uint32_t g = 0; g < n_groups; g++) {
        const float *blk = x + (g << 5);
        float amax = 0.0f;
        for (uint32_t i = 0; i < 32; i++) {
            float v = blk[i];
            if (v < 0.0f) v = -v;
            if (v > amax) amax = v;
        }
        float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
        float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
        x_sc_out[g] = scale;
        int8_t *dst = q_lin + (g << 5);
        int32_t s = 0;
        for (uint32_t i = 0; i < 32; i++) {
            float v0 = blk[i] * inv;
            int32_t q0 = (int32_t)(v0 >= 0.0f ? (v0 + 0.5f) : (v0 - 0.5f));
            if (q0 > 127) q0 = 127;
            if (q0 < -127) q0 = -127;
            dst[i] = (int8_t)q0;
            s += q0;
        }
        x_msum_out[g] = (float)s * scale;
    }
    uint32_t n_sb = cols >> 8;
    for (uint32_t sb = 0; sb < n_sb; sb++) {
        int8_t *lo = (int8_t *)&x_lo_out[sb];
        int8_t *hi = (int8_t *)&x_hi_out[sb];
        uint32_t gb = sb * 8u;
        for (uint32_t c = 0; c < 4; c++) {
            __builtin_memcpy(lo + c * 32u, q_lin + ((gb + 2u * c) << 5), 32);
            __builtin_memcpy(hi + c * 32u, q_lin + ((gb + 2u * c + 1u) << 5), 32);
        }
    }
}

// Pure-HVX lossless Q4_K row dot product (144 B = 1 single 128B HVX load per 256 weights!).
static inline float hvx_q4k_dot_row(
    const uint8_t *row_bytes,
    uint32_t n_sb,
    const HVX_Vector *x_lo,
    const HVX_Vector *x_hi,
    const float *x_sc,
    const float *x_msum,
    HVX_Vector v_0f
) {
    float acc = 0.0f;
    for (uint32_t sb = 0; sb < n_sb; sb++) {
        const uint8_t *blk = row_bytes + (size_t)sb * 144u;
        float d    = dsp_f16_to_f32_reg(*(const uint16_t *)(blk + 0));
        float dmin = dsp_f16_to_f32_reg(*(const uint16_t *)(blk + 2));
        const uint8_t *sc_b = blk + 4;

        HVX_Vector qs = hvx_load_unaligned(blk + 16);
        HVX_Vector w_lo = Q6_V_vand_VV(qs, v_0f);
        HVX_Vector w_hi = Q6_Vub_vlsr_VubR(qs, 4);

        HVX_Vector d_lo = Q6_Vw_vrmpy_VubVb(w_lo, x_lo[sb]);
        HVX_Vector d_hi = Q6_Vw_vrmpy_VubVb(w_hi, x_hi[sb]);
        d_lo = Q6_Vw_vadd_VwVw(d_lo, Q6_V_vror_VR(d_lo, 4));
        d_hi = Q6_Vw_vadd_VwVw(d_hi, Q6_V_vror_VR(d_hi, 4));
        d_lo = Q6_Vw_vadd_VwVw(d_lo, Q6_V_vror_VR(d_lo, 8));
        d_hi = Q6_Vw_vadd_VwVw(d_hi, Q6_V_vror_VR(d_hi, 8));
        d_lo = Q6_Vw_vadd_VwVw(d_lo, Q6_V_vror_VR(d_lo, 16));
        d_hi = Q6_Vw_vadd_VwVw(d_hi, Q6_V_vror_VR(d_hi, 16));

        uint32_t gb = sb * 8u;
        for (uint32_t c = 0; c < 4u; c++) {
            uint32_t j0 = c * 2u;
            uint32_t j1 = j0 + 1u;
            uint32_t s0, m0, s1, m1;
            if (j0 < 4u) {
                s0 = sc_b[j0] & 63u;
                m0 = sc_b[j0 + 4u] & 63u;
                s1 = sc_b[j1] & 63u;
                m1 = sc_b[j1 + 4u] & 63u;
            } else {
                s0 = (sc_b[j0 + 4u] & 0x0fu) | ((sc_b[j0 - 4u] >> 6u) << 4u);
                m0 = (sc_b[j0 + 4u] >> 4u)   | ((sc_b[j0] >> 6u) << 4u);
                s1 = (sc_b[j1 + 4u] & 0x0fu) | ((sc_b[j1 - 4u] >> 6u) << 4u);
                m1 = (sc_b[j1 + 4u] >> 4u)   | ((sc_b[j1] >> 6u) << 4u);
            }
            int32_t dot0 = Q6_R_vextract_VR(d_lo, (int)(c * 32u));
            int32_t dot1 = Q6_R_vextract_VR(d_hi, (int)(c * 32u));
            acc += (d * (float)s0 * (float)dot0) * x_sc[gb + j0] - (dmin * (float)m0) * x_msum[gb + j0];
            acc += (d * (float)s1 * (float)dot1) * x_sc[gb + j1] - (dmin * (float)m1) * x_msum[gb + j1];
        }
    }
    return acc;
}

// 4-HVX parallel Top-8 mixed Q2_K / Q4_K MoE experts (2 experts per HVX thread, zero barriers!).
__attribute__((noinline))
static void run_q2k_experts_slice(uint32_t tid) {
    const q2k_experts_job_t *ej = &g_ctx.q2k_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t top_k = ej->top_k;
    uint32_t hs = ej->hs;
    uint32_t inter = ej->inter;
    uint32_t hs_pairs = hs >> 9;
    uint32_t in_pairs = inter >> 9;
    uint32_t hs_sb = hs >> 8;
    uint32_t in_sb = inter >> 8;
    uint32_t g_stride = ej->gate_is_q4k ? (hs_sb * 144u) : (hs_sb * 84u);
    uint32_t u_stride = ej->up_is_q4k   ? (hs_sb * 144u) : (hs_sb * 84u);
    uint32_t d_stride = ej->down_is_q4k ? (in_sb * 144u) : (in_sb * 84u);

    HVX_Vector v_03   = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_0f_b = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_0f_w = Q6_V_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_VectorPred q_lo64 = Q6_Q_vsetq_R(64);
    int32_t sb1_init[32] __attribute__((aligned(128)));
    for (uint32_t i = 0; i < 32; i++) sb1_init[i] = (i & 4u) ? 1 : 0;
    HVX_VectorPred q_sb1 = Q6_Q_vcmp_gt_VwVw(*(const HVX_Vector *)sb1_init, v_zero);

    float inter_buf[512] __attribute__((aligned(128)));
    HVX_Vector in_vec[4]  __attribute__((aligned(128)));
    HVX_Vector in_sc[1]   __attribute__((aligned(128)));
    HVX_Vector in_msum[1] __attribute__((aligned(128)));
    HVX_Vector in_q4_lo[2] __attribute__((aligned(128)));
    HVX_Vector in_q4_hi[2] __attribute__((aligned(128)));
    float in_q4_sc[16], in_q4_ms[16];

    for (uint32_t k = tid; k < top_k; k += nt) {
        const uint8_t *base = (const uint8_t *)(uintptr_t)ej->exp_dsp_va[k];
        const uint8_t *gate_b = base;
        const uint8_t *up_b   = base + ej->gate_bytes;
        const uint8_t *down_b = up_b + ej->up_bytes;
        uint32_t slot = (uint32_t)ej->exp_slot[k];
        float *exp_dst = ej->exp_out_base + (size_t)slot * hs;
        ej->exp_w_base[slot] = ej->top_w[k];

        for (uint32_t r = 0; r < inter; r++) {
            if ((r & 7u) == 0u && r + 8u < inter) {
                l2fetch_1d(gate_b + (size_t)(r + 8u) * g_stride, 8u * g_stride);
            } else if ((r & 7u) == 4u && r + 4u < inter) {
                l2fetch_1d(up_b + (size_t)(r + 4u) * u_stride, 8u * u_stride);
            }
            float gv = ej->gate_is_q4k
                ? hvx_q4k_dot_row(gate_b + (size_t)r * g_stride, hs_sb, g_q4k_x_lo, g_q4k_x_hi, g_q4k_x_sc, g_q4k_x_msum, v_0f_b)
                : hvx_q2k_dot_row(gate_b + (size_t)r * g_stride, hs_pairs, g_q2k_x_vec, g_q2k_x_sc, g_q2k_x_msum, q_lo64, q_sb1, v_03, v_0f_w, v_zero);
            float uv = ej->up_is_q4k
                ? hvx_q4k_dot_row(up_b + (size_t)r * u_stride, hs_sb, g_q4k_x_lo, g_q4k_x_hi, g_q4k_x_sc, g_q4k_x_msum, v_0f_b)
                : hvx_q2k_dot_row(up_b + (size_t)r * u_stride, hs_pairs, g_q2k_x_vec, g_q2k_x_sc, g_q2k_x_msum, q_lo64, q_sb1, v_03, v_0f_w, v_zero);
            inter_buf[r] = dsp_silu(gv) * uv;
        }

        if (ej->down_is_q4k) {
            quantize_act_q4k(inter_buf, inter, in_q4_lo, in_q4_hi, in_q4_sc, in_q4_ms);
        } else {
            quantize_act_q2k(inter_buf, inter, in_vec, in_sc, in_msum);
        }

        for (uint32_t r = 0; r < hs; r++) {
            if ((r & 15u) == 0u && r + 16u < hs) {
                l2fetch_1d(down_b + (size_t)(r + 16u) * d_stride, 16u * d_stride);
            }
            float dv = ej->down_is_q4k
                ? hvx_q4k_dot_row(down_b + (size_t)r * d_stride, in_sb, in_q4_lo, in_q4_hi, in_q4_sc, in_q4_ms, v_0f_b)
                : hvx_q2k_dot_row(down_b + (size_t)r * d_stride, in_pairs, in_vec, in_sc, in_msum, q_lo64, q_sb1, v_03, v_0f_w, v_zero);
            exp_dst[r] = dv;
        }
    }
}

// 4-HVX Batched Multi-Token Q4_G32 GEMM (2x4 peak-GOPS + bank-staggered VTCM + tid-staggered tiles!)
__attribute__((noinline))
static void run_q4_gemm_batch_fallback_top2(
    const q4_gemm_batch_job_t *jb, uint32_t r_start, uint32_t r_end,
    HVX_Vector v_tail_mask, uint64_t *sc_pad64, uint32_t tid,
    aegon_top2_t *thr_top2, float *tile_out
) {
    uint32_t rows = jb->rows;
    uint32_t cols = jb->cols;
    uint32_t batch = jb->batch;
    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    uint32_t rem_hvx = (cols >> 8) & 7u;

    uint32_t r1_fast_global = r_end;
    if (rem_hvx > 0u) {
        uint32_t row_sc_bytes = n_groups << 1;
        uint32_t tail_safe = (256u + row_sc_bytes - 1u) / row_sc_bytes;
        uint32_t limit = (rows > tail_safe) ? (rows - tail_safe) : 0u;
        if (r1_fast_global > limit) r1_fast_global = (limit > r_start) ? limit : r_start;
    }

    for (uint32_t r_cur = r_start; r_cur < r_end; ) {
        uint32_t take = r_end - r_cur;
        if (take > AEGON_TOP2_TILE_ROWS) take = AEGON_TOP2_TILE_ROWS;
        uint32_t fast_take = 0u;
        if (r_cur < r1_fast_global) {
            fast_take = r1_fast_global - r_cur;
            if (fast_take > take) fast_take = take;
        }
        run_q4_gemm_batch_range_core(
            jb->qs_all + (size_t)r_cur * q_stride,
            jb->sc_all + (size_t)r_cur * n_groups,
            tile_out, AEGON_TOP2_TILE_ROWS, 0u, take, fast_take,
            cols, batch, v_tail_mask, sc_pad64, tid, 1u
        );
        for (uint32_t t = 0u; t < batch; t++) {
            aegon_top2_update_slice(&thr_top2[t], tile_out + (size_t)t * AEGON_TOP2_TILE_ROWS, r_cur, take);
        }
        r_cur += take;
    }
}

static void run_q4_gemm_batch_slice(uint32_t tid) {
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

    uint32_t n_groups = cols >> 5;
    uint32_t rem_hvx = (cols >> 8) & 7u;
    uint32_t rem_u64 = rem_hvx << 1;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_tail_mask = v_zero;
    if (rem_hvx > 0u) {
        *(HVX_Vector *)sc_pad64 = v_zero;
        for (uint32_t k = 0; k < rem_u64; k++) sc_pad64[k] = ~0ULL;
        v_tail_mask = *(const HVX_Vector *)sc_pad64;
    }

    if (jb->top2_mode != 0u) {
        run_q4_gemm_batch_fallback_top2(jb, r0, r1, v_tail_mask, sc_pad64, tid, g_ctx.thr_top2[tid], g_top2_tile_out[tid]);
        return;
    }

    uint32_t r1_fast = r1;
    if (rem_hvx > 0u) {
        uint32_t row_sc_bytes = n_groups * 2u;
        uint32_t tail_safe = (256u + row_sc_bytes - 1u) / row_sc_bytes;
        uint32_t limit = (rows > tail_safe) ? (rows - tail_safe) : 0u;
        if (r1_fast > limit) r1_fast = (limit > r0) ? limit : r0;
    }

    run_q4_gemm_batch_range_core(
        jb->qs_all, jb->sc_all, jb->out, rows, r0, r1, r1_fast,
        cols, batch, v_tail_mask, sc_pad64, tid, 1u
    );
}

// Hardware User DMA (hvx_udma.inc) double-buffered LPDDR5X -> 8 MB VTCM Batched Q4_G32 GEMM (SpecVerify B=2..4+!).
// Each HVX thread ping-pongs 128 KB weight tiles (qs + sc chained in 1 DMA launch) straight into VTCM
// while computing 2x4 HVX batched dots from VTCM with ZERO l2fetch!
__attribute__((noinline))
static void run_q4_gemm_batch_udma_slice(uint32_t tid) {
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

    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups * 2u;

    uint32_t max_q_rows = (96u * 1024u) / q_stride;
    uint32_t max_s_rows = (31u * 1024u) / sc_row_bytes; // leaves >= 1024B safe tail padding in VTCM
    uint32_t tile_rows = max_q_rows < max_s_rows ? max_q_rows : max_s_rows;
    uint32_t tile_cap = jb->udma_tile_cap ? jb->udma_tile_cap : UDMA_DEFAULT_TILE_CAP;
    if (tile_rows > tile_cap) tile_rows = tile_cap;
    if (jb->top2_mode != 0u && tile_rows > AEGON_TOP2_TILE_ROWS) tile_rows = AEGON_TOP2_TILE_ROWS;
    tile_rows &= ~1u;

    if (__atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) != 0u
        || g_ctx.vtcm_bytes < UDMA_VTCM_MIN_BYTES
        || (cols & 255u) != 0u
        || tile_rows < 2u) {
        __atomic_fetch_or(&g_ctx.gemm_b_job.udma_flags, UDMA_STAT_FLAG_FALLBACK, __ATOMIC_RELAXED);
        run_q4_gemm_batch_slice(tid);
        return;
    }

    uint32_t rem_hvx = (cols >> 8) & 7u;
    uint32_t rem_u64 = rem_hvx << 1;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_tail_mask = v_zero;
    if (rem_hvx > 0u) {
        *(HVX_Vector *)sc_pad64 = v_zero;
        for (uint32_t k = 0; k < rem_u64; k++) sc_pad64[k] = ~0ULL;
        v_tail_mask = *(const HVX_Vector *)sc_pad64;
    }

    uint8_t *slot_buf[2];
    slot_buf[0] = g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES;
    slot_buf[1] = slot_buf[0] + UDMA_SLOT_BYTES;
    udma_desc_slot_t *desc_bank[2];
    desc_bank[0] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 0u;
    desc_bank[1] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 4u;

    uint32_t ctrl_flags = udma_mode_ctrl_flags(jb->udma_mode);
    uint32_t dm_st = 0u;
    uint32_t sw_flags = UDMA_STAT_FLAG_USED;

    uint32_t cur = 0u;
    uint32_t r_cur = r0;
    uint32_t take_cur = (r1 - r_cur) < tile_rows ? (r1 - r_cur) : tile_rows;
    {
        udma_desc_1d_t *dq = &desc_bank[0][0].d1;
        udma_desc_1d_t *ds = &desc_bank[0][1].d1;
        udma_build_1d(dq, ds,   jb->qs_all + (size_t)r_cur * q_stride, slot_buf[0] + 0u,          take_cur * q_stride,     ctrl_flags);
        udma_build_1d(ds, NULL, jb->sc_all + (size_t)r_cur * n_groups, slot_buf[0] + 96u * 1024u, take_cur * sc_row_bytes, ctrl_flags);
        udma_desc_publish(dq);
        udma_desc_publish(ds);
        udma_start(dq);
    }

    while (r_cur < r1) {
        uint32_t dm_raw = 0u;
        int rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
        dm_st |= dm_raw;
        if (rc != UDMA_OK) {
            sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
            __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
            if (jb->top2_mode != 0u) {
                run_q4_gemm_batch_fallback_top2(jb, r_cur, r1, v_tail_mask, sc_pad64, tid, g_ctx.thr_top2[tid], g_top2_tile_out[tid]);
            } else {
                uint32_t r1_fast_fb = r1;
                if (rem_hvx > 0u) {
                    uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
                    uint32_t limit = (rows > tail_safe) ? (rows - tail_safe) : 0u;
                    if (r1_fast_fb > limit) r1_fast_fb = (limit > r_cur) ? limit : r_cur;
                }
                run_q4_gemm_batch_range_core(
                    jb->qs_all, jb->sc_all, jb->out, rows, r_cur, r1, r1_fast_fb,
                    cols, batch, v_tail_mask, sc_pad64, tid, 1u
                );
            }
            break;
        }

        uint32_t r_next = r_cur + take_cur;
        uint32_t take_next = 0u;
        uint32_t nxt = cur ^ 1u;
        if (r_next < r1) {
            take_next = (r1 - r_next) < tile_rows ? (r1 - r_next) : tile_rows;
            udma_desc_1d_t *dq = &desc_bank[nxt][0].d1;
            udma_desc_1d_t *ds = &desc_bank[nxt][1].d1;
            udma_build_1d(dq, ds,   jb->qs_all + (size_t)r_next * q_stride, slot_buf[nxt] + 0u,          take_next * q_stride,     ctrl_flags);
            udma_build_1d(ds, NULL, jb->sc_all + (size_t)r_next * n_groups, slot_buf[nxt] + 96u * 1024u, take_next * sc_row_bytes, ctrl_flags);
            udma_desc_publish(dq);
            udma_desc_publish(ds);
            udma_start(dq);
        }

        const uint8_t *qs_tile = slot_buf[cur];
        const uint16_t *sc_tile = (const uint16_t *)(slot_buf[cur] + 96u * 1024u);
        if (jb->top2_mode != 0u) {
            float *tile_out = g_top2_tile_out[tid];
            run_q4_gemm_batch_range_core(
                qs_tile, sc_tile, tile_out, AEGON_TOP2_TILE_ROWS, 0u, take_cur, take_cur,
                cols, batch, v_tail_mask, sc_pad64, tid, 0u
            );
            for (uint32_t t = 0u; t < batch; t++) {
                aegon_top2_update_slice(&g_ctx.thr_top2[tid][t], tile_out + (size_t)t * AEGON_TOP2_TILE_ROWS, r_cur, take_cur);
            }
        } else {
            run_q4_gemm_batch_range_core(
                qs_tile, sc_tile, jb->out + r_cur, rows, 0u, take_cur, take_cur,
                cols, batch, v_tail_mask, sc_pad64, tid, 0u
            );
        }

        r_cur = r_next;
        take_cur = take_next;
        cur = nxt;
    }

    __atomic_fetch_or(&g_ctx.gemm_b_job.udma_status, dm_st, __ATOMIC_RELAXED);
    __atomic_fetch_or(&g_ctx.gemm_b_job.udma_flags, sw_flags, __ATOMIC_RELAXED);
}

// 4-thread HVX batched Q8_G32 quantization + word-stripe transpose into xb_lohi_vtcm
// for striped-weight Q4_G32 kernels (bit-identical scales/sums to run_quant_batch_slice).
__attribute__((noinline))
static void run_q4_stripe_quant_batch_slice(uint32_t tid) {
    const quant_job_t *qj = &g_ctx.quant_job;
    uint32_t cols = qj->cols;
    uint32_t batch = qj->batch;
    uint32_t n_groups = cols >> 5;
    uint32_t n_hvx = cols >> 8;
    uint32_t n_blk32 = n_hvx >> 2;
    uint32_t has_t2 = (n_hvx & 2u) != 0u;
    uint32_t has_t1 = (n_hvx & 1u) != 0u;
    uint32_t n_chunks = n_blk32 + has_t2 + has_t1;
    uint32_t total = batch * n_chunks;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (total + nt - 1u) / nt;
    uint32_t idx0 = tid * chunk;
    uint32_t idx1 = idx0 + chunk;
    if (idx1 > total) idx1 = total;

    uint32_t x_al = (((uintptr_t)qj->src0) & 127u) == 0u;
    // Fast 4-thread split for B=1, cols=2048 (n_blk32=2 -> 4 half-blocks of 16 groups).
    // Each thread quantizes 16 groups and writes its disjoint 64B half of each transposed vector via Q6_vmaskedstoreq_QAV.
    if (batch == 1u && cols == 2048u && nt == 4u && tid < 4u) {
        HVX_Vector *vout_tok = (HVX_Vector *)g_ctx.xb_lohi_st_vtcm;
        uint32_t blk32 = tid >> 1;      // 0 or 1
        uint32_t half  = tid & 1u;      // 0: groups 0..15 -> bytes 0..63; 1: groups 16..31 -> bytes 64..127
        uint32_t g8_base = (blk32 << 2) + (half << 1);
        HVX_Vector lo0, lo1, hi0, hi1;
        for (uint32_t w = 0u; w < 2u; w++) {
            uint32_t g_base = (g8_base + w) << 3;
            const float *x_base = qj->src0 + (g_base << 5);
            HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
            if (x_al) {
                const HVX_Vector *xv = (const HVX_Vector *)x_base;
                for (uint32_t k = 0u; k < 8u; k++) {
                    uint32_t g = g_base + k;
                    HVX_Vector vb = hvx_quant_group32_vec(xv[k], &g_xb_sc[0][g], NULL, &g_xb_sum[0][g]);
                    acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                    acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                }
            } else {
                for (uint32_t k = 0u; k < 8u; k++) {
                    uint32_t g = g_base + k;
                    HVX_Vector vb = hvx_quant_group32_vec(hvx_load_unaligned(x_base + (k << 5)), &g_xb_sc[0][g], NULL, &g_xb_sum[0][g]);
                    acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                    acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                }
            }
            if (w == 0u) { lo0 = acc_lo; hi0 = acc_hi; }
            else         { lo1 = acc_lo; hi1 = acc_hi; }
        }
        HVX_VectorPair pl = Q6_W_vdeal_VVR(lo1, lo0, -4);
        HVX_VectorPair ql0 = Q6_W_vdeal_VVR(Q6_V_lo_W(pl), Q6_V_lo_W(pl), -4);
        HVX_VectorPair ql1 = Q6_W_vdeal_VVR(Q6_V_hi_W(pl), Q6_V_hi_W(pl), -4);
        HVX_VectorPair ph = Q6_W_vdeal_VVR(hi1, hi0, -4);
        HVX_VectorPair qh0 = Q6_W_vdeal_VVR(Q6_V_lo_W(ph), Q6_V_lo_W(ph), -4);
        HVX_VectorPair qh1 = Q6_W_vdeal_VVR(Q6_V_hi_W(ph), Q6_V_hi_W(ph), -4);
        HVX_VectorPred qm = half ? Q6_Q_not_Q(Q6_Q_vsetq_R(64)) : Q6_Q_vsetq_R(64);
        HVX_Vector *vo = vout_tok + (blk32 << 3);
        Q6_vmaskedstoreq_QAV(qm, &vo[0], Q6_V_lo_W(ql0));
        Q6_vmaskedstoreq_QAV(qm, &vo[1], Q6_V_lo_W(qh0));
        Q6_vmaskedstoreq_QAV(qm, &vo[2], Q6_V_lo_W(ql1));
        Q6_vmaskedstoreq_QAV(qm, &vo[3], Q6_V_lo_W(qh1));
        Q6_vmaskedstoreq_QAV(qm, &vo[4], Q6_V_hi_W(ql0));
        Q6_vmaskedstoreq_QAV(qm, &vo[5], Q6_V_hi_W(qh0));
        Q6_vmaskedstoreq_QAV(qm, &vo[6], Q6_V_hi_W(ql1));
        Q6_vmaskedstoreq_QAV(qm, &vo[7], Q6_V_hi_W(qh1));
        return;
    }

    uint32_t t = (n_chunks > 0u) ? (idx0 / n_chunks) : 0u;
    uint32_t c = (n_chunks > 0u) ? (idx0 - t * n_chunks) : 0u;
    HVX_Vector * __restrict tmp_vtcm = (g_ctx.udma_buf_vtcm != NULL)
        ? (HVX_Vector *)(g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES)
        : g_q4st_scratch[tid].s_buf[0];

    for (uint32_t idx = idx0; idx < idx1; idx++) {
        HVX_Vector *vout_tok = (HVX_Vector *)(g_ctx.xb_lohi_st_vtcm + (size_t)t * XB_LOHI_STRIDE_BYTES);
        if (c < n_blk32) {
            uint32_t g8_base = c << 2;
            HVX_Vector * __restrict lo = tmp_vtcm;
            HVX_Vector * __restrict hi = tmp_vtcm + 4u;
            for (uint32_t w = 0u; w < 4u; w++) {
                uint32_t g_base = (g8_base + w) << 3;
                const float *x_base = qj->src0 + (size_t)t * cols + (g_base << 5);
                HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
                if (x_al) {
                    const HVX_Vector *xv = (const HVX_Vector *)x_base;
                    for (uint32_t k = 0u; k < 8u; k++) {
                        uint32_t g = g_base + k;
                        HVX_Vector vb = hvx_quant_group32_vec(xv[k], &g_xb_sc[t][g], NULL, &g_xb_sum[t][g]);
                        acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                        acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                    }
                } else {
                    for (uint32_t k = 0u; k < 8u; k++) {
                        uint32_t g = g_base + k;
                        HVX_Vector vb = hvx_quant_group32_vec(hvx_load_unaligned(x_base + (k << 5)), &g_xb_sc[t][g], NULL, &g_xb_sum[t][g]);
                        acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                        acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                    }
                }
                lo[w] = acc_lo;
                hi[w] = acc_hi;
            }
            HVX_Vector tl0, tl1, tl2, tl3, th0, th1, th2, th3;
            q4st_transpose4(lo[0], lo[1], lo[2], lo[3], &tl0, &tl1, &tl2, &tl3);
            q4st_transpose4(hi[0], hi[1], hi[2], hi[3], &th0, &th1, &th2, &th3);
            HVX_Vector *vo = vout_tok + (g8_base << 1);
            vo[0] = tl0; vo[1] = th0;
            vo[2] = tl1; vo[3] = th1;
            vo[4] = tl2; vo[5] = th2;
            vo[6] = tl3; vo[7] = th3;
        } else if (has_t2 && c == n_blk32) {
            uint32_t g8_base = n_blk32 << 2;
            HVX_Vector * __restrict lo = tmp_vtcm;
            HVX_Vector * __restrict hi = tmp_vtcm + 4u;
            for (uint32_t w = 0u; w < 2u; w++) {
                uint32_t g_base = (g8_base + w) << 3;
                const float *x_base = qj->src0 + (size_t)t * cols + (g_base << 5);
                HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
                if (x_al) {
                    const HVX_Vector *xv = (const HVX_Vector *)x_base;
                    for (uint32_t k = 0u; k < 8u; k++) {
                        uint32_t g = g_base + k;
                        HVX_Vector vb = hvx_quant_group32_vec(xv[k], &g_xb_sc[t][g], NULL, &g_xb_sum[t][g]);
                        acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                        acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                    }
                } else {
                    for (uint32_t k = 0u; k < 8u; k++) {
                        uint32_t g = g_base + k;
                        HVX_Vector vb = hvx_quant_group32_vec(hvx_load_unaligned(x_base + (k << 5)), &g_xb_sc[t][g], NULL, &g_xb_sum[t][g]);
                        acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                        acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                    }
                }
                lo[w] = acc_lo;
                hi[w] = acc_hi;
            }
            HVX_Vector tl0, tl1, th0, th1;
            q4st_transpose2(lo[0], lo[1], &tl0, &tl1);
            q4st_transpose2(hi[0], hi[1], &th0, &th1);
            HVX_Vector *vo = vout_tok + (g8_base << 1);
            vo[0] = tl0; vo[1] = th0;
            vo[2] = tl1; vo[3] = th1;
        } else {
            uint32_t g8_base = n_hvx - 1u;
            uint32_t g_base = g8_base << 3;
            const float *x_base = qj->src0 + (size_t)t * cols + (g_base << 5);
            HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
            if (x_al) {
                const HVX_Vector *xv = (const HVX_Vector *)x_base;
                for (uint32_t k = 0u; k < 8u; k++) {
                    uint32_t g = g_base + k;
                    HVX_Vector vb = hvx_quant_group32_vec(xv[k], &g_xb_sc[t][g], NULL, &g_xb_sum[t][g]);
                    acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                    acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                }
            } else {
                for (uint32_t k = 0u; k < 8u; k++) {
                    uint32_t g = g_base + k;
                    HVX_Vector vb = hvx_quant_group32_vec(hvx_load_unaligned(x_base + (k << 5)), &g_xb_sc[t][g], NULL, &g_xb_sum[t][g]);
                    acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                    acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                }
            }
            HVX_Vector *vo = vout_tok + (g8_base << 1);
            vo[0] = acc_lo;
            vo[1] = acc_hi;
        }
        if (++c == n_chunks) { c = 0u; t++; }
    }
    if (tid == 0u) {
        uint32_t pad_groups = (n_groups + 63u) & ~63u;
        for (uint32_t bt = 0u; bt < batch; bt++) {
            for (uint32_t pg = n_groups; pg < pad_groups; pg++) {
                g_xb_sc[bt][pg] = 0u;
                g_xb_sum[bt][pg] = 0;
            }
        }
    }
}

__attribute__((noinline))
static void run_q4_stripe_gemm_batch_slice(uint32_t tid) {
    const q4_gemm_batch_job_t *jb = &g_ctx.gemm_b_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = jb->rows;
    uint32_t cols = jb->cols;
    uint32_t batch = jb->batch;
    uint32_t chunk = (rows + nt - 1u) / nt;
    uint32_t r0 = tid * chunk;
    uint32_t r1 = r0 + chunk;
    if (tid >= 4u || r0 >= rows) return;
    if (r1 > rows) r1 = rows;

    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    uint32_t sc_bytes = n_groups << 1;
    uint32_t pf_rows  = (cols <= 2560u) ? 32u : 16u;
    if (jb->top2_mode != 0u && pf_rows > AEGON_TOP2_TILE_ROWS) pf_rows = AEGON_TOP2_TILE_ROWS;

    uint32_t r = r0;
    uint32_t warm = (r1 - r) < pf_rows ? (r1 - r) : pf_rows;
    l2fetch_1d(jb->qs_all + (size_t)r * q_stride, warm * q_stride);
    l2fetch_1d(jb->sc_all + (size_t)r * n_groups, warm * sc_bytes);

    while (r < r1) {
        uint32_t take = (r1 - r) < pf_rows ? (r1 - r) : pf_rows;
        uint32_t r_next = r + take;
        if (r_next < r1) {
            uint32_t pf = (r1 - r_next) < pf_rows ? (r1 - r_next) : pf_rows;
            l2fetch_1d(jb->qs_all + (size_t)r_next * q_stride, pf * q_stride);
            l2fetch_1d(jb->sc_all + (size_t)r_next * n_groups, pf * sc_bytes);
        }
        if (jb->top2_mode != 0u) {
            float *tile_out = g_top2_tile_out[tid];
            run_q4_stripe_gemm_batch_range_core(
                jb->qs_all + (size_t)r * q_stride, jb->sc_all + (size_t)r * n_groups,
                (const uint8_t *)g_ctx.xb_lohi_st_vtcm, XB_LOHI_STRIDE_BYTES,
                g_xb_sc, g_xb_sum,
                tile_out, AEGON_TOP2_TILE_ROWS, 0u, take, cols, batch, &g_q4st_scratch[tid]
            );
            for (uint32_t t = 0u; t < batch; t++) {
                aegon_top2_update_slice(&g_ctx.thr_top2[tid][t], tile_out + (size_t)t * AEGON_TOP2_TILE_ROWS, r, take);
            }
        } else {
            run_q4_stripe_gemm_batch_range_core(
                jb->qs_all, jb->sc_all,
                (const uint8_t *)g_ctx.xb_lohi_st_vtcm, XB_LOHI_STRIDE_BYTES,
                g_xb_sc, g_xb_sum,
                jb->out, rows, r, r_next, cols, batch, &g_q4st_scratch[tid]
            );
        }
        r = r_next;
    }
}

// 4-thread double-buffered User DMA + striped Q4_G32 batched GEMM slice (supports optional top2_mode).
// Reuses the exact ping-pong UDMA slot/descriptor machinery of run_q4_gemm_batch_udma_slice.
__attribute__((noinline))
static void run_q4_stripe_gemm_batch_udma_slice(uint32_t tid) {
    const q4_gemm_batch_job_t *jb = &g_ctx.gemm_b_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = jb->rows;
    uint32_t cols = jb->cols;
    uint32_t batch = jb->batch;
    uint32_t chunk = (rows + nt - 1u) / nt;
    uint32_t r0 = tid * chunk;
    uint32_t r1 = r0 + chunk;
    if (tid >= 4u || r0 >= rows) return;
    if (r1 > rows) r1 = rows;

    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups * 2u;

    uint32_t max_q_rows = (96u * 1024u) / q_stride;
    uint32_t max_s_rows = (31u * 1024u) / sc_row_bytes;
    uint32_t tile_rows = max_q_rows < max_s_rows ? max_q_rows : max_s_rows;
    uint32_t default_cap = (batch == 1u && cols == 2048u) ? 96u : UDMA_DEFAULT_TILE_CAP;
    uint32_t tile_cap = jb->udma_tile_cap ? jb->udma_tile_cap : default_cap;
    if (tile_rows > tile_cap) tile_rows = tile_cap;
    if (jb->top2_mode != 0u && tile_rows > AEGON_TOP2_TILE_ROWS) tile_rows = AEGON_TOP2_TILE_ROWS;
    if (cols >= 4096u && (cols & 1023u) == 0u) {
        if (tile_rows >= 4u) tile_rows &= ~3u;
        else tile_rows &= ~1u;
    } else if (tile_rows >= 32u) {
        tile_rows &= ~31u;
    } else {
        tile_rows &= ~1u;
    }

    if (__atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) != 0u
        || g_ctx.vtcm_bytes < UDMA_VTCM_MIN_BYTES
        || (cols & 255u) != 0u
        || tile_rows < 2u) {
        __atomic_fetch_or(&g_ctx.gemm_b_job.udma_flags, UDMA_STAT_FLAG_FALLBACK, __ATOMIC_RELAXED);
        run_q4_stripe_gemm_batch_slice(tid);
        return;
    }

    uint8_t *slot_buf[2];
    slot_buf[0] = g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES;
    slot_buf[1] = slot_buf[0] + UDMA_SLOT_BYTES;
    udma_desc_slot_t *desc_bank[2];
    desc_bank[0] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 0u;
    desc_bank[1] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 4u;

    uint32_t ctrl_flags = udma_mode_ctrl_flags(jb->udma_mode);
    uint32_t dm_st = 0u;
    uint32_t sw_flags = UDMA_STAT_FLAG_USED;
    uint32_t fast_b1_2048 = (batch == 1u && cols == 2048u) ? 1u : 0u;

    uint32_t cur = 0u;
    uint32_t r_cur = r0;
    uint32_t take_cur = (r1 - r_cur) < tile_rows ? (r1 - r_cur) : tile_rows;
    {
        udma_desc_1d_t *dq = &desc_bank[0][0].d1;
        udma_desc_1d_t *ds = &desc_bank[0][1].d1;
        udma_build_1d(dq, ds,   jb->qs_all + (size_t)r_cur * q_stride, slot_buf[0] + 0u,          take_cur * q_stride,     ctrl_flags);
        udma_build_1d(ds, NULL, jb->sc_all + (size_t)r_cur * n_groups, slot_buf[0] + 96u * 1024u, take_cur * sc_row_bytes, ctrl_flags);
        udma_desc_publish(dq);
        udma_desc_publish(ds);
        udma_start(dq);
    }
    // Build B=1 act metadata while Tile 0 UDMA is in flight.
    if (fast_b1_2048) {
        q4st_build_act1(&g_q4st_scratch[tid].act.a1, (const uint8_t *)g_ctx.xb_lohi_st_vtcm, XB_LOHI_STRIDE_BYTES, g_xb_sc, g_xb_sum, 0u, 0u);
    }

    while (r_cur < r1) {
        uint32_t dm_raw = 0u;
        int rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
        dm_st |= dm_raw;
        if (rc != UDMA_OK) {
            sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
            __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
            if (jb->top2_mode != 0u) {
                float *tile_out = g_top2_tile_out[tid];
                for (uint32_t rf = r_cur; rf < r1; rf += AEGON_TOP2_TILE_ROWS) {
                    uint32_t tk = (r1 - rf) < AEGON_TOP2_TILE_ROWS ? (r1 - rf) : AEGON_TOP2_TILE_ROWS;
                    run_q4_stripe_gemm_batch_range_core(
                        jb->qs_all + (size_t)rf * q_stride, jb->sc_all + (size_t)rf * n_groups,
                        (const uint8_t *)g_ctx.xb_lohi_st_vtcm, XB_LOHI_STRIDE_BYTES,
                        g_xb_sc, g_xb_sum,
                        tile_out, AEGON_TOP2_TILE_ROWS, 0u, tk, cols, batch, &g_q4st_scratch[tid]
                    );
                    for (uint32_t t = 0u; t < batch; t++) {
                        aegon_top2_update_slice(&g_ctx.thr_top2[tid][t], tile_out + (size_t)t * AEGON_TOP2_TILE_ROWS, rf, tk);
                    }
                }
            } else {
                run_q4_stripe_gemm_batch_range_core(
                    jb->qs_all, jb->sc_all,
                    (const uint8_t *)g_ctx.xb_lohi_st_vtcm, XB_LOHI_STRIDE_BYTES,
                    g_xb_sc, g_xb_sum,
                    jb->out, rows, r_cur, r1, cols, batch, &g_q4st_scratch[tid]
                );
            }
            break;
        }

        uint32_t r_next = r_cur + take_cur;
        uint32_t take_next = 0u;
        uint32_t nxt = cur ^ 1u;
        if (r_next < r1) {
            take_next = (r1 - r_next) < tile_rows ? (r1 - r_next) : tile_rows;
            udma_desc_1d_t *dq = &desc_bank[nxt][0].d1;
            udma_desc_1d_t *ds = &desc_bank[nxt][1].d1;
            udma_build_1d(dq, ds,   jb->qs_all + (size_t)r_next * q_stride, slot_buf[nxt] + 0u,          take_next * q_stride,     ctrl_flags);
            udma_build_1d(ds, NULL, jb->sc_all + (size_t)r_next * n_groups, slot_buf[nxt] + 96u * 1024u, take_next * sc_row_bytes, ctrl_flags);
            udma_desc_publish(dq);
            udma_desc_publish(ds);
            udma_start(dq);
        }

        const uint8_t *qs_tile = slot_buf[cur];
        const uint16_t *sc_tile = (const uint16_t *)(slot_buf[cur] + 96u * 1024u);
        if (jb->top2_mode != 0u) {
            float *tile_out = g_top2_tile_out[tid];
            if (fast_b1_2048 && (take_cur & 31u) == 0u) {
                q4st_2048_4x1_blk32(
                    (const HVX_Vector *)qs_tile, (const HVX_Vector *)sc_tile,
                    &g_q4st_scratch[tid], tile_out, take_cur >> 5
                );
            } else {
                run_q4_stripe_gemm_batch_range_core(
                    qs_tile, sc_tile,
                    (const uint8_t *)g_ctx.xb_lohi_st_vtcm, XB_LOHI_STRIDE_BYTES,
                    g_xb_sc, g_xb_sum,
                    tile_out, AEGON_TOP2_TILE_ROWS, 0u, take_cur, cols, batch, &g_q4st_scratch[tid]
                );
            }
            for (uint32_t t = 0u; t < batch; t++) {
                aegon_top2_update_slice(&g_ctx.thr_top2[tid][t], tile_out + (size_t)t * AEGON_TOP2_TILE_ROWS, r_cur, take_cur);
            }
        } else if (fast_b1_2048 && (take_cur & 31u) == 0u) {
            q4st_2048_4x1_blk32(
                (const HVX_Vector *)qs_tile, (const HVX_Vector *)sc_tile,
                &g_q4st_scratch[tid], jb->out + r_cur, take_cur >> 5
            );
        } else {
            run_q4_stripe_gemm_batch_range_core(
                qs_tile, sc_tile,
                (const uint8_t *)g_ctx.xb_lohi_st_vtcm, XB_LOHI_STRIDE_BYTES,
                g_xb_sc, g_xb_sum,
                jb->out + r_cur, rows, 0u, take_cur, cols, batch, &g_q4st_scratch[tid]
            );
        }

        r_cur = r_next;
        take_cur = take_next;
        cur = nxt;
    }

    __atomic_fetch_or(&g_ctx.gemm_b_job.udma_status, dm_st, __ATOMIC_RELAXED);
    __atomic_fetch_or(&g_ctx.gemm_b_job.udma_flags, sw_flags, __ATOMIC_RELAXED);
}

// Pure-HVX 16-group (512-weight = 128B) Q2_G32 raw dot-product helper (NO vror!).
// Uses Q6_Vub_vlsr_VubR (eliminates 1 vand for w3!) and returns raw adjacent-pair word sums
// to be combined via Deal-Then-Add hvx_deal_add_w(d1, d0).
static __attribute__((always_inline)) inline HVX_Vector hvx_q2_dot16(
    HVX_Vector p, HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3, HVX_Vector v_03
) {
    HVX_Vector w0 = Q6_V_vand_VV(p, v_03);
    HVX_Vector w1 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p, 2), v_03);
    HVX_Vector w2 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p, 4), v_03);
    HVX_Vector w3 = Q6_Vub_vlsr_VubR(p, 6);
    HVX_Vector d = Q6_Vw_vrmpy_VubVb(w0, x0);
    d = Q6_Vw_vrmpyacc_VwVubVb(d, w1, x1);
    d = Q6_Vw_vrmpyacc_VwVubVb(d, w2, x2);
    d = Q6_Vw_vrmpyacc_VwVubVb(d, w3, x3);
    return d;
}
