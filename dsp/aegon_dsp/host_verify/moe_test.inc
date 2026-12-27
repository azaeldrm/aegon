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

