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

                host_fill_canary(y_ref_buf, rows);
                float *y_ref = (float *)(y_ref_buf + HOST_CANARY_FLOATS);
                for (uint32_t r = 0u; r < rows; r++) {
                    y_ref[r] = q8_gemv_ref_row(
                        qs + (size_t)r * cols, sc + (size_t)r * n_groups, cols,
                        (const HVX_Vector *)g_ctx.x_q8, (const HVX_Vector *)g_ctx.x_sc_hf, sc_pad64
                    );
                }
                if (host_check_canary(y_ref_buf, rows, "q8_ref") != 0) return 1;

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

