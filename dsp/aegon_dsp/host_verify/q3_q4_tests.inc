static int run_q3_self_test(void) {
    const uint32_t cols_list[] = { 1536u, 2560u, 6144u, 9216u, 10240u, 2048u, 4096u, 1024u, 3072u, 512u, 3584u };
    const uint32_t n_cols = (uint32_t)(sizeof(cols_list) / sizeof(cols_list[0]));
    const uint32_t batches[] = { 1u, 2u, 3u, 4u, 5u, 8u, 32u };
    const uint32_t n_batches = (uint32_t)(sizeof(batches) / sizeof(batches[0]));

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

        float *x_all = (float *)xaligned_alloc(128, (size_t)HOST_MAX_PREFILL_B * cols * sizeof(float));
        for (uint32_t t = 0; t < HOST_MAX_PREFILL_B; t++) {
            for (uint32_t c = 0; c < cols; c++) {
                x_all[(size_t)t * cols + c] = sinf((float)c * 0.13f + (float)t * 0.71f) * 0.65f;
            }
        }
        host_quantize_act_q3_batch(x_all, HOST_MAX_PREFILL_B, cols);

        for (uint32_t ri = 0; ri < n_rows; ri++) {
            uint32_t rows = rows_list[ri];
            size_t lo2_bytes = (size_t)rows * lo2_stride;
            size_t hi1_bytes = (size_t)rows * hi1_stride;
            size_t sc_bytes  = (size_t)rows * sc_row_bytes;
            uint8_t  *lo2_ddr = (uint8_t *)xaligned_alloc(128, lo2_bytes);
            uint8_t  *hi1_ddr = (uint8_t *)xaligned_alloc(128, hi1_bytes);
            uint16_t *sc_ddr  = (uint16_t *)xaligned_alloc(128, sc_bytes);
            host_fill_q3_matrix(lo2_ddr, hi1_ddr, sc_ddr, rows, cols);

            uint8_t  *lo2_vtcm = (uint8_t *)xaligned_alloc(128, lo2_bytes + 1024u);
            uint8_t  *hi1_vtcm = (uint8_t *)xaligned_alloc(128, hi1_bytes + 1024u);
            uint16_t *sc_vtcm  = (uint16_t *)xaligned_alloc(128, sc_bytes + 1024u);
            memcpy(lo2_vtcm, lo2_ddr, lo2_bytes);
            memcpy(hi1_vtcm, hi1_ddr, hi1_bytes);
            memcpy(sc_vtcm,  sc_ddr,  sc_bytes);
            memset(sc_vtcm + (sc_bytes / 2u), 0x5A, 1024u);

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

    {
        uint32_t cols = 2048u, n_groups = cols >> 5;
        float *x_all = (float *)xaligned_alloc(128, 4u * (size_t)cols * sizeof(float));
        for (uint32_t t = 0; t < 4u; t++) {
            for (uint32_t c = 0; c < cols; c++) x_all[(size_t)t * cols + c] = cosf((float)c * 0.23f + (float)t * 0.91f) * 1.1f;
        }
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

