static void host_fill_q4_matrix_mode(
    uint8_t *qs, uint16_t *sc, uint32_t rows, uint32_t cols, uint32_t mode, uint32_t seed
) {
    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    size_t q_bytes = (size_t)rows * q_stride;
    size_t n_sc = (size_t)rows * n_groups;
    uint32_t st = 0x9E3779B9u ^ (rows * 2654435761u) ^ (cols * 40503u) ^ (seed * 2246822519u);

    if (mode == 1u) {
        memset(qs, 0, q_bytes);
        memset(sc, 0, n_sc * 2u);
        return;
    }
    if (mode == 2u) {
        static const uint8_t qpat[4] = { 0x00u, 0xFFu, 0x0Fu, 0xF0u };
        static const uint16_t spat[8] = {
            0x4C00u,
            0xCC00u,
            0x0001u,
            0x8001u,
            0x8000u,
            0x0000u,
            0x3C00u,
            0xBC00u
        };
        for (size_t i = 0; i < q_bytes; i++) {
            st = st * 1664525u + 1013904223u;
            qs[i] = qpat[(st >> 24) & 3u];
        }
        for (size_t i = 0; i < n_sc; i++) {
            st = st * 1664525u + 1013904223u;
            sc[i] = spat[(st >> 24) & 7u];
        }
        return;
    }
    if (mode == 3u) {
        for (uint32_t r = 0; r < rows; r++) {
            uint8_t *qr = qs + (size_t)r * q_stride;
            uint16_t *sr = sc + (size_t)r * n_groups;
            for (uint32_t g = 0; g < n_groups; g++) {
                st = st * 1664525u + 1013904223u;
                uint8_t b = (uint8_t)((g & 1u) ? 0xEEu : 0x11u);
                if ((r & 1u) != 0u) b ^= 0xFFu;
                memset(qr + (size_t)g * 16u, b, 16u);
                float mag = 0.01f + (float)((st >> 16) & 63u) * 0.004f;
                sr[g] = f32_to_f16_bits(((g & 1u) == 0u) ? mag : -mag);
            }
        }
        return;
    }
    for (size_t i = 0; i < q_bytes; i++) {
        st = st * 1664525u + 1013904223u;
        qs[i] = (uint8_t)(st >> 24);
    }
    for (size_t i = 0; i < n_sc; i++) {
        st = st * 1664525u + 1013904223u;
        float sign = ((st >> 31) & 1u) ? -1.0f : 1.0f;
        float mag = 0.002f + (float)((st >> 16) & 255u) * (0.012f / 255.0f);
        sc[i] = f32_to_f16_bits(sign * mag);
    }
}

static int run_q4_short_self_test(void) {
    uint32_t saved_fast = g_q4_short_fast;
    g_ctx.x_lo     = (int8_t *)xaligned_alloc(128, 16384u);
    g_ctx.x_hi     = (int8_t *)xaligned_alloc(128, 16384u);
    g_ctx.x_sc_hf  = (uint16_t *)xaligned_alloc(128, HOST_MAX_Q3_GROUPS * 2u);
    g_ctx.x_sum_x8 = (int32_t *)xaligned_alloc(128, HOST_MAX_Q3_GROUPS * 4u);

    uint64_t __attribute__((aligned(128))) sc_pad64[16];
    uint32_t total_cases = 0u;
    float worst_cpu_diff = 0.0f;

    const uint32_t cols_list[] = { 256u, 512u, 1024u, 2048u, 1536u, 2560u };
    const uint32_t rows_list[] = {
        1u, 2u, 3u, 4u, 5u, 7u, 8u, 9u, 15u, 16u, 17u,
        31u, 32u, 33u, 35u, 39u, 40u, 63u, 64u, 65u, 97u, 128u
    };

    for (size_t ci = 0; ci < sizeof(cols_list) / sizeof(cols_list[0]); ci++) {
        uint32_t cols = cols_list[ci];
        uint32_t q_stride = cols >> 1;
        uint32_t n_groups = cols >> 5;
        uint32_t sc_row_bytes = n_groups << 1;
        uint32_t rem_hvx = (cols >> 8) & 7u;
        uint32_t rem_u64 = rem_hvx << 1;
        HVX_Vector v_tail_mask = Q6_V_vzero();
        if (rem_hvx > 0u) {
            *(HVX_Vector *)sc_pad64 = Q6_V_vzero();
            for (uint32_t k = 0; k < rem_u64; k++) sc_pad64[k] = ~0ULL;
            v_tail_mask = *(const HVX_Vector *)sc_pad64;
        }

        float *x = (float *)xaligned_alloc(128, (size_t)cols * sizeof(float));

        for (size_t ri = 0; ri < sizeof(rows_list) / sizeof(rows_list[0]); ri++) {
            uint32_t rows = rows_list[ri];
            size_t q_bytes = (size_t)rows * q_stride;
            size_t sc_bytes = (size_t)rows * sc_row_bytes;
            size_t exact_mat_bytes = q_bytes + sc_bytes;

            host_guard_buf_t g_mat = host_alloc_guarded_blob(exact_mat_bytes);
            uint8_t *qs = g_mat.ptr;
            uint16_t *sc = (uint16_t *)(g_mat.ptr + q_bytes);

            uint8_t *qs_vtcm = (uint8_t *)xaligned_alloc(128, q_bytes + 1024u);
            uint16_t *sc_vtcm = (uint16_t *)xaligned_alloc(128, sc_bytes + 1024u);

            uint32_t *y_old_buf  = (uint32_t *)malloc((rows + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
            uint32_t *y_new_buf  = (uint32_t *)malloc((rows + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
            uint32_t *y_vtcm_buf = (uint32_t *)malloc((rows + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
            float *y_cpu = (float *)malloc((size_t)rows * sizeof(float));

            uint32_t n_modes = (rows == 32u || rows == 35u || rows == 65u || rows == 97u) ? 4u : 2u;
            for (uint32_t mode = 0u; mode < n_modes; mode++) {
                uint32_t seed = 37u * (uint32_t)ci + 13u * (uint32_t)ri + mode;
                host_fill_q4_matrix_mode(qs, sc, rows, cols, mode, seed);
                host_fill_act_mode(x, cols, mode, seed + 5u);
                host_quantize_act_q4_single(x, cols);

                memcpy(qs_vtcm, qs, q_bytes);
                memcpy(sc_vtcm, sc, sc_bytes);
                for (size_t off = sc_bytes; off + 1u < sc_bytes + 1024u; off += 2u) {
                    ((uint8_t *)sc_vtcm)[off + 0u] = 0x00u;
                    ((uint8_t *)sc_vtcm)[off + 1u] = 0x7Eu;
                }

                uint32_t ranges[5][2];
                uint32_t n_ranges = 0u;
                ranges[n_ranges][0] = 0u; ranges[n_ranges][1] = rows; n_ranges++;
                if (rows >= 2u) { ranges[n_ranges][0] = 1u; ranges[n_ranges][1] = rows; n_ranges++; }
                if (rows >= 5u) { ranges[n_ranges][0] = 1u; ranges[n_ranges][1] = rows - 2u; n_ranges++; }
                if (rows >= 17u) { ranges[n_ranges][0] = 7u; ranges[n_ranges][1] = rows - 3u; n_ranges++; }
                if (rows >= 40u) { ranges[n_ranges][0] = 5u; ranges[n_ranges][1] = 39u; n_ranges++; }

                for (uint32_t rgi = 0u; rgi < n_ranges; rgi++) {
                    uint32_t r0 = ranges[rgi][0];
                    uint32_t r1 = ranges[rgi][1];
                    host_fill_canary(y_old_buf, rows);
                    host_fill_canary(y_new_buf, rows);
                    for (uint32_t k = 0; k < rows; k++) {
                        y_old_buf[HOST_CANARY_FLOATS + k] = HOST_CANARY_BITS;
                        y_new_buf[HOST_CANARY_FLOATS + k] = HOST_CANARY_BITS;
                    }
                    float *y_old = (float *)(y_old_buf + HOST_CANARY_FLOATS);
                    float *y_new = (float *)(y_new_buf + HOST_CANARY_FLOATS);

                    g_q4_short_fast = 0u;
                    run_q4_gemv_range_core(qs, sc, y_old, rows, r0, r1, cols, sc_pad64);
                    g_q4_short_fast = 1u;
                    run_q4_gemv_range_core(qs, sc, y_new, rows, r0, r1, cols, sc_pad64);

                    if (host_check_canary(y_old_buf, rows, "q4s_l2_old") != 0 ||
                        host_check_canary(y_new_buf, rows, "q4s_l2_new") != 0) {
                        g_q4_short_fast = saved_fast;
                        return 1;
                    }
                    for (uint32_t k = 0; k < rows; k++) {
                        if (k < r0 || k >= r1) {
                            if (y_new_buf[HOST_CANARY_FLOATS + k] != HOST_CANARY_BITS) {
                                fprintf(stderr, "Q4S OOB SLICE WRITE [%ux%u] range=[%u..%u) row=%u: 0x%08x\n",
                                    rows, cols, r0, r1, k, y_new_buf[HOST_CANARY_FLOATS + k]);
                                g_q4_short_fast = saved_fast;
                                return 2;
                            }
                            continue;
                        }
                        uint32_t b_old = y_old_buf[HOST_CANARY_FLOATS + k];
                        uint32_t b_new = y_new_buf[HOST_CANARY_FLOATS + k];
                        if (b_old != b_new) {
                            fprintf(stderr, "Q4S L2 BIT MISMATCH [%ux%u] range=[%u..%u) mode=%u r=%u: old=0x%08x (%g) new=0x%08x (%g)\n",
                                rows, cols, r0, r1, mode, k, b_old, y_old[k], b_new, y_new[k]);
                            g_q4_short_fast = saved_fast;
                            return 3;
                        }
                    }

                    if (mode == 0u && rgi == 0u) {
                        cpu_q4_g32_gemv_ref(qs, sc, rows, cols, x, y_cpu);
                        float max_d = 0.0f;
                        for (uint32_t r = 0; r < rows; r++) {
                            float d = fabsf(y_new[r] - y_cpu[r]);
                            if (d > max_d) max_d = d;
                        }
                        if (max_d > worst_cpu_diff) worst_cpu_diff = max_d;
                        if (max_d > 0.0006f) {
                            fprintf(stderr, "Q4S CPU TOL FAIL [%ux%u]: max_diff=%.6f > 0.0006\n",
                                rows, cols, max_d);
                            g_q4_short_fast = saved_fast;
                            return 4;
                        }
                    }
                    total_cases++;
                }

                if (cols == 256u || cols == 512u || cols == 1024u || cols == 2048u) {
                    host_fill_canary(y_old_buf, rows);
                    host_fill_canary(y_vtcm_buf, rows);
                    float *y_old = (float *)(y_old_buf + HOST_CANARY_FLOATS);
                    float *y_vtcm = (float *)(y_vtcm_buf + HOST_CANARY_FLOATS);
                    const HVX_Vector *qv_vtcm = (const HVX_Vector *)qs_vtcm;
                    const HVX_Vector *x_lo_v = (const HVX_Vector *)g_ctx.x_lo;
                    const HVX_Vector *x_hi_v = (const HVX_Vector *)g_ctx.x_hi;
                    const HVX_Vector *x_sc_v = (const HVX_Vector *)g_ctx.x_sc_hf;
                    const HVX_Vector *x_sum_v = (const HVX_Vector *)g_ctx.x_sum_x8;
                    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
                    HVX_Vector v_zero = Q6_V_vzero();

                    g_q4_short_fast = 0u;
                    if (cols == 256u) {
                        run_q4_gemv_soa_256(qs_vtcm, sc_vtcm, y_old, 0u, rows, v_tail_mask);
                        q4s_gemv_256_vtcm(qs_vtcm, sc_vtcm, y_vtcm, rows, v_tail_mask);
                    } else if (cols == 512u) {
                        for (uint32_t r = 0; r < rows; r++) {
                            HVX_Vector ws = Q6_V_vand_VV(hvx_load_unaligned(sc_vtcm + ((size_t)r << 4)), v_tail_mask);
                            HVX_Vector a = hvx_accum_tail2_first_aligned(
                                qv_vtcm + ((size_t)r << 1), ws, x_lo_v, x_hi_v, x_sum_v[0], x_sc_v[0], v_0f, v_zero
                            );
                            y_old[r] = hvx_reduce_qf32_scalar(a);
                        }
                        q4s_gemv_512_vtcm(qs_vtcm, sc_vtcm, y_vtcm, rows, v_tail_mask);
                    } else if (cols == 1024u) {
                        for (uint32_t r = 0; r < rows; r++) {
                            HVX_Vector ws = Q6_V_vand_VV(hvx_load_unaligned(sc_vtcm + ((size_t)r << 5)), v_tail_mask);
                            HVX_Vector a = hvx_accum_tail4_aligned(
                                v_zero, qv_vtcm + ((size_t)r << 2), ws, x_lo_v, x_hi_v, x_sum_v[0], x_sc_v[0], v_0f, v_zero
                            );
                            y_old[r] = hvx_reduce_qf32_scalar(a);
                        }
                        q4s_gemv_1024_vtcm(qs_vtcm, sc_vtcm, y_vtcm, rows, v_tail_mask);
                    } else {
                        run_q4_gemv_soa_2048(qs_vtcm, sc_vtcm, y_old, 0u, rows);
                        q4s_gemv_2048_vtcm(qs_vtcm, sc_vtcm, y_vtcm, rows);
                    }
                    g_q4_short_fast = 1u;

                    if (host_check_canary(y_vtcm_buf, rows, "q4s_vtcm") != 0) {
                        g_q4_short_fast = saved_fast;
                        return 5;
                    }
                    for (uint32_t r = 0; r < rows; r++) {
                        uint32_t b_old = y_old_buf[HOST_CANARY_FLOATS + r];
                        uint32_t b_new = y_vtcm_buf[HOST_CANARY_FLOATS + r];
                        if (b_old != b_new) {
                            fprintf(stderr, "Q4S VTCM BIT MISMATCH [%ux%u] mode=%u r=%u: old=0x%08x (%g) new=0x%08x (%g)\n",
                                rows, cols, mode, r, b_old, y_old[r], b_new, y_vtcm[r]);
                            g_q4_short_fast = saved_fast;
                            return 6;
                        }
                    }
                    total_cases++;
                }
            }

            free(y_old_buf); free(y_new_buf); free(y_vtcm_buf); free(y_cpu);
            free(qs_vtcm); free(sc_vtcm);
            host_free_guarded_blob(g_mat);
        }
        free(x);
    }

    const struct { uint32_t rows; uint32_t cols; } prod_shapes[] = {
        { 2048u, 512u },
        { 8192u, 256u },
        { 512u, 2048u },
        { 2048u, 1024u },
    };
    for (size_t si = 0; si < sizeof(prod_shapes) / sizeof(prod_shapes[0]); si++) {
        uint32_t rows = prod_shapes[si].rows;
        uint32_t cols = prod_shapes[si].cols;
        size_t q_bytes = (size_t)rows * (cols >> 1);
        size_t sc_bytes = (size_t)rows * ((cols >> 5) << 1);
        host_guard_buf_t g_mat = host_alloc_guarded_blob(q_bytes + sc_bytes);
        uint8_t *qs = g_mat.ptr;
        uint16_t *sc = (uint16_t *)(g_mat.ptr + q_bytes);
        float *x = (float *)xaligned_alloc(128, (size_t)cols * sizeof(float));
        host_fill_q4_matrix_mode(qs, sc, rows, cols, 0u, 777u + (uint32_t)si);
        host_fill_act_mode(x, cols, 0u, 888u + (uint32_t)si);
        host_quantize_act_q4_single(x, cols);

        uint32_t *y_old_buf = (uint32_t *)malloc((rows + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
        uint32_t *y_new_buf = (uint32_t *)malloc((rows + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
        float *y_cpu = (float *)malloc((size_t)rows * sizeof(float));
        host_fill_canary(y_old_buf, rows);
        host_fill_canary(y_new_buf, rows);
        float *y_old = (float *)(y_old_buf + HOST_CANARY_FLOATS);
        float *y_new = (float *)(y_new_buf + HOST_CANARY_FLOATS);

        uint32_t chunk = (rows + 3u) / 4u;
        for (uint32_t tid = 0u; tid < 4u; tid++) {
            uint32_t r0 = tid * chunk;
            uint32_t r1 = r0 + chunk;
            if (r0 >= rows) break;
            if (r1 > rows) r1 = rows;
            g_q4_short_fast = 0u;
            run_q4_gemv_range_core(qs, sc, y_old, rows, r0, r1, cols, sc_pad64);
            g_q4_short_fast = 1u;
            run_q4_gemv_range_core(qs, sc, y_new, rows, r0, r1, cols, sc_pad64);
        }
        if (host_check_canary(y_old_buf, rows, "q4s_prod_old") != 0 ||
            host_check_canary(y_new_buf, rows, "q4s_prod_new") != 0) {
            g_q4_short_fast = saved_fast;
            return 7;
        }
        for (uint32_t r = 0; r < rows; r++) {
            uint32_t b_old = y_old_buf[HOST_CANARY_FLOATS + r];
            uint32_t b_new = y_new_buf[HOST_CANARY_FLOATS + r];
            if (b_old != b_new) {
                fprintf(stderr, "Q4S PROD BIT MISMATCH [%ux%u] r=%u: old=0x%08x new=0x%08x\n",
                    rows, cols, r, b_old, b_new);
                g_q4_short_fast = saved_fast;
                return 8;
            }
        }
        cpu_q4_g32_gemv_ref(qs, sc, rows, cols, x, y_cpu);
        float max_d = 0.0f;
        for (uint32_t r = 0; r < rows; r++) {
            float d = fabsf(y_new[r] - y_cpu[r]);
            if (d > max_d) max_d = d;
        }
        if (max_d > worst_cpu_diff) worst_cpu_diff = max_d;
        if (max_d > 0.0006f) {
            fprintf(stderr, "Q4S PROD CPU TOL FAIL [%ux%u]: max_diff=%.6f > 0.0006\n", rows, cols, max_d);
            g_q4_short_fast = saved_fast;
            return 9;
        }
        total_cases++;
        free(y_old_buf); free(y_new_buf); free(y_cpu); free(x);
        host_free_guarded_blob(g_mat);
    }

    free(g_ctx.x_lo);
    free(g_ctx.x_hi);
    free(g_ctx.x_sc_hf);
    free(g_ctx.x_sum_x8);
    g_q4_short_fast = saved_fast;

    printf("Q4_SHORT_SELF_TEST PASS: %u cases (0-BIT EXACT vs legacy l2fetch & VTCM + PROT_NONE guards + canaries | worst_cpu_diff=%.6f)\n",
        total_cases, worst_cpu_diff);
    return 0;
}

static int run_q4_stripe_self_test(void) {
    uint32_t saved_fast = g_q4_short_fast;
    g_ctx.x_lo         = (int8_t *)xaligned_alloc(128, 16384u);
    g_ctx.x_hi         = (int8_t *)xaligned_alloc(128, 16384u);
    g_ctx.x_sc_hf      = (uint16_t *)xaligned_alloc(128, HOST_MAX_Q3_GROUPS * 2u);
    g_ctx.x_sum_x8     = (int32_t *)xaligned_alloc(128, HOST_MAX_Q3_GROUPS * 4u);
    g_ctx.xb_lohi_vtcm = (int8_t *)xaligned_alloc(128, (size_t)HOST_MAX_PREFILL_B * XB_LOHI_STRIDE_BYTES);

    uint64_t __attribute__((aligned(128))) sc_pad64[16];
    uint32_t total_checks = 0u;
    uint64_t total_values = 0ULL;

    {
        const uint32_t u_cols[] = { 256u, 512u, 1024u, 1536u, 2048u, 2560u, 4096u };
        for (size_t ci = 0; ci < sizeof(u_cols) / sizeof(u_cols[0]); ci++) {
            uint32_t cols = u_cols[ci];
            uint32_t rows = 5u;
            size_t q_stride = (size_t)(cols >> 1);
            size_t q_bytes = (size_t)rows * q_stride;
            uint8_t *src = (uint8_t *)xaligned_alloc(128, q_bytes);
            uint8_t *out_oop = (uint8_t *)xaligned_alloc(128, q_bytes);
            uint8_t *out_ip  = (uint8_t *)xaligned_alloc(128, q_bytes);
            for (size_t i = 0; i < q_bytes; i++) {
                src[i] = (uint8_t)(((i * 73u + ci * 19u + 7u) ^ (i >> 3)) & 0xFFu);
            }
            memcpy(out_ip, src, q_bytes);
            q4_stripe_rearrange_weights(out_oop, src, rows, cols);
            q4_stripe_rearrange_weights(out_ip, out_ip, rows, cols);
            if (memcmp(out_oop, out_ip, q_bytes) != 0) {
                fprintf(stderr, "Q4_STRIPE rearrange in-place != out-of-place for cols=%u\n", cols);
                return 1;
            }
            uint32_t n_hvx = cols >> 8;
            uint32_t n_blk32 = n_hvx >> 2;
            for (uint32_t r = 0u; r < rows; r++) {
                const uint32_t *su = (const uint32_t *)(src + (size_t)r * q_stride);
                const uint32_t *du = (const uint32_t *)(out_oop + (size_t)r * q_stride);
                for (uint32_t b = 0u; b < n_blk32; b++) {
                    for (uint32_t g = 0u; g < 32u; g++) {
                        for (uint32_t w = 0u; w < 4u; w++) {
                            if (du[b * 128u + w * 32u + g] != su[b * 128u + g * 4u + w]) {
                                fprintf(stderr, "Q4_STRIPE rearrange blk32 mismatch cols=%u r=%u b=%u g=%u w=%u\n", cols, r, b, g, w);
                                return 2;
                            }
                        }
                    }
                }
                if ((n_hvx & 2u) != 0u) {
                    size_t off_u = (size_t)n_blk32 * 128u;
                    for (uint32_t g = 0u; g < 16u; g++) {
                        for (uint32_t w = 0u; w < 4u; w++) {
                            if (du[off_u + w * 16u + g] != su[off_u + g * 4u + w]) {
                                fprintf(stderr, "Q4_STRIPE rearrange tail2 mismatch cols=%u r=%u g=%u w=%u\n", cols, r, g, w);
                                return 3;
                            }
                        }
                    }
                }
            }
            free(src); free(out_oop); free(out_ip);
        }
    }

    typedef struct {
        uint32_t rows;
        uint32_t cols;
        uint32_t n_modes;
        uint32_t test_4thr;
    } stripe_case_t;

    const stripe_case_t cases[] = {
        { 10240u, 2560u, 2u, 1u },
        {  6144u, 2048u, 2u, 1u },
        {     1u, 2560u, 4u, 1u },
        {     2u, 2560u, 4u, 1u },
        {     5u, 2560u, 4u, 1u },
        {    17u, 2560u, 4u, 1u },
        {    31u, 2560u, 4u, 1u },
        {    32u, 2560u, 4u, 1u },
        {    33u, 2560u, 4u, 1u },
        {    63u, 2560u, 4u, 1u },
        {    64u, 2560u, 4u, 1u },
        {    65u, 2560u, 4u, 1u },
        {    97u, 2560u, 4u, 1u },
        {     1u, 2048u, 4u, 1u },
        {     2u, 2048u, 4u, 1u },
        {    17u, 2048u, 4u, 1u },
        {    31u, 2048u, 4u, 1u },
        {    32u, 2048u, 4u, 1u },
        {    33u, 2048u, 4u, 1u },
        {    63u, 2048u, 4u, 1u },
        {    64u, 2048u, 4u, 1u },
        {    65u, 2048u, 4u, 1u },
        {    97u, 2048u, 4u, 1u },
        {     1u, 1536u, 4u, 1u },
        {    17u, 1536u, 4u, 1u },
        {    32u, 1536u, 4u, 1u },
        {    33u, 1536u, 4u, 1u },
        {    64u, 1536u, 4u, 1u },
        {    65u, 1536u, 4u, 1u },
        {    97u, 1536u, 4u, 1u },
        {    17u, 4096u, 2u, 1u },
        {    48u, 4096u, 2u, 1u },
        {    65u, 4096u, 2u, 1u },
        {    17u, 6144u, 2u, 1u },
        {    33u, 6144u, 2u, 1u },
        {    17u, 9216u, 2u, 1u },
        {    20u, 9216u, 2u, 1u },
        {    33u, 9216u, 2u, 1u },
        {    18u, 10240u, 2u, 1u },
        {    33u, 10240u, 2u, 1u },
        {    16u, 12288u, 2u, 1u },
        {    33u, 12288u, 2u, 1u },
        {    17u,  256u, 2u, 1u },
        {    33u,  512u, 2u, 1u },
        {    33u, 1024u, 2u, 1u },
    };

    const uint32_t max_b = 8u;
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        uint32_t rows = cases[ci].rows;
        uint32_t cols = cases[ci].cols;
        uint32_t n_modes = cases[ci].n_modes;
        size_t q_stride = (size_t)(cols >> 1);
        uint32_t n_groups = cols >> 5;
        size_t sc_row_bytes = (size_t)n_groups * 2u;
        size_t q_bytes = (size_t)rows * q_stride;
        size_t sc_bytes = (size_t)rows * sc_row_bytes;

        host_guard_buf_t g_qs_leg = host_alloc_guarded_blob(q_bytes);
        host_guard_buf_t g_sc     = host_alloc_guarded_blob(sc_bytes);
        host_guard_buf_t g_qs_str = host_alloc_guarded_blob(q_bytes);
        uint8_t  *qs_leg = g_qs_leg.ptr;
        uint16_t *sc_all = (uint16_t *)g_sc.ptr;
        uint8_t  *qs_str = g_qs_str.ptr;

        float *x_all = (float *)xaligned_alloc(128, (size_t)max_b * cols * sizeof(float));
        float *y_ref = (float *)malloc((size_t)max_b * rows * sizeof(float));
        uint32_t *y_out_buf = (uint32_t *)malloc(((size_t)max_b * rows + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));

        for (uint32_t mode = 0u; mode < n_modes; mode++) {
            uint32_t seed = 101u * (uint32_t)ci + 17u * mode + 3u;
            if (mode == 0u) {
                host_fill_q4_matrix_mode(qs_leg, sc_all, rows, cols, 0u, seed);
                for (uint32_t t = 0u; t < max_b; t++) {
                    host_fill_act_mode(x_all + (size_t)t * cols, cols, 0u, seed + 13u * t + 1u);
                }
            } else if (mode == 1u) {
                memset(qs_leg, 0x00, q_bytes);
                for (size_t i = 0; i < (size_t)rows * n_groups; i++) {
                    float s = ((i & 3u) == 0u) ? 0.0f : ((((i + seed) & 1u) ? 1.0f : -1.0f) * (0.01f * (float)((i % 7u) + 1u)));
                    sc_all[i] = f32_to_f16_bits(s);
                }
                for (uint32_t t = 0u; t < max_b; t++) {
                    for (uint32_t c = 0u; c < cols; c++) {
                        x_all[(size_t)t * cols + c] = 127.0f * (float)(t + 1u);
                    }
                }
            } else if (mode == 2u) {
                memset(qs_leg, 0xFF, q_bytes);
                for (size_t i = 0; i < (size_t)rows * n_groups; i++) {
                    float s = ((i % 5u) == 0u) ? 0.0f : (((i & 1u) ? -0.25f : 0.125f));
                    sc_all[i] = f32_to_f16_bits(s);
                }
                for (uint32_t t = 0u; t < max_b; t++) {
                    for (uint32_t c = 0u; c < cols; c++) {
                        x_all[(size_t)t * cols + c] = -127.0f * (float)(t + 1u);
                    }
                }
            } else {
                for (size_t i = 0; i < q_bytes; i++) {
                    qs_leg[i] = ((i ^ (i >> 4) ^ seed) & 1u) ? 0x0Fu : 0xF0u;
                }
                for (size_t i = 0; i < (size_t)rows * n_groups; i++) {
                    float s = ((i % 11u) == 0u) ? 0.0f : (((i & 2u) ? 0.5f : -0.375f));
                    sc_all[i] = f32_to_f16_bits(s);
                }
                for (uint32_t t = 0u; t < max_b; t++) {
                    for (uint32_t c = 0u; c < cols; c++) {
                        uint32_t g = c >> 5;
                        if (((g + t) % 7u) == 0u) {
                            x_all[(size_t)t * cols + c] = 0.0f;
                        } else {
                            x_all[(size_t)t * cols + c] = (((c + t) & 1u) ? 127.0f : -127.0f);
                        }
                    }
                }
            }

            q4_stripe_rearrange_weights(qs_str, qs_leg, rows, cols);

            memset(g_ctx.xb_lohi_vtcm, 0xA5, (size_t)max_b * XB_LOHI_STRIDE_BYTES);
            uint32_t pad_g = (n_groups + 63u) & ~63u;
            for (uint32_t t = 0u; t < max_b; t++) {
                host_quantize_act_q4_single(x_all + (size_t)t * cols, cols);
                g_q4_short_fast = 0u;
                run_q4_gemv_range_core(qs_leg, sc_all, y_ref + (size_t)t * rows, rows, 0u, rows, cols, sc_pad64);
                memcpy(g_xb_sc[t], g_ctx.x_sc_hf, (size_t)pad_g * sizeof(uint16_t));
                memcpy(g_xb_sum[t], g_ctx.x_sum_x8, (size_t)pad_g * sizeof(int32_t));
                HVX_Vector *vout = (HVX_Vector *)(g_ctx.xb_lohi_vtcm + (size_t)t * XB_LOHI_STRIDE_BYTES);
                q4st_transpose_token_from_lohi(vout, (const HVX_Vector *)g_ctx.x_lo, (const HVX_Vector *)g_ctx.x_hi, cols);
            }

            const uint32_t q4_batches[] = { 1u, 2u, 3u, 4u, 5u, 8u };
            for (size_t bi = 0; bi < sizeof(q4_batches) / sizeof(q4_batches[0]); bi++) {
                uint32_t batch = q4_batches[bi];
                if (batch > 4u && (rows > 65u || (cols != 2560u && cols != 2048u && cols != 1536u && cols != 4096u && cols != 9216u))) {
                    continue;
                }
                size_t n_out = (size_t)batch * rows;
                host_fill_canary(y_out_buf, n_out);
                float *y_out = (float *)(y_out_buf + HOST_CANARY_FLOATS);
                run_q4_stripe_gemm_batch_range_core(
                    qs_str, sc_all,
                    (const uint8_t *)g_ctx.xb_lohi_vtcm, XB_LOHI_STRIDE_BYTES,
                    g_xb_sc, g_xb_sum,
                    y_out, rows, 0u, rows, cols, batch, &g_host_q4st_scratch
                );
                char lbl[128];
                snprintf(lbl, sizeof(lbl), "Q4_STRIPE_FULL [%ux%u] m=%u B=%u", rows, cols, mode, batch);
                if (host_check_canary(y_out_buf, n_out, lbl) != 0) {
                    g_q4_short_fast = saved_fast;
                    return 10;
                }
                for (size_t i = 0; i < n_out; i++) {
                    uint32_t b_ref, b_got;
                    memcpy(&b_ref, &y_ref[i], 4u);
                    memcpy(&b_got, &y_out[i], 4u);
                    if (b_ref != b_got) {
                        fprintf(stderr, "%s BIT MISMATCH idx=%zu (t=%zu r=%zu): ref=%.8g (0x%08x) got=%.8g (0x%08x)\n",
                            lbl, i, i / rows, i % rows, y_ref[i], b_ref, y_out[i], b_got);
                        g_q4_short_fast = saved_fast;
                        return 11;
                    }
                }
                total_checks++;
                total_values += (uint64_t)n_out;

                if (cases[ci].test_4thr) {
                    host_fill_canary(y_out_buf, n_out);
                    uint32_t nt = 4u;
                    uint32_t chunk = (rows + nt - 1u) / nt;
                    for (uint32_t tid = 0u; tid < nt; tid++) {
                        uint32_t r0 = tid * chunk;
                        uint32_t r1 = r0 + chunk;
                        if (r0 >= rows) continue;
                        if (r1 > rows) r1 = rows;
                        if ((mode & 1u) == 0u) {
                            run_q4_stripe_gemm_batch_range_core(
                                qs_str, sc_all,
                                (const uint8_t *)g_ctx.xb_lohi_vtcm, XB_LOHI_STRIDE_BYTES,
                                g_xb_sc, g_xb_sum,
                                y_out, rows, r0, r1, cols, batch, &g_host_q4st_scratch
                            );
                        } else {
                            uint32_t r_cur = r0;
                            while (r_cur < r1) {
                                uint32_t take = (r1 - r_cur) < 64u ? (r1 - r_cur) : 64u;
                                host_guard_buf_t g_tq = host_alloc_guarded_blob((size_t)take * q_stride);
                                host_guard_buf_t g_ts = host_alloc_guarded_blob((size_t)take * sc_row_bytes);
                                memcpy(g_tq.ptr, qs_str + (size_t)r_cur * q_stride, (size_t)take * q_stride);
                                memcpy(g_ts.ptr, sc_all + (size_t)r_cur * n_groups, (size_t)take * sc_row_bytes);
                                run_q4_stripe_gemm_batch_range_core(
                                    g_tq.ptr, (const uint16_t *)g_ts.ptr,
                                    (const uint8_t *)g_ctx.xb_lohi_vtcm, XB_LOHI_STRIDE_BYTES,
                                    g_xb_sc, g_xb_sum,
                                    y_out + r_cur, rows, 0u, take, cols, batch, &g_host_q4st_scratch
                                );
                                host_free_guarded_blob(g_tq);
                                host_free_guarded_blob(g_ts);
                                r_cur += take;
                            }
                        }
                    }
                    snprintf(lbl, sizeof(lbl), "Q4_STRIPE_4THR [%ux%u] m=%u B=%u", rows, cols, mode, batch);
                    if (host_check_canary(y_out_buf, n_out, lbl) != 0) {
                        g_q4_short_fast = saved_fast;
                        return 12;
                    }
                    for (size_t i = 0; i < n_out; i++) {
                        uint32_t b_ref, b_got;
                        memcpy(&b_ref, &y_ref[i], 4u);
                        memcpy(&b_got, &y_out[i], 4u);
                        if (b_ref != b_got) {
                            fprintf(stderr, "%s BIT MISMATCH idx=%zu (t=%zu r=%zu): ref=%.8g (0x%08x) got=%.8g (0x%08x)\n",
                                lbl, i, i / rows, i % rows, y_ref[i], b_ref, y_out[i], b_got);
                            g_q4_short_fast = saved_fast;
                            return 13;
                        }
                    }
                    total_checks++;
                    total_values += (uint64_t)n_out;
                }
            }

            size_t used_act_bytes = (size_t)(cols >> 8) * 256u;
            for (uint32_t t = 0u; t < max_b; t++) {
                const uint8_t *tok_buf = (const uint8_t *)(g_ctx.xb_lohi_vtcm + (size_t)t * XB_LOHI_STRIDE_BYTES);
                for (size_t b = used_act_bytes; b < XB_LOHI_STRIDE_BYTES; b++) {
                    if (tok_buf[b] != 0xA5u) {
                        fprintf(stderr, "Q4_STRIPE ACT CANARY CORRUPT [%ux%u] t=%u byte=%zu: 0x%02x\n",
                            rows, cols, t, b, tok_buf[b]);
                        g_q4_short_fast = saved_fast;
                        return 14;
                    }
                }
            }
        }

        host_free_guarded_blob(g_qs_leg);
        host_free_guarded_blob(g_sc);
        host_free_guarded_blob(g_qs_str);
        free(x_all);
        free(y_ref);
        free(y_out_buf);
    }

    g_q4_short_fast = saved_fast;
    free(g_ctx.x_lo);
    free(g_ctx.x_hi);
    free(g_ctx.x_sc_hf);
    free(g_ctx.x_sum_x8);
    free(g_ctx.xb_lohi_vtcm);
    printf("PASS: q4_stripe_hvx self-test (%u checks, %llu outputs verified, 0 differing bits, PROT_NONE & canaries clean)\n",
        total_checks, (unsigned long long)total_values);
    return 0;
}

static uint64_t q3st_rng_next(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static int run_q3_stripe_self_test(void) {
    uint64_t rng = 0x51a3f29c84d7e013ULL;
    uint32_t total_checks = 0u;
    uint64_t total_values = 0u;

    {
        const uint32_t test_cols[] = { 512u, 1024u, 1536u, 2048u, 2560u, 4096u, 6144u, 9216u, 10240u };
        for (size_t ci = 0; ci < sizeof(test_cols) / sizeof(test_cols[0]); ci++) {
            uint32_t cols = test_cols[ci];
            uint32_t rows = 5u;
            size_t lo_s = (size_t)(cols >> 2), hi_s = (size_t)(cols >> 3);
            uint8_t *src_lo = (uint8_t *)xaligned_alloc(128, rows * lo_s);
            uint8_t *src_hi = (uint8_t *)xaligned_alloc(128, rows * hi_s);
            uint8_t *oop_lo = (uint8_t *)xaligned_alloc(128, rows * lo_s);
            uint8_t *oop_hi = (uint8_t *)xaligned_alloc(128, rows * hi_s);
            uint8_t *ip_lo  = (uint8_t *)xaligned_alloc(128, rows * lo_s);
            uint8_t *ip_hi  = (uint8_t *)xaligned_alloc(128, rows * hi_s);
            for (size_t i = 0; i < rows * lo_s; i++) src_lo[i] = (uint8_t)q3st_rng_next(&rng);
            for (size_t i = 0; i < rows * hi_s; i++) src_hi[i] = (uint8_t)q3st_rng_next(&rng);
            memcpy(ip_lo, src_lo, rows * lo_s);
            memcpy(ip_hi, src_hi, rows * hi_s);
            q3_stripe_rearrange_weights(oop_lo, oop_hi, src_lo, src_hi, rows, cols);
            q3_stripe_rearrange_weights(ip_lo, ip_hi, ip_lo, ip_hi, rows, cols);
            if (memcmp(oop_lo, ip_lo, rows * lo_s) != 0 || memcmp(oop_hi, ip_hi, rows * hi_s) != 0) {
                fprintf(stderr, "Q3_STRIPE REARRANGE IN-PLACE MISMATCH cols=%u\n", cols);
                return 1;
            }
            uint32_t n_g16 = cols >> 9, n_blk32 = n_g16 >> 1;
            for (uint32_t r = 0u; r < rows; r++) {
                const uint32_t *sl = (const uint32_t *)(src_lo + r * lo_s);
                const uint32_t *dl = (const uint32_t *)(oop_lo + r * lo_s);
                const uint16_t *sh = (const uint16_t *)(src_hi + r * hi_s);
                const uint16_t *dh = (const uint16_t *)(oop_hi + r * hi_s);
                for (uint32_t b = 0u; b < n_blk32; b++) {
                    for (uint32_t g = 0u; g < 32u; g++) {
                        for (uint32_t w = 0u; w < 2u; w++) {
                            if (dl[b * 64u + w * 32u + g] != sl[b * 64u + g * 2u + w]
                                || dh[b * 64u + w * 32u + g] != sh[b * 64u + g * 2u + w]) {
                                fprintf(stderr, "Q3_STRIPE LAYOUT MISMATCH cols=%u r=%u b=%u g=%u w=%u\n", cols, r, b, g, w);
                                return 2;
                            }
                        }
                    }
                }
                if (n_g16 & 1u) {
                    for (uint32_t g = 0u; g < 16u; g++) {
                        for (uint32_t w = 0u; w < 2u; w++) {
                            if (dl[n_blk32 * 64u + w * 16u + g] != sl[n_blk32 * 64u + g * 2u + w]
                                || dh[n_blk32 * 64u + w * 16u + g] != sh[n_blk32 * 64u + g * 2u + w]) {
                                fprintf(stderr, "Q3_STRIPE TAIL16 MISMATCH cols=%u r=%u g=%u w=%u\n", cols, r, g, w);
                                return 3;
                            }
                        }
                    }
                }
            }
            free(src_lo); free(src_hi); free(oop_lo); free(oop_hi); free(ip_lo); free(ip_hi);
            total_checks++;
        }
    }

    for (int q = 0; q < 4; q++) g_ctx.x_q3[q] = (int8_t *)xaligned_alloc(128, 32u * 128u);
    g_ctx.x_q3_sc_hf  = (uint16_t *)xaligned_alloc(128, HOST_MAX_Q3_GROUPS * sizeof(uint16_t));
    g_ctx.x_q3_sum_x7 = (int32_t *)xaligned_alloc(128, HOST_MAX_Q3_GROUPS * sizeof(int32_t));
    g_ctx.xb_q3_vtcm  = (int8_t *)xaligned_alloc(128, (size_t)HOST_MAX_PREFILL_B * XB_Q3_STRIDE_BYTES);
    uint8_t *xb_st_vtcm = (uint8_t *)xaligned_alloc(128, (size_t)HOST_MAX_PREFILL_B * XB_Q3_STRIDE_BYTES);
    uint64_t pad64[16] __attribute__((aligned(128)));

    typedef struct { uint32_t rows, cols; } q3st_shape_t;
    const q3st_shape_t shapes[] = {
        {   1u, 2560u }, {  17u, 2560u }, {  32u, 2560u }, {  33u, 2560u }, {  64u, 2560u }, {  65u, 2560u }, {  97u, 2560u }, { 128u, 2560u },
        {   1u, 2048u }, {  17u, 2048u }, {  32u, 2048u }, {  33u, 2048u }, {  64u, 2048u }, {  65u, 2048u }, {  97u, 2048u }, { 128u, 2048u },
        {   1u, 1536u }, {  17u, 1536u }, {  32u, 1536u }, {  33u, 1536u }, {  64u, 1536u }, {  65u, 1536u }, {  97u, 1536u }, { 128u, 1536u },
        {  17u,  512u }, {  65u,  512u },
        {  17u, 1024u }, {  65u, 1024u },
        {  17u, 3072u }, {  48u, 4096u }, {  65u, 4096u },
        {  33u, 6144u }, {  40u, 6144u },
        {  17u, 9216u }, {  28u, 9216u }, {  33u, 9216u },
        {  24u, 10240u }, {  33u, 10240u },
        {  20u, 12288u }, {  33u, 12288u },
    };
    const uint32_t batches[] = { 1u, 2u, 3u, 4u, 5u, 7u, 8u };

    for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); si++) {
        uint32_t rows = shapes[si].rows;
        uint32_t cols = shapes[si].cols;
        uint32_t lo_s = cols >> 2, hi_s = cols >> 3, n_g = cols >> 5;
        size_t lo_bytes = (size_t)rows * lo_s;
        size_t hi_bytes = (size_t)rows * hi_s;
        size_t sc_bytes = (size_t)rows * n_g * sizeof(uint16_t);

        host_guard_buf_t g_lo_leg = host_alloc_guarded_blob(lo_bytes);
        host_guard_buf_t g_hi_leg = host_alloc_guarded_blob(hi_bytes);
        host_guard_buf_t g_sc     = host_alloc_guarded_blob(sc_bytes);
        host_guard_buf_t g_lo_str = host_alloc_guarded_blob(lo_bytes);
        host_guard_buf_t g_hi_str = host_alloc_guarded_blob(hi_bytes);

        uint8_t  *lo_leg = g_lo_leg.ptr;
        uint8_t  *hi_leg = g_hi_leg.ptr;
        uint16_t *sc_w   = (uint16_t *)g_sc.ptr;
        uint8_t  *lo_str = g_lo_str.ptr;
        uint8_t  *hi_str = g_hi_str.ptr;

        uint32_t max_b = 8u;
        float *x_all = (float *)xaligned_alloc(128, (size_t)max_b * cols * sizeof(float));
        float *y_ref = (float *)xaligned_alloc(128, (size_t)max_b * rows * sizeof(float));
        size_t n_out_max = (size_t)max_b * rows;
        uint32_t *y_out_buf = (uint32_t *)xaligned_alloc(128, (n_out_max + 64u) * sizeof(uint32_t));
        float *y_out = (float *)(y_out_buf + 32u);

        uint32_t n_patterns = (rows <= 65u && (cols == 2560u || cols == 2048u || cols == 1536u)) ? 2u : 1u;
        for (uint32_t pat = 0u; pat < n_patterns; pat++) {
            if (pat == 0u) {
                for (size_t i = 0; i < lo_bytes; i++) lo_leg[i] = (uint8_t)q3st_rng_next(&rng);
                for (size_t i = 0; i < hi_bytes; i++) hi_leg[i] = (uint8_t)q3st_rng_next(&rng);
                for (size_t i = 0; i < (size_t)rows * n_g; i++) {
                    float s = (((float)(q3st_rng_next(&rng) % 2001u) / 1000.0f) - 1.0f) * 0.25f;
                    sc_w[i] = f32_to_f16_bits(s);
                }
                for (size_t i = 0; i < (size_t)max_b * cols; i++) {
                    x_all[i] = (((float)(q3st_rng_next(&rng) % 4001u) / 2000.0f) - 1.0f) * 3.5f;
                }
            } else {
                for (size_t i = 0; i < lo_bytes; i++) lo_leg[i] = (i & 1u) ? 0xFFu : 0x00u;
                for (size_t i = 0; i < hi_bytes; i++) hi_leg[i] = (i & 2u) ? 0xFFu : 0x00u;
                for (size_t i = 0; i < (size_t)rows * n_g; i++) {
                    sc_w[i] = ((i % 7u) == 0u) ? 0u : f32_to_f16_bits(((i & 1u) ? -1.5f : 1.5f));
                }
                for (size_t i = 0; i < (size_t)max_b * cols; i++) {
                    x_all[i] = ((i % 11u) == 0u) ? 0.0f : ((i & 1u) ? 127.0f : -127.0f);
                }
            }

            q3_stripe_rearrange_weights(lo_str, hi_str, lo_leg, hi_leg, rows, cols);

            for (uint32_t t = 0u; t < max_b; t++) {
                host_quantize_act_q3_single(x_all + (size_t)t * cols, cols);
                host_run_q3_gemv_ddr(lo_leg, hi_leg, sc_w, y_ref + (size_t)t * rows, rows, cols, pad64);
            }

            memset(g_ctx.xb_q3_vtcm, 0xA5, (size_t)max_b * XB_Q3_STRIDE_BYTES);
            memset(xb_st_vtcm,       0xA5, (size_t)max_b * XB_Q3_STRIDE_BYTES);
            host_quantize_act_q3_batch(x_all, max_b, cols);
            for (uint32_t t = 0u; t < max_b; t++) {
                q3st_transpose_token_from_q3(
                    (const uint8_t *)(g_ctx.xb_q3_vtcm + (size_t)t * XB_Q3_STRIDE_BYTES),
                    xb_st_vtcm + (size_t)t * XB_Q3_STRIDE_BYTES,
                    cols
                );
            }
            {
                uint8_t *ip_chk = (uint8_t *)xaligned_alloc(128, XB_Q3_STRIDE_BYTES);
                memcpy(ip_chk, g_ctx.xb_q3_vtcm, XB_Q3_STRIDE_BYTES);
                q3st_transpose_token_from_q3(ip_chk, ip_chk, cols);
                size_t used_b = (size_t)(cols >> 9) * 512u;
                if (memcmp(ip_chk, xb_st_vtcm, used_b) != 0) {
                    fprintf(stderr, "Q3_STRIPE ACT IN-PLACE TRANSPOSE MISMATCH cols=%u\n", cols);
                    return 4;
                }
                free(ip_chk);
            }

            for (size_t bi = 0; bi < sizeof(batches) / sizeof(batches[0]); bi++) {
                uint32_t batch = batches[bi];
                if (cols >= 4096u && batch > 4u) continue;
                size_t n_out = (size_t)batch * rows;

                for (uint32_t mode = 0u; mode < 3u; mode++) {
                    for (uint32_t c = 0u; c < 32u; c++) {
                        y_out_buf[c] = 0xDEADBEEFu;
                        y_out_buf[32u + n_out + c] = 0xDEADBEEFu;
                    }
                    memset(y_out, 0xCC, n_out * sizeof(float));

                    if (mode == 0u) {
                        run_q3_stripe_gemm_batch_range_core(
                            lo_str, hi_str, sc_w, xb_st_vtcm, XB_Q3_STRIDE_BYTES,
                            g_xb_q3_sc, g_xb_q3_sum_x7, &g_host_q3st_scratch,
                            y_out, rows, 0u, rows, cols, batch
                        );
                    } else if (mode == 1u) {
                        uint32_t chunk = (rows + 3u) / 4u;
                        for (uint32_t tid = 0u; tid < 4u; tid++) {
                            uint32_t r0 = tid * chunk;
                            uint32_t r1 = r0 + chunk;
                            if (r0 >= rows) continue;
                            if (r1 > rows) r1 = rows;
                            run_q3_stripe_gemm_batch_range_core(
                                lo_str, hi_str, sc_w, xb_st_vtcm, XB_Q3_STRIDE_BYTES,
                                g_xb_q3_sc, g_xb_q3_sum_x7, &g_host_q3st_scratch,
                                y_out, rows, r0, r1, cols, batch
                            );
                        }
                    } else {
                        uint32_t tile = 64u;
                        uint8_t  *t_lo = (uint8_t *)xaligned_alloc(128, (size_t)tile * lo_s);
                        uint8_t  *t_hi = (uint8_t *)xaligned_alloc(128, (size_t)tile * hi_s);
                        uint16_t *t_sc = (uint16_t *)xaligned_alloc(128, (size_t)tile * n_g * sizeof(uint16_t));
                        for (uint32_t r = 0u; r < rows; r += tile) {
                            uint32_t take = (rows - r) < tile ? (rows - r) : tile;
                            memcpy(t_lo, lo_str + (size_t)r * lo_s, (size_t)take * lo_s);
                            memcpy(t_hi, hi_str + (size_t)r * hi_s, (size_t)take * hi_s);
                            memcpy(t_sc, sc_w   + (size_t)r * n_g,  (size_t)take * n_g * sizeof(uint16_t));
                            run_q3_stripe_gemm_batch_range_core(
                                t_lo, t_hi, t_sc, xb_st_vtcm, XB_Q3_STRIDE_BYTES,
                                g_xb_q3_sc, g_xb_q3_sum_x7, &g_host_q3st_scratch,
                                y_out + r, rows, 0u, take, cols, batch
                            );
                        }
                        free(t_lo); free(t_hi); free(t_sc);
                    }

                    for (uint32_t c = 0u; c < 32u; c++) {
                        if (y_out_buf[c] != 0xDEADBEEFu || y_out_buf[32u + n_out + c] != 0xDEADBEEFu) {
                            fprintf(stderr, "Q3_STRIPE OUT CANARY CORRUPT [%ux%u] B=%u mode=%u pat=%u\n",
                                rows, cols, batch, mode, pat);
                            return 10;
                        }
                    }

                    for (uint32_t t = 0u; t < batch; t++) {
                        for (uint32_t r = 0u; r < rows; r++) {
                            uint32_t b_ref, b_got;
                            memcpy(&b_ref, &y_ref[(size_t)t * rows + r], 4);
                            memcpy(&b_got, &y_out[(size_t)t * rows + r], 4);
                            if (b_ref != b_got) {
                                fprintf(stderr,
                                    "Q3_STRIPE BIT MISMATCH [%ux%u] B=%u mode=%u pat=%u tok=%u row=%u: ref=%.8f (0x%08x) got=%.8f (0x%08x)\n",
                                    rows, cols, batch, mode, pat, t, r,
                                    y_ref[(size_t)t * rows + r], b_ref, y_out[(size_t)t * rows + r], b_got);
                                return 11;
                            }
                        }
                    }
                    total_checks++;
                    total_values += (uint64_t)n_out;
                }
            }

            size_t used_act_bytes = (size_t)(cols >> 9) * 512u;
            for (uint32_t t = 0u; t < max_b; t++) {
                const uint8_t *tok_buf = xb_st_vtcm + (size_t)t * XB_Q3_STRIDE_BYTES;
                for (size_t b = used_act_bytes; b < XB_Q3_STRIDE_BYTES; b++) {
                    if (tok_buf[b] != 0xA5u) {
                        fprintf(stderr, "Q3_STRIPE ACT CANARY CORRUPT [%ux%u] t=%u byte=%zu: 0x%02x\n",
                            rows, cols, t, b, tok_buf[b]);
                        return 12;
                    }
                }
            }
        }

        host_free_guarded_blob(g_lo_leg);
        host_free_guarded_blob(g_hi_leg);
        host_free_guarded_blob(g_sc);
        host_free_guarded_blob(g_lo_str);
        host_free_guarded_blob(g_hi_str);
        free(x_all);
        free(y_ref);
        free(y_out_buf);
    }

    for (int q = 0; q < 4; q++) free(g_ctx.x_q3[q]);
    free(g_ctx.x_q3_sc_hf);
    free(g_ctx.x_q3_sum_x7);
    free(g_ctx.xb_q3_vtcm);
    free(xb_st_vtcm);
    printf("PASS: q3_stripe_hvx self-test (%u checks, %llu outputs verified, 0 differing bits, PROT_NONE & canaries clean)\n",
        total_checks, (unsigned long long)total_values);
    return 0;
}

