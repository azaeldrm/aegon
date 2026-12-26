static void host_fill_q3_matrix_mode(
    uint8_t *lo2, uint8_t *hi1, uint16_t *sc,
    uint32_t rows, uint32_t cols, uint32_t mode, uint32_t seed
) {
    uint32_t lo2_stride = cols >> 2;
    uint32_t hi1_stride = cols >> 3;
    uint32_t n_groups = cols >> 5;
    size_t lo2_bytes = (size_t)rows * lo2_stride;
    size_t hi1_bytes = (size_t)rows * hi1_stride;
    size_t n_sc = (size_t)rows * n_groups;
    uint32_t st = 0x517CC1B7u ^ (rows * 2654435761u) ^ (cols * 40503u) ^ (seed * 2246822519u);

    if (mode == 1u) {
        memset(lo2, 0, lo2_bytes);
        memset(hi1, 0, hi1_bytes);
        memset(sc, 0, n_sc * 2u);
        return;
    }
    if (mode == 2u) {
        static const uint8_t qpat[4] = { 0x00u, 0xFFu, 0x55u, 0xAAu };
        static const uint16_t spat[8] = {
            0x4C00u, 0xCC00u, 0x0001u, 0x8001u,
            0x8000u, 0x0000u, 0x3C00u, 0xBC00u
        };
        for (size_t i = 0; i < lo2_bytes; i++) { st = st * 1664525u + 1013904223u; lo2[i] = qpat[(st >> 24) & 3u]; }
        for (size_t i = 0; i < hi1_bytes; i++) { st = st * 1664525u + 1013904223u; hi1[i] = qpat[(st >> 24) & 3u]; }
        for (size_t i = 0; i < n_sc; i++)      { st = st * 1664525u + 1013904223u; sc[i] = spat[(st >> 24) & 7u]; }
        return;
    }
    if (mode == 3u) {
        for (uint32_t r = 0; r < rows; r++) {
            uint8_t *lr = lo2 + (size_t)r * lo2_stride;
            uint8_t *hr = hi1 + (size_t)r * hi1_stride;
            uint16_t *sr = sc + (size_t)r * n_groups;
            for (uint32_t g = 0; g < n_groups; g++) {
                st = st * 1664525u + 1013904223u;
                uint8_t lb = (uint8_t)((g & 1u) ? 0xFFu : 0x00u);
                uint8_t hb = (uint8_t)((g & 1u) ? 0xFFu : 0x00u);
                if ((r & 1u) != 0u) { lb ^= 0xFFu; hb ^= 0xFFu; }
                memset(lr + (size_t)g * 8u, lb, 8u);
                memset(hr + (size_t)g * 4u, hb, 4u);
                float mag = 0.01f + (float)((st >> 16) & 63u) * 0.004f;
                sr[g] = f32_to_f16_bits(((g & 1u) == 0u) ? mag : -mag);
            }
        }
        return;
    }
    for (size_t i = 0; i < lo2_bytes; i++) { st = st * 1664525u + 1013904223u; lo2[i] = (uint8_t)(st >> 24); }
    for (size_t i = 0; i < hi1_bytes; i++) { st = st * 1664525u + 1013904223u; hi1[i] = (uint8_t)(st >> 24); }
    for (size_t i = 0; i < n_sc; i++) {
        st = st * 1664525u + 1013904223u;
        float sign = ((st >> 31) & 1u) ? -1.0f : 1.0f;
        float mag = 0.002f + (float)((st >> 16) & 255u) * (0.012f / 255.0f);
        sc[i] = f32_to_f16_bits(sign * mag);
    }
}

static void cpu_q3_g32_gemv_had_ref(
    const uint8_t *lo2_all, const uint8_t *hi1_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t had_log2, const float *x_in, float *out
) {
    float *x = (float *)malloc((size_t)cols * sizeof(float));
    memcpy(x, x_in, (size_t)cols * sizeof(float));
    host_scalar_fwht_inplace(x, cols, had_log2);
    cpu_q3_g32_gemv_ref(lo2_all, hi1_all, sc_all, rows, cols, x, out);
    free(x);
}

static void host_safe_q3g32_gemv_ref(
    const uint8_t *lo2, const uint8_t *hi1, const uint16_t *sc,
    uint32_t rows, uint32_t cols, const q2e_act_g32_t *act, float *dst, uint64_t *pad64
) {
    uint32_t q_stride = cols >> 2;
    uint32_t h_stride = cols >> 3;
    uint32_t n_groups = cols >> 5;
    uint32_t n_hvx = cols >> 9;
    for (uint32_t r = 0; r < rows; r++) {
        dst[r] = q3e_q3g32_dot_row_safe_raw(
            (const HVX_Vector *)(lo2 + (size_t)r * q_stride),
            hi1 + (size_t)r * h_stride,
            sc + (size_t)r * n_groups,
            n_hvx, act, pad64
        );
    }
}

static void host_safe_q3g32_expert_ref(
    const uint8_t *gate_lo2, const uint8_t *gate_hi1, const uint16_t *gate_sc,
    const uint8_t *up_lo2,   const uint8_t *up_hi1,   const uint16_t *up_sc,
    const uint8_t *down_lo2, const uint8_t *down_hi1, const uint16_t *down_sc,
    uint32_t hs, uint32_t inter, uint32_t exps_had_log2,
    const q2e_act_g32_t *g_act,
    float *gate_buf, float *up_buf, float *exp_dst, uint64_t *pad64
) {
    host_safe_q3g32_gemv_ref(gate_lo2, gate_hi1, gate_sc, inter, hs, g_act, gate_buf, pad64);
    host_safe_q3g32_gemv_ref(up_lo2, up_hi1, up_sc, inter, hs, g_act, up_buf, pad64);
    int8_t in_q0[256] __attribute__((aligned(128)));
    int8_t in_q1[256] __attribute__((aligned(128)));
    int8_t in_q2[256] __attribute__((aligned(128)));
    int8_t in_q3[256] __attribute__((aligned(128)));
    uint16_t in_sc[64] __attribute__((aligned(128)));
    int32_t in_sum[64] __attribute__((aligned(128)));
    hvx_quantize_act_q3g32_range(
        gate_buf, up_buf, 1u, exps_had_log2, 0u, inter >> 9,
        (HVX_Vector *)in_q0, (HVX_Vector *)in_q1, (HVX_Vector *)in_q2, (HVX_Vector *)in_q3,
        in_sc, in_sum
    );
    hvx_quantize_act_q3g32_pad_tail(inter, in_sc, in_sum);
    q2e_act_g32_t d_act = {
        (const HVX_Vector *)in_q0, (const HVX_Vector *)in_q1,
        (const HVX_Vector *)in_q2, (const HVX_Vector *)in_q3,
        (const HVX_Vector *)in_sc, (const HVX_Vector *)in_sum
    };
    host_safe_q3g32_gemv_ref(down_lo2, down_hi1, down_sc, hs, inter, &d_act, exp_dst, pad64);
}

static void cpu_q3_g32_expert_ref(
    const uint8_t *gate_lo2, const uint8_t *gate_hi1, const uint16_t *gate_sc,
    const uint8_t *up_lo2,   const uint8_t *up_hi1,   const uint16_t *up_sc,
    const uint8_t *down_lo2, const uint8_t *down_hi1, const uint16_t *down_sc,
    uint32_t hs, uint32_t inter, uint32_t had_log2,
    const float *x, float *exp_dst
) {
    float *cg = (float *)malloc((size_t)inter * sizeof(float));
    float *cu = (float *)malloc((size_t)inter * sizeof(float));
    cpu_q3_g32_gemv_had_ref(gate_lo2, gate_hi1, gate_sc, inter, hs, had_log2, x, cg);
    cpu_q3_g32_gemv_had_ref(up_lo2,   up_hi1,   up_sc,   inter, hs, had_log2, x, cu);
    for (uint32_t i = 0; i < inter; i++) {
        cg[i] = (cg[i] / (1.0f + expf(-cg[i]))) * cu[i];
    }
    cpu_q3_g32_gemv_had_ref(down_lo2, down_hi1, down_sc, hs, inter, had_log2, cg, exp_dst);
    free(cg);
    free(cu);
}

static int run_q3_experts_self_test(void) {
    uint64_t __attribute__((aligned(128))) pad64[16];
    uint32_t total_cases = 0u;
    float worst_gemv_cpu = 0.0f;
    float worst_exp_cpu = 0.0f;
    float worst_moe_cpu = 0.0f;
    float worst_mixed_cpu = 0.0f;

    const uint32_t gemv_cols[] = { 512u, 1024u, 1536u, 2048u, 2560u };
    const uint32_t gemv_rows[] = { 1u, 3u, 4u, 7u, 8u, 9u, 31u, 32u, 33u, 35u, 39u, 64u, 65u };
    for (size_t ci = 0; ci < sizeof(gemv_cols) / sizeof(gemv_cols[0]); ci++) {
        uint32_t cols = gemv_cols[ci];
        uint32_t n_hvx = cols >> 9;
        uint32_t n_g32 = cols >> 5;
        uint32_t pad_g = (n_g32 + 63u) & ~63u;

        float *x = (float *)xaligned_alloc(128, (size_t)cols * sizeof(float));
        int8_t *xq0 = (int8_t *)xaligned_alloc(128, (size_t)n_hvx * 128u);
        int8_t *xq1 = (int8_t *)xaligned_alloc(128, (size_t)n_hvx * 128u);
        int8_t *xq2 = (int8_t *)xaligned_alloc(128, (size_t)n_hvx * 128u);
        int8_t *xq3 = (int8_t *)xaligned_alloc(128, (size_t)n_hvx * 128u);
        uint16_t *xsc = (uint16_t *)xaligned_alloc(128, (size_t)pad_g * 2u);
        int32_t *xsum = (int32_t *)xaligned_alloc(128, (size_t)pad_g * 4u);

        for (size_t ri = 0; ri < sizeof(gemv_rows) / sizeof(gemv_rows[0]); ri++) {
            uint32_t rows = gemv_rows[ri];
            uint32_t hi1_off, sc_off, total_bytes;
            aegon_q3g32_mat_layout(rows, cols, &hi1_off, &sc_off, &total_bytes);
            (void)total_bytes;
            size_t exact_mat_bytes = (size_t)sc_off + (size_t)rows * ((cols >> 5) << 1);

            host_guard_buf_t g_mat = host_alloc_guarded_blob(exact_mat_bytes);
            uint8_t *lo2 = g_mat.ptr;
            uint8_t *hi1 = g_mat.ptr + hi1_off;
            uint16_t *sc = (uint16_t *)(g_mat.ptr + sc_off);

            uint32_t *y_new_buf = (uint32_t *)malloc((rows + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
            float *y_ref = (float *)malloc((size_t)rows * sizeof(float));
            float *y_cpu = (float *)malloc((size_t)rows * sizeof(float));

            uint32_t n_modes = (rows == 32u || rows == 35u || rows == 64u) ? 4u : 2u;
            for (uint32_t mode = 0u; mode < n_modes; mode++) {
                uint32_t seed = 313u + 17u * (uint32_t)ci + 7u * (uint32_t)ri + mode;
                host_fill_q3_matrix_mode(lo2, hi1, sc, rows, cols, mode, seed);
                host_fill_act_mode(x, cols, mode, seed + 3u);
                host_fill_canary(y_new_buf, rows);
                float *y_new = (float *)(y_new_buf + HOST_CANARY_FLOATS);

                hvx_quantize_act_q3g32_range(
                    x, NULL, 0u, 0u, 0u, n_hvx,
                    (HVX_Vector *)xq0, (HVX_Vector *)xq1, (HVX_Vector *)xq2, (HVX_Vector *)xq3,
                    xsc, xsum
                );
                hvx_quantize_act_q3g32_pad_tail(cols, xsc, xsum);
                q2e_act_g32_t act = {
                    (const HVX_Vector *)xq0, (const HVX_Vector *)xq1,
                    (const HVX_Vector *)xq2, (const HVX_Vector *)xq3,
                    (const HVX_Vector *)xsc, (const HVX_Vector *)xsum
                };

                host_safe_q3g32_gemv_ref(lo2, hi1, sc, rows, cols, &act, y_ref, pad64);
                q3e_dispatch_q3g32_gemv(lo2, hi1, sc, rows, cols, &act, y_new, pad64, NULL);

                if (host_check_canary(y_new_buf, rows, "q3e_gemv") != 0) return 1;
                for (uint32_t r = 0; r < rows; r++) {
                    uint32_t b_ref, b_new;
                    memcpy(&b_ref, &y_ref[r], 4u);
                    memcpy(&b_new, &y_new[r], 4u);
                    if (b_ref != b_new) {
                        fprintf(stderr, "Q3E GEMV BIT MISMATCH [%ux%u] mode=%u r=%u: ref=0x%08x (%g) new=0x%08x (%g)\n",
                            rows, cols, mode, r, b_ref, y_ref[r], b_new, y_new[r]);
                        return 2;
                    }
                }
                if (mode == 0u) {
                    cpu_q3_g32_gemv_ref(lo2, hi1, sc, rows, cols, x, y_cpu);
                    float max_d = 0.0f;
                    for (uint32_t r = 0; r < rows; r++) {
                        float d = fabsf(y_new[r] - y_cpu[r]);
                        if (d > max_d) max_d = d;
                    }
                    if (max_d > worst_gemv_cpu) worst_gemv_cpu = max_d;
                    if (max_d > 0.0006f) {
                        fprintf(stderr, "Q3E GEMV CPU TOL FAIL [%ux%u]: max_diff=%.6f > 0.0006\n", rows, cols, max_d);
                        return 3;
                    }
                }
                total_cases++;
            }

            free(y_new_buf); free(y_ref); free(y_cpu);
            host_free_guarded_blob(g_mat);
        }
        free(x); free(xq0); free(xq1); free(xq2); free(xq3);
        free(xsc); free(xsum);
    }

    const struct { uint32_t hs; uint32_t inter; } exp_shapes[] = {
        { 2048u, 512u },
        { 1024u, 512u },
        { 2048u, 1024u },
        { 1536u, 512u },
    };
    const uint32_t had_modes[] = { 0u, 6u, 7u };
    for (size_t si = 0; si < sizeof(exp_shapes) / sizeof(exp_shapes[0]); si++) {
        uint32_t hs = exp_shapes[si].hs;
        uint32_t inter = exp_shapes[si].inter;
        uint32_t g_hi1_off, g_sc_off, g_bytes, d_hi1_off, d_sc_off, d_bytes;
        aegon_q3g32_mat_layout(inter, hs, &g_hi1_off, &g_sc_off, &g_bytes);
        aegon_q3g32_mat_layout(hs, inter, &d_hi1_off, &d_sc_off, &d_bytes);
        (void)d_bytes;
        size_t exact_exp_bytes = (size_t)g_bytes * 2u + (size_t)d_sc_off + (size_t)hs * ((inter >> 5) << 1);

        host_guard_buf_t g_blob = host_alloc_guarded_blob(exact_exp_bytes);
        uint8_t *base = g_blob.ptr;
        uint8_t *gate_lo2 = base;
        uint8_t *gate_hi1 = base + g_hi1_off;
        uint16_t *gate_sc = (uint16_t *)(base + g_sc_off);
        uint8_t *up_lo2   = base + g_bytes;
        uint8_t *up_hi1   = up_lo2 + g_hi1_off;
        uint16_t *up_sc   = (uint16_t *)(up_lo2 + g_sc_off);
        uint8_t *down_lo2 = up_lo2 + g_bytes;
        uint8_t *down_hi1 = down_lo2 + d_hi1_off;
        uint16_t *down_sc = (uint16_t *)(down_lo2 + d_sc_off);

        uint32_t g_n_hvx = hs >> 9;
        uint32_t g_pad_g = ((hs >> 5) + 63u) & ~63u;
        float *x = (float *)xaligned_alloc(128, (size_t)hs * sizeof(float));
        int8_t *xq0 = (int8_t *)xaligned_alloc(128, (size_t)g_n_hvx * 128u);
        int8_t *xq1 = (int8_t *)xaligned_alloc(128, (size_t)g_n_hvx * 128u);
        int8_t *xq2 = (int8_t *)xaligned_alloc(128, (size_t)g_n_hvx * 128u);
        int8_t *xq3 = (int8_t *)xaligned_alloc(128, (size_t)g_n_hvx * 128u);
        uint16_t *xsc = (uint16_t *)xaligned_alloc(128, (size_t)g_pad_g * 2u);
        int32_t *xsum = (int32_t *)xaligned_alloc(128, (size_t)g_pad_g * 4u);

        uint32_t *gbuf_c = (uint32_t *)xaligned_alloc(128, (inter + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
        uint32_t *ubuf_c = (uint32_t *)xaligned_alloc(128, (inter + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
        uint32_t *dst_c  = (uint32_t *)xaligned_alloc(128, (hs + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
        float *gbuf_ref  = (float *)xaligned_alloc(128, (size_t)inter * sizeof(float));
        float *ubuf_ref  = (float *)xaligned_alloc(128, (size_t)inter * sizeof(float));
        float *dst_ref   = (float *)xaligned_alloc(128, (size_t)hs * sizeof(float));
        float *dst_cpu   = (float *)xaligned_alloc(128, (size_t)hs * sizeof(float));

        for (size_t hi = 0; hi < sizeof(had_modes) / sizeof(had_modes[0]); hi++) {
            uint32_t had = had_modes[hi];
            uint32_t n_modes = (si == 0u) ? 4u : 2u;
            for (uint32_t mode = 0u; mode < n_modes; mode++) {
                uint32_t seed = 700u + 41u * (uint32_t)si + 13u * (uint32_t)hi + mode;
                host_fill_q3_matrix_mode(gate_lo2, gate_hi1, gate_sc, inter, hs, mode, seed + 1u);
                host_fill_q3_matrix_mode(up_lo2,   up_hi1,   up_sc,   inter, hs, mode, seed + 2u);
                host_fill_q3_matrix_mode(down_lo2, down_hi1, down_sc, hs, inter, mode, seed + 3u);
                host_fill_act_mode(x, hs, mode, seed + 4u);

                host_fill_canary(gbuf_c, inter);
                host_fill_canary(ubuf_c, inter);
                host_fill_canary(dst_c, hs);
                float *gbuf_new = (float *)(gbuf_c + HOST_CANARY_FLOATS);
                float *ubuf_new = (float *)(ubuf_c + HOST_CANARY_FLOATS);
                float *dst_new  = (float *)(dst_c  + HOST_CANARY_FLOATS);

                hvx_quantize_act_q3g32_range(
                    x, NULL, 0u, had, 0u, g_n_hvx,
                    (HVX_Vector *)xq0, (HVX_Vector *)xq1, (HVX_Vector *)xq2, (HVX_Vector *)xq3,
                    xsc, xsum
                );
                hvx_quantize_act_q3g32_pad_tail(hs, xsc, xsum);
                q2e_act_g32_t g_act = {
                    (const HVX_Vector *)xq0, (const HVX_Vector *)xq1,
                    (const HVX_Vector *)xq2, (const HVX_Vector *)xq3,
                    (const HVX_Vector *)xsc, (const HVX_Vector *)xsum
                };

                host_safe_q3g32_expert_ref(
                    gate_lo2, gate_hi1, gate_sc, up_lo2, up_hi1, up_sc, down_lo2, down_hi1, down_sc,
                    hs, inter, had, &g_act, gbuf_ref, ubuf_ref, dst_ref, pad64
                );
                q3e_run_one_q3g32_expert(
                    gate_lo2, gate_hi1, gate_sc, up_lo2, up_hi1, up_sc, down_lo2, down_hi1, down_sc,
                    hs, inter, had, &g_act, gbuf_new, ubuf_new, dst_new, pad64, NULL
                );

                if (host_check_canary(gbuf_c, inter, "q3e_exp_gate_buf") != 0) return 4;
                if (host_check_canary(ubuf_c, inter, "q3e_exp_up_buf")   != 0) return 4;
                if (host_check_canary(dst_c,  hs,    "q3e_exp_dst")      != 0) return 4;
                for (uint32_t r = 0; r < hs; r++) {
                    uint32_t b_ref, b_new;
                    memcpy(&b_ref, &dst_ref[r], 4u);
                    memcpy(&b_new, &dst_new[r], 4u);
                    if (b_ref != b_new) {
                        fprintf(stderr, "Q3E EXPERT BIT MISMATCH hs=%u inter=%u had=%u mode=%u r=%u: ref=0x%08x (%g) new=0x%08x (%g)\n",
                            hs, inter, had, mode, r, b_ref, dst_ref[r], b_new, dst_new[r]);
                        return 5;
                    }
                }
                if (mode == 0u) {
                    cpu_q3_g32_expert_ref(
                        gate_lo2, gate_hi1, gate_sc, up_lo2, up_hi1, up_sc, down_lo2, down_hi1, down_sc,
                        hs, inter, had, x, dst_cpu
                    );
                    float max_d = 0.0f;
                    for (uint32_t r = 0; r < hs; r++) {
                        float d = fabsf(dst_new[r] - dst_cpu[r]);
                        if (d > max_d) max_d = d;
                    }
                    if (max_d > worst_exp_cpu) worst_exp_cpu = max_d;
                    if (max_d > 0.005f) {
                        fprintf(stderr, "Q3E EXPERT CPU TOL FAIL hs=%u inter=%u had=%u: max_diff=%.6f > 0.005\n",
                            hs, inter, had, max_d);
                        return 6;
                    }
                }
                total_cases++;
            }
        }

        free(x); free(xq0); free(xq1); free(xq2); free(xq3);
        free(xsc); free(xsum);
        free(gbuf_c); free(ubuf_c); free(dst_c);
        free(gbuf_ref); free(ubuf_ref); free(dst_ref); free(dst_cpu);
        host_free_guarded_blob(g_blob);
    }

    const uint32_t b_shapes[][2] = {
        { 512u, 2048u }, { 2048u, 512u }, { 1024u, 2048u }, { 2048u, 1024u },
        { 1u, 512u }, { 3u, 512u }, { 5u, 1024u }, { 17u, 2048u }, { 33u, 512u }, { 35u, 1536u },
    };
    const uint32_t n_b_shapes = (uint32_t)(sizeof(b_shapes) / sizeof(b_shapes[0]));
    const uint32_t b_hads[2] = { 0u, 6u };

    for (uint32_t hi = 0u; hi < 2u; hi++) {
        uint32_t had = b_hads[hi];
        for (uint32_t si = 0u; si < n_b_shapes; si++) {
            uint32_t rows = b_shapes[si][0], cols = b_shapes[si][1];
            uint32_t n_g16 = cols >> 9;
            uint32_t pad_g = ((cols >> 5) + 63u) & ~63u;
            uint32_t hi1_off, sc_off, total_bytes;
            aegon_q3g32_mat_layout(rows, cols, &hi1_off, &sc_off, &total_bytes);
            (void)total_bytes;
            size_t exact_mat_bytes = (size_t)sc_off + (size_t)rows * ((cols >> 5) << 1);

            host_guard_buf_t g_mat = host_alloc_guarded_blob(exact_mat_bytes);
            uint8_t *lo2 = g_mat.ptr;
            uint8_t *hi1 = g_mat.ptr + hi1_off;
            uint16_t *sc = (uint16_t *)(g_mat.ptr + sc_off);
            host_fill_q3_matrix_mode(lo2, hi1, sc, rows, cols, 0u, 0x300u + 17u * hi + si);

            float *x_all = (float *)xaligned_alloc(128, 4u * (size_t)cols * sizeof(float));
            for (uint32_t t = 0; t < 4u; t++) {
                for (uint32_t c = 0; c < cols; c++) {
                    x_all[(size_t)t * cols + c] = sinf((float)c * 0.07f + (float)t * 1.13f + (float)si) * 0.55f;
                }
            }

            int8_t *xq[4][4];
            uint16_t *xsc[4];
            int32_t *xsum[4];
            q2g32_act_view_t views[4];
            for (uint32_t t = 0; t < 4u; t++) {
                for (uint32_t q = 0; q < 4u; q++) xq[t][q] = (int8_t *)xaligned_alloc(128, (size_t)n_g16 * 128u);
                xsc[t]  = (uint16_t *)xaligned_alloc(128, (size_t)pad_g * 2u);
                xsum[t] = (int32_t  *)xaligned_alloc(128, (size_t)pad_g * 4u);
                memset(xsc[t],  0x5A, (size_t)pad_g * 2u);
                memset(xsum[t], 0x5A, (size_t)pad_g * 4u);
                hvx_quantize_act_q3g32_range(
                    x_all + (size_t)t * cols, NULL, 0u, had, 0u, n_g16,
                    (HVX_Vector *)xq[t][0], (HVX_Vector *)xq[t][1],
                    (HVX_Vector *)xq[t][2], (HVX_Vector *)xq[t][3],
                    xsc[t], xsum[t]
                );
                hvx_quantize_act_q3g32_pad_tail(cols, xsc[t], xsum[t]);
                views[t].x0   = (const HVX_Vector *)xq[t][0];
                views[t].x1   = (const HVX_Vector *)xq[t][1];
                views[t].x2   = (const HVX_Vector *)xq[t][2];
                views[t].x3   = (const HVX_Vector *)xq[t][3];
                views[t].xsc  = (const HVX_Vector *)xsc[t];
                views[t].xsum = (const HVX_Vector *)xsum[t];
            }

            float *y_single[4], *y_cpu[4];
            for (uint32_t t = 0; t < 4u; t++) {
                y_single[t] = (float *)xaligned_alloc(128, (size_t)rows * 4u);
                y_cpu[t]    = (float *)xaligned_alloc(128, (size_t)rows * 4u);
                q2e_act_g32_t act = { views[t].x0, views[t].x1, views[t].x2, views[t].x3, views[t].xsc, views[t].xsum };
                q3e_dispatch_q3g32_gemv(lo2, hi1, sc, rows, cols, &act, y_single[t], pad64, NULL);
                cpu_q3_g32_gemv_had_ref(lo2, hi1, sc, rows, cols, had, x_all + (size_t)t * cols, y_cpu[t]);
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
                hvx_q3g32_moe_rows_m(lo2, hi1, sc, rows, cols, 0u, mid, views, m, y_out, pad64, 1u);
                hvx_q3g32_moe_rows_m(lo2, hi1, sc, rows, cols, mid, rows, views, m, y_out, pad64, 1u);
                for (uint32_t c = 0; c < m; c++) {
                    if (host_check_canary(y_buf[c], rows, "moe_q3_out") != 0) return 7;
                    for (uint32_t r = 0; r < rows; r++) {
                        uint32_t b_ref, b_got;
                        memcpy(&b_ref, &y_single[c][r], 4u);
                        memcpy(&b_got, &y_out[c][r], 4u);
                        if (b_ref != b_got) {
                            fprintf(stderr, "MOE Q3_G32 BIT-EXACT FAIL [%ux%u] had=%u m=%u tok=%u r=%u: single=0x%08x (%g) bm=0x%08x (%g)\n",
                                rows, cols, had, m, c, r, b_ref, y_single[c][r], b_got, y_out[c][r]);
                            return 8;
                        }
                        float ce = fabsf(y_out[c][r] - y_cpu[c][r]);
                        if (ce > worst_moe_cpu) worst_moe_cpu = ce;
                    }
                    free(y_buf[c]);
                }
                total_cases++;
            }

            for (uint32_t t = 0; t < 4u; t++) {
                for (uint32_t q = 0; q < 4u; q++) free(xq[t][q]);
                free(xsc[t]); free(xsum[t]);
                free(y_single[t]); free(y_cpu[t]);
            }
            free(x_all);
            host_free_guarded_blob(g_mat);
        }
    }
    if (worst_moe_cpu > 0.005f) {
        fprintf(stderr, "MOE Q3_G32 scalar ref diff too large: %.6f > 0.005\n", worst_moe_cpu);
        return 9;
    }

    const uint32_t hs = 2048u, hc = 4u, inter = 512u, top_k = 8u, n_exp = 16u, B = 4u;
    const uint32_t exp_dtype[16] = {
        AEGON_EXP_DTYPE_Q3_G32, AEGON_EXP_DTYPE_Q2_G64, AEGON_EXP_DTYPE_Q3_G32, AEGON_EXP_DTYPE_Q2_G32,
        AEGON_EXP_DTYPE_Q2_G64, AEGON_EXP_DTYPE_Q2_G32, AEGON_EXP_DTYPE_Q3_G32, AEGON_EXP_DTYPE_Q2_G64,
        AEGON_EXP_DTYPE_Q2_G64, AEGON_EXP_DTYPE_Q3_G32, AEGON_EXP_DTYPE_Q2_G32, AEGON_EXP_DTYPE_Q2_G64,
        AEGON_EXP_DTYPE_Q3_G32, AEGON_EXP_DTYPE_Q2_G64, AEGON_EXP_DTYPE_Q2_G32, AEGON_EXP_DTYPE_Q3_G32
    };

    host_guard_buf_t e_blobs[16];
    for (uint32_t e = 0; e < n_exp; e++) {
        uint32_t dt = exp_dtype[e];
        if (dt == AEGON_EXP_DTYPE_Q2_G64) {
            uint32_t g_sc, g_tot, d_sc, d_tot;
            aegon_q2g64_mat_layout(inter, hs, &g_sc, &g_tot);
            aegon_q2g64_mat_layout(hs, inter, &d_sc, &d_tot);
            e_blobs[e] = host_alloc_guarded_blob((size_t)g_tot * 2u + (size_t)d_tot);
            uint8_t *b = e_blobs[e].ptr;
            host_fill_q2_matrix(b, (uint16_t *)(b + g_sc), inter, hs, 1u, 1100u + e * 3u);
            host_fill_q2_matrix(b + g_tot, (uint16_t *)(b + g_tot + g_sc), inter, hs, 1u, 2100u + e * 3u);
            host_fill_q2_matrix(b + g_tot * 2u, (uint16_t *)(b + g_tot * 2u + d_sc), hs, inter, 1u, 3100u + e * 3u);
        } else if (dt == AEGON_EXP_DTYPE_Q2_G32) {
            uint32_t g_sc, g_tot, d_sc, d_tot;
            aegon_q2g32_mat_layout(inter, hs, &g_sc, &g_tot);
            aegon_q2g32_mat_layout(hs, inter, &d_sc, &d_tot);
            e_blobs[e] = host_alloc_guarded_blob((size_t)g_tot * 2u + (size_t)d_tot);
            uint8_t *b = e_blobs[e].ptr;
            host_fill_q2_matrix(b, (uint16_t *)(b + g_sc), inter, hs, 0u, 1200u + e * 3u);
            host_fill_q2_matrix(b + g_tot, (uint16_t *)(b + g_tot + g_sc), inter, hs, 0u, 2200u + e * 3u);
            host_fill_q2_matrix(b + g_tot * 2u, (uint16_t *)(b + g_tot * 2u + d_sc), hs, inter, 0u, 3200u + e * 3u);
        } else {
            uint32_t g_hi1, g_sc, g_tot, d_hi1, d_sc, d_tot;
            aegon_q3g32_mat_layout(inter, hs, &g_hi1, &g_sc, &g_tot);
            aegon_q3g32_mat_layout(hs, inter, &d_hi1, &d_sc, &d_tot);
            e_blobs[e] = host_alloc_guarded_blob((size_t)g_tot * 2u + (size_t)d_tot);
            uint8_t *b = e_blobs[e].ptr;
            host_fill_q3_matrix_mode(b, b + g_hi1, (uint16_t *)(b + g_sc), inter, hs, 0u, 1300u + e * 3u);
            host_fill_q3_matrix_mode(b + g_tot, b + g_tot + g_hi1, (uint16_t *)(b + g_tot + g_sc), inter, hs, 0u, 2300u + e * 3u);
            host_fill_q3_matrix_mode(b + g_tot * 2u, b + g_tot * 2u + d_hi1, (uint16_t *)(b + g_tot * 2u + d_sc), hs, inter, 0u, 3300u + e * 3u);
        }
    }

    uint32_t top_idx[4][8] = {
        { 0u, 1u, 2u, 3u, 6u, 7u, 10u, 12u },
        { 1u, 0u, 4u, 5u, 6u, 9u, 11u, 14u },
        { 0u, 2u, 3u, 6u, 8u, 9u, 13u, 15u },
        { 0u, 1u, 2u, 3u, 5u, 7u,  2u,  2u },
    };
    float top_w[4][8];
    for (uint32_t t = 0; t < B; t++) {
        float s = 0.0f;
        for (uint32_t k = 0; k < top_k; k++) {
            top_w[t][k] = 0.25f - 0.02f * (float)k + 0.01f * (float)((t + k) & 3u);
            s += top_w[t][k];
        }
        for (uint32_t k = 0; k < top_k; k++) top_w[t][k] /= s;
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

    uint8_t *tbl_g64 = (uint8_t *)xaligned_alloc(128, (size_t)B * 2432u);
    uint8_t *tbl_g32 = (uint8_t *)xaligned_alloc(128, (size_t)B * 2688u);
    float *h_m9    = (float *)xaligned_alloc(128, (size_t)B * hc * hs * 4u);
    float *h_m1415 = (float *)xaligned_alloc(128, (size_t)B * hc * hs * 4u);
    float *h_m16   = (float *)xaligned_alloc(128, (size_t)B * hc * hs * 4u);
    float *h_cpu   = (float *)xaligned_alloc(128, (size_t)B * hc * hs * 4u);
    float *exp_out = (float *)xaligned_alloc(128, (size_t)B * top_k * hs * 4u);
    float exp_w_tbl[4][8];
    float *gbuf = (float *)xaligned_alloc(128, 4u * inter * 4u);
    float *ubuf = (float *)xaligned_alloc(128, 4u * inter * 4u);
    uint8_t *dn_scr = (uint8_t *)xaligned_alloc(128, 4u * 2048u);

    for (uint32_t hi = 0u; hi < 2u; hi++) {
        uint32_t had = b_hads[hi];
        for (uint32_t t = 0; t < B; t++) {
            uint8_t *s64 = tbl_g64 + (size_t)t * 2432u;
            uint8_t *s32 = tbl_g32 + (size_t)t * 2688u;
            hvx_quantize_act_mixed_all_had(
                mixed_in + (size_t)t * hs, hs, had,
                (HVX_Vector *)(s64 +    0u), (HVX_Vector *)(s64 +  512u),
                (HVX_Vector *)(s64 + 1024u), (HVX_Vector *)(s64 + 1536u),
                (uint16_t *)(s64 + 2048u), (int32_t *)(s64 + 2176u), (int32_t *)(s64 + 2304u),
                (HVX_Vector *)(s32 +    0u), (HVX_Vector *)(s32 +  512u),
                (HVX_Vector *)(s32 + 1024u), (HVX_Vector *)(s32 + 1536u),
                (uint16_t *)(s32 + 2048u), (int32_t *)(s32 + 2176u), (int32_t *)(s32 + 2432u)
            );
            uint8_t ref64[2432] __attribute__((aligned(128)));
            uint8_t ref32[2688] __attribute__((aligned(128)));
            hvx_quantize_act_q2g64_range(
                mixed_in + (size_t)t * hs, NULL, 0u, had, 0u, hs >> 9,
                (HVX_Vector *)(ref64 + 0u), (HVX_Vector *)(ref64 + 512u),
                (HVX_Vector *)(ref64 + 1024u), (HVX_Vector *)(ref64 + 1536u),
                (uint16_t *)(ref64 + 2048u), (int32_t *)(ref64 + 2176u), (int32_t *)(ref64 + 2304u)
            );
            hvx_quantize_act_q2g64_pad_tail(hs, (uint16_t *)(ref64 + 2048u), (int32_t *)(ref64 + 2176u), (int32_t *)(ref64 + 2304u));
            hvx_quantize_act_g32_dual_had(
                mixed_in + (size_t)t * hs, hs, had,
                (int8_t *)(ref32 + 0u), (int8_t *)(ref32 + 512u),
                (int8_t *)(ref32 + 1024u), (int8_t *)(ref32 + 1536u),
                (uint16_t *)(ref32 + 2048u), (int32_t *)(ref32 + 2176u), (int32_t *)(ref32 + 2432u)
            );
            if (memcmp(s64, ref64, 2432u) != 0 || memcmp(s32, ref32, 2688u) != 0) {
                fprintf(stderr, "MIXED QUANT BIT-EXACT FAIL had=%u tok=%u\n", had, t);
                return 10;
            }
        }

        memcpy(h_m9, h_init, (size_t)B * hc * hs * 4u);
        for (uint32_t t = 0; t < B; t++) {
            const uint8_t *s64 = tbl_g64 + (size_t)t * 2432u;
            const uint8_t *s32 = tbl_g32 + (size_t)t * 2688u;
            q2e_act_g64_t act64 = {
                (const HVX_Vector *)(s64 + 0u), (const HVX_Vector *)(s64 + 512u),
                (const HVX_Vector *)(s64 + 1024u), (const HVX_Vector *)(s64 + 1536u),
                (const HVX_Vector *)(s64 + 2048u), (const HVX_Vector *)(s64 + 2176u), (const HVX_Vector *)(s64 + 2304u)
            };
            q2e_act_g32_t act32 = {
                (const HVX_Vector *)(s32 + 0u), (const HVX_Vector *)(s32 + 512u),
                (const HVX_Vector *)(s32 + 1024u), (const HVX_Vector *)(s32 + 1536u),
                (const HVX_Vector *)(s32 + 2048u), (const HVX_Vector *)(s32 + 2176u)
            };
            q2e_act_g32_t actq3 = {
                (const HVX_Vector *)(s32 + 0u), (const HVX_Vector *)(s32 + 512u),
                (const HVX_Vector *)(s32 + 1024u), (const HVX_Vector *)(s32 + 1536u),
                (const HVX_Vector *)(s32 + 2048u), (const HVX_Vector *)(s32 + 2432u)
            };
            uint32_t packed_dt = 0u;
            for (uint32_t k = 0; k < top_k; k++) packed_dt |= (exp_dtype[top_idx[t][k]] << (k << 1));
            for (uint32_t k = 0; k < top_k; k++) {
                uint32_t e = top_idx[t][k];
                uint32_t dt = aegon_exp_dtype_at(packed_dt, k);
                q3e_run_one_mixed_expert(
                    e_blobs[e].ptr, dt, hs, inter, had,
                    &act64, &act32, &actq3,
                    gbuf, ubuf, exp_out + ((size_t)t * top_k + k) * hs, pad64,
                    NULL, 0u
                );
                exp_w_tbl[t][k] = top_w[t][k];
            }
            host_hvx_qwen4_moe_reduce_and_inject(
                shexp_out + (size_t)t * hs, exp_out + (size_t)t * top_k * hs, exp_w_tbl[t],
                top_k, ffn_inj[t], h_m9 + (size_t)t * hc * hs, hs, hc
            );
        }

        const uint32_t perm[8] = { 5u, 1u, 7u, 3u, 6u, 2u, 0u, 4u };
        memcpy(h_m1415, h_init, (size_t)B * hc * hs * 4u);
        memset(exp_out, 0xCC, (size_t)B * top_k * hs * 4u);
        for (uint32_t t = 0; t < B; t++) {
            const uint8_t *s64 = tbl_g64 + (size_t)t * 2432u;
            const uint8_t *s32 = tbl_g32 + (size_t)t * 2688u;
            q2e_act_g64_t act64 = {
                (const HVX_Vector *)(s64 + 0u), (const HVX_Vector *)(s64 + 512u),
                (const HVX_Vector *)(s64 + 1024u), (const HVX_Vector *)(s64 + 1536u),
                (const HVX_Vector *)(s64 + 2048u), (const HVX_Vector *)(s64 + 2176u), (const HVX_Vector *)(s64 + 2304u)
            };
            q2e_act_g32_t act32 = {
                (const HVX_Vector *)(s32 + 0u), (const HVX_Vector *)(s32 + 512u),
                (const HVX_Vector *)(s32 + 1024u), (const HVX_Vector *)(s32 + 1536u),
                (const HVX_Vector *)(s32 + 2048u), (const HVX_Vector *)(s32 + 2176u)
            };
            q2e_act_g32_t actq3 = {
                (const HVX_Vector *)(s32 + 0u), (const HVX_Vector *)(s32 + 512u),
                (const HVX_Vector *)(s32 + 1024u), (const HVX_Vector *)(s32 + 1536u),
                (const HVX_Vector *)(s32 + 2048u), (const HVX_Vector *)(s32 + 2432u)
            };
            for (uint32_t pass = 0u; pass < 2u; pass++) {
                uint32_t packed_dt = 0u;
                for (uint32_t i = 0; i < 4u; i++) {
                    uint32_t k = perm[pass * 4u + i];
                    packed_dt |= (exp_dtype[top_idx[t][k]] << (i << 1));
                }
                for (uint32_t i = 0; i < 4u; i++) {
                    uint32_t k = perm[pass * 4u + i];
                    uint32_t e = top_idx[t][k];
                    uint32_t dt = aegon_exp_dtype_at(packed_dt, i);
                    q3e_run_one_mixed_expert(
                        e_blobs[e].ptr, dt, hs, inter, had,
                        &act64, &act32, &actq3,
                        gbuf, ubuf, exp_out + ((size_t)t * top_k + k) * hs, pad64,
                        NULL, 0u
                    );
                    exp_w_tbl[t][k] = top_w[t][k];
                }
            }
            host_hvx_qwen4_moe_reduce_and_inject(
                shexp_out + (size_t)t * hs, exp_out + (size_t)t * top_k * hs, exp_w_tbl[t],
                top_k, ffn_inj[t], h_m1415 + (size_t)t * hc * hs, hs, hc
            );
        }

        memcpy(h_m16, h_init, (size_t)B * hc * hs * 4u);
        memset(exp_out, 0x33, (size_t)B * top_k * hs * 4u);
        for (int ei = (int)n_exp - 1; ei >= 0; ei--) {
            uint32_t e = (uint32_t)ei;
            uint32_t m_raw = 0u;
            uint32_t g_tok[16], g_k[16];
            float g_w[16];
            for (uint32_t t = 0; t < B; t++) {
                for (uint32_t k = 0; k < top_k; k++) {
                    if (top_idx[t][k] == e) {
                        g_tok[m_raw] = t; g_k[m_raw] = k; g_w[m_raw] = top_w[t][k]; m_raw++;
                    }
                }
            }
            uint32_t packed_ntoks = AEGON_GRP_PACK_NTOKS(m_raw, exp_dtype[e]);
            uint32_t m_tot = AEGON_GRP_NTOKS(packed_ntoks);
            uint32_t dt = AEGON_GRP_DTYPE(packed_ntoks);
            const uint8_t *base = e_blobs[e].ptr;
            for (uint32_t j0 = 0; j0 < m_tot; j0 += 4u) {
                uint32_t mc = (m_tot - j0) < 4u ? (m_tot - j0) : 4u;
                float *pg[4], *pu[4], *pd[4];
                for (uint32_t c = 0; c < mc; c++) {
                    pg[c] = gbuf + (size_t)c * inter;
                    pu[c] = ubuf + (size_t)c * inter;
                    pd[c] = exp_out + ((size_t)g_tok[j0 + c] * top_k + g_k[j0 + c]) * hs;
                    exp_w_tbl[g_tok[j0 + c]][g_k[j0 + c]] = g_w[j0 + c];
                }
                if (dt == AEGON_EXP_DTYPE_Q2_G64) {
                    uint32_t g_sc, g_tot, d_sc, d_tot;
                    aegon_q2g64_mat_layout(inter, hs, &g_sc, &g_tot);
                    aegon_q2g64_mat_layout(hs, inter, &d_sc, &d_tot);
                    (void)d_tot;
                    q2g64_act_view_t gv[4], dv[4];
                    for (uint32_t c = 0; c < mc; c++) {
                        const uint8_t *slot = tbl_g64 + (size_t)g_tok[j0 + c] * 2432u;
                        gv[c].x0 = (const HVX_Vector *)(slot + 0u); gv[c].x1 = (const HVX_Vector *)(slot + 512u);
                        gv[c].x2 = (const HVX_Vector *)(slot + 1024u); gv[c].x3 = (const HVX_Vector *)(slot + 1536u);
                        gv[c].xsc = (const HVX_Vector *)(slot + 2048u);
                        gv[c].xse = (const HVX_Vector *)(slot + 2176u); gv[c].xso = (const HVX_Vector *)(slot + 2304u);
                    }
                    hvx_q2g64_moe_rows_m(base, (const uint16_t *)(base + g_sc), inter, hs, 0u, inter, gv, mc, pg, pad64, 1u);
                    hvx_q2g64_moe_rows_m(base + g_tot, (const uint16_t *)(base + g_tot + g_sc), inter, hs, 0u, inter, gv, mc, pu, pad64, 1u);
                    for (uint32_t c = 0; c < mc; c++) {
                        uint8_t *ds = dn_scr + (size_t)c * 2048u;
                        hvx_quantize_act_q2g64_range(pg[c], pu[c], 1u, had, 0u, inter >> 9,
                            (HVX_Vector *)(ds + 0u), (HVX_Vector *)(ds + 256u),
                            (HVX_Vector *)(ds + 512u), (HVX_Vector *)(ds + 768u),
                            (uint16_t *)(ds + 1024u), (int32_t *)(ds + 1152u), (int32_t *)(ds + 1280u));
                        hvx_quantize_act_q2g64_pad_tail(inter, (uint16_t *)(ds + 1024u), (int32_t *)(ds + 1152u), (int32_t *)(ds + 1280u));
                        dv[c].x0 = (const HVX_Vector *)(ds + 0u); dv[c].x1 = (const HVX_Vector *)(ds + 256u);
                        dv[c].x2 = (const HVX_Vector *)(ds + 512u); dv[c].x3 = (const HVX_Vector *)(ds + 768u);
                        dv[c].xsc = (const HVX_Vector *)(ds + 1024u); dv[c].xse = (const HVX_Vector *)(ds + 1152u); dv[c].xso = (const HVX_Vector *)(ds + 1280u);
                    }
                    hvx_q2g64_moe_rows_m(base + g_tot * 2u, (const uint16_t *)(base + g_tot * 2u + d_sc), hs, inter, 0u, hs, dv, mc, pd, pad64, 1u);
                } else if (dt == AEGON_EXP_DTYPE_Q2_G32) {
                    uint32_t g_sc, g_tot, d_sc, d_tot;
                    aegon_q2g32_mat_layout(inter, hs, &g_sc, &g_tot);
                    aegon_q2g32_mat_layout(hs, inter, &d_sc, &d_tot);
                    (void)d_tot;
                    q2g32_act_view_t gv[4], dv[4];
                    for (uint32_t c = 0; c < mc; c++) {
                        const uint8_t *slot = tbl_g32 + (size_t)g_tok[j0 + c] * 2688u;
                        gv[c].x0 = (const HVX_Vector *)(slot + 0u); gv[c].x1 = (const HVX_Vector *)(slot + 512u);
                        gv[c].x2 = (const HVX_Vector *)(slot + 1024u); gv[c].x3 = (const HVX_Vector *)(slot + 1536u);
                        gv[c].xsc = (const HVX_Vector *)(slot + 2048u); gv[c].xsum = (const HVX_Vector *)(slot + 2176u);
                    }
                    hvx_q2g32_moe_rows_m(base, (const uint16_t *)(base + g_sc), inter, hs, 0u, inter, gv, mc, pg, pad64, 1u);
                    hvx_q2g32_moe_rows_m(base + g_tot, (const uint16_t *)(base + g_tot + g_sc), inter, hs, 0u, inter, gv, mc, pu, pad64, 1u);
                    for (uint32_t c = 0; c < mc; c++) {
                        uint8_t *ds = dn_scr + (size_t)c * 2048u;
                        hvx_quantize_act_q2g32_range(pg[c], pu[c], 1u, had, 0u, inter >> 9,
                            (HVX_Vector *)(ds + 0u), (HVX_Vector *)(ds + 256u),
                            (HVX_Vector *)(ds + 512u), (HVX_Vector *)(ds + 768u),
                            (uint16_t *)(ds + 1024u), (int32_t *)(ds + 1152u));
                        hvx_quantize_act_q3g32_pad_tail(inter, (uint16_t *)(ds + 1024u), (int32_t *)(ds + 1152u));
                        dv[c].x0 = (const HVX_Vector *)(ds + 0u); dv[c].x1 = (const HVX_Vector *)(ds + 256u);
                        dv[c].x2 = (const HVX_Vector *)(ds + 512u); dv[c].x3 = (const HVX_Vector *)(ds + 768u);
                        dv[c].xsc = (const HVX_Vector *)(ds + 1024u); dv[c].xsum = (const HVX_Vector *)(ds + 1152u);
                    }
                    hvx_q2g32_moe_rows_m(base + g_tot * 2u, (const uint16_t *)(base + g_tot * 2u + d_sc), hs, inter, 0u, hs, dv, mc, pd, pad64, 1u);
                } else {
                    uint32_t g_hi1, g_sc, g_tot, d_hi1, d_sc, d_tot;
                    aegon_q3g32_mat_layout(inter, hs, &g_hi1, &g_sc, &g_tot);
                    aegon_q3g32_mat_layout(hs, inter, &d_hi1, &d_sc, &d_tot);
                    (void)d_tot;
                    q2g32_act_view_t gv[4], dv[4];
                    for (uint32_t c = 0; c < mc; c++) {
                        const uint8_t *slot = tbl_g32 + (size_t)g_tok[j0 + c] * 2688u;
                        gv[c].x0 = (const HVX_Vector *)(slot + 0u); gv[c].x1 = (const HVX_Vector *)(slot + 512u);
                        gv[c].x2 = (const HVX_Vector *)(slot + 1024u); gv[c].x3 = (const HVX_Vector *)(slot + 1536u);
                        gv[c].xsc = (const HVX_Vector *)(slot + 2048u); gv[c].xsum = (const HVX_Vector *)(slot + 2432u);
                    }
                    hvx_q3g32_moe_rows_m(base, base + g_hi1, (const uint16_t *)(base + g_sc), inter, hs, 0u, inter, gv, mc, pg, pad64, 1u);
                    hvx_q3g32_moe_rows_m(base + g_tot, base + g_tot + g_hi1, (const uint16_t *)(base + g_tot + g_sc), inter, hs, 0u, inter, gv, mc, pu, pad64, 1u);
                    for (uint32_t c = 0; c < mc; c++) {
                        uint8_t *ds = dn_scr + (size_t)c * 2048u;
                        hvx_quantize_act_q3g32_range(pg[c], pu[c], 1u, had, 0u, inter >> 9,
                            (HVX_Vector *)(ds + 0u), (HVX_Vector *)(ds + 256u),
                            (HVX_Vector *)(ds + 512u), (HVX_Vector *)(ds + 768u),
                            (uint16_t *)(ds + 1024u), (int32_t *)(ds + 1152u));
                        hvx_quantize_act_q3g32_pad_tail(inter, (uint16_t *)(ds + 1024u), (int32_t *)(ds + 1152u));
                        dv[c].x0 = (const HVX_Vector *)(ds + 0u); dv[c].x1 = (const HVX_Vector *)(ds + 256u);
                        dv[c].x2 = (const HVX_Vector *)(ds + 512u); dv[c].x3 = (const HVX_Vector *)(ds + 768u);
                        dv[c].xsc = (const HVX_Vector *)(ds + 1024u); dv[c].xsum = (const HVX_Vector *)(ds + 1152u);
                    }
                    hvx_q3g32_moe_rows_m(base + g_tot * 2u, base + g_tot * 2u + d_hi1, (const uint16_t *)(base + g_tot * 2u + d_sc), hs, inter, 0u, hs, dv, mc, pd, pad64, 1u);
                }
            }
        }
        for (uint32_t t = 0; t < B; t++) {
            host_hvx_qwen4_moe_reduce_and_inject(
                shexp_out + (size_t)t * hs, exp_out + (size_t)t * top_k * hs, exp_w_tbl[t],
                top_k, ffn_inj[t], h_m16 + (size_t)t * hc * hs, hs, hc
            );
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
                uint32_t dt = exp_dtype[e];
                const uint8_t *base = e_blobs[e].ptr;
                if (dt == AEGON_EXP_DTYPE_Q2_G64) {
                    uint32_t g_sc, g_tot, d_sc, d_tot;
                    aegon_q2g64_mat_layout(inter, hs, &g_sc, &g_tot);
                    aegon_q2g64_mat_layout(hs, inter, &d_sc, &d_tot); (void)d_tot;
                    cpu_q2_gemv_ref(base, (const uint16_t *)(base + g_sc), inter, hs, 1u, had, mixed_in + (size_t)t * hs, cg);
                    cpu_q2_gemv_ref(base + g_tot, (const uint16_t *)(base + g_tot + g_sc), inter, hs, 1u, had, mixed_in + (size_t)t * hs, cu);
                    for (uint32_t i = 0; i < inter; i++) cg[i] = (cg[i] / (1.0f + expf(-cg[i]))) * cu[i];
                    cpu_q2_gemv_ref(base + g_tot * 2u, (const uint16_t *)(base + g_tot * 2u + d_sc), hs, inter, 1u, had, cg, cd);
                } else if (dt == AEGON_EXP_DTYPE_Q2_G32) {
                    uint32_t g_sc, g_tot, d_sc, d_tot;
                    aegon_q2g32_mat_layout(inter, hs, &g_sc, &g_tot);
                    aegon_q2g32_mat_layout(hs, inter, &d_sc, &d_tot); (void)d_tot;
                    cpu_q2_gemv_ref(base, (const uint16_t *)(base + g_sc), inter, hs, 0u, had, mixed_in + (size_t)t * hs, cg);
                    cpu_q2_gemv_ref(base + g_tot, (const uint16_t *)(base + g_tot + g_sc), inter, hs, 0u, had, mixed_in + (size_t)t * hs, cu);
                    for (uint32_t i = 0; i < inter; i++) cg[i] = (cg[i] / (1.0f + expf(-cg[i]))) * cu[i];
                    cpu_q2_gemv_ref(base + g_tot * 2u, (const uint16_t *)(base + g_tot * 2u + d_sc), hs, inter, 0u, had, cg, cd);
                } else {
                    uint32_t g_hi1, g_sc, g_tot, d_hi1, d_sc, d_tot;
                    aegon_q3g32_mat_layout(inter, hs, &g_hi1, &g_sc, &g_tot);
                    aegon_q3g32_mat_layout(hs, inter, &d_hi1, &d_sc, &d_tot); (void)d_tot;
                    cpu_q3_g32_expert_ref(
                        base, base + g_hi1, (const uint16_t *)(base + g_sc),
                        base + g_tot, base + g_tot + g_hi1, (const uint16_t *)(base + g_tot + g_sc),
                        base + g_tot * 2u, base + g_tot * 2u + d_hi1, (const uint16_t *)(base + g_tot * 2u + d_sc),
                        hs, inter, had, mixed_in + (size_t)t * hs, cd
                    );
                }
                for (uint32_t d = 0; d < hs; d++) cacc[d] += top_w[t][k] * cd[d];
            }
            for (uint32_t s = 0; s < hc; s++) {
                float *dst = h_cpu + ((size_t)t * hc + s) * hs;
                for (uint32_t d = 0; d < hs; d++) dst[d] += ffn_inj[t][s] * cacc[d];
            }
        }
        free(cg); free(cu); free(cd); free(cacc);

        size_t tot_f = (size_t)B * hc * hs;
        for (size_t i = 0; i < tot_f; i++) {
            uint32_t b9, b14, b16;
            memcpy(&b9,  &h_m9[i],    4u);
            memcpy(&b14, &h_m1415[i], 4u);
            memcpy(&b16, &h_m16[i],   4u);
            if (b9 != b14 || b9 != b16) {
                fprintf(stderr, "MIXED MOE LAYER BIT-EXACT FAIL had=%u idx=%zu: m9=0x%08x (%g) m1415=0x%08x (%g) m16=0x%08x (%g)\n",
                    had, i, b9, h_m9[i], b14, h_m1415[i], b16, h_m16[i]);
                return 11;
            }
            float ce = fabsf(h_m9[i] - h_cpu[i]);
            if (ce > worst_mixed_cpu) worst_mixed_cpu = ce;
        }
        total_cases++;
    }
    if (worst_mixed_cpu > 0.005f) {
        fprintf(stderr, "MIXED MOE LAYER CPU TOL FAIL: %.6f > 0.005\n", worst_mixed_cpu);
        return 12;
    }

    const uint32_t bench_iters = 4u;
    double us_per_exp[3] = { 0.0, 0.0, 0.0 };
    const uint32_t bench_e[3] = { 1u, 3u, 0u };
    {
        const uint8_t *s64 = tbl_g64;
        const uint8_t *s32 = tbl_g32;
        q2e_act_g64_t act64 = {
            (const HVX_Vector *)(s64 + 0u), (const HVX_Vector *)(s64 + 512u),
            (const HVX_Vector *)(s64 + 1024u), (const HVX_Vector *)(s64 + 1536u),
            (const HVX_Vector *)(s64 + 2048u), (const HVX_Vector *)(s64 + 2176u), (const HVX_Vector *)(s64 + 2304u)
        };
        q2e_act_g32_t act32 = {
            (const HVX_Vector *)(s32 + 0u), (const HVX_Vector *)(s32 + 512u),
            (const HVX_Vector *)(s32 + 1024u), (const HVX_Vector *)(s32 + 1536u),
            (const HVX_Vector *)(s32 + 2048u), (const HVX_Vector *)(s32 + 2176u)
        };
        q2e_act_g32_t actq3 = {
            (const HVX_Vector *)(s32 + 0u), (const HVX_Vector *)(s32 + 512u),
            (const HVX_Vector *)(s32 + 1024u), (const HVX_Vector *)(s32 + 1536u),
            (const HVX_Vector *)(s32 + 2048u), (const HVX_Vector *)(s32 + 2432u)
        };
        for (uint32_t dt = 0u; dt < 3u; dt++) {
            struct timespec ts0, ts1;
            clock_gettime(CLOCK_MONOTONIC, &ts0);
            for (uint32_t it = 0u; it < bench_iters; it++) {
                q3e_run_one_mixed_expert(
                    e_blobs[bench_e[dt]].ptr, dt, hs, inter, 6u,
                    &act64, &act32, &actq3,
                    gbuf, ubuf, exp_out, pad64, NULL, 0u
                );
            }
            clock_gettime(CLOCK_MONOTONIC, &ts1);
            double ns = (double)(ts1.tv_sec - ts0.tv_sec) * 1e9 + (double)(ts1.tv_nsec - ts0.tv_nsec);
            us_per_exp[dt] = (ns / (double)bench_iters) * 1e-3;
        }
    }

    for (uint32_t e = 0; e < n_exp; e++) host_free_guarded_blob(e_blobs[e]);
    free(mixed_in); free(shexp_out); free(h_init);
    free(tbl_g64); free(tbl_g32);
    free(h_m9); free(h_m1415); free(h_m16); free(h_cpu);
    free(exp_out); free(gbuf); free(ubuf); free(dn_scr);

    printf("Q3_EXPERTS_SELF_TEST PASS: %u cases (0-BIT EXACT single/batched/mixed M9==M14+15==M16 + PROT_NONE guards + canaries | cpu_gemv=%.6f cpu_exp=%.6f cpu_moe=%.6f cpu_mixed=%.6f | host_emu_us/exp Q2_G64=%.0f Q2_G32=%.0f Q3_G32=%.0f ratio_q3/q2g32=%.2fx)\n",
        total_cases, worst_gemv_cpu, worst_exp_cpu, worst_moe_cpu, worst_mixed_cpu,
        us_per_exp[0], us_per_exp[1], us_per_exp[2],
        us_per_exp[1] > 0.0 ? (us_per_exp[2] / us_per_exp[1]) : 0.0);
    return 0;
}

