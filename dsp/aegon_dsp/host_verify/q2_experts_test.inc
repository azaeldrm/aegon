typedef struct {
    void   *map_base;
    size_t  map_len;
    uint8_t *ptr;
} host_guard_buf_t;

static host_guard_buf_t host_alloc_guarded_blob(size_t exact_bytes) {
    long ps = sysconf(_SC_PAGESIZE);
    size_t page_sz = (ps > 0) ? (size_t)ps : 4096u;
    size_t aligned_sz = (exact_bytes + 127u) & ~(size_t)127u;
    if (aligned_sz == 0u) aligned_sz = 128u;
    size_t rw_len = (aligned_sz + page_sz - 1u) & ~(page_sz - 1u);
    size_t total_len = rw_len + page_sz;
    void *m = mmap(NULL, total_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) {
        fprintf(stderr, "mmap(%zu) failed\n", total_len);
        exit(2);
    }
    if (mprotect((uint8_t *)m + rw_len, page_sz, PROT_NONE) != 0) {
        fprintf(stderr, "mprotect guard page failed\n");
        exit(2);
    }
    uint8_t *ptr = (uint8_t *)m + (rw_len - aligned_sz);
    for (size_t off = exact_bytes; off + 1u < aligned_sz; off += 2u) {
        ptr[off + 0u] = 0x00u;
        ptr[off + 1u] = 0x7Eu;
    }
    host_guard_buf_t g = { m, total_len, ptr };
    return g;
}

static void host_free_guarded_blob(host_guard_buf_t g) {
    if (g.map_base) munmap(g.map_base, g.map_len);
}

static void host_old_q2g32_gemv_ref(
    const uint8_t *qs, const uint16_t *sc, uint32_t rows, uint32_t cols,
    const q2e_act_g32_t *act, float *dst, uint64_t *sc_pad64
) {
    uint32_t q_stride = cols >> 2;
    uint32_t n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1;
    uint32_t n_hvx = cols >> 9;
    uint32_t rem = n_hvx & 3u;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_mask = q2e_make_tail_mask_q2g32(rem);
    const uint8_t *sc_b = (const uint8_t *)sc;
    uint32_t r1_fast = rows;
    if (rem > 0u) {
        uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
        r1_fast = (rows > tail_safe) ? (rows - tail_safe) : 0u;
    }
    uint32_t r = 0u;
    for (; r + 1u < r1_fast; r += 2u) {
        HVX_Vector a0 = hvx_q2g32_dot_row_mod32(
            (const HVX_Vector *)(qs + (size_t)(r + 0u) * q_stride),
            sc_b, (size_t)(r + 0u) * sc_row_bytes, n_hvx,
            act->xq0, act->xq1, act->xq2, act->xq3, act->xsc, act->xsum, v_03, v_zero, v_mask
        );
        HVX_Vector a1 = hvx_q2g32_dot_row_mod32(
            (const HVX_Vector *)(qs + (size_t)(r + 1u) * q_stride),
            sc_b, (size_t)(r + 1u) * sc_row_bytes, n_hvx,
            act->xq0, act->xq1, act->xq2, act->xq3, act->xsc, act->xsum, v_03, v_zero, v_mask
        );
        hvx_reduce2_qf32_store(a0, a1, &dst[r + 0u], &dst[r + 1u]);
    }
    if (r < r1_fast) {
        HVX_Vector a0 = hvx_q2g32_dot_row_mod32(
            (const HVX_Vector *)(qs + (size_t)r * q_stride),
            sc_b, (size_t)r * sc_row_bytes, n_hvx,
            act->xq0, act->xq1, act->xq2, act->xq3, act->xsc, act->xsum, v_03, v_zero, v_mask
        );
        dst[r] = hvx_reduce_qf32_scalar(a0);
        r++;
    }
    for (; r < rows; r++) {
        dst[r] = q2e_q2g32_dot_row_safe_raw(
            (const HVX_Vector *)(qs + (size_t)r * q_stride),
            sc + (size_t)r * n_groups, n_hvx, act, sc_pad64
        );
    }
}

static void host_old_q2g64_gemv_ref(
    const uint8_t *qs, const uint16_t *sc, uint32_t rows, uint32_t cols,
    const q2e_act_g64_t *act, float *dst, uint64_t *sc_pad64
) {
    uint32_t q_stride = cols >> 2;
    uint32_t n_groups = cols >> 6;
    uint32_t sc_row_bytes = n_groups << 1;
    uint32_t n_hvx = cols >> 9;
    uint32_t rem = n_hvx & 3u;
    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_mask = hvx_make_tail_mask_q2g64(rem);
    const uint8_t *sc_b = (const uint8_t *)sc;
    uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
    uint32_t r1_fast = (rows > tail_safe) ? (rows - tail_safe) : 0u;
    uint32_t r = 0u;
    for (; r + 1u < r1_fast; r += 2u) {
        HVX_Vector a0 = hvx_q2g64_dot_row_mod16(
            (const HVX_Vector *)(qs + (size_t)(r + 0u) * q_stride),
            sc_b, (size_t)(r + 0u) * sc_row_bytes, n_hvx,
            act->xq0, act->xq1, act->xq2, act->xq3, act->xsc, act->xse, act->xso, v_03, v_zero, v_mask
        );
        HVX_Vector a1 = hvx_q2g64_dot_row_mod16(
            (const HVX_Vector *)(qs + (size_t)(r + 1u) * q_stride),
            sc_b, (size_t)(r + 1u) * sc_row_bytes, n_hvx,
            act->xq0, act->xq1, act->xq2, act->xq3, act->xsc, act->xse, act->xso, v_03, v_zero, v_mask
        );
        hvx_reduce2_qf32_store(a0, a1, &dst[r + 0u], &dst[r + 1u]);
    }
    if (r < r1_fast) {
        HVX_Vector a0 = hvx_q2g64_dot_row_mod16(
            (const HVX_Vector *)(qs + (size_t)r * q_stride),
            sc_b, (size_t)r * sc_row_bytes, n_hvx,
            act->xq0, act->xq1, act->xq2, act->xq3, act->xsc, act->xse, act->xso, v_03, v_zero, v_mask
        );
        dst[r] = hvx_reduce_qf32_scalar(a0);
        r++;
    }
    for (; r < rows; r++) {
        dst[r] = hvx_q2g64_dot_row_safe_raw(
            (const HVX_Vector *)(qs + (size_t)r * q_stride),
            sc + (size_t)r * n_groups, cols,
            act->xq0, act->xq1, act->xq2, act->xq3, act->xsc, act->xse, act->xso, sc_pad64
        );
    }
}

static void host_old_q2g32_expert_ref(
    const uint8_t *gate_qs, const uint16_t *gate_sc,
    const uint8_t *up_qs,   const uint16_t *up_sc,
    const uint8_t *down_qs, const uint16_t *down_sc,
    uint32_t hs, uint32_t inter, uint32_t exps_had_log2,
    const q2e_act_g32_t *g_act,
    float *gate_buf, float *up_buf, float *exp_dst, uint64_t *sc_pad64
) {
    host_old_q2g32_gemv_ref(gate_qs, gate_sc, inter, hs, g_act, gate_buf, sc_pad64);
    host_old_q2g32_gemv_ref(up_qs,   up_sc,   inter, hs, g_act, up_buf,   sc_pad64);

    HVX_Vector *gv = (HVX_Vector *)gate_buf;
    const HVX_Vector *uv = (const HVX_Vector *)up_buf;
    for (uint32_t v = 0; v < (inter >> 5); v++) {
        gv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_silu_fast(gv[v]), uv[v]));
    }
    int8_t in_q0[256] __attribute__((aligned(128)));
    int8_t in_q1[256] __attribute__((aligned(128)));
    int8_t in_q2[256] __attribute__((aligned(128)));
    int8_t in_q3[256] __attribute__((aligned(128)));
    uint16_t in_sc[64] __attribute__((aligned(128)));
    int32_t in_sum[64] __attribute__((aligned(128)));
    uint32_t d_n_groups = inter >> 5;
    hvx_quantize_act_q2g32_range(
        gate_buf, NULL, 0u, exps_had_log2, 0u, inter >> 9,
        (HVX_Vector *)in_q0, (HVX_Vector *)in_q1, (HVX_Vector *)in_q2, (HVX_Vector *)in_q3,
        in_sc, in_sum
    );
    uint32_t pad_end = (d_n_groups + 63u) & ~63u;
    for (uint32_t g = d_n_groups; g < pad_end; g++) { in_sc[g] = 0u; in_sum[g] = 0; }
    q2e_act_g32_t d_act = {
        (const HVX_Vector *)in_q0, (const HVX_Vector *)in_q1,
        (const HVX_Vector *)in_q2, (const HVX_Vector *)in_q3,
        (const HVX_Vector *)in_sc, (const HVX_Vector *)in_sum
    };
    host_old_q2g32_gemv_ref(down_qs, down_sc, hs, inter, &d_act, exp_dst, sc_pad64);
}

static void host_old_q2g64_expert_ref(
    const uint8_t *gate_qs, const uint16_t *gate_sc,
    const uint8_t *up_qs,   const uint16_t *up_sc,
    const uint8_t *down_qs, const uint16_t *down_sc,
    uint32_t hs, uint32_t inter, uint32_t exps_had_log2,
    const q2e_act_g64_t *g_act,
    float *gate_buf, float *up_buf, float *exp_dst, uint64_t *sc_pad64
) {
    host_old_q2g64_gemv_ref(gate_qs, gate_sc, inter, hs, g_act, gate_buf, sc_pad64);
    host_old_q2g64_gemv_ref(up_qs,   up_sc,   inter, hs, g_act, up_buf,   sc_pad64);

    int8_t in_q0[256] __attribute__((aligned(128)));
    int8_t in_q1[256] __attribute__((aligned(128)));
    int8_t in_q2[256] __attribute__((aligned(128)));
    int8_t in_q3[256] __attribute__((aligned(128)));
    uint16_t in_sc[64] __attribute__((aligned(128)));
    int32_t in_sum_e[32] __attribute__((aligned(128)));
    int32_t in_sum_o[32] __attribute__((aligned(128)));
    hvx_quantize_act_q2g64_range(
        gate_buf, up_buf, 1u, exps_had_log2, 0u, inter >> 9,
        (HVX_Vector *)in_q0, (HVX_Vector *)in_q1, (HVX_Vector *)in_q2, (HVX_Vector *)in_q3,
        in_sc, in_sum_e, in_sum_o
    );
    hvx_quantize_act_q2g64_pad_tail(inter, in_sc, in_sum_e, in_sum_o);
    q2e_act_g64_t d_act = {
        (const HVX_Vector *)in_q0, (const HVX_Vector *)in_q1,
        (const HVX_Vector *)in_q2, (const HVX_Vector *)in_q3,
        (const HVX_Vector *)in_sc, (const HVX_Vector *)in_sum_e, (const HVX_Vector *)in_sum_o
    };
    host_old_q2g64_gemv_ref(down_qs, down_sc, hs, inter, &d_act, exp_dst, sc_pad64);
}

static void host_fill_q2_matrix_mode(
    uint8_t *qs, uint16_t *sc, uint32_t rows, uint32_t cols,
    uint32_t is_g64, uint32_t mode, uint32_t seed
) {
    uint32_t q_bytes = rows * (cols >> 2);
    uint32_t n_sc = rows * (is_g64 ? (cols >> 6) : (cols >> 5));
    if (mode == 0u) {
        host_fill_q2_matrix(qs, sc, rows, cols, is_g64, seed);
    } else if (mode == 1u) {
        memset(qs, 0, q_bytes);
        memset(sc, 0, (size_t)n_sc * 2u);
    } else if (mode == 2u) {
        static const uint16_t ext_sc[8] = {
            0x4C00u,
            0xCC00u,
            0x0001u,
            0x8001u,
            0x8000u,
            0x0000u,
            0x3C00u,
            0xBC00u
        };
        for (uint32_t i = 0; i < q_bytes; i++) {
            qs[i] = ((i + seed) & 1u) ? 0xFFu : 0x00u;
        }
        for (uint32_t g = 0; g < n_sc; g++) {
            sc[g] = ext_sc[(g + seed) & 7u];
        }
    } else {
        uint32_t st = seed ^ 0xA5A55A5Au;
        for (uint32_t i = 0; i < q_bytes; i++) {
            st = st * 1664525u + 1013904223u;
            qs[i] = (uint8_t)(st >> 24);
        }
        for (uint32_t g = 0; g < n_sc; g++) {
            float sign = (g & 1u) ? -1.0f : 1.0f;
            float mag = ((g & 3u) < 2u) ? 4.0f : 0.0005f;
            sc[g] = f32_to_f16_bits(sign * mag);
        }
    }
}

static void host_fill_act_mode(float *x, uint32_t cols, uint32_t mode, uint32_t seed) {
    if (mode == 0u) {
        for (uint32_t i = 0; i < cols; i++) {
            x[i] = sinf((float)(i + seed) * 0.13f) * 0.35f + cosf((float)(i + seed) * 0.037f) * 0.15f;
        }
    } else if (mode == 1u) {
        memset(x, 0, (size_t)cols * sizeof(float));
    } else if (mode == 2u) {
        for (uint32_t i = 0; i < cols; i++) {
            if ((i & 31u) == 0u) x[i] = ((i & 32u) ? -120.0f : 120.0f);
            else if ((i & 31u) == 1u) x[i] = ((i & 64u) ? -1e-4f : 1e-4f);
            else x[i] = ((i & 1u) ? -1.0f : 1.0f) * 0.5f;
        }
    } else {
        for (uint32_t i = 0; i < cols; i++) {
            uint32_t lane = i & 31u;
            if (lane == 0u) x[i] = 10.0f;
            else if (lane == 1u) x[i] = -10.0f;
            else x[i] = 0.0f;
        }
    }
}

static int run_q2_experts_self_test(void) {
    uint64_t __attribute__((aligned(128))) pad64[16];
    uint32_t total_cases = 0u;
    float worst_cpu_g32 = 0.0f;
    float worst_cpu_g64 = 0.0f;

    const uint32_t gemv_cols[] = { 512u, 1024u, 1536u, 2048u, 2560u };
    const uint32_t gemv_rows[] = { 1u, 3u, 4u, 7u, 8u, 9u, 31u, 32u, 33u, 35u, 39u, 64u, 65u };
    for (uint32_t is_g64 = 0u; is_g64 < 2u; is_g64++) {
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
            int32_t *xse = (int32_t *)xaligned_alloc(128, (size_t)(pad_g >> 1) * 4u);
            int32_t *xso = (int32_t *)xaligned_alloc(128, (size_t)(pad_g >> 1) * 4u);

            for (size_t ri = 0; ri < sizeof(gemv_rows) / sizeof(gemv_rows[0]); ri++) {
                uint32_t rows = gemv_rows[ri];
                uint32_t q_bytes = rows * (cols >> 2);
                uint32_t sc_off = (q_bytes + 127u) & ~127u;
                uint32_t sc_row_bytes = is_g64 ? ((cols >> 6) << 1) : ((cols >> 5) << 1);
                size_t exact_mat_bytes = (size_t)sc_off + (size_t)rows * sc_row_bytes;

                host_guard_buf_t g_mat = host_alloc_guarded_blob(exact_mat_bytes);
                uint8_t *qs = g_mat.ptr;
                uint16_t *sc = (uint16_t *)(g_mat.ptr + sc_off);

                uint32_t *y_new_buf = (uint32_t *)malloc((rows + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
                float *y_old = (float *)malloc((size_t)rows * sizeof(float));
                float *y_cpu = (float *)malloc((size_t)rows * sizeof(float));

                uint32_t n_modes = (rows == 32u || rows == 35u || rows == 64u) ? 4u : 2u;
                for (uint32_t mode = 0u; mode < n_modes; mode++) {
                    uint32_t seed = 100u * is_g64 + 17u * (uint32_t)ci + 7u * (uint32_t)ri + mode;
                    host_fill_q2_matrix_mode(qs, sc, rows, cols, is_g64, mode, seed);
                    host_fill_act_mode(x, cols, mode, seed + 3u);
                    host_fill_canary(y_new_buf, rows);
                    float *y_new = (float *)(y_new_buf + HOST_CANARY_FLOATS);

                    if (!is_g64) {
                        hvx_quantize_act_q2g32_range(
                            x, NULL, 0u, 0u, 0u, n_hvx,
                            (HVX_Vector *)xq0, (HVX_Vector *)xq1, (HVX_Vector *)xq2, (HVX_Vector *)xq3,
                            xsc, xsum
                        );
                        for (uint32_t g = n_g32; g < pad_g; g++) { xsc[g] = 0u; xsum[g] = 0; }
                        q2e_act_g32_t act = {
                            (const HVX_Vector *)xq0, (const HVX_Vector *)xq1,
                            (const HVX_Vector *)xq2, (const HVX_Vector *)xq3,
                            (const HVX_Vector *)xsc, (const HVX_Vector *)xsum
                        };
                        host_old_q2g32_gemv_ref(qs, sc, rows, cols, &act, y_old, pad64);
                        q2e_dispatch_q2g32_gemv(qs, sc, rows, cols, &act, y_new, pad64, NULL);
                    } else {
                        hvx_quantize_act_q2g64_range(
                            x, NULL, 0u, 0u, 0u, n_hvx,
                            (HVX_Vector *)xq0, (HVX_Vector *)xq1, (HVX_Vector *)xq2, (HVX_Vector *)xq3,
                            xsc, xse, xso
                        );
                        hvx_quantize_act_q2g64_pad_tail(cols, xsc, xse, xso);
                        q2e_act_g64_t act = {
                            (const HVX_Vector *)xq0, (const HVX_Vector *)xq1,
                            (const HVX_Vector *)xq2, (const HVX_Vector *)xq3,
                            (const HVX_Vector *)xsc, (const HVX_Vector *)xse, (const HVX_Vector *)xso
                        };
                        host_old_q2g64_gemv_ref(qs, sc, rows, cols, &act, y_old, pad64);
                        q2e_dispatch_q2g64_gemv(qs, sc, rows, cols, &act, y_new, pad64, NULL);
                    }

                    if (host_check_canary(y_new_buf, rows, "q2e_gemv") != 0) return 1;
                    for (uint32_t r = 0; r < rows; r++) {
                        uint32_t b_old, b_new;
                        memcpy(&b_old, &y_old[r], 4);
                        memcpy(&b_new, &y_new[r], 4);
                        if (b_old != b_new) {
                            fprintf(stderr, "Q2E GEMV BIT MISMATCH g64=%u [%ux%u] mode=%u r=%u: old=0x%08x (%g) new=0x%08x (%g)\n",
                                is_g64, rows, cols, mode, r, b_old, y_old[r], b_new, y_new[r]);
                            return 2;
                        }
                    }

                    if (mode == 0u) {
                        cpu_q2_gemv_ref(qs, sc, rows, cols, is_g64, 0u, x, y_cpu);
                        float max_d = 0.0f;
                        for (uint32_t r = 0; r < rows; r++) {
                            float d = fabsf(y_new[r] - y_cpu[r]);
                            if (d > max_d) max_d = d;
                        }
                        if (!is_g64 && max_d > worst_cpu_g32) worst_cpu_g32 = max_d;
                        if (is_g64 && max_d > worst_cpu_g64) worst_cpu_g64 = max_d;
                        if (max_d > 0.0006f) {
                            fprintf(stderr, "Q2E GEMV CPU TOL FAIL g64=%u [%ux%u]: max_diff=%.6f > 0.0006\n",
                                is_g64, rows, cols, max_d);
                            return 3;
                        }
                    }
                    total_cases++;
                }

                free(y_new_buf); free(y_old); free(y_cpu);
                host_free_guarded_blob(g_mat);
            }
            free(x); free(xq0); free(xq1); free(xq2); free(xq3);
            free(xsc); free(xsum); free(xse); free(xso);
        }
    }

    const struct { uint32_t hs; uint32_t inter; } exp_shapes[] = {
        { 2048u, 512u },
        { 1024u, 512u },
        { 2048u, 1024u },
        { 1536u, 512u },
    };
    const uint32_t had_modes[] = { 0u, 6u, 7u };

    for (uint32_t is_g64 = 0u; is_g64 < 2u; is_g64++) {
        for (size_t si = 0; si < sizeof(exp_shapes) / sizeof(exp_shapes[0]); si++) {
            uint32_t hs = exp_shapes[si].hs;
            uint32_t inter = exp_shapes[si].inter;
            uint32_t g_q_bytes = inter * (hs >> 2);
            uint32_t g_sc_off = (g_q_bytes + 127u) & ~127u;
            uint32_t g_sc_bytes = inter * (is_g64 ? ((hs >> 6) << 1) : ((hs >> 5) << 1));
            uint32_t gate_bytes = (g_sc_off + g_sc_bytes + 127u) & ~127u;
            uint32_t up_bytes = gate_bytes;
            uint32_t d_q_bytes = hs * (inter >> 2);
            uint32_t d_sc_off = (d_q_bytes + 127u) & ~127u;
            uint32_t d_sc_bytes = hs * (is_g64 ? ((inter >> 6) << 1) : ((inter >> 5) << 1));
            size_t exact_exp_bytes = (size_t)gate_bytes + (size_t)up_bytes + (size_t)d_sc_off + (size_t)d_sc_bytes;

            host_guard_buf_t g_blob = host_alloc_guarded_blob(exact_exp_bytes);
            uint8_t *base = g_blob.ptr;
            uint8_t *gate_qs = base;
            uint16_t *gate_sc = (uint16_t *)(base + g_sc_off);
            uint8_t *up_qs = base + gate_bytes;
            uint16_t *up_sc = (uint16_t *)(up_qs + g_sc_off);
            uint8_t *down_qs = up_qs + up_bytes;
            uint16_t *down_sc = (uint16_t *)(down_qs + d_sc_off);

            uint32_t g_n_hvx = hs >> 9;
            uint32_t g_n_g32 = hs >> 5;
            uint32_t g_pad_g = (g_n_g32 + 63u) & ~63u;
            float *x = (float *)xaligned_alloc(128, (size_t)hs * sizeof(float));
            int8_t *xq0 = (int8_t *)xaligned_alloc(128, (size_t)g_n_hvx * 128u);
            int8_t *xq1 = (int8_t *)xaligned_alloc(128, (size_t)g_n_hvx * 128u);
            int8_t *xq2 = (int8_t *)xaligned_alloc(128, (size_t)g_n_hvx * 128u);
            int8_t *xq3 = (int8_t *)xaligned_alloc(128, (size_t)g_n_hvx * 128u);
            uint16_t *xsc = (uint16_t *)xaligned_alloc(128, (size_t)g_pad_g * 2u);
            int32_t *xsum = (int32_t *)xaligned_alloc(128, (size_t)g_pad_g * 4u);
            int32_t *xse = (int32_t *)xaligned_alloc(128, (size_t)(g_pad_g >> 1) * 4u);
            int32_t *xso = (int32_t *)xaligned_alloc(128, (size_t)(g_pad_g >> 1) * 4u);

            uint32_t *gbuf_c = (uint32_t *)xaligned_alloc(128, (inter + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
            uint32_t *ubuf_c = (uint32_t *)xaligned_alloc(128, (inter + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
            uint32_t *dst_c  = (uint32_t *)xaligned_alloc(128, (hs + 2u * HOST_CANARY_FLOATS) * sizeof(uint32_t));
            float *gbuf_old  = (float *)xaligned_alloc(128, (size_t)inter * sizeof(float));
            float *ubuf_old  = (float *)xaligned_alloc(128, (size_t)inter * sizeof(float));
            float *dst_old   = (float *)xaligned_alloc(128, (size_t)hs * sizeof(float));

            for (size_t hi = 0; hi < sizeof(had_modes) / sizeof(had_modes[0]); hi++) {
                uint32_t had = had_modes[hi];
                uint32_t n_modes = (si == 0u) ? 4u : 2u;
                for (uint32_t mode = 0u; mode < n_modes; mode++) {
                    uint32_t seed = 500u * is_g64 + 41u * (uint32_t)si + 13u * (uint32_t)hi + mode;
                    host_fill_q2_matrix_mode(gate_qs, gate_sc, inter, hs, is_g64, mode, seed + 1u);
                    host_fill_q2_matrix_mode(up_qs,   up_sc,   inter, hs, is_g64, mode, seed + 2u);
                    host_fill_q2_matrix_mode(down_qs, down_sc, hs, inter, is_g64, mode, seed + 3u);
                    host_fill_act_mode(x, hs, mode, seed + 4u);

                    host_fill_canary(gbuf_c, inter);
                    host_fill_canary(ubuf_c, inter);
                    host_fill_canary(dst_c, hs);
                    float *gbuf_new = (float *)(gbuf_c + HOST_CANARY_FLOATS);
                    float *ubuf_new = (float *)(ubuf_c + HOST_CANARY_FLOATS);
                    float *dst_new  = (float *)(dst_c  + HOST_CANARY_FLOATS);

                    if (!is_g64) {
                        hvx_quantize_act_q2g32_range(
                            x, NULL, 0u, had, 0u, g_n_hvx,
                            (HVX_Vector *)xq0, (HVX_Vector *)xq1, (HVX_Vector *)xq2, (HVX_Vector *)xq3,
                            xsc, xsum
                        );
                        for (uint32_t g = g_n_g32; g < g_pad_g; g++) { xsc[g] = 0u; xsum[g] = 0; }
                        q2e_act_g32_t g_act = {
                            (const HVX_Vector *)xq0, (const HVX_Vector *)xq1,
                            (const HVX_Vector *)xq2, (const HVX_Vector *)xq3,
                            (const HVX_Vector *)xsc, (const HVX_Vector *)xsum
                        };
                        host_old_q2g32_expert_ref(gate_qs, gate_sc, up_qs, up_sc, down_qs, down_sc, hs, inter, had, &g_act, gbuf_old, ubuf_old, dst_old, pad64);
                        q2e_run_one_q2g32_expert(gate_qs, gate_sc, up_qs, up_sc, down_qs, down_sc, hs, inter, had, &g_act, gbuf_new, ubuf_new, dst_new, pad64, NULL, NULL);
                    } else {
                        hvx_quantize_act_q2g64_range(
                            x, NULL, 0u, had, 0u, g_n_hvx,
                            (HVX_Vector *)xq0, (HVX_Vector *)xq1, (HVX_Vector *)xq2, (HVX_Vector *)xq3,
                            xsc, xse, xso
                        );
                        hvx_quantize_act_q2g64_pad_tail(hs, xsc, xse, xso);
                        q2e_act_g64_t g_act = {
                            (const HVX_Vector *)xq0, (const HVX_Vector *)xq1,
                            (const HVX_Vector *)xq2, (const HVX_Vector *)xq3,
                            (const HVX_Vector *)xsc, (const HVX_Vector *)xse, (const HVX_Vector *)xso
                        };
                        host_old_q2g64_expert_ref(gate_qs, gate_sc, up_qs, up_sc, down_qs, down_sc, hs, inter, had, &g_act, gbuf_old, ubuf_old, dst_old, pad64);
                        q2e_run_one_q2g64_expert(gate_qs, gate_sc, up_qs, up_sc, down_qs, down_sc, hs, inter, had, &g_act, gbuf_new, ubuf_new, dst_new, pad64, NULL, NULL);
                    }

                    if (host_check_canary(gbuf_c, inter, "q2e_exp_gate_buf") != 0) return 4;
                    if (host_check_canary(ubuf_c, inter, "q2e_exp_up_buf")   != 0) return 4;
                    if (host_check_canary(dst_c,  hs,    "q2e_exp_dst")      != 0) return 4;
                    for (uint32_t r = 0; r < hs; r++) {
                        uint32_t b_old, b_new;
                        memcpy(&b_old, &dst_old[r], 4);
                        memcpy(&b_new, &dst_new[r], 4);
                        if (b_old != b_new) {
                            fprintf(stderr, "Q2E EXPERT BIT MISMATCH g64=%u hs=%u inter=%u had=%u mode=%u r=%u: old=0x%08x (%g) new=0x%08x (%g)\n",
                                is_g64, hs, inter, had, mode, r, b_old, dst_old[r], b_new, dst_new[r]);
                            return 5;
                        }
                    }
                    total_cases++;
                }
            }

            free(x); free(xq0); free(xq1); free(xq2); free(xq3);
            free(xsc); free(xsum); free(xse); free(xso);
            free(gbuf_c); free(ubuf_c); free(dst_c);
            free(gbuf_old); free(ubuf_old); free(dst_old);
            host_free_guarded_blob(g_blob);
        }
    }

    printf("Q2_EXPERTS_SELF_TEST PASS: %u cases (0-BIT EXACT vs legacy + PROT_NONE blob-end guards + canaries | worst_cpu_g32=%.6f worst_cpu_g64=%.6f)\n",
        total_cases, worst_cpu_g32, worst_cpu_g64);
    return 0;
}

