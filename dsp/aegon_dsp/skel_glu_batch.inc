// Batched gate + up + GLU + FWHT + quantize, for Q4 and Q3, plain and striped.
// Part of aegon_dsp_skel.c, included there in order.

// ============================================================================
// Fused Batched Gate+Up+GeGLU/SwiGLU+FWHT+Quant (B = 2..4 SpecVerify hot path!)
//
// Eliminates 2 thread-pool barriers/layer AND 100% of intermediate mlp_gate_b /
// mlp_up_b L2 write+read traffic (640 KB/layer on Gemma 4 E4B B=4!).
// Uses disjoint VTCM staging slots [dst_t_off .. dst_t_off + batch - 1] when
// dst_dtype shares the input activation bank, then copies in ~0.25 us after barrier.
// Thread boundaries align to 16 groups (512 rows) for zero VTCM false sharing.
// ============================================================================
static float g_glu_b_tmp[MAX_WORKERS][2][4u * 128u] __attribute__((aligned(128)));

__attribute__((noinline))
static void hvx_glu_fwht_quant_store_block_batch(
    const float * __restrict g_blk,
    const float * __restrict u_blk,
    uint32_t blk_stride,
    uint32_t batch,
    uint32_t g,
    uint32_t ng,
    uint32_t is_silu,
    uint32_t dst_dtype,
    uint32_t dst_had_log2,
    uint32_t dst_t_off
) {
    for (uint32_t t = 0; t < batch; t++) {
        const float *gt = g_blk + (size_t)t * blk_stride;
        const float *ut = u_blk + (size_t)t * blk_stride;
        HVX_Vector v[4];
        for (uint32_t k = 0; k < ng; k++) {
            HVX_Vector vg = *(const HVX_Vector *)(gt + (k << 5));
            HVX_Vector vu = *(const HVX_Vector *)(ut + (k << 5));
            v[k] = is_silu
                ? Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_silu_fast(vg), vu))
                : Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_gelu_tanh(vg), vu));
        }
        if (ng == 4u) {
            hvx_fwht_apply4(&v[0], &v[1], &v[2], &v[3], dst_had_log2);
        } else if (ng == 2u && dst_had_log2 == 6u) {
            hvx_fwht64_pair(&v[0], &v[1]);
        }

        uint32_t td = dst_t_off + t;
        if (dst_dtype == MAT_DTYPE_Q3_G32) {
            uint8_t *base = (uint8_t *)(g_ctx.xb_q3_vtcm + (size_t)td * XB_Q3_STRIDE_BYTES);
            for (uint32_t k = 0; k < ng; k++) {
                uint32_t gk = g + k;
                uint32_t g16 = gk >> 4, r16 = gk & 15u;
                uint8_t *vbase = base + (g16 << 9);
                HVX_Vector vb = hvx_quant_group32_q3_vec(v[k], &g_xb_q3_sc[td][gk], &g_xb_q3_sum_x7[td][gk]);
                hvx_store_group32_q3(
                    vb,
                    (uint32_t *)(vbase +   0u + (r16 << 3)),
                    (uint32_t *)(vbase + 128u + (r16 << 3)),
                    (uint32_t *)(vbase + 256u + (r16 << 3)),
                    (uint32_t *)(vbase + 384u + (r16 << 3))
                );
            }
        } else {
            uint8_t *base = (uint8_t *)(g_ctx.xb_lohi_vtcm + (size_t)td * XB_LOHI_STRIDE_BYTES);
            for (uint32_t k = 0; k < ng; k++) {
                uint32_t gk = g + k;
                uint32_t g8 = gk >> 3, r8 = gk & 7u;
                uint8_t *vbase = base + (g8 << 8);
                HVX_Vector vb = hvx_quant_group32_vec(v[k], &g_xb_sc[td][gk], NULL, &g_xb_sum[td][gk]);
                hvx_store_group32_lohi(
                    vb,
                    (uint32_t *)(vbase +   0u + (r8 << 4)),
                    (uint32_t *)(vbase + 128u + (r8 << 4))
                );
            }
        }
    }
}

static inline void hvx_glu_pad_dst_tail_batch(
    uint32_t n_row_groups, uint32_t batch, uint32_t dst_dtype, uint32_t dst_t_off
) {
    uint32_t pad_end = (n_row_groups + 63u) & ~63u;
    for (uint32_t t = 0; t < batch; t++) {
        uint32_t td = dst_t_off + t;
        if (dst_dtype == MAT_DTYPE_Q3_G32) {
            for (uint32_t pg = n_row_groups; pg < pad_end; pg++) {
                g_xb_q3_sc[td][pg] = 0;
                g_xb_q3_sum_x7[td][pg] = 0;
            }
        } else {
            for (uint32_t pg = n_row_groups; pg < pad_end; pg++) {
                g_xb_sc[td][pg] = 0;
                g_xb_sum[td][pg] = 0;
            }
        }
    }
}

static void hvx_glu_commit_dst_batch(
    uint32_t n_row_groups, uint32_t batch, uint32_t dst_dtype, uint32_t dst_t_off
) {
    if (dst_t_off == 0u) return;
    uint32_t pad_end = (n_row_groups + 63u) & ~63u;
    if (dst_dtype == MAT_DTYPE_Q3_G32) {
        uint32_t n_vecs = ((n_row_groups + 15u) >> 4) << 2;
        for (uint32_t t = 0; t < batch; t++) {
            uint32_t td = dst_t_off + t;
            const HVX_Vector *src = (const HVX_Vector *)(g_ctx.xb_q3_vtcm + (size_t)td * XB_Q3_STRIDE_BYTES);
            HVX_Vector *dst = (HVX_Vector *)(g_ctx.xb_q3_vtcm + (size_t)t * XB_Q3_STRIDE_BYTES);
            for (uint32_t v = 0; v < n_vecs; v++) dst[v] = src[v];
            __builtin_memcpy(g_xb_q3_sc[t],     g_xb_q3_sc[td],     (size_t)pad_end * sizeof(uint16_t));
            __builtin_memcpy(g_xb_q3_sum_x7[t], g_xb_q3_sum_x7[td], (size_t)pad_end * sizeof(int32_t));
        }
    } else {
        uint32_t n_vecs = ((n_row_groups + 7u) >> 3) << 1;
        for (uint32_t t = 0; t < batch; t++) {
            uint32_t td = dst_t_off + t;
            const HVX_Vector *src = (const HVX_Vector *)(g_ctx.xb_lohi_vtcm + (size_t)td * XB_LOHI_STRIDE_BYTES);
            HVX_Vector *dst = (HVX_Vector *)(g_ctx.xb_lohi_vtcm + (size_t)t * XB_LOHI_STRIDE_BYTES);
            for (uint32_t v = 0; v < n_vecs; v++) dst[v] = src[v];
            __builtin_memcpy(g_xb_sc[t],  g_xb_sc[td],  (size_t)pad_end * sizeof(uint16_t));
            __builtin_memcpy(g_xb_sum[t], g_xb_sum[td], (size_t)pad_end * sizeof(int32_t));
        }
    }
}

// Shared l2fetch batched Q4_G32 fused gate+up+GLU+FWHT+quant over row-groups [g_start..g_end).
__attribute__((noinline))
static void run_q4_gemm_glu_quant_b_range(
    const gemv_glu_job_t *gj, uint32_t g_start, uint32_t g_end, uint32_t unit_g, uint32_t tid
) {
    if (g_start >= g_end) return;
    uint32_t rows = gj->rows;
    uint32_t cols = gj->cols;
    uint32_t batch = gj->batch;
    uint32_t q_stride = cols >> 1;
    uint32_t n_col_groups = cols >> 5;
    uint32_t sc_row_bytes = n_col_groups << 1;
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
    uint32_t r_safe_limit = rows;
    if (rem_hvx > 0u) {
        uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
        r_safe_limit = (rows > tail_safe) ? (rows - tail_safe) : 0u;
    }

    float *g_blk = g_glu_b_tmp[tid][0];
    float *u_blk = g_glu_b_tmp[tid][1];
    uint32_t blk_rows = unit_g << 5;

    {
        uint32_t r_first = g_start << 5;
        l2fetch_1d(gj->gate_qs + (size_t)r_first * q_stride,     blk_rows * q_stride);
        l2fetch_1d(gj->gate_sc + (size_t)r_first * n_col_groups, blk_rows * sc_row_bytes);
    }

    for (uint32_t g = g_start; g < g_end; g += unit_g) {
        uint32_t r_base = g << 5;
        uint32_t r_fast_local = (r_base + blk_rows <= r_safe_limit)
            ? blk_rows
            : ((r_safe_limit > r_base) ? (r_safe_limit - r_base) : 0u);
        size_t q_off = (size_t)r_base * q_stride;
        size_t s_off = (size_t)r_base * n_col_groups;

        l2fetch_1d(gj->up_qs + q_off, blk_rows * q_stride);
        l2fetch_1d(gj->up_sc + s_off, blk_rows * sc_row_bytes);
        run_q4_gemm_batch_range_core(
            gj->gate_qs + q_off, gj->gate_sc + s_off, g_blk, blk_rows, 0u, blk_rows, r_fast_local,
            cols, batch, v_tail_mask, sc_pad64, tid, 0u
        );

        if (g + unit_g < g_end) {
            uint32_t r_next = (g + unit_g) << 5;
            l2fetch_1d(gj->gate_qs + (size_t)r_next * q_stride,     blk_rows * q_stride);
            l2fetch_1d(gj->gate_sc + (size_t)r_next * n_col_groups, blk_rows * sc_row_bytes);
        }
        run_q4_gemm_batch_range_core(
            gj->up_qs + q_off, gj->up_sc + s_off, u_blk, blk_rows, 0u, blk_rows, r_fast_local,
            cols, batch, v_tail_mask, sc_pad64, tid, 0u
        );

        hvx_glu_fwht_quant_store_block_batch(
            g_blk, u_blk, blk_rows, batch, g, unit_g,
            gj->is_silu, gj->dst_dtype, gj->dst_had_log2, gj->dst_t_off
        );
    }
}

__attribute__((noinline))
static void run_q4_gemm_glu_quant_b_slice(uint32_t tid) {
    const gemv_glu_job_t *gj = &g_ctx.glu_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t n_row_groups = gj->rows >> 5;
    uint32_t n_g16 = n_row_groups >> 4;
    uint32_t chunk_16 = (n_g16 + nt - 1u) / nt;
    uint32_t g0 = (tid * chunk_16) << 4;
    uint32_t g1 = ((tid + 1u) * chunk_16) << 4;
    if (g0 >= n_row_groups) return;
    if (g1 > n_row_groups) g1 = n_row_groups;

    run_q4_gemm_glu_quant_b_range(gj, g0, g1, 4u, tid);
    if (tid == 0u) hvx_glu_pad_dst_tail_batch(n_row_groups, gj->batch, gj->dst_dtype, gj->dst_t_off);
}

static __attribute__((always_inline)) inline void udma_kick_q4_slot(
    udma_desc_slot_t *bank, uint8_t *slot,
    const uint8_t *qs_all, const uint16_t *sc_all,
    uint32_t r_off, uint32_t take,
    uint32_t q_stride, uint32_t n_col_groups, uint32_t sc_row_bytes,
    uint32_t ctrl_flags
) {
    udma_desc_1d_t *dq = &bank[0].d1;
    udma_desc_1d_t *ds = &bank[1].d1;
    udma_build_1d(dq, ds,   qs_all + (size_t)r_off * q_stride,     slot + 0u,          take * q_stride,     ctrl_flags);
    udma_build_1d(ds, NULL, sc_all + (size_t)r_off * n_col_groups, slot + 96u * 1024u, take * sc_row_bytes, ctrl_flags);
    udma_desc_publish(dq);
    udma_desc_publish(ds);
    udma_start(dq);
}

// Hardware User DMA double-buffered batched Q4_G32 fused gate+up+GeGLU/SwiGLU+FWHT+quant (B=2..4)!
// Alternates full 128 KB VTCM slots between gate (slot 0) and up (slot 1) with 2-desc chains in DDR!
__attribute__((noinline))
static void run_q4_gemm_glu_quant_b_udma_slice(uint32_t tid) {
    const gemv_glu_job_t *gj = &g_ctx.glu_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = gj->rows;
    uint32_t cols = gj->cols;
    uint32_t batch = gj->batch;
    uint32_t n_row_groups = rows >> 5;
    uint32_t n_g16 = n_row_groups >> 4;
    uint32_t chunk_16 = (n_g16 + nt - 1u) / nt;
    uint32_t g0 = (tid * chunk_16) << 4;
    uint32_t g1 = ((tid + 1u) * chunk_16) << 4;
    if (g0 >= n_row_groups) return;
    if (g1 > n_row_groups) g1 = n_row_groups;

    uint32_t unit_g = 4u;
    uint32_t unit_rows = unit_g << 5; // 128 rows
    uint32_t q_stride = cols >> 1;
    uint32_t n_col_groups = cols >> 5;
    uint32_t sc_row_bytes = n_col_groups << 1;

    uint32_t sub_rows = UDMA_DEFAULT_TILE_CAP; // cap at 64 rows (divides 128)
    if (sub_rows > unit_rows) sub_rows = unit_rows;
    while (sub_rows >= 2u) {
        if (sub_rows * q_stride <= 96u * 1024u && sub_rows * sc_row_bytes <= 31u * 1024u) {
            break;
        }
        sub_rows >>= 1;
    }

    if (__atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) != 0u
        || g_ctx.vtcm_bytes < UDMA_VTCM_MIN_BYTES
        || (cols & 255u) != 0u
        || sub_rows < 2u) {
        __atomic_fetch_or(&g_ctx.glu_job.udma_flags, UDMA_STAT_FLAG_FALLBACK, __ATOMIC_RELAXED);
        run_q4_gemm_glu_quant_b_range(gj, g0, g1, unit_g, tid);
        goto done_pad_q4;
    }

    {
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

        uint8_t *slot_gate = g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES;
        uint8_t *slot_up   = slot_gate + UDMA_SLOT_BYTES;
        udma_desc_slot_t *bank_gate = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 0u;
        udma_desc_slot_t *bank_up   = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 4u;

        uint32_t ctrl_flags = udma_mode_ctrl_flags(gj->udma_mode);
        uint32_t dm_st = 0u;
        uint32_t sw_flags = UDMA_STAT_FLAG_USED;

        float *g_blk = g_glu_b_tmp[tid][0];
        float *u_blk = g_glu_b_tmp[tid][1];

        uint32_t r0 = g0 << 5;
        uint32_t r1 = g1 << 5;
        uint32_t r_cur = r0;
        uint32_t take_cur = (r1 - r_cur) < sub_rows ? (r1 - r_cur) : sub_rows;

        udma_kick_q4_slot(
            bank_gate, slot_gate, gj->gate_qs, gj->gate_sc,
            r_cur, take_cur, q_stride, n_col_groups, sc_row_bytes, ctrl_flags
        );

        while (r_cur < r1) {
            uint32_t dm_raw = 0u;
            int rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
            dm_st |= dm_raw;
            if (rc != UDMA_OK) {
                sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
                __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
                run_q4_gemm_glu_quant_b_range(gj, (r_cur & ~(unit_rows - 1u)) >> 5, g1, unit_g, tid);
                break;
            }
            udma_kick_q4_slot(
                bank_up, slot_up, gj->up_qs, gj->up_sc,
                r_cur, take_cur, q_stride, n_col_groups, sc_row_bytes, ctrl_flags
            );
            uint32_t acc_off = r_cur & (unit_rows - 1u);
            run_q4_gemm_batch_range_core(
                slot_gate + 0u, (const uint16_t *)(slot_gate + 96u * 1024u),
                g_blk + acc_off, unit_rows, 0u, take_cur, take_cur,
                cols, batch, v_tail_mask, sc_pad64, tid, 0u
            );

            dm_raw = 0u;
            rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
            dm_st |= dm_raw;
            if (rc != UDMA_OK) {
                sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
                __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
                run_q4_gemm_glu_quant_b_range(gj, (r_cur & ~(unit_rows - 1u)) >> 5, g1, unit_g, tid);
                break;
            }
            uint32_t r_next = r_cur + take_cur;
            uint32_t take_next = 0u;
            if (r_next < r1) {
                take_next = (r1 - r_next) < sub_rows ? (r1 - r_next) : sub_rows;
                udma_kick_q4_slot(
                    bank_gate, slot_gate, gj->gate_qs, gj->gate_sc,
                    r_next, take_next, q_stride, n_col_groups, sc_row_bytes, ctrl_flags
                );
            }
            run_q4_gemm_batch_range_core(
                slot_up + 0u, (const uint16_t *)(slot_up + 96u * 1024u),
                u_blk + acc_off, unit_rows, 0u, take_cur, take_cur,
                cols, batch, v_tail_mask, sc_pad64, tid, 0u
            );
            if (acc_off + take_cur == unit_rows) {
                hvx_glu_fwht_quant_store_block_batch(
                    g_blk, u_blk, unit_rows, batch, (r_cur + take_cur - unit_rows) >> 5, unit_g,
                    gj->is_silu, gj->dst_dtype, gj->dst_had_log2, gj->dst_t_off
                );
            }
            r_cur = r_next;
            take_cur = take_next;
        }

        __atomic_fetch_or(&g_ctx.glu_job.udma_status, dm_st, __ATOMIC_RELAXED);
        __atomic_fetch_or(&g_ctx.glu_job.udma_flags, sw_flags, __ATOMIC_RELAXED);
    }

done_pad_q4:
    if (tid == 0u) hvx_glu_pad_dst_tail_batch(n_row_groups, batch, gj->dst_dtype, gj->dst_t_off);
}

// Shared l2fetch batched Q3_G32 fused gate+up+GLU+FWHT+quant over row-groups [g_start..g_end).
__attribute__((noinline))
static void run_q3_gemm_glu_quant_b_range(
    const q3_gemv_glu_job_t *gj, uint32_t g_start, uint32_t g_end, uint32_t unit_g, uint32_t tid
) {
    if (g_start >= g_end) return;
    uint32_t rows = gj->rows;
    uint32_t cols = gj->cols;
    uint32_t batch = gj->batch;
    uint32_t lo2_stride = cols >> 2;
    uint32_t hi1_stride = cols >> 3;
    uint32_t n_col_groups = cols >> 5;
    uint32_t sc_row_bytes = n_col_groups << 1;
    uint32_t rem = (cols >> 9) & 3u;
    uint64_t *pad64 = (uint64_t *)g_ctx.thr_out_v[tid];

    uint32_t r_safe_limit = rows;
    if (rem > 0u) {
        uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
        r_safe_limit = (rows > tail_safe) ? (rows - tail_safe) : 0u;
    }

    float *g_blk = g_glu_b_tmp[tid][0];
    float *u_blk = g_glu_b_tmp[tid][1];
    uint32_t blk_rows = unit_g << 5;

    {
        uint32_t r_first = g_start << 5;
        l2fetch_1d(gj->gate_lo2 + (size_t)r_first * lo2_stride,   blk_rows * lo2_stride);
        l2fetch_1d(gj->gate_hi1 + (size_t)r_first * hi1_stride,   blk_rows * hi1_stride);
        l2fetch_1d(gj->gate_sc  + (size_t)r_first * n_col_groups, blk_rows * sc_row_bytes);
    }

    for (uint32_t g = g_start; g < g_end; g += unit_g) {
        uint32_t r_base = g << 5;
        uint32_t r_fast_local = (r_base + blk_rows <= r_safe_limit)
            ? blk_rows
            : ((r_safe_limit > r_base) ? (r_safe_limit - r_base) : 0u);
        size_t lo_off = (size_t)r_base * lo2_stride;
        size_t hi_off = (size_t)r_base * hi1_stride;
        size_t sc_off = (size_t)r_base * n_col_groups;

        l2fetch_1d(gj->up_lo2 + lo_off, blk_rows * lo2_stride);
        l2fetch_1d(gj->up_hi1 + hi_off, blk_rows * hi1_stride);
        l2fetch_1d(gj->up_sc  + sc_off, blk_rows * sc_row_bytes);
        run_q3_gemm_batch_range_core(
            gj->gate_lo2 + lo_off, gj->gate_hi1 + hi_off, gj->gate_sc + sc_off,
            g_blk, blk_rows, 0u, blk_rows, r_fast_local, cols, batch, pad64, 0u
        );

        if (g + unit_g < g_end) {
            uint32_t r_next = (g + unit_g) << 5;
            l2fetch_1d(gj->gate_lo2 + (size_t)r_next * lo2_stride,   blk_rows * lo2_stride);
            l2fetch_1d(gj->gate_hi1 + (size_t)r_next * hi1_stride,   blk_rows * hi1_stride);
            l2fetch_1d(gj->gate_sc  + (size_t)r_next * n_col_groups, blk_rows * sc_row_bytes);
        }
        run_q3_gemm_batch_range_core(
            gj->up_lo2 + lo_off, gj->up_hi1 + hi_off, gj->up_sc + sc_off,
            u_blk, blk_rows, 0u, blk_rows, r_fast_local, cols, batch, pad64, 0u
        );

        hvx_glu_fwht_quant_store_block_batch(
            g_blk, u_blk, blk_rows, batch, g, unit_g,
            gj->is_silu, gj->dst_dtype, gj->dst_had_log2, gj->dst_t_off
        );
    }
}

__attribute__((noinline))
static void run_q3_gemm_glu_quant_b_slice(uint32_t tid) {
    const q3_gemv_glu_job_t *gj = &g_ctx.q3_glu_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t n_row_groups = gj->rows >> 5;
    uint32_t n_g16 = n_row_groups >> 4;
    uint32_t chunk_16 = (n_g16 + nt - 1u) / nt;
    uint32_t g0 = (tid * chunk_16) << 4;
    uint32_t g1 = ((tid + 1u) * chunk_16) << 4;
    if (g0 >= n_row_groups) return;
    if (g1 > n_row_groups) g1 = n_row_groups;

    run_q3_gemm_glu_quant_b_range(gj, g0, g1, 4u, tid);
    if (tid == 0u) hvx_glu_pad_dst_tail_batch(n_row_groups, gj->batch, gj->dst_dtype, gj->dst_t_off);
}

// Hardware User DMA double-buffered batched Q3_G32 fused gate+up+GeGLU/SwiGLU+FWHT+quant (B=2..4)!
// Alternates full 128 KB VTCM slots between gate (slot 0) and up (slot 1) with 3-desc chains in DDR!
__attribute__((noinline))
static void run_q3_gemm_glu_quant_b_udma_slice(uint32_t tid) {
    const q3_gemv_glu_job_t *gj = &g_ctx.q3_glu_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = gj->rows;
    uint32_t cols = gj->cols;
    uint32_t batch = gj->batch;
    uint32_t n_row_groups = rows >> 5;
    uint32_t n_g16 = n_row_groups >> 4;
    uint32_t chunk_16 = (n_g16 + nt - 1u) / nt;
    uint32_t g0 = (tid * chunk_16) << 4;
    uint32_t g1 = ((tid + 1u) * chunk_16) << 4;
    if (g0 >= n_row_groups) return;
    if (g1 > n_row_groups) g1 = n_row_groups;

    uint32_t unit_g = 4u;
    uint32_t unit_rows = unit_g << 5; // 128 rows
    uint32_t lo2_stride   = cols >> 2;
    uint32_t hi1_stride   = cols >> 3;
    uint32_t n_col_groups = cols >> 5;
    uint32_t sc_row_bytes = n_col_groups << 1;

    uint32_t sub_rows = UDMA_DEFAULT_TILE_CAP; // cap at 64 rows (divides 128, even!)
    if (sub_rows > unit_rows) sub_rows = unit_rows;
    while (sub_rows >= 2u) {
        if (sub_rows * lo2_stride <= 64u * 1024u
            && sub_rows * hi1_stride <= 32u * 1024u
            && sub_rows * sc_row_bytes <= 31u * 1024u) {
            break;
        }
        sub_rows >>= 1;
    }

    if (__atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) != 0u
        || g_ctx.vtcm_bytes < UDMA_VTCM_MIN_BYTES
        || (cols & 511u) != 0u
        || sub_rows < 2u) {
        __atomic_fetch_or(&g_ctx.q3_glu_job.udma_flags, UDMA_STAT_FLAG_FALLBACK, __ATOMIC_RELAXED);
        run_q3_gemm_glu_quant_b_range(gj, g0, g1, unit_g, tid);
        goto done_pad_q3;
    }

    {
        uint64_t *pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
        uint8_t *slot_gate = g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES;
        uint8_t *slot_up   = slot_gate + UDMA_SLOT_BYTES;
        udma_desc_slot_t *bank_gate = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 0u;
        udma_desc_slot_t *bank_up   = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 4u;

        uint32_t ctrl_flags = udma_mode_ctrl_flags(gj->udma_mode);
        uint32_t dm_st = 0u;
        uint32_t sw_flags = UDMA_STAT_FLAG_USED;

        float *g_blk = g_glu_b_tmp[tid][0];
        float *u_blk = g_glu_b_tmp[tid][1];

        uint32_t r0 = g0 << 5;
        uint32_t r1 = g1 << 5;
        uint32_t r_cur = r0;
        uint32_t take_cur = (r1 - r_cur) < sub_rows ? (r1 - r_cur) : sub_rows;

        udma_kick_q3_slot(
            bank_gate, slot_gate, gj->gate_lo2, gj->gate_hi1, gj->gate_sc,
            r_cur, take_cur, lo2_stride, hi1_stride, n_col_groups, sc_row_bytes, ctrl_flags
        );

        while (r_cur < r1) {
            uint32_t dm_raw = 0u;
            int rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
            dm_st |= dm_raw;
            if (rc != UDMA_OK) {
                sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
                __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
                run_q3_gemm_glu_quant_b_range(gj, (r_cur & ~(unit_rows - 1u)) >> 5, g1, unit_g, tid);
                break;
            }
            udma_kick_q3_slot(
                bank_up, slot_up, gj->up_lo2, gj->up_hi1, gj->up_sc,
                r_cur, take_cur, lo2_stride, hi1_stride, n_col_groups, sc_row_bytes, ctrl_flags
            );
            uint32_t acc_off = r_cur & (unit_rows - 1u);
            run_q3_gemm_batch_range_core(
                slot_gate + 0u, slot_gate + 64u * 1024u, (const uint16_t *)(slot_gate + 96u * 1024u),
                g_blk + acc_off, unit_rows, 0u, take_cur, take_cur,
                cols, batch, pad64, 0u
            );

            dm_raw = 0u;
            rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
            dm_st |= dm_raw;
            if (rc != UDMA_OK) {
                sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
                __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
                run_q3_gemm_glu_quant_b_range(gj, (r_cur & ~(unit_rows - 1u)) >> 5, g1, unit_g, tid);
                break;
            }
            uint32_t r_next = r_cur + take_cur;
            uint32_t take_next = 0u;
            if (r_next < r1) {
                take_next = (r1 - r_next) < sub_rows ? (r1 - r_next) : sub_rows;
                udma_kick_q3_slot(
                    bank_gate, slot_gate, gj->gate_lo2, gj->gate_hi1, gj->gate_sc,
                    r_next, take_next, lo2_stride, hi1_stride, n_col_groups, sc_row_bytes, ctrl_flags
                );
            }
            run_q3_gemm_batch_range_core(
                slot_up + 0u, slot_up + 64u * 1024u, (const uint16_t *)(slot_up + 96u * 1024u),
                u_blk + acc_off, unit_rows, 0u, take_cur, take_cur,
                cols, batch, pad64, 0u
            );
            if (acc_off + take_cur == unit_rows) {
                hvx_glu_fwht_quant_store_block_batch(
                    g_blk, u_blk, unit_rows, batch, (r_cur + take_cur - unit_rows) >> 5, unit_g,
                    gj->is_silu, gj->dst_dtype, gj->dst_had_log2, gj->dst_t_off
                );
            }
            r_cur = r_next;
            take_cur = take_next;
        }

        __atomic_fetch_or(&g_ctx.q3_glu_job.udma_status, dm_st, __ATOMIC_RELAXED);
        __atomic_fetch_or(&g_ctx.q3_glu_job.udma_flags, sw_flags, __ATOMIC_RELAXED);
    }

done_pad_q3:
    if (tid == 0u) hvx_glu_pad_dst_tail_batch(n_row_groups, batch, gj->dst_dtype, gj->dst_t_off);
}

// Store GLU+FWHT+quant block for striped fused GLU jobs:
// - dst_b1_plain != 0: B=1 plain down_proj (writes directly to g_ctx.x_q3 or g_ctx.x_lo/x_hi; disjoint from xb_*_st_vtcm)
// - dst_striped != 0 && dst_dtype == Q4: writes directly to xb_lohi_st_vtcm via hvx_store_group32_lohi_striped (race-free)
// - otherwise: delegates to hvx_glu_fwht_quant_store_block_batch (writes plain xb_lohi_vtcm / xb_q3_vtcm)
__attribute__((noinline))
static void hvx_glu_fwht_quant_store_block_batch_st(
    const float * __restrict g_blk,
    const float * __restrict u_blk,
    uint32_t blk_stride,
    uint32_t batch,
    uint32_t g,
    uint32_t ng,
    uint32_t is_silu,
    uint32_t dst_dtype,
    uint32_t dst_had_log2,
    uint32_t dst_t_off,
    uint32_t dst_b1_plain,
    uint32_t n_row_groups
) {
    for (uint32_t t = 0u; t < batch; t++) {
        const float *gt = g_blk + (size_t)t * blk_stride;
        const float *ut = u_blk + (size_t)t * blk_stride;
        HVX_Vector v[4];
        for (uint32_t k = 0u; k < ng; k++) {
            HVX_Vector vg = *(const HVX_Vector *)(gt + (k << 5));
            HVX_Vector vu = *(const HVX_Vector *)(ut + (k << 5));
            v[k] = is_silu
                ? Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_silu_fast(vg), vu))
                : Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_gelu_tanh(vg), vu));
        }
        if (ng == 4u) {
            hvx_fwht_apply4(&v[0], &v[1], &v[2], &v[3], dst_had_log2);
        } else if (ng == 2u && dst_had_log2 == 6u) {
            hvx_fwht64_pair(&v[0], &v[1]);
        }

        if (dst_b1_plain) {
            if (dst_dtype == MAT_DTYPE_Q3_G32) {
                for (uint32_t k = 0u; k < ng; k++) {
                    uint32_t gk = g + k;
                    uint32_t off = gk << 3;
                    HVX_Vector vb = hvx_quant_group32_q3_vec(v[k], &g_ctx.x_q3_sc_hf[gk], &g_ctx.x_q3_sum_x7[gk]);
                    hvx_store_group32_q3(
                        vb,
                        (uint32_t *)(g_ctx.x_q3[0] + off),
                        (uint32_t *)(g_ctx.x_q3[1] + off),
                        (uint32_t *)(g_ctx.x_q3[2] + off),
                        (uint32_t *)(g_ctx.x_q3[3] + off)
                    );
                }
            } else {
                for (uint32_t k = 0u; k < ng; k++) {
                    uint32_t gk = g + k;
                    uint32_t off = gk << 4;
                    HVX_Vector vb = hvx_quant_group32_vec(v[k], &g_ctx.x_sc_hf[gk], &g_ctx.x_sc_f32[gk], &g_ctx.x_sum_x8[gk]);
                    hvx_store_group32_lohi(vb, (uint32_t *)(g_ctx.x_lo + off), (uint32_t *)(g_ctx.x_hi + off));
                }
            }
        } else {
            uint32_t td = dst_t_off + t;
            HVX_Vector *vout_tok = (HVX_Vector *)(g_ctx.xb_lohi_st_vtcm + (size_t)td * XB_LOHI_STRIDE_BYTES);
            for (uint32_t k = 0u; k < ng; k++) {
                uint32_t gk = g + k;
                HVX_Vector vb = hvx_quant_group32_vec(v[k], &g_xb_sc[td][gk], NULL, &g_xb_sum[td][gk]);
                hvx_store_group32_lohi_striped(vb, vout_tok, gk, n_row_groups);
            }
        }
    }
}

static __attribute__((always_inline)) inline void hvx_glu_fwht_quant_store_block_batch_ex(
    const float * __restrict g_blk,
    const float * __restrict u_blk,
    uint32_t blk_stride,
    uint32_t batch,
    uint32_t g,
    uint32_t ng,
    uint32_t is_silu,
    uint32_t dst_dtype,
    uint32_t dst_had_log2,
    uint32_t dst_t_off,
    uint32_t dst_striped,
    uint32_t dst_b1_plain,
    uint32_t n_row_groups
) {
    if (!dst_b1_plain && !(dst_striped && dst_dtype == MAT_DTYPE_Q4_G32)) {
        hvx_glu_fwht_quant_store_block_batch(
            g_blk, u_blk, blk_stride, batch, g, ng, is_silu, dst_dtype, dst_had_log2, dst_t_off
        );
    } else {
        hvx_glu_fwht_quant_store_block_batch_st(
            g_blk, u_blk, blk_stride, batch, g, ng, is_silu, dst_dtype, dst_had_log2, dst_t_off,
            dst_b1_plain, n_row_groups
        );
    }
}

static inline void hvx_glu_pad_dst_tail_batch_ex(
    uint32_t n_row_groups, uint32_t batch, uint32_t dst_dtype, uint32_t dst_t_off, uint32_t dst_b1_plain
) {
    if (!dst_b1_plain) {
        hvx_glu_pad_dst_tail_batch(n_row_groups, batch, dst_dtype, dst_t_off);
        return;
    }
    uint32_t pad_end = (n_row_groups + 63u) & ~63u;
    if (dst_dtype == MAT_DTYPE_Q3_G32) {
        for (uint32_t pg = n_row_groups; pg < pad_end; pg++) {
            g_ctx.x_q3_sc_hf[pg] = 0;
            g_ctx.x_q3_sum_x7[pg] = 0;
        }
    } else {
        for (uint32_t pg = n_row_groups; pg < pad_end; pg++) {
            g_ctx.x_sc_f32[pg] = 0.0f;
            g_ctx.x_sc_hf[pg] = 0;
            g_ctx.x_sum_x8[pg] = 0;
        }
    }
}

// Post-barrier commit of fused GLU+quant output for striped GLU jobs.
static void hvx_glu_commit_dst_batch_ex(
    uint32_t n_row_groups, uint32_t batch, uint32_t dst_dtype, uint32_t dst_t_off, uint32_t dst_striped, uint32_t dst_b1_plain
) {
    if (dst_b1_plain) return;
    if (!dst_striped) {
        hvx_glu_commit_dst_batch(n_row_groups, batch, dst_dtype, dst_t_off);
        return;
    }
    uint32_t cols_out = n_row_groups << 5;
    uint32_t pad_end = (n_row_groups + 63u) & ~63u;
    if (dst_dtype == MAT_DTYPE_Q3_G32) {
        for (uint32_t t = 0u; t < batch; t++) {
            uint32_t td = dst_t_off + t;
            const uint8_t *src = (const uint8_t *)(g_ctx.xb_q3_vtcm    + (size_t)td * XB_Q3_STRIDE_BYTES);
            uint8_t *dst       = (uint8_t *)(g_ctx.xb_q3_st_vtcm + (size_t)t  * XB_Q3_STRIDE_BYTES);
            q3st_transpose_token_from_q3(src, dst, cols_out);
            if (dst_t_off != 0u) {
                __builtin_memcpy(g_xb_q3_sc[t],     g_xb_q3_sc[td],     (size_t)pad_end * sizeof(uint16_t));
                __builtin_memcpy(g_xb_q3_sum_x7[t], g_xb_q3_sum_x7[td], (size_t)pad_end * sizeof(int32_t));
            }
        }
    } else if (dst_t_off != 0u) {
        // Already stored in word-striped Q4 layout inside xb_lohi_st_vtcm[dst_t_off..]; copy to [0..batch).
        uint32_t n_vecs = ((n_row_groups + 7u) >> 3) << 1;
        for (uint32_t t = 0u; t < batch; t++) {
            uint32_t td = dst_t_off + t;
            const HVX_Vector *src = (const HVX_Vector *)(g_ctx.xb_lohi_st_vtcm + (size_t)td * XB_LOHI_STRIDE_BYTES);
            HVX_Vector *dst       = (HVX_Vector *)(g_ctx.xb_lohi_st_vtcm + (size_t)t  * XB_LOHI_STRIDE_BYTES);
            for (uint32_t v = 0u; v < n_vecs; v++) dst[v] = src[v];
            __builtin_memcpy(g_xb_sc[t],  g_xb_sc[td],  (size_t)pad_end * sizeof(uint16_t));
            __builtin_memcpy(g_xb_sum[t], g_xb_sum[td], (size_t)pad_end * sizeof(int32_t));
        }
    }
}

// Striped Q4_G32 fused gate+up+GLU+FWHT+quant (l2fetch fallback, B=1..4)
__attribute__((noinline))
static void run_q4_stripe_gemm_glu_quant_b_range(
    const gemv_glu_job_t *gj, uint32_t g_start, uint32_t g_end, uint32_t unit_g, uint32_t tid
) {
    if (tid >= 4u || g_start >= g_end) return;
    uint32_t cols = gj->cols;
    uint32_t batch = gj->batch;
    uint32_t n_row_groups = gj->rows >> 5;
    uint32_t q_stride = cols >> 1;
    uint32_t n_col_groups = cols >> 5;
    uint32_t sc_row_bytes = n_col_groups << 1;

    float *g_blk = g_glu_b_tmp[tid][0];
    float *u_blk = g_glu_b_tmp[tid][1];
    uint32_t blk_rows = unit_g << 5;

    {
        uint32_t r_first = g_start << 5;
        l2fetch_1d(gj->gate_qs + (size_t)r_first * q_stride,     blk_rows * q_stride);
        l2fetch_1d(gj->gate_sc + (size_t)r_first * n_col_groups, blk_rows * sc_row_bytes);
    }

    for (uint32_t g = g_start; g < g_end; g += unit_g) {
        uint32_t r_base = g << 5;
        size_t q_off = (size_t)r_base * q_stride;
        size_t s_off = (size_t)r_base * n_col_groups;

        l2fetch_1d(gj->up_qs + q_off, blk_rows * q_stride);
        l2fetch_1d(gj->up_sc + s_off, blk_rows * sc_row_bytes);
        run_q4_stripe_gemm_batch_range_core(
            gj->gate_qs + q_off, gj->gate_sc + s_off,
            (const uint8_t *)g_ctx.xb_lohi_st_vtcm, XB_LOHI_STRIDE_BYTES,
            g_xb_sc, g_xb_sum, g_blk, blk_rows, 0u, blk_rows, cols, batch, &g_q4st_scratch[tid]
        );

        if (g + unit_g < g_end) {
            uint32_t r_next = (g + unit_g) << 5;
            l2fetch_1d(gj->gate_qs + (size_t)r_next * q_stride,     blk_rows * q_stride);
            l2fetch_1d(gj->gate_sc + (size_t)r_next * n_col_groups, blk_rows * sc_row_bytes);
        }
        run_q4_stripe_gemm_batch_range_core(
            gj->up_qs + q_off, gj->up_sc + s_off,
            (const uint8_t *)g_ctx.xb_lohi_st_vtcm, XB_LOHI_STRIDE_BYTES,
            g_xb_sc, g_xb_sum, u_blk, blk_rows, 0u, blk_rows, cols, batch, &g_q4st_scratch[tid]
        );

        hvx_glu_fwht_quant_store_block_batch_ex(
            g_blk, u_blk, blk_rows, batch, g, unit_g,
            gj->is_silu, gj->dst_dtype, gj->dst_had_log2, gj->dst_t_off,
            gj->dst_striped, gj->dst_b1_plain, n_row_groups
        );
    }
}

__attribute__((noinline))
static void run_q4_stripe_gemm_glu_quant_b_slice(uint32_t tid) {
    const gemv_glu_job_t *gj = &g_ctx.glu_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t n_row_groups = gj->rows >> 5;
    uint32_t n_g4 = n_row_groups >> 2;
    uint32_t chunk_4 = (n_g4 + nt - 1u) / nt;
    uint32_t g0 = (tid * chunk_4) << 2;
    uint32_t g1 = ((tid + 1u) * chunk_4) << 2;
    if (tid >= 4u || g0 >= n_row_groups) return;
    if (g1 > n_row_groups) g1 = n_row_groups;

    run_q4_stripe_gemm_glu_quant_b_range(gj, g0, g1, 4u, tid);
    if (tid == 0u) hvx_glu_pad_dst_tail_batch_ex(n_row_groups, gj->batch, gj->dst_dtype, gj->dst_t_off, gj->dst_b1_plain);
}

// Striped Q4_G32 fused gate+up+GLU+FWHT+quant with double-buffered UDMA (B=1..4)
__attribute__((noinline))
static void run_q4_stripe_gemm_glu_quant_b_udma_slice(uint32_t tid) {
    const gemv_glu_job_t *gj = &g_ctx.glu_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = gj->rows;
    uint32_t cols = gj->cols;
    uint32_t batch = gj->batch;
    uint32_t n_row_groups = rows >> 5;
    uint32_t n_g4 = n_row_groups >> 2;
    uint32_t chunk_4 = (n_g4 + nt - 1u) / nt;
    uint32_t g0 = (tid * chunk_4) << 2;
    uint32_t g1 = ((tid + 1u) * chunk_4) << 2;
    if (tid >= 4u || g0 >= n_row_groups) return;
    if (g1 > n_row_groups) g1 = n_row_groups;

    uint32_t unit_g = 4u;
    uint32_t unit_rows = unit_g << 5; // 128 rows
    uint32_t q_stride = cols >> 1;
    uint32_t n_col_groups = cols >> 5;
    uint32_t sc_row_bytes = n_col_groups << 1;

    uint32_t sub_rows = UDMA_DEFAULT_TILE_CAP;
    if (sub_rows > unit_rows) sub_rows = unit_rows;
    while (sub_rows >= 2u) {
        if (sub_rows * q_stride <= 96u * 1024u && sub_rows * sc_row_bytes <= 31u * 1024u) break;
        sub_rows >>= 1;
    }

    if (__atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) != 0u
        || g_ctx.vtcm_bytes < UDMA_VTCM_MIN_BYTES
        || (cols & 255u) != 0u
        || sub_rows < 2u) {
        __atomic_fetch_or(&g_ctx.glu_job.udma_flags, UDMA_STAT_FLAG_FALLBACK, __ATOMIC_RELAXED);
        run_q4_stripe_gemm_glu_quant_b_range(gj, g0, g1, unit_g, tid);
        goto done_pad_q4st;
    }

    {
        uint8_t *slot_gate = g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES;
        uint8_t *slot_up   = slot_gate + UDMA_SLOT_BYTES;
        udma_desc_slot_t *bank_gate = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 0u;
        udma_desc_slot_t *bank_up   = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 4u;

        uint32_t ctrl_flags = udma_mode_ctrl_flags(gj->udma_mode);
        uint32_t dm_st = 0u;
        uint32_t sw_flags = UDMA_STAT_FLAG_USED;
        uint32_t fast_b1_2048 = (batch == 1u && cols == 2048u) ? 1u : 0u;

        float *g_blk = g_glu_b_tmp[tid][0];
        float *u_blk = g_glu_b_tmp[tid][1];

        uint32_t r0 = g0 << 5;
        uint32_t r1 = g1 << 5;
        uint32_t r_cur = r0;
        uint32_t take_cur = (r1 - r_cur) < sub_rows ? (r1 - r_cur) : sub_rows;

        udma_kick_q4_slot(
            bank_gate, slot_gate, gj->gate_qs, gj->gate_sc,
            r_cur, take_cur, q_stride, n_col_groups, sc_row_bytes, ctrl_flags
        );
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
                run_q4_stripe_gemm_glu_quant_b_range(gj, (r_cur & ~(unit_rows - 1u)) >> 5, g1, unit_g, tid);
                break;
            }
            udma_kick_q4_slot(
                bank_up, slot_up, gj->up_qs, gj->up_sc,
                r_cur, take_cur, q_stride, n_col_groups, sc_row_bytes, ctrl_flags
            );
            uint32_t acc_off = r_cur & (unit_rows - 1u);
            if (fast_b1_2048 && (take_cur & 31u) == 0u) {
                q4st_2048_4x1_blk32(
                    (const HVX_Vector *)slot_gate, (const HVX_Vector *)(slot_gate + 96u * 1024u),
                    &g_q4st_scratch[tid], g_blk + acc_off, take_cur >> 5
                );
            } else {
                run_q4_stripe_gemm_batch_range_core(
                    slot_gate + 0u, (const uint16_t *)(slot_gate + 96u * 1024u),
                    (const uint8_t *)g_ctx.xb_lohi_st_vtcm, XB_LOHI_STRIDE_BYTES,
                    g_xb_sc, g_xb_sum, g_blk + acc_off, unit_rows, 0u, take_cur, cols, batch, &g_q4st_scratch[tid]
                );
            }

            dm_raw = 0u;
            rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
            dm_st |= dm_raw;
            if (rc != UDMA_OK) {
                sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
                __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
                run_q4_stripe_gemm_glu_quant_b_range(gj, (r_cur & ~(unit_rows - 1u)) >> 5, g1, unit_g, tid);
                break;
            }
            uint32_t r_next = r_cur + take_cur;
            uint32_t take_next = 0u;
            if (r_next < r1) {
                take_next = (r1 - r_next) < sub_rows ? (r1 - r_next) : sub_rows;
                udma_kick_q4_slot(
                    bank_gate, slot_gate, gj->gate_qs, gj->gate_sc,
                    r_next, take_next, q_stride, n_col_groups, sc_row_bytes, ctrl_flags
                );
            }
            if (fast_b1_2048 && (take_cur & 31u) == 0u) {
                q4st_2048_4x1_blk32(
                    (const HVX_Vector *)slot_up, (const HVX_Vector *)(slot_up + 96u * 1024u),
                    &g_q4st_scratch[tid], u_blk + acc_off, take_cur >> 5
                );
            } else {
                run_q4_stripe_gemm_batch_range_core(
                    slot_up + 0u, (const uint16_t *)(slot_up + 96u * 1024u),
                    (const uint8_t *)g_ctx.xb_lohi_st_vtcm, XB_LOHI_STRIDE_BYTES,
                    g_xb_sc, g_xb_sum, u_blk + acc_off, unit_rows, 0u, take_cur, cols, batch, &g_q4st_scratch[tid]
                );
            }
            if (acc_off + take_cur == unit_rows) {
                hvx_glu_fwht_quant_store_block_batch_ex(
                    g_blk, u_blk, unit_rows, batch, (r_cur + take_cur - unit_rows) >> 5, unit_g,
                    gj->is_silu, gj->dst_dtype, gj->dst_had_log2, gj->dst_t_off,
                    gj->dst_striped, gj->dst_b1_plain, n_row_groups
                );
            }
            r_cur = r_next;
            take_cur = take_next;
        }

        __atomic_fetch_or(&g_ctx.glu_job.udma_status, dm_st, __ATOMIC_RELAXED);
        __atomic_fetch_or(&g_ctx.glu_job.udma_flags, sw_flags, __ATOMIC_RELAXED);
    }

done_pad_q4st:
    if (tid == 0u) hvx_glu_pad_dst_tail_batch_ex(n_row_groups, batch, gj->dst_dtype, gj->dst_t_off, gj->dst_b1_plain);
}

// Striped Q3_G32 fused gate+up+GLU+FWHT+quant (l2fetch fallback, B=1..4)
__attribute__((noinline))
static void run_q3_stripe_gemm_glu_quant_b_range(
    const q3_gemv_glu_job_t *gj, uint32_t g_start, uint32_t g_end, uint32_t unit_g, uint32_t tid
) {
    if (tid >= 4u || g_start >= g_end) return;
    uint32_t cols = gj->cols;
    uint32_t batch = gj->batch;
    uint32_t n_row_groups = gj->rows >> 5;
    uint32_t lo2_stride = cols >> 2;
    uint32_t hi1_stride = cols >> 3;
    uint32_t n_col_groups = cols >> 5;
    uint32_t sc_row_bytes = n_col_groups << 1;

    float *g_blk = g_glu_b_tmp[tid][0];
    float *u_blk = g_glu_b_tmp[tid][1];
    uint32_t blk_rows = unit_g << 5;

    {
        uint32_t r_first = g_start << 5;
        l2fetch_1d(gj->gate_lo2 + (size_t)r_first * lo2_stride,   blk_rows * lo2_stride);
        l2fetch_1d(gj->gate_hi1 + (size_t)r_first * hi1_stride,   blk_rows * hi1_stride);
        l2fetch_1d(gj->gate_sc  + (size_t)r_first * n_col_groups, blk_rows * sc_row_bytes);
    }

    for (uint32_t g = g_start; g < g_end; g += unit_g) {
        uint32_t r_base = g << 5;
        size_t lo_off = (size_t)r_base * lo2_stride;
        size_t hi_off = (size_t)r_base * hi1_stride;
        size_t sc_off = (size_t)r_base * n_col_groups;

        l2fetch_1d(gj->up_lo2 + lo_off, blk_rows * lo2_stride);
        l2fetch_1d(gj->up_hi1 + hi_off, blk_rows * hi1_stride);
        l2fetch_1d(gj->up_sc  + sc_off, blk_rows * sc_row_bytes);
        run_q3_stripe_gemm_batch_range_core(
            gj->gate_lo2 + lo_off, gj->gate_hi1 + hi_off, gj->gate_sc + sc_off,
            (const uint8_t *)g_ctx.xb_q3_st_vtcm, XB_Q3_STRIDE_BYTES,
            g_xb_q3_sc, g_xb_q3_sum_x7, &g_q3st_scratch[tid],
            g_blk, blk_rows, 0u, blk_rows, cols, batch
        );

        if (g + unit_g < g_end) {
            uint32_t r_next = (g + unit_g) << 5;
            l2fetch_1d(gj->gate_lo2 + (size_t)r_next * lo2_stride,   blk_rows * lo2_stride);
            l2fetch_1d(gj->gate_hi1 + (size_t)r_next * hi1_stride,   blk_rows * hi1_stride);
            l2fetch_1d(gj->gate_sc  + (size_t)r_next * n_col_groups, blk_rows * sc_row_bytes);
        }
        run_q3_stripe_gemm_batch_range_core(
            gj->up_lo2 + lo_off, gj->up_hi1 + hi_off, gj->up_sc + sc_off,
            (const uint8_t *)g_ctx.xb_q3_st_vtcm, XB_Q3_STRIDE_BYTES,
            g_xb_q3_sc, g_xb_q3_sum_x7, &g_q3st_scratch[tid],
            u_blk, blk_rows, 0u, blk_rows, cols, batch
        );

        hvx_glu_fwht_quant_store_block_batch_ex(
            g_blk, u_blk, blk_rows, batch, g, unit_g,
            gj->is_silu, gj->dst_dtype, gj->dst_had_log2, gj->dst_t_off,
            gj->dst_striped, gj->dst_b1_plain, n_row_groups
        );
    }
}

__attribute__((noinline))
static void run_q3_stripe_gemm_glu_quant_b_slice(uint32_t tid) {
    const q3_gemv_glu_job_t *gj = &g_ctx.q3_glu_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t n_row_groups = gj->rows >> 5;
    uint32_t n_g4 = n_row_groups >> 2;
    uint32_t chunk_4 = (n_g4 + nt - 1u) / nt;
    uint32_t g0 = (tid * chunk_4) << 2;
    uint32_t g1 = ((tid + 1u) * chunk_4) << 2;
    if (tid >= 4u || g0 >= n_row_groups) return;
    if (g1 > n_row_groups) g1 = n_row_groups;

    run_q3_stripe_gemm_glu_quant_b_range(gj, g0, g1, 4u, tid);
    if (tid == 0u) hvx_glu_pad_dst_tail_batch_ex(n_row_groups, gj->batch, gj->dst_dtype, gj->dst_t_off, gj->dst_b1_plain);
}

// Striped Q3_G32 fused gate+up+GLU+FWHT+quant with double-buffered UDMA (B=1..4)
__attribute__((noinline))
static void run_q3_stripe_gemm_glu_quant_b_udma_slice(uint32_t tid) {
    const q3_gemv_glu_job_t *gj = &g_ctx.q3_glu_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = gj->rows;
    uint32_t cols = gj->cols;
    uint32_t batch = gj->batch;
    uint32_t n_row_groups = rows >> 5;
    uint32_t n_g4 = n_row_groups >> 2;
    uint32_t chunk_4 = (n_g4 + nt - 1u) / nt;
    uint32_t g0 = (tid * chunk_4) << 2;
    uint32_t g1 = ((tid + 1u) * chunk_4) << 2;
    if (tid >= 4u || g0 >= n_row_groups) return;
    if (g1 > n_row_groups) g1 = n_row_groups;

    uint32_t unit_g = 4u;
    uint32_t unit_rows = unit_g << 5; // 128 rows
    uint32_t lo2_stride   = cols >> 2;
    uint32_t hi1_stride   = cols >> 3;
    uint32_t n_col_groups = cols >> 5;
    uint32_t sc_row_bytes = n_col_groups << 1;

    uint32_t sub_rows = UDMA_DEFAULT_TILE_CAP;
    if (sub_rows > unit_rows) sub_rows = unit_rows;
    while (sub_rows >= 2u) {
        if (sub_rows * lo2_stride <= 64u * 1024u
            && sub_rows * hi1_stride <= 32u * 1024u
            && sub_rows * sc_row_bytes <= 31u * 1024u) {
            break;
        }
        sub_rows >>= 1;
    }

    if (__atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) != 0u
        || g_ctx.vtcm_bytes < UDMA_VTCM_MIN_BYTES
        || (cols & 511u) != 0u
        || sub_rows < 2u) {
        __atomic_fetch_or(&g_ctx.q3_glu_job.udma_flags, UDMA_STAT_FLAG_FALLBACK, __ATOMIC_RELAXED);
        run_q3_stripe_gemm_glu_quant_b_range(gj, g0, g1, unit_g, tid);
        goto done_pad_q3st;
    }

    {
        uint8_t *slot_gate = g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES;
        uint8_t *slot_up   = slot_gate + UDMA_SLOT_BYTES;
        udma_desc_slot_t *bank_gate = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 0u;
        udma_desc_slot_t *bank_up   = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 4u;

        uint32_t ctrl_flags = udma_mode_ctrl_flags(gj->udma_mode);
        uint32_t dm_st = 0u;
        uint32_t sw_flags = UDMA_STAT_FLAG_USED;

        float *g_blk = g_glu_b_tmp[tid][0];
        float *u_blk = g_glu_b_tmp[tid][1];

        uint32_t r0 = g0 << 5;
        uint32_t r1 = g1 << 5;
        uint32_t r_cur = r0;
        uint32_t take_cur = (r1 - r_cur) < sub_rows ? (r1 - r_cur) : sub_rows;

        udma_kick_q3_slot(
            bank_gate, slot_gate, gj->gate_lo2, gj->gate_hi1, gj->gate_sc,
            r_cur, take_cur, lo2_stride, hi1_stride, n_col_groups, sc_row_bytes, ctrl_flags
        );

        while (r_cur < r1) {
            uint32_t dm_raw = 0u;
            int rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
            dm_st |= dm_raw;
            if (rc != UDMA_OK) {
                sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
                __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
                run_q3_stripe_gemm_glu_quant_b_range(gj, (r_cur & ~(unit_rows - 1u)) >> 5, g1, unit_g, tid);
                break;
            }
            udma_kick_q3_slot(
                bank_up, slot_up, gj->up_lo2, gj->up_hi1, gj->up_sc,
                r_cur, take_cur, lo2_stride, hi1_stride, n_col_groups, sc_row_bytes, ctrl_flags
            );
            uint32_t acc_off = r_cur & (unit_rows - 1u);
            run_q3_stripe_gemm_batch_range_core(
                slot_gate + 0u, slot_gate + 64u * 1024u, (const uint16_t *)(slot_gate + 96u * 1024u),
                (const uint8_t *)g_ctx.xb_q3_st_vtcm, XB_Q3_STRIDE_BYTES,
                g_xb_q3_sc, g_xb_q3_sum_x7, &g_q3st_scratch[tid],
                g_blk + acc_off, unit_rows, 0u, take_cur, cols, batch
            );

            dm_raw = 0u;
            rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
            dm_st |= dm_raw;
            if (rc != UDMA_OK) {
                sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
                __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
                run_q3_stripe_gemm_glu_quant_b_range(gj, (r_cur & ~(unit_rows - 1u)) >> 5, g1, unit_g, tid);
                break;
            }
            uint32_t r_next = r_cur + take_cur;
            uint32_t take_next = 0u;
            if (r_next < r1) {
                take_next = (r1 - r_next) < sub_rows ? (r1 - r_next) : sub_rows;
                udma_kick_q3_slot(
                    bank_gate, slot_gate, gj->gate_lo2, gj->gate_hi1, gj->gate_sc,
                    r_next, take_next, lo2_stride, hi1_stride, n_col_groups, sc_row_bytes, ctrl_flags
                );
            }
            run_q3_stripe_gemm_batch_range_core(
                slot_up + 0u, slot_up + 64u * 1024u, (const uint16_t *)(slot_up + 96u * 1024u),
                (const uint8_t *)g_ctx.xb_q3_st_vtcm, XB_Q3_STRIDE_BYTES,
                g_xb_q3_sc, g_xb_q3_sum_x7, &g_q3st_scratch[tid],
                u_blk + acc_off, unit_rows, 0u, take_cur, cols, batch
            );
            if (acc_off + take_cur == unit_rows) {
                hvx_glu_fwht_quant_store_block_batch_ex(
                    g_blk, u_blk, unit_rows, batch, (r_cur + take_cur - unit_rows) >> 5, unit_g,
                    gj->is_silu, gj->dst_dtype, gj->dst_had_log2, gj->dst_t_off,
                    gj->dst_striped, gj->dst_b1_plain, n_row_groups
                );
            }
            r_cur = r_next;
            take_cur = take_next;
        }

        __atomic_fetch_or(&g_ctx.q3_glu_job.udma_status, dm_st, __ATOMIC_RELAXED);
        __atomic_fetch_or(&g_ctx.q3_glu_job.udma_flags, sw_flags, __ATOMIC_RELAXED);
    }

done_pad_q3st:
    if (tid == 0u) hvx_glu_pad_dst_tail_batch_ex(n_row_groups, batch, gj->dst_dtype, gj->dst_t_off, gj->dst_b1_plain);
}
