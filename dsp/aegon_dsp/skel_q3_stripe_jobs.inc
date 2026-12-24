// Striped Q3_G32 worker jobs.
// Part of aegon_dsp_skel.c, included there in order.

// 128B-aligned per-thread scratchpad for striped Q3_G32 kernels (keeps worker stacks < 4 KB).
static q3st_thr_scratch_t g_q3st_scratch[4] __attribute__((aligned(128)));

// 4-thread HVX batched Q3_G32 activation quantization + 2-way word-stripe transpose
// directly into xb_q3_vtcm (bit-identical scales & sum_x7 to run_quant_q3_batch_common).
__attribute__((noinline))
static void run_q3_stripe_quant_batch_slice(uint32_t tid) {
    const quant_job_t *qj = &g_ctx.quant_job;
    uint32_t cols = qj->cols;
    uint32_t batch = qj->batch;
    uint32_t had_log2 = qj->had_log2;
    uint32_t n_groups = cols >> 5;
    uint32_t n_g16    = n_groups >> 4;
    uint32_t n_blk32  = n_g16 >> 1;
    uint32_t has_t16  = n_g16 & 1u;
    uint32_t n_chunks = n_blk32 + has_t16;
    uint32_t total = batch * n_chunks;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (total + nt - 1u) / nt;
    uint32_t idx0 = tid * chunk;
    uint32_t idx1 = idx0 + chunk;
    if (idx1 > total) idx1 = total;

    uint32_t x_al = (((uintptr_t)qj->src0) & 127u) == 0u;
    uint32_t t = (n_chunks > 0u) ? (idx0 / n_chunks) : 0u;
    uint32_t c = (n_chunks > 0u) ? (idx0 - t * n_chunks) : 0u;
    HVX_Vector v_zero = Q6_V_vzero();

    for (uint32_t idx = idx0; idx < idx1; idx++) {
        HVX_Vector *vout_tok = (HVX_Vector *)(g_ctx.xb_q3_st_vtcm + (size_t)t * XB_Q3_STRIDE_BYTES);
        if (c < n_blk32) {
            HVX_Vector qa[4], qb[4];
            for (uint32_t half = 0u; half < 2u; half++) {
                uint32_t g_base = ((c << 1) + half) << 4;
                const float *p0 = qj->src0 + (size_t)t * cols + (g_base << 5);
                HVX_Vector acc0 = v_zero, acc1 = v_zero, acc2 = v_zero, acc3 = v_zero;
                for (uint32_t q4 = 0u; q4 < 16u; q4 += 4u) {
                    HVX_Vector v[4];
                    for (uint32_t j = 0u; j < 4u; j++) {
                        uint32_t k = q4 + j;
                        v[j] = x_al ? ((const HVX_Vector *)p0)[k] : hvx_load_unaligned(p0 + (k << 5));
                    }
                    hvx_fwht_apply4(&v[0], &v[1], &v[2], &v[3], had_log2);
                    for (uint32_t j = 0u; j < 4u; j++) {
                        uint32_t g = g_base + q4 + j;
                        HVX_Vector vb = hvx_quant_group32_q3_vec(v[j], &g_xb_q3_sc[t][g], &g_xb_q3_sum_x7[t][g]);
                        acc0 = Q6_V_valign_VVR(vb, acc0, 8);
                        acc1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 8), acc1, 8);
                        acc2 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc2, 8);
                        acc3 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 24), acc3, 8);
                    }
                }
                if (half == 0u) {
                    qa[0] = acc0; qa[1] = acc1; qa[2] = acc2; qa[3] = acc3;
                } else {
                    qb[0] = acc0; qb[1] = acc1; qb[2] = acc2; qb[3] = acc3;
                }
            }
            q3st_transpose_blk32(qa, qb, vout_tok + (c << 3));
        } else {
            uint32_t g_base = (n_blk32 << 1) << 4;
            const float *p0 = qj->src0 + (size_t)t * cols + (g_base << 5);
            HVX_Vector qa[4];
            HVX_Vector acc0 = v_zero, acc1 = v_zero, acc2 = v_zero, acc3 = v_zero;
            for (uint32_t q4 = 0u; q4 < 16u; q4 += 4u) {
                HVX_Vector v[4];
                for (uint32_t j = 0u; j < 4u; j++) {
                    uint32_t k = q4 + j;
                    v[j] = x_al ? ((const HVX_Vector *)p0)[k] : hvx_load_unaligned(p0 + (k << 5));
                }
                hvx_fwht_apply4(&v[0], &v[1], &v[2], &v[3], had_log2);
                for (uint32_t j = 0u; j < 4u; j++) {
                    uint32_t g = g_base + q4 + j;
                    HVX_Vector vb = hvx_quant_group32_q3_vec(v[j], &g_xb_q3_sc[t][g], &g_xb_q3_sum_x7[t][g]);
                    acc0 = Q6_V_valign_VVR(vb, acc0, 8);
                    acc1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 8), acc1, 8);
                    acc2 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc2, 8);
                    acc3 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 24), acc3, 8);
                }
            }
            qa[0] = acc0; qa[1] = acc1; qa[2] = acc2; qa[3] = acc3;
            q3st_transpose_tail16(qa, vout_tok + (n_blk32 << 3));
        }
        if (++c == n_chunks) { c = 0u; t++; }
    }

    if (tid == 0u) {
        uint32_t pad_groups = (n_groups + 63u) & ~63u;
        for (uint32_t bt = 0u; bt < batch; bt++) {
            for (uint32_t pg = n_groups; pg < pad_groups; pg++) {
                g_xb_q3_sc[bt][pg] = 0u;
                g_xb_q3_sum_x7[bt][pg] = 0;
            }
        }
    }
}

__attribute__((noinline))
static void run_q3_stripe_gemm_batch_slice(uint32_t tid) {
    const q3_gemm_batch_job_t *jb = &g_ctx.q3_gemm_b_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = jb->rows;
    uint32_t cols = jb->cols;
    uint32_t batch = jb->batch;
    uint32_t chunk = (rows + nt - 1u) / nt;
    uint32_t r0 = tid * chunk;
    uint32_t r1 = r0 + chunk;
    if (tid >= 4u || r0 >= rows) return;
    if (r1 > rows) r1 = rows;

    uint32_t lo2_stride = cols >> 2;
    uint32_t hi1_stride = cols >> 3;
    uint32_t n_groups   = cols >> 5;
    uint32_t sc_bytes   = n_groups << 1;
    uint32_t pf_rows    = 32u;

    uint32_t r = r0;
    uint32_t warm = (r1 - r) < pf_rows ? (r1 - r) : pf_rows;
    l2fetch_1d(jb->lo2_all + (size_t)r * lo2_stride, warm * lo2_stride);
    l2fetch_1d(jb->hi1_all + (size_t)r * hi1_stride, warm * hi1_stride);
    l2fetch_1d(jb->sc_all  + (size_t)r * n_groups,   warm * sc_bytes);

    while (r < r1) {
        uint32_t take = (r1 - r) < pf_rows ? (r1 - r) : pf_rows;
        uint32_t r_next = r + take;
        if (r_next < r1) {
            uint32_t pf = (r1 - r_next) < pf_rows ? (r1 - r_next) : pf_rows;
            l2fetch_1d(jb->lo2_all + (size_t)r_next * lo2_stride, pf * lo2_stride);
            l2fetch_1d(jb->hi1_all + (size_t)r_next * hi1_stride, pf * hi1_stride);
            l2fetch_1d(jb->sc_all  + (size_t)r_next * n_groups,   pf * sc_bytes);
        }
        run_q3_stripe_gemm_batch_range_core(
            jb->lo2_all, jb->hi1_all, jb->sc_all,
            (const uint8_t *)g_ctx.xb_q3_st_vtcm, XB_Q3_STRIDE_BYTES,
            g_xb_q3_sc, g_xb_q3_sum_x7, &g_q3st_scratch[tid],
            jb->out, rows, r, r_next, cols, batch
        );
        r = r_next;
    }
}

__attribute__((noinline))
static void run_q3_stripe_gemm_batch_udma_slice(uint32_t tid) {
    const q3_gemm_batch_job_t *jb = &g_ctx.q3_gemm_b_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = jb->rows;
    uint32_t cols = jb->cols;
    uint32_t batch = jb->batch;
    uint32_t chunk = (rows + nt - 1u) / nt;
    uint32_t r0 = tid * chunk;
    uint32_t r1 = r0 + chunk;
    if (tid >= 4u || r0 >= rows) return;
    if (r1 > rows) r1 = rows;

    uint32_t lo2_stride   = cols >> 2;
    uint32_t hi1_stride   = cols >> 3;
    uint32_t n_groups     = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1;

    uint32_t max_lo_rows = (64u * 1024u) / lo2_stride;
    uint32_t max_hi_rows = (32u * 1024u) / hi1_stride;
    uint32_t max_sc_rows = (31u * 1024u) / sc_row_bytes;
    uint32_t tile_rows = max_lo_rows < max_hi_rows ? max_lo_rows : max_hi_rows;
    if (max_sc_rows < tile_rows) tile_rows = max_sc_rows;
    uint32_t tile_cap = jb->udma_tile_cap ? jb->udma_tile_cap : UDMA_DEFAULT_TILE_CAP;
    if (tile_rows > tile_cap) tile_rows = tile_cap;
    if (tile_rows >= 32u) {
        tile_rows &= ~31u;
    } else {
        tile_rows &= ~1u;
    }

    if (__atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) != 0u
        || g_ctx.vtcm_bytes < UDMA_VTCM_MIN_BYTES
        || (cols & 511u) != 0u
        || tile_rows < 2u) {
        __atomic_fetch_or(&g_ctx.q3_gemm_b_job.udma_flags, UDMA_STAT_FLAG_FALLBACK, __ATOMIC_RELAXED);
        run_q3_stripe_gemm_batch_slice(tid);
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

    uint32_t cur = 0u;
    uint32_t r_cur = r0;
    uint32_t take_cur = (r1 - r_cur) < tile_rows ? (r1 - r_cur) : tile_rows;
    udma_kick_q3_slot(
        desc_bank[0], slot_buf[0], jb->lo2_all, jb->hi1_all, jb->sc_all,
        r_cur, take_cur, lo2_stride, hi1_stride, n_groups, sc_row_bytes, ctrl_flags
    );

    while (r_cur < r1) {
        uint32_t dm_raw = 0u;
        int rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
        dm_st |= dm_raw;
        if (rc != UDMA_OK) {
            sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
            __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
            run_q3_stripe_gemm_batch_range_core(
                jb->lo2_all, jb->hi1_all, jb->sc_all,
                (const uint8_t *)g_ctx.xb_q3_st_vtcm, XB_Q3_STRIDE_BYTES,
                g_xb_q3_sc, g_xb_q3_sum_x7, &g_q3st_scratch[tid],
                jb->out, rows, r_cur, r1, cols, batch
            );
            break;
        }

        uint32_t r_next = r_cur + take_cur;
        uint32_t take_next = 0u;
        uint32_t nxt = cur ^ 1u;
        if (r_next < r1) {
            take_next = (r1 - r_next) < tile_rows ? (r1 - r_next) : tile_rows;
            udma_kick_q3_slot(
                desc_bank[nxt], slot_buf[nxt], jb->lo2_all, jb->hi1_all, jb->sc_all,
                r_next, take_next, lo2_stride, hi1_stride, n_groups, sc_row_bytes, ctrl_flags
            );
        }

        run_q3_stripe_gemm_batch_range_core(
            slot_buf[cur] + 0u, slot_buf[cur] + 64u * 1024u, (const uint16_t *)(slot_buf[cur] + 96u * 1024u),
            (const uint8_t *)g_ctx.xb_q3_st_vtcm, XB_Q3_STRIDE_BYTES,
            g_xb_q3_sc, g_xb_q3_sum_x7, &g_q3st_scratch[tid],
            jb->out + r_cur, rows, 0u, take_cur, cols, batch
        );

        r_cur = r_next;
        take_cur = take_next;
        cur = nxt;
    }

    __atomic_fetch_or(&g_ctx.q3_gemm_b_job.udma_status, dm_st, __ATOMIC_RELAXED);
    __atomic_fetch_or(&g_ctx.q3_gemm_b_job.udma_flags, sw_flags, __ATOMIC_RELAXED);
}
