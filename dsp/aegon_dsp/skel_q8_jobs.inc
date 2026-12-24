// Q8_G32 worker jobs and MTP shortlist statistics.
// Part of aegon_dsp_skel.c, included there in order.

static void run_mtp_shortlist_stats_slice(uint32_t tid) {
    const float *vals = g_ctx.mtp_stats_job.vals;
    uint32_t count    = g_ctx.mtp_stats_job.count;
    uint32_t mode     = g_ctx.mtp_stats_job.mode;
    uint32_t nt       = g_ctx.n_threads;
    uint32_t chunk    = (count + nt - 1u) / nt;
    uint32_t i0       = tid * chunk;
    uint32_t i1       = i0 + chunk;
    if (i0 >= count) {
        if (mode == 0u) aegon_top2_init(&g_ctx.thr_top2[tid][0]);
        else g_ctx.mtp_thr_sum[tid] = 0.0f;
        return;
    }
    if (i1 > count) i1 = count;
    if (mode == 0u) {
        aegon_top2_init(&g_ctx.thr_top2[tid][0]);
        aegon_top2_update_slice(&g_ctx.thr_top2[tid][0], vals + i0, i0, i1 - i0);
    } else {
        g_ctx.mtp_thr_sum[tid] = mtp_shortlist_sum_exp_slice(vals + i0, i1 - i0, g_ctx.mtp_stats_job.best_val);
    }
}

// 4-thread pure-HVX linear Q8_G32 activation quantization into g_ctx.x_q8 + g_ctx.x_sc_hf.
// Optional fused GLU when src1 != NULL: qmask == 1 => SiLU(src0)*src1, qmask == 2 => GeLU(src0)*src1.
__attribute__((noinline))
static void run_quant_q8_slice(uint32_t tid) {
    const quant_job_t *qj = &g_ctx.quant_job;
    uint32_t n_groups = qj->cols >> 5;
    uint32_t n_g4 = n_groups >> 2;
    uint32_t nt = g_ctx.n_threads;
    uint32_t x_al = (((uintptr_t)qj->src0) & 127u) == 0u;
    uint32_t u_al = (qj->src1 != NULL) && ((((uintptr_t)qj->src1) & 127u) == 0u);
    uint32_t glu  = (qj->src1 != NULL) ? qj->qmask : 0u;
    uint32_t chunk = (n_g4 + nt - 1u) / nt;
    uint32_t b0 = tid * chunk;
    uint32_t b1 = b0 + chunk;
    if (b1 > n_g4) b1 = n_g4;
    HVX_Vector *vq8_dst = (HVX_Vector *)g_ctx.x_q8;
    for (uint32_t g4 = b0; g4 < b1; g4++) {
        uint32_t g_base = g4 << 2;
        HVX_Vector acc_q8 = Q6_V_vzero();
        for (uint32_t k = 0u; k < 4u; k++) {
            uint32_t g = g_base + k;
            const float *p = qj->src0 + (g << 5);
            HVX_Vector v = x_al ? *(const HVX_Vector *)p : hvx_load_unaligned(p);
            if (glu != 0u) {
                const float *pu = qj->src1 + (g << 5);
                HVX_Vector vu = u_al ? *(const HVX_Vector *)pu : hvx_load_unaligned(pu);
                HVX_Vector va = (glu == 1u) ? hvx_silu_fast(v) : hvx_gelu_tanh(v);
                v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(va, vu));
            }
            HVX_Vector vb = hvx_quant_group32_vec(v, &g_ctx.x_sc_hf[g], &g_ctx.x_sc_f32[g], &g_ctx.x_sum_x8[g]);
            acc_q8 = Q6_V_valign_VVR(vb, acc_q8, 32);
        }
        vq8_dst[g4] = acc_q8;
    }
    if (tid == 0u) {
        uint32_t pad_end = (n_groups + 63u) & ~63u;
        for (uint32_t g = n_groups; g < pad_end; g++) {
            g_ctx.x_sc_f32[g] = 0.0f;
            g_ctx.x_sc_hf[g] = 0;
            g_ctx.x_sum_x8[g] = 0;
        }
    }
}

__attribute__((noinline))
static void run_q8_gemv_slice(uint32_t tid) {
    uint32_t nt   = g_ctx.n_threads;
    uint32_t rows = g_ctx.q8_job.rows;
    uint32_t cols = g_ctx.q8_job.cols;
    uint32_t chunk = (rows + nt - 1u) / nt;
    uint32_t r0 = tid * chunk;
    uint32_t r1 = r0 + chunk;
    if (r0 >= rows) return;
    if (r1 > rows) r1 = rows;

    uint32_t rem_g8 = (cols >> 8) & 7u;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    HVX_Vector v_tail_mask = Q6_V_vzero();
    if (rem_g8 > 0u) {
        *(HVX_Vector *)sc_pad64 = Q6_V_vzero();
        for (uint32_t k = 0u; k < (rem_g8 << 1); k++) sc_pad64[k] = ~0ULL;
        v_tail_mask = *(const HVX_Vector *)sc_pad64;
    }
    run_q8_gemv_range_core(
        g_ctx.q8_job.qs_all, g_ctx.q8_job.sc_all, g_ctx.q8_job.out,
        rows, r0, r1, cols, 1u, v_tail_mask, sc_pad64
    );
}

__attribute__((noinline))
static void run_q8_gemv_udma_slice(uint32_t tid) {
    uint32_t nt   = g_ctx.n_threads;
    uint32_t rows = g_ctx.q8_job.rows;
    uint32_t cols = g_ctx.q8_job.cols;
    uint32_t chunk = (rows + nt - 1u) / nt;
    uint32_t r0 = tid * chunk;
    uint32_t r1 = r0 + chunk;
    if (r0 >= rows) return;
    if (r1 > rows) r1 = rows;

    uint32_t q_stride     = cols;
    uint32_t n_groups     = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1;

    uint32_t max_q_rows = (96u * 1024u) / q_stride;
    uint32_t max_s_rows = (31u * 1024u) / sc_row_bytes;
    uint32_t tile_rows  = max_q_rows < max_s_rows ? max_q_rows : max_s_rows;
    uint32_t def_cap    = (cols == 256u) ? 384u : (cols == 512u) ? 192u : (cols == 1024u) ? 96u : UDMA_DEFAULT_TILE_CAP;
    uint32_t tile_cap   = g_ctx.q8_job.udma_tile_cap ? g_ctx.q8_job.udma_tile_cap : def_cap;
    if (tile_rows > tile_cap) tile_rows = tile_cap;
    if (tile_rows >= 32u) tile_rows &= ~31u;
    else tile_rows &= ~1u;

    if (__atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) != 0u
        || g_ctx.vtcm_bytes < UDMA_VTCM_MIN_BYTES
        || (cols & 255u) != 0u
        || tile_rows < 2u) {
        __atomic_fetch_or(&g_ctx.q8_job.udma_flags, UDMA_STAT_FLAG_FALLBACK, __ATOMIC_RELAXED);
        run_q8_gemv_slice(tid);
        return;
    }

    uint32_t rem_g8 = (cols >> 8) & 7u;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    HVX_Vector v_tail_mask = Q6_V_vzero();
    if (rem_g8 > 0u) {
        *(HVX_Vector *)sc_pad64 = Q6_V_vzero();
        for (uint32_t k = 0u; k < (rem_g8 << 1); k++) sc_pad64[k] = ~0ULL;
        v_tail_mask = *(const HVX_Vector *)sc_pad64;
    }

    uint8_t *slot_buf[2];
    slot_buf[0] = g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES;
    slot_buf[1] = slot_buf[0] + UDMA_SLOT_BYTES;
    udma_desc_slot_t *desc_bank[2];
    desc_bank[0] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 0u;
    desc_bank[1] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 4u;

    uint32_t ctrl_flags = udma_mode_ctrl_flags(g_ctx.q8_job.udma_mode);
    uint32_t dm_st = 0u;
    uint32_t sw_flags = UDMA_STAT_FLAG_USED;

    uint32_t cur = 0u;
    uint32_t r_cur = r0;
    uint32_t take_cur = (r1 - r_cur) < tile_rows ? (r1 - r_cur) : tile_rows;
    {
        udma_desc_1d_t *dq = &desc_bank[0][0].d1;
        udma_desc_1d_t *ds = &desc_bank[0][1].d1;
        udma_build_1d(dq, ds,   g_ctx.q8_job.qs_all + (size_t)r_cur * q_stride, slot_buf[0] + 0u,          take_cur * q_stride,     ctrl_flags);
        udma_build_1d(ds, NULL, g_ctx.q8_job.sc_all + (size_t)r_cur * n_groups, slot_buf[0] + 96u * 1024u, take_cur * sc_row_bytes, ctrl_flags);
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
            run_q8_gemv_range_core(
                g_ctx.q8_job.qs_all, g_ctx.q8_job.sc_all, g_ctx.q8_job.out,
                rows, r_cur, r1, cols, 1u, v_tail_mask, sc_pad64
            );
            break;
        }

        uint32_t r_next = r_cur + take_cur;
        uint32_t take_next = 0u;
        uint32_t nxt = cur ^ 1u;
        if (r_next < r1) {
            take_next = (r1 - r_next) < tile_rows ? (r1 - r_next) : tile_rows;
            udma_desc_1d_t *dq = &desc_bank[nxt][0].d1;
            udma_desc_1d_t *ds = &desc_bank[nxt][1].d1;
            udma_build_1d(dq, ds,   g_ctx.q8_job.qs_all + (size_t)r_next * q_stride, slot_buf[nxt] + 0u,          take_next * q_stride,     ctrl_flags);
            udma_build_1d(ds, NULL, g_ctx.q8_job.sc_all + (size_t)r_next * n_groups, slot_buf[nxt] + 96u * 1024u, take_next * sc_row_bytes, ctrl_flags);
            udma_desc_publish(dq);
            udma_desc_publish(ds);
            udma_start(dq);
        }

        const uint8_t  *qs_tile = slot_buf[cur];
        const uint16_t *sc_tile = (const uint16_t *)(slot_buf[cur] + 96u * 1024u);
        run_q8_gemv_range_core(
            qs_tile, sc_tile, g_ctx.q8_job.out + r_cur,
            take_cur, 0u, take_cur, cols, 0u, v_tail_mask, sc_pad64
        );

        r_cur = r_next;
        take_cur = take_next;
        cur = nxt;
    }

    __atomic_fetch_or(&g_ctx.q8_job.udma_status, dm_st, __ATOMIC_RELAXED);
    __atomic_fetch_or(&g_ctx.q8_job.udma_flags, sw_flags, __ATOMIC_RELAXED);
}

// Clustered 256-col Q8_G32 GEMV (Gemma 4 centroid-reordered candidate head: 32 x [128, 256]).
__attribute__((noinline))
static void run_q8_cluster256_slice(uint32_t tid) {
    uint32_t nt    = g_ctx.n_threads;
    uint32_t n_cls = g_ctx.q8_cluster_job.n_clusters;
    uint32_t rpc   = g_ctx.q8_cluster_job.rows_per_cluster;
    uint32_t chunk = (n_cls + nt - 1u) / nt;
    uint32_t c0    = tid * chunk;
    uint32_t c1    = c0 + chunk;
    if (c0 >= n_cls) return;
    if (c1 > n_cls) c1 = n_cls;

    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    for (uint32_t c = c0; c < c1; c++) {
        uint32_t cid = g_ctx.q8_cluster_job.cluster_ids[c];
        if (cid >= g_ctx.q8_cluster_job.total_clusters) continue;
        size_t r_off = (size_t)cid * rpc;
        q8_gemv_256_l2fetch(
            g_ctx.q8_cluster_job.qs_all + (r_off << 8),
            g_ctx.q8_cluster_job.sc_all + (r_off << 3),
            g_ctx.q8_cluster_job.out + (size_t)c * rpc,
            0u, rpc, sc_pad64
        );
    }
}

__attribute__((noinline))
static void run_q8_cluster256_udma_slice(uint32_t tid) {
    uint32_t nt    = g_ctx.n_threads;
    uint32_t n_cls = g_ctx.q8_cluster_job.n_clusters;
    uint32_t rpc   = g_ctx.q8_cluster_job.rows_per_cluster;
    uint32_t chunk = (n_cls + nt - 1u) / nt;
    uint32_t c0    = tid * chunk;
    uint32_t c1    = c0 + chunk;
    if (c0 >= n_cls) return;
    if (c1 > n_cls) c1 = n_cls;

    uint32_t q_bytes = rpc << 8;
    uint32_t s_bytes = rpc << 4;
    if (__atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) != 0u
        || g_ctx.vtcm_bytes < UDMA_VTCM_MIN_BYTES
        || q_bytes > 96u * 1024u
        || s_bytes > 31u * 1024u) {
        __atomic_fetch_or(&g_ctx.q8_cluster_job.udma_flags, UDMA_STAT_FLAG_FALLBACK, __ATOMIC_RELAXED);
        run_q8_cluster256_slice(tid);
        return;
    }

    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    uint8_t *slot_buf[2];
    slot_buf[0] = g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES;
    slot_buf[1] = slot_buf[0] + UDMA_SLOT_BYTES;
    udma_desc_slot_t *desc_bank[2];
    desc_bank[0] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 0u;
    desc_bank[1] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 4u;

    uint32_t ctrl_flags = udma_mode_ctrl_flags(g_ctx.q8_cluster_job.udma_mode);
    uint32_t dm_st = 0u;
    uint32_t sw_flags = UDMA_STAT_FLAG_USED;

    uint32_t cur = 0u;
    uint32_t c_cur = c0;
    {
        uint32_t cid = g_ctx.q8_cluster_job.cluster_ids[c_cur];
        if (cid >= g_ctx.q8_cluster_job.total_clusters) cid = 0u;
        size_t r_off = (size_t)cid * rpc;
        udma_desc_1d_t *dq = &desc_bank[0][0].d1;
        udma_desc_1d_t *ds = &desc_bank[0][1].d1;
        udma_build_1d(dq, ds,   g_ctx.q8_cluster_job.qs_all + (r_off << 8), slot_buf[0] + 0u,          q_bytes, ctrl_flags);
        udma_build_1d(ds, NULL, g_ctx.q8_cluster_job.sc_all + (r_off << 3), slot_buf[0] + 96u * 1024u, s_bytes, ctrl_flags);
        udma_desc_publish(dq);
        udma_desc_publish(ds);
        udma_start(dq);
    }

    while (c_cur < c1) {
        uint32_t dm_raw = 0u;
        int rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
        dm_st |= dm_raw;
        if (rc != UDMA_OK) {
            sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
            __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
            for (uint32_t c = c_cur; c < c1; c++) {
                uint32_t cid = g_ctx.q8_cluster_job.cluster_ids[c];
                if (cid >= g_ctx.q8_cluster_job.total_clusters) continue;
                size_t r_off = (size_t)cid * rpc;
                q8_gemv_256_l2fetch(
                    g_ctx.q8_cluster_job.qs_all + (r_off << 8),
                    g_ctx.q8_cluster_job.sc_all + (r_off << 3),
                    g_ctx.q8_cluster_job.out + (size_t)c * rpc,
                    0u, rpc, sc_pad64
                );
            }
            break;
        }

        uint32_t c_next = c_cur + 1u;
        uint32_t nxt = cur ^ 1u;
        if (c_next < c1) {
            uint32_t cid = g_ctx.q8_cluster_job.cluster_ids[c_next];
            if (cid >= g_ctx.q8_cluster_job.total_clusters) cid = 0u;
            size_t r_off = (size_t)cid * rpc;
            udma_desc_1d_t *dq = &desc_bank[nxt][0].d1;
            udma_desc_1d_t *ds = &desc_bank[nxt][1].d1;
            udma_build_1d(dq, ds,   g_ctx.q8_cluster_job.qs_all + (r_off << 8), slot_buf[nxt] + 0u,          q_bytes, ctrl_flags);
            udma_build_1d(ds, NULL, g_ctx.q8_cluster_job.sc_all + (r_off << 3), slot_buf[nxt] + 96u * 1024u, s_bytes, ctrl_flags);
            udma_desc_publish(dq);
            udma_desc_publish(ds);
            udma_start(dq);
        }

        q8_gemv_256_vtcm(
            slot_buf[cur],
            (const uint16_t *)(slot_buf[cur] + 96u * 1024u),
            g_ctx.q8_cluster_job.out + (size_t)c_cur * rpc,
            rpc, sc_pad64
        );

        c_cur = c_next;
        cur = nxt;
    }

    __atomic_fetch_or(&g_ctx.q8_cluster_job.udma_status, dm_st, __ATOMIC_RELAXED);
    __atomic_fetch_or(&g_ctx.q8_cluster_job.udma_flags, sw_flags, __ATOMIC_RELAXED);
}

static void run_hmx_pack_act_slice(uint32_t tid);
static void run_hmx_q4_gemm_b_slice(uint32_t tid);
static void run_hmx_bench_wexp_slice(uint32_t tid);
static void run_hmx_bench_outcvt_slice(uint32_t tid);
static void run_hmx_attn_pack_q_slice(uint32_t tid);
static void run_hmx_attn_exp_k_slice(uint32_t tid);
static void run_hmx_attn_softmax_slice(uint32_t tid);
static void run_hmx_attn_exp_v_slice(uint32_t tid);
static void run_hmx_attn_acc_o_slice(uint32_t tid);
static void run_hmx_fused_gu_geglu_slice(uint32_t tid);
static void run_hmx_fused_rescale_act_slice(uint32_t tid);
static void run_hmx_attn_scan_sc_slice(uint32_t tid);
static void hmx_release_op_lock(void);
