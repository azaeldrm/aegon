// DMA self-test and the memcpy job.
// Part of aegon_dsp_skel.c, included there in order.

static inline void udma_probe_record_dstate(
    udma_probe_job_t *pj, uint32_t tid, const udma_desc_1d_t *head, const udma_desc_1d_t *tail
) {
    uint32_t h_done = udma_desc_is_done(head);
    uint32_t t_done = tail ? udma_desc_is_done(tail) : h_done;
    if (h_done || t_done) {
        __atomic_store_n(&pj->dstate_any_set, 1u, __ATOMIC_RELAXED);
    }
    if (!h_done || !t_done) {
        __atomic_store_n(&pj->dstate_all_fail, 1u, __ATOMIC_RELAXED);
    }
    uint32_t bits = (t_done ? (1u << (tid & 3u)) : 0u) | (h_done ? (1u << (4u + (tid & 3u))) : 0u);
    if (bits) __atomic_fetch_or(&pj->dstate_tid_bits, bits, __ATOMIC_RELAXED);
}

// 4-HVX User DMA hardware probe worker (Method 20: op_udma_probe & op_init self-probe).
// Subtest 0: 1D small + static 2-desc chain (4T x 2 x 2 KB) + safe dmwait-after-idle check
// Subtest 1: 1D dynamic dmlink (4T x 2 x 4 KB)
// Subtest 2: 2D strided copy (4T x 16 rows x 128 B, src_stride=256 -> dst_stride=128)
// Subtest 3: 1D large DDR->VTCM throughput (4T x 256 KB x bw_iters; verified by op_udma_probe after timing)
__attribute__((noinline))
static void run_udma_probe_slice(uint32_t tid) {
    udma_probe_job_t *pj = &g_ctx.udma_probe_job;
    uint8_t *slot_base = g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES;
    udma_desc_slot_t *desc_base = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR;
    uint32_t ctrl_flags = pj->ctrl_flags;
    uint64_t timeout_ticks = pj->timeout_ticks;

    if (pj->subtest == 0u) {
        // 1D small static 2-descriptor chain: 2 x 2048 B = 4096 B per thread
        uint32_t base_off = tid * 4096u;
        __builtin_memset(slot_base, 0x5A, 4096u);
        udma_desc_1d_t *d0 = &desc_base[0].d1;
        udma_desc_1d_t *d1 = &desc_base[1].d1;
        udma_build_1d(d0, d1,   pj->src_ddr + base_off,         slot_base,         2048u, ctrl_flags);
        udma_build_1d(d1, NULL, pj->src_ddr + base_off + 2048u, slot_base + 2048u, 2048u, ctrl_flags);
        udma_desc_publish(d0);
        udma_desc_publish(d1);
        udma_start(d0);

        uint32_t st = 0u;
        int rc = udma_wait_bounded(timeout_ticks, &st);
        if (rc == UDMA_OK) {
            // Engine is already confirmed IDLE by dmpoll -> safe, non-hanging check of dmwait!
            uint32_t wst = udma_wait();
            st |= wst;
            if (udma_status_is_error(wst)) rc = UDMA_ERR_DM;
        }
        __atomic_fetch_or(&pj->dm_status_acc, st, __ATOMIC_RELAXED);
        if (rc == UDMA_ERR_TIMEOUT) {
            __atomic_store_n(&pj->timeout_acc, 1u, __ATOMIC_RELAXED);
            return;
        }
        if (rc != UDMA_OK) {
            __atomic_store_n(&pj->err_acc, 1u, __ATOMIC_RELAXED);
            return;
        }
        udma_probe_record_dstate(pj, tid, d0, d1);
        uint32_t bad = 0u;
        for (uint32_t i = 0u; i < 4096u; i++) {
            if (slot_base[i] != udma_probe_pattern_byte(base_off + i)) {
                if (bad == 0u) __atomic_store_n(&pj->first_bad_off, base_off + i, __ATOMIC_RELAXED);
                bad++;
            }
        }
        if (bad) __atomic_fetch_add(&pj->mismatch_acc, bad, __ATOMIC_RELAXED);
        return;
    }

    if (pj->subtest == 1u) {
        // 1D dynamic dmlink: 2 x 4096 B = 8192 B per thread
        uint32_t base_off = tid * 8192u;
        __builtin_memset(slot_base, 0xA5, 8192u);
        udma_desc_1d_t *d0 = &desc_base[0].d1;
        udma_desc_1d_t *d1 = &desc_base[1].d1;
        udma_build_1d(d0, NULL, pj->src_ddr + base_off,         slot_base,         4096u, ctrl_flags);
        udma_build_1d(d1, NULL, pj->src_ddr + base_off + 4096u, slot_base + 4096u, 4096u, ctrl_flags);
        udma_desc_publish(d0);
        udma_desc_publish(d1);
        udma_start(d0);
        udma_link(d0, d1);

        uint32_t st = 0u;
        int rc = udma_wait_bounded(timeout_ticks, &st);
        __atomic_fetch_or(&pj->dm_status_acc, st, __ATOMIC_RELAXED);
        if (rc == UDMA_ERR_TIMEOUT) {
            __atomic_store_n(&pj->timeout_acc, 1u, __ATOMIC_RELAXED);
            return;
        }
        if (rc != UDMA_OK) {
            __atomic_store_n(&pj->err_acc, 1u, __ATOMIC_RELAXED);
            return;
        }
        udma_probe_record_dstate(pj, tid, d0, d1);
        uint32_t bad = 0u;
        for (uint32_t i = 0u; i < 8192u; i++) {
            if (slot_base[i] != udma_probe_pattern_byte(base_off + i)) {
                if (bad == 0u) __atomic_store_n(&pj->first_bad_off, base_off + i, __ATOMIC_RELAXED);
                bad++;
            }
        }
        if (bad) __atomic_fetch_add(&pj->mismatch_acc, bad, __ATOMIC_RELAXED);
        return;
    }

    if (pj->subtest == 2u) {
        // 2D strided copy: 16 rows x 128 B, src_stride=256 B -> dst_stride=128 B
        uint32_t rows_2d = 16u;
        uint32_t w_2d    = 128u;
        uint32_t s_str   = 256u;
        uint32_t d_str   = 128u;
        uint32_t base_off = tid * (rows_2d * s_str);
        __builtin_memset(slot_base, 0x3C, rows_2d * d_str);
        udma_desc_2d_t *d2 = &desc_base[0].d2;
        udma_build_2d(
            d2, NULL,
            pj->src_ddr + base_off, slot_base,
            (uint16_t)w_2d, (uint16_t)rows_2d, (uint16_t)s_str, (uint16_t)d_str,
            ctrl_flags
        );
        udma_desc_publish(d2);
        udma_start(d2);

        uint32_t st = 0u;
        int rc = udma_wait_bounded(timeout_ticks, &st);
        __atomic_fetch_or(&pj->dm_status_acc, st, __ATOMIC_RELAXED);
        if (rc == UDMA_ERR_TIMEOUT) {
            __atomic_store_n(&pj->timeout_acc, 1u, __ATOMIC_RELAXED);
            return;
        }
        if (rc != UDMA_OK) {
            __atomic_store_n(&pj->err_acc, 1u, __ATOMIC_RELAXED);
            return;
        }
        udma_probe_record_dstate(pj, tid, &desc_base[0].d1, NULL);
        uint32_t bad = 0u;
        for (uint32_t r = 0u; r < rows_2d; r++) {
            for (uint32_t c = 0u; c < w_2d; c++) {
                uint32_t src_idx = base_off + r * s_str + c;
                if (slot_base[r * d_str + c] != udma_probe_pattern_byte(src_idx)) {
                    if (bad == 0u) __atomic_store_n(&pj->first_bad_off, src_idx, __ATOMIC_RELAXED);
                    bad++;
                }
            }
        }
        if (bad) __atomic_fetch_add(&pj->mismatch_acc, bad, __ATOMIC_RELAXED);
        return;
    }

    if (pj->subtest == 3u) {
        // 1D large DDR->VTCM throughput: 256 KB per thread (1 MB total across 4 threads) x bw_iters
        uint32_t chunk_len = pj->src_bytes / g_ctx.n_threads;
        if (chunk_len > UDMA_THR_BUF_BYTES) chunk_len = UDMA_THR_BUF_BYTES;
        chunk_len &= ~127u;
        uint32_t base_off = tid * chunk_len;
        udma_desc_1d_t *d0 = &desc_base[0].d1;

        for (uint32_t it = 0u; it < pj->bw_iters; it++) {
            udma_build_1d(d0, NULL, pj->src_ddr + base_off, slot_base, chunk_len, ctrl_flags);
            udma_desc_publish(d0);
            udma_start(d0);
            uint32_t st = 0u;
            int rc = udma_wait_bounded(timeout_ticks, &st);
            __atomic_fetch_or(&pj->dm_status_acc, st, __ATOMIC_RELAXED);
            if (rc == UDMA_ERR_TIMEOUT) {
                __atomic_store_n(&pj->timeout_acc, 1u, __ATOMIC_RELAXED);
                return;
            }
            if (rc != UDMA_OK) {
                __atomic_store_n(&pj->err_acc, 1u, __ATOMIC_RELAXED);
                return;
            }
        }
        udma_probe_record_dstate(pj, tid, d0, NULL);
        return;
    }
}

// 4-HVX parallel 128B vector scatter-restore for Qwen3.5 DeltaNet speculative verify rollback (< 0.8 ms!)
__attribute__((noinline))
static void run_memcpy_list_slice(uint32_t tid) {
    const memcpy_list_job_t *mj = &g_ctx.memcpy_list_job;
    uint32_t nt = g_ctx.n_threads;
    uint8_t *dst_base = mj->dst_base;
    const uint8_t *src_base = mj->src_base;
    const memcpy_entry_t *entries = mj->entries;
    uint32_t num_entries = mj->num_entries;

    for (uint32_t i = 0; i < num_entries; i++) {
        uint32_t n_bytes = entries[i].n_bytes;
        uint32_t n_vecs = n_bytes >> 7;
        uint8_t *d_ptr = dst_base + entries[i].dst_off;
        const uint8_t *s_ptr = src_base + entries[i].src_off;

        if (n_vecs > 0u) {
            uint32_t chunk = (n_vecs + nt - 1u) / nt;
            uint32_t v0 = tid * chunk;
            uint32_t v1 = v0 + chunk;
            if (v1 > n_vecs) v1 = n_vecs;
            if (v0 < v1) {
                HVX_Vector *dv = (HVX_Vector *)d_ptr;
                const HVX_Vector *sv = (const HVX_Vector *)s_ptr;
                uint32_t warm = (v1 - v0) < 32u ? (v1 - v0) : 32u;
                l2fetch_1d(sv + v0, warm << 7);
                uint32_t v = v0;
                for (; v + 4u <= v1; v += 4u) {
                    if (((v - v0) & 31u) == 0u && v + 32u < v1) {
                        uint32_t pf = (v1 - (v + 32u)) < 32u ? (v1 - (v + 32u)) : 32u;
                        l2fetch_1d(sv + v + 32u, pf << 7);
                    }
                    HVX_Vector x0 = sv[v + 0u];
                    HVX_Vector x1 = sv[v + 1u];
                    HVX_Vector x2 = sv[v + 2u];
                    HVX_Vector x3 = sv[v + 3u];
                    dv[v + 0u] = x0;
                    dv[v + 1u] = x1;
                    dv[v + 2u] = x2;
                    dv[v + 3u] = x3;
                }
                for (; v < v1; v++) {
                    dv[v] = sv[v];
                }
            }
        }
        if (tid == 0u) {
            uint32_t done_b = n_vecs << 7;
            if (done_b < n_bytes) {
                __builtin_memcpy(d_ptr + done_b, s_ptr + done_b, n_bytes - done_b);
            }
        }
    }
}
