// Benchmark and self-test methods, the drafter method switch, and reading or restoring session state.
// Part of aegon_dsp_skel.c, included there in order.

static int op_mtp_dispatch(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (n_in < 1u || pra[0].buf.nLen < sizeof(uint32_t)) return -2;
    uint32_t subop = *(const uint32_t *)pra[0].buf.pv;
    switch (subop) {
        case MTP_SUBOP_QWEN35_COMMIT:
        case MTP_SUBOP_QWEN35_DRAFT:
            return op_mtp_qwen35(pra, n_in, n_out);
        case MTP_SUBOP_Q8_BENCH:
            return op_mtp_q8_bench(pra, n_in, n_out);
        case MTP_SUBOP_GEMMA4_DRAFT:
            return op_mtp_gemma4(pra, n_in, n_out);
        case DSPARK_SUBOP_INGEST:
        case DSPARK_SUBOP_DRAFT:
            return op_dspark(pra, n_in, n_out);
        default:
            return -2;
    }
}

// Method 17: Head-Major GQA Attention Oracle & Bandwidth Benchmark (FP16 Vhf & Q8_G32)
// in[0]: q_f32[n_heads * hd]
// in[1]: k_f32[n_kv * kv_cap * hd] (head-major)
// in[2]: v_f32[n_kv * kv_cap * hd] (head-major)
// in[3]: uint32_t[8..9] { n_heads, n_kv, hd, seq_len, iters, is_sliding, start_pos, kv_cap, [kv_fmt] }
//        kv_fmt omitted or 0 -> KV_FMT_F16 (legacy default); 1 -> KV_FMT_F16; 2 -> KV_FMT_Q8
// out[0]: attn_out[n_heads * hd]
// out[1]: kv_buf scratch in rpcmem (F16: 2*n_kv*kv_cap*hd*2B; Q8: 2*align128(kv_q8_tensor_bytes))
// out[2]: uint64_t[4..5] { cycles, utimer_ticks, unique_kv_bytes_read * iters, g_sz, [store_ticks] }
static int op_attn_fp16_bench(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 4 || n_out < 3) return -1;
    const float *q_in = (const float *)pra[0].buf.pv;
    const float *k_in = (const float *)pra[1].buf.pv;
    const float *v_in = (const float *)pra[2].buf.pv;
    const uint32_t *p = (const uint32_t *)pra[3].buf.pv;
    float *out = (float *)pra[n_in].buf.pv;
    uint8_t *kv_buf = (uint8_t *)pra[n_in + 1].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 2].buf.pv;

    uint32_t n_heads = p[0];
    uint32_t n_kv = p[1];
    uint32_t hd = p[2];
    uint32_t seq_len = p[3];
    uint32_t iters = p[4] ? p[4] : 1u;
    uint32_t is_sliding = (pra[3].buf.nLen >= 24u) ? p[5] : 0u;
    uint32_t start_pos  = (pra[3].buf.nLen >= 28u) ? p[6] : 0u;
    uint32_t kv_cap     = (pra[3].buf.nLen >= 32u && p[7] > 0u) ? p[7] : seq_len;
    uint32_t kv_fmt     = (pra[3].buf.nLen >= 36u && p[8] != 0u) ? p[8] : KV_FMT_F16;
    if (kv_fmt != KV_FMT_F16 && kv_fmt != KV_FMT_Q8) return -2;
    if (n_heads == 0u || n_kv == 0u || (n_heads % n_kv) != 0u) return -2;
    if (hd < 64u || hd > 512u || (hd & 63u) != 0u) return -2;
    if (kv_fmt == KV_FMT_Q8 && !kv_q8_valid_hd(hd)) return -2;
    if ((size_t)n_heads * hd > 16384u) return -2;
    if (seq_len == 0u || seq_len > kv_cap || kv_cap > kv_max_capacity_for_fmt(kv_fmt)) return -2;

    const void *kv_k_ptr = NULL;
    const void *kv_v_ptr = NULL;
    if (kv_fmt == KV_FMT_Q8) {
        size_t t_bytes = kv_q8_tensor_bytes(n_kv, kv_cap, hd);
        size_t t_stride = (t_bytes + 127u) & ~(size_t)127u;
        if ((size_t)pra[n_in + 1].buf.nLen < 2u * t_stride) return -3;
        kv_k_ptr = kv_buf;
        kv_v_ptr = kv_buf + t_stride;
    } else {
        size_t kv_half_bytes = (size_t)n_kv * kv_cap * hd * 2u;
        if ((size_t)pra[n_in + 1].buf.nLen < 2u * kv_half_bytes) return -3;
        kv_k_ptr = kv_buf;
        kv_v_ptr = kv_buf + kv_half_bytes;
    }

    // 128B-aligned scratch in g_l2_scratch (768 KB total)
    float *q_buf    = (float *)(g_l2_scratch +   0u * 1024u); // 64 KB (up to 16384 f32)
    float *attn_out = (float *)(g_l2_scratch +  64u * 1024u); // 64 KB
    float *scores   = (float *)(g_l2_scratch + 128u * 1024u); // 256 KB (4 * 64 KB)
    _Static_assert(128u * 1024u + 256u * 1024u <= sizeof(g_l2_scratch), "Method 17 attention bench scratch exceeds g_l2_scratch");
    __builtin_memcpy(q_buf, q_in, (size_t)n_heads * hd * sizeof(float));

    int locked = 0;
    locked = hvx_enter();

    uint64_t ts0 = read_utimer();
    if (kv_fmt == KV_FMT_Q8) {
        size_t sc_off = kv_q8_scale_offset(n_kv, kv_cap, hd);
        uint32_t n_grp = hd >> 5;
        int8_t   *kv_k_q  = (int8_t *)kv_k_ptr;
        uint16_t *kv_k_sc = (uint16_t *)((uint8_t *)kv_k_ptr + sc_off);
        int8_t   *kv_v_q  = (int8_t *)kv_v_ptr;
        uint16_t *kv_v_sc = (uint16_t *)((uint8_t *)kv_v_ptr + sc_off);
        for (uint32_t h = 0; h < n_kv; h++) {
            for (uint32_t s = 0; s < kv_cap; s++) {
                size_t hs_idx = (size_t)h * kv_cap + s;
                size_t off = hs_idx * hd;
                hvx_store_f32_as_kv_q8(k_in + off, kv_k_q + off, kv_k_sc + hs_idx * n_grp, hd);
                hvx_store_f32_as_kv_q8(v_in + off, kv_v_q + off, kv_v_sc + hs_idx * n_grp, hd);
            }
        }
    } else {
        uint16_t *kv_k_hf = (uint16_t *)kv_k_ptr;
        uint16_t *kv_v_hf = (uint16_t *)kv_v_ptr;
        for (uint32_t h = 0; h < n_kv; h++) {
            for (uint32_t s = 0; s < kv_cap; s++) {
                size_t off = ((size_t)h * kv_cap + s) * hd;
                hvx_store_f32_as_vhf(k_in + off, kv_k_hf + off, hd);
                hvx_store_f32_as_vhf(v_in + off, kv_v_hf + off, hd);
            }
        }
    }
    uint64_t store_ticks = read_utimer() - ts0;

    float attn_scale = 1.0f / dsp_sqrtf((float)hd);
    g_ctx.job_kind = JOB_KIND_ATTN;
    g_ctx.attn_job.q_buf = q_buf;
    g_ctx.attn_job.kv_k_base = (const float *)kv_k_ptr;
    g_ctx.attn_job.kv_v_base = (const float *)kv_v_ptr;
    g_ctx.attn_job.gate_buf = NULL;
    g_ctx.attn_job.attn_out = attn_out;
    g_ctx.attn_job.scores_base = scores;
    g_ctx.attn_job.attn_scale = attn_scale;
    g_ctx.attn_job.n_heads = n_heads;
    g_ctx.attn_job.n_kv = n_kv;
    g_ctx.attn_job.hd = hd;
    g_ctx.attn_job.kv_stride = n_kv * hd;
    g_ctx.attn_job.kv_capacity = kv_cap;
    g_ctx.attn_job.is_sliding = is_sliding;
    g_ctx.attn_job.start_pos = start_pos;
    g_ctx.attn_job.seq_len = seq_len;
    g_ctx.attn_job.kv_fmt = kv_fmt;
    g_ctx.attn_job.head_gate_buf = NULL;

    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    for (uint32_t it = 0; it < iters; it++) {
        dispatch_current_job();
    }
    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();

    hvx_leave(locked);

    __builtin_memcpy(out, attn_out, (size_t)n_heads * hd * sizeof(float));

    uint32_t G = n_heads / n_kv;
    uint32_t g_sz = 1u;
    if (kv_fmt == KV_FMT_Q8) {
        if (G == 5u && (n_heads / 5u) >= g_ctx.n_threads) g_sz = 5u;
        else if ((G & 3u) == 0u && (n_heads >> 2) >= g_ctx.n_threads) g_sz = 4u;
        else if ((G & 1u) == 0u && (n_heads >> 1) >= g_ctx.n_threads) g_sz = 2u;
    } else {
        uint32_t scores_stride = (seq_len + 31u) & ~31u;
        if (G == 5u && hd == 64u && (n_heads / 5u) >= g_ctx.n_threads && (5u * scores_stride <= 16384u)) g_sz = 5u;
        else if ((G & 3u) == 0u && (n_heads >> 2) >= g_ctx.n_threads && (4u * scores_stride <= 16384u)) g_sz = 4u;
        else if ((G & 1u) == 0u && (n_heads >> 1) >= g_ctx.n_threads && (2u * scores_stride <= 16384u)) g_sz = 2u;
    }

    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = (kv_fmt == KV_FMT_Q8)
        ? ((uint64_t)n_kv * (uint64_t)seq_len * (uint64_t)(hd + (hd >> 4)) * 2ULL * (uint64_t)iters)
        : ((uint64_t)n_kv * (uint64_t)seq_len * (uint64_t)hd * 4ULL * (uint64_t)iters);
    stats[3] = g_sz;
    if (pra[n_in + 2].buf.nLen >= 5u * sizeof(uint64_t)) {
        stats[4] = store_ticks;
    }
    return 0;
}

// Method 18: 4-HVX Parallel DeltaNet Snapshot Restore for Qwen3.5 Speculative Decoding (< 0.8 ms!)
// in[0]: qwen35_restore_desc_t { state_dsp_va, snap_slot_dsp_va, num_entries, entries[...] }
// out[0]: uint64_t[2] stats { cycles, utimer_ticks }
static int op_qwen35_restore_deltanet_snap(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 1 || n_out < 1) return -1;
    if (pra[0].buf.nLen < 16u || pra[n_in].buf.nLen < 16u) return -2;
    const qwen35_restore_desc_t *desc = (const qwen35_restore_desc_t *)pra[0].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in].buf.pv;
    if (desc->num_entries > MAX_RESTORE_ENTRIES) {
        return -3;
    }
    if (desc->num_entries == 0u) {
        stats[0] = 0u;
        stats[1] = 0u;
        return 0;
    }
    if (desc->state_dsp_va == 0u || desc->snap_slot_dsp_va == 0u) {
        return -3;
    }

    int locked = 0;
    locked = hvx_enter();
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();

    if (desc->num_entries > 0u) {
        g_ctx.job_kind = JOB_KIND_MEMCPY_LIST;
        g_ctx.memcpy_list_job.dst_base = (uint8_t *)(uintptr_t)desc->state_dsp_va;
        g_ctx.memcpy_list_job.src_base = (const uint8_t *)(uintptr_t)desc->snap_slot_dsp_va;
        g_ctx.memcpy_list_job.entries = desc->entries;
        g_ctx.memcpy_list_job.num_entries = desc->num_entries;
        dispatch_current_job();
    }

    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    hvx_leave(locked);

    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    return 0;
}

// Method 19: Pure-HVX Q3_G32 GEMV (batch == 1) & Batched GEMM (batch = 2..32) Oracle & Benchmark!
// in[0]: mat_buf (or 4B dummy if dsp_va != 0)
// in[1]: x[batch * cols] f32
// in[2]: uint32_t[7..9] { rows, cols, hi1_off, sc_off, batch, iters, dsp_va, [udma_mode], [udma_tile_cap] }
// out[0]: y[batch * rows] f32
// out[1]: uint64_t[4] { cycles, utimer_ticks, total_weight_bytes * iters, (udma_mode) ? udma_packed_stats : batch }
static int op_q3_g32_bench(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 3 || n_out < 2) return -1;
    if (pra[2].buf.nLen < 16u || pra[n_in + 1].buf.nLen < 32u) return -2;
    const uint32_t *p = (const uint32_t *)pra[2].buf.pv;
    uint32_t rows      = p[0];
    uint32_t cols      = p[1];
    uint32_t hi1_off   = p[2];
    uint32_t sc_off    = p[3];
    uint32_t batch     = (pra[2].buf.nLen >= 20u && p[4] > 0u) ? p[4] : 1u;
    uint32_t iters     = (pra[2].buf.nLen >= 24u && p[5] > 0u) ? p[5] : 1u;
    uint32_t dsp_va    = (pra[2].buf.nLen >= 28u) ? p[6] : 0u;
    uint32_t has_udma_mode = (pra[2].buf.nLen >= 32u && p[7] != 0xffffffffu) ? 1u : 0u;
    uint32_t udma_mode     = has_udma_mode ? p[7] : 0u;
    uint32_t udma_tile_cap = (pra[2].buf.nLen >= 36u && p[8] > 0u) ? p[8] : UDMA_DEFAULT_TILE_CAP;
    uint32_t flags         = (pra[2].buf.nLen >= 40u) ? p[9] : 0u;
    if ((flags & ~AEGON_GEMV_FLAG_STRIPE) != 0u) return -2;
    uint32_t stripe_mode   = (flags & AEGON_GEMV_FLAG_STRIPE) ? 1u : 0u;
    if (rows == 0u || cols < 512u || cols > 16384u || (cols & 511u) != 0u || batch > MAX_PREFILL_B) return -3;
    if (stripe_mode && !striped_vtcm_ready()) return -2;

    const uint8_t *w_base = dsp_va ? (const uint8_t *)(uintptr_t)dsp_va : (const uint8_t *)pra[0].buf.pv;
    const float *x = (const float *)pra[1].buf.pv;
    float *y = (float *)pra[n_in].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 1].buf.pv;

    int locked = 0;
    locked = hvx_enter();

    uint32_t udma_status_acc = 0u;
    uint32_t udma_flags_acc  = 0u;
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    for (uint32_t it = 0; it < iters; it++) {
        if (stripe_mode) {
            dispatch_q3_stripe_quant_xb(x, batch, cols, 0u);
            if (has_udma_mode) {
                uint32_t eff_mode = (udma_mode != 0u && g_ctx.vtcm_bytes >= UDMA_VTCM_MIN_BYTES) ? udma_mode : 0u;
                dispatch_q3_stripe_gemm_b_mode(
                    w_base, w_base + hi1_off, (const uint16_t *)(w_base + sc_off),
                    rows, cols, batch, y, eff_mode, udma_tile_cap, &udma_status_acc, &udma_flags_acc
                );
            } else {
                dispatch_q3_stripe_gemm_b(w_base, w_base + hi1_off, (const uint16_t *)(w_base + sc_off), rows, cols, batch, y);
            }
            continue;
        }
        if (batch == 1u) {
            dispatch_quant_q3_act(x, cols);
            if (has_udma_mode) {
                if (udma_mode != 0u && g_ctx.vtcm_bytes >= UDMA_VTCM_MIN_BYTES) {
                    dispatch_q3_gemv_udma(
                        w_base, w_base + hi1_off, (const uint16_t *)(w_base + sc_off),
                        rows, cols, y, udma_mode, udma_tile_cap, &udma_status_acc, &udma_flags_acc
                    );
                } else {
                    dispatch_q3_gemv(w_base, w_base + hi1_off, (const uint16_t *)(w_base + sc_off), rows, cols, y);
                }
            } else {
                dispatch_q3_gemv_maybe_udma(w_base, w_base + hi1_off, (const uint16_t *)(w_base + sc_off), rows, cols, y);
            }
        } else {
            dispatch_quant_q3_xb(x, batch, cols);
            if (has_udma_mode) {
                if (udma_mode != 0u && g_ctx.vtcm_bytes >= UDMA_VTCM_MIN_BYTES) {
                    dispatch_q3_gemm_b_mode(
                        w_base, w_base + hi1_off, (const uint16_t *)(w_base + sc_off),
                        rows, cols, batch, y, udma_mode, udma_tile_cap, &udma_status_acc, &udma_flags_acc
                    );
                } else {
                    dispatch_q3_gemm_b_mode(
                        w_base, w_base + hi1_off, (const uint16_t *)(w_base + sc_off),
                        rows, cols, batch, y, 0u, UDMA_DEFAULT_TILE_CAP, NULL, NULL
                    );
                }
            } else {
                dispatch_q3_gemm_b(w_base, w_base + hi1_off, (const uint16_t *)(w_base + sc_off), rows, cols, batch, y);
            }
        }
    }
    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();

    hvx_leave(locked);

    uint64_t mat_bytes = (uint64_t)rows * (uint64_t)((cols >> 2) + (cols >> 3) + ((cols >> 5) << 1));
    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = mat_bytes * (uint64_t)iters;
    stats[3] = (has_udma_mode && udma_mode != 0u)
        ? udma_pack_stats(udma_status_acc, udma_flags_acc)
        : (uint64_t)batch;
    return 0;
}

// Method 20: Hardware User-DMA (uDMA) Self-Test & DDR->VTCM Bandwidth Probe (4-HVX, bounded polling!)
// in[0]: src_ddr (>= 1 MB rpcmem buffer filled with udma_probe_pattern_byte(idx))
// in[1]: uint32_t[4] { flags, timeout_ms, bw_iters, reserved }
//        flags: bit 0 = src_bypass (default 1 when nLen < 4), bit 1 = run_2d, bit 2 = run_dmlink, bit 3 = clear g_udma_disabled
// out[0]: udma_probe_report_t (320 bytes = 40 x uint64_t)
static int op_udma_probe(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 2 || n_out < 1) return -1;
    if (pra[0].buf.nLen < (64u * 1024u) || pra[n_in].buf.nLen < sizeof(udma_probe_report_t)) return -2;

    const uint8_t *src_ddr = (const uint8_t *)pra[0].buf.pv;
    uint32_t src_bytes = pra[0].buf.nLen;
    uint32_t flags      = (pra[1].buf.nLen >= 4u)  ? ((const uint32_t *)pra[1].buf.pv)[0] : 0x7u;
    uint32_t timeout_ms = (pra[1].buf.nLen >= 8u)  ? ((const uint32_t *)pra[1].buf.pv)[1] : 0u;
    uint32_t bw_iters   = (pra[1].buf.nLen >= 12u) ? ((const uint32_t *)pra[1].buf.pv)[2] : 0u;
    if (timeout_ms == 0u) timeout_ms = UDMA_DEFAULT_TIMEOUT_MS;
    if (bw_iters == 0u)   bw_iters   = 16u;
    if (flags & (1u << 3)) {
        __atomic_store_n(&g_udma_disabled, 0u, __ATOMIC_RELEASE);
    }

    udma_probe_report_t *rep = (udma_probe_report_t *)pra[n_in].buf.pv;
    __builtin_memset(rep, 0, sizeof(*rep));
    rep->version    = 1u;
    rep->n_threads  = g_ctx.n_threads;
    rep->vtcm_bytes = g_ctx.vtcm_bytes;
    rep->src_bypass = (flags & 1u) ? 1u : 0u;

    if (g_ctx.vtcm_bytes < VTCM_TOTAL_USED_BYTES || __atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) != 0u) {
        rep->g_udma_ok_val  = __atomic_load_n(&g_udma_ok, __ATOMIC_ACQUIRE);
        rep->g_udma_dis_val = __atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE);
        return 0;
    }

    // Diagnostic staged bring-up (flags bits [7:4]), caller thread only, no worker pool:
    //   1 = dry run (dispatch check), 2 = build descriptors, 3 = + release publish,
    //   4 = + dmpoll (no start), 5 = + dmstart of a single 2 KB 1D descriptor + bounded wait.
    // Result: tests[0].pass = stage reached, tests[0].dm_status = last DM0 word.
    {
        uint32_t stage = (flags >> 4) & 0xFu;
        if (stage != 0u) {
            udma_probe_test_t *tr = &rep->tests[0];
            tr->pass = 1u;
            if (stage >= 2u) {
                // stage 6: desc DDR, dst VTCM; 7: desc DDR, dst DDR; 8: desc VTCM, dst DDR
                static udma_desc_1d_t s_diag_desc __attribute__((aligned(64)));
                static uint8_t s_diag_dst[2048] __attribute__((aligned(128)));
                udma_desc_1d_t *d0 = (stage == 6u || stage == 7u) ? &s_diag_desc : &g_ctx.udma_desc_vtcm[0].d1;
                uint8_t *dst = (stage == 7u || stage == 8u) ? s_diag_dst : g_ctx.udma_buf_vtcm;
                __builtin_memset(dst, 0x5A, 2048u);
                udma_build_1d(d0, NULL, src_ddr, dst, 2048u, (flags & 1u) ? UDMA_CTRL_SRC_BYPASS : 0u);
                tr->pass = 2u;
                if (stage >= 6u) { udma_dcache_clean_range(d0, sizeof(*d0)); udma_dcache_clean_range(dst, 2048u); }
                if (stage >= 3u) { udma_desc_publish(d0); tr->pass = 3u; }
                if (stage >= 4u) { tr->dm_status = udma_poll(); tr->pass = 4u; }
                if (stage >= 5u) {
                    uint32_t st = 0u;
                    uint64_t t0 = read_utimer();
                    udma_start(d0);
                    int rc = udma_wait_bounded((uint64_t)timeout_ms * UDMA_UTIMER_TICKS_PER_MS, &st);
                    tr->utimer_ticks = read_utimer() - t0;
                    tr->dm_status = st;
                    tr->timeout_flag = (rc == UDMA_ERR_TIMEOUT) ? 1u : 0u;
                    uint32_t bad = 0u;
                    for (uint32_t i = 0u; i < 2048u; i++) if (dst[i] != src_ddr[i]) bad++;
                    tr->mismatch_count = bad;
                    tr->bytes = 2048u;
                    tr->first_bad_off = (uint64_t)(uint32_t)rc;
                    tr->pass = 5u;
                }
            }
            return 0;
        }
    }

    uint32_t ctrl_flags = (flags & 1u) ? UDMA_CTRL_SRC_BYPASS : 0u;
    uint64_t timeout_ticks = (uint64_t)timeout_ms * UDMA_UTIMER_TICKS_PER_MS;
    uint32_t run_2d     = (flags & (1u << 1)) ? 1u : 0u;
    uint32_t run_dmlink = (flags & (1u << 2)) ? 1u : 0u;

    int locked = 0;
    locked = hvx_enter();

    uint32_t nt = g_ctx.n_threads;
    uint32_t fatal_trip = 0u;
    uint64_t dstate_mask = 0ULL;

    // Subtest 0: 1D small + static 2-desc chain + dmwait-after-idle (4T x 4 KB)
    {
        udma_probe_job_t *pj = &g_ctx.udma_probe_job;
        __builtin_memset(pj, 0, sizeof(*pj));
        pj->src_ddr       = src_ddr;
        pj->src_bytes     = src_bytes;
        pj->subtest       = 0u;
        pj->ctrl_flags    = ctrl_flags;
        pj->bw_iters      = 1u;
        pj->timeout_ticks = timeout_ticks;
        g_ctx.job_kind    = JOB_KIND_UDMA_PROBE;

        uint64_t c0 = read_upcycle();
        uint64_t t0 = read_utimer();
        dispatch_current_job();
        uint64_t t1 = read_utimer();
        uint64_t c1 = read_upcycle();

        udma_probe_test_t *tr = &rep->tests[0];
        tr->dm_status      = pj->dm_status_acc;
        tr->timeout_flag   = pj->timeout_acc;
        tr->bytes          = (uint64_t)nt * 4096ULL;
        tr->cycles         = c1 - c0;
        tr->utimer_ticks   = t1 - t0;
        tr->mismatch_count = pj->mismatch_acc;
        tr->first_bad_off  = pj->first_bad_off;
        tr->pass = (pj->timeout_acc == 0u && pj->err_acc == 0u && pj->mismatch_acc == 0u) ? 1u : 0u;
        if (pj->timeout_acc == 0u && pj->err_acc == 0u) {
            if (pj->dstate_all_fail == 0u && pj->dstate_any_set != 0u) dstate_mask |= (1ULL << 0);
            if (pj->dstate_any_set != 0u) dstate_mask |= (1ULL << 4);
            dstate_mask |= ((uint64_t)(pj->dstate_tid_bits & 0xFFu)) << 8;
        }
        if (pj->timeout_acc != 0u || pj->err_acc != 0u) {
            __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
            fatal_trip = 1u;
        }
    }

    // Subtest 1: 1D dynamic dmlink (4T x 8 KB)
    if (!fatal_trip && run_dmlink && src_bytes >= nt * 8192u) {
        udma_probe_job_t *pj = &g_ctx.udma_probe_job;
        __builtin_memset(pj, 0, sizeof(*pj));
        pj->src_ddr       = src_ddr;
        pj->src_bytes     = src_bytes;
        pj->subtest       = 1u;
        pj->ctrl_flags    = ctrl_flags;
        pj->bw_iters      = 1u;
        pj->timeout_ticks = timeout_ticks;
        g_ctx.job_kind    = JOB_KIND_UDMA_PROBE;

        uint64_t c0 = read_upcycle();
        uint64_t t0 = read_utimer();
        dispatch_current_job();
        uint64_t t1 = read_utimer();
        uint64_t c1 = read_upcycle();

        udma_probe_test_t *tr = &rep->tests[1];
        tr->dm_status      = pj->dm_status_acc;
        tr->timeout_flag   = pj->timeout_acc;
        tr->bytes          = (uint64_t)nt * 8192ULL;
        tr->cycles         = c1 - c0;
        tr->utimer_ticks   = t1 - t0;
        tr->mismatch_count = pj->mismatch_acc;
        tr->first_bad_off  = pj->first_bad_off;
        tr->pass = (pj->timeout_acc == 0u && pj->err_acc == 0u && pj->mismatch_acc == 0u) ? 1u : 0u;
        if (pj->timeout_acc == 0u && pj->err_acc == 0u) {
            if (pj->dstate_all_fail == 0u && pj->dstate_any_set != 0u) dstate_mask |= (1ULL << 1);
            if (pj->dstate_any_set != 0u) dstate_mask |= (1ULL << 5);
            dstate_mask |= ((uint64_t)(pj->dstate_tid_bits & 0xFFu)) << 16;
        }
        if (pj->timeout_acc != 0u || pj->err_acc != 0u) {
            __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
            fatal_trip = 1u;
        }
    }

    // Subtest 2: 2D strided copy (4T x 16 rows x 128 B, src_stride=256 -> dst_stride=128)
    if (!fatal_trip && run_2d && src_bytes >= nt * 4096u) {
        udma_probe_job_t *pj = &g_ctx.udma_probe_job;
        __builtin_memset(pj, 0, sizeof(*pj));
        pj->src_ddr       = src_ddr;
        pj->src_bytes     = src_bytes;
        pj->subtest       = 2u;
        pj->ctrl_flags    = ctrl_flags;
        pj->bw_iters      = 1u;
        pj->timeout_ticks = timeout_ticks;
        g_ctx.job_kind    = JOB_KIND_UDMA_PROBE;

        uint64_t c0 = read_upcycle();
        uint64_t t0 = read_utimer();
        dispatch_current_job();
        uint64_t t1 = read_utimer();
        uint64_t c1 = read_upcycle();

        udma_probe_test_t *tr = &rep->tests[2];
        tr->dm_status      = pj->dm_status_acc;
        tr->timeout_flag   = pj->timeout_acc;
        tr->bytes          = (uint64_t)nt * 2048ULL;
        tr->cycles         = c1 - c0;
        tr->utimer_ticks   = t1 - t0;
        tr->mismatch_count = pj->mismatch_acc;
        tr->first_bad_off  = pj->first_bad_off;
        tr->pass = (pj->timeout_acc == 0u && pj->err_acc == 0u && pj->mismatch_acc == 0u) ? 1u : 0u;
        if (pj->timeout_acc == 0u && pj->err_acc == 0u) {
            if (pj->dstate_all_fail == 0u && pj->dstate_any_set != 0u) dstate_mask |= (1ULL << 2);
            if (pj->dstate_any_set != 0u) dstate_mask |= (1ULL << 6);
            dstate_mask |= ((uint64_t)(pj->dstate_tid_bits & 0xFFu)) << 24;
        }
        if (pj->timeout_acc != 0u || pj->err_acc != 0u) {
            __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
            fatal_trip = 1u;
        }
    }

    // Subtest 3: 1D large DDR->VTCM throughput (~1 MB across 4 threads x bw_iters) + full byte verification
    if (!fatal_trip) {
        uint32_t chunk_len = src_bytes / nt;
        if (chunk_len > UDMA_THR_BUF_BYTES) chunk_len = UDMA_THR_BUF_BYTES;
        chunk_len &= ~127u;

        // Pre-poison VTCM destination outside the timed window so verification is 100% honest
        for (uint32_t t = 0u; t < nt; t++) {
            __builtin_memset(g_ctx.udma_buf_vtcm + (size_t)t * UDMA_THR_BUF_BYTES, 0x5A, chunk_len);
        }

        udma_probe_job_t *pj = &g_ctx.udma_probe_job;
        __builtin_memset(pj, 0, sizeof(*pj));
        pj->src_ddr       = src_ddr;
        pj->src_bytes     = src_bytes;
        pj->subtest       = 3u;
        pj->ctrl_flags    = ctrl_flags;
        pj->bw_iters      = bw_iters;
        pj->timeout_ticks = timeout_ticks;
        g_ctx.job_kind    = JOB_KIND_UDMA_PROBE;

        uint64_t c0 = read_upcycle();
        uint64_t t0 = read_utimer();
        dispatch_current_job();
        uint64_t t1 = read_utimer();
        uint64_t c1 = read_upcycle();

        uint64_t bad = 0u;
        uint64_t first_bad = 0u;
        if (pj->timeout_acc == 0u && pj->err_acc == 0u) {
            if (pj->dstate_all_fail == 0u && pj->dstate_any_set != 0u) dstate_mask |= (1ULL << 3);
            if (pj->dstate_any_set != 0u) dstate_mask |= (1ULL << 7);
            dstate_mask |= ((uint64_t)(pj->dstate_tid_bits & 0xFFu)) << 32;
            for (uint32_t t = 0u; t < nt; t++) {
                const uint8_t *dst_t = g_ctx.udma_buf_vtcm + (size_t)t * UDMA_THR_BUF_BYTES;
                uint32_t base_off = t * chunk_len;
                for (uint32_t i = 0u; i < chunk_len; i++) {
                    if (dst_t[i] != udma_probe_pattern_byte(base_off + i)) {
                        if (bad == 0u) first_bad = (uint64_t)(base_off + i);
                        bad++;
                    }
                }
            }
        } else {
            __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
        }

        udma_probe_test_t *tr = &rep->tests[3];
        tr->dm_status      = pj->dm_status_acc;
        tr->timeout_flag   = pj->timeout_acc;
        tr->bytes          = (uint64_t)nt * (uint64_t)chunk_len * (uint64_t)bw_iters;
        tr->cycles         = c1 - c0;
        tr->utimer_ticks   = t1 - t0;
        tr->mismatch_count = bad;
        tr->first_bad_off  = first_bad;
        tr->pass = (pj->timeout_acc == 0u && pj->err_acc == 0u && bad == 0u && chunk_len > 0u) ? 1u : 0u;
    }

    hvx_leave(locked);

    // Mark DSP-side g_udma_ok if the core 1D chained + 1 MB throughput checks passed without tripping g_udma_disabled.
    uint32_t ok = (rep->tests[0].pass == 1u && rep->tests[3].pass == 1u
                   && __atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) == 0u) ? 1u : 0u;
    __atomic_store_n(&g_udma_ok, ok, __ATOMIC_RELEASE);

    rep->overall_pass   = ok;
    rep->g_udma_ok_val  = __atomic_load_n(&g_udma_ok, __ATOMIC_ACQUIRE);
    rep->g_udma_dis_val = __atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE);
    rep->dstate_mask    = dstate_mask;
    return 0;
}

// Method 21: Fused Gate+Up+(GeGLU/SwiGLU)+Quant Benchmark & Oracle (Q4_G32 & Q3_G32, l2fetch vs UDMA!)
// in[0]: gate_buf
// in[1]: up_buf
// in[2]: x[cols] f32
// in[3]: uint32_t[9] { rows, cols, hi1_off, sc_off, is_q3, is_silu, dst_is_q3, iters, udma_mode }
// out[0]: y_deq[rows] f32 (dequantized quantized-GLU output from active bank for exact verification!)
// out[1]: uint64_t[4] { cycles, utimer_ticks, total_weight_bytes * iters, packed_udma_stats }
static int op_glu_bench(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 4 || n_out < 2) return -1;
    if (pra[3].buf.nLen < 36u || pra[n_in + 1].buf.nLen < 32u) return -2;
    const uint32_t *p = (const uint32_t *)pra[3].buf.pv;
    uint32_t rows      = p[0];
    uint32_t cols      = p[1];
    uint32_t hi1_off   = p[2];
    uint32_t sc_off    = p[3];
    uint32_t is_q3     = p[4];
    uint32_t is_silu   = p[5];
    uint32_t dst_is_q3 = p[6];
    uint32_t iters     = p[7] ? p[7] : 1u;
    uint32_t udma_mode = p[8];
    if (rows == 0u || (rows & 31u) != 0u || rows > 16384u) return -3;
    if (is_q3 ? (cols < 512u || cols > 16384u || (cols & 511u) != 0u)
              : (cols < 256u || cols > 16384u || (cols & 255u) != 0u)) return -4;

    const uint8_t *gate_base = (const uint8_t *)pra[0].buf.pv;
    const uint8_t *up_base   = (const uint8_t *)pra[1].buf.pv;
    const float *x           = (const float *)pra[2].buf.pv;
    float *y_deq             = (float *)pra[n_in].buf.pv;
    uint64_t *stats          = (uint64_t *)pra[n_in + 1].buf.pv;

    int locked = 0;
    locked = hvx_enter();

    uint32_t udma_status_acc = 0u;
    uint32_t udma_flags_acc  = 0u;
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    uint32_t dst_dtype = dst_is_q3 ? MAT_DTYPE_Q3_G32 : MAT_DTYPE_Q4_G32;
    for (uint32_t it = 0u; it < iters; it++) {
        if (is_q3) {
            dispatch_quant_q3_act(x, cols);
            dispatch_q3_gemv_glu_quant_common(
                gate_base, gate_base + hi1_off, (const uint16_t *)(gate_base + sc_off),
                up_base,   up_base + hi1_off,   (const uint16_t *)(up_base + sc_off),
                rows, cols, is_silu, dst_dtype, 0u, udma_mode, &udma_status_acc, &udma_flags_acc
            );
        } else {
            dispatch_quant_act(x, cols);
            dispatch_q4_gemv_glu_quant_common(
                gate_base, (const uint16_t *)(gate_base + sc_off),
                up_base,   (const uint16_t *)(up_base + sc_off),
                rows, cols, is_silu, dst_dtype, 0u, udma_mode, &udma_status_acc, &udma_flags_acc
            );
        }
    }
    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    hvx_leave(locked);

    // Unpack active quantized bank to f32 for exact verification outside timing window!
    uint32_t n_groups = rows >> 5;
    if (dst_is_q3) {
        for (uint32_t g = 0u; g < n_groups; g++) {
            float sc = 2.0f * f16_bits_to_f32(g_ctx.x_q3_sc_hf[g]);
            for (uint32_t q = 0u; q < 4u; q++) {
                const int8_t *src = g_ctx.x_q3[q] + (g << 3);
                for (uint32_t j = 0u; j < 8u; j++) {
                    y_deq[(g << 5) + (q << 3) + j] = (float)src[j] * sc;
                }
            }
        }
    } else {
        for (uint32_t g = 0u; g < n_groups; g++) {
            float sc = g_ctx.x_sc_f32[g];
            const int8_t *lo = g_ctx.x_lo + (g << 4);
            const int8_t *hi = g_ctx.x_hi + (g << 4);
            for (uint32_t j = 0u; j < 16u; j++) {
                y_deq[(g << 5) + j]       = (float)lo[j] * sc;
                y_deq[(g << 5) + 16u + j] = (float)hi[j] * sc;
            }
        }
    }

    uint64_t mat_bytes = is_q3
        ? (2ULL * (uint64_t)rows * (uint64_t)((cols >> 2) + (cols >> 3) + ((cols >> 5) << 1)))
        : (2ULL * (uint64_t)rows * (uint64_t)((cols >> 1) + ((cols >> 5) << 1)));
    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = mat_bytes * (uint64_t)iters;
    stats[3] = udma_pack_stats(udma_status_acc, udma_flags_acc);
    return 0;
}

// Method 22: Pure-HVX FWHT (B = 64 or 128) Oracle & Benchmark!
// in[0]: x[batch * cols] f32
// in[1]: uint32_t[4] { cols, had_log2, batch, iters }
// out[0]: y[batch * cols] f32
// out[1]: uint64_t[4] { cycles, utimer_ticks, total_bytes * iters, batch }
static int op_fwht_bench(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 2 || n_out < 2) return -1;
    if (pra[1].buf.nLen < 16u || pra[n_in + 1].buf.nLen < 32u) return -2;
    const uint32_t *p = (const uint32_t *)pra[1].buf.pv;
    uint32_t cols     = p[0];
    uint32_t had_log2 = p[1];
    uint32_t batch    = p[2] ? p[2] : 1u;
    uint32_t iters    = p[3] ? p[3] : 1u;
    if ((had_log2 != 0u && had_log2 != 6u && had_log2 != 7u) || cols == 0u) return -3;
    uint32_t blk = had_log2 ? (1u << had_log2) : 32u;
    if ((cols & (blk - 1u)) != 0u) return -3;

    const float *x = (const float *)pra[0].buf.pv;
    float *y = (float *)pra[n_in].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 1].buf.pv;

    int locked = 0;
    locked = hvx_enter();
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    for (uint32_t it = 0; it < iters; it++) {
        dispatch_fwht_f32(x, y, cols, batch, had_log2);
    }
    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    hvx_leave(locked);

    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = (uint64_t)cols * (uint64_t)batch * 4ULL * (uint64_t)iters;
    stats[3] = batch;
    return 0;
}

// Method 23: Pure-HVX Q2_G32 / Q2_G64 Trunk GEMV (batch==1) & Batched GEMM (batch=2..32) + FWHT Oracle & Benchmark!
// in[0]: mat_buf (or 4B dummy if dsp_va != 0)
// in[1]: x[batch * cols] f32
// in[2]: uint32_t[8] { rows, cols, sc_off, is_g64, had_log2, batch, iters, dsp_va }
// out[0]: y[batch * rows] f32
// out[1]: uint64_t[4] { cycles, utimer_ticks, total_weight_bytes * iters, batch }
static int op_q2_trunk_bench(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 3 || n_out < 2) return -1;
    if (pra[2].buf.nLen < 20u || pra[n_in + 1].buf.nLen < 32u) return -2;
    const uint32_t *p = (const uint32_t *)pra[2].buf.pv;
    uint32_t rows     = p[0];
    uint32_t cols     = p[1];
    uint32_t sc_off   = p[2];
    uint32_t is_g64   = p[3];
    uint32_t had_log2 = p[4];
    uint32_t batch    = (pra[2].buf.nLen >= 24u && p[5] > 0u) ? p[5] : 1u;
    uint32_t iters    = (pra[2].buf.nLen >= 28u && p[6] > 0u) ? p[6] : 1u;
    uint32_t dsp_va   = (pra[2].buf.nLen >= 32u) ? p[7] : 0u;
    uint32_t moe_mode = (pra[2].buf.nLen >= 36u) ? p[8] : 0u;
    if (rows == 0u || cols < 512u || cols > 16384u || (cols & 511u) != 0u || batch > MAX_PREFILL_B) return -3;
    if (had_log2 != 0u && had_log2 != 6u && had_log2 != 7u) return -3;
    if (moe_mode != 0u && (batch > 4u || cols > 2048u)) return -3;

    const uint8_t *w_base = dsp_va ? (const uint8_t *)(uintptr_t)dsp_va : (const uint8_t *)pra[0].buf.pv;
    const float *x = (const float *)pra[1].buf.pv;
    float *y = (float *)pra[n_in].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 1].buf.pv;
    uint32_t dtype = is_g64 ? MAT_DTYPE_Q2_G64 : MAT_DTYPE_Q2_G32;
    uint32_t qmask = qmask_for_dtype(dtype);

    int locked = 0;
    locked = hvx_enter();
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    for (uint32_t it = 0; it < iters; it++) {
        if (moe_mode != 0u) {
            uint8_t *qtab = g_l2_scratch;
            if (!is_g64) {
                q2g32_act_view_t views[4];
                for (uint32_t t = 0; t < batch; t++) {
                    uint8_t *slot = qtab + (size_t)t * 2560u;
                    quantize_act_q2g32_had(
                        x + (size_t)t * cols, cols, had_log2,
                        (int8_t *)(slot +    0u), (int8_t *)(slot +  512u),
                        (int8_t *)(slot + 1024u), (int8_t *)(slot + 1536u),
                        (uint16_t *)(slot + 2048u), (int32_t *)(slot + 2176u)
                    );
                    views[t].x0   = (const HVX_Vector *)(slot +    0u);
                    views[t].x1   = (const HVX_Vector *)(slot +  512u);
                    views[t].x2   = (const HVX_Vector *)(slot + 1024u);
                    views[t].x3   = (const HVX_Vector *)(slot + 1536u);
                    views[t].xsc  = (const HVX_Vector *)(slot + 2048u);
                    views[t].xsum = (const HVX_Vector *)(slot + 2176u);
                }
                g_ctx.job_kind = JOB_KIND_Q2G_MOE_ROWS_B;
                g_ctx.q2g_rows_b_job.qs_all = w_base;
                g_ctx.q2g_rows_b_job.sc_all = (const uint16_t *)(w_base + sc_off);
                g_ctx.q2g_rows_b_job.rows = rows;
                g_ctx.q2g_rows_b_job.cols = cols;
                g_ctx.q2g_rows_b_job.m = batch;
                g_ctx.q2g_rows_b_job.is_g64 = 0u;
                g_ctx.q2g_rows_b_job.views = views;
                for (uint32_t t = 0; t < batch; t++) g_ctx.q2g_rows_b_job.out_ptrs[t] = y + (size_t)t * rows;
                dispatch_current_job();
            } else {
                q2g64_act_view_t views[4];
                for (uint32_t t = 0; t < batch; t++) {
                    uint8_t *slot = qtab + (size_t)t * 2560u;
                    hvx_quantize_act_q2g64_range(
                        x + (size_t)t * cols, NULL, 0u, had_log2, 0u, cols >> 9,
                        (HVX_Vector *)(slot +    0u), (HVX_Vector *)(slot +  512u),
                        (HVX_Vector *)(slot + 1024u), (HVX_Vector *)(slot + 1536u),
                        (uint16_t *)(slot + 2048u), (int32_t *)(slot + 2176u), (int32_t *)(slot + 2304u)
                    );
                    hvx_quantize_act_q2g64_pad_tail(
                        cols, (uint16_t *)(slot + 2048u), (int32_t *)(slot + 2176u), (int32_t *)(slot + 2304u)
                    );
                    views[t].x0  = (const HVX_Vector *)(slot +    0u);
                    views[t].x1  = (const HVX_Vector *)(slot +  512u);
                    views[t].x2  = (const HVX_Vector *)(slot + 1024u);
                    views[t].x3  = (const HVX_Vector *)(slot + 1536u);
                    views[t].xsc = (const HVX_Vector *)(slot + 2048u);
                    views[t].xse = (const HVX_Vector *)(slot + 2176u);
                    views[t].xso = (const HVX_Vector *)(slot + 2304u);
                }
                g_ctx.job_kind = JOB_KIND_Q2G_MOE_ROWS_B;
                g_ctx.q2g_rows_b_job.qs_all = w_base;
                g_ctx.q2g_rows_b_job.sc_all = (const uint16_t *)(w_base + sc_off);
                g_ctx.q2g_rows_b_job.rows = rows;
                g_ctx.q2g_rows_b_job.cols = cols;
                g_ctx.q2g_rows_b_job.m = batch;
                g_ctx.q2g_rows_b_job.is_g64 = 1u;
                g_ctx.q2g_rows_b_job.views = views;
                for (uint32_t t = 0; t < batch; t++) g_ctx.q2g_rows_b_job.out_ptrs[t] = y + (size_t)t * rows;
                dispatch_current_job();
            }
        } else if (batch == 1u) {
            dispatch_quant_act_ex(x, cols, qmask, had_log2);
            dispatch_mat_gemv(dtype, w_base, NULL, (const uint16_t *)(w_base + sc_off), rows, cols, y);
        } else {
            dispatch_quant_xb_ex(x, batch, cols, qmask, had_log2);
            dispatch_mat_gemm_b(dtype, w_base, NULL, (const uint16_t *)(w_base + sc_off), rows, cols, batch, y);
        }
    }
    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    hvx_leave(locked);

    uint64_t sc_bytes_row = is_g64 ? ((cols >> 6) << 1) : ((cols >> 5) << 1);
    uint64_t mat_bytes = (uint64_t)rows * ((uint64_t)(cols >> 2) + sc_bytes_row);
    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = mat_bytes * (uint64_t)iters;
    stats[3] = batch;
    return 0;
}

// Method 24: Fused Q2_G32 / Q2_G64 Gate + Up + GeGLU/SwiGLU + FWHT + Quant + Down Oracle & Benchmark!
// in[0]: gate_buf, in[1]: up_buf, in[2]: down_buf, in[3]: x[hs] f32
// in[4]: uint32_t[10] { inter, hs, gate_sc_off, up_sc_off, down_sc_off, is_g64, is_silu, gu_had_log2, down_had_log2, iters }
// out[0]: y[hs] f32
// out[1]: uint64_t[4] { cycles, utimer_ticks, total_weight_bytes * iters, 0 }
static int op_q2_glu_bench(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 5 || n_out < 2) return -1;
    if (pra[4].buf.nLen < 36u || pra[n_in + 1].buf.nLen < 32u) return -2;
    const uint32_t *p = (const uint32_t *)pra[4].buf.pv;
    uint32_t inter       = p[0];
    uint32_t hs          = p[1];
    uint32_t gate_sc_off = p[2];
    uint32_t up_sc_off   = p[3];
    uint32_t down_sc_off = p[4];
    uint32_t is_g64      = p[5];
    uint32_t is_silu     = p[6];
    uint32_t gu_had      = p[7];
    uint32_t dn_had      = p[8];
    uint32_t iters       = (pra[4].buf.nLen >= 40u && p[9] > 0u) ? p[9] : 1u;
    if (inter < 512u || hs < 512u || (inter & 511u) != 0u || (hs & 511u) != 0u) return -3;

    const uint8_t *gate_b = (const uint8_t *)pra[0].buf.pv;
    const uint8_t *up_b   = (const uint8_t *)pra[1].buf.pv;
    const uint8_t *down_b = (const uint8_t *)pra[2].buf.pv;
    const float *x = (const float *)pra[3].buf.pv;
    float *y = (float *)pra[n_in].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 1].buf.pv;
    uint32_t dtype = is_g64 ? MAT_DTYPE_Q2_G64 : MAT_DTYPE_Q2_G32;
    uint32_t qmask = qmask_for_dtype(dtype);

    int locked = 0;
    locked = hvx_enter();
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    for (uint32_t it = 0; it < iters; it++) {
        dispatch_quant_act_ex(x, hs, qmask, gu_had);
        dispatch_q2_gemv_glu_quant(
            gate_b, (const uint16_t *)(gate_b + gate_sc_off),
            up_b,   (const uint16_t *)(up_b   + up_sc_off),
            inter, hs, is_g64, is_silu, dtype, dn_had
        );
        dispatch_mat_gemv(dtype, down_b, NULL, (const uint16_t *)(down_b + down_sc_off), hs, inter, y);
    }
    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    hvx_leave(locked);

    uint64_t b_gu = (uint64_t)inter * ((uint64_t)(hs >> 2) + (is_g64 ? ((hs >> 6) << 1) : ((hs >> 5) << 1)));
    uint64_t b_dn = (uint64_t)hs * ((uint64_t)(inter >> 2) + (is_g64 ? ((inter >> 6) << 1) : ((inter >> 5) << 1)));
    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = (2ULL * b_gu + b_dn) * (uint64_t)iters;
    stats[3] = 0;
    return 0;
}

// Method 25: Fast L2-hot readback of Gemma 4 MTP KV slots (last non-shared sliding & full layers)
// Avoids flushing the entire 100+ MB KV cache buffer on every verify/decode step.
// in[0]: uint32_t[14..15] { kv_dsp_va, sw_k_off, sw_v_off, sw_n_kv, sw_hd, sw_cap,
//                           fl_k_off, fl_v_off, fl_n_kv, fl_hd, fl_cap, from, to, sw_phys_start,
//                           [kv_format (optional; omitted -> KV_FMT_F16)] }
// out[0]:
//   KV_FMT_F16: raw Vhf FP16 bytes [sw_k, sw_v, fl_k, fl_v], each [slot_idx][head][hd * 2B].
//   KV_FMT_Q8 : raw Q8_G32 bytes [sw_k, sw_v, fl_k, fl_v], each [slot_idx][head] laid out as
//               i8 q[hd] immediately followed by u16 sc[hd/32] (row_bytes = hd + hd/16).
static int op_read_gemma4_mtp_kv(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 1u || n_out < 1u) return -1;
    if (pra[0].buf.nLen < 14u * sizeof(uint32_t)) return -2;
    const uint32_t *p = (const uint32_t *)pra[0].buf.pv;
    uint32_t kv_va   = p[0];
    uint32_t sw_k    = p[1];
    uint32_t sw_v    = p[2];
    uint32_t sw_n_kv = p[3];
    uint32_t sw_hd   = p[4];
    uint32_t sw_cap  = p[5];
    uint32_t fl_k    = p[6];
    uint32_t fl_v    = p[7];
    uint32_t fl_n_kv = p[8];
    uint32_t fl_hd   = p[9];
    uint32_t fl_cap  = p[10];
    uint32_t from    = p[11];
    uint32_t to      = p[12];
    uint32_t phys_start = p[13];
    uint32_t kv_fmt  = (pra[0].buf.nLen >= 15u * sizeof(uint32_t)) ? p[14] : KV_FMT_F16;
    if (kv_fmt != KV_FMT_F16 && kv_fmt != KV_FMT_Q8) return -2;
    if (kv_va == 0u || sw_cap == 0u || fl_cap == 0u || to < from || to > fl_cap || phys_start >= sw_cap) return -3;
    if (kv_fmt == KV_FMT_Q8 && (!kv_q8_valid_hd(sw_hd) || !kv_q8_valid_hd(fl_hd))) return -3;
    uint32_t n_slots = to - from;
    if (n_slots == 0u) return 0;

    uint64_t sw_row_b = (kv_fmt == KV_FMT_Q8) ? ((uint64_t)sw_hd + ((uint64_t)sw_hd >> 4)) : ((uint64_t)sw_hd * 2u);
    uint64_t fl_row_b = (kv_fmt == KV_FMT_Q8) ? ((uint64_t)fl_hd + ((uint64_t)fl_hd >> 4)) : ((uint64_t)fl_hd * 2u);
    uint64_t sw_tot   = (uint64_t)n_slots * (uint64_t)sw_n_kv * sw_row_b;
    uint64_t fl_tot   = (uint64_t)n_slots * (uint64_t)fl_n_kv * fl_row_b;
    uint64_t need_b   = 2u * (sw_tot + fl_tot);
    if ((uint64_t)pra[n_in].buf.nLen < need_b) return -4;

    const uint8_t *kv_base = (const uint8_t *)(uintptr_t)kv_va;
    uint8_t *dst = (uint8_t *)pra[n_in].buf.pv;

    if (kv_fmt == KV_FMT_Q8) {
        size_t sw_sc_off = kv_q8_scale_offset(sw_n_kv, sw_cap, sw_hd);
        size_t fl_sc_off = kv_q8_scale_offset(fl_n_kv, fl_cap, fl_hd);
        size_t sw_sc_row_b = (size_t)(sw_hd >> 5) * 2u;
        size_t fl_sc_row_b = (size_t)(fl_hd >> 5) * 2u;
        // 1. Sliding K and V
        for (uint32_t is_v = 0u; is_v < 2u; is_v++) {
            const uint8_t *base = kv_base + (is_v ? sw_v : sw_k);
            const uint8_t *sc_base = base + sw_sc_off;
            uint32_t phys = phys_start;
            for (uint32_t s = 0u; s < n_slots; s++) {
                for (uint32_t h = 0u; h < sw_n_kv; h++) {
                    size_t idx = (size_t)h * sw_cap + phys;
                    __builtin_memcpy(dst, base + idx * sw_hd, (size_t)sw_hd);
                    dst += (size_t)sw_hd;
                    __builtin_memcpy(dst, sc_base + idx * sw_sc_row_b, sw_sc_row_b);
                    dst += sw_sc_row_b;
                }
                if (++phys == sw_cap) phys = 0u;
            }
        }
        // 2. Full K and V
        for (uint32_t is_v = 0u; is_v < 2u; is_v++) {
            const uint8_t *base = kv_base + (is_v ? fl_v : fl_k);
            const uint8_t *sc_base = base + fl_sc_off;
            for (uint32_t s = 0u; s < n_slots; s++) {
                uint32_t phys = from + s;
                for (uint32_t h = 0u; h < fl_n_kv; h++) {
                    size_t idx = (size_t)h * fl_cap + phys;
                    __builtin_memcpy(dst, base + idx * fl_hd, (size_t)fl_hd);
                    dst += (size_t)fl_hd;
                    __builtin_memcpy(dst, sc_base + idx * fl_sc_row_b, fl_sc_row_b);
                    dst += fl_sc_row_b;
                }
            }
        }
        return 0;
    }

    // 1. Sliding K and V (head-major [h][phys][hd*2], ring-wrapped mod sw_cap)
    for (uint32_t is_v = 0u; is_v < 2u; is_v++) {
        const uint8_t *base = kv_base + (is_v ? sw_v : sw_k);
        size_t head_stride = (size_t)sw_cap * (size_t)sw_row_b;
        uint32_t phys = phys_start;
        for (uint32_t s = 0u; s < n_slots; s++) {
            for (uint32_t h = 0u; h < sw_n_kv; h++) {
                const uint8_t *src = base + (size_t)h * head_stride + (size_t)phys * (size_t)sw_row_b;
                __builtin_memcpy(dst, src, (size_t)sw_row_b);
                dst += (size_t)sw_row_b;
            }
            if (++phys == sw_cap) phys = 0u;
        }
    }

    // 2. Full K and V (head-major [h][p][hd*2], linear)
    for (uint32_t is_v = 0u; is_v < 2u; is_v++) {
        const uint8_t *base = kv_base + (is_v ? fl_v : fl_k);
        size_t head_stride = (size_t)fl_cap * (size_t)fl_row_b;
        for (uint32_t s = 0u; s < n_slots; s++) {
            uint32_t phys = from + s;
            for (uint32_t h = 0u; h < fl_n_kv; h++) {
                const uint8_t *src = base + (size_t)h * head_stride + (size_t)phys * (size_t)fl_row_b;
                __builtin_memcpy(dst, src, (size_t)fl_row_b);
                dst += (size_t)fl_row_b;
            }
        }
    }

    return 0;
}

// Method 26: Q2_G32 / Q2_G64 MoE Experts Old-vs-New Benchmark & Bit-Exact Canary Verifier.
// in[0]: exp_pool (rpcmem, num_pool_experts * (gate_bytes + up_bytes + down_bytes))
// in[1]: x[hs] f32
// in[2]: uint32_t[42] { is_g64, hs, inter, top_k, exps_had_log2, gate_bytes, up_bytes, down_bytes,
//                       num_pool_experts, iters, exp_slot[0..16], top_w_bits[0..16] }
// out[0]: optional float[16 * hs] (new kernel verification-pass slot outputs if nLen >= 16*hs*4)
// out[1]: uint64_t[8] { old_ticks, new_ticks, diff_words, canary_status,
//                       total_weight_bytes, first_diff_info, old_cycles, new_cycles }
static uint32_t s_q2e_bench_out[32u + 16u * 2048u + 32u] __attribute__((aligned(128)));
static uint32_t s_q2e_bench_ref[16u * 2048u] __attribute__((aligned(128)));
static uint32_t s_q2e_bench_w[32u + 16u + 32u] __attribute__((aligned(128)));
static uint32_t s_q2e_bench_w_ref[16u] __attribute__((aligned(128)));

static int op_q2_experts_bench(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 3u || n_out < 2u) return -1;
    if (pra[2].buf.nLen < 42u * sizeof(uint32_t) || pra[n_in + 1u].buf.nLen < 8u * sizeof(uint64_t)) return -2;

    const uint32_t *p = (const uint32_t *)pra[2].buf.pv;
    uint32_t is_g64           = p[0];
    uint32_t hs               = p[1];
    uint32_t inter            = p[2];
    uint32_t top_k            = p[3];
    uint32_t exps_had_log2    = p[4];
    uint32_t gate_bytes       = p[5];
    uint32_t up_bytes         = p[6];
    uint32_t down_bytes       = p[7];
    uint32_t num_pool_experts = p[8];
    uint32_t iters            = p[9] > 0u ? p[9] : 1u;

    if (hs < 512u || hs > 2048u || (hs & 511u) != 0u) return -3;
    if (inter < 512u || inter > 1024u || (inter & 511u) != 0u) return -3;
    if (top_k == 0u || top_k > 16u || num_pool_experts == 0u) return -3;
    if ((gate_bytes & 127u) != 0u || (up_bytes & 127u) != 0u || (down_bytes & 127u) != 0u) return -3;
    if (pra[1].buf.nLen < (size_t)hs * sizeof(float)) return -3;

    uint64_t exp_stride = (uint64_t)gate_bytes + (uint64_t)up_bytes + (uint64_t)down_bytes;
    if (exp_stride == 0u || exp_stride * (uint64_t)num_pool_experts > (uint64_t)pra[0].buf.nLen) return -4;

    uint32_t active_slot_mask = 0u;
    for (uint32_t k = 0; k < top_k; k++) {
        uint32_t sl = p[10u + k];
        if (sl >= 16u || (active_slot_mask & (1u << sl))) return -5;
        active_slot_mask |= (1u << sl);
    }

    const uint8_t *pool_base = (const uint8_t *)pra[0].buf.pv;
    const float *x = (const float *)pra[1].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 1u].buf.pv;

    const uint32_t CANARY_OUT = 0xA5C35A3Cu;
    const uint32_t CANARY_SCR = 0xC0FFEE42u;
    const uint32_t out_total = 32u + 16u * 2048u + 32u;
    const uint32_t w_total = 32u + 16u + 32u;
    uint32_t saved_fast = g_q2_experts_fast;
    uint64_t canary_status = 0ULL;
    uint64_t diff_words = 0ULL;
    uint64_t first_diff_info = ~0ULL;

    int locked = 0;
    locked = hvx_enter();

    // 1. Verification pass: run old (fast=0) then new (fast=1) with output & scratch canaries.
    for (uint32_t pass = 0u; pass < 2u; pass++) {
        for (uint32_t i = 0; i < out_total; i++) s_q2e_bench_out[i] = CANARY_OUT;
        for (uint32_t i = 0; i < w_total; i++) s_q2e_bench_w[i] = CANARY_OUT;
        for (uint32_t t = 0; t < g_ctx.n_threads; t++) {
            uint32_t *gb = (uint32_t *)g_q4_thr_gate[t];
            uint32_t *ub = (uint32_t *)g_q4_thr_up[t];
            for (uint32_t i = inter; i < 1024u; i++) {
                gb[i] = CANARY_SCR;
                ub[i] = CANARY_SCR;
            }
        }

        if (is_g64) {
            hvx_quantize_act_q2g64_range(
                x, NULL, 0u, exps_had_log2, 0u, hs >> 9,
                (HVX_Vector *)g_ctx.x_q2g64[0], (HVX_Vector *)g_ctx.x_q2g64[1],
                (HVX_Vector *)g_ctx.x_q2g64[2], (HVX_Vector *)g_ctx.x_q2g64[3],
                g_ctx.x_q2g64_sc_hf, g_ctx.x_q2g64_sum_even_x3, g_ctx.x_q2g64_sum_odd_x3
            );
            hvx_quantize_act_q2g64_pad_tail(hs, g_ctx.x_q2g64_sc_hf, g_ctx.x_q2g64_sum_even_x3, g_ctx.x_q2g64_sum_odd_x3);
            g_ctx.job_kind = JOB_KIND_Q2G64_EXPERTS;
        } else {
            quantize_act_q2g32_had(
                x, hs, exps_had_log2,
                g_x_q2g[0], g_x_q2g[1], g_x_q2g[2], g_x_q2g[3], g_x_q2g_sc_hf, g_x_q2g_sum_x3
            );
            g_ctx.job_kind = JOB_KIND_Q2G32_EXPERTS;
        }

        g_ctx.q2k_job.top_k = top_k;
        g_ctx.q2k_job.hs = hs;
        g_ctx.q2k_job.inter = inter;
        g_ctx.q2k_job.gate_bytes = gate_bytes;
        g_ctx.q2k_job.up_bytes = up_bytes;
        g_ctx.q2k_job.gate_is_q4k = is_g64 ? 3u : 2u;
        g_ctx.q2k_job.up_is_q4k = is_g64 ? 3u : 2u;
        g_ctx.q2k_job.down_is_q4k = is_g64 ? 3u : 2u;
        g_ctx.q2k_job.exps_had_log2 = exps_had_log2;
        g_ctx.q2k_job.exp_out_base = (float *)(s_q2e_bench_out + 32u);
        g_ctx.q2k_job.exp_w_base = (float *)(s_q2e_bench_w + 32u);
        for (uint32_t k = 0u, e_idx = 0u; k < top_k; k++) {
            g_ctx.q2k_job.exp_dsp_va[k] = (uint32_t)(uintptr_t)(pool_base + (size_t)e_idx * (size_t)exp_stride);
            g_ctx.q2k_job.exp_slot[k] = (uint8_t)p[10u + k];
            union { uint32_t u; float f; } wf;
            wf.u = p[26u + k];
            g_ctx.q2k_job.top_w[k] = wf.f;
            if (++e_idx == num_pool_experts) e_idx = 0u;
        }

        g_q2_experts_fast = pass;
        dispatch_current_job();

        uint32_t bit_shift = pass * 4u;
        for (uint32_t i = 0; i < 32u; i++) {
            if (s_q2e_bench_out[i] != CANARY_OUT || s_q2e_bench_out[32u + 16u * 2048u + i] != CANARY_OUT) {
                canary_status |= (1ULL << (bit_shift + 0u));
            }
            if (s_q2e_bench_w[i] != CANARY_OUT || s_q2e_bench_w[32u + 16u + i] != CANARY_OUT) {
                canary_status |= (1ULL << (bit_shift + 2u));
            }
        }
        const uint32_t *out_w = s_q2e_bench_out + 32u;
        const uint32_t *w_w = s_q2e_bench_w + 32u;
        for (uint32_t s = 0; s < 16u; s++) {
            if (!(active_slot_mask & (1u << s))) {
                for (uint32_t r = 0; r < hs; r++) {
                    if (out_w[s * hs + r] != CANARY_OUT) canary_status |= (1ULL << (bit_shift + 1u));
                }
                if (w_w[s] != CANARY_OUT) canary_status |= (1ULL << (bit_shift + 2u));
            }
        }
        for (uint32_t i = 16u * hs; i < 16u * 2048u; i++) {
            if (out_w[i] != CANARY_OUT) canary_status |= (1ULL << (bit_shift + 1u));
        }
        for (uint32_t t = 0; t < g_ctx.n_threads; t++) {
            const uint32_t *gb = (const uint32_t *)g_q4_thr_gate[t];
            const uint32_t *ub = (const uint32_t *)g_q4_thr_up[t];
            for (uint32_t i = inter; i < 1024u; i++) {
                if (gb[i] != CANARY_SCR || ub[i] != CANARY_SCR) {
                    canary_status |= (1ULL << (bit_shift + 3u));
                }
            }
        }

        if (pass == 0u) {
            for (uint32_t i = 0; i < 16u * hs; i++) s_q2e_bench_ref[i] = out_w[i];
            for (uint32_t i = 0; i < 16u; i++) s_q2e_bench_w_ref[i] = w_w[i];
        } else {
            for (uint32_t s = 0; s < 16u; s++) {
                if (active_slot_mask & (1u << s)) {
                    for (uint32_t r = 0; r < hs; r++) {
                        uint32_t idx = s * hs + r;
                        if (out_w[idx] != s_q2e_bench_ref[idx]) {
                            if (diff_words == 0ULL) first_diff_info = ((uint64_t)s << 16) | (uint64_t)r;
                            diff_words++;
                        }
                    }
                    if (w_w[s] != s_q2e_bench_w_ref[s]) diff_words++;
                }
            }
            if (pra[n_in].buf.nLen >= (size_t)16u * hs * sizeof(float)) {
                __builtin_memcpy(pra[n_in].buf.pv, out_w, (size_t)16u * hs * sizeof(float));
            }
        }
    }

    // 2. Timed DDR benchmark passes: stream across num_pool_experts for old (fast=0) and new (fast=1).
    uint64_t old_ticks = 0ULL, new_ticks = 0ULL;
    uint64_t old_cycles = 0ULL, new_cycles = 0ULL;
    for (uint32_t pass = 0u; pass < 2u; pass++) {
        g_q2_experts_fast = pass;
        uint32_t e_idx = 0u;
        uint64_t c0 = read_upcycle();
        uint64_t t0 = read_utimer();
        for (uint32_t it = 0; it < iters; it++) {
            if (is_g64) {
                hvx_quantize_act_q2g64_range(
                    x, NULL, 0u, exps_had_log2, 0u, hs >> 9,
                    (HVX_Vector *)g_ctx.x_q2g64[0], (HVX_Vector *)g_ctx.x_q2g64[1],
                    (HVX_Vector *)g_ctx.x_q2g64[2], (HVX_Vector *)g_ctx.x_q2g64[3],
                    g_ctx.x_q2g64_sc_hf, g_ctx.x_q2g64_sum_even_x3, g_ctx.x_q2g64_sum_odd_x3
                );
                hvx_quantize_act_q2g64_pad_tail(hs, g_ctx.x_q2g64_sc_hf, g_ctx.x_q2g64_sum_even_x3, g_ctx.x_q2g64_sum_odd_x3);
                g_ctx.job_kind = JOB_KIND_Q2G64_EXPERTS;
            } else {
                quantize_act_q2g32_had(
                    x, hs, exps_had_log2,
                    g_x_q2g[0], g_x_q2g[1], g_x_q2g[2], g_x_q2g[3], g_x_q2g_sc_hf, g_x_q2g_sum_x3
                );
                g_ctx.job_kind = JOB_KIND_Q2G32_EXPERTS;
            }
            for (uint32_t k = 0; k < top_k; k++) {
                g_ctx.q2k_job.exp_dsp_va[k] = (uint32_t)(uintptr_t)(pool_base + (size_t)e_idx * (size_t)exp_stride);
                if (++e_idx == num_pool_experts) e_idx = 0u;
            }
            dispatch_current_job();
        }
        uint64_t t1 = read_utimer();
        uint64_t c1 = read_upcycle();
        if (pass == 0u) {
            old_ticks = t1 - t0;
            old_cycles = c1 - c0;
        } else {
            new_ticks = t1 - t0;
            new_cycles = c1 - c0;
        }
    }

    g_q2_experts_fast = saved_fast;
    hvx_leave(locked);

    stats[0] = old_ticks;
    stats[1] = new_ticks;
    stats[2] = diff_words;
    stats[3] = canary_status;
    stats[4] = exp_stride * (uint64_t)top_k * (uint64_t)iters;
    stats[5] = first_diff_info;
    stats[6] = old_cycles;
    stats[7] = new_cycles;
    return 0;
}

static uint32_t s_q4s_bench_out[32u + 8192u + 32u] __attribute__((aligned(128)));
static uint32_t s_q4s_bench_ref[8192u] __attribute__((aligned(128)));

// Method 28: Q4_G32 short-row DDR benchmark & bit-exactness verification.
// in[0]:  pool of num_pool distinct matrices (modes 0/1) or (gate, up) pairs (modes 2/3)
// in[1]:  x[cols] f32 input activation
// in[2]:  uint32_t[10] { mode, rows, cols, sc_off, mat_bytes, num_pool, iters, udma_mode_req, is_silu, reserved }
//         mode 0 = plain GEMV l2fetch, 1 = plain GEMV UDMA, 2 = fused GLU l2fetch, 3 = fused GLU UDMA
// out[0]: y[rows] f32 (new output; dequantized active bank for GLU)
// out[1]: uint64_t[8] { old_ticks, new_ticks, diff_words, canary_status, total_weight_bytes, first_diff_info, packed_udma_flags, new_cycles }
static int op_q4_short_bench(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 3u || n_out < 2u) return -1;
    if (pra[2].buf.nLen < 10u * sizeof(uint32_t) || pra[n_in + 1u].buf.nLen < 8u * sizeof(uint64_t)) return -2;

    const uint32_t *p = (const uint32_t *)pra[2].buf.pv;
    uint32_t mode          = p[0];
    uint32_t rows          = p[1];
    uint32_t cols          = p[2];
    uint32_t sc_off        = p[3];
    uint32_t mat_bytes     = p[4];
    uint32_t num_pool      = p[5];
    uint32_t iters         = p[6] > 0u ? p[6] : 1u;
    uint32_t udma_mode_req = p[7];
    uint32_t is_silu       = p[8];

    if (mode > 3u || rows == 0u || rows > 8192u) return -3;
    if (cols < 256u || cols > 16384u || (cols & 255u) != 0u) return -3;
    if (num_pool == 0u || mat_bytes == 0u || (mat_bytes & 127u) != 0u || sc_off >= mat_bytes) return -3;
    if ((mode == 2u || mode == 3u) && ((rows & 31u) != 0u || rows > 4096u)) return -3;
    if (pra[1].buf.nLen < (size_t)cols * sizeof(float)) return -3;

    uint32_t is_glu = (mode == 2u || mode == 3u) ? 1u : 0u;
    uint32_t is_udma = (mode == 1u || mode == 3u) ? 1u : 0u;
    uint64_t slot_stride = is_glu ? ((uint64_t)mat_bytes * 2ULL) : (uint64_t)mat_bytes;
    if (slot_stride * (uint64_t)num_pool > (uint64_t)pra[0].buf.nLen) return -4;

    uint32_t eff_udma_mode = is_udma ? (udma_mode_req ? udma_mode_req : (g_udma_default_mode ? g_udma_default_mode : 1u)) : 0u;

    const uint8_t *pool_base = (const uint8_t *)pra[0].buf.pv;
    const float *x = (const float *)pra[1].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 1u].buf.pv;

    const uint32_t CANARY_OUT = 0xA5C35A3Cu;
    const uint32_t CANARY_GLU = 0x5A3CA5C3u;
    const uint8_t  CANARY_B   = 0xA5u;
    const uint16_t CANARY_H   = 0xA55Au;
    const uint32_t out_total  = 32u + 8192u + 32u;

    uint32_t saved_fast = g_q4_short_fast;
    uint64_t canary_status = 0ULL;
    uint64_t diff_words = 0ULL;
    uint64_t first_diff_info = ~0ULL;
    uint32_t udma_flags_old = 0u, udma_flags_new = 0u;

    int locked = 0;
    locked = hvx_enter();

    // 1. Verification pass: old (fast=0) vs new (fast=1) on slot 0 with full canaries.
    uint32_t n_row_groups = rows >> 5;
    uint32_t glu_pad_end  = (n_row_groups + 63u) & ~63u;
    uint32_t glu_half     = rows >> 1;

    for (uint32_t pass = 0u; pass < 2u; pass++) {
        uint32_t bit_shift = pass * 4u;
        uint32_t dm_st = 0u, sw_fl = 0u;
        g_q4_short_fast = pass;

        if (!is_glu) {
            for (uint32_t i = 0u; i < out_total; i++) s_q4s_bench_out[i] = CANARY_OUT;
            dispatch_quant_act(x, cols);
            const uint8_t *qs0 = pool_base;
            const uint16_t *sc0 = (const uint16_t *)(pool_base + sc_off);
            if (is_udma) {
                dispatch_q4_gemv_udma(qs0, sc0, rows, cols, 0u, (float *)(s_q4s_bench_out + 32u), eff_udma_mode, UDMA_DEFAULT_TILE_CAP, &dm_st, &sw_fl);
            } else {
                dispatch_q4_gemv(qs0, sc0, rows, cols, 0u, (float *)(s_q4s_bench_out + 32u));
            }
            if (pass == 0u) udma_flags_old |= sw_fl;
            else            udma_flags_new |= sw_fl;

            for (uint32_t i = 0u; i < 32u; i++) {
                if (s_q4s_bench_out[i] != CANARY_OUT || s_q4s_bench_out[32u + 8192u + i] != CANARY_OUT) {
                    canary_status |= (1ULL << (bit_shift + 0u));
                }
            }
            const uint32_t *out_w = s_q4s_bench_out + 32u;
            for (uint32_t i = rows; i < 8192u; i++) {
                if (out_w[i] != CANARY_OUT) canary_status |= (1ULL << (bit_shift + 1u));
            }

            if (pass == 0u) {
                for (uint32_t i = 0u; i < rows; i++) s_q4s_bench_ref[i] = out_w[i];
            } else {
                for (uint32_t i = 0u; i < rows; i++) {
                    if (out_w[i] != s_q4s_bench_ref[i]) {
                        if (diff_words == 0ULL) first_diff_info = (uint64_t)i;
                        diff_words++;
                    }
                }
                if (pra[n_in].buf.nLen >= (size_t)rows * sizeof(float)) {
                    __builtin_memcpy(pra[n_in].buf.pv, out_w, (size_t)rows * sizeof(float));
                }
            }
        } else {
            dispatch_quant_act(x, cols);
            // Plant tail canaries in the destination Q4 bank that prepare_glu_dst_bank will pick.
            uint32_t nxt = g_ctx.act_bank ^ 1u;
            for (uint32_t i = 0u; i < 64u; i++) {
                ((uint8_t *)g_x_lo_l2[nxt])[glu_half + i] = CANARY_B;
                ((uint8_t *)g_x_hi_l2[nxt])[glu_half + i] = CANARY_B;
            }
            for (uint32_t g = 0u; g < 32u; g++) {
                g_x_sc_hf_l2[nxt][glu_pad_end + g] = CANARY_H;
                ((uint32_t *)g_x_sc_f32_l2[nxt])[glu_pad_end + g] = CANARY_GLU;
                ((uint32_t *)g_x_sum_l2[nxt])[glu_pad_end + g] = CANARY_GLU;
            }

            const uint8_t *g_qs = pool_base;
            const uint16_t *g_sc = (const uint16_t *)(pool_base + sc_off);
            const uint8_t *u_qs = pool_base + mat_bytes;
            const uint16_t *u_sc = (const uint16_t *)(pool_base + mat_bytes + sc_off);
            dispatch_q4_gemv_glu_quant_common(
                g_qs, g_sc, u_qs, u_sc, rows, cols, is_silu, MAT_DTYPE_Q4_G32, 0u,
                eff_udma_mode, &dm_st, &sw_fl
            );
            if (pass == 0u) udma_flags_old |= sw_fl;
            else            udma_flags_new |= sw_fl;

            for (uint32_t i = 0u; i < 64u; i++) {
                if (((const uint8_t *)g_ctx.x_lo)[glu_half + i] != CANARY_B ||
                    ((const uint8_t *)g_ctx.x_hi)[glu_half + i] != CANARY_B) {
                    canary_status |= (1ULL << (bit_shift + 0u));
                }
            }
            for (uint32_t g = 0u; g < 32u; g++) {
                if (g_ctx.x_sc_hf[glu_pad_end + g] != CANARY_H ||
                    ((const uint32_t *)g_ctx.x_sc_f32)[glu_pad_end + g] != CANARY_GLU ||
                    ((const uint32_t *)g_ctx.x_sum_x8)[glu_pad_end + g] != CANARY_GLU) {
                    canary_status |= (1ULL << (bit_shift + 1u));
                }
            }

            // Pack committed bank into word array for bit-exact comparison:
            // [0 .. rows/8): x_lo words, [rows/8 .. rows/4): x_hi words,
            // then sc_f32[n_row_groups], sum_x8[n_row_groups], sc_hf[n_row_groups/2]
            uint32_t w_half = glu_half >> 2;
            uint32_t w_off = 0u;
            if (pass == 0u) {
                const uint32_t *lo_w = (const uint32_t *)g_ctx.x_lo;
                const uint32_t *hi_w = (const uint32_t *)g_ctx.x_hi;
                const uint32_t *sf_w = (const uint32_t *)g_ctx.x_sc_f32;
                const uint32_t *sm_w = (const uint32_t *)g_ctx.x_sum_x8;
                for (uint32_t i = 0u; i < w_half; i++) s_q4s_bench_ref[w_off++] = lo_w[i];
                for (uint32_t i = 0u; i < w_half; i++) s_q4s_bench_ref[w_off++] = hi_w[i];
                for (uint32_t g = 0u; g < n_row_groups; g++) s_q4s_bench_ref[w_off++] = sf_w[g];
                for (uint32_t g = 0u; g < n_row_groups; g++) s_q4s_bench_ref[w_off++] = sm_w[g];
                for (uint32_t g = 0u; g < n_row_groups; g++) s_q4s_bench_ref[w_off++] = (uint32_t)g_ctx.x_sc_hf[g];
            } else {
                const uint32_t *lo_w = (const uint32_t *)g_ctx.x_lo;
                const uint32_t *hi_w = (const uint32_t *)g_ctx.x_hi;
                const uint32_t *sf_w = (const uint32_t *)g_ctx.x_sc_f32;
                const uint32_t *sm_w = (const uint32_t *)g_ctx.x_sum_x8;
                for (uint32_t i = 0u; i < w_half; i++, w_off++) {
                    if (lo_w[i] != s_q4s_bench_ref[w_off]) {
                        if (diff_words == 0ULL) first_diff_info = (1ULL << 32) | i;
                        diff_words++;
                    }
                }
                for (uint32_t i = 0u; i < w_half; i++, w_off++) {
                    if (hi_w[i] != s_q4s_bench_ref[w_off]) {
                        if (diff_words == 0ULL) first_diff_info = (2ULL << 32) | i;
                        diff_words++;
                    }
                }
                for (uint32_t g = 0u; g < n_row_groups; g++, w_off++) {
                    if (sf_w[g] != s_q4s_bench_ref[w_off]) {
                        if (diff_words == 0ULL) first_diff_info = (3ULL << 32) | g;
                        diff_words++;
                    }
                }
                for (uint32_t g = 0u; g < n_row_groups; g++, w_off++) {
                    if (sm_w[g] != s_q4s_bench_ref[w_off]) {
                        if (diff_words == 0ULL) first_diff_info = (4ULL << 32) | g;
                        diff_words++;
                    }
                }
                for (uint32_t g = 0u; g < n_row_groups; g++, w_off++) {
                    if ((uint32_t)g_ctx.x_sc_hf[g] != s_q4s_bench_ref[w_off]) {
                        if (diff_words == 0ULL) first_diff_info = (5ULL << 32) | g;
                        diff_words++;
                    }
                }
                if (pra[n_in].buf.nLen >= (size_t)rows * sizeof(float)) {
                    float *y_deq = (float *)pra[n_in].buf.pv;
                    for (uint32_t g = 0u; g < n_row_groups; g++) {
                        float sc = g_ctx.x_sc_f32[g];
                        const int8_t *lo = g_ctx.x_lo + (g << 4);
                        const int8_t *hi = g_ctx.x_hi + (g << 4);
                        for (uint32_t j = 0u; j < 16u; j++) {
                            y_deq[(g << 5) + j]       = (float)lo[j] * sc;
                            y_deq[(g << 5) + 16u + j] = (float)hi[j] * sc;
                        }
                    }
                }
            }
        }
    }

    // 2. Timed DDR benchmark passes: stream across num_pool copies for old (fast=0) and new (fast=1).
    uint64_t old_ticks = 0ULL, new_ticks = 0ULL, new_cycles = 0ULL;
    for (uint32_t pass = 0u; pass < 2u; pass++) {
        g_q4_short_fast = pass;
        uint32_t s_idx = 0u;
        uint32_t dm_st = 0u, sw_fl = 0u;
        if (!is_glu) {
            dispatch_quant_act(x, cols);
        }
        uint64_t c0 = read_upcycle();
        uint64_t t0 = read_utimer();
        for (uint32_t it = 0u; it < iters; it++) {
            const uint8_t *base = pool_base + (size_t)s_idx * (size_t)slot_stride;
            if (!is_glu) {
                const uint16_t *sc = (const uint16_t *)(base + sc_off);
                if (is_udma) {
                    dispatch_q4_gemv_udma(base, sc, rows, cols, 0u, (float *)(s_q4s_bench_out + 32u), eff_udma_mode, UDMA_DEFAULT_TILE_CAP, &dm_st, &sw_fl);
                } else {
                    dispatch_q4_gemv(base, sc, rows, cols, 0u, (float *)(s_q4s_bench_out + 32u));
                }
            } else {
                dispatch_quant_act(x, cols);
                const uint8_t *g_qs = base;
                const uint16_t *g_sc = (const uint16_t *)(base + sc_off);
                const uint8_t *u_qs = base + mat_bytes;
                const uint16_t *u_sc = (const uint16_t *)(base + mat_bytes + sc_off);
                dispatch_q4_gemv_glu_quant_common(
                    g_qs, g_sc, u_qs, u_sc, rows, cols, is_silu, MAT_DTYPE_Q4_G32, 0u,
                    eff_udma_mode, &dm_st, &sw_fl
                );
            }
            if (++s_idx == num_pool) s_idx = 0u;
        }
        uint64_t t1 = read_utimer();
        uint64_t c1 = read_upcycle();
        if (pass == 0u) {
            old_ticks = t1 - t0;
            udma_flags_old |= sw_fl;
        } else {
            new_ticks = t1 - t0;
            new_cycles = c1 - c0;
            udma_flags_new |= sw_fl;
        }
    }

    g_q4_short_fast = saved_fast;
    hvx_leave(locked);

    stats[0] = old_ticks;
    stats[1] = new_ticks;
    stats[2] = diff_words;
    stats[3] = canary_status;
    stats[4] = slot_stride * (uint64_t)iters;
    stats[5] = first_diff_info;
    stats[6] = (uint64_t)udma_flags_old | ((uint64_t)udma_flags_new << 32);
    stats[7] = new_cycles;
    return 0;
}
