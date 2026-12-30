static uint32_t vote_turbo_power(void) {
    if (!HAP_power_set) return 0;
    uint32_t ok_mask = 0;
    void *ctx = (void *)&g_ctx;

    struct {
        uint32_t type;
        uint32_t _pad;
        uint32_t apptype;
        uint32_t _pad2;
    } req_app = { 3u, 0u, 2u, 0u };
    if (HAP_power_set(ctx, &req_app) == 0) ok_mask |= 8u;

    typedef struct {
        uint32_t type;
        uint32_t _union_pad;
        uint8_t  set_mips;
        uint32_t mipsPerThread;
        uint32_t mipsTotal;
        uint8_t  set_bus_bw;
        uint64_t bwBytePerSec;
        uint16_t busbwUsagePercentage;
        uint8_t  set_latency;
        int32_t  latency;
    } hap_req_bw_t;
    _Static_assert(__builtin_offsetof(hap_req_bw_t, set_mips) == 8u, "HAP_power_set_mips_bw set_mips must be at offset +8");
    _Static_assert(__builtin_offsetof(hap_req_bw_t, mipsPerThread) == 12u, "HAP_power_set_mips_bw mipsPerThread must be at offset +12");
    _Static_assert(__builtin_offsetof(hap_req_bw_t, mipsTotal) == 16u, "HAP_power_set_mips_bw mipsTotal must be at offset +16");
    _Static_assert(__builtin_offsetof(hap_req_bw_t, set_bus_bw) == 20u, "HAP_power_set_mips_bw set_bus_bw must be at offset +20");
    _Static_assert(__builtin_offsetof(hap_req_bw_t, bwBytePerSec) == 24, "HAP_power_set_mips_bw bwBytePerSec must be at offset +24");
    _Static_assert(__builtin_offsetof(hap_req_bw_t, busbwUsagePercentage) == 32, "HAP_power_set_mips_bw busbwUsagePercentage must be at offset +32");
    _Static_assert(__builtin_offsetof(hap_req_bw_t, set_latency) == 34u, "HAP_power_set_mips_bw set_latency must be at offset +34");
    _Static_assert(__builtin_offsetof(hap_req_bw_t, latency) == 36, "HAP_power_set_mips_bw latency must be at offset +36");

    hap_req_bw_t req_bw;
    __builtin_memset(&req_bw, 0, sizeof(req_bw));
    req_bw.type = 1u;
    req_bw.set_mips = 1u;
    req_bw.mipsPerThread = 2000u;
    req_bw.mipsTotal = 8000u;
    req_bw.set_bus_bw = 1u;
    req_bw.bwBytePerSec = 60000000000ULL;
    req_bw.busbwUsagePercentage = 100u;
#if defined(__hexagon__) && (__HVX_ARCH__ < 75)
    req_bw.set_latency = 0u;
#else
    req_bw.set_latency = 1u;
    req_bw.latency = 100;
#endif
    if (HAP_power_set(ctx, &req_bw) == 0) ok_mask |= 1u;

    struct { uint32_t type; uint32_t _union_pad; uint32_t power_up; uint32_t _pad2; } req_hvx = { 2u, 0u, 1u, 0u };
    if (HAP_power_set(ctx, &req_hvx) == 0) ok_mask |= 2u;

    typedef struct {
        uint32_t type;
        uint32_t _union_pad;
        uint8_t  dcvs_enable;
        uint32_t dcvs_option;
        uint8_t  set_latency;
        uint32_t latency;
        uint8_t  set_dcvs_params;
        uint32_t target_corner;
        uint32_t min_corner;
        uint32_t max_corner;
        uint32_t _extra[16];
    } hap_req_dcvs_v2_t;
    _Static_assert(__builtin_offsetof(hap_req_dcvs_v2_t, dcvs_enable) == 8u, "HAP_power_set_DCVS_v2 dcvs_enable must be at offset +8");
    _Static_assert(__builtin_offsetof(hap_req_dcvs_v2_t, dcvs_option) == 12u, "HAP_power_set_DCVS_v2 dcvs_option must be at offset +12");
    _Static_assert(__builtin_offsetof(hap_req_dcvs_v2_t, set_latency) == 16u, "HAP_power_set_DCVS_v2 set_latency must be at offset +16");
    _Static_assert(__builtin_offsetof(hap_req_dcvs_v2_t, latency) == 20u, "HAP_power_set_DCVS_v2 latency must be at offset +20");
    _Static_assert(__builtin_offsetof(hap_req_dcvs_v2_t, set_dcvs_params) == 24u, "HAP_power_set_DCVS_v2 set_dcvs_params must be at offset +24");
    _Static_assert(__builtin_offsetof(hap_req_dcvs_v2_t, target_corner) == 28u, "HAP_power_set_DCVS_v2 target_corner must be at offset +28");
    _Static_assert(__builtin_offsetof(hap_req_dcvs_v2_t, min_corner) == 32u, "HAP_power_set_DCVS_v2 min_corner must be at offset +32");
    _Static_assert(__builtin_offsetof(hap_req_dcvs_v2_t, max_corner) == 36u, "HAP_power_set_DCVS_v2 max_corner must be at offset +36");
    hap_req_dcvs_v2_t req_dcvs;
    __builtin_memset(&req_dcvs, 0, sizeof(req_dcvs));
    req_dcvs.type = 6u;
    req_dcvs.dcvs_enable = 1u;
    req_dcvs.dcvs_option = 4u;
#if defined(__hexagon__) && (__HVX_ARCH__ < 75)
    req_dcvs.set_latency = 0u;
#else
    req_dcvs.set_latency = 1u;
    req_dcvs.latency = 100u;
#endif
    req_dcvs.set_dcvs_params = 1u;
    req_dcvs.target_corner = 0xA0u;
    req_dcvs.min_corner = 0x90u;
    req_dcvs.max_corner = 0xA0u;
    if (HAP_power_set(ctx, &req_dcvs) == 0) ok_mask |= 4u;

    return ok_mask;
}

static uint64_t udma_apply_init_flags(uint32_t udma_flags) {
    if (udma_flags != 1u && udma_flags != 2u) {
        __atomic_store_n(&g_udma_enable, 0u, __ATOMIC_RELEASE);
        return udma_pack_init_out(0u, 0u, 0u);
    }

    if (g_ctx.vtcm_bytes < VTCM_TOTAL_USED_BYTES) {
        __atomic_store_n(&g_udma_enable, 0u, __ATOMIC_RELEASE);
        __atomic_store_n(&g_udma_ok, 0u, __ATOMIC_RELEASE);
        return udma_pack_init_out(0u, UDMA_INIT_OUT_DM_ERR, 0u);
    }
    if (__atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) != 0u) {
        __atomic_store_n(&g_udma_enable, 0u, __ATOMIC_RELEASE);
        return udma_pack_init_out(0u, UDMA_INIT_OUT_DM_ERR, 0u);
    }

    uint32_t probe_bytes = g_ctx.n_threads * 4096u;
    if (probe_bytes > sizeof(g_udma_init_probe_buf)) probe_bytes = sizeof(g_udma_init_probe_buf);
    for (uint32_t i = 0u; i < probe_bytes; i++) {
        g_udma_init_probe_buf[i] = udma_probe_pattern_byte(i);
    }
    udma_dcache_clean_range(g_udma_init_probe_buf, probe_bytes);

    udma_probe_job_t *pj = &g_ctx.udma_probe_job;
    __builtin_memset(pj, 0, sizeof(*pj));
    pj->src_ddr       = g_udma_init_probe_buf;
    pj->src_bytes     = probe_bytes;
    pj->subtest       = 0u;
    pj->ctrl_flags    = udma_mode_ctrl_flags(udma_flags);
    pj->bw_iters      = 1u;
    pj->timeout_ticks = UDMA_DEFAULT_TIMEOUT_TICKS;
    g_ctx.job_kind    = JOB_KIND_UDMA_PROBE;

    int locked = 0;
    locked = hvx_enter();
    dispatch_current_job();
    hvx_leave(locked);

    uint32_t dm_st = pj->dm_status_acc;
    uint32_t out_flags = 0u;
    if (pj->timeout_acc != 0u) out_flags |= UDMA_INIT_OUT_TIMEOUT;
    if (pj->err_acc != 0u)     out_flags |= UDMA_INIT_OUT_DM_ERR;
    if (pj->mismatch_acc != 0u) out_flags |= UDMA_INIT_OUT_MISMATCH;

    if (pj->timeout_acc == 0u && pj->err_acc == 0u && pj->mismatch_acc == 0u) {
        __atomic_store_n(&g_udma_default_mode, udma_flags, __ATOMIC_RELEASE);
        __atomic_store_n(&g_udma_ok, 1u, __ATOMIC_RELEASE);
        __atomic_store_n(&g_udma_enable, 1u, __ATOMIC_RELEASE);
        out_flags |= UDMA_INIT_OUT_ENABLED | UDMA_INIT_OUT_PROBE_OK;
        return udma_pack_init_out(dm_st, out_flags, udma_flags);
    }

    __atomic_store_n(&g_udma_enable, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&g_udma_ok, 0u, __ATOMIC_RELEASE);
    if (pj->timeout_acc != 0u || pj->err_acc != 0u) {
        __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
    }
    return udma_pack_init_out(dm_st, out_flags, 0u);
}

static udma_desc_slot_t g_udma_desc_ddr[4u * UDMA_DESC_SLOTS_PER_THR] __attribute__((aligned(64)));
_Static_assert((UDMA_DESC_SLOTS_PER_THR * sizeof(udma_desc_slot_t)) % 64u == 0u, "per-thread UDMA descriptor slice must be 64B cache-line aligned");
_Static_assert(sizeof(g_udma_desc_ddr) == (size_t)MAX_WORKERS * UDMA_DESC_SLOTS_PER_THR * sizeof(udma_desc_slot_t), "g_udma_desc_ddr must cover all workers");

static int op_init(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (n_in < 1 || n_out < 1 || pra[0].buf.nLen < 8 || pra[n_in].buf.nLen < 32) return -1;
    const uint32_t *p = (const uint32_t *)pra[0].buf.pv;
    uint32_t req_thr = p[0];
    uint32_t req_vtcm = p[1];
    uint32_t has_udma_param = (pra[0].buf.nLen >= 12u) ? 1u : 0u;
    uint32_t udma_flags     = has_udma_param ? p[2] : 0u;
    uint32_t has_hmx_param  = (pra[0].buf.nLen >= 16u) ? 1u : 0u;
    uint32_t hmx_enable     = has_hmx_param ? p[3] : 0u;
    if (req_thr < 1) req_thr = 1;
    if (req_thr > MAX_WORKERS) req_thr = MAX_WORKERS;
    if (req_vtcm == 0) req_vtcm = 8u * 1024u * 1024u;

    uint64_t *out = (uint64_t *)pra[n_in].buf.pv;
    uint32_t has_out4 = (pra[n_in].buf.nLen >= 40u) ? 1u : 0u;
    uint32_t has_out5 = (pra[n_in].buf.nLen >= 48u) ? 1u : 0u;
    if (g_ctx.initialized) {
        out[0] = 0; out[1] = g_ctx.vtcm_bytes; out[2] = g_ctx.n_threads; out[3] = 0xff;
        uint64_t udma_res = has_udma_param ? udma_apply_init_flags(udma_flags) : 0ULL;
        if (has_out4) out[4] = udma_res;
        if (has_hmx_param) hmx_open(hmx_enable);
        if (has_out5) out[5] = hmx_pack_init_out();
        return 0;
    }

    uint32_t pmask = vote_turbo_power();

#ifdef __hexagon__
    void *vtcm = HAP_request_VTCM ? HAP_request_VTCM(req_vtcm, 0) : NULL;
    if (!vtcm && HAP_request_VTCM) {
        req_vtcm = 4u * 1024u * 1024u;
        vtcm = HAP_request_VTCM(req_vtcm, 0);
    }
#else
    void *vtcm = NULL;
    if (posix_memalign(&vtcm, 128u, req_vtcm) != 0) vtcm = NULL;
    if (vtcm) __builtin_memset(vtcm, 0, req_vtcm);
#endif
    if (!vtcm || req_vtcm < VTCM_TOTAL_USED_BYTES) {
#ifdef __hexagon__
        if (vtcm && HAP_release_VTCM) HAP_release_VTCM(vtcm);
        if (HAP_power_set) {
            struct { uint32_t type; uint32_t _union_pad; uint32_t power_up; uint32_t _pad2; } req_hvx = { 2u, 0u, 0u, 0u };
            (void)HAP_power_set((void *)&g_ctx, &req_hvx);
        }
        if (HAP_power_destroy) HAP_power_destroy((void *)&g_ctx);
#else
        free(vtcm);
#endif
        out[0] = 1;
        return 0;
    }

    g_ctx.vtcm_base = vtcm;
    g_ctx.vtcm_bytes = req_vtcm;

    uint8_t *base = (uint8_t *)vtcm;
    g_ctx.f16_lut  = (float *)(base + VTCM_F16_LUT_OFF);
    g_ctx.act_bank = 0u;
    g_ctx.x_lo     = g_x_lo_l2[0];
    g_ctx.x_hi     = g_x_hi_l2[0];
    g_ctx.x_q8     = g_x_q8_l2;
    g_ctx.x_sc_hf  = g_x_sc_hf_l2[0];
    g_ctx.x_sc_f32 = g_x_sc_f32_l2[0];
    g_ctx.x_sum_x8 = g_x_sum_l2[0];
    g_ctx.q3_act_bank = 0u;
    for (uint32_t q = 0; q < 4u; q++) g_ctx.x_q3[q] = g_x_q3_q[0][q];
    g_ctx.x_q3_sc_hf  = g_x_q3_sc_hf[0];
    g_ctx.x_q3_sum_x7 = g_x_q3_sum_x7[0];
    g_ctx.x_q2_sum_x3 = g_x_q2_sum_x3[0];
    g_ctx.q2g64_act_bank = 0u;
    for (uint32_t q = 0; q < 4u; q++) g_ctx.x_q2g64[q] = g_x_q2g64_q[0][q];
    g_ctx.x_q2g64_sc_hf       = g_x_q2g64_sc_hf[0];
    g_ctx.x_q2g64_sum_even_x3 = g_x_q2g64_sum_even_x3[0];
    g_ctx.x_q2g64_sum_odd_x3  = g_x_q2g64_sum_odd_x3[0];
    for (uint32_t t = 0; t < MAX_WORKERS; t++) {
        g_ctx.thr_out_v[t] = (float *)(base + VTCM_THR_OUT_OFF + t * 128u);
    }
    g_ctx.xb_lohi_vtcm = (int8_t *)(base + VTCM_XB_LOHI_OFF);
    g_ctx.udma_desc_vtcm = g_udma_desc_ddr;
    g_ctx.udma_buf_vtcm  = (uint8_t *)(base + VTCM_UDMA_BUF_OFF);
    g_ctx.xb_q3_vtcm = (int8_t *)(base + VTCM_XB_Q3_OFF);
    g_ctx.xb_q2g64_vtcm = (int8_t *)(base + VTCM_XB_Q2G64_OFF);
    if (req_vtcm >= VTCM_STRIPE_END_BYTES) {
        g_ctx.xb_lohi_st_vtcm = (int8_t *)(base + VTCM_XB_LOHI_ST_OFF);
        g_ctx.xb_q3_st_vtcm   = (int8_t *)(base + VTCM_XB_Q3_ST_OFF);
    } else {
        g_ctx.xb_lohi_st_vtcm = NULL;
        g_ctx.xb_q3_st_vtcm   = NULL;
    }

    for (uint32_t h = 0; h < 65536u; h++) {
        g_ctx.f16_lut[h] = f16_bits_to_f32((uint16_t)h);
    }

#ifdef __hexagon__
    g_ctx.job_epoch = 0;
    g_ctx.stop_flag = 0;
    g_ctx.done_count = 0;
    g_ctx.workers_use_qurt = 0u;
    g_ctx.workers_exited = 0u;
    g_ctx.workers_sleeping = 0u;
    g_ctx.futex_disabled = 0u;
#if __HVX_ARCH__ < 75
    g_ctx.n_threads = 1u;
    if (req_thr > 1u
        && qurt_thread_create && qurt_thread_join && qurt_thread_exit
        && qurt_thread_get_id && qurt_thread_attr_get) {
        aegon_qurt_thread_attr_t cur_attr;
        __builtin_memset(&cur_attr, 0, sizeof(cur_attr));
        uintptr_t sp_sample = (uintptr_t)&cur_attr;
        int attr_ok = 0;
        if (qurt_thread_attr_get(qurt_thread_get_id(), &cur_attr) == 0) {
            uintptr_t lo = (uintptr_t)cur_attr.stack_addr;
            if (cur_attr.stack_size >= 1024u && sp_sample >= lo && sp_sample - lo < cur_attr.stack_size) {
                attr_ok = 1;
            }
        }
        if (attr_ok) {
            uint16_t caller_prio = (cur_attr.priority > 0u && cur_attr.priority <= 255u) ? cur_attr.priority : 128u;
            g_ctx.workers_use_qurt = 1u;
            g_ctx.n_threads = req_thr;
            for (uint32_t t = 1; t < g_ctx.n_threads; t++) {
                aegon_qurt_thread_attr_t attr;
                __builtin_memset(&attr, 0, sizeof(attr));
                attr.name[0] = 'a';
                attr.name[1] = 'e';
                attr.name[2] = 'g';
                attr.name[3] = 'o';
                attr.name[4] = 'n';
                attr.name[5] = '_';
                attr.name[6] = 'w';
                attr.name[7] = (char)('0' + t);
                attr.priority = caller_prio;
                attr.stack_size = sizeof(g_qurt_worker_stacks[t]);
                attr.stack_addr = g_qurt_worker_stacks[t];
                attr.detachstate = 0u;
                if (qurt_thread_create(&g_ctx.worker_tids[t], &attr, persistent_hvx_worker_qurt, (void *)(uintptr_t)t) != 0) {
                    g_ctx.n_threads = t;
                    break;
                }
            }
            if (g_ctx.n_threads <= 1u) {
                g_ctx.workers_use_qurt = 0u;
            }
        }
    }
#else
    g_ctx.n_threads = (pthread_create && pthread_join) ? req_thr : 1u;

    for (uint32_t t = 1; t < g_ctx.n_threads; t++) {
        if (pthread_create(&g_ctx.worker_tids[t], NULL, persistent_hvx_worker, (void *)(uintptr_t)t) != 0) {
            g_ctx.n_threads = t;
            break;
        }
    }
#endif
#else
    g_ctx.n_threads = req_thr;
    g_ctx.job_epoch = 0;
    g_ctx.stop_flag = 0;
    g_ctx.done_count = 0;
#endif

    g_ctx.initialized = 1;
    uint64_t udma_res = has_udma_param ? udma_apply_init_flags(udma_flags) : 0ULL;
    hmx_open(hmx_enable);
    out[0] = 0;
    out[1] = g_ctx.vtcm_bytes;
    out[2] = g_ctx.n_threads;
    out[3] = pmask;
    if (has_out4) out[4] = udma_res;
    if (has_out5) out[5] = hmx_pack_init_out();
    return 0;
}

static int op_q4_gemv(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 3 || n_out < 2) return -1;
    const uint32_t *p = (const uint32_t *)pra[2].buf.pv;
    uint32_t rows = p[0];
    uint32_t cols = p[1];
    uint32_t sc_off = p[2];
    uint32_t iters = p[3] ? p[3] : 1u;
    uint32_t mat_dsp_va = (pra[2].buf.nLen >= 20u) ? p[4] : 0u;
    uint32_t has_udma_mode = (pra[2].buf.nLen >= 24u && p[5] != 0xffffffffu) ? 1u : 0u;
    uint32_t udma_mode     = has_udma_mode ? p[5] : 0u;
    uint32_t raw_tile_cap  = (pra[2].buf.nLen >= 28u) ? p[6] : 0u;
    uint32_t udma_tile_cap = raw_tile_cap ? raw_tile_cap : UDMA_DEFAULT_TILE_CAP;
    uint32_t flags         = (pra[2].buf.nLen >= 32u) ? p[7] : 0u;
    if ((flags & ~(AEGON_GEMV_FLAG_TOP2 | AEGON_GEMV_FLAG_STRIPE)) != 0u) return -2;
    uint32_t top2_mode     = (flags & AEGON_GEMV_FLAG_TOP2) ? 1u : 0u;
    uint32_t stripe_mode   = (flags & AEGON_GEMV_FLAG_STRIPE) ? 1u : 0u;
    if (top2_mode && (rows == 0u || (cols & 255u) != 0u || pra[n_in].buf.nLen < sizeof(aegon_top2_t))) return -2;
    if (stripe_mode && (!striped_vtcm_ready() || rows == 0u || cols < 256u || cols > 16384u || (cols & 255u) != 0u)) return -2;
    const uint8_t *mat = mat_dsp_va ? (const uint8_t *)(uintptr_t)mat_dsp_va : (const uint8_t *)pra[0].buf.pv;
    const float *x = (const float *)pra[1].buf.pv;

    float *y = (float *)pra[n_in].buf.pv;
    aegon_top2_t *y_top2 = (aegon_top2_t *)pra[n_in].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 1].buf.pv;

    int locked = 0;
    locked = hvx_enter();

    uint32_t udma_status_acc = 0u;
    uint32_t udma_flags_acc  = 0u;
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    for (uint32_t it = 0; it < iters; it++) {
        if (stripe_mode) {
            dispatch_q4_stripe_quant_xb(x, 1u, cols);
            if (top2_mode) {
                if (has_udma_mode) {
                    uint32_t eff_mode = (udma_mode != 0u && g_ctx.vtcm_bytes >= UDMA_VTCM_MIN_BYTES) ? udma_mode : 0u;
                    dispatch_q4_stripe_gemm_b_top2_mode(
                        mat, (const uint16_t *)(mat + sc_off), rows, cols, 1u, y_top2,
                        eff_mode, raw_tile_cap, &udma_status_acc, &udma_flags_acc
                    );
                } else {
                    dispatch_q4_stripe_gemm_b_top2(mat, (const uint16_t *)(mat + sc_off), rows, cols, 1u, y_top2);
                }
            } else if (has_udma_mode) {
                uint32_t eff_mode = (udma_mode != 0u && g_ctx.vtcm_bytes >= UDMA_VTCM_MIN_BYTES) ? udma_mode : 0u;
                dispatch_q4_stripe_gemm_b_mode(
                    mat, (const uint16_t *)(mat + sc_off), rows, cols, 1u, y,
                    eff_mode, raw_tile_cap, &udma_status_acc, &udma_flags_acc
                );
            } else {
                dispatch_q4_stripe_gemm_b(mat, (const uint16_t *)(mat + sc_off), rows, cols, 1u, y);
            }
            continue;
        }
        dispatch_quant_act(x, cols);
        if (top2_mode) {
            if (has_udma_mode) {
                uint32_t eff_mode = (udma_mode != 0u && g_ctx.vtcm_bytes >= UDMA_VTCM_MIN_BYTES) ? udma_mode : 0u;
                dispatch_q4_gemv_top2_mode(
                    mat, (const uint16_t *)(mat + sc_off), rows, cols, y_top2,
                    eff_mode, udma_tile_cap, &udma_status_acc, &udma_flags_acc
                );
            } else {
                dispatch_q4_gemv_top2_maybe_udma(mat, (const uint16_t *)(mat + sc_off), rows, cols, y_top2);
            }
        } else if (has_udma_mode) {
            if (udma_mode != 0u && g_ctx.vtcm_bytes >= UDMA_VTCM_MIN_BYTES) {
                dispatch_q4_gemv_udma(
                    mat, (const uint16_t *)(mat + sc_off), rows, cols, 0u, y,
                    udma_mode, udma_tile_cap, &udma_status_acc, &udma_flags_acc
                );
            } else {
                dispatch_q4_gemv(mat, (const uint16_t *)(mat + sc_off), rows, cols, 0, y);
            }
        } else {
            dispatch_q4_gemv_maybe_udma(mat, (const uint16_t *)(mat + sc_off), rows, cols, 0, y);
        }
    }
    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();

    hvx_leave(locked);

    uint64_t mat_bytes = (uint64_t)rows * (uint64_t)(cols / 2 + (cols / 32) * 2);
    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = mat_bytes * (uint64_t)iters;
    stats[3] = udma_pack_stats(udma_status_acc, udma_flags_acc);
    return 0;
}
