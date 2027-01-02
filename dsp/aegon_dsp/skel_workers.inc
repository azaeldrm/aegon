static void run_dflash_topk_slice(uint32_t tid);
static void run_hmx_pack_fitq_act_slice(uint32_t tid);
static void run_q4_f32_tail_gemm_b_slice(uint32_t tid);
static void run_q4p_hc_norm_b_slice(uint32_t tid);
static void run_q4p_trunk_elem_b_slice(uint32_t tid);
static void run_hmx_fitq_moe_pack_slice(uint32_t tid);
static void run_hmx_fitq_moe_expand_slice(uint32_t tid);
static void run_hmx_fitq_moe_unpack_slice(uint32_t tid);
static void run_q4p_sync_groups_slice(uint32_t tid);

static inline void run_worker_job(uint32_t tid) {
    switch (g_ctx.job_kind) {
        case JOB_KIND_GEMV:         run_q4_gemv_slice(tid); break;
        case JOB_KIND_ATTN:         run_attn_slice(tid); break;
        case JOB_KIND_GEGLU_QUANT:  run_geglu_quant_slice(tid); break;
        case JOB_KIND_QUANT:        run_quant_slice(tid); break;
        case JOB_KIND_SWIGLU_QUANT: run_swiglu_quant_slice(tid); break;
        case JOB_KIND_CONV_SILU:    run_conv_silu_slice(tid); break;
        case JOB_KIND_DELTANET:     run_deltanet_slice(tid); break;
        case JOB_KIND_Q2K_EXPERTS:  run_q2k_experts_slice(tid); break;
        case JOB_KIND_Q4_GEMM_B:    run_q4_gemm_batch_slice(tid); break;
        case JOB_KIND_Q2_G32_GEMV:  run_q2_g32_gemv_slice(tid); break;
        case JOB_KIND_QUANT_B:      run_quant_batch_slice(tid); break;
        case JOB_KIND_SWIGLU_QB:    run_swiglu_quant_batch_slice(tid); break;
        case JOB_KIND_CONV_SILU_B:  run_conv_silu_batch_slice(tid); break;
        case JOB_KIND_DELTANET_B:   run_deltanet_batch_slice(tid); break;
        case JOB_KIND_GEGLU_QB:       run_geglu_quant_batch_slice(tid); break;
        case JOB_KIND_ATTN_B:         run_attn_batch_slice(tid); break;
        case JOB_KIND_GEMV_GLU_QUANT: run_q4_gemv_glu_quant_slice(tid); break;
        case JOB_KIND_GEMV_UDMA:      run_q4_gemv_udma_slice(tid); break;
        case JOB_KIND_Q2G32_EXPERTS:  if (g_q2_experts_fast) run_q2g32_experts_slice_fast(tid); else run_q2g32_experts_slice(tid); break;
        case JOB_KIND_NORM_FUSE_B:    run_norm_fuse_batch_slice(tid); break;
        case JOB_KIND_F32_GEMM_AB_B:  run_f32_gemm_ab_batch_slice(tid); break;
        case JOB_KIND_QKV_NORM_ROPE_B:run_qkv_norm_rope_batch_slice(tid); break;
        case JOB_KIND_F32_GEMV:       run_f32_gemv_slice(tid); break;
        case JOB_KIND_HC_SIGMOID_MIX: run_hc_sigmoid_mix_slice(tid); break;
        case JOB_KIND_NORM_RES_QUANT: run_norm_res_quant_slice(tid); break;
        case JOB_KIND_MEMCPY_LIST:    run_memcpy_list_slice(tid); break;
        case JOB_KIND_Q3_G32_GEMV:       run_q3_g32_gemv_slice(tid); break;
        case JOB_KIND_QUANT_Q3:          run_quant_q3_slice(tid); break;
        case JOB_KIND_Q3_GEMV_GLU_QUANT: run_q3_gemv_glu_quant_slice(tid); break;
        case JOB_KIND_Q3_GEMM_B:         run_q3_gemm_batch_slice(tid); break;
        case JOB_KIND_QUANT_Q3_B:        run_quant_q3_batch_common(tid, 0u); break;
        case JOB_KIND_SWIGLU_Q3_B:       run_quant_q3_batch_common(tid, 1u); break;
        case JOB_KIND_GEGLU_Q3_B:        run_quant_q3_batch_common(tid, 2u); break;
        case JOB_KIND_GEGLU_QUANT_Q3:    run_glu_quant_q3_slice(tid, 0u); break;
        case JOB_KIND_SWIGLU_QUANT_Q3:   run_glu_quant_q3_slice(tid, 1u); break;
        case JOB_KIND_UDMA_PROBE:             run_udma_probe_slice(tid); break;
        case JOB_KIND_Q3_G32_UDMA:            run_q3_g32_gemv_udma_slice(tid); break;
        case JOB_KIND_Q2_G32_UDMA:            run_q2_g32_gemv_udma_slice(tid); break;
        case JOB_KIND_GEMV_GLU_QUANT_UDMA:    run_q4_gemv_glu_quant_udma_slice(tid); break;
        case JOB_KIND_Q3_GEMV_GLU_QUANT_UDMA: run_q3_gemv_glu_quant_udma_slice(tid); break;
        case JOB_KIND_FWHT:                   run_fwht_slice(tid); break;
        case JOB_KIND_QUANT_Q2_G32:           run_quant_q2g32_slice(tid, 0u); break;
        case JOB_KIND_QUANT_Q2_G64:           run_quant_q2g64_slice(tid, 0u); break;
        case JOB_KIND_QUANT_MULTI:            run_quant_multi_slice(tid, 0u); break;
        case JOB_KIND_SWIGLU_MULTI:           run_quant_multi_slice(tid, 1u); break;
        case JOB_KIND_GEGLU_MULTI:            run_quant_multi_slice(tid, 2u); break;
        case JOB_KIND_Q2_G32_TRUNK_GEMV:      run_q2g32_trunk_gemv_slice(tid); break;
        case JOB_KIND_Q2_G64_GEMV:            run_q2g64_gemv_slice(tid); break;
        case JOB_KIND_Q2_GEMV_GLU_QUANT:      run_q2_gemv_glu_quant_slice(tid); break;
        case JOB_KIND_Q2_G32_GEMM_B:          run_q2g32_gemm_batch_slice(tid); break;
        case JOB_KIND_Q2_G64_GEMM_B:          run_q2g64_gemm_batch_slice(tid); break;
        case JOB_KIND_QUANT_Q2G32_B:          run_quant_q2g32_batch_common(tid, 0u); break;
        case JOB_KIND_SWIGLU_Q2G32_B:         run_quant_q2g32_batch_common(tid, 1u); break;
        case JOB_KIND_GEGLU_Q2G32_B:          run_quant_q2g32_batch_common(tid, 2u); break;
        case JOB_KIND_QUANT_Q2G64_B:          run_quant_q2g64_batch_common(tid, 0u); break;
        case JOB_KIND_SWIGLU_Q2G64_B:         run_quant_q2g64_batch_common(tid, 1u); break;
        case JOB_KIND_GEGLU_Q2G64_B:          run_quant_q2g64_batch_common(tid, 2u); break;
        case JOB_KIND_QUANT_MULTI_B:          run_quant_multi_batch_slice(tid, 0u); break;
        case JOB_KIND_SWIGLU_MULTI_B:         run_quant_multi_batch_slice(tid, 1u); break;
        case JOB_KIND_GEGLU_MULTI_B:          run_quant_multi_batch_slice(tid, 2u); break;
        case JOB_KIND_SWIGLU_QUANT_Q2G32:     run_quant_q2g32_slice(tid, 1u); break;
        case JOB_KIND_GEGLU_QUANT_Q2G32:      run_quant_q2g32_slice(tid, 2u); break;
        case JOB_KIND_SWIGLU_QUANT_Q2G64:     run_quant_q2g64_slice(tid, 1u); break;
        case JOB_KIND_GEGLU_QUANT_Q2G64:      run_quant_q2g64_slice(tid, 2u); break;
        case JOB_KIND_Q2G64_EXPERTS:          if (g_q2_experts_fast) run_q2g64_experts_slice_fast(tid); else run_q2g64_experts_slice(tid); break;
        case JOB_KIND_Q4_GEMM_B_UDMA:         run_q4_gemm_batch_udma_slice(tid); break;
        case JOB_KIND_Q3_GEMM_B_UDMA:         run_q3_gemm_batch_udma_slice(tid); break;
        case JOB_KIND_Q4_GEMM_GLU_QUANT_B:    run_q4_gemm_glu_quant_b_slice(tid); break;
        case JOB_KIND_Q4_GEMM_GLU_QUANT_B_UDMA: run_q4_gemm_glu_quant_b_udma_slice(tid); break;
        case JOB_KIND_Q3_GEMM_GLU_QUANT_B:    run_q3_gemm_glu_quant_b_slice(tid); break;
        case JOB_KIND_Q3_GEMM_GLU_QUANT_B_UDMA: run_q3_gemm_glu_quant_b_udma_slice(tid); break;
        case JOB_KIND_HC_SIGMOID_MIX_B:       run_hc_sigmoid_mix_batch_slice(tid); break;
        case JOB_KIND_Q2G32_EXPERTS_BATCH:    run_q2g_experts_batch_slice(tid); break;
        case JOB_KIND_Q2G64_EXPERTS_BATCH:    run_q2g_experts_batch_slice(tid); break;
        case JOB_KIND_Q2G_MOE_ROWS_B:         run_q2g_moe_rows_batch_slice(tid); break;
        case JOB_KIND_Q4_MOE_REDUCE_B:        run_q4_moe_reduce_batch_slice(tid); break;
        case JOB_KIND_STEP_LINK_SYNC:         run_step_link_sync_slice(tid); break;
        case JOB_KIND_F32_GEMV_UDMA:          run_f32_gemv_udma_slice(tid); break;
        case JOB_KIND_HC_NORM_QUANT:          run_hc_norm_quant_slice(tid); break;
        case JOB_KIND_Q4_STRIPE_QUANT_B:      run_q4_stripe_quant_batch_slice(tid); break;
        case JOB_KIND_Q4_STRIPE_GEMM_B:       run_q4_stripe_gemm_batch_slice(tid); break;
        case JOB_KIND_Q4_STRIPE_GEMM_B_UDMA:  run_q4_stripe_gemm_batch_udma_slice(tid); break;
        case JOB_KIND_Q3_STRIPE_QUANT_B:      run_q3_stripe_quant_batch_slice(tid); break;
        case JOB_KIND_Q3_STRIPE_GEMM_B:       run_q3_stripe_gemm_batch_slice(tid); break;
        case JOB_KIND_Q3_STRIPE_GEMM_B_UDMA:  run_q3_stripe_gemm_batch_udma_slice(tid); break;
        case JOB_KIND_Q4_STRIPE_GLU_B:        run_q4_stripe_gemm_glu_quant_b_slice(tid); break;
        case JOB_KIND_Q4_STRIPE_GLU_B_UDMA:   run_q4_stripe_gemm_glu_quant_b_udma_slice(tid); break;
        case JOB_KIND_Q3_STRIPE_GLU_B:        run_q3_stripe_gemm_glu_quant_b_slice(tid); break;
        case JOB_KIND_Q3_STRIPE_GLU_B_UDMA:   run_q3_stripe_gemm_glu_quant_b_udma_slice(tid); break;
        case JOB_KIND_Q4_GATHER_ROWS:         run_q4_gather_rows_slice(tid); break;
        case JOB_KIND_MTP_SHORTLIST_STATS:    run_mtp_shortlist_stats_slice(tid); break;
        case JOB_KIND_QUANT_Q8:               run_quant_q8_slice(tid); break;
        case JOB_KIND_Q8_GEMV:                run_q8_gemv_slice(tid); break;
        case JOB_KIND_Q8_GEMV_UDMA:           run_q8_gemv_udma_slice(tid); break;
        case JOB_KIND_Q8_CLUSTER256:          run_q8_cluster256_slice(tid); break;
        case JOB_KIND_Q8_CLUSTER256_UDMA:     run_q8_cluster256_udma_slice(tid); break;
        case JOB_KIND_Q34_EXPERTS:            run_q34_experts_b1_slice(tid); break;
        case JOB_KIND_Q34_EXPERTS_BATCH:      run_q34_experts_batch_slice(tid); break;
        case JOB_KIND_Q34_MOE_ROWS_B:         run_q34_moe_rows_batch_slice(tid); break;
        case JOB_KIND_HVX_SETTLE:             run_hvx_settle_slice(tid); break;
        case JOB_KIND_SHORTCONV:              run_shortconv_slice(tid); break;
        case JOB_KIND_Q3G32_EXPERTS:          run_q3g32_experts_slice(tid); break;
        case JOB_KIND_MIXED_AEGON_EXPERTS:    run_mixed_aegon_experts_slice(tid); break;
        case JOB_KIND_Q3G32_EXPERTS_BATCH:    run_q3g32_experts_batch_slice(tid); break;
        case JOB_KIND_MIXED_AEGON_EXPERTS_BATCH: run_mixed_aegon_experts_batch_slice(tid); break;
        case JOB_KIND_HMX_PACK_ACT:           run_hmx_pack_act_slice(tid); break;
        case JOB_KIND_HMX_Q4_GEMM_B:          run_hmx_q4_gemm_b_slice(tid); break;
        case JOB_KIND_HMX_BENCH_WEXP:         run_hmx_bench_wexp_slice(tid); break;
        case JOB_KIND_HMX_BENCH_OUTCVT:       run_hmx_bench_outcvt_slice(tid); break;
        case JOB_KIND_GEGLU_F32_B:            run_geglu_f32_batch_slice(tid); break;
        case JOB_KIND_HMX_ATTN_PACK_Q:        run_hmx_attn_pack_q_slice(tid); break;
        case JOB_KIND_HMX_ATTN_EXP_K:         run_hmx_attn_exp_k_slice(tid); break;
        case JOB_KIND_HMX_ATTN_SOFTMAX:       run_hmx_attn_softmax_slice(tid); break;
        case JOB_KIND_HMX_ATTN_EXP_V:         run_hmx_attn_exp_v_slice(tid); break;
        case JOB_KIND_HMX_ATTN_ACC_O:         run_hmx_attn_acc_o_slice(tid); break;
        case JOB_KIND_HMX_FUSED_GU_GEGLU:     run_hmx_fused_gu_geglu_slice(tid); break;
        case JOB_KIND_HMX_FUSED_RESCALE_ACT:  run_hmx_fused_rescale_act_slice(tid); break;
        case JOB_KIND_HMX_ATTN_SCAN_SC:       run_hmx_attn_scan_sc_slice(tid); break;
        case JOB_KIND_DORY2_GDP:              run_dory2_gdp_slice(tid); break;
        case JOB_KIND_DORY2_CONV_SILU:        run_dory2_conv_silu_slice(tid); break;
        case JOB_KIND_DORY2_COND:             run_dory2_cond_slice(tid); break;
        case JOB_KIND_DFLASH_TOPK:            run_dflash_topk_slice(tid); break;
        case JOB_KIND_HC_UP_MIX_QUANT:        run_hc_up_mix_quant_slice(tid); break;
        case JOB_KIND_Q4_GEMV_MULTI:          run_q4_gemv_multi_slice(tid); break;
        case JOB_KIND_Q4_DN_QKV_BETA_CONV:    run_q4_dn_qkv_beta_conv_slice(tid); break;
        case JOB_KIND_DELTANET_QUANT:         run_deltanet_quant_slice(tid); break;
        case JOB_KIND_ATTN_PREP_QUANT:        run_attn_prep_quant_slice(tid); break;
        case JOB_KIND_FITQ_EXPERTS:           run_fitq_experts_slice(tid); break;
        case JOB_KIND_FITQ_EXPERTS_BATCH:     run_fitq_experts_batch_slice(tid); break;
        case JOB_KIND_FITQ_DENSE_GEMV:        run_fitq_dense_gemv_slice(tid); break;
        case JOB_KIND_FITQ_DENSE_FWHT_OUT:    run_fitq_dense_fwht_out_slice(tid); break;
        case JOB_KIND_HMX_FITQ_PACK_ACT:      run_hmx_pack_fitq_act_slice(tid); break;
        case JOB_KIND_FITQ_PREQUANT_B:        run_fitq_prequant_b_slice(tid); break;
        case JOB_KIND_Q4_F32_TAIL_GEMM_B:     run_q4_f32_tail_gemm_b_slice(tid); break;
        case JOB_KIND_Q4P_HC_NORM_B:          run_q4p_hc_norm_b_slice(tid); break;
        case JOB_KIND_Q4P_TRUNK_ELEM_B:       run_q4p_trunk_elem_b_slice(tid); break;
        case JOB_KIND_HMX_FITQ_MOE_PACK:      run_hmx_fitq_moe_pack_slice(tid); break;
        case JOB_KIND_HMX_FITQ_MOE_EXPAND:    run_hmx_fitq_moe_expand_slice(tid); break;
        case JOB_KIND_HMX_FITQ_MOE_UNPACK:    run_hmx_fitq_moe_unpack_slice(tid); break;
        case JOB_KIND_Q4P_SYNC_GROUPS:        run_q4p_sync_groups_slice(tid); break;
        default: break;
    }
}

static inline void thread_handoff_sync(void) {
#ifdef __hexagon__
    __asm__ volatile("syncht" ::: "memory");
#endif
}

#ifdef __hexagon__
#if __HVX_ARCH__ < 75
#define HVX_WORKER_SPIN_ITERS 4096u
#endif

static void *persistent_hvx_worker(void *arg) {
    uint32_t tid = (uint32_t)(uintptr_t)arg;
    int locked = 0;
    if (qurt_hvx_lock && qurt_hvx_lock(1) == 0) {
        locked = 1;
    }
    uint32_t last_epoch = 0;
    for (;;) {
        uint32_t ep;
#if __HVX_ARCH__ < 75
        uint32_t spins = 0u;
        while ((ep = __atomic_load_n(&g_ctx.job_epoch, __ATOMIC_ACQUIRE)) == last_epoch) {
            if (__atomic_load_n(&g_ctx.stop_flag, __ATOMIC_ACQUIRE)) {
                if (locked && qurt_hvx_unlock) qurt_hvx_unlock();
                return NULL;
            }
            if (spins >= HVX_WORKER_SPIN_ITERS
                && qurt_futex_wait && qurt_futex_wake
                && __atomic_load_n(&g_ctx.futex_disabled, __ATOMIC_ACQUIRE) == 0u) {
                if (locked && qurt_hvx_unlock) {
                    (void)qurt_hvx_unlock();
                    locked = 0;
                }
                __atomic_fetch_add(&g_ctx.workers_sleeping, 1u, __ATOMIC_SEQ_CST);
                ep = __atomic_load_n(&g_ctx.job_epoch, __ATOMIC_SEQ_CST);
                uint32_t stop = __atomic_load_n(&g_ctx.stop_flag, __ATOMIC_SEQ_CST);
                if (ep == last_epoch && !stop) {
                    int frc = qurt_futex_wait((void *)&g_ctx.job_epoch, (int)last_epoch);
                    if (frc != 0
                        && __atomic_load_n(&g_ctx.job_epoch, __ATOMIC_ACQUIRE) == last_epoch
                        && !__atomic_load_n(&g_ctx.stop_flag, __ATOMIC_ACQUIRE)) {
                        __atomic_store_n(&g_ctx.futex_disabled, 1u, __ATOMIC_RELEASE);
                    }
                }
                __atomic_fetch_sub(&g_ctx.workers_sleeping, 1u, __ATOMIC_SEQ_CST);
                spins = 0u;
                if (stop) {
                    return NULL;
                }
                if (ep != last_epoch) {
                    break;
                }
            } else {
                __asm__ volatile("pause(#32)");
                spins++;
            }
        }
#else
        while ((ep = __atomic_load_n(&g_ctx.job_epoch, __ATOMIC_ACQUIRE)) == last_epoch) {
            if (__atomic_load_n(&g_ctx.stop_flag, __ATOMIC_ACQUIRE)) {
                if (locked && qurt_hvx_unlock) qurt_hvx_unlock();
                return NULL;
            }
            __asm__ volatile("pause(#32)");
        }
#endif
        last_epoch = ep;
        if (__atomic_load_n(&g_ctx.stop_flag, __ATOMIC_ACQUIRE)) {
            if (locked && qurt_hvx_unlock) qurt_hvx_unlock();
            return NULL;
        }
#if __HVX_ARCH__ < 75
        if (!locked && qurt_hvx_lock && qurt_hvx_lock(1) == 0) {
            locked = 1;
        }
#endif
        thread_handoff_sync();
        run_worker_job(tid);
        thread_handoff_sync();
        __atomic_fetch_add(&g_ctx.done_count, 1u, __ATOMIC_RELEASE);
    }
}

#if defined(__hexagon__) && (__HVX_ARCH__ < 75)
static uint8_t g_qurt_worker_stacks[MAX_WORKERS][32768] __attribute__((aligned(64)));

static void persistent_hvx_worker_qurt(void *arg) {
    (void)persistent_hvx_worker(arg);
    __atomic_fetch_add(&g_ctx.workers_exited, 1u, __ATOMIC_RELEASE);
    if (qurt_thread_exit) qurt_thread_exit(0);
}
#endif

static inline void dispatch_current_job(void) {
    __atomic_store_n(&g_ctx.done_count, 0u, __ATOMIC_RELEASE);
    thread_handoff_sync();
    __atomic_fetch_add(&g_ctx.job_epoch, 1u, __ATOMIC_SEQ_CST);
#if __HVX_ARCH__ < 75
    if (qurt_futex_wake && __atomic_load_n(&g_ctx.workers_sleeping, __ATOMIC_SEQ_CST) != 0u) {
        (void)qurt_futex_wake((void *)&g_ctx.job_epoch, (int)MAX_WORKERS);
    }
#endif
    run_worker_job(0);
    thread_handoff_sync();
    __atomic_fetch_add(&g_ctx.done_count, 1u, __ATOMIC_RELEASE);
    while (__atomic_load_n(&g_ctx.done_count, __ATOMIC_ACQUIRE) < g_ctx.n_threads) {
        __asm__ volatile("pause(#16)");
    }
    thread_handoff_sync();
}
#else
#ifdef AEGON_HMX_HOST_SIM
static void *hmx_sim_worker_trampoline(void *arg) {
    uint32_t tid = (uint32_t)(uintptr_t)arg;
    run_worker_job(tid);
    return NULL;
}
#endif

static inline void dispatch_current_job(void) {
#ifdef AEGON_HMX_HOST_SIM
    if ((g_ctx.job_kind == JOB_KIND_HMX_Q4_GEMM_B
         || g_ctx.job_kind == JOB_KIND_HMX_FUSED_GU_GEGLU
         || g_ctx.job_kind == JOB_KIND_HMX_FITQ_PACK_ACT
         || g_ctx.job_kind == JOB_KIND_FITQ_DENSE_GEMV
         || g_ctx.job_kind == JOB_KIND_FITQ_DENSE_FWHT_OUT
         || g_ctx.job_kind == JOB_KIND_FITQ_PREQUANT_B
         || g_ctx.job_kind == JOB_KIND_FITQ_EXPERTS_BATCH
         || g_ctx.job_kind == JOB_KIND_HMX_FITQ_MOE_PACK
         || g_ctx.job_kind == JOB_KIND_HMX_FITQ_MOE_EXPAND
         || g_ctx.job_kind == JOB_KIND_HMX_FITQ_MOE_UNPACK
         || g_ctx.job_kind == JOB_KIND_Q4P_SYNC_GROUPS)
        && g_ctx.n_threads > 1u) {
        pthread_t th[MAX_WORKERS];
        uint32_t nt = g_ctx.n_threads;
        if (nt > MAX_WORKERS) nt = MAX_WORKERS;
        for (uint32_t tid = 1u; tid < nt; tid++) {
            pthread_create(&th[tid], NULL, hmx_sim_worker_trampoline, (void *)(uintptr_t)tid);
        }
        run_worker_job(0u);
        for (uint32_t tid = 1u; tid < nt; tid++) {
            pthread_join(th[tid], NULL);
        }
        return;
    }
#endif
    for (uint32_t tid = 0u; tid < g_ctx.n_threads; tid++) {
        run_worker_job(tid);
    }
}
#endif

#define HVX_IDLE_TICKS 1920u
static uint64_t g_hvx_last_op_end;
__attribute__((noinline)) static int hvx_enter(void) {
#ifdef __hexagon__
    int locked = (qurt_hvx_lock && qurt_hvx_lock(1) == 0) ? 1 : 0;
    if (g_hvx_last_op_end == 0u || read_utimer() - g_hvx_last_op_end > HVX_IDLE_TICKS) {
        g_ctx.job_kind = JOB_KIND_HVX_SETTLE;
        dispatch_current_job();
    }
    return locked;
#else
    return 0;
#endif
}

static void hvx_leave(int locked) {
    hmx_release_op_lock();
#ifdef __hexagon__
    g_hvx_last_op_end = read_utimer();
    if (locked && qurt_hvx_unlock) qurt_hvx_unlock();
#else
    (void)locked;
    (void)g_hvx_last_op_end;
#endif
}

#define UDMA_MIN_GEMV_ELEMS (1536u * 1024u)
#define UDMA_MAX_GEMM_B 32u
static inline uint32_t udma_gemv_big_enough(uint32_t rows, uint32_t cols) {
    return (uint64_t)rows * (uint64_t)cols >= (uint64_t)UDMA_MIN_GEMV_ELEMS;
}

static inline uint32_t udma_runtime_ready(void) {
    return (__atomic_load_n(&g_udma_enable, __ATOMIC_ACQUIRE) != 0u)
        && (__atomic_load_n(&g_udma_ok, __ATOMIC_ACQUIRE) != 0u)
        && (__atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) == 0u)
        && (g_ctx.vtcm_bytes >= UDMA_VTCM_MIN_BYTES);
}
