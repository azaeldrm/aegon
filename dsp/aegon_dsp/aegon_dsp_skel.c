#include <stdint.h>
#include <stddef.h>
#ifdef __hexagon__
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>
#else
#define AEGON_DSP_SKEL_HOST_EMU 1
#include <stdlib.h>
#include <math.h>
#ifdef AEGON_HMX_HOST_SIM
#include <pthread.h>
#include <sched.h>
#endif
#include "hvx_host_emu.h"
#endif

typedef struct {
    void *pv;
    uint32_t nLen;
} remote_buf;

typedef union {
    remote_buf buf;
    uint32_t h;
    uint64_t h64;
} remote_arg;
#ifdef __hexagon__
_Static_assert(sizeof(remote_buf) == 8u, "Hexagon ILP32 remote_buf ABI must be 8 bytes");
_Static_assert(__builtin_offsetof(remote_buf, nLen) == 4u, "Hexagon ILP32 remote_buf.nLen offset mismatch");
_Static_assert(sizeof(remote_arg) == 8u, "Hexagon ILP32 remote_arg ABI must be 8 bytes");
#endif

#define REMOTE_SCALARS_METHOD(sc)   (((sc) >> 24) & 0x1fu)
#define REMOTE_SCALARS_INBUFS(sc)   (((sc) >> 16) & 0xffu)
#define REMOTE_SCALARS_OUTBUFS(sc)  (((sc) >> 8)  & 0xffu)

#ifdef __hexagon__
typedef struct {
    char     name[16];
    uint8_t  tcb_partition;
    uint8_t  affinity;
    uint16_t priority;
    uint16_t asid_bus;
    uint16_t timetest_id;
    uint32_t stack_size;
    void    *stack_addr;
    uint32_t detachstate;
} aegon_qurt_thread_attr_t;
_Static_assert(sizeof(aegon_qurt_thread_attr_t) == 36u, "QuRT thread_attr size mismatch");
_Static_assert(__builtin_offsetof(aegon_qurt_thread_attr_t, stack_size) == 24u, "QuRT stack_size offset mismatch");
_Static_assert(__builtin_offsetof(aegon_qurt_thread_attr_t, stack_addr) == 28u, "QuRT stack_addr offset mismatch");
_Static_assert(__builtin_offsetof(aegon_qurt_thread_attr_t, detachstate) == 32u, "QuRT detachstate offset mismatch");
__attribute__((weak)) extern int qurt_hvx_lock(int mode);
__attribute__((weak)) extern int qurt_hvx_unlock(void);
__attribute__((weak)) extern int qurt_thread_create(
    uint32_t *thread_id, const aegon_qurt_thread_attr_t *attr, void (*entrypoint)(void *), void *arg
);
__attribute__((weak)) extern int qurt_thread_join(uint32_t thread_id, int *status);
__attribute__((weak)) extern void qurt_thread_exit(int status);
__attribute__((weak)) extern uint32_t qurt_thread_get_id(void);
__attribute__((weak)) extern int qurt_thread_attr_get(uint32_t thread_id, aegon_qurt_thread_attr_t *attr);
__attribute__((weak)) extern int qurt_futex_wait(void *lock, int val);
__attribute__((weak)) extern int qurt_futex_wake(void *lock, int n_to_wake);
__attribute__((weak)) extern int pthread_create(void *tid, const void *attr, void *(*entry)(void *), void *arg);
__attribute__((weak)) extern int pthread_join(uint32_t tid, void **retval);
__attribute__((weak)) extern void *HAP_request_VTCM(unsigned int size, unsigned int single_page_flag);
__attribute__((weak)) extern int HAP_release_VTCM(void *pVA);
__attribute__((weak)) extern int HAP_power_set(void *context, void *request);
__attribute__((weak)) extern int HAP_power_get(void *context, void *response);
__attribute__((weak)) extern int HAP_power_destroy(void *context);
__attribute__((weak)) extern float sqrtf(float x);
__attribute__((weak)) extern float expf(float x);
__attribute__((weak)) extern float logf(float x);
__attribute__((weak)) extern float tanhf(float x);
#else
static __attribute__((unused)) int (*const qurt_hvx_lock)(int) = NULL;
static __attribute__((unused)) int (*const qurt_hvx_unlock)(void) = NULL;
static __attribute__((unused)) void *(*const HAP_request_VTCM)(unsigned int, unsigned int) = NULL;
static __attribute__((unused)) int (*const HAP_release_VTCM)(void *) = NULL;
static __attribute__((unused)) int (*const HAP_power_set)(void *, void *) = NULL;
static __attribute__((unused)) int (*const HAP_power_destroy)(void *) = NULL;
#endif

#include "skel_math.inc"
#include "kv_q8_hvx.inc"

static inline float f16_bits_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h >> 15)) << 31;
    uint32_t exp = (uint32_t)((h >> 10) & 0x1fu);
    uint32_t mant = (uint32_t)(h & 0x3ffu);
    union { uint32_t u; float f; } out;
    if (exp == 0) {
        if (mant == 0) {
            out.u = sign;
        } else {
            int e = -14;
            while ((mant & 0x400u) == 0) { mant <<= 1; e--; }
            mant &= 0x3ffu;
            out.u = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out.u = sign | (0xffu << 23) | (mant << 13);
    } else {
        out.u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return out.f;
}

#include "hvx_udma.inc"
#define UDMA_DEFAULT_TILE_CAP 64u

#include "skel_layout.inc"
#include "skel_top2_mtp.inc"
#include "skel_context.inc"
#include "fwht_hvx.inc"
#include "skel_quant.inc"
#include "skel_norm.inc"
#include "q4_g32_hvx.inc"
#include "q4_stripe_hvx.inc"
#include "q8_g32_hvx.inc"
#include "skel_attention.inc"
#include "skel_recurrent.inc"
#include "skel_q4_jobs.inc"
#include "skel_q2_jobs.inc"
#include "skel_q4_gemv_vtcm.inc"
#include "skel_udma_probe.inc"
#include "q3_g32_hvx.inc"
#include "q3_stripe_hvx.inc"
#include "skel_q3_stripe_jobs.inc"
#include "q2_hvx.inc"
#include "skel_glu_batch.inc"
#include "skel_q2g64_experts.inc"
#include "q2_experts_hvx.inc"
#include "q3_experts_hvx.inc"
#include "q34_experts_hvx.inc"
#include "fitq_hvx.inc"
#include "skel_expert_jobs.inc"
#include "skel_q8_jobs.inc"
#include "dory2_hvx.inc"
#include "qwen4_trunk_fuse.inc"
#include "skel_workers.inc"
#include "hmx_f16.inc"
#include "hmx_attn.inc"

#ifndef __hexagon__
static uint32_t g_q4_host_barrier_count = 0u;
static inline void q4_host_dispatch_counted(void) {
    g_q4_host_barrier_count++;
    dispatch_current_job();
}
#define dispatch_current_job() q4_host_dispatch_counted()
#endif

#include "skel_dispatch.inc"
#include "skel_init.inc"
#include "skel_gemma4.inc"
#include "skel_qwen35.inc"
#include "skel_qwen4_moe.inc"
#include "skel_dispatch_batch.inc"
#include "qwen4_moe_async.inc"
#include "step_link.inc"
#include "skel_gemm_ops.inc"
#include "skel_qwen35_batch.inc"
#include "skel_gemma4_batch.inc"
#include "skel_dense_step.inc"
#include "skel_dory2.inc"
#include "skel_mtp.inc"
#include "dspark_hvx.inc"
#include "dflash_hvx.inc"

#include "skel_bench_ops.inc"
static int op_shutdown(void) {
    if (!g_ctx.initialized) return 0;
#ifdef __hexagon__
    __atomic_store_n(&g_ctx.stop_flag, 1u, __ATOMIC_SEQ_CST);
    thread_handoff_sync();
    __atomic_fetch_add(&g_ctx.job_epoch, 1u, __ATOMIC_SEQ_CST);
#if __HVX_ARCH__ < 75
    if (qurt_futex_wake) (void)qurt_futex_wake((void *)&g_ctx.job_epoch, (int)MAX_WORKERS);
#endif
    if (g_ctx.workers_use_qurt) {
        uint32_t expected = (g_ctx.n_threads > 1u) ? (g_ctx.n_threads - 1u) : 0u;
        uint64_t t_wait = read_utimer();
        while (__atomic_load_n(&g_ctx.workers_exited, __ATOMIC_ACQUIRE) < expected) {
            if (read_utimer() - t_wait > 19200000ULL) break;
            __asm__ volatile("pause(#32)");
        }
        for (uint32_t t = 1; t < g_ctx.n_threads; t++) {
            int st = 0;
            if (qurt_thread_join) (void)qurt_thread_join(g_ctx.worker_tids[t], &st);
        }
    } else {
        for (uint32_t t = 1; t < g_ctx.n_threads; t++) {
            if (pthread_join) pthread_join(g_ctx.worker_tids[t], NULL);
        }
    }
    hmx_close();
    if (g_ctx.vtcm_base && HAP_release_VTCM) {
        HAP_release_VTCM(g_ctx.vtcm_base);
    }
    if (HAP_power_set) {
        struct { uint32_t type; uint32_t _union_pad; uint32_t power_up; uint32_t _pad2; } req_hvx = { 2u, 0u, 0u, 0u };
        (void)HAP_power_set((void *)&g_ctx, &req_hvx);
    }
    if (HAP_power_destroy) {
        HAP_power_destroy((void *)&g_ctx);
    }
#else
    hmx_close();
    free(g_ctx.vtcm_base);
#endif
    g_ctx.vtcm_base = NULL;
    g_ctx.vtcm_bytes = 0u;
    g_ctx.f16_lut = NULL;
    g_ctx.xb_lohi_vtcm = NULL;
    g_ctx.udma_buf_vtcm = NULL;
    g_ctx.xb_q3_vtcm = NULL;
    g_ctx.xb_q2g64_vtcm = NULL;
    g_ctx.xb_lohi_st_vtcm = NULL;
    g_ctx.xb_q3_st_vtcm = NULL;
    g_hvx_last_op_end = 0u;
    g_ctx.workers_use_qurt = 0u;
    g_ctx.workers_exited = 0u;
    g_ctx.workers_sleeping = 0u;
    g_ctx.futex_disabled = 0u;
    g_ctx.initialized = 0;
    return 0;
}

__attribute__((visibility("default")))
int aegon_dsp_skel_handle_invoke(uint64_t h, uint32_t sc, remote_arg *pra) {
    uint32_t method = REMOTE_SCALARS_METHOD(sc);
    uint32_t n_in = REMOTE_SCALARS_INBUFS(sc);
    uint32_t n_out = REMOTE_SCALARS_OUTBUFS(sc);

    if (h == 0 && method == 0) {
        pra[2].h64 = 0xAE60D501ULL;
        return 0;
    }
    if (h == 0 && method == 1) {
        op_shutdown();
        return 0;
    }
    switch (method) {
        case 2: return op_init(pra, n_in, n_out);
        case 3: return op_q4_gemv(pra, n_in, n_out);
        case 4: return op_run_layer_slab(pra, n_in, n_out);
        case 5: return op_shutdown();
        case 6: return 0;
        case 7: return op_run_qwen35_slab(pra, n_in, n_out);
        case 8: return op_run_qwen4_layer_start(pra, n_in, n_out);
        case 9: return op_run_qwen4_moe_and_next(pra, n_in, n_out);
        case 10: return op_q4_gemm_batch(pra, n_in, n_out);
        case 11: return op_q2_g32_gemv(pra, n_in, n_out);
        case 12: return op_run_qwen35_slab_prefill(pra, n_in, n_out);
        case 13: return op_run_gemma4_slab_prefill(pra, n_in, n_out);
        case 14: return op_run_qwen4_moe_hits(pra, n_in, n_out);
        case 15: return op_run_qwen4_moe_finish(pra, n_in, n_out);
        case 16: return op_run_qwen4_prefill_step(pra, n_in, n_out);
        case 17: return op_attn_fp16_bench(pra, n_in, n_out);
        case 18: return op_qwen35_restore_deltanet_snap(pra, n_in, n_out);
        case 19: return op_q3_g32_bench(pra, n_in, n_out);
        case 20: return op_udma_probe(pra, n_in, n_out);
        case 21: return op_glu_bench(pra, n_in, n_out);
        case 22: return op_fwht_bench(pra, n_in, n_out);
        case 23: return op_q2_trunk_bench(pra, n_in, n_out);
        case 24: return op_q2_glu_bench(pra, n_in, n_out);
        case 25: return op_read_gemma4_mtp_kv(pra, n_in, n_out);
        case 26: return op_q2_experts_bench(pra, n_in, n_out);
        case 27: return op_step_link_serve(pra, n_in, n_out);
        case 28: return op_q4_short_bench(pra, n_in, n_out);
        case 29: return op_run_dense_step(pra, n_in, n_out);
        case 30: return op_q4_stripe_bench(pra, n_in, n_out);
        case 31:
            if (n_in >= 1u && pra[0].buf.nLen >= sizeof(uint32_t)
                && *(const uint32_t *)pra[0].buf.pv == DORY2_SUBOP_STEP) {
                return op_run_dory2_step(pra, n_in, n_out);
            }
            return op_mtp_dispatch(pra, n_in, n_out);
        default: return -99;
    }
}
