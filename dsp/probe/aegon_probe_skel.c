#include <stdint.h>
#include <stddef.h>
#ifdef __hexagon__
#include <hexagon_types.h>
#include <hexagon_protos.h>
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
_Static_assert(sizeof(remote_buf) == 8u, "Hexagon ILP32 remote_buf ABI must be 8 bytes");
_Static_assert(__builtin_offsetof(remote_buf, nLen) == 4u, "Hexagon ILP32 remote_buf.nLen offset mismatch");
_Static_assert(sizeof(remote_arg) == 8u, "Hexagon ILP32 remote_arg ABI must be 8 bytes");

#define REMOTE_SCALARS_METHOD(sc)   (((sc) >> 24) & 0x1fu)
#define REMOTE_SCALARS_INBUFS(sc)   (((sc) >> 16) & 0xffu)
#define REMOTE_SCALARS_OUTBUFS(sc)  (((sc) >> 8)  & 0xffu)

__attribute__((weak)) extern int qurt_hvx_lock(int mode);
__attribute__((weak)) extern int qurt_hvx_unlock(void);
__attribute__((weak)) extern int qurt_hvx_get_mode(void);
__attribute__((weak)) extern uint64_t qurt_sysclock_get_hw_ticks(void);
__attribute__((weak)) extern int qurt_mem_pool_attach(const char *name, uint32_t *pool);
__attribute__((weak)) extern int qurt_mem_region_create(uint32_t *region, uint32_t size, uint32_t pool, void *attr);
__attribute__((weak)) extern int qurt_mem_region_delete(uint32_t region);
__attribute__((weak)) extern int qurt_mem_region_query(uint32_t *region, uint32_t vaddr, uint32_t paddr);
__attribute__((weak)) extern int qurt_thread_create(void *tid, void *attr, void (*entry)(void *), void *arg);
__attribute__((weak)) extern int qurt_thread_attr_get(unsigned int tid, void *attr);
__attribute__((weak)) extern void qurt_thread_attr_init(void *attr);
__attribute__((weak)) extern void qurt_thread_attr_set_name(void *attr, char *name);
__attribute__((weak)) extern void qurt_thread_attr_set_stack_addr(void *attr, void *addr);
__attribute__((weak)) extern void qurt_thread_attr_set_stack_size(void *attr, unsigned int size);
__attribute__((weak)) extern void qurt_thread_attr_set_priority(void *attr, unsigned short prio);
__attribute__((weak)) extern int qurt_thread_join(unsigned int tid, int *status);
__attribute__((weak)) extern void qurt_thread_exit(int status);
__attribute__((weak)) extern unsigned int qurt_thread_get_id(void);
__attribute__((weak)) extern int qurt_thread_get_priority(unsigned int tid);
__attribute__((weak)) extern int pthread_create(void *tid, const void *attr, void *(*entry)(void *), void *arg);
__attribute__((weak)) extern int pthread_join(uint32_t tid, void **retval);
__attribute__((weak)) extern int pthread_attr_init(void *attr);
__attribute__((weak)) extern int pthread_attr_setstacksize(void *attr, size_t stacksize);
__attribute__((weak)) extern int pthread_attr_destroy(void *attr);

typedef struct {
    uint64_t opaque[32];
} compute_res_attr_buf_t;
_Static_assert(sizeof(compute_res_attr_buf_t) == 256u && sizeof(compute_res_attr_buf_t) >= 160u, "compute_res_attr_buf_t must cover opaque 160B+ HAP attr struct");

__attribute__((weak)) extern int HAP_compute_res_attr_init(void *attr);
__attribute__((weak)) extern int HAP_compute_res_attr_set_serialize(void *attr, uint8_t serialize);
__attribute__((weak)) extern int HAP_compute_res_attr_set_vtcm_param(void *attr, uint32_t vtcm_size, uint8_t single_page);
__attribute__((weak)) extern int HAP_compute_res_attr_set_vtcm_param_v2(void *attr, uint32_t vtcm_size, uint32_t min_size, uint8_t single_page);
__attribute__((weak)) extern void *HAP_compute_res_attr_get_vtcm_ptr(void *attr);
__attribute__((weak)) extern int HAP_compute_res_attr_get_vtcm_ptr_v2(void *attr, void **vtcm_ptr, uint32_t *vtcm_size);
__attribute__((weak)) extern unsigned int HAP_compute_res_acquire(void *attr, unsigned int timeout_us);
__attribute__((weak)) extern int HAP_compute_res_release(unsigned int ctx);
__attribute__((weak)) extern int HAP_compute_res_query_VTCM(unsigned int app_id, unsigned int *total_block_size, unsigned int *avail_block_size, unsigned int *page_config, unsigned int *avail_block_size_min);
__attribute__((weak)) extern int HAP_power_set(void *context, void *request);
__attribute__((weak)) extern int HAP_power_get(void *context, void *response);
__attribute__((weak)) extern int HAP_power_destroy(void *context);
__attribute__((weak)) extern void *HAP_request_VTCM(unsigned int size, unsigned int single_page_flag);
__attribute__((weak)) extern int HAP_release_VTCM(void *pVA);
__attribute__((weak)) extern int HAP_query_total_VTCM(unsigned int *page_size, unsigned int *page_count);
__attribute__((weak)) extern int HAP_query_avail_VTCM(unsigned int *avail_block_size, unsigned int *max_page_size, unsigned int *num_pages);

__attribute__((weak)) extern int qurt_hmx_lock(int mode);
__attribute__((weak)) extern int qurt_hmx_unlock(void);
__attribute__((weak)) extern int qurt_hmx_assign(unsigned int tid, unsigned int type);
__attribute__((weak)) extern int qurt_hmx_release(unsigned int tid, unsigned int type);
__attribute__((weak)) extern int qurt_hmx_get_mode(void);
__attribute__((weak)) extern int qurt_hmx_context_size(void);
__attribute__((weak)) extern int qurt_sysenv_get_hmx_info(void *info);
__attribute__((weak)) extern int HAP_compute_res_attr_set_hmx_param(void *attr, uint8_t enable);
__attribute__((weak)) extern int HAP_compute_res_hmx_lock(unsigned int ctx);
__attribute__((weak)) extern int HAP_compute_res_hmx_unlock(unsigned int ctx);
__attribute__((weak)) extern int HAP_compute_res_hmx_lock2(unsigned int ctx, unsigned int type);
__attribute__((weak)) extern int HAP_compute_res_hmx_unlock2(unsigned int ctx, unsigned int type);
__attribute__((weak)) extern void *dlsym(void *handle, const char *symbol);
__attribute__((weak)) extern int w_cr_attr_init(void *attr) __asm__("compute_resource_attr_init");
__attribute__((weak)) extern int w_cr_attr_init_v2(void *attr, unsigned sz, unsigned ver) __asm__("compute_resource_attr_init_v2");
__attribute__((weak)) extern int w_cr_attr_set_hmx_param(void *attr, uint8_t enable) __asm__("compute_resource_attr_set_hmx_param");
__attribute__((weak)) extern unsigned w_cr_acquire(void *attr, unsigned timeout_us) __asm__("compute_resource_acquire");
__attribute__((weak)) extern int w_cr_release(unsigned ctx) __asm__("compute_resource_release");
__attribute__((weak)) extern int w_cr_hmx_lock(unsigned ctx) __asm__("compute_resource_hmx_lock");
__attribute__((weak)) extern int w_cr_hmx_unlock(unsigned ctx) __asm__("compute_resource_hmx_unlock");

static inline uint64_t read_upcycle(void) {
    uint64_t val;
    __asm__ volatile("%0 = upcycle" : "=r"(val));
    return val;
}

static inline uint64_t read_utimer(void) {
    uint64_t val;
    __asm__ volatile("%0 = utimer" : "=r"(val));
    return val;
}

enum {
    SYM_QURT_HVX_LOCK            = 1u << 0,
    SYM_QURT_HVX_UNLOCK          = 1u << 1,
    SYM_QURT_HVX_GET_MODE        = 1u << 2,
    SYM_QURT_SYSCLOCK_TICKS      = 1u << 3,
    SYM_QURT_MEM_POOL_ATTACH     = 1u << 4,
    SYM_QURT_MEM_REGION_CREATE   = 1u << 5,
    SYM_QURT_THREAD_CREATE       = 1u << 6,
    SYM_HAP_RES_INIT             = 1u << 7,
    SYM_HAP_RES_SET_VTCM         = 1u << 8,
    SYM_HAP_RES_SET_VTCM_V2      = 1u << 9,
    SYM_HAP_RES_GET_VTCM         = 1u << 10,
    SYM_HAP_RES_GET_VTCM_V2      = 1u << 11,
    SYM_HAP_RES_ACQUIRE          = 1u << 12,
    SYM_HAP_RES_RELEASE          = 1u << 13,
    SYM_HAP_RES_QUERY_VTCM       = 1u << 14,
    SYM_HAP_POWER_SET            = 1u << 15,
    SYM_HAP_POWER_GET            = 1u << 16,
    SYM_HAP_REQUEST_VTCM         = 1u << 17,
    SYM_HAP_RELEASE_VTCM         = 1u << 18,
    SYM_HAP_QUERY_TOTAL_VTCM     = 1u << 19,
    SYM_HAP_QUERY_AVAIL_VTCM     = 1u << 20,
};

#ifndef __hexagon__
typedef int32_t HVX_Vector __attribute__((__vector_size__(128))) __attribute__((aligned(128)));
#endif

static int op_ping(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (n_in < 1 || n_out < 1) return -1;
    if (pra[0].buf.nLen < 4 || pra[n_in].buf.nLen < 32) return -2;

    uint32_t magic = *(const uint32_t *)pra[0].buf.pv;
    uint64_t *out = (uint64_t *)pra[n_in].buf.pv;

    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    volatile uint32_t acc = magic;
    for (uint32_t i = 0; i < 1000; i++) {
        acc = (acc * 1664525u) + 1013904223u;
    }
    uint64_t c1 = read_upcycle();

    out[0] = ((uint64_t)(magic ^ 0xAE601234u)) | ((uint64_t)acc << 32);
    out[1] = c0;
    out[2] = t0;
    out[3] = c1 - c0;
    return 0;
}

static int op_probe_syms(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (n_out < 1 || pra[n_in].buf.nLen < 32) return -2;
    uint32_t *out = (uint32_t *)pra[n_in].buf.pv;
    for (int i = 0; i < 8; i++) out[i] = 0;

    uint32_t mask = 0;
    if (qurt_hvx_lock) mask |= SYM_QURT_HVX_LOCK;
    if (qurt_hvx_unlock) mask |= SYM_QURT_HVX_UNLOCK;
    if (qurt_hvx_get_mode) mask |= SYM_QURT_HVX_GET_MODE;
    if (qurt_sysclock_get_hw_ticks) mask |= SYM_QURT_SYSCLOCK_TICKS;
    if (qurt_mem_pool_attach) mask |= SYM_QURT_MEM_POOL_ATTACH;
    if (qurt_mem_region_create) mask |= SYM_QURT_MEM_REGION_CREATE;
    if (qurt_thread_create) mask |= SYM_QURT_THREAD_CREATE;
    if (HAP_compute_res_attr_init) mask |= SYM_HAP_RES_INIT;
    if (HAP_compute_res_attr_set_vtcm_param) mask |= SYM_HAP_RES_SET_VTCM;
    if (HAP_compute_res_attr_set_vtcm_param_v2) mask |= SYM_HAP_RES_SET_VTCM_V2;
    if (HAP_compute_res_attr_get_vtcm_ptr) mask |= SYM_HAP_RES_GET_VTCM;
    if (HAP_compute_res_attr_get_vtcm_ptr_v2) mask |= SYM_HAP_RES_GET_VTCM_V2;
    if (HAP_compute_res_acquire) mask |= SYM_HAP_RES_ACQUIRE;
    if (HAP_compute_res_release) mask |= SYM_HAP_RES_RELEASE;
    if (HAP_compute_res_query_VTCM) mask |= SYM_HAP_RES_QUERY_VTCM;
    if (HAP_power_set) mask |= SYM_HAP_POWER_SET;
    if (HAP_power_get) mask |= SYM_HAP_POWER_GET;
    if (HAP_request_VTCM) mask |= SYM_HAP_REQUEST_VTCM;
    if (HAP_release_VTCM) mask |= SYM_HAP_RELEASE_VTCM;
    if (HAP_query_total_VTCM) mask |= SYM_HAP_QUERY_TOTAL_VTCM;
    if (HAP_query_avail_VTCM) mask |= SYM_HAP_QUERY_AVAIL_VTCM;

    out[0] = mask;
    if (qurt_hvx_get_mode) {
        out[1] = (uint32_t)qurt_hvx_get_mode();
    }
    if (HAP_query_total_VTCM) {
        unsigned int psz = 0, pcnt = 0;
        int rc = HAP_query_total_VTCM(&psz, &pcnt);
        out[2] = psz;
        out[3] = pcnt;
        out[7] = (uint32_t)rc;
    }
    if (HAP_query_avail_VTCM) {
        unsigned int avail = 0, max_p = 0, np = 0;
        int rc = HAP_query_avail_VTCM(&avail, &max_p, &np);
        out[4] = avail;
        out[5] = max_p;
        out[6] = np;
        if (rc != 0) out[7] = (uint32_t)rc;
    }
    return 0;
}

static int op_hvx_dot4(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (n_in < 2 || n_out < 2) return -1;
    uint32_t n = pra[0].buf.nLen;
    if (n == 0 || (n & 127u) != 0 || pra[1].buf.nLen < n || pra[n_in].buf.nLen < n) {
        return -2;
    }
    if (pra[n_in + 1].buf.nLen < 32) return -3;

    const uint8_t *a = (const uint8_t *)pra[0].buf.pv;
    const int8_t *b = (const int8_t *)pra[1].buf.pv;
    int32_t *c = (int32_t *)pra[n_in].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 1].buf.pv;

    int lock_rc = 0;
    int locked = 0;
    if (qurt_hvx_lock) {
        lock_rc = qurt_hvx_lock(1);
        if (lock_rc == 0) locked = 1;
    }

    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();

    uint32_t n_vecs = n / 128u;
    for (uint32_t i = 0; i < n_vecs; i++) {
        HVX_Vector va = *(const HVX_Vector *)(a + i * 128u);
        HVX_Vector vb = *(const HVX_Vector *)(b + i * 128u);
        HVX_Vector vc = __builtin_HEXAGON_V6_vrmpybusv_128B(va, vb);
        *(HVX_Vector *)(c + i * 32u) = vc;
    }

    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();

    uint32_t mode_after = qurt_hvx_get_mode ? (uint32_t)qurt_hvx_get_mode() : 0xFFFFFFFFu;
    if (locked && qurt_hvx_unlock) {
        qurt_hvx_unlock();
    }

    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = (uint64_t)(int64_t)lock_rc;
    stats[3] = (uint64_t)mode_after;
    return 0;
}

static int op_vtcm_bench(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (n_in < 1 || n_out < 1) return -1;
    if (pra[0].buf.nLen < 8 || pra[n_in].buf.nLen < 64) return -2;

    const uint32_t *params = (const uint32_t *)pra[0].buf.pv;
    uint32_t req_bytes = params[0];
    uint32_t iters = params[1];
    if (iters == 0) iters = 1;

    uint64_t *out = (uint64_t *)pra[n_in].buf.pv;
    for (int i = 0; i < 8; i++) out[i] = 0;

    void *vtcm = NULL;
    uint32_t got_bytes = 0;
    unsigned int res_ctx = 0;
    int used_hap_res = 0;

    if (HAP_compute_res_attr_init && HAP_compute_res_acquire && HAP_compute_res_release &&
        (HAP_compute_res_attr_set_vtcm_param_v2 || HAP_compute_res_attr_set_vtcm_param)) {
        compute_res_attr_buf_t attr;
        for (int i = 0; i < 32; i++) attr.opaque[i] = 0;
        int rc = HAP_compute_res_attr_init(&attr);
        if (rc == 0) {
            if (HAP_compute_res_attr_set_serialize) {
                HAP_compute_res_attr_set_serialize(&attr, 1);
            }
            if (HAP_compute_res_attr_set_vtcm_param_v2) {
                rc = HAP_compute_res_attr_set_vtcm_param_v2(&attr, req_bytes, 256u * 1024u, 0);
            } else {
                rc = HAP_compute_res_attr_set_vtcm_param(&attr, req_bytes, 0);
            }
            if (rc == 0) {
                res_ctx = HAP_compute_res_acquire(&attr, 100000u);
                if (res_ctx != 0) {
                    used_hap_res = 1;
                    if (HAP_compute_res_attr_get_vtcm_ptr_v2) {
                        HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &vtcm, &got_bytes);
                    } else if (HAP_compute_res_attr_get_vtcm_ptr) {
                        vtcm = HAP_compute_res_attr_get_vtcm_ptr(&attr);
                        got_bytes = req_bytes;
                    }
                }
            }
        }
    }

    if (!vtcm && HAP_request_VTCM && HAP_release_VTCM) {
        vtcm = HAP_request_VTCM(req_bytes, 0);
        if (vtcm) got_bytes = req_bytes;
    }

    if (!vtcm || got_bytes < 4096) {
        out[0] = 1;
        out[1] = got_bytes;
        out[2] = (uint64_t)(uintptr_t)vtcm;
        if (used_hap_res && res_ctx) HAP_compute_res_release(res_ctx);
        return 0;
    }

    int locked = 0;
    if (qurt_hvx_lock) {
        if (qurt_hvx_lock(1) == 0) locked = 1;
    }

    uint32_t n_vecs = got_bytes / 128u;
    HVX_Vector *vptr = (HVX_Vector *)vtcm;
    HVX_Vector pat_a = __builtin_HEXAGON_V6_lvsplatw_128B(0x01020304);
    HVX_Vector pat_b = __builtin_HEXAGON_V6_lvsplatw_128B(0x05060708);
    for (uint32_t i = 0; i < n_vecs; i++) {
        vptr[i] = (i & 1u) ? pat_b : pat_a;
    }

    HVX_Vector acc0 = __builtin_HEXAGON_V6_vd0_128B();
    HVX_Vector acc1 = __builtin_HEXAGON_V6_vd0_128B();
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    for (uint32_t it = 0; it < iters; it++) {
        for (uint32_t i = 0; i + 1 < n_vecs; i += 2) {
            acc0 = __builtin_HEXAGON_V6_vaddw_128B(acc0, vptr[i]);
            acc1 = __builtin_HEXAGON_V6_vaddw_128B(acc1, vptr[i + 1]);
        }
    }
    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    HVX_Vector acc = __builtin_HEXAGON_V6_vaddw_128B(acc0, acc1);

    uint32_t mac_vecs = n_vecs > 512u ? 512u : n_vecs;
    HVX_Vector m0 = __builtin_HEXAGON_V6_vd0_128B();
    HVX_Vector m1 = __builtin_HEXAGON_V6_vd0_128B();
    HVX_Vector m2 = __builtin_HEXAGON_V6_vd0_128B();
    HVX_Vector m3 = __builtin_HEXAGON_V6_vd0_128B();
    HVX_Vector act = pat_a;
    uint64_t mc0 = read_upcycle();
    uint64_t mt0 = read_utimer();
    for (uint32_t it = 0; it < iters * 4u; it++) {
        for (uint32_t i = 0; i + 3 < mac_vecs; i += 4) {
            m0 = __builtin_HEXAGON_V6_vrmpybusv_acc_128B(m0, vptr[i], act);
            m1 = __builtin_HEXAGON_V6_vrmpybusv_acc_128B(m1, vptr[i + 1], act);
            m2 = __builtin_HEXAGON_V6_vrmpybusv_acc_128B(m2, vptr[i + 2], act);
            m3 = __builtin_HEXAGON_V6_vrmpybusv_acc_128B(m3, vptr[i + 3], act);
        }
    }
    uint64_t mt1 = read_utimer();
    uint64_t mc1 = read_upcycle();

    HVX_Vector msum = __builtin_HEXAGON_V6_vaddw_128B(
        __builtin_HEXAGON_V6_vaddw_128B(m0, m1),
        __builtin_HEXAGON_V6_vaddw_128B(m2, m3));
    HVX_Vector final_v = __builtin_HEXAGON_V6_vaddw_128B(acc, msum);

    vptr[0] = final_v;
    const uint32_t *chk_ptr = (const uint32_t *)vtcm;
    uint64_t checksum = 0;
    for (int i = 0; i < 32; i++) {
        checksum += chk_ptr[i];
    }

    if (locked && qurt_hvx_unlock) {
        qurt_hvx_unlock();
    }
    if (used_hap_res) {
        HAP_compute_res_release(res_ctx);
    } else if (HAP_release_VTCM) {
        HAP_release_VTCM(vtcm);
    }

    out[0] = 0;
    out[1] = got_bytes;
    out[2] = (uint64_t)(uintptr_t)vtcm;
    out[3] = checksum;
    out[4] = c1 - c0;
    out[5] = t1 - t0;
    out[6] = mc1 - mc0;
    out[7] = mt1 - mt0;
    return 0;
}

static int op_ddr_bw(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (n_in < 2 || n_out < 1) return -1;
    uint32_t n = pra[0].buf.nLen;
    if (n < 256 || (n & 255u) != 0 || pra[1].buf.nLen < 4 || pra[n_in].buf.nLen < 32) return -2;

    const HVX_Vector *vptr = (const HVX_Vector *)pra[0].buf.pv;
    uint32_t iters = *(const uint32_t *)pra[1].buf.pv;
    if (iters == 0) iters = 1;
    uint64_t *out = (uint64_t *)pra[n_in].buf.pv;

    int locked = 0;
    if (qurt_hvx_lock) {
        if (qurt_hvx_lock(1) == 0) locked = 1;
    }

    uint32_t n_vecs = n / 128u;
    HVX_Vector acc0 = __builtin_HEXAGON_V6_vd0_128B();
    HVX_Vector acc1 = __builtin_HEXAGON_V6_vd0_128B();

    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    for (uint32_t it = 0; it < iters; it++) {
        for (uint32_t i = 0; i + 1 < n_vecs; i += 2) {
            acc0 = __builtin_HEXAGON_V6_vaddw_128B(acc0, vptr[i]);
            acc1 = __builtin_HEXAGON_V6_vaddw_128B(acc1, vptr[i + 1]);
        }
    }
    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();

    HVX_Vector acc = __builtin_HEXAGON_V6_vaddw_128B(acc0, acc1);
    uint32_t tmp[32] __attribute__((aligned(128)));
    *(HVX_Vector *)tmp = acc;
    uint64_t chk = 0;
    for (int i = 0; i < 32; i++) chk += tmp[i];

    if (locked && qurt_hvx_unlock) {
        qurt_hvx_unlock();
    }

    out[0] = c1 - c0;
    out[1] = t1 - t0;
    out[2] = chk;
    out[3] = (uint64_t)n * (uint64_t)iters;
    return 0;
}

typedef struct {
    uint32_t tid_idx;
    uint32_t n_threads;
    uint32_t mode;
    uint32_t iters;
    const HVX_Vector *buf;
    uint32_t vec_start;
    uint32_t vec_count;
    volatile uint32_t *barrier_start;
    volatile uint32_t *barrier_done;
    uint64_t checksum;
    uint32_t lock_ok;
} hvx_worker_arg_t;

static inline void l2fetch_linear(const void *addr, uint32_t width_bytes) {
    (void)width_bytes;
    uint32_t cfg = (128u << 16) | (128u << 8) | 16u;
    __asm__ volatile("l2fetch(%0, %1)" : : "r"(addr), "r"(cfg));
}

static void *hvx_ceiling_worker(void *raw) {
    hvx_worker_arg_t *w = (hvx_worker_arg_t *)raw;

    int locked = 0;
    if (qurt_hvx_lock) {
        if (qurt_hvx_lock(1) == 0) {
            locked = 1;
            w->lock_ok = 1;
        }
    }

    __atomic_fetch_add(w->barrier_start, 1u, __ATOMIC_SEQ_CST);
    while (__atomic_load_n(w->barrier_start, __ATOMIC_ACQUIRE) < w->n_threads) {
        __asm__ volatile("pause(#16)");
    }

    const HVX_Vector *base = w->buf + w->vec_start;
    uint32_t cnt = w->vec_count;
    HVX_Vector acc0 = __builtin_HEXAGON_V6_vd0_128B();
    HVX_Vector acc1 = __builtin_HEXAGON_V6_vd0_128B();
    HVX_Vector acc2 = __builtin_HEXAGON_V6_vd0_128B();
    HVX_Vector acc3 = __builtin_HEXAGON_V6_vd0_128B();

    if (w->mode == 0 || w->mode == 2) {
        for (uint32_t it = 0; it < w->iters; it++) {
            for (uint32_t i = 0; i + 3 < cnt; i += 4) {
                acc0 = __builtin_HEXAGON_V6_vaddw_128B(acc0, base[i]);
                acc1 = __builtin_HEXAGON_V6_vaddw_128B(acc1, base[i + 1]);
                acc2 = __builtin_HEXAGON_V6_vaddw_128B(acc2, base[i + 2]);
                acc3 = __builtin_HEXAGON_V6_vaddw_128B(acc3, base[i + 3]);
            }
        }
    } else if (w->mode == 3) {
        for (uint32_t it = 0; it < w->iters; it++) {
            for (uint32_t i = 0; i + 15 < cnt; i += 16) {
                if (i + 80 < cnt) {
                    l2fetch_linear(&base[i + 64], 2048u);
                }
                for (uint32_t j = 0; j < 16; j += 4) {
                    acc0 = __builtin_HEXAGON_V6_vaddw_128B(acc0, base[i + j]);
                    acc1 = __builtin_HEXAGON_V6_vaddw_128B(acc1, base[i + j + 1]);
                    acc2 = __builtin_HEXAGON_V6_vaddw_128B(acc2, base[i + j + 2]);
                    acc3 = __builtin_HEXAGON_V6_vaddw_128B(acc3, base[i + j + 3]);
                }
            }
        }
    } else if (w->mode == 1) {
        uint32_t mac_cnt = cnt > 256u ? 256u : cnt;
        HVX_Vector act0 = __builtin_HEXAGON_V6_lvsplatw_128B(0x01020304);
        HVX_Vector act1 = __builtin_HEXAGON_V6_lvsplatw_128B(0x05060708);
        for (uint32_t it = 0; it < w->iters; it++) {
            for (uint32_t i = 0; i + 3 < mac_cnt; i += 4) {
                HVX_Vector v0 = base[i];
                HVX_Vector v1 = base[i + 1];
                HVX_Vector v2 = base[i + 2];
                HVX_Vector v3 = base[i + 3];
                acc0 = __builtin_HEXAGON_V6_vrmpybusv_acc_128B(acc0, v0, act0);
                acc1 = __builtin_HEXAGON_V6_vrmpybusv_acc_128B(acc1, v1, act1);
                acc2 = __builtin_HEXAGON_V6_vrmpybusv_acc_128B(acc2, v2, act0);
                acc3 = __builtin_HEXAGON_V6_vrmpybusv_acc_128B(acc3, v3, act1);
                acc0 = __builtin_HEXAGON_V6_vrmpybusv_acc_128B(acc0, v0, act1);
                acc1 = __builtin_HEXAGON_V6_vrmpybusv_acc_128B(acc1, v1, act0);
                acc2 = __builtin_HEXAGON_V6_vrmpybusv_acc_128B(acc2, v2, act1);
                acc3 = __builtin_HEXAGON_V6_vrmpybusv_acc_128B(acc3, v3, act0);
            }
        }
    }

    __atomic_fetch_add(w->barrier_done, 1u, __ATOMIC_SEQ_CST);

    HVX_Vector sum = __builtin_HEXAGON_V6_vaddw_128B(
        __builtin_HEXAGON_V6_vaddw_128B(acc0, acc1),
        __builtin_HEXAGON_V6_vaddw_128B(acc2, acc3));
    uint32_t tmp[32] __attribute__((aligned(128)));
    *(HVX_Vector *)tmp = sum;
    uint64_t chk = 0;
    for (int i = 0; i < 32; i++) chk += tmp[i];
    w->checksum = chk;

    if (locked && qurt_hvx_unlock) {
        qurt_hvx_unlock();
    }
    return NULL;
}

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
    uint32_t pad[7];
} qurt_thread_attr_compat_t;
_Static_assert(sizeof(qurt_thread_attr_compat_t) == 64u, "qurt_thread_attr_compat_t size");
_Static_assert(__builtin_offsetof(qurt_thread_attr_compat_t, priority) == 18u, "qurt priority offset");
_Static_assert(__builtin_offsetof(qurt_thread_attr_compat_t, stack_size) == 24u, "qurt stack_size offset");
_Static_assert(__builtin_offsetof(qurt_thread_attr_compat_t, stack_addr) == 28u, "qurt stack_addr offset");

static uint8_t g_probe_worker_stacks[4][32768] __attribute__((aligned(64)));

static void hvx_ceiling_qurt_entry(void *raw) {
    (void)hvx_ceiling_worker(raw);
    if (qurt_thread_exit) qurt_thread_exit(0);
}

static int probe_can_qurt_threads(void) {
    return qurt_thread_create && qurt_thread_join && qurt_thread_attr_get && qurt_thread_get_id;
}

static int probe_spawn_qurt(unsigned int *tid, uint32_t slot, void (*entry)(void *), void *arg) {
    qurt_thread_attr_compat_t attr;
    __builtin_memset(&attr, 0, sizeof(attr));
    unsigned int me = qurt_thread_get_id();
    if (qurt_thread_attr_get(me, (void *)&attr) != 0) return -1;
    uintptr_t sp_sample = (uintptr_t)&attr;
    uintptr_t cur_lo = (uintptr_t)attr.stack_addr;
    uintptr_t cur_sz = (uintptr_t)attr.stack_size;
    if (cur_sz < 1024u || sp_sample < cur_lo || sp_sample >= cur_lo + cur_sz) return -2;
    attr.name[0] = 'a';
    attr.name[1] = 'p';
    attr.name[2] = 'w';
    attr.name[3] = (char)('0' + (slot & 3u));
    attr.name[4] = '\0';
    attr.stack_addr = g_probe_worker_stacks[slot & 3u];
    attr.stack_size = sizeof(g_probe_worker_stacks[0]);
    attr.detachstate = 0u;
    return qurt_thread_create((void *)tid, (void *)&attr, entry, arg);
}

static int op_hvx_mt_ceiling(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (n_in < 2 || n_out < 1) return -1;
    if (pra[1].buf.nLen < 16 || pra[n_in].buf.nLen < 64) return -2;

    const uint32_t *params = (const uint32_t *)pra[1].buf.pv;
    uint32_t mode = params[0];
    uint32_t n_threads = params[1];
    uint32_t iters = params[2];
    uint32_t req_vtcm = params[3];
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 4) n_threads = 4;
    if (iters == 0) iters = 1;

    uint64_t *out = (uint64_t *)pra[n_in].buf.pv;
    for (int i = 0; i < 8; i++) out[i] = 0;
    int use_qurt = probe_can_qurt_threads();
    out[5] = use_qurt ? 2u : ((pthread_create && pthread_join) ? 1u : 0u);

    void *vtcm = NULL;
    const HVX_Vector *target_buf = (const HVX_Vector *)pra[0].buf.pv;
    uint32_t total_vecs = pra[0].buf.nLen / 128u;

    if (mode == 0 || mode == 1) {
        if (!HAP_request_VTCM || !HAP_release_VTCM) {
            out[0] = 1;
            return 0;
        }
        vtcm = HAP_request_VTCM(req_vtcm, 0);
        if (!vtcm) {
            out[0] = 2;
            return 0;
        }
        out[7] = req_vtcm;
        target_buf = (const HVX_Vector *)vtcm;
        total_vecs = req_vtcm / 128u;
        int locked = 0;
        if (qurt_hvx_lock && qurt_hvx_lock(1) == 0) locked = 1;
        HVX_Vector pat = __builtin_HEXAGON_V6_lvsplatw_128B(0x01020304);
        HVX_Vector *vp = (HVX_Vector *)vtcm;
        for (uint32_t i = 0; i < total_vecs; i++) vp[i] = pat;
        if (locked && qurt_hvx_unlock) qurt_hvx_unlock();
    }

    if (n_threads > 1 && !use_qurt && (!pthread_create || !pthread_join)) {
        if (vtcm) HAP_release_VTCM(vtcm);
        out[0] = 3;
        return 0;
    }

    hvx_worker_arg_t wargs[4];
    unsigned int tids[4] = {0, 0, 0, 0};
    volatile uint32_t barrier_start = 0;
    volatile uint32_t barrier_done = 0;

    uint32_t chunk = (total_vecs / n_threads) & ~15u;
    for (uint32_t t = 0; t < n_threads; t++) {
        wargs[t].tid_idx = t;
        wargs[t].n_threads = n_threads;
        wargs[t].mode = mode;
        wargs[t].iters = iters;
        wargs[t].buf = target_buf;
        wargs[t].vec_start = t * chunk;
        wargs[t].vec_count = chunk;
        wargs[t].barrier_start = &barrier_start;
        wargs[t].barrier_done = &barrier_done;
        wargs[t].checksum = 0;
        wargs[t].lock_ok = 0;
    }

    for (uint32_t t = 1; t < n_threads; t++) {
        int rc = use_qurt
            ? probe_spawn_qurt(&tids[t], t, hvx_ceiling_qurt_entry, &wargs[t])
            : pthread_create(&tids[t], NULL, hvx_ceiling_worker, &wargs[t]);
        if (rc != 0) {
            out[0] = 4;
            if (vtcm) HAP_release_VTCM(vtcm);
            return 0;
        }
    }

    while (__atomic_load_n(&barrier_start, __ATOMIC_ACQUIRE) < n_threads - 1) {
        __asm__ volatile("pause(#16)");
    }
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    hvx_ceiling_worker(&wargs[0]);
    while (__atomic_load_n(&barrier_done, __ATOMIC_ACQUIRE) < n_threads) {
        __asm__ volatile("pause(#16)");
    }
    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();

    for (uint32_t t = 1; t < n_threads; t++) {
        if (use_qurt) {
            int st = 0;
            qurt_thread_join(tids[t], &st);
        } else {
            pthread_join(tids[t], NULL);
        }
    }

    uint64_t chk = 0;
    uint64_t locks = 0;
    for (uint32_t t = 0; t < n_threads; t++) {
        chk ^= wargs[t].checksum;
        locks += wargs[t].lock_ok;
    }

    if (vtcm) HAP_release_VTCM(vtcm);

    uint64_t work_amount = 0;
    if (mode == 1) {
        uint32_t mac_cnt = (chunk > 256u ? 256u : chunk) & ~3u;
        work_amount = (uint64_t)n_threads * (uint64_t)iters * (uint64_t)mac_cnt * 256ull;
    } else {
        uint32_t vecs_done = (mode == 3) ? (chunk & ~15u) : (chunk & ~3u);
        work_amount = (uint64_t)n_threads * (uint64_t)iters * (uint64_t)vecs_done * 128ull;
    }

    out[0] = 0;
    out[1] = c1 - c0;
    out[2] = t1 - t0;
    out[3] = work_amount;
    out[4] = chk;
    out[6] = locks;
    return 0;
}

static int op_probe_hmx(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    (void)n_in;
    if (n_out < 1 || pra[n_in].buf.nLen < 64) return -2;
    uint32_t *out = (uint32_t *)pra[n_in].buf.pv;
    for (int i = 0; i < 16; i++) out[i] = 0xEEEEEEEEu;

    uint32_t wmask = 0;
    if (qurt_hmx_lock) wmask |= 1u << 0;
    if (qurt_hmx_unlock) wmask |= 1u << 1;
    if (qurt_hmx_assign) wmask |= 1u << 2;
    if (qurt_hmx_release) wmask |= 1u << 3;
    if (qurt_hmx_get_mode) wmask |= 1u << 4;
    if (qurt_hmx_context_size) wmask |= 1u << 5;
    if (qurt_sysenv_get_hmx_info) wmask |= 1u << 6;
    if (HAP_compute_res_attr_set_hmx_param) wmask |= 1u << 7;
    if (HAP_compute_res_hmx_lock) wmask |= 1u << 8;
    if (HAP_compute_res_hmx_unlock) wmask |= 1u << 9;
    if (HAP_compute_res_hmx_lock2) wmask |= 1u << 10;
    if (HAP_compute_res_hmx_unlock2) wmask |= 1u << 11;
    if (dlsym) wmask |= 1u << 12;
    out[0] = wmask;

    uint32_t dmask = 0;
    if (dlsym) {
        static const char *const k_names[12] = {
            "qurt_hmx_lock",
            "qurt_hmx_unlock",
            "qurt_hmx_assign",
            "qurt_hmx_release",
            "qurt_hmx_get_mode",
            "qurt_hmx_context_size",
            "qurt_sysenv_get_hmx_info",
            "HAP_compute_res_attr_set_hmx_param",
            "HAP_compute_res_hmx_lock",
            "HAP_compute_res_hmx_unlock",
            "HAP_compute_res_hmx_lock2",
            "HAP_compute_res_hmx_unlock2",
        };
        for (int i = 0; i < 12; i++) {
            if (dlsym((void *)0, k_names[i]) != 0) {
                dmask |= (1u << i);
            }
        }
    }
    out[1] = dmask;

    if (HAP_power_set) {
        uint64_t hmx_ctx[2] = {0xAE604D58ULL, 0ULL};
        struct { uint32_t type; uint32_t pad; uint32_t power_up; uint32_t pad2; } req_hmx = { 13u, 0u, 1u, 0u };
        int rc = HAP_power_set((void *)hmx_ctx, (void *)&req_hmx);
        out[2 + (13u - 8u)] = (uint32_t)rc;
        if (rc == 0) {
            req_hmx.power_up = 0u;
            (void)HAP_power_set((void *)hmx_ctx, (void *)&req_hmx);
        }
        if (HAP_power_destroy) {
            HAP_power_destroy((void *)hmx_ctx);
        }
    }

    if (qurt_hmx_get_mode) {
        out[13] = (uint32_t)qurt_hmx_get_mode();
    }

    if (pra[n_in].buf.nLen >= 128u) {
        for (int i = 16; i < 32; i++) out[i] = 0xEEEEEEEEu;
        uint32_t cr_mask = 0;
        int (*cr_attr_init)(void *) = w_cr_attr_init;
        int (*cr_attr_init_v2)(void *, unsigned, unsigned) = w_cr_attr_init_v2;
        int (*cr_set_hmx)(void *, uint8_t) = w_cr_attr_set_hmx_param;
        unsigned (*cr_acquire)(void *, unsigned) = w_cr_acquire;
        int (*cr_release)(unsigned) = w_cr_release;
        int (*cr_lock)(unsigned) = w_cr_hmx_lock;
        int (*cr_unlock)(unsigned) = w_cr_hmx_unlock;
        if (cr_attr_init) cr_mask |= 1u << 0;
        if (cr_attr_init_v2) cr_mask |= 1u << 1;
        if (cr_set_hmx) cr_mask |= 1u << 2;
        if (cr_acquire) cr_mask |= 1u << 3;
        if (cr_release) cr_mask |= 1u << 4;
        if (cr_lock) cr_mask |= 1u << 5;
        if (cr_unlock) cr_mask |= 1u << 6;
        if (dlsym) {
            static const char *const k_cr[7] = {
                "compute_resource_attr_init",
                "compute_resource_attr_init_v2",
                "compute_resource_attr_set_hmx_param",
                "compute_resource_acquire",
                "compute_resource_release",
                "compute_resource_hmx_lock",
                "compute_resource_hmx_unlock",
            };
            void *ptrs[7] = {0};
            for (int i = 0; i < 7; i++) {
                void *p = dlsym(NULL, k_cr[i]);
                ptrs[i] = p;
                if (p) cr_mask |= (1u << (i + 8));
            }
            if (!cr_attr_init)    cr_attr_init    = (int (*)(void *))ptrs[0];
            if (!cr_attr_init_v2) cr_attr_init_v2 = (int (*)(void *, unsigned, unsigned))ptrs[1];
            if (!cr_set_hmx)      cr_set_hmx      = (int (*)(void *, uint8_t))ptrs[2];
            if (!cr_acquire)      cr_acquire      = (unsigned (*)(void *, unsigned))ptrs[3];
            if (!cr_release)      cr_release      = (int (*)(unsigned))ptrs[4];
            if (!cr_lock)         cr_lock         = (int (*)(unsigned))ptrs[5];
            if (!cr_unlock)       cr_unlock       = (int (*)(unsigned))ptrs[6];
        }
        out[16] = cr_mask;

        if (HAP_power_set) {
            uint64_t pctx[2] = {0xAE604D59ULL, 0ULL};
            struct { uint32_t type; uint32_t pad; uint32_t power_up; uint32_t pad2; } req_hmx = { 13u, 0u, 1u, 0u };
            int prc = HAP_power_set((void *)pctx, (void *)&req_hmx);
            out[17] = (uint32_t)prc;
            if ((cr_attr_init || cr_attr_init_v2) && cr_set_hmx && cr_acquire && cr_release && cr_lock && cr_unlock) {
                compute_res_attr_buf_t attr;
                for (int i = 0; i < 32; i++) attr.opaque[i] = 0;
                int irc = cr_attr_init_v2 ? cr_attr_init_v2(&attr, sizeof(attr), 1u) : cr_attr_init(&attr);
                out[18] = (uint32_t)irc;
                if (irc == 0) {
                    int src = cr_set_hmx(&attr, 1u);
                    out[19] = (uint32_t)src;
                    if (src == 0) {
                        unsigned cid = cr_acquire(&attr, 100000u);
                        out[20] = cid;
                        if (cid != 0) {
                            int lrc = cr_lock(cid);
                            out[21] = (uint32_t)lrc;
                            if (lrc == 0) {
                                out[22] = (uint32_t)cr_unlock(cid);
                            }
                            out[23] = (uint32_t)cr_release(cid);
                        }
                    }
                }
            }
            if (prc == 0) {
                req_hmx.power_up = 0u;
                (void)HAP_power_set((void *)pctx, (void *)&req_hmx);
            }
            if (HAP_power_destroy) HAP_power_destroy((void *)pctx);
        }
    }
    return 0;
}

typedef struct __attribute__((aligned(16))) {
    void     *next;
    uint32_t  ctrl;
    void     *src;
    void     *dst;
} probe_udma_1d_t;

typedef struct __attribute__((aligned(32))) {
    void     *next;
    uint32_t  ctrl;
    void     *src;
    void     *dst;
    uint32_t  alloc_pad;
    uint16_t  roi_width;
    uint16_t  roi_height;
    uint16_t  src_stride;
    uint16_t  dst_stride;
    uint16_t  src_width_off;
    uint16_t  dst_width_off;
} probe_udma_2d_t;

static probe_udma_1d_t g_probe_udma_d1 __attribute__((aligned(64)));
static probe_udma_2d_t g_probe_udma_d2 __attribute__((aligned(64)));
static uint8_t g_probe_udma_src[8192] __attribute__((aligned(128)));

static void probe_dcache_clean(const void *addr, uint32_t len) {
    uintptr_t p = ((uintptr_t)addr) & ~(uintptr_t)31u;
    uintptr_t end = (uintptr_t)addr + (uintptr_t)len;
    while (p < end) {
        __asm__ volatile("dccleaninva(%0)" : : "r"(p) : "memory");
        p += 32u;
    }
    __asm__ volatile("syncht" ::: "memory");
}

static int op_probe_udma(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    (void)n_in;
    if (n_out < 1 || pra[n_in].buf.nLen < 64u) return -2;
    uint32_t *out = (uint32_t *)pra[n_in].buf.pv;
    for (int i = 0; i < 16; i++) out[i] = 0;

    if (!HAP_request_VTCM || !HAP_release_VTCM) {
        out[0] = 1u;
        return 0;
    }
    void *vtcm = HAP_request_VTCM(256u * 1024u, 0u);
    if (!vtcm) {
        out[0] = 2u;
        return 0;
    }

    for (uint32_t i = 0; i < 8192u; i++) {
        g_probe_udma_src[i] = (uint8_t)((i * 73u + 19u) & 0xffu);
    }
    probe_dcache_clean(g_probe_udma_src, 8192u);

    uint8_t *dst1 = (uint8_t *)vtcm;
    uint8_t *dst2 = (uint8_t *)vtcm + 8192u;
    for (uint32_t i = 0; i < 4096u; i++) dst1[i] = 0xAAu;
    for (uint32_t i = 0; i < 2048u; i++) dst2[i] = 0x55u;

    int locked = 0;
    if (qurt_hvx_lock && qurt_hvx_lock(1) == 0) locked = 1;

    g_probe_udma_d1.next = NULL;
    g_probe_udma_d1.ctrl = 4096u | (1u << 29);
    g_probe_udma_d1.src = g_probe_udma_src;
    g_probe_udma_d1.dst = dst1;
    probe_dcache_clean(&g_probe_udma_d1, sizeof(g_probe_udma_d1));

    uint64_t t0 = read_utimer();
    __asm__ volatile("" ::: "memory");
    Q6_dmstart_A(&g_probe_udma_d1);
    uint32_t dm1 = 0u;
    uint32_t to1 = 0u;
    for (uint32_t it = 0u; it < 10000000u; it++) {
        dm1 = (uint32_t)Q6_R_dmpoll();
        if ((dm1 & 3u) != (uint32_t)HEXAGON_UDMA_DM0_STATUS_RUN) break;
        if ((read_utimer() - t0) > 1920000ULL) { to1 = 1u; break; }
        __asm__ volatile("pause(#16)");
    }
    uint64_t t1 = read_utimer();
    uint32_t mm1 = 0u;
    for (uint32_t i = 0; i < 4096u; i++) {
        if (dst1[i] != g_probe_udma_src[i]) mm1++;
    }
    out[1] = dm1;
    out[2] = to1;
    out[3] = mm1;
    out[4] = (uint32_t)(t1 - t0);

    g_probe_udma_d2.next = NULL;
    g_probe_udma_d2.ctrl = (1u << 24) | (1u << 29);
    g_probe_udma_d2.src = g_probe_udma_src;
    g_probe_udma_d2.dst = dst2;
    g_probe_udma_d2.alloc_pad = 0u;
    g_probe_udma_d2.roi_width = 256u;
    g_probe_udma_d2.roi_height = 8u;
    g_probe_udma_d2.src_stride = 512u;
    g_probe_udma_d2.dst_stride = 256u;
    g_probe_udma_d2.src_width_off = 0u;
    g_probe_udma_d2.dst_width_off = 0u;
    probe_dcache_clean(&g_probe_udma_d2, sizeof(g_probe_udma_d2));

    uint64_t t2 = read_utimer();
    __asm__ volatile("" ::: "memory");
    Q6_dmstart_A(&g_probe_udma_d2);
    uint32_t dm2 = 0u;
    uint32_t to2 = 0u;
    for (uint32_t it = 0u; it < 10000000u; it++) {
        dm2 = (uint32_t)Q6_R_dmpoll();
        if ((dm2 & 3u) != (uint32_t)HEXAGON_UDMA_DM0_STATUS_RUN) break;
        if ((read_utimer() - t2) > 1920000ULL) { to2 = 1u; break; }
        __asm__ volatile("pause(#16)");
    }
    uint64_t t3 = read_utimer();
    uint32_t mm2 = 0u;
    for (uint32_t r = 0; r < 8u; r++) {
        for (uint32_t c = 0; c < 256u; c++) {
            if (dst2[r * 256u + c] != g_probe_udma_src[r * 512u + c]) mm2++;
        }
    }
    out[5] = dm2;
    out[6] = to2;
    out[7] = mm2;
    out[8] = (uint32_t)(t3 - t2);

    if (locked && qurt_hvx_unlock) qurt_hvx_unlock();
    HAP_release_VTCM(vtcm);
    return 0;
}

typedef struct {
    uint32_t idx;
    uint32_t hvx_ok;
    uint32_t chk;
    uint32_t tid_seen;
} probe_thr_arg_t;

static void probe_thr_work(probe_thr_arg_t *a) {
    a->tid_seen = qurt_thread_get_id ? qurt_thread_get_id() : (a->idx + 1u);
    int locked = 0;
    if (qurt_hvx_lock && qurt_hvx_lock(1) == 0) {
        locked = 1;
        a->hvx_ok = 1u;
    }
    HVX_Vector va = __builtin_HEXAGON_V6_lvsplatw_128B((int32_t)(a->idx + 1u));
    HVX_Vector vb = __builtin_HEXAGON_V6_lvsplatw_128B(0x100);
    HVX_Vector vc = __builtin_HEXAGON_V6_vaddw_128B(va, vb);
    uint32_t tmp[32] __attribute__((aligned(128)));
    *(HVX_Vector *)tmp = vc;
    a->chk = tmp[0] ^ tmp[31] ^ (a->idx + 1u);
    if (locked && qurt_hvx_unlock) qurt_hvx_unlock();
}

static void probe_thr_qurt_entry(void *raw) {
    probe_thr_work((probe_thr_arg_t *)raw);
    if (qurt_thread_exit) qurt_thread_exit(0);
}

static void *probe_thr_pthread_entry(void *raw) {
    probe_thr_work((probe_thr_arg_t *)raw);
    return NULL;
}

static int op_probe_threads(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (n_in < 1 || n_out < 1 || pra[0].buf.nLen < 4u || pra[n_in].buf.nLen < 64u) return -2;
    uint32_t mode = *(const uint32_t *)pra[0].buf.pv;
    uint32_t *out = (uint32_t *)pra[n_in].buf.pv;
    for (int i = 0; i < 16; i++) out[i] = 0;

    if (mode == 0u) {
        uint32_t m = 0u;
        if (qurt_thread_create) m |= 1u << 0;
        if (qurt_thread_join) m |= 1u << 1;
        if (qurt_thread_exit) m |= 1u << 2;
        if (qurt_thread_attr_init) m |= 1u << 3;
        if (qurt_thread_attr_set_name) m |= 1u << 4;
        if (qurt_thread_attr_set_stack_addr) m |= 1u << 5;
        if (qurt_thread_attr_set_stack_size) m |= 1u << 6;
        if (qurt_thread_attr_set_priority) m |= 1u << 7;
        if (qurt_thread_get_id) m |= 1u << 8;
        if (qurt_thread_get_priority) m |= 1u << 9;
        if (pthread_create) m |= 1u << 10;
        if (pthread_join) m |= 1u << 11;
        if (pthread_attr_init) m |= 1u << 12;
        if (pthread_attr_setstacksize) m |= 1u << 13;
        if (pthread_attr_destroy) m |= 1u << 14;
        if (qurt_thread_attr_get) m |= 1u << 15;
        out[0] = m;
        if (qurt_thread_get_id) {
            unsigned int me = qurt_thread_get_id();
            out[1] = me;
            if (qurt_thread_get_priority) out[2] = (uint32_t)qurt_thread_get_priority(me);
            if (qurt_thread_attr_get && pra[n_in].buf.nLen >= 128u) {
                uint32_t abuf[16];
                for (int i = 0; i < 16; i++) abuf[i] = 0xDEADBEEFu;
                out[3] = (uint32_t)qurt_thread_attr_get(me, (void *)abuf);
                out[4] = (uint32_t)(uintptr_t)&abuf[0];
                for (int i = 0; i < 16; i++) out[16 + i] = abuf[i];
            }
        }
        return 0;
    }

    probe_thr_arg_t args[3];
    for (uint32_t i = 0; i < 3u; i++) {
        args[i].idx = i;
        args[i].hvx_ok = 0u;
        args[i].chk = 0u;
        args[i].tid_seen = 0u;
    }

    if (mode == 1u) {
        if (!probe_can_qurt_threads()) {
            out[0] = 0xEEEE0001u;
            return 0;
        }
        unsigned int tids[3] = {0, 0, 0};
        uint32_t created = 0u;
        for (uint32_t i = 0; i < 3u; i++) {
            int rc = probe_spawn_qurt(&tids[i], i + 1u, probe_thr_qurt_entry, &args[i]);
            out[1 + i] = (uint32_t)rc;
            if (rc == 0) created++;
        }
        uint32_t joined = 0u;
        for (uint32_t i = 0; i < 3u; i++) {
            if (out[1 + i] == 0u) {
                int st = -1;
                int jrc = qurt_thread_join(tids[i], &st);
                out[4 + i] = (uint32_t)jrc;
                if (jrc == 0) joined++;
            }
        }
        out[0] = 0u;
        out[7] = created;
        out[8] = joined;
        out[9] = args[0].hvx_ok + args[1].hvx_ok + args[2].hvx_ok;
        out[10] = args[0].chk;
        out[11] = args[1].chk;
        out[12] = args[2].chk;
        out[13] = args[0].tid_seen;
        out[14] = args[1].tid_seen;
        out[15] = args[2].tid_seen;
        return 0;
    }

    if (mode == 2u) {
        if (!pthread_create || !pthread_join || !pthread_attr_init) {
            out[0] = 0xEEEE0002u;
            return 0;
        }
        uint64_t pattr[32];
        for (int i = 0; i < 32; i++) pattr[i] = 0;
        int arc = pthread_attr_init((void *)pattr);
        out[15] = (uint32_t)arc;
        if (arc == 0 && pthread_attr_setstacksize) {
            (void)pthread_attr_setstacksize((void *)pattr, 16384u);
        }
        uint32_t tids[3] = {0, 0, 0};
        uint32_t created = 0u;
        for (uint32_t i = 0; i < 3u; i++) {
            int rc = pthread_create(&tids[i], (const void *)pattr, probe_thr_pthread_entry, &args[i]);
            out[1 + i] = (uint32_t)rc;
            if (rc == 0) created++;
        }
        uint32_t joined = 0u;
        for (uint32_t i = 0; i < 3u; i++) {
            if (out[1 + i] == 0u) {
                int jrc = pthread_join(tids[i], NULL);
                out[4 + i] = (uint32_t)jrc;
                if (jrc == 0) joined++;
            }
        }
        if (pthread_attr_destroy) (void)pthread_attr_destroy((void *)pattr);
        out[0] = 0u;
        out[7] = created;
        out[8] = joined;
        out[9] = args[0].hvx_ok + args[1].hvx_ok + args[2].hvx_ok;
        out[10] = args[0].chk;
        out[11] = args[1].chk;
        out[12] = args[2].chk;
        return 0;
    }

    if (mode == 3u) {
        if (!pthread_create || !pthread_join) {
            out[0] = 0xEEEE0003u;
            return 0;
        }
        uint32_t tid = 0u;
        int rc = pthread_create(&tid, NULL, probe_thr_pthread_entry, &args[0]);
        out[1] = (uint32_t)rc;
        if (rc == 0) {
            out[4] = (uint32_t)pthread_join(tid, NULL);
            out[7] = 1u;
            out[8] = (out[4] == 0u) ? 1u : 0u;
        }
        out[9] = args[0].hvx_ok;
        out[10] = args[0].chk;
        return 0;
    }

    return -3;
}

__attribute__((visibility("default")))
int aegon_probe_skel_invoke(uint32_t sc, remote_arg *pra) {
    uint32_t method = REMOTE_SCALARS_METHOD(sc);
    uint32_t n_in = REMOTE_SCALARS_INBUFS(sc);
    uint32_t n_out = REMOTE_SCALARS_OUTBUFS(sc);

    switch (method) {
        case 0: return op_ping(pra, n_in, n_out);
        case 1: return op_probe_syms(pra, n_in, n_out);
        case 2: return op_hvx_dot4(pra, n_in, n_out);
        case 3: return op_vtcm_bench(pra, n_in, n_out);
        case 4: return op_ddr_bw(pra, n_in, n_out);
        default: return -99;
    }
}

__attribute__((visibility("default")))
int aegon_probe_skel_handle_invoke(uint64_t h, uint32_t sc, remote_arg *pra) {
    uint32_t method = REMOTE_SCALARS_METHOD(sc);
    uint32_t n_in = REMOTE_SCALARS_INBUFS(sc);
    uint32_t n_out = REMOTE_SCALARS_OUTBUFS(sc);

    if (h == 0 && method == 0) {
        pra[2].h64 = 0xAE600001ULL;
        return 0;
    }
    if (method == 1 && h == 0) {
        return 0;
    }
    switch (method) {
        case 2: return op_ping(pra, n_in, n_out);
        case 3: return op_probe_syms(pra, n_in, n_out);
        case 4: return op_hvx_dot4(pra, n_in, n_out);
        case 5: return op_vtcm_bench(pra, n_in, n_out);
        case 6: return op_ddr_bw(pra, n_in, n_out);
        case 7: return op_hvx_mt_ceiling(pra, n_in, n_out);
        case 8: return op_probe_hmx(pra, n_in, n_out);
        case 9: return op_probe_udma(pra, n_in, n_out);
        case 10: return op_probe_threads(pra, n_in, n_out);
        default: return -99;
    }
}
