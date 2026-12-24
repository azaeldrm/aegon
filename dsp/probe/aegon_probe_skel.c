// Zero-SDK bare-metal Hexagon v75 DSP probe skeleton.
// Compiled exclusively with upstream Apache-2.0 LLVM/Clang + ld.lld.

#include <stdint.h>
#include <stddef.h>

// FastRPC 32-bit DSP-side ABI (Hexagon is 32-bit ILP32)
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

// Weak runtime symbols provided by fastrpc_shell_unsigned_3 / QURT on device.
// Weak linkage ensures dlopen never fails even if an OS version omits a symbol.
__attribute__((weak)) extern int qurt_hvx_lock(int mode);
__attribute__((weak)) extern int qurt_hvx_unlock(void);
__attribute__((weak)) extern int qurt_hvx_get_mode(void);
__attribute__((weak)) extern uint64_t qurt_sysclock_get_hw_ticks(void);
__attribute__((weak)) extern int qurt_mem_pool_attach(const char *name, uint32_t *pool);
__attribute__((weak)) extern int qurt_mem_region_create(uint32_t *region, uint32_t size, uint32_t pool, void *attr);
__attribute__((weak)) extern int qurt_mem_region_delete(uint32_t region);
__attribute__((weak)) extern int qurt_mem_region_query(uint32_t *region, uint32_t vaddr, uint32_t paddr);
__attribute__((weak)) extern int qurt_thread_create(void *tid, void *attr, void (*entry)(void *), void *arg);
__attribute__((weak)) extern int pthread_create(void *tid, const void *attr, void *(*entry)(void *), void *arg);
__attribute__((weak)) extern int pthread_join(uint32_t tid, void **retval);

// HAP compute resource manager (VTCM + HMX + serialization)
// compute_res_attr_t is an opaque struct; 256 bytes is well above its actual size.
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

// Weak HMX runtime / QuRT symbols to probe inside fastrpc_shell_unsigned_3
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

// Symbol presence bitmask returned by method 1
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

typedef int32_t HVX_Vector __attribute__((__vector_size__(128))) __attribute__((aligned(128)));

// Method 0: Ping + cycle/timer check
// in[0]: uint32_t magic, out[0]: uint64_t[4] { magic^0xAE601234, upcycle0, utimer0, upcycle1-upcycle0 }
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

// Method 1: Probe available QURT/HAP symbols + query VTCM capacity
// out[0]: uint32_t[8] { sym_mask, hvx_mode, total_page_sz, total_page_cnt, avail_blk, max_page_sz, num_pages, query_rc }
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

// Method 2: HVX 128-byte vector compute verification (uint8 x int8 -> int32 vrmpybusv)
// in[0]: uint8_t[N] (N multiple of 128)
// in[1]: int8_t[N]
// out[0]: int32_t[N/4] (each lane = dot4 of 4 bytes)
// out[1]: uint64_t[4] { cycles, utimer_ticks, lock_rc, hvx_mode_after }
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
        // QURT_HVX_MODE_128B = 1
        lock_rc = qurt_hvx_lock(1);
        if (lock_rc == 0) locked = 1;
    }

    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();

    uint32_t n_vecs = n / 128u;
    for (uint32_t i = 0; i < n_vecs; i++) {
        HVX_Vector va = *(const HVX_Vector *)(a + i * 128u);
        HVX_Vector vb = *(const HVX_Vector *)(b + i * 128u);
        // V6_vrmpybusv_128B: unsigned byte * signed byte, 4-way dot product into 32-bit lanes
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

// Method 3: Acquire VTCM (requested bytes), verify HVX read/write/compute in VTCM, benchmark VTCM vs DDR
// in[0]: uint32_t[2] { requested_vtcm_bytes, iters }
// out[0]: uint64_t[8] {
//   [0] status (0 = ok),
//   [1] acquired_bytes,
//   [2] vtcm_ptr,
//   [3] checksum (verification),
//   [4] vtcm_read_cycles,
//   [5] vtcm_read_utimer_ticks,
//   [6] vtcm_mac_cycles (vrmpybusv_acc throughput),
//   [7] vtcm_mac_utimer_ticks
// }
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

    // Prefer HAP_compute_res_acquire (works cleanly on v68/v73/v75/v79+)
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

    // Fallback: HAP_request_VTCM
    if (!vtcm && HAP_request_VTCM && HAP_release_VTCM) {
        vtcm = HAP_request_VTCM(req_bytes, 0);
        if (vtcm) got_bytes = req_bytes;
    }

    if (!vtcm || got_bytes < 4096) {
        out[0] = 1; // VTCM acquisition failed
        out[1] = got_bytes;
        out[2] = (uint64_t)(uintptr_t)vtcm;
        if (used_hap_res && res_ctx) HAP_compute_res_release(res_ctx);
        return 0;
    }

    int locked = 0;
    if (qurt_hvx_lock) {
        if (qurt_hvx_lock(1) == 0) locked = 1;
    }

    // Initialize VTCM with known byte pattern using HVX stores
    uint32_t n_vecs = got_bytes / 128u;
    HVX_Vector *vptr = (HVX_Vector *)vtcm;
    HVX_Vector pat_a = __builtin_HEXAGON_V6_lvsplatw_128B(0x01020304);
    HVX_Vector pat_b = __builtin_HEXAGON_V6_lvsplatw_128B(0x05060708);
    for (uint32_t i = 0; i < n_vecs; i++) {
        vptr[i] = (i & 1u) ? pat_b : pat_a;
    }

    // 1. Streaming VTCM read bandwidth benchmark (HVX 128B loads + vaddw)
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

    // 2. Peak HVX INT8 MAC benchmark in VTCM (vrmpybusv_acc: 128 MACs per instruction!)
    // Use first 64 KB of VTCM to stay hot while loading weights + multiplying by activation vector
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

    // Store checksum vector back into VTCM[0] and reduce scalar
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

// Method 4: DDR streaming read bandwidth benchmark from Hexagon HVX (rpcmem buffer)
// in[0]: uint8_t[N] (rpcmem buffer, N multiple of 256)
// in[1]: uint32_t[1] { iters }
// out[0]: uint64_t[4] { cycles, utimer_ticks, checksum, bytes_read }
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

// ============================================================================
// Method 5 (handle method 7): Multi-threaded 4-HVX Ceiling Benchmark
// Spawns N (1..4) POSIX pthreads (each locking an HVX 128B context) and measures:
//   mode 0: VTCM streaming read BW (8 MB partitioned across N threads)
//   mode 1: VTCM INT8 vrmpybusv_acc peak GOPS (N concurrent HVX threads)
//   mode 2: LPDDR5X streaming read BW (32 MB rpcmem partitioned across N threads, no l2fetch)
//   mode 3: LPDDR5X streaming read BW (32 MB rpcmem partitioned across N threads, WITH l2fetch)
// in[0]: uint8_t[N] (rpcmem DDR buffer)
// in[1]: uint32_t[4] { mode, n_threads, iters, vtcm_bytes }
// out[0]: uint64_t[8] { status, cycles, utimer_ticks, total_bytes_or_macs, checksum, has_pthread, lock_ok_cnt, got_vtcm }
// ============================================================================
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
    // Hexagon ISA l2fetch(Rs, Rt): Rt = (stride << 16) | (width << 8) | height
    // width=128 bytes, stride=128 bytes, height=16 -> prefetches 2 KB linearly into L2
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

    // Spin barrier so all N HVX threads start simultaneously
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
        // Streaming read BW (VTCM or DDR, no explicit l2fetch)
        for (uint32_t it = 0; it < w->iters; it++) {
            for (uint32_t i = 0; i + 3 < cnt; i += 4) {
                acc0 = __builtin_HEXAGON_V6_vaddw_128B(acc0, base[i]);
                acc1 = __builtin_HEXAGON_V6_vaddw_128B(acc1, base[i + 1]);
                acc2 = __builtin_HEXAGON_V6_vaddw_128B(acc2, base[i + 2]);
                acc3 = __builtin_HEXAGON_V6_vaddw_128B(acc3, base[i + 3]);
            }
        }
    } else if (w->mode == 3) {
        // Streaming DDR read BW WITH explicit hardware l2fetch 8 KB ahead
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
        // Peak HVX INT8 vrmpybusv_acc in VTCM (pure register+VTCM load throughput)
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
    out[5] = (pthread_create && pthread_join) ? 1u : 0u;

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
        // Touch VTCM pages with pattern
        int locked = 0;
        if (qurt_hvx_lock && qurt_hvx_lock(1) == 0) locked = 1;
        HVX_Vector pat = __builtin_HEXAGON_V6_lvsplatw_128B(0x01020304);
        HVX_Vector *vp = (HVX_Vector *)vtcm;
        for (uint32_t i = 0; i < total_vecs; i++) vp[i] = pat;
        if (locked && qurt_hvx_unlock) qurt_hvx_unlock();
    }

    if (n_threads > 1 && (!pthread_create || !pthread_join)) {
        if (vtcm) HAP_release_VTCM(vtcm);
        out[0] = 3; // no pthread
        return 0;
    }

    hvx_worker_arg_t wargs[4];
    uint32_t tids[4] = {0, 0, 0, 0};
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
        if (pthread_create(&tids[t], NULL, hvx_ceiling_worker, &wargs[t]) != 0) {
            out[0] = 4;
            if (vtcm) HAP_release_VTCM(vtcm);
            return 0;
        }
    }

    // Wait for workers to reach barrier, then time from main thread (worker 0)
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
        pthread_join(tids[t], NULL);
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
        // 2 vrmpybusv_acc per vector * 128 MACs per vrmpybusv = 256 MACs/vec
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

// Method 6 (multi-domain 8): Probe HMX runtime symbols, HAP_power_set HMX power-on, and QuRT HMX lock
// out[0]: uint32_t[16]
//   [0]: hmx_sym_mask (weak linkage)
//   [1]: dlsym_mask (RTLD_DEFAULT lookup if dlsym present)
//   [2..10]: HAP_power_set(type=8..16, payload={1,0,...}) return codes (with power_down afterward if rc==0)
//   [11]: qurt_hmx_lock(0) rc (0xEEEEEEEE if absent)
//   [12]: qurt_hmx_unlock() rc (0xEEEEEEEE if absent)
//   [13]: qurt_hmx_get_mode() rc (0xEEEEEEEE if absent)
//   [14]: qurt_hmx_assign(0, 0) rc (0xEEEEEEEE if absent)
//   [15]: qurt_hmx_release(0, 0) rc (0xEEEEEEEE if absent)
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

    // Test HAP_power_set with candidate HMX request types (types 8..16, payload[0] = 1 = power_up)
    if (HAP_power_set) {
        static uint32_t hmx_ctx = 0xAE604D58u;
        for (uint32_t t = 8; t <= 16; t++) {
            uint64_t req[16];
            for (int i = 0; i < 16; i++) req[i] = 0;
            // HAP_power_request_t: uint32_t type at [0], union payload at byte offset 8 (or 4)
            uint32_t *r32 = (uint32_t *)req;
            r32[0] = t;
            r32[1] = 1; // in case 4-byte aligned union (boolean power_up = 1)
            r32[2] = 1; // in case 8-byte aligned union (boolean power_up = 1)
            int rc = HAP_power_set((void *)&hmx_ctx, (void *)req);
            out[2 + (t - 8)] = (uint32_t)rc;
            if (rc == 0) {
                // Power back down cleanly after probing!
                r32[1] = 0;
                r32[2] = 0;
                HAP_power_set((void *)&hmx_ctx, (void *)req);
            }
        }
        if (HAP_power_destroy) {
            HAP_power_destroy((void *)&hmx_ctx);
        }
    }

    if (qurt_hmx_get_mode) {
        out[13] = (uint32_t)qurt_hmx_get_mode();
    }
    if (qurt_hmx_lock) {
        int rc = qurt_hmx_lock(0);
        out[11] = (uint32_t)rc;
        if (rc == 0 && qurt_hmx_unlock) {
            out[12] = (uint32_t)qurt_hmx_unlock();
        }
    }
    if (qurt_hmx_assign) {
        int rc = qurt_hmx_assign(0, 0);
        out[14] = (uint32_t)rc;
        if (rc == 0 && qurt_hmx_release) {
            out[15] = (uint32_t)qurt_hmx_release(0, 0);
        }
    }
    return 0;
}

// FastRPC skeleton entry point (single-domain / legacy)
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

// FastRPC multi-domain handle skeleton entry point (_modver=1.0)
// Method 0: open (pra[0]=len, pra[1]=uri, pra[2].h64=out_handle)
// Method 1: close (pra[0].h64=handle)
// Methods 2..6: ping, probe_syms, hvx_dot4, vtcm_bench, ddr_bw
__attribute__((visibility("default")))
int aegon_probe_skel_handle_invoke(uint64_t h, uint32_t sc, remote_arg *pra) {
    uint32_t method = REMOTE_SCALARS_METHOD(sc);
    uint32_t n_in = REMOTE_SCALARS_INBUFS(sc);
    uint32_t n_out = REMOTE_SCALARS_OUTBUFS(sc);

    if (h == 0 && method == 0) {
        // open_mod_handle_open expects out handle in pra[2].h64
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
        default: return -99;
    }
}
