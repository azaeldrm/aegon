#ifndef AEGON_HVX_UDMA_INC
#define AEGON_HVX_UDMA_INC

#define UDMA_CTRL_LEN_MASK        0x00FFFFFFu
#define UDMA_CTRL_DESCTYPE_SHIFT  24u
#define UDMA_CTRL_DESCTYPE_MASK   (0x3u << 24)
#define UDMA_CTRL_DESCTYPE_1D     (0u << 24)
#define UDMA_CTRL_DESCTYPE_2D     (1u << 24)
#define UDMA_CTRL_DST_COMP        (1u << 26)
#define UDMA_CTRL_SRC_COMP        (1u << 27)
#define UDMA_CTRL_DST_BYPASS      (1u << 28)
#define UDMA_CTRL_SRC_BYPASS      (1u << 29)
#define UDMA_CTRL_ORDER           (1u << 30)
#define UDMA_CTRL_DSTATE_DONE     (1u << 31)

#define UDMA_DM0_STATUS_MASK      0x00000003u
#ifdef __hexagon__
#define UDMA_DM0_STATUS_IDLE      ((uint32_t)HEXAGON_UDMA_DM0_STATUS_IDLE)
#define UDMA_DM0_STATUS_RUN       ((uint32_t)HEXAGON_UDMA_DM0_STATUS_RUN)
#define UDMA_DM0_STATUS_ERROR     ((uint32_t)HEXAGON_UDMA_DM0_STATUS_ERROR)
#else
#define UDMA_DM0_STATUS_IDLE      0u
#define UDMA_DM0_STATUS_RUN       1u
#define UDMA_DM0_STATUS_ERROR     2u
#endif
#define UDMA_DM0_DESC_ADDR_MASK   0xFFFFFFF0u

#define UDMA_OK                   0
#define UDMA_ERR_DM              -1
#define UDMA_ERR_TIMEOUT         -2

#define UDMA_STAT_FLAG_FALLBACK   (1u << 0)
#define UDMA_STAT_FLAG_TIMEOUT    (1u << 1)
#define UDMA_STAT_FLAG_DM_ERROR   (1u << 2)
#define UDMA_STAT_FLAG_USED       (1u << 3)

#define UDMA_INIT_OUT_ENABLED     (1u << 0)
#define UDMA_INIT_OUT_PROBE_OK    (1u << 1)
#define UDMA_INIT_OUT_TIMEOUT     (1u << 2)
#define UDMA_INIT_OUT_DM_ERR      (1u << 3)
#define UDMA_INIT_OUT_MISMATCH    (1u << 4)
#define UDMA_INIT_OUT_MODE_SHIFT  5u

#define UDMA_UTIMER_TICKS_PER_MS  19200ULL
#define UDMA_DEFAULT_TIMEOUT_MS   100u
#define UDMA_DEFAULT_TIMEOUT_TICKS (UDMA_DEFAULT_TIMEOUT_MS * UDMA_UTIMER_TICKS_PER_MS)
#define UDMA_MAX_POLL_ITERS       10000000u

#define UDMA_DESC_SLOTS_PER_THR   16u
#define UDMA_SLOT_BYTES           (128u * 1024u)
#define UDMA_THR_BUF_BYTES        (2u * UDMA_SLOT_BYTES)
#define UDMA_TOTAL_BUF_BYTES      (4u * UDMA_THR_BUF_BYTES)
#define UDMA_VTCM_MIN_BYTES       (2u * 1024u * 1024u)

typedef struct __attribute__((aligned(16))) {
    void     *next;
    uint32_t  ctrl;
    void     *src;
    void     *dst;
} udma_desc_1d_t;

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
} udma_desc_2d_t;

typedef union __attribute__((aligned(32))) {
    udma_desc_1d_t d1;
    udma_desc_2d_t d2;
} udma_desc_slot_t;

#ifdef __hexagon__
_Static_assert(sizeof(udma_desc_1d_t) == 16, "udma_desc_1d_t must be 16 bytes");
_Static_assert(_Alignof(udma_desc_1d_t) == 16, "udma_desc_1d_t must be 16-byte aligned");
_Static_assert(__builtin_offsetof(udma_desc_1d_t, next) == 0, "1D next offset");
_Static_assert(__builtin_offsetof(udma_desc_1d_t, ctrl) == 4, "1D ctrl offset");
_Static_assert(__builtin_offsetof(udma_desc_1d_t, src)  == 8, "1D src offset");
_Static_assert(__builtin_offsetof(udma_desc_1d_t, dst)  == 12, "1D dst offset");
_Static_assert(sizeof(udma_desc_1d_t) == sizeof(hexagon_udma_descriptor_type0_t),
               "udma_desc_1d_t must match LLVM hexagon_udma_descriptor_type0_t");

_Static_assert(sizeof(udma_desc_2d_t) == 32, "udma_desc_2d_t must be 32 bytes");
_Static_assert(_Alignof(udma_desc_2d_t) == 32, "udma_desc_2d_t must be 32-byte aligned");
_Static_assert(__builtin_offsetof(udma_desc_2d_t, next)          == 0,  "2D next offset");
_Static_assert(__builtin_offsetof(udma_desc_2d_t, ctrl)          == 4,  "2D ctrl offset");
_Static_assert(__builtin_offsetof(udma_desc_2d_t, src)           == 8,  "2D src offset");
_Static_assert(__builtin_offsetof(udma_desc_2d_t, dst)           == 12, "2D dst offset");
_Static_assert(__builtin_offsetof(udma_desc_2d_t, alloc_pad)     == 16, "2D alloc_pad offset");
_Static_assert(__builtin_offsetof(udma_desc_2d_t, roi_width)     == 20, "2D roi_width offset");
_Static_assert(__builtin_offsetof(udma_desc_2d_t, roi_height)    == 22, "2D roi_height offset");
_Static_assert(__builtin_offsetof(udma_desc_2d_t, src_stride)    == 24, "2D src_stride offset");
_Static_assert(__builtin_offsetof(udma_desc_2d_t, dst_stride)    == 26, "2D dst_stride offset");
_Static_assert(__builtin_offsetof(udma_desc_2d_t, src_width_off) == 28, "2D src_width_off offset");
_Static_assert(__builtin_offsetof(udma_desc_2d_t, dst_width_off) == 30, "2D dst_width_off offset");
_Static_assert(sizeof(udma_desc_2d_t) == sizeof(hexagon_udma_descriptor_type1_t),
               "udma_desc_2d_t must match LLVM hexagon_udma_descriptor_type1_t");

_Static_assert(sizeof(udma_desc_slot_t) == 32, "udma_desc_slot_t must be 32 bytes");
_Static_assert(_Alignof(udma_desc_slot_t) == 32, "udma_desc_slot_t must be 32-byte aligned");
#endif

static __attribute__((always_inline)) inline uint32_t udma_make_ctrl(
    uint32_t len, uint32_t desctype, uint32_t src_bypass, uint32_t dst_bypass, uint32_t order
) {
    return (len & UDMA_CTRL_LEN_MASK)
         | ((desctype & 0x3u) << UDMA_CTRL_DESCTYPE_SHIFT)
         | (dst_bypass ? UDMA_CTRL_DST_BYPASS : 0u)
         | (src_bypass ? UDMA_CTRL_SRC_BYPASS : 0u)
         | (order      ? UDMA_CTRL_ORDER      : 0u);
}

static __attribute__((always_inline)) inline uint32_t udma_mode_ctrl_flags(uint32_t udma_mode) {
    return (udma_mode == 1u) ? UDMA_CTRL_SRC_BYPASS : 0u;
}

static __attribute__((always_inline)) inline uint32_t udma_desc_is_done(const udma_desc_1d_t *d) {
    uint32_t c = __atomic_load_n(&d->ctrl, __ATOMIC_ACQUIRE);
    return (c & UDMA_CTRL_DSTATE_DONE) != 0u;
}

static __attribute__((always_inline)) inline uint32_t udma_status_state(uint32_t dm0) {
    return dm0 & UDMA_DM0_STATUS_MASK;
}

static __attribute__((always_inline)) inline uint32_t udma_status_is_idle(uint32_t dm0) {
    return (dm0 & UDMA_DM0_STATUS_MASK) == UDMA_DM0_STATUS_IDLE;
}

static __attribute__((always_inline)) inline uint32_t udma_status_is_running(uint32_t dm0) {
    return (dm0 & UDMA_DM0_STATUS_MASK) == UDMA_DM0_STATUS_RUN;
}

static __attribute__((always_inline)) inline uint32_t udma_status_is_error(uint32_t dm0) {
    return (dm0 & UDMA_DM0_STATUS_MASK) >= UDMA_DM0_STATUS_ERROR;
}

static __attribute__((always_inline)) inline uint32_t udma_status_desc_addr(uint32_t dm0) {
    return dm0 & UDMA_DM0_DESC_ADDR_MASK;
}

static __attribute__((always_inline)) inline uint64_t udma_pack_stats(
    uint32_t raw_dm_status, uint32_t sw_flags
) {
    return ((uint64_t)sw_flags << 32) | (uint64_t)raw_dm_status;
}

static __attribute__((always_inline)) inline uint64_t udma_pack_init_out(
    uint32_t raw_dm_status, uint32_t flags, uint32_t active_mode
) {
    uint32_t hi = (flags & 0x1Fu) | ((active_mode & 0x7u) << UDMA_INIT_OUT_MODE_SHIFT);
    return ((uint64_t)hi << 32) | (uint64_t)raw_dm_status;
}

static inline void udma_dcache_clean_range(const void *addr, uint32_t len) {
#ifdef __hexagon__
    uintptr_t p = ((uintptr_t)addr) & ~(uintptr_t)31u;
    uintptr_t end = (uintptr_t)addr + (uintptr_t)len;
    while (p < end) {
        __asm__ volatile("dccleaninva(%0)" : : "r"(p) : "memory");
        p += 32u;
    }
    __asm__ volatile("syncht" ::: "memory");
#elif defined(AEGON_TEST_DCACHE_HOOK)
    aegon_test_dcache_clean_hook(addr, len);
#else
    (void)addr;
    (void)len;
#endif
}

static __attribute__((always_inline)) inline void udma_desc_clean_nosync(const void *desc) {
#ifdef __hexagon__
    __asm__ volatile("dccleaninva(%0)" : : "r"(desc) : "memory");
#else
    (void)desc;
#endif
}

static __attribute__((always_inline)) inline void udma_desc_sync(void) {
#ifdef __hexagon__
    __asm__ volatile("syncht" ::: "memory");
#endif
}

static __attribute__((always_inline)) inline void udma_desc_publish(const void *desc) {
    udma_desc_clean_nosync(desc);
    udma_desc_sync();
}

static __attribute__((always_inline)) inline void udma_start(void *desc) {
#ifdef __hexagon__
    __asm__ volatile("" ::: "memory");
    Q6_dmstart_A(desc);
#elif defined(AEGON_HOST_UDMA_EMU)
    udma_desc_1d_t *d = (udma_desc_1d_t *)desc;
    while (d != NULL) {
        uint32_t dt = (d->ctrl & UDMA_CTRL_DESCTYPE_MASK) >> UDMA_CTRL_DESCTYPE_SHIFT;
        if (dt == 0u) {
            uint32_t len = d->ctrl & UDMA_CTRL_LEN_MASK;
            __builtin_memcpy(d->dst, d->src, len);
        } else {
            const udma_desc_2d_t *d2 = (const udma_desc_2d_t *)d;
            const uint8_t *s = (const uint8_t *)d2->src;
            uint8_t *t = (uint8_t *)d2->dst;
            for (uint32_t r = 0u; r < d2->roi_height; r++) {
                __builtin_memcpy(t + (size_t)r * d2->dst_stride, s + (size_t)r * d2->src_stride, d2->roi_width);
            }
        }
        d->ctrl |= UDMA_CTRL_DSTATE_DONE;
        d = (udma_desc_1d_t *)d->next;
    }
#else
    (void)desc;
#endif
}

static __attribute__((always_inline)) inline void udma_link(void *cur, void *next) {
#ifdef __hexagon__
    __asm__ volatile("" ::: "memory");
    Q6_dmlink_AA(cur, next);
#else
    (void)cur;
    (void)next;
#endif
}

static __attribute__((always_inline)) inline uint32_t udma_poll(void) {
#ifdef __hexagon__
    return (uint32_t)Q6_R_dmpoll();
#else
    return UDMA_DM0_STATUS_IDLE;
#endif
}

static __attribute__((always_inline)) inline uint32_t udma_wait(void) {
#ifdef __hexagon__
    uint32_t st = (uint32_t)Q6_R_dmwait();
    __asm__ volatile("" ::: "memory");
    return st;
#else
    return UDMA_DM0_STATUS_IDLE;
#endif
}

static __attribute__((always_inline)) inline void udma_resume(void *desc) {
#ifdef __hexagon__
    __asm__ volatile("" ::: "memory");
    Q6_dmresume_A(desc);
#else
    (void)desc;
#endif
}

static __attribute__((always_inline)) inline uint32_t udma_pause(void) {
#ifdef __hexagon__
    uint32_t st = (uint32_t)Q6_R_dmpause();
    __asm__ volatile("" ::: "memory");
    return st;
#else
    return UDMA_DM0_STATUS_IDLE;
#endif
}

static __attribute__((always_inline)) inline void udma_build_1d(
    udma_desc_1d_t *d, void *next, const void *src, void *dst,
    uint32_t len, uint32_t ctrl_flags
) {
    d->next = next;
    d->ctrl = (len & UDMA_CTRL_LEN_MASK) | UDMA_CTRL_DESCTYPE_1D | (ctrl_flags & ~UDMA_CTRL_LEN_MASK);
    d->src  = (void *)(uintptr_t)src;
    d->dst  = dst;
}

static __attribute__((always_inline)) inline void udma_build_2d(
    udma_desc_2d_t *d, void *next, const void *src, void *dst,
    uint16_t roi_width, uint16_t roi_height,
    uint16_t src_stride, uint16_t dst_stride,
    uint32_t ctrl_flags
) {
    d->next          = next;
    d->ctrl          = UDMA_CTRL_DESCTYPE_2D | (ctrl_flags & ~(UDMA_CTRL_LEN_MASK | UDMA_CTRL_DESCTYPE_MASK));
    d->src           = (void *)(uintptr_t)src;
    d->dst           = dst;
    d->alloc_pad     = 0u;
    d->roi_width     = roi_width;
    d->roi_height    = roi_height;
    d->src_stride    = src_stride;
    d->dst_stride    = dst_stride;
    d->src_width_off = 0u;
    d->dst_width_off = 0u;
}

static inline int udma_wait_bounded(uint64_t timeout_ticks, uint32_t *out_status) {
    uint32_t st = udma_poll();
    if (udma_status_is_idle(st)) {
        __asm__ volatile("" ::: "memory");
        if (out_status) *out_status = st;
        return UDMA_OK;
    }
    if (udma_status_is_error(st)) {
        if (out_status) *out_status = st;
        return UDMA_ERR_DM;
    }

    uint64_t t0 = read_utimer();
    for (uint32_t iter = 0u; iter < UDMA_MAX_POLL_ITERS; iter++) {
#ifdef __hexagon__
        __asm__ volatile("pause(#8)");
#endif
        st = udma_poll();
        if (udma_status_is_idle(st)) {
            __asm__ volatile("" ::: "memory");
            if (out_status) *out_status = st;
            return UDMA_OK;
        }
        if (udma_status_is_error(st)) {
            if (out_status) *out_status = st;
            return UDMA_ERR_DM;
        }
        if ((read_utimer() - t0) >= timeout_ticks) {
            uint32_t pst = udma_pause();
            if (out_status) *out_status = st | pst;
            return UDMA_ERR_TIMEOUT;
        }
    }

    uint32_t pst = udma_pause();
    if (out_status) *out_status = st | pst;
    return UDMA_ERR_TIMEOUT;
}

#define UDMA_PROBE_NUM_TESTS 4u
typedef struct {
    uint64_t pass;
    uint64_t dm_status;
    uint64_t timeout_flag;
    uint64_t bytes;
    uint64_t cycles;
    uint64_t utimer_ticks;
    uint64_t mismatch_count;
    uint64_t first_bad_off;
} udma_probe_test_t;

typedef struct {
    uint64_t version;
    uint64_t overall_pass;
    uint64_t g_udma_ok_val;
    uint64_t g_udma_dis_val;
    uint64_t n_threads;
    uint64_t vtcm_bytes;
    uint64_t src_bypass;
    uint64_t dstate_mask;
    udma_probe_test_t tests[UDMA_PROBE_NUM_TESTS];
} udma_probe_report_t;

_Static_assert(sizeof(udma_probe_test_t) == 64, "udma_probe_test_t ABI size");
_Static_assert(sizeof(udma_probe_report_t) == 320, "udma_probe_report_t ABI size");

typedef struct {
    const uint8_t *src_ddr;
    uint32_t src_bytes;
    uint32_t subtest;
    uint32_t ctrl_flags;
    uint32_t bw_iters;
    uint64_t timeout_ticks;
    volatile uint32_t dm_status_acc;
    volatile uint32_t timeout_acc;
    volatile uint32_t err_acc;
    volatile uint32_t mismatch_acc;
    volatile uint32_t first_bad_off;
    volatile uint32_t dstate_all_fail;
    volatile uint32_t dstate_any_set;
    volatile uint32_t dstate_tid_bits;
} udma_probe_job_t;

static __attribute__((always_inline)) inline uint8_t udma_probe_pattern_byte(uint32_t idx) {
    return (uint8_t)(((idx * 2654435761u) >> 24) ^ (idx & 0xFFu) ^ 0xA5u);
}

static volatile uint32_t g_udma_ok = 0u;
static volatile uint32_t g_udma_disabled = 0u;
static volatile uint32_t g_udma_enable = 0u;
static volatile uint32_t g_udma_default_mode = 1u;

#endif
