// Host HVX-emulated verification harness for the production Hexagon v75 DSP skeleton
// (`dsp/aegon_dsp/aegon_dsp_skel.c`), covering Q3_G32 + Q4_G32 striped MoE experts,
// sigmoid+bias routing, MiniCPM5-15B-A2.5B (mixed Q4/Q3 experts, top_k=16, 160 experts),
// LFM2.5-8B (32/4/1792, no shared expert, mixed Q3-in/Q4-down), step_link, B=2..4 verify
// 0-bit exactness, commit/rollback, B=20 non-canonical prefill, tiled DSP top-2 argmax,
// and independent cross-check against aegon-core/aegon-cpu on real minicpm5-15b-q3m.aegon bytes.

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <unistd.h>
#include <sys/mman.h>

#define AEGON_TEST_DCACHE_HOOK 1
static void aegon_test_dcache_clean_hook(const void *addr, uint32_t len);

#include "aegon_dsp_skel.c"

typedef struct {
    int      active;
    uint32_t n_slots;
    uintptr_t base[STEP_LINK_MAX_SYNC];
    uint32_t limit[STEP_LINK_MAX_SYNC];   // exact expected sync bytes per slot
    uint32_t stride[STEP_LINK_MAX_SYNC];  // allocated slot stride per slot
    uint8_t *cov[STEP_LINK_MAX_SYNC];     // 1 byte per 32B cache line in [0, limit)
    int      oob_error;
} dcache_probe_t;

static dcache_probe_t g_dcache_probe;
static pthread_mutex_t g_dcache_probe_mu = PTHREAD_MUTEX_INITIALIZER;

static void aegon_test_dcache_clean_hook(const void *addr, uint32_t len) {
    if (!__atomic_load_n(&g_dcache_probe.active, __ATOMIC_ACQUIRE)) return;
    if (len == 0u) return;
    uintptr_t a0 = (uintptr_t)addr;
    uintptr_t a1 = a0 + (uintptr_t)len;
    pthread_mutex_lock(&g_dcache_probe_mu);
    int matched = 0;
    for (uint32_t i = 0u; i < g_dcache_probe.n_slots; i++) {
        uintptr_t b = g_dcache_probe.base[i];
        uintptr_t e_str = b + (uintptr_t)g_dcache_probe.stride[i];
        uintptr_t e_lim = b + (uintptr_t)g_dcache_probe.limit[i];
        if (a0 >= b && a0 < e_str) {
            matched = 1;
            if (a1 > e_lim || a1 > e_str) {
                g_dcache_probe.oob_error = 1;
            } else {
                uintptr_t p = a0 & ~(uintptr_t)31u;
                while (p < a1) {
                    size_t line = (size_t)((p - b) >> 5);
                    g_dcache_probe.cov[i][line] = 1u;
                    p += 32u;
                }
            }
            break;
        }
    }
    if (!matched) {
        g_dcache_probe.oob_error = 2;
    }
    pthread_mutex_unlock(&g_dcache_probe_mu);
}

#define MAKE_SCALAR(method, n_in, n_out) \
    ((((uint32_t)(method) & 0x1fu) << 24) | (((uint32_t)(n_in) & 0xffu) << 16) | (((uint32_t)(n_out) & 0xffu) << 8))

static void *xalloc_aligned(size_t align, size_t bytes) {
    void *p = NULL;
    size_t sz = (bytes + align - 1u) & ~(align - 1u);
    if (sz == 0u) sz = align;
    if (posix_memalign(&p, align, sz) != 0 || !p) {
        fprintf(stderr, "OOM allocating %zu bytes\n", sz);
        exit(99);
    }
    memset(p, 0, sz);
    return p;
}

static void *xalloc_low32(size_t bytes) {
    size_t sz = (bytes + 4095u) & ~(size_t)4095u;
    if (sz == 0u) sz = 4096u;
    void *p = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0);
    if (p == MAP_FAILED) {
        fprintf(stderr, "mmap(MAP_32BIT, %zu) failed\n", sz);
        exit(98);
    }
    uintptr_t u = (uintptr_t)p;
    if (u == 0u || u + sz > (uintptr_t)0xFFFFFFFFu) {
        fprintf(stderr, "MAP_32BIT pointer out of 32-bit range: %p\n", p);
        exit(98);
    }
    memset(p, 0, sz);
    return p;
}

static void xfree_low32(void *p, size_t bytes) {
    size_t sz = (bytes + 4095u) & ~(size_t)4095u;
    if (sz == 0u) sz = 4096u;
    munmap(p, sz);
}

static int test_step_link_mixed_per_slot_sync(void) {
    // Mixed sizes matching Qwen4-35B two-pool (Q2_G64 0.84 MiB + Q3_G32 1.32 MiB) plus a
    // tiny 128B slot before a large slot so worker threads 1..3 hit `b0 >= sb` and MUST
    // `continue` (not `return`) to still sync subsequent longer slots.
    const uint32_t s_q2 = 888832u;   // Q2_G64 stride (0.848 MiB)
    const uint32_t s_q3 = 1380352u;  // Q3_G32 stride (1.316 MiB)
    const uint32_t l_q2 = 884864u;   // Q2_G64 payload (884736) + 128
    const uint32_t l_q3 = 1376384u;  // Q3_G32 payload (1376256) + 128
    const uint32_t strides[4] = { s_q2, s_q3, 4096u, s_q3 };
    const uint32_t lens[4]    = { l_q2, l_q3, 128u,  l_q3 };

    step_link_t *sl = (step_link_t *)xalloc_low32(sizeof(step_link_t));
    uint8_t *bufs[4];
    memset(&g_dcache_probe, 0, sizeof(g_dcache_probe));
    g_dcache_probe.n_slots = 4u;
    for (uint32_t i = 0u; i < 4u; i++) {
        bufs[i] = (uint8_t *)xalloc_low32(strides[i]);
        g_dcache_probe.base[i] = (uintptr_t)bufs[i];
        g_dcache_probe.limit[i] = lens[i];
        g_dcache_probe.stride[i] = strides[i];
        g_dcache_probe.cov[i] = (uint8_t *)calloc((size_t)(lens[i] >> 5), 1u);
        sl->sync_va[i] = (uint32_t)(uintptr_t)bufs[i];
        sl->sync_len_128[i] = (uint16_t)(lens[i] >> 7);
    }
    sl->n_sync = 4u;
    sl->sync_bytes = l_q3; // max across all 4 slots

    // 1. Per-slot sync_len_128 mode: must cover exact [0, lens[i]) on every slot and NEVER overrun s_q2!
    __atomic_store_n(&g_dcache_probe.active, 1, __ATOMIC_RELEASE);
    g_ctx.step_link_mem = sl;
    g_ctx.job_kind = JOB_KIND_STEP_LINK_SYNC;
    dispatch_current_job();
    __atomic_store_n(&g_dcache_probe.active, 0, __ATOMIC_RELEASE);

    int rc = 0;
    if (g_dcache_probe.oob_error != 0) {
        fprintf(stderr, "STEP_LINK MIXED SYNC FAIL: out-of-bounds clean (err=%d)\n", g_dcache_probe.oob_error);
        rc = 81;
    }
    for (uint32_t i = 0u; i < 4u && rc == 0; i++) {
        uint32_t n_lines = lens[i] >> 5;
        for (uint32_t l = 0u; l < n_lines; l++) {
            if (g_dcache_probe.cov[i][l] == 0u) {
                fprintf(stderr, "STEP_LINK MIXED SYNC FAIL: slot %u missed 32B line %u (off=%u/%u)\n",
                        i, l, l * 32u, lens[i]);
                rc = 82;
                break;
            }
        }
    }

    // 2. Fallback mode (sync_len_128 == 0): must fall back cleanly to sync_bytes.
    if (rc == 0) {
        memset(sl->sync_len_128, 0, sizeof(sl->sync_len_128));
        sl->n_sync = 1u;
        sl->sync_bytes = l_q2;
        memset(g_dcache_probe.cov[0], 0, (size_t)(lens[0] >> 5));
        g_dcache_probe.oob_error = 0;
        __atomic_store_n(&g_dcache_probe.active, 1, __ATOMIC_RELEASE);
        g_ctx.step_link_mem = sl;
        g_ctx.job_kind = JOB_KIND_STEP_LINK_SYNC;
        dispatch_current_job();
        __atomic_store_n(&g_dcache_probe.active, 0, __ATOMIC_RELEASE);
        if (g_dcache_probe.oob_error != 0) {
            fprintf(stderr, "STEP_LINK FALLBACK SYNC FAIL: oob=%d\n", g_dcache_probe.oob_error);
            rc = 83;
        }
        uint32_t n_lines = l_q2 >> 5;
        for (uint32_t l = 0u; l < n_lines && rc == 0; l++) {
            if (g_dcache_probe.cov[0][l] == 0u) {
                fprintf(stderr, "STEP_LINK FALLBACK SYNC FAIL: missed line %u\n", l);
                rc = 84;
                break;
            }
        }
    }

    for (uint32_t i = 0u; i < 4u; i++) {
        free(g_dcache_probe.cov[i]);
        xfree_low32(bufs[i], strides[i]);
    }
    xfree_low32(sl, sizeof(step_link_t));
    if (rc == 0) {
        printf("STEP_LINK_MIXED_PER_SLOT_SYNC PASS (4 slots: 0.84M / 1.32M / 128B / 1.32M, 0 OOB, 100%% lines)\n");
    }
    return rc;
}

typedef struct { uint64_t s; } rng_t;
static inline uint32_t rng_u32(rng_t *r) {
    r->s = r->s * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(r->s >> 32);
}
static inline float rng_f32(rng_t *r, float scale) {
    float u = ((float)(rng_u32(r) >> 8) / (float)(1u << 24)) * 2.0f - 1.0f;
    return u * scale;
}
static inline size_t align_up_sz(size_t v, size_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

static uint16_t ref_f32_to_f16(float f) { return emu_f32_to_f16_bits(f); }
static float    ref_f16_to_f32(uint16_t h) { return f16_bits_to_f32(h); }
static inline float ref_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float ref_silu(float x)    { return x / (1.0f + expf(-x)); }

static void ref_fill_rope_aux(float *aux_128, uint32_t rotary_dim, float theta, uint32_t pos) {
    memset(aux_128, 0, 128u * sizeof(float));
    uint32_t half = rotary_dim >> 1;
    for (uint32_t k = 0u; k < half; k++) {
        float inv_f = 1.0f / powf(theta, (float)(2u * k) / (float)rotary_dim);
        float ang = (float)pos * inv_f;
        aux_128[k]       = cosf(ang);
        aux_128[64u + k] = sinf(ang);
    }
}

static void ref_rmsnorm(const float *x, const float *w, uint32_t n, float eps, float *out) {
    double ss = 0.0;
    for (uint32_t i = 0u; i < n; i++) ss += (double)x[i] * (double)x[i];
    float inv = 1.0f / sqrtf((float)(ss / (double)n) + eps);
    for (uint32_t i = 0u; i < n; i++) out[i] = x[i] * inv * (w ? w[i] : 1.0f);
}

static void ref_rope_head(float *v, uint32_t rot, const float *cos_t, const float *sin_t) {
    uint32_t half = rot >> 1;
    for (uint32_t i = 0u; i < half; i++) {
        float x0 = v[i], x1 = v[i + half];
        float c = cos_t[i], s = sin_t[i];
        v[i]        = x0 * c - x1 * s;
        v[i + half] = x1 * c + x0 * s;
    }
}

static void ref_vhf_pack_row(const float *src, uint16_t *vhf, uint32_t hd) {
    for (uint32_t blk = 0u; blk < (hd >> 6); blk++) {
        const float *in = src + blk * 64u;
        uint16_t *dst = vhf + blk * 64u;
        for (uint32_t j = 0u; j < 32u; j++) {
            dst[2u * j + 0u] = ref_f32_to_f16(in[j]);
            dst[2u * j + 1u] = ref_f32_to_f16(in[32u + j]);
        }
    }
}

static void ref_vhf_unpack_row(const uint16_t *vhf, float *dst, uint32_t hd) {
    for (uint32_t blk = 0u; blk < (hd >> 6); blk++) {
        const uint16_t *src = vhf + blk * 64u;
        float *out = dst + blk * 64u;
        for (uint32_t j = 0u; j < 32u; j++) {
            out[j]       = ref_f16_to_f32(src[2u * j + 0u]);
            out[32u + j] = ref_f16_to_f32(src[2u * j + 1u]);
        }
    }
}

static size_t q4_soa_bytes(uint32_t rows, uint32_t cols, uint32_t *sc_off_out) {
    size_t qs_bytes = (size_t)rows * (cols >> 1);
    size_t sc_off = align_up_sz(qs_bytes, 128u);
    size_t sc_bytes = (size_t)rows * (cols >> 5) * 2u;
    if (sc_off_out) *sc_off_out = (uint32_t)sc_off;
    return align_up_sz(sc_off + sc_bytes, 128u);
}

static size_t q3_soa_bytes(uint32_t rows, uint32_t cols, uint32_t *hi_off_out, uint32_t *sc_off_out) {
    size_t lo_bytes = (size_t)rows * (cols >> 2);
    size_t hi_off = align_up_sz(lo_bytes, 128u);
    size_t hi_bytes = (size_t)rows * (cols >> 3);
    size_t sc_off = align_up_sz(hi_off + hi_bytes, 128u);
    size_t sc_bytes = (size_t)rows * (cols >> 5) * 2u;
    if (hi_off_out) *hi_off_out = (uint32_t)hi_off;
    if (sc_off_out) *sc_off_out = (uint32_t)sc_off;
    return align_up_sz(sc_off + sc_bytes, 128u);
}

static void fill_q4_soa(uint8_t *buf, uint32_t rows, uint32_t cols, rng_t *r, float scale_mag) {
    uint32_t sc_off = 0u;
    q4_soa_bytes(rows, cols, &sc_off);
    size_t qs_bytes = (size_t)rows * (cols >> 1);
    for (size_t i = 0u; i < qs_bytes; i++) buf[i] = (uint8_t)(rng_u32(r) >> 24);
    uint16_t *sc = (uint16_t *)(buf + sc_off);
    size_t n_sc = (size_t)rows * (cols >> 5);
    for (size_t i = 0u; i < n_sc; i++) {
        float s = scale_mag * (0.25f + 0.75f * ((float)(rng_u32(r) & 255u) / 255.0f));
        sc[i] = ref_f32_to_f16(s);
    }
}

static void fill_q3_soa(uint8_t *buf, uint32_t rows, uint32_t cols, rng_t *r, float scale_mag) {
    uint32_t hi_off = 0u, sc_off = 0u;
    q3_soa_bytes(rows, cols, &hi_off, &sc_off);
    size_t lo_bytes = (size_t)rows * (cols >> 2);
    size_t hi_bytes = (size_t)rows * (cols >> 3);
    for (size_t i = 0u; i < lo_bytes; i++) buf[i] = (uint8_t)(rng_u32(r) >> 24);
    for (size_t i = 0u; i < hi_bytes; i++) buf[hi_off + i] = (uint8_t)(rng_u32(r) >> 24);
    uint16_t *sc = (uint16_t *)(buf + sc_off);
    size_t n_sc = (size_t)rows * (cols >> 5);
    for (size_t i = 0u; i < n_sc; i++) {
        float s = scale_mag * (0.25f + 0.75f * ((float)(rng_u32(r) & 255u) / 255.0f));
        sc[i] = ref_f32_to_f16(s);
    }
}

static void ref_dequant_q4_gemv(
    const uint8_t *qs, const uint16_t *sc, uint32_t rows, uint32_t cols,
    const float *x, float *y, uint32_t is_striped
) {
    uint32_t ng = cols >> 5;
    size_t q_stride = cols >> 1;
    uint8_t *row_buf = is_striped ? (uint8_t *)malloc(q_stride) : NULL;
    for (uint32_t r = 0u; r < rows; r++) {
        const uint8_t *rq = qs + (size_t)r * q_stride;
        if (is_striped) {
            uint32_t n_hvx = cols >> 8;
            uint32_t n_blk32 = n_hvx >> 2;
            size_t off = 0u;
            for (uint32_t b = 0u; b < n_blk32; b++) {
                const uint32_t *s_u32 = (const uint32_t *)(rq + off);
                uint32_t *d_u32 = (uint32_t *)(row_buf + off);
                for (uint32_t g = 0u; g < 32u; g++) {
                    d_u32[g * 4u + 0u] = s_u32[0u * 32u + g];
                    d_u32[g * 4u + 1u] = s_u32[1u * 32u + g];
                    d_u32[g * 4u + 2u] = s_u32[2u * 32u + g];
                    d_u32[g * 4u + 3u] = s_u32[3u * 32u + g];
                }
                off += 512u;
            }
            if (n_hvx & 2u) {
                const uint32_t *s_u32 = (const uint32_t *)(rq + off);
                uint32_t *d_u32 = (uint32_t *)(row_buf + off);
                for (uint32_t g = 0u; g < 16u; g++) {
                    d_u32[g * 4u + 0u] = s_u32[0u * 16u + g];
                    d_u32[g * 4u + 1u] = s_u32[1u * 16u + g];
                    d_u32[g * 4u + 2u] = s_u32[2u * 16u + g];
                    d_u32[g * 4u + 3u] = s_u32[3u * 16u + g];
                }
                off += 256u;
            }
            if (n_hvx & 1u) {
                memcpy(row_buf + off, rq + off, 128u);
            }
            rq = row_buf;
        }
        const uint16_t *rs = sc + (size_t)r * ng;
        double acc = 0.0;
        for (uint32_t g = 0u; g < ng; g++) {
            float s = ref_f16_to_f32(rs[g]);
            const uint8_t *gq = rq + (size_t)g * 16u;
            const float *gx = x + (size_t)g * 32u;
            double gacc = 0.0;
            for (uint32_t j = 0u; j < 16u; j++) {
                int lo = (int)(gq[j] & 0x0Fu) - 8;
                int hi = (int)(gq[j] >> 4) - 8;
                gacc += (double)lo * (double)gx[j] + (double)hi * (double)gx[16u + j];
            }
            acc += (double)s * gacc;
        }
        y[r] = (float)acc;
    }
    free(row_buf);
}

static void ref_dequant_q3_gemv(
    const uint8_t *lo_all, const uint8_t *hi_all, const uint16_t *sc,
    uint32_t rows, uint32_t cols, const float *x, float *y, uint32_t is_striped
) {
    uint32_t ng = cols >> 5;
    size_t lo_stride = cols >> 2;
    size_t hi_stride = cols >> 3;
    uint8_t *lo_buf = is_striped ? (uint8_t *)malloc(lo_stride) : NULL;
    uint8_t *hi_buf = is_striped ? (uint8_t *)malloc(hi_stride) : NULL;
    for (uint32_t r = 0u; r < rows; r++) {
        const uint8_t *rl = lo_all + (size_t)r * lo_stride;
        const uint8_t *rh = hi_all + (size_t)r * hi_stride;
        if (is_striped) {
            uint32_t n_g16 = cols >> 9;
            uint32_t n_blk32 = n_g16 >> 1;
            size_t lo_off = 0u, hi_off = 0u;
            for (uint32_t b = 0u; b < n_blk32; b++) {
                const uint32_t *sl = (const uint32_t *)(rl + lo_off);
                uint32_t *dl = (uint32_t *)(lo_buf + lo_off);
                for (uint32_t g = 0u; g < 32u; g++) {
                    dl[g * 2u + 0u] = sl[0u * 32u + g];
                    dl[g * 2u + 1u] = sl[1u * 32u + g];
                }
                const uint16_t *sh = (const uint16_t *)(rh + hi_off);
                uint16_t *dh = (uint16_t *)(hi_buf + hi_off);
                for (uint32_t g = 0u; g < 32u; g++) {
                    dh[g * 2u + 0u] = sh[0u  + g];
                    dh[g * 2u + 1u] = sh[32u + g];
                }
                lo_off += 256u;
                hi_off += 128u;
            }
            if (n_g16 & 1u) {
                const uint32_t *sl = (const uint32_t *)(rl + lo_off);
                uint32_t *dl = (uint32_t *)(lo_buf + lo_off);
                for (uint32_t g = 0u; g < 16u; g++) {
                    dl[g * 2u + 0u] = sl[0u * 16u + g];
                    dl[g * 2u + 1u] = sl[1u * 16u + g];
                }
                const uint16_t *sh = (const uint16_t *)(rh + hi_off);
                uint16_t *dh = (uint16_t *)(hi_buf + hi_off);
                for (uint32_t g = 0u; g < 16u; g++) {
                    dh[g * 2u + 0u] = sh[0u  + g];
                    dh[g * 2u + 1u] = sh[16u + g];
                }
            }
            rl = lo_buf;
            rh = hi_buf;
        }
        const uint16_t *rs = sc + (size_t)r * ng;
        double acc = 0.0;
        for (uint32_t g = 0u; g < ng; g++) {
            float s = ref_f16_to_f32(rs[g]);
            const uint8_t *gl = rl + (size_t)g * 8u;
            const uint8_t *gh = rh + (size_t)g * 4u;
            const float *gx = x + (size_t)g * 32u;
            double gacc = 0.0;
            for (uint32_t k = 0u; k < 4u; k++) {
                uint8_t hb = gh[k];
                uint8_t lo_nib = hb & 0x0Fu;
                uint8_t hi_nib = hb >> 4;

                uint32_t e = 2u * k;
                uint8_t lbe = gl[e];
                gacc += ((double)((lbe & 3u)        | ((lo_nib & 1u) << 2)) - 3.5) * (double)gx[e];
                gacc += ((double)(((lbe >> 2) & 3u) | (((lo_nib >> 1) & 1u) << 2)) - 3.5) * (double)gx[e + 8u];
                gacc += ((double)(((lbe >> 4) & 3u) | (((lo_nib >> 2) & 1u) << 2)) - 3.5) * (double)gx[e + 16u];
                gacc += ((double)(((lbe >> 6) & 3u) | (((lo_nib >> 3) & 1u) << 2)) - 3.5) * (double)gx[e + 24u];

                uint32_t o = 2u * k + 1u;
                uint8_t lbo = gl[o];
                gacc += ((double)((lbo & 3u)        | ((hi_nib & 1u) << 2)) - 3.5) * (double)gx[o];
                gacc += ((double)(((lbo >> 2) & 3u) | (((hi_nib >> 1) & 1u) << 2)) - 3.5) * (double)gx[o + 8u];
                gacc += ((double)(((lbo >> 4) & 3u) | (((hi_nib >> 2) & 1u) << 2)) - 3.5) * (double)gx[o + 16u];
                gacc += ((double)(((lbo >> 6) & 3u) | (((hi_nib >> 3) & 1u) << 2)) - 3.5) * (double)gx[o + 24u];
            }
            acc += (double)s * gacc;
        }
        y[r] = (float)acc;
    }
    free(lo_buf); free(hi_buf);
}

static void ref_exp_gemv(
    uint32_t fmt, const uint8_t *base, uint32_t rows, uint32_t cols, const float *x, float *y
) {
    if (fmt == EXP_FMT_Q3_STRIPE) {
        uint32_t hi_off = 0u, sc_off = 0u;
        q3_soa_bytes(rows, cols, &hi_off, &sc_off);
        ref_dequant_q3_gemv(base, base + hi_off, (const uint16_t *)(base + sc_off), rows, cols, x, y, 1u);
    } else {
        uint32_t sc_off = 0u;
        q4_soa_bytes(rows, cols, &sc_off);
        ref_dequant_q4_gemv(base, (const uint16_t *)(base + sc_off), rows, cols, x, y, 1u);
    }
}

static void vec_metrics(const float *a, const float *b, size_t n, float *max_abs, float *rel_l2, float *cos_sim) {
    double dot = 0.0, na = 0.0, nb = 0.0, diff = 0.0, ma = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double x = a[i], y = b[i], d = fabs(x - y);
        if (d > ma) ma = d;
        dot += x * y;
        na += x * x;
        nb += y * y;
        diff += (x - y) * (x - y);
    }
    *max_abs = (float)ma;
    *rel_l2 = (float)(sqrt(diff) / (sqrt(na) + 1e-12));
    *cos_sim = (float)(dot / (sqrt(na * nb) + 1e-12));
}

static int check_bit_exact_f32(const float *a, const float *b, size_t n, const char *label) {
    for (size_t i = 0u; i < n; i++) {
        uint32_t ua, ub;
        memcpy(&ua, &a[i], 4u);
        memcpy(&ub, &b[i], 4u);
        if (ua != ub) {
            fprintf(stderr, "BIT-EXACT FAIL [%s] idx=%zu: 0x%08x (%g) vs 0x%08x (%g)\n",
                    label, i, ua, a[i], ub, b[i]);
            return -1;
        }
    }
    return 0;
}

static int check_bit_exact_bytes(const uint8_t *a, const uint8_t *b, size_t n, const char *label) {
    for (size_t i = 0u; i < n; i++) {
        if (a[i] != b[i]) {
            fprintf(stderr, "BYTE-EXACT FAIL [%s] off=%zu: 0x%02x vs 0x%02x\n", label, i, a[i], b[i]);
            return -1;
        }
    }
    return 0;
}

static void dsp_init_host(void) {
    uint32_t cfg_in[3] = { 4u, 8u * 1024u * 1024u, 0u };
    uint64_t out_info[5] = { 0 };
    remote_arg pra[2];
    pra[0].buf.pv = cfg_in;   pra[0].buf.nLen = sizeof(cfg_in);
    pra[1].buf.pv = out_info; pra[1].buf.nLen = sizeof(out_info);
    int rc = aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(2, 1, 1), pra);
    if (rc != 0 || out_info[0] != 0u || !striped_vtcm_ready()) {
        fprintf(stderr, "DSP init failed: rc=%d status=%llu vtcm=%llu striped_ready=%u\n",
                rc, (unsigned long long)out_info[0], (unsigned long long)out_info[1], striped_vtcm_ready());
        exit(10);
    }
}

static void dsp_shutdown_host(void) {
    uint64_t out_st[2] = { 0 };
    remote_arg pra[1];
    pra[0].buf.pv = out_st; pra[0].buf.nLen = sizeof(out_st);
    (void)aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(5, 0, 1), pra);
}

// ============================================================================
// Reference plain C f32 router oracle
// ============================================================================
static void ref_route_sigmoid_bias(
    const float *logits, const float *bias, uint32_t n_exp, uint32_t top_k,
    float routed_scaling, float norm_eps, qwen4_route_out_t *out
) {
    float s_vals[512];
    float c_vals[512];
    for (uint32_t e = 0u; e < n_exp; e++) {
        float s = 1.0f / (1.0f + expf(-logits[e]));
        s_vals[e] = s;
        c_vals[e] = bias ? (s + bias[e]) : s;
    }
    uint8_t used[512];
    memset(used, 0, n_exp);
    float sum = 0.0f;
    for (uint32_t k = 0u; k < top_k; k++) {
        uint32_t best_e = 0u;
        float best_c = -1e38f;
        for (uint32_t e = 0u; e < n_exp; e++) {
            if (used[e]) continue;
            if (c_vals[e] > best_c) {
                best_c = c_vals[e];
                best_e = e;
            }
        }
        used[best_e] = 1u;
        out->top_idx[k] = best_e;
        out->top_w[k] = s_vals[best_e];
        sum += s_vals[best_e];
    }
    float denom = sum + norm_eps;
    for (uint32_t k = 0u; k < top_k; k++) {
        out->top_w[k] = (out->top_w[k] / denom) * routed_scaling;
    }
}

// ============================================================================
// Test 1: Router exactness (sigmoid+bias, ties, scaling 3.66, Qwen4 softmax parity)
// ============================================================================
static int test_router(void) {
    rng_t r = { 0x1001ULL };
    {
        const uint32_t n_exp = 160u, top_k = 16u;
        float logits[160], bias[160], logits_copy[160];
        for (uint32_t e = 0u; e < n_exp; e++) {
            logits[e] = rng_f32(&r, 4.0f);
            bias[e]   = rng_f32(&r, 0.25f);
            logits_copy[e] = logits[e];
        }
        qwen4_route_out_t ref_ro, dsp_ro;
        memset(&ref_ro, 0, sizeof(ref_ro));
        memset(&dsp_ro, 0, sizeof(dsp_ro));
        ref_route_sigmoid_bias(logits, bias, n_exp, top_k, 3.66f, 1e-20f, &ref_ro);
        q4_route_select(logits_copy, bias, n_exp, top_k, 1u, 3.66f, 1e-20f, &dsp_ro);
        for (uint32_t k = 0u; k < top_k; k++) {
            if (dsp_ro.top_idx[k] != ref_ro.top_idx[k]) {
                fprintf(stderr, "ROUTER 160/16 IDX FAIL k=%u: dsp=%u ref=%u\n",
                        k, dsp_ro.top_idx[k], ref_ro.top_idx[k]);
                return 1;
            }
            float dw = fabsf(dsp_ro.top_w[k] - ref_ro.top_w[k]);
            if (dw > 1e-6f) {
                fprintf(stderr, "ROUTER 160/16 W FAIL k=%u: dsp=%g ref=%g diff=%g\n",
                        k, dsp_ro.top_w[k], ref_ro.top_w[k], dw);
                return 2;
            }
        }
    }
    {
        const uint32_t n_exp = 160u, top_k = 16u;
        float logits[160], bias[160], logits_copy[160];
        for (uint32_t e = 0u; e < n_exp; e++) { logits[e] = -5.0f; bias[e] = 0.0f; }
        uint32_t tied[20] = { 5, 12, 17, 23, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45 };
        for (uint32_t i = 0u; i < 20u; i++) { logits[tied[i]] = 1.25f; bias[tied[i]] = 0.1f; }
        memcpy(logits_copy, logits, sizeof(logits));
        qwen4_route_out_t ref_ro, dsp_ro;
        memset(&ref_ro, 0, sizeof(ref_ro));
        memset(&dsp_ro, 0, sizeof(dsp_ro));
        ref_route_sigmoid_bias(logits, bias, n_exp, top_k, 3.66f, 1e-20f, &ref_ro);
        q4_route_select(logits_copy, bias, n_exp, top_k, 1u, 3.66f, 1e-20f, &dsp_ro);
        for (uint32_t k = 0u; k < top_k; k++) {
            if (dsp_ro.top_idx[k] != tied[k] || ref_ro.top_idx[k] != tied[k]) {
                fprintf(stderr, "ROUTER TIE-BREAK FAIL k=%u\n", k);
                return 3;
            }
        }
    }
    {
        const uint32_t n_exp = 32u, top_k = 4u;
        float logits[32], logits_copy[32];
        for (uint32_t e = 0u; e < n_exp; e++) logits[e] = logits_copy[e] = rng_f32(&r, 3.0f);
        qwen4_route_out_t ref_ro, dsp_ro;
        memset(&ref_ro, 0, sizeof(ref_ro));
        memset(&dsp_ro, 0, sizeof(dsp_ro));
        ref_route_sigmoid_bias(logits, NULL, n_exp, top_k, 1.0f, 1e-20f, &ref_ro);
        q4_route_select(logits_copy, NULL, n_exp, top_k, 1u, 1.0f, 1e-20f, &dsp_ro);
        for (uint32_t k = 0u; k < top_k; k++) {
            if (dsp_ro.top_idx[k] != ref_ro.top_idx[k] || fabsf(dsp_ro.top_w[k] - ref_ro.top_w[k]) > 1e-6f) {
                fprintf(stderr, "ROUTER 32/4 FAIL k=%u\n", k);
                return 4;
            }
        }
    }
    {
        const uint32_t n_exp = 128u, top_k = 8u;
        float logits_copy[128];
        for (uint32_t e = 0u; e < n_exp; e++) logits_copy[e] = rng_f32(&r, 3.0f);
        qwen4_route_out_t dsp_ro;
        memset(&dsp_ro, 0, sizeof(dsp_ro));
        q4_route_select(logits_copy, NULL, n_exp, top_k, 0u, 0.0f, 0.0f, &dsp_ro);
        float wsum = 0.0f;
        for (uint32_t k = 0u; k < top_k; k++) wsum += dsp_ro.top_w[k];
        if (fabsf(wsum - 1.0f) > 1e-5f) return 5;
    }

    printf("ROUTER_VERIFY PASS: sigmoid+bias 160/16 (scale=3.66, eps=1e-20), exact lower-index tie-break, 32/4 no-bias, and Qwen4 softmax parity\n");
    return 0;
}

// ============================================================================
// Helper: Build a single MoE trunk layer in MAP_32BIT + pool of striped experts
// ============================================================================
typedef struct {
    uint8_t *slab;
    size_t slab_bytes;
    qwen4_layer_desc_t desc;
    uint8_t *exps_pool; // MAP_32BIT: [num_experts][exp_stride]
    size_t exps_pool_bytes;
    size_t exp_stride;
    uint32_t gate_bytes;
    uint32_t up_bytes;
    uint32_t down_bytes;
    uint32_t exp_fmt;
    uint32_t down_fmt;
    uint32_t inter;
} moe_layer_fixture_t;

static void build_moe_layer_fixture(
    moe_layer_fixture_t *F,
    uint32_t hs, uint32_t n_heads, uint32_t n_kv, uint32_t hd, uint32_t rot,
    uint32_t gated_attn, uint32_t qk_norm, float attn_scale,
    uint32_t n_exp, uint32_t top_k, uint32_t inter, uint32_t shexp_inter,
    uint32_t has_bias, float routed_scaling, float norm_eps,
    uint32_t exp_fmt, uint32_t down_fmt,
    uint32_t kv_cap, uint32_t kv_k_off, uint32_t kv_v_off,
    uint64_t seed
) {
    memset(F, 0, sizeof(*F));
    rng_t r = { seed };
    uint32_t q_dim = n_heads * hd;
    uint32_t q_rows = gated_attn ? (q_dim * 2u) : q_dim;
    uint32_t kv_dim = n_kv * hd;

    qwen4_layer_desc_t d;
    memset(&d, 0, sizeof(d));
    d.is_full_attn = 1u;
    d.hidden_size = hs;
    d.hc_count = 1u;
    d.hc_lowrank = 0u;
    d.num_heads = n_heads;
    d.num_kv_heads = n_kv;
    d.head_dim = hd;
    d.rotary_dim = rot;
    d.num_experts = n_exp;
    d.top_k = top_k;
    d.shexp_inter = shexp_inter;
    d.kv_capacity = kv_cap;
    d.rms_norm_eps = 1e-6f;
    d.kv_k_off = kv_k_off;
    d.kv_v_off = kv_v_off;
    d.attention_scale = attn_scale;
    d.routed_scaling = routed_scaling;
    d.router_norm_eps = norm_eps;
    d.layer_flags = Q4_LAYER_FLAG_STD_RESIDUAL
                  | Q4_LAYER_FLAG_KV_FP16
                  | Q4_LAYER_FLAG_ROUTER_SIGMOID_BIAS
                  | Q4_LAYER_FLAG_NO_SHEXP_GATE
                  | (qk_norm ? 0u : Q4_LAYER_FLAG_NO_QK_NORM)
                  | (gated_attn ? 0u : Q4_LAYER_FLAG_UNGATED_ATTN);

    size_t cur = 0u;
    d.hc_attn_norm_off = (uint32_t)cur; cur += align_up_sz((size_t)hs * 4u, 128u);
    d.hc_ffn_norm_off  = (uint32_t)cur; cur += align_up_sz((size_t)hs * 4u, 128u);
    if (qk_norm) {
        d.q_norm_off = (uint32_t)cur; cur += align_up_sz((size_t)hd * 4u, 128u);
        d.k_norm_off = (uint32_t)cur; cur += align_up_sz((size_t)hd * 4u, 128u);
    }

    uint32_t sc_off = 0u;
    d.q_qs_off = (uint32_t)cur; cur += q4_soa_bytes(q_rows, hs, &sc_off); d.q_sc_off = d.q_qs_off + sc_off;
    d.k_qs_off = (uint32_t)cur; cur += q4_soa_bytes(kv_dim, hs, &sc_off); d.k_sc_off = d.k_qs_off + sc_off;
    d.v_qs_off = (uint32_t)cur; cur += q4_soa_bytes(kv_dim, hs, &sc_off); d.v_sc_off = d.v_qs_off + sc_off;
    d.o_qs_off = (uint32_t)cur; cur += q4_soa_bytes(hs, q_dim, &sc_off);  d.o_sc_off = d.o_qs_off + sc_off;

    // Stripe q and o when eligible (hs>=1536 and q_dim>=1536)
    uint32_t stripe_q = (hs >= 1536u && q_rows >= 1536u) ? 1u : 0u;
    uint32_t stripe_o = (q_dim >= 1536u && hs >= 1536u) ? 1u : 0u;
    d.mat_dtypes = (stripe_q << (MAT_STRIPE_BIT_BASE + 0u)) | (stripe_o << (MAT_STRIPE_BIT_BASE + 3u));

    d.router_f32_off = (uint32_t)cur; cur += align_up_sz((size_t)n_exp * hs * 4u, 128u);
    if (has_bias) {
        d.router_bias_f32_off = (uint32_t)cur; cur += align_up_sz((size_t)n_exp * 4u, 128u);
    }
    if (shexp_inter > 0u) {
        d.shexp_gate_qs_off = (uint32_t)cur; cur += q4_soa_bytes(shexp_inter, hs, &sc_off); d.shexp_gate_sc_off = d.shexp_gate_qs_off + sc_off;
        d.shexp_up_qs_off   = (uint32_t)cur; cur += q4_soa_bytes(shexp_inter, hs, &sc_off); d.shexp_up_sc_off   = d.shexp_up_qs_off   + sc_off;
        d.shexp_down_qs_off = (uint32_t)cur; cur += q4_soa_bytes(hs, shexp_inter, &sc_off); d.shexp_down_sc_off = d.shexp_down_qs_off + sc_off;
    }

    F->slab_bytes = align_up_sz(cur, 4096u);
    F->slab = (uint8_t *)xalloc_low32(F->slab_bytes);
    d.slab_dsp_va = (uint32_t)(uintptr_t)F->slab;

    float *an = (float *)(F->slab + d.hc_attn_norm_off);
    float *pn = (float *)(F->slab + d.hc_ffn_norm_off);
    for (uint32_t i = 0u; i < hs; i++) {
        an[i] = 0.8f + 0.4f * ((float)(rng_u32(&r) & 255u) / 255.0f);
        pn[i] = 0.8f + 0.4f * ((float)(rng_u32(&r) & 255u) / 255.0f);
    }
    if (qk_norm) {
        float *qn = (float *)(F->slab + d.q_norm_off);
        float *kn = (float *)(F->slab + d.k_norm_off);
        for (uint32_t i = 0u; i < hd; i++) {
            qn[i] = 0.9f + 0.2f * ((float)(rng_u32(&r) & 255u) / 255.0f);
            kn[i] = 0.9f + 0.2f * ((float)(rng_u32(&r) & 255u) / 255.0f);
        }
    }

    fill_q4_soa(F->slab + d.q_qs_off, q_rows, hs, &r, 0.02f);
    if (stripe_q) {
        for (uint32_t row = 0u; row < q_rows; row++) {
            uint8_t *rp = F->slab + d.q_qs_off + (size_t)row * (hs >> 1);
            q4_stripe_rearrange_row(rp, rp, hs);
        }
    }
    fill_q4_soa(F->slab + d.k_qs_off, kv_dim, hs, &r, 0.02f);
    fill_q4_soa(F->slab + d.v_qs_off, kv_dim, hs, &r, 0.02f);
    fill_q4_soa(F->slab + d.o_qs_off, hs, q_dim, &r, 0.02f);
    if (stripe_o) {
        for (uint32_t row = 0u; row < hs; row++) {
            uint8_t *rp = F->slab + d.o_qs_off + (size_t)row * (q_dim >> 1);
            q4_stripe_rearrange_row(rp, rp, q_dim);
        }
    }

    float *rw = (float *)(F->slab + d.router_f32_off);
    for (size_t i = 0u; i < (size_t)n_exp * hs; i++) rw[i] = rng_f32(&r, 0.08f);
    if (has_bias) {
        float *rb = (float *)(F->slab + d.router_bias_f32_off);
        for (uint32_t e = 0u; e < n_exp; e++) rb[e] = rng_f32(&r, 0.15f);
    }
    if (shexp_inter > 0u) {
        fill_q4_soa(F->slab + d.shexp_gate_qs_off, shexp_inter, hs, &r, 0.02f);
        fill_q4_soa(F->slab + d.shexp_up_qs_off,   shexp_inter, hs, &r, 0.02f);
        fill_q4_soa(F->slab + d.shexp_down_qs_off, hs, shexp_inter, &r, 0.02f);
    }

    F->exp_fmt = exp_fmt;
    F->down_fmt = down_fmt;
    F->inter = inter;
    F->gate_bytes = (uint32_t)((exp_fmt == EXP_FMT_Q3_STRIPE) ? q3_soa_bytes(inter, hs, NULL, NULL) : q4_soa_bytes(inter, hs, NULL));
    F->up_bytes   = F->gate_bytes;
    F->down_bytes = (uint32_t)((down_fmt == EXP_FMT_Q3_STRIPE) ? q3_soa_bytes(hs, inter, NULL, NULL) : q4_soa_bytes(hs, inter, NULL));
    F->exp_stride = align_up_sz((size_t)F->gate_bytes + F->up_bytes + F->down_bytes + 128u, 4096u);
    F->exps_pool_bytes = (size_t)n_exp * F->exp_stride;
    F->exps_pool = (uint8_t *)xalloc_low32(F->exps_pool_bytes);

    for (uint32_t e = 0u; e < n_exp; e++) {
        uint8_t *slot = F->exps_pool + (size_t)e * F->exp_stride;
        uint8_t *up_p = slot + F->gate_bytes;
        uint8_t *dn_p = up_p + F->up_bytes;
        if (exp_fmt == EXP_FMT_Q3_STRIPE) {
            uint32_t hi_off = 0u, sc_o = 0u;
            q3_soa_bytes(inter, hs, &hi_off, &sc_o);
            fill_q3_soa(slot, inter, hs, &r, 0.02f);
            fill_q3_soa(up_p, inter, hs, &r, 0.02f);
            for (uint32_t row = 0u; row < inter; row++) {
                q3_stripe_rearrange_row(slot + (size_t)row * (hs >> 2), slot + hi_off + (size_t)row * (hs >> 3),
                                        slot + (size_t)row * (hs >> 2), slot + hi_off + (size_t)row * (hs >> 3), hs);
                q3_stripe_rearrange_row(up_p + (size_t)row * (hs >> 2), up_p + hi_off + (size_t)row * (hs >> 3),
                                        up_p + (size_t)row * (hs >> 2), up_p + hi_off + (size_t)row * (hs >> 3), hs);
            }
        } else {
            fill_q4_soa(slot, inter, hs, &r, 0.02f);
            fill_q4_soa(up_p, inter, hs, &r, 0.02f);
            for (uint32_t row = 0u; row < inter; row++) {
                uint8_t *rg = slot + (size_t)row * (hs >> 1);
                uint8_t *ru = up_p + (size_t)row * (hs >> 1);
                q4_stripe_rearrange_row(rg, rg, hs);
                q4_stripe_rearrange_row(ru, ru, hs);
            }
        }
        if (down_fmt == EXP_FMT_Q3_STRIPE) {
            uint32_t hi_off = 0u, sc_o = 0u;
            q3_soa_bytes(hs, inter, &hi_off, &sc_o);
            fill_q3_soa(dn_p, hs, inter, &r, 0.02f);
            for (uint32_t row = 0u; row < hs; row++) {
                q3_stripe_rearrange_row(dn_p + (size_t)row * (inter >> 2), dn_p + hi_off + (size_t)row * (inter >> 3),
                                        dn_p + (size_t)row * (inter >> 2), dn_p + hi_off + (size_t)row * (inter >> 3), inter);
            }
        } else {
            fill_q4_soa(dn_p, hs, inter, &r, 0.02f);
            for (uint32_t row = 0u; row < hs; row++) {
                uint8_t *rd = dn_p + (size_t)row * (inter >> 1);
                q4_stripe_rearrange_row(rd, rd, inter);
            }
        }
    }
    F->desc = d;
}

static void free_moe_layer_fixture(moe_layer_fixture_t *F) {
    if (F->slab) xfree_low32(F->slab, F->slab_bytes);
    if (F->exps_pool) xfree_low32(F->exps_pool, F->exps_pool_bytes);
}

// ============================================================================
// Independent plain C f32 reference oracle for one MoE layer (B=1)
// ============================================================================
static void ref_run_moe_layer_b1(
    const moe_layer_fixture_t *F,
    uint32_t pos,
    const float *aux_128,
    float *h,
    uint8_t *state_buf,
    qwen4_route_out_t *ro_out
) {
    const qwen4_layer_desc_t *L = &F->desc;
    const uint8_t *slab = F->slab;
    uint32_t hs = L->hidden_size;
    uint32_t n_heads = L->num_heads;
    uint32_t n_kv = L->num_kv_heads;
    uint32_t hd = L->head_dim;
    uint32_t rot = L->rotary_dim;
    uint32_t q_dim = n_heads * hd;
    uint32_t kv_dim = n_kv * hd;
    uint32_t gated = (L->layer_flags & Q4_LAYER_FLAG_UNGATED_ATTN) == 0u;
    uint32_t qk_norm = (L->layer_flags & Q4_LAYER_FLAG_NO_QK_NORM) == 0u;
    uint32_t stripe_q = mat_is_striped(L->mat_dtypes, 0u);
    uint32_t stripe_o = mat_is_striped(L->mat_dtypes, 3u);

    float *norm = (float *)malloc(hs * 4u);
    float *q_raw = (float *)malloc((gated ? q_dim * 2u : q_dim) * 4u);
    float *q = (float *)malloc(q_dim * 4u);
    float *z = gated ? (float *)malloc(q_dim * 4u) : NULL;
    float *k = (float *)malloc(kv_dim * 4u);
    float *v = (float *)malloc(kv_dim * 4u);
    float *attn_out = (float *)malloc(q_dim * 4u);
    float *o_out = (float *)malloc(hs * 4u);

    ref_rmsnorm(h, (const float *)(slab + L->hc_attn_norm_off), hs, L->rms_norm_eps, norm);
    ref_dequant_q4_gemv(slab + L->q_qs_off, (const uint16_t *)(slab + L->q_sc_off),
                        gated ? q_dim * 2u : q_dim, hs, norm, q_raw, stripe_q);
    ref_dequant_q4_gemv(slab + L->k_qs_off, (const uint16_t *)(slab + L->k_sc_off), kv_dim, hs, norm, k, 0u);
    ref_dequant_q4_gemv(slab + L->v_qs_off, (const uint16_t *)(slab + L->v_sc_off), kv_dim, hs, norm, v, 0u);

    for (uint32_t head = 0u; head < n_heads; head++) {
        if (gated) {
            memcpy(q + (size_t)head * hd, q_raw + (size_t)head * 2u * hd, hd * 4u);
            memcpy(z + (size_t)head * hd, q_raw + ((size_t)head * 2u + 1u) * hd, hd * 4u);
        } else {
            memcpy(q + (size_t)head * hd, q_raw + (size_t)head * hd, hd * 4u);
        }
        if (qk_norm) ref_rmsnorm(q + (size_t)head * hd, (const float *)(slab + L->q_norm_off), hd, L->rms_norm_eps, q + (size_t)head * hd);
        ref_rope_head(q + (size_t)head * hd, rot, aux_128, aux_128 + 64u);
    }

    uint16_t *kv_k = (uint16_t *)(state_buf + L->kv_k_off);
    uint16_t *kv_v = (uint16_t *)(state_buf + L->kv_v_off);
    for (uint32_t kvh = 0u; kvh < n_kv; kvh++) {
        if (qk_norm) ref_rmsnorm(k + (size_t)kvh * hd, (const float *)(slab + L->k_norm_off), hd, L->rms_norm_eps, k + (size_t)kvh * hd);
        ref_rope_head(k + (size_t)kvh * hd, rot, aux_128, aux_128 + 64u);
        ref_vhf_pack_row(k + (size_t)kvh * hd, kv_k + ((size_t)kvh * L->kv_capacity + pos) * hd, hd);
        ref_vhf_pack_row(v + (size_t)kvh * hd, kv_v + ((size_t)kvh * L->kv_capacity + pos) * hd, hd);
    }

    uint32_t G = n_heads / n_kv;
    float *scores = (float *)malloc((size_t)(pos + 1u) * 4u);
    float *kt = (float *)malloc(hd * 4u);
    float *vt = (float *)malloc(hd * 4u);
    for (uint32_t head = 0u; head < n_heads; head++) {
        uint32_t kvh = head / G;
        const float *qh = q + (size_t)head * hd;
        float mx = -1e30f;
        for (uint32_t s = 0u; s <= pos; s++) {
            ref_vhf_unpack_row(kv_k + ((size_t)kvh * L->kv_capacity + s) * hd, kt, hd);
            double dot = 0.0;
            for (uint32_t d = 0u; d < hd; d++) dot += (double)qh[d] * (double)kt[d];
            scores[s] = (float)dot * L->attention_scale;
            if (scores[s] > mx) mx = scores[s];
        }
        double sum = 0.0;
        for (uint32_t s = 0u; s <= pos; s++) { scores[s] = expf(scores[s] - mx); sum += scores[s]; }
        float inv_s = 1.0f / (float)sum;
        float *oh = attn_out + (size_t)head * hd;
        memset(oh, 0, hd * 4u);
        for (uint32_t s = 0u; s <= pos; s++) {
            float w = scores[s] * inv_s;
            ref_vhf_unpack_row(kv_v + ((size_t)kvh * L->kv_capacity + s) * hd, vt, hd);
            for (uint32_t d = 0u; d < hd; d++) oh[d] += w * vt[d];
        }
        if (gated) {
            const float *gh = z + (size_t)head * hd;
            for (uint32_t d = 0u; d < hd; d++) oh[d] *= ref_sigmoid(gh[d]);
        }
    }
    free(scores); free(kt); free(vt);

    ref_dequant_q4_gemv(slab + L->o_qs_off, (const uint16_t *)(slab + L->o_sc_off), hs, q_dim, attn_out, o_out, stripe_o);
    for (uint32_t i = 0u; i < hs; i++) h[i] += o_out[i];

    ref_rmsnorm(h, (const float *)(slab + L->hc_ffn_norm_off), hs, L->rms_norm_eps, norm);

    float r_logits[512];
    const float *rw = (const float *)(slab + L->router_f32_off);
    for (uint32_t e = 0u; e < L->num_experts; e++) {
        double acc = 0.0;
        const float *row = rw + (size_t)e * hs;
        for (uint32_t i = 0u; i < hs; i++) acc += (double)row[i] * (double)norm[i];
        r_logits[e] = (float)acc;
    }
    const float *rb = L->router_bias_f32_off ? (const float *)(slab + L->router_bias_f32_off) : NULL;
    qwen4_route_out_t ro;
    memset(&ro, 0, sizeof(ro));
    ref_route_sigmoid_bias(r_logits, rb, L->num_experts, L->top_k, L->routed_scaling, L->router_norm_eps, &ro);
    if (ro_out) *ro_out = ro;

    float *ffn_acc = (float *)calloc(hs, 4u);
    if (L->shexp_inter > 0u) {
        float *sg = (float *)malloc(L->shexp_inter * 4u);
        float *su = (float *)malloc(L->shexp_inter * 4u);
        ref_dequant_q4_gemv(slab + L->shexp_gate_qs_off, (const uint16_t *)(slab + L->shexp_gate_sc_off), L->shexp_inter, hs, norm, sg, 0u);
        ref_dequant_q4_gemv(slab + L->shexp_up_qs_off,   (const uint16_t *)(slab + L->shexp_up_sc_off),   L->shexp_inter, hs, norm, su, 0u);
        for (uint32_t i = 0u; i < L->shexp_inter; i++) sg[i] = ref_silu(sg[i]) * su[i];
        ref_dequant_q4_gemv(slab + L->shexp_down_qs_off, (const uint16_t *)(slab + L->shexp_down_sc_off), hs, L->shexp_inter, sg, ffn_acc, 0u);
        free(sg); free(su);
    }

    float *eg = (float *)malloc(F->inter * 4u);
    float *eu = (float *)malloc(F->inter * 4u);
    float *eo = (float *)malloc(hs * 4u);
    for (uint32_t k_idx = 0u; k_idx < L->top_k; k_idx++) {
        uint32_t eid = ro.top_idx[k_idx];
        float w = ro.top_w[k_idx];
        const uint8_t *slot = F->exps_pool + (size_t)eid * F->exp_stride;
        ref_exp_gemv(F->exp_fmt,  slot,                           F->inter, hs, norm, eg);
        ref_exp_gemv(F->exp_fmt,  slot + F->gate_bytes,           F->inter, hs, norm, eu);
        for (uint32_t i = 0u; i < F->inter; i++) eg[i] = ref_silu(eg[i]) * eu[i];
        ref_exp_gemv(F->down_fmt, slot + F->gate_bytes + F->up_bytes, hs, F->inter, eg, eo);
        for (uint32_t i = 0u; i < hs; i++) ffn_acc[i] += w * eo[i];
    }
    for (uint32_t i = 0u; i < hs; i++) h[i] += ffn_acc[i];

    free(norm); free(q_raw); free(q); free(z); free(k); free(v);
    free(attn_out); free(o_out); free(ffn_acc); free(eg); free(eu); free(eo);
}

// ============================================================================
// DSP invocation wrappers
// ============================================================================
static int invoke_m8(
    const qwen4_layer_desc_t *desc, const float *aux, const float *h_in, qwen4_route_out_t *ro
) {
    uint64_t stats[4] = { 0 };
    remote_arg pra[5];
    pra[0].buf.pv = (void *)desc; pra[0].buf.nLen = sizeof(*desc);
    pra[1].buf.pv = (void *)aux;  pra[1].buf.nLen = 128u * 4u;
    pra[2].buf.pv = (void *)h_in; pra[2].buf.nLen = desc->hidden_size * 4u;
    pra[3].buf.pv = ro;           pra[3].buf.nLen = sizeof(*ro);
    pra[4].buf.pv = stats;        pra[4].buf.nLen = sizeof(stats);
    return aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(8, 3, 2), pra);
}

static int invoke_m9_or_m15(
    uint32_t method, const qwen4_moe_step_desc_t *step, const float *aux,
    qwen4_route_out_t *next_ro, float *h_out
) {
    uint64_t stats[4] = { 0 };
    float dummy = 0.0f;
    remote_arg pra[5];
    pra[0].buf.pv = (void *)step; pra[0].buf.nLen = sizeof(*step);
    pra[1].buf.pv = (void *)aux;  pra[1].buf.nLen = 128u * 4u;
    pra[2].buf.pv = next_ro;      pra[2].buf.nLen = sizeof(*next_ro);
    pra[3].buf.pv = h_out ? (void *)h_out : (void *)&dummy;
    pra[3].buf.nLen = h_out ? (step->hs * 4u) : 4u;
    pra[4].buf.pv = stats;        pra[4].buf.nLen = sizeof(stats);
    return aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(method, 2, 3), pra);
}

static int invoke_m14(const qwen4_moe_step_desc_t *step) {
    uint64_t stats[4] = { 0 };
    remote_arg pra[2];
    pra[0].buf.pv = (void *)step; pra[0].buf.nLen = sizeof(*step);
    pra[1].buf.pv = stats;        pra[1].buf.nLen = sizeof(stats);
    return aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(14, 1, 1), pra);
}

static int invoke_m16_trunk(
    const qwen4_prefill_desc_t *desc, const float *aux_b, const float *h_in, qwen4_route_out_t *ro_b
) {
    uint64_t stats[4] = { 0 };
    remote_arg pra[5];
    pra[0].buf.pv = (void *)desc;  pra[0].buf.nLen = sizeof(*desc);
    pra[1].buf.pv = (void *)aux_b; pra[1].buf.nLen = desc->batch * 128u * 4u;
    pra[2].buf.pv = (void *)h_in;  pra[2].buf.nLen = desc->batch * desc->hs * 4u;
    pra[3].buf.pv = ro_b;          pra[3].buf.nLen = desc->batch * sizeof(qwen4_route_out_t);
    pra[4].buf.pv = stats;         pra[4].buf.nLen = sizeof(stats);
    return aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(16, 3, 2), pra);
}

static int invoke_m16_moe(
    const qwen4_prefill_desc_t *desc, const qwen4_exp_group_t *groups, uint32_t n_groups,
    qwen4_route_out_t *next_ro, float *h_out
) {
    uint64_t stats[4] = { 0 };
    float dummy = 0.0f;
    remote_arg pra[4];
    pra[0].buf.pv = (void *)desc;   pra[0].buf.nLen = sizeof(*desc);
    pra[1].buf.pv = (void *)groups; pra[1].buf.nLen = n_groups * sizeof(qwen4_exp_group_t);
    if (next_ro) {
        pra[2].buf.pv = next_ro; pra[2].buf.nLen = desc->batch * sizeof(qwen4_route_out_t);
    } else if (h_out) {
        pra[2].buf.pv = h_out;   pra[2].buf.nLen = desc->batch * desc->hs * 4u;
    } else {
        pra[2].buf.pv = &dummy;  pra[2].buf.nLen = 4u;
    }
    pra[3].buf.pv = stats; pra[3].buf.nLen = sizeof(stats);
    return aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(16, 2, 2), pra);
}

static uint32_t build_groups_from_routes(
    const moe_layer_fixture_t *F, const qwen4_route_out_t *routes, uint32_t batch, uint32_t top_k,
    qwen4_exp_group_t *out_groups
) {
    uint16_t eid_to_g[512];
    for (uint32_t i = 0u; i < 512u; i++) eid_to_g[i] = 0xFFFFu;
    uint32_t n_groups = 0u;
    for (uint32_t t = 0u; t < batch; t++) {
        for (uint32_t k = 0u; k < top_k; k++) {
            uint32_t eid = routes[t].top_idx[k];
            uint16_t g = eid_to_g[eid];
            if (g == 0xFFFFu) {
                g = (uint16_t)n_groups++;
                eid_to_g[eid] = g;
                memset(&out_groups[g], 0, sizeof(out_groups[g]));
                out_groups[g].exp_dsp_va = (uint32_t)(uintptr_t)(F->exps_pool + (size_t)eid * F->exp_stride);
            }
            uint32_t pos = out_groups[g].n_toks++;
            out_groups[g].tok_idx[pos] = (uint8_t)t;
            out_groups[g].tok_k[pos]   = (uint8_t)k;
            out_groups[g].tok_w[pos]   = routes[t].top_w[k];
        }
    }
    return n_groups;
}

static void fill_step_from_route(
    qwen4_moe_step_desc_t *S, const moe_layer_fixture_t *F,
    const qwen4_route_out_t *ro, uint32_t k_start, uint32_t k_count, uint32_t total_top_k
) {
    memset(S, 0, sizeof(*S));
    S->top_k = k_count;
    S->hs = F->desc.hidden_size;
    S->hc = 1u;
    S->inter = F->inter;
    S->gate_bytes = F->gate_bytes;
    S->up_bytes = F->up_bytes;
    S->gate_is_q4k = F->exp_fmt;
    S->up_is_q4k = F->exp_fmt;
    S->down_is_q4k = F->down_fmt;
    S->total_top_k = total_top_k;
    for (uint32_t i = 0u; i < k_count; i++) {
        uint32_t k = k_start + i;
        uint32_t eid = ro->top_idx[k];
        S->exp_dsp_va[i] = (uint32_t)(uintptr_t)(F->exps_pool + (size_t)eid * F->exp_stride);
        S->top_w[i] = ro->top_w[k];
        S->exp_slot[i] = (uint8_t)k;
    }
}

typedef struct {
    step_link_t *mem;
    uint32_t dsp_va;
    int rc;
    int done;
} step_link_thr_arg_t;

static void *step_link_worker_fn(void *arg) {
    step_link_thr_arg_t *A = (step_link_thr_arg_t *)arg;
    // Method 27 in[0]: { mailbox_dsp_va, last_seq, idle_limit_ticks } (12 bytes!)
    uint32_t params[3] = { A->dsp_va, 0u, 0x7FFFFFFFu };
    remote_arg pra[1];
    pra[0].buf.pv = params; pra[0].buf.nLen = sizeof(params);
    A->rc = aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(27, 1, 0), pra);
    __atomic_store_n(&A->done, 1, __ATOMIC_RELEASE);
    return NULL;
}

static int step_link_wait_seq(step_link_t *sl, step_link_thr_arg_t *warg, uint32_t seq) {
    for (uint32_t iter = 0u; iter < 5000000u; iter++) {
        if (__atomic_load_n(&sl->done_seq, __ATOMIC_ACQUIRE) == seq) return 0;
        if (__atomic_load_n(&warg->done, __ATOMIC_ACQUIRE) != 0) {
            fprintf(stderr, "step_link worker exited prematurely rc=%d\n", warg->rc);
            return -1;
        }
        usleep(10);
    }
    fprintf(stderr, "step_link timed out waiting for seq=%u\n", seq);
    return -2;
}

// ============================================================================
// Test 2a: MiniCPM5-15B REAL shape (hs=2048, inter=512, 160/16, 32/2, hd=128)
//          Mixed Q4+Q3 oracle + M14/M15 split 0-bit exact + step_link n_sync=16
//          + tiled DSP top-2 argmax
// ============================================================================
static int test_minicpm5_oracle_split(void) {
    const uint32_t hs = 2048u, n_heads = 32u, n_kv = 2u, hd = 128u, rot = 128u;
    const uint32_t n_exp = 160u, top_k = 16u, inter = 512u, shexp_inter = 512u;
    const uint32_t kv_cap = 16u;
    const float attn_scale = 1.0f / sqrtf((float)hd);

    size_t kv_tensor_bytes = (size_t)n_kv * kv_cap * hd * 2u;
    size_t l1_k_off = 0u;
    size_t l1_v_off = align_up_sz(l1_k_off + kv_tensor_bytes, 128u);
    size_t l2_k_off = align_up_sz(l1_v_off + kv_tensor_bytes, 128u);
    size_t l2_v_off = align_up_sz(l2_k_off + kv_tensor_bytes, 128u);
    size_t state_bytes = align_up_sz(l2_v_off + kv_tensor_bytes, 4096u);

    moe_layer_fixture_t L1, L2;
    build_moe_layer_fixture(
        &L1, hs, n_heads, n_kv, hd, rot, 1u, 0u, attn_scale,
        n_exp, top_k, inter, shexp_inter, 1u, 3.66f, 1e-20f,
        EXP_FMT_Q4_STRIPE, EXP_FMT_Q4_STRIPE,
        kv_cap, (uint32_t)l1_k_off, (uint32_t)l1_v_off, 0x2001ULL
    );
    build_moe_layer_fixture(
        &L2, hs, n_heads, n_kv, hd, rot, 1u, 0u, attn_scale,
        n_exp, top_k, inter, shexp_inter, 1u, 3.66f, 1e-20f,
        EXP_FMT_Q3_STRIPE, EXP_FMT_Q3_STRIPE,
        kv_cap, (uint32_t)l2_k_off, (uint32_t)l2_v_off, 0x2002ULL
    );

    rng_t r = { 0x2099ULL };
    const uint32_t NT = 2u;
    float *h_in = (float *)xalloc_aligned(128u, (size_t)NT * hs * 4u);
    float *aux  = (float *)xalloc_aligned(128u, (size_t)NT * 128u * 4u);
    for (uint32_t t = 0u; t < NT; t++) {
        for (uint32_t c = 0u; c < hs; c++) h_in[(size_t)t * hs + c] = rng_f32(&r, 0.7f);
        ref_fill_rope_aux(aux + (size_t)t * 128u, rot, 5000000.0f, t);
    }

    uint8_t *st_seq = (uint8_t *)xalloc_low32(state_bytes);
    uint8_t *st_ref = (uint8_t *)xalloc_aligned(4096u, state_bytes);
    float *h_seq = (float *)xalloc_aligned(128u, (size_t)NT * hs * 4u);
    float *h_ref = (float *)xalloc_aligned(128u, (size_t)NT * hs * 4u);
    for (uint32_t t = 0u; t < NT; t++) {
        qwen4_layer_desc_t d1 = L1.desc; d1.pos = t; d1.state_dsp_va = (uint32_t)(uintptr_t)st_seq;
        qwen4_layer_desc_t d2 = L2.desc; d2.pos = t; d2.state_dsp_va = (uint32_t)(uintptr_t)st_seq;
        qwen4_route_out_t ro1, ro2, dro;
        if (invoke_m8(&d1, aux + (size_t)t * 128u, h_in + (size_t)t * hs, &ro1) != 0) return 10;
        qwen4_moe_step_desc_t s1, s2;
        fill_step_from_route(&s1, &L1, &ro1, 0u, top_k, top_k); s1.has_next_layer = 1u; s1.next_layer = d2;
        if (invoke_m9_or_m15(9u, &s1, aux + (size_t)t * 128u, &ro2, NULL) != 0) return 11;
        fill_step_from_route(&s2, &L2, &ro2, 0u, top_k, top_k); s2.return_h_streams = 1u;
        if (invoke_m9_or_m15(9u, &s2, aux + (size_t)t * 128u, &dro, h_seq + (size_t)t * hs) != 0) return 12;

        memcpy(h_ref + (size_t)t * hs, h_in + (size_t)t * hs, hs * 4u);
        ref_run_moe_layer_b1(&L1, t, aux + (size_t)t * 128u, h_ref + (size_t)t * hs, st_ref, NULL);
        ref_run_moe_layer_b1(&L2, t, aux + (size_t)t * 128u, h_ref + (size_t)t * hs, st_ref, NULL);
    }
    float ma, rl2, cs;
    vec_metrics(h_ref, h_seq, (size_t)NT * hs, &ma, &rl2, &cs);
    if (cs < 0.9990f || rl2 > 4e-2f) {
        fprintf(stderr, "MINICPM5 2-LAYER MIXED Q4+Q3 ORACLE FAIL cos=%.6f rel_l2=%g max_abs=%g\n", cs, rl2, ma);
        return 13;
    }

    // M14 + M15 split (6 hits + 10 misses on Q4 L1, 7 hits + 9 misses on Q3 L2) == 0-BIT EXACT vs M9!
    {
        uint8_t *st_split = (uint8_t *)xalloc_low32(state_bytes);
        float *h_split = (float *)xalloc_aligned(128u, hs * 4u);
        qwen4_layer_desc_t d1 = L1.desc; d1.pos = 0u; d1.state_dsp_va = (uint32_t)(uintptr_t)st_split;
        qwen4_layer_desc_t d2 = L2.desc; d2.pos = 0u; d2.state_dsp_va = (uint32_t)(uintptr_t)st_split;
        qwen4_route_out_t ro1, ro2, dro;
        if (invoke_m8(&d1, aux, h_in, &ro1) != 0) return 14;
        qwen4_moe_step_desc_t s1h, s1m, s2h, s2m;
        fill_step_from_route(&s1h, &L1, &ro1, 0u, 6u, top_k);
        fill_step_from_route(&s1m, &L1, &ro1, 6u, 10u, top_k);
        s1m.has_next_layer = 1u; s1m.next_layer = d2;
        if (invoke_m14(&s1h) != 0) return 15;
        if (invoke_m9_or_m15(15u, &s1m, aux, &ro2, NULL) != 0) return 16;
        fill_step_from_route(&s2h, &L2, &ro2, 0u, 7u, top_k);
        fill_step_from_route(&s2m, &L2, &ro2, 7u, 9u, top_k);
        s2m.return_h_streams = 1u;
        if (invoke_m14(&s2h) != 0) return 17;
        if (invoke_m9_or_m15(15u, &s2m, aux, &dro, h_split) != 0) return 18;
        if (check_bit_exact_f32(h_seq, h_split, hs, "MiniCPM5 M14+M15 split vs M9") != 0) return 19;
        xfree_low32(st_split, state_bytes);
        free(h_split);
    }

    // Method 27 step_link with n_sync = 16 VAs == 0-BIT EXACT vs M9!
    {
        uint8_t *st_sl = (uint8_t *)xalloc_low32(state_bytes);
        float *h_sl = (float *)xalloc_aligned(128u, hs * 4u);
        qwen4_layer_desc_t d1 = L1.desc; d1.pos = 0u; d1.state_dsp_va = (uint32_t)(uintptr_t)st_sl;
        qwen4_layer_desc_t d2 = L2.desc; d2.pos = 0u; d2.state_dsp_va = (uint32_t)(uintptr_t)st_sl;
        qwen4_route_out_t ro1, ro2;
        // Run Method 8 BEFORE starting step_link worker so single-host g_ctx has no concurrent access!
        if (invoke_m8(&d1, aux, h_in, &ro1) != 0) return 21;

        step_link_t *sl = (step_link_t *)xalloc_low32(sizeof(step_link_t));
        step_link_thr_arg_t warg = { sl, (uint32_t)(uintptr_t)sl, 0, 0 };
        pthread_t th;
        if (pthread_create(&th, NULL, step_link_worker_fn, &warg) != 0) return 20;

        qwen4_moe_step_desc_t s1, s2;
        fill_step_from_route(&s1, &L1, &ro1, 0u, top_k, top_k);
        s1.has_next_layer = 1u; s1.next_layer = d2;
        sl->method = 9u;
        sl->n_sync = 16u;
        sl->sync_bytes = L1.gate_bytes + L1.up_bytes + L1.down_bytes;
        for (uint32_t k = 0u; k < 16u; k++) sl->sync_va[k] = s1.exp_dsp_va[k];
        memcpy(sl->aux, aux, 128u * 4u);
        sl->step = s1;
        __atomic_store_n(&sl->cmd_seq, 1u, __ATOMIC_RELEASE);
        if (step_link_wait_seq(sl, &warg, 1u) != 0 || sl->rc != 0) return 22;
        ro2 = sl->route;

        fill_step_from_route(&s2, &L2, &ro2, 0u, top_k, top_k);
        s2.return_h_streams = 1u;
        sl->method = 9u;
        sl->n_sync = 16u;
        sl->sync_bytes = L2.gate_bytes + L2.up_bytes + L2.down_bytes;
        for (uint32_t k = 0u; k < 16u; k++) sl->sync_va[k] = s2.exp_dsp_va[k];
        memcpy(sl->aux, aux, 128u * 4u);
        sl->step = s2;
        __atomic_store_n(&sl->cmd_seq, 2u, __ATOMIC_RELEASE);
        if (step_link_wait_seq(sl, &warg, 2u) != 0 || sl->rc != 0) return 23;
        memcpy(h_sl, sl->h_out, hs * 4u);

        sl->method = STEP_LINK_STOP;
        __atomic_store_n(&sl->cmd_seq, 3u, __ATOMIC_RELEASE);
        pthread_join(th, NULL);
        if (warg.rc != 0) return 24;
        if (check_bit_exact_f32(h_seq, h_sl, hs, "MiniCPM5 step_link n_sync=16 vs M9") != 0) return 25;
        xfree_low32(sl, sizeof(step_link_t));
        xfree_low32(st_sl, state_bytes);
        free(h_sl);
    }

    if (test_step_link_mixed_per_slot_sync() != 0) return 26;

    // Tiled DSP top-2 argmax (Method 3 B=1 vs Method 10 B=2, striped Q4 lm_head)
    {
        const uint32_t vocab = 2048u;
        uint32_t lm_sc_off = 0u;
        size_t lm_bytes = q4_soa_bytes(vocab, hs, &lm_sc_off);
        uint8_t *lm_w = (uint8_t *)xalloc_low32(lm_bytes);
        fill_q4_soa(lm_w, vocab, hs, &r, 0.04f);
        for (uint32_t row = 0u; row < vocab; row++) {
            uint8_t *rp = lm_w + (size_t)row * (hs >> 1);
            q4_stripe_rearrange_row(rp, rp, hs);
        }
        aegon_top2_t t2_b1[2], t2_b2[2];
        memset(t2_b1, 0, sizeof(t2_b1));
        memset(t2_b2, 0, sizeof(t2_b2));
        uint32_t dummy = 0u;
        uint64_t lm_stats[4] = { 0 };
        for (uint32_t t = 0u; t < 2u; t++) {
            uint32_t params[8] = {
                vocab, hs, lm_sc_off, 1u, (uint32_t)(uintptr_t)lm_w, 0xFFFFFFFFu, 0u,
                AEGON_GEMV_FLAG_TOP2 | AEGON_GEMV_FLAG_STRIPE
            };
            remote_arg pra[5];
            pra[0].buf.pv = &dummy; pra[0].buf.nLen = 4u;
            pra[1].buf.pv = h_seq + (size_t)t * hs; pra[1].buf.nLen = hs * 4u;
            pra[2].buf.pv = params; pra[2].buf.nLen = sizeof(params);
            pra[3].buf.pv = &t2_b1[t]; pra[3].buf.nLen = sizeof(aegon_top2_t);
            pra[4].buf.pv = lm_stats; pra[4].buf.nLen = sizeof(lm_stats);
            if (aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(3, 3, 2), pra) != 0) return 53;
        }
        {
            uint32_t params[8] = {
                vocab, hs, lm_sc_off, 2u, (uint32_t)(uintptr_t)lm_w, 0u, 0u,
                AEGON_GEMV_FLAG_TOP2 | AEGON_GEMV_FLAG_STRIPE
            };
            remote_arg pra[5];
            pra[0].buf.pv = &dummy; pra[0].buf.nLen = 4u;
            pra[1].buf.pv = h_seq; pra[1].buf.nLen = 2u * hs * 4u;
            pra[2].buf.pv = params; pra[2].buf.nLen = sizeof(params);
            pra[3].buf.pv = t2_b2; pra[3].buf.nLen = 2u * sizeof(aegon_top2_t);
            pra[4].buf.pv = lm_stats; pra[4].buf.nLen = sizeof(lm_stats);
            if (aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(10, 3, 2), pra) != 0) return 54;
        }
        if (memcmp(t2_b1, t2_b2, sizeof(t2_b1)) != 0) return 55;
        float *full_logits = (float *)xalloc_aligned(128u, vocab * 4u);
        uint32_t params[8] = { vocab, hs, lm_sc_off, 1u, (uint32_t)(uintptr_t)lm_w, 0xFFFFFFFFu, 0u, AEGON_GEMV_FLAG_STRIPE };
        remote_arg pra[5];
        pra[0].buf.pv = &dummy; pra[0].buf.nLen = 4u;
        pra[1].buf.pv = h_seq; pra[1].buf.nLen = hs * 4u;
        pra[2].buf.pv = params; pra[2].buf.nLen = sizeof(params);
        pra[3].buf.pv = full_logits; pra[3].buf.nLen = vocab * 4u;
        pra[4].buf.pv = lm_stats; pra[4].buf.nLen = sizeof(lm_stats);
        if (aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(3, 3, 2), pra) != 0) return 56;
        uint32_t best_id = 0u;
        float best_val = -1e38f;
        for (uint32_t v = 0u; v < vocab; v++) {
            if (full_logits[v] > best_val) { best_val = full_logits[v]; best_id = v; }
        }
        uint32_t best_val_bits = 0u;
        memcpy(&best_val_bits, &best_val, 4u);
        if (t2_b1[0].best_id != best_id || t2_b1[0].best_bits != best_val_bits) return 57;
        free(full_logits);
        xfree_low32(lm_w, lm_bytes);
    }

    free(h_in); free(aux); free(h_seq); free(h_ref); free(st_ref);
    xfree_low32(st_seq, state_bytes);
    free_moe_layer_fixture(&L1); free_moe_layer_fixture(&L2);
    printf("MINICPM5_ORACLE_SPLIT PASS: real 15B shape Q4+Q3 oracle (cos=%.6f, rel_l2=%.5f), M14+M15 split 0-bit exact, step_link n_sync=16 0-bit exact, tiled top-2 exact\n", cs, rl2);
    return 0;
}

// ============================================================================
// Test 2b: MiniCPM5-15B REAL shape B=2, 3, 4 verify 0-bit exact + commit_verify rollback
// ============================================================================
static int test_minicpm5_verify_b2_b4(void) {
    const uint32_t hs = 2048u, n_heads = 32u, n_kv = 2u, hd = 128u, rot = 128u;
    const uint32_t n_exp = 160u, top_k = 16u, inter = 512u, shexp_inter = 512u;
    const uint32_t kv_cap = 16u;
    const float attn_scale = 1.0f / sqrtf((float)hd);

    size_t kv_tensor_bytes = (size_t)n_kv * kv_cap * hd * 2u;
    size_t l1_k_off = 0u;
    size_t l1_v_off = align_up_sz(l1_k_off + kv_tensor_bytes, 128u);
    size_t l2_k_off = align_up_sz(l1_v_off + kv_tensor_bytes, 128u);
    size_t l2_v_off = align_up_sz(l2_k_off + kv_tensor_bytes, 128u);
    size_t state_bytes = align_up_sz(l2_v_off + kv_tensor_bytes, 4096u);

    moe_layer_fixture_t L1, L2;
    build_moe_layer_fixture(
        &L1, hs, n_heads, n_kv, hd, rot, 1u, 0u, attn_scale,
        n_exp, top_k, inter, shexp_inter, 1u, 3.66f, 1e-20f,
        EXP_FMT_Q4_STRIPE, EXP_FMT_Q4_STRIPE,
        kv_cap, (uint32_t)l1_k_off, (uint32_t)l1_v_off, 0x2101ULL
    );
    build_moe_layer_fixture(
        &L2, hs, n_heads, n_kv, hd, rot, 1u, 0u, attn_scale,
        n_exp, top_k, inter, shexp_inter, 1u, 3.66f, 1e-20f,
        EXP_FMT_Q3_STRIPE, EXP_FMT_Q3_STRIPE,
        kv_cap, (uint32_t)l2_k_off, (uint32_t)l2_v_off, 0x2102ULL
    );

    rng_t r = { 0x2199ULL };
    float *h_in = (float *)xalloc_aligned(128u, 6u * hs * 4u);
    float *aux  = (float *)xalloc_aligned(128u, 6u * 128u * 4u);
    for (uint32_t t = 0u; t < 6u; t++) {
        for (uint32_t c = 0u; c < hs; c++) h_in[(size_t)t * hs + c] = rng_f32(&r, 0.7f);
        ref_fill_rope_aux(aux + (size_t)t * 128u, rot, 5000000.0f, t);
    }

    uint8_t *st_seq = (uint8_t *)xalloc_low32(state_bytes);
    float *h_seq = (float *)xalloc_aligned(128u, 4u * hs * 4u);
    qwen4_route_out_t seq_ro1[4], seq_ro2[4];
    for (uint32_t t = 0u; t < 4u; t++) {
        qwen4_layer_desc_t d1 = L1.desc; d1.pos = t; d1.state_dsp_va = (uint32_t)(uintptr_t)st_seq;
        qwen4_layer_desc_t d2 = L2.desc; d2.pos = t; d2.state_dsp_va = (uint32_t)(uintptr_t)st_seq;
        qwen4_route_out_t ro1, ro2, dro;
        if (invoke_m8(&d1, aux + (size_t)t * 128u, h_in + (size_t)t * hs, &ro1) != 0) return 29;
        seq_ro1[t] = ro1;
        qwen4_moe_step_desc_t s1, s2;
        fill_step_from_route(&s1, &L1, &ro1, 0u, top_k, top_k); s1.has_next_layer = 1u; s1.next_layer = d2;
        if (invoke_m9_or_m15(9u, &s1, aux + (size_t)t * 128u, &ro2, NULL) != 0) return 30;
        seq_ro2[t] = ro2;
        fill_step_from_route(&s2, &L2, &ro2, 0u, top_k, top_k); s2.return_h_streams = 1u;
        if (invoke_m9_or_m15(9u, &s2, aux + (size_t)t * 128u, &dro, h_seq + (size_t)t * hs) != 0) return 31;
    }

    qwen4_exp_group_t *groups = (qwen4_exp_group_t *)xalloc_aligned(128u, 256u * sizeof(qwen4_exp_group_t));
    for (uint32_t B = 2u; B <= 4u; B++) {
        uint8_t *st_bat = (uint8_t *)xalloc_low32(state_bytes);
        float *h_bat = (float *)xalloc_aligned(128u, (size_t)B * hs * 4u);
        qwen4_route_out_t ro1_b[4], ro2_b[4];

        qwen4_prefill_desc_t td;
        memset(&td, 0, sizeof(td));
        td.op_code = 0u; td.batch = B; td.flags = 1u; td.hs = hs; td.hc = 1u; td.inter = inter; td.top_k = top_k;
        td.layer = L1.desc; td.layer.pos = 0u; td.layer.state_dsp_va = (uint32_t)(uintptr_t)st_bat;
        if (invoke_m16_trunk(&td, aux, h_in, ro1_b) != 0) return 32;
        for (uint32_t t = 0u; t < B; t++) {
            if (memcmp(&ro1_b[t], &seq_ro1[t], sizeof(qwen4_route_out_t)) != 0) return 33;
        }

        uint32_t ng1 = build_groups_from_routes(&L1, ro1_b, B, top_k, groups);
        uint32_t split1 = ng1 / 2u;
        qwen4_prefill_desc_t md1a, md1b;
        memset(&md1a, 0, sizeof(md1a));
        md1a.op_code = 1u; md1a.batch = B; md1a.flags = Q4P_FLAG_EXP_Q4_STRIPE | 1u;
        md1a.hs = hs; md1a.hc = 1u; md1a.inter = inter;
        md1a.gate_bytes = L1.gate_bytes; md1a.up_bytes = L1.up_bytes;
        md1a.n_groups = split1; md1a.top_k = top_k;
        if (invoke_m16_moe(&md1a, groups, split1, NULL, NULL) != 0) return 34;

        memset(&md1b, 0, sizeof(md1b));
        md1b.op_code = 1u; md1b.batch = B; md1b.flags = Q4P_FLAG_EXP_Q4_STRIPE | 2u | 16u;
        md1b.hs = hs; md1b.hc = 1u; md1b.inter = inter;
        md1b.gate_bytes = L1.gate_bytes; md1b.up_bytes = L1.up_bytes;
        md1b.n_groups = ng1 - split1; md1b.top_k = top_k;
        md1b.layer = L2.desc; md1b.layer.pos = 0u; md1b.layer.state_dsp_va = (uint32_t)(uintptr_t)st_bat;
        if (invoke_m16_moe(&md1b, groups + split1, ng1 - split1, ro2_b, NULL) != 0) return 35;
        for (uint32_t t = 0u; t < B; t++) {
            if (memcmp(&ro2_b[t], &seq_ro2[t], sizeof(qwen4_route_out_t)) != 0) return 36;
        }

        // Layer 2 (Q3): leave 2 groups (< 4!) in final chunk to verify row-sliced fallback is 0-bit exact!
        uint32_t ng2 = build_groups_from_routes(&L2, ro2_b, B, top_k, groups);
        uint32_t split2 = (ng2 > 2u) ? (ng2 - 2u) : 0u;
        if (split2 > 0u) {
            qwen4_prefill_desc_t md2a;
            memset(&md2a, 0, sizeof(md2a));
            md2a.op_code = 1u; md2a.batch = B; md2a.flags = Q4P_FLAG_EXP_Q3_STRIPE | 1u;
            md2a.hs = hs; md2a.hc = 1u; md2a.inter = inter;
            md2a.gate_bytes = L2.gate_bytes; md2a.up_bytes = L2.up_bytes;
            md2a.n_groups = split2; md2a.top_k = top_k;
            if (invoke_m16_moe(&md2a, groups, split2, NULL, NULL) != 0) return 37;
        }
        qwen4_prefill_desc_t md2b;
        memset(&md2b, 0, sizeof(md2b));
        md2b.op_code = 1u; md2b.batch = B;
        md2b.flags = Q4P_FLAG_EXP_Q3_STRIPE | (split2 == 0u ? 1u : 0u) | 2u | 4u;
        md2b.hs = hs; md2b.hc = 1u; md2b.inter = inter;
        md2b.gate_bytes = L2.gate_bytes; md2b.up_bytes = L2.up_bytes;
        md2b.n_groups = ng2 - split2; md2b.top_k = top_k;
        if (invoke_m16_moe(&md2b, groups + split2, ng2 - split2, NULL, h_bat) != 0) return 38;

        char lbl[64];
        snprintf(lbl, sizeof(lbl), "MiniCPM5 B=%u verify vs seq", B);
        if (check_bit_exact_f32(h_seq, h_bat, (size_t)B * hs, lbl) != 0) return 39;
        if (B == 4u) {
            if (check_bit_exact_bytes(st_seq, st_bat, state_bytes, "MiniCPM5 B=4 Vhf KV state") != 0) return 40;
            // Rollback at keep=2: overwrite pos=2 with token 5, must match clean [0, 1, 5] 0-BIT EXACT!
            float *h_rb = (float *)xalloc_aligned(128u, hs * 4u);
            float *h_cl = (float *)xalloc_aligned(128u, hs * 4u);
            uint8_t *st_cl = (uint8_t *)xalloc_low32(state_bytes);
            for (uint32_t p = 0u; p < 3u; p++) {
                uint32_t src_t = (p < 2u) ? p : 5u;
                qwen4_layer_desc_t d1 = L1.desc; d1.pos = p; d1.state_dsp_va = (uint32_t)(uintptr_t)st_cl;
                qwen4_layer_desc_t d2 = L2.desc; d2.pos = p; d2.state_dsp_va = (uint32_t)(uintptr_t)st_cl;
                qwen4_route_out_t r1, r2, dro;
                if (invoke_m8(&d1, aux + (size_t)p * 128u, h_in + (size_t)src_t * hs, &r1) != 0) return 41;
                qwen4_moe_step_desc_t s1, s2;
                fill_step_from_route(&s1, &L1, &r1, 0u, top_k, top_k); s1.has_next_layer = 1u; s1.next_layer = d2;
                if (invoke_m9_or_m15(9u, &s1, aux + (size_t)p * 128u, &r2, NULL) != 0) return 42;
                fill_step_from_route(&s2, &L2, &r2, 0u, top_k, top_k); s2.return_h_streams = 1u;
                if (invoke_m9_or_m15(9u, &s2, aux + (size_t)p * 128u, &dro, h_cl) != 0) return 43;
            }
            {
                qwen4_layer_desc_t d1 = L1.desc; d1.pos = 2u; d1.state_dsp_va = (uint32_t)(uintptr_t)st_bat;
                qwen4_layer_desc_t d2 = L2.desc; d2.pos = 2u; d2.state_dsp_va = (uint32_t)(uintptr_t)st_bat;
                qwen4_route_out_t r1, r2, dro;
                if (invoke_m8(&d1, aux + 2u * 128u, h_in + 5u * hs, &r1) != 0) return 44;
                qwen4_moe_step_desc_t s1, s2;
                fill_step_from_route(&s1, &L1, &r1, 0u, top_k, top_k); s1.has_next_layer = 1u; s1.next_layer = d2;
                if (invoke_m9_or_m15(9u, &s1, aux + 2u * 128u, &r2, NULL) != 0) return 45;
                fill_step_from_route(&s2, &L2, &r2, 0u, top_k, top_k); s2.return_h_streams = 1u;
                if (invoke_m9_or_m15(9u, &s2, aux + 2u * 128u, &dro, h_rb) != 0) return 46;
            }
            if (check_bit_exact_f32(h_cl, h_rb, hs, "MiniCPM5 commit_verify keep=2 rollback") != 0) return 47;
            xfree_low32(st_cl, state_bytes);
            free(h_rb); free(h_cl);
        }
        xfree_low32(st_bat, state_bytes);
        free(h_bat);
    }

    free(groups); free(h_in); free(aux); free(h_seq);
    xfree_low32(st_seq, state_bytes);
    free_moe_layer_fixture(&L1); free_moe_layer_fixture(&L2);
    printf("MINICPM5_VERIFY_B2_B4 PASS: real 15B shape B=2,3,4 verify (2-chunk + <4 row-sliced tail) 0-bit exact + KV state byte-exact + commit_verify rollback 0-bit exact\n");
    return 0;
}

// ============================================================================
// Test 2c: Non-canonical prefill (B=20, top_k=16, hs=2048 -> 2560 KB > 2480 KB
//          scratch => triggers use_canonical=0 row-sliced accumulation!)
// ============================================================================
static int test_minicpm5_prefill_noncanon(void) {
    // Keep hs=2048 & top_k=16 so B=20 triggers the exact real non-canonical L2 threshold
    // (20 * 16 * 2048 * 4 = 2560 KB > 2480 KB), using inter=512 (Q3_G32) and 1 layer (compact n_exp=32).
    const uint32_t hs = 2048u, n_heads = 16u, n_kv = 2u, hd = 128u, rot = 128u;
    const uint32_t n_exp = 32u, top_k = 16u, inter = 512u, shexp_inter = 512u;
    const uint32_t kv_cap = 32u, B = 20u;
    const float attn_scale = 1.0f / sqrtf((float)hd);

    size_t kv_tensor_bytes = (size_t)n_kv * kv_cap * hd * 2u;
    size_t k_off = 0u;
    size_t v_off = align_up_sz(kv_tensor_bytes, 128u);
    size_t state_bytes = align_up_sz(v_off + kv_tensor_bytes, 4096u);

    moe_layer_fixture_t L;
    build_moe_layer_fixture(
        &L, hs, n_heads, n_kv, hd, rot, 1u, 0u, attn_scale,
        n_exp, top_k, inter, shexp_inter, 1u, 3.66f, 1e-20f,
        EXP_FMT_Q3_STRIPE, EXP_FMT_Q3_STRIPE,
        kv_cap, (uint32_t)k_off, (uint32_t)v_off, 0x2201ULL
    );

    rng_t r = { 0x2299ULL };
    float *h_in = (float *)xalloc_aligned(128u, (size_t)B * hs * 4u);
    float *aux  = (float *)xalloc_aligned(128u, (size_t)B * 128u * 4u);
    for (uint32_t t = 0u; t < B; t++) {
        for (uint32_t c = 0u; c < hs; c++) h_in[(size_t)t * hs + c] = rng_f32(&r, 0.7f);
        ref_fill_rope_aux(aux + (size_t)t * 128u, rot, 5000000.0f, t);
    }

    uint8_t *st_seq = (uint8_t *)xalloc_low32(state_bytes);
    float *h_seq = (float *)xalloc_aligned(128u, (size_t)B * hs * 4u);
    for (uint32_t t = 0u; t < B; t++) {
        qwen4_layer_desc_t d = L.desc; d.pos = t; d.state_dsp_va = (uint32_t)(uintptr_t)st_seq;
        qwen4_route_out_t ro, dro;
        if (invoke_m8(&d, aux + (size_t)t * 128u, h_in + (size_t)t * hs, &ro) != 0) return 48;
        qwen4_moe_step_desc_t s;
        fill_step_from_route(&s, &L, &ro, 0u, top_k, top_k); s.return_h_streams = 1u;
        if (invoke_m9_or_m15(9u, &s, aux + (size_t)t * 128u, &dro, h_seq + (size_t)t * hs) != 0) return 49;
    }

    uint8_t *st_p20 = (uint8_t *)xalloc_low32(state_bytes);
    float *h_p20 = (float *)xalloc_aligned(128u, (size_t)B * hs * 4u);
    qwen4_route_out_t ro_b[32];
    qwen4_exp_group_t *groups = (qwen4_exp_group_t *)xalloc_aligned(128u, 64u * sizeof(qwen4_exp_group_t));

    qwen4_prefill_desc_t td;
    memset(&td, 0, sizeof(td));
    td.op_code = 0u; td.batch = B; td.flags = 1u; td.hs = hs; td.hc = 1u; td.inter = inter; td.top_k = top_k;
    td.layer = L.desc; td.layer.pos = 0u; td.layer.state_dsp_va = (uint32_t)(uintptr_t)st_p20;
    if (invoke_m16_trunk(&td, aux, h_in, ro_b) != 0) return 50;

    uint32_t ng = build_groups_from_routes(&L, ro_b, B, top_k, groups);
    qwen4_prefill_desc_t md;
    memset(&md, 0, sizeof(md));
    md.op_code = 1u; md.batch = B; md.flags = Q4P_FLAG_EXP_Q3_STRIPE | 1u | 2u | 4u;
    md.hs = hs; md.hc = 1u; md.inter = inter;
    md.gate_bytes = L.gate_bytes; md.up_bytes = L.up_bytes;
    md.n_groups = ng; md.top_k = top_k;
    if (invoke_m16_moe(&md, groups, ng, NULL, h_p20) != 0) return 51;

    float ma, rl2, cs;
    vec_metrics(h_seq, h_p20, (size_t)B * hs, &ma, &rl2, &cs);
    if (cs < 0.99999f || rl2 > 1e-4f) {
        fprintf(stderr, "NONCANON B=20 PREFILL FAIL cos=%.6f rel_l2=%g max_abs=%g\n", cs, rl2, ma);
        return 52;
    }

    free(groups); free(h_in); free(aux); free(h_seq); free(h_p20);
    xfree_low32(st_seq, state_bytes); xfree_low32(st_p20, state_bytes);
    free_moe_layer_fixture(&L);
    printf("MINICPM5_PREFILL_NONCANON PASS: B=20 top_k=16 hs=2048 non-canonical fallback (ng=%u, cos=%.6f, rel_l2=%.6g)\n", ng, cs, rl2);
    return 0;
}

// ============================================================================
// Test 3: LFM2.5-8B generic MoE shape (32 experts, top_k=4, inter=1792,
//         shexp_inter=0, ungated attn, no qk_norm, Q4 + mixed Q3-in/Q4-down)
// ============================================================================
static int test_lfm25_8b(void) {
    const uint32_t hs = 2048u, n_heads = 32u, n_kv = 8u, hd = 64u, rot = 64u;
    const uint32_t n_exp = 32u, top_k = 4u, inter = 1792u, shexp_inter = 0u;
    const uint32_t kv_cap = 16u;
    const float attn_scale = 1.0f / sqrtf((float)hd);

    size_t kv_tensor_bytes = (size_t)n_kv * kv_cap * hd * 2u;
    size_t l0_k_off = 0u;
    size_t l0_v_off = align_up_sz(l0_k_off + kv_tensor_bytes, 128u);
    size_t l1_k_off = align_up_sz(l0_v_off + kv_tensor_bytes, 128u);
    size_t l1_v_off = align_up_sz(l1_k_off + kv_tensor_bytes, 128u);
    size_t state_bytes = align_up_sz(l1_v_off + kv_tensor_bytes, 4096u);

    moe_layer_fixture_t L0, L1;
    build_moe_layer_fixture(
        &L0, hs, n_heads, n_kv, hd, rot, 0u, 0u, attn_scale,
        n_exp, top_k, inter, shexp_inter, 0u, 1.0f, 1e-20f,
        EXP_FMT_Q4_STRIPE, EXP_FMT_Q4_STRIPE,
        kv_cap, (uint32_t)l0_k_off, (uint32_t)l0_v_off, 0x3001ULL
    );
    build_moe_layer_fixture(
        &L1, hs, n_heads, n_kv, hd, rot, 0u, 0u, attn_scale,
        n_exp, top_k, inter, shexp_inter, 1u, 1.0f, 1e-20f,
        EXP_FMT_Q3_STRIPE, EXP_FMT_Q4_STRIPE,
        kv_cap, (uint32_t)l1_k_off, (uint32_t)l1_v_off, 0x3002ULL
    );

    rng_t r = { 0x3099ULL };
    const uint32_t B = 4u;
    float *h_in = (float *)xalloc_aligned(128u, (size_t)B * hs * 4u);
    float *aux  = (float *)xalloc_aligned(128u, (size_t)B * 128u * 4u);
    for (uint32_t t = 0u; t < B; t++) {
        for (uint32_t c = 0u; c < hs; c++) h_in[(size_t)t * hs + c] = rng_f32(&r, 0.7f);
        ref_fill_rope_aux(aux + (size_t)t * 128u, rot, 1000000.0f, t);
    }

    uint8_t *st_seq = (uint8_t *)xalloc_low32(state_bytes);
    uint8_t *st_ref = (uint8_t *)xalloc_aligned(4096u, state_bytes);
    float *h_seq = (float *)xalloc_aligned(128u, (size_t)B * hs * 4u);
    float *h_ref = (float *)xalloc_aligned(128u, (size_t)B * hs * 4u);
    for (uint32_t t = 0u; t < B; t++) {
        qwen4_layer_desc_t d0 = L0.desc; d0.pos = t; d0.state_dsp_va = (uint32_t)(uintptr_t)st_seq;
        qwen4_layer_desc_t d1 = L1.desc; d1.pos = t; d1.state_dsp_va = (uint32_t)(uintptr_t)st_seq;
        qwen4_route_out_t ro0, ro1, dro;
        if (invoke_m8(&d0, aux + (size_t)t * 128u, h_in + (size_t)t * hs, &ro0) != 0) return 60;
        qwen4_moe_step_desc_t s0, s1;
        fill_step_from_route(&s0, &L0, &ro0, 0u, top_k, top_k); s0.has_next_layer = 1u; s0.next_layer = d1;
        if (invoke_m9_or_m15(9u, &s0, aux + (size_t)t * 128u, &ro1, NULL) != 0) return 61;
        fill_step_from_route(&s1, &L1, &ro1, 0u, top_k, top_k); s1.return_h_streams = 1u;
        if (invoke_m9_or_m15(9u, &s1, aux + (size_t)t * 128u, &dro, h_seq + (size_t)t * hs) != 0) return 62;

        if (t < 2u) {
            memcpy(h_ref + (size_t)t * hs, h_in + (size_t)t * hs, hs * 4u);
            ref_run_moe_layer_b1(&L0, t, aux + (size_t)t * 128u, h_ref + (size_t)t * hs, st_ref, NULL);
            ref_run_moe_layer_b1(&L1, t, aux + (size_t)t * 128u, h_ref + (size_t)t * hs, st_ref, NULL);
        }
    }

    float ma, rl2, cs;
    vec_metrics(h_ref, h_seq, 2u * hs, &ma, &rl2, &cs);
    if (cs < 0.9990f || rl2 > 4e-2f) {
        fprintf(stderr, "LFM25_8B ORACLE FAIL cos=%.6f rel_l2=%g max_abs=%g\n", cs, rl2, ma);
        return 63;
    }

    uint8_t *st_bat = (uint8_t *)xalloc_low32(state_bytes);
    float *h_bat = (float *)xalloc_aligned(128u, (size_t)B * hs * 4u);
    qwen4_exp_group_t *groups = (qwen4_exp_group_t *)xalloc_aligned(128u, 128u * sizeof(qwen4_exp_group_t));
    qwen4_route_out_t ro0_b[4], ro1_b[4];

    qwen4_prefill_desc_t td;
    memset(&td, 0, sizeof(td));
    td.op_code = 0u; td.batch = B; td.flags = 1u; td.hs = hs; td.hc = 1u; td.inter = inter; td.top_k = top_k;
    td.layer = L0.desc; td.layer.pos = 0u; td.layer.state_dsp_va = (uint32_t)(uintptr_t)st_bat;
    if (invoke_m16_trunk(&td, aux, h_in, ro0_b) != 0) return 64;

    uint32_t ng0 = build_groups_from_routes(&L0, ro0_b, B, top_k, groups);
    qwen4_prefill_desc_t md0;
    memset(&md0, 0, sizeof(md0));
    md0.op_code = 1u; md0.batch = B; md0.flags = Q4P_FLAG_EXP_Q4_STRIPE | 1u | 2u | 16u;
    md0.hs = hs; md0.hc = 1u; md0.inter = inter;
    md0.gate_bytes = L0.gate_bytes; md0.up_bytes = L0.up_bytes;
    md0.n_groups = ng0; md0.top_k = top_k;
    md0.layer = L1.desc; md0.layer.pos = 0u; md0.layer.state_dsp_va = (uint32_t)(uintptr_t)st_bat;
    if (invoke_m16_moe(&md0, groups, ng0, ro1_b, NULL) != 0) return 65;

    uint32_t ng1 = build_groups_from_routes(&L1, ro1_b, B, top_k, groups);
    qwen4_prefill_desc_t md1;
    memset(&md1, 0, sizeof(md1));
    md1.op_code = 1u; md1.batch = B;
    md1.flags = Q4P_FLAG_EXP_Q3_STRIPE | Q4P_FLAG_EXP_DN_Q4_STRIPE | 1u | 2u | 4u;
    md1.hs = hs; md1.hc = 1u; md1.inter = inter;
    md1.gate_bytes = L1.gate_bytes; md1.up_bytes = L1.up_bytes;
    md1.n_groups = ng1; md1.top_k = top_k;
    if (invoke_m16_moe(&md1, groups, ng1, NULL, h_bat) != 0) return 66;

    if (check_bit_exact_f32(h_seq, h_bat, (size_t)B * hs, "LFM2.5-8B B=4 verify vs seq") != 0) return 67;
    if (check_bit_exact_bytes(st_seq, st_bat, state_bytes, "LFM2.5-8B B=4 KV state") != 0) return 68;

    free(groups); free(h_in); free(aux); free(h_seq); free(h_ref); free(st_ref); free(h_bat);
    xfree_low32(st_seq, state_bytes); xfree_low32(st_bat, state_bytes);
    free_moe_layer_fixture(&L0); free_moe_layer_fixture(&L1);

    printf("LFM25_8B_VERIFY PASS: 32/4/1792 no-shexp ungated-attn (Q4 + mixed Q3-in/Q4-down, cos=%.6f, rel_l2=%.5f), B=4 0-bit exact\n", cs, rl2);
    return 0;
}

// ============================================================================
// Test 4: Independent cross-check against aegon-core/aegon-cpu on REAL expert
//         bytes from minicpm5-15b-q3m.aegon!
//
// File format (written by Rust test using aegon-core + aegon-cpu):
//   Header u32[6]: { exp_fmt, hs, inter, gate_bytes, up_bytes, down_bytes }
//   x[hs] f32
//   y_cpu[hs] f32   (independent aegon-core dequantize + f32 SwiGLU GEMV)
//   exp_striped[gate_bytes + up_bytes + down_bytes] u8 (striped by Rust)
// ============================================================================
static int test_real_archive_expert(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return 70; }
    uint32_t hdr[6];
    if (fread(hdr, sizeof(uint32_t), 6u, f) != 6u) { fclose(f); return 71; }
    uint32_t exp_fmt = hdr[0], hs = hdr[1], inter = hdr[2];
    uint32_t gate_bytes = hdr[3], up_bytes = hdr[4], down_bytes = hdr[5];
    size_t tot_exp = (size_t)gate_bytes + up_bytes + down_bytes;

    float *x = (float *)xalloc_aligned(128u, hs * 4u);
    float *y_cpu = (float *)xalloc_aligned(128u, hs * 4u);
    uint8_t *exp_buf = (uint8_t *)xalloc_low32(tot_exp + 128u);
    if (fread(x, 4u, hs, f) != hs ||
        fread(y_cpu, 4u, hs, f) != hs ||
        fread(exp_buf, 1u, tot_exp, f) != tot_exp) {
        fclose(f);
        return 72;
    }
    fclose(f);

    // 1. Verify our C reference un-striper + Q3/Q4 dequantizer independently matches aegon-core/aegon-cpu!
    float *eg = (float *)malloc(inter * 4u);
    float *eu = (float *)malloc(inter * 4u);
    float *y_cref = (float *)malloc(hs * 4u);
    ref_exp_gemv(exp_fmt, exp_buf, inter, hs, x, eg);
    ref_exp_gemv(exp_fmt, exp_buf + gate_bytes, inter, hs, x, eu);
    for (uint32_t i = 0u; i < inter; i++) eg[i] = ref_silu(eg[i]) * eu[i];
    ref_exp_gemv(exp_fmt, exp_buf + gate_bytes + up_bytes, hs, inter, eg, y_cref);

    float ma_c, rl2_c, cs_c;
    vec_metrics(y_cpu, y_cref, hs, &ma_c, &rl2_c, &cs_c);
    if (cs_c < 0.99999f || rl2_c > 1e-4f) {
        fprintf(stderr, "REAL_EXPERT C-REF vs AEGON-CORE FAIL (fmt=%u): cos=%.6f rel_l2=%g max_abs=%g\n",
                exp_fmt, cs_c, rl2_c, ma_c);
        return 73;
    }

    // 2. Run production DSP kernel (Method 9 / JOB_KIND_Q34_EXPERTS) directly on the real striped bytes!
    memcpy(g_q4_mixed_in, x, hs * 4u);
    memset(g_q4_shexp_out, 0, hs * 4u);
    memset(g_q4_h_streams, 0, hs * 4u);
    g_q4_ffn_inj[0] = 1.0f;

    qwen4_moe_step_desc_t step;
    memset(&step, 0, sizeof(step));
    step.top_k = 1u;
    step.hs = hs;
    step.hc = 1u;
    step.inter = inter;
    step.gate_bytes = gate_bytes;
    step.up_bytes = up_bytes;
    step.gate_is_q4k = exp_fmt;
    step.up_is_q4k = exp_fmt;
    step.down_is_q4k = exp_fmt;
    step.total_top_k = 1u;
    step.return_h_streams = 1u;
    step.exp_dsp_va[0] = (uint32_t)(uintptr_t)exp_buf;
    step.top_w[0] = 1.0f;
    step.exp_slot[0] = 0u;

    float aux[128] = { 0 };
    qwen4_route_out_t dro;
    float *y_dsp = (float *)xalloc_aligned(128u, hs * 4u);
    if (invoke_m9_or_m15(9u, &step, aux, &dro, y_dsp) != 0) return 74;

    float ma_d, rl2_d, cs_d;
    vec_metrics(y_cpu, y_dsp, hs, &ma_d, &rl2_d, &cs_d);
    if (cs_d < 0.9990f || rl2_d > 3e-2f) {
        fprintf(stderr, "REAL_EXPERT DSP vs AEGON-CORE FAIL (fmt=%u): cos=%.6f rel_l2=%g max_abs=%g\n",
                exp_fmt, cs_d, rl2_d, ma_d);
        return 75;
    }

    free(eg); free(eu); free(y_cref); free(x); free(y_cpu); free(y_dsp);
    xfree_low32(exp_buf, tot_exp + 128u);
    printf("REAL_ARCHIVE_EXPERT PASS (fmt=%u, %ux%u): C-ref vs aegon-core cos=%.7f rel_l2=%.2e; DSP vs aegon-core cos=%.6f rel_l2=%.5f\n",
           exp_fmt, inter, hs, cs_c, rl2_c, cs_d, rl2_d);
    return 0;
}

int main(int argc, char **argv) {
    dsp_init_host();
    int rc = 0;
    const char *mode = (argc >= 2) ? argv[1] : "--all";
    if (strcmp(mode, "--all") == 0) {
        if ((rc = test_router()) != 0) goto out;
        if ((rc = test_minicpm5_oracle_split()) != 0) goto out;
        if ((rc = test_minicpm5_verify_b2_b4()) != 0) goto out;
        if ((rc = test_minicpm5_prefill_noncanon()) != 0) goto out;
        if ((rc = test_lfm25_8b()) != 0) goto out;
    } else if (strcmp(mode, "--test-router") == 0) {
        rc = test_router();
    } else if (strcmp(mode, "--test-minicpm5-oracle-split") == 0) {
        rc = test_minicpm5_oracle_split();
    } else if (strcmp(mode, "--test-minicpm5-verify-b2-b4") == 0) {
        rc = test_minicpm5_verify_b2_b4();
    } else if (strcmp(mode, "--test-minicpm5-prefill-noncanon") == 0) {
        rc = test_minicpm5_prefill_noncanon();
    } else if (strcmp(mode, "--test-lfm25-8b") == 0) {
        rc = test_lfm25_8b();
    } else if (strcmp(mode, "--test-step-link-mixed-sync") == 0) {
        rc = test_step_link_mixed_per_slot_sync();
    } else if (strcmp(mode, "--test-real-archive-expert") == 0 && argc >= 3) {
        rc = test_real_archive_expert(argv[2]);
    } else {
        fprintf(stderr, "Unknown mode: %s\n", mode);
        rc = 2;
    }
out:
    dsp_shutdown_host();
    return rc;
}
