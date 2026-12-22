// Host HVX-emulated verification harness for Q8_G32 KV cache compression on Hexagon v75
// (`dsp/aegon_dsp/kv_q8_hvx.inc` and all KV read/write paths in `aegon_dsp_skel.c` /
// `qwen4_moe_async.inc`).
//
// Modes:
//   --quant    : hvx_store_f32_as_kv_q8 exact bytes vs scalar reference (random, edges,
//                subnormals, extreme amax, all hd, canaries, hd=64 multi-thread odd-cap race)
//   --attn     : hvx_attn_gqa_q8 vs f64 reference from dequantized KV across hd={64,128,256,512},
//                head ratios {8/1,8/2,16/2,16/4,32/2,32/8,40/8}, seq={1,31,32,33,255,2048,16384,32768},
//                hd=64 ring wrap at every alignment, gate on/off, zero-skip blocks
//   --bitexact : 0-bit identical checks for g_sz 1 vs 2/4/5, 1 vs 4 threads, batch 2..8 & 32
//                vs sequential (linear and sliding-wrapped incl. hd=64 odd alignments)
//   --slabs    : Full slab steps in Q8 (Gemma 4, Qwen3.5/GqaDense dense + sliding wrap-hazard
//                + ring snapshots + Method 18 restore, Qwen4 Method 8/16, Method 25 Q8/F16,
//                Method 31 MTP Gemma4 & Qwen3.5, and unsupported format/capacity refusal)
//   --method17 : Method 17 (op_attn_fp16_bench) default F16 + Q8 (p[8]=2) incl. seq_len=32768

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <sys/mman.h>

#include "aegon_dsp_skel.c"

#define MAKE_SCALAR(method, n_in, n_out) \
    ((((uint32_t)(method) & 0x1fu) << 24) | (((uint32_t)(n_in) & 0xffu) << 16) | (((uint32_t)(n_out) & 0xffu) << 8))

static inline int dsp_invoke(uint32_t sc, remote_arg *pra) {
    return aegon_dsp_skel_handle_invoke(0u, sc, pra);
}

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
        fprintf(stderr, "MAP_32BIT out of 32-bit range: %p\n", p);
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

static inline size_t align_up_sz(size_t v, size_t a) {
    return (v + a - 1u) & ~(a - 1u);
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

// ============================================================================
// Independent Scalar Reference Implementations (per COMMON.md)
// ============================================================================

static uint16_t ref_f32_to_f16_rne(float f) {
    union { float f; uint32_t u; } v = { f };
    uint32_t sign = (v.u >> 16) & 0x8000u;
    uint32_t exp  = (v.u >> 23) & 0xffu;
    uint32_t mant = v.u & 0x7fffffu;
    if (exp == 0xffu) {
        if (mant != 0u) return (uint16_t)(sign | 0x7e00u | (mant >> 13));
        return (uint16_t)(sign | 0x7c00u);
    }
    int32_t hexp = (int32_t)exp - 127 + 15;
    if (hexp >= 31) return (uint16_t)(sign | 0x7c00u);
    if (hexp <= 0) {
        if (hexp < -10) return (uint16_t)sign;
        uint32_t sig = mant | 0x800000u;
        uint32_t shift = (uint32_t)(14 - hexp);
        uint32_t half = 1u << (shift - 1u);
        uint32_t rem_mask = (1u << shift) - 1u;
        uint32_t q = sig >> shift;
        uint32_t rem = sig & rem_mask;
        if (rem > half || (rem == half && (q & 1u))) q++;
        return (uint16_t)(sign | q);
    }
    uint32_t q = mant >> 13;
    uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
        q++;
        if (q == 0x400u) {
            q = 0u;
            hexp++;
            if (hexp >= 31) return (uint16_t)(sign | 0x7c00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)hexp << 10) | q);
}

static float ref_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            int32_t e = -14;
            while ((mant & 0x400u) == 0u) { mant <<= 1; e--; }
            mant &= 0x3ffu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    union { uint32_t u; float f; } out = { bits };
    return out.f;
}

// Exact scalar Q8_G32 quantizer per COMMON.md and aegon-core::handoff::f16_head_major_to_q8g32
static void ref_quant_row_q8(const float *src, int8_t *q_dst, uint16_t *sc_dst, uint32_t hd) {
    uint32_t ng = hd >> 5;
    for (uint32_t g = 0u; g < ng; g++) {
        const float *xg = src + (size_t)g * 32u;
        float amax = 0.0f;
        for (uint32_t i = 0u; i < 32u; i++) {
            float a = fabsf(xg[i]);
            if (a > amax) amax = a;
        }
        sc_dst[g] = ref_f32_to_f16_rne(amax);
        if (amax == 0.0f) {
            for (uint32_t i = 0u; i < 32u; i++) q_dst[g * 32u + i] = 0;
            continue;
        }
        // Match prescaled precision for extreme amax so 1.0f/amax never overflows/underflows
        union { float f; uint32_t u; } ua = { amax };
        float prescale = 1.0f;
        if (ua.u < 0x0d800000u) prescale = 18446744073709551616.0f;
        else if (ua.u >= 0x73800000u) prescale = 1.0f / 18446744073709551616.0f;
        float amax_s = amax * prescale;
        float inv = 1.0f / amax_s;
        for (uint32_t i = 0u; i < 32u; i++) {
            float n = (xg[i] * prescale) * inv;
            if (n > 1.0f) n = 1.0f;
            else if (n < -1.0f) n = -1.0f;
            float s = n * 127.0f;
            float r = roundf(s); // C99 roundf is exact round-half-away-from-zero
            int32_t qi = (int32_t)r;
            if (qi > 127) qi = 127;
            else if (qi < -127) qi = -127;
            q_dst[g * 32u + i] = (int8_t)qi;
        }
    }
}

// Independent f64 attention reference computed directly from the DEQUANTIZED Q8_G32 KV cache:
//   x = q * (f32(sc) / 127.0)
static void ref_attn_gqa_q8_f64(
    const float *q_all,
    const uint8_t *kv_k_buf,
    const uint8_t *kv_v_buf,
    const float *gate_all,
    float *out_all,
    float attn_scale,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t hd,
    uint32_t kv_cap,
    uint32_t is_sliding,
    uint32_t start_pos,
    uint32_t seq_len
) {
    uint32_t G = n_heads / n_kv;
    uint32_t ng = hd >> 5;
    size_t sc_off = kv_q8_scale_offset(n_kv, kv_cap, hd);
    const int8_t *k_q = (const int8_t *)kv_k_buf;
    const uint16_t *k_sc = (const uint16_t *)(kv_k_buf + sc_off);
    const int8_t *v_q = (const int8_t *)kv_v_buf;
    const uint16_t *v_sc = (const uint16_t *)(kv_v_buf + sc_off);

    double *scores = (double *)malloc((size_t)seq_len * sizeof(double));
    double *acc = (double *)malloc((size_t)hd * sizeof(double));
    if (!scores || !acc) { fprintf(stderr, "OOM in ref_attn_gqa_q8_f64\n"); exit(99); }

    for (uint32_t h = 0u; h < n_heads; h++) {
        uint32_t kvh = h / G;
        const float *qh = q_all + (size_t)h * hd;
        const int8_t *kq_h = k_q + (size_t)kvh * kv_cap * hd;
        const uint16_t *ksc_h = k_sc + (size_t)kvh * kv_cap * ng;
        const int8_t *vq_h = v_q + (size_t)kvh * kv_cap * hd;
        const uint16_t *vsc_h = v_sc + (size_t)kvh * kv_cap * ng;

        double mx = -1e300;
        for (uint32_t t = 0u; t < seq_len; t++) {
            uint32_t slot = is_sliding ? ((start_pos + t) % kv_cap) : (start_pos + t);
            const int8_t *kr = kq_h + (size_t)slot * hd;
            const uint16_t *ks = ksc_h + (size_t)slot * ng;
            double dot = 0.0;
            for (uint32_t g = 0u; g < ng; g++) {
                double sc = (double)ref_f16_to_f32(ks[g]) / 127.0;
                double gdot = 0.0;
                for (uint32_t i = 0u; i < 32u; i++) {
                    gdot += (double)qh[g * 32u + i] * (double)kr[g * 32u + i];
                }
                dot += gdot * sc;
            }
            double s = dot * (double)attn_scale;
            scores[t] = s;
            if (s > mx) mx = s;
        }
        double sum = 0.0;
        for (uint32_t t = 0u; t < seq_len; t++) {
            double e = exp(scores[t] - mx);
            scores[t] = e;
            sum += e;
        }
        double inv_s = 1.0 / sum;
        for (uint32_t d = 0u; d < hd; d++) acc[d] = 0.0;
        for (uint32_t t = 0u; t < seq_len; t++) {
            double w = scores[t] * inv_s;
            uint32_t slot = is_sliding ? ((start_pos + t) % kv_cap) : (start_pos + t);
            const int8_t *vr = vq_h + (size_t)slot * hd;
            const uint16_t *vs = vsc_h + (size_t)slot * ng;
            for (uint32_t g = 0u; g < ng; g++) {
                double ws = w * ((double)ref_f16_to_f32(vs[g]) / 127.0);
                for (uint32_t i = 0u; i < 32u; i++) {
                    acc[g * 32u + i] += ws * (double)vr[g * 32u + i];
                }
            }
        }
        float *oh = out_all + (size_t)h * hd;
        if (gate_all) {
            const float *gh = gate_all + (size_t)h * hd;
            for (uint32_t d = 0u; d < hd; d++) {
                double sig = 1.0 / (1.0 + exp(-(double)gh[d]));
                oh[d] = (float)(acc[d] * sig);
            }
        } else {
            for (uint32_t d = 0u; d < hd; d++) oh[d] = (float)acc[d];
        }
    }
    free(scores);
    free(acc);
}

static void init_dsp_runtime(uint32_t n_threads) {
    if (g_ctx.initialized) {
        remote_arg dummy_a[1] = { { .buf = { NULL, 0u } } };
        dsp_invoke(MAKE_SCALAR(5, 0, 0), dummy_a);
    }
    uint32_t cfg[2] = { n_threads, 8u * 1024u * 1024u };
    uint64_t out[5] = { 0 };
    remote_arg args[2] = {
        { .buf = { cfg, sizeof(cfg) } },
        { .buf = { out, sizeof(out) } },
    };
    int rc = dsp_invoke(MAKE_SCALAR(2, 1, 1), args);
    if (rc != 0 || !g_ctx.initialized) {
        fprintf(stderr, "DSP init(n_threads=%u) failed rc=%d init=%d\n", n_threads, rc, g_ctx.initialized);
        exit(1);
    }
}

static void shutdown_dsp_runtime(void) {
    if (g_ctx.initialized) {
        remote_arg dummy_a[1] = { { .buf = { NULL, 0u } } };
        dsp_invoke(MAKE_SCALAR(5, 0, 0), dummy_a);
    }
}

// ============================================================================
// TEST 1: --quant (Exact quantizer bytes vs scalar ref, all hd, edge cases,
//         canaries around every slot, and 4-thread hd=64 shared-vector race)
// ============================================================================

static int check_quant_one(
    const char *label, const float *src, uint32_t hd, uint32_t slot_off_bytes, uint32_t sc_off_elems
) {
    size_t q_buf_sz = align_up_sz((size_t)slot_off_bytes + hd + 256u, 128u);
    size_t sc_buf_sz = align_up_sz(((size_t)sc_off_elems + (hd >> 5) + 64u) * 2u, 128u);
    uint8_t *q_buf = (uint8_t *)xalloc_aligned(128u, q_buf_sz);
    uint16_t *sc_buf = (uint16_t *)xalloc_aligned(128u, sc_buf_sz);
    memset(q_buf, 0xA5, q_buf_sz);
    for (size_t i = 0u; i < sc_buf_sz / 2u; i++) sc_buf[i] = 0x5A5Au;

    int8_t ref_q[512];
    uint16_t ref_sc[16];
    ref_quant_row_q8(src, ref_q, ref_sc, hd);

    int8_t *q_dst = (int8_t *)(q_buf + slot_off_bytes);
    uint16_t *sc_dst = sc_buf + sc_off_elems;
    hvx_store_f32_as_kv_q8(src, q_dst, sc_dst, hd);

    int ok = 1;
    for (uint32_t i = 0u; i < hd; i++) {
        if (q_dst[i] != ref_q[i]) {
            fprintf(stderr, "QUANT FAIL [%s hd=%u off=%u]: q[%u] got=%d ref=%d (x=%.9g)\n",
                    label, hd, slot_off_bytes, i, (int)q_dst[i], (int)ref_q[i], src[i]);
            ok = 0;
            break;
        }
    }
    for (uint32_t g = 0u; g < (hd >> 5); g++) {
        if (sc_dst[g] != ref_sc[g]) {
            fprintf(stderr, "QUANT FAIL [%s hd=%u off=%u]: sc[%u] got=0x%04x ref=0x%04x\n",
                    label, hd, slot_off_bytes, g, (unsigned)sc_dst[g], (unsigned)ref_sc[g]);
            ok = 0;
            break;
        }
    }
    // Verify canaries immediately before & after q_dst and sc_dst
    for (size_t i = 0u; i < q_buf_sz; i++) {
        if (i >= slot_off_bytes && i < slot_off_bytes + hd) continue;
        if (q_buf[i] != 0xA5u) {
            fprintf(stderr, "QUANT CANARY FAIL [%s hd=%u off=%u]: q_buf[%zu]=0x%02x (expected 0xA5)\n",
                    label, hd, slot_off_bytes, i, (unsigned)q_buf[i]);
            ok = 0;
            break;
        }
    }
    for (size_t i = 0u; i < sc_buf_sz / 2u; i++) {
        if (i >= sc_off_elems && i < sc_off_elems + (hd >> 5)) continue;
        if (sc_buf[i] != 0x5A5Au) {
            fprintf(stderr, "QUANT CANARY FAIL [%s hd=%u off=%u]: sc_buf[%zu]=0x%04x (expected 0x5A5A)\n",
                    label, hd, slot_off_bytes, i, (unsigned)sc_buf[i]);
            ok = 0;
            break;
        }
    }
    free(q_buf);
    free(sc_buf);
    return ok;
}

typedef struct {
    const float *src_all; // [n_kv][kv_cap][64]
    int8_t *q_base;
    uint16_t *sc_base;
    uint32_t h;
    uint32_t kv_cap;
    uint32_t rounds;
} race_arg_t;

static void *hd64_race_worker(void *arg) {
    race_arg_t *a = (race_arg_t *)arg;
    for (uint32_t r = 0u; r < a->rounds; r++) {
        for (uint32_t s = 0u; s < a->kv_cap; s++) {
            size_t idx = (size_t)a->h * a->kv_cap + s;
            hvx_store_f32_as_kv_q8(a->src_all + idx * 64u, a->q_base + idx * 64u, a->sc_base + idx * 2u, 64u);
        }
    }
    return NULL;
}

static int run_test_quant(void) {
    rng_t rng = { 0x123456789ABCDEF0ULL };
    const uint32_t hds[4] = { 64u, 128u, 256u, 512u };
    float *src = (float *)xalloc_aligned(128u, 512u * sizeof(float) + 64u);
    uint64_t total_cases = 0u;

    for (uint32_t hi = 0u; hi < 4u; hi++) {
        uint32_t hd = hds[hi];
        uint32_t n_offs = (hd == 64u) ? 2u : 1u;
        for (uint32_t oi = 0u; oi < n_offs; oi++) {
            // Place inside a 128B-aligned region with 128B leading canary;
            // oi==1 tests odd +64B offset for hd==64 inside the same 128B HVX vector!
            uint32_t q_off = 128u + oi * 64u;
            uint32_t sc_off = 16u + oi * (hd >> 5);

            // 1) All zeros & negative zeros
            for (uint32_t i = 0u; i < hd; i++) src[i] = (i & 1u) ? -0.0f : 0.0f;
            if (!check_quant_one("zeros", src, hd, q_off, sc_off)) return 1;
            total_cases++;

            // 2) Exact half-integers + 0x3effffff (0.49999997f) boundary + +/-amax
            for (uint32_t k = 0u; k < 127u; k += 17u) {
                memset(src, 0, hd * sizeof(float));
                for (uint32_t g = 0u; g < (hd >> 5); g++) {
                    float *xg = src + g * 32u;
                    xg[0] = 127.0f; // amax = 127.0f so inv = 1/127, exact!
                    xg[1] = -127.0f;
                    xg[2] = 0.5f;
                    xg[3] = -0.5f;
                    union { uint32_t u; float f; } u499 = { 0x3effffffu }; // 0.49999997f
                    xg[4] = u499.f;
                    xg[5] = -u499.f;
                    xg[6] = (float)k + 0.5f;
                    xg[7] = -((float)k + 0.5f);
                    xg[8] = (float)k + 0.49999f;
                    xg[9] = -((float)k + 0.49999f);
                    for (uint32_t i = 10u; i < 32u; i++) {
                        xg[i] = ((i & 1u) ? -1.0f : 1.0f) * ((float)((k + i) % 127u) + 0.5f);
                    }
                }
                if (!check_quant_one("half_int_edges", src, hd, q_off, sc_off)) return 1;
                total_cases++;
            }

            // 3) FP16 RNE boundaries: subnormals 2^-25..2^-14, normal ties, overflow 65519.996 vs 65520.0
            const uint32_t fp16_edges[] = {
                0x33000000u, // 2^-25 (exact half of smallest FP16 subnormal -> tie to even = 0)
                0x33000001u, // > 2^-25 -> 0x0001
                0x33800000u, // 2^-24 (exact 0x0001)
                0x33c00000u, // 1.5 * 2^-24 (tie to even -> 0x0002)
                0x34200000u, // 2.5 * 2^-24 (tie to even -> 0x0002)
                0x387fe000u, // largest subnormal 0x03ff
                0x387ff000u, // midpoint between 0x03ff and 0x0400 -> rounds up to 0x0400
                0x38800000u, // smallest normal 2^-14 (0x0400)
                0x3f801000u, // 1.0 + 0.5 ULP -> tie to even (0x3c00)
                0x3f801001u, // 1.0 + >0.5 ULP -> 0x3c01
                0x3f803000u, // 1.0 + 1.5 ULP -> tie to even (0x3c02)
                0x477fefffu, // 65519.996 -> 0x7bff
                0x477ff000u, // 65520.0 -> 0x7c00 (+Inf)
                0x00000001u, // smallest f32 subnormal (~1.4e-45)
                0x007fffffu, // largest f32 subnormal (~1.175e-38)
                0x00800000u, // smallest f32 normal (~1.175e-38)
                0x0d7fffffu, // just below extreme low threshold 2^-100
                0x0d800000u, // at 2^-100
                0x737fffffu, // just below extreme high threshold 2^104
                0x73800000u, // at 2^104
                0x7e800000u, // ~1e38
            };
            for (size_t ei = 0u; ei < sizeof(fp16_edges) / sizeof(fp16_edges[0]); ei++) {
                union { uint32_t u; float f; } ue = { fp16_edges[ei] };
                for (uint32_t g = 0u; g < (hd >> 5); g++) {
                    float *xg = src + g * 32u;
                    xg[0] = ue.f;
                    for (uint32_t i = 1u; i < 32u; i++) {
                        xg[i] = ue.f * rng_f32(&rng, 0.99f);
                    }
                }
                if (!check_quant_one("fp16_extreme", src, hd, q_off, sc_off)) return 1;
                total_cases++;
            }

            // 4) Unaligned source pointer test + random dynamic range tests
            for (uint32_t t = 0u; t < 200u; t++) {
                float mag = (t % 5u == 0u) ? 1e-4f : ((t % 5u == 1u) ? 100.0f : ((t % 5u == 2u) ? 1e-20f : 3.5f));
                const float *sp = (t & 1u) ? (src + 7u) : src; // test both 128B aligned and unaligned src
                float *sw = (float *)sp;
                for (uint32_t i = 0u; i < hd; i++) sw[i] = rng_f32(&rng, mag);
                // Randomly zero out one group
                if ((t & 7u) == 0u) {
                    uint32_t zg = rng_u32(&rng) % (hd >> 5);
                    memset(sw + zg * 32u, 0, 32u * sizeof(float));
                }
                if (!check_quant_one("random", sp, hd, q_off, sc_off)) return 1;
                total_cases++;
            }
        }
    }
    free(src);

    // 5) Multi-threaded concurrent write race test for hd=64 with odd kv_cap=3
    //    Head 0 slot 2 is at byte 128 (even half); Head 1 slot 0 is at byte 192 (odd half)
    //    of the SAME 128B HVX vector!
    {
        uint32_t n_kv = 4u, kv_cap = 3u;
        size_t q_sz = align_up_sz((size_t)n_kv * kv_cap * 64u, 128u);
        size_t sc_sz = align_up_sz((size_t)n_kv * kv_cap * 2u * sizeof(uint16_t), 128u);
        float *src_all = (float *)xalloc_aligned(128u, (size_t)n_kv * kv_cap * 64u * sizeof(float));
        int8_t *q_base = (int8_t *)xalloc_aligned(128u, q_sz);
        uint16_t *sc_base = (uint16_t *)xalloc_aligned(128u, sc_sz);
        int8_t *ref_q = (int8_t *)xalloc_aligned(128u, q_sz);
        uint16_t *ref_sc = (uint16_t *)xalloc_aligned(128u, sc_sz);

        for (size_t i = 0u; i < (size_t)n_kv * kv_cap * 64u; i++) src_all[i] = rng_f32(&rng, 4.0f);
        for (uint32_t h = 0u; h < n_kv; h++) {
            for (uint32_t s = 0u; s < kv_cap; s++) {
                size_t idx = (size_t)h * kv_cap + s;
                ref_quant_row_q8(src_all + idx * 64u, ref_q + idx * 64u, ref_sc + idx * 2u, 64u);
            }
        }

        pthread_t th[4];
        race_arg_t args[4];
        for (uint32_t h = 0u; h < 4u; h++) {
            args[h] = (race_arg_t){ src_all, q_base, sc_base, h, kv_cap, 2000u };
            pthread_create(&th[h], NULL, hd64_race_worker, &args[h]);
        }
        for (uint32_t h = 0u; h < 4u; h++) pthread_join(th[h], NULL);

        if (memcmp(q_base, ref_q, (size_t)n_kv * kv_cap * 64u) != 0 ||
            memcmp(sc_base, ref_sc, (size_t)n_kv * kv_cap * 2u * sizeof(uint16_t)) != 0) {
            fprintf(stderr, "QUANT RACE FAIL: hd=64 odd kv_cap=3 multi-thread store corrupted neighbor!\n");
            return 1;
        }
        free(src_all); free(q_base); free(sc_base); free(ref_q); free(ref_sc);
        total_cases++;
    }

    printf("PASS --quant: %llu cases exact 0-byte diff (all hd, edges, canaries, hd=64 4-thread race)\n",
           (unsigned long long)total_cases);
    return 0;
}

// ============================================================================
// TEST 2: --attn (Attention vs f64 ref from dequantized KV)
// ============================================================================

typedef struct {
    double max_abs;
    double max_rel_inf;
    double max_rel_l2;
} err_stats_t;

static err_stats_t compare_vecs(const float *got, const float *ref, uint32_t n) {
    err_stats_t e = { 0.0, 0.0, 0.0 };
    double ref_inf = 0.0, diff_sq = 0.0, ref_sq = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        if (!isfinite(got[i])) {
            e.max_abs = INFINITY; e.max_rel_inf = INFINITY; e.max_rel_l2 = INFINITY;
            return e;
        }
        double d = fabs((double)got[i] - (double)ref[i]);
        double r = fabs((double)ref[i]);
        if (d > e.max_abs) e.max_abs = d;
        if (r > ref_inf) ref_inf = r;
        diff_sq += d * d;
        ref_sq += r * r;
    }
    e.max_rel_inf = e.max_abs / (ref_inf > 1e-6 ? ref_inf : 1e-6);
    e.max_rel_l2 = sqrt(diff_sq) / (sqrt(ref_sq) > 1e-6 ? sqrt(ref_sq) : 1e-6);
    return e;
}

static void update_worst(err_stats_t *w, err_stats_t c) {
    if (c.max_abs > w->max_abs) w->max_abs = c.max_abs;
    if (c.max_rel_inf > w->max_rel_inf) w->max_rel_inf = c.max_rel_inf;
    if (c.max_rel_l2 > w->max_rel_l2) w->max_rel_l2 = c.max_rel_l2;
}

// Fill KV Q8 buffers directly with realistic quantized data (or via hvx_store_f32_as_kv_q8)
static void fill_kv_q8_bufs(
    uint8_t *kv_k, uint8_t *kv_v, uint32_t n_kv, uint32_t kv_cap, uint32_t hd, rng_t *rng,
    uint32_t active_slots_only, uint32_t is_sliding, uint32_t start_pos, uint32_t seq_len
) {
    size_t sc_off = kv_q8_scale_offset(n_kv, kv_cap, hd);
    uint32_t ng = hd >> 5;
    int8_t *kq = (int8_t *)kv_k;
    uint16_t *ksc = (uint16_t *)(kv_k + sc_off);
    int8_t *vq = (int8_t *)kv_v;
    uint16_t *vsc = (uint16_t *)(kv_v + sc_off);
    float tmp[512] __attribute__((aligned(128)));

    if (!active_slots_only) {
        // Fast direct fill for huge caps (16384/32768)
        for (uint32_t h = 0u; h < n_kv; h++) {
            for (uint32_t s = 0u; s < kv_cap; s++) {
                size_t idx = (size_t)h * kv_cap + s;
                int8_t *kr = kq + idx * hd;
                int8_t *vr = vq + idx * hd;
                for (uint32_t d = 0u; d < hd; d++) {
                    int32_t rk = (int32_t)(rng_u32(rng) % 255u) - 127;
                    int32_t rv = (int32_t)(rng_u32(rng) % 255u) - 127;
                    kr[d] = (int8_t)rk;
                    vr[d] = (int8_t)rv;
                }
                for (uint32_t g = 0u; g < ng; g++) {
                    float sk = 0.2f + 1.8f * ((float)(rng_u32(rng) & 255u) / 255.0f);
                    float sv = 0.2f + 1.8f * ((float)(rng_u32(rng) & 255u) / 255.0f);
                    ksc[idx * ng + g] = ref_f32_to_f16_rne(sk);
                    vsc[idx * ng + g] = ref_f32_to_f16_rne(sv);
                }
            }
        }
    } else {
        for (uint32_t h = 0u; h < n_kv; h++) {
            for (uint32_t t = 0u; t < seq_len; t++) {
                uint32_t slot = is_sliding ? ((start_pos + t) % kv_cap) : (start_pos + t);
                size_t idx = (size_t)h * kv_cap + slot;
                for (uint32_t d = 0u; d < hd; d++) tmp[d] = rng_f32(rng, 1.5f);
                hvx_store_f32_as_kv_q8(tmp, kq + idx * hd, ksc + idx * ng, hd);
                for (uint32_t d = 0u; d < hd; d++) tmp[d] = rng_f32(rng, 1.5f);
                hvx_store_f32_as_kv_q8(tmp, vq + idx * hd, vsc + idx * ng, hd);
            }
        }
    }
}

static void dispatch_q8_attn(
    const float *q, const uint8_t *kv_k, const uint8_t *kv_v, const float *gate,
    float *out, float *scores, float attn_scale,
    uint32_t n_heads, uint32_t n_kv, uint32_t hd,
    uint32_t kv_cap, uint32_t is_sliding, uint32_t start_pos, uint32_t seq_len
) {
    g_ctx.job_kind = JOB_KIND_ATTN;
    g_ctx.attn_job.q_buf = q;
    g_ctx.attn_job.kv_k_base = (const float *)kv_k;
    g_ctx.attn_job.kv_v_base = (const float *)kv_v;
    g_ctx.attn_job.gate_buf = gate;
    g_ctx.attn_job.attn_out = out;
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
    g_ctx.attn_job.kv_fmt = KV_FMT_Q8;
    g_ctx.attn_job.head_gate_buf = NULL;
    dispatch_current_job();
}

// Tolerance justification:
//   Each Q head is quantized per 32-element group to symmetric i8 [-127, 127], introducing
//   uniform step error <= amax / 254 (~0.39% of group amax). Propagated through Q.K / sqrt(hd)
//   into softmax(logits), logit delta is bounded by O(sqrt(hd)/254 * ||K||/sqrt(hd) * ||Q||)
//   ~ 0.004-0.02, which perturbs softmax weights and output by <= 1e-2 relative L2 / <= 2.5e-2
//   relative Linf on random/spiky inputs (plus ~1e-4 from i16 V-weight quantization and fast expf).
static const double ATTN_TOL_REL_L2  = 8.0e-3;
static const double ATTN_TOL_REL_INF = 1.5e-2;

static int run_one_attn_case(
    const char *tag, rng_t *rng, float *scores,
    uint32_t n_heads, uint32_t n_kv, uint32_t hd,
    uint32_t kv_cap, uint32_t is_sliding, uint32_t start_pos, uint32_t seq_len,
    uint32_t use_gate, uint32_t fast_fill, err_stats_t *worst
) {
    size_t t_bytes = kv_q8_tensor_bytes(n_kv, kv_cap, hd);
    float *q = (float *)xalloc_aligned(128u, (size_t)n_heads * hd * sizeof(float));
    float *gate = use_gate ? (float *)xalloc_aligned(128u, (size_t)n_heads * hd * sizeof(float)) : NULL;
    float *got = (float *)xalloc_aligned(128u, (size_t)n_heads * hd * sizeof(float));
    float *ref = (float *)xalloc_aligned(128u, (size_t)n_heads * hd * sizeof(float));
    uint8_t *kv_k = (uint8_t *)xalloc_aligned(128u, t_bytes);
    uint8_t *kv_v = (uint8_t *)xalloc_aligned(128u, t_bytes);

    for (uint32_t i = 0u; i < n_heads * hd; i++) q[i] = rng_f32(rng, 1.5f);
    if (gate) for (uint32_t i = 0u; i < n_heads * hd; i++) gate[i] = rng_f32(rng, 3.0f);
    fill_kv_q8_bufs(kv_k, kv_v, n_kv, kv_cap, hd, rng, !fast_fill, is_sliding, start_pos, seq_len);

    float attn_scale = 1.0f / sqrtf((float)hd);
    dispatch_q8_attn(q, kv_k, kv_v, gate, got, scores, attn_scale,
                     n_heads, n_kv, hd, kv_cap, is_sliding, start_pos, seq_len);
    ref_attn_gqa_q8_f64(q, kv_k, kv_v, gate, ref, attn_scale,
                        n_heads, n_kv, hd, kv_cap, is_sliding, start_pos, seq_len);

    err_stats_t e = compare_vecs(got, ref, n_heads * hd);
    update_worst(worst, e);
    int fail = !(e.max_rel_l2 <= ATTN_TOL_REL_L2 && e.max_rel_inf <= ATTN_TOL_REL_INF);
    if (fail) {
        fprintf(stderr,
                "ATTN FAIL [%s hd=%u %u/%u cap=%u sw=%u sp=%u seq=%u gate=%u]: "
                "max_abs=%.6g rel_inf=%.6g rel_l2=%.6g\n",
                tag, hd, n_heads, n_kv, kv_cap, is_sliding, start_pos, seq_len, use_gate,
                e.max_abs, e.max_rel_inf, e.max_rel_l2);
    }
    free(q); free(gate); free(got); free(ref); free(kv_k); free(kv_v);
    return fail;
}

static int run_test_attn(void) {
    init_dsp_runtime(4u);
    float *scores = (float *)xalloc_aligned(128u, 4u * 16384u * sizeof(float));
    rng_t rng = { 0xCAFEBABE13579BDFULL };
    err_stats_t worst_short = {0}, worst_long = {0}, worst_wrap = {0}, worst_special = {0};
    uint32_t n_cases = 0u;

    const uint32_t hds[4] = { 64u, 128u, 256u, 512u };
    const uint32_t ratios[][2] = {
        {8u, 1u}, {8u, 2u}, {16u, 2u}, {16u, 4u}, {32u, 2u}, {32u, 8u}, {40u, 8u}
    };
    const uint32_t short_seqs[] = { 1u, 31u, 32u, 33u, 255u };

    // 1) Full hd x ratio x short seq sweep (gate off & on)
    for (uint32_t hi = 0u; hi < 4u; hi++) {
        uint32_t hd = hds[hi];
        for (size_t ri = 0u; ri < sizeof(ratios) / sizeof(ratios[0]); ri++) {
            uint32_t nh = ratios[ri][0], nkv = ratios[ri][1];
            if (nh * hd > 16384u) continue; // 40*512 = 20480 > 16384 scratch limit
            for (size_t si = 0u; si < sizeof(short_seqs) / sizeof(short_seqs[0]); si++) {
                uint32_t seq = short_seqs[si];
                uint32_t use_gate = (uint32_t)((hi + ri + si) & 1u);
                if (run_one_attn_case("short", &rng, scores, nh, nkv, hd, seq + 7u, 0u, 0u, seq, use_gate, 0u, &worst_short))
                    return 1;
                n_cases++;
            }
        }
    }

    // Explicitly verify BOTH gate=0 and gate=1 for every hd at seq=255
    for (uint32_t hi = 0u; hi < 4u; hi++) {
        uint32_t hd = hds[hi];
        for (uint32_t g = 0u; g < 2u; g++) {
            if (run_one_attn_case("gate", &rng, scores, 16u, 4u, hd, 256u, 0u, 0u, 255u, g, 0u, &worst_short))
                return 1;
            n_cases++;
        }
    }

    // 2) Long sequences: 2048, 16384, 32768 across all hd & g_sz={1,2,4,5}
    struct { uint32_t nh, nkv, hd, seq, gate; } long_cases[] = {
        { 40u, 8u,  64u,  2048u, 0u }, // g_sz=5
        { 16u, 4u, 128u,  2048u, 1u }, // g_sz=4
        { 16u, 2u, 256u,  2048u, 0u }, // g_sz=4
        {  8u, 2u, 512u,  2048u, 1u }, // g_sz=2
        { 40u, 8u,  64u, 16384u, 0u }, // g_sz=5
        { 16u, 4u, 128u, 16384u, 1u }, // g_sz=4
        {  8u, 2u, 256u, 16384u, 0u }, // g_sz=2
        {  8u, 1u, 512u, 16384u, 0u }, // g_sz=2
        { 40u, 8u,  64u, 32768u, 0u }, // g_sz=5 (> 16384!)
        { 16u, 4u, 128u, 32768u, 1u }, // g_sz=4 (> 16384!)
        {  8u, 2u, 256u, 32768u, 0u }, // g_sz=2 (> 16384!)
        {  4u, 1u, 512u, 32768u, 0u }, // g_sz=1 (> 16384!)
    };
    for (size_t i = 0u; i < sizeof(long_cases) / sizeof(long_cases[0]); i++) {
        if (run_one_attn_case("long", &rng, scores,
                              long_cases[i].nh, long_cases[i].nkv, long_cases[i].hd,
                              long_cases[i].seq, 0u, 0u, long_cases[i].seq,
                              long_cases[i].gate, 1u, &worst_long))
            return 1;
        n_cases++;
    }

    // 3) Ring wrap at EVERY alignment for hd=64 (even & odd kv_cap, even & odd start_pos,
    //    wrapping mid-128B-vector, mid-chunk16=32tok, and mid-block128)
    const uint32_t wrap_caps[] = { 31u, 32u, 33u, 63u, 64u, 65u, 131u, 256u };
    for (size_t ci = 0u; ci < sizeof(wrap_caps) / sizeof(wrap_caps[0]); ci++) {
        uint32_t cap = wrap_caps[ci];
        uint32_t starts[6] = { 0u, 1u, 2u, cap / 2u, cap - 2u, cap - 1u };
        uint32_t seqs[4]   = { 1u, 31u, cap - 1u, cap };
        for (uint32_t si = 0u; si < 6u; si++) {
            uint32_t sp = starts[si] % cap;
            for (uint32_t qi = 0u; qi < 4u; qi++) {
                uint32_t seq = seqs[qi];
                if (seq == 0u || seq > cap) continue;
                uint32_t nh = (si & 1u) ? 40u : 16u;
                uint32_t nkv = (si & 1u) ? 8u : 4u;
                if (run_one_attn_case("hd64_wrap", &rng, scores, nh, nkv, 64u, cap, 1u, sp, seq, qi & 1u, 0u, &worst_wrap))
                    return 1;
                n_cases++;
            }
        }
    }

    // Also test ring wrap on hd=128, 256, 512 with odd start_pos wrapping mid-block128
    for (uint32_t hi = 1u; hi < 4u; hi++) {
        uint32_t hd = hds[hi];
        uint32_t cap = 197u;
        uint32_t sp = 141u;
        if (run_one_attn_case("hd_wrap", &rng, scores, 16u, 4u, hd, cap, 1u, sp, cap, 1u, 0u, &worst_wrap))
            return 1;
        n_cases++;
    }

    // 4) Special edge test: spiky logits (triggering blk_max - new_max <= -88 zero-block skip)
    //    AND all-zero V-scale block
    for (uint32_t hi = 0u; hi < 4u; hi++) {
        uint32_t hd = hds[hi];
        uint32_t nh = 16u, nkv = 4u, seq = 384u;
        size_t t_bytes = kv_q8_tensor_bytes(nkv, seq, hd);
        float *q = (float *)xalloc_aligned(128u, (size_t)nh * hd * sizeof(float));
        float *got = (float *)xalloc_aligned(128u, (size_t)nh * hd * sizeof(float));
        float *ref = (float *)xalloc_aligned(128u, (size_t)nh * hd * sizeof(float));
        uint8_t *kv_k = (uint8_t *)xalloc_aligned(128u, t_bytes);
        uint8_t *kv_v = (uint8_t *)xalloc_aligned(128u, t_bytes);

        for (uint32_t i = 0u; i < nh * hd; i++) q[i] = 10.0f;
        fill_kv_q8_bufs(kv_k, kv_v, nkv, seq, hd, &rng, 1u, 0u, 0u, seq);

        // Make block 0 (t=0..127) strongly aligned with q (+127 * sc=4 -> logit ~ +400*sqrt(hd))
        // and block 1 (t=128..255) strongly anti-aligned (-127 -> skipped by -88 threshold!)
        // and block 2 (t=256..383) have zero V scales!
        size_t sc_off = kv_q8_scale_offset(nkv, seq, hd);
        uint32_t ng = hd >> 5;
        int8_t *kq = (int8_t *)kv_k;
        uint16_t *ksc = (uint16_t *)(kv_k + sc_off);
        uint16_t *vsc = (uint16_t *)(kv_v + sc_off);
        for (uint32_t h = 0u; h < nkv; h++) {
            // Spike token t=17
            size_t idx0 = (size_t)h * seq + 17u;
            memset(kq + idx0 * hd, 127, hd);
            for (uint32_t g = 0u; g < ng; g++) ksc[idx0 * ng + g] = ref_f32_to_f16_rne(4.0f);
            // Anti-spike block 1 (t=128..255)
            for (uint32_t t = 128u; t < 256u; t++) {
                size_t idx = (size_t)h * seq + t;
                memset(kq + idx * hd, (uint8_t)(int8_t)-127, hd);
                for (uint32_t g = 0u; g < ng; g++) ksc[idx * ng + g] = ref_f32_to_f16_rne(4.0f);
            }
            // Zero V scales on block 2 (t=256..383), with one moderate K logit
            for (uint32_t t = 256u; t < 384u; t++) {
                size_t idx = (size_t)h * seq + t;
                for (uint32_t g = 0u; g < ng; g++) vsc[idx * ng + g] = 0u;
            }
        }
        float attn_scale = 1.0f / sqrtf((float)hd);
        dispatch_q8_attn(q, kv_k, kv_v, NULL, got, scores, attn_scale, nh, nkv, hd, seq, 0u, 0u, seq);
        ref_attn_gqa_q8_f64(q, kv_k, kv_v, NULL, ref, attn_scale, nh, nkv, hd, seq, 0u, 0u, seq);
        err_stats_t e = compare_vecs(got, ref, nh * hd);
        update_worst(&worst_special, e);
        if (!(e.max_rel_l2 <= ATTN_TOL_REL_L2 && e.max_rel_inf <= ATTN_TOL_REL_INF)) {
            fprintf(stderr, "ATTN SPECIAL FAIL hd=%u: abs=%.6g rel_inf=%.6g rel_l2=%.6g\n",
                    hd, e.max_abs, e.max_rel_inf, e.max_rel_l2);
            return 1;
        }
        free(q); free(got); free(ref); free(kv_k); free(kv_v);
        n_cases++;
    }

    free(scores);
    shutdown_dsp_runtime();
    printf("PASS --attn: %u cases (tol: rel_l2<=%.3g, rel_inf<=%.3g)\n"
           "  worst short  : abs=%.5g rel_inf=%.5g rel_l2=%.5g\n"
           "  worst long   : abs=%.5g rel_inf=%.5g rel_l2=%.5g\n"
           "  worst wrap   : abs=%.5g rel_inf=%.5g rel_l2=%.5g\n"
           "  worst special: abs=%.5g rel_inf=%.5g rel_l2=%.5g\n",
           n_cases, ATTN_TOL_REL_L2, ATTN_TOL_REL_INF,
           worst_short.max_abs, worst_short.max_rel_inf, worst_short.max_rel_l2,
           worst_long.max_abs, worst_long.max_rel_inf, worst_long.max_rel_l2,
           worst_wrap.max_abs, worst_wrap.max_rel_inf, worst_wrap.max_rel_l2,
           worst_special.max_abs, worst_special.max_rel_inf, worst_special.max_rel_l2);
    return 0;
}

// ============================================================================
// TEST 3: --bitexact (0-bit identical across g_sz 1 vs 2/4/5, 1 vs 4 threads,
//         batch 2..8 & 32 vs sequential, including sliding wrap & hd=64 odd)
// ============================================================================

static int run_test_bitexact(void) {
    rng_t rng = { 0xFEEDFACE01234567ULL };
    float *scores = (float *)xalloc_aligned(128u, 4u * 16384u * sizeof(float));
    const uint32_t hds[4] = { 64u, 128u, 256u, 512u };
    uint32_t checks = 0u;

    // 1) Direct g_sz=1 vs g_sz=2, 4, 5 bit-exactness across all hd, linear & wrapped, gated & ungated
    for (uint32_t hi = 0u; hi < 4u; hi++) {
        uint32_t hd = hds[hi];
        const uint32_t gszs[3] = { 2u, 4u, 5u };
        for (uint32_t gi = 0u; gi < 3u; gi++) {
            uint32_t g_sz = gszs[gi];
            for (uint32_t mode = 0u; mode < 2u; mode++) {
                uint32_t is_sw = mode;
                uint32_t cap = is_sw ? 163u : 293u;
                uint32_t sp  = is_sw ? 129u : 0u; // odd start_pos -> tests hd=64 off64 + mid-block wrap!
                uint32_t seq = is_sw ? 163u : 293u;
                uint32_t use_gate = (hi + gi + mode) & 1u;

                size_t t_bytes = kv_q8_tensor_bytes(1u, cap, hd);
                float *q = (float *)xalloc_aligned(128u, (size_t)g_sz * hd * sizeof(float));
                float *gate = use_gate ? (float *)xalloc_aligned(128u, (size_t)g_sz * hd * sizeof(float)) : NULL;
                float *out_g = (float *)xalloc_aligned(128u, (size_t)g_sz * hd * sizeof(float));
                float *out_1 = (float *)xalloc_aligned(128u, (size_t)g_sz * hd * sizeof(float));
                uint8_t *kv_k = (uint8_t *)xalloc_aligned(128u, t_bytes);
                uint8_t *kv_v = (uint8_t *)xalloc_aligned(128u, t_bytes);

                for (uint32_t i = 0u; i < g_sz * hd; i++) q[i] = rng_f32(&rng, 1.5f);
                if (gate) for (uint32_t i = 0u; i < g_sz * hd; i++) gate[i] = rng_f32(&rng, 2.5f);
                fill_kv_q8_bufs(kv_k, kv_v, 1u, cap, hd, &rng, 1u, is_sw, sp, seq);

                float attn_scale = 1.0f / sqrtf((float)hd);
                size_t sc_off = kv_q8_scale_offset(1u, cap, hd);
                hvx_attn_gqa_q8(
                    q, (const int8_t *)kv_k, (const uint16_t *)(kv_k + sc_off),
                    (const int8_t *)kv_v, (const uint16_t *)(kv_v + sc_off),
                    gate, out_g, scores, attn_scale, g_sz, hd, cap, is_sw, sp, seq
                );
                for (uint32_t h = 0u; h < g_sz; h++) {
                    hvx_attn_gqa_q8(
                        q + (size_t)h * hd,
                        (const int8_t *)kv_k, (const uint16_t *)(kv_k + sc_off),
                        (const int8_t *)kv_v, (const uint16_t *)(kv_v + sc_off),
                        gate ? (gate + (size_t)h * hd) : NULL,
                        out_1 + (size_t)h * hd, scores, attn_scale, 1u, hd, cap, is_sw, sp, seq
                    );
                }
                if (memcmp(out_g, out_1, (size_t)g_sz * hd * sizeof(float)) != 0) {
                    fprintf(stderr, "BITEXACT FAIL g_sz=1 vs %u (hd=%u sw=%u gate=%u)\n", g_sz, hd, is_sw, use_gate);
                    return 1;
                }
                free(q); free(gate); free(out_g); free(out_1); free(kv_k); free(kv_v);
                checks++;
            }
        }
    }

    // 2) 1 thread vs 4 threads bit-exactness across all hd and head ratios
    struct { uint32_t nh, nkv, hd; } thr_cases[] = {
        { 40u, 8u,  64u },
        { 32u, 8u, 128u },
        { 16u, 2u, 256u },
        {  8u, 2u, 512u },
        { 32u, 2u, 128u },
    };
    for (size_t i = 0u; i < sizeof(thr_cases) / sizeof(thr_cases[0]); i++) {
        uint32_t nh = thr_cases[i].nh, nkv = thr_cases[i].nkv, hd = thr_cases[i].hd;
        uint32_t cap = 199u, sp = 135u, seq = 199u;
        size_t t_bytes = kv_q8_tensor_bytes(nkv, cap, hd);
        float *q = (float *)xalloc_aligned(128u, (size_t)nh * hd * sizeof(float));
        float *gate = (float *)xalloc_aligned(128u, (size_t)nh * hd * sizeof(float));
        float *out1 = (float *)xalloc_aligned(128u, (size_t)nh * hd * sizeof(float));
        float *out4 = (float *)xalloc_aligned(128u, (size_t)nh * hd * sizeof(float));
        uint8_t *kv_k = (uint8_t *)xalloc_aligned(128u, t_bytes);
        uint8_t *kv_v = (uint8_t *)xalloc_aligned(128u, t_bytes);
        for (uint32_t j = 0u; j < nh * hd; j++) { q[j] = rng_f32(&rng, 1.5f); gate[j] = rng_f32(&rng, 2.0f); }
        fill_kv_q8_bufs(kv_k, kv_v, nkv, cap, hd, &rng, 1u, 1u, sp, seq);
        float attn_scale = 1.0f / sqrtf((float)hd);

        init_dsp_runtime(1u);
        dispatch_q8_attn(q, kv_k, kv_v, gate, out1, scores, attn_scale, nh, nkv, hd, cap, 1u, sp, seq);
        init_dsp_runtime(4u);
        dispatch_q8_attn(q, kv_k, kv_v, gate, out4, scores, attn_scale, nh, nkv, hd, cap, 1u, sp, seq);

        if (memcmp(out1, out4, (size_t)nh * hd * sizeof(float)) != 0) {
            fprintf(stderr, "BITEXACT FAIL 1-thread vs 4-thread (hd=%u %u/%u)\n", hd, nh, nkv);
            return 1;
        }
        free(q); free(gate); free(out1); free(out4); free(kv_k); free(kv_v);
        checks++;
    }

    // 3) Batch B=2..8 and B=32 vs sequential B=1 (linear AND sliding-wrapped incl. hd=64 odd)
    init_dsp_runtime(4u);
    const uint32_t batches[] = { 2u, 3u, 4u, 5u, 6u, 7u, 8u, 32u };
    for (uint32_t hi = 0u; hi < 4u; hi++) {
        uint32_t hd = hds[hi];
        uint32_t nh = (hd == 64u) ? 40u : ((hd == 512u) ? 8u : 16u);
        uint32_t nkv = (hd == 64u) ? 8u : ((hd == 512u) ? 2u : 4u);
        for (size_t bi = 0u; bi < sizeof(batches) / sizeof(batches[0]); bi++) {
            uint32_t B = batches[bi];
            for (uint32_t is_sw = 0u; is_sw < 2u; is_sw++) {
                // For sliding: choose odd cap & pos0 so pos0..pos0+B-1 wraps across cap boundary!
                uint32_t sw = is_sw ? ((B == 32u) ? 67u : 37u) : 0u;
                uint32_t cap = is_sw ? (sw + B + 3u) : (160u + B);
                uint32_t pos0 = is_sw ? (cap - (B / 2u) - 1u) : 125u; // crosses block128 and cap wrap!

                size_t t_bytes = kv_q8_tensor_bytes(nkv, cap, hd);
                float *q_b = (float *)xalloc_aligned(128u, (size_t)B * nh * hd * sizeof(float));
                float *gate_b = (float *)xalloc_aligned(128u, (size_t)B * nh * hd * sizeof(float));
                float *out_b = (float *)xalloc_aligned(128u, (size_t)B * nh * hd * sizeof(float));
                float *out_s = (float *)xalloc_aligned(128u, (size_t)B * nh * hd * sizeof(float));
                uint8_t *kv_k = (uint8_t *)xalloc_aligned(128u, t_bytes);
                uint8_t *kv_v = (uint8_t *)xalloc_aligned(128u, t_bytes);

                for (size_t j = 0u; j < (size_t)B * nh * hd; j++) {
                    q_b[j] = rng_f32(&rng, 1.5f);
                    gate_b[j] = rng_f32(&rng, 2.0f);
                }
                // Populate full KV buffer (pos0 + B tokens already written, as in batch attention step)
                fill_kv_q8_bufs(kv_k, kv_v, nkv, cap, hd, &rng, 0u, is_sw, 0u, cap);
                float attn_scale = 1.0f / sqrtf((float)hd);

                // Batch dispatch (JOB_KIND_ATTN_B)
                g_ctx.job_kind = JOB_KIND_ATTN_B;
                g_ctx.attn_job.q_buf = q_b;
                g_ctx.attn_job.kv_k_base = (const float *)kv_k;
                g_ctx.attn_job.kv_v_base = (const float *)kv_v;
                g_ctx.attn_job.gate_buf = (hi & 1u) ? gate_b : NULL;
                g_ctx.attn_job.attn_out = out_b;
                g_ctx.attn_job.scores_base = scores;
                g_ctx.attn_job.attn_scale = attn_scale;
                g_ctx.attn_job.n_heads = nh;
                g_ctx.attn_job.n_kv = nkv;
                g_ctx.attn_job.hd = hd;
                g_ctx.attn_job.kv_stride = nkv * hd;
                g_ctx.attn_job.kv_capacity = cap;
                g_ctx.attn_job.is_sliding = is_sw;
                g_ctx.attn_job.pos0 = pos0;
                g_ctx.attn_job.batch = B;
                g_ctx.attn_job.sliding_window = sw;
                g_ctx.attn_job.kv_fmt = KV_FMT_Q8;
                g_ctx.attn_job.head_gate_buf = NULL;
                dispatch_current_job();

                // Sequential B=1 dispatch
                for (uint32_t b = 0u; b < B; b++) {
                    uint32_t pos = pos0 + b;
                    uint32_t slen, sp;
                    if (is_sw) {
                        slen = (pos + 1u < sw) ? (pos + 1u) : sw;
                        sp = (pos + 1u - slen) % cap;
                    } else {
                        slen = pos + 1u;
                        sp = 0u;
                    }
                    dispatch_q8_attn(
                        q_b + (size_t)b * nh * hd,
                        kv_k, kv_v,
                        (hi & 1u) ? (gate_b + (size_t)b * nh * hd) : NULL,
                        out_s + (size_t)b * nh * hd,
                        scores, attn_scale, nh, nkv, hd, cap, is_sw, sp, slen
                    );
                }
                if (memcmp(out_b, out_s, (size_t)B * nh * hd * sizeof(float)) != 0) {
                    fprintf(stderr, "BITEXACT FAIL batch B=%u vs seq (hd=%u sw=%u cap=%u pos0=%u)\n",
                            B, hd, is_sw, cap, pos0);
                    return 1;
                }
                free(q_b); free(gate_b); free(out_b); free(out_s); free(kv_k); free(kv_v);
                checks++;
            }
        }
    }

    free(scores);
    shutdown_dsp_runtime();
    printf("PASS --bitexact: %u checks 0-bit identical (g_sz 1 vs 2/4/5, 1 vs 4 threads, B=2..8 & 32 vs seq incl. sliding wrap)\n",
           checks);
    return 0;
}

// ============================================================================
// Quantized Q4_G32 Matrix Helpers for Full Slab Tests
// ============================================================================

static size_t q4_soa_bytes(uint32_t rows, uint32_t cols, uint32_t *sc_off_out) {
    size_t qs_bytes = (size_t)rows * (cols >> 1);
    size_t sc_off = align_up_sz(qs_bytes, 128u);
    size_t sc_bytes = (size_t)rows * (cols >> 5) * 2u;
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
        sc[i] = ref_f32_to_f16_rne(s);
    }
}

static void ref_fill_rope_aux(float *aux, uint32_t rot, float theta, uint32_t pos, uint32_t stride_half) {
    memset(aux, 0, (size_t)stride_half * 2u * sizeof(float));
    uint32_t half = rot >> 1;
    for (uint32_t k = 0u; k < half; k++) {
        float inv_f = 1.0f / powf(theta, (float)(2u * k) / (float)rot);
        float ang = (float)pos * inv_f;
        aux[k] = cosf(ang);
        aux[stride_half + k] = sinf(ang);
    }
}

static void fill_f32_norm(float *w, uint32_t n, rng_t *r) {
    for (uint32_t i = 0u; i < n; i++) w[i] = 0.8f + 0.4f * ((float)(rng_u32(r) & 255u) / 255.0f);
}

// ============================================================================
// TEST 4: --slabs (Gemma 4, Qwen3.5/GqaDense + sliding wrap-hazard + snapshots,
//         Qwen4 Method 8/16, Method 25 Q8/F16, Method 31 MTP Gemma4 & Qwen3.5)
// ============================================================================

static int test_slab_gemma4_and_mtp(rng_t *rng) {
    // 3 layers: L0 sliding (hd=256), L1 full (hd=512), L2 shared-KV full (hd=512, kv_cache_idx=1)
    const uint32_t hs = 512u, inter = 1024u, n_heads = 4u, n_kv = 2u;
    const uint32_t hd_s = 256u, hd_f = 512u, sw = 6u, sw_cap = 10u, fl_cap = 32u;

    uint8_t *slab = (uint8_t *)xalloc_aligned(128u, 16u * 1024u * 1024u);
    size_t cur = 0u;
    slab_desc_t sd;
    memset(&sd, 0, sizeof(sd));
    sd.num_layers = 3u;
    sd.hidden_size = hs;
    sd.intermediate_size = inter;
    sd.num_heads = n_heads;
    sd.num_kv_heads = n_kv;
    sd.ple_dim = 0u;
    sd.rms_norm_eps = 1e-6f;
    sd.sliding_window = sw;
    sd.kv_format = KV_FMT_Q8;

    size_t sw_t_bytes = align_up_sz(kv_q8_tensor_bytes(n_kv, sw_cap, hd_s), 128u);
    size_t fl_t_bytes = align_up_sz(kv_q8_tensor_bytes(n_kv, fl_cap, hd_f), 128u);
    size_t kv_total = 2u * sw_t_bytes + 2u * fl_t_bytes;
    uint8_t *kv_seq = (uint8_t *)xalloc_low32(kv_total);
    uint8_t *kv_bat = (uint8_t *)xalloc_low32(kv_total);

    for (uint32_t li = 0u; li < 3u; li++) {
        layer_desc_t *L = &sd.layers[li];
        L->layer_idx = li;
        L->is_sliding = (li == 0u) ? 1u : 0u;
        L->is_kv_shared = (li == 2u) ? 1u : 0u;
        L->kv_cache_idx = (li == 0u) ? 0u : 1u;
        L->head_dim = (li == 0u) ? hd_s : hd_f;
        L->q_dim = n_heads * L->head_dim;
        L->kv_dim = n_kv * L->head_dim;
        L->kv_capacity = (li == 0u) ? sw_cap : fl_cap;
        L->kv_k_off = (li == 0u) ? 0u : (uint32_t)(2u * sw_t_bytes);
        L->kv_v_off = (li == 0u) ? (uint32_t)sw_t_bytes : (uint32_t)(2u * sw_t_bytes + fl_t_bytes);
        L->layer_scalar = 1.0f;

        #define ALLOC_NORM(field, len) do { \
            L->field = (uint32_t)cur; \
            fill_f32_norm((float *)(slab + cur), (len), rng); \
            cur += align_up_sz((size_t)(len) * sizeof(float), 128u); \
        } while (0)
        #define ALLOC_Q4(qoff, soff, rows, cols, mag) do { \
            uint32_t _so = 0u; \
            size_t _b = q4_soa_bytes((rows), (cols), &_so); \
            fill_q4_soa(slab + cur, (rows), (cols), rng, (mag)); \
            L->qoff = (uint32_t)cur; \
            L->soff = (uint32_t)(cur + _so); \
            cur += _b; \
        } while (0)

        ALLOC_NORM(in_norm_off, hs);
        ALLOC_NORM(post_attn_norm_off, hs);
        ALLOC_NORM(pre_ffn_norm_off, hs);
        ALLOC_NORM(post_ffn_norm_off, hs);
        ALLOC_NORM(q_norm_off, L->head_dim);
        if (!L->is_kv_shared) ALLOC_NORM(k_norm_off, L->head_dim);
        ALLOC_Q4(q_qs_off, q_sc_off, L->q_dim, hs, 0.08f);
        if (!L->is_kv_shared) {
            ALLOC_Q4(k_qs_off, k_sc_off, L->kv_dim, hs, 0.08f);
            ALLOC_Q4(v_qs_off, v_sc_off, L->kv_dim, hs, 0.08f);
        }
        ALLOC_Q4(o_qs_off, o_sc_off, hs, L->q_dim, 0.08f);
        ALLOC_Q4(gate_qs_off, gate_sc_off, inter, hs, 0.06f);
        ALLOC_Q4(up_qs_off, up_sc_off, inter, hs, 0.06f);
        ALLOC_Q4(down_qs_off, down_sc_off, hs, inter, 0.06f);
        #undef ALLOC_NORM
        #undef ALLOC_Q4
    }

    // Step 1: Error refusal checks on Gemma 4 slab
    {
        float aux1[768]; memset(aux1, 0, sizeof(aux1));
        float hin[512] = {0}, hout[512] = {0};
        uint64_t stats[11] = {0};
        slab_desc_t bad = sd;
        remote_arg args[7] = {
            { .buf = { slab, (uint32_t)cur } },
            { .buf = { &bad, sizeof(bad) } },
            { .buf = { aux1, sizeof(aux1) } },
            { .buf = { hin, sizeof(hin) } },
            { .buf = { hout, sizeof(hout) } },
            { .buf = { kv_seq, (uint32_t)kv_total } },
            { .buf = { stats, sizeof(stats) } },
        };
        bad.kv_format = KV_FMT_F32;
        if (dsp_invoke(MAKE_SCALAR(4, 4, 3), args) == 0) {
            fprintf(stderr, "GEMMA4 FAIL: accepted kv_format=0\n"); return 1;
        }
        bad.kv_format = KV_FMT_F16;
        bad.layers[1].kv_capacity = 16385u;
        if (dsp_invoke(MAKE_SCALAR(4, 4, 3), args) == 0) {
            fprintf(stderr, "GEMMA4 FAIL: accepted F16 kv_cap=16385\n"); return 1;
        }
        bad.kv_format = KV_FMT_Q8;
        bad.layers[1].kv_capacity = 65537u;
        if (dsp_invoke(MAKE_SCALAR(4, 4, 3), args) == 0) {
            fprintf(stderr, "GEMMA4 FAIL: accepted Q8 kv_cap=65537\n"); return 1;
        }
        bad.layers[1].kv_capacity = fl_cap;
        bad.layers[1].head_dim = 192u;
        if (dsp_invoke(MAKE_SCALAR(4, 4, 3), args) == 0) {
            fprintf(stderr, "GEMMA4 FAIL: accepted Q8 non-pow2 head_dim=192\n"); return 1;
        }
    }

    // Step 2: Run 8 tokens sequentially (crossing sliding_window=6 & sw_cap=10 wrap!)
    //         and compare tokens 8..11 (B=4 batch Method 13) vs sequential B=1 (Method 4) 0-bit exact!
    const uint32_t pre_toks = 8u, B = 4u;
    float *h_seq_all = (float *)xalloc_aligned(128u, (pre_toks + B) * hs * sizeof(float));
    for (uint32_t i = 0u; i < (pre_toks + B) * hs; i++) h_seq_all[i] = rng_f32(rng, 0.5f);
    float *h_out_seq = (float *)xalloc_aligned(128u, B * hs * sizeof(float));
    float *h_out_bat = (float *)xalloc_aligned(128u, B * hs * sizeof(float));
    uint64_t stats[11];

    for (uint32_t p = 0u; p < pre_toks; p++) {
        float aux[768];
        ref_fill_rope_aux(aux + 0u, hd_s, 10000.0f, p, 128u);
        ref_fill_rope_aux(aux + 256u, hd_f, 1000000.0f, p, 256u);
        sd.pos = p;
        float hout[512];
        remote_arg args[7] = {
            { .buf = { slab, (uint32_t)cur } },
            { .buf = { &sd, sizeof(sd) } },
            { .buf = { aux, sizeof(aux) } },
            { .buf = { h_seq_all + (size_t)p * hs, hs * sizeof(float) } },
            { .buf = { hout, sizeof(hout) } },
            { .buf = { kv_seq, (uint32_t)kv_total } },
            { .buf = { stats, sizeof(stats) } },
        };
        int rc = dsp_invoke(MAKE_SCALAR(4, 4, 3), args);
        if (rc != 0) { fprintf(stderr, "GEMMA4 B=1 pos=%u failed rc=%d\n", p, rc); return 1; }
    }
    memcpy(kv_bat, kv_seq, kv_total);

    // Sequential B=1 for pos=8..11 (wraps sw_cap=10!)
    for (uint32_t b = 0u; b < B; b++) {
        uint32_t p = pre_toks + b;
        float aux[768];
        ref_fill_rope_aux(aux + 0u, hd_s, 10000.0f, p, 128u);
        ref_fill_rope_aux(aux + 256u, hd_f, 1000000.0f, p, 256u);
        sd.pos = p;
        remote_arg args[7] = {
            { .buf = { slab, (uint32_t)cur } },
            { .buf = { &sd, sizeof(sd) } },
            { .buf = { aux, sizeof(aux) } },
            { .buf = { h_seq_all + (size_t)p * hs, hs * sizeof(float) } },
            { .buf = { h_out_seq + (size_t)b * hs, hs * sizeof(float) } },
            { .buf = { kv_seq, (uint32_t)kv_total } },
            { .buf = { stats, sizeof(stats) } },
        };
        int rc = dsp_invoke(MAKE_SCALAR(4, 4, 3), args);
        if (rc != 0) { fprintf(stderr, "GEMMA4 seq pos=%u failed rc=%d\n", p, rc); return 1; }
    }

    // Batch B=4 (Method 13) for pos=8..11
    {
        float *aux_b = (float *)xalloc_aligned(128u, (size_t)B * 768u * sizeof(float));
        for (uint32_t b = 0u; b < B; b++) {
            uint32_t p = pre_toks + b;
            float tmp_s[256], tmp_f[512];
            ref_fill_rope_aux(tmp_s, hd_s, 10000.0f, p, 128u);
            ref_fill_rope_aux(tmp_f, hd_f, 1000000.0f, p, 256u);
            memcpy(aux_b + (size_t)b * 128u, tmp_s, 128u * sizeof(float));
            memcpy(aux_b + (size_t)(B + b) * 128u, tmp_s + 128u, 128u * sizeof(float));
            memcpy(aux_b + (size_t)2u * B * 128u + (size_t)b * 256u, tmp_f, 256u * sizeof(float));
            memcpy(aux_b + (size_t)2u * B * 128u + (size_t)(B + b) * 256u, tmp_f + 256u, 256u * sizeof(float));
        }
        sd.pos = pre_toks;
        remote_arg args[7] = {
            { .buf = { slab, (uint32_t)cur } },
            { .buf = { &sd, sizeof(sd) } },
            { .buf = { aux_b, (uint32_t)(B * 768u * sizeof(float)) } },
            { .buf = { h_seq_all + (size_t)pre_toks * hs, B * hs * sizeof(float) } },
            { .buf = { h_out_bat, B * hs * sizeof(float) } },
            { .buf = { kv_bat, (uint32_t)kv_total } },
            { .buf = { stats, sizeof(stats) } },
        };
        int rc = dsp_invoke(MAKE_SCALAR(13, 4, 3), args);
        free(aux_b);
        if (rc != 0) { fprintf(stderr, "GEMMA4 Method 13 B=4 failed rc=%d\n", rc); return 1; }
    }

    if (memcmp(h_out_seq, h_out_bat, B * hs * sizeof(float)) != 0 ||
        memcmp(kv_seq, kv_bat, kv_total) != 0) {
        fprintf(stderr, "GEMMA4 Q8 FAIL: B=4 prefill != sequential B=1 (output or KV mismatch)!\n");
        return 1;
    }

    // Step 3: Method 25 (op_read_gemma4_mtp_kv) in Q8 mode across sliding ring wrap (from=8, to=12)
    {
        uint32_t from = 8u, to = 12u, n_slots = to - from;
        uint32_t params[15] = {
            (uint32_t)(uintptr_t)kv_seq,
            sd.layers[0].kv_k_off, sd.layers[0].kv_v_off, n_kv, hd_s, sw_cap,
            sd.layers[1].kv_k_off, sd.layers[1].kv_v_off, n_kv, hd_f, fl_cap,
            from, to, from % sw_cap, KV_FMT_Q8
        };
        size_t sw_row_b = hd_s + (hd_s >> 4);
        size_t fl_row_b = hd_f + (hd_f >> 4);
        size_t need_b = 2u * n_slots * n_kv * (sw_row_b + fl_row_b);
        uint8_t *raw = (uint8_t *)xalloc_aligned(128u, need_b);
        remote_arg args[2] = {
            { .buf = { params, sizeof(params) } },
            { .buf = { raw, (uint32_t)need_b } },
        };
        int rc = dsp_invoke(MAKE_SCALAR(25, 1, 1), args);
        if (rc != 0) { fprintf(stderr, "Method 25 Q8 failed rc=%d\n", rc); return 1; }

        // Check every byte matches kv_seq head-major q and sc arrays!
        const uint8_t *p = raw;
        size_t sw_sc_off = kv_q8_scale_offset(n_kv, sw_cap, hd_s);
        size_t fl_sc_off = kv_q8_scale_offset(n_kv, fl_cap, hd_f);
        for (uint32_t is_v = 0u; is_v < 2u; is_v++) {
            const uint8_t *base = kv_seq + (is_v ? sd.layers[0].kv_v_off : sd.layers[0].kv_k_off);
            for (uint32_t s = 0u; s < n_slots; s++) {
                uint32_t phys = (from + s) % sw_cap;
                for (uint32_t h = 0u; h < n_kv; h++) {
                    size_t idx = (size_t)h * sw_cap + phys;
                    if (memcmp(p, base + idx * hd_s, hd_s) != 0) {
                        fprintf(stderr, "Method 25 Q8 sw q mismatch\n"); return 1;
                    }
                    p += hd_s;
                    if (memcmp(p, base + sw_sc_off + idx * (hd_s >> 4), hd_s >> 4) != 0) {
                        fprintf(stderr, "Method 25 Q8 sw sc mismatch\n"); return 1;
                    }
                    p += (hd_s >> 4);
                }
            }
        }
        for (uint32_t is_v = 0u; is_v < 2u; is_v++) {
            const uint8_t *base = kv_seq + (is_v ? sd.layers[1].kv_v_off : sd.layers[1].kv_k_off);
            for (uint32_t s = 0u; s < n_slots; s++) {
                uint32_t phys = from + s;
                for (uint32_t h = 0u; h < n_kv; h++) {
                    size_t idx = (size_t)h * fl_cap + phys;
                    if (memcmp(p, base + idx * hd_f, hd_f) != 0) {
                        fprintf(stderr, "Method 25 Q8 fl q mismatch\n"); return 1;
                    }
                    p += hd_f;
                    if (memcmp(p, base + fl_sc_off + idx * (hd_f >> 4), hd_f >> 4) != 0) {
                        fprintf(stderr, "Method 25 Q8 fl sc mismatch\n"); return 1;
                    }
                    p += (hd_f >> 4);
                }
            }
        }
        free(raw);
    }

    // Step 4: Method 31 subop 4 (op_mtp_gemma4) reading Q8 target KV!
    {
        uint32_t mtp_h = 256u, mtp_inter = 512u, mtp_vocab = 256u, k_max = 2u;
        uint8_t *mtp_w = (uint8_t *)xalloc_low32(8u * 1024u * 1024u);
        uint8_t *lm_w  = (uint8_t *)xalloc_low32(1u * 1024u * 1024u);
        size_t mc = 0u;
        mtp_gemma4_desc_t D;
        memset(&D, 0, sizeof(D));
        D.subop = MTP_SUBOP_GEMMA4_DRAFT;
        D.k_max = k_max;
        D.backbone_hidden_size = hs;
        D.hidden_size = mtp_h;
        D.intermediate_size = mtp_inter;
        D.num_layers = 2u;
        D.num_heads = n_heads;
        D.num_kv_heads = n_kv;
        D.head_dim = hd_s;
        D.global_head_dim = hd_f;
        D.vocab_size = mtp_vocab;
        D.lm_head_dtype = MAT_DTYPE_Q4_G32;
        D.lm_head_layout = MTP_Q4_LAYOUT_LEGACY;
        D.rms_norm_eps = 1e-6f;
        D.embed_scale = 1.0f;
        D.sliding_window = sw;
        D.kv_len = pre_toks + B;
        D.sw_kv_cap = sw_cap;
        D.fl_kv_cap = fl_cap;
        D.sw_k_off = sd.layers[0].kv_k_off;
        D.sw_v_off = sd.layers[0].kv_v_off;
        D.fl_k_off = sd.layers[1].kv_k_off;
        D.fl_v_off = sd.layers[1].kv_v_off;
        D.target_kv_va = (uint32_t)(uintptr_t)kv_seq;
        D.weight_slab_va = (uint32_t)(uintptr_t)mtp_w;
        D.kv_format = KV_FMT_Q8;

        #define M_NORM(f, n) do { D.f = (uint32_t)mc; fill_f32_norm((float *)(mtp_w + mc), (n), rng); mc += align_up_sz((size_t)(n)*4u, 128u); } while(0)
        #define M_Q4(qo, so, r, c) do { uint32_t _s=0u; size_t _b=q4_soa_bytes((r),(c),&_s); fill_q4_soa(mtp_w+mc,(r),(c),rng,0.05f); D.qo=(uint32_t)mc; D.so=(uint32_t)(mc+_s); mc+=_b; } while(0)
        M_Q4(pre_qs_off, pre_sc_off, mtp_h, hs + mtp_h);
        M_Q4(post_qs_off, post_sc_off, mtp_h, mtp_h);
        M_NORM(final_norm_off, mtp_h);
        for (uint32_t li = 0u; li < 2u; li++) {
            mtp_gemma4_layer_desc_t *ML = &D.layers[li];
            uint32_t lhd = (li == 0u) ? hd_s : hd_f;
            ML->is_sliding = (li == 0u) ? 1u : 0u;
            ML->head_dim = lhd;
            ML->layer_scalar = 1.0f;
            #define ML_NORM(f, n) do { ML->f = (uint32_t)mc; fill_f32_norm((float *)(mtp_w + mc), (n), rng); mc += align_up_sz((size_t)(n)*4u, 128u); } while(0)
            #define ML_Q4(qo, so, r, c) do { uint32_t _s=0u; size_t _b=q4_soa_bytes((r),(c),&_s); fill_q4_soa(mtp_w+mc,(r),(c),rng,0.05f); ML->qo=(uint32_t)mc; ML->so=(uint32_t)(mc+_s); mc+=_b; } while(0)
            ML_NORM(in_ln_off, mtp_h);
            ML_NORM(post_attn_ln_off, mtp_h);
            ML_NORM(pre_ffn_ln_off, mtp_h);
            ML_NORM(post_ffn_ln_off, mtp_h);
            ML_NORM(q_norm_off, lhd);
            ML_Q4(q_qs_off, q_sc_off, n_heads * lhd, mtp_h);
            ML_Q4(o_qs_off, o_sc_off, mtp_h, n_heads * lhd);
            ML_Q4(gate_qs_off, gate_sc_off, mtp_inter, mtp_h);
            ML_Q4(up_qs_off, up_sc_off, mtp_inter, mtp_h);
            ML_Q4(down_qs_off, down_sc_off, mtp_h, mtp_inter);
            #undef ML_NORM
            #undef ML_Q4
        }
        // Head embeddings & LM head (Q4)
        uint32_t h_sc_off = 0u;
        size_t h_bytes = q4_soa_bytes(mtp_vocab, mtp_h, &h_sc_off);
        fill_q4_soa(mtp_w + mc, mtp_vocab, mtp_h, rng, 0.05f);
        D.head_qs_va = (uint32_t)(uintptr_t)(mtp_w + mc);
        D.head_sc_off = h_sc_off;
        mc += h_bytes;

        uint32_t lm_sc_off = 0u;
        q4_soa_bytes(mtp_vocab, hs, &lm_sc_off);
        fill_q4_soa(lm_w, mtp_vocab, hs, rng, 0.05f);
        D.target_lm_head_va = (uint32_t)(uintptr_t)lm_w;
        D.target_lm_head_sc_off = lm_sc_off;
        #undef M_NORM
        #undef M_Q4

        float rope_buf[768];
        ref_fill_rope_aux(rope_buf, hd_s, 10000.0f, pre_toks + B, hd_s >> 1);
        ref_fill_rope_aux(rope_buf + hd_s, hd_f, 1000000.0f, pre_toks + B, hd_f >> 1);
        mtp_draft_out_t dout;
        uint64_t mstats[8] = {0};
        remote_arg args[5] = {
            { .buf = { &D, sizeof(D) } },
            { .buf = { h_out_seq, hs * sizeof(float) } },
            { .buf = { rope_buf, sizeof(rope_buf) } },
            { .buf = { &dout, sizeof(dout) } },
            { .buf = { mstats, sizeof(mstats) } },
        };
        int rc = dsp_invoke(MAKE_SCALAR(31, 3, 2), args);
        if (rc != 0 || dout.produced != k_max) {
            fprintf(stderr, "MTP GEMMA4 Q8 FAIL: rc=%d produced=%u\n", rc, dout.produced);
            return 1;
        }
        // Check capacity limit refusal for F16 vs acceptance check for Q8
        D.kv_format = KV_FMT_F16;
        D.fl_kv_cap = 16385u;
        if (dsp_invoke(MAKE_SCALAR(31, 3, 2), args) == 0) {
            fprintf(stderr, "MTP GEMMA4 FAIL: accepted F16 fl_kv_cap=16385\n"); return 1;
        }
        xfree_low32(mtp_w, 8u * 1024u * 1024u);
        xfree_low32(lm_w, 1u * 1024u * 1024u);
    }

    free(slab); free(h_seq_all); free(h_out_seq); free(h_out_bat);
    xfree_low32(kv_seq, kv_total); xfree_low32(kv_bat, kv_total);
    return 0;
}

static int test_slab_qwen35_dense_sliding_and_mtp(rng_t *rng) {
    // Test BOTH:
    //  (A) Dense full-attn Q8 (hd=64 ungated & hd=128 gated + QK-norm) B=4 vs sequential 0-bit exact
    //  (B) Sliding-window Q8 (is_full_attn == 2, sw=8, pos0=6, B=4 -> sw_wrap_hazard!) with Q8 ring
    //      snapshots + Method 18 rollback restore parity!
    //  (C) Method 31 op_mtp_qwen35 in Q8 (commit + draft, plus cap=20000 accepted in Q8, rejected in F16)

    // (A) + (B) combined in a 2-layer slab (L0=FullAttn, L1=SlidingAttn, hd=64 then hd=128)
    const uint32_t hds[2] = { 64u, 128u };
    for (uint32_t hi = 0u; hi < 2u; hi++) {
        uint32_t hd = hds[hi];
        uint32_t hs = 512u, inter = 1024u, n_heads = 8u, n_kv = 2u;
        uint32_t q_dim = n_heads * hd, kv_dim = n_kv * hd;
        uint32_t sw = 8u, kv_cap = 32u;
        uint32_t gated = hi; // hi=0: ungated hd=64; hi=1: gated + qk_norm hd=128
        uint32_t q_proj_rows = gated ? (2u * q_dim) : q_dim;

        uint8_t *slab = (uint8_t *)xalloc_aligned(128u, 16u * 1024u * 1024u);
        size_t cur = 0u;
        size_t fl_t_b = align_up_sz(kv_q8_tensor_bytes(n_kv, kv_cap, hd), 128u);
        size_t sw_t_b = align_up_sz(kv_q8_tensor_bytes(n_kv, sw, hd), 128u);
        size_t state_sz = 2u * fl_t_b + 2u * sw_t_b;
        uint8_t *st_seq = (uint8_t *)xalloc_low32(state_sz);
        uint8_t *st_bat = (uint8_t *)xalloc_low32(state_sz);

        // Snapshot slot layout for Q8 sliding layer (per COMMON.md):
        //   snap_conv_off: K [n_kv][hd] + align128(n_kv*hd) + u16[n_kv][hd/32]
        //   snap_s_off   : V [n_kv][hd] + align128(n_kv*hd) + u16[n_kv][hd/32]
        size_t snap_half = align_up_sz(kv_q8_scale_offset(n_kv, 1u, hd) + (size_t)n_kv * (hd >> 5) * 2u, 128u);
        size_t snap_stride = 2u * snap_half;
        uint8_t *snap_buf = (uint8_t *)xalloc_low32(4u * snap_stride);

        qwen35_slab_desc_t sd;
        memset(&sd, 0, sizeof(sd));
        sd.num_layers = 2u;
        sd.hidden_size = hs;
        sd.intermediate_size = inter;
        sd.num_heads = n_heads;
        sd.num_kv_heads = n_kv;
        sd.head_dim = hd;
        sd.rotary_dim = hd;
        sd.kv_capacity = kv_cap;
        sd.rms_norm_eps = 1e-6f;
        sd.attention_scale = 1.0f / sqrtf((float)hd);
        sd.flags = QWEN35_SLAB_FLAG_KV_Q8 | (gated ? (QWEN35_SLAB_FLAG_QK_NORM | QWEN35_SLAB_FLAG_GATED_ATTN) : 0u);
        sd.sliding_window = sw;

        for (uint32_t li = 0u; li < 2u; li++) {
            qwen35_layer_desc_t *L = &sd.layers[li];
            L->layer_idx = li;
            L->is_full_attn = (li == 0u) ? QWEN35_LAYER_FULL_ATTN : QWEN35_LAYER_SLIDING_ATTN;
            L->kv_k_off = (li == 0u) ? 0u : (uint32_t)(2u * fl_t_b);
            L->kv_v_off = (li == 0u) ? (uint32_t)fl_t_b : (uint32_t)(2u * fl_t_b + sw_t_b);
            L->snap_conv_off = 0u;
            L->snap_s_off = (uint32_t)snap_half;

            #define Q35_NORM(f, len) do { L->f = (uint32_t)cur; fill_f32_norm((float *)(slab + cur), (len), rng); cur += align_up_sz((size_t)(len)*4u, 128u); } while(0)
            #define Q35_Q4(qo, so, r, c, mag) do { uint32_t _s=0u; size_t _b=q4_soa_bytes((r),(c),&_s); fill_q4_soa(slab+cur,(r),(c),rng,(mag)); L->qo=(uint32_t)cur; L->so=(uint32_t)(cur+_s); cur+=_b; } while(0)
            Q35_NORM(attn_norm_off, hs);
            Q35_NORM(post_attn_norm_off, hs);
            if (gated) { Q35_NORM(q_norm_off, hd); Q35_NORM(k_norm_off, hd); }
            Q35_Q4(q_qs_off, q_sc_off, q_proj_rows, hs, 0.08f);
            Q35_Q4(k_qs_off, k_sc_off, kv_dim, hs, 0.08f);
            Q35_Q4(v_qs_off, v_sc_off, kv_dim, hs, 0.08f);
            Q35_Q4(o_qs_off, o_sc_off, hs, q_dim, 0.08f);
            Q35_Q4(ffn_gate_qs_off, ffn_gate_sc_off, inter, hs, 0.06f);
            Q35_Q4(ffn_up_qs_off, ffn_up_sc_off, inter, hs, 0.06f);
            Q35_Q4(ffn_down_qs_off, ffn_down_sc_off, hs, inter, 0.06f);
            #undef Q35_NORM
            #undef Q35_Q4
        }

        // Refusal checks (F16 > 16384 rejected, Q8 > 65536 rejected)
        {
            qwen35_slab_desc_t bad = sd;
            float aux1[128] = {0}, hin[512] = {0}, hout[512] = {0};
            uint64_t st[6] = {0};
            remote_arg args[7] = {
                { .buf = { slab, (uint32_t)cur } },
                { .buf = { &bad, sizeof(bad) } },
                { .buf = { aux1, sizeof(aux1) } },
                { .buf = { hin, sizeof(hin) } },
                { .buf = { hout, sizeof(hout) } },
                { .buf = { st_seq, (uint32_t)state_sz } },
                { .buf = { st, sizeof(st) } },
            };
            bad.flags &= ~QWEN35_SLAB_FLAG_KV_Q8;
            bad.kv_capacity = 16385u;
            if (dsp_invoke(MAKE_SCALAR(7, 4, 3), args) == 0) {
                fprintf(stderr, "QWEN35 FAIL: accepted F16 kv_cap=16385\n"); return 1;
            }
            bad.flags |= QWEN35_SLAB_FLAG_KV_Q8;
            bad.kv_capacity = 65537u;
            if (dsp_invoke(MAKE_SCALAR(7, 4, 3), args) == 0) {
                fprintf(stderr, "QWEN35 FAIL: accepted Q8 kv_cap=65537\n"); return 1;
            }
        }

        // Prime 6 tokens sequentially (pos=0..5), then run B=4 at pos0=6..9!
        // Since sw=8, pos0=6..9 wraps ring slots 6,7,0,1 -> triggers sw_wrap_hazard AND ring snapshots!
        const uint32_t pos0 = 6u, B = 4u;
        float *h_in = (float *)xalloc_aligned(128u, (pos0 + B) * hs * sizeof(float));
        for (uint32_t i = 0u; i < (pos0 + B) * hs; i++) h_in[i] = rng_f32(rng, 0.5f);
        float *out_seq = (float *)xalloc_aligned(128u, B * hs * sizeof(float));
        float *out_bat = (float *)xalloc_aligned(128u, B * hs * sizeof(float));
        uint64_t stats[6];

        for (uint32_t p = 0u; p < pos0; p++) {
            float aux[128];
            ref_fill_rope_aux(aux, hd, 1000000.0f, p, 64u);
            sd.pos = p;
            float hout[512];
            remote_arg args[7] = {
                { .buf = { slab, (uint32_t)cur } },
                { .buf = { &sd, sizeof(sd) } },
                { .buf = { aux, sizeof(aux) } },
                { .buf = { h_in + (size_t)p * hs, hs * sizeof(float) } },
                { .buf = { hout, sizeof(hout) } },
                { .buf = { st_seq, (uint32_t)state_sz } },
                { .buf = { stats, sizeof(stats) } },
            };
            int rc = dsp_invoke(MAKE_SCALAR(7, 4, 3), args);
            if (rc != 0) { fprintf(stderr, "QWEN35 B=1 pos=%u failed rc=%d\n", p, rc); return 1; }
        }
        memcpy(st_bat, st_seq, state_sz);

        // Save copy of state after pos0+1 (pos=7) to verify rollback!
        uint8_t *st_after_2 = (uint8_t *)xalloc_aligned(128u, state_sz);

        for (uint32_t b = 0u; b < B; b++) {
            uint32_t p = pos0 + b;
            float aux[128];
            ref_fill_rope_aux(aux, hd, 1000000.0f, p, 64u);
            sd.pos = p;
            remote_arg args[7] = {
                { .buf = { slab, (uint32_t)cur } },
                { .buf = { &sd, sizeof(sd) } },
                { .buf = { aux, sizeof(aux) } },
                { .buf = { h_in + (size_t)p * hs, hs * sizeof(float) } },
                { .buf = { out_seq + (size_t)b * hs, hs * sizeof(float) } },
                { .buf = { st_seq, (uint32_t)state_sz } },
                { .buf = { stats, sizeof(stats) } },
            };
            int rc = dsp_invoke(MAKE_SCALAR(7, 4, 3), args);
            if (rc != 0) { fprintf(stderr, "QWEN35 seq pos=%u failed rc=%d\n", p, rc); return 1; }
            if (b == 1u) memcpy(st_after_2, st_seq, state_sz);
        }

        // Batch Method 12 with snap_dsp_va enabled!
        {
            float *aux_b = (float *)xalloc_aligned(128u, B * 128u * sizeof(float));
            for (uint32_t b = 0u; b < B; b++) ref_fill_rope_aux(aux_b + b * 128u, hd, 1000000.0f, pos0 + b, 64u);
            sd.pos = pos0;
            sd.snap_dsp_va = (uint32_t)(uintptr_t)snap_buf;
            sd.snap_step_stride = (uint32_t)snap_stride;
            remote_arg args[7] = {
                { .buf = { slab, (uint32_t)cur } },
                { .buf = { &sd, sizeof(sd) } },
                { .buf = { aux_b, B * 128u * sizeof(float) } },
                { .buf = { h_in + (size_t)pos0 * hs, B * hs * sizeof(float) } },
                { .buf = { out_bat, B * hs * sizeof(float) } },
                { .buf = { st_bat, (uint32_t)state_sz } },
                { .buf = { stats, sizeof(stats) } },
            };
            int rc = dsp_invoke(MAKE_SCALAR(12, 4, 3), args);
            free(aux_b);
            if (rc != 0) { fprintf(stderr, "QWEN35 Method 12 B=4 failed rc=%d\n", rc); return 1; }
        }

        if (memcmp(out_seq, out_bat, B * hs * sizeof(float)) != 0 ||
            memcmp(st_seq, st_bat, state_sz) != 0) {
            fprintf(stderr, "QWEN35 Q8 FAIL (hd=%u): B=4 sw_wrap_hazard != sequential B=1!\n", hd);
            return 1;
        }

        // Verify Q8 ring snapshot rollback via Method 18:
        // Steps b=2 (pos=8 -> slot 0) and b=3 (pos=9 -> slot 1) overwrote slots 0 and 1!
        // Restore saved slots from snap_buf[2] and snap_buf[3] into st_bat via Method 18!
        {
            qwen35_restore_desc_t rdesc;
            memset(&rdesc, 0, sizeof(rdesc));
            rdesc.state_dsp_va = (uint32_t)(uintptr_t)st_bat;
            const qwen35_layer_desc_t *SL = &sd.layers[1];
            size_t sc_off = kv_q8_scale_offset(n_kv, sw, hd);
            size_t snap_sc_off = kv_q8_scale_offset(n_kv, 1u, hd);
            uint32_t sc_row_b = (hd >> 5) * 2u;

            for (uint32_t b = 2u; b < B; b++) {
                uint32_t slot = (pos0 + b) % sw;
                rdesc.snap_slot_dsp_va = (uint32_t)(uintptr_t)(snap_buf + (b - 1u) * snap_stride);
                rdesc.num_entries = 0u;
                for (uint32_t h = 0u; h < n_kv; h++) {
                    size_t idx = (size_t)h * sw + slot;
                    // K q + K sc
                    rdesc.entries[rdesc.num_entries++] = (memcpy_entry_t){
                        (uint32_t)(SL->kv_k_off + idx * hd),
                        (uint32_t)(SL->snap_conv_off + (size_t)h * hd), hd
                    };
                    rdesc.entries[rdesc.num_entries++] = (memcpy_entry_t){
                        (uint32_t)(SL->kv_k_off + sc_off + idx * sc_row_b),
                        (uint32_t)(SL->snap_conv_off + snap_sc_off + (size_t)h * sc_row_b), sc_row_b
                    };
                    // V q + V sc
                    rdesc.entries[rdesc.num_entries++] = (memcpy_entry_t){
                        (uint32_t)(SL->kv_v_off + idx * hd),
                        (uint32_t)(SL->snap_s_off + (size_t)h * hd), hd
                    };
                    rdesc.entries[rdesc.num_entries++] = (memcpy_entry_t){
                        (uint32_t)(SL->kv_v_off + sc_off + idx * sc_row_b),
                        (uint32_t)(SL->snap_s_off + snap_sc_off + (size_t)h * sc_row_b), sc_row_b
                    };
                }
                uint64_t rstats[2] = {0};
                remote_arg rargs[2] = {
                    { .buf = { &rdesc, sizeof(rdesc) } },
                    { .buf = { rstats, sizeof(rstats) } },
                };
                int rc = dsp_invoke(MAKE_SCALAR(18, 1, 1), rargs);
                if (rc != 0) { fprintf(stderr, "Method 18 Q8 snapshot restore failed rc=%d\n", rc); return 1; }
            }
            // Compare sliding layer K and V tensors in st_bat vs st_after_2 -> MUST be 0-bit identical!
            if (memcmp(st_bat + SL->kv_k_off, st_after_2 + SL->kv_k_off, 2u * sw_t_b) != 0) {
                fprintf(stderr, "QWEN35 Q8 SNAPSHOT FAIL (hd=%u): restored sliding KV != st_after_2!\n", hd);
                return 1;
            }
        }

        free(slab); free(h_in); free(out_seq); free(out_bat); free(st_after_2);
        xfree_low32(st_seq, state_sz); xfree_low32(st_bat, state_sz); xfree_low32(snap_buf, 4u * snap_stride);
    }

    // (C) Method 31 op_mtp_qwen35 in Q8 (commit + draft + cap > 16384 accepted for Q8, rejected for F16)
    {
        uint32_t hs = 512u, inter = 1024u, n_heads = 4u, n_kv = 2u, hd = 128u, vocab = 256u;
        uint32_t kv_cap = 20000u; // > 16384!
        size_t kv_t_b = align_up_sz(kv_q8_tensor_bytes(n_kv, kv_cap, hd), 128u);
        uint8_t *mtp_w = (uint8_t *)xalloc_low32(8u * 1024u * 1024u);
        uint8_t *kv_b  = (uint8_t *)xalloc_low32(2u * kv_t_b);
        uint8_t *lm_w  = (uint8_t *)xalloc_low32(1u * 1024u * 1024u);
        size_t mc = 0u;

        mtp_qwen35_desc_t D;
        memset(&D, 0, sizeof(D));
        D.subop = MTP_SUBOP_QWEN35_DRAFT;
        D.n_commit = 2u;
        D.k_max = 2u;
        D.n_extra = 0u;
        D.kv_len0 = 0u;
        D.kv_capacity = kv_cap;
        D.hidden_size = hs;
        D.intermediate_size = inter;
        D.num_heads = n_heads;
        D.num_kv_heads = n_kv;
        D.head_dim = hd;
        D.rotary_dim = 64u;
        D.vocab_size = vocab;
        D.shortlist_n = vocab;
        D.mat_dtype = MAT_DTYPE_Q4_G32;
        D.lm_head_dtype = MAT_DTYPE_Q4_G32;
        D.lm_head_layout = MTP_Q4_LAYOUT_LEGACY;
        D.rms_norm_eps = 1e-6f;
        D.kv_format = KV_FMT_Q8;
        D.weight_slab_va = (uint32_t)(uintptr_t)mtp_w;
        D.kv_buf_va = (uint32_t)(uintptr_t)kv_b;
        D.lm_head_va = (uint32_t)(uintptr_t)lm_w;
        D.kv_v_off = (uint32_t)kv_t_b;

        #define MQ_NORM(f, n) do { D.f = (uint32_t)mc; fill_f32_norm((float *)(mtp_w + mc), (n), rng); mc += align_up_sz((size_t)(n)*4u, 128u); } while(0)
        #define MQ_Q4(qo, so, r, c) do { uint32_t _s=0u; size_t _b=q4_soa_bytes((r),(c),&_s); fill_q4_soa(mtp_w+mc,(r),(c),rng,0.05f); D.qo=(uint32_t)mc; D.so=(uint32_t)(mc+_s); mc+=_b; } while(0)
        MQ_NORM(pre_fc_norm_e_off, hs);
        MQ_NORM(pre_fc_norm_h_off, hs);
        MQ_NORM(input_ln_off, hs);
        MQ_NORM(q_norm_off, hd);
        MQ_NORM(k_norm_off, hd);
        MQ_NORM(post_attn_ln_off, hs);
        MQ_NORM(final_norm_off, hs);
        MQ_Q4(fc_qs_off, fc_sc_off, hs, 2u * hs);
        MQ_Q4(q_qs_off, q_sc_off, 2u * n_heads * hd, hs);
        MQ_Q4(k_qs_off, k_sc_off, n_kv * hd, hs);
        MQ_Q4(v_qs_off, v_sc_off, n_kv * hd, hs);
        MQ_Q4(o_qs_off, o_sc_off, hs, n_heads * hd);
        MQ_Q4(gate_qs_off, gate_sc_off, inter, hs);
        MQ_Q4(up_qs_off, up_sc_off, inter, hs);
        MQ_Q4(down_qs_off, down_sc_off, hs, inter);

        uint32_t lm_sc_off = 0u;
        q4_soa_bytes(vocab, hs, &lm_sc_off);
        fill_q4_soa(lm_w, vocab, hs, rng, 0.05f);
        D.lm_head_sc_off = lm_sc_off;
        #undef MQ_NORM
        #undef MQ_Q4

        uint32_t ctoks[2] = { 3u, 17u };
        float h_buf[3 * 512];
        for (uint32_t i = 0u; i < 3u * hs; i++) h_buf[i] = rng_f32(rng, 0.4f);
        float cs_buf[4 * 128];
        for (uint32_t i = 0u; i < 4u; i++) ref_fill_rope_aux(cs_buf + i * 128u, 64u, 1000000.0f, i, 64u);
        uint32_t extra_dummy = 0u;
        mtp_draft_out_t dout;
        uint64_t mstats[8] = {0};

        remote_arg args[7] = {
            { .buf = { &D, sizeof(D) } },
            { .buf = { ctoks, sizeof(ctoks) } },
            { .buf = { h_buf, sizeof(h_buf) } },
            { .buf = { cs_buf, sizeof(cs_buf) } },
            { .buf = { &extra_dummy, sizeof(extra_dummy) } },
            { .buf = { &dout, sizeof(dout) } },
            { .buf = { mstats, sizeof(mstats) } },
        };
        int rc = dsp_invoke(MAKE_SCALAR(31, 5, 2), args);
        if (rc != 0 || dout.produced != 2u) {
            fprintf(stderr, "MTP QWEN35 Q8 cap=20000 FAIL: rc=%d produced=%u\n", rc, dout.produced);
            return 1;
        }
        // Verify F16 refuses cap=20000!
        D.kv_format = KV_FMT_F16;
        if (dsp_invoke(MAKE_SCALAR(31, 5, 2), args) == 0) {
            fprintf(stderr, "MTP QWEN35 FAIL: accepted F16 kv_cap=20000\n");
            return 1;
        }
        xfree_low32(mtp_w, 8u * 1024u * 1024u);
        xfree_low32(kv_b, 2u * kv_t_b);
        xfree_low32(lm_w, 1u * 1024u * 1024u);
    }

    return 0;
}

static int test_slab_qwen4(rng_t *rng) {
    // Full-attention Qwen4 layer in Q8 (Q4_LAYER_FLAG_KV_Q8, also with Q4_LAYER_FLAG_KV_FP16 set
    // to prove Q8 wins over FP16!), comparing Method 8 (B=1 sequential) vs Method 16 (B=4 prefill)
    // 0-bit exact!
    uint32_t hs = 512u, hc = 1u, n_heads = 4u, n_kv = 2u, hd = 128u;
    uint32_t q_dim = n_heads * hd, kv_dim = n_kv * hd;
    uint32_t num_exp = 4u, top_k = 2u, shexp_inter = 512u, kv_cap = 32u;

    uint8_t *slab = (uint8_t *)xalloc_low32(8u * 1024u * 1024u);
    size_t cur = 0u;
    size_t kv_t_b = align_up_sz(kv_q8_tensor_bytes(n_kv, kv_cap, hd), 128u);
    uint8_t *st_seq = (uint8_t *)xalloc_low32(2u * kv_t_b);
    uint8_t *st_bat = (uint8_t *)xalloc_low32(2u * kv_t_b);

    qwen4_layer_desc_t L;
    memset(&L, 0, sizeof(L));
    L.is_full_attn = 1u;
    L.hidden_size = hs;
    L.hc_count = hc;
    L.hc_lowrank = 0u;
    L.num_heads = n_heads;
    L.num_kv_heads = n_kv;
    L.head_dim = hd;
    L.rotary_dim = 64u;
    L.num_experts = num_exp;
    L.top_k = top_k;
    L.shexp_inter = shexp_inter;
    L.kv_capacity = kv_cap;
    L.rms_norm_eps = 1e-6f;
    L.slab_dsp_va = (uint32_t)(uintptr_t)slab;
    L.state_dsp_va = (uint32_t)(uintptr_t)st_seq;
    L.kv_k_off = 0u;
    L.kv_v_off = (uint32_t)kv_t_b;
    // Set BOTH Q4_LAYER_FLAG_KV_Q8 and Q4_LAYER_FLAG_KV_FP16 -> Q8 must win!
    L.layer_flags = Q4_LAYER_FLAG_STD_RESIDUAL | Q4_LAYER_FLAG_KV_Q8 | Q4_LAYER_FLAG_KV_FP16;
    L.attention_scale = 1.0f / sqrtf((float)hd);

    #define Q4_NORM(f, n) do { L.f = (uint32_t)cur; fill_f32_norm((float *)(slab + cur), (n), rng); cur += align_up_sz((size_t)(n)*4u, 128u); } while(0)
    #define Q4_MAT(qo, so, r, c, mag) do { uint32_t _s=0u; size_t _b=q4_soa_bytes((r),(c),&_s); fill_q4_soa(slab+cur,(r),(c),rng,(mag)); L.qo=(uint32_t)cur; L.so=(uint32_t)(cur+_s); cur+=_b; } while(0)
    Q4_NORM(hc_attn_norm_off, hs);
    Q4_NORM(q_norm_off, hd);
    Q4_NORM(k_norm_off, hd);
    Q4_NORM(hc_ffn_norm_off, hs);
    Q4_MAT(q_qs_off, q_sc_off, 2u * q_dim, hs, 0.08f);
    Q4_MAT(k_qs_off, k_sc_off, kv_dim, hs, 0.08f);
    Q4_MAT(v_qs_off, v_sc_off, kv_dim, hs, 0.08f);
    Q4_MAT(o_qs_off, o_sc_off, hs, q_dim, 0.08f);
    // Router F32 [num_exp * hs] + shexp_gate_inp [hs]
    L.router_f32_off = (uint32_t)cur;
    for (uint32_t i = 0u; i < num_exp * hs; i++) ((float *)(slab + cur))[i] = rng_f32(rng, 0.2f);
    cur += align_up_sz((size_t)num_exp * hs * sizeof(float), 128u);
    L.shexp_gate_inp_off = (uint32_t)cur;
    for (uint32_t i = 0u; i < hs; i++) ((float *)(slab + cur))[i] = rng_f32(rng, 0.2f);
    cur += align_up_sz((size_t)hs * sizeof(float), 128u);
    Q4_MAT(shexp_gate_qs_off, shexp_gate_sc_off, shexp_inter, hs, 0.06f);
    Q4_MAT(shexp_up_qs_off, shexp_up_sc_off, shexp_inter, hs, 0.06f);
    Q4_MAT(shexp_down_qs_off, shexp_down_sc_off, hs, shexp_inter, 0.06f);
    #undef Q4_NORM
    #undef Q4_MAT

    // Refusal checks: F16/F32 cap=16385 refused, Q8 cap=65537 refused
    {
        qwen4_layer_desc_t bad = L;
        float aux1[128] = {0}, hin[512] = {0};
        qwen4_route_out_t ro;
        uint64_t stats[4];
        remote_arg args[5] = {
            { .buf = { &bad, sizeof(bad) } },
            { .buf = { aux1, sizeof(aux1) } },
            { .buf = { hin, sizeof(hin) } },
            { .buf = { &ro, sizeof(ro) } },
            { .buf = { stats, sizeof(stats) } },
        };
        bad.layer_flags = Q4_LAYER_FLAG_STD_RESIDUAL | Q4_LAYER_FLAG_KV_FP16;
        bad.kv_capacity = 16385u;
        if (dsp_invoke(MAKE_SCALAR(8, 3, 2), args) == 0) {
            fprintf(stderr, "QWEN4 FAIL: accepted F16 cap=16385\n"); return 1;
        }
        bad.layer_flags = Q4_LAYER_FLAG_STD_RESIDUAL;
        if (dsp_invoke(MAKE_SCALAR(8, 3, 2), args) == 0) {
            fprintf(stderr, "QWEN4 FAIL: accepted F32 cap=16385\n"); return 1;
        }
        bad.layer_flags = Q4_LAYER_FLAG_STD_RESIDUAL | Q4_LAYER_FLAG_KV_Q8;
        bad.kv_capacity = 65537u;
        if (dsp_invoke(MAKE_SCALAR(8, 3, 2), args) == 0) {
            fprintf(stderr, "QWEN4 FAIL: accepted Q8 cap=65537\n"); return 1;
        }
    }

    // Run B=4 tokens sequentially via Method 8 and as one batch via Method 16 (op_code=0)
    const uint32_t B = 4u;
    float *h_in = (float *)xalloc_aligned(128u, B * hs * sizeof(float));
    for (uint32_t i = 0u; i < B * hs; i++) h_in[i] = rng_f32(rng, 0.5f);
    float *aux_b = (float *)xalloc_aligned(128u, B * 128u * sizeof(float));
    for (uint32_t b = 0u; b < B; b++) ref_fill_rope_aux(aux_b + b * 128u, 64u, 1000000.0f, b, 64u);

    qwen4_route_out_t ro_seq[4];
    memset(ro_seq, 0, sizeof(ro_seq));
    uint64_t stats[4];
    for (uint32_t b = 0u; b < B; b++) {
        L.pos = b;
        L.state_dsp_va = (uint32_t)(uintptr_t)st_seq;
        remote_arg args[5] = {
            { .buf = { &L, sizeof(L) } },
            { .buf = { aux_b + b * 128u, 128u * sizeof(float) } },
            { .buf = { h_in + b * hs, hs * sizeof(float) } },
            { .buf = { &ro_seq[b], sizeof(ro_seq[b]) } },
            { .buf = { stats, sizeof(stats) } },
        };
        int rc = dsp_invoke(MAKE_SCALAR(8, 3, 2), args);
        if (rc != 0) { fprintf(stderr, "QWEN4 Method 8 b=%u failed rc=%d\n", b, rc); return 1; }
    }

    // Method 16 op_code=0 (batch trunk) with st_bat
    qwen4_prefill_desc_t PD;
    memset(&PD, 0, sizeof(PD));
    PD.op_code = 0u;
    PD.batch = B;
    PD.flags = 1u; // bit0 = load_h_in
    PD.hs = hs;
    PD.hc = hc;
    PD.top_k = top_k;
    PD.layer = L;
    PD.layer.pos = 0u;
    PD.layer.state_dsp_va = (uint32_t)(uintptr_t)st_bat;
    qwen4_route_out_t ro_bat[4];
    memset(ro_bat, 0, sizeof(ro_bat));
    uint64_t pstats[8];
    remote_arg pargs[5] = {
        { .buf = { &PD, sizeof(PD) } },
        { .buf = { aux_b, B * 128u * sizeof(float) } },
        { .buf = { h_in, B * hs * sizeof(float) } },
        { .buf = { ro_bat, sizeof(ro_bat) } },
        { .buf = { pstats, sizeof(pstats) } },
    };
    int rc = dsp_invoke(MAKE_SCALAR(16, 3, 2), pargs);
    if (rc != 0) { fprintf(stderr, "QWEN4 Method 16 B=4 failed rc=%d\n", rc); return 1; }

    // Compare KV buffer (head-major Q8!) and router outputs 0-bit exact!
    if (memcmp(st_seq, st_bat, 2u * kv_t_b) != 0) {
        fprintf(stderr, "QWEN4 Q8 FAIL: Method 16 B=4 KV != Method 8 sequential!\n");
        return 1;
    }
    for (uint32_t b = 0u; b < B; b++) {
        if (memcmp(ro_seq[b].top_idx, ro_bat[b].top_idx, top_k * sizeof(uint32_t)) != 0 ||
            memcmp(ro_seq[b].top_w, ro_bat[b].top_w, top_k * sizeof(float)) != 0) {
            fprintf(stderr, "QWEN4 Q8 FAIL: b=%u router output mismatch! seq=(%u,%.6g) bat=(%u,%.6g)\n",
                    b, ro_seq[b].top_idx[0], ro_seq[b].top_w[0], ro_bat[b].top_idx[0], ro_bat[b].top_w[0]);
            return 1;
        }
    }

    free(h_in); free(aux_b);
    xfree_low32(slab, 8u * 1024u * 1024u);
    xfree_low32(st_seq, 2u * kv_t_b);
    xfree_low32(st_bat, 2u * kv_t_b);
    return 0;
}

static int run_test_slabs(void) {
    init_dsp_runtime(4u);
    rng_t rng = { 0xA5A55A5A99887766ULL };
    if (test_slab_gemma4_and_mtp(&rng) != 0) return 1;
    if (test_slab_qwen35_dense_sliding_and_mtp(&rng) != 0) return 1;
    if (test_slab_qwen4(&rng) != 0) return 1;
    shutdown_dsp_runtime();
    printf("PASS --slabs: Gemma4 (M4/M13/M25/M31), Qwen3.5/GqaDense+Sliding+Snap+M18+M31(cap=20000), Qwen4 (M8/M16) all Q8 0-bit batch/seq & cap guards passed\n");
    return 0;
}

// ============================================================================
// TEST 5: --method17 (Method 17 bench: legacy F16 default + Q8 up to seq=32768)
// ============================================================================

static int run_test_method17(void) {
    init_dsp_runtime(4u);
    rng_t rng = { 0x3141592653589793ULL };
    err_stats_t worst = {0};

    // 1) Legacy 8-u32 params -> F16 path unchanged
    {
        uint32_t nh = 16u, nkv = 4u, hd = 128u, seq = 64u;
        float *q = (float *)xalloc_aligned(128u, nh * hd * sizeof(float));
        float *k = (float *)xalloc_aligned(128u, nkv * seq * hd * sizeof(float));
        float *v = (float *)xalloc_aligned(128u, nkv * seq * hd * sizeof(float));
        float *out = (float *)xalloc_aligned(128u, nh * hd * sizeof(float));
        size_t kv_bytes = 2u * (size_t)nkv * seq * hd * 2u;
        uint8_t *kv = (uint8_t *)xalloc_aligned(128u, kv_bytes);
        uint64_t stats[4] = {0};
        for (uint32_t i = 0u; i < nh * hd; i++) q[i] = rng_f32(&rng, 1.0f);
        for (uint32_t i = 0u; i < nkv * seq * hd; i++) { k[i] = rng_f32(&rng, 1.0f); v[i] = rng_f32(&rng, 1.0f); }
        uint32_t p8[8] = { nh, nkv, hd, seq, 1u, 0u, 0u, seq };
        remote_arg args[7] = {
            { .buf = { q, nh * hd * 4u } },
            { .buf = { k, nkv * seq * hd * 4u } },
            { .buf = { v, nkv * seq * hd * 4u } },
            { .buf = { p8, sizeof(p8) } },
            { .buf = { out, nh * hd * 4u } },
            { .buf = { kv, (uint32_t)kv_bytes } },
            { .buf = { stats, sizeof(stats) } },
        };
        int rc = dsp_invoke(MAKE_SCALAR(17, 4, 3), args);
        if (rc != 0 || stats[2] != kv_bytes) {
            fprintf(stderr, "M17 F16 legacy FAIL: rc=%d bytes=%llu expected=%zu\n",
                    rc, (unsigned long long)stats[2], kv_bytes);
            return 1;
        }
        // Verify F16 refuses seq=16385
        p8[3] = 16385u; p8[7] = 16385u;
        if (dsp_invoke(MAKE_SCALAR(17, 4, 3), args) == 0) {
            fprintf(stderr, "M17 F16 FAIL: accepted seq=16385\n"); return 1;
        }
        free(q); free(k); free(v); free(out); free(kv);
    }

    // 2) Q8 mode (p[8] = 2) across hd={64, 128, 256, 512} + sliding + seq_len=32768!
    struct { uint32_t nh, nkv, hd, seq, sw, sp, cap; } cases[] = {
        { 40u, 8u,  64u,   255u, 1u, 131u,   255u },
        { 16u, 4u, 128u,   512u, 0u,   0u,   512u },
        {  8u, 2u, 256u,   300u, 1u, 145u,   300u },
        {  8u, 2u, 512u,   200u, 0u,   0u,   200u },
        { 16u, 4u, 128u, 32768u, 0u,   0u, 32768u }, // Long 32768!
        { 40u, 8u,  64u, 32768u, 0u,   0u, 32768u }, // Long 32768 g_sz=5!
    };
    for (size_t i = 0u; i < sizeof(cases) / sizeof(cases[0]); i++) {
        uint32_t nh = cases[i].nh, nkv = cases[i].nkv, hd = cases[i].hd;
        uint32_t seq = cases[i].seq, sw = cases[i].sw, sp = cases[i].sp, cap = cases[i].cap;
        size_t t_b = kv_q8_tensor_bytes(nkv, cap, hd);
        size_t t_stride = align_up_sz(t_b, 128u);
        size_t kv_bytes = 2u * t_stride;

        float *q = (float *)xalloc_aligned(128u, (size_t)nh * hd * sizeof(float));
        float *k = (float *)xalloc_aligned(128u, (size_t)nkv * cap * hd * sizeof(float));
        float *v = (float *)xalloc_aligned(128u, (size_t)nkv * cap * hd * sizeof(float));
        float *out = (float *)xalloc_aligned(128u, (size_t)nh * hd * sizeof(float));
        float *ref = (float *)xalloc_aligned(128u, (size_t)nh * hd * sizeof(float));
        uint8_t *kv = (uint8_t *)xalloc_aligned(128u, kv_bytes);
        uint64_t stats[5] = {0};

        for (size_t j = 0u; j < (size_t)nh * hd; j++) q[j] = rng_f32(&rng, 1.2f);
        for (size_t j = 0u; j < (size_t)nkv * cap * hd; j++) {
            k[j] = rng_f32(&rng, 1.2f);
            v[j] = rng_f32(&rng, 1.2f);
        }
        uint32_t p9[9] = { nh, nkv, hd, seq, 1u, sw, sp, cap, KV_FMT_Q8 };
        remote_arg args[7] = {
            { .buf = { q, (uint32_t)((size_t)nh * hd * 4u) } },
            { .buf = { k, (uint32_t)((size_t)nkv * cap * hd * 4u) } },
            { .buf = { v, (uint32_t)((size_t)nkv * cap * hd * 4u) } },
            { .buf = { p9, sizeof(p9) } },
            { .buf = { out, (uint32_t)((size_t)nh * hd * 4u) } },
            { .buf = { kv, (uint32_t)kv_bytes } },
            { .buf = { stats, sizeof(stats) } },
        };
        int rc = dsp_invoke(MAKE_SCALAR(17, 4, 3), args);
        uint64_t exp_bytes = 2ULL * (uint64_t)nkv * (uint64_t)seq * ((uint64_t)hd + (uint64_t)(hd >> 4));
        if (rc != 0 || stats[2] != exp_bytes) {
            fprintf(stderr, "M17 Q8 FAIL case %zu (hd=%u seq=%u): rc=%d bytes=%llu exp=%llu\n",
                    i, hd, seq, rc, (unsigned long long)stats[2], (unsigned long long)exp_bytes);
            return 1;
        }
        // Verify attention output against f64 ref computed from the Q8 KV buffer Method 17 wrote!
        ref_attn_gqa_q8_f64(q, kv, kv + t_stride, NULL, ref, 1.0f / sqrtf((float)hd),
                            nh, nkv, hd, cap, sw, sp, seq);
        err_stats_t e = compare_vecs(out, ref, nh * hd);
        update_worst(&worst, e);
        if (!(e.max_rel_l2 <= ATTN_TOL_REL_L2 && e.max_rel_inf <= ATTN_TOL_REL_INF)) {
            fprintf(stderr, "M17 Q8 ACCURACY FAIL case %zu (hd=%u seq=%u): rel_inf=%.5g rel_l2=%.5g\n",
                    i, hd, seq, e.max_rel_inf, e.max_rel_l2);
            return 1;
        }

        // Also check non-pow2 hd=192 rejected in Q8
        if (i == 0u) {
            p9[2] = 192u;
            if (dsp_invoke(MAKE_SCALAR(17, 4, 3), args) == 0) {
                fprintf(stderr, "M17 Q8 FAIL: accepted hd=192\n"); return 1;
            }
        }
        free(q); free(k); free(v); free(out); free(ref); free(kv);
    }

    shutdown_dsp_runtime();
    printf("PASS --method17: F16 legacy + Q8 (hd=64..512, sliding, seq=32768) worst rel_inf=%.5g rel_l2=%.5g\n",
           worst.max_rel_inf, worst.max_rel_l2);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        if (run_test_quant() != 0) return 1;
        if (run_test_attn() != 0) return 1;
        if (run_test_bitexact() != 0) return 1;
        if (run_test_slabs() != 0) return 1;
        if (run_test_method17() != 0) return 1;
        return 0;
    }
    if (strcmp(argv[1], "--quant") == 0) return run_test_quant();
    if (strcmp(argv[1], "--attn") == 0) return run_test_attn();
    if (strcmp(argv[1], "--bitexact") == 0) return run_test_bitexact();
    if (strcmp(argv[1], "--slabs") == 0) return run_test_slabs();
    if (strcmp(argv[1], "--method17") == 0) return run_test_method17();
    fprintf(stderr, "Unknown flag: %s\n", argv[1]);
    return 2;
}
