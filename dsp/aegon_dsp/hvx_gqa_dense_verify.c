// Host HVX-emulated verification harness for the production Hexagon DSP skeleton
// (`dsp/aegon_dsp/aegon_dsp_skel.c`), covering GqaDense (`ModelArch::GqaDense`) and
// Qwen3.5 hybrid parity:
//   - Production hvx_rope_head (rotary_dim=64, 128), hvx_store_f32_as_vhf (hd=64, 128, 256),
//     optional sigmoid output gate
//   - Production run_attn_slice / run_attn_batch_slice / hvx_attn_gqa_fp16 across all target
//     head ratios (40/8 G=5, 32/8 G=4, 16/2 G=8, 32/2 G=16), uneven 4-thread head counts,
//     custom attention_scale, g_sz=1/2/4/5 bit-exactness, and causal batch vs sequential
//   - Production Method 7 & Method 12 full-attention slabs across all 4 (qk_norm, gated_attention)
//     combinations x head_dim={64, 128}, ssm_* == 0, B=2..4 verify & prefill vs sequential 0-bit exact
//   - Production target model layer shapes (MiniCPM5-2B, Granite 3B, Granite 8B incl. B=32 L2
//     overlay fit, MiniCPM5-15B) with striped Q4 & striped Q3 weights
//   - Production Method 18 restore no-op (ssm_* == 0) & Method 29 one-call step (B=1 & B=4, MAP_32BIT)
//   - Production Qwen3.5 hybrid slab (DeltaNet + FullAttn, hd=256) + Method 18 snapshot restore parity

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <sys/mman.h>

#include "aegon_dsp_skel.c"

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

static uint16_t ref_f32_to_f16(float f) {
    return emu_f32_to_f16_bits(f);
}

static float ref_f16_to_f32(uint16_t h) {
    return f16_bits_to_f32(h);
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

static inline float ref_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static inline float ref_silu(float x) {
    return x / (1.0f + expf(-x));
}

static void ref_attn_gqa_vhf(
    const float *q_all,
    const uint16_t *kv_k_vhf,
    const uint16_t *kv_v_vhf,
    const float *gate_all,
    float *out_all,
    float attn_scale,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t hd,
    uint32_t kv_cap,
    uint32_t seq_len
) {
    uint32_t G = n_heads / n_kv;
    float *scores = (float *)malloc((size_t)seq_len * sizeof(float));
    float *k_tmp = (float *)malloc((size_t)hd * sizeof(float));
    float *v_tmp = (float *)malloc((size_t)hd * sizeof(float));
    for (uint32_t h = 0u; h < n_heads; h++) {
        uint32_t kvh = h / G;
        const float *qh = q_all + (size_t)h * hd;
        const uint16_t *kh_base = kv_k_vhf + (size_t)kvh * kv_cap * hd;
        const uint16_t *vh_base = kv_v_vhf + (size_t)kvh * kv_cap * hd;
        float mx = -1e30f;
        for (uint32_t s = 0u; s < seq_len; s++) {
            ref_vhf_unpack_row(kh_base + (size_t)s * hd, k_tmp, hd);
            double dot = 0.0;
            for (uint32_t d = 0u; d < hd; d++) dot += (double)qh[d] * (double)k_tmp[d];
            scores[s] = (float)dot * attn_scale;
            if (scores[s] > mx) mx = scores[s];
        }
        double sum = 0.0;
        for (uint32_t s = 0u; s < seq_len; s++) {
            scores[s] = expf(scores[s] - mx);
            sum += (double)scores[s];
        }
        float inv_s = 1.0f / (float)sum;
        for (uint32_t s = 0u; s < seq_len; s++) scores[s] *= inv_s;

        float *oh = out_all + (size_t)h * hd;
        for (uint32_t d = 0u; d < hd; d++) oh[d] = 0.0f;
        for (uint32_t s = 0u; s < seq_len; s++) {
            float w = scores[s];
            ref_vhf_unpack_row(vh_base + (size_t)s * hd, v_tmp, hd);
            for (uint32_t d = 0u; d < hd; d++) oh[d] += w * v_tmp[d];
        }
        if (gate_all) {
            const float *gh = gate_all + (size_t)h * hd;
            for (uint32_t d = 0u; d < hd; d++) oh[d] *= ref_sigmoid(gh[d]);
        }
    }
    free(scores); free(k_tmp); free(v_tmp);
}

// ============================================================================
// Quantized matrix builders (Q4_G32 & Q3_G32 SoA + exact Rust stripe layouts)
// ============================================================================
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

// Mirrors Rust `q4_stripe_rearrange_in_place` exactly.
static void host_q4_stripe_rearrange(uint8_t *mat, uint32_t rows, uint32_t cols) {
    uint32_t q_stride = cols >> 1;
    uint32_t n_hvx = cols >> 8;
    uint32_t n_blk32 = n_hvx >> 2;
    uint32_t tmp[128];
    for (uint32_t r = 0u; r < rows; r++) {
        uint8_t *row = mat + (size_t)r * q_stride;
        uint32_t off = 0u;
        for (uint32_t b = 0u; b < n_blk32; b++) {
            uint32_t *blk = (uint32_t *)(row + off);
            for (uint32_t g = 0u; g < 32u; g++) {
                for (uint32_t w = 0u; w < 4u; w++) tmp[w * 32u + g] = blk[g * 4u + w];
            }
            memcpy(blk, tmp, 512u);
            off += 512u;
        }
        if (n_hvx & 2u) {
            uint32_t *blk = (uint32_t *)(row + off);
            for (uint32_t g = 0u; g < 16u; g++) {
                for (uint32_t w = 0u; w < 4u; w++) tmp[w * 16u + g] = blk[g * 4u + w];
            }
            memcpy(blk, tmp, 256u);
        }
    }
}

// Mirrors Rust `q3_stripe_rearrange_in_place` exactly.
static void host_q3_stripe_rearrange(uint8_t *mat, uint32_t rows, uint32_t cols) {
    uint32_t hi_off = 0u;
    q3_soa_bytes(rows, cols, &hi_off, NULL);
    uint32_t lo_stride = cols >> 2;
    uint32_t hi_stride = cols >> 3;
    uint32_t n_g16 = cols >> 9;
    uint32_t n_blk32 = n_g16 >> 1;
    uint32_t tmp_lo[64];
    uint16_t tmp_hi[64];
    for (uint32_t r = 0u; r < rows; r++) {
        uint8_t *lo_row = mat + (size_t)r * lo_stride;
        uint8_t *hi_row = mat + hi_off + (size_t)r * hi_stride;
        for (uint32_t b = 0u; b < n_blk32; b++) {
            uint32_t *bl = (uint32_t *)(lo_row + b * 256u);
            for (uint32_t g = 0u; g < 32u; g++) {
                for (uint32_t w = 0u; w < 2u; w++) tmp_lo[w * 32u + g] = bl[g * 2u + w];
            }
            memcpy(bl, tmp_lo, 256u);
            uint16_t *bh = (uint16_t *)(hi_row + b * 128u);
            for (uint32_t g = 0u; g < 32u; g++) {
                for (uint32_t w = 0u; w < 2u; w++) tmp_hi[w * 32u + g] = bh[g * 2u + w];
            }
            memcpy(bh, tmp_hi, 128u);
        }
        if (n_g16 & 1u) {
            uint32_t *bl = (uint32_t *)(lo_row + n_blk32 * 256u);
            for (uint32_t g = 0u; g < 16u; g++) {
                for (uint32_t w = 0u; w < 2u; w++) tmp_lo[w * 16u + g] = bl[g * 2u + w];
            }
            memcpy(bl, tmp_lo, 128u);
            uint16_t *bh = (uint16_t *)(hi_row + n_blk32 * 128u);
            for (uint32_t g = 0u; g < 16u; g++) {
                for (uint32_t w = 0u; w < 2u; w++) tmp_hi[w * 16u + g] = bh[g * 2u + w];
            }
            memcpy(bh, tmp_hi, 64u);
        }
    }
}

// Plain C scalar dequantized f32 GEMV for Q4_G32 (handles both plain and striped layouts!)
static void ref_q4_gemv(
    const uint8_t *qs, const uint16_t *sc, uint32_t rows, uint32_t cols, uint32_t striped,
    const float *x, float *y
) {
    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    uint8_t *unstriped_row = striped ? (uint8_t *)malloc(q_stride) : NULL;
    for (uint32_t r = 0u; r < rows; r++) {
        const uint8_t *qrow = qs + (size_t)r * q_stride;
        if (striped) {
            uint32_t n_hvx = cols >> 8;
            uint32_t n_blk32 = n_hvx >> 2;
            uint32_t off = 0u;
            for (uint32_t b = 0u; b < n_blk32; b++) {
                const uint32_t *src = (const uint32_t *)(qrow + off);
                uint32_t *dst = (uint32_t *)(unstriped_row + off);
                for (uint32_t g = 0u; g < 32u; g++)
                    for (uint32_t w = 0u; w < 4u; w++) dst[g * 4u + w] = src[w * 32u + g];
                off += 512u;
            }
            if (n_hvx & 2u) {
                const uint32_t *src = (const uint32_t *)(qrow + off);
                uint32_t *dst = (uint32_t *)(unstriped_row + off);
                for (uint32_t g = 0u; g < 16u; g++)
                    for (uint32_t w = 0u; w < 4u; w++) dst[g * 4u + w] = src[w * 16u + g];
            }
            qrow = unstriped_row;
        }
        const uint16_t *srow = sc + (size_t)r * n_groups;
        double acc = 0.0;
        for (uint32_t g = 0u; g < n_groups; g++) {
            float ws = ref_f16_to_f32(srow[g]);
            const uint8_t *qb = qrow + g * 16u;
            const float *xg = x + g * 32u;
            double gsum = 0.0;
            for (uint32_t j = 0u; j < 16u; j++) {
                int lo = (int)(qb[j] & 0x0fu) - 8;
                int hi = (int)(qb[j] >> 4) - 8;
                gsum += (double)lo * (double)xg[j] + (double)hi * (double)xg[16u + j];
            }
            acc += gsum * (double)ws;
        }
        y[r] = (float)acc;
    }
    free(unstriped_row);
}

// Plain C scalar dequantized f32 GEMV for Q3_G32 (handles both plain and striped layouts!)
static void ref_q3_gemv(
    const uint8_t *lo2, const uint8_t *hi1, const uint16_t *sc,
    uint32_t rows, uint32_t cols, uint32_t striped,
    const float *x, float *y
) {
    uint32_t lo_stride = cols >> 2;
    uint32_t hi_stride = cols >> 3;
    uint32_t n_groups = cols >> 5;
    uint8_t *un_lo = striped ? (uint8_t *)malloc(lo_stride) : NULL;
    uint8_t *un_hi = striped ? (uint8_t *)malloc(hi_stride) : NULL;
    for (uint32_t r = 0u; r < rows; r++) {
        const uint8_t *lrow = lo2 + (size_t)r * lo_stride;
        const uint8_t *hrow = hi1 + (size_t)r * hi_stride;
        if (striped) {
            uint32_t n_g16 = cols >> 9;
            uint32_t n_blk32 = n_g16 >> 1;
            for (uint32_t b = 0u; b < n_blk32; b++) {
                const uint32_t *sl = (const uint32_t *)(lrow + b * 256u);
                uint32_t *dl = (uint32_t *)(un_lo + b * 256u);
                for (uint32_t g = 0u; g < 32u; g++)
                    for (uint32_t w = 0u; w < 2u; w++) dl[g * 2u + w] = sl[w * 32u + g];
                const uint16_t *sh = (const uint16_t *)(hrow + b * 128u);
                uint16_t *dh = (uint16_t *)(un_hi + b * 128u);
                for (uint32_t g = 0u; g < 32u; g++)
                    for (uint32_t w = 0u; w < 2u; w++) dh[g * 2u + w] = sh[w * 32u + g];
            }
            if (n_g16 & 1u) {
                const uint32_t *sl = (const uint32_t *)(lrow + n_blk32 * 256u);
                uint32_t *dl = (uint32_t *)(un_lo + n_blk32 * 256u);
                for (uint32_t g = 0u; g < 16u; g++)
                    for (uint32_t w = 0u; w < 2u; w++) dl[g * 2u + w] = sl[w * 16u + g];
                const uint16_t *sh = (const uint16_t *)(hrow + n_blk32 * 128u);
                uint16_t *dh = (uint16_t *)(un_hi + n_blk32 * 128u);
                for (uint32_t g = 0u; g < 16u; g++)
                    for (uint32_t w = 0u; w < 2u; w++) dh[g * 2u + w] = sh[w * 16u + g];
            }
            lrow = un_lo;
            hrow = un_hi;
        }
        const uint16_t *srow = sc + (size_t)r * n_groups;
        double acc = 0.0;
        for (uint32_t g = 0u; g < n_groups; g++) {
            float ws = ref_f16_to_f32(srow[g]);
            const uint8_t *lb = lrow + g * 8u;
            const uint8_t *hb = hrow + g * 4u;
            const float *xg = x + g * 32u;
            double gsum = 0.0;
            for (uint32_t j = 0u; j < 8u; j++) {
                uint8_t byte_lo = lb[j];
                uint8_t h0 = (j & 1u) ? (hb[j >> 1] >> 4) : (hb[j >> 1] & 0x0fu);
                int q0 = ((byte_lo >> 0) & 3) | (((h0 >> 0) & 1) << 2);
                int q1 = ((byte_lo >> 2) & 3) | (((h0 >> 1) & 1) << 2);
                int q2 = ((byte_lo >> 4) & 3) | (((h0 >> 2) & 1) << 2);
                int q3 = ((byte_lo >> 6) & 3) | (((h0 >> 3) & 1) << 2);
                gsum += (double)(2 * q0 - 7) * 0.5 * (double)xg[j +  0u]
                      + (double)(2 * q1 - 7) * 0.5 * (double)xg[j +  8u]
                      + (double)(2 * q2 - 7) * 0.5 * (double)xg[j + 16u]
                      + (double)(2 * q3 - 7) * 0.5 * (double)xg[j + 24u];
            }
            acc += gsum * (double)ws;
        }
        y[r] = (float)acc;
    }
    free(un_lo); free(un_hi);
}

static void ref_mat_gemv(
    const uint8_t *slab, uint32_t md, uint32_t slot,
    uint32_t qs_off, uint32_t hi_off, uint32_t sc_off,
    uint32_t rows, uint32_t cols, const float *x, float *y
) {
    uint32_t dt = mat_dtype_at(md, slot);
    uint32_t st = mat_is_striped(md, slot);
    if (dt == MAT_DTYPE_Q3_G32) {
        ref_q3_gemv(slab + qs_off, slab + hi_off, (const uint16_t *)(slab + sc_off), rows, cols, st, x, y);
    } else {
        ref_q4_gemv(slab + qs_off, (const uint16_t *)(slab + sc_off), rows, cols, st, x, y);
    }
}

static void vec_metrics(const float *a, const float *b, uint32_t n, float *max_abs, float *rel_l2, float *cos_sim) {
    double ma = 0.0, diff2 = 0.0, norm_a = 0.0, norm_b = 0.0, dot = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double da = a[i], db = b[i];
        double d = fabs(da - db);
        if (d > ma) ma = d;
        diff2 += (da - db) * (da - db);
        norm_a += da * da;
        norm_b += db * db;
        dot += da * db;
    }
    *max_abs = (float)ma;
    *rel_l2 = (float)(sqrt(diff2) / (sqrt(norm_a) + 1e-12));
    *cos_sim = (float)(dot / (sqrt(norm_a * norm_b) + 1e-12));
}

static int check_bit_exact_f32(const float *ref, const float *got, uint32_t n, const char *label) {
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t a, b;
        memcpy(&a, &ref[i], 4u);
        memcpy(&b, &got[i], 4u);
        if (a != b) {
            fprintf(stderr, "BIT-EXACT FAIL [%s] idx=%u: ref=%.8g (0x%08x) got=%.8g (0x%08x)\n",
                    label, i, ref[i], a, got[i], b);
            return -1;
        }
    }
    return 0;
}

static int check_bit_exact_bytes(const uint8_t *ref, const uint8_t *got, size_t n, const char *label) {
    for (size_t i = 0u; i < n; i++) {
        if (ref[i] != got[i]) {
            fprintf(stderr, "BYTE-EXACT FAIL [%s] off=%zu: ref=0x%02x got=0x%02x\n",
                    label, i, ref[i], got[i]);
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
    if (rc != 0 || out_info[0] != 0u) {
        fprintf(stderr, "op_init failed: rc=%d status=%llu\n", rc, (unsigned long long)out_info[0]);
        exit(1);
    }
    if (!striped_vtcm_ready() || g_ctx.n_threads != 4u) {
        fprintf(stderr, "unexpected host init state: n_threads=%u striped_vtcm=%u\n",
                g_ctx.n_threads, striped_vtcm_ready());
        exit(1);
    }
}

static void dsp_shutdown_host(void) {
    remote_arg pra[1];
    memset(pra, 0, sizeof(pra));
    aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(5, 0, 0), pra);
}

// ============================================================================
// Plain C scalar reference oracle for a Qwen3.5 / GqaDense slab (1 token)
// ============================================================================
static void ref_run_qwen35_slab_b1(
    const uint8_t *slab,
    const qwen35_slab_desc_t *sd,
    uint32_t pos,
    const float *aux_128,
    float *h,
    uint8_t *state_buf
) {
    uint32_t hs = sd->hidden_size;
    uint32_t inter = sd->intermediate_size;
    uint32_t n_heads = sd->num_heads;
    uint32_t n_kv = sd->num_kv_heads;
    uint32_t hd = sd->head_dim;
    uint32_t rot = sd->rotary_dim;
    uint32_t q_dim = n_heads * hd;
    uint32_t kv_dim = n_kv * hd;
    uint32_t n_kh = sd->ssm_num_k_heads;
    uint32_t n_vh = sd->ssm_num_v_heads;
    uint32_t d_k = sd->ssm_state_size;
    uint32_t inner = sd->ssm_inner_size;
    uint32_t d_v = n_vh ? (inner / n_vh) : 0u;
    uint32_t qk_dim = n_kh * d_k;
    uint32_t qkv_dim = 2u * qk_dim + inner;
    uint32_t qk_norm = (sd->flags & QWEN35_SLAB_FLAG_QK_NORM) != 0u;
    uint32_t gated = (sd->flags & QWEN35_SLAB_FLAG_GATED_ATTN) != 0u;
    float eps = sd->rms_norm_eps;
    float attn_scale = (sd->attention_scale > 0.0f) ? sd->attention_scale : (1.0f / sqrtf((float)hd));

    float *norm = (float *)xalloc_aligned(128u, hs * 4u);
    float *q_raw = (float *)xalloc_aligned(128u, (q_dim * 2u + qkv_dim + 64u) * 4u);
    float *q_buf = (float *)xalloc_aligned(128u, (q_dim + qkv_dim + 64u) * 4u);
    float *gate_buf = (float *)xalloc_aligned(128u, (q_dim + inner + 64u) * 4u);
    float *k_buf = (float *)xalloc_aligned(128u, kv_dim * 4u);
    float *v_buf = (float *)xalloc_aligned(128u, kv_dim * 4u);
    float *attn_out = (float *)xalloc_aligned(128u, (q_dim + inner + 64u) * 4u);
    float *o_buf = (float *)xalloc_aligned(128u, hs * 4u);
    float *mlp_g = (float *)xalloc_aligned(128u, inter * 4u);
    float *mlp_u = (float *)xalloc_aligned(128u, inter * 4u);
    float *mlp_o = (float *)xalloc_aligned(128u, hs * 4u);

    for (uint32_t li = 0u; li < sd->num_layers; li++) {
        const qwen35_layer_desc_t *L = &sd->layers[li];
        uint32_t md = L->mat_dtypes;
        ref_rmsnorm(h, (const float *)(slab + L->attn_norm_off), hs, eps, norm);

        if (!L->is_full_attn) {
            float alpha[64], beta_raw[64];
            ref_mat_gemv(slab, md, 0u, L->qkv_qs_off, L->qkv_hi_off, L->qkv_sc_off, qkv_dim, hs, norm, q_raw);
            ref_mat_gemv(slab, md, 1u, L->gate_dn_qs_off, L->gate_dn_hi_off, L->gate_dn_sc_off, inner, hs, norm, gate_buf);
            const float *wa = (const float *)(slab + L->ssm_alpha_f32_off);
            const float *wb = (const float *)(slab + L->ssm_beta_f32_off);
            for (uint32_t r = 0u; r < n_vh; r++) {
                double sa = 0.0, sb = 0.0;
                for (uint32_t c = 0u; c < hs; c++) {
                    sa += (double)wa[r * hs + c] * (double)norm[c];
                    sb += (double)wb[r * hs + c] * (double)norm[c];
                }
                alpha[r] = (float)sa;
                beta_raw[r] = (float)sb;
            }
            // Conv1D k=4 + SiLU
            float *hist = (float *)(state_buf + L->state_conv_off);
            const float *cw = (const float *)(slab + L->ssm_conv1d_off);
            for (uint32_t c = 0u; c < qkv_dim; c++) {
                float h0 = hist[0u * qkv_dim + c];
                float h1 = hist[1u * qkv_dim + c];
                float h2 = hist[2u * qkv_dim + c];
                float x3 = q_raw[c];
                float acc = h0 * cw[c * 4u + 0u] + h1 * cw[c * 4u + 1u]
                          + h2 * cw[c * 4u + 2u] + x3 * cw[c * 4u + 3u];
                q_buf[c] = ref_silu(acc);
                hist[0u * qkv_dim + c] = h1;
                hist[1u * qkv_dim + c] = h2;
                hist[2u * qkv_dim + c] = x3;
            }
            // DeltaNet recurrence
            const float *ssm_a = (const float *)(slab + L->ssm_a_off);
            const float *ssm_dt = (const float *)(slab + L->ssm_dt_bias_off);
            const float *ssm_nw = (const float *)(slab + L->ssm_norm_off);
            float *s_state = (float *)(state_buf + L->state_s_off);
            float qn[256], kn[256], ytmp[256];
            float inv_sqrt_dk = 1.0f / sqrtf((float)d_k);
            for (uint32_t vh = 0u; vh < n_vh; vh++) {
                uint32_t kh = vh % n_kh;
                const float *qh = q_buf + kh * d_k;
                const float *khp = q_buf + qk_dim + kh * d_k;
                const float *vhp = q_buf + 2u * qk_dim + vh * d_v;
                const float *zh = gate_buf + vh * d_v;
                double q2 = 0.0, k2 = 0.0;
                for (uint32_t i = 0u; i < d_k; i++) {
                    q2 += (double)qh[i] * (double)qh[i];
                    k2 += (double)khp[i] * (double)khp[i];
                }
                float q_inv = (1.0f / sqrtf((float)q2 + 1e-6f)) * inv_sqrt_dk;
                float k_inv = 1.0f / sqrtf((float)k2 + 1e-6f);
                for (uint32_t i = 0u; i < d_k; i++) { qn[i] = qh[i] * q_inv; kn[i] = khp[i] * k_inv; }
                float sp_in = alpha[vh] + ssm_dt[vh];
                float sp = (sp_in > 20.0f) ? sp_in : logf(1.0f + expf(sp_in));
                float decay = expf(ssm_a[vh] * sp);
                float beta = ref_sigmoid(beta_raw[vh]);
                float *sh = s_state + (size_t)vh * d_k * d_v;
                for (uint32_t i = 0u; i < d_k * d_v; i++) sh[i] *= decay;
                for (uint32_t j = 0u; j < d_v; j++) {
                    double pred = 0.0;
                    for (uint32_t i = 0u; i < d_k; i++) pred += (double)sh[i * d_v + j] * (double)kn[i];
                    float delta = beta * (vhp[j] - (float)pred);
                    for (uint32_t i = 0u; i < d_k; i++) sh[i * d_v + j] += kn[i] * delta;
                }
                for (uint32_t j = 0u; j < d_v; j++) {
                    double yv = 0.0;
                    for (uint32_t i = 0u; i < d_k; i++) yv += (double)sh[i * d_v + j] * (double)qn[i];
                    ytmp[j] = (float)yv;
                }
                ref_rmsnorm(ytmp, ssm_nw, d_v, eps, attn_out + vh * d_v);
                for (uint32_t j = 0u; j < d_v; j++) attn_out[vh * d_v + j] *= ref_silu(zh[j]);
            }
            ref_mat_gemv(slab, md, 3u, L->ssm_out_qs_off, L->ssm_out_hi_off, L->ssm_out_sc_off, hs, inner, attn_out, o_buf);
        } else {
            uint32_t q_rows = gated ? (q_dim * 2u) : q_dim;
            ref_mat_gemv(slab, md, 0u, L->q_qs_off, L->q_hi_off, L->q_sc_off, q_rows, hs, norm, gated ? q_raw : q_buf);
            ref_mat_gemv(slab, md, 1u, L->k_qs_off, L->k_hi_off, L->k_sc_off, kv_dim, hs, norm, k_buf);
            ref_mat_gemv(slab, md, 2u, L->v_qs_off, L->v_hi_off, L->v_sc_off, kv_dim, hs, norm, v_buf);
            const float *q_nw = qk_norm ? (const float *)(slab + L->q_norm_off) : NULL;
            const float *k_nw = qk_norm ? (const float *)(slab + L->k_norm_off) : NULL;
            for (uint32_t head = 0u; head < n_heads; head++) {
                float *qd = q_buf + head * hd;
                if (gated) {
                    const float *qs_h = q_raw + head * (hd * 2u);
                    memcpy(gate_buf + head * hd, qs_h + hd, hd * sizeof(float));
                    if (q_nw) ref_rmsnorm(qs_h, q_nw, hd, eps, qd);
                    else memcpy(qd, qs_h, hd * sizeof(float));
                } else {
                    if (q_nw) ref_rmsnorm(qd, q_nw, hd, eps, qd);
                }
                ref_rope_head(qd, rot, aux_128, aux_128 + 64u);
            }
            uint16_t *kv_k = (uint16_t *)(state_buf + L->kv_k_off);
            uint16_t *kv_v = (uint16_t *)(state_buf + L->kv_v_off);
            for (uint32_t head = 0u; head < n_kv; head++) {
                float *kh = k_buf + head * hd;
                if (k_nw) ref_rmsnorm(kh, k_nw, hd, eps, kh);
                ref_rope_head(kh, rot, aux_128, aux_128 + 64u);
                hvx_store_f32_as_vhf(kh, kv_k + ((size_t)head * sd->kv_capacity + pos) * hd, hd);
                hvx_store_f32_as_vhf(v_buf + head * hd, kv_v + ((size_t)head * sd->kv_capacity + pos) * hd, hd);
            }
            ref_attn_gqa_vhf(q_buf, kv_k, kv_v, gated ? gate_buf : NULL, attn_out,
                             attn_scale, n_heads, n_kv, hd, sd->kv_capacity, pos + 1u);
            ref_mat_gemv(slab, md, 3u, L->o_qs_off, L->o_hi_off, L->o_sc_off, hs, q_dim, attn_out, o_buf);
        }

        for (uint32_t i = 0u; i < hs; i++) h[i] += o_buf[i];
        ref_rmsnorm(h, (const float *)(slab + L->post_attn_norm_off), hs, eps, norm);
        ref_mat_gemv(slab, md, 4u, L->ffn_gate_qs_off, L->ffn_gate_hi_off, L->ffn_gate_sc_off, inter, hs, norm, mlp_g);
        ref_mat_gemv(slab, md, 5u, L->ffn_up_qs_off, L->ffn_up_hi_off, L->ffn_up_sc_off, inter, hs, norm, mlp_u);
        for (uint32_t i = 0u; i < inter; i++) mlp_g[i] = ref_silu(mlp_g[i]) * mlp_u[i];
        ref_mat_gemv(slab, md, 6u, L->ffn_down_qs_off, L->ffn_down_hi_off, L->ffn_down_sc_off, hs, inter, mlp_g, mlp_o);
        for (uint32_t i = 0u; i < hs; i++) h[i] += mlp_o[i];
    }

    free(norm); free(q_raw); free(q_buf); free(gate_buf);
    free(k_buf); free(v_buf); free(attn_out); free(o_buf);
    free(mlp_g); free(mlp_u); free(mlp_o);
}

// ============================================================================
// Synthetic slab builder (mirrors Rust Qwen35HexagonModel::load slab packing)
// ============================================================================
typedef struct {
    uint8_t *slab;
    size_t slab_bytes;
    size_t state_bytes;
    size_t snap_stride;
    qwen35_slab_desc_t desc;
    qwen35_restore_desc_t restore_desc;
} synth_slab_t;

static synth_slab_t build_synth_slab(
    uint32_t num_layers,
    uint32_t full_attn_interval,
    uint32_t hs,
    uint32_t inter,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t hd,
    uint32_t rot,
    uint32_t ssm_kh,
    uint32_t ssm_vh,
    uint32_t ssm_dk,
    uint32_t ssm_inner,
    uint32_t kv_cap,
    float eps,
    float attn_scale,
    uint32_t flags,
    uint32_t use_q3,
    uint32_t use_stripe,
    uint32_t use_low32,
    uint64_t seed
) {
    rng_t r = { seed };
    synth_slab_t S;
    memset(&S, 0, sizeof(S));
    uint32_t q_dim = n_heads * hd;
    uint32_t kv_dim = n_kv * hd;
    uint32_t gated = (flags & QWEN35_SLAB_FLAG_GATED_ATTN) != 0u;
    uint32_t qk_norm = (flags & QWEN35_SLAB_FLAG_QK_NORM) != 0u;
    uint32_t q_rows = gated ? (q_dim * 2u) : q_dim;
    uint32_t qk_dim = ssm_kh * ssm_dk;
    uint32_t qkv_dim = 2u * qk_dim + ssm_inner;
    uint32_t ssm_dv = ssm_vh ? (ssm_inner / ssm_vh) : 0u;

    // Reserve offset 0..127 with NaN poison so any accidental read of offset 0 (e.g. q_norm_off when !qk_norm) blows up!
    size_t cursor = 128u;
    size_t st_cursor = 0u;
    size_t snap_cursor = 0u;

    S.desc.num_layers = num_layers;
    S.desc.hidden_size = hs;
    S.desc.intermediate_size = inter;
    S.desc.num_heads = n_heads;
    S.desc.num_kv_heads = n_kv;
    S.desc.head_dim = hd;
    S.desc.rotary_dim = rot;
    S.desc.ssm_num_k_heads = ssm_kh;
    S.desc.ssm_num_v_heads = ssm_vh;
    S.desc.ssm_state_size = ssm_dk;
    S.desc.ssm_inner_size = ssm_inner;
    S.desc.kv_capacity = kv_cap;
    S.desc.rms_norm_eps = eps;
    S.desc.attention_scale = attn_scale;
    S.desc.flags = flags;

    #define SHOULD_ST(dt, rows_, cols_) \
        (use_stripe && ((rows_) >= 1536u) && \
         (((dt) == MAT_DTYPE_Q3_G32) ? ((cols_) == 1536u || (cols_) == 2048u || (cols_) == 2560u) \
                                     : ((cols_) == 1536u || (cols_) == 2048u || (cols_) == 2560u || ((cols_) >= 4096u && ((cols_) & 1023u) == 0u))))

    #define ALLOC_MAT(slot_idx, rows_, cols_, qs_f, hi_f, sc_f, md_ref) do { \
        uint32_t _dt = (use_q3 && ((cols_) >= 512u) && (((cols_) & 511u) == 0u)) ? MAT_DTYPE_Q3_G32 : MAT_DTYPE_Q4_G32; \
        uint32_t _st = SHOULD_ST(_dt, (rows_), (cols_)) ? 1u : 0u; \
        cursor = align_up_sz(cursor, 128u); \
        (qs_f) = (uint32_t)cursor; \
        if (_dt == MAT_DTYPE_Q3_G32) { \
            uint32_t _hi = 0u, _sc = 0u; \
            size_t _sz = q3_soa_bytes((rows_), (cols_), &_hi, &_sc); \
            (hi_f) = (qs_f) + _hi; (sc_f) = (qs_f) + _sc; \
            cursor += _sz; \
        } else { \
            uint32_t _sc = 0u; \
            size_t _sz = q4_soa_bytes((rows_), (cols_), &_sc); \
            (hi_f) = 0u; (sc_f) = (qs_f) + _sc; \
            cursor += _sz; \
        } \
        (md_ref) |= ((_dt & 3u) << ((slot_idx) * 2u)); \
        if (_st) (md_ref) |= (1u << (16u + (slot_idx))); \
    } while (0)

    #define ALLOC_F32(off_f, count_) do { \
        cursor = align_up_sz(cursor, 128u); \
        (off_f) = (uint32_t)cursor; \
        cursor += (size_t)(count_) * 4u; \
    } while (0)

    // Pass 1: measure slab + state + snapshot layout
    for (uint32_t li = 0u; li < num_layers; li++) {
        qwen35_layer_desc_t *L = &S.desc.layers[li];
        uint32_t is_full = ((li + 1u) % full_attn_interval == 0u) ? 1u : 0u;
        L->is_full_attn = is_full;
        ALLOC_F32(L->attn_norm_off, hs);
        ALLOC_F32(L->post_attn_norm_off, hs);

        if (!is_full) {
            size_t conv_bytes = (size_t)3u * qkv_dim * 4u;
            size_t s_bytes = (size_t)ssm_vh * ssm_dk * ssm_dv * 4u;
            st_cursor = align_up_sz(st_cursor, 128u);
            L->state_conv_off = (uint32_t)st_cursor; st_cursor += conv_bytes;
            st_cursor = align_up_sz(st_cursor, 128u);
            L->state_s_off = (uint32_t)st_cursor; st_cursor += s_bytes;

            snap_cursor = align_up_sz(snap_cursor, 128u);
            L->snap_conv_off = (uint32_t)snap_cursor; snap_cursor += conv_bytes;
            snap_cursor = align_up_sz(snap_cursor, 128u);
            L->snap_s_off = (uint32_t)snap_cursor; snap_cursor += s_bytes;

            if (S.restore_desc.num_entries + 2u <= MAX_RESTORE_ENTRIES) {
                S.restore_desc.entries[S.restore_desc.num_entries++] = (memcpy_entry_t){ L->state_conv_off, L->snap_conv_off, (uint32_t)conv_bytes };
                S.restore_desc.entries[S.restore_desc.num_entries++] = (memcpy_entry_t){ L->state_s_off, L->snap_s_off, (uint32_t)s_bytes };
            }

            ALLOC_MAT(0u, qkv_dim, hs, L->qkv_qs_off, L->qkv_hi_off, L->qkv_sc_off, L->mat_dtypes);
            ALLOC_MAT(1u, ssm_inner, hs, L->gate_dn_qs_off, L->gate_dn_hi_off, L->gate_dn_sc_off, L->mat_dtypes);
            ALLOC_MAT(3u, hs, ssm_inner, L->ssm_out_qs_off, L->ssm_out_hi_off, L->ssm_out_sc_off, L->mat_dtypes);
            ALLOC_F32(L->ssm_alpha_f32_off, ssm_vh * hs);
            ALLOC_F32(L->ssm_beta_f32_off, ssm_vh * hs);
            ALLOC_F32(L->ssm_conv1d_off, qkv_dim * 4u);
            ALLOC_F32(L->ssm_a_off, ssm_vh);
            ALLOC_F32(L->ssm_dt_bias_off, ssm_vh);
            ALLOC_F32(L->ssm_norm_off, ssm_dv);
        } else {
            size_t kv_bytes = (size_t)kv_cap * kv_dim * 2u;
            st_cursor = align_up_sz(st_cursor, 128u);
            L->kv_k_off = (uint32_t)st_cursor; st_cursor += kv_bytes;
            st_cursor = align_up_sz(st_cursor, 128u);
            L->kv_v_off = (uint32_t)st_cursor; st_cursor += kv_bytes;

            if (qk_norm) {
                ALLOC_F32(L->q_norm_off, hd);
                ALLOC_F32(L->k_norm_off, hd);
            } else {
                L->q_norm_off = 0u;
                L->k_norm_off = 0u;
            }
            ALLOC_MAT(0u, q_rows, hs, L->q_qs_off, L->q_hi_off, L->q_sc_off, L->mat_dtypes);
            ALLOC_MAT(1u, kv_dim, hs, L->k_qs_off, L->k_hi_off, L->k_sc_off, L->mat_dtypes);
            ALLOC_MAT(2u, kv_dim, hs, L->v_qs_off, L->v_hi_off, L->v_sc_off, L->mat_dtypes);
            ALLOC_MAT(3u, hs, q_dim, L->o_qs_off, L->o_hi_off, L->o_sc_off, L->mat_dtypes);
        }

        ALLOC_MAT(4u, inter, hs, L->ffn_gate_qs_off, L->ffn_gate_hi_off, L->ffn_gate_sc_off, L->mat_dtypes);
        ALLOC_MAT(5u, inter, hs, L->ffn_up_qs_off, L->ffn_up_hi_off, L->ffn_up_sc_off, L->mat_dtypes);
        ALLOC_MAT(6u, hs, inter, L->ffn_down_qs_off, L->ffn_down_hi_off, L->ffn_down_sc_off, L->mat_dtypes);
    }

    S.slab_bytes = align_up_sz(cursor, 4096u);
    S.state_bytes = align_up_sz(st_cursor, 4096u);
    S.snap_stride = align_up_sz(snap_cursor, 128u);
    S.slab = use_low32 ? (uint8_t *)xalloc_low32(S.slab_bytes) : (uint8_t *)xalloc_aligned(4096u, S.slab_bytes);

    // Poison offset 0..127 with signaling NaNs so any stray read of q_norm_off=0 fails loudly.
    uint32_t *poison = (uint32_t *)S.slab;
    for (uint32_t i = 0u; i < 32u; i++) poison[i] = 0x7fc00001u;

    #define FILL_MAT(slot_idx, rows_, cols_, qs_off_, md_, scale_) do { \
        uint32_t _dt = mat_dtype_at((md_), (slot_idx)); \
        uint32_t _st = mat_is_striped((md_), (slot_idx)); \
        if (_dt == MAT_DTYPE_Q3_G32) { \
            fill_q3_soa(S.slab + (qs_off_), (rows_), (cols_), &r, (scale_)); \
            if (_st) host_q3_stripe_rearrange(S.slab + (qs_off_), (rows_), (cols_)); \
        } else { \
            fill_q4_soa(S.slab + (qs_off_), (rows_), (cols_), &r, (scale_)); \
            if (_st) host_q4_stripe_rearrange(S.slab + (qs_off_), (rows_), (cols_)); \
        } \
    } while (0)

    #define FILL_NORM(off_, n_) do { \
        float *_p = (float *)(S.slab + (off_)); \
        for (uint32_t _i = 0u; _i < (n_); _i++) _p[_i] = 0.8f + 0.4f * ((float)(rng_u32(&r) & 255u) / 255.0f); \
    } while (0)

    float wsc = 0.015f / sqrtf((float)hs / 256.0f);
    for (uint32_t li = 0u; li < num_layers; li++) {
        const qwen35_layer_desc_t *L = &S.desc.layers[li];
        uint32_t md = L->mat_dtypes;
        FILL_NORM(L->attn_norm_off, hs);
        FILL_NORM(L->post_attn_norm_off, hs);
        if (!L->is_full_attn) {
            FILL_MAT(0u, qkv_dim, hs, L->qkv_qs_off, md, wsc);
            FILL_MAT(1u, ssm_inner, hs, L->gate_dn_qs_off, md, wsc);
            FILL_MAT(3u, hs, ssm_inner, L->ssm_out_qs_off, md, wsc);
            float *wa = (float *)(S.slab + L->ssm_alpha_f32_off);
            float *wb = (float *)(S.slab + L->ssm_beta_f32_off);
            for (uint32_t i = 0u; i < ssm_vh * hs; i++) {
                wa[i] = rng_f32(&r, 0.05f);
                wb[i] = rng_f32(&r, 0.05f);
            }
            float *cw = (float *)(S.slab + L->ssm_conv1d_off);
            for (uint32_t i = 0u; i < qkv_dim * 4u; i++) cw[i] = rng_f32(&r, 0.4f);
            float *sa = (float *)(S.slab + L->ssm_a_off);
            float *dt = (float *)(S.slab + L->ssm_dt_bias_off);
            for (uint32_t i = 0u; i < ssm_vh; i++) {
                sa[i] = -0.1f - 0.3f * ((float)(rng_u32(&r) & 255u) / 255.0f);
                dt[i] = rng_f32(&r, 0.5f);
            }
            FILL_NORM(L->ssm_norm_off, ssm_dv);
        } else {
            if (qk_norm) {
                FILL_NORM(L->q_norm_off, hd);
                FILL_NORM(L->k_norm_off, hd);
            }
            FILL_MAT(0u, q_rows, hs, L->q_qs_off, md, wsc);
            FILL_MAT(1u, kv_dim, hs, L->k_qs_off, md, wsc);
            FILL_MAT(2u, kv_dim, hs, L->v_qs_off, md, wsc);
            FILL_MAT(3u, hs, q_dim, L->o_qs_off, md, wsc);
        }
        FILL_MAT(4u, inter, hs, L->ffn_gate_qs_off, md, wsc);
        FILL_MAT(5u, inter, hs, L->ffn_up_qs_off, md, wsc);
        FILL_MAT(6u, hs, inter, L->ffn_down_qs_off, md, wsc);
    }

    #undef SHOULD_ST
    #undef ALLOC_MAT
    #undef ALLOC_F32
    #undef FILL_MAT
    #undef FILL_NORM
    return S;
}

static int invoke_m7(
    const uint8_t *slab, size_t slab_bytes,
    qwen35_slab_desc_t *desc,
    const float *aux_128,
    const float *h_in,
    float *h_out,
    uint8_t *state_buf, size_t state_bytes
) {
    uint64_t stats[8] = { 0 };
    remote_arg pra[7];
    pra[0].buf.pv = (void *)slab;      pra[0].buf.nLen = (uint32_t)slab_bytes;
    pra[1].buf.pv = (void *)desc;      pra[1].buf.nLen = sizeof(*desc);
    pra[2].buf.pv = (void *)aux_128;   pra[2].buf.nLen = 128u * sizeof(float);
    pra[3].buf.pv = (void *)h_in;      pra[3].buf.nLen = desc->hidden_size * sizeof(float);
    pra[4].buf.pv = (void *)h_out;     pra[4].buf.nLen = desc->hidden_size * sizeof(float);
    pra[5].buf.pv = (void *)state_buf; pra[5].buf.nLen = (uint32_t)state_bytes;
    pra[6].buf.pv = (void *)stats;     pra[6].buf.nLen = sizeof(stats);
    return aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(7, 4, 3), pra);
}

static int invoke_m12(
    const uint8_t *slab, size_t slab_bytes,
    qwen35_slab_desc_t *desc,
    const float *aux_all, uint32_t batch,
    const float *h_in,
    float *h_out,
    uint8_t *state_buf, size_t state_bytes
) {
    uint64_t stats[8] = { 0 };
    remote_arg pra[7];
    pra[0].buf.pv = (void *)slab;      pra[0].buf.nLen = (uint32_t)slab_bytes;
    pra[1].buf.pv = (void *)desc;      pra[1].buf.nLen = sizeof(*desc);
    pra[2].buf.pv = (void *)aux_all;   pra[2].buf.nLen = batch * 128u * sizeof(float);
    pra[3].buf.pv = (void *)h_in;      pra[3].buf.nLen = batch * desc->hidden_size * sizeof(float);
    pra[4].buf.pv = (void *)h_out;     pra[4].buf.nLen = batch * desc->hidden_size * sizeof(float);
    pra[5].buf.pv = (void *)state_buf; pra[5].buf.nLen = (uint32_t)state_bytes;
    pra[6].buf.pv = (void *)stats;     pra[6].buf.nLen = sizeof(stats);
    return aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(12, 4, 3), pra);
}

// ============================================================================
// Suite 1: RoPE (rot=64 & 128), Vhf KV pack (hd=64, 128, 256), Gate on/off
// ============================================================================
static int test_rope_gate(void) {
    rng_t r = { 0x1001ULL };
    const uint32_t rope_cases[][2] = { { 64u, 64u }, { 128u, 64u }, { 128u, 128u }, { 256u, 64u } };
    for (size_t ci = 0u; ci < sizeof(rope_cases) / sizeof(rope_cases[0]); ci++) {
        uint32_t hd = rope_cases[ci][0], rot = rope_cases[ci][1];
        float *v_dsp = (float *)xalloc_aligned(128u, hd * 4u);
        float *v_ref = (float *)xalloc_aligned(128u, hd * 4u);
        float aux[128] __attribute__((aligned(128)));
        ref_fill_rope_aux(aux, rot, 1000000.0f, 37u);
        for (uint32_t i = 0u; i < hd; i++) v_dsp[i] = v_ref[i] = rng_f32(&r, 3.0f);

        hvx_rope_head(v_dsp, rot, aux, aux + 64u);
        ref_rope_head(v_ref, rot, aux, aux + 64u);

        float ma, rl2, cs;
        vec_metrics(v_ref, v_dsp, hd, &ma, &rl2, &cs);
        if (ma > 1e-5f) {
            fprintf(stderr, "RoPE FAIL hd=%u rot=%u max_abs=%g\n", hd, rot, ma);
            return 1;
        }
        // Verify unrotated tail is bit-exact untouched
        if (rot < hd && check_bit_exact_f32(v_ref + rot, v_dsp + rot, hd - rot, "RoPE tail") != 0) return 1;

        // Verify hvx_store_f32_as_vhf lane layout for hd = 64, 128, 256
        uint16_t *vhf = (uint16_t *)xalloc_aligned(128u, hd * 2u);
        hvx_store_f32_as_vhf(v_dsp, vhf, hd);
        for (uint32_t blk = 0u; blk < (hd >> 6); blk++) {
            for (uint32_t j = 0u; j < 32u; j++) {
                uint16_t exp_e = ref_f32_to_f16(v_dsp[blk * 64u + j]);
                uint16_t exp_o = ref_f32_to_f16(v_dsp[blk * 64u + 32u + j]);
                if (vhf[blk * 64u + 2u * j + 0u] != exp_e || vhf[blk * 64u + 2u * j + 1u] != exp_o) {
                    fprintf(stderr, "Vhf pack FAIL hd=%u blk=%u j=%u\n", hd, blk, j);
                    return 2;
                }
            }
        }
        free(vhf); free(v_dsp); free(v_ref);
    }

    // Verify gate on vs gate off in hvx_attn_gqa_fp16 for hd = 64 and hd = 128
    const uint32_t hds[2] = { 64u, 128u };
    for (uint32_t hi = 0u; hi < 2u; hi++) {
        uint32_t hd = hds[hi];
        uint32_t seq = 17u, kv_cap = 32u;
        float *q = (float *)xalloc_aligned(128u, hd * 4u);
        float *g = (float *)xalloc_aligned(128u, hd * 4u);
        float *o_off = (float *)xalloc_aligned(128u, hd * 4u);
        float *o_on  = (float *)xalloc_aligned(128u, hd * 4u);
        float *o_exp = (float *)xalloc_aligned(128u, hd * 4u);
        float *scores = (float *)xalloc_aligned(128u, 16384u * 4u);
        uint16_t *kv_k = (uint16_t *)xalloc_aligned(128u, (size_t)kv_cap * hd * 2u);
        uint16_t *kv_v = (uint16_t *)xalloc_aligned(128u, (size_t)kv_cap * hd * 2u);
        float *tmp = (float *)xalloc_aligned(128u, hd * 4u);

        for (uint32_t d = 0u; d < hd; d++) { q[d] = rng_f32(&r, 1.5f); g[d] = rng_f32(&r, 3.0f); }
        for (uint32_t s = 0u; s < seq; s++) {
            for (uint32_t d = 0u; d < hd; d++) tmp[d] = rng_f32(&r, 1.2f);
            hvx_store_f32_as_vhf(tmp, kv_k + (size_t)s * hd, hd);
            for (uint32_t d = 0u; d < hd; d++) tmp[d] = rng_f32(&r, 1.2f);
            hvx_store_f32_as_vhf(tmp, kv_v + (size_t)s * hd, hd);
        }
        float scale = 1.0f / (float)hd;
        hvx_attn_gqa_fp16(q, kv_k, kv_v, NULL, o_off, scores, 32u, scale, 1u, hd, kv_cap, 0u, 0u, seq);
        hvx_attn_gqa_fp16(q, kv_k, kv_v, g,    o_on,  scores, 32u, scale, 1u, hd, kv_cap, 0u, 0u, seq);
        for (uint32_t d = 0u; d < hd; d++) o_exp[d] = o_off[d] * ref_sigmoid(g[d]);
        float ma, rl2, cs;
        vec_metrics(o_exp, o_on, hd, &ma, &rl2, &cs);
        if (ma > 5e-4f || cs < 0.99999f) {
            fprintf(stderr, "Gate FAIL hd=%u max_abs=%g cos=%.7f\n", hd, ma, cs);
            return 3;
        }
        free(q); free(g); free(o_off); free(o_on); free(o_exp); free(scores); free(kv_k); free(kv_v); free(tmp);
    }

    printf("ROPE_GATE PASS: rotary_dim={64,128}, Vhf={64,128,256}, gate on/off verified\n");
    return 0;
}

// ============================================================================
// Suite 2: Attention kernels (all head ratios, uneven splits, custom scale, g_sz exactness, B=4 causal)
// ============================================================================
static int test_attn_kernels(void) {
    rng_t r = { 0x2002ULL };
    typedef struct {
        const char *name;
        uint32_t n_heads, n_kv, hd, gated, seq;
        float scale;
    } attn_case_t;

    const attn_case_t cases[] = {
        { "granite3b_40_8_hd64_G5",    40u, 8u,  64u, 0u, 29u, 1.0f / 64.0f },
        { "granite3b_40_8_hd64_sqrt",  40u, 8u,  64u, 0u, 29u, 1.0f / 8.0f  },
        { "granite8b_32_8_hd128_G4",   32u, 8u, 128u, 0u, 33u, 1.0f / 128.0f },
        { "minicpm2b_16_2_hd128_G8",   16u, 2u, 128u, 0u, 35u, 0.0883883476f },
        { "minicpm15b_32_2_hd128_G16", 32u, 2u, 128u, 1u, 27u, 0.0883883476f },
        { "uneven_10_2_hd64_G5",       10u, 2u,  64u, 0u, 19u, 1.0f / 64.0f },
        { "uneven_20_2_hd64_G10",      20u, 2u,  64u, 1u, 21u, 1.0f / 8.0f  },
        { "uneven_6_2_hd128_G3",        6u, 2u, 128u, 0u, 23u, 1.0f / 128.0f },
        { "uneven_10_2_hd128_G5",      10u, 2u, 128u, 1u, 25u, 0.0883883476f },
        { "uneven_12_2_hd128_G6",      12u, 2u, 128u, 0u, 18u, 0.0883883476f },
        { "uneven_14_2_hd64_G7",       14u, 2u,  64u, 1u, 20u, 1.0f / 64.0f },
    };

    float *scores_4t = (float *)xalloc_aligned(128u, 4u * 16384u * sizeof(float));
    float *scale_diff_a = NULL;

    for (size_t ci = 0u; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        const attn_case_t *C = &cases[ci];
        uint32_t q_dim = C->n_heads * C->hd;
        uint32_t kv_cap = 64u;
        uint32_t batch = 4u;
        uint32_t pos0 = C->seq - batch;

        float *q_b   = (float *)xalloc_aligned(128u, (size_t)batch * q_dim * 4u);
        float *g_b   = C->gated ? (float *)xalloc_aligned(128u, (size_t)batch * q_dim * 4u) : NULL;
        float *out_seq = (float *)xalloc_aligned(128u, (size_t)batch * q_dim * 4u);
        float *out_bat = (float *)xalloc_aligned(128u, (size_t)batch * q_dim * 4u);
        float *out_ref = (float *)xalloc_aligned(128u, (size_t)batch * q_dim * 4u);
        uint16_t *kv_k = (uint16_t *)xalloc_aligned(128u, (size_t)C->n_kv * kv_cap * C->hd * 2u);
        uint16_t *kv_v = (uint16_t *)xalloc_aligned(128u, (size_t)C->n_kv * kv_cap * C->hd * 2u);
        float *tmp = (float *)xalloc_aligned(128u, C->hd * 4u);

        // Use deterministic seed for cases 0 and 1 so we can check attention_scale sensitivity
        rng_t rc = (ci == 0u || ci == 1u) ? (rng_t){ 0x55AA55AAULL } : r;
        for (uint32_t i = 0u; i < batch * q_dim; i++) q_b[i] = rng_f32(&rc, 1.5f);
        if (g_b) for (uint32_t i = 0u; i < batch * q_dim; i++) g_b[i] = rng_f32(&rc, 2.5f);
        for (uint32_t h = 0u; h < C->n_kv; h++) {
            for (uint32_t s = 0u; s < C->seq; s++) {
                for (uint32_t d = 0u; d < C->hd; d++) tmp[d] = rng_f32(&rc, 1.2f);
                hvx_store_f32_as_vhf(tmp, kv_k + ((size_t)h * kv_cap + s) * C->hd, C->hd);
                for (uint32_t d = 0u; d < C->hd; d++) tmp[d] = rng_f32(&rc, 1.2f);
                hvx_store_f32_as_vhf(tmp, kv_v + ((size_t)h * kv_cap + s) * C->hd, C->hd);
            }
        }
        if (ci != 0u && ci != 1u) r = rc;

        // 1. Sequential B=1 run_attn_slice via 4-thread dispatch + reference oracle
        for (uint32_t t = 0u; t < batch; t++) {
            uint32_t seq_t = pos0 + t + 1u;
            g_ctx.job_kind = JOB_KIND_ATTN;
            g_ctx.attn_job.q_buf = q_b + (size_t)t * q_dim;
            g_ctx.attn_job.kv_k_base = (const float *)kv_k;
            g_ctx.attn_job.kv_v_base = (const float *)kv_v;
            g_ctx.attn_job.gate_buf = g_b ? (g_b + (size_t)t * q_dim) : NULL;
            g_ctx.attn_job.attn_out = out_seq + (size_t)t * q_dim;
            g_ctx.attn_job.scores_base = scores_4t;
            g_ctx.attn_job.attn_scale = C->scale;
            g_ctx.attn_job.n_heads = C->n_heads;
            g_ctx.attn_job.n_kv = C->n_kv;
            g_ctx.attn_job.hd = C->hd;
            g_ctx.attn_job.kv_stride = C->n_kv * C->hd;
            g_ctx.attn_job.kv_capacity = kv_cap;
            g_ctx.attn_job.is_sliding = 0u;
            g_ctx.attn_job.start_pos = 0u;
            g_ctx.attn_job.seq_len = seq_t;
            g_ctx.attn_job.kv_fmt = KV_FMT_F16;
            dispatch_current_job();

            ref_attn_gqa_vhf(
                q_b + (size_t)t * q_dim, kv_k, kv_v,
                g_b ? (g_b + (size_t)t * q_dim) : NULL,
                out_ref + (size_t)t * q_dim,
                C->scale, C->n_heads, C->n_kv, C->hd, kv_cap, seq_t
            );
        }

        float ma, rl2, cs;
        vec_metrics(out_ref, out_seq, batch * q_dim, &ma, &rl2, &cs);
        if (ma > 5e-3f || rl2 > 5e-3f || cs < 0.9999f) {
            fprintf(stderr, "ATTN ORACLE FAIL [%s] max_abs=%g rel_l2=%g cos=%.7f\n", C->name, ma, rl2, cs);
            return 10;
        }

        // 2. Batched causal run_attn_batch_slice (B=4) vs sequential B=1: 0-BIT EXACT!
        g_ctx.job_kind = JOB_KIND_ATTN_B;
        g_ctx.attn_job.q_buf = q_b;
        g_ctx.attn_job.kv_k_base = (const float *)kv_k;
        g_ctx.attn_job.kv_v_base = (const float *)kv_v;
        g_ctx.attn_job.gate_buf = g_b;
        g_ctx.attn_job.attn_out = out_bat;
        g_ctx.attn_job.scores_base = scores_4t;
        g_ctx.attn_job.attn_scale = C->scale;
        g_ctx.attn_job.n_heads = C->n_heads;
        g_ctx.attn_job.n_kv = C->n_kv;
        g_ctx.attn_job.hd = C->hd;
        g_ctx.attn_job.kv_stride = C->n_kv * C->hd;
        g_ctx.attn_job.kv_capacity = kv_cap;
        g_ctx.attn_job.is_sliding = 0u;
        g_ctx.attn_job.batch = batch;
        g_ctx.attn_job.pos0 = pos0;
        g_ctx.attn_job.sliding_window = 0u;
        g_ctx.attn_job.kv_fmt = KV_FMT_F16;
        dispatch_current_job();

        if (check_bit_exact_f32(out_seq, out_bat, batch * q_dim, C->name) != 0) return 11;

        if (ci == 0u) {
            scale_diff_a = (float *)xalloc_aligned(128u, (size_t)batch * q_dim * 4u);
            memcpy(scale_diff_a, out_seq, (size_t)batch * q_dim * 4u);
        } else if (ci == 1u) {
            float dm, dr, dc;
            vec_metrics(scale_diff_a, out_seq, batch * q_dim, &dm, &dr, &dc);
            if (dm < 0.05f) {
                fprintf(stderr, "attention_scale had no effect! dm=%g\n", dm);
                return 12;
            }
            free(scale_diff_a);
            scale_diff_a = NULL;
        }

        free(q_b); free(g_b); free(out_seq); free(out_bat); free(out_ref);
        free(kv_k); free(kv_v); free(tmp);
    }

    // 3. Direct g_sz=1 vs g_sz=2 vs g_sz=4 vs g_sz=5 0-BIT EXACT check on hd=64 & hd=128
    const uint32_t gsz_hds[2] = { 64u, 128u };
    for (uint32_t hi = 0u; hi < 2u; hi++) {
        uint32_t hd = gsz_hds[hi];
        uint32_t seq = 37u, kv_cap = 64u;
        float *q5 = (float *)xalloc_aligned(128u, 5u * hd * 4u);
        float *g5 = (float *)xalloc_aligned(128u, 5u * hd * 4u);
        float *o1 = (float *)xalloc_aligned(128u, 5u * hd * 4u);
        float *om = (float *)xalloc_aligned(128u, 5u * hd * 4u);
        uint16_t *kv_k = (uint16_t *)xalloc_aligned(128u, (size_t)kv_cap * hd * 2u);
        uint16_t *kv_v = (uint16_t *)xalloc_aligned(128u, (size_t)kv_cap * hd * 2u);
        float *tmp = (float *)xalloc_aligned(128u, hd * 4u);
        for (uint32_t i = 0u; i < 5u * hd; i++) { q5[i] = rng_f32(&r, 1.5f); g5[i] = rng_f32(&r, 2.0f); }
        for (uint32_t s = 0u; s < seq; s++) {
            for (uint32_t d = 0u; d < hd; d++) tmp[d] = rng_f32(&r, 1.1f);
            hvx_store_f32_as_vhf(tmp, kv_k + (size_t)s * hd, hd);
            for (uint32_t d = 0u; d < hd; d++) tmp[d] = rng_f32(&r, 1.1f);
            hvx_store_f32_as_vhf(tmp, kv_v + (size_t)s * hd, hd);
        }
        float scale = 1.0f / (float)hd;
        for (uint32_t h = 0u; h < 5u; h++) {
            hvx_attn_gqa_fp16(q5 + h * hd, kv_k, kv_v, g5 + h * hd, o1 + h * hd, scores_4t, 64u, scale, 1u, hd, kv_cap, 0u, 0u, seq);
        }
        const uint32_t try_gsz[3] = { 2u, 4u, 5u };
        for (uint32_t gi = 0u; gi < 3u; gi++) {
            uint32_t gs = try_gsz[gi];
            if (gs == 5u && hd != 64u) continue;
            hvx_attn_gqa_fp16(q5, kv_k, kv_v, g5, om, scores_4t, 64u, scale, gs, hd, kv_cap, 0u, 0u, seq);
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "g_sz=%u vs g_sz=1 hd=%u", gs, hd);
            if (check_bit_exact_f32(o1, om, gs * hd, lbl) != 0) return 13;
        }
        free(q5); free(g5); free(o1); free(om); free(kv_k); free(kv_v); free(tmp);
    }

    free(scores_4t);
    printf("ATTN_KERNELS PASS: 11 head-ratio/uneven/scale cases + g_sz=1/2/4/5 + B=4 causal 0-bit exact\n");
    return 0;
}

// ============================================================================
// Suite 3: Full-attention slabs across all 4 (qk_norm, gated_attention) x hd={64,128}
// ============================================================================
static int test_full_slab_flags(void) {
    rng_t r = { 0x3003ULL };
    const uint32_t hds[2] = { 64u, 128u };
    const uint32_t n_toks = 6u;

    for (uint32_t hi = 0u; hi < 2u; hi++) {
        uint32_t hd = hds[hi];
        uint32_t hs = 512u, inter = 1024u;
        uint32_t n_heads = (hd == 64u) ? 8u : 4u; // q_dim = 512
        uint32_t n_kv = 2u;
        uint32_t kv_cap = 32u;
        float scale = (hd == 64u) ? (1.0f / 64.0f) : (1.0f / 128.0f);

        for (uint32_t flags = 0u; flags < 4u; flags++) {
            synth_slab_t S = build_synth_slab(
                2u, 1u, hs, inter, n_heads, n_kv, hd, hd,
                0u, 0u, 0u, 0u, kv_cap, 1e-5f, scale, flags,
                0u, 0u, 0u, 0x3100ULL + hi * 16u + flags
            );

            float *h_in = (float *)xalloc_aligned(128u, (size_t)n_toks * hs * 4u);
            float *aux  = (float *)xalloc_aligned(128u, (size_t)n_toks * 128u * 4u);
            for (uint32_t t = 0u; t < n_toks; t++) {
                for (uint32_t c = 0u; c < hs; c++) h_in[(size_t)t * hs + c] = rng_f32(&r, 0.8f);
                ref_fill_rope_aux(aux + (size_t)t * 128u, hd, 1000000.0f, t);
            }

            // 1. Sequential Method 7 + Plain C scalar reference oracle
            float *h_seq = (float *)xalloc_aligned(128u, (size_t)n_toks * hs * 4u);
            float *h_ref = (float *)xalloc_aligned(128u, (size_t)n_toks * hs * 4u);
            uint8_t *st_seq = (uint8_t *)xalloc_aligned(4096u, S.state_bytes);
            uint8_t *st_ref = (uint8_t *)xalloc_aligned(4096u, S.state_bytes);
            for (uint32_t t = 0u; t < n_toks; t++) {
                qwen35_slab_desc_t d = S.desc;
                d.pos = t;
                int rc = invoke_m7(S.slab, S.slab_bytes, &d, aux + (size_t)t * 128u,
                                   h_in + (size_t)t * hs, h_seq + (size_t)t * hs, st_seq, S.state_bytes);
                if (rc != 0) { fprintf(stderr, "M7 rc=%d hd=%u flags=%u\n", rc, hd, flags); return 20; }

                memcpy(h_ref + (size_t)t * hs, h_in + (size_t)t * hs, hs * sizeof(float));
                ref_run_qwen35_slab_b1(S.slab, &d, t, aux + (size_t)t * 128u, h_ref + (size_t)t * hs, st_ref);
            }
            float ma, rl2, cs;
            vec_metrics(h_ref, h_seq, n_toks * hs, &ma, &rl2, &cs);
            if (cs < 0.9995f || rl2 > 3e-2f) {
                fprintf(stderr, "SLAB ORACLE FAIL hd=%u flags=%u cos=%.6f rel_l2=%g max_abs=%g\n",
                        hd, flags, cs, rl2, ma);
                return 21;
            }

            // 2. Full prefill Method 12 (B=6) vs sequential Method 7: 0-BIT EXACT!
            float *h_pf = (float *)xalloc_aligned(128u, (size_t)n_toks * hs * 4u);
            uint8_t *st_pf = (uint8_t *)xalloc_aligned(4096u, S.state_bytes);
            {
                qwen35_slab_desc_t d = S.desc;
                d.pos = 0u;
                int rc = invoke_m12(S.slab, S.slab_bytes, &d, aux, n_toks, h_in, h_pf, st_pf, S.state_bytes);
                if (rc != 0) { fprintf(stderr, "M12 prefill rc=%d hd=%u flags=%u\n", rc, hd, flags); return 22; }
                char lbl[64];
                snprintf(lbl, sizeof(lbl), "prefill B=6 hd=%u flags=%u", hd, flags);
                if (check_bit_exact_f32(h_seq, h_pf, n_toks * hs, lbl) != 0) return 23;
                if (check_bit_exact_bytes(st_seq, st_pf, S.state_bytes, lbl) != 0) return 24;
            }

            // 3. Verify Method 12 (B=2, B=3, B=4 after 2 sequential tokens) vs sequential Method 7: 0-BIT EXACT!
            for (uint32_t vb = 2u; vb <= 4u; vb++) {
                float *h_ver = (float *)xalloc_aligned(128u, (size_t)vb * hs * 4u);
                uint8_t *st_ver = (uint8_t *)xalloc_aligned(4096u, S.state_bytes);
                float *h_tmp = (float *)xalloc_aligned(128u, hs * 4u);
                for (uint32_t t = 0u; t < 2u; t++) {
                    qwen35_slab_desc_t d = S.desc; d.pos = t;
                    int rc = invoke_m7(S.slab, S.slab_bytes, &d, aux + (size_t)t * 128u,
                                       h_in + (size_t)t * hs, h_tmp, st_ver, S.state_bytes);
                    if (rc != 0) return 25;
                }
                qwen35_slab_desc_t d = S.desc; d.pos = 2u;
                int rc = invoke_m12(S.slab, S.slab_bytes, &d, aux + 2u * 128u, vb,
                                    h_in + 2u * hs, h_ver, st_ver, S.state_bytes);
                if (rc != 0) { fprintf(stderr, "M12 verify B=%u rc=%d\n", vb, rc); return 26; }
                char lbl[64];
                snprintf(lbl, sizeof(lbl), "verify B=%u hd=%u flags=%u", vb, hd, flags);
                if (check_bit_exact_f32(h_seq + 2u * hs, h_ver, vb * hs, lbl) != 0) return 27;
                if (vb == 4u && check_bit_exact_bytes(st_seq, st_ver, S.state_bytes, lbl) != 0) return 28;
                free(h_ver); free(st_ver); free(h_tmp);
            }

            free(h_in); free(aux); free(h_seq); free(h_ref); free(st_seq); free(st_ref);
            free(h_pf); free(st_pf); free(S.slab);
        }
    }

    printf("FULL_SLAB_FLAGS PASS: all 8 (hd={64,128} x qk_norm={0,1} x gated={0,1}) oracle + prefill + verify B=2..4 0-bit exact\n");
    return 0;
}

// ============================================================================
// Suite 4: All 4 real target model layer shapes (striped Q4/Q3 + Granite 8B B=32 L2 overlay fit!)
// ============================================================================
static int test_target_shapes_and_striped(void) {
    rng_t r = { 0x4004ULL };
    typedef struct {
        const char *name;
        uint32_t hs, inter, n_heads, n_kv, hd, rot, flags, use_q3, prefill_b;
        float eps, scale;
    } shape_case_t;

    const shape_case_t cases[] = {
        { "minicpm5_2b_striped_q4",   2048u,  6144u, 16u, 2u, 128u, 128u, 0u,                         0u,  6u, 1e-6f, 0.0883883476f },
        { "granite_3b_striped_q3",    2560u,  8192u, 40u, 8u,  64u,  64u, 0u,                         1u,  6u, 1e-5f, 1.0f / 64.0f  },
        { "granite_8b_striped_q4_b32",4096u, 12800u, 32u, 8u, 128u, 128u, 0u,                         0u, 32u, 1e-5f, 1.0f / 128.0f },
        { "minicpm5_15b_gated_q4",    2048u,  8192u, 32u, 2u, 128u, 128u, QWEN35_SLAB_FLAG_GATED_ATTN,0u,  6u, 1e-6f, 0.0883883476f },
    };

    for (size_t ci = 0u; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        const shape_case_t *C = &cases[ci];
        uint32_t kv_cap = 48u;
        synth_slab_t S = build_synth_slab(
            1u, 1u, C->hs, C->inter, C->n_heads, C->n_kv, C->hd, C->rot,
            0u, 0u, 0u, 0u, kv_cap, C->eps, C->scale, C->flags,
            C->use_q3, 1u, 0u, 0x4100ULL + ci
        );

        // Verify striped bits were actually set for eligible matrices!
        uint32_t md = S.desc.layers[0].mat_dtypes;
        if ((md & MAT_STRIPE_MASK_ALL) == 0u) {
            fprintf(stderr, "SHAPE [%s] expected striped matrices, got mat_dtypes=0x%08x\n", C->name, md);
            return 30;
        }

        uint32_t seq_n = 4u;
        uint32_t max_b = (C->prefill_b > seq_n) ? C->prefill_b : seq_n;
        float *h_in = (float *)xalloc_aligned(128u, (size_t)max_b * C->hs * 4u);
        float *aux  = (float *)xalloc_aligned(128u, (size_t)max_b * 128u * 4u);
        for (uint32_t t = 0u; t < max_b; t++) {
            for (uint32_t c = 0u; c < C->hs; c++) h_in[(size_t)t * C->hs + c] = rng_f32(&r, 0.7f);
            ref_fill_rope_aux(aux + (size_t)t * 128u, C->rot, 1000000.0f, t);
        }

        // Sequential Method 7 for 4 tokens + plain C oracle on token 0 & token 3
        float *h_seq = (float *)xalloc_aligned(128u, (size_t)seq_n * C->hs * 4u);
        float *h_ref = (float *)xalloc_aligned(128u, (size_t)seq_n * C->hs * 4u);
        uint8_t *st_seq = (uint8_t *)xalloc_aligned(4096u, S.state_bytes);
        uint8_t *st_ref = (uint8_t *)xalloc_aligned(4096u, S.state_bytes);
        for (uint32_t t = 0u; t < seq_n; t++) {
            qwen35_slab_desc_t d = S.desc; d.pos = t;
            int rc = invoke_m7(S.slab, S.slab_bytes, &d, aux + (size_t)t * 128u,
                               h_in + (size_t)t * C->hs, h_seq + (size_t)t * C->hs, st_seq, S.state_bytes);
            if (rc != 0) { fprintf(stderr, "SHAPE [%s] M7 rc=%d\n", C->name, rc); return 31; }
            memcpy(h_ref + (size_t)t * C->hs, h_in + (size_t)t * C->hs, C->hs * sizeof(float));
            ref_run_qwen35_slab_b1(S.slab, &d, t, aux + (size_t)t * 128u, h_ref + (size_t)t * C->hs, st_ref);
        }
        float ma, rl2, cs;
        vec_metrics(h_ref, h_seq, seq_n * C->hs, &ma, &rl2, &cs);
        if (cs < 0.9990f || rl2 > 4e-2f) {
            fprintf(stderr, "SHAPE ORACLE FAIL [%s] cos=%.6f rel_l2=%g max_abs=%g\n", C->name, cs, rl2, ma);
            return 32;
        }

        // B=4 verify Method 12 vs sequential Method 7: 0-BIT EXACT!
        float *h_ver = (float *)xalloc_aligned(128u, (size_t)seq_n * C->hs * 4u);
        uint8_t *st_ver = (uint8_t *)xalloc_aligned(4096u, S.state_bytes);
        {
            qwen35_slab_desc_t d = S.desc; d.pos = 0u;
            int rc = invoke_m12(S.slab, S.slab_bytes, &d, aux, seq_n, h_in, h_ver, st_ver, S.state_bytes);
            if (rc != 0) { fprintf(stderr, "SHAPE [%s] M12 B=4 rc=%d\n", C->name, rc); return 33; }
            if (check_bit_exact_f32(h_seq, h_ver, seq_n * C->hs, C->name) != 0) return 34;
            if (check_bit_exact_bytes(st_seq, st_ver, S.state_bytes, C->name) != 0) return 35;
        }

        // Prefill Method 12 at prefill_b (including B=32 for Granite 8B hs=4096 inter=12800!):
        // First 4 tokens must match sequential Method 7 0-BIT EXACT!
        float *h_pf = (float *)xalloc_aligned(128u, (size_t)C->prefill_b * C->hs * 4u);
        uint8_t *st_pf = (uint8_t *)xalloc_aligned(4096u, S.state_bytes);
        {
            qwen35_slab_desc_t d = S.desc; d.pos = 0u;
            int rc = invoke_m12(S.slab, S.slab_bytes, &d, aux, C->prefill_b, h_in, h_pf, st_pf, S.state_bytes);
            if (rc != 0) { fprintf(stderr, "SHAPE [%s] M12 prefill B=%u rc=%d\n", C->name, C->prefill_b, rc); return 36; }
            if (check_bit_exact_f32(h_seq, h_pf, seq_n * C->hs, C->name) != 0) return 37;
        }

        free(h_in); free(aux); free(h_seq); free(h_ref); free(st_seq); free(st_ref);
        free(h_ver); free(st_ver); free(h_pf); free(st_pf); free(S.slab);
    }

    printf("TARGET_SHAPES PASS: MiniCPM5-2B (striped Q4), Granite 3B (40/8 G=5 striped Q3), Granite 8B (4096/12800 B=32 fit!), MiniCPM5-15B (32/2 gated striped Q4) ALL 0-bit exact\n");
    return 0;
}

// ============================================================================
// Suite 5: Method 18 restore no-op (ssm=0) & Method 29 one-call step (B=1 & B=4, MAP_32BIT)
// ============================================================================
static int test_method29_and_restore(void) {
    // 1. Method 18 restore with num_entries=0, snap_slot_dsp_va=0 must return 0 cleanly!
    {
        qwen35_restore_desc_t rdesc;
        memset(&rdesc, 0, sizeof(rdesc));
        rdesc.state_dsp_va = 0x1000u;
        rdesc.snap_slot_dsp_va = 0u;
        rdesc.num_entries = 0u;
        uint64_t stats[2] = { 0 };
        remote_arg pra[2];
        pra[0].buf.pv = &rdesc; pra[0].buf.nLen = sizeof(rdesc);
        pra[1].buf.pv = stats;  pra[1].buf.nLen = sizeof(stats);
        int rc = aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(18, 1, 1), pra);
        if (rc != 0) {
            fprintf(stderr, "Method 18 empty restore failed: rc=%d\n", rc);
            return 40;
        }
    }

    // 2. Method 29 one-call step on a 2-slab (4-layer) pure-GQA model with MAP_32BIT pointers
    rng_t r = { 0x5005ULL };
    const uint32_t hs = 2048u, inter = 2048u, n_heads = 16u, n_kv = 2u, hd = 128u, rot = 128u, vocab = 2048u, kv_cap = 32u;
    const float eps = 1e-6f, scale = 0.0883883476f;

    // Two slabs of 1 layer each -> tests multi-slab in-place chaining in op_run_dense_step!
    synth_slab_t S0 = build_synth_slab(1u, 1u, hs, inter, n_heads, n_kv, hd, rot, 0u, 0u, 0u, 0u, kv_cap, eps, scale, 0u, 0u, 1u, 1u, 0x5100ULL);
    synth_slab_t S1 = build_synth_slab(1u, 1u, hs, inter, n_heads, n_kv, hd, rot, 0u, 0u, 0u, 0u, kv_cap, eps, scale, 0u, 0u, 1u, 1u, 0x5200ULL);

    // Offset slab 1's KV offsets past slab 0's KV state so both slabs share one contiguous state buffer
    size_t st0_sz = S0.state_bytes;
    S1.desc.layers[0].kv_k_off += (uint32_t)st0_sz;
    S1.desc.layers[0].kv_v_off += (uint32_t)st0_sz;
    size_t total_st = st0_sz + S1.state_bytes;

    S0.desc.slab_dsp_va = (uint32_t)(uintptr_t)S0.slab;
    S1.desc.slab_dsp_va = (uint32_t)(uintptr_t)S1.slab;

    // Metadata buffer in MAP_32BIT: [qwen35_slab_desc_t; 2] + final_norm[hs]
    size_t descs_bytes = 2u * sizeof(qwen35_slab_desc_t);
    size_t fn_off = align_up_sz(descs_bytes, 128u);
    size_t meta_bytes = align_up_sz(fn_off + hs * sizeof(float), 4096u);
    uint8_t *meta = (uint8_t *)xalloc_low32(meta_bytes);
    memcpy(meta, &S0.desc, sizeof(qwen35_slab_desc_t));
    memcpy(meta + sizeof(qwen35_slab_desc_t), &S1.desc, sizeof(qwen35_slab_desc_t));
    float *final_norm = (float *)(meta + fn_off);
    for (uint32_t i = 0u; i < hs; i++) final_norm[i] = 0.9f + 0.2f * ((float)(rng_u32(&r) & 255u) / 255.0f);

    // Striped Q4_G32 lm_head in MAP_32BIT
    uint32_t lm_sc_off = 0u;
    size_t lm_bytes = q4_soa_bytes(vocab, hs, &lm_sc_off);
    uint8_t *lm_buf = (uint8_t *)xalloc_low32(lm_bytes);
    fill_q4_soa(lm_buf, vocab, hs, &r, 0.02f);
    host_q4_stripe_rearrange(lm_buf, vocab, hs);

    uint8_t *st_b1 = (uint8_t *)xalloc_low32(total_st);
    uint8_t *st_b4 = (uint8_t *)xalloc_low32(total_st);
    uint8_t *st_m7 = (uint8_t *)xalloc_aligned(4096u, total_st);

    const uint32_t B = 4u;
    float *h_in = (float *)xalloc_aligned(128u, (size_t)B * hs * 4u);
    float *aux  = (float *)xalloc_aligned(128u, (size_t)B * 128u * 4u);
    for (uint32_t t = 0u; t < B; t++) {
        for (uint32_t c = 0u; c < hs; c++) h_in[(size_t)t * hs + c] = rng_f32(&r, 0.7f);
        ref_fill_rope_aux(aux + (size_t)t * 128u, rot, 1000000.0f, t);
    }

    // Reference path: sequential Method 7 across both slabs + dsp_rmsnorm_exact
    float *norm_m7 = (float *)xalloc_aligned(128u, (size_t)B * hs * 4u);
    float *tmp_h   = (float *)xalloc_aligned(128u, hs * 4u);
    float *tmp_h2  = (float *)xalloc_aligned(128u, hs * 4u);
    for (uint32_t t = 0u; t < B; t++) {
        qwen35_slab_desc_t d0 = S0.desc; d0.pos = t; d0.slab_dsp_va = 0u;
        qwen35_slab_desc_t d1 = S1.desc; d1.pos = t; d1.slab_dsp_va = 0u;
        if (invoke_m7(S0.slab, S0.slab_bytes, &d0, aux + t * 128u, h_in + t * hs, tmp_h, st_m7, total_st) != 0) return 41;
        if (invoke_m7(S1.slab, S1.slab_bytes, &d1, aux + t * 128u, tmp_h, tmp_h2, st_m7, total_st) != 0) return 41;
        dsp_rmsnorm_exact(tmp_h2, final_norm, eps, hs, norm_m7 + (size_t)t * hs);
    }

    // Method 29 sequential B=1 (4 steps)
    float *norm_m29_b1 = (float *)xalloc_aligned(128u, (size_t)B * hs * 4u);
    aegon_top2_t top2_b1[4];
    uint64_t stats29[16] = { 0 };
    for (uint32_t t = 0u; t < B; t++) {
        dense_step_desc_t D;
        memset(&D, 0, sizeof(D));
        D.arch = DENSE_ARCH_QWEN35;
        D.batch = 1u;
        D.pos0 = t;
        D.num_slabs = 2u;
        D.hidden_size = hs;
        D.vocab_size = vocab;
        D.num_layers = 2u;
        D.rms_norm_eps = eps;
        D.slab_descs_dsp_va = (uint32_t)(uintptr_t)meta;
        D.kv_state_dsp_va = (uint32_t)(uintptr_t)st_b1;
        D.snap_dsp_va = 0u;
        D.snap_step_stride = 0u;
        D.final_norm_dsp_va = (uint32_t)(uintptr_t)final_norm;
        D.lm_head_dsp_va = (uint32_t)(uintptr_t)lm_buf;
        D.lm_head_sc_off = lm_sc_off;
        D.flags = DENSE_STEP_FLAG_LM_HEAD_STRIPED;
        remote_arg pra[6];
        pra[0].buf.pv = &D;                              pra[0].buf.nLen = sizeof(D);
        pra[1].buf.pv = aux + (size_t)t * 128u;          pra[1].buf.nLen = 128u * sizeof(float);
        pra[2].buf.pv = h_in + (size_t)t * hs;           pra[2].buf.nLen = hs * sizeof(float);
        pra[3].buf.pv = norm_m29_b1 + (size_t)t * hs;    pra[3].buf.nLen = hs * sizeof(float);
        pra[4].buf.pv = &top2_b1[t];                     pra[4].buf.nLen = sizeof(aegon_top2_t);
        pra[5].buf.pv = stats29;                         pra[5].buf.nLen = sizeof(stats29);
        int rc = aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(29, 3, 3), pra);
        if (rc != 0) { fprintf(stderr, "Method 29 B=1 failed: rc=%d\n", rc); return 42; }
    }

    // Method 29 batched B=4 verify (1 call, snap_dsp_va=0!)
    float *norm_m29_b4 = (float *)xalloc_aligned(128u, (size_t)B * hs * 4u);
    aegon_top2_t top2_b4[4];
    {
        dense_step_desc_t D;
        memset(&D, 0, sizeof(D));
        D.arch = DENSE_ARCH_QWEN35;
        D.batch = B;
        D.pos0 = 0u;
        D.num_slabs = 2u;
        D.hidden_size = hs;
        D.vocab_size = vocab;
        D.num_layers = 2u;
        D.rms_norm_eps = eps;
        D.slab_descs_dsp_va = (uint32_t)(uintptr_t)meta;
        D.kv_state_dsp_va = (uint32_t)(uintptr_t)st_b4;
        D.snap_dsp_va = 0u;
        D.snap_step_stride = 0u;
        D.final_norm_dsp_va = (uint32_t)(uintptr_t)final_norm;
        D.lm_head_dsp_va = (uint32_t)(uintptr_t)lm_buf;
        D.lm_head_sc_off = lm_sc_off;
        D.flags = DENSE_STEP_FLAG_LM_HEAD_STRIPED;
        remote_arg pra[6];
        pra[0].buf.pv = &D;           pra[0].buf.nLen = sizeof(D);
        pra[1].buf.pv = aux;          pra[1].buf.nLen = B * 128u * sizeof(float);
        pra[2].buf.pv = h_in;         pra[2].buf.nLen = B * hs * sizeof(float);
        pra[3].buf.pv = norm_m29_b4;  pra[3].buf.nLen = B * hs * sizeof(float);
        pra[4].buf.pv = top2_b4;      pra[4].buf.nLen = B * sizeof(aegon_top2_t);
        pra[5].buf.pv = stats29;      pra[5].buf.nLen = sizeof(stats29);
        int rc = aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(29, 3, 3), pra);
        if (rc != 0) { fprintf(stderr, "Method 29 B=4 failed: rc=%d\n", rc); return 43; }
    }

    if (check_bit_exact_f32(norm_m7, norm_m29_b1, B * hs, "M29 B=1 vs M7 norm_out") != 0) return 44;
    if (check_bit_exact_f32(norm_m29_b1, norm_m29_b4, B * hs, "M29 B=4 vs B=1 norm_out") != 0) return 45;
    if (check_bit_exact_bytes(st_b1, st_b4, total_st, "M29 B=4 vs B=1 KV state") != 0) return 46;
    float *lm_logits = (float *)xalloc_aligned(128u, vocab * sizeof(float));
    for (uint32_t t = 0u; t < B; t++) {
        if (top2_b1[t].best_id != top2_b4[t].best_id
            || top2_b1[t].best_bits != top2_b4[t].best_bits
            || top2_b1[t].second_id != top2_b4[t].second_id
            || top2_b1[t].second_bits != top2_b4[t].second_bits
            || top2_b1[t].flags != top2_b4[t].flags) {
            fprintf(stderr, "M29 top2 mismatch at t=%u: b1=(%u,0x%08x,%u,0x%08x) b4=(%u,0x%08x,%u,0x%08x)\n",
                    t, top2_b1[t].best_id, top2_b1[t].best_bits, top2_b1[t].second_id, top2_b1[t].second_bits,
                    top2_b4[t].best_id, top2_b4[t].best_bits, top2_b4[t].second_id, top2_b4[t].second_bits);
            return 47;
        }
        // Cross-check DSP top-1 value against scalar dequantized Q4 lm_head reference
        ref_q4_gemv(lm_buf, (const uint16_t *)(lm_buf + lm_sc_off), vocab, hs, 1u, norm_m29_b1 + (size_t)t * hs, lm_logits);
        float best_val = 0.0f;
        memcpy(&best_val, &top2_b1[t].best_bits, 4u);
        float ref_val = lm_logits[top2_b1[t].best_id];
        if (fabsf(best_val - ref_val) > 0.25f) {
            fprintf(stderr, "M29 lm_head oracle mismatch at t=%u id=%u dsp=%g ref=%g\n",
                    t, top2_b1[t].best_id, best_val, ref_val);
            return 48;
        }
    }
    free(lm_logits);

    free(h_in); free(aux); free(norm_m7); free(tmp_h); free(tmp_h2);
    free(norm_m29_b1); free(norm_m29_b4); free(st_m7);
    xfree_low32(st_b1, total_st); xfree_low32(st_b4, total_st);
    xfree_low32(lm_buf, lm_bytes); xfree_low32(meta, meta_bytes);
    xfree_low32(S0.slab, S0.slab_bytes); xfree_low32(S1.slab, S1.slab_bytes);

    printf("METHOD29_RESTORE PASS: Method 18 empty restore OK + Method 29 2-slab pure-GQA B=1/B=4 + striped lm_head top2 0-bit exact\n");
    return 0;
}

// ============================================================================
// Suite 6: Existing Qwen3.5 hybrid parity (DeltaNet + FullAttn hd=256 + Method 18 snapshot restore)
// ============================================================================
static int test_qwen35_hybrid_parity(void) {
    rng_t r = { 0x6006ULL };
    const uint32_t hs = 512u, inter = 1024u, n_heads = 4u, n_kv = 2u, hd = 256u, rot = 64u, kv_cap = 32u;
    const uint32_t ssm_kh = 2u, ssm_vh = 4u, ssm_dk = 128u, ssm_inner = 512u;
    const uint32_t flags = QWEN35_SLAB_FLAG_QK_NORM | QWEN35_SLAB_FLAG_GATED_ATTN;

    synth_slab_t S = build_synth_slab(
        2u, 2u, hs, inter, n_heads, n_kv, hd, rot,
        ssm_kh, ssm_vh, ssm_dk, ssm_inner, kv_cap, 1e-6f, 1.0f / 16.0f, flags,
        0u, 0u, 0u, 0x6100ULL
    );

    const uint32_t B = 4u;
    float *h_in = (float *)xalloc_aligned(128u, (size_t)B * hs * 4u);
    float *aux  = (float *)xalloc_aligned(128u, (size_t)B * 128u * 4u);
    for (uint32_t t = 0u; t < B; t++) {
        for (uint32_t c = 0u; c < hs; c++) h_in[(size_t)t * hs + c] = rng_f32(&r, 0.7f);
        ref_fill_rope_aux(aux + (size_t)t * 128u, rot, 10000000.0f, t);
    }

    // Sequential Method 7 (capture state after token 1 = 2 tokens for Method 18 restore check!)
    float *h_seq = (float *)xalloc_aligned(128u, (size_t)B * hs * 4u);
    float *h_ref = (float *)xalloc_aligned(128u, (size_t)B * hs * 4u);
    uint8_t *st_seq   = (uint8_t *)xalloc_aligned(4096u, S.state_bytes);
    uint8_t *st_ref   = (uint8_t *)xalloc_aligned(4096u, S.state_bytes);
    uint8_t *st_after2 = (uint8_t *)xalloc_aligned(4096u, S.state_bytes);
    for (uint32_t t = 0u; t < B; t++) {
        qwen35_slab_desc_t d = S.desc; d.pos = t;
        int rc = invoke_m7(S.slab, S.slab_bytes, &d, aux + (size_t)t * 128u,
                           h_in + (size_t)t * hs, h_seq + (size_t)t * hs, st_seq, S.state_bytes);
        if (rc != 0) { fprintf(stderr, "Hybrid M7 rc=%d\n", rc); return 50; }
        if (t == 1u) memcpy(st_after2, st_seq, S.state_bytes);

        memcpy(h_ref + (size_t)t * hs, h_in + (size_t)t * hs, hs * sizeof(float));
        ref_run_qwen35_slab_b1(S.slab, &d, t, aux + (size_t)t * 128u, h_ref + (size_t)t * hs, st_ref);
    }
    float ma, rl2, cs;
    vec_metrics(h_ref, h_seq, B * hs, &ma, &rl2, &cs);
    if (cs < 0.9990f || rl2 > 4e-2f) {
        fprintf(stderr, "HYBRID ORACLE FAIL cos=%.6f rel_l2=%g max_abs=%g\n", cs, rl2, ma);
        return 51;
    }

    // Method 12 B=4 with MAP_32BIT state + snap buffer -> 0-BIT EXACT vs Method 7 + Method 18 restore check!
    size_t snap_bytes = align_up_sz(3u * S.snap_stride, 4096u);
    uint8_t *st_bat = (uint8_t *)xalloc_low32(S.state_bytes);
    uint8_t *snap   = (uint8_t *)xalloc_low32(snap_bytes);
    float *h_bat    = (float *)xalloc_aligned(128u, (size_t)B * hs * 4u);
    {
        qwen35_slab_desc_t d = S.desc;
        d.pos = 0u;
        d.state_dsp_va = (uint32_t)(uintptr_t)st_bat;
        d.snap_dsp_va = (uint32_t)(uintptr_t)snap;
        d.snap_step_stride = (uint32_t)S.snap_stride;
        int rc = invoke_m12(S.slab, S.slab_bytes, &d, aux, B, h_in, h_bat, st_bat, S.state_bytes);
        if (rc != 0) { fprintf(stderr, "Hybrid M12 B=4 rc=%d\n", rc); return 52; }
        if (check_bit_exact_f32(h_seq, h_bat, B * hs, "hybrid B=4 vs seq") != 0) return 53;
        if (check_bit_exact_bytes(st_seq, st_bat, S.state_bytes, "hybrid B=4 state") != 0) return 54;
    }

    // Method 18 restore snapshot slot 1 (keep_tokens = 2) -> DeltaNet state must match st_after2 byte-for-byte!
    {
        qwen35_restore_desc_t rdesc = S.restore_desc;
        rdesc.state_dsp_va = (uint32_t)(uintptr_t)st_bat;
        rdesc.snap_slot_dsp_va = (uint32_t)((uintptr_t)snap + 1u * S.snap_stride);
        uint64_t stats[2] = { 0 };
        remote_arg pra[2];
        pra[0].buf.pv = &rdesc; pra[0].buf.nLen = sizeof(rdesc);
        pra[1].buf.pv = stats;  pra[1].buf.nLen = sizeof(stats);
        int rc = aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(18, 1, 1), pra);
        if (rc != 0) { fprintf(stderr, "Hybrid Method 18 restore rc=%d\n", rc); return 55; }
        const qwen35_layer_desc_t *L0 = &S.desc.layers[0];
        size_t conv_bytes = (size_t)3u * (2u * ssm_kh * ssm_dk + ssm_inner) * 4u;
        size_t s_bytes = (size_t)ssm_vh * ssm_dk * (ssm_inner / ssm_vh) * 4u;
        if (check_bit_exact_bytes(st_after2 + L0->state_conv_off, st_bat + L0->state_conv_off, conv_bytes, "M18 conv restore") != 0) return 56;
        if (check_bit_exact_bytes(st_after2 + L0->state_s_off, st_bat + L0->state_s_off, s_bytes, "M18 S restore") != 0) return 57;
    }

    free(h_in); free(aux); free(h_seq); free(h_ref); free(st_seq); free(st_ref);
    free(st_after2); free(h_bat); free(S.slab);
    xfree_low32(st_bat, S.state_bytes); xfree_low32(snap, snap_bytes);

    printf("QWEN35_HYBRID_PARITY PASS: DeltaNet + FullAttn (hd=256, qk_norm=1, gated=1) oracle + B=4 0-bit exact + Method 18 restore byte-exact\n");
    return 0;
}

int main(int argc, char **argv) {
    dsp_init_host();
    int rc = 0;
    const char *mode = (argc >= 2) ? argv[1] : "--all";
    if (strcmp(mode, "--all") == 0) {
        if ((rc = test_rope_gate()) != 0) goto out;
        if ((rc = test_attn_kernels()) != 0) goto out;
        if ((rc = test_full_slab_flags()) != 0) goto out;
        if ((rc = test_target_shapes_and_striped()) != 0) goto out;
        if ((rc = test_method29_and_restore()) != 0) goto out;
        if ((rc = test_qwen35_hybrid_parity()) != 0) goto out;
    } else if (strcmp(mode, "--test-rope-gate") == 0) {
        rc = test_rope_gate();
    } else if (strcmp(mode, "--test-attn-kernels") == 0) {
        rc = test_attn_kernels();
    } else if (strcmp(mode, "--test-full-slab-flags") == 0) {
        rc = test_full_slab_flags();
    } else if (strcmp(mode, "--test-target-shapes") == 0) {
        rc = test_target_shapes_and_striped();
    } else if (strcmp(mode, "--test-method29-restore") == 0) {
        rc = test_method29_and_restore();
    } else if (strcmp(mode, "--test-hybrid-parity") == 0) {
        rc = test_qwen35_hybrid_parity();
    } else {
        fprintf(stderr, "Unknown mode: %s\n", mode);
        rc = 2;
    }
out:
    dsp_shutdown_host();
    return rc;
}
