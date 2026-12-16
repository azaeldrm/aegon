// Zero-SDK bare-metal Hexagon v75 4-HVX + 8 MB VTCM inference engine for `aegon`.
// Compiled exclusively with upstream Apache-2.0 LLVM/Clang + ld.lld.

#include <stdint.h>
#include <stddef.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

// FastRPC 32-bit DSP-side ABI
typedef struct {
    void *pv;
    uint32_t nLen;
} remote_buf;

typedef union {
    remote_buf buf;
    uint32_t h;
    uint64_t h64;
} remote_arg;

#define REMOTE_SCALARS_METHOD(sc)   (((sc) >> 24) & 0x1fu)
#define REMOTE_SCALARS_INBUFS(sc)   (((sc) >> 16) & 0xffu)
#define REMOTE_SCALARS_OUTBUFS(sc)  (((sc) >> 8)  & 0xffu)

// Weak runtime symbols from fastrpc_shell_unsigned_3 / QURT
__attribute__((weak)) extern int qurt_hvx_lock(int mode);
__attribute__((weak)) extern int qurt_hvx_unlock(void);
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

static inline float dsp_sqrtf(float x) {
    if (sqrtf) return sqrtf(x);
    if (x <= 0.0f) return 0.0f;
    union { float f; uint32_t u; } v = { x };
    v.u = 0x5f3759dfu - (v.u >> 1);
    float r = v.f;
    r = r * (1.5f - 0.5f * x * r * r);
    r = r * (1.5f - 0.5f * x * r * r);
    r = r * (1.5f - 0.5f * x * r * r);
    return x * r;
}

static inline float dsp_expf(float x) {
    if (expf) return expf(x);
    if (x < -88.0f) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    float k = x * 1.4426950408889634f;
    int ki = (int)(k >= 0.0f ? (k + 0.5f) : (k - 0.5f));
    float r = x - (float)ki * 0.6931471805599453f;
    float poly = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.04166667f + r * 0.00833333f))));
    union { float f; uint32_t u; } scale;
    scale.u = (uint32_t)(ki + 127) << 23;
    return poly * scale.f;
}

static inline float dsp_logf(float x) {
    if (logf) return logf(x);
    if (x <= 0.0f) return -88.0f;
    union { float f; uint32_t u; } v = { x };
    int e = (int)((v.u >> 23) & 0xffu) - 127;
    v.u = (v.u & 0x7fffffu) | (127u << 23);
    float m = v.f;
    if (m > 1.41421356f) { m *= 0.5f; e += 1; }
    float t = (m - 1.0f) / (m + 1.0f);
    float t2 = t * t;
    float p = 2.0f * t * (1.0f + t2 * (0.33333333f + t2 * (0.2f + t2 * 0.14285714f)));
    return (float)e * 0.69314718f + p;
}

static inline float dsp_sigmoid(float x) {
    if (x >= 16.0f) return 1.0f;
    if (x <= -16.0f) return 0.0f;
    return 1.0f / (1.0f + dsp_expf(-x));
}

static inline float dsp_expf_fast(float x) {
    if (x < -88.0f) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    float k = x * 1.4426950408889634f;
    int ki = (int)(k >= 0.0f ? (k + 0.5f) : (k - 0.5f));
    float r = x - (float)ki * 0.6931471805599453f;
    float poly = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.04166667f + r * 0.00833333f))));
    union { float f; uint32_t u; } scale;
    scale.u = (uint32_t)(ki + 127) << 23;
    return poly * scale.f;
}

static inline float dsp_sigmoid_fast(float x) {
    if (x >= 16.0f) return 1.0f;
    if (x <= -16.0f) return 0.0f;
    return 1.0f / (1.0f + dsp_expf_fast(-x));
}

static inline float dsp_silu_fast(float x) {
    return x * dsp_sigmoid_fast(x);
}

static inline float dsp_silu(float x) {
    return x * dsp_sigmoid(x);
}

static inline float dsp_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return dsp_expf(x);
    return dsp_logf(1.0f + dsp_expf(x));
}

static inline float dsp_tanhf_fast(float x) {
    if (x >= 4.97f) return 1.0f;
    if (x <= -4.97f) return -1.0f;
    float x2 = x * x;
    float num = x * (135135.0f + x2 * (17325.0f + x2 * (378.0f + x2)));
    float den = 135135.0f + x2 * (62370.0f + x2 * (3150.0f + x2 * 28.0f));
    return num / den;
}

static inline float dsp_gelu_tanh(float x) {
    float inner = 0.79788456f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + dsp_tanhf_fast(inner));
}

static void dsp_rmsnorm(const float *x, const float *w, uint32_t n, float eps, float *out) {
    float ss = 0.0f;
    for (uint32_t i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / dsp_sqrtf(ss / (float)n + eps);
    if (w) {
        for (uint32_t i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
    } else {
        for (uint32_t i = 0; i < n; i++) out[i] = x[i] * inv;
    }
}

static void dsp_rope_head(float *vec, uint32_t hd, const float *cos_t, const float *sin_t) {
    uint32_t half = hd >> 1;
    for (uint32_t i = 0; i < half; i++) {
        float x0 = vec[i];
        float x1 = vec[i + half];
        float c = cos_t[i];
        float s = sin_t[i];
        vec[i] = x0 * c - x1 * s;
        vec[i + half] = x1 * c + x0 * s;
    }
}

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

static inline void l2fetch_1d(const void *addr, uint32_t bytes) {
    uint32_t h = bytes >> 7;
    if (h == 0) h = 1;
    if (h > 255) h = 255;
    uint32_t cfg = (128u << 16) | (128u << 8) | h;
    __asm__ volatile("l2fetch(%0, %1)" : : "r"(addr), "r"(cfg));
}

static inline uint16_t f32_to_f16_bits(float x) {
    union { float f; uint32_t u; } v = { x };
    uint32_t bits = v.u;
    uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    int exp = (int)((bits >> 23) & 0xffu);
    uint32_t mant = bits & 0x7fffffu;
    if (exp == 0xff) return (uint16_t)(sign | 0x7c00u | (mant ? 0x0200u : 0u));
    int e = exp - 127 + 15;
    if (e >= 31) return (uint16_t)(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return sign;
        uint32_t m = (mant | 0x800000u) >> (14 - e);
        return (uint16_t)(sign | (uint16_t)m);
    }
    uint32_t round = mant + 0x1000u;
    if (round >= 0x800000u) {
        int e2 = e + 1;
        if (e2 >= 31) return (uint16_t)(sign | 0x7c00u);
        return (uint16_t)(sign | ((uint16_t)e2 << 10));
    }
    return (uint16_t)(sign | ((uint16_t)e << 10) | (uint16_t)(round >> 13));
}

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

// ============================================================================
// Persistent 4-HVX Thread Pool + 8 MB VTCM Layout
// ============================================================================
#define MAX_WORKERS 4
#define JOB_KIND_GEMV         0u
#define JOB_KIND_ATTN         1u
#define JOB_KIND_GEGLU_QUANT  2u
#define JOB_KIND_QUANT        3u
#define JOB_KIND_SWIGLU_QUANT 4u
#define JOB_KIND_CONV_SILU    5u
#define JOB_KIND_DELTANET     6u
#define JOB_KIND_Q2K_EXPERTS  7u
#define JOB_KIND_Q4_GEMM_B    8u
#define JOB_KIND_Q2_G32_GEMV  9u
#define JOB_KIND_QUANT_B      10u
#define JOB_KIND_SWIGLU_QB    11u
#define JOB_KIND_CONV_SILU_B  12u
#define JOB_KIND_DELTANET_B   13u

typedef struct {
    const uint8_t *qs_all;
    const uint16_t *sc_all;
    uint32_t rows;
    uint32_t cols;
    float *out;
    uint32_t row_stride;
} gemv_job_t;

typedef struct {
    const float *q_buf;
    const float *kv_k_base;
    const float *kv_v_base;
    const float *gate_buf;   // optional (NULL for Gemma 4; sigmoid output gate for Qwen3.5)
    float *attn_out;
    float *scores_base;      // 4 * 64KB per-thread scores scratch
    float attn_scale;        // 1.0 for Gemma 4; 1/sqrt(hd) for Qwen3.5
    uint32_t n_heads;
    uint32_t n_kv;
    uint32_t hd;
    uint32_t kv_stride;
    uint32_t kv_capacity;
    uint32_t is_sliding;
    uint32_t start_pos;
    uint32_t seq_len;
} attn_job_t;

typedef struct {
    const float *src0;       // gate_buf (or x for JOB_KIND_QUANT / QUANT_B)
    const float *src1;       // up_buf (for JOB_KIND_GEGLU_QUANT / SWIGLU_QUANT / SWIGLU_QB)
    uint32_t cols;
    uint32_t batch;          // for batched quant jobs (1..MAX_PREFILL_B)
} quant_job_t;

typedef struct {
    const float *qkv_in;
    const float *conv_w;     // [qkv_dim * 4]
    float *conv_hist;        // [3 * qkv_dim]
    float *conv_out;         // [qkv_dim] (or in-place qkv_b[batch * qkv_dim] for CONV_SILU_B)
    uint32_t qkv_dim;
    uint32_t batch;          // for batched Conv1D+SiLU
} conv_job_t;

typedef struct {
    const float *q_all;
    const float *k_all;
    const float *v_all;
    const float *z_all;
    const float *alpha;
    const float *beta_raw;
    const float *ssm_a;
    const float *ssm_dt_bias;
    const float *ssm_norm;
    float *s_state;          // [n_v_heads * d_k * d_v] (128B aligned)
    float *y_out;            // [n_v_heads * d_v] (or [batch * z_stride] for DELTANET_B)
    uint32_t n_k_heads;
    uint32_t n_v_heads;
    uint32_t d_k;
    uint32_t d_v;
    float eps;
    uint32_t use_sigmoid_gate;
    uint32_t batch;
    uint32_t qkv_stride;
    uint32_t z_stride;
    uint32_t ab_stride;
} deltanet_job_t;

typedef struct {
    uint32_t top_k;
    uint32_t hs;
    uint32_t inter;
    uint32_t gate_bytes;
    uint32_t up_bytes;
    uint32_t gate_is_q4k;
    uint32_t up_is_q4k;
    uint32_t down_is_q4k;
    uint32_t exp_dsp_va[16];
    float    top_w[16];
    float   *thr_out[4];     // 4 * 2048 f32 per-thread accumulated expert outputs
} q2k_experts_job_t;

typedef struct {
    const uint8_t *qs_all;
    const uint16_t *sc_all;
    uint32_t rows;
    uint32_t cols;
    uint32_t batch;          // 1..4 tokens processed in parallel per weight-row stream!
    float *out;              // [batch * rows]
} q4_gemm_batch_job_t;

typedef struct {
    const uint8_t *qs_all;
    const uint16_t *sc_all;
    uint32_t rows;
    uint32_t cols;
    float *out;
} q2_g32_job_t;

typedef struct {
    void *vtcm_base;
    uint32_t vtcm_bytes;
    int initialized;

    // VTCM-resident arrays (318 GB/s SRAM, all 128-byte aligned):
    float *f16_lut;          // 256 KB (fallback for small tail)
    int8_t *x_lo;            // 16 KB (lower 16 bytes of each 32-el group)
    int8_t *x_hi;            // 16 KB (upper 16 bytes of each 32-el group)
    uint16_t *x_sc_hf;       // 2 KB (f16 activation scales, padded to multiple of 64)
    float *x_sc_f32;         // 4 KB (f32 activation scales)
    int32_t *x_sum_x8;       // 4 KB (8 * sum(x_q) per 32-el group, padded to multiple of 64)
    float *thr_out_v[4];     // 4 * 128B per-thread HVX reduction scratch in VTCM

    uint32_t n_threads;
    uint32_t worker_tids[MAX_WORKERS];
    volatile uint32_t job_epoch;
    volatile uint32_t stop_flag;
    volatile uint32_t done_count;
    uint32_t job_kind;
    gemv_job_t job;
    attn_job_t attn_job;
    quant_job_t quant_job;
    conv_job_t conv_job;
    deltanet_job_t dn_job;
    q2k_experts_job_t q2k_job;
    q4_gemm_batch_job_t gemm_b_job;
    q2_g32_job_t q2g_job;
} dsp_ctx_t;

static dsp_ctx_t g_ctx;
// 8-token batched prefill activation buffers in L1D/L2 BSS (supports up to cols=10240 x 8 tokens!):
#define MAX_PREFILL_B 8u
static int8_t   g_xb_lo[MAX_PREFILL_B][5120] __attribute__((aligned(128)));
static int8_t   g_xb_hi[MAX_PREFILL_B][5120] __attribute__((aligned(128)));
static uint16_t g_xb_sc[MAX_PREFILL_B][384]  __attribute__((aligned(128)));
static int32_t  g_xb_sum[MAX_PREFILL_B][384] __attribute__((aligned(128)));
// 2 MB L2-cached batched prefill activation scratchpad (h, norm, qkv, z, attn, o, mlp_gate, mlp_up x 8 tokens)
static uint8_t  g_prefill_l2[2048u * 1024u] __attribute__((aligned(128)));
// Q2_G32 quarter-packed activation buffers (cols up to 8192 -> 4 quarters x 2048 B):
static int8_t   g_x_q2g[4][2048] __attribute__((aligned(128)));
static float    g_x_q2g_sc[256]  __attribute__((aligned(128)));
static float    g_x_q2g_sum[256] __attribute__((aligned(128)));
// 768 KB L1D+L2-cached activation scratchpad for scalar+HVX ops (avoids scalar->VTCM uncached stalls!).
static uint8_t g_l2_scratch[768u * 1024u] __attribute__((aligned(128)));
// Persistent Qwen4 L2 state kept hot on Hexagon across fused Method 8 / Method 9 calls:
static float   g_q4_h_streams[8192] __attribute__((aligned(128)));
static float   g_q4_mixed_in[2048]  __attribute__((aligned(128)));
static float   g_q4_shexp_out[2048] __attribute__((aligned(128)));
static float   g_q4_ffn_inj[4];
static float   g_q4_thr_moe[4][2048] __attribute__((aligned(128)));
// Pre-quantized Q2_K & Q4_K activation buffers for mixed_in (cols=2048 -> 4 Q2K pairs / 8 Q4K sbs):
static HVX_Vector g_q2k_x_vec[16]    __attribute__((aligned(128)));
static HVX_Vector g_q2k_x_sc[4]      __attribute__((aligned(128)));
static HVX_Vector g_q2k_x_msum[4]    __attribute__((aligned(128)));
static HVX_Vector g_q4k_x_lo[8]      __attribute__((aligned(128)));
static HVX_Vector g_q4k_x_hi[8]      __attribute__((aligned(128)));
static float      g_q4k_x_sc[64]     __attribute__((aligned(128)));
static float      g_q4k_x_msum[64]   __attribute__((aligned(128)));
static int8_t  g_x_lo_l2[16u * 1024u] __attribute__((aligned(128)));
static int8_t  g_x_hi_l2[16u * 1024u] __attribute__((aligned(128)));
static uint16_t g_x_sc_hf_l2[2u * 1024u] __attribute__((aligned(128)));
static float   g_x_sc_f32_l2[2u * 1024u] __attribute__((aligned(128)));
static int32_t g_x_sum_l2[2u * 1024u] __attribute__((aligned(128)));

// Quantize one 32-element group into VTCM x_lo/x_hi/x_sc_hf/x_sc_f32/x_sum_x8.
static inline void quantize_group32_to_vtcm(uint32_t g, const float *blk) {
    float amax = 0.0f;
    for (uint32_t j = 0; j < 32; j++) {
        float v = blk[j];
        if (v < 0.0f) v = -v;
        if (v > amax) amax = v;
    }
    float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
    g_ctx.x_sc_f32[g] = scale;
    g_ctx.x_sc_hf[g] = f32_to_f16_bits(scale);

    int8_t *dst_lo = g_ctx.x_lo + (g << 4);
    int8_t *dst_hi = g_ctx.x_hi + (g << 4);
    int32_t s = 0;
    for (uint32_t j = 0; j < 16; j++) {
        float v0 = blk[j] * inv;
        int32_t q0 = (int32_t)(v0 >= 0.0f ? (v0 + 0.5f) : (v0 - 0.5f));
        if (q0 > 127) q0 = 127;
        if (q0 < -127) q0 = -127;
        dst_lo[j] = (int8_t)q0;
        s += q0;

        float v1 = blk[j + 16] * inv;
        int32_t q1 = (int32_t)(v1 >= 0.0f ? (v1 + 0.5f) : (v1 - 0.5f));
        if (q1 > 127) q1 = 127;
        if (q1 < -127) q1 = -127;
        dst_hi[j] = (int8_t)q1;
        s += q1;
    }
    g_ctx.x_sum_x8[g] = s << 3;
}

static void quantize_act_to_vtcm(const float *x, uint32_t cols) {
    uint32_t n_groups = cols >> 5;
    for (uint32_t g = 0; g < n_groups; g++) {
        quantize_group32_to_vtcm(g, x + (g << 5));
    }
    uint32_t pad_end = (n_groups + 63u) & ~63u;
    for (uint32_t g = n_groups; g < pad_end; g++) {
        g_ctx.x_sc_f32[g] = 0.0f;
        g_ctx.x_sc_hf[g] = 0;
        g_ctx.x_sum_x8[g] = 0;
    }
}

static void run_quant_slice(uint32_t tid) {
    const quant_job_t *qj = &g_ctx.quant_job;
    uint32_t n_groups = qj->cols >> 5;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (n_groups + nt - 1u) / nt;
    uint32_t g0 = tid * chunk;
    uint32_t g1 = g0 + chunk;
    if (g1 > n_groups) g1 = n_groups;
    for (uint32_t g = g0; g < g1; g++) {
        quantize_group32_to_vtcm(g, qj->src0 + (g << 5));
    }
    if (tid == 0) {
        uint32_t pad_end = (n_groups + 63u) & ~63u;
        for (uint32_t g = n_groups; g < pad_end; g++) {
            g_ctx.x_sc_f32[g] = 0.0f;
            g_ctx.x_sc_hf[g] = 0;
            g_ctx.x_sum_x8[g] = 0;
        }
    }
}

// Fused 4-thread GeGLU + Q8_G32 VTCM quantization: computes gelu_tanh(gate)*up and quantizes in one pass!
static void run_geglu_quant_slice(uint32_t tid) {
    const quant_job_t *qj = &g_ctx.quant_job;
    uint32_t n_groups = qj->cols >> 5;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (n_groups + nt - 1u) / nt;
    uint32_t g0 = tid * chunk;
    uint32_t g1 = g0 + chunk;
    if (g1 > n_groups) g1 = n_groups;
    float tmp[32];
    for (uint32_t g = g0; g < g1; g++) {
        const float *gp = qj->src0 + (g << 5);
        const float *up = qj->src1 + (g << 5);
        for (uint32_t j = 0; j < 32; j++) {
            tmp[j] = dsp_gelu_tanh(gp[j]) * up[j];
        }
        quantize_group32_to_vtcm(g, tmp);
    }
    if (tid == 0) {
        uint32_t pad_end = (n_groups + 63u) & ~63u;
        for (uint32_t g = n_groups; g < pad_end; g++) {
            g_ctx.x_sc_f32[g] = 0.0f;
            g_ctx.x_sc_hf[g] = 0;
            g_ctx.x_sum_x8[g] = 0;
        }
    }
}

// Fused 4-thread SwiGLU + Q8_G32 quantization: silu(gate)*up -> Q8_G32 in one pass!
static void run_swiglu_quant_slice(uint32_t tid) {
    const quant_job_t *qj = &g_ctx.quant_job;
    uint32_t n_groups = qj->cols >> 5;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (n_groups + nt - 1u) / nt;
    uint32_t g0 = tid * chunk;
    uint32_t g1 = g0 + chunk;
    if (g1 > n_groups) g1 = n_groups;
    float tmp[32];
    for (uint32_t g = g0; g < g1; g++) {
        const float *gp = qj->src0 + (g << 5);
        const float *up = qj->src1 + (g << 5);
        for (uint32_t j = 0; j < 32; j++) {
            tmp[j] = dsp_silu(gp[j]) * up[j];
        }
        quantize_group32_to_vtcm(g, tmp);
    }
    if (tid == 0) {
        uint32_t pad_end = (n_groups + 63u) & ~63u;
        for (uint32_t g = n_groups; g < pad_end; g++) {
            g_ctx.x_sc_f32[g] = 0.0f;
            g_ctx.x_sc_hf[g] = 0;
            g_ctx.x_sum_x8[g] = 0;
        }
    }
}

// 4-thread causal depthwise Conv1D (kernel=4) + SiLU + history shift (single token)
static void run_conv_silu_slice(uint32_t tid) {
    const conv_job_t *cj = &g_ctx.conv_job;
    uint32_t dim = cj->qkv_dim;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (dim + nt - 1u) / nt;
    uint32_t c0 = tid * chunk;
    uint32_t c1 = c0 + chunk;
    if (c0 >= dim) return;
    if (c1 > dim) c1 = dim;

    const float *x = cj->qkv_in;
    const float *w = cj->conv_w;
    float *h0 = cj->conv_hist;
    float *h1 = cj->conv_hist + dim;
    float *h2 = cj->conv_hist + 2u * dim;
    float *out = cj->conv_out;

    for (uint32_t c = c0; c < c1; c++) {
        const float *wc = w + (c << 2);
        float a0 = h0[c];
        float a1 = h1[c];
        float a2 = h2[c];
        float a3 = x[c];
        float s = wc[0] * a0 + wc[1] * a1 + wc[2] * a2 + wc[3] * a3;
        out[c] = dsp_silu(s);
        h0[c] = a1;
        h1[c] = a2;
        h2[c] = a3;
    }
}

// 4-thread batched in-place causal Conv1D (kernel=4) + SiLU across B tokens (conv_hist stays in registers!)
static void run_conv_silu_batch_slice(uint32_t tid) {
    const conv_job_t *cj = &g_ctx.conv_job;
    uint32_t dim = cj->qkv_dim;
    uint32_t batch = cj->batch;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (dim + nt - 1u) / nt;
    uint32_t c0 = tid * chunk;
    uint32_t c1 = c0 + chunk;
    if (c0 >= dim) return;
    if (c1 > dim) c1 = dim;

    const float *w = cj->conv_w;
    float *h0 = cj->conv_hist;
    float *h1 = cj->conv_hist + dim;
    float *h2 = cj->conv_hist + 2u * dim;
    float *qkv_b = cj->conv_out;

    for (uint32_t c = c0; c < c1; c++) {
        const float *wc = w + (c << 2);
        float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
        float a0 = h0[c];
        float a1 = h1[c];
        float a2 = h2[c];
        for (uint32_t t = 0; t < batch; t++) {
            float a3 = qkv_b[(size_t)t * dim + c];
            float s = w0 * a0 + w1 * a1 + w2 * a2 + w3 * a3;
            qkv_b[(size_t)t * dim + c] = dsp_silu_fast(s);
            a0 = a1;
            a1 = a2;
            a2 = a3;
        }
        h0[c] = a0;
        h1[c] = a1;
        h2[c] = a2;
    }
}

// 4-thread batched Q8_G32 quantization for up to MAX_PREFILL_B tokens into g_xb_{lo,hi,sc,sum}
static void run_quant_batch_slice(uint32_t tid) {
    const quant_job_t *qj = &g_ctx.quant_job;
    uint32_t cols = qj->cols;
    uint32_t batch = qj->batch;
    uint32_t n_groups = cols >> 5;
    uint32_t total = batch * n_groups;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (total + nt - 1u) / nt;
    uint32_t idx0 = tid * chunk;
    uint32_t idx1 = idx0 + chunk;
    if (idx1 > total) idx1 = total;

    uint32_t t = (n_groups > 0u) ? (idx0 / n_groups) : 0u;
    uint32_t g = (n_groups > 0u) ? (idx0 - t * n_groups) : 0u;
    for (uint32_t idx = idx0; idx < idx1; idx++) {
        const float *blk = qj->src0 + (size_t)t * cols + (g << 5);
        float amax = 0.0f;
        for (uint32_t i = 0; i < 32; i++) {
            float v = blk[i];
            if (v < 0.0f) v = -v;
            if (v > amax) amax = v;
        }
        float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
        float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
        g_xb_sc[t][g] = f32_to_f16_bits(scale);
        int8_t *dl = g_xb_lo[t] + (g << 4);
        int8_t *dh = g_xb_hi[t] + (g << 4);
        int32_t s = 0;
        for (uint32_t i = 0; i < 16; i++) {
            float v0 = blk[i] * inv;
            int32_t q0 = (int32_t)(v0 >= 0.0f ? (v0 + 0.5f) : (v0 - 0.5f));
            if (q0 > 127) q0 = 127;
            if (q0 < -127) q0 = -127;
            dl[i] = (int8_t)q0;
            s += q0;
            float v1 = blk[i + 16] * inv;
            int32_t q1 = (int32_t)(v1 >= 0.0f ? (v1 + 0.5f) : (v1 - 0.5f));
            if (q1 > 127) q1 = 127;
            if (q1 < -127) q1 = -127;
            dh[i] = (int8_t)q1;
            s += q1;
        }
        g_xb_sum[t][g] = s << 3;
        if (++g == n_groups) { g = 0; t++; }
    }
    if (tid == 0) {
        uint32_t pad_groups = (n_groups + 63u) & ~63u;
        for (uint32_t bt = 0; bt < batch; bt++) {
            for (uint32_t pg = n_groups; pg < pad_groups; pg++) {
                g_xb_sc[bt][pg] = 0;
                g_xb_sum[bt][pg] = 0;
            }
        }
    }
}

// 4-thread batched fused SwiGLU + Q8_G32 quantization for up to MAX_PREFILL_B tokens!
static void run_swiglu_quant_batch_slice(uint32_t tid) {
    const quant_job_t *qj = &g_ctx.quant_job;
    uint32_t cols = qj->cols;
    uint32_t batch = qj->batch;
    uint32_t n_groups = cols >> 5;
    uint32_t total = batch * n_groups;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (total + nt - 1u) / nt;
    uint32_t idx0 = tid * chunk;
    uint32_t idx1 = idx0 + chunk;
    if (idx1 > total) idx1 = total;

    float tmp[32];
    uint32_t t = (n_groups > 0u) ? (idx0 / n_groups) : 0u;
    uint32_t g = (n_groups > 0u) ? (idx0 - t * n_groups) : 0u;
    for (uint32_t idx = idx0; idx < idx1; idx++) {
        const float *gb = qj->src0 + (size_t)t * cols + (g << 5);
        const float *ub = qj->src1 + (size_t)t * cols + (g << 5);
        float amax = 0.0f;
        for (uint32_t i = 0; i < 32; i++) {
            float v = dsp_silu_fast(gb[i]) * ub[i];
            tmp[i] = v;
            float av = v < 0.0f ? -v : v;
            if (av > amax) amax = av;
        }
        float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
        float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
        g_xb_sc[t][g] = f32_to_f16_bits(scale);
        int8_t *dl = g_xb_lo[t] + (g << 4);
        int8_t *dh = g_xb_hi[t] + (g << 4);
        int32_t s = 0;
        for (uint32_t i = 0; i < 16; i++) {
            float v0 = tmp[i] * inv;
            int32_t q0 = (int32_t)(v0 >= 0.0f ? (v0 + 0.5f) : (v0 - 0.5f));
            if (q0 > 127) q0 = 127;
            if (q0 < -127) q0 = -127;
            dl[i] = (int8_t)q0;
            s += q0;
            float v1 = tmp[i + 16] * inv;
            int32_t q1 = (int32_t)(v1 >= 0.0f ? (v1 + 0.5f) : (v1 - 0.5f));
            if (q1 > 127) q1 = 127;
            if (q1 < -127) q1 = -127;
            dh[i] = (int8_t)q1;
            s += q1;
        }
        g_xb_sum[t][g] = s << 3;
        if (++g == n_groups) { g = 0; t++; }
    }
    if (tid == 0) {
        uint32_t pad_groups = (n_groups + 63u) & ~63u;
        for (uint32_t bt = 0; bt < batch; bt++) {
            for (uint32_t pg = n_groups; pg < pad_groups; pg++) {
                g_xb_sc[bt][pg] = 0;
                g_xb_sum[bt][pg] = 0;
            }
        }
    }
}

static inline HVX_Vector hvx_q4_dot8_unpacked(HVX_Vector v_lo, HVX_Vector v_hi, HVX_Vector x_lo, HVX_Vector x_hi) {
    HVX_Vector d = Q6_Vw_vrmpy_VubVb(v_lo, x_lo);
    d = Q6_Vw_vrmpyacc_VwVubVb(d, v_hi, x_hi);
    d = Q6_Vw_vadd_VwVw(d, Q6_V_vror_VR(d, 4));
    d = Q6_Vw_vadd_VwVw(d, Q6_V_vror_VR(d, 8));
    return d;
}

// Compute 8 group dot products (lanes 0, 4, 8, ..., 28) from one 128B packed Q4_G32 vector
static inline HVX_Vector hvx_q4_dot8(HVX_Vector packed, HVX_Vector x_lo, HVX_Vector x_hi, HVX_Vector v_0f, HVX_Vector v_4) {
    HVX_Vector v_lo = Q6_V_vand_VV(packed, v_0f);
    HVX_Vector v_hi = Q6_V_vand_VV(Q6_Vh_vlsr_VhVh(packed, v_4), v_0f);
    return hvx_q4_dot8_unpacked(v_lo, v_hi, x_lo, x_hi);
}

// Pack 32 group sums from 4 reduced vectors (lanes 0,4,...,28 of d0..d3) into ONE linear 32-lane int32 vector.
// In HVX, Vdd = vdeal(Vu, Vv, -4) treats Vu as upper 32 words and Vv as lower 32 words:
//   Vdd.lo = [Vv[0,2,...,30], Vu[0,2,...,30]]
//   Vdd.hi = [Vv[1,3,...,31], Vu[1,3,...,31]]
static inline HVX_Vector hvx_pack32_dots(HVX_Vector d0, HVX_Vector d1, HVX_Vector d2, HVX_Vector d3) {
    HVX_Vector e0 = Q6_V_lo_W(Q6_W_vdeal_VVR(d1, d0, -4));
    HVX_Vector e1 = Q6_V_lo_W(Q6_W_vdeal_VVR(d3, d2, -4));
    return Q6_V_lo_W(Q6_W_vdeal_VVR(e1, e0, -4));
}

static inline HVX_Vector hvx_load_unaligned(const void *ptr) {
    typedef HVX_Vector hvx_u_t __attribute__((aligned(1)));
    return *(const hvx_u_t *)ptr;
}

// Compute one 64-group (8-vector = 2048 weights = 1024 bytes) superblock contribution to acc_qf32.
// Streams p0..p3 then p4..p7 sequentially so peak HVX register pressure stays <= 12 regs (ZERO stack spills!).
static inline HVX_Vector hvx_accum_sb64(
    HVX_Vector acc_qf32,
    const uint8_t *q_ptr,
    const uint16_t *s_ptr,
    uint32_t aligned_q,
    const HVX_Vector *x_lo_v,
    const HVX_Vector *x_hi_v,
    HVX_Vector x_sum_lo,
    HVX_Vector x_sum_hi,
    HVX_Vector x_sc_hf,
    HVX_Vector v_0f,
    HVX_Vector v_4
) {
    const HVX_Vector *qv = (const HVX_Vector *)q_ptr;
    HVX_Vector p, d0, d1, d2, d3;
    p = aligned_q ? qv[0] : hvx_load_unaligned(q_ptr +   0); d0 = hvx_q4_dot8(p, x_lo_v[0], x_hi_v[0], v_0f, v_4);
    p = aligned_q ? qv[1] : hvx_load_unaligned(q_ptr + 128); d1 = hvx_q4_dot8(p, x_lo_v[1], x_hi_v[1], v_0f, v_4);
    p = aligned_q ? qv[2] : hvx_load_unaligned(q_ptr + 256); d2 = hvx_q4_dot8(p, x_lo_v[2], x_hi_v[2], v_0f, v_4);
    p = aligned_q ? qv[3] : hvx_load_unaligned(q_ptr + 384); d3 = hvx_q4_dot8(p, x_lo_v[3], x_hi_v[3], v_0f, v_4);
    HVX_Vector dots_lo = Q6_Vw_vsub_VwVw(hvx_pack32_dots(d0, d1, d2, d3), x_sum_lo);

    p = aligned_q ? qv[4] : hvx_load_unaligned(q_ptr + 512); d0 = hvx_q4_dot8(p, x_lo_v[4], x_hi_v[4], v_0f, v_4);
    p = aligned_q ? qv[5] : hvx_load_unaligned(q_ptr + 640); d1 = hvx_q4_dot8(p, x_lo_v[5], x_hi_v[5], v_0f, v_4);
    p = aligned_q ? qv[6] : hvx_load_unaligned(q_ptr + 768); d2 = hvx_q4_dot8(p, x_lo_v[6], x_hi_v[6], v_0f, v_4);
    p = aligned_q ? qv[7] : hvx_load_unaligned(q_ptr + 896); d3 = hvx_q4_dot8(p, x_lo_v[7], x_hi_v[7], v_0f, v_4);
    HVX_Vector dots_hi = Q6_Vw_vsub_VwVw(hvx_pack32_dots(d0, d1, d2, d3), x_sum_hi);

    HVX_VectorPair dots_eo = Q6_W_vdeal_VVR(dots_hi, dots_lo, -4);
    HVX_Vector dots_e_sf = Q6_Vsf_equals_Vw(Q6_V_lo_W(dots_eo));
    HVX_Vector dots_o_sf = Q6_Vsf_equals_Vw(Q6_V_hi_W(dots_eo));

    HVX_Vector w_sc_hf = hvx_load_unaligned(s_ptr);
    HVX_VectorPair sc_eo = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, x_sc_hf);
    HVX_Vector sc_e_sf = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_eo));
    HVX_Vector sc_o_sf = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_eo));

    acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_Vqf32_vmpy_VsfVsf(dots_e_sf, sc_e_sf));
    acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_Vqf32_vmpy_VsfVsf(dots_o_sf, sc_o_sf));
    return acc_qf32;
}

// Fast register-only tail for rem_hvx == 2 (exact Gemma 4 E4B cols=2560 shape!)
static inline HVX_Vector hvx_accum_tail2(
    HVX_Vector acc_qf32,
    const uint8_t *q_ptr,
    HVX_Vector w_sc_hf,
    uint32_t aligned_q,
    const HVX_Vector *x_lo_v,
    const HVX_Vector *x_hi_v,
    HVX_Vector x_sum_lo,
    HVX_Vector x_sc_hf,
    HVX_Vector v_0f,
    HVX_Vector v_4,
    HVX_Vector v_zero
) {
    const HVX_Vector *qv = (const HVX_Vector *)q_ptr;
    HVX_Vector p0 = aligned_q ? qv[0] : hvx_load_unaligned(q_ptr + 0);
    HVX_Vector p1 = aligned_q ? qv[1] : hvx_load_unaligned(q_ptr + 128);
    HVX_Vector d0 = hvx_q4_dot8(p0, x_lo_v[0], x_hi_v[0], v_0f, v_4);
    HVX_Vector d1 = hvx_q4_dot8(p1, x_lo_v[1], x_hi_v[1], v_0f, v_4);
    HVX_Vector dots_lo = Q6_Vw_vsub_VwVw(hvx_pack32_dots(d0, d1, v_zero, v_zero), x_sum_lo);
    HVX_VectorPair dots_eo = Q6_W_vdeal_VVR(v_zero, dots_lo, -4);
    HVX_Vector dots_e_sf = Q6_Vsf_equals_Vw(Q6_V_lo_W(dots_eo));
    HVX_Vector dots_o_sf = Q6_Vsf_equals_Vw(Q6_V_hi_W(dots_eo));

    HVX_VectorPair sc_eo = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, x_sc_hf);
    HVX_Vector sc_e_sf = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_eo));
    HVX_Vector sc_o_sf = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_eo));

    acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_Vqf32_vmpy_VsfVsf(dots_e_sf, sc_e_sf));
    acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_Vqf32_vmpy_VsfVsf(dots_o_sf, sc_o_sf));
    return acc_qf32;
}

// Compute 1..7 remaining vectors in pure registers (noinline keeps hot path tiny & zero-spill!)
__attribute__((noinline))
static HVX_Vector hvx_accum_tail_gen(
    HVX_Vector acc_qf32,
    const uint8_t *q_ptr,
    HVX_Vector w_sc_hf,
    uint32_t rem_hvx,
    uint32_t aligned_q,
    const HVX_Vector *x_lo_v,
    const HVX_Vector *x_hi_v,
    HVX_Vector x_sum_lo,
    HVX_Vector x_sum_hi,
    HVX_Vector x_sc_hf,
    HVX_Vector v_0f,
    HVX_Vector v_4,
    HVX_Vector v_zero
) {
    const HVX_Vector *qv = (const HVX_Vector *)q_ptr;
    HVX_Vector d0 = v_zero, d1 = v_zero, d2 = v_zero, d3 = v_zero;
    if (rem_hvx >= 1) d0 = hvx_q4_dot8(aligned_q ? qv[0] : hvx_load_unaligned(q_ptr +   0), x_lo_v[0], x_hi_v[0], v_0f, v_4);
    if (rem_hvx >= 2) d1 = hvx_q4_dot8(aligned_q ? qv[1] : hvx_load_unaligned(q_ptr + 128), x_lo_v[1], x_hi_v[1], v_0f, v_4);
    if (rem_hvx >= 3) d2 = hvx_q4_dot8(aligned_q ? qv[2] : hvx_load_unaligned(q_ptr + 256), x_lo_v[2], x_hi_v[2], v_0f, v_4);
    if (rem_hvx >= 4) d3 = hvx_q4_dot8(aligned_q ? qv[3] : hvx_load_unaligned(q_ptr + 384), x_lo_v[3], x_hi_v[3], v_0f, v_4);
    HVX_Vector dots_lo = Q6_Vw_vsub_VwVw(hvx_pack32_dots(d0, d1, d2, d3), x_sum_lo);

    HVX_Vector dots_hi = v_zero;
    if (rem_hvx > 4) {
        HVX_Vector d4 = v_zero, d5 = v_zero, d6 = v_zero;
        if (rem_hvx >= 5) d4 = hvx_q4_dot8(aligned_q ? qv[4] : hvx_load_unaligned(q_ptr + 512), x_lo_v[4], x_hi_v[4], v_0f, v_4);
        if (rem_hvx >= 6) d5 = hvx_q4_dot8(aligned_q ? qv[5] : hvx_load_unaligned(q_ptr + 640), x_lo_v[5], x_hi_v[5], v_0f, v_4);
        if (rem_hvx >= 7) d6 = hvx_q4_dot8(aligned_q ? qv[6] : hvx_load_unaligned(q_ptr + 768), x_lo_v[6], x_hi_v[6], v_0f, v_4);
        dots_hi = Q6_Vw_vsub_VwVw(hvx_pack32_dots(d4, d5, d6, v_zero), x_sum_hi);
    }

    HVX_VectorPair dots_eo = Q6_W_vdeal_VVR(dots_hi, dots_lo, -4);
    HVX_Vector dots_e_sf = Q6_Vsf_equals_Vw(Q6_V_lo_W(dots_eo));
    HVX_Vector dots_o_sf = Q6_Vsf_equals_Vw(Q6_V_hi_W(dots_eo));

    HVX_VectorPair sc_eo = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, x_sc_hf);
    HVX_Vector sc_e_sf = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_eo));
    HVX_Vector sc_o_sf = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_eo));

    acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_Vqf32_vmpy_VsfVsf(dots_e_sf, sc_e_sf));
    acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_Vqf32_vmpy_VsfVsf(dots_o_sf, sc_o_sf));
    return acc_qf32;
}

static inline float hvx_reduce_qf32_scalar(HVX_Vector acc_qf32) {
    acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_V_vror_VR(acc_qf32, 64));
    acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_V_vror_VR(acc_qf32, 32));
    acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_V_vror_VR(acc_qf32, 16));
    acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_V_vror_VR(acc_qf32, 8));
    acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_V_vror_VR(acc_qf32, 4));
    HVX_Vector acc_sf = Q6_Vsf_equals_Vqf32(acc_qf32);
    union { int32_t i; float f; } res;
    res.i = Q6_R_vextract_VR(acc_sf, 0);
    return res.f;
}

// Fast zero-spill specialized path for cols == 1536 (n_blk64 == 0, rem_hvx == 6 — Gemma 4 E2B projections & lm_head!)
// Keeps x_sum0/x_sum1/x_sc0 in HVX registers + fetches 8 rows ahead + interleaves 2 rows (zero stack spills!).
__attribute__((noinline))
static void run_q4_gemv_soa_1536(
    const uint8_t *qs_all, const uint16_t *sc_all, float *out,
    uint32_t r0, uint32_t r1_fast, HVX_Vector v_tail_mask
) {
    const HVX_Vector *x_lo_v = (const HVX_Vector *)g_ctx.x_lo;
    const HVX_Vector *x_hi_v = (const HVX_Vector *)g_ctx.x_hi;
    HVX_Vector x_sum0 = ((const HVX_Vector *)g_ctx.x_sum_x8)[0];
    HVX_Vector x_sum1 = ((const HVX_Vector *)g_ctx.x_sum_x8)[1];
    HVX_Vector x_sc0  = ((const HVX_Vector *)g_ctx.x_sc_hf)[0];
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_4  = Q6_Vh_vsplat_R(4);
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t r = r0;
    for (; r + 2u <= r1_fast; r += 2u) {
        if ((r & 7u) == 0u && r + 8u < r1_fast) {
            l2fetch_1d(qs_all + (size_t)(r + 8u) * 768u, 8u * 768u);
        } else if ((r & 7u) == 6u && r + 10u < r1_fast) {
            l2fetch_1d(sc_all + (size_t)(r + 2u) * 48u, 8u * 96u);
        }
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_all + (size_t)r * 768u);
        const HVX_Vector *qv1 = qv0 + 6;
        const uint16_t *s0 = sc_all + (size_t)r * 48u;
        const uint16_t *s1 = s0 + 48u;

        HVX_Vector d00 = hvx_q4_dot8(qv0[0], x_lo_v[0], x_hi_v[0], v_0f, v_4);
        HVX_Vector d01 = hvx_q4_dot8(qv0[1], x_lo_v[1], x_hi_v[1], v_0f, v_4);
        HVX_Vector d02 = hvx_q4_dot8(qv0[2], x_lo_v[2], x_hi_v[2], v_0f, v_4);
        HVX_Vector d03 = hvx_q4_dot8(qv0[3], x_lo_v[3], x_hi_v[3], v_0f, v_4);
        HVX_Vector d04 = hvx_q4_dot8(qv0[4], x_lo_v[4], x_hi_v[4], v_0f, v_4);
        HVX_Vector d05 = hvx_q4_dot8(qv0[5], x_lo_v[5], x_hi_v[5], v_0f, v_4);
        HVX_Vector dl0 = Q6_Vw_vsub_VwVw(hvx_pack32_dots(d00, d01, d02, d03), x_sum0);
        HVX_Vector dh0 = Q6_Vw_vsub_VwVw(hvx_pack32_dots(d04, d05, v_zero, v_zero), x_sum1);
        HVX_VectorPair eo0 = Q6_W_vdeal_VVR(dh0, dl0, -4);
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0), v_tail_mask);
        HVX_VectorPair sc0 = Q6_Wqf32_vmpy_VhfVhf(ws0, x_sc0);
        HVX_Vector acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc0))),
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc0)))
        );

        HVX_Vector d10 = hvx_q4_dot8(qv1[0], x_lo_v[0], x_hi_v[0], v_0f, v_4);
        HVX_Vector d11 = hvx_q4_dot8(qv1[1], x_lo_v[1], x_hi_v[1], v_0f, v_4);
        HVX_Vector d12 = hvx_q4_dot8(qv1[2], x_lo_v[2], x_hi_v[2], v_0f, v_4);
        HVX_Vector d13 = hvx_q4_dot8(qv1[3], x_lo_v[3], x_hi_v[3], v_0f, v_4);
        HVX_Vector d14 = hvx_q4_dot8(qv1[4], x_lo_v[4], x_hi_v[4], v_0f, v_4);
        HVX_Vector d15 = hvx_q4_dot8(qv1[5], x_lo_v[5], x_hi_v[5], v_0f, v_4);
        HVX_Vector dl1 = Q6_Vw_vsub_VwVw(hvx_pack32_dots(d10, d11, d12, d13), x_sum0);
        HVX_Vector dh1 = Q6_Vw_vsub_VwVw(hvx_pack32_dots(d14, d15, v_zero, v_zero), x_sum1);
        HVX_VectorPair eo1 = Q6_W_vdeal_VVR(dh1, dl1, -4);
        HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(s1), v_tail_mask);
        HVX_VectorPair sc1 = Q6_Wqf32_vmpy_VhfVhf(ws1, x_sc0);
        HVX_Vector acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc1))),
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc1)))
        );

        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_V_vror_VR(acc0, 64));
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_V_vror_VR(acc1, 64));
        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_V_vror_VR(acc0, 32));
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_V_vror_VR(acc1, 32));
        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_V_vror_VR(acc0, 16));
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_V_vror_VR(acc1, 16));
        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_V_vror_VR(acc0, 8));
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_V_vror_VR(acc1, 8));
        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_V_vror_VR(acc0, 4));
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_V_vror_VR(acc1, 4));
        HVX_Vector sf0 = Q6_Vsf_equals_Vqf32(acc0);
        HVX_Vector sf1 = Q6_Vsf_equals_Vqf32(acc1);
        union { int32_t i; float f; } o0, o1;
        o0.i = Q6_R_vextract_VR(sf0, 0);
        o1.i = Q6_R_vextract_VR(sf1, 0);
        out[r + 0u] = o0.f;
        out[r + 1u] = o1.f;
    }
    for (; r < r1_fast; r++) {
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_all + (size_t)r * 768u);
        const uint16_t *s0 = sc_all + (size_t)r * 48u;
        HVX_Vector d00 = hvx_q4_dot8(qv0[0], x_lo_v[0], x_hi_v[0], v_0f, v_4);
        HVX_Vector d01 = hvx_q4_dot8(qv0[1], x_lo_v[1], x_hi_v[1], v_0f, v_4);
        HVX_Vector d02 = hvx_q4_dot8(qv0[2], x_lo_v[2], x_hi_v[2], v_0f, v_4);
        HVX_Vector d03 = hvx_q4_dot8(qv0[3], x_lo_v[3], x_hi_v[3], v_0f, v_4);
        HVX_Vector d04 = hvx_q4_dot8(qv0[4], x_lo_v[4], x_hi_v[4], v_0f, v_4);
        HVX_Vector d05 = hvx_q4_dot8(qv0[5], x_lo_v[5], x_hi_v[5], v_0f, v_4);
        HVX_Vector dl0 = Q6_Vw_vsub_VwVw(hvx_pack32_dots(d00, d01, d02, d03), x_sum0);
        HVX_Vector dh0 = Q6_Vw_vsub_VwVw(hvx_pack32_dots(d04, d05, v_zero, v_zero), x_sum1);
        HVX_VectorPair eo0 = Q6_W_vdeal_VVR(dh0, dl0, -4);
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0), v_tail_mask);
        HVX_VectorPair sc0 = Q6_Wqf32_vmpy_VhfVhf(ws0, x_sc0);
        HVX_Vector acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc0))),
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc0)))
        );
        out[r] = hvx_reduce_qf32_scalar(acc0);
    }
}

// Fast zero-spill specialized path for cols == 2560 (n_blk64 == 1, rem_hvx == 2) — covers ~70% of Gemma 4 projections!
__attribute__((noinline))
static void run_q4_gemv_soa_2560(
    const uint8_t *qs_all, const uint16_t *sc_all, float *out,
    uint32_t r0, uint32_t r1_fast, HVX_Vector v_tail_mask
) {
    const HVX_Vector *x_lo_v = (const HVX_Vector *)g_ctx.x_lo;
    const HVX_Vector *x_hi_v = (const HVX_Vector *)g_ctx.x_hi;
    HVX_Vector x_sum0 = ((const HVX_Vector *)g_ctx.x_sum_x8)[0];
    HVX_Vector x_sum1 = ((const HVX_Vector *)g_ctx.x_sum_x8)[1];
    HVX_Vector x_sum2 = ((const HVX_Vector *)g_ctx.x_sum_x8)[2];
    HVX_Vector x_sc0  = ((const HVX_Vector *)g_ctx.x_sc_hf)[0];
    HVX_Vector x_sc1  = ((const HVX_Vector *)g_ctx.x_sc_hf)[1];
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_4  = Q6_Vh_vsplat_R(4);
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t r = r0;
    for (; r + 2u <= r1_fast; r += 2u) {
        // Hexagon has ONE l2fetch engine per hardware thread; a second l2fetch cancels the first!
        // Fetch 8 rows (10 KB) of qs on (r & 7) == 0, and 8 rows (1.28 KB) of sc on (r & 7) == 6.
        if ((r & 7u) == 0u && r + 8u < r1_fast) {
            l2fetch_1d(qs_all + (size_t)(r + 8u) * 1280u, 8u * 1280u);
        } else if ((r & 7u) == 6u && r + 10u < r1_fast) {
            l2fetch_1d(sc_all + (size_t)(r + 2u) * 80u, 8u * 160u);
        }
        const uint8_t *q0 = qs_all + (size_t)r * 1280u;
        const uint8_t *q1 = q0 + 1280u;
        const uint16_t *s0 = sc_all + (size_t)r * 80u;
        const uint16_t *s1 = s0 + 80u;

        HVX_Vector acc0 = hvx_accum_sb64(v_zero, q0, s0, 1u, x_lo_v, x_hi_v, x_sum0, x_sum1, x_sc0, v_0f, v_4);
        HVX_Vector acc1 = hvx_accum_sb64(v_zero, q1, s1, 1u, x_lo_v, x_hi_v, x_sum0, x_sum1, x_sc0, v_0f, v_4);

        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0 + 64), v_tail_mask);
        HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(s1 + 64), v_tail_mask);
        acc0 = hvx_accum_tail2(acc0, q0 + 1024, ws0, 1u, x_lo_v + 8, x_hi_v + 8, x_sum2, x_sc1, v_0f, v_4, v_zero);
        acc1 = hvx_accum_tail2(acc1, q1 + 1024, ws1, 1u, x_lo_v + 8, x_hi_v + 8, x_sum2, x_sc1, v_0f, v_4, v_zero);

        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_V_vror_VR(acc0, 64));
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_V_vror_VR(acc1, 64));
        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_V_vror_VR(acc0, 32));
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_V_vror_VR(acc1, 32));
        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_V_vror_VR(acc0, 16));
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_V_vror_VR(acc1, 16));
        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_V_vror_VR(acc0, 8));
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_V_vror_VR(acc1, 8));
        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_V_vror_VR(acc0, 4));
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_V_vror_VR(acc1, 4));
        HVX_Vector sf0 = Q6_Vsf_equals_Vqf32(acc0);
        HVX_Vector sf1 = Q6_Vsf_equals_Vqf32(acc1);
        union { int32_t i; float f; } o0, o1;
        o0.i = Q6_R_vextract_VR(sf0, 0);
        o1.i = Q6_R_vextract_VR(sf1, 0);
        out[r + 0u] = o0.f;
        out[r + 1u] = o1.f;
    }
    for (; r < r1_fast; r++) {
        const uint8_t *q0 = qs_all + (size_t)r * 1280u;
        const uint16_t *s0 = sc_all + (size_t)r * 80u;
        HVX_Vector acc0 = hvx_accum_sb64(v_zero, q0, s0, 1u, x_lo_v, x_hi_v, x_sum0, x_sum1, x_sc0, v_0f, v_4);
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0 + 64), v_tail_mask);
        acc0 = hvx_accum_tail2(acc0, q0 + 1024, ws0, 1u, x_lo_v + 8, x_hi_v + 8, x_sum2, x_sc1, v_0f, v_4, v_zero);
        out[r] = hvx_reduce_qf32_scalar(acc0);
    }
}

// Fast zero-spill specialized path for cols == 2048 (n_blk64 == 1, rem_hvx == 0 — Qwen3.5-2B & Gemma 4 sliding o_proj!)
// Keeps x_sum0/x_sum1/x_sc0 in registers across all rows + fetches 8 rows ahead (matching our 25.8 GB/s 2560 kernel!).
__attribute__((noinline))
static void run_q4_gemv_soa_2048(
    const uint8_t *qs_all, const uint16_t *sc_all, float *out,
    uint32_t r0, uint32_t r1
) {
    const HVX_Vector *x_lo_v = (const HVX_Vector *)g_ctx.x_lo;
    const HVX_Vector *x_hi_v = (const HVX_Vector *)g_ctx.x_hi;
    HVX_Vector x_sum0 = ((const HVX_Vector *)g_ctx.x_sum_x8)[0];
    HVX_Vector x_sum1 = ((const HVX_Vector *)g_ctx.x_sum_x8)[1];
    HVX_Vector x_sc0  = ((const HVX_Vector *)g_ctx.x_sc_hf)[0];
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_4  = Q6_Vh_vsplat_R(4);
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t r = r0;
    for (; r + 2u <= r1; r += 2u) {
        if ((r & 7u) == 0u && r + 8u < r1) {
            l2fetch_1d(qs_all + (size_t)(r + 8u) * 1024u, 8u * 1024u);
        } else if ((r & 7u) == 6u && r + 10u < r1) {
            l2fetch_1d(sc_all + (size_t)(r + 2u) * 64u, 8u * 128u);
        }
        const uint8_t *q0 = qs_all + (size_t)r * 1024u;
        const uint8_t *q1 = q0 + 1024u;
        const uint16_t *s0 = sc_all + (size_t)r * 64u;
        const uint16_t *s1 = s0 + 64u;

        HVX_Vector acc0 = hvx_accum_sb64(v_zero, q0, s0, 1u, x_lo_v, x_hi_v, x_sum0, x_sum1, x_sc0, v_0f, v_4);
        HVX_Vector acc1 = hvx_accum_sb64(v_zero, q1, s1, 1u, x_lo_v, x_hi_v, x_sum0, x_sum1, x_sc0, v_0f, v_4);

        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_V_vror_VR(acc0, 64));
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_V_vror_VR(acc1, 64));
        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_V_vror_VR(acc0, 32));
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_V_vror_VR(acc1, 32));
        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_V_vror_VR(acc0, 16));
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_V_vror_VR(acc1, 16));
        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_V_vror_VR(acc0, 8));
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_V_vror_VR(acc1, 8));
        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_V_vror_VR(acc0, 4));
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_V_vror_VR(acc1, 4));
        HVX_Vector sf0 = Q6_Vsf_equals_Vqf32(acc0);
        HVX_Vector sf1 = Q6_Vsf_equals_Vqf32(acc1);
        union { int32_t i; float f; } o0, o1;
        o0.i = Q6_R_vextract_VR(sf0, 0);
        o1.i = Q6_R_vextract_VR(sf1, 0);
        out[r + 0u] = o0.f;
        out[r + 1u] = o1.f;
    }
    for (; r < r1; r++) {
        const uint8_t *q0 = qs_all + (size_t)r * 1024u;
        const uint16_t *s0 = sc_all + (size_t)r * 64u;
        HVX_Vector acc0 = hvx_accum_sb64(v_zero, q0, s0, 1u, x_lo_v, x_hi_v, x_sum0, x_sum1, x_sc0, v_0f, v_4);
        out[r] = hvx_reduce_qf32_scalar(acc0);
    }
}

// Fast zero-spill 2-row specialized path for rem_hvx == 0 (cols = 4096, 6144, 8192, 10240)
// Streams each row's superblocks contiguously (no 5KB ping-pong!) then interleaves QF32 reduction.
__attribute__((noinline))
static void run_q4_gemv_soa_blk64(
    const uint8_t *qs_all, const uint16_t *sc_all, float *out,
    uint32_t r0, uint32_t r1, uint32_t n_blk64
) {
    const HVX_Vector *x_lo_v = (const HVX_Vector *)g_ctx.x_lo;
    const HVX_Vector *x_hi_v = (const HVX_Vector *)g_ctx.x_hi;
    const HVX_Vector *x_sc_hf_v = (const HVX_Vector *)g_ctx.x_sc_hf;
    const HVX_Vector *x_sum_v = (const HVX_Vector *)g_ctx.x_sum_x8;
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_4  = Q6_Vh_vsplat_R(4);
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t q_stride = n_blk64 << 10;
    uint32_t n_groups = n_blk64 << 6;
    uint32_t r = r0;
    for (; r + 2u <= r1; r += 2u) {
        if ((r & 3u) == 0u && r + 4u < r1) {
            l2fetch_1d(qs_all + (size_t)(r + 4u) * q_stride, 4u * q_stride);
        }
        const uint8_t *q0 = qs_all + (size_t)r * q_stride;
        const uint8_t *q1 = q0 + q_stride;
        const uint16_t *s0 = sc_all + (size_t)r * n_groups;
        const uint16_t *s1 = s0 + n_groups;
        HVX_Vector acc0 = v_zero, acc1 = v_zero;
        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            acc0 = hvx_accum_sb64(
                acc0, q0 + (b << 7), s0 + (sb << 6), 1u,
                x_lo_v + b, x_hi_v + b, x_sum_v[sb * 2], x_sum_v[sb * 2 + 1], x_sc_hf_v[sb], v_0f, v_4
            );
        }
        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            acc1 = hvx_accum_sb64(
                acc1, q1 + (b << 7), s1 + (sb << 6), 1u,
                x_lo_v + b, x_hi_v + b, x_sum_v[sb * 2], x_sum_v[sb * 2 + 1], x_sc_hf_v[sb], v_0f, v_4
            );
        }
        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_V_vror_VR(acc0, 64));
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_V_vror_VR(acc1, 64));
        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_V_vror_VR(acc0, 32));
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_V_vror_VR(acc1, 32));
        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_V_vror_VR(acc0, 16));
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_V_vror_VR(acc1, 16));
        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_V_vror_VR(acc0, 8));
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_V_vror_VR(acc1, 8));
        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_V_vror_VR(acc0, 4));
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_V_vror_VR(acc1, 4));
        HVX_Vector sf0 = Q6_Vsf_equals_Vqf32(acc0);
        HVX_Vector sf1 = Q6_Vsf_equals_Vqf32(acc1);
        union { int32_t i; float f; } o0, o1;
        o0.i = Q6_R_vextract_VR(sf0, 0);
        o1.i = Q6_R_vextract_VR(sf1, 0);
        out[r + 0u] = o0.f;
        out[r + 1u] = o1.f;
    }
    for (; r < r1; r++) {
        const uint8_t *q0 = qs_all + (size_t)r * q_stride;
        const uint16_t *s0 = sc_all + (size_t)r * n_groups;
        HVX_Vector acc = v_zero;
        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            acc = hvx_accum_sb64(
                acc, q0 + (b << 7), s0 + (sb << 6), 1u,
                x_lo_v + b, x_hi_v + b, x_sum_v[sb * 2], x_sum_v[sb * 2 + 1], x_sc_hf_v[sb], v_0f, v_4
            );
        }
        out[r] = hvx_reduce_qf32_scalar(acc);
    }
}

// Fast zero-spill 2-row path for rem_hvx == 4 (e.g. Qwen3.5-4B ffn_down cols=9216: n_blk64=4, rem_hvx=4!)
static inline HVX_Vector hvx_accum_tail4(
    HVX_Vector acc_qf32,
    const uint8_t *q_ptr,
    HVX_Vector w_sc_hf,
    const HVX_Vector *x_lo_v,
    const HVX_Vector *x_hi_v,
    HVX_Vector x_sum_lo,
    HVX_Vector x_sc_hf,
    HVX_Vector v_0f,
    HVX_Vector v_4,
    HVX_Vector v_zero
) {
    const HVX_Vector *qv = (const HVX_Vector *)q_ptr;
    HVX_Vector d0 = hvx_q4_dot8(qv[0], x_lo_v[0], x_hi_v[0], v_0f, v_4);
    HVX_Vector d1 = hvx_q4_dot8(qv[1], x_lo_v[1], x_hi_v[1], v_0f, v_4);
    HVX_Vector d2 = hvx_q4_dot8(qv[2], x_lo_v[2], x_hi_v[2], v_0f, v_4);
    HVX_Vector d3 = hvx_q4_dot8(qv[3], x_lo_v[3], x_hi_v[3], v_0f, v_4);
    HVX_Vector dots_lo = Q6_Vw_vsub_VwVw(hvx_pack32_dots(d0, d1, d2, d3), x_sum_lo);
    HVX_VectorPair dots_eo = Q6_W_vdeal_VVR(v_zero, dots_lo, -4);
    HVX_Vector dots_e_sf = Q6_Vsf_equals_Vw(Q6_V_lo_W(dots_eo));
    HVX_Vector dots_o_sf = Q6_Vsf_equals_Vw(Q6_V_hi_W(dots_eo));

    HVX_VectorPair sc_eo = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, x_sc_hf);
    HVX_Vector sc_e_sf = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_eo));
    HVX_Vector sc_o_sf = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_eo));

    acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_Vqf32_vmpy_VsfVsf(dots_e_sf, sc_e_sf));
    acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_Vqf32_vmpy_VsfVsf(dots_o_sf, sc_o_sf));
    return acc_qf32;
}

__attribute__((noinline))
static void run_q4_gemv_soa_tail4(
    const uint8_t *qs_all, const uint16_t *sc_all, float *out,
    uint32_t r0, uint32_t r1_fast, uint32_t n_blk64, HVX_Vector v_tail_mask
) {
    const HVX_Vector *x_lo_v = (const HVX_Vector *)g_ctx.x_lo;
    const HVX_Vector *x_hi_v = (const HVX_Vector *)g_ctx.x_hi;
    const HVX_Vector *x_sc_hf_v = (const HVX_Vector *)g_ctx.x_sc_hf;
    const HVX_Vector *x_sum_v = (const HVX_Vector *)g_ctx.x_sum_x8;
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_4  = Q6_Vh_vsplat_R(4);
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t q_stride = (n_blk64 << 10) + 512u;
    uint32_t n_groups = (n_blk64 << 6) + 32u;
    uint32_t tb = n_blk64 << 3;
    uint32_t tqb = tb << 7;
    uint32_t tgb = n_blk64 << 6;
    HVX_Vector xsum_t = x_sum_v[n_blk64 * 2];
    HVX_Vector xsc_t  = x_sc_hf_v[n_blk64];

    uint32_t r = r0;
    for (; r + 2u <= r1_fast; r += 2u) {
        if ((r & 3u) == 0u && r + 4u < r1_fast) {
            l2fetch_1d(qs_all + (size_t)(r + 4u) * q_stride, 4u * q_stride);
        }
        const uint8_t *q0 = qs_all + (size_t)r * q_stride;
        const uint8_t *q1 = q0 + q_stride;
        const uint16_t *s0 = sc_all + (size_t)r * n_groups;
        const uint16_t *s1 = s0 + n_groups;

        HVX_Vector acc0 = v_zero, acc1 = v_zero;
        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            acc0 = hvx_accum_sb64(
                acc0, q0 + (b << 7), s0 + (sb << 6), 1u,
                x_lo_v + b, x_hi_v + b, x_sum_v[sb * 2], x_sum_v[sb * 2 + 1], x_sc_hf_v[sb], v_0f, v_4
            );
        }
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0 + tgb), v_tail_mask);
        acc0 = hvx_accum_tail4(acc0, q0 + tqb, ws0, x_lo_v + tb, x_hi_v + tb, xsum_t, xsc_t, v_0f, v_4, v_zero);

        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            acc1 = hvx_accum_sb64(
                acc1, q1 + (b << 7), s1 + (sb << 6), 1u,
                x_lo_v + b, x_hi_v + b, x_sum_v[sb * 2], x_sum_v[sb * 2 + 1], x_sc_hf_v[sb], v_0f, v_4
            );
        }
        HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(s1 + tgb), v_tail_mask);
        acc1 = hvx_accum_tail4(acc1, q1 + tqb, ws1, x_lo_v + tb, x_hi_v + tb, xsum_t, xsc_t, v_0f, v_4, v_zero);

        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_V_vror_VR(acc0, 64));
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_V_vror_VR(acc1, 64));
        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_V_vror_VR(acc0, 32));
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_V_vror_VR(acc1, 32));
        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_V_vror_VR(acc0, 16));
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_V_vror_VR(acc1, 16));
        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_V_vror_VR(acc0, 8));
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_V_vror_VR(acc1, 8));
        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_V_vror_VR(acc0, 4));
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_V_vror_VR(acc1, 4));
        HVX_Vector sf0 = Q6_Vsf_equals_Vqf32(acc0);
        HVX_Vector sf1 = Q6_Vsf_equals_Vqf32(acc1);
        union { int32_t i; float f; } o0, o1;
        o0.i = Q6_R_vextract_VR(sf0, 0);
        o1.i = Q6_R_vextract_VR(sf1, 0);
        out[r + 0u] = o0.f;
        out[r + 1u] = o1.f;
    }
    for (; r < r1_fast; r++) {
        const uint8_t *q0 = qs_all + (size_t)r * q_stride;
        const uint16_t *s0 = sc_all + (size_t)r * n_groups;
        HVX_Vector acc = v_zero;
        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            acc = hvx_accum_sb64(
                acc, q0 + (b << 7), s0 + (sb << 6), 1u,
                x_lo_v + b, x_hi_v + b, x_sum_v[sb * 2], x_sum_v[sb * 2 + 1], x_sc_hf_v[sb], v_0f, v_4
            );
        }
        HVX_Vector ws = Q6_V_vand_VV(hvx_load_unaligned(s0 + tgb), v_tail_mask);
        acc = hvx_accum_tail4(acc, q0 + tqb, ws, x_lo_v + tb, x_hi_v + tb, xsum_t, xsc_t, v_0f, v_4, v_zero);
        out[r] = hvx_reduce_qf32_scalar(acc);
    }
}

// Fast zero-spill 4-row interleaved path for cols == 256 (1 HVX vector = 8 groups, e.g. Gemma 4 ple_proj!)
__attribute__((noinline))
static void run_q4_gemv_soa_256(
    const uint8_t *qs_all, const uint16_t *sc_all, float *out,
    uint32_t r0, uint32_t r1_fast, HVX_Vector v_tail_mask
) {
    HVX_Vector x_lo0  = ((const HVX_Vector *)g_ctx.x_lo)[0];
    HVX_Vector x_hi0  = ((const HVX_Vector *)g_ctx.x_hi)[0];
    HVX_Vector x_sum0 = ((const HVX_Vector *)g_ctx.x_sum_x8)[0];
    HVX_Vector x_sc0  = ((const HVX_Vector *)g_ctx.x_sc_hf)[0];
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_4  = Q6_Vh_vsplat_R(4);
    HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector *qv = (const HVX_Vector *)qs_all;

    uint32_t r = r0;
    for (; r + 4u <= r1_fast; r += 4u) {
        if ((r & 15u) == 0u && r + 16u < r1_fast) {
            l2fetch_1d(qs_all + (size_t)(r + 16u) * 128u, 16u * 128u);
        }
        HVX_Vector d0 = hvx_q4_dot8(qv[r + 0u], x_lo0, x_hi0, v_0f, v_4);
        HVX_Vector d1 = hvx_q4_dot8(qv[r + 1u], x_lo0, x_hi0, v_0f, v_4);
        HVX_Vector d2 = hvx_q4_dot8(qv[r + 2u], x_lo0, x_hi0, v_0f, v_4);
        HVX_Vector d3 = hvx_q4_dot8(qv[r + 3u], x_lo0, x_hi0, v_0f, v_4);

        // Pack all 4 rows (8 groups each) into ONE 32-lane int32 vector!
        HVX_Vector dots_all = hvx_pack32_dots(d0, d1, d2, d3);
        // Repeat x_sum0[0..7] across all 4 quarters? Simpler: subtract x_sum0 per row!
        HVX_Vector dl0 = Q6_Vw_vsub_VwVw(hvx_pack32_dots(d0, v_zero, v_zero, v_zero), x_sum0);
        HVX_Vector dl1 = Q6_Vw_vsub_VwVw(hvx_pack32_dots(d1, v_zero, v_zero, v_zero), x_sum0);
        HVX_Vector dl2 = Q6_Vw_vsub_VwVw(hvx_pack32_dots(d2, v_zero, v_zero, v_zero), x_sum0);
        HVX_Vector dl3 = Q6_Vw_vsub_VwVw(hvx_pack32_dots(d3, v_zero, v_zero, v_zero), x_sum0);
        (void)dots_all;

        HVX_VectorPair eo0 = Q6_W_vdeal_VVR(v_zero, dl0, -4);
        HVX_VectorPair eo1 = Q6_W_vdeal_VVR(v_zero, dl1, -4);
        HVX_VectorPair eo2 = Q6_W_vdeal_VVR(v_zero, dl2, -4);
        HVX_VectorPair eo3 = Q6_W_vdeal_VVR(v_zero, dl3, -4);

        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(sc_all + (size_t)(r + 0u) * 8u), v_tail_mask);
        HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(sc_all + (size_t)(r + 1u) * 8u), v_tail_mask);
        HVX_Vector ws2 = Q6_V_vand_VV(hvx_load_unaligned(sc_all + (size_t)(r + 2u) * 8u), v_tail_mask);
        HVX_Vector ws3 = Q6_V_vand_VV(hvx_load_unaligned(sc_all + (size_t)(r + 3u) * 8u), v_tail_mask);

        HVX_VectorPair sc0 = Q6_Wqf32_vmpy_VhfVhf(ws0, x_sc0);
        HVX_VectorPair sc1 = Q6_Wqf32_vmpy_VhfVhf(ws1, x_sc0);
        HVX_VectorPair sc2 = Q6_Wqf32_vmpy_VhfVhf(ws2, x_sc0);
        HVX_VectorPair sc3 = Q6_Wqf32_vmpy_VhfVhf(ws3, x_sc0);

        HVX_Vector acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc0))),
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc0)))
        );
        HVX_Vector acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc1))),
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc1)))
        );
        HVX_Vector acc2 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo2)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc2))),
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo2)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc2)))
        );
        HVX_Vector acc3 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo3)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc3))),
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo3)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc3)))
        );

        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_V_vror_VR(acc0, 8));
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_V_vror_VR(acc1, 8));
        acc2 = Q6_Vqf32_vadd_Vqf32Vqf32(acc2, Q6_V_vror_VR(acc2, 8));
        acc3 = Q6_Vqf32_vadd_Vqf32Vqf32(acc3, Q6_V_vror_VR(acc3, 8));

        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_V_vror_VR(acc0, 4));
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_V_vror_VR(acc1, 4));
        acc2 = Q6_Vqf32_vadd_Vqf32Vqf32(acc2, Q6_V_vror_VR(acc2, 4));
        acc3 = Q6_Vqf32_vadd_Vqf32Vqf32(acc3, Q6_V_vror_VR(acc3, 4));

        HVX_Vector sf0 = Q6_Vsf_equals_Vqf32(acc0);
        HVX_Vector sf1 = Q6_Vsf_equals_Vqf32(acc1);
        HVX_Vector sf2 = Q6_Vsf_equals_Vqf32(acc2);
        HVX_Vector sf3 = Q6_Vsf_equals_Vqf32(acc3);
        union { int32_t i; float f; } o0, o1, o2, o3;
        o0.i = Q6_R_vextract_VR(sf0, 0);
        o1.i = Q6_R_vextract_VR(sf1, 0);
        o2.i = Q6_R_vextract_VR(sf2, 0);
        o3.i = Q6_R_vextract_VR(sf3, 0);
        out[r + 0u] = o0.f;
        out[r + 1u] = o1.f;
        out[r + 2u] = o2.f;
        out[r + 3u] = o3.f;
    }
    for (; r < r1_fast; r++) {
        HVX_Vector d0 = hvx_q4_dot8(qv[r], x_lo0, x_hi0, v_0f, v_4);
        HVX_Vector dots_lo = Q6_Vw_vsub_VwVw(hvx_pack32_dots(d0, v_zero, v_zero, v_zero), x_sum0);
        HVX_VectorPair dots_eo = Q6_W_vdeal_VVR(v_zero, dots_lo, -4);
        HVX_Vector dots_e_sf = Q6_Vsf_equals_Vw(Q6_V_lo_W(dots_eo));
        HVX_Vector dots_o_sf = Q6_Vsf_equals_Vw(Q6_V_hi_W(dots_eo));

        HVX_Vector w_sc_hf = Q6_V_vand_VV(hvx_load_unaligned(sc_all + (size_t)r * 8u), v_tail_mask);
        HVX_VectorPair sc_eo = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, x_sc0);
        HVX_Vector sc_e_sf = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_eo));
        HVX_Vector sc_o_sf = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_eo));

        HVX_Vector acc = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(dots_e_sf, sc_e_sf),
            Q6_Vqf32_vmpy_VsfVsf(dots_o_sf, sc_o_sf)
        );
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vror_VR(acc, 8));
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vror_VR(acc, 4));
        HVX_Vector sf = Q6_Vsf_equals_Vqf32(acc);
        union { int32_t i; float f; } o;
        o.i = Q6_R_vextract_VR(sf, 0);
        out[r] = o.f;
    }
}

// Pure-HVX 4-thread GQA Attention (each thread runs n_heads/4 heads using pure HVX QF32!)
__attribute__((noinline))
static void run_attn_slice(uint32_t tid) {
    const attn_job_t *aj = &g_ctx.attn_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t n_heads = aj->n_heads;
    uint32_t chunk = (n_heads + nt - 1u) / nt;
    uint32_t h0 = tid * chunk;
    uint32_t h1 = h0 + chunk;
    if (h0 >= n_heads) return;
    if (h1 > n_heads) h1 = n_heads;

    uint32_t hd = aj->hd;
    uint32_t n_vec = hd >> 5; // 8 for hd=256, 16 for hd=512
    uint32_t gqa_group = n_heads / aj->n_kv;
    uint32_t start_pos = aj->start_pos;
    uint32_t seq_len = aj->seq_len;
    uint32_t kv_stride = aj->kv_stride;
    uint32_t kv_cap = aj->kv_capacity;
    uint32_t is_sliding = aj->is_sliding;
    float *scores = aj->scores_base + (size_t)tid * 16384u; // 64 KB per thread in VTCM
    HVX_Vector v_zero = Q6_V_vzero();

    for (uint32_t head = h0; head < h1; head++) {
        uint32_t kvh = head / gqa_group;
        const HVX_Vector *qh_v = (const HVX_Vector *)(aj->q_buf + (size_t)head * hd);
        float max_s = -1e30f;

        for (uint32_t t = 0; t < seq_len; t++) {
            uint32_t abs_p = start_pos + t;
            uint32_t slot = is_sliding ? (abs_p % kv_cap) : abs_p;
            const HVX_Vector *kh_v = (const HVX_Vector *)(aj->kv_k_base + (size_t)slot * kv_stride + (size_t)kvh * hd);
            HVX_Vector acc = v_zero;
            for (uint32_t v = 0; v < n_vec; v++) {
                acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(qh_v[v], kh_v[v]));
            }
            float dot = hvx_reduce_qf32_scalar(acc) * aj->attn_scale;
            scores[t] = dot;
            if (dot > max_s) max_s = dot;
        }

        float sum_exp = 0.0f;
        for (uint32_t t = 0; t < seq_len; t++) {
            float e = dsp_expf(scores[t] - max_s);
            scores[t] = e;
            sum_exp += e;
        }
        float inv_sum = 1.0f / sum_exp;

        HVX_Vector *oh_v = (HVX_Vector *)(aj->attn_out + (size_t)head * hd);
        for (uint32_t v = 0; v < n_vec; v++) oh_v[v] = v_zero;

        for (uint32_t t = 0; t < seq_len; t++) {
            union { float f; int32_t i; } wf = { scores[t] * inv_sum };
            HVX_Vector vw = Q6_V_vsplat_R(wf.i);
            uint32_t abs_p = start_pos + t;
            uint32_t slot = is_sliding ? (abs_p % kv_cap) : abs_p;
            const HVX_Vector *vh_v = (const HVX_Vector *)(aj->kv_v_base + (size_t)slot * kv_stride + (size_t)kvh * hd);
            for (uint32_t v = 0; v < n_vec; v++) {
                oh_v[v] = Q6_Vqf32_vadd_Vqf32Vqf32(oh_v[v], Q6_Vqf32_vmpy_VsfVsf(vw, vh_v[v]));
            }
        }
        for (uint32_t v = 0; v < n_vec; v++) {
            oh_v[v] = Q6_Vsf_equals_Vqf32(oh_v[v]);
        }
        if (aj->gate_buf) {
            float *oh_f = aj->attn_out + (size_t)head * hd;
            const float *gh_f = aj->gate_buf + (size_t)head * hd;
            for (uint32_t d = 0; d < hd; d++) {
                oh_f[d] *= dsp_sigmoid(gh_f[d]);
            }
        }
    }
}

// Pure-HVX 4-thread Gated DeltaNet recurrent step (d_k = d_v = 128 = 4 HVX vectors per row!)
// Processes n_v_heads / 4 heads per HVX thread completely in registers for r, u, and o!
__attribute__((noinline))
static void run_deltanet_slice(uint32_t tid) {
    const deltanet_job_t *dj = &g_ctx.dn_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t n_vh = dj->n_v_heads;
    uint32_t n_kh = dj->n_k_heads;
    uint32_t d_k = dj->d_k;
    uint32_t d_v = dj->d_v;
    uint32_t chunk = (n_vh + nt - 1u) / nt;
    uint32_t h0 = tid * chunk;
    uint32_t h1 = h0 + chunk;
    if (h0 >= n_vh) return;
    if (h1 > n_vh) h1 = n_vh;

    float q_scale = 1.0f / dsp_sqrtf((float)d_k);
    HVX_Vector v_zero = Q6_V_vzero();

    float qn[128] __attribute__((aligned(128)));
    float kn[128] __attribute__((aligned(128)));
    float out_h[128] __attribute__((aligned(128)));
    float norm_h[128] __attribute__((aligned(128)));

    for (uint32_t h = h0; h < h1; h++) {
        uint32_t kh = h % n_kh; // GGUF tiled V-head mapping (verified on Qwen3.5 2B & 4B!)
        const float *q_src = dj->q_all + (size_t)kh * d_k;
        const float *k_src = dj->k_all + (size_t)kh * d_k;
        const float *v_src = dj->v_all + (size_t)h * d_v;
        const float *z_src = dj->z_all + (size_t)h * d_v;

        float q_sq = 0.0f, k_sq = 0.0f;
        for (uint32_t i = 0; i < d_k; i++) {
            q_sq += q_src[i] * q_src[i];
            k_sq += k_src[i] * k_src[i];
        }
        float q_inv = q_scale / dsp_sqrtf(q_sq + 1e-6f);
        float k_inv = 1.0f / dsp_sqrtf(k_sq + 1e-6f);
        for (uint32_t i = 0; i < d_k; i++) {
            qn[i] = q_src[i] * q_inv;
            kn[i] = k_src[i] * k_inv;
        }

        float g = dj->ssm_a[h] * dsp_softplus(dj->alpha[h] + dj->ssm_dt_bias[h]);
        union { float f; int32_t i; } u_dec = { dsp_expf(g) };
        union { float f; int32_t i; } u_bet = { dsp_sigmoid(dj->beta_raw[h]) };
        HVX_Vector v_dec = Q6_V_vsplat_R(u_dec.i);
        HVX_Vector v_bet = Q6_V_vsplat_R(u_bet.i);

        HVX_Vector *s_base = (HVX_Vector *)(dj->s_state + (size_t)h * d_k * d_v);

        // Fast HVX path for d_v == 128 (4 HVX vectors per row — exact Qwen3.5 2B & 4B shape!)
        HVX_Vector r0 = v_zero, r1 = v_zero, r2 = v_zero, r3 = v_zero;
        for (uint32_t i = 0; i < d_k; i++) {
            HVX_Vector *sr = s_base + (i << 2);
            union { float f; int32_t i; } uk = { kn[i] };
            HVX_Vector v_ki = Q6_V_vsplat_R(uk.i);
            HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(sr[0], v_dec));
            HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(sr[1], v_dec));
            HVX_Vector s2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(sr[2], v_dec));
            HVX_Vector s3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(sr[3], v_dec));
            sr[0] = s0; sr[1] = s1; sr[2] = s2; sr[3] = s3;
            r0 = Q6_Vqf32_vadd_Vqf32Vqf32(r0, Q6_Vqf32_vmpy_VsfVsf(s0, v_ki));
            r1 = Q6_Vqf32_vadd_Vqf32Vqf32(r1, Q6_Vqf32_vmpy_VsfVsf(s1, v_ki));
            r2 = Q6_Vqf32_vadd_Vqf32Vqf32(r2, Q6_Vqf32_vmpy_VsfVsf(s2, v_ki));
            r3 = Q6_Vqf32_vadd_Vqf32Vqf32(r3, Q6_Vqf32_vmpy_VsfVsf(s3, v_ki));
        }

        const HVX_Vector *vv = (const HVX_Vector *)v_src;
        HVX_Vector u0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_bet, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vv[0], Q6_Vsf_equals_Vqf32(r0)))));
        HVX_Vector u1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_bet, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vv[1], Q6_Vsf_equals_Vqf32(r1)))));
        HVX_Vector u2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_bet, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vv[2], Q6_Vsf_equals_Vqf32(r2)))));
        HVX_Vector u3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_bet, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vv[3], Q6_Vsf_equals_Vqf32(r3)))));

        HVX_Vector o0 = v_zero, o1 = v_zero, o2 = v_zero, o3 = v_zero;
        for (uint32_t i = 0; i < d_k; i++) {
            HVX_Vector *sr = s_base + (i << 2);
            union { float f; int32_t i; } uk = { kn[i] };
            union { float f; int32_t i; } uq = { qn[i] };
            HVX_Vector v_ki = Q6_V_vsplat_R(uk.i);
            HVX_Vector v_qi = Q6_V_vsplat_R(uq.i);
            HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_ki, u0), sr[0]));
            HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_ki, u1), sr[1]));
            HVX_Vector s2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_ki, u2), sr[2]));
            HVX_Vector s3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_ki, u3), sr[3]));
            sr[0] = s0; sr[1] = s1; sr[2] = s2; sr[3] = s3;
            o0 = Q6_Vqf32_vadd_Vqf32Vqf32(o0, Q6_Vqf32_vmpy_VsfVsf(s0, v_qi));
            o1 = Q6_Vqf32_vadd_Vqf32Vqf32(o1, Q6_Vqf32_vmpy_VsfVsf(s1, v_qi));
            o2 = Q6_Vqf32_vadd_Vqf32Vqf32(o2, Q6_Vqf32_vmpy_VsfVsf(s2, v_qi));
            o3 = Q6_Vqf32_vadd_Vqf32Vqf32(o3, Q6_Vqf32_vmpy_VsfVsf(s3, v_qi));
        }

        HVX_Vector *ov = (HVX_Vector *)out_h;
        ov[0] = Q6_Vsf_equals_Vqf32(o0);
        ov[1] = Q6_Vsf_equals_Vqf32(o1);
        ov[2] = Q6_Vsf_equals_Vqf32(o2);
        ov[3] = Q6_Vsf_equals_Vqf32(o3);

        dsp_rmsnorm(out_h, dj->ssm_norm, d_v, dj->eps, norm_h);
        float *y_dst = dj->y_out + (size_t)h * d_v;
        if (dj->use_sigmoid_gate) {
            for (uint32_t j = 0; j < d_v; j++) {
                y_dst[j] = norm_h[j] * dsp_sigmoid(z_src[j]);
            }
        } else {
            for (uint32_t j = 0; j < d_v; j++) {
                y_dst[j] = norm_h[j] * dsp_silu(z_src[j]);
            }
        }
    }
}

// Pure-HVX 4-thread BATCHED Gated DeltaNet across B tokens!
// Outer loop over heads h0..h1, inner loop over tokens 0..batch-1 so each head's 64 KB
// state matrix stays 100% L2-resident across all B tokens (8x less state DRAM traffic!).
__attribute__((noinline))
static void run_deltanet_batch_slice(uint32_t tid) {
    const deltanet_job_t *dj = &g_ctx.dn_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t n_vh = dj->n_v_heads;
    uint32_t n_kh = dj->n_k_heads;
    uint32_t d_k = dj->d_k;
    uint32_t d_v = dj->d_v;
    uint32_t qk_dim = n_kh * d_k;
    uint32_t batch = dj->batch;
    uint32_t qkv_stride = dj->qkv_stride;
    uint32_t z_stride = dj->z_stride;
    uint32_t ab_stride = dj->ab_stride;
    uint32_t chunk = (n_vh + nt - 1u) / nt;
    uint32_t h0 = tid * chunk;
    uint32_t h1 = h0 + chunk;
    if (h0 >= n_vh) return;
    if (h1 > n_vh) h1 = n_vh;

    float q_scale = 1.0f / dsp_sqrtf((float)d_k);
    HVX_Vector v_zero = Q6_V_vzero();

    float qn[128] __attribute__((aligned(128)));
    float kn[128] __attribute__((aligned(128)));
    float out_h[128] __attribute__((aligned(128)));
    float norm_h[128] __attribute__((aligned(128)));

    for (uint32_t h = h0; h < h1; h++) {
        uint32_t kh = h % n_kh;
        HVX_Vector *s_base = (HVX_Vector *)(dj->s_state + (size_t)h * d_k * d_v);
        float ssm_a_h = dj->ssm_a[h];
        float dt_bias_h = dj->ssm_dt_bias[h];

        for (uint32_t t = 0; t < batch; t++) {
            const float *qkv_t = dj->q_all + (size_t)t * qkv_stride;
            const float *q_src = qkv_t + (size_t)kh * d_k;
            const float *k_src = qkv_t + (size_t)qk_dim + (size_t)kh * d_k;
            const float *v_src = qkv_t + (size_t)(2u * qk_dim) + (size_t)h * d_v;
            const float *z_src = dj->z_all + (size_t)t * z_stride + (size_t)h * d_v;

            float q_sq = 0.0f, k_sq = 0.0f;
            for (uint32_t i = 0; i < d_k; i++) {
                q_sq += q_src[i] * q_src[i];
                k_sq += k_src[i] * k_src[i];
            }
            float q_inv = q_scale / dsp_sqrtf(q_sq + 1e-6f);
            float k_inv = 1.0f / dsp_sqrtf(k_sq + 1e-6f);
            for (uint32_t i = 0; i < d_k; i++) {
                qn[i] = q_src[i] * q_inv;
                kn[i] = k_src[i] * k_inv;
            }

            float alpha_ht = dj->alpha[(size_t)t * ab_stride + h];
            float beta_ht  = dj->beta_raw[(size_t)t * ab_stride + h];
            float g = ssm_a_h * dsp_softplus(alpha_ht + dt_bias_h);
            union { float f; int32_t i; } u_dec = { dsp_expf_fast(g) };
            union { float f; int32_t i; } u_bet = { dsp_sigmoid_fast(beta_ht) };
            HVX_Vector v_dec = Q6_V_vsplat_R(u_dec.i);
            HVX_Vector v_bet = Q6_V_vsplat_R(u_bet.i);

            HVX_Vector r0 = v_zero, r1 = v_zero, r2 = v_zero, r3 = v_zero;
            for (uint32_t i = 0; i < d_k; i++) {
                HVX_Vector *sr = s_base + (i << 2);
                union { float f; int32_t i; } uk = { kn[i] };
                HVX_Vector v_ki = Q6_V_vsplat_R(uk.i);
                HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(sr[0], v_dec));
                HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(sr[1], v_dec));
                HVX_Vector s2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(sr[2], v_dec));
                HVX_Vector s3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(sr[3], v_dec));
                sr[0] = s0; sr[1] = s1; sr[2] = s2; sr[3] = s3;
                r0 = Q6_Vqf32_vadd_Vqf32Vqf32(r0, Q6_Vqf32_vmpy_VsfVsf(s0, v_ki));
                r1 = Q6_Vqf32_vadd_Vqf32Vqf32(r1, Q6_Vqf32_vmpy_VsfVsf(s1, v_ki));
                r2 = Q6_Vqf32_vadd_Vqf32Vqf32(r2, Q6_Vqf32_vmpy_VsfVsf(s2, v_ki));
                r3 = Q6_Vqf32_vadd_Vqf32Vqf32(r3, Q6_Vqf32_vmpy_VsfVsf(s3, v_ki));
            }

            const HVX_Vector *vv = (const HVX_Vector *)v_src;
            HVX_Vector u0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_bet, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vv[0], Q6_Vsf_equals_Vqf32(r0)))));
            HVX_Vector u1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_bet, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vv[1], Q6_Vsf_equals_Vqf32(r1)))));
            HVX_Vector u2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_bet, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vv[2], Q6_Vsf_equals_Vqf32(r2)))));
            HVX_Vector u3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_bet, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vv[3], Q6_Vsf_equals_Vqf32(r3)))));

            HVX_Vector o0 = v_zero, o1 = v_zero, o2 = v_zero, o3 = v_zero;
            for (uint32_t i = 0; i < d_k; i++) {
                HVX_Vector *sr = s_base + (i << 2);
                union { float f; int32_t i; } uk = { kn[i] };
                union { float f; int32_t i; } uq = { qn[i] };
                HVX_Vector v_ki = Q6_V_vsplat_R(uk.i);
                HVX_Vector v_qi = Q6_V_vsplat_R(uq.i);
                HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_ki, u0), sr[0]));
                HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_ki, u1), sr[1]));
                HVX_Vector s2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_ki, u2), sr[2]));
                HVX_Vector s3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_ki, u3), sr[3]));
                sr[0] = s0; sr[1] = s1; sr[2] = s2; sr[3] = s3;
                o0 = Q6_Vqf32_vadd_Vqf32Vqf32(o0, Q6_Vqf32_vmpy_VsfVsf(s0, v_qi));
                o1 = Q6_Vqf32_vadd_Vqf32Vqf32(o1, Q6_Vqf32_vmpy_VsfVsf(s1, v_qi));
                o2 = Q6_Vqf32_vadd_Vqf32Vqf32(o2, Q6_Vqf32_vmpy_VsfVsf(s2, v_qi));
                o3 = Q6_Vqf32_vadd_Vqf32Vqf32(o3, Q6_Vqf32_vmpy_VsfVsf(s3, v_qi));
            }

            HVX_Vector *ov = (HVX_Vector *)out_h;
            ov[0] = Q6_Vsf_equals_Vqf32(o0);
            ov[1] = Q6_Vsf_equals_Vqf32(o1);
            ov[2] = Q6_Vsf_equals_Vqf32(o2);
            ov[3] = Q6_Vsf_equals_Vqf32(o3);

            dsp_rmsnorm(out_h, dj->ssm_norm, d_v, dj->eps, norm_h);
            float *y_dst = dj->y_out + (size_t)t * z_stride + (size_t)h * d_v;
            if (dj->use_sigmoid_gate) {
                for (uint32_t j = 0; j < d_v; j++) {
                    y_dst[j] = norm_h[j] * dsp_sigmoid_fast(z_src[j]);
                }
            } else {
                for (uint32_t j = 0; j < d_v; j++) {
                    y_dst[j] = norm_h[j] * dsp_silu_fast(z_src[j]);
                }
            }
        }
    }
}

// Pure-HVX Q4_G32 GEMV dispatcher: ZERO stack spills, ZERO memcpy, ZERO store-load stalls!
static void run_q4_gemv_slice(uint32_t tid) {
    const gemv_job_t *job = &g_ctx.job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = job->rows;
    uint32_t cols = job->cols;
    uint32_t chunk = (rows + nt - 1u) / nt;
    uint32_t r0 = tid * chunk;
    uint32_t r1 = r0 + chunk;
    if (r0 >= rows) return;
    if (r1 > rows) r1 = rows;

    const HVX_Vector *x_lo_v = (const HVX_Vector *)g_ctx.x_lo;
    const HVX_Vector *x_hi_v = (const HVX_Vector *)g_ctx.x_hi;
    const HVX_Vector *x_sc_hf_v = (const HVX_Vector *)g_ctx.x_sc_hf;
    const HVX_Vector *x_sum_v = (const HVX_Vector *)g_ctx.x_sum_x8;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];

    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_4  = Q6_Vh_vsplat_R(4);
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    uint32_t n_hvx = cols >> 8;
    uint32_t n_blk64 = n_hvx >> 3;
    uint32_t rem_hvx = n_hvx & 7u;
    uint32_t rem_u64 = rem_hvx << 1;
    uint32_t row_stride = job->row_stride;
    uint32_t aligned_q = (row_stride == 0) ? 1u : 0u;

    if (row_stride == 0 && rem_hvx == 0u) {
        if (n_blk64 == 1u) {
            run_q4_gemv_soa_2048(job->qs_all, job->sc_all, job->out, r0, r1);
        } else {
            run_q4_gemv_soa_blk64(job->qs_all, job->sc_all, job->out, r0, r1, n_blk64);
        }
        return;
    }

    HVX_Vector v_tail_mask = v_zero;
    if (rem_hvx > 0) {
        *(HVX_Vector *)sc_pad64 = v_zero;
        for (uint32_t k = 0; k < rem_u64; k++) sc_pad64[k] = ~0ULL;
        v_tail_mask = *(const HVX_Vector *)sc_pad64;
    }

    uint32_t r1_fast = r1;
    if (rem_hvx > 0 && r1_fast == rows) {
        uint32_t row_sc_bytes = n_groups * 2u;
        // hvx_load_unaligned reads two 128B-aligned vectors (up to 255B past ptr); guard 256B!
        uint32_t tail_safe = (256u + row_sc_bytes - 1u) / row_sc_bytes;
        uint32_t limit = (rows > tail_safe) ? (rows - tail_safe) : 0u;
        if (r1_fast > limit) r1_fast = (limit > r0) ? limit : r0;
    }

    uint32_t r = r0;
    if (row_stride == 0 && cols == 2560u && r1_fast > r0) {
        run_q4_gemv_soa_2560(job->qs_all, job->sc_all, job->out, r0, r1_fast, v_tail_mask);
        r = r1_fast;
    } else if (row_stride == 0 && cols == 1536u && r1_fast > r0) {
        run_q4_gemv_soa_1536(job->qs_all, job->sc_all, job->out, r0, r1_fast, v_tail_mask);
        r = r1_fast;
    } else if (row_stride == 0 && cols == 256u && r1_fast > r0) {
        run_q4_gemv_soa_256(job->qs_all, job->sc_all, job->out, r0, r1_fast, v_tail_mask);
        r = r1_fast;
    } else if (row_stride == 0 && rem_hvx == 4u && r1_fast > r0) {
        run_q4_gemv_soa_tail4(job->qs_all, job->sc_all, job->out, r0, r1_fast, n_blk64, v_tail_mask);
        r = r1_fast;
    }

    for (; r < r1; r++) {
        const uint8_t *q_row;
        const uint16_t *s_row;
        if (row_stride == 0) {
            q_row = job->qs_all + (size_t)r * q_stride;
            s_row = job->sc_all + (size_t)r * n_groups;
        } else {
            const uint8_t *base = job->qs_all + (size_t)r * row_stride;
            q_row = base;
            s_row = (const uint16_t *)(base + q_stride);
        }

        HVX_Vector acc_qf32 = v_zero;
        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            acc_qf32 = hvx_accum_sb64(
                acc_qf32, q_row + (b << 7), s_row + (sb << 6), aligned_q,
                x_lo_v + b, x_hi_v + b, x_sum_v[sb * 2], x_sum_v[sb * 2 + 1], x_sc_hf_v[sb], v_0f, v_4
            );
        }

        if (rem_hvx > 0) {
            uint32_t b = n_blk64 << 3;
            HVX_Vector w_sc_hf;
            if (r < r1_fast) {
                w_sc_hf = Q6_V_vand_VV(hvx_load_unaligned(s_row + (n_blk64 << 6)), v_tail_mask);
            } else {
                *(HVX_Vector *)sc_pad64 = v_zero;
                const uint64_t *s_tail64 = (const uint64_t *)(s_row + (n_blk64 << 6));
                for (uint32_t k = 0; k < rem_u64; k++) sc_pad64[k] = s_tail64[k];
                w_sc_hf = *(const HVX_Vector *)sc_pad64;
            }
            acc_qf32 = hvx_accum_tail_gen(
                acc_qf32, q_row + (b << 7), w_sc_hf, rem_hvx, aligned_q,
                x_lo_v + b, x_hi_v + b, x_sum_v[n_blk64 * 2], x_sum_v[n_blk64 * 2 + 1], x_sc_hf_v[n_blk64],
                v_0f, v_4, v_zero
            );
        }

        job->out[r] = hvx_reduce_qf32_scalar(acc_qf32);
    }
}

static inline float dsp_f16_to_f32_reg(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    uint32_t u;
    if (e == 0u) {
        if (m == 0u) {
            u = s;
        } else {
            int32_t exp = 1;
            while ((m & 0x400u) == 0u) { m <<= 1; exp--; }
            m &= 0x3ffu;
            u = s | ((uint32_t)(exp + 112) << 23) | (m << 13);
        }
    } else if (e == 31u) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    union { uint32_t u; float f; } v = { u };
    return v.f;
}

// Quantize float x[0..cols] (cols multiple of 512) into HVX-native Q2_K superblock-pair format.
static void quantize_act_q2k(
    const float *x, uint32_t cols,
    HVX_Vector *x_vec_out, HVX_Vector *x_sc_out, HVX_Vector *x_msum_out
) {
    uint32_t n_groups = cols >> 5;
    int8_t q_lin[2048];
    float  sc_g[64];
    int32_t sum16[128];

    for (uint32_t g = 0; g < n_groups; g++) {
        const float *blk = x + (g << 5);
        float amax = 0.0f;
        for (uint32_t i = 0; i < 32; i++) {
            float v = blk[i];
            if (v < 0.0f) v = -v;
            if (v > amax) amax = v;
        }
        float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
        float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
        sc_g[g] = scale;
        int8_t *dst = q_lin + (g << 5);
        int32_t s0 = 0, s1 = 0;
        for (uint32_t i = 0; i < 16; i++) {
            float v0 = blk[i] * inv;
            int32_t q0 = (int32_t)(v0 >= 0.0f ? (v0 + 0.5f) : (v0 - 0.5f));
            if (q0 > 127) q0 = 127;
            if (q0 < -127) q0 = -127;
            dst[i] = (int8_t)q0;
            s0 += q0;

            float v1 = blk[i + 16] * inv;
            int32_t q1 = (int32_t)(v1 >= 0.0f ? (v1 + 0.5f) : (v1 - 0.5f));
            if (q1 > 127) q1 = 127;
            if (q1 < -127) q1 = -127;
            dst[i + 16] = (int8_t)q1;
            s1 += q1;
        }
        sum16[g * 2u + 0u] = s0;
        sum16[g * 2u + 1u] = s1;
    }

    uint32_t n_pairs = cols >> 9; // cols / 512
    for (uint32_t p = 0; p < n_pairs; p++) {
        uint32_t g_sb0 = (p * 2u) * 8u;
        uint32_t g_sb1 = (p * 2u + 1u) * 8u;
        float *sc_dst = (float *)&x_sc_out[p];
        float *ms_dst = (float *)&x_msum_out[p];
        for (uint32_t j = 0; j < 4; j++) {
            uint32_t g00 = g_sb0 + j;
            uint32_t g01 = g_sb0 + 4u + j;
            uint32_t g10 = g_sb1 + j;
            uint32_t g11 = g_sb1 + 4u + j;

            int8_t *xv = (int8_t *)&x_vec_out[p * 4u + j];
            __builtin_memcpy(xv +  0, q_lin + (g00 << 5), 32);
            __builtin_memcpy(xv + 32, q_lin + (g01 << 5), 32);
            __builtin_memcpy(xv + 64, q_lin + (g10 << 5), 32);
            __builtin_memcpy(xv + 96, q_lin + (g11 << 5), 32);

            uint32_t lane = j * 8u;
            sc_dst[lane + 0u] = sc_g[g00]; sc_dst[lane + 1u] = sc_g[g00];
            sc_dst[lane + 2u] = sc_g[g01]; sc_dst[lane + 3u] = sc_g[g01];
            sc_dst[lane + 4u] = sc_g[g10]; sc_dst[lane + 5u] = sc_g[g10];
            sc_dst[lane + 6u] = sc_g[g11]; sc_dst[lane + 7u] = sc_g[g11];

            ms_dst[lane + 0u] = (float)sum16[g00 * 2u + 0u] * sc_g[g00];
            ms_dst[lane + 1u] = (float)sum16[g00 * 2u + 1u] * sc_g[g00];
            ms_dst[lane + 2u] = (float)sum16[g01 * 2u + 0u] * sc_g[g01];
            ms_dst[lane + 3u] = (float)sum16[g01 * 2u + 1u] * sc_g[g01];
            ms_dst[lane + 4u] = (float)sum16[g10 * 2u + 0u] * sc_g[g10];
            ms_dst[lane + 5u] = (float)sum16[g10 * 2u + 1u] * sc_g[g10];
            ms_dst[lane + 6u] = (float)sum16[g11 * 2u + 0u] * sc_g[g11];
            ms_dst[lane + 7u] = (float)sum16[g11 * 2u + 1u] * sc_g[g11];
        }
    }
}

static inline HVX_Vector hvx_q2_dot8(HVX_Vector w_u8, HVX_Vector x_s8) {
    HVX_Vector d = Q6_Vw_vrmpy_VubVb(w_u8, x_s8);
    d = Q6_Vw_vadd_VwVw(d, Q6_V_vror_VR(d, 4));
    d = Q6_Vw_vadd_VwVw(d, Q6_V_vror_VR(d, 8));
    return d;
}

// Pure-HVX lossless Q2_K row dot product (processes 512 weights = 2 superblocks per loop iteration!).
static inline float hvx_q2k_dot_row(
    const uint8_t *row_bytes,
    uint32_t n_pairs,
    const HVX_Vector *x_vec,
    const HVX_Vector *x_sc,
    const HVX_Vector *x_msum,
    HVX_VectorPred q_lo64,
    HVX_VectorPred q_sb1,
    HVX_Vector v_03,
    HVX_Vector v_0f_w,
    HVX_Vector v_zero
) {
    HVX_Vector acc = v_zero;
    uint16_t sc_ord[64] __attribute__((aligned(128))); // only first 16 u16 (32B) used; 128B avoids unaligned read

    for (uint32_t p = 0; p < n_pairs; p++) {
        const uint8_t *blk0 = row_bytes + (size_t)(p * 2u) * 84u;
        const uint8_t *blk1 = blk0 + 84u;

        HVX_Vector raw0 = hvx_load_unaligned(blk0 + 16);
        HVX_Vector raw1 = hvx_load_unaligned(blk1 + 16);
        HVX_Vector v_qs = Q6_V_vmux_QVV(q_lo64, raw0, Q6_V_vror_VR(raw1, 64));

        HVX_Vector w0 = Q6_V_vand_VV(v_qs, v_03);
        HVX_Vector w1 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(v_qs, 2), v_03);
        HVX_Vector w2 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(v_qs, 4), v_03);
        HVX_Vector w3 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(v_qs, 6), v_03);

        const HVX_Vector *xp = x_vec + (p << 2);
        HVX_Vector d0 = hvx_q2_dot8(w0, xp[0]);
        HVX_Vector d1 = hvx_q2_dot8(w1, xp[1]);
        HVX_Vector d2 = hvx_q2_dot8(w2, xp[2]);
        HVX_Vector d3 = hvx_q2_dot8(w3, xp[3]);
        HVX_Vector dots32 = hvx_pack32_dots(d0, d1, d2, d3);

        const uint16_t *s0_16 = (const uint16_t *)blk0;
        const uint16_t *s1_16 = (const uint16_t *)blk1;
        sc_ord[0]  = s0_16[0]; sc_ord[1]  = s0_16[4]; sc_ord[2]  = s1_16[0]; sc_ord[3]  = s1_16[4];
        sc_ord[4]  = s0_16[1]; sc_ord[5]  = s0_16[5]; sc_ord[6]  = s1_16[1]; sc_ord[7]  = s1_16[5];
        sc_ord[8]  = s0_16[2]; sc_ord[9]  = s0_16[6]; sc_ord[10] = s1_16[2]; sc_ord[11] = s1_16[6];
        sc_ord[12] = s0_16[3]; sc_ord[13] = s0_16[7]; sc_ord[14] = s1_16[3]; sc_ord[15] = s1_16[7];

        HVX_Vector sc_raw = *(const HVX_Vector *)sc_ord;
        HVX_Vector sc_uh = Q6_V_lo_W(Q6_Wuh_vunpack_Vub(sc_raw));
        HVX_Vector sc_uw = Q6_V_lo_W(Q6_Wuw_vunpack_Vuh(sc_uh));
        HVX_Vector sc_sf = Q6_Vsf_equals_Vw(Q6_V_vand_VV(sc_uw, v_0f_w));
        HVX_Vector mn_sf = Q6_Vsf_equals_Vw(Q6_Vw_vasr_VwR(sc_uw, 4));

        union { float f; int32_t i; } u_d0  = { dsp_f16_to_f32_reg(*(const uint16_t *)(blk0 + 80)) };
        union { float f; int32_t i; } u_dm0 = { dsp_f16_to_f32_reg(*(const uint16_t *)(blk0 + 82)) };
        union { float f; int32_t i; } u_d1  = { dsp_f16_to_f32_reg(*(const uint16_t *)(blk1 + 80)) };
        union { float f; int32_t i; } u_dm1 = { dsp_f16_to_f32_reg(*(const uint16_t *)(blk1 + 82)) };

        HVX_Vector v_d  = Q6_V_vmux_QVV(q_sb1, Q6_V_vsplat_R(u_d1.i),  Q6_V_vsplat_R(u_d0.i));
        HVX_Vector v_dm = Q6_V_vmux_QVV(q_sb1, Q6_V_vsplat_R(u_dm1.i), Q6_V_vsplat_R(u_dm0.i));

        HVX_Vector dots_xsc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(dots32), x_sc[p]));
        HVX_Vector d_sc     = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_d, sc_sf));
        HVX_Vector dm_mn    = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_dm, mn_sf));

        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(d_sc, dots_xsc));
        acc = Q6_Vqf32_vsub_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(dm_mn, x_msum[p]));
    }
    return hvx_reduce_qf32_scalar(acc);
}

// Quantize float x[0..cols] (cols multiple of 256) into HVX-native Q4_K superblock layout.
static void quantize_act_q4k(
    const float *x, uint32_t cols,
    HVX_Vector *x_lo_out, HVX_Vector *x_hi_out, float *x_sc_out, float *x_msum_out
) {
    uint32_t n_groups = cols >> 5;
    int8_t q_lin[2048];
    for (uint32_t g = 0; g < n_groups; g++) {
        const float *blk = x + (g << 5);
        float amax = 0.0f;
        for (uint32_t i = 0; i < 32; i++) {
            float v = blk[i];
            if (v < 0.0f) v = -v;
            if (v > amax) amax = v;
        }
        float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
        float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
        x_sc_out[g] = scale;
        int8_t *dst = q_lin + (g << 5);
        int32_t s = 0;
        for (uint32_t i = 0; i < 32; i++) {
            float v0 = blk[i] * inv;
            int32_t q0 = (int32_t)(v0 >= 0.0f ? (v0 + 0.5f) : (v0 - 0.5f));
            if (q0 > 127) q0 = 127;
            if (q0 < -127) q0 = -127;
            dst[i] = (int8_t)q0;
            s += q0;
        }
        x_msum_out[g] = (float)s * scale;
    }
    uint32_t n_sb = cols >> 8;
    for (uint32_t sb = 0; sb < n_sb; sb++) {
        int8_t *lo = (int8_t *)&x_lo_out[sb];
        int8_t *hi = (int8_t *)&x_hi_out[sb];
        uint32_t gb = sb * 8u;
        for (uint32_t c = 0; c < 4; c++) {
            __builtin_memcpy(lo + c * 32u, q_lin + ((gb + 2u * c) << 5), 32);
            __builtin_memcpy(hi + c * 32u, q_lin + ((gb + 2u * c + 1u) << 5), 32);
        }
    }
}

// Pure-HVX lossless Q4_K row dot product (144 B = 1 single 128B HVX load per 256 weights!).
static inline float hvx_q4k_dot_row(
    const uint8_t *row_bytes,
    uint32_t n_sb,
    const HVX_Vector *x_lo,
    const HVX_Vector *x_hi,
    const float *x_sc,
    const float *x_msum,
    HVX_Vector v_0f
) {
    float acc = 0.0f;
    for (uint32_t sb = 0; sb < n_sb; sb++) {
        const uint8_t *blk = row_bytes + (size_t)sb * 144u;
        float d    = dsp_f16_to_f32_reg(*(const uint16_t *)(blk + 0));
        float dmin = dsp_f16_to_f32_reg(*(const uint16_t *)(blk + 2));
        const uint8_t *sc_b = blk + 4;

        HVX_Vector qs = hvx_load_unaligned(blk + 16);
        HVX_Vector w_lo = Q6_V_vand_VV(qs, v_0f);
        HVX_Vector w_hi = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(qs, 4), v_0f);

        HVX_Vector d_lo = Q6_Vw_vrmpy_VubVb(w_lo, x_lo[sb]);
        HVX_Vector d_hi = Q6_Vw_vrmpy_VubVb(w_hi, x_hi[sb]);
        d_lo = Q6_Vw_vadd_VwVw(d_lo, Q6_V_vror_VR(d_lo, 4));
        d_hi = Q6_Vw_vadd_VwVw(d_hi, Q6_V_vror_VR(d_hi, 4));
        d_lo = Q6_Vw_vadd_VwVw(d_lo, Q6_V_vror_VR(d_lo, 8));
        d_hi = Q6_Vw_vadd_VwVw(d_hi, Q6_V_vror_VR(d_hi, 8));
        d_lo = Q6_Vw_vadd_VwVw(d_lo, Q6_V_vror_VR(d_lo, 16));
        d_hi = Q6_Vw_vadd_VwVw(d_hi, Q6_V_vror_VR(d_hi, 16));

        uint32_t gb = sb * 8u;
        for (uint32_t c = 0; c < 4u; c++) {
            uint32_t j0 = c * 2u;
            uint32_t j1 = j0 + 1u;
            uint32_t s0, m0, s1, m1;
            if (j0 < 4u) {
                s0 = sc_b[j0] & 63u;
                m0 = sc_b[j0 + 4u] & 63u;
                s1 = sc_b[j1] & 63u;
                m1 = sc_b[j1 + 4u] & 63u;
            } else {
                s0 = (sc_b[j0 + 4u] & 0x0fu) | ((sc_b[j0 - 4u] >> 6u) << 4u);
                m0 = (sc_b[j0 + 4u] >> 4u)   | ((sc_b[j0] >> 6u) << 4u);
                s1 = (sc_b[j1 + 4u] & 0x0fu) | ((sc_b[j1 - 4u] >> 6u) << 4u);
                m1 = (sc_b[j1 + 4u] >> 4u)   | ((sc_b[j1] >> 6u) << 4u);
            }
            int32_t dot0 = Q6_R_vextract_VR(d_lo, (int)(c * 32u));
            int32_t dot1 = Q6_R_vextract_VR(d_hi, (int)(c * 32u));
            acc += (d * (float)s0 * (float)dot0) * x_sc[gb + j0] - (dmin * (float)m0) * x_msum[gb + j0];
            acc += (d * (float)s1 * (float)dot1) * x_sc[gb + j1] - (dmin * (float)m1) * x_msum[gb + j1];
        }
    }
    return acc;
}

// 4-HVX parallel Top-8 mixed Q2_K / Q4_K MoE experts (2 experts per HVX thread, zero barriers!).
__attribute__((noinline))
static void run_q2k_experts_slice(uint32_t tid) {
    const q2k_experts_job_t *ej = &g_ctx.q2k_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t top_k = ej->top_k;
    uint32_t hs = ej->hs;
    uint32_t inter = ej->inter;
    uint32_t hs_pairs = hs >> 9;
    uint32_t in_pairs = inter >> 9;
    uint32_t hs_sb = hs >> 8;
    uint32_t in_sb = inter >> 8;
    uint32_t g_stride = ej->gate_is_q4k ? (hs_sb * 144u) : (hs_sb * 84u);
    uint32_t u_stride = ej->up_is_q4k   ? (hs_sb * 144u) : (hs_sb * 84u);
    uint32_t d_stride = ej->down_is_q4k ? (in_sb * 144u) : (in_sb * 84u);

    float *thr_acc = ej->thr_out[tid];
    for (uint32_t d = 0; d < hs; d++) thr_acc[d] = 0.0f;

    HVX_Vector v_03   = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_0f_b = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_0f_w = Q6_V_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_VectorPred q_lo64 = Q6_Q_vsetq_R(64);
    int32_t sb1_init[32] __attribute__((aligned(128)));
    for (uint32_t i = 0; i < 32; i++) sb1_init[i] = (i & 4u) ? 1 : 0;
    HVX_VectorPred q_sb1 = Q6_Q_vcmp_gt_VwVw(*(const HVX_Vector *)sb1_init, v_zero);

    float inter_buf[512] __attribute__((aligned(128)));
    HVX_Vector in_vec[4]  __attribute__((aligned(128)));
    HVX_Vector in_sc[1]   __attribute__((aligned(128)));
    HVX_Vector in_msum[1] __attribute__((aligned(128)));
    HVX_Vector in_q4_lo[2] __attribute__((aligned(128)));
    HVX_Vector in_q4_hi[2] __attribute__((aligned(128)));
    float in_q4_sc[16], in_q4_ms[16];

    for (uint32_t k = tid; k < top_k; k += nt) {
        const uint8_t *base = (const uint8_t *)(uintptr_t)ej->exp_dsp_va[k];
        const uint8_t *gate_b = base;
        const uint8_t *up_b   = base + ej->gate_bytes;
        const uint8_t *down_b = up_b + ej->up_bytes;
        float w_k = ej->top_w[k];

        for (uint32_t r = 0; r < inter; r++) {
            if ((r & 7u) == 0u && r + 8u < inter) {
                l2fetch_1d(gate_b + (size_t)(r + 8u) * g_stride, 8u * g_stride);
            } else if ((r & 7u) == 4u && r + 4u < inter) {
                l2fetch_1d(up_b + (size_t)(r + 4u) * u_stride, 8u * u_stride);
            }
            float gv = ej->gate_is_q4k
                ? hvx_q4k_dot_row(gate_b + (size_t)r * g_stride, hs_sb, g_q4k_x_lo, g_q4k_x_hi, g_q4k_x_sc, g_q4k_x_msum, v_0f_b)
                : hvx_q2k_dot_row(gate_b + (size_t)r * g_stride, hs_pairs, g_q2k_x_vec, g_q2k_x_sc, g_q2k_x_msum, q_lo64, q_sb1, v_03, v_0f_w, v_zero);
            float uv = ej->up_is_q4k
                ? hvx_q4k_dot_row(up_b + (size_t)r * u_stride, hs_sb, g_q4k_x_lo, g_q4k_x_hi, g_q4k_x_sc, g_q4k_x_msum, v_0f_b)
                : hvx_q2k_dot_row(up_b + (size_t)r * u_stride, hs_pairs, g_q2k_x_vec, g_q2k_x_sc, g_q2k_x_msum, q_lo64, q_sb1, v_03, v_0f_w, v_zero);
            inter_buf[r] = dsp_silu(gv) * uv;
        }

        if (ej->down_is_q4k) {
            quantize_act_q4k(inter_buf, inter, in_q4_lo, in_q4_hi, in_q4_sc, in_q4_ms);
        } else {
            quantize_act_q2k(inter_buf, inter, in_vec, in_sc, in_msum);
        }

        for (uint32_t r = 0; r < hs; r++) {
            if ((r & 15u) == 0u && r + 16u < hs) {
                l2fetch_1d(down_b + (size_t)(r + 16u) * d_stride, 16u * d_stride);
            }
            float dv = ej->down_is_q4k
                ? hvx_q4k_dot_row(down_b + (size_t)r * d_stride, in_sb, in_q4_lo, in_q4_hi, in_q4_sc, in_q4_ms, v_0f_b)
                : hvx_q2k_dot_row(down_b + (size_t)r * d_stride, in_pairs, in_vec, in_sc, in_msum, q_lo64, q_sb1, v_03, v_0f_w, v_zero);
            thr_acc[r] += w_k * dv;
        }
    }
}

// Unpack every 128B Q4 weight vector & f16 scale vector ONCE and accumulate across 4 tokens in HVX registers!
// Peak live HVX regs <= 22 / 32 (ZERO stack spills!).
static inline void hvx_accum_sb64_x4(
    HVX_Vector *a0, HVX_Vector *a1, HVX_Vector *a2, HVX_Vector *a3,
    const uint8_t *q_ptr, const uint16_t *s_ptr, uint32_t aligned_q,
    const HVX_Vector *xl0, const HVX_Vector *xh0, HVX_Vector xsum0_lo, HVX_Vector xsum0_hi, HVX_Vector xsc0,
    const HVX_Vector *xl1, const HVX_Vector *xh1, HVX_Vector xsum1_lo, HVX_Vector xsum1_hi, HVX_Vector xsc1,
    const HVX_Vector *xl2, const HVX_Vector *xh2, HVX_Vector xsum2_lo, HVX_Vector xsum2_hi, HVX_Vector xsc2,
    const HVX_Vector *xl3, const HVX_Vector *xh3, HVX_Vector xsum3_lo, HVX_Vector xsum3_hi, HVX_Vector xsc3,
    HVX_Vector v_0f, HVX_Vector v_4
) {
    const HVX_Vector *qv = (const HVX_Vector *)q_ptr;
    HVX_Vector p, v_lo, v_hi;
    HVX_Vector d0, d1, d2, d3, e0_0, e0_1, e0_2, e0_3;

    // k = 0
    p = aligned_q ? qv[0] : hvx_load_unaligned(q_ptr + 0);
    v_lo = Q6_V_vand_VV(p, v_0f);
    v_hi = Q6_V_vand_VV(Q6_Vh_vlsr_VhVh(p, v_4), v_0f);
    d0 = hvx_q4_dot8_unpacked(v_lo, v_hi, xl0[0], xh0[0]);
    d1 = hvx_q4_dot8_unpacked(v_lo, v_hi, xl1[0], xh1[0]);
    d2 = hvx_q4_dot8_unpacked(v_lo, v_hi, xl2[0], xh2[0]);
    d3 = hvx_q4_dot8_unpacked(v_lo, v_hi, xl3[0], xh3[0]);

    // k = 1 -> pair into e0
    p = aligned_q ? qv[1] : hvx_load_unaligned(q_ptr + 128);
    v_lo = Q6_V_vand_VV(p, v_0f);
    v_hi = Q6_V_vand_VV(Q6_Vh_vlsr_VhVh(p, v_4), v_0f);
    e0_0 = Q6_V_lo_W(Q6_W_vdeal_VVR(hvx_q4_dot8_unpacked(v_lo, v_hi, xl0[1], xh0[1]), d0, -4));
    e0_1 = Q6_V_lo_W(Q6_W_vdeal_VVR(hvx_q4_dot8_unpacked(v_lo, v_hi, xl1[1], xh1[1]), d1, -4));
    e0_2 = Q6_V_lo_W(Q6_W_vdeal_VVR(hvx_q4_dot8_unpacked(v_lo, v_hi, xl2[1], xh2[1]), d2, -4));
    e0_3 = Q6_V_lo_W(Q6_W_vdeal_VVR(hvx_q4_dot8_unpacked(v_lo, v_hi, xl3[1], xh3[1]), d3, -4));

    // k = 2
    p = aligned_q ? qv[2] : hvx_load_unaligned(q_ptr + 256);
    v_lo = Q6_V_vand_VV(p, v_0f);
    v_hi = Q6_V_vand_VV(Q6_Vh_vlsr_VhVh(p, v_4), v_0f);
    d0 = hvx_q4_dot8_unpacked(v_lo, v_hi, xl0[2], xh0[2]);
    d1 = hvx_q4_dot8_unpacked(v_lo, v_hi, xl1[2], xh1[2]);
    d2 = hvx_q4_dot8_unpacked(v_lo, v_hi, xl2[2], xh2[2]);
    d3 = hvx_q4_dot8_unpacked(v_lo, v_hi, xl3[2], xh3[2]);

    // k = 3 -> pack dl0..dl3
    p = aligned_q ? qv[3] : hvx_load_unaligned(q_ptr + 384);
    v_lo = Q6_V_vand_VV(p, v_0f);
    v_hi = Q6_V_vand_VV(Q6_Vh_vlsr_VhVh(p, v_4), v_0f);
    HVX_Vector dl0 = Q6_Vw_vsub_VwVw(Q6_V_lo_W(Q6_W_vdeal_VVR(Q6_V_lo_W(Q6_W_vdeal_VVR(hvx_q4_dot8_unpacked(v_lo, v_hi, xl0[3], xh0[3]), d0, -4)), e0_0, -4)), xsum0_lo);
    HVX_Vector dl1 = Q6_Vw_vsub_VwVw(Q6_V_lo_W(Q6_W_vdeal_VVR(Q6_V_lo_W(Q6_W_vdeal_VVR(hvx_q4_dot8_unpacked(v_lo, v_hi, xl1[3], xh1[3]), d1, -4)), e0_1, -4)), xsum1_lo);
    HVX_Vector dl2 = Q6_Vw_vsub_VwVw(Q6_V_lo_W(Q6_W_vdeal_VVR(Q6_V_lo_W(Q6_W_vdeal_VVR(hvx_q4_dot8_unpacked(v_lo, v_hi, xl2[3], xh2[3]), d2, -4)), e0_2, -4)), xsum2_lo);
    HVX_Vector dl3 = Q6_Vw_vsub_VwVw(Q6_V_lo_W(Q6_W_vdeal_VVR(Q6_V_lo_W(Q6_W_vdeal_VVR(hvx_q4_dot8_unpacked(v_lo, v_hi, xl3[3], xh3[3]), d3, -4)), e0_3, -4)), xsum3_lo);

    // k = 4
    p = aligned_q ? qv[4] : hvx_load_unaligned(q_ptr + 512);
    v_lo = Q6_V_vand_VV(p, v_0f);
    v_hi = Q6_V_vand_VV(Q6_Vh_vlsr_VhVh(p, v_4), v_0f);
    d0 = hvx_q4_dot8_unpacked(v_lo, v_hi, xl0[4], xh0[4]);
    d1 = hvx_q4_dot8_unpacked(v_lo, v_hi, xl1[4], xh1[4]);
    d2 = hvx_q4_dot8_unpacked(v_lo, v_hi, xl2[4], xh2[4]);
    d3 = hvx_q4_dot8_unpacked(v_lo, v_hi, xl3[4], xh3[4]);

    // k = 5 -> pair into e0
    p = aligned_q ? qv[5] : hvx_load_unaligned(q_ptr + 640);
    v_lo = Q6_V_vand_VV(p, v_0f);
    v_hi = Q6_V_vand_VV(Q6_Vh_vlsr_VhVh(p, v_4), v_0f);
    e0_0 = Q6_V_lo_W(Q6_W_vdeal_VVR(hvx_q4_dot8_unpacked(v_lo, v_hi, xl0[5], xh0[5]), d0, -4));
    e0_1 = Q6_V_lo_W(Q6_W_vdeal_VVR(hvx_q4_dot8_unpacked(v_lo, v_hi, xl1[5], xh1[5]), d1, -4));
    e0_2 = Q6_V_lo_W(Q6_W_vdeal_VVR(hvx_q4_dot8_unpacked(v_lo, v_hi, xl2[5], xh2[5]), d2, -4));
    e0_3 = Q6_V_lo_W(Q6_W_vdeal_VVR(hvx_q4_dot8_unpacked(v_lo, v_hi, xl3[5], xh3[5]), d3, -4));

    // k = 6
    p = aligned_q ? qv[6] : hvx_load_unaligned(q_ptr + 768);
    v_lo = Q6_V_vand_VV(p, v_0f);
    v_hi = Q6_V_vand_VV(Q6_Vh_vlsr_VhVh(p, v_4), v_0f);
    d0 = hvx_q4_dot8_unpacked(v_lo, v_hi, xl0[6], xh0[6]);
    d1 = hvx_q4_dot8_unpacked(v_lo, v_hi, xl1[6], xh1[6]);
    d2 = hvx_q4_dot8_unpacked(v_lo, v_hi, xl2[6], xh2[6]);
    d3 = hvx_q4_dot8_unpacked(v_lo, v_hi, xl3[6], xh3[6]);

    // k = 7 -> pack dh0..dh3
    p = aligned_q ? qv[7] : hvx_load_unaligned(q_ptr + 896);
    v_lo = Q6_V_vand_VV(p, v_0f);
    v_hi = Q6_V_vand_VV(Q6_Vh_vlsr_VhVh(p, v_4), v_0f);
    HVX_Vector dh0 = Q6_Vw_vsub_VwVw(Q6_V_lo_W(Q6_W_vdeal_VVR(Q6_V_lo_W(Q6_W_vdeal_VVR(hvx_q4_dot8_unpacked(v_lo, v_hi, xl0[7], xh0[7]), d0, -4)), e0_0, -4)), xsum0_hi);
    HVX_Vector dh1 = Q6_Vw_vsub_VwVw(Q6_V_lo_W(Q6_W_vdeal_VVR(Q6_V_lo_W(Q6_W_vdeal_VVR(hvx_q4_dot8_unpacked(v_lo, v_hi, xl1[7], xh1[7]), d1, -4)), e0_1, -4)), xsum1_hi);
    HVX_Vector dh2 = Q6_Vw_vsub_VwVw(Q6_V_lo_W(Q6_W_vdeal_VVR(Q6_V_lo_W(Q6_W_vdeal_VVR(hvx_q4_dot8_unpacked(v_lo, v_hi, xl2[7], xh2[7]), d2, -4)), e0_2, -4)), xsum2_hi);
    HVX_Vector dh3 = Q6_Vw_vsub_VwVw(Q6_V_lo_W(Q6_W_vdeal_VVR(Q6_V_lo_W(Q6_W_vdeal_VVR(hvx_q4_dot8_unpacked(v_lo, v_hi, xl3[7], xh3[7]), d3, -4)), e0_3, -4)), xsum3_hi);

    // Load w_sc_hf ONCE and scale-accumulate all 4 tokens
    HVX_Vector w_sc_hf = hvx_load_unaligned(s_ptr);
    {
        HVX_VectorPair eo = Q6_W_vdeal_VVR(dh0, dl0, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, xsc0);
        *a0 = Q6_Vqf32_vadd_Vqf32Vqf32(*a0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        *a0 = Q6_Vqf32_vadd_Vqf32Vqf32(*a0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
    {
        HVX_VectorPair eo = Q6_W_vdeal_VVR(dh1, dl1, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, xsc1);
        *a1 = Q6_Vqf32_vadd_Vqf32Vqf32(*a1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        *a1 = Q6_Vqf32_vadd_Vqf32Vqf32(*a1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
    {
        HVX_VectorPair eo = Q6_W_vdeal_VVR(dh2, dl2, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, xsc2);
        *a2 = Q6_Vqf32_vadd_Vqf32Vqf32(*a2, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        *a2 = Q6_Vqf32_vadd_Vqf32Vqf32(*a2, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
    {
        HVX_VectorPair eo = Q6_W_vdeal_VVR(dh3, dl3, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, xsc3);
        *a3 = Q6_Vqf32_vadd_Vqf32Vqf32(*a3, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        *a3 = Q6_Vqf32_vadd_Vqf32Vqf32(*a3, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
}

static inline void hvx_accum_tail2_x4(
    HVX_Vector *a0, HVX_Vector *a1, HVX_Vector *a2, HVX_Vector *a3,
    const uint8_t *q_ptr, HVX_Vector w_sc_hf, uint32_t aligned_q,
    const HVX_Vector *xl0, const HVX_Vector *xh0, HVX_Vector xsum0, HVX_Vector xsc0,
    const HVX_Vector *xl1, const HVX_Vector *xh1, HVX_Vector xsum1, HVX_Vector xsc1,
    const HVX_Vector *xl2, const HVX_Vector *xh2, HVX_Vector xsum2, HVX_Vector xsc2,
    const HVX_Vector *xl3, const HVX_Vector *xh3, HVX_Vector xsum3, HVX_Vector xsc3,
    HVX_Vector v_0f, HVX_Vector v_4, HVX_Vector v_zero
) {
    const HVX_Vector *qv = (const HVX_Vector *)q_ptr;
    HVX_Vector p = aligned_q ? qv[0] : hvx_load_unaligned(q_ptr + 0);
    HVX_Vector v_lo = Q6_V_vand_VV(p, v_0f);
    HVX_Vector v_hi = Q6_V_vand_VV(Q6_Vh_vlsr_VhVh(p, v_4), v_0f);
    HVX_Vector d0 = hvx_q4_dot8_unpacked(v_lo, v_hi, xl0[0], xh0[0]);
    HVX_Vector d1 = hvx_q4_dot8_unpacked(v_lo, v_hi, xl1[0], xh1[0]);
    HVX_Vector d2 = hvx_q4_dot8_unpacked(v_lo, v_hi, xl2[0], xh2[0]);
    HVX_Vector d3 = hvx_q4_dot8_unpacked(v_lo, v_hi, xl3[0], xh3[0]);

    p = aligned_q ? qv[1] : hvx_load_unaligned(q_ptr + 128);
    v_lo = Q6_V_vand_VV(p, v_0f);
    v_hi = Q6_V_vand_VV(Q6_Vh_vlsr_VhVh(p, v_4), v_0f);
    HVX_Vector dl0 = Q6_Vw_vsub_VwVw(hvx_pack32_dots(d0, hvx_q4_dot8_unpacked(v_lo, v_hi, xl0[1], xh0[1]), v_zero, v_zero), xsum0);
    HVX_Vector dl1 = Q6_Vw_vsub_VwVw(hvx_pack32_dots(d1, hvx_q4_dot8_unpacked(v_lo, v_hi, xl1[1], xh1[1]), v_zero, v_zero), xsum1);
    HVX_Vector dl2 = Q6_Vw_vsub_VwVw(hvx_pack32_dots(d2, hvx_q4_dot8_unpacked(v_lo, v_hi, xl2[1], xh2[1]), v_zero, v_zero), xsum2);
    HVX_Vector dl3 = Q6_Vw_vsub_VwVw(hvx_pack32_dots(d3, hvx_q4_dot8_unpacked(v_lo, v_hi, xl3[1], xh3[1]), v_zero, v_zero), xsum3);

    {
        HVX_VectorPair eo = Q6_W_vdeal_VVR(v_zero, dl0, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, xsc0);
        *a0 = Q6_Vqf32_vadd_Vqf32Vqf32(*a0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        *a0 = Q6_Vqf32_vadd_Vqf32Vqf32(*a0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
    {
        HVX_VectorPair eo = Q6_W_vdeal_VVR(v_zero, dl1, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, xsc1);
        *a1 = Q6_Vqf32_vadd_Vqf32Vqf32(*a1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        *a1 = Q6_Vqf32_vadd_Vqf32Vqf32(*a1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
    {
        HVX_VectorPair eo = Q6_W_vdeal_VVR(v_zero, dl2, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, xsc2);
        *a2 = Q6_Vqf32_vadd_Vqf32Vqf32(*a2, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        *a2 = Q6_Vqf32_vadd_Vqf32Vqf32(*a2, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
    {
        HVX_VectorPair eo = Q6_W_vdeal_VVR(v_zero, dl3, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, xsc3);
        *a3 = Q6_Vqf32_vadd_Vqf32Vqf32(*a3, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        *a3 = Q6_Vqf32_vadd_Vqf32Vqf32(*a3, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
}

static inline void hvx_accum_tail4_x4(
    HVX_Vector *a0, HVX_Vector *a1, HVX_Vector *a2, HVX_Vector *a3,
    const uint8_t *q_ptr, HVX_Vector w_sc_hf, uint32_t aligned_q,
    const HVX_Vector *xl0, const HVX_Vector *xh0, HVX_Vector xsum0, HVX_Vector xsc0,
    const HVX_Vector *xl1, const HVX_Vector *xh1, HVX_Vector xsum1, HVX_Vector xsc1,
    const HVX_Vector *xl2, const HVX_Vector *xh2, HVX_Vector xsum2, HVX_Vector xsc2,
    const HVX_Vector *xl3, const HVX_Vector *xh3, HVX_Vector xsum3, HVX_Vector xsc3,
    HVX_Vector v_0f, HVX_Vector v_4, HVX_Vector v_zero
) {
    const HVX_Vector *qv = (const HVX_Vector *)q_ptr;
    HVX_Vector p, v_lo, v_hi;
    HVX_Vector d0, d1, d2, d3, e0_0, e0_1, e0_2, e0_3;

    p = aligned_q ? qv[0] : hvx_load_unaligned(q_ptr + 0);
    v_lo = Q6_V_vand_VV(p, v_0f);
    v_hi = Q6_V_vand_VV(Q6_Vh_vlsr_VhVh(p, v_4), v_0f);
    d0 = hvx_q4_dot8_unpacked(v_lo, v_hi, xl0[0], xh0[0]);
    d1 = hvx_q4_dot8_unpacked(v_lo, v_hi, xl1[0], xh1[0]);
    d2 = hvx_q4_dot8_unpacked(v_lo, v_hi, xl2[0], xh2[0]);
    d3 = hvx_q4_dot8_unpacked(v_lo, v_hi, xl3[0], xh3[0]);

    p = aligned_q ? qv[1] : hvx_load_unaligned(q_ptr + 128);
    v_lo = Q6_V_vand_VV(p, v_0f);
    v_hi = Q6_V_vand_VV(Q6_Vh_vlsr_VhVh(p, v_4), v_0f);
    e0_0 = Q6_V_lo_W(Q6_W_vdeal_VVR(hvx_q4_dot8_unpacked(v_lo, v_hi, xl0[1], xh0[1]), d0, -4));
    e0_1 = Q6_V_lo_W(Q6_W_vdeal_VVR(hvx_q4_dot8_unpacked(v_lo, v_hi, xl1[1], xh1[1]), d1, -4));
    e0_2 = Q6_V_lo_W(Q6_W_vdeal_VVR(hvx_q4_dot8_unpacked(v_lo, v_hi, xl2[1], xh2[1]), d2, -4));
    e0_3 = Q6_V_lo_W(Q6_W_vdeal_VVR(hvx_q4_dot8_unpacked(v_lo, v_hi, xl3[1], xh3[1]), d3, -4));

    p = aligned_q ? qv[2] : hvx_load_unaligned(q_ptr + 256);
    v_lo = Q6_V_vand_VV(p, v_0f);
    v_hi = Q6_V_vand_VV(Q6_Vh_vlsr_VhVh(p, v_4), v_0f);
    d0 = hvx_q4_dot8_unpacked(v_lo, v_hi, xl0[2], xh0[2]);
    d1 = hvx_q4_dot8_unpacked(v_lo, v_hi, xl1[2], xh1[2]);
    d2 = hvx_q4_dot8_unpacked(v_lo, v_hi, xl2[2], xh2[2]);
    d3 = hvx_q4_dot8_unpacked(v_lo, v_hi, xl3[2], xh3[2]);

    p = aligned_q ? qv[3] : hvx_load_unaligned(q_ptr + 384);
    v_lo = Q6_V_vand_VV(p, v_0f);
    v_hi = Q6_V_vand_VV(Q6_Vh_vlsr_VhVh(p, v_4), v_0f);
    HVX_Vector dl0 = Q6_Vw_vsub_VwVw(Q6_V_lo_W(Q6_W_vdeal_VVR(Q6_V_lo_W(Q6_W_vdeal_VVR(hvx_q4_dot8_unpacked(v_lo, v_hi, xl0[3], xh0[3]), d0, -4)), e0_0, -4)), xsum0);
    HVX_Vector dl1 = Q6_Vw_vsub_VwVw(Q6_V_lo_W(Q6_W_vdeal_VVR(Q6_V_lo_W(Q6_W_vdeal_VVR(hvx_q4_dot8_unpacked(v_lo, v_hi, xl1[3], xh1[3]), d1, -4)), e0_1, -4)), xsum1);
    HVX_Vector dl2 = Q6_Vw_vsub_VwVw(Q6_V_lo_W(Q6_W_vdeal_VVR(Q6_V_lo_W(Q6_W_vdeal_VVR(hvx_q4_dot8_unpacked(v_lo, v_hi, xl2[3], xh2[3]), d2, -4)), e0_2, -4)), xsum2);
    HVX_Vector dl3 = Q6_Vw_vsub_VwVw(Q6_V_lo_W(Q6_W_vdeal_VVR(Q6_V_lo_W(Q6_W_vdeal_VVR(hvx_q4_dot8_unpacked(v_lo, v_hi, xl3[3], xh3[3]), d3, -4)), e0_3, -4)), xsum3);

    {
        HVX_VectorPair eo = Q6_W_vdeal_VVR(v_zero, dl0, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, xsc0);
        *a0 = Q6_Vqf32_vadd_Vqf32Vqf32(*a0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        *a0 = Q6_Vqf32_vadd_Vqf32Vqf32(*a0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
    {
        HVX_VectorPair eo = Q6_W_vdeal_VVR(v_zero, dl1, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, xsc1);
        *a1 = Q6_Vqf32_vadd_Vqf32Vqf32(*a1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        *a1 = Q6_Vqf32_vadd_Vqf32Vqf32(*a1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
    {
        HVX_VectorPair eo = Q6_W_vdeal_VVR(v_zero, dl2, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, xsc2);
        *a2 = Q6_Vqf32_vadd_Vqf32Vqf32(*a2, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        *a2 = Q6_Vqf32_vadd_Vqf32Vqf32(*a2, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
    {
        HVX_VectorPair eo = Q6_W_vdeal_VVR(v_zero, dl3, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, xsc3);
        *a3 = Q6_Vqf32_vadd_Vqf32Vqf32(*a3, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        *a3 = Q6_Vqf32_vadd_Vqf32Vqf32(*a3, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
}

// 4-HVX Batched Multi-Token Q4_G32 GEMM (streams each weight row ONCE across up to 8 prompt tokens,
// unpacking every weight & scale vector ONCE per 4 tokens in HVX registers with ZERO stack spills!)
__attribute__((noinline))
static void run_q4_gemm_batch_slice(uint32_t tid) {
    const q4_gemm_batch_job_t *jb = &g_ctx.gemm_b_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = jb->rows;
    uint32_t cols = jb->cols;
    uint32_t batch = jb->batch;
    uint32_t chunk = (rows + nt - 1u) / nt;
    uint32_t r0 = tid * chunk;
    uint32_t r1 = r0 + chunk;
    if (r0 >= rows) return;
    if (r1 > rows) r1 = rows;

    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    uint32_t n_hvx = cols >> 8;
    uint32_t n_blk64 = n_hvx >> 3;  // cols / 2048
    uint32_t rem_hvx = n_hvx & 7u;  // (cols % 2048) / 256
    uint32_t rem_u64 = rem_hvx << 1;
    uint32_t aligned_q = ((q_stride & 127u) == 0u) ? 1u : 0u;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    uint32_t pf_rows = (q_stride <= 2048u) ? 8u : 4u;

    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_4  = Q6_Vh_vsplat_R(4);
    HVX_Vector v_zero = Q6_V_vzero();

    HVX_Vector v_tail_mask = v_zero;
    if (rem_hvx > 0) {
        *(HVX_Vector *)sc_pad64 = v_zero;
        for (uint32_t k = 0; k < rem_u64; k++) sc_pad64[k] = ~0ULL;
        v_tail_mask = *(const HVX_Vector *)sc_pad64;
    }

    uint32_t r1_fast = r1;
    if (rem_hvx > 0 && r1_fast == rows) {
        uint32_t row_sc_bytes = n_groups * 2u;
        // hvx_load_unaligned reads two 128B-aligned vectors (up to 255B past ptr); guard 256B!
        uint32_t tail_safe = (256u + row_sc_bytes - 1u) / row_sc_bytes;
        uint32_t limit = (rows > tail_safe) ? (rows - tail_safe) : 0u;
        if (r1_fast > limit) r1_fast = (limit > r0) ? limit : r0;
    }

    for (uint32_t r = r0; r < r1; r++) {
        if ((r & (pf_rows - 1u)) == 0u && r + pf_rows < r1) {
            l2fetch_1d(jb->qs_all + (size_t)(r + pf_rows) * q_stride, pf_rows * q_stride);
        }
        const uint8_t *q_row = jb->qs_all + (size_t)r * q_stride;
        const uint16_t *s_row = jb->sc_all + (size_t)r * n_groups;

        HVX_Vector w_sc_tail = v_zero;
        if (rem_hvx > 0) {
            if (r < r1_fast) {
                w_sc_tail = Q6_V_vand_VV(hvx_load_unaligned(s_row + (n_blk64 << 6)), v_tail_mask);
            } else {
                *(HVX_Vector *)sc_pad64 = v_zero;
                const uint64_t *s_tail64 = (const uint64_t *)(s_row + (n_blk64 << 6));
                for (uint32_t k = 0; k < rem_u64; k++) sc_pad64[k] = s_tail64[k];
                w_sc_tail = *(const HVX_Vector *)sc_pad64;
            }
        }

        uint32_t t0 = 0;
        for (; t0 + 4u <= batch; t0 += 4u) {
            const HVX_Vector *xl0 = (const HVX_Vector *)g_xb_lo[t0 + 0u];
            const HVX_Vector *xh0 = (const HVX_Vector *)g_xb_hi[t0 + 0u];
            const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_sum[t0 + 0u];
            const HVX_Vector *xc0 = (const HVX_Vector *)g_xb_sc[t0 + 0u];
            const HVX_Vector *xl1 = (const HVX_Vector *)g_xb_lo[t0 + 1u];
            const HVX_Vector *xh1 = (const HVX_Vector *)g_xb_hi[t0 + 1u];
            const HVX_Vector *xs1 = (const HVX_Vector *)g_xb_sum[t0 + 1u];
            const HVX_Vector *xc1 = (const HVX_Vector *)g_xb_sc[t0 + 1u];
            const HVX_Vector *xl2 = (const HVX_Vector *)g_xb_lo[t0 + 2u];
            const HVX_Vector *xh2 = (const HVX_Vector *)g_xb_hi[t0 + 2u];
            const HVX_Vector *xs2 = (const HVX_Vector *)g_xb_sum[t0 + 2u];
            const HVX_Vector *xc2 = (const HVX_Vector *)g_xb_sc[t0 + 2u];
            const HVX_Vector *xl3 = (const HVX_Vector *)g_xb_lo[t0 + 3u];
            const HVX_Vector *xh3 = (const HVX_Vector *)g_xb_hi[t0 + 3u];
            const HVX_Vector *xs3 = (const HVX_Vector *)g_xb_sum[t0 + 3u];
            const HVX_Vector *xc3 = (const HVX_Vector *)g_xb_sc[t0 + 3u];

            HVX_Vector a0 = v_zero, a1 = v_zero, a2 = v_zero, a3 = v_zero;
            for (uint32_t sb = 0; sb < n_blk64; sb++) {
                uint32_t b = sb << 3;
                hvx_accum_sb64_x4(
                    &a0, &a1, &a2, &a3,
                    q_row + (b << 7), s_row + (sb << 6), aligned_q,
                    xl0 + b, xh0 + b, xs0[sb * 2], xs0[sb * 2 + 1], xc0[sb],
                    xl1 + b, xh1 + b, xs1[sb * 2], xs1[sb * 2 + 1], xc1[sb],
                    xl2 + b, xh2 + b, xs2[sb * 2], xs2[sb * 2 + 1], xc2[sb],
                    xl3 + b, xh3 + b, xs3[sb * 2], xs3[sb * 2 + 1], xc3[sb],
                    v_0f, v_4
                );
            }
            if (rem_hvx == 2u) {
                uint32_t b = n_blk64 << 3;
                hvx_accum_tail2_x4(
                    &a0, &a1, &a2, &a3,
                    q_row + (b << 7), w_sc_tail, aligned_q,
                    xl0 + b, xh0 + b, xs0[n_blk64 * 2], xc0[n_blk64],
                    xl1 + b, xh1 + b, xs1[n_blk64 * 2], xc1[n_blk64],
                    xl2 + b, xh2 + b, xs2[n_blk64 * 2], xc2[n_blk64],
                    xl3 + b, xh3 + b, xs3[n_blk64 * 2], xc3[n_blk64],
                    v_0f, v_4, v_zero
                );
            } else if (rem_hvx == 4u) {
                uint32_t b = n_blk64 << 3;
                hvx_accum_tail4_x4(
                    &a0, &a1, &a2, &a3,
                    q_row + (b << 7), w_sc_tail, aligned_q,
                    xl0 + b, xh0 + b, xs0[n_blk64 * 2], xc0[n_blk64],
                    xl1 + b, xh1 + b, xs1[n_blk64 * 2], xc1[n_blk64],
                    xl2 + b, xh2 + b, xs2[n_blk64 * 2], xc2[n_blk64],
                    xl3 + b, xh3 + b, xs3[n_blk64 * 2], xc3[n_blk64],
                    v_0f, v_4, v_zero
                );
            } else if (rem_hvx > 0u) {
                uint32_t b = n_blk64 << 3;
                const uint8_t *qp = q_row + (b << 7);
                a0 = hvx_accum_tail_gen(a0, qp, w_sc_tail, rem_hvx, aligned_q, xl0 + b, xh0 + b, xs0[n_blk64 * 2], xs0[n_blk64 * 2 + 1], xc0[n_blk64], v_0f, v_4, v_zero);
                a1 = hvx_accum_tail_gen(a1, qp, w_sc_tail, rem_hvx, aligned_q, xl1 + b, xh1 + b, xs1[n_blk64 * 2], xs1[n_blk64 * 2 + 1], xc1[n_blk64], v_0f, v_4, v_zero);
                a2 = hvx_accum_tail_gen(a2, qp, w_sc_tail, rem_hvx, aligned_q, xl2 + b, xh2 + b, xs2[n_blk64 * 2], xs2[n_blk64 * 2 + 1], xc2[n_blk64], v_0f, v_4, v_zero);
                a3 = hvx_accum_tail_gen(a3, qp, w_sc_tail, rem_hvx, aligned_q, xl3 + b, xh3 + b, xs3[n_blk64 * 2], xs3[n_blk64 * 2 + 1], xc3[n_blk64], v_0f, v_4, v_zero);
            }

            // 4-way interleaved QF32 horizontal reduction (hides vadd latency!)
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_V_vror_VR(a0, 64));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_V_vror_VR(a1, 64));
            a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_V_vror_VR(a2, 64));
            a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_V_vror_VR(a3, 64));
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_V_vror_VR(a0, 32));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_V_vror_VR(a1, 32));
            a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_V_vror_VR(a2, 32));
            a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_V_vror_VR(a3, 32));
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_V_vror_VR(a0, 16));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_V_vror_VR(a1, 16));
            a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_V_vror_VR(a2, 16));
            a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_V_vror_VR(a3, 16));
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_V_vror_VR(a0, 8));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_V_vror_VR(a1, 8));
            a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_V_vror_VR(a2, 8));
            a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_V_vror_VR(a3, 8));
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_V_vror_VR(a0, 4));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_V_vror_VR(a1, 4));
            a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_V_vror_VR(a2, 4));
            a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_V_vror_VR(a3, 4));
            HVX_Vector sf0 = Q6_Vsf_equals_Vqf32(a0);
            HVX_Vector sf1 = Q6_Vsf_equals_Vqf32(a1);
            HVX_Vector sf2 = Q6_Vsf_equals_Vqf32(a2);
            HVX_Vector sf3 = Q6_Vsf_equals_Vqf32(a3);
            union { int32_t i; float f; } o0, o1, o2, o3;
            o0.i = Q6_R_vextract_VR(sf0, 0);
            o1.i = Q6_R_vextract_VR(sf1, 0);
            o2.i = Q6_R_vextract_VR(sf2, 0);
            o3.i = Q6_R_vextract_VR(sf3, 0);
            jb->out[(size_t)(t0 + 0u) * rows + r] = o0.f;
            jb->out[(size_t)(t0 + 1u) * rows + r] = o1.f;
            jb->out[(size_t)(t0 + 2u) * rows + r] = o2.f;
            jb->out[(size_t)(t0 + 3u) * rows + r] = o3.f;
        }
        for (uint32_t t = t0; t < batch; t++) {
            const HVX_Vector *xl = (const HVX_Vector *)g_xb_lo[t];
            const HVX_Vector *xh = (const HVX_Vector *)g_xb_hi[t];
            const HVX_Vector *xs = (const HVX_Vector *)g_xb_sum[t];
            const HVX_Vector *xc = (const HVX_Vector *)g_xb_sc[t];
            HVX_Vector a = v_zero;
            for (uint32_t sb = 0; sb < n_blk64; sb++) {
                uint32_t b = sb << 3;
                a = hvx_accum_sb64(
                    a, q_row + (b << 7), s_row + (sb << 6), aligned_q,
                    xl + b, xh + b, xs[sb * 2], xs[sb * 2 + 1], xc[sb], v_0f, v_4
                );
            }
            if (rem_hvx > 0u) {
                uint32_t b = n_blk64 << 3;
                const uint8_t *qp = q_row + (b << 7);
                if (rem_hvx == 2u) {
                    a = hvx_accum_tail2(a, qp, w_sc_tail, aligned_q, xl + b, xh + b, xs[n_blk64 * 2], xc[n_blk64], v_0f, v_4, v_zero);
                } else {
                    a = hvx_accum_tail_gen(a, qp, w_sc_tail, rem_hvx, aligned_q, xl + b, xh + b, xs[n_blk64 * 2], xs[n_blk64 * 2 + 1], xc[n_blk64], v_0f, v_4, v_zero);
                }
            }
            jb->out[(size_t)t * rows + r] = hvx_reduce_qf32_scalar(a);
        }
    }
}

// 4-HVX Symmetric 2.5 bpw Q2_G32 GEMV (1 single 128B HVX load = 512 weights = 16 groups!).
__attribute__((noinline))
static void run_q2_g32_gemv_slice(uint32_t tid) {
    const q2_g32_job_t *jb = &g_ctx.q2g_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = jb->rows;
    uint32_t cols = jb->cols;
    uint32_t chunk = (rows + nt - 1u) / nt;
    uint32_t r0 = tid * chunk;
    uint32_t r1 = r0 + chunk;
    if (r0 >= rows) return;
    if (r1 > rows) r1 = rows;

    uint32_t q_stride = cols >> 2;  // cols / 4 bytes
    uint32_t n_groups = cols >> 5;  // cols / 32
    uint32_t n_hvx = cols >> 9;     // 512 weights = 128 bytes = 1 HVX vector!

    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector *xq0 = (const HVX_Vector *)g_x_q2g[0];
    const HVX_Vector *xq1 = (const HVX_Vector *)g_x_q2g[1];
    const HVX_Vector *xq2 = (const HVX_Vector *)g_x_q2g[2];
    const HVX_Vector *xq3 = (const HVX_Vector *)g_x_q2g[3];

    for (uint32_t r = r0; r < r1; r++) {
        if ((r & 15u) == 0u && r + 16u < r1) {
            l2fetch_1d(jb->qs_all + (size_t)(r + 16u) * q_stride, 16u * q_stride);
        }
        const HVX_Vector *qv = (const HVX_Vector *)(jb->qs_all + (size_t)r * q_stride);
        const uint16_t *sc_row = jb->sc_all + (size_t)r * n_groups;
        float acc = 0.0f;

        for (uint32_t v = 0; v < n_hvx; v++) {
            HVX_Vector p = qv[v];
            HVX_Vector w0 = Q6_V_vand_VV(p, v_03);
            HVX_Vector w1 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(p, 2), v_03);
            HVX_Vector w2 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(p, 4), v_03);
            HVX_Vector w3 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(p, 6), v_03);

            // Each 8 bytes of p is one 32-el group (4 quarters x 8 bytes = 32 elements)
            HVX_Vector d = Q6_Vw_vrmpy_VubVb(w0, xq0[v]);
            d = Q6_Vw_vrmpyacc_VwVubVb(d, w1, xq1[v]);
            d = Q6_Vw_vrmpyacc_VwVubVb(d, w2, xq2[v]);
            d = Q6_Vw_vrmpyacc_VwVubVb(d, w3, xq3[v]);
            // Pair adjacent 32-bit lanes (2 lanes = 8 bytes = 1 complete 32-el group!)
            d = Q6_Vw_vadd_VwVw(d, Q6_V_vror_VR(d, 4));

            uint32_t g_base = v * 16u;
            for (uint32_t g = 0; g < 16u; g++) {
                int32_t dot_u2 = Q6_R_vextract_VR(d, (int)(g * 8u));
                float wsc = dsp_f16_to_f32_reg(sc_row[g_base + g]);
                acc += ((float)dot_u2 - 1.5f * g_x_q2g_sum[g_base + g]) * wsc * g_x_q2g_sc[g_base + g];
            }
        }
        jb->out[r] = acc;
    }
}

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
        default: break;
    }
}

static void *persistent_hvx_worker(void *arg) {
    uint32_t tid = (uint32_t)(uintptr_t)arg;
    int locked = 0;
    if (qurt_hvx_lock && qurt_hvx_lock(1) == 0) {
        locked = 1;
    }
    uint32_t last_epoch = 0;
    for (;;) {
        uint32_t ep;
        while ((ep = __atomic_load_n(&g_ctx.job_epoch, __ATOMIC_ACQUIRE)) == last_epoch) {
            if (__atomic_load_n(&g_ctx.stop_flag, __ATOMIC_ACQUIRE)) {
                if (locked && qurt_hvx_unlock) qurt_hvx_unlock();
                return NULL;
            }
            __asm__ volatile("pause(#32)");
        }
        last_epoch = ep;
        if (__atomic_load_n(&g_ctx.stop_flag, __ATOMIC_ACQUIRE)) {
            if (locked && qurt_hvx_unlock) qurt_hvx_unlock();
            return NULL;
        }
        run_worker_job(tid);
        __atomic_fetch_add(&g_ctx.done_count, 1u, __ATOMIC_RELEASE);
    }
}

static inline void dispatch_current_job(void) {
    __atomic_store_n(&g_ctx.done_count, 0u, __ATOMIC_RELEASE);
    __atomic_fetch_add(&g_ctx.job_epoch, 1u, __ATOMIC_SEQ_CST);
    run_worker_job(0);
    __atomic_fetch_add(&g_ctx.done_count, 1u, __ATOMIC_RELEASE);
    while (__atomic_load_n(&g_ctx.done_count, __ATOMIC_ACQUIRE) < g_ctx.n_threads) {
        __asm__ volatile("pause(#16)");
    }
}

static void dispatch_q4_gemv(const uint8_t *qs_all, const uint16_t *sc_all, uint32_t rows, uint32_t cols, uint32_t row_stride, float *out) {
    g_ctx.job_kind = JOB_KIND_GEMV;
    g_ctx.job.qs_all = qs_all;
    g_ctx.job.sc_all = sc_all;
    g_ctx.job.rows = rows;
    g_ctx.job.cols = cols;
    g_ctx.job.row_stride = row_stride;
    g_ctx.job.out = out;
    dispatch_current_job();
}

static void dispatch_quant_act(const float *x, uint32_t cols) {
    if (cols <= 256u) {
        quantize_act_to_vtcm(x, cols);
        return;
    }
    g_ctx.job_kind = JOB_KIND_QUANT;
    g_ctx.quant_job.src0 = x;
    g_ctx.quant_job.src1 = NULL;
    g_ctx.quant_job.cols = cols;
    dispatch_current_job();
}

static void dispatch_geglu_quant(const float *gate, const float *up, uint32_t cols) {
    g_ctx.job_kind = JOB_KIND_GEGLU_QUANT;
    g_ctx.quant_job.src0 = gate;
    g_ctx.quant_job.src1 = up;
    g_ctx.quant_job.cols = cols;
    dispatch_current_job();
}

static uint32_t vote_turbo_power(void) {
    if (!HAP_power_set) return 0;
    uint32_t ok_mask = 0;
    void *ctx = (void *)&g_ctx;

    // Note: HAP_power_request_t is { uint32_t type; /* 4B pad for 8B-aligned union! */ union { ... }; }
    // 1. HAP_power_set_mips_bw (type = 1)
    struct {
        uint32_t type;
        uint32_t _union_pad;
        uint32_t set_mips;
        uint32_t mipsPerThread;
        uint32_t mipsTotal;
        uint32_t set_bus_bw;
        uint32_t _bw_pad;
        uint64_t bwBytePerSec;
        uint16_t busbwUsagePercentage;
        uint16_t _pct_pad;
        uint32_t set_latency;
        uint32_t latency;
    } req_bw;
    __builtin_memset(&req_bw, 0, sizeof(req_bw));
    req_bw.type = 1;
    req_bw.set_mips = 1;
    req_bw.mipsPerThread = 2000;
    req_bw.mipsTotal = 8000;
    req_bw.set_bus_bw = 1;
    req_bw.bwBytePerSec = 60000000000ULL;
    req_bw.busbwUsagePercentage = 100;
    req_bw.set_latency = 1;
    req_bw.latency = 100;
    if (HAP_power_set(ctx, &req_bw) == 0) ok_mask |= 1u;

    // 2. HAP_power_set_HVX (type = 2)
    struct { uint32_t type; uint32_t _union_pad; uint32_t power_up; uint32_t _pad2; } req_hvx = { 2u, 0u, 1u, 0u };
    if (HAP_power_set(ctx, &req_hvx) == 0) ok_mask |= 2u;

    // 3. HAP_power_set_DCVS_v2 (type = 6)
    struct {
        uint32_t type;
        uint32_t _union_pad;
        uint32_t dcvs_enable;
        uint32_t dcvs_option;
        uint32_t set_latency;
        uint32_t latency;
        uint32_t set_dcvs_params;
        uint32_t target_corner;
        uint32_t min_corner;
        uint32_t max_corner;
        uint32_t _extra[16];
    } req_dcvs;
    __builtin_memset(&req_dcvs, 0, sizeof(req_dcvs));
    req_dcvs.type = 6;
    req_dcvs.dcvs_enable = 1;
    req_dcvs.dcvs_option = 1; // HAP_DCVS_V2_PERFORMANCE_MODE
    req_dcvs.set_latency = 1;
    req_dcvs.latency = 100;
    req_dcvs.set_dcvs_params = 1;
    req_dcvs.target_corner = 0xE0; // HAP_DCVS_VCORNER_TURBO_PLUS
    req_dcvs.min_corner = 0xD0;    // HAP_DCVS_VCORNER_TURBO
    req_dcvs.max_corner = 0xE0;    // HAP_DCVS_VCORNER_TURBO_PLUS
    if (HAP_power_set(ctx, &req_dcvs) == 0) ok_mask |= 4u;

    return ok_mask;
}

static int op_init(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (n_in < 1 || n_out < 1 || pra[0].buf.nLen < 8 || pra[n_in].buf.nLen < 32) return -1;
    const uint32_t *p = (const uint32_t *)pra[0].buf.pv;
    uint32_t req_thr = p[0];
    uint32_t req_vtcm = p[1];
    if (req_thr < 1) req_thr = 1;
    if (req_thr > MAX_WORKERS) req_thr = MAX_WORKERS;
    if (req_vtcm == 0) req_vtcm = 8u * 1024u * 1024u;

    uint64_t *out = (uint64_t *)pra[n_in].buf.pv;
    if (g_ctx.initialized) {
        out[0] = 0; out[1] = g_ctx.vtcm_bytes; out[2] = g_ctx.n_threads; out[3] = 0xff;
        return 0;
    }

    uint32_t pmask = vote_turbo_power();

    void *vtcm = HAP_request_VTCM ? HAP_request_VTCM(req_vtcm, 0) : NULL;
    if (!vtcm && HAP_request_VTCM) {
        req_vtcm = 4u * 1024u * 1024u;
        vtcm = HAP_request_VTCM(req_vtcm, 0);
    }
    if (!vtcm) {
        out[0] = 1;
        return 0;
    }

    g_ctx.vtcm_base = vtcm;
    g_ctx.vtcm_bytes = req_vtcm;

    uint8_t *base = (uint8_t *)vtcm;
    g_ctx.f16_lut  = (float *)(base + 0);
    // Keep scalar-written quantization buffers in L1D/L2-cached SRAM (24 KB total, 100% L1/L2 resident)
    // so neither scalar quantize nor HVX loads ever hit scalar-to-VTCM uncached stalls!
    g_ctx.x_lo     = g_x_lo_l2;
    g_ctx.x_hi     = g_x_hi_l2;
    g_ctx.x_sc_hf  = g_x_sc_hf_l2;
    g_ctx.x_sc_f32 = g_x_sc_f32_l2;
    g_ctx.x_sum_x8 = g_x_sum_l2;
    for (uint32_t t = 0; t < MAX_WORKERS; t++) {
        g_ctx.thr_out_v[t] = (float *)(base + 304u * 1024u + t * 128u);
    }

    for (uint32_t h = 0; h < 65536u; h++) {
        g_ctx.f16_lut[h] = f16_bits_to_f32((uint16_t)h);
    }

    g_ctx.n_threads = (pthread_create && pthread_join) ? req_thr : 1u;
    g_ctx.job_epoch = 0;
    g_ctx.stop_flag = 0;
    g_ctx.done_count = 0;

    for (uint32_t t = 1; t < g_ctx.n_threads; t++) {
        if (pthread_create(&g_ctx.worker_tids[t], NULL, persistent_hvx_worker, (void *)(uintptr_t)t) != 0) {
            g_ctx.n_threads = t;
            break;
        }
    }

    g_ctx.initialized = 1;
    out[0] = 0;
    out[1] = g_ctx.vtcm_bytes;
    out[2] = g_ctx.n_threads;
    out[3] = pmask;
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
    const uint8_t *mat = mat_dsp_va ? (const uint8_t *)(uintptr_t)mat_dsp_va : (const uint8_t *)pra[0].buf.pv;
    const float *x = (const float *)pra[1].buf.pv;

    float *y = (float *)pra[n_in].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 1].buf.pv;

    int locked = 0;
    if (qurt_hvx_lock && qurt_hvx_lock(1) == 0) locked = 1;

    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    for (uint32_t it = 0; it < iters; it++) {
        dispatch_quant_act(x, cols);
        dispatch_q4_gemv(mat, (const uint16_t *)(mat + sc_off), rows, cols, 0, y);
    }
    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();

    if (locked && qurt_hvx_unlock) qurt_hvx_unlock();

    uint64_t mat_bytes = (uint64_t)rows * (uint64_t)(cols / 2 + (cols / 32) * 2);
    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = mat_bytes * (uint64_t)iters;
    stats[3] = 0;
    return 0;
}

// ============================================================================
// Method 4: Run a contiguous slab of Gemma 4 layers inside ONE FastRPC call!
// All hot activations live in 8 MB VTCM; all projections run across 4 HVX threads.
// ============================================================================
#define MAX_SLAB_LAYERS 16

typedef struct {
    uint32_t layer_idx;
    uint32_t is_sliding;
    uint32_t is_kv_shared;
    uint32_t kv_cache_idx;
    uint32_t head_dim;
    uint32_t q_dim;
    uint32_t kv_dim;
    uint32_t kv_capacity;
    uint32_t kv_k_off;
    uint32_t kv_v_off;
    float    layer_scalar;
    uint32_t in_norm_off;
    uint32_t post_attn_norm_off;
    uint32_t pre_ffn_norm_off;
    uint32_t post_ffn_norm_off;
    uint32_t post_ple_norm_off;
    uint32_t q_norm_off;
    uint32_t k_norm_off;
    uint32_t q_qs_off, q_sc_off;
    uint32_t k_qs_off, k_sc_off;
    uint32_t v_qs_off, v_sc_off;
    uint32_t o_qs_off, o_sc_off;
    uint32_t gate_qs_off, gate_sc_off;
    uint32_t up_qs_off, up_sc_off;
    uint32_t down_qs_off, down_sc_off;
    uint32_t ple_gate_qs_off, ple_gate_sc_off;
    uint32_t ple_proj_qs_off, ple_proj_sc_off;
} layer_desc_t;

typedef struct {
    uint32_t num_layers;
    uint32_t pos;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t ple_dim;
    float    rms_norm_eps;
    uint32_t slab_dsp_va;
    uint32_t kv_dsp_va;
    layer_desc_t layers[MAX_SLAB_LAYERS];
} slab_desc_t;

// in[0]: slab_buf (or 4-byte dummy when sd->slab_dsp_va != 0 via remote_mem_map)
// in[1]: slab_desc_t
// in[2]: aux_buf [cos_s(128), sin_s(128), cos_f(256), sin_f(256), ple_slab(num_layers * ple_dim)]
// in[3]: h_in[hidden_size] (float)
// out[0]: h_out[hidden_size] (float)
// out[1]: kv_buf (or 4-byte dummy when sd->kv_dsp_va != 0 via remote_mem_map)
// out[2]: uint64_t[11] { cycles, utimer_ticks, layers_run, status, sub-op ticks[7] }
static int op_run_layer_slab(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 4 || n_out < 3) return -1;
    const slab_desc_t *sd = (const slab_desc_t *)pra[1].buf.pv;
    const uint8_t *slab = sd->slab_dsp_va
        ? (const uint8_t *)(uintptr_t)sd->slab_dsp_va
        : (const uint8_t *)pra[0].buf.pv;
    const float *aux = (const float *)pra[2].buf.pv;
    const float *h_in = (const float *)pra[3].buf.pv;
    float *h_out = (float *)pra[n_in].buf.pv;
    uint8_t *kv_buf = sd->kv_dsp_va
        ? (uint8_t *)(uintptr_t)sd->kv_dsp_va
        : (uint8_t *)pra[n_in + 1].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 2].buf.pv;

    uint32_t hs = sd->hidden_size;
    uint32_t inter = sd->intermediate_size;
    uint32_t n_heads = sd->num_heads;
    uint32_t n_kv = sd->num_kv_heads;
    uint32_t ple_dim = sd->ple_dim;
    uint32_t pos = sd->pos;
    float eps = sd->rms_norm_eps;

    const float *cos_s = aux + 0;
    const float *sin_s = aux + 128;
    const float *cos_f = aux + 256;
    const float *sin_f = aux + 512;
    const float *ple_slab = aux + 768;

    // L1D+L2-cached activation buffers (576 KB total, fits 100% inside Hexagon 1 MB L2 + 32 KB L1D!)
    // Avoids scalar->VTCM uncached stalls on rmsnorm, GeGLU, RoPE, residual adds, and GEMV out[r] stores!
    uint8_t *vbase = g_l2_scratch;
    float *h        = (float *)(vbase +   0u * 1024u); // 16 KB
    float *norm_buf = (float *)(vbase +  16u * 1024u); // 16 KB
    float *q_buf    = (float *)(vbase +  32u * 1024u); // 32 KB
    float *k_buf    = (float *)(vbase +  64u * 1024u); // 16 KB
    float *v_buf    = (float *)(vbase +  80u * 1024u); // 16 KB
    float *attn_out = (float *)(vbase +  96u * 1024u); // 32 KB
    float *o_buf    = (float *)(vbase + 128u * 1024u); // 16 KB
    float *gate_buf = (float *)(vbase + 144u * 1024u); // 64 KB
    float *up_buf   = (float *)(vbase + 208u * 1024u); // 64 KB
    float *down_buf = (float *)(vbase + 272u * 1024u); // 16 KB
    float *ple_gate = (float *)(vbase + 288u * 1024u); //  4 KB
    float *ple_proj = (float *)(vbase + 292u * 1024u); // 16 KB
    float *head_tmp = (float *)(vbase + 308u * 1024u); //  4 KB
    float *scores   = (float *)(vbase + 320u * 1024u); // 4 * 64 KB (256 KB per-thread scores in VTCM!)

    __builtin_memcpy(h, h_in, hs * sizeof(float));

    int locked = 0;
    if (qurt_hvx_lock && qurt_hvx_lock(1) == 0) locked = 1;

    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    uint64_t acc_qkv = 0, acc_attn = 0, acc_o = 0, acc_gu = 0, acc_geglu = 0, acc_down = 0, acc_ple = 0;

    for (uint32_t li = 0; li < sd->num_layers; li++) {
        uint64_t ts0 = read_utimer();
        const layer_desc_t *L = &sd->layers[li];
        uint32_t hd = L->head_dim;
        uint32_t q_dim = L->q_dim;
        uint32_t kv_dim = L->kv_dim;
        const float *cos_t = L->is_sliding ? cos_s : cos_f;
        const float *sin_t = L->is_sliding ? sin_s : sin_f;

        // 1. Attention input RMSNorm + Q/K/V projections
        dsp_rmsnorm(h, (const float *)(slab + L->in_norm_off), hs, eps, norm_buf);
        dispatch_quant_act(norm_buf, hs);
        dispatch_q4_gemv(slab + L->q_qs_off, (const uint16_t *)(slab + L->q_sc_off), q_dim, hs, 0, q_buf);

        const float *q_nw = (const float *)(slab + L->q_norm_off);
        for (uint32_t head = 0; head < n_heads; head++) {
            float *qh = q_buf + head * hd;
            dsp_rmsnorm(qh, q_nw, hd, eps, head_tmp);
            dsp_rope_head(head_tmp, hd, cos_t, sin_t);
            __builtin_memcpy(qh, head_tmp, hd * sizeof(float));
        }

        float *kv_k_base = (float *)(kv_buf + L->kv_k_off);
        float *kv_v_base = (float *)(kv_buf + L->kv_v_off);
        uint32_t kv_stride = n_kv * hd;

        if (!L->is_kv_shared) {
            dispatch_q4_gemv(slab + L->k_qs_off, (const uint16_t *)(slab + L->k_sc_off), kv_dim, hs, 0, k_buf);
            dispatch_q4_gemv(slab + L->v_qs_off, (const uint16_t *)(slab + L->v_sc_off), kv_dim, hs, 0, v_buf);
            const float *k_nw = (const float *)(slab + L->k_norm_off);
            for (uint32_t head = 0; head < n_kv; head++) {
                float *kh = k_buf + head * hd;
                dsp_rmsnorm(kh, k_nw, hd, eps, head_tmp);
                dsp_rope_head(head_tmp, hd, cos_t, sin_t);
                __builtin_memcpy(kh, head_tmp, hd * sizeof(float));

                float *vh = v_buf + head * hd;
                dsp_rmsnorm(vh, NULL, hd, eps, head_tmp);
                __builtin_memcpy(vh, head_tmp, hd * sizeof(float));
            }
            uint32_t slot = L->is_sliding ? (pos % L->kv_capacity) : pos;
            __builtin_memcpy(kv_k_base + (size_t)slot * kv_stride, k_buf, kv_dim * sizeof(float));
            __builtin_memcpy(kv_v_base + (size_t)slot * kv_stride, v_buf, kv_dim * sizeof(float));
        }
        uint64_t ts1 = read_utimer(); acc_qkv += ts1 - ts0;

        // 2. 4-HVX Vectorized GQA Attention (Gemma 4 scaling = 1.0)
        uint32_t start_pos = (L->is_sliding && pos + 1u > L->kv_capacity) ? (pos + 1u - L->kv_capacity) : 0u;
        uint32_t seq_len = pos + 1u - start_pos;
        g_ctx.job_kind = JOB_KIND_ATTN;
        g_ctx.attn_job.q_buf = q_buf;
        g_ctx.attn_job.kv_k_base = kv_k_base;
        g_ctx.attn_job.kv_v_base = kv_v_base;
        g_ctx.attn_job.gate_buf = NULL;
        g_ctx.attn_job.attn_out = attn_out;
        g_ctx.attn_job.scores_base = scores;
        g_ctx.attn_job.attn_scale = 1.0f;
        g_ctx.attn_job.n_heads = n_heads;
        g_ctx.attn_job.n_kv = n_kv;
        g_ctx.attn_job.hd = hd;
        g_ctx.attn_job.kv_stride = kv_stride;
        g_ctx.attn_job.kv_capacity = L->kv_capacity;
        g_ctx.attn_job.is_sliding = L->is_sliding;
        g_ctx.attn_job.start_pos = start_pos;
        g_ctx.attn_job.seq_len = seq_len;
        dispatch_current_job();
        uint64_t ts2 = read_utimer(); acc_attn += ts2 - ts1;

        // 3. O projection + post_attn_norm + residual
        dispatch_quant_act(attn_out, q_dim);
        dispatch_q4_gemv(slab + L->o_qs_off, (const uint16_t *)(slab + L->o_sc_off), hs, q_dim, 0, o_buf);
        dsp_rmsnorm(o_buf, (const float *)(slab + L->post_attn_norm_off), hs, eps, norm_buf);
        for (uint32_t i = 0; i < hs; i++) h[i] += norm_buf[i];
        uint64_t ts3 = read_utimer(); acc_o += ts3 - ts2;

        // 4. MLP (GeGLU): pre_ffn_norm -> gate/up -> fused 4-thread GeGLU+quant -> down -> post_ffn_norm + residual
        dsp_rmsnorm(h, (const float *)(slab + L->pre_ffn_norm_off), hs, eps, norm_buf);
        dispatch_quant_act(norm_buf, hs);
        dispatch_q4_gemv(slab + L->gate_qs_off, (const uint16_t *)(slab + L->gate_sc_off), inter, hs, 0, gate_buf);
        dispatch_q4_gemv(slab + L->up_qs_off, (const uint16_t *)(slab + L->up_sc_off), inter, hs, 0, up_buf);
        uint64_t ts4 = read_utimer(); acc_gu += ts4 - ts3;
        dispatch_geglu_quant(gate_buf, up_buf, inter);
        uint64_t ts5 = read_utimer(); acc_geglu += ts5 - ts4;
        dispatch_q4_gemv(slab + L->down_qs_off, (const uint16_t *)(slab + L->down_sc_off), hs, inter, 0, down_buf);
        dsp_rmsnorm(down_buf, (const float *)(slab + L->post_ffn_norm_off), hs, eps, norm_buf);
        for (uint32_t i = 0; i < hs; i++) h[i] += norm_buf[i];
        uint64_t ts6 = read_utimer(); acc_down += ts6 - ts5;

        // 5. PLE Residual Injection
        if (ple_dim > 0) {
            dispatch_quant_act(h, hs);
            dispatch_q4_gemv(slab + L->ple_gate_qs_off, (const uint16_t *)(slab + L->ple_gate_sc_off), ple_dim, hs, 0, ple_gate);
            const float *ple_l = ple_slab + li * ple_dim;
            for (uint32_t i = 0; i < ple_dim; i++) {
                ple_gate[i] = dsp_gelu_tanh(ple_gate[i]) * ple_l[i];
            }
            quantize_act_to_vtcm(ple_gate, ple_dim);
            dispatch_q4_gemv(slab + L->ple_proj_qs_off, (const uint16_t *)(slab + L->ple_proj_sc_off), hs, ple_dim, 0, ple_proj);
            dsp_rmsnorm(ple_proj, (const float *)(slab + L->post_ple_norm_off), hs, eps, norm_buf);
            for (uint32_t i = 0; i < hs; i++) h[i] += norm_buf[i];
        }
        uint64_t ts7 = read_utimer(); acc_ple += ts7 - ts6;

        // 6. Layer Scalar
        if (L->layer_scalar != 1.0f) {
            float sc = L->layer_scalar;
            for (uint32_t i = 0; i < hs; i++) h[i] *= sc;
        }
    }

    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    if (locked && qurt_hvx_unlock) qurt_hvx_unlock();

    __builtin_memcpy(h_out, h, hs * sizeof(float));
    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = sd->num_layers;
    stats[3] = 0;
    if (pra[n_in + 2].buf.nLen >= 11u * sizeof(uint64_t)) {
        stats[4] = acc_qkv;
        stats[5] = acc_attn;
        stats[6] = acc_o;
        stats[7] = acc_gu;
        stats[8] = acc_geglu;
        stats[9] = acc_down;
        stats[10] = acc_ple;
    }
    return 0;
}

// ============================================================================
// Method 7: Run a contiguous slab of Qwen3.5 layers (3:1 Gated DeltaNet + Full GQA)
// inside ONE FastRPC call! Uses 4-HVX GEMV, 4-HVX DeltaNet, 4-HVX GQA, 4T SwiGLU.
// ============================================================================
typedef struct {
    uint32_t layer_idx;
    uint32_t is_full_attn;
    uint32_t attn_norm_off;
    uint32_t post_attn_norm_off;
    // DeltaNet offsets (when is_full_attn == 0)
    uint32_t qkv_qs_off, qkv_sc_off;
    uint32_t gate_dn_qs_off, gate_dn_sc_off;
    uint32_t ssm_out_qs_off, ssm_out_sc_off;
    uint32_t ssm_alpha_f32_off;  // [n_v_heads * hs] exact F32
    uint32_t ssm_beta_f32_off;   // [n_v_heads * hs] exact F32
    uint32_t ssm_conv1d_off;     // [qkv_dim * 4] F32
    uint32_t ssm_a_off;          // [n_v_heads] F32
    uint32_t ssm_dt_bias_off;    // [n_v_heads] F32
    uint32_t ssm_norm_off;       // [d_v] F32
    uint32_t state_conv_off;     // in state_buf: [3 * qkv_dim] F32
    uint32_t state_s_off;        // in state_buf: [n_v_heads * d_k * d_v] F32 (128B aligned)
    // Full Attention offsets (when is_full_attn == 1)
    uint32_t q_qs_off, q_sc_off;
    uint32_t k_qs_off, k_sc_off;
    uint32_t v_qs_off, v_sc_off;
    uint32_t o_qs_off, o_sc_off;
    uint32_t q_norm_off;
    uint32_t k_norm_off;
    uint32_t kv_k_off;           // in state_buf
    uint32_t kv_v_off;           // in state_buf
    // SwiGLU MLP offsets (every layer)
    uint32_t ffn_gate_qs_off, ffn_gate_sc_off;
    uint32_t ffn_up_qs_off, ffn_up_sc_off;
    uint32_t ffn_down_qs_off, ffn_down_sc_off;
} qwen35_layer_desc_t;

typedef struct {
    uint32_t num_layers;
    uint32_t pos;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t rotary_dim;
    uint32_t ssm_num_k_heads;
    uint32_t ssm_num_v_heads;
    uint32_t ssm_state_size;
    uint32_t ssm_inner_size;
    uint32_t kv_capacity;
    float    rms_norm_eps;
    uint32_t slab_dsp_va;
    uint32_t state_dsp_va;
    qwen35_layer_desc_t layers[MAX_SLAB_LAYERS];
} qwen35_slab_desc_t;

static void hvx_f32_gemv_small(const float *mat, const float *x, uint32_t rows, uint32_t cols, float *out) {
    uint32_t n_vec = cols >> 5;
    const HVX_Vector *xv = (const HVX_Vector *)x;
    HVX_Vector v_zero = Q6_V_vzero();
    for (uint32_t r = 0; r < rows; r++) {
        const HVX_Vector *mv = (const HVX_Vector *)(mat + (size_t)r * cols);
        HVX_Vector acc = v_zero;
        for (uint32_t v = 0; v < n_vec; v++) {
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(mv[v], xv[v]));
        }
        out[r] = hvx_reduce_qf32_scalar(acc);
    }
}

// in[0]: slab_buf (or 4B dummy if slab_dsp_va != 0)
// in[1]: qwen35_slab_desc_t
// in[2]: aux_buf [cos(64), sin(64)]
// in[3]: h_in[hidden_size]
// out[0]: h_out[hidden_size]
// out[1]: state_buf (or 4B dummy if state_dsp_va != 0)
// out[2]: uint64_t[8] { cycles, utimer_ticks, layers_run, status, t_dn, t_attn, t_mlp, t_misc }
static int op_run_qwen35_slab(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 4 || n_out < 3) return -1;
    const qwen35_slab_desc_t *sd = (const qwen35_slab_desc_t *)pra[1].buf.pv;
    const uint8_t *slab = sd->slab_dsp_va
        ? (const uint8_t *)(uintptr_t)sd->slab_dsp_va
        : (const uint8_t *)pra[0].buf.pv;
    const float *aux = (const float *)pra[2].buf.pv;
    const float *h_in = (const float *)pra[3].buf.pv;
    float *h_out = (float *)pra[n_in].buf.pv;
    uint8_t *state_buf = sd->state_dsp_va
        ? (uint8_t *)(uintptr_t)sd->state_dsp_va
        : (uint8_t *)pra[n_in + 1].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 2].buf.pv;

    uint32_t hs = sd->hidden_size;
    uint32_t inter = sd->intermediate_size;
    uint32_t n_heads = sd->num_heads;
    uint32_t n_kv = sd->num_kv_heads;
    uint32_t hd = sd->head_dim;
    uint32_t rotary_dim = sd->rotary_dim;
    uint32_t q_dim = n_heads * hd;
    uint32_t kv_dim = n_kv * hd;
    uint32_t n_kh = sd->ssm_num_k_heads;
    uint32_t n_vh = sd->ssm_num_v_heads;
    uint32_t d_k = sd->ssm_state_size;
    uint32_t inner = sd->ssm_inner_size;
    uint32_t d_v = inner / n_vh;
    uint32_t qk_dim = n_kh * d_k;
    uint32_t qkv_dim = 2u * qk_dim + inner;
    uint32_t pos = sd->pos;
    float eps = sd->rms_norm_eps;
    float attn_scale = 1.0f / dsp_sqrtf((float)hd);

    const float *cos_t = aux + 0;
    const float *sin_t = aux + 64;

    // L1D+L2-cached activation scratchpad (676 KB <= 768 KB g_l2_scratch!)
    uint8_t *vbase = g_l2_scratch;
    float *h             = (float *)(vbase +   0u * 1024u); // 16 KB
    float *norm_buf      = (float *)(vbase +  16u * 1024u); // 16 KB
    float *qkv_buf       = (float *)(vbase +  32u * 1024u); // 64 KB (shared with q_gate_buf)
    float *conv_out      = (float *)(vbase +  96u * 1024u); // 64 KB (shared with q_buf)
    float *z_buf         = (float *)(vbase + 160u * 1024u); // 32 KB (shared with gate_attn_buf)
    float *k_buf         = (float *)(vbase + 192u * 1024u); // 16 KB
    float *v_buf         = (float *)(vbase + 208u * 1024u); // 16 KB
    float *attn_out      = (float *)(vbase + 224u * 1024u); // 32 KB (shared with ssm_y)
    float *o_buf         = (float *)(vbase + 256u * 1024u); // 16 KB
    float *mlp_gate      = (float *)(vbase + 272u * 1024u); // 64 KB
    float *mlp_up        = (float *)(vbase + 336u * 1024u); // 64 KB
    float *mlp_down      = (float *)(vbase + 400u * 1024u); // 16 KB
    float *head_tmp      = (float *)(vbase + 416u * 1024u); //  4 KB
    float *scores        = (float *)(vbase + 420u * 1024u); // 256 KB (4 * 64 KB)
    float alpha_buf[64], beta_buf[64];

    __builtin_memcpy(h, h_in, hs * sizeof(float));

    int locked = 0;
    if (qurt_hvx_lock && qurt_hvx_lock(1) == 0) locked = 1;

    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    uint64_t acc_dn = 0, acc_attn = 0, acc_mlp = 0;

    for (uint32_t li = 0; li < sd->num_layers; li++) {
        const qwen35_layer_desc_t *L = &sd->layers[li];
        uint64_t ts0 = read_utimer();

        dsp_rmsnorm(h, (const float *)(slab + L->attn_norm_off), hs, eps, norm_buf);
        dispatch_quant_act(norm_buf, hs);

        if (!L->is_full_attn) {
            // === Gated DeltaNet Layer ===
            dispatch_q4_gemv(slab + L->qkv_qs_off, (const uint16_t *)(slab + L->qkv_sc_off), qkv_dim, hs, 0, qkv_buf);
            dispatch_q4_gemv(slab + L->gate_dn_qs_off, (const uint16_t *)(slab + L->gate_dn_sc_off), inner, hs, 0, z_buf);
            hvx_f32_gemv_small((const float *)(slab + L->ssm_alpha_f32_off), norm_buf, n_vh, hs, alpha_buf);
            hvx_f32_gemv_small((const float *)(slab + L->ssm_beta_f32_off), norm_buf, n_vh, hs, beta_buf);

            // 4-thread Conv1D (k=4) + SiLU + history shift
            g_ctx.job_kind = JOB_KIND_CONV_SILU;
            g_ctx.conv_job.qkv_in = qkv_buf;
            g_ctx.conv_job.conv_w = (const float *)(slab + L->ssm_conv1d_off);
            g_ctx.conv_job.conv_hist = (float *)(state_buf + L->state_conv_off);
            g_ctx.conv_job.conv_out = conv_out;
            g_ctx.conv_job.qkv_dim = qkv_dim;
            dispatch_current_job();

            // 4-HVX Gated DeltaNet recurrence + Gated RMSNorm
            g_ctx.job_kind = JOB_KIND_DELTANET;
            g_ctx.dn_job.q_all = conv_out;
            g_ctx.dn_job.k_all = conv_out + qk_dim;
            g_ctx.dn_job.v_all = conv_out + 2u * qk_dim;
            g_ctx.dn_job.z_all = z_buf;
            g_ctx.dn_job.alpha = alpha_buf;
            g_ctx.dn_job.beta_raw = beta_buf;
            g_ctx.dn_job.ssm_a = (const float *)(slab + L->ssm_a_off);
            g_ctx.dn_job.ssm_dt_bias = (const float *)(slab + L->ssm_dt_bias_off);
            g_ctx.dn_job.ssm_norm = (const float *)(slab + L->ssm_norm_off);
            g_ctx.dn_job.s_state = (float *)(state_buf + L->state_s_off);
            g_ctx.dn_job.y_out = attn_out;
            g_ctx.dn_job.n_k_heads = n_kh;
            g_ctx.dn_job.n_v_heads = n_vh;
            g_ctx.dn_job.d_k = d_k;
            g_ctx.dn_job.d_v = d_v;
            g_ctx.dn_job.eps = eps;
            g_ctx.dn_job.use_sigmoid_gate = 0u;
            dispatch_current_job();

            dispatch_quant_act(attn_out, inner);
            dispatch_q4_gemv(slab + L->ssm_out_qs_off, (const uint16_t *)(slab + L->ssm_out_sc_off), hs, inner, 0, o_buf);
            for (uint32_t i = 0; i < hs; i++) h[i] += o_buf[i];
            acc_dn += read_utimer() - ts0;
        } else {
            // === Full GQA Attention Layer (with Q-packed sigmoid output gate & partial RoPE) ===
            float *q_gate_buf = qkv_buf;
            float *q_buf = conv_out;
            float *gate_attn_buf = z_buf;

            dispatch_q4_gemv(slab + L->q_qs_off, (const uint16_t *)(slab + L->q_sc_off), q_dim * 2u, hs, 0, q_gate_buf);
            dispatch_q4_gemv(slab + L->k_qs_off, (const uint16_t *)(slab + L->k_sc_off), kv_dim, hs, 0, k_buf);
            dispatch_q4_gemv(slab + L->v_qs_off, (const uint16_t *)(slab + L->v_sc_off), kv_dim, hs, 0, v_buf);

            const float *q_nw = (const float *)(slab + L->q_norm_off);
            for (uint32_t head = 0; head < n_heads; head++) {
                const float *q_src = q_gate_buf + head * (hd * 2u);
                const float *g_src = q_src + hd;
                __builtin_memcpy(gate_attn_buf + head * hd, g_src, hd * sizeof(float));
                dsp_rmsnorm(q_src, q_nw, hd, eps, head_tmp);
                dsp_rope_head(head_tmp, rotary_dim, cos_t, sin_t);
                __builtin_memcpy(q_buf + head * hd, head_tmp, hd * sizeof(float));
            }
            const float *k_nw = (const float *)(slab + L->k_norm_off);
            for (uint32_t head = 0; head < n_kv; head++) {
                float *kh = k_buf + head * hd;
                dsp_rmsnorm(kh, k_nw, hd, eps, head_tmp);
                dsp_rope_head(head_tmp, rotary_dim, cos_t, sin_t);
                __builtin_memcpy(kh, head_tmp, hd * sizeof(float));
            }
            float *kv_k_base = (float *)(state_buf + L->kv_k_off);
            float *kv_v_base = (float *)(state_buf + L->kv_v_off);
            __builtin_memcpy(kv_k_base + (size_t)pos * kv_dim, k_buf, kv_dim * sizeof(float));
            __builtin_memcpy(kv_v_base + (size_t)pos * kv_dim, v_buf, kv_dim * sizeof(float));

            g_ctx.job_kind = JOB_KIND_ATTN;
            g_ctx.attn_job.q_buf = q_buf;
            g_ctx.attn_job.kv_k_base = kv_k_base;
            g_ctx.attn_job.kv_v_base = kv_v_base;
            g_ctx.attn_job.gate_buf = gate_attn_buf;
            g_ctx.attn_job.attn_out = attn_out;
            g_ctx.attn_job.scores_base = scores;
            g_ctx.attn_job.attn_scale = attn_scale;
            g_ctx.attn_job.n_heads = n_heads;
            g_ctx.attn_job.n_kv = n_kv;
            g_ctx.attn_job.hd = hd;
            g_ctx.attn_job.kv_stride = kv_dim;
            g_ctx.attn_job.kv_capacity = sd->kv_capacity;
            g_ctx.attn_job.is_sliding = 0;
            g_ctx.attn_job.start_pos = 0;
            g_ctx.attn_job.seq_len = pos + 1u;
            dispatch_current_job();

            dispatch_quant_act(attn_out, q_dim);
            dispatch_q4_gemv(slab + L->o_qs_off, (const uint16_t *)(slab + L->o_sc_off), hs, q_dim, 0, o_buf);
            for (uint32_t i = 0; i < hs; i++) h[i] += o_buf[i];
            acc_attn += read_utimer() - ts0;
        }

        // === SwiGLU MLP + residual ===
        uint64_t ts1 = read_utimer();
        dsp_rmsnorm(h, (const float *)(slab + L->post_attn_norm_off), hs, eps, norm_buf);
        dispatch_quant_act(norm_buf, hs);
        dispatch_q4_gemv(slab + L->ffn_gate_qs_off, (const uint16_t *)(slab + L->ffn_gate_sc_off), inter, hs, 0, mlp_gate);
        dispatch_q4_gemv(slab + L->ffn_up_qs_off, (const uint16_t *)(slab + L->ffn_up_sc_off), inter, hs, 0, mlp_up);
        g_ctx.job_kind = JOB_KIND_SWIGLU_QUANT;
        g_ctx.quant_job.src0 = mlp_gate;
        g_ctx.quant_job.src1 = mlp_up;
        g_ctx.quant_job.cols = inter;
        dispatch_current_job();
        dispatch_q4_gemv(slab + L->ffn_down_qs_off, (const uint16_t *)(slab + L->ffn_down_sc_off), hs, inter, 0, mlp_down);
        for (uint32_t i = 0; i < hs; i++) h[i] += mlp_down[i];
        acc_mlp += read_utimer() - ts1;
    }

    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    if (locked && qurt_hvx_unlock) qurt_hvx_unlock();

    __builtin_memcpy(h_out, h, hs * sizeof(float));
    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = sd->num_layers;
    stats[3] = 0;
    if (pra[n_in + 2].buf.nLen >= 7u * sizeof(uint64_t)) {
        stats[4] = acc_dn;
        stats[5] = acc_attn;
        stats[6] = acc_mlp;
    }
    return 0;
}

// === Method 8: Qwen4-35B-A3B Hybrid MoE Layer (Dense Trunk on 4-HVX Hexagon, Top-8 Experts on ARM64) ===
typedef struct {
    uint32_t is_full_attn;
    uint32_t pos;
    uint32_t hidden_size;
    uint32_t hc_count;
    uint32_t hc_lowrank;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t rotary_dim;
    uint32_t ssm_num_k_heads;
    uint32_t ssm_num_v_heads;
    uint32_t ssm_state_size;
    uint32_t ssm_inner_size;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t shexp_inter;
    uint32_t kv_capacity;
    float    rms_norm_eps;
    uint32_t slab_dsp_va;
    uint32_t state_dsp_va;
    // HC Attn
    uint32_t hc_attn_norm_off;
    uint32_t hc_attn_down_qs_off, hc_attn_down_sc_off;
    uint32_t hc_attn_up_qs_off, hc_attn_up_sc_off;
    // DeltaNet (is_full_attn == 0)
    uint32_t qkv_gate_qs_off, qkv_gate_sc_off;
    uint32_t beta_alpha_f32_off;
    uint32_t ssm_out_qs_off, ssm_out_sc_off;
    uint32_t ssm_conv1d_off;
    uint32_t ssm_a_off;
    uint32_t ssm_dt_bias_off;
    uint32_t ssm_norm_off;
    uint32_t state_conv_off;
    uint32_t state_s_off;
    // Full Attn (is_full_attn == 1)
    uint32_t q_qs_off, q_sc_off;
    uint32_t k_qs_off, k_sc_off;
    uint32_t v_qs_off, v_sc_off;
    uint32_t o_qs_off, o_sc_off;
    uint32_t q_norm_off;
    uint32_t k_norm_off;
    uint32_t kv_k_off;
    uint32_t kv_v_off;
    // HC FFN
    uint32_t hc_ffn_norm_off;
    uint32_t hc_ffn_down_qs_off, hc_ffn_down_sc_off;
    uint32_t hc_ffn_up_qs_off, hc_ffn_up_sc_off;
    // Router (exact F32) + Shared Expert
    uint32_t router_f32_off;
    uint32_t shexp_gate_inp_off;
    uint32_t shexp_gate_qs_off, shexp_gate_sc_off;
    uint32_t shexp_up_qs_off, shexp_up_sc_off;
    uint32_t shexp_down_qs_off, shexp_down_sc_off;
} qwen4_layer_desc_t;

typedef struct {
    uint32_t top_idx[16];
    float    top_w[16];
} qwen4_route_out_t;

typedef struct {
    uint32_t top_k;
    uint32_t hs;
    uint32_t hc;
    uint32_t inter;
    uint32_t gate_bytes;
    uint32_t up_bytes;
    uint32_t gate_is_q4k;
    uint32_t up_is_q4k;
    uint32_t down_is_q4k;
    uint32_t has_next_layer;
    uint32_t return_h_streams;
    uint32_t exp_dsp_va[16];
    float    top_w[16];
    qwen4_layer_desc_t next_layer;
} qwen4_moe_step_desc_t;

static void dsp_hc_mix(
    const float *h_streams,
    const uint8_t *slab,
    uint32_t norm_off,
    uint32_t down_qs_off, uint32_t down_sc_off,
    uint32_t up_qs_off, uint32_t up_sc_off,
    uint32_t hs, uint32_t hc, uint32_t lr, float eps,
    float *hc_norm_buf, float *down_buf, float *up_buf,
    float *mixed_out, float *inj_out
) {
    uint32_t hc_hs = hc * hs;
    float inv_hc = 1.0f / (float)hc;
    const float *nw = (const float *)(slab + norm_off);
    for (uint32_t s = 0; s < hc; s++) {
        dsp_rmsnorm(h_streams + s * hs, nw + s * hs, hs, eps, hc_norm_buf + s * hs);
    }
    dispatch_quant_act(hc_norm_buf, hc_hs);
    dispatch_q4_gemv(slab + down_qs_off, (const uint16_t *)(slab + down_sc_off), lr + hc, hc_hs, 0, down_buf);

    for (uint32_t i = 0; i < lr; i++) {
        down_buf[i] = dsp_silu(down_buf[i] * inv_hc);
    }
    for (uint32_t s = 0; s < hc; s++) {
        inj_out[s] = 2.0f * dsp_sigmoid(down_buf[lr + s] * inv_hc);
    }
    dispatch_quant_act(down_buf, lr);
    dispatch_q4_gemv(slab + up_qs_off, (const uint16_t *)(slab + up_sc_off), hc_hs, lr, 0, up_buf);

    for (uint32_t d = 0; d < hs; d++) mixed_out[d] = 0.0f;
    for (uint32_t s = 0; s < hc; s++) {
        const float *up_s = up_buf + s * hs;
        const float *hn_s = hc_norm_buf + s * hs;
        for (uint32_t d = 0; d < hs; d++) {
            mixed_out[d] += dsp_sigmoid(up_s[d]) * hn_s[d];
        }
    }
    for (uint32_t d = 0; d < hs; d++) mixed_out[d] *= inv_hc;
}

// Run one Qwen4 dense trunk (HC Attn -> DeltaNet/FullGQA -> Attn Inject -> HC FFN -> Router -> Shared Expert)
// directly in-place on persistent L2 buffers `g_q4_h_streams`, `g_q4_mixed_in`, `g_q4_shexp_out`, `g_q4_ffn_inj`.
static void run_qwen4_trunk_inplace(
    const qwen4_layer_desc_t *L,
    const float *aux,
    qwen4_route_out_t *route_out
) {
    const uint8_t *slab = (const uint8_t *)(uintptr_t)L->slab_dsp_va;
    uint8_t *state_buf = (uint8_t *)(uintptr_t)L->state_dsp_va;

    uint32_t hs = L->hidden_size;
    uint32_t hc = L->hc_count;
    uint32_t lr = L->hc_lowrank;
    uint32_t n_heads = L->num_heads;
    uint32_t n_kv = L->num_kv_heads;
    uint32_t hd = L->head_dim;
    uint32_t rotary_dim = L->rotary_dim;
    uint32_t q_dim = n_heads * hd;
    uint32_t kv_dim = n_kv * hd;
    uint32_t n_kh = L->ssm_num_k_heads;
    uint32_t n_vh = L->ssm_num_v_heads;
    uint32_t d_k = L->ssm_state_size;
    uint32_t inner = L->ssm_inner_size;
    uint32_t d_v = inner / n_vh;
    uint32_t qk_dim = n_kh * d_k;
    uint32_t qkv_dim = 2u * qk_dim + inner;
    uint32_t pos = L->pos;
    float eps = L->rms_norm_eps;
    float attn_scale = 1.0f / dsp_sqrtf((float)hd);
    const float *cos_t = aux + 0;
    const float *sin_t = aux + 64;

    uint8_t *vbase = g_l2_scratch;
    float *hc_norm_buf   = (float *)(vbase +   0u * 1024u); // 32 KB
    float *hc_up_buf     = (float *)(vbase +  32u * 1024u); // 32 KB
    float *sublayer_out  = (float *)(vbase +  64u * 1024u); //  8 KB
    float *qkv_gate_buf  = (float *)(vbase +  72u * 1024u); // 48 KB
    float *conv_out      = (float *)(vbase + 120u * 1024u); // 32 KB
    float *attn_out      = (float *)(vbase + 152u * 1024u); // 16 KB
    float *k_buf         = (float *)(vbase + 168u * 1024u); //  8 KB
    float *v_buf         = (float *)(vbase + 176u * 1024u); //  8 KB
    float *shexp_gate    = (float *)(vbase + 184u * 1024u); //  8 KB
    float *shexp_up      = (float *)(vbase + 192u * 1024u); //  8 KB
    float *head_tmp      = (float *)(vbase + 200u * 1024u); //  4 KB
    float *down_buf      = (float *)(vbase + 204u * 1024u); //  4 KB
    float *router_logits = (float *)(vbase + 208u * 1024u); //  4 KB
    float *scores        = (float *)(vbase + 224u * 1024u); // 256 KB
    float beta_alpha[64], attn_inj[4];

    // 1. Attention Hyper-Connection mix
    dsp_hc_mix(
        g_q4_h_streams, slab,
        L->hc_attn_norm_off,
        L->hc_attn_down_qs_off, L->hc_attn_down_sc_off,
        L->hc_attn_up_qs_off, L->hc_attn_up_sc_off,
        hs, hc, lr, eps,
        hc_norm_buf, down_buf, hc_up_buf,
        g_q4_mixed_in, attn_inj
    );
    dispatch_quant_act(g_q4_mixed_in, hs);

    // 2. DeltaNet or Full GQA
    if (!L->is_full_attn) {
        dispatch_q4_gemv(
            slab + L->qkv_gate_qs_off, (const uint16_t *)(slab + L->qkv_gate_sc_off),
            qkv_dim + inner, hs, 0, qkv_gate_buf
        );
        hvx_f32_gemv_small((const float *)(slab + L->beta_alpha_f32_off), g_q4_mixed_in, 2u * n_vh, hs, beta_alpha);

        g_ctx.job_kind = JOB_KIND_CONV_SILU;
        g_ctx.conv_job.qkv_in = qkv_gate_buf;
        g_ctx.conv_job.conv_w = (const float *)(slab + L->ssm_conv1d_off);
        g_ctx.conv_job.conv_hist = (float *)(state_buf + L->state_conv_off);
        g_ctx.conv_job.conv_out = conv_out;
        g_ctx.conv_job.qkv_dim = qkv_dim;
        dispatch_current_job();

        g_ctx.job_kind = JOB_KIND_DELTANET;
        g_ctx.dn_job.q_all = conv_out;
        g_ctx.dn_job.k_all = conv_out + qk_dim;
        g_ctx.dn_job.v_all = conv_out + 2u * qk_dim;
        g_ctx.dn_job.z_all = qkv_gate_buf + qkv_dim;
        g_ctx.dn_job.beta_raw = beta_alpha;
        g_ctx.dn_job.alpha = beta_alpha + n_vh;
        g_ctx.dn_job.ssm_a = (const float *)(slab + L->ssm_a_off);
        g_ctx.dn_job.ssm_dt_bias = (const float *)(slab + L->ssm_dt_bias_off);
        g_ctx.dn_job.ssm_norm = (const float *)(slab + L->ssm_norm_off);
        g_ctx.dn_job.s_state = (float *)(state_buf + L->state_s_off);
        g_ctx.dn_job.y_out = attn_out;
        g_ctx.dn_job.n_k_heads = n_kh;
        g_ctx.dn_job.n_v_heads = n_vh;
        g_ctx.dn_job.d_k = d_k;
        g_ctx.dn_job.d_v = d_v;
        g_ctx.dn_job.eps = eps;
        g_ctx.dn_job.use_sigmoid_gate = 1u;
        dispatch_current_job();

        dispatch_quant_act(attn_out, inner);
        dispatch_q4_gemv(
            slab + L->ssm_out_qs_off, (const uint16_t *)(slab + L->ssm_out_sc_off),
            hs, inner, 0, sublayer_out
        );
    } else {
        float *q_gate_buf = qkv_gate_buf;
        float *q_buf = conv_out;
        float *gate_attn_buf = conv_out + q_dim;

        dispatch_q4_gemv(slab + L->q_qs_off, (const uint16_t *)(slab + L->q_sc_off), q_dim * 2u, hs, 0, q_gate_buf);
        dispatch_q4_gemv(slab + L->k_qs_off, (const uint16_t *)(slab + L->k_sc_off), kv_dim, hs, 0, k_buf);
        dispatch_q4_gemv(slab + L->v_qs_off, (const uint16_t *)(slab + L->v_sc_off), kv_dim, hs, 0, v_buf);

        const float *q_nw = (const float *)(slab + L->q_norm_off);
        for (uint32_t head = 0; head < n_heads; head++) {
            const float *q_src = q_gate_buf + head * (hd * 2u);
            const float *g_src = q_src + hd;
            __builtin_memcpy(gate_attn_buf + head * hd, g_src, hd * sizeof(float));
            dsp_rmsnorm(q_src, q_nw, hd, eps, head_tmp);
            dsp_rope_head(head_tmp, rotary_dim, cos_t, sin_t);
            __builtin_memcpy(q_buf + head * hd, head_tmp, hd * sizeof(float));
        }
        const float *k_nw = (const float *)(slab + L->k_norm_off);
        for (uint32_t head = 0; head < n_kv; head++) {
            float *kh = k_buf + head * hd;
            dsp_rmsnorm(kh, k_nw, hd, eps, head_tmp);
            dsp_rope_head(head_tmp, rotary_dim, cos_t, sin_t);
            __builtin_memcpy(kh, head_tmp, hd * sizeof(float));
        }
        float *kv_k_base = (float *)(state_buf + L->kv_k_off);
        float *kv_v_base = (float *)(state_buf + L->kv_v_off);
        __builtin_memcpy(kv_k_base + (size_t)pos * kv_dim, k_buf, kv_dim * sizeof(float));
        __builtin_memcpy(kv_v_base + (size_t)pos * kv_dim, v_buf, kv_dim * sizeof(float));

        g_ctx.job_kind = JOB_KIND_ATTN;
        g_ctx.attn_job.q_buf = q_buf;
        g_ctx.attn_job.kv_k_base = kv_k_base;
        g_ctx.attn_job.kv_v_base = kv_v_base;
        g_ctx.attn_job.gate_buf = gate_attn_buf;
        g_ctx.attn_job.attn_out = attn_out;
        g_ctx.attn_job.scores_base = scores;
        g_ctx.attn_job.attn_scale = attn_scale;
        g_ctx.attn_job.n_heads = n_heads;
        g_ctx.attn_job.n_kv = n_kv;
        g_ctx.attn_job.hd = hd;
        g_ctx.attn_job.kv_stride = kv_dim;
        g_ctx.attn_job.kv_capacity = L->kv_capacity;
        g_ctx.attn_job.is_sliding = 0;
        g_ctx.attn_job.start_pos = 0;
        g_ctx.attn_job.seq_len = pos + 1u;
        dispatch_current_job();

        dispatch_quant_act(attn_out, q_dim);
        dispatch_q4_gemv(slab + L->o_qs_off, (const uint16_t *)(slab + L->o_sc_off), hs, q_dim, 0, sublayer_out);
    }

    // 3. Inject attention output into 4 Hyper-Connection streams
    for (uint32_t s = 0; s < hc; s++) {
        float w = attn_inj[s];
        float *hs_s = g_q4_h_streams + s * hs;
        for (uint32_t d = 0; d < hs; d++) hs_s[d] += sublayer_out[d] * w;
    }

    // 4. FFN Hyper-Connection mix
    dsp_hc_mix(
        g_q4_h_streams, slab,
        L->hc_ffn_norm_off,
        L->hc_ffn_down_qs_off, L->hc_ffn_down_sc_off,
        L->hc_ffn_up_qs_off, L->hc_ffn_up_sc_off,
        hs, hc, lr, eps,
        hc_norm_buf, down_buf, hc_up_buf,
        g_q4_mixed_in, g_q4_ffn_inj
    );

    // 5. Router (exact F32 -> softmax -> Top-K normalized)
    uint32_t n_exp = L->num_experts;
    uint32_t top_k = L->top_k;
    hvx_f32_gemv_small((const float *)(slab + L->router_f32_off), g_q4_mixed_in, n_exp, hs, router_logits);
    float max_r = -1e30f;
    for (uint32_t e = 0; e < n_exp; e++) {
        if (router_logits[e] > max_r) max_r = router_logits[e];
    }
    float sum_r = 0.0f;
    for (uint32_t e = 0; e < n_exp; e++) {
        router_logits[e] = dsp_expf(router_logits[e] - max_r);
        sum_r += router_logits[e];
    }
    float inv_r = 1.0f / sum_r;
    for (uint32_t e = 0; e < n_exp; e++) router_logits[e] *= inv_r;

    for (uint32_t k = 0; k < top_k; k++) {
        route_out->top_idx[k] = 0u;
        route_out->top_w[k] = -1e30f;
    }
    for (uint32_t e = 0; e < n_exp; e++) {
        float p = router_logits[e];
        if (p > route_out->top_w[top_k - 1u]) {
            uint32_t ins = top_k - 1u;
            while (ins > 0u && p > route_out->top_w[ins - 1u]) {
                route_out->top_idx[ins] = route_out->top_idx[ins - 1u];
                route_out->top_w[ins] = route_out->top_w[ins - 1u];
                ins--;
            }
            route_out->top_idx[ins] = e;
            route_out->top_w[ins] = p;
        }
    }
    float top_sum = 0.0f;
    for (uint32_t k = 0; k < top_k; k++) top_sum += route_out->top_w[k];
    float inv_top = top_sum > 0.0f ? (1.0f / top_sum) : 1.0f;
    for (uint32_t k = 0; k < top_k; k++) route_out->top_w[k] *= inv_top;

    // 6. Gated Shared Expert (kept hot in g_q4_shexp_out for Method 9!)
    const float *sh_inp = (const float *)(slab + L->shexp_gate_inp_off);
    float sh_dot = 0.0f;
    for (uint32_t d = 0; d < hs; d++) sh_dot += g_q4_mixed_in[d] * sh_inp[d];
    float sh_scale = dsp_sigmoid(sh_dot);

    dispatch_quant_act(g_q4_mixed_in, hs);
    dispatch_q4_gemv(slab + L->shexp_gate_qs_off, (const uint16_t *)(slab + L->shexp_gate_sc_off), L->shexp_inter, hs, 0, shexp_gate);
    dispatch_q4_gemv(slab + L->shexp_up_qs_off, (const uint16_t *)(slab + L->shexp_up_sc_off), L->shexp_inter, hs, 0, shexp_up);
    g_ctx.job_kind = JOB_KIND_SWIGLU_QUANT;
    g_ctx.quant_job.src0 = shexp_gate;
    g_ctx.quant_job.src1 = shexp_up;
    g_ctx.quant_job.cols = L->shexp_inter;
    dispatch_current_job();
    dispatch_q4_gemv(slab + L->shexp_down_qs_off, (const uint16_t *)(slab + L->shexp_down_sc_off), hs, L->shexp_inter, 0, sublayer_out);
    for (uint32_t d = 0; d < hs; d++) g_q4_shexp_out[d] = sh_scale * sublayer_out[d];
}

// Method 8: Start a Qwen4 layer from host h_streams_in (Layer 0 or Layer 1 post-PLE).
// Keeps h_streams/mixed_in/shexp_out/ffn_inj hot in Hexagon L2; returns ONLY 128B routing!
// in[0]: qwen4_layer_desc_t
// in[1]: aux_buf [cos(64), sin(64)]
// in[2]: h_streams_in[hc_count * hidden_size]
// out[0]: qwen4_route_out_t
// out[1]: uint64_t[4] stats
static int op_run_qwen4_layer_start(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 3 || n_out < 2) return -1;
    const qwen4_layer_desc_t *L = (const qwen4_layer_desc_t *)pra[0].buf.pv;
    const float *aux = (const float *)pra[1].buf.pv;
    const float *h_in = (const float *)pra[2].buf.pv;
    qwen4_route_out_t *ro = (qwen4_route_out_t *)pra[n_in].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 1].buf.pv;

    __builtin_memcpy(g_q4_h_streams, h_in, (size_t)L->hc_count * L->hidden_size * sizeof(float));

    int locked = 0;
    if (qurt_hvx_lock && qurt_hvx_lock(1) == 0) locked = 1;
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();

    run_qwen4_trunk_inplace(L, aux, ro);

    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    if (locked && qurt_hvx_unlock) qurt_hvx_unlock();

    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = 0;
    stats[3] = 0;
    return 0;
}

// Method 9: Execute Top-8 Q2_K MoE experts on 4-HVX Hexagon, inject into g_q4_h_streams,
// and optionally fuse the ENTIRE next layer's dense trunk + router + shared expert in the same RPC!
// in[0]: qwen4_moe_step_desc_t
// in[1]: aux_buf [cos(64), sin(64)]
// in[2..n_in]: optional newly-filled LRU miss slot buffers (auto cache-synced by FastRPC!)
// out[0]: qwen4_route_out_t (populated when has_next_layer == 1)
// out[1]: h_streams_out (populated when return_h_streams == 1; 4B dummy otherwise)
// out[2]: uint64_t[4] { cycles, total_ticks, moe_ticks, trunk_ticks }
static int op_run_qwen4_moe_and_next(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 2 || n_out < 3) return -1;
    const qwen4_moe_step_desc_t *D = (const qwen4_moe_step_desc_t *)pra[0].buf.pv;
    const float *aux = (const float *)pra[1].buf.pv;
    qwen4_route_out_t *ro = (qwen4_route_out_t *)pra[n_in].buf.pv;
    float *h_out = (float *)pra[n_in + 1].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 2].buf.pv;

    uint32_t hs = D->hs;
    uint32_t hc = D->hc;

    int locked = 0;
    if (qurt_hvx_lock && qurt_hvx_lock(1) == 0) locked = 1;
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();

    // 1. Quantize g_q4_mixed_in[2048] into HVX Q2_K and/or Q4_K activation format & run 8 experts!
    if (!D->gate_is_q4k || !D->up_is_q4k) {
        quantize_act_q2k(g_q4_mixed_in, hs, g_q2k_x_vec, g_q2k_x_sc, g_q2k_x_msum);
    }
    if (D->gate_is_q4k || D->up_is_q4k) {
        quantize_act_q4k(g_q4_mixed_in, hs, g_q4k_x_lo, g_q4k_x_hi, g_q4k_x_sc, g_q4k_x_msum);
    }

    g_ctx.job_kind = JOB_KIND_Q2K_EXPERTS;
    g_ctx.q2k_job.top_k = D->top_k;
    g_ctx.q2k_job.hs = hs;
    g_ctx.q2k_job.inter = D->inter;
    g_ctx.q2k_job.gate_bytes = D->gate_bytes;
    g_ctx.q2k_job.up_bytes = D->up_bytes;
    g_ctx.q2k_job.gate_is_q4k = D->gate_is_q4k;
    g_ctx.q2k_job.up_is_q4k = D->up_is_q4k;
    g_ctx.q2k_job.down_is_q4k = D->down_is_q4k;
    for (uint32_t k = 0; k < D->top_k; k++) {
        g_ctx.q2k_job.exp_dsp_va[k] = D->exp_dsp_va[k];
        g_ctx.q2k_job.top_w[k] = D->top_w[k];
    }
    for (uint32_t t = 0; t < g_ctx.n_threads; t++) {
        g_ctx.q2k_job.thr_out[t] = g_q4_thr_moe[t];
    }
    dispatch_current_job();

    // 2. Reduce 4 per-thread expert accumulators + shared expert and inject into 4 HC streams
    uint32_t nt = g_ctx.n_threads;
    for (uint32_t d = 0; d < hs; d++) {
        float acc = g_q4_shexp_out[d];
        for (uint32_t t = 0; t < nt; t++) acc += g_q4_thr_moe[t][d];
        for (uint32_t s = 0; s < hc; s++) {
            g_q4_h_streams[s * hs + d] += acc * g_q4_ffn_inj[s];
        }
    }
    uint64_t t_moe = read_utimer();

    // 3. Optionally fuse the entire next layer's dense trunk right inside the same RPC!
    if (D->has_next_layer) {
        run_qwen4_trunk_inplace(&D->next_layer, aux, ro);
    }
    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    if (locked && qurt_hvx_unlock) qurt_hvx_unlock();

    if (D->return_h_streams) {
        __builtin_memcpy(h_out, g_q4_h_streams, (size_t)hc * hs * sizeof(float));
    }
    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = t_moe - t0;
    stats[3] = t1 - t_moe;
    return 0;
}

// Method 10: Batched Multi-Token Q4_G32 Prefill GEMM on 4-HVX (up to 4 tokens per call)
// in[0]: dummy (if dsp_va != 0) or weight_buf
// in[1]: x_batch[batch * cols] f32
// in[2]: uint32_t[6] { rows, cols, sc_off, batch, dsp_va, 0 }
// out[0]: y_batch[batch * rows] f32
// out[1]: uint64_t[4] stats
static int op_q4_gemm_batch(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 3 || n_out < 2) return -1;
    const uint32_t *params = (const uint32_t *)pra[2].buf.pv;
    uint32_t rows = params[0];
    uint32_t cols = params[1];
    uint32_t sc_off = params[2];
    uint32_t batch = params[3];
    uint32_t dsp_va = params[4];
    if (batch == 0u || batch > MAX_PREFILL_B || cols > 10240u || (cols & 255u) != 0u) return -2;

    const uint8_t *w_base = dsp_va ? (const uint8_t *)(uintptr_t)dsp_va : (const uint8_t *)pra[0].buf.pv;
    const float *x_all = (const float *)pra[1].buf.pv;
    float *y_all = (float *)pra[n_in].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 1].buf.pv;

    uint32_t n_groups = cols >> 5;
    for (uint32_t t = 0; t < batch; t++) {
        const float *xt = x_all + (size_t)t * cols;
        for (uint32_t g = 0; g < n_groups; g++) {
            const float *blk = xt + (g << 5);
            float amax = 0.0f;
            for (uint32_t i = 0; i < 32; i++) {
                float v = blk[i];
                if (v < 0.0f) v = -v;
                if (v > amax) amax = v;
            }
            float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
            float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
            g_xb_sc[t][g] = f32_to_f16_bits(scale);
            int8_t *dl = g_xb_lo[t] + (g << 4);
            int8_t *dh = g_xb_hi[t] + (g << 4);
            int32_t s = 0;
            for (uint32_t i = 0; i < 16; i++) {
                float v0 = blk[i] * inv;
                int32_t q0 = (int32_t)(v0 >= 0.0f ? (v0 + 0.5f) : (v0 - 0.5f));
                if (q0 > 127) q0 = 127;
                if (q0 < -127) q0 = -127;
                dl[i] = (int8_t)q0;
                s += q0;
                float v1 = blk[i + 16] * inv;
                int32_t q1 = (int32_t)(v1 >= 0.0f ? (v1 + 0.5f) : (v1 - 0.5f));
                if (q1 > 127) q1 = 127;
                if (q1 < -127) q1 = -127;
                dh[i] = (int8_t)q1;
                s += q1;
            }
            g_xb_sum[t][g] = s << 3;
        }
    }

    int locked = 0;
    if (qurt_hvx_lock && qurt_hvx_lock(1) == 0) locked = 1;
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();

    g_ctx.job_kind = JOB_KIND_Q4_GEMM_B;
    g_ctx.gemm_b_job.qs_all = w_base;
    g_ctx.gemm_b_job.sc_all = (const uint16_t *)(w_base + sc_off);
    g_ctx.gemm_b_job.rows = rows;
    g_ctx.gemm_b_job.cols = cols;
    g_ctx.gemm_b_job.batch = batch;
    g_ctx.gemm_b_job.out = y_all;
    dispatch_current_job();

    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    if (locked && qurt_hvx_unlock) qurt_hvx_unlock();

    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = batch;
    stats[3] = 0;
    return 0;
}

// Method 11: Sub-4-bit Symmetric 2.5 bpw Q2_G32 GEMV on 4-HVX (44.4% less DRAM than Q4_G32!)
// in[0]: dummy (if dsp_va != 0) or weight_buf
// in[1]: x[cols] f32
// in[2]: uint32_t[4] { rows, cols, sc_off, dsp_va }
// out[0]: y[rows] f32
// out[1]: uint64_t[4] stats
static int op_q2_g32_gemv(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 3 || n_out < 2) return -1;
    const uint32_t *params = (const uint32_t *)pra[2].buf.pv;
    uint32_t rows = params[0];
    uint32_t cols = params[1];
    uint32_t sc_off = params[2];
    uint32_t dsp_va = params[3];
    if (cols > 8192u || (cols & 511u) != 0u) return -2;

    const uint8_t *w_base = dsp_va ? (const uint8_t *)(uintptr_t)dsp_va : (const uint8_t *)pra[0].buf.pv;
    const float *x = (const float *)pra[1].buf.pv;
    float *y = (float *)pra[n_in].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 1].buf.pv;

    uint32_t n_groups = cols >> 5;
    for (uint32_t g = 0; g < n_groups; g++) {
        const float *blk = x + (g << 5);
        float amax = 0.0f;
        for (uint32_t i = 0; i < 32; i++) {
            float v = blk[i];
            if (v < 0.0f) v = -v;
            if (v > amax) amax = v;
        }
        float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
        float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
        g_x_q2g_sc[g] = scale;
        int32_t s = 0;
        for (uint32_t q = 0; q < 4u; q++) {
            int8_t *dst = g_x_q2g[q] + (g << 3);
            for (uint32_t j = 0; j < 8u; j++) {
                float vf = blk[q * 8u + j] * inv;
                int32_t qi = (int32_t)(vf >= 0.0f ? (vf + 0.5f) : (vf - 0.5f));
                if (qi > 127) qi = 127;
                if (qi < -127) qi = -127;
                dst[j] = (int8_t)qi;
                s += qi;
            }
        }
        g_x_q2g_sum[g] = (float)s;
    }

    int locked = 0;
    if (qurt_hvx_lock && qurt_hvx_lock(1) == 0) locked = 1;
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();

    g_ctx.job_kind = JOB_KIND_Q2_G32_GEMV;
    g_ctx.q2g_job.qs_all = w_base;
    g_ctx.q2g_job.sc_all = (const uint16_t *)(w_base + sc_off);
    g_ctx.q2g_job.rows = rows;
    g_ctx.q2g_job.cols = cols;
    g_ctx.q2g_job.out = y;
    dispatch_current_job();

    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    if (locked && qurt_hvx_unlock) qurt_hvx_unlock();

    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = rows;
    stats[3] = cols;
    return 0;
}

static inline void dispatch_quant_xb(const float *x_all, uint32_t batch, uint32_t cols) {
    g_ctx.job_kind = JOB_KIND_QUANT_B;
    g_ctx.quant_job.src0 = x_all;
    g_ctx.quant_job.src1 = NULL;
    g_ctx.quant_job.cols = cols;
    g_ctx.quant_job.batch = batch;
    dispatch_current_job();
}

static inline void dispatch_swiglu_quant_xb(const float *gate_all, const float *up_all, uint32_t batch, uint32_t cols) {
    g_ctx.job_kind = JOB_KIND_SWIGLU_QB;
    g_ctx.quant_job.src0 = gate_all;
    g_ctx.quant_job.src1 = up_all;
    g_ctx.quant_job.cols = cols;
    g_ctx.quant_job.batch = batch;
    dispatch_current_job();
}

static inline void dispatch_q4_gemm_b(
    const uint8_t *qs_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out
) {
    g_ctx.job_kind = JOB_KIND_Q4_GEMM_B;
    g_ctx.gemm_b_job.qs_all = qs_all;
    g_ctx.gemm_b_job.sc_all = sc_all;
    g_ctx.gemm_b_job.rows = rows;
    g_ctx.gemm_b_job.cols = cols;
    g_ctx.gemm_b_job.batch = batch;
    g_ctx.gemm_b_job.out = out;
    dispatch_current_job();
}

// Method 12: Batched Multi-Token Qwen3.5 Slab Prefill on 4-HVX (up to 8 prompt tokens per slab pass!)
// Streams every Q4 weight matrix from LPDDR5X ONCE per B prompt tokens via INT8 vrmpybusv!
// in[0]: slab_buf (or 4B dummy if slab_dsp_va != 0)
// in[1]: qwen35_slab_desc_t (sd->pos = starting position pos0)
// in[2]: aux_batch[B * 128] ([cos(64), sin(64)] per token)
// in[3]: h_in_batch[B * hidden_size]
// out[0]: h_out_batch[B * hidden_size]
// out[1]: state_buf (or 4B dummy if state_dsp_va != 0)
// out[2]: uint64_t[8] stats
static int op_run_qwen35_slab_prefill(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 4 || n_out < 3) return -1;
    const qwen35_slab_desc_t *sd = (const qwen35_slab_desc_t *)pra[1].buf.pv;
    const uint8_t *slab = sd->slab_dsp_va
        ? (const uint8_t *)(uintptr_t)sd->slab_dsp_va
        : (const uint8_t *)pra[0].buf.pv;
    const float *aux_all = (const float *)pra[2].buf.pv;
    const float *h_in = (const float *)pra[3].buf.pv;
    float *h_out = (float *)pra[n_in].buf.pv;
    uint8_t *state_buf = sd->state_dsp_va
        ? (uint8_t *)(uintptr_t)sd->state_dsp_va
        : (uint8_t *)pra[n_in + 1].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 2].buf.pv;

    uint32_t hs = sd->hidden_size;
    uint32_t inter = sd->intermediate_size;
    uint32_t n_heads = sd->num_heads;
    uint32_t n_kv = sd->num_kv_heads;
    uint32_t hd = sd->head_dim;
    uint32_t rotary_dim = sd->rotary_dim;
    uint32_t q_dim = n_heads * hd;
    uint32_t kv_dim = n_kv * hd;
    uint32_t n_kh = sd->ssm_num_k_heads;
    uint32_t n_vh = sd->ssm_num_v_heads;
    uint32_t d_k = sd->ssm_state_size;
    uint32_t inner = sd->ssm_inner_size;
    uint32_t d_v = inner / n_vh;
    uint32_t qk_dim = n_kh * d_k;
    uint32_t qkv_dim = 2u * qk_dim + inner;
    uint32_t pos0 = sd->pos;
    float eps = sd->rms_norm_eps;
    float attn_scale = 1.0f / dsp_sqrtf((float)hd);

    uint32_t batch = pra[3].buf.nLen / (hs * (uint32_t)sizeof(float));
    if (batch == 0u || batch > MAX_PREFILL_B) return -2;

    size_t off = 0;
    #define ALLOC_B(n_f32) ({ float *_p = (float *)(g_prefill_l2 + off); off += (((size_t)(n_f32) * 4u) + 127u) & ~127u; _p; })
    float *h_b        = ALLOC_B(batch * hs);
    float *norm_b     = ALLOC_B(batch * hs);
    uint32_t qkv_max  = qkv_dim > (q_dim * 2u) ? qkv_dim : (q_dim * 2u);
    float *qkv_b      = ALLOC_B(batch * qkv_max);
    uint32_t z_max    = inner > q_dim ? inner : q_dim;
    float *z_b        = ALLOC_B(batch * z_max);
    float *attn_b     = ALLOC_B(batch * z_max);
    float *o_b        = ALLOC_B(batch * hs);
    float *k_b        = ALLOC_B(batch * kv_dim);
    float *v_b        = ALLOC_B(batch * kv_dim);
    float *mlp_gate_b = ALLOC_B(batch * inter);
    float *mlp_up_b   = ALLOC_B(batch * inter);
    #undef ALLOC_B
    if (off > sizeof(g_prefill_l2)) return -3;

    float *q_buf      = (float *)(g_l2_scratch +  64u * 1024u); // 64 KB
    float *gate_attn  = (float *)(g_l2_scratch + 128u * 1024u); // 32 KB
    float *head_tmp   = (float *)(g_l2_scratch + 160u * 1024u); //  4 KB
    float *scores     = (float *)(g_l2_scratch + 164u * 1024u); // 256 KB
    float alpha_buf[MAX_PREFILL_B][64];
    float beta_buf[MAX_PREFILL_B][64];

    __builtin_memcpy(h_b, h_in, (size_t)batch * hs * sizeof(float));

    int locked = 0;
    if (qurt_hvx_lock && qurt_hvx_lock(1) == 0) locked = 1;

    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    uint64_t acc_dn = 0, acc_attn = 0, acc_mlp = 0;

    for (uint32_t li = 0; li < sd->num_layers; li++) {
        const qwen35_layer_desc_t *L = &sd->layers[li];
        uint64_t ts0 = read_utimer();

        const float *an_w = (const float *)(slab + L->attn_norm_off);
        for (uint32_t t = 0; t < batch; t++) {
            dsp_rmsnorm(h_b + (size_t)t * hs, an_w, hs, eps, norm_b + (size_t)t * hs);
        }
        dispatch_quant_xb(norm_b, batch, hs);

        if (!L->is_full_attn) {
            dispatch_q4_gemm_b(slab + L->qkv_qs_off, (const uint16_t *)(slab + L->qkv_sc_off), qkv_dim, hs, batch, qkv_b);
            dispatch_q4_gemm_b(slab + L->gate_dn_qs_off, (const uint16_t *)(slab + L->gate_dn_sc_off), inner, hs, batch, z_b);
            for (uint32_t t = 0; t < batch; t++) {
                hvx_f32_gemv_small((const float *)(slab + L->ssm_alpha_f32_off), norm_b + (size_t)t * hs, n_vh, hs, alpha_buf[t]);
                hvx_f32_gemv_small((const float *)(slab + L->ssm_beta_f32_off), norm_b + (size_t)t * hs, n_vh, hs, beta_buf[t]);
            }

            // Batched Conv1D+SiLU in-place across all B tokens (1 dispatch, conv_hist in registers!)
            g_ctx.job_kind = JOB_KIND_CONV_SILU_B;
            g_ctx.conv_job.conv_w = (const float *)(slab + L->ssm_conv1d_off);
            g_ctx.conv_job.conv_hist = (float *)(state_buf + L->state_conv_off);
            g_ctx.conv_job.conv_out = qkv_b;
            g_ctx.conv_job.qkv_dim = qkv_dim;
            g_ctx.conv_job.batch = batch;
            dispatch_current_job();

            // Batched L2-resident DeltaNet recurrence across all B tokens (1 dispatch, 64 KB state hot in L2!)
            g_ctx.job_kind = JOB_KIND_DELTANET_B;
            g_ctx.dn_job.q_all = qkv_b;
            g_ctx.dn_job.z_all = z_b;
            g_ctx.dn_job.alpha = &alpha_buf[0][0];
            g_ctx.dn_job.beta_raw = &beta_buf[0][0];
            g_ctx.dn_job.ssm_a = (const float *)(slab + L->ssm_a_off);
            g_ctx.dn_job.ssm_dt_bias = (const float *)(slab + L->ssm_dt_bias_off);
            g_ctx.dn_job.ssm_norm = (const float *)(slab + L->ssm_norm_off);
            g_ctx.dn_job.s_state = (float *)(state_buf + L->state_s_off);
            g_ctx.dn_job.y_out = attn_b;
            g_ctx.dn_job.n_k_heads = n_kh;
            g_ctx.dn_job.n_v_heads = n_vh;
            g_ctx.dn_job.d_k = d_k;
            g_ctx.dn_job.d_v = d_v;
            g_ctx.dn_job.eps = eps;
            g_ctx.dn_job.use_sigmoid_gate = 0u;
            g_ctx.dn_job.batch = batch;
            g_ctx.dn_job.qkv_stride = qkv_dim;
            g_ctx.dn_job.z_stride = inner;
            g_ctx.dn_job.ab_stride = 64u;
            dispatch_current_job();

            dispatch_quant_xb(attn_b, batch, inner);
            dispatch_q4_gemm_b(slab + L->ssm_out_qs_off, (const uint16_t *)(slab + L->ssm_out_sc_off), hs, inner, batch, o_b);
            uint32_t tot_h = batch * hs;
            for (uint32_t i = 0; i < tot_h; i++) h_b[i] += o_b[i];
            acc_dn += read_utimer() - ts0;
        } else {
            dispatch_q4_gemm_b(slab + L->q_qs_off, (const uint16_t *)(slab + L->q_sc_off), q_dim * 2u, hs, batch, qkv_b);
            dispatch_q4_gemm_b(slab + L->k_qs_off, (const uint16_t *)(slab + L->k_sc_off), kv_dim, hs, batch, k_b);
            dispatch_q4_gemm_b(slab + L->v_qs_off, (const uint16_t *)(slab + L->v_sc_off), kv_dim, hs, batch, v_b);

            const float *q_nw = (const float *)(slab + L->q_norm_off);
            const float *k_nw = (const float *)(slab + L->k_norm_off);
            float *kv_k_base = (float *)(state_buf + L->kv_k_off);
            float *kv_v_base = (float *)(state_buf + L->kv_v_off);

            for (uint32_t t = 0; t < batch; t++) {
                uint32_t p_cur = pos0 + t;
                const float *cos_t = aux_all + (size_t)t * 128u;
                const float *sin_t = cos_t + 64u;
                const float *qg = qkv_b + (size_t)t * (q_dim * 2u);
                float *kt = k_b + (size_t)t * kv_dim;
                const float *vt = v_b + (size_t)t * kv_dim;

                for (uint32_t head = 0; head < n_heads; head++) {
                    const float *q_src = qg + head * (hd * 2u);
                    __builtin_memcpy(gate_attn + head * hd, q_src + hd, hd * sizeof(float));
                    dsp_rmsnorm(q_src, q_nw, hd, eps, head_tmp);
                    dsp_rope_head(head_tmp, rotary_dim, cos_t, sin_t);
                    __builtin_memcpy(q_buf + head * hd, head_tmp, hd * sizeof(float));
                }
                for (uint32_t head = 0; head < n_kv; head++) {
                    float *kh = kt + head * hd;
                    dsp_rmsnorm(kh, k_nw, hd, eps, head_tmp);
                    dsp_rope_head(head_tmp, rotary_dim, cos_t, sin_t);
                    __builtin_memcpy(kh, head_tmp, hd * sizeof(float));
                }
                __builtin_memcpy(kv_k_base + (size_t)p_cur * kv_dim, kt, kv_dim * sizeof(float));
                __builtin_memcpy(kv_v_base + (size_t)p_cur * kv_dim, vt, kv_dim * sizeof(float));

                g_ctx.job_kind = JOB_KIND_ATTN;
                g_ctx.attn_job.q_buf = q_buf;
                g_ctx.attn_job.kv_k_base = kv_k_base;
                g_ctx.attn_job.kv_v_base = kv_v_base;
                g_ctx.attn_job.gate_buf = gate_attn;
                g_ctx.attn_job.attn_out = attn_b + (size_t)t * q_dim;
                g_ctx.attn_job.scores_base = scores;
                g_ctx.attn_job.attn_scale = attn_scale;
                g_ctx.attn_job.n_heads = n_heads;
                g_ctx.attn_job.n_kv = n_kv;
                g_ctx.attn_job.hd = hd;
                g_ctx.attn_job.kv_stride = kv_dim;
                g_ctx.attn_job.kv_capacity = sd->kv_capacity;
                g_ctx.attn_job.is_sliding = 0;
                g_ctx.attn_job.start_pos = 0;
                g_ctx.attn_job.seq_len = p_cur + 1u;
                dispatch_current_job();
            }

            dispatch_quant_xb(attn_b, batch, q_dim);
            dispatch_q4_gemm_b(slab + L->o_qs_off, (const uint16_t *)(slab + L->o_sc_off), hs, q_dim, batch, o_b);
            uint32_t tot_h = batch * hs;
            for (uint32_t i = 0; i < tot_h; i++) h_b[i] += o_b[i];
            acc_attn += read_utimer() - ts0;
        }

        // === Batched SwiGLU MLP + residual ===
        uint64_t ts1 = read_utimer();
        const float *pn_w = (const float *)(slab + L->post_attn_norm_off);
        for (uint32_t t = 0; t < batch; t++) {
            dsp_rmsnorm(h_b + (size_t)t * hs, pn_w, hs, eps, norm_b + (size_t)t * hs);
        }
        dispatch_quant_xb(norm_b, batch, hs);
        dispatch_q4_gemm_b(slab + L->ffn_gate_qs_off, (const uint16_t *)(slab + L->ffn_gate_sc_off), inter, hs, batch, mlp_gate_b);
        dispatch_q4_gemm_b(slab + L->ffn_up_qs_off, (const uint16_t *)(slab + L->ffn_up_sc_off), inter, hs, batch, mlp_up_b);
        dispatch_swiglu_quant_xb(mlp_gate_b, mlp_up_b, batch, inter);
        dispatch_q4_gemm_b(slab + L->ffn_down_qs_off, (const uint16_t *)(slab + L->ffn_down_sc_off), hs, inter, batch, o_b);
        uint32_t tot_h = batch * hs;
        for (uint32_t i = 0; i < tot_h; i++) h_b[i] += o_b[i];
        acc_mlp += read_utimer() - ts1;
    }

    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    if (locked && qurt_hvx_unlock) qurt_hvx_unlock();

    __builtin_memcpy(h_out, h_b, (size_t)batch * hs * sizeof(float));
    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = sd->num_layers;
    stats[3] = batch;
    if (pra[n_in + 2].buf.nLen >= 7u * sizeof(uint64_t)) {
        stats[4] = acc_dn;
        stats[5] = acc_attn;
        stats[6] = acc_mlp;
    }
    return 0;
}

static int op_shutdown(void) {
    if (!g_ctx.initialized) return 0;
    __atomic_store_n(&g_ctx.stop_flag, 1u, __ATOMIC_SEQ_CST);
    __atomic_fetch_add(&g_ctx.job_epoch, 1u, __ATOMIC_SEQ_CST);
    for (uint32_t t = 1; t < g_ctx.n_threads; t++) {
        if (pthread_join) pthread_join(g_ctx.worker_tids[t], NULL);
    }
    if (g_ctx.vtcm_base && HAP_release_VTCM) {
        HAP_release_VTCM(g_ctx.vtcm_base);
    }
    if (HAP_power_destroy) {
        HAP_power_destroy((void *)&g_ctx);
    }
    g_ctx.vtcm_base = NULL;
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
        case 6: return 0; // one-time host->DSP cache sync no-op
        case 7: return op_run_qwen35_slab(pra, n_in, n_out);
        case 8: return op_run_qwen4_layer_start(pra, n_in, n_out);
        case 9: return op_run_qwen4_moe_and_next(pra, n_in, n_out);
        case 10: return op_q4_gemm_batch(pra, n_in, n_out);
        case 11: return op_q2_g32_gemv(pra, n_in, n_out);
        case 12: return op_run_qwen35_slab_prefill(pra, n_in, n_out);
        default: return -99;
    }
}
