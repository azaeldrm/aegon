// Zero-SDK bare-metal Hexagon v75 4-HVX + 8 MB VTCM inference engine for `aegon`.
// Compiled exclusively with upstream Apache-2.0 LLVM/Clang + ld.lld.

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
#ifdef __hexagon__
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
#else
static __attribute__((unused)) int (*const qurt_hvx_lock)(int) = NULL;
static __attribute__((unused)) int (*const qurt_hvx_unlock)(void) = NULL;
static __attribute__((unused)) void *(*const HAP_request_VTCM)(unsigned int, unsigned int) = NULL;
static __attribute__((unused)) int (*const HAP_release_VTCM)(void *) = NULL;
static __attribute__((unused)) int (*const HAP_power_set)(void *, void *) = NULL;
static __attribute__((unused)) int (*const HAP_power_destroy)(void *) = NULL;
#endif

static inline float dsp_sqrtf(float x) {
#ifdef __hexagon__
    if (sqrtf) return sqrtf(x);
#else
    return sqrtf(x);
#endif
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
#ifdef __hexagon__
    if (expf) return expf(x);
#else
    return expf(x);
#endif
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
#ifdef __hexagon__
    if (logf) return logf(x);
#else
    return logf(x);
#endif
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

static inline float dsp_logf_fast(float x) {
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

static inline float dsp_softplus_fast(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return dsp_expf_fast(x);
    return dsp_logf_fast(1.0f + dsp_expf_fast(x));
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

static inline HVX_Vector hvx_load_unaligned(const void *ptr) {
    typedef HVX_Vector hvx_u_t __attribute__((aligned(1)));
    return *(const hvx_u_t *)ptr;
}

static __attribute__((always_inline)) inline HVX_Vector hvx_splat_f32(float f) {
    union { float f; int32_t i; } u = { f };
    return Q6_V_vsplat_R(u.i);
}

// Pure-HVX v75 QF32 reciprocal (d > 0): 3 Newton-Raphson iterations -> < 1.5 ULP!
static __attribute__((always_inline)) inline HVX_Vector hvx_rcpf_fast(HVX_Vector d) {
    HVX_Vector c_two = hvx_splat_f32(2.0f);
    HVX_Vector neg_d = Q6_V_vxor_VV(d, Q6_V_vsplat_R((int32_t)0x80000000u));
    HVX_Vector y = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7EF311C3), d);
    HVX_Vector t = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(neg_d, y), c_two));
    y = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(y, t));
    t = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(neg_d, y), c_two));
    y = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(y, t));
    t = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(neg_d, y), c_two));
    y = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(y, t));
    return y;
}

// Pure-HVX v75 QF32 expf: Cody-Waite range reduction + degree-6 Horner -> < 2 ULP!
static __attribute__((always_inline)) inline HVX_Vector hvx_expf_fast_qf32(HVX_Vector x) {
    HVX_Vector xc = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmin_VsfVsf(x, hvx_splat_f32(88.0f)), hvx_splat_f32(-88.0f));
    HVX_Vector k = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xc, hvx_splat_f32(1.4426950408889634f)));
    HVX_Vector rnd = Q6_V_vor_VV(
        Q6_V_vand_VV(k, Q6_V_vsplat_R((int32_t)0x80000000u)),
        Q6_V_vsplat_R(0x3f000000)
    );
    HVX_Vector ki = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(k, rnd)));
    HVX_Vector kf = Q6_Vsf_equals_Vw(ki);
    HVX_Vector r = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(kf, hvx_splat_f32(-0.693145751953125f)), xc));
    r = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(kf, hvx_splat_f32(-1.428606765330187e-6f)), r));
    HVX_Vector c_one = hvx_splat_f32(1.0f);
    HVX_Vector p = hvx_splat_f32(0.0013888889f);
    p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p, r), hvx_splat_f32(0.0083333338f)));
    p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p, r), hvx_splat_f32(0.041666668f)));
    p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p, r), hvx_splat_f32(0.16666667f)));
    p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p, r), hvx_splat_f32(0.5f)));
    p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p, r), c_one));
    p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p, r), c_one));
    HVX_Vector v_scale = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(ki, Q6_V_vsplat_R(127)), 23);
    return Q6_Vqf32_vmpy_VsfVsf(p, v_scale);
}

static __attribute__((always_inline)) inline HVX_Vector hvx_expf_fast(HVX_Vector x) {
    return Q6_Vsf_equals_Vqf32(hvx_expf_fast_qf32(x));
}

static __attribute__((always_inline)) inline HVX_Vector hvx_sigmoid_fast(HVX_Vector x) {
    HVX_Vector xc = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmin_VsfVsf(x, hvx_splat_f32(18.0f)), hvx_splat_f32(-18.0f));
    HVX_Vector neg_x = Q6_V_vxor_VV(xc, Q6_V_vsplat_R((int32_t)0x80000000u));
    HVX_Vector denom = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(hvx_splat_f32(1.0f), hvx_expf_fast(neg_x)));
    return hvx_rcpf_fast(denom);
}

static __attribute__((always_inline)) inline HVX_Vector hvx_silu_fast(HVX_Vector x) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, hvx_sigmoid_fast(x)));
}

// Exact identity: 0.5 * x * (1 + tanh(u)) == x * sigmoid(2u)
static __attribute__((always_inline)) inline HVX_Vector hvx_gelu_tanh(HVX_Vector x) {
    HVX_Vector xc = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmin_VsfVsf(x, hvx_splat_f32(10.0f)), hvx_splat_f32(-10.0f));
    HVX_Vector x2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xc, xc));
    HVX_Vector x3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2, xc));
    HVX_Vector inner = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(x3, hvx_splat_f32(0.044715f)), xc));
    HVX_Vector two_u = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(inner, hvx_splat_f32(1.5957691216057308f)));
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, hvx_sigmoid_fast(two_u)));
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

// Loop-level aligned branching kills LLVM 23 bottom-up SimplifyCFG valign downgrade!
// Safe when out == x (in-place RMSNorm).
static void dsp_rmsnorm(const float *x, const float *w, uint32_t n, float eps, float *out) {
    if ((n & 31u) == 0u && (((uintptr_t)out) & 127u) == 0u) {
        uint32_t nv = n >> 5;
        uint32_t x_al = (((uintptr_t)x) & 127u) == 0u;
        HVX_Vector *ov = (HVX_Vector *)out;
        HVX_Vector ss_v = Q6_V_vzero();
        if (x_al) {
            const HVX_Vector *xv = (const HVX_Vector *)x;
            for (uint32_t i = 0; i < nv; i++) {
                HVX_Vector vi = xv[i];
                ss_v = Q6_Vqf32_vadd_Vqf32Vqf32(ss_v, Q6_Vqf32_vmpy_VsfVsf(vi, vi));
            }
        } else {
            for (uint32_t i = 0; i < nv; i++) {
                HVX_Vector vi = hvx_load_unaligned(x + (i << 5));
                ss_v = Q6_Vqf32_vadd_Vqf32Vqf32(ss_v, Q6_Vqf32_vmpy_VsfVsf(vi, vi));
            }
        }
        float ss = hvx_reduce_qf32_scalar(ss_v);
        HVX_Vector v_inv = hvx_splat_f32(1.0f / dsp_sqrtf(ss / (float)n + eps));
        if (w) {
            uint32_t w_al = (((uintptr_t)w) & 127u) == 0u;
            if (x_al && w_al) {
                const HVX_Vector *xv = (const HVX_Vector *)x;
                const HVX_Vector *wv = (const HVX_Vector *)w;
                for (uint32_t i = 0; i < nv; i++) {
                    HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xv[i], v_inv));
                    ov[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xi, wv[i]));
                }
            } else if (x_al) {
                const HVX_Vector *xv = (const HVX_Vector *)x;
                for (uint32_t i = 0; i < nv; i++) {
                    HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xv[i], v_inv));
                    HVX_Vector wi = hvx_load_unaligned(w + (i << 5));
                    ov[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xi, wi));
                }
            } else if (w_al) {
                const HVX_Vector *wv = (const HVX_Vector *)w;
                for (uint32_t i = 0; i < nv; i++) {
                    HVX_Vector vi = hvx_load_unaligned(x + (i << 5));
                    HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vi, v_inv));
                    ov[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xi, wv[i]));
                }
            } else {
                for (uint32_t i = 0; i < nv; i++) {
                    HVX_Vector vi = hvx_load_unaligned(x + (i << 5));
                    HVX_Vector wi = hvx_load_unaligned(w + (i << 5));
                    HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vi, v_inv));
                    ov[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xi, wi));
                }
            }
        } else {
            if (x_al) {
                const HVX_Vector *xv = (const HVX_Vector *)x;
                for (uint32_t i = 0; i < nv; i++) {
                    ov[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xv[i], v_inv));
                }
            } else {
                for (uint32_t i = 0; i < nv; i++) {
                    HVX_Vector vi = hvx_load_unaligned(x + (i << 5));
                    ov[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vi, v_inv));
                }
            }
        }
        return;
    }
    float ss = 0.0f;
    for (uint32_t i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / dsp_sqrtf(ss / (float)n + eps);
    if (w) {
        for (uint32_t i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
    } else {
        for (uint32_t i = 0; i < n; i++) out[i] = x[i] * inv;
    }
}

static inline void hvx_vec_add_inplace(float *dst, const float *src, uint32_t n) {
    if ((n & 31u) == 0u && (((uintptr_t)dst | (uintptr_t)src) & 127u) == 0u) {
        uint32_t nv = n >> 5;
        HVX_Vector *dv = (HVX_Vector *)dst;
        const HVX_Vector *sv = (const HVX_Vector *)src;
        for (uint32_t i = 0; i < nv; i++) {
            dv[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(dv[i], sv[i]));
        }
        return;
    }
    for (uint32_t i = 0; i < n; i++) dst[i] += src[i];
}

static inline void hvx_vec_scale_inplace(float *dst, float sc, uint32_t n) {
    if ((n & 31u) == 0u && (((uintptr_t)dst) & 127u) == 0u) {
        uint32_t nv = n >> 5;
        HVX_Vector *dv = (HVX_Vector *)dst;
        HVX_Vector v_sc = hvx_splat_f32(sc);
        for (uint32_t i = 0; i < nv; i++) {
            dv[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(dv[i], v_sc));
        }
        return;
    }
    for (uint32_t i = 0; i < n; i++) dst[i] *= sc;
}

static inline void hvx_rope_head(float *vec, uint32_t hd, const float *cos_t, const float *sin_t) {
    uint32_t half = hd >> 1;
    if ((half & 31u) == 0u && (((uintptr_t)vec) & 127u) == 0u) {
        uint32_t nv = half >> 5;
        HVX_Vector *v0 = (HVX_Vector *)vec;
        HVX_Vector *v1 = (HVX_Vector *)(vec + half);
        if ((((uintptr_t)cos_t | (uintptr_t)sin_t) & 127u) == 0u) {
            const HVX_Vector *cv = (const HVX_Vector *)cos_t;
            const HVX_Vector *sv = (const HVX_Vector *)sin_t;
            for (uint32_t i = 0; i < nv; i++) {
                HVX_Vector x0 = v0[i];
                HVX_Vector x1 = v1[i];
                HVX_Vector c  = cv[i];
                HVX_Vector s  = sv[i];
                v0[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, c), Q6_Vqf32_vmpy_VsfVsf(x1, s)));
                v1[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x1, c), Q6_Vqf32_vmpy_VsfVsf(x0, s)));
            }
        } else {
            for (uint32_t i = 0; i < nv; i++) {
                HVX_Vector x0 = v0[i];
                HVX_Vector x1 = v1[i];
                HVX_Vector c  = hvx_load_unaligned(cos_t + (i << 5));
                HVX_Vector s  = hvx_load_unaligned(sin_t + (i << 5));
                v0[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, c), Q6_Vqf32_vmpy_VsfVsf(x1, s)));
                v1[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x1, c), Q6_Vqf32_vmpy_VsfVsf(x0, s)));
            }
        }
        return;
    }
    for (uint32_t i = 0; i < half; i++) {
        float x0 = vec[i];
        float x1 = vec[i + half];
        float c = cos_t[i];
        float s = sin_t[i];
        vec[i] = x0 * c - x1 * s;
        vec[i + half] = x1 * c + x0 * s;
    }
}

static void dsp_rope_head(float *vec, uint32_t hd, const float *cos_t, const float *sin_t) {
    hvx_rope_head(vec, hd, cos_t, sin_t);
}

static inline uint64_t read_upcycle(void) {
#ifdef __hexagon__
    uint64_t val;
    __asm__ volatile("%0 = upcycle" : "=r"(val));
    return val;
#else
    return 0u;
#endif
}

static inline uint64_t read_utimer(void) {
#ifdef __hexagon__
    uint64_t val;
    __asm__ volatile("%0 = utimer" : "=r"(val));
    return val;
#else
    return 0u;
#endif
}

static inline void l2fetch_1d(const void *addr, uint32_t bytes) {
#ifdef __hexagon__
    uint32_t h = (bytes + 127u) >> 7;
    if (h == 0u) h = 1u;
    if (h > 255u) h = 255u;
    uint32_t cfg = (128u << 16) | (128u << 8) | h;
    __asm__ volatile("l2fetch(%0, %1)" : : "r"(addr), "r"(cfg));
#else
    (void)addr;
    (void)bytes;
#endif
}

static inline void l2fetch_2d(const void *addr, uint32_t width, uint32_t stride, uint32_t height) {
    if (width == 0u || height == 0u || stride > 65535u) return;
    if (width > 65535u) width = 65535u;
    if (height > 65535u) height = 65535u;
    uint64_t cfg = ((uint64_t)stride << 32) | ((uint64_t)width << 16) | (uint64_t)height;
    Q6_l2fetch_AP((void *)addr, (int64_t)cfg);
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
        uint32_t shift = (uint32_t)(14 - e);
        uint32_t m = ((mant | 0x800000u) + (1u << (shift - 1u))) >> shift;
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

// Convert non-negative scaled softmax weight (in [0, 16384]) to normal FP16 bits.
// Flushes < 2^-14 (i.e. raw probability < 2^-28 ~= 3.7e-9) to 0 for exact zero-skip in P*V!
static __attribute__((always_inline)) inline uint16_t pv_weight_to_f16_bits(float x) {
    union { float f; uint32_t u; } v = { x };
    uint32_t bits = v.u;
    uint32_t exp = (bits >> 23) & 0xffu;
    if (exp < 113u) return 0u;
    uint32_t round = (bits & 0x7fffffu) + 0x1000u;
    uint32_t e = exp - 112u;
    if (round >= 0x800000u) {
        e++;
        round = 0u;
    }
    if (e >= 31u) return 0x7bffu;
    return (uint16_t)((e << 10) | (round >> 13));
}

// Zero-shuffle FP32 -> HVX-native FP16 (Vhf) store:
// Packs src[2i] into even halfword lanes (.lo) and src[2i+1] into odd halfword lanes (.hi).
// Matches Q6_Wqf32_vmpy_VhfVhf (.lo = even, .hi = odd) with ZERO shuffles on write, QK^T, and P*V!
// Requires: (n & 63u) == 0, src and dst 128B aligned.
static __attribute__((always_inline)) inline void hvx_store_f32_as_vhf(
    const float *src, uint16_t *dst, uint32_t n
) {
    uint32_t n_pairs = n >> 6;
    const HVX_Vector *sv = (const HVX_Vector *)src;
    HVX_Vector *dv = (HVX_Vector *)dst;
    HVX_Vector v_zero = Q6_V_vzero();
    for (uint32_t i = 0; i < n_pairs; i++) {
        HVX_Vector qf_even = Q6_Vqf32_vadd_VsfVsf(sv[(i << 1) + 0u], v_zero);
        HVX_Vector qf_odd  = Q6_Vqf32_vadd_VsfVsf(sv[(i << 1) + 1u], v_zero);
        dv[i] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(qf_odd, qf_even));
    }
}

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

// ============================================================================
// Clean-Room Hexagon V73/V75 User DMA Primitives
// ============================================================================
#include "hvx_udma.inc"
// Default UDMA ping-pong tile-row cap (production default stays 64; bench ops may override via trailing param).
#define UDMA_DEFAULT_TILE_CAP 64u

// ============================================================================
// Persistent 4-HVX Thread Pool + 8 MB VTCM Layout
// ============================================================================
// Complete VTCM Memory Map (128B aligned regions; total 3204 KB = ~3.13 MB,
// strictly < 7.5 MB budget and fits even in 4 MB fallback VTCM!):
//   +0 KB    .. +256 KB   (256 KB)  : f16_lut          (65536 x f32)
//   +304 KB  .. +304.5 KB (512 B)   : thr_out_v[0..3]  (4 x 128B reduction/tail scratch)
//   +320 KB  .. +836 KB   (516 KB)  : xb_lohi_vtcm     (32 x 16512B batched Q4 prefill act)
//   +896 KB  .. +898 KB   (2 KB)    : udma_desc_vtcm   (reserved; active descriptors live in DDR)
//   +1024 KB .. +2048 KB  (1024 KB) : udma_buf_vtcm    (4 thr x 2 x 128KB ping-pong tiles;
//                                                       also reused as 1 MB probe target)
//   +2048 KB .. +2564 KB  (516 KB)  : xb_q3_vtcm       (32 x 16512B batched Q3/Q2_G32 prefill act)
//   +2688 KB .. +3204 KB  (516 KB)  : xb_q2g64_vtcm    (32 x 16512B batched Q2_G64 prefill act)
//   Optional striped activation regions (enabled iff vtcm_bytes >= VTCM_STRIPE_END_BYTES):
//   +3264 KB .. +3780 KB  (516 KB)  : xb_lohi_st_vtcm  (32 x 16512B striped Q4 act)
//   +3840 KB .. +4356 KB  (516 KB)  : xb_q3_st_vtcm    (32 x 16512B striped Q3 act)
// ============================================================================
#define VTCM_F16_LUT_OFF       (0u)
#define VTCM_F16_LUT_SIZE      (256u * 1024u)
#define VTCM_THR_OUT_OFF       (304u * 1024u)
#define VTCM_THR_OUT_SIZE      (4u * 128u)
#define VTCM_XB_LOHI_OFF       (320u * 1024u)
#define VTCM_XB_LOHI_SIZE      (32u * 16512u)
#define VTCM_UDMA_DESC_OFF     (896u * 1024u)
#define VTCM_UDMA_DESC_SIZE    (4u * UDMA_DESC_SLOTS_PER_THR * sizeof(udma_desc_slot_t))
#define VTCM_UDMA_BUF_OFF      (1024u * 1024u)
#define VTCM_UDMA_BUF_SIZE     (UDMA_TOTAL_BUF_BYTES)
#define VTCM_XB_Q3_OFF         (2048u * 1024u)
#define VTCM_XB_Q3_SIZE        (32u * 16512u)
#define VTCM_XB_Q2G64_OFF      (2688u * 1024u)
#define VTCM_XB_Q2G64_SIZE     (32u * 16512u)
#define VTCM_TOTAL_USED_BYTES  (VTCM_XB_Q2G64_OFF + VTCM_XB_Q2G64_SIZE)
#define VTCM_XB_LOHI_ST_OFF    (3264u * 1024u)
#define VTCM_XB_LOHI_ST_SIZE   (32u * 16512u)
#define VTCM_XB_Q3_ST_OFF      (3840u * 1024u)
#define VTCM_XB_Q3_ST_SIZE     (32u * 16512u)
#define VTCM_STRIPE_END_BYTES  (VTCM_XB_Q3_ST_OFF + VTCM_XB_Q3_ST_SIZE)
// HMX FP16 region above VTCM_STRIPE_END_BYTES (4360 KB .. 8192 KB = 3832 KB, 2 KB aligned)
#define VTCM_HMX_OFF           (4360u * 1024u)
#define VTCM_HMX_SIZE          (3832u * 1024u)
#define VTCM_HMX_END_BYTES     (VTCM_HMX_OFF + VTCM_HMX_SIZE)

_Static_assert((VTCM_F16_LUT_OFF    & 127u) == 0u, "VTCM f16_lut 128B aligned");
_Static_assert((VTCM_THR_OUT_OFF    & 127u) == 0u, "VTCM thr_out_v 128B aligned");
_Static_assert((VTCM_XB_LOHI_OFF    & 127u) == 0u, "VTCM xb_lohi_vtcm 128B aligned");
_Static_assert((VTCM_UDMA_DESC_OFF  & 127u) == 0u, "VTCM udma_desc_vtcm 128B aligned");
_Static_assert((VTCM_UDMA_BUF_OFF   & 127u) == 0u, "VTCM udma_buf_vtcm 128B aligned");
_Static_assert((VTCM_XB_Q3_OFF      & 127u) == 0u, "VTCM xb_q3_vtcm 128B aligned");
_Static_assert((VTCM_XB_Q2G64_OFF   & 127u) == 0u, "VTCM xb_q2g64_vtcm 128B aligned");
_Static_assert((VTCM_XB_LOHI_ST_OFF & 127u) == 0u, "VTCM xb_lohi_st_vtcm 128B aligned");
_Static_assert((VTCM_XB_Q3_ST_OFF   & 127u) == 0u, "VTCM xb_q3_st_vtcm 128B aligned");
_Static_assert(VTCM_F16_LUT_OFF    + VTCM_F16_LUT_SIZE    <= VTCM_THR_OUT_OFF,    "VTCM overlap: f16_lut -> thr_out");
_Static_assert(VTCM_THR_OUT_OFF    + VTCM_THR_OUT_SIZE    <= VTCM_XB_LOHI_OFF,    "VTCM overlap: thr_out -> xb_lohi");
_Static_assert(VTCM_XB_LOHI_OFF    + VTCM_XB_LOHI_SIZE    <= VTCM_UDMA_DESC_OFF,  "VTCM overlap: xb_lohi -> udma_desc");
_Static_assert(VTCM_UDMA_DESC_OFF  + VTCM_UDMA_DESC_SIZE  <= VTCM_UDMA_BUF_OFF,   "VTCM overlap: udma_desc -> udma_buf");
_Static_assert(VTCM_UDMA_BUF_OFF   + VTCM_UDMA_BUF_SIZE   <= VTCM_XB_Q3_OFF,      "VTCM overlap: udma_buf -> xb_q3");
_Static_assert(VTCM_XB_Q3_OFF      + VTCM_XB_Q3_SIZE      <= VTCM_XB_Q2G64_OFF,   "VTCM overlap: xb_q3 -> xb_q2g64");
_Static_assert(VTCM_XB_Q2G64_OFF   + VTCM_XB_Q2G64_SIZE   <= VTCM_XB_LOHI_ST_OFF, "VTCM overlap: xb_q2g64 -> xb_lohi_st");
_Static_assert(VTCM_XB_LOHI_ST_OFF + VTCM_XB_LOHI_ST_SIZE <= VTCM_XB_Q3_ST_OFF,   "VTCM overlap: xb_lohi_st -> xb_q3_st");
_Static_assert(VTCM_TOTAL_USED_BYTES <= (4u * 1024u * 1024u),                     "VTCM base budget must fit 4 MB fallback");
_Static_assert(VTCM_STRIPE_END_BYTES <  (7u * 1024u * 1024u + 512u * 1024u),      "VTCM striped budget must stay < 7.5 MB");
_Static_assert((VTCM_HMX_OFF & 2047u) == 0u,                                      "VTCM HMX region 2048B aligned");
_Static_assert(VTCM_STRIPE_END_BYTES <= VTCM_HMX_OFF,                             "VTCM overlap: xb_q3_st -> hmx");
_Static_assert(VTCM_HMX_END_BYTES    <= (8u * 1024u * 1024u),                     "VTCM HMX region must fit 8 MB VTCM");

#define MAX_WORKERS 4
#define JOB_KIND_GEMV            0u
#define JOB_KIND_ATTN            1u
#define JOB_KIND_GEGLU_QUANT     2u
#define JOB_KIND_QUANT           3u
#define JOB_KIND_SWIGLU_QUANT    4u
#define JOB_KIND_CONV_SILU       5u
#define JOB_KIND_DELTANET        6u
#define JOB_KIND_Q2K_EXPERTS     7u
#define JOB_KIND_Q4_GEMM_B       8u
#define JOB_KIND_Q2_G32_GEMV     9u
#define JOB_KIND_QUANT_B         10u
#define JOB_KIND_SWIGLU_QB       11u
#define JOB_KIND_CONV_SILU_B     12u
#define JOB_KIND_DELTANET_B      13u
#define JOB_KIND_GEGLU_QB        14u
#define JOB_KIND_ATTN_B          15u
#define JOB_KIND_GEMV_GLU_QUANT  16u
#define JOB_KIND_GEMV_UDMA       17u
#define JOB_KIND_Q2G32_EXPERTS   18u
#define JOB_KIND_NORM_FUSE_B     19u
#define JOB_KIND_F32_GEMM_AB_B   20u
#define JOB_KIND_QKV_NORM_ROPE_B 21u
#define JOB_KIND_F32_GEMV        22u
#define JOB_KIND_HC_SIGMOID_MIX  23u
#define JOB_KIND_NORM_RES_QUANT    24u
#define JOB_KIND_MEMCPY_LIST       25u
#define JOB_KIND_Q3_G32_GEMV       26u
#define JOB_KIND_QUANT_Q3          27u
#define JOB_KIND_Q3_GEMV_GLU_QUANT 28u
#define JOB_KIND_Q3_GEMM_B         29u
#define JOB_KIND_QUANT_Q3_B        30u
#define JOB_KIND_SWIGLU_Q3_B       31u
#define JOB_KIND_GEGLU_Q3_B        32u
#define JOB_KIND_GEGLU_QUANT_Q3    33u
#define JOB_KIND_SWIGLU_QUANT_Q3   34u
#define JOB_KIND_UDMA_PROBE              35u
#define JOB_KIND_Q3_G32_UDMA             36u
#define JOB_KIND_Q2_G32_UDMA             37u
#define JOB_KIND_GEMV_GLU_QUANT_UDMA     38u
#define JOB_KIND_Q3_GEMV_GLU_QUANT_UDMA  39u
#define JOB_KIND_FWHT                    40u
#define JOB_KIND_QUANT_Q2_G32            41u
#define JOB_KIND_QUANT_Q2_G64            42u
#define JOB_KIND_QUANT_MULTI             43u
#define JOB_KIND_Q2_G32_TRUNK_GEMV       44u
#define JOB_KIND_Q2_G64_GEMV             45u
#define JOB_KIND_Q2_GEMV_GLU_QUANT       46u
#define JOB_KIND_Q2_G32_GEMM_B           47u
#define JOB_KIND_Q2_G64_GEMM_B           48u
#define JOB_KIND_QUANT_Q2G32_B           49u
#define JOB_KIND_SWIGLU_Q2G32_B          50u
#define JOB_KIND_GEGLU_Q2G32_B           51u
#define JOB_KIND_QUANT_Q2G64_B           52u
#define JOB_KIND_SWIGLU_Q2G64_B          53u
#define JOB_KIND_GEGLU_Q2G64_B           54u
#define JOB_KIND_QUANT_MULTI_B           55u
#define JOB_KIND_SWIGLU_MULTI_B          56u
#define JOB_KIND_GEGLU_MULTI_B           57u
#define JOB_KIND_SWIGLU_QUANT_Q2G32      58u
#define JOB_KIND_GEGLU_QUANT_Q2G32       59u
#define JOB_KIND_SWIGLU_QUANT_Q2G64      60u
#define JOB_KIND_GEGLU_QUANT_Q2G64       61u
#define JOB_KIND_SWIGLU_MULTI            62u
#define JOB_KIND_GEGLU_MULTI             63u
#define JOB_KIND_Q2G64_EXPERTS           64u
#define JOB_KIND_Q4_GEMM_B_UDMA          65u
#define JOB_KIND_Q3_GEMM_B_UDMA          66u
#define JOB_KIND_Q4_GEMM_GLU_QUANT_B     67u
#define JOB_KIND_Q4_GEMM_GLU_QUANT_B_UDMA 68u
#define JOB_KIND_Q3_GEMM_GLU_QUANT_B     69u
#define JOB_KIND_Q3_GEMM_GLU_QUANT_B_UDMA 70u
#define JOB_KIND_HC_SIGMOID_MIX_B        71u
#define JOB_KIND_Q2G32_EXPERTS_BATCH     72u
#define JOB_KIND_Q2G64_EXPERTS_BATCH     73u
#define JOB_KIND_Q2G_MOE_ROWS_B          74u
#define JOB_KIND_Q4_MOE_REDUCE_B         75u
#define JOB_KIND_STEP_LINK_SYNC          76u
#define JOB_KIND_F32_GEMV_UDMA           78u
#define JOB_KIND_HC_NORM_QUANT           79u
#define JOB_KIND_Q4_STRIPE_QUANT_B       80u
#define JOB_KIND_Q4_STRIPE_GEMM_B        81u
#define JOB_KIND_Q4_STRIPE_GEMM_B_UDMA   82u
#define JOB_KIND_Q3_STRIPE_QUANT_B       83u
#define JOB_KIND_Q3_STRIPE_GEMM_B        84u
#define JOB_KIND_Q3_STRIPE_GEMM_B_UDMA   85u
#define JOB_KIND_Q4_STRIPE_GLU_B         86u
#define JOB_KIND_Q4_STRIPE_GLU_B_UDMA    87u
#define JOB_KIND_Q3_STRIPE_GLU_B         88u
#define JOB_KIND_Q3_STRIPE_GLU_B_UDMA    89u
#define JOB_KIND_Q4_GATHER_ROWS          90u
#define JOB_KIND_MTP_SHORTLIST_STATS     91u
#define JOB_KIND_QUANT_Q8                92u
#define JOB_KIND_Q8_GEMV                 93u
#define JOB_KIND_Q8_GEMV_UDMA            94u
#define JOB_KIND_Q8_CLUSTER256           95u
#define JOB_KIND_Q8_CLUSTER256_UDMA      96u
#define JOB_KIND_Q34_EXPERTS             97u
#define JOB_KIND_Q34_EXPERTS_BATCH       98u
#define JOB_KIND_Q34_MOE_ROWS_B          99u
#define JOB_KIND_HVX_SETTLE              100u
#define JOB_KIND_SHORTCONV               101u
#define JOB_KIND_Q3G32_EXPERTS           102u
#define JOB_KIND_MIXED_AEGON_EXPERTS     103u
#define JOB_KIND_Q3G32_EXPERTS_BATCH     104u
#define JOB_KIND_MIXED_AEGON_EXPERTS_BATCH 105u
#define JOB_KIND_HMX_PACK_ACT            106u
#define JOB_KIND_HMX_Q4_GEMM_B           107u
#define JOB_KIND_HMX_BENCH_WEXP          108u
#define JOB_KIND_HMX_BENCH_OUTCVT        109u
#define JOB_KIND_GEGLU_F32_B             110u
#define JOB_KIND_HMX_ATTN_PACK_Q         111u
#define JOB_KIND_HMX_ATTN_EXP_K          112u
#define JOB_KIND_HMX_ATTN_SOFTMAX        113u
#define JOB_KIND_HMX_ATTN_EXP_V          114u
#define JOB_KIND_HMX_ATTN_ACC_O          115u
#define JOB_KIND_HMX_FUSED_GU_GEGLU      116u
#define JOB_KIND_HMX_FUSED_RESCALE_ACT   117u
#define JOB_KIND_HMX_ATTN_SCAN_SC        118u

// 2-bit per-projection weight dtype encoding (in LayerDesc::mat_dtypes)
#define MAT_DTYPE_Q4_G32 0u
#define MAT_DTYPE_Q3_G32 1u
#define MAT_DTYPE_Q2_G32 2u
#define MAT_DTYPE_Q2_G64 3u
// Reserved for future Q8_G32 MTP drafter weights (outside 2-bit LayerDesc bitfield)
#define MAT_DTYPE_Q8_G32 4u

// 6-bit activation quantization format bitmask (bits 0..3 = plain, bits 4..5 = word-striped)
#define QMASK_Q4        (1u << 0)
#define QMASK_Q3        (1u << 1)
#define QMASK_Q2_G32    (1u << 2)
#define QMASK_Q2_G64    (1u << 3)
#define QMASK_Q4_STRIPE (1u << 4)
#define QMASK_Q3_STRIPE (1u << 5)

// Per-matrix word-striped bit packed in LayerDesc::mat_dtypes bits [28:20] (bit 20 + slot).
#define MAT_STRIPE_BIT_BASE 20u
#define MAT_STRIPE_MASK_ALL (0x1ffu << MAT_STRIPE_BIT_BASE)
static inline uint32_t mat_is_striped(uint32_t mat_dtypes, uint32_t slot) {
    return (mat_dtypes >> (MAT_STRIPE_BIT_BASE + slot)) & 1u;
}
static inline uint32_t qmask_for_mat(uint32_t dtype, uint32_t striped) {
    if (striped) {
        if (dtype == MAT_DTYPE_Q4_G32) return QMASK_Q4_STRIPE;
        if (dtype == MAT_DTYPE_Q3_G32) return QMASK_Q3_STRIPE;
    }
    return 1u << (dtype & 3u);
}

typedef struct {
    int8_t   *q4_lo;
    int8_t   *q4_hi;
    uint16_t *q4_sc_hf;
    float    *q4_sc_f32;
    int32_t  *q4_sum_x8;
    int8_t   *q3[4];
    uint16_t *q3_sc_hf;
    int32_t  *q3_sum_x7;
    int32_t  *q2_sum_x3;
    int8_t   *q2g64[4];
    uint16_t *q2g64_sc_hf;
    int32_t  *q2g64_sum_e;
    int32_t  *q2g64_sum_o;
} q2_glu_dst_t;

typedef struct {
    float *gate_io;          // [batch, cols] in-place GeGLU destination (128B aligned)
    const float *up_src;     // [batch, cols] f32 up / PLE input
    uint32_t batch;
    uint32_t cols;
} geglu_f32_job_t;

typedef struct {
    const float *src;
    float *dst;
    uint32_t cols;
    uint32_t batch;
    uint32_t had_log2;
} fwht_job_t;

typedef struct {
    const uint8_t *qs_all;
    const uint16_t *sc_all;
    uint32_t rows;
    uint32_t cols;
    float *out;
    uint32_t row_stride;
    uint32_t udma_mode;      // 0=l2fetch, 1=UDMA src_bypass=1, 2=UDMA src_bypass=0
    uint32_t udma_tile_cap;  // 0 => UDMA_DEFAULT_TILE_CAP (64)
    uint32_t top2_mode;      // 0=write out[rows], 1=reduce top-2 into g_ctx.thr_top2[tid][0]
    volatile uint32_t udma_status;
    volatile uint32_t udma_flags;
} gemv_job_t;

typedef struct {
    const uint8_t *gate_qs;
    const uint16_t *gate_sc;
    const uint8_t *up_qs;
    const uint16_t *up_sc;
    uint32_t rows;
    uint32_t cols;
    uint32_t is_silu;        // 0=GeGLU (Gemma 4), 1=SwiGLU (Qwen3.5/Qwen4)
    uint32_t dst_dtype;      // 0=Q4_G32, 1=Q3_G32, 2=Q2_G32, 3=Q2_G64
    uint32_t dst_had_log2;   // 0, 6 (B=64), or 7 (B=128)
    q2_glu_dst_t dst;
    uint32_t batch;
    uint32_t dst_t_off;
    uint32_t dst_striped;
    uint32_t dst_b1_plain;
    uint32_t udma_mode;
    volatile uint32_t udma_status;
    volatile uint32_t udma_flags;
} gemv_glu_job_t;

typedef struct {
    const uint8_t *lo2_all;
    const uint8_t *hi1_all;
    const uint16_t *sc_all;
    uint32_t rows;
    uint32_t cols;
    float *out;
    uint32_t udma_mode;      // 0=l2fetch, 1=UDMA src_bypass=1, 2=UDMA src_bypass=0
    uint32_t udma_tile_cap;  // 0 => UDMA_DEFAULT_TILE_CAP (64)
    volatile uint32_t udma_status;
    volatile uint32_t udma_flags;
} q3_g32_job_t;

typedef struct {
    const uint8_t *gate_lo2;
    const uint8_t *gate_hi1;
    const uint16_t *gate_sc;
    const uint8_t *up_lo2;
    const uint8_t *up_hi1;
    const uint16_t *up_sc;
    uint32_t rows;
    uint32_t cols;
    uint32_t is_silu;
    uint32_t dst_dtype;
    uint32_t dst_had_log2;
    q2_glu_dst_t dst;
    uint32_t batch;
    uint32_t dst_t_off;
    uint32_t dst_striped;
    uint32_t dst_b1_plain;
    uint32_t udma_mode;
    volatile uint32_t udma_status;
    volatile uint32_t udma_flags;
} q3_gemv_glu_job_t;

typedef struct {
    const uint8_t *gate_qs;
    const uint16_t *gate_sc;
    const uint8_t *up_qs;
    const uint16_t *up_sc;
    uint32_t rows;
    uint32_t cols;
    uint32_t is_g64;         // 0=Q2_G32, 1=Q2_G64
    uint32_t is_silu;
    uint32_t dst_dtype;
    uint32_t dst_had_log2;
    q2_glu_dst_t dst;
} q2_gemv_glu_job_t;

typedef struct {
    const uint8_t *lo2_all;
    const uint8_t *hi1_all;
    const uint16_t *sc_all;
    uint32_t rows;
    uint32_t cols;
    uint32_t batch;
    float *out;
    uint32_t udma_mode;      // 0=l2fetch, 1=UDMA src_bypass=1, 2=UDMA src_bypass=0
    uint32_t udma_tile_cap;  // 0 => UDMA_DEFAULT_TILE_CAP (64)
    volatile uint32_t udma_status;
    volatile uint32_t udma_flags;
} q3_gemm_batch_job_t;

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
    uint32_t batch;          // for JOB_KIND_ATTN_B (1..MAX_PREFILL_B)
    uint32_t pos0;           // starting token position for JOB_KIND_ATTN_B
    uint32_t sliding_window; // attention window for sliding layers (0 => full causal)
    uint32_t kv_fmt;         // KV_FMT_F32(0) token-major, KV_FMT_F16(1) Vhf head-major, KV_FMT_Q8(2) Q8_G32 head-major
    const float *head_gate_buf; // optional [batch, head_gate_stride] raw gate logits (per-head sigmoid)
    uint32_t head_gate_stride;  // stride in floats between tokens (e.g. 64u)
} attn_job_t;

typedef struct {
    const float *bcx_in;          // [batch, 3 * hs] (B[hs], C[hs], x[hs])
    const float *conv_w_t;        // [kernel, hs] transposed conv weight (oldest j=0 .. current j=k-1)
    float       *conv_hist;       // [(kernel - 1), hs] history (oldest first), updated in place
    float       *y_out;           // [batch, hs]
    uint32_t     hs;              // hidden_size (multiple of 32, <= 4096)
    uint32_t     kernel;          // 2..=8 (LFM2.5 = 3, LFM3 = 7)
    uint32_t     batch;           // 1..=32
    float       *snap_conv_base;  // NULL or snap_buf + L->snap_conv_off
    uint32_t     snap_stride_f32; // snap_step_stride / 4
} shortconv_job_t;

typedef struct {
    const float *src0;       // gate_buf (or x for JOB_KIND_QUANT / QUANT_B)
    const float *src1;       // up_buf (for JOB_KIND_GEGLU_QUANT / SWIGLU_QUANT / SWIGLU_QB)
    uint32_t cols;
    uint32_t batch;          // for batched quant jobs (1..MAX_PREFILL_B)
    uint32_t had_log2;       // 0, 6 (B=64), or 7 (B=128)
    uint32_t qmask;          // QMASK_* bitmask for multi-format quantizers
} quant_job_t;

typedef struct {
    const float *qkv_in;
    const float *conv_w;     // [qkv_dim * 4]
    float *conv_hist;        // [3 * qkv_dim]
    float *conv_out;         // [qkv_dim] (or in-place qkv_b[batch * qkv_dim] for CONV_SILU_B)
    uint32_t qkv_dim;
    uint32_t batch;          // for batched Conv1D+SiLU
    float *snap_conv_base;   // NULL when disabled; else slot 0 conv_hist base for speculative verify
    uint32_t snap_conv_stride_f32;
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
    float *snap_s_base;      // NULL when disabled; else slot 0 s_state base for speculative verify
    uint32_t snap_s_stride_f32;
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
    uint32_t exps_had_log2;  // 0, 6 (B=64), or 7 (B=128) for rotated Q2_G32 MoE experts
    uint32_t exp_dsp_va[16];
    float    top_w[16];
    uint8_t  exp_slot[16];   // canonical rank k in 0..total_top_k-1
    float   *exp_out_base;   // [16][hs] canonical per-slot down outputs
    float   *exp_w_base;     // [16] canonical per-slot routing weights
    float   *thr_out[4];     // legacy/scratch
} q2k_experts_job_t;

typedef struct {
    const uint8_t *qs_all;
    const uint16_t *sc_all;
    uint32_t rows;
    uint32_t cols;
    uint32_t batch;          // 1..32 tokens processed in parallel per weight-row stream!
    float *out;              // [batch * rows]
    uint32_t udma_mode;      // 0=l2fetch, 1=UDMA src_bypass=1, 2=UDMA src_bypass=0
    uint32_t udma_tile_cap;  // 0 => UDMA_DEFAULT_TILE_CAP (64)
    uint32_t top2_mode;      // 0=write out[batch*rows], 1=reduce top-2 into g_ctx.thr_top2[tid][0..batch]
    volatile uint32_t udma_status;
    volatile uint32_t udma_flags;
} q4_gemm_batch_job_t;

/* AEGON_TOP2_BEGIN */
#define AEGON_TOP2_MAX_B       8u
#define AEGON_TOP2_TILE_ROWS   256u
#define AEGON_GEMV_FLAG_TOP2      1u
#define AEGON_GEMV_FLAG_STRIPE    2u
#define AEGON_GEMV_FLAG_HMX       4u
#define AEGON_GEMV_FLAG_HMX_BENCH 8u

typedef struct {
    uint32_t best_id;      // lowest index achieving best_bits (0 if all entries are -Inf/NaN)
    uint32_t best_bits;    // IEEE-754 f32 bits of max value (0xff800000 = -Inf if none > -Inf)
    uint32_t second_id;    // lowest index achieving second_bits (0xffffffff if none strictly < best)
    uint32_t second_bits;  // IEEE-754 f32 bits of max value strictly < best (0xff800000 = -Inf if none)
    uint32_t flags;        // bit 0: has_non_finite (any NaN or +/-Inf encountered)
    uint32_t reserved;
} aegon_top2_t;
_Static_assert(sizeof(aegon_top2_t) == 24u, "aegon_top2_t ABI size mismatch");

static inline int aegon_f32_bits_is_non_finite(uint32_t u) {
    return (u & 0x7f800000u) == 0x7f800000u;
}

static inline int aegon_f32_bits_is_nan(uint32_t u) {
    return (u & 0x7fffffffu) > 0x7f800000u;
}

// Total order key for non-NaN IEEE-754 binary32 values, normalizing -0.0 to +0.0.
// Safe under -ffinite-math-only because all comparisons happen on uint32_t bits.
static inline uint32_t aegon_f32_bits_order_key(uint32_t u) {
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

static inline void aegon_top2_init(aegon_top2_t *st) {
    st->best_id     = 0u;
    st->best_bits   = 0xff800000u;
    st->second_id   = 0xffffffffu;
    st->second_bits = 0xff800000u;
    st->flags       = 0u;
    st->reserved    = 0u;
}

static inline int32_t aegon_top2_hvx_thresh(uint32_t sec_bits) {
    if (sec_bits == 0xff800000u) return (int32_t)0x80000000u; // -Inf: every finite lane passes
    if (sec_bits == 0x00000000u || sec_bits == 0x80000000u) return -2; // conservative for -0.0 / +0.0
    return (sec_bits & 0x80000000u) ? (int32_t)(sec_bits ^ 0x7fffffffu) : (int32_t)sec_bits;
}

static inline void aegon_top2_update_slice(
    aegon_top2_t *st, const float *vals, uint32_t base_idx, uint32_t count
) {
    uint32_t best_id   = st->best_id;
    uint32_t best_bits = st->best_bits;
    uint32_t kb        = aegon_f32_bits_order_key(best_bits);
    uint32_t sec_id    = st->second_id;
    uint32_t sec_bits  = st->second_bits;
    uint32_t ks        = aegon_f32_bits_order_key(sec_bits);
    uint32_t flags     = st->flags;
    int32_t  thresh    = aegon_top2_hvx_thresh(sec_bits);

    uint32_t i = 0u;
    if (count >= 32u) {
        const uint32_t aligned = (((uintptr_t)vals) & 127u) == 0u;
        const HVX_Vector v_zero     = Q6_V_vzero();
        const HVX_Vector v_7fffffff = Q6_V_vsplat_R(0x7fffffff);
        const HVX_Vector v_7f800000 = Q6_V_vsplat_R(0x7f800000);
        const HVX_Vector v_7f7fffff = Q6_V_vsplat_R(0x7f7fffff);
        const HVX_Vector v_sign_bit = Q6_V_vsplat_R((int32_t)0x80000000u);

        for (; i + 32u <= count; i += 32u) {
            HVX_Vector v = aligned
                ? *(const HVX_Vector *)(vals + i)
                : hvx_load_unaligned(vals + i);

            // Signed-ordered int32 map for all finite lanes; any NaN/Inf maps to INT32_MAX (0x7fffffff).
            HVX_Vector v_pos     = Q6_Vw_vmax_VwVw(v, v_zero);
            HVX_Vector v_neg     = Q6_Vw_vmin_VwVw(v, v_zero);
            HVX_Vector v_neg_ord = Q6_Vw_vmin_VwVw(Q6_V_vxor_VV(v_neg, v_7fffffff), v_zero);
            HVX_Vector v_ord     = Q6_V_vor_VV(v_pos, v_neg_ord);
            HVX_Vector v_exp     = Q6_V_vand_VV(v, v_7f800000);
            HVX_Vector v_nf_mask = Q6_Vw_vmin_VwVw(Q6_Vw_vsub_VwVw(v_7f7fffff, v_exp), v_zero);
            HVX_Vector v_key     = Q6_Vw_vmax_VwVw(v_ord, Q6_V_vxor_VV(v_nf_mask, v_sign_bit));

            v_key = Q6_Vw_vmax_VwVw(v_key, Q6_V_vror_VR(v_key, 64));
            v_key = Q6_Vw_vmax_VwVw(v_key, Q6_V_vror_VR(v_key, 32));
            v_key = Q6_Vw_vmax_VwVw(v_key, Q6_V_vror_VR(v_key, 16));
            v_key = Q6_Vw_vmax_VwVw(v_key, Q6_V_vror_VR(v_key, 8));
            v_key = Q6_Vw_vmax_VwVw(v_key, Q6_V_vror_VR(v_key, 4));
            int32_t vmax_key = Q6_R_vextract_VR(v_key, 0);

            if (__builtin_expect(vmax_key == 0x7fffffff || vmax_key > thresh, 0)) {
                for (uint32_t j = 0u; j < 32u; j++) {
                    uint32_t u;
                    __builtin_memcpy(&u, vals + i + j, sizeof(u));
                    if (__builtin_expect(aegon_f32_bits_is_non_finite(u), 0)) {
                        flags |= 1u;
                        if (aegon_f32_bits_is_nan(u)) continue;
                    }
                    uint32_t k = aegon_f32_bits_order_key(u);
                    if (k > ks) {
                        if (k > kb) {
                            if (best_bits != 0xff800000u) {
                                sec_id   = best_id;
                                sec_bits = best_bits;
                                ks       = kb;
                                thresh   = aegon_top2_hvx_thresh(sec_bits);
                            }
                            best_id   = base_idx + i + j;
                            best_bits = u;
                            kb        = k;
                        } else if (k < kb) {
                            sec_id   = base_idx + i + j;
                            sec_bits = u;
                            ks       = k;
                            thresh   = aegon_top2_hvx_thresh(sec_bits);
                        }
                    }
                }
            }
        }
    }

    for (; i < count; i++) {
        uint32_t u;
        __builtin_memcpy(&u, vals + i, sizeof(u));
        if (__builtin_expect(aegon_f32_bits_is_non_finite(u), 0)) {
            flags |= 1u;
            if (aegon_f32_bits_is_nan(u)) continue;
        }
        uint32_t k = aegon_f32_bits_order_key(u);
        if (__builtin_expect(k > ks, 0)) {
            if (k > kb) {
                if (best_bits != 0xff800000u) {
                    sec_id   = best_id;
                    sec_bits = best_bits;
                    ks       = kb;
                }
                best_id   = base_idx + i;
                best_bits = u;
                kb        = k;
            } else if (k < kb) {
                sec_id   = base_idx + i;
                sec_bits = u;
                ks       = k;
            }
        }
    }

    st->best_id     = best_id;
    st->best_bits   = best_bits;
    st->second_id   = sec_id;
    st->second_bits = sec_bits;
    st->flags       = flags;
}

static inline void aegon_top2_update_second(
    aegon_top2_t *st, uint32_t cand_id, uint32_t cand_bits
) {
    if (cand_bits == 0xff800000u) return;
    uint32_t kc = aegon_f32_bits_order_key(cand_bits);
    uint32_t ks = aegon_f32_bits_order_key(st->second_bits);
    if (kc > ks || (kc == ks && st->second_bits != 0xff800000u && cand_id < st->second_id)) {
        st->second_id   = cand_id;
        st->second_bits = cand_bits;
    }
}

// Merge rhs into acc, where all row indices in rhs are strictly greater than all in acc.
static inline void aegon_top2_merge(aegon_top2_t *acc, const aegon_top2_t *rhs) {
    acc->flags |= rhs->flags;
    uint32_t ka = aegon_f32_bits_order_key(acc->best_bits);
    uint32_t kr = aegon_f32_bits_order_key(rhs->best_bits);
    if (kr > ka) {
        uint32_t prev_id   = acc->best_id;
        uint32_t prev_bits = acc->best_bits;
        acc->best_id     = rhs->best_id;
        acc->best_bits   = rhs->best_bits;
        acc->second_id   = rhs->second_id;
        acc->second_bits = rhs->second_bits;
        aegon_top2_update_second(acc, prev_id, prev_bits);
    } else if (kr < ka) {
        aegon_top2_update_second(acc, rhs->best_id, rhs->best_bits);
    } else {
        aegon_top2_update_second(acc, rhs->second_id, rhs->second_bits);
    }
}
/* AEGON_TOP2_END */

/* AEGON_MTP_QWEN35_BEGIN */
#define MTP_SUBOP_QWEN35_COMMIT 1u
#define MTP_SUBOP_QWEN35_DRAFT  2u
#define MTP_SUBOP_Q8_BENCH      3u
#define MTP_SUBOP_GEMMA4_DRAFT  4u
#define MTP_LM_HEAD_LAYOUT_PLAIN   0u
#define MTP_LM_HEAD_LAYOUT_STRIPED 1u
#define MTP_MAX_DRAFT_K         16u
#define MTP_MAX_EXTRA_SHORTLIST 2048u
#define MTP_GEMMA4_MAX_LAYERS   8u

typedef struct {
    uint32_t subop;              // MTP_SUBOP_QWEN35_COMMIT or MTP_SUBOP_QWEN35_DRAFT
    uint32_t mat_dtype;          // MAT_DTYPE_Q4_G32 (0) or MAT_DTYPE_Q8_G32 (4)
    uint32_t lm_head_dtype;      // MAT_DTYPE_Q4_G32 (0)
    uint32_t lm_head_layout;     // 0 = legacy Q4_G32 SoA, 1 = word-striped Q4_G32 SoA

    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t rotary_dim;
    uint32_t vocab_size;
    uint32_t shortlist_n;

    uint32_t kv_capacity;
    uint32_t kv_len0;
    uint32_t n_commit;
    uint32_t k_max;

    uint32_t n_extra;
    uint32_t last_token;
    float    rms_norm_eps;
    float    conf_threshold;

    uint32_t weight_slab_va;
    uint32_t kv_buf_va;
    uint32_t kv_v_off;
    uint32_t lm_head_va;
    uint32_t lm_head_sc_off;
    uint32_t kv_format;          // KV_FMT_F16 (1) or KV_FMT_Q8 (2) for MTP's own KV cache

    uint32_t pre_fc_norm_e_off;
    uint32_t pre_fc_norm_h_off;
    uint32_t input_ln_off;
    uint32_t q_norm_off;
    uint32_t k_norm_off;
    uint32_t post_attn_ln_off;
    uint32_t final_norm_off;
    uint32_t reserved1;

    uint32_t fc_qs_off,   fc_sc_off;
    uint32_t q_qs_off,    q_sc_off;
    uint32_t k_qs_off,    k_sc_off;
    uint32_t v_qs_off,    v_sc_off;
    uint32_t o_qs_off,    o_sc_off;
    uint32_t gate_qs_off, gate_sc_off;
    uint32_t up_qs_off,   up_sc_off;
    uint32_t down_qs_off, down_sc_off;
} mtp_qwen35_desc_t;
_Static_assert(sizeof(mtp_qwen35_desc_t) == 200u, "mtp_qwen35_desc_t ABI size mismatch");

typedef struct {
    uint32_t is_sliding;
    uint32_t head_dim;
    float    layer_scalar;
    uint32_t in_ln_off;
    uint32_t q_qs_off;
    uint32_t q_sc_off;
    uint32_t q_norm_off;
    uint32_t o_qs_off;
    uint32_t o_sc_off;
    uint32_t post_attn_ln_off;
    uint32_t pre_ffn_ln_off;
    uint32_t gate_qs_off;
    uint32_t gate_sc_off;
    uint32_t up_qs_off;
    uint32_t up_sc_off;
    uint32_t down_qs_off;
    uint32_t down_sc_off;
    uint32_t post_ffn_ln_off;
} mtp_gemma4_layer_desc_t;
_Static_assert(sizeof(mtp_gemma4_layer_desc_t) == 72u, "mtp_gemma4_layer_desc_t ABI size mismatch");

typedef struct {
    uint32_t subop;                  // MTP_SUBOP_GEMMA4_DRAFT (4)
    uint32_t lm_head_dtype;          // MAT_DTYPE_Q4_G32 (0)
    uint32_t lm_head_layout;         // 0 = legacy Q4_G32 SoA, 1 = striped Q4_G32 SoA
    uint32_t use_ordered_embeddings; // 0 = dense head, 1 = clustered top-k head

    uint32_t backbone_hidden_size;   // 1536 (E2B) or 2560 (E4B)
    uint32_t hidden_size;            // 256
    uint32_t intermediate_size;      // 2048
    uint32_t num_layers;             // 4 (<= MTP_GEMMA4_MAX_LAYERS)

    uint32_t num_heads;              // 4
    uint32_t num_kv_heads;           // 1 (E2B) or 2 (E4B)
    uint32_t head_dim;               // 256
    uint32_t global_head_dim;        // 512

    uint32_t sliding_window;         // 512
    uint32_t vocab_size;             // 262144
    uint32_t num_centroids;          // 2048
    uint32_t top_k;                  // 32

    uint32_t per_centroid;           // 128
    uint32_t k_max;                  // 1..=MTP_MAX_DRAFT_K
    uint32_t last_token;
    uint32_t kv_len;                 // committed target session pos

    uint32_t sw_kv_cap;
    uint32_t fl_kv_cap;
    uint32_t sw_k_off;
    uint32_t sw_v_off;

    uint32_t fl_k_off;
    uint32_t fl_v_off;
    float    rms_norm_eps;
    float    embed_scale;

    float    conf_threshold;
    uint32_t weight_slab_va;
    uint32_t head_qs_va;
    uint32_t head_sc_off;

    uint32_t token_ordering_off;
    uint32_t target_kv_va;
    uint32_t target_lm_head_va;
    uint32_t target_lm_head_sc_off;

    uint32_t pre_qs_off;
    uint32_t pre_sc_off;
    uint32_t post_qs_off;
    uint32_t post_sc_off;

    uint32_t final_norm_off;
    uint32_t centroids_qs_off;
    uint32_t centroids_sc_off;
    uint32_t kv_format;              // KV_FMT_F16 (1) or KV_FMT_Q8 (2) of TARGET KV cache

    mtp_gemma4_layer_desc_t layers[MTP_GEMMA4_MAX_LAYERS];
} mtp_gemma4_desc_t;
_Static_assert(sizeof(mtp_gemma4_desc_t) == 752u, "mtp_gemma4_desc_t ABI size mismatch");

typedef struct {
    uint32_t produced;
    uint32_t kv_len_after_commit;
    uint32_t tokens[MTP_MAX_DRAFT_K];
    float    probs[MTP_MAX_DRAFT_K];
} mtp_draft_out_t;
_Static_assert(sizeof(mtp_draft_out_t) == 136u, "mtp_draft_out_t ABI size mismatch");

#include "mtp_target_q4.inc"

static inline void mtp_dequant_q4_row(
    const uint8_t *qs_all, const uint16_t *sc_all, uint32_t row, uint32_t cols, float *out
) {
    mtp_dequant_q4_target_row(qs_all, sc_all, row, cols, MTP_Q4_LAYOUT_LEGACY, 1.0f, out);
}

static inline void mtp_dequant_q4_row_ex(
    const uint8_t *qs_all, const uint16_t *sc_all, uint32_t row, uint32_t cols, uint32_t layout, float *out
) {
    mtp_dequant_q4_target_row(qs_all, sc_all, row, cols, layout, 1.0f, out);
}

// Sum exp(v - best_val) for all finite lanes with (v - best_val) > -20.0f, matching FastQwen35MtpDrafter.
// Uses an HVX 32-lane integer prefilter (safe under -ffinite-math-only) to skip inactive vectors,
// and vectorized 32-lane hvx_expf_fast accumulation on active finite vectors (~30x faster than scalar expf).
static inline float mtp_shortlist_sum_exp_slice(
    const float *vals, uint32_t count, float best_val
) {
    uint32_t best_bits;
    __builtin_memcpy(&best_bits, &best_val, sizeof(best_bits));
    uint32_t best_finite = !aegon_f32_bits_is_non_finite(best_bits);

    float cut_f = best_val - 20.0f;
    uint32_t cut_bits;
    __builtin_memcpy(&cut_bits, &cut_f, sizeof(cut_bits));
    int32_t thresh = aegon_top2_hvx_thresh(cut_bits);

    float sum = 0.0f;
    uint32_t i = 0u;
    if (count >= 32u && best_finite) {
        const uint32_t aligned = (((uintptr_t)vals) & 127u) == 0u;
        const HVX_Vector v_zero     = Q6_V_vzero();
        const HVX_Vector v_7fffffff = Q6_V_vsplat_R(0x7fffffff);
        const HVX_Vector v_7f800000 = Q6_V_vsplat_R(0x7f800000);
        const HVX_Vector v_7f7fffff = Q6_V_vsplat_R(0x7f7fffff);
        const HVX_Vector v_sign_bit = Q6_V_vsplat_R((int32_t)0x80000000u);
        const HVX_Vector v_best     = hvx_splat_f32(best_val);
        HVX_Vector v_acc            = v_zero;

        for (; i + 32u <= count; i += 32u) {
            HVX_Vector v = aligned
                ? *(const HVX_Vector *)(vals + i)
                : hvx_load_unaligned(vals + i);

            HVX_Vector v_pos     = Q6_Vw_vmax_VwVw(v, v_zero);
            HVX_Vector v_neg     = Q6_Vw_vmin_VwVw(v, v_zero);
            HVX_Vector v_neg_ord = Q6_Vw_vmin_VwVw(Q6_V_vxor_VV(v_neg, v_7fffffff), v_zero);
            HVX_Vector v_ord     = Q6_V_vor_VV(v_pos, v_neg_ord);
            HVX_Vector v_exp     = Q6_V_vand_VV(v, v_7f800000);
            HVX_Vector v_nf_mask = Q6_Vw_vmin_VwVw(Q6_Vw_vsub_VwVw(v_7f7fffff, v_exp), v_zero);
            HVX_Vector v_key     = Q6_Vw_vmax_VwVw(v_ord, Q6_V_vxor_VV(v_nf_mask, v_sign_bit));

            v_key = Q6_Vw_vmax_VwVw(v_key, Q6_V_vror_VR(v_key, 64));
            v_key = Q6_Vw_vmax_VwVw(v_key, Q6_V_vror_VR(v_key, 32));
            v_key = Q6_Vw_vmax_VwVw(v_key, Q6_V_vror_VR(v_key, 16));
            v_key = Q6_Vw_vmax_VwVw(v_key, Q6_V_vror_VR(v_key, 8));
            v_key = Q6_Vw_vmax_VwVw(v_key, Q6_V_vror_VR(v_key, 4));
            int32_t vmax_key = Q6_R_vextract_VR(v_key, 0);

            if (__builtin_expect(vmax_key == 0x7fffffff, 0)) {
                for (uint32_t j = 0u; j < 32u; j++) {
                    uint32_t u;
                    __builtin_memcpy(&u, vals + i + j, sizeof(u));
                    if (__builtin_expect(aegon_f32_bits_is_non_finite(u), 0)) continue;
                    float d = vals[i + j] - best_val;
                    if (d > -20.0f) sum += dsp_expf(d);
                }
            } else if (vmax_key >= thresh) {
                HVX_Vector d = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v, v_best));
                v_acc = Q6_Vqf32_vadd_Vqf32Vsf(v_acc, hvx_expf_fast(d));
            }
        }
        sum += hvx_reduce_qf32_scalar(v_acc);
    }

    for (; i < count; i++) {
        uint32_t u;
        __builtin_memcpy(&u, vals + i, sizeof(u));
        if (__builtin_expect(aegon_f32_bits_is_non_finite(u), 0)) continue;
        float d = vals[i] - best_val;
        if (d > -20.0f) sum += dsp_expf(d);
    }
    return sum;
}
/* AEGON_MTP_QWEN35_END */

typedef struct {
    const uint8_t *qs_all;
    const uint16_t *sc_all;
    uint32_t rows;
    uint32_t cols;
    float *out;
    uint32_t udma_mode;      // 0=l2fetch, 1=UDMA src_bypass=1, 2=UDMA src_bypass=0
    uint32_t udma_tile_cap;  // 0 => UDMA_DEFAULT_TILE_CAP (64)
    volatile uint32_t udma_status;
    volatile uint32_t udma_flags;
} q2_g32_job_t;

// 4-thread fused post_norm + residual + [layer_scalar] + next pre_norm + direct VTCM quant
typedef struct {
    float *h_b;              // [batch * hs] (in/out)
    const float *add_src;    // optional [batch * hs] to norm (if post_nw) and add into h_b
    const float *post_nw;    // optional [hs] RMSNorm weight applied to add_src before adding to h_b
    const float *pre_nw;     // optional [hs] RMSNorm weight applied to updated h_b before quant
    float *norm_out;         // optional [batch * hs] save normalized pre-norm output (e.g. for DeltaNet alpha/beta)
    float eps;
    float layer_scalar;      // applied to h_b if != 1.0f
    uint32_t batch;
    uint32_t cols;           // hs (multiple of 256)
    uint32_t do_quant;       // 0=none, else QMASK_* bitmask (Q4=1, Q3=2, Q2_G32=4, Q2_G64=8)
    uint32_t had_log2;       // 0, 6 (B=64), or 7 (B=128)
} norm_fuse_job_t;

// 4-thread row-outer x4 F32 GEMM for Qwen3.5 prefill alpha & beta (32x less L2 traffic!)
typedef struct {
    const float *w_alpha;    // [n_vh * hs]
    const float *w_beta;     // [n_vh * hs]
    const float *x_b;        // [batch * hs]
    float *alpha_out;        // [batch * out_stride]
    float *beta_out;         // [batch * out_stride]
    uint32_t n_vh;
    uint32_t hs;
    uint32_t batch;
    uint32_t out_stride;     // 64
} f32_gemm_ab_job_t;

// 4-thread HVX Q/K/V head norm + vectorized RoPE + direct KV cache write for prefill
typedef struct {
    uint32_t mode;           // 0 = Gemma 4 (separate q_b/k_b/v_b), 1 = Qwen3.5 (packed qkv_b -> q_out/gate_out)
    float *q_src;            // mode 0: in-place q_b [B*n_heads*hd]; mode 1: packed qkv_b [B*n_heads*2*hd]
    float *q_dst;            // mode 1 only: q_buf_b [B*n_heads*hd]
    float *gate_dst;         // mode 1 only: z_b [B*n_heads*hd]
    float *k_src;            // NULL if is_kv_shared; else k_b [B*n_kv*hd] (normed in-place when kv_fmt != KV_FMT_F32)
    float *v_src;            // NULL if is_kv_shared; else v_b [B*n_kv*hd] (normed in-place when kv_fmt != KV_FMT_F32)
    const float *q_nw;       // [hd]
    const float *k_nw;       // [hd]
    const float *cos_base;   // mode 0: [B * rope_stride]; mode 1: aux_all [B * 128]
    const float *sin_base;   // mode 0: [B * rope_stride]; mode 1: unused (cos_t + 64)
    void *kv_k_base;         // float* (F32), uint16_t* (F16), or int8_t*+sc (Q8)
    void *kv_v_base;         // float* (F32), uint16_t* (F16), or int8_t*+sc (Q8)
    float eps;
    uint32_t batch;
    uint32_t n_heads;
    uint32_t n_kv;
    uint32_t hd;
    uint32_t rotary_dim;     // hd for Gemma 4; rotary_dim for Qwen3.5
    uint32_t rope_stride;    // 128 or 256 for Gemma 4; 128 for Qwen3.5
    uint32_t kv_stride;      // n_kv * hd
    uint32_t kv_capacity;
    uint32_t is_sliding;
    uint32_t pos0;
    uint32_t kv_fmt;         // KV_FMT_F32(0), KV_FMT_F16(1), KV_FMT_Q8(2)
} qkv_norm_rope_job_t;

// 4-thread decode fused [post_norm+res+lsc] + [pre_norm] + direct Q8_G32 quant (ZERO extra barriers!)
typedef struct {
    float *h;                // [cols] in/out residual stream (128B aligned)
    const float *add_src;    // optional [cols] delta (only used in workers when pre_nw == NULL)
    const float *post_nw;    // optional [cols] post_norm weight (only used in workers when pre_nw == NULL)
    const float *pre_nw;     // optional [cols] pre_norm weight applied to h before quant
    float *norm_out;         // optional [cols] save pre_norm(h) (for Qwen3.5 DeltaNet alpha/beta)
    float inv_post;          // precomputed 1/sqrt(mean(add_src^2)+eps)
    float inv_pre;           // precomputed 1/sqrt(mean(h^2)+eps)
    float layer_scalar;      // applied to h in worker when pre_nw == NULL && layer_scalar != 1.0f
    uint32_t cols;           // hs (multiple of 256)
    uint32_t quant_mode;     // QMASK_* bitmask (Q4=1, Q3=2, Q2_G32=4, Q2_G64=8)
    uint32_t had_log2;       // 0, 6 (B=64), or 7 (B=128)
} norm_res_quant_job_t;

// 4-thread 2-row interleaved HVX F32 GEMV (for Qwen4 router_f32 / beta_alpha & Qwen3.5 decode alpha/beta)
typedef struct {
    const float *mat0;
    const float *mat1;       // optional second matrix (same rows/cols/x -> 1 barrier for alpha+beta!)
    const float *x;
    float *out0;
    float *out1;
    uint32_t rows;
    uint32_t cols;
} f32_gemv_job_t;

// 4-thread HVX Hyper-Connection sigmoid mix (kills 655k scalar expf@plt/tok on Qwen4!)
typedef struct {
    const float *up_buf;     // [batch * hc * hs]
    const float *hc_norm_buf;// [batch * hc * hs]
    float *mixed_out;        // [batch * hs]
    uint32_t hs;
    uint32_t hc;
    uint32_t batch;
    float inv_hc;
} hc_sigmoid_mix_job_t;

#define Q4_PREFILL_MAX_B    32u
#define Q4_PREFILL_MAX_UNIQ 512u

typedef struct {
    uint32_t exp_dsp_va;
    uint32_t n_toks;
    uint8_t  tok_idx[Q4_PREFILL_MAX_B];
    uint8_t  tok_k[Q4_PREFILL_MAX_B];
    float    tok_w[Q4_PREFILL_MAX_B];
} qwen4_exp_group_t;
_Static_assert(sizeof(qwen4_exp_group_t) == 200u, "qwen4_exp_group_t ABI size mismatch");

typedef struct {
    const qwen4_exp_group_t *groups;
    uint32_t n_groups;
    uint32_t batch;
    uint32_t top_k;
    uint32_t hs;
    uint32_t inter;
    uint32_t gate_bytes;
    uint32_t up_bytes;
    uint32_t exps_had_log2;
    uint32_t is_g64;
    const uint8_t *q2g_table;
    const uint8_t *q3g_table; // mixed G32+Q3 pre-quantized table (stride 2688 B)
    float *exp_out_b;        // [batch][top_k][hs] canonical buffer (or NULL for direct fallback)
    float *exp_w_b;          // [batch][16] canonical weights
    float *shexp_out_b;      // only used when exp_out_b == NULL
    volatile uint32_t next_group;
} q2g_experts_batch_job_t;

typedef struct {
    const uint8_t *qs_all;
    const uint8_t *hi1_all;  // non-NULL when is_g64 == 2u (Q3_G32)
    const uint16_t *sc_all;
    uint32_t rows;
    uint32_t cols;
    uint32_t m;
    uint32_t is_g64;         // 0 = Q2_G32, 1 = Q2_G64, 2 = Q3_G32
    const void *views;       // q2g32_act_view_t[4] or q2g64_act_view_t[4]
    float *out_ptrs[4];
} q2g_moe_rows_batch_job_t;

typedef struct {
    const float *shexp_out_b;
    const float *exp_out_b;
    const float *exp_w_b;
    const float *ffn_inj_b;
    float *h_streams_b;
    uint32_t batch;
    uint32_t top_k;
    uint32_t hs;
    uint32_t hc;
} q4_moe_reduce_batch_job_t;

#define MAX_RESTORE_ENTRIES 64u
typedef struct {
    uint32_t dst_off;
    uint32_t src_off;
    uint32_t n_bytes;
} memcpy_entry_t;

typedef struct {
    uint32_t state_dsp_va;
    uint32_t snap_slot_dsp_va;
    uint32_t num_entries;
    uint32_t _pad;
    memcpy_entry_t entries[MAX_RESTORE_ENTRIES];
} qwen35_restore_desc_t;

typedef struct {
    uint8_t *dst_base;
    const uint8_t *src_base;
    const memcpy_entry_t *entries;
    uint32_t num_entries;
} memcpy_list_job_t;

typedef struct {
    const float *h_streams;
    const float *weight;
    float *out;
    uint32_t hs;
    float eps;
} hc_norm_quant_job_t;

typedef struct {
    void *vtcm_base;
    uint32_t vtcm_bytes;
    int initialized;

    // VTCM-resident arrays (318 GB/s SRAM, all 128-byte aligned):
    float *f16_lut;          // 256 KB (fallback for small tail)
    int8_t *x_lo;            // 16 KB (lower 16 bytes of each 32-el group)
    int8_t *x_hi;            // 16 KB (upper 16 bytes of each 32-el group)
    int8_t *x_q8;            // 16 KB (linear signed int8 activation for Q8_G32 GEMV)
    uint16_t *x_sc_hf;       // 2 KB (f16 activation scales, padded to multiple of 64)
    float *x_sc_f32;         // 4 KB (f32 activation scales)
    int32_t *x_sum_x8;       // 4 KB (8 * sum(x_q) per 32-el group, padded to multiple of 64)
    float *thr_out_v[4];     // 4 * 128B per-thread HVX reduction scratch in VTCM
    int8_t *xb_lohi_vtcm;    // Interleaved [lo_0, hi_0, ...] bank-staggered: MAX_PREFILL_B * 16512 B (516 KB) @ +320 KB!
    int8_t *xb_q3_vtcm;      // Quarter-packed Q3_G32/Q2_G32 prefill VTCM: MAX_PREFILL_B * 16512 B (516 KB) @ +2048 KB!
    int8_t *xb_q2g64_vtcm;   // Quarter-packed Q2_G64 prefill VTCM: MAX_PREFILL_B * 16512 B (516 KB) @ +2688 KB!
    int8_t *xb_lohi_st_vtcm; // Word-striped Q4 act VTCM: MAX_PREFILL_B * 16512 B (516 KB) @ +3264 KB (NULL if VTCM < 4.5 MB)
    int8_t *xb_q3_st_vtcm;   // Word-striped Q3 act VTCM: MAX_PREFILL_B * 16512 B (516 KB) @ +3840 KB (NULL if VTCM < 4.5 MB)
    udma_desc_slot_t *udma_desc_vtcm; // 4 threads * 16 slots * 32B in DDR pool (64B aligned)
    uint8_t *udma_buf_vtcm;  // 4 threads * 2 ping-pong * 128 KB in VTCM @ +1024 KB (128B aligned)
    uint32_t act_bank;       // ping-pong bank 0/1 for race-free fused Q4 GEMV+GLU+Quant
    uint32_t q3_act_bank;    // ping-pong bank 0/1 for race-free fused Q3/Q2_G32 GEMV+GLU+Quant
    uint32_t q2g64_act_bank; // ping-pong bank 0/1 for race-free fused Q2_G64 GEMV+GLU+Quant
    int8_t *x_q3[4];         // Active Q3_G32 / Q2_G32 quarter-packed activation pointers (cols up to 16384)
    uint16_t *x_q3_sc_hf;    // Active Q3_G32 / Q2_G32 f16(0.5 * x_scale)
    int32_t *x_q3_sum_x7;    // Active Q3_G32 7 * sum(x_q)
    int32_t *x_q2_sum_x3;    // Active Q2_G32 3 * sum(x_q)
    int8_t *x_q2g64[4];      // Active Q2_G64 quarter-packed activation pointers (16B/64-el group, cols up to 16384)
    uint16_t *x_q2g64_sc_hf; // Active Q2_G64 f16(0.5 * x_scale) per 32-el group
    int32_t *x_q2g64_sum_even_x3; // Active Q2_G64 3 * sum(x_q[2*G])
    int32_t *x_q2g64_sum_odd_x3;  // Active Q2_G64 3 * sum(x_q[2*G+1])

    uint32_t n_threads;
    uint32_t worker_tids[MAX_WORKERS];
    volatile uint32_t job_epoch;
    volatile uint32_t stop_flag;
    volatile uint32_t done_count;
    uint32_t job_kind;
    gemv_job_t job;
    gemv_glu_job_t glu_job;
    attn_job_t attn_job;
    quant_job_t quant_job;
    conv_job_t conv_job;
    shortconv_job_t shortconv_job;
    deltanet_job_t dn_job;
    q2k_experts_job_t q2k_job;
    q4_gemm_batch_job_t gemm_b_job;
    q2_g32_job_t q2g_job;
    norm_fuse_job_t norm_fuse_job;
    geglu_f32_job_t geglu_f32_job;
    f32_gemm_ab_job_t f32_ab_job;
    qkv_norm_rope_job_t qkv_rope_job;
    f32_gemv_job_t f32_gemv_job;
    hc_sigmoid_mix_job_t hc_mix_job;
    norm_res_quant_job_t norm_rq_job;
    memcpy_list_job_t memcpy_list_job;
    q3_g32_job_t q3g_job;
    q3_gemv_glu_job_t q3_glu_job;
    q3_gemm_batch_job_t q3_gemm_b_job;
    udma_probe_job_t udma_probe_job;
    q2_gemv_glu_job_t q2_glu_job;
    fwht_job_t fwht_job;
    q2g_experts_batch_job_t q2g_batch_job;
    q2g_moe_rows_batch_job_t q2g_rows_b_job;
    q4_moe_reduce_batch_job_t q4_red_b_job;
    const void *step_link_mem;
    hc_norm_quant_job_t hc_nq_job;
    aegon_top2_t thr_top2[MAX_WORKERS][AEGON_TOP2_MAX_B];
    struct {
        const uint8_t  *qs_all;
        const uint16_t *sc_all;
        const uint32_t *row_ids;
        uint32_t n_ids;
        uint32_t vocab_rows;
        uint32_t cols;
        uint32_t layout; // 0 = legacy Q4_G32, 1 = word-striped Q4_G32
        float *out;
    } q4_gather_job;
    struct {
        const float *vals;
        uint32_t count;
        uint32_t mode; // 0 = top2/argmax, 1 = sum_exp(v - best_val) for v - best_val > -20
        float best_val;
    } mtp_stats_job;
    float mtp_thr_sum[MAX_WORKERS];
    struct {
        const uint8_t  *qs_all;
        const uint16_t *sc_all;
        uint32_t rows;
        uint32_t cols;
        float *out;
        uint32_t udma_mode;
        uint32_t udma_tile_cap;
        volatile uint32_t udma_status;
        volatile uint32_t udma_flags;
    } q8_job;
    struct {
        const uint8_t  *qs_all;
        const uint16_t *sc_all;
        const uint32_t *cluster_ids;
        uint32_t n_clusters;
        uint32_t rows_per_cluster;
        uint32_t total_clusters;
        float *out;
        uint32_t udma_mode;
        volatile uint32_t udma_status;
        volatile uint32_t udma_flags;
    } q8_cluster_job;
} dsp_ctx_t;

static float g_top2_tile_out[MAX_WORKERS][AEGON_TOP2_MAX_B * AEGON_TOP2_TILE_ROWS] __attribute__((aligned(128)));

static dsp_ctx_t g_ctx;
// 32-token batched prefill activation buffers: interleaved [lo_0, hi_0, ...] with odd 129*128B stride (bank-staggered!)
// in 8 MB VTCM (32 * 16512 = 516 KB @ +320 KB, supports cols up to 16384 incl. Gemma 4 E2B double-wide MLP 12288!),
// while compact per-group scales/sums (96 KB) stay L1D/L2-cached!
#define MAX_PREFILL_B 32u
#define XB_LOHI_STRIDE_BYTES  16512u
#define XB_Q3_STRIDE_BYTES    16512u
#define XB_Q2G64_STRIDE_BYTES 16512u
static uint16_t g_xb_sc[MAX_PREFILL_B][512]              __attribute__((aligned(128)));
static int32_t  g_xb_sum[MAX_PREFILL_B][512]             __attribute__((aligned(128)));
static uint16_t g_xb_q3_sc[MAX_PREFILL_B][512]           __attribute__((aligned(128))); // f16(0.5 * x_scale) for batched Q3_G32/Q2_G32
static int32_t  g_xb_q3_sum_x7[MAX_PREFILL_B][512]       __attribute__((aligned(128))); // 7 * sum(x_q) for batched Q3_G32
static int32_t  g_xb_q2_sum_x3[MAX_PREFILL_B][512]       __attribute__((aligned(128))); // 3 * sum(x_q) for batched Q2_G32
static uint16_t g_xb_q2g64_sc[MAX_PREFILL_B][512]        __attribute__((aligned(128))); // f16(0.5 * x_scale) for batched Q2_G64
static int32_t  g_xb_q2g64_sum_even_x3[MAX_PREFILL_B][256] __attribute__((aligned(128)));
static int32_t  g_xb_q2g64_sum_odd_x3[MAX_PREFILL_B][256]  __attribute__((aligned(128)));
// 13.5 MiB L2/DDR-cached batched prefill activation scratchpad:
// fits B=128 across Gemma 4 E4B (12.5 MiB) and E2B double-wide (13.5 MiB) via phase + o_b/mlp_o_b aliasing,
// and B=32 canonical [B=32][top_k=16][hs=2048] f32 MoE reduction (5.75 MiB).
static uint8_t  g_prefill_l2[13824u * 1024u] __attribute__((aligned(128)));
// Q2_G32 / Q3_G32 shared quarter-packed activation buffers (cols up to 12288 -> 4 quarters x 3072 B):
static int8_t   g_x_q2g[4][3072]    __attribute__((aligned(128)));
static uint16_t g_x_q2g_sc_hf[384]  __attribute__((aligned(128))); // f16(0.5 * x_scale) for exact (2*dot - {3,7}*sum) HVX path!
static int32_t  g_x_q2g_sum_x3[384] __attribute__((aligned(128))); // 3 * sum(x_q) per 32-el group!
static int32_t  g_x_q2g_sum_x7[384] __attribute__((aligned(128))); // 7 * sum(x_q) per 32-el group (shared with Q3_G32 experts)!
// Q3_G32 / Q2_G32 ping-pong quarter-packed activation banks (cols up to 16384 -> 2 * 4 * 4096 B, 100% L2-resident):
static int8_t   g_x_q3_q[2][4][4096]  __attribute__((aligned(128)));
static uint16_t g_x_q3_sc_hf[2][512]  __attribute__((aligned(128))); // f16(0.5 * x_scale)
static int32_t  g_x_q3_sum_x7[2][512] __attribute__((aligned(128))); // 7 * sum(x_q) per 32-el group!
static int32_t  g_x_q2_sum_x3[2][512] __attribute__((aligned(128))); // 3 * sum(x_q) per 32-el group!
// Q2_G64 ping-pong quarter-packed activation banks (cols up to 16384 -> 2 * 4 * 4096 B, 100% L2-resident):
static int8_t   g_x_q2g64_q[2][4][4096]       __attribute__((aligned(128)));
static uint16_t g_x_q2g64_sc_hf[2][512]       __attribute__((aligned(128)));
static int32_t  g_x_q2g64_sum_even_x3[2][256] __attribute__((aligned(128)));
static int32_t  g_x_q2g64_sum_odd_x3[2][256]  __attribute__((aligned(128)));
// 768 KB L1D+L2-cached activation scratchpad for scalar+HVX ops (avoids scalar->VTCM uncached stalls!).
static uint8_t g_l2_scratch[768u * 1024u] __attribute__((aligned(128)));
// Dedicated 16 KB DDR buffer for op_init bounded UDMA self-probe (cleaned via dccleaninva before DMA).
static uint8_t g_udma_init_probe_buf[16u * 1024u] __attribute__((aligned(128)));
// Persistent Qwen4 L2 state kept hot on Hexagon across fused Method 8 / Method 9 calls:
static float   g_q4_h_streams[8192] __attribute__((aligned(128)));
static float   g_q4_mixed_in[2048]  __attribute__((aligned(128)));
static float   g_q4_shexp_out[2048] __attribute__((aligned(128)));
static float   g_q4_ffn_inj[4];
static float   g_q4_thr_gate[4][2048] __attribute__((aligned(128)));
static float   g_q4_thr_up[4][2048]   __attribute__((aligned(128)));
static float   g_q4_exp_out[16][2048] __attribute__((aligned(128)));
static float   g_q4_exp_w[16];
static float   g_q4p_exp_w[Q4_PREFILL_MAX_B][16];
static float   g_q4p_aux_b[Q4_PREFILL_MAX_B * 128u] __attribute__((aligned(128)));

// Optional phone-side per-layer / per-stage bit-exact debug probe (OFF by default, zero cost when off).
// Stages: 0=hc_attn_mixed, 1=sublayer_out, 2=post_attn_h, 3=hc_ffn_mixed, 4=router_out, 5=shexp_out, 6=post_moe_h.
#define Q4_DBG_MAX_LAYERS 64u
#define Q4_DBG_MAX_TOKS   4u
#define Q4_DBG_NUM_STAGES 8u
typedef struct {
    uint64_t hash;
    uint32_t first_bits;
    uint32_t _pad;
} qwen4_dbg_entry_t;
_Static_assert(sizeof(qwen4_dbg_entry_t) == 16u, "qwen4_dbg_entry_t ABI size mismatch");

static uint32_t g_q4_dbg_enabled = 0u;
static uint32_t g_q4_dbg_layer = 0u;
static uint32_t g_q4_dbg_tok = 0u;
static qwen4_dbg_entry_t g_q4_dbg_log[Q4_DBG_MAX_LAYERS][Q4_DBG_MAX_TOKS][Q4_DBG_NUM_STAGES];

static __attribute__((noinline)) void q4_dbg_record_u32(
    uint32_t layer, uint32_t tok, uint32_t stage, const uint32_t *words, uint32_t count
) {
    if (layer >= Q4_DBG_MAX_LAYERS || tok >= Q4_DBG_MAX_TOKS || stage >= Q4_DBG_NUM_STAGES) return;
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0u; i < count; i++) {
        uint32_t w = words[i];
        h ^= (uint64_t)(w & 0xffu); h *= 1099511628211ULL;
        h ^= (uint64_t)((w >> 8) & 0xffu); h *= 1099511628211ULL;
        h ^= (uint64_t)((w >> 16) & 0xffu); h *= 1099511628211ULL;
        h ^= (uint64_t)((w >> 24) & 0xffu); h *= 1099511628211ULL;
    }
    g_q4_dbg_log[layer][tok][stage].hash = h;
    g_q4_dbg_log[layer][tok][stage].first_bits = (count > 0u) ? words[0] : 0u;
    g_q4_dbg_log[layer][tok][stage]._pad = count;
}

static inline void q4_dbg_record_f32(
    uint32_t layer, uint32_t tok, uint32_t stage, const float *buf, uint32_t count
) {
    q4_dbg_record_u32(layer, tok, stage, (const uint32_t *)buf, count);
}
// Pre-quantized Q2_K & Q4_K activation buffers for mixed_in (cols=2048 -> 4 Q2K pairs / 8 Q4K sbs):
static HVX_Vector g_q2k_x_vec[16]    __attribute__((aligned(128)));
static HVX_Vector g_q2k_x_sc[4]      __attribute__((aligned(128)));
static HVX_Vector g_q2k_x_msum[4]    __attribute__((aligned(128)));
static HVX_Vector g_q4k_x_lo[8]      __attribute__((aligned(128)));
static HVX_Vector g_q4k_x_hi[8]      __attribute__((aligned(128)));
static float      g_q4k_x_sc[64]     __attribute__((aligned(128)));
static float      g_q4k_x_msum[64]   __attribute__((aligned(128)));
static int8_t   g_x_lo_l2[2][16u * 1024u] __attribute__((aligned(128)));
static int8_t   g_x_hi_l2[2][16u * 1024u] __attribute__((aligned(128)));
static int8_t   g_x_q8_l2[16u * 1024u]    __attribute__((aligned(128)));
static uint16_t g_x_sc_hf_l2[2][2u * 1024u] __attribute__((aligned(128)));
static float    g_x_sc_f32_l2[2][2u * 1024u] __attribute__((aligned(128)));
static int32_t  g_x_sum_l2[2][2u * 1024u] __attribute__((aligned(128)));

static __attribute__((always_inline)) inline void hvx_store_unaligned(void *ptr, HVX_Vector v) {
    typedef HVX_Vector hvx_u_t __attribute__((aligned(1)));
    *(hvx_u_t *)ptr = v;
}

// Transposed 17-op horizontal reduction of 4 QF32 accumulators (tokens t0..t0+3 for row r).
// Uses vdeal(-64) + vdeal(-32) + vror(16,8,4) -> exact bit-identical reduction tree to hvx_reduce_qf32_scalar!
static __attribute__((always_inline)) inline void hvx_reduce4_qf32_store(
    HVX_Vector a0, HVX_Vector a1, HVX_Vector a2, HVX_Vector a3,
    float *out, uint32_t out_stride, uint32_t t0, uint32_t r
) {
    HVX_VectorPair p0 = Q6_W_vdeal_VVR(a1, a0, -64);
    HVX_Vector s01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0), Q6_V_hi_W(p0));
    HVX_VectorPair p1 = Q6_W_vdeal_VVR(a3, a2, -64);
    HVX_Vector s23 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1), Q6_V_hi_W(p1));
    HVX_VectorPair p2 = Q6_W_vdeal_VVR(s23, s01, -32);
    HVX_Vector s = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p2), Q6_V_hi_W(p2));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 16));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 8));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 4));
    HVX_Vector sf = Q6_Vsf_equals_Vqf32(s);
    union { int32_t i; float f; } o0, o1, o2, o3;
    o0.i = Q6_R_vextract_VR(sf, 0);
    o1.i = Q6_R_vextract_VR(sf, 32);
    o2.i = Q6_R_vextract_VR(sf, 64);
    o3.i = Q6_R_vextract_VR(sf, 96);
    out[(size_t)(t0 + 0u) * out_stride + r] = o0.f;
    out[(size_t)(t0 + 1u) * out_stride + r] = o1.f;
    out[(size_t)(t0 + 2u) * out_stride + r] = o2.f;
    out[(size_t)(t0 + 3u) * out_stride + r] = o3.f;
}

// Tail-safe transposed horizontal reduction storing ONLY `rem` (1..4) outputs starting at t0.
static __attribute__((always_inline)) inline void hvx_reduce4_qf32_store_rem(
    HVX_Vector a0, HVX_Vector a1, HVX_Vector a2, HVX_Vector a3,
    float *out, uint32_t out_stride, uint32_t t0, uint32_t r, uint32_t rem
) {
    HVX_VectorPair p0 = Q6_W_vdeal_VVR(a1, a0, -64);
    HVX_Vector s01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0), Q6_V_hi_W(p0));
    HVX_VectorPair p1 = Q6_W_vdeal_VVR(a3, a2, -64);
    HVX_Vector s23 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1), Q6_V_hi_W(p1));
    HVX_VectorPair p2 = Q6_W_vdeal_VVR(s23, s01, -32);
    HVX_Vector s = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p2), Q6_V_hi_W(p2));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 16));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 8));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 4));
    HVX_Vector sf = Q6_Vsf_equals_Vqf32(s);
    union { int32_t i; float f; } o0, o1, o2, o3;
    o0.i = Q6_R_vextract_VR(sf, 0);
    o1.i = Q6_R_vextract_VR(sf, 32);
    o2.i = Q6_R_vextract_VR(sf, 64);
    o3.i = Q6_R_vextract_VR(sf, 96);
    out[(size_t)(t0 + 0u) * out_stride + r] = o0.f;
    if (rem >= 2u) out[(size_t)(t0 + 1u) * out_stride + r] = o1.f;
    if (rem >= 3u) out[(size_t)(t0 + 2u) * out_stride + r] = o2.f;
    if (rem >= 4u) out[(size_t)(t0 + 3u) * out_stride + r] = o3.f;
}

#include "fwht_hvx.inc"

// Pure-HVX 32-element Q8_G32 quantizer operating in registers:
// Returns vb where bytes [0..15] = lo (16 int8) and bytes [16..31] = hi (16 int8).
static __attribute__((always_inline)) inline HVX_Vector hvx_quant_group32_vec(
    HVX_Vector v,
    uint16_t *out_sc_hf,
    float *out_sc_f32,
    int32_t *out_sum_x8
) {
    HVX_Vector v_abs = Q6_V_vand_VV(v, Q6_V_vsplat_R(0x7fffffff));
    HVX_Vector m = Q6_Vw_vmax_VwVw(v_abs, Q6_V_vror_VR(v_abs, 64));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 32));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 16));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 8));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 4));
    union { int32_t i; float f; } u_max;
    u_max.i = Q6_R_vextract_VR(m, 0);
    float amax = u_max.f;
    float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
    if (out_sc_f32) *out_sc_f32 = scale;
    *out_sc_hf = f32_to_f16_bits(scale);

    HVX_Vector v_inv = hvx_splat_f32(inv);
    HVX_Vector v_sc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v, v_inv));
    HVX_Vector v_rnd = Q6_V_vor_VV(
        Q6_V_vand_VV(v_sc, Q6_V_vsplat_R((int32_t)0x80000000u)),
        Q6_V_vsplat_R(0x3f000000)
    );
    HVX_Vector v_q = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_sc, v_rnd)));
    v_q = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(v_q, Q6_V_vsplat_R(127)), Q6_V_vsplat_R(-127));

    HVX_Vector v_s = Q6_Vw_vadd_VwVw(v_q, Q6_V_vror_VR(v_q, 64));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 32));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 16));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 8));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 4));
    *out_sum_x8 = Q6_R_vextract_VR(v_s, 0) << 3;

    HVX_Vector vh = Q6_Vh_vpacke_VwVw(v_q, v_q);
    return Q6_Vb_vpacke_VhVh(vh, vh);
}

static __attribute__((always_inline)) inline void hvx_store_group32_lohi(
    HVX_Vector vb, uint32_t *dst_lo32, uint32_t *dst_hi32
) {
    dst_lo32[0] = (uint32_t)Q6_R_vextract_VR(vb, 0);
    dst_lo32[1] = (uint32_t)Q6_R_vextract_VR(vb, 4);
    dst_lo32[2] = (uint32_t)Q6_R_vextract_VR(vb, 8);
    dst_lo32[3] = (uint32_t)Q6_R_vextract_VR(vb, 12);
    dst_hi32[0] = (uint32_t)Q6_R_vextract_VR(vb, 16);
    dst_hi32[1] = (uint32_t)Q6_R_vextract_VR(vb, 20);
    dst_hi32[2] = (uint32_t)Q6_R_vextract_VR(vb, 24);
    dst_hi32[3] = (uint32_t)Q6_R_vextract_VR(vb, 28);
}

// Store one 32-element quantized group `gk` directly into word-striped Q4 VTCM layout.
// Disjoint 32-bit word destinations per group make this race-free across arbitrary chunk_16 thread splits.
static __attribute__((always_inline)) inline void hvx_store_group32_lohi_striped(
    HVX_Vector vb, HVX_Vector *vout_tok, uint32_t gk, uint32_t n_groups
) {
    uint32_t full32 = (n_groups >> 5) << 5;
    uint32_t l0 = (uint32_t)Q6_R_vextract_VR(vb, 0);
    uint32_t l1 = (uint32_t)Q6_R_vextract_VR(vb, 4);
    uint32_t l2 = (uint32_t)Q6_R_vextract_VR(vb, 8);
    uint32_t l3 = (uint32_t)Q6_R_vextract_VR(vb, 12);
    uint32_t h0 = (uint32_t)Q6_R_vextract_VR(vb, 16);
    uint32_t h1 = (uint32_t)Q6_R_vextract_VR(vb, 20);
    uint32_t h2 = (uint32_t)Q6_R_vextract_VR(vb, 24);
    uint32_t h3 = (uint32_t)Q6_R_vextract_VR(vb, 28);
    if (gk < full32) {
        HVX_Vector *vo = vout_tok + ((gk >> 5) << 3);
        uint32_t gi = gk & 31u;
        ((uint32_t *)&vo[0])[gi] = l0; ((uint32_t *)&vo[1])[gi] = h0;
        ((uint32_t *)&vo[2])[gi] = l1; ((uint32_t *)&vo[3])[gi] = h1;
        ((uint32_t *)&vo[4])[gi] = l2; ((uint32_t *)&vo[5])[gi] = h2;
        ((uint32_t *)&vo[6])[gi] = l3; ((uint32_t *)&vo[7])[gi] = h3;
    } else if ((n_groups - full32) >= 16u && gk < full32 + 16u) {
        HVX_Vector *vo = vout_tok + ((n_groups >> 5) << 3);
        uint32_t gi = gk & 15u;
        ((uint32_t *)&vo[0])[ 0u + gi] = l0; ((uint32_t *)&vo[1])[ 0u + gi] = h0;
        ((uint32_t *)&vo[0])[16u + gi] = l1; ((uint32_t *)&vo[1])[16u + gi] = h1;
        ((uint32_t *)&vo[2])[ 0u + gi] = l2; ((uint32_t *)&vo[3])[ 0u + gi] = h2;
        ((uint32_t *)&vo[2])[16u + gi] = l3; ((uint32_t *)&vo[3])[16u + gi] = h3;
    } else {
        uint32_t g8 = gk >> 3, r8 = gk & 7u;
        uint8_t *vbase = (uint8_t *)(vout_tok + (g8 << 1));
        uint32_t *dl = (uint32_t *)(vbase +   0u + (r8 << 4));
        uint32_t *dh = (uint32_t *)(vbase + 128u + (r8 << 4));
        dl[0] = l0; dl[1] = l1; dl[2] = l2; dl[3] = l3;
        dh[0] = h0; dh[1] = h1; dh[2] = h2; dh[3] = h3;
    }
}

// Store one 16-group (512-col) pair (lo0,hi0,lo1,hi1) into word-striped Q4 VTCM layout.
// Uses disjoint 64-byte predicated vector stores across half=0/1 so g16 splits never race across threads.
__attribute__((noinline))
static void q4st_store_g16(
    HVX_Vector *vq4_st, uint32_t g16, uint32_t n_g16,
    HVX_Vector lo0, HVX_Vector hi0, HVX_Vector lo1, HVX_Vector hi1
) {
    uint32_t n_blk32 = n_g16 >> 1;
    HVX_VectorPair pl = Q6_W_vdeal_VVR(lo1, lo0, -4);
    HVX_VectorPair ph = Q6_W_vdeal_VVR(hi1, hi0, -4);
    if (g16 < (n_blk32 << 1)) {
        uint32_t blk32 = g16 >> 1;
        uint32_t half  = g16 & 1u;
        HVX_VectorPair ql0 = Q6_W_vdeal_VVR(Q6_V_lo_W(pl), Q6_V_lo_W(pl), -4);
        HVX_VectorPair ql1 = Q6_W_vdeal_VVR(Q6_V_hi_W(pl), Q6_V_hi_W(pl), -4);
        HVX_VectorPair qh0 = Q6_W_vdeal_VVR(Q6_V_lo_W(ph), Q6_V_lo_W(ph), -4);
        HVX_VectorPair qh1 = Q6_W_vdeal_VVR(Q6_V_hi_W(ph), Q6_V_hi_W(ph), -4);
        HVX_VectorPred qm = half ? Q6_Q_not_Q(Q6_Q_vsetq_R(64)) : Q6_Q_vsetq_R(64);
        HVX_Vector *vo = vq4_st + (blk32 << 3);
        Q6_vmaskedstoreq_QAV(qm, &vo[0], Q6_V_lo_W(ql0));
        Q6_vmaskedstoreq_QAV(qm, &vo[1], Q6_V_lo_W(qh0));
        Q6_vmaskedstoreq_QAV(qm, &vo[2], Q6_V_lo_W(ql1));
        Q6_vmaskedstoreq_QAV(qm, &vo[3], Q6_V_lo_W(qh1));
        Q6_vmaskedstoreq_QAV(qm, &vo[4], Q6_V_hi_W(ql0));
        Q6_vmaskedstoreq_QAV(qm, &vo[5], Q6_V_hi_W(qh0));
        Q6_vmaskedstoreq_QAV(qm, &vo[6], Q6_V_hi_W(ql1));
        Q6_vmaskedstoreq_QAV(qm, &vo[7], Q6_V_hi_W(qh1));
    } else {
        HVX_VectorPair ql = Q6_W_vdeal_VVR(Q6_V_hi_W(pl), Q6_V_lo_W(pl), -4);
        HVX_VectorPair qh = Q6_W_vdeal_VVR(Q6_V_hi_W(ph), Q6_V_lo_W(ph), -4);
        HVX_Vector *vo = vq4_st + (g16 << 2);
        vo[0] = Q6_V_lo_W(ql);
        vo[1] = Q6_V_lo_W(qh);
        vo[2] = Q6_V_hi_W(ql);
        vo[3] = Q6_V_hi_W(qh);
    }
}

// Store one 16-group (512-col) quarter-packed Q3 tuple (q0..q3) into word-striped Q3 VTCM layout.
__attribute__((noinline))
static void q3st_store_g16(
    HVX_Vector *vq3_st, uint32_t g16, uint32_t n_g16,
    HVX_Vector q0, HVX_Vector q1, HVX_Vector q2, HVX_Vector q3
) {
    uint32_t n_blk32 = n_g16 >> 1;
    HVX_VectorPair p0 = Q6_W_vdeal_VVR(q0, q0, -4);
    HVX_VectorPair p1 = Q6_W_vdeal_VVR(q1, q1, -4);
    HVX_VectorPair p2 = Q6_W_vdeal_VVR(q2, q2, -4);
    HVX_VectorPair p3 = Q6_W_vdeal_VVR(q3, q3, -4);
    if (g16 < (n_blk32 << 1)) {
        uint32_t blk32 = g16 >> 1;
        uint32_t half  = g16 & 1u;
        HVX_VectorPred qm = half ? Q6_Q_not_Q(Q6_Q_vsetq_R(64)) : Q6_Q_vsetq_R(64);
        HVX_Vector *vo = vq3_st + (blk32 << 3);
        Q6_vmaskedstoreq_QAV(qm, &vo[0], Q6_V_lo_W(p0));
        Q6_vmaskedstoreq_QAV(qm, &vo[1], Q6_V_lo_W(p1));
        Q6_vmaskedstoreq_QAV(qm, &vo[2], Q6_V_lo_W(p2));
        Q6_vmaskedstoreq_QAV(qm, &vo[3], Q6_V_lo_W(p3));
        Q6_vmaskedstoreq_QAV(qm, &vo[4], Q6_V_hi_W(p0));
        Q6_vmaskedstoreq_QAV(qm, &vo[5], Q6_V_hi_W(p1));
        Q6_vmaskedstoreq_QAV(qm, &vo[6], Q6_V_hi_W(p2));
        Q6_vmaskedstoreq_QAV(qm, &vo[7], Q6_V_hi_W(p3));
    } else {
        HVX_Vector *vo = vq3_st + (g16 << 2);
        vo[0] = Q6_V_valign_VVR(Q6_V_hi_W(p0), Q6_V_lo_W(p0), 64);
        vo[1] = Q6_V_valign_VVR(Q6_V_hi_W(p1), Q6_V_lo_W(p1), 64);
        vo[2] = Q6_V_valign_VVR(Q6_V_hi_W(p2), Q6_V_lo_W(p2), 64);
        vo[3] = Q6_V_valign_VVR(Q6_V_hi_W(p3), Q6_V_lo_W(p3), 64);
    }
}

// Pure-HVX 32-element Q8_G32 quantizer for Q3_G32:
// Writes f16(0.5 * scale) and 7 * sum(x_q); returns 32 packed int8 bytes in lanes [0..31].
static __attribute__((always_inline)) inline HVX_Vector hvx_quant_group32_q3_vec(
    HVX_Vector v,
    uint16_t *out_sc_hf_half,
    int32_t *out_sum_x7
) {
    HVX_Vector v_abs = Q6_V_vand_VV(v, Q6_V_vsplat_R(0x7fffffff));
    HVX_Vector m = Q6_Vw_vmax_VwVw(v_abs, Q6_V_vror_VR(v_abs, 64));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 32));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 16));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 8));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 4));
    union { int32_t i; float f; } u_max;
    u_max.i = Q6_R_vextract_VR(m, 0);
    float amax = u_max.f;
    float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
    *out_sc_hf_half = f32_to_f16_bits(scale * 0.5f);

    HVX_Vector v_inv = hvx_splat_f32(inv);
    HVX_Vector v_sc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v, v_inv));
    HVX_Vector v_rnd = Q6_V_vor_VV(
        Q6_V_vand_VV(v_sc, Q6_V_vsplat_R((int32_t)0x80000000u)),
        Q6_V_vsplat_R(0x3f000000)
    );
    HVX_Vector v_q = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_sc, v_rnd)));
    v_q = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(v_q, Q6_V_vsplat_R(127)), Q6_V_vsplat_R(-127));

    HVX_Vector v_s = Q6_Vw_vadd_VwVw(v_q, Q6_V_vror_VR(v_q, 64));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 32));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 16));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 8));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 4));
    int32_t s = Q6_R_vextract_VR(v_s, 0);
    *out_sum_x7 = (s << 3) - s;

    HVX_Vector vh = Q6_Vh_vpacke_VwVw(v_q, v_q);
    return Q6_Vb_vpacke_VhVh(vh, vh);
}

// Dual Q4 + Q3 metadata quantizer (computes quantization ONCE for mixed Q3+Q4 consumers!).
static __attribute__((always_inline)) inline HVX_Vector hvx_quant_group32_dual_vec(
    HVX_Vector v,
    uint16_t *out_q4_sc_hf, float *out_q4_sc_f32, int32_t *out_q4_sum_x8,
    uint16_t *out_q3_sc_hf, int32_t *out_q3_sum_x7
) {
    HVX_Vector v_abs = Q6_V_vand_VV(v, Q6_V_vsplat_R(0x7fffffff));
    HVX_Vector m = Q6_Vw_vmax_VwVw(v_abs, Q6_V_vror_VR(v_abs, 64));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 32));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 16));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 8));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 4));
    union { int32_t i; float f; } u_max;
    u_max.i = Q6_R_vextract_VR(m, 0);
    float amax = u_max.f;
    float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
    if (out_q4_sc_f32) *out_q4_sc_f32 = scale;
    *out_q4_sc_hf = f32_to_f16_bits(scale);
    *out_q3_sc_hf = f32_to_f16_bits(scale * 0.5f);

    HVX_Vector v_inv = hvx_splat_f32(inv);
    HVX_Vector v_sc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v, v_inv));
    HVX_Vector v_rnd = Q6_V_vor_VV(
        Q6_V_vand_VV(v_sc, Q6_V_vsplat_R((int32_t)0x80000000u)),
        Q6_V_vsplat_R(0x3f000000)
    );
    HVX_Vector v_q = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_sc, v_rnd)));
    v_q = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(v_q, Q6_V_vsplat_R(127)), Q6_V_vsplat_R(-127));

    HVX_Vector v_s = Q6_Vw_vadd_VwVw(v_q, Q6_V_vror_VR(v_q, 64));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 32));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 16));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 8));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 4));
    int32_t s = Q6_R_vextract_VR(v_s, 0);
    *out_q4_sum_x8 = s << 3;
    *out_q3_sum_x7 = (s << 3) - s;

    HVX_Vector vh = Q6_Vh_vpacke_VwVw(v_q, v_q);
    return Q6_Vb_vpacke_VhVh(vh, vh);
}

#define AEGON_QUANT_Q2_CORE_DEFINED
static __attribute__((always_inline)) inline HVX_Vector hvx_quant_group32_q2_vec(
    HVX_Vector v,
    uint16_t *out_sc_hf_half,
    int32_t *out_sum_x3
) {
    HVX_Vector v_abs = Q6_V_vand_VV(v, Q6_V_vsplat_R(0x7fffffff));
    HVX_Vector m = Q6_Vw_vmax_VwVw(v_abs, Q6_V_vror_VR(v_abs, 64));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 32));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 16));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 8));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 4));
    union { int32_t i; float f; } u_max;
    u_max.i = Q6_R_vextract_VR(m, 0);
    float amax = u_max.f;
    float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
    *out_sc_hf_half = f32_to_f16_bits(scale * 0.5f);

    HVX_Vector v_inv = hvx_splat_f32(inv);
    HVX_Vector v_sc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v, v_inv));
    HVX_Vector v_rnd = Q6_V_vor_VV(
        Q6_V_vand_VV(v_sc, Q6_V_vsplat_R((int32_t)0x80000000u)),
        Q6_V_vsplat_R(0x3f000000)
    );
    HVX_Vector v_q = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_sc, v_rnd)));
    v_q = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(v_q, Q6_V_vsplat_R(127)), Q6_V_vsplat_R(-127));

    HVX_Vector v_s = Q6_Vw_vadd_VwVw(v_q, Q6_V_vror_VR(v_q, 64));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 32));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 16));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 8));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 4));
    int32_t s = Q6_R_vextract_VR(v_s, 0);
    *out_sum_x3 = (s << 1) + s;

    HVX_Vector vh = Q6_Vh_vpacke_VwVw(v_q, v_q);
    return Q6_Vb_vpacke_VhVh(vh, vh);
}

static __attribute__((always_inline)) inline HVX_Vector hvx_quant_group32_core(
    HVX_Vector v, float *out_scale, int32_t *out_sum
) {
    HVX_Vector v_abs = Q6_V_vand_VV(v, Q6_V_vsplat_R(0x7fffffff));
    HVX_Vector m = Q6_Vw_vmax_VwVw(v_abs, Q6_V_vror_VR(v_abs, 64));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 32));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 16));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 8));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 4));
    union { int32_t i; float f; } u_max;
    u_max.i = Q6_R_vextract_VR(m, 0);
    float amax = u_max.f;
    float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
    *out_scale = scale;

    HVX_Vector v_inv = hvx_splat_f32(inv);
    HVX_Vector v_sc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v, v_inv));
    HVX_Vector v_rnd = Q6_V_vor_VV(
        Q6_V_vand_VV(v_sc, Q6_V_vsplat_R((int32_t)0x80000000u)),
        Q6_V_vsplat_R(0x3f000000)
    );
    HVX_Vector v_q = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_sc, v_rnd)));
    v_q = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(v_q, Q6_V_vsplat_R(127)), Q6_V_vsplat_R(-127));

    HVX_Vector v_s = Q6_Vw_vadd_VwVw(v_q, Q6_V_vror_VR(v_q, 64));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 32));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 16));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 8));
    v_s = Q6_Vw_vadd_VwVw(v_s, Q6_V_vror_VR(v_s, 4));
    *out_sum = Q6_R_vextract_VR(v_s, 0);

    HVX_Vector vh = Q6_Vh_vpacke_VwVw(v_q, v_q);
    return Q6_Vb_vpacke_VhVh(vh, vh);
}

// Store 32 quantized int8 elements into 4 quarter-packed destination buffers (8 bytes each).
static __attribute__((always_inline)) inline void hvx_store_group32_q3(
    HVX_Vector vb, uint32_t *q0, uint32_t *q1, uint32_t *q2, uint32_t *q3
) {
    q0[0] = (uint32_t)Q6_R_vextract_VR(vb,  0);
    q0[1] = (uint32_t)Q6_R_vextract_VR(vb,  4);
    q1[0] = (uint32_t)Q6_R_vextract_VR(vb,  8);
    q1[1] = (uint32_t)Q6_R_vextract_VR(vb, 12);
    q2[0] = (uint32_t)Q6_R_vextract_VR(vb, 16);
    q2[1] = (uint32_t)Q6_R_vextract_VR(vb, 20);
    q3[0] = (uint32_t)Q6_R_vextract_VR(vb, 24);
    q3[1] = (uint32_t)Q6_R_vextract_VR(vb, 28);
}

static inline void hvx_quant_group32_raw(
    const float *blk,
    uint32_t *dst_lo32,
    uint32_t *dst_hi32,
    uint16_t *out_sc_hf,
    float *out_sc_f32,
    int32_t *out_sum_x8
) {
    HVX_Vector v = (((uintptr_t)blk) & 127u) == 0u
        ? *(const HVX_Vector *)blk
        : hvx_load_unaligned(blk);
    HVX_Vector vb = hvx_quant_group32_vec(v, out_sc_hf, out_sc_f32, out_sum_x8);
    hvx_store_group32_lohi(vb, dst_lo32, dst_hi32);
}

// Quantize one 32-element group into L2-cached x_lo/x_hi/x_sc_hf/x_sc_f32/x_sum_x8.
static inline void quantize_group32_to_vtcm(uint32_t g, const float *blk) {
    hvx_quant_group32_raw(
        blk,
        (uint32_t *)(g_ctx.x_lo + (g << 4)),
        (uint32_t *)(g_ctx.x_hi + (g << 4)),
        &g_ctx.x_sc_hf[g],
        &g_ctx.x_sc_f32[g],
        &g_ctx.x_sum_x8[g]
    );
}

static void quantize_act_to_vtcm(const float *x, uint32_t cols) {
    uint32_t n_groups = cols >> 5;
    uint32_t n_g8 = n_groups >> 3;
    uint32_t x_al = (((uintptr_t)x) & 127u) == 0u;
    HVX_Vector *vlo_dst = (HVX_Vector *)g_ctx.x_lo;
    HVX_Vector *vhi_dst = (HVX_Vector *)g_ctx.x_hi;
    for (uint32_t g8 = 0; g8 < n_g8; g8++) {
        uint32_t g_base = g8 << 3;
        HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
        for (uint32_t k = 0; k < 8u; k++) {
            uint32_t g = g_base + k;
            const float *p = x + (g << 5);
            HVX_Vector v = x_al ? *(const HVX_Vector *)p : hvx_load_unaligned(p);
            HVX_Vector vb = hvx_quant_group32_vec(v, &g_ctx.x_sc_hf[g], &g_ctx.x_sc_f32[g], &g_ctx.x_sum_x8[g]);
            acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
            acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
        }
        vlo_dst[g8] = acc_lo;
        vhi_dst[g8] = acc_hi;
    }
    for (uint32_t g = n_g8 << 3; g < n_groups; g++) {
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
    uint32_t n_g8 = n_groups >> 3;
    uint32_t nt = g_ctx.n_threads;
    uint32_t x_al = (((uintptr_t)qj->src0) & 127u) == 0u;
    if ((n_groups & 7u) == 0u && n_g8 >= nt) {
        uint32_t chunk = (n_g8 + nt - 1u) / nt;
        uint32_t b0 = tid * chunk;
        uint32_t b1 = b0 + chunk;
        if (b1 > n_g8) b1 = n_g8;
        HVX_Vector *vlo_dst = (HVX_Vector *)g_ctx.x_lo;
        HVX_Vector *vhi_dst = (HVX_Vector *)g_ctx.x_hi;
        for (uint32_t g8 = b0; g8 < b1; g8++) {
            uint32_t g_base = g8 << 3;
            HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
            for (uint32_t k = 0; k < 8u; k++) {
                uint32_t g = g_base + k;
                const float *p = qj->src0 + (g << 5);
                HVX_Vector v = x_al ? *(const HVX_Vector *)p : hvx_load_unaligned(p);
                HVX_Vector vb = hvx_quant_group32_vec(v, &g_ctx.x_sc_hf[g], &g_ctx.x_sc_f32[g], &g_ctx.x_sum_x8[g]);
                acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
            }
            vlo_dst[g8] = acc_lo;
            vhi_dst[g8] = acc_hi;
        }
    } else {
        uint32_t chunk = (n_groups + nt - 1u) / nt;
        uint32_t g0 = tid * chunk;
        uint32_t g1 = g0 + chunk;
        if (g1 > n_groups) g1 = n_groups;
        for (uint32_t g = g0; g < g1; g++) {
            quantize_group32_to_vtcm(g, qj->src0 + (g << 5));
        }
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

// Fused 4-thread pure-HVX GeGLU + Q8_G32 quantization (in-register valign packing!)
static void run_geglu_quant_slice(uint32_t tid) {
    const quant_job_t *qj = &g_ctx.quant_job;
    uint32_t n_groups = qj->cols >> 5;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (n_groups + nt - 1u) / nt;
    uint32_t g0 = tid * chunk;
    uint32_t g1 = g0 + chunk;
    if (g1 > n_groups) g1 = n_groups;
    uint32_t g_al = (((uintptr_t)qj->src0) & 127u) == 0u;
    uint32_t u_al = (((uintptr_t)qj->src1) & 127u) == 0u;
    for (uint32_t g = g0; g < g1; g++) {
        const float *gp = qj->src0 + (g << 5);
        const float *up = qj->src1 + (g << 5);
        HVX_Vector vg = g_al ? *(const HVX_Vector *)gp : hvx_load_unaligned(gp);
        HVX_Vector vu = u_al ? *(const HVX_Vector *)up : hvx_load_unaligned(up);
        HVX_Vector va = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_gelu_tanh(vg), vu));
        HVX_Vector vb = hvx_quant_group32_vec(va, &g_ctx.x_sc_hf[g], &g_ctx.x_sc_f32[g], &g_ctx.x_sum_x8[g]);
        hvx_store_group32_lohi(vb, (uint32_t *)(g_ctx.x_lo + (g << 4)), (uint32_t *)(g_ctx.x_hi + (g << 4)));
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

// Fused 4-thread pure-HVX SwiGLU + Q8_G32 quantization
static void run_swiglu_quant_slice(uint32_t tid) {
    const quant_job_t *qj = &g_ctx.quant_job;
    uint32_t n_groups = qj->cols >> 5;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (n_groups + nt - 1u) / nt;
    uint32_t g0 = tid * chunk;
    uint32_t g1 = g0 + chunk;
    if (g1 > n_groups) g1 = n_groups;
    uint32_t g_al = (((uintptr_t)qj->src0) & 127u) == 0u;
    uint32_t u_al = (((uintptr_t)qj->src1) & 127u) == 0u;
    for (uint32_t g = g0; g < g1; g++) {
        const float *gp = qj->src0 + (g << 5);
        const float *up = qj->src1 + (g << 5);
        HVX_Vector vg = g_al ? *(const HVX_Vector *)gp : hvx_load_unaligned(gp);
        HVX_Vector vu = u_al ? *(const HVX_Vector *)up : hvx_load_unaligned(up);
        HVX_Vector va = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_silu_fast(vg), vu));
        HVX_Vector vb = hvx_quant_group32_vec(va, &g_ctx.x_sc_hf[g], &g_ctx.x_sc_f32[g], &g_ctx.x_sum_x8[g]);
        hvx_store_group32_lohi(vb, (uint32_t *)(g_ctx.x_lo + (g << 4)), (uint32_t *)(g_ctx.x_hi + (g << 4)));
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

// Transpose 32 channels x 4-tap depthwise Conv1D weights AoS [c*4 + tap] -> SoA (vw0..vw3) in 4 vdeals!
static __attribute__((always_inline)) inline void hvx_load_conv4_weights(
    const float *wc_base, HVX_Vector *vw0, HVX_Vector *vw1, HVX_Vector *vw2, HVX_Vector *vw3
) {
    HVX_Vector r0 = hvx_load_unaligned(wc_base +  0);
    HVX_Vector r1 = hvx_load_unaligned(wc_base + 32);
    HVX_Vector r2 = hvx_load_unaligned(wc_base + 64);
    HVX_Vector r3 = hvx_load_unaligned(wc_base + 96);
    HVX_VectorPair p0 = Q6_W_vdeal_VVR(r1, r0, -4);
    HVX_VectorPair p1 = Q6_W_vdeal_VVR(r3, r2, -4);
    HVX_VectorPair q02 = Q6_W_vdeal_VVR(Q6_V_lo_W(p1), Q6_V_lo_W(p0), -4);
    HVX_VectorPair q13 = Q6_W_vdeal_VVR(Q6_V_hi_W(p1), Q6_V_hi_W(p0), -4);
    *vw0 = Q6_V_lo_W(q02);
    *vw2 = Q6_V_hi_W(q02);
    *vw1 = Q6_V_lo_W(q13);
    *vw3 = Q6_V_hi_W(q13);
}

// 4-thread pure-HVX 32-channel causal depthwise Conv1D (kernel=4) + SiLU + history shift (single token)
__attribute__((noinline))
static void run_conv_silu_slice(uint32_t tid) {
    const conv_job_t *cj = &g_ctx.conv_job;
    uint32_t dim = cj->qkv_dim;
    uint32_t nt = g_ctx.n_threads;
    uint32_t n_vec = dim >> 5;
    uint32_t chunk_v = (n_vec + nt - 1u) / nt;
    uint32_t c0 = (tid * chunk_v) << 5;
    uint32_t c1 = ((tid + 1u) * chunk_v) << 5;
    if (tid + 1u == nt || c1 > dim) c1 = dim;
    if (c0 >= dim) return;

    const float *x = cj->qkv_in;
    const float *w = cj->conv_w;
    float *h0 = cj->conv_hist;
    float *h1 = cj->conv_hist + dim;
    float *h2 = cj->conv_hist + 2u * dim;
    float *out = cj->conv_out;

    uint32_t c = c0;
    for (; c + 32u <= c1; c += 32u) {
        HVX_Vector vw0, vw1, vw2, vw3;
        hvx_load_conv4_weights(w + (c << 2), &vw0, &vw1, &vw2, &vw3);
        HVX_Vector a0 = hvx_load_unaligned(h0 + c);
        HVX_Vector a1 = hvx_load_unaligned(h1 + c);
        HVX_Vector a2 = hvx_load_unaligned(h2 + c);
        HVX_Vector a3 = (((uintptr_t)(x + c)) & 127u) == 0u ? *(const HVX_Vector *)(x + c) : hvx_load_unaligned(x + c);
        HVX_Vector s = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vw0, a0), Q6_Vqf32_vmpy_VsfVsf(vw1, a1)),
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vw2, a2), Q6_Vqf32_vmpy_VsfVsf(vw3, a3))
        );
        HVX_Vector y = hvx_silu_fast(Q6_Vsf_equals_Vqf32(s));
        if ((((uintptr_t)(out + c)) & 127u) == 0u) *(HVX_Vector *)(out + c) = y;
        else hvx_store_unaligned(out + c, y);
        hvx_store_unaligned(h0 + c, a1);
        hvx_store_unaligned(h1 + c, a2);
        hvx_store_unaligned(h2 + c, a3);
    }
    for (; c < c1; c++) {
        const float *wc = w + (c << 2);
        float a0 = h0[c], a1 = h1[c], a2 = h2[c], a3 = x[c];
        float s = wc[0] * a0 + wc[1] * a1 + wc[2] * a2 + wc[3] * a3;
        out[c] = dsp_silu_fast(s);
        h0[c] = a1; h1[c] = a2; h2[c] = a3;
    }
}

// 4-thread pure-HVX 32-channel batched in-place causal Conv1D (kernel=4) + SiLU across B tokens!
__attribute__((noinline))
static void run_conv_silu_batch_slice(uint32_t tid) {
    const conv_job_t *cj = &g_ctx.conv_job;
    uint32_t dim = cj->qkv_dim;
    uint32_t batch = cj->batch;
    uint32_t nt = g_ctx.n_threads;
    uint32_t n_vec = dim >> 5;
    uint32_t chunk_v = (n_vec + nt - 1u) / nt;
    uint32_t c0 = (tid * chunk_v) << 5;
    uint32_t c1 = ((tid + 1u) * chunk_v) << 5;
    if (tid + 1u == nt || c1 > dim) c1 = dim;
    if (c0 >= dim) return;

    const float *w = cj->conv_w;
    float *h0 = cj->conv_hist;
    float *h1 = cj->conv_hist + dim;
    float *h2 = cj->conv_hist + 2u * dim;
    float *qkv_b = cj->conv_out;
    float *snap_base = cj->snap_conv_base;
    uint32_t snap_stride = cj->snap_conv_stride_f32;
    uint32_t qkv_al = (((uintptr_t)qkv_b) & 127u) == 0u && (dim & 31u) == 0u;

    uint32_t c = c0;
    for (; c + 32u <= c1; c += 32u) {
        HVX_Vector vw0, vw1, vw2, vw3;
        hvx_load_conv4_weights(w + (c << 2), &vw0, &vw1, &vw2, &vw3);
        HVX_Vector a0 = hvx_load_unaligned(h0 + c);
        HVX_Vector a1 = hvx_load_unaligned(h1 + c);
        HVX_Vector a2 = hvx_load_unaligned(h2 + c);
        if (qkv_al) {
            for (uint32_t t = 0; t < batch; t++) {
                HVX_Vector *vp = (HVX_Vector *)(qkv_b + (size_t)t * dim + c);
                HVX_Vector a3 = *vp;
                HVX_Vector s = Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vw0, a0), Q6_Vqf32_vmpy_VsfVsf(vw1, a1)),
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vw2, a2), Q6_Vqf32_vmpy_VsfVsf(vw3, a3))
                );
                *vp = hvx_silu_fast(Q6_Vsf_equals_Vqf32(s));
                a0 = a1; a1 = a2; a2 = a3;
                if (__builtin_expect(snap_base != NULL && t + 1u < batch, 0)) {
                    float *sh = snap_base + (size_t)t * snap_stride;
                    hvx_store_unaligned(sh + c, a0);
                    hvx_store_unaligned(sh + dim + c, a1);
                    hvx_store_unaligned(sh + 2u * dim + c, a2);
                }
            }
        } else {
            for (uint32_t t = 0; t < batch; t++) {
                float *fp = qkv_b + (size_t)t * dim + c;
                HVX_Vector a3 = hvx_load_unaligned(fp);
                HVX_Vector s = Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vw0, a0), Q6_Vqf32_vmpy_VsfVsf(vw1, a1)),
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vw2, a2), Q6_Vqf32_vmpy_VsfVsf(vw3, a3))
                );
                hvx_store_unaligned(fp, hvx_silu_fast(Q6_Vsf_equals_Vqf32(s)));
                a0 = a1; a1 = a2; a2 = a3;
                if (__builtin_expect(snap_base != NULL && t + 1u < batch, 0)) {
                    float *sh = snap_base + (size_t)t * snap_stride;
                    hvx_store_unaligned(sh + c, a0);
                    hvx_store_unaligned(sh + dim + c, a1);
                    hvx_store_unaligned(sh + 2u * dim + c, a2);
                }
            }
        }
        hvx_store_unaligned(h0 + c, a0);
        hvx_store_unaligned(h1 + c, a1);
        hvx_store_unaligned(h2 + c, a2);
    }
    for (; c < c1; c++) {
        const float *wc = w + (c << 2);
        float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
        float a0 = h0[c], a1 = h1[c], a2 = h2[c];
        for (uint32_t t = 0; t < batch; t++) {
            float a3 = qkv_b[(size_t)t * dim + c];
            float s = w0 * a0 + w1 * a1 + w2 * a2 + w3 * a3;
            qkv_b[(size_t)t * dim + c] = dsp_silu_fast(s);
            a0 = a1; a1 = a2; a2 = a3;
            if (__builtin_expect(snap_base != NULL && t + 1u < batch, 0)) {
                float *sh = snap_base + (size_t)t * snap_stride;
                sh[c] = a0;
                sh[dim + c] = a1;
                sh[2u * dim + c] = a2;
            }
        }
        h0[c] = a0; h1[c] = a1; h2[c] = a2;
    }
}

// 4-thread HVX batched Q8_G32 quantization into interleaved bank-staggered VTCM (xb_lohi_vtcm)!
// Packs 8 groups in registers via Q6_V_valign_VVR (zero stack arrays, zero scalar vextract!).
__attribute__((noinline))
static void run_quant_batch_slice(uint32_t tid) {
    const quant_job_t *qj = &g_ctx.quant_job;
    uint32_t cols = qj->cols;
    uint32_t batch = qj->batch;
    uint32_t n_groups = cols >> 5;
    uint32_t n_g8 = n_groups >> 3;
    uint32_t total = batch * n_g8;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (total + nt - 1u) / nt;
    uint32_t idx0 = tid * chunk;
    uint32_t idx1 = idx0 + chunk;
    if (idx1 > total) idx1 = total;

    uint32_t x_al = (((uintptr_t)qj->src0) & 127u) == 0u;
    uint32_t t = (n_g8 > 0u) ? (idx0 / n_g8) : 0u;
    uint32_t g8 = (n_g8 > 0u) ? (idx0 - t * n_g8) : 0u;
    for (uint32_t idx = idx0; idx < idx1; idx++) {
        uint32_t g_base = g8 << 3;
        const float *x_base = qj->src0 + (size_t)t * cols + (g_base << 5);
        HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
        if (x_al) {
            const HVX_Vector *xv = (const HVX_Vector *)x_base;
            for (uint32_t k = 0; k < 8u; k++) {
                uint32_t g = g_base + k;
                HVX_Vector vb = hvx_quant_group32_vec(xv[k], &g_xb_sc[t][g], NULL, &g_xb_sum[t][g]);
                acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
            }
        } else {
            for (uint32_t k = 0; k < 8u; k++) {
                uint32_t g = g_base + k;
                HVX_Vector vb = hvx_quant_group32_vec(hvx_load_unaligned(x_base + (k << 5)), &g_xb_sc[t][g], NULL, &g_xb_sum[t][g]);
                acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
            }
        }
        HVX_Vector *vout = (HVX_Vector *)(g_ctx.xb_lohi_vtcm + (size_t)t * XB_LOHI_STRIDE_BYTES) + (g8 << 1);
        vout[0] = acc_lo;
        vout[1] = acc_hi;
        if (++g8 == n_g8) { g8 = 0; t++; }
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

// 4-thread pure-HVX batched fused SwiGLU + Q8_G32 quantization into interleaved VTCM (zero stack bounce!)
__attribute__((noinline))
static void run_swiglu_quant_batch_slice(uint32_t tid) {
    const quant_job_t *qj = &g_ctx.quant_job;
    uint32_t cols = qj->cols;
    uint32_t batch = qj->batch;
    uint32_t n_groups = cols >> 5;
    uint32_t n_g8 = n_groups >> 3;
    uint32_t total = batch * n_g8;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (total + nt - 1u) / nt;
    uint32_t idx0 = tid * chunk;
    uint32_t idx1 = idx0 + chunk;
    if (idx1 > total) idx1 = total;

    uint32_t al = (((uintptr_t)qj->src0 | (uintptr_t)qj->src1) & 127u) == 0u;
    uint32_t t = (n_g8 > 0u) ? (idx0 / n_g8) : 0u;
    uint32_t g8 = (n_g8 > 0u) ? (idx0 - t * n_g8) : 0u;
    for (uint32_t idx = idx0; idx < idx1; idx++) {
        uint32_t g_base = g8 << 3;
        const float *gb_base = qj->src0 + (size_t)t * cols + (g_base << 5);
        const float *ub_base = qj->src1 + (size_t)t * cols + (g_base << 5);
        HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
        if (al) {
            const HVX_Vector *gv = (const HVX_Vector *)gb_base;
            const HVX_Vector *uv = (const HVX_Vector *)ub_base;
            for (uint32_t k = 0; k < 8u; k++) {
                uint32_t g = g_base + k;
                HVX_Vector va = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_silu_fast(gv[k]), uv[k]));
                HVX_Vector vb = hvx_quant_group32_vec(va, &g_xb_sc[t][g], NULL, &g_xb_sum[t][g]);
                acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
            }
        } else {
            for (uint32_t k = 0; k < 8u; k++) {
                uint32_t g = g_base + k;
                HVX_Vector vg = hvx_load_unaligned(gb_base + (k << 5));
                HVX_Vector vu = hvx_load_unaligned(ub_base + (k << 5));
                HVX_Vector va = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_silu_fast(vg), vu));
                HVX_Vector vb = hvx_quant_group32_vec(va, &g_xb_sc[t][g], NULL, &g_xb_sum[t][g]);
                acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
            }
        }
        HVX_Vector *vout = (HVX_Vector *)(g_ctx.xb_lohi_vtcm + (size_t)t * XB_LOHI_STRIDE_BYTES) + (g8 << 1);
        vout[0] = acc_lo;
        vout[1] = acc_hi;
        if (++g8 == n_g8) { g8 = 0; t++; }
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

// 4-thread pure-HVX batched fused GeGLU + Q8_G32 quantization into interleaved VTCM (zero stack bounce!)
__attribute__((noinline))
static void run_geglu_quant_batch_slice(uint32_t tid) {
    const quant_job_t *qj = &g_ctx.quant_job;
    uint32_t cols = qj->cols;
    uint32_t batch = qj->batch;
    uint32_t n_groups = cols >> 5;
    uint32_t n_g8 = n_groups >> 3;
    uint32_t total = batch * n_g8;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (total + nt - 1u) / nt;
    uint32_t idx0 = tid * chunk;
    uint32_t idx1 = idx0 + chunk;
    if (idx1 > total) idx1 = total;

    uint32_t al = (((uintptr_t)qj->src0 | (uintptr_t)qj->src1) & 127u) == 0u;
    uint32_t t = (n_g8 > 0u) ? (idx0 / n_g8) : 0u;
    uint32_t g8 = (n_g8 > 0u) ? (idx0 - t * n_g8) : 0u;
    for (uint32_t idx = idx0; idx < idx1; idx++) {
        uint32_t g_base = g8 << 3;
        const float *gb_base = qj->src0 + (size_t)t * cols + (g_base << 5);
        const float *ub_base = qj->src1 + (size_t)t * cols + (g_base << 5);
        HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
        if (al) {
            const HVX_Vector *gv = (const HVX_Vector *)gb_base;
            const HVX_Vector *uv = (const HVX_Vector *)ub_base;
            for (uint32_t k = 0; k < 8u; k++) {
                uint32_t g = g_base + k;
                HVX_Vector va = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_gelu_tanh(gv[k]), uv[k]));
                HVX_Vector vb = hvx_quant_group32_vec(va, &g_xb_sc[t][g], NULL, &g_xb_sum[t][g]);
                acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
            }
        } else {
            for (uint32_t k = 0; k < 8u; k++) {
                uint32_t g = g_base + k;
                HVX_Vector vg = hvx_load_unaligned(gb_base + (k << 5));
                HVX_Vector vu = hvx_load_unaligned(ub_base + (k << 5));
                HVX_Vector va = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_gelu_tanh(vg), vu));
                HVX_Vector vb = hvx_quant_group32_vec(va, &g_xb_sc[t][g], NULL, &g_xb_sum[t][g]);
                acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
            }
        }
        HVX_Vector *vout = (HVX_Vector *)(g_ctx.xb_lohi_vtcm + (size_t)t * XB_LOHI_STRIDE_BYTES) + (g8 << 1);
        vout[0] = acc_lo;
        vout[1] = acc_hi;
        if (++g8 == n_g8) { g8 = 0; t++; }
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

// 4-thread fused post_norm + residual + [layer_scalar] + next pre_norm + direct VTCM quant!
__attribute__((noinline))
static void run_norm_fuse_batch_slice(uint32_t tid) {
    const norm_fuse_job_t *nj = &g_ctx.norm_fuse_job;
    uint32_t batch = nj->batch;
    uint32_t cols = nj->cols;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (batch + nt - 1u) / nt;
    uint32_t t0 = tid * chunk;
    uint32_t t1 = t0 + chunk;
    if (t0 >= batch) return;
    if (t1 > batch) t1 = batch;

    uint32_t nv = cols >> 5;
    uint32_t n_g8 = nv >> 3;
    uint32_t pad_groups = (nv + 63u) & ~63u;
    float eps = nj->eps;
    float lsc = nj->layer_scalar;
    uint32_t do_lsc = (lsc != 1.0f);
    HVX_Vector v_lsc = hvx_splat_f32(lsc);
    uint32_t post_al = nj->post_nw && ((((uintptr_t)nj->post_nw) & 127u) == 0u);
    uint32_t pre_al  = nj->pre_nw  && ((((uintptr_t)nj->pre_nw)  & 127u) == 0u);

    for (uint32_t t = t0; t < t1; t++) {
        HVX_Vector *hv = (HVX_Vector *)(nj->h_b + (size_t)t * cols);

        // Step 1: Optional post-norm + residual add into h_b
        if (nj->add_src) {
            const HVX_Vector *av = (const HVX_Vector *)(nj->add_src + (size_t)t * cols);
            if (nj->post_nw) {
                HVX_Vector ss_v = Q6_V_vzero();
                for (uint32_t i = 0; i < nv; i++) {
                    HVX_Vector ai = av[i];
                    ss_v = Q6_Vqf32_vadd_Vqf32Vqf32(ss_v, Q6_Vqf32_vmpy_VsfVsf(ai, ai));
                }
                HVX_Vector v_inv = hvx_splat_f32(1.0f / dsp_sqrtf(hvx_reduce_qf32_scalar(ss_v) / (float)cols + eps));
                if (post_al) {
                    const HVX_Vector *pw = (const HVX_Vector *)nj->post_nw;
                    for (uint32_t i = 0; i < nv; i++) {
                        HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(av[i], v_inv));
                        HVX_Vector nrm = Q6_Vqf32_vmpy_VsfVsf(xi, pw[i]);
                        hv[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(nrm, hv[i]));
                    }
                } else {
                    for (uint32_t i = 0; i < nv; i++) {
                        HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(av[i], v_inv));
                        HVX_Vector wi = hvx_load_unaligned(nj->post_nw + (i << 5));
                        HVX_Vector nrm = Q6_Vqf32_vmpy_VsfVsf(xi, wi);
                        hv[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(nrm, hv[i]));
                    }
                }
            } else {
                for (uint32_t i = 0; i < nv; i++) {
                    hv[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(hv[i], av[i]));
                }
            }
        }

        // Step 2: Optional layer_scalar
        if (do_lsc) {
            for (uint32_t i = 0; i < nv; i++) {
                hv[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hv[i], v_lsc));
            }
        }

        // Step 3: Optional next pre-norm + optional FWHT + direct VTCM quant (zero norm_b round-trip unless norm_out != NULL!)
        // do_quant: 0=none, else QMASK_* bitmask (Q4=1, Q3=2, Q2_G32=4, Q2_G64=8)
        uint32_t qmask = nj->do_quant;
        uint32_t had_log2 = nj->had_log2;
        if (qmask == QMASK_Q4 && had_log2 == 0u) {
            HVX_Vector *vout = (HVX_Vector *)(g_ctx.xb_lohi_vtcm + (size_t)t * XB_LOHI_STRIDE_BYTES);
            if (nj->pre_nw) {
                HVX_Vector ss_v = Q6_V_vzero();
                for (uint32_t i = 0; i < nv; i++) {
                    HVX_Vector hi = hv[i];
                    ss_v = Q6_Vqf32_vadd_Vqf32Vqf32(ss_v, Q6_Vqf32_vmpy_VsfVsf(hi, hi));
                }
                HVX_Vector v_inv = hvx_splat_f32(1.0f / dsp_sqrtf(hvx_reduce_qf32_scalar(ss_v) / (float)cols + eps));
                HVX_Vector *nout = nj->norm_out ? (HVX_Vector *)(nj->norm_out + (size_t)t * cols) : NULL;
                if (pre_al) {
                    const HVX_Vector *pw = (const HVX_Vector *)nj->pre_nw;
                    for (uint32_t g8 = 0; g8 < n_g8; g8++) {
                        uint32_t g_base = g8 << 3;
                        HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
                        for (uint32_t k = 0; k < 8u; k++) {
                            uint32_t g = g_base + k;
                            HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hv[g], v_inv));
                            HVX_Vector yn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xi, pw[g]));
                            if (nout) nout[g] = yn;
                            HVX_Vector vb = hvx_quant_group32_vec(yn, &g_xb_sc[t][g], NULL, &g_xb_sum[t][g]);
                            acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                            acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                        }
                        vout[(g8 << 1) + 0u] = acc_lo;
                        vout[(g8 << 1) + 1u] = acc_hi;
                    }
                } else {
                    for (uint32_t g8 = 0; g8 < n_g8; g8++) {
                        uint32_t g_base = g8 << 3;
                        HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
                        for (uint32_t k = 0; k < 8u; k++) {
                            uint32_t g = g_base + k;
                            HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hv[g], v_inv));
                            HVX_Vector wi = hvx_load_unaligned(nj->pre_nw + (g << 5));
                            HVX_Vector yn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xi, wi));
                            if (nout) nout[g] = yn;
                            HVX_Vector vb = hvx_quant_group32_vec(yn, &g_xb_sc[t][g], NULL, &g_xb_sum[t][g]);
                            acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                            acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                        }
                        vout[(g8 << 1) + 0u] = acc_lo;
                        vout[(g8 << 1) + 1u] = acc_hi;
                    }
                }
            } else {
                for (uint32_t g8 = 0; g8 < n_g8; g8++) {
                    uint32_t g_base = g8 << 3;
                    HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
                    for (uint32_t k = 0; k < 8u; k++) {
                        uint32_t g = g_base + k;
                        HVX_Vector vb = hvx_quant_group32_vec(hv[g], &g_xb_sc[t][g], NULL, &g_xb_sum[t][g]);
                        acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                        acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                    }
                    vout[(g8 << 1) + 0u] = acc_lo;
                    vout[(g8 << 1) + 1u] = acc_hi;
                }
            }
            for (uint32_t pg = nv; pg < pad_groups; pg++) {
                g_xb_sc[t][pg] = 0;
                g_xb_sum[t][pg] = 0;
            }
        } else if (qmask != 0u) {
            uint32_t need_q4    = (qmask & QMASK_Q4) != 0u;
            uint32_t need_q4_st = (qmask & QMASK_Q4_STRIPE) != 0u;
            uint32_t need_q4a   = need_q4 || need_q4_st;
            uint32_t need_q3    = (qmask & QMASK_Q3) != 0u;
            uint32_t need_q3_st = (qmask & QMASK_Q3_STRIPE) != 0u;
            uint32_t need_q2g32 = (qmask & QMASK_Q2_G32) != 0u;
            uint32_t need_q3q2  = need_q3 || need_q2g32;
            uint32_t need_q3a   = need_q3q2 || need_q3_st;
            uint32_t need_q2g64 = (qmask & QMASK_Q2_G64) != 0u;
            uint32_t n_g16 = nv >> 4;
            HVX_Vector *vq4    = (HVX_Vector *)(g_ctx.xb_lohi_vtcm    + (size_t)t * XB_LOHI_STRIDE_BYTES);
            HVX_Vector *vq4_st = g_ctx.xb_lohi_st_vtcm ? (HVX_Vector *)(g_ctx.xb_lohi_st_vtcm + (size_t)t * XB_LOHI_STRIDE_BYTES) : NULL;
            HVX_Vector *vq3    = (HVX_Vector *)(g_ctx.xb_q3_vtcm      + (size_t)t * XB_Q3_STRIDE_BYTES);
            HVX_Vector *vq3_st = g_ctx.xb_q3_st_vtcm   ? (HVX_Vector *)(g_ctx.xb_q3_st_vtcm   + (size_t)t * XB_Q3_STRIDE_BYTES)   : NULL;
            HVX_Vector *vg64   = (HVX_Vector *)(g_ctx.xb_q2g64_vtcm   + (size_t)t * XB_Q2G64_STRIDE_BYTES);
            HVX_Vector v_zero = Q6_V_vzero();
            HVX_Vector v_inv = v_zero;
            HVX_Vector *nout = nj->norm_out ? (HVX_Vector *)(nj->norm_out + (size_t)t * cols) : NULL;
            if (nj->pre_nw) {
                HVX_Vector ss_v = v_zero;
                for (uint32_t i = 0; i < nv; i++) {
                    HVX_Vector hi = hv[i];
                    ss_v = Q6_Vqf32_vadd_Vqf32Vqf32(ss_v, Q6_Vqf32_vmpy_VsfVsf(hi, hi));
                }
                v_inv = hvx_splat_f32(1.0f / dsp_sqrtf(hvx_reduce_qf32_scalar(ss_v) / (float)cols + eps));
            }
            for (uint32_t g16 = 0; g16 < n_g16; g16++) {
                uint32_t g_base = g16 << 4;
                HVX_Vector acc_lo = v_zero, acc_hi = v_zero;
                HVX_Vector lo0_st = v_zero, hi0_st = v_zero, lo1_st = v_zero, hi1_st = v_zero;
                HVX_Vector q3_0 = v_zero, q3_1 = v_zero, q3_2 = v_zero, q3_3 = v_zero;
                HVX_Vector g64_0 = v_zero, g64_1 = v_zero, g64_2 = v_zero, g64_3 = v_zero;
                for (uint32_t q4 = 0; q4 < 16u; q4 += 4u) {
                    HVX_Vector v[4];
                    for (uint32_t j = 0; j < 4u; j++) {
                        uint32_t g = g_base + q4 + j;
                        HVX_Vector yn;
                        if (nj->pre_nw) {
                            HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hv[g], v_inv));
                            HVX_Vector wi = pre_al ? ((const HVX_Vector *)nj->pre_nw)[g] : hvx_load_unaligned(nj->pre_nw + (g << 5));
                            yn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xi, wi));
                            if (nout) nout[g] = yn; // save UNROTATED for F32 alpha/beta!
                        } else {
                            yn = hv[g];
                        }
                        v[j] = yn;
                    }
                    hvx_fwht_apply4(&v[0], &v[1], &v[2], &v[3], had_log2);
                    for (uint32_t j = 0; j < 4u; j++) {
                        uint32_t k = q4 + j;
                        uint32_t g = g_base + k;
                        if (qmask == QMASK_Q2_G64) {
                            if ((g & 1u) == 0u) {
                                HVX_Vector vb = hvx_quant_group32_q2_vec(v[j], &g_xb_q2g64_sc[t][g], &g_xb_q2g64_sum_even_x3[t][g >> 1]);
                                g64_0 = Q6_V_valign_VVR(vb, g64_0, 16);
                                g64_1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), g64_1, 16);
                            } else {
                                HVX_Vector vb = hvx_quant_group32_q2_vec(v[j], &g_xb_q2g64_sc[t][g], &g_xb_q2g64_sum_odd_x3[t][g >> 1]);
                                g64_2 = Q6_V_valign_VVR(vb, g64_2, 16);
                                g64_3 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), g64_3, 16);
                            }
                        } else if (qmask == QMASK_Q3 || qmask == QMASK_Q3_STRIPE) {
                            HVX_Vector vb = hvx_quant_group32_q3_vec(v[j], &g_xb_q3_sc[t][g], &g_xb_q3_sum_x7[t][g]);
                            q3_0 = Q6_V_valign_VVR(vb, q3_0, 8);
                            q3_1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 8), q3_1, 8);
                            q3_2 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), q3_2, 8);
                            q3_3 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 24), q3_3, 8);
                        } else {
                            float scale;
                            int32_t s;
                            HVX_Vector vb = hvx_quant_group32_core(v[j], &scale, &s);
                            uint16_t sc_half = (need_q3a || need_q2g64) ? f32_to_f16_bits(scale * 0.5f) : 0u;
                            if (need_q4a) {
                                g_xb_sc[t][g] = f32_to_f16_bits(scale);
                                g_xb_sum[t][g] = s << 3;
                                acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                                acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                                if (k == 7u) {
                                    if (need_q4) {
                                        uint32_t g8 = g16 << 1;
                                        vq4[(g8 << 1) + 0u] = acc_lo;
                                        vq4[(g8 << 1) + 1u] = acc_hi;
                                    }
                                    lo0_st = acc_lo; hi0_st = acc_hi;
                                    acc_lo = v_zero; acc_hi = v_zero;
                                } else if (k == 15u) {
                                    if (need_q4) {
                                        uint32_t g8 = (g16 << 1) + 1u;
                                        vq4[(g8 << 1) + 0u] = acc_lo;
                                        vq4[(g8 << 1) + 1u] = acc_hi;
                                    }
                                    lo1_st = acc_lo; hi1_st = acc_hi;
                                }
                            }
                            if (need_q3a) {
                                g_xb_q3_sc[t][g] = sc_half;
                                if (need_q3 || need_q3_st) g_xb_q3_sum_x7[t][g] = (s << 3) - s;
                                if (need_q2g32) g_xb_q2_sum_x3[t][g] = (s << 1) + s;
                                q3_0 = Q6_V_valign_VVR(vb, q3_0, 8);
                                q3_1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 8), q3_1, 8);
                                q3_2 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), q3_2, 8);
                                q3_3 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 24), q3_3, 8);
                            }
                            if (need_q2g64) {
                                g_xb_q2g64_sc[t][g] = sc_half;
                                if ((g & 1u) == 0u) {
                                    g_xb_q2g64_sum_even_x3[t][g >> 1] = (s << 1) + s;
                                    g64_0 = Q6_V_valign_VVR(vb, g64_0, 16);
                                    g64_1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), g64_1, 16);
                                } else {
                                    g_xb_q2g64_sum_odd_x3[t][g >> 1] = (s << 1) + s;
                                    g64_2 = Q6_V_valign_VVR(vb, g64_2, 16);
                                    g64_3 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), g64_3, 16);
                                }
                            }
                        }
                    }
                }
                if (need_q4_st && vq4_st) {
                    q4st_store_g16(vq4_st, g16, n_g16, lo0_st, hi0_st, lo1_st, hi1_st);
                }
                if (need_q3q2) {
                    vq3[(g16 << 2) + 0u] = q3_0;
                    vq3[(g16 << 2) + 1u] = q3_1;
                    vq3[(g16 << 2) + 2u] = q3_2;
                    vq3[(g16 << 2) + 3u] = q3_3;
                }
                if (need_q3_st && vq3_st) {
                    q3st_store_g16(vq3_st, g16, n_g16, q3_0, q3_1, q3_2, q3_3);
                }
                if (need_q2g64) {
                    vg64[(g16 << 2) + 0u] = g64_0;
                    vg64[(g16 << 2) + 1u] = g64_1;
                    vg64[(g16 << 2) + 2u] = g64_2;
                    vg64[(g16 << 2) + 3u] = g64_3;
                }
            }
            for (uint32_t pg = nv; pg < pad_groups; pg++) {
                if (need_q4a) { g_xb_sc[t][pg] = 0; g_xb_sum[t][pg] = 0; }
                if (need_q3a) {
                    g_xb_q3_sc[t][pg] = 0;
                    if (need_q3 || need_q3_st) g_xb_q3_sum_x7[t][pg] = 0;
                    if (need_q2g32) g_xb_q2_sum_x3[t][pg] = 0;
                }
                if (need_q2g64) { g_xb_q2g64_sc[t][pg] = 0; }
            }
            if (need_q2g64) {
                uint32_t n_w = nv >> 1;
                uint32_t pad_w = (n_w + 31u) & ~31u;
                for (uint32_t G = n_w; G < pad_w; G++) {
                    g_xb_q2g64_sum_even_x3[t][G] = 0;
                    g_xb_q2g64_sum_odd_x3[t][G] = 0;
                }
            }
        } else if (nj->norm_out != NULL) {
            // f32-only pre-norm output (qmask == 0, e.g. HMX Gemma 4 prefill up to B=128; never touches g_xb_*!)
            HVX_Vector *nout = (HVX_Vector *)(nj->norm_out + (size_t)t * cols);
            if (nj->pre_nw) {
                HVX_Vector ss_v = Q6_V_vzero();
                for (uint32_t i = 0; i < nv; i++) {
                    HVX_Vector hi = hv[i];
                    ss_v = Q6_Vqf32_vadd_Vqf32Vqf32(ss_v, Q6_Vqf32_vmpy_VsfVsf(hi, hi));
                }
                HVX_Vector v_inv = hvx_splat_f32(1.0f / dsp_sqrtf(hvx_reduce_qf32_scalar(ss_v) / (float)cols + eps));
                if (pre_al) {
                    const HVX_Vector *pw = (const HVX_Vector *)nj->pre_nw;
                    for (uint32_t i = 0; i < nv; i++) {
                        HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hv[i], v_inv));
                        nout[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xi, pw[i]));
                    }
                } else {
                    for (uint32_t i = 0; i < nv; i++) {
                        HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hv[i], v_inv));
                        HVX_Vector wi = hvx_load_unaligned(nj->pre_nw + (i << 5));
                        nout[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xi, wi));
                    }
                }
            } else {
                for (uint32_t i = 0; i < nv; i++) {
                    nout[i] = hv[i];
                }
            }
        }
    }
}

// 4-thread HVX f32 GeGLU in-place: gate_io[i] = gelu_tanh(gate_io[i]) * up_src[i] (for HMX down / PLE proj).
__attribute__((noinline))
static void run_geglu_f32_batch_slice(uint32_t tid) {
    const geglu_f32_job_t *gj = &g_ctx.geglu_f32_job;
    uint32_t total_v = gj->batch * (gj->cols >> 5);
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (total_v + nt - 1u) / nt;
    uint32_t v0 = tid * chunk;
    uint32_t v1 = v0 + chunk;
    if (v0 >= total_v) return;
    if (v1 > total_v) v1 = total_v;

    HVX_Vector *gv = (HVX_Vector *)gj->gate_io;
    if ((((uintptr_t)gj->up_src) & 127u) == 0u) {
        const HVX_Vector *uv = (const HVX_Vector *)gj->up_src;
        for (uint32_t v = v0; v < v1; v++) {
            gv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_gelu_tanh(gv[v]), uv[v]));
        }
    } else {
        const float *up = gj->up_src;
        for (uint32_t v = v0; v < v1; v++) {
            HVX_Vector vu = hvx_load_unaligned(up + ((size_t)v << 5));
            gv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_gelu_tanh(gv[v]), vu));
        }
    }
}

// 4-thread row-outer x4 F32 GEMM for Qwen3.5 prefill alpha + beta (32x less L2 weight traffic!)
__attribute__((noinline))
static void run_f32_gemm_ab_batch_slice(uint32_t tid) {
    const f32_gemm_ab_job_t *aj = &g_ctx.f32_ab_job;
    uint32_t n_vh = aj->n_vh;
    uint32_t total_rows = (aj->w_beta != NULL) ? (n_vh << 1) : n_vh; // [0..n_vh) = alpha, [n_vh..2*n_vh) = beta (optional)
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (total_rows + nt - 1u) / nt;
    uint32_t r0 = tid * chunk;
    uint32_t r1 = r0 + chunk;
    if (r0 >= total_rows) return;
    if (r1 > total_rows) r1 = total_rows;

    uint32_t hs = aj->hs;
    uint32_t n_vec = hs >> 5;
    uint32_t batch = aj->batch;
    uint32_t out_stride = aj->out_stride;
    HVX_Vector v_zero = Q6_V_vzero();

    for (uint32_t idx = r0; idx < r1; idx++) {
        uint32_t is_beta = (idx >= n_vh);
        uint32_t r = is_beta ? (idx - n_vh) : idx;
        const float *w_row = (is_beta ? aj->w_beta : aj->w_alpha) + (size_t)r * hs;
        float *dst = is_beta ? aj->beta_out : aj->alpha_out;
        uint32_t w_al = (((uintptr_t)w_row) & 127u) == 0u;

        uint32_t t0 = 0;
        for (; t0 + 2u <= batch; t0 += 4u) {
            uint32_t rem = batch - t0;
            uint32_t i1 = t0 + 1u;
            uint32_t i2 = (rem >= 3u) ? (t0 + 2u) : t0;
            uint32_t i3 = (rem >= 4u) ? (t0 + 3u) : t0;
            const HVX_Vector *x0 = (const HVX_Vector *)(aj->x_b + (size_t)t0 * hs);
            const HVX_Vector *x1 = (const HVX_Vector *)(aj->x_b + (size_t)i1 * hs);
            const HVX_Vector *x2 = (const HVX_Vector *)(aj->x_b + (size_t)i2 * hs);
            const HVX_Vector *x3 = (const HVX_Vector *)(aj->x_b + (size_t)i3 * hs);
            HVX_Vector a0 = v_zero, a1 = v_zero, a2 = v_zero, a3 = v_zero;
            if (w_al) {
                const HVX_Vector *mv = (const HVX_Vector *)w_row;
                for (uint32_t v = 0; v < n_vec; v++) {
                    HVX_Vector wv = mv[v];
                    a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(wv, x0[v]));
                    a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(wv, x1[v]));
                    a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_VsfVsf(wv, x2[v]));
                    a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_VsfVsf(wv, x3[v]));
                }
            } else {
                for (uint32_t v = 0; v < n_vec; v++) {
                    HVX_Vector wv = hvx_load_unaligned(w_row + (v << 5));
                    a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(wv, x0[v]));
                    a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(wv, x1[v]));
                    a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_VsfVsf(wv, x2[v]));
                    a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_VsfVsf(wv, x3[v]));
                }
            }
            hvx_reduce4_qf32_store_rem(a0, a1, a2, a3, dst, out_stride, t0, r, rem);
        }
        if (t0 < batch) {
            uint32_t t = t0;
            const HVX_Vector *xt = (const HVX_Vector *)(aj->x_b + (size_t)t * hs);
            HVX_Vector a = v_zero;
            if (w_al) {
                const HVX_Vector *mv = (const HVX_Vector *)w_row;
                for (uint32_t v = 0; v < n_vec; v++) {
                    a = Q6_Vqf32_vadd_Vqf32Vqf32(a, Q6_Vqf32_vmpy_VsfVsf(mv[v], xt[v]));
                }
            } else {
                for (uint32_t v = 0; v < n_vec; v++) {
                    a = Q6_Vqf32_vadd_Vqf32Vqf32(a, Q6_Vqf32_vmpy_VsfVsf(hvx_load_unaligned(w_row + (v << 5)), xt[v]));
                }
            }
            dst[(size_t)t * out_stride + r] = hvx_reduce_qf32_scalar(a);
        }
    }
}

// 4-thread HVX Q/K/V head RMSNorm + vectorized RoPE + direct KV write for prefill!
__attribute__((noinline))
static void run_qkv_norm_rope_batch_slice(uint32_t tid) {
    const qkv_norm_rope_job_t *rj = &g_ctx.qkv_rope_job;
    uint32_t batch = rj->batch;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (batch + nt - 1u) / nt;
    uint32_t t0 = tid * chunk;
    uint32_t t1 = t0 + chunk;
    if (t0 >= batch) return;
    if (t1 > batch) t1 = batch;

    uint32_t n_heads = rj->n_heads;
    uint32_t n_kv = rj->n_kv;
    uint32_t hd = rj->hd;
    uint32_t rot = rj->rotary_dim;
    uint32_t q_dim = n_heads * hd;
    uint32_t kv_dim = n_kv * hd;
    uint32_t kv_stride = rj->kv_stride;
    uint32_t kv_cap = rj->kv_capacity;
    uint32_t is_sliding = rj->is_sliding;
    float eps = rj->eps;

    uint32_t slot = rj->pos0 + t0;
    if (is_sliding && kv_cap > 0u) {
        if ((kv_cap & (kv_cap - 1u)) == 0u) slot &= (kv_cap - 1u);
        else { while (slot >= kv_cap) slot -= kv_cap; }
    }

    if (rj->mode == 0u) {
        // Gemma 4: Q in-place norm+RoPE, K norm+RoPE directly to kv_k_base, V norm directly to kv_v_base
        for (uint32_t t = t0; t < t1; t++) {
            const float *cos_t = rj->cos_base + (size_t)t * rj->rope_stride;
            const float *sin_t = rj->sin_base + (size_t)t * rj->rope_stride;
            float *qt = rj->q_src + (size_t)t * q_dim;
            for (uint32_t head = 0; head < n_heads; head++) {
                float *qh = qt + (size_t)head * hd;
                dsp_rmsnorm(qh, rj->q_nw, hd, eps, qh);
                hvx_rope_head(qh, rot, cos_t, sin_t);
            }
            if (rj->k_src) {
                float *kt = rj->k_src + (size_t)t * kv_dim;
                float *vt = rj->v_src + (size_t)t * kv_dim;
                if (rj->kv_fmt == KV_FMT_Q8) {
                    size_t sc_off = kv_q8_scale_offset(n_kv, kv_cap, hd);
                    uint32_t n_grp = hd >> 5;
                    int8_t   *kv_k_q  = (int8_t *)rj->kv_k_base;
                    uint16_t *kv_k_sc = (uint16_t *)((uint8_t *)rj->kv_k_base + sc_off);
                    int8_t   *kv_v_q  = (int8_t *)rj->kv_v_base;
                    uint16_t *kv_v_sc = (uint16_t *)((uint8_t *)rj->kv_v_base + sc_off);
                    for (uint32_t head = 0; head < n_kv; head++) {
                        size_t hs_idx = (size_t)head * kv_cap + slot;
                        float *kh = kt + (size_t)head * hd;
                        dsp_rmsnorm(kh, rj->k_nw, hd, eps, kh);
                        hvx_rope_head(kh, rot, cos_t, sin_t);
                        hvx_store_f32_as_kv_q8(kh, kv_k_q + hs_idx * hd, kv_k_sc + hs_idx * n_grp, hd);
                        float *vh = vt + (size_t)head * hd;
                        dsp_rmsnorm(vh, NULL, hd, eps, vh);
                        hvx_store_f32_as_kv_q8(vh, kv_v_q + hs_idx * hd, kv_v_sc + hs_idx * n_grp, hd);
                    }
                } else if (rj->kv_fmt == KV_FMT_F16) {
                    uint16_t *kv_k_hf = (uint16_t *)rj->kv_k_base;
                    uint16_t *kv_v_hf = (uint16_t *)rj->kv_v_base;
                    for (uint32_t head = 0; head < n_kv; head++) {
                        float *kh = kt + (size_t)head * hd;
                        dsp_rmsnorm(kh, rj->k_nw, hd, eps, kh);
                        hvx_rope_head(kh, rot, cos_t, sin_t);
                        hvx_store_f32_as_vhf(kh, kv_k_hf + ((size_t)head * kv_cap + slot) * hd, hd);
                        float *vh = vt + (size_t)head * hd;
                        dsp_rmsnorm(vh, NULL, hd, eps, vh);
                        hvx_store_f32_as_vhf(vh, kv_v_hf + ((size_t)head * kv_cap + slot) * hd, hd);
                    }
                } else {
                    float *k_dst = (float *)rj->kv_k_base + (size_t)slot * kv_stride;
                    float *v_dst = (float *)rj->kv_v_base + (size_t)slot * kv_stride;
                    for (uint32_t head = 0; head < n_kv; head++) {
                        float *kd = k_dst + (size_t)head * hd;
                        dsp_rmsnorm(kt + (size_t)head * hd, rj->k_nw, hd, eps, kd);
                        hvx_rope_head(kd, rot, cos_t, sin_t);
                        dsp_rmsnorm(vt + (size_t)head * hd, NULL, hd, eps, v_dst + (size_t)head * hd);
                    }
                }
            }
            slot++;
            if (is_sliding && slot == kv_cap) slot = 0u;
        }
    } else {
        // Qwen3.5 / GqaDense: optional packed [Q, Gate] split, optional Q/K RMSNorm, RoPE, KV write.
        uint32_t hd_v = hd >> 5;
        uint32_t kv_v = kv_dim >> 5;
        uint32_t gated = (rj->gate_dst != NULL) ? 1u : 0u;
        for (uint32_t t = t0; t < t1; t++) {
            const float *cos_t = rj->cos_base + (size_t)t * 128u;
            const float *sin_t = cos_t + 64u;
            float *qt = rj->q_dst + (size_t)t * q_dim;
            if (gated) {
                const float *qg = rj->q_src + (size_t)t * (q_dim * 2u);
                float *gt = rj->gate_dst + (size_t)t * q_dim;
                for (uint32_t head = 0; head < n_heads; head++) {
                    const float *q_s = qg + (size_t)head * (hd * 2u);
                    const HVX_Vector *g_sv = (const HVX_Vector *)(q_s + hd);
                    HVX_Vector *g_dv = (HVX_Vector *)(gt + (size_t)head * hd);
                    for (uint32_t v = 0; v < hd_v; v++) g_dv[v] = g_sv[v];
                    float *qd = qt + (size_t)head * hd;
                    if (rj->q_nw) {
                        dsp_rmsnorm(q_s, rj->q_nw, hd, eps, qd);
                    } else {
                        const HVX_Vector *q_sv = (const HVX_Vector *)q_s;
                        HVX_Vector *q_dv = (HVX_Vector *)qd;
                        for (uint32_t v = 0; v < hd_v; v++) q_dv[v] = q_sv[v];
                    }
                    hvx_rope_head(qd, rot, cos_t, sin_t);
                }
            } else {
                for (uint32_t head = 0; head < n_heads; head++) {
                    float *qd = qt + (size_t)head * hd;
                    if (rj->q_nw) dsp_rmsnorm(qd, rj->q_nw, hd, eps, qd);
                    hvx_rope_head(qd, rot, cos_t, sin_t);
                }
            }
            float *kt = rj->k_src + (size_t)t * kv_dim;
            float *vt = rj->v_src + (size_t)t * kv_dim;
            if (rj->kv_k_base == NULL) {
                // Deferred ring-buffer write (sliding window wrap hazard): norm + RoPE K in place!
                for (uint32_t head = 0; head < n_kv; head++) {
                    float *kh = kt + (size_t)head * hd;
                    if (rj->k_nw) dsp_rmsnorm(kh, rj->k_nw, hd, eps, kh);
                    hvx_rope_head(kh, rot, cos_t, sin_t);
                }
            } else if (rj->kv_fmt == KV_FMT_Q8) {
                size_t sc_off = kv_q8_scale_offset(n_kv, kv_cap, hd);
                uint32_t n_grp = hd >> 5;
                int8_t   *kv_k_q  = (int8_t *)rj->kv_k_base;
                uint16_t *kv_k_sc = (uint16_t *)((uint8_t *)rj->kv_k_base + sc_off);
                int8_t   *kv_v_q  = (int8_t *)rj->kv_v_base;
                uint16_t *kv_v_sc = (uint16_t *)((uint8_t *)rj->kv_v_base + sc_off);
                for (uint32_t head = 0; head < n_kv; head++) {
                    size_t hs_idx = (size_t)head * kv_cap + slot;
                    float *kh = kt + (size_t)head * hd;
                    if (rj->k_nw) dsp_rmsnorm(kh, rj->k_nw, hd, eps, kh);
                    hvx_rope_head(kh, rot, cos_t, sin_t);
                    hvx_store_f32_as_kv_q8(kh, kv_k_q + hs_idx * hd, kv_k_sc + hs_idx * n_grp, hd);
                    hvx_store_f32_as_kv_q8(vt + (size_t)head * hd, kv_v_q + hs_idx * hd, kv_v_sc + hs_idx * n_grp, hd);
                }
            } else if (rj->kv_fmt == KV_FMT_F16) {
                uint16_t *kv_k_hf = (uint16_t *)rj->kv_k_base;
                uint16_t *kv_v_hf = (uint16_t *)rj->kv_v_base;
                for (uint32_t head = 0; head < n_kv; head++) {
                    float *kh = kt + (size_t)head * hd;
                    if (rj->k_nw) dsp_rmsnorm(kh, rj->k_nw, hd, eps, kh);
                    hvx_rope_head(kh, rot, cos_t, sin_t);
                    hvx_store_f32_as_vhf(kh, kv_k_hf + ((size_t)head * kv_cap + slot) * hd, hd);
                    hvx_store_f32_as_vhf(vt + (size_t)head * hd, kv_v_hf + ((size_t)head * kv_cap + slot) * hd, hd);
                }
            } else {
                float *k_dst = (float *)rj->kv_k_base + (size_t)slot * kv_stride;
                float *v_dst = (float *)rj->kv_v_base + (size_t)slot * kv_stride;
                for (uint32_t head = 0; head < n_kv; head++) {
                    float *kd = k_dst + (size_t)head * hd;
                    if (rj->k_nw) {
                        dsp_rmsnorm(kt + (size_t)head * hd, rj->k_nw, hd, eps, kd);
                    } else {
                        __builtin_memcpy(kd, kt + (size_t)head * hd, (size_t)hd * sizeof(float));
                    }
                    hvx_rope_head(kd, rot, cos_t, sin_t);
                }
                if ((((uintptr_t)v_dst | (uintptr_t)vt) & 127u) == 0u && (kv_dim & 31u) == 0u) {
                    HVX_Vector *vd = (HVX_Vector *)v_dst;
                    const HVX_Vector *vs = (const HVX_Vector *)vt;
                    for (uint32_t v = 0; v < kv_v; v++) vd[v] = vs[v];
                } else {
                    __builtin_memcpy(v_dst, vt, (size_t)kv_dim * sizeof(float));
                }
            }
            slot++;
            if (is_sliding && slot == kv_cap) slot = 0u;
        }
    }
}

// 4-thread decode fused [post_norm + res + lsc] OR [pre_norm] + direct Q8_G32 quant (ZERO extra barriers!)
__attribute__((noinline))
static void run_norm_res_quant_slice(uint32_t tid) {
    const norm_res_quant_job_t *nj = &g_ctx.norm_rq_job;
    uint32_t cols = nj->cols;
    uint32_t n_groups = cols >> 5;
    uint32_t nt = g_ctx.n_threads;

    // Unified Q3 / Q2_G32 / Q2_G64 / multi-format / FWHT fast path (cols % 512 == 0)
    uint32_t qmask = nj->quant_mode;
    uint32_t had_log2 = nj->had_log2;
    if (qmask != QMASK_Q4 || had_log2 != 0u) {
        uint32_t need_q4    = (qmask & QMASK_Q4) != 0u;
        uint32_t need_q4_st = (qmask & QMASK_Q4_STRIPE) != 0u;
        uint32_t need_q4a   = need_q4 || need_q4_st;
        uint32_t need_q3    = (qmask & QMASK_Q3) != 0u;
        uint32_t need_q3_st = (qmask & QMASK_Q3_STRIPE) != 0u;
        uint32_t need_q2g32 = (qmask & QMASK_Q2_G32) != 0u;
        uint32_t need_q3q2  = need_q3 || need_q2g32;
        uint32_t need_q3a   = need_q3q2 || need_q3_st;
        uint32_t need_q2g64 = (qmask & QMASK_Q2_G64) != 0u;
        uint32_t n_g16 = n_groups >> 4;
        uint32_t q0, q1;
        if (nt == 4u) {
            q0 = (tid * n_g16) >> 2;
            q1 = ((tid + 1u) * n_g16) >> 2;
        } else {
            uint32_t chunk = (n_g16 + nt - 1u) / nt;
            q0 = tid * chunk;
            q1 = q0 + chunk;
            if (q1 > n_g16) q1 = n_g16;
        }
        HVX_Vector *hv = (HVX_Vector *)nj->h;
        HVX_Vector *vlo_dst = (HVX_Vector *)g_ctx.x_lo;
        HVX_Vector *vhi_dst = (HVX_Vector *)g_ctx.x_hi;
        HVX_Vector *vq4_st  = g_ctx.xb_lohi_st_vtcm ? (HVX_Vector *)g_ctx.xb_lohi_st_vtcm : NULL;
        HVX_Vector *vq3_0 = (HVX_Vector *)g_ctx.x_q3[0];
        HVX_Vector *vq3_1 = (HVX_Vector *)g_ctx.x_q3[1];
        HVX_Vector *vq3_2 = (HVX_Vector *)g_ctx.x_q3[2];
        HVX_Vector *vq3_3 = (HVX_Vector *)g_ctx.x_q3[3];
        HVX_Vector *vq3_st = g_ctx.xb_q3_st_vtcm ? (HVX_Vector *)g_ctx.xb_q3_st_vtcm : NULL;
        HVX_Vector *vg64_0 = (HVX_Vector *)g_ctx.x_q2g64[0];
        HVX_Vector *vg64_1 = (HVX_Vector *)g_ctx.x_q2g64[1];
        HVX_Vector *vg64_2 = (HVX_Vector *)g_ctx.x_q2g64[2];
        HVX_Vector *vg64_3 = (HVX_Vector *)g_ctx.x_q2g64[3];
        HVX_Vector v_zero = Q6_V_vzero();
        HVX_Vector *nout = nj->norm_out ? (HVX_Vector *)nj->norm_out : NULL;
        HVX_Vector v_inv = nj->pre_nw ? hvx_splat_f32(nj->inv_pre) : hvx_splat_f32(nj->inv_post);
        uint32_t pre_al  = nj->pre_nw  && ((((uintptr_t)nj->pre_nw)  & 127u) == 0u);
        uint32_t post_al = nj->post_nw && ((((uintptr_t)nj->post_nw) & 127u) == 0u);
        const HVX_Vector *av = nj->add_src ? (const HVX_Vector *)nj->add_src : NULL;
        float lsc = nj->layer_scalar;
        uint32_t do_lsc = (lsc != 1.0f);
        HVX_Vector v_lsc = hvx_splat_f32(lsc);

        for (uint32_t g16 = q0; g16 < q1; g16++) {
            uint32_t g_base = g16 << 4;
            HVX_Vector acc_lo = v_zero, acc_hi = v_zero;
            HVX_Vector lo0_st = v_zero, hi0_st = v_zero, lo1_st = v_zero, hi1_st = v_zero;
            HVX_Vector q3_0 = v_zero, q3_1 = v_zero, q3_2 = v_zero, q3_3 = v_zero;
            HVX_Vector g64_0 = v_zero, g64_1 = v_zero, g64_2 = v_zero, g64_3 = v_zero;
            for (uint32_t q4 = 0; q4 < 16u; q4 += 4u) {
                HVX_Vector v[4];
                for (uint32_t j = 0; j < 4u; j++) {
                    uint32_t g = g_base + q4 + j;
                    HVX_Vector yn;
                    if (nj->pre_nw) {
                        HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hv[g], v_inv));
                        HVX_Vector wi = pre_al ? ((const HVX_Vector *)nj->pre_nw)[g] : hvx_load_unaligned(nj->pre_nw + (g << 5));
                        yn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xi, wi));
                        if (nout) nout[g] = yn; // save UNROTATED for F32 alpha/beta!
                    } else if (av && nj->post_nw) {
                        HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(av[g], v_inv));
                        HVX_Vector wi = post_al ? ((const HVX_Vector *)nj->post_nw)[g] : hvx_load_unaligned(nj->post_nw + (g << 5));
                        HVX_Vector nrm = Q6_Vqf32_vmpy_VsfVsf(xi, wi);
                        yn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(nrm, hv[g]));
                        if (do_lsc) yn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(yn, v_lsc));
                        hv[g] = yn;
                    } else {
                        yn = hv[g];
                        if (av) yn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(yn, av[g]));
                        if (do_lsc) yn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(yn, v_lsc));
                        if (av || do_lsc) hv[g] = yn;
                    }
                    v[j] = yn;
                }
                hvx_fwht_apply4(&v[0], &v[1], &v[2], &v[3], had_log2);
                for (uint32_t j = 0; j < 4u; j++) {
                    uint32_t k = q4 + j;
                    uint32_t g = g_base + k;
                    if (qmask == QMASK_Q2_G64) {
                        if ((g & 1u) == 0u) {
                            HVX_Vector vb = hvx_quant_group32_q2_vec(v[j], &g_ctx.x_q2g64_sc_hf[g], &g_ctx.x_q2g64_sum_even_x3[g >> 1]);
                            g64_0 = Q6_V_valign_VVR(vb, g64_0, 16);
                            g64_1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), g64_1, 16);
                        } else {
                            HVX_Vector vb = hvx_quant_group32_q2_vec(v[j], &g_ctx.x_q2g64_sc_hf[g], &g_ctx.x_q2g64_sum_odd_x3[g >> 1]);
                            g64_2 = Q6_V_valign_VVR(vb, g64_2, 16);
                            g64_3 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), g64_3, 16);
                        }
                    } else if (qmask == QMASK_Q3) {
                        HVX_Vector vb = hvx_quant_group32_q3_vec(v[j], &g_ctx.x_q3_sc_hf[g], &g_ctx.x_q3_sum_x7[g]);
                        q3_0 = Q6_V_valign_VVR(vb, q3_0, 8);
                        q3_1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 8), q3_1, 8);
                        q3_2 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), q3_2, 8);
                        q3_3 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 24), q3_3, 8);
                    } else if (qmask == QMASK_Q3_STRIPE) {
                        HVX_Vector vb = hvx_quant_group32_q3_vec(v[j], &g_xb_q3_sc[0][g], &g_xb_q3_sum_x7[0][g]);
                        q3_0 = Q6_V_valign_VVR(vb, q3_0, 8);
                        q3_1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 8), q3_1, 8);
                        q3_2 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), q3_2, 8);
                        q3_3 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 24), q3_3, 8);
                    } else {
                        float scale;
                        int32_t s;
                        HVX_Vector vb = hvx_quant_group32_core(v[j], &scale, &s);
                        uint16_t sc_hf   = need_q4a ? f32_to_f16_bits(scale) : 0u;
                        uint16_t sc_half = (need_q3a || need_q2g64) ? f32_to_f16_bits(scale * 0.5f) : 0u;
                        if (need_q4a) {
                            if (need_q4) {
                                g_ctx.x_sc_f32[g] = scale;
                                g_ctx.x_sc_hf[g] = sc_hf;
                                g_ctx.x_sum_x8[g] = s << 3;
                            }
                            if (need_q4_st) {
                                g_xb_sc[0][g] = sc_hf;
                                g_xb_sum[0][g] = s << 3;
                            }
                            acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                            acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                            if (k == 7u) {
                                if (need_q4) {
                                    uint32_t g8 = g16 << 1;
                                    vlo_dst[g8] = acc_lo;
                                    vhi_dst[g8] = acc_hi;
                                }
                                lo0_st = acc_lo; hi0_st = acc_hi;
                                acc_lo = v_zero; acc_hi = v_zero;
                            } else if (k == 15u) {
                                if (need_q4) {
                                    uint32_t g8 = (g16 << 1) + 1u;
                                    vlo_dst[g8] = acc_lo;
                                    vhi_dst[g8] = acc_hi;
                                }
                                lo1_st = acc_lo; hi1_st = acc_hi;
                            }
                        }
                        if (need_q3a) {
                            if (need_q3q2) {
                                g_ctx.x_q3_sc_hf[g] = sc_half;
                                if (need_q3) g_ctx.x_q3_sum_x7[g] = (s << 3) - s;
                                if (need_q2g32) g_ctx.x_q2_sum_x3[g] = (s << 1) + s;
                            }
                            if (need_q3_st) {
                                g_xb_q3_sc[0][g] = sc_half;
                                g_xb_q3_sum_x7[0][g] = (s << 3) - s;
                            }
                            q3_0 = Q6_V_valign_VVR(vb, q3_0, 8);
                            q3_1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 8), q3_1, 8);
                            q3_2 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), q3_2, 8);
                            q3_3 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 24), q3_3, 8);
                        }
                        if (need_q2g64) {
                            g_ctx.x_q2g64_sc_hf[g] = sc_half;
                            if ((g & 1u) == 0u) {
                                g_ctx.x_q2g64_sum_even_x3[g >> 1] = (s << 1) + s;
                                g64_0 = Q6_V_valign_VVR(vb, g64_0, 16);
                                g64_1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), g64_1, 16);
                            } else {
                                g_ctx.x_q2g64_sum_odd_x3[g >> 1] = (s << 1) + s;
                                g64_2 = Q6_V_valign_VVR(vb, g64_2, 16);
                                g64_3 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), g64_3, 16);
                            }
                        }
                    }
                }
            }
            if (need_q4_st && vq4_st) {
                q4st_store_g16(vq4_st, g16, n_g16, lo0_st, hi0_st, lo1_st, hi1_st);
            }
            if (need_q3q2) {
                vq3_0[g16] = q3_0; vq3_1[g16] = q3_1; vq3_2[g16] = q3_2; vq3_3[g16] = q3_3;
            }
            if (need_q3_st && vq3_st) {
                q3st_store_g16(vq3_st, g16, n_g16, q3_0, q3_1, q3_2, q3_3);
            }
            if (need_q2g64) {
                vg64_0[g16] = g64_0; vg64_1[g16] = g64_1; vg64_2[g16] = g64_2; vg64_3[g16] = g64_3;
            }
        }
        if (tid == 0) {
            uint32_t pad_end = (n_groups + 63u) & ~63u;
            for (uint32_t g = n_groups; g < pad_end; g++) {
                if (need_q4) { g_ctx.x_sc_f32[g] = 0.0f; g_ctx.x_sc_hf[g] = 0; g_ctx.x_sum_x8[g] = 0; }
                if (need_q4_st) { g_xb_sc[0][g] = 0; g_xb_sum[0][g] = 0; }
                if (need_q3q2) {
                    g_ctx.x_q3_sc_hf[g] = 0;
                    if (need_q3) g_ctx.x_q3_sum_x7[g] = 0;
                    if (need_q2g32) g_ctx.x_q2_sum_x3[g] = 0;
                }
                if (need_q3_st) { g_xb_q3_sc[0][g] = 0; g_xb_q3_sum_x7[0][g] = 0; }
                if (need_q2g64) { g_ctx.x_q2g64_sc_hf[g] = 0; }
            }
            if (need_q2g64) {
                uint32_t n_w = n_groups >> 1;
                uint32_t pad_w = (n_w + 31u) & ~31u;
                for (uint32_t G = n_w; G < pad_w; G++) {
                    g_ctx.x_q2g64_sum_even_x3[G] = 0;
                    g_ctx.x_q2g64_sum_odd_x3[G] = 0;
                }
            }
        }
        return;
    }

    uint32_t n_g8 = n_groups >> 3;
    uint32_t b0, b1;
    if (nt == 4u) {
        b0 = (tid * n_g8) >> 2;
        b1 = ((tid + 1u) * n_g8) >> 2;
    } else {
        uint32_t chunk = (n_g8 + nt - 1u) / nt;
        b0 = tid * chunk;
        b1 = b0 + chunk;
        if (b1 > n_g8) b1 = n_g8;
    }

    HVX_Vector *hv = (HVX_Vector *)nj->h;
    HVX_Vector *vlo_dst = (HVX_Vector *)g_ctx.x_lo;
    HVX_Vector *vhi_dst = (HVX_Vector *)g_ctx.x_hi;

    if (nj->pre_nw) {
        HVX_Vector v_inv = hvx_splat_f32(nj->inv_pre);
        HVX_Vector *nout = nj->norm_out ? (HVX_Vector *)nj->norm_out : NULL;
        uint32_t w_al = (((uintptr_t)nj->pre_nw) & 127u) == 0u;
        if (w_al) {
            const HVX_Vector *pw = (const HVX_Vector *)nj->pre_nw;
            for (uint32_t g8 = b0; g8 < b1; g8++) {
                uint32_t g_base = g8 << 3;
                HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
                for (uint32_t k = 0; k < 8u; k++) {
                    uint32_t g = g_base + k;
                    HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hv[g], v_inv));
                    HVX_Vector yn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xi, pw[g]));
                    if (nout) nout[g] = yn;
                    HVX_Vector vb = hvx_quant_group32_vec(
                        yn, &g_ctx.x_sc_hf[g], &g_ctx.x_sc_f32[g], &g_ctx.x_sum_x8[g]
                    );
                    acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                    acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                }
                vlo_dst[g8] = acc_lo;
                vhi_dst[g8] = acc_hi;
            }
        } else {
            for (uint32_t g8 = b0; g8 < b1; g8++) {
                uint32_t g_base = g8 << 3;
                HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
                for (uint32_t k = 0; k < 8u; k++) {
                    uint32_t g = g_base + k;
                    HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hv[g], v_inv));
                    HVX_Vector wi = hvx_load_unaligned(nj->pre_nw + (g << 5));
                    HVX_Vector yn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xi, wi));
                    if (nout) nout[g] = yn;
                    HVX_Vector vb = hvx_quant_group32_vec(
                        yn, &g_ctx.x_sc_hf[g], &g_ctx.x_sc_f32[g], &g_ctx.x_sum_x8[g]
                    );
                    acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                    acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                }
                vlo_dst[g8] = acc_lo;
                vhi_dst[g8] = acc_hi;
            }
        }
    } else if (nj->add_src && nj->post_nw) {
        const HVX_Vector *av = (const HVX_Vector *)nj->add_src;
        HVX_Vector v_inv = hvx_splat_f32(nj->inv_post);
        float lsc = nj->layer_scalar;
        uint32_t do_lsc = (lsc != 1.0f);
        HVX_Vector v_lsc = hvx_splat_f32(lsc);
        uint32_t w_al = (((uintptr_t)nj->post_nw) & 127u) == 0u;
        if (w_al) {
            const HVX_Vector *pw = (const HVX_Vector *)nj->post_nw;
            for (uint32_t g8 = b0; g8 < b1; g8++) {
                uint32_t g_base = g8 << 3;
                HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
                for (uint32_t k = 0; k < 8u; k++) {
                    uint32_t g = g_base + k;
                    HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(av[g], v_inv));
                    HVX_Vector nrm = Q6_Vqf32_vmpy_VsfVsf(xi, pw[g]);
                    HVX_Vector hn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(nrm, hv[g]));
                    if (do_lsc) hn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hn, v_lsc));
                    hv[g] = hn;
                    HVX_Vector vb = hvx_quant_group32_vec(
                        hn, &g_ctx.x_sc_hf[g], &g_ctx.x_sc_f32[g], &g_ctx.x_sum_x8[g]
                    );
                    acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                    acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                }
                vlo_dst[g8] = acc_lo;
                vhi_dst[g8] = acc_hi;
            }
        } else {
            for (uint32_t g8 = b0; g8 < b1; g8++) {
                uint32_t g_base = g8 << 3;
                HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
                for (uint32_t k = 0; k < 8u; k++) {
                    uint32_t g = g_base + k;
                    HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(av[g], v_inv));
                    HVX_Vector wi = hvx_load_unaligned(nj->post_nw + (g << 5));
                    HVX_Vector nrm = Q6_Vqf32_vmpy_VsfVsf(xi, wi);
                    HVX_Vector hn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(nrm, hv[g]));
                    if (do_lsc) hn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hn, v_lsc));
                    hv[g] = hn;
                    HVX_Vector vb = hvx_quant_group32_vec(
                        hn, &g_ctx.x_sc_hf[g], &g_ctx.x_sc_f32[g], &g_ctx.x_sum_x8[g]
                    );
                    acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                    acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                }
                vlo_dst[g8] = acc_lo;
                vhi_dst[g8] = acc_hi;
            }
        }
    } else {
        const HVX_Vector *av = nj->add_src ? (const HVX_Vector *)nj->add_src : NULL;
        float lsc = nj->layer_scalar;
        uint32_t do_lsc = (lsc != 1.0f);
        HVX_Vector v_lsc = hvx_splat_f32(lsc);
        for (uint32_t g8 = b0; g8 < b1; g8++) {
            uint32_t g_base = g8 << 3;
            HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
            for (uint32_t k = 0; k < 8u; k++) {
                uint32_t g = g_base + k;
                HVX_Vector hn = hv[g];
                if (av) hn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(hn, av[g]));
                if (do_lsc) hn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hn, v_lsc));
                if (av || do_lsc) hv[g] = hn;
                HVX_Vector vb = hvx_quant_group32_vec(
                    hn, &g_ctx.x_sc_hf[g], &g_ctx.x_sc_f32[g], &g_ctx.x_sum_x8[g]
                );
                acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
            }
            vlo_dst[g8] = acc_lo;
            vhi_dst[g8] = acc_hi;
        }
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

// 4-thread 2-row interleaved HVX F32 GEMV with l2fetch (Qwen4 router_f32 & beta_alpha, Qwen3.5 decode alpha/beta)
__attribute__((noinline))
static void run_f32_gemv_slice(uint32_t tid) {
    const f32_gemv_job_t *fj = &g_ctx.f32_gemv_job;
    uint32_t rows = fj->rows;
    uint32_t cols = fj->cols;
    uint32_t total = fj->mat1 ? (rows << 1) : rows;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (total + nt - 1u) / nt;
    uint32_t idx0 = tid * chunk;
    uint32_t idx1 = idx0 + chunk;
    if (idx0 >= total) return;
    if (idx1 > total) idx1 = total;

    uint32_t n_vec = cols >> 5;
    uint32_t row_bytes = cols << 2;
    const HVX_Vector *xv = (const HVX_Vector *)fj->x;
    HVX_Vector v_zero = Q6_V_vzero();

    // Split into contiguous slices of mat0 (and mat1 if present) for 2-row interleaving + l2fetch
    for (uint32_t m = 0; m < 2u; m++) {
        uint32_t seg_lo = m * rows;
        uint32_t seg_hi = seg_lo + rows;
        uint32_t lo = idx0 > seg_lo ? idx0 : seg_lo;
        uint32_t hi = idx1 < seg_hi ? idx1 : seg_hi;
        if (lo >= hi) continue;
        const float *mat = (m == 0u) ? fj->mat0 : fj->mat1;
        float *out = (m == 0u) ? fj->out0 : fj->out1;
        uint32_t r0 = lo - seg_lo;
        uint32_t r1 = hi - seg_lo;
        uint32_t m_al = (((uintptr_t)mat) & 127u) == 0u && (cols & 31u) == 0u;

        uint32_t warm = (r1 - r0) < 4u ? (r1 - r0) : 4u;
        l2fetch_1d(mat + (size_t)r0 * cols, warm * row_bytes);

        uint32_t r = r0;
        for (; r + 2u <= r1; r += 2u) {
            if (((r - r0) & 3u) == 0u && r + 4u < r1) {
                uint32_t pf = (r1 - (r + 4u)) < 4u ? (r1 - (r + 4u)) : 4u;
                l2fetch_1d(mat + (size_t)(r + 4u) * cols, pf * row_bytes);
            }
            const float *p0 = mat + (size_t)r * cols;
            const float *p1 = p0 + cols;
            HVX_Vector a0 = v_zero, a1 = v_zero;
            if (m_al) {
                const HVX_Vector *mv0 = (const HVX_Vector *)p0;
                const HVX_Vector *mv1 = (const HVX_Vector *)p1;
                for (uint32_t v = 0; v < n_vec; v++) {
                    HVX_Vector xi = xv[v];
                    a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(mv0[v], xi));
                    a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(mv1[v], xi));
                }
            } else {
                for (uint32_t v = 0; v < n_vec; v++) {
                    HVX_Vector xi = xv[v];
                    a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(hvx_load_unaligned(p0 + (v << 5)), xi));
                    a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(hvx_load_unaligned(p1 + (v << 5)), xi));
                }
            }
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_V_vror_VR(a0, 64));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_V_vror_VR(a1, 64));
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_V_vror_VR(a0, 32));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_V_vror_VR(a1, 32));
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_V_vror_VR(a0, 16));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_V_vror_VR(a1, 16));
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_V_vror_VR(a0, 8));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_V_vror_VR(a1, 8));
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_V_vror_VR(a0, 4));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_V_vror_VR(a1, 4));
            union { int32_t i; float f; } o0, o1;
            o0.i = Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(a0), 0);
            o1.i = Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(a1), 0);
            out[r + 0u] = o0.f;
            out[r + 1u] = o1.f;
        }
        for (; r < r1; r++) {
            const float *p0 = mat + (size_t)r * cols;
            HVX_Vector a0 = v_zero;
            if (m_al) {
                const HVX_Vector *mv0 = (const HVX_Vector *)p0;
                for (uint32_t v = 0; v < n_vec; v++) {
                    a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(mv0[v], xv[v]));
                }
            } else {
                for (uint32_t v = 0; v < n_vec; v++) {
                    a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(hvx_load_unaligned(p0 + (v << 5)), xv[v]));
                }
            }
            out[r] = hvx_reduce_qf32_scalar(a0);
        }
    }
}

// `n` F32 rows from aligned memory: same operations per row as `run_f32_gemv_slice`, so the same bits.
static void f32_gemv_rows_aligned(const float *mat, const HVX_Vector *xv, float *out, uint32_t n, uint32_t cols) {
    uint32_t n_vec = cols >> 5;
    for (uint32_t r = 0; r < n; r += 2u) {
        const HVX_Vector *mv0 = (const HVX_Vector *)(mat + (size_t)r * cols);
        const HVX_Vector *mv1 = (r + 1u < n) ? mv0 + n_vec : mv0;
        HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero();
        for (uint32_t v = 0; v < n_vec; v++) {
            HVX_Vector xi = xv[v];
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(mv0[v], xi));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(mv1[v], xi));
        }
        out[r] = hvx_reduce_qf32_scalar(a0);
        if (r + 1u < n) out[r + 1u] = hvx_reduce_qf32_scalar(a1);
    }
}

// F32 GEMV for large matrices (the 2 MB 35B router): rows stream to VTCM by User DMA while the
// previous block is computed. `dispatch_f32_gemv` only selects it for one aligned matrix.
__attribute__((noinline))
static void run_f32_gemv_udma_slice(uint32_t tid) {
    const f32_gemv_job_t *fj = &g_ctx.f32_gemv_job;
    uint32_t cols = fj->cols;
    uint32_t row_bytes = cols << 2;
    uint32_t chunk = (fj->rows + g_ctx.n_threads - 1u) / g_ctx.n_threads;
    uint32_t r = tid * chunk;
    if (r >= fj->rows) return;
    uint32_t r1 = (r + chunk < fj->rows) ? r + chunk : fj->rows;
    uint32_t tile = (UDMA_SLOT_BYTES / row_bytes) & ~1u;
    const HVX_Vector *xv = (const HVX_Vector *)fj->x;

    uint8_t *slot = g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES;
    udma_desc_slot_t *desc = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR;
    uint32_t ctrl = udma_mode_ctrl_flags(g_udma_default_mode);
    uint32_t cur = 0u;
    uint32_t take = (r1 - r < tile) ? r1 - r : tile;
    udma_build_1d(&desc[0].d1, NULL, fj->mat0 + (size_t)r * cols, slot, take * row_bytes, ctrl);
    udma_desc_publish(&desc[0].d1);
    udma_start(&desc[0].d1);
    while (r < r1) {
        uint32_t st = 0u;
        if (udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &st) != UDMA_OK) {
            __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
            f32_gemv_rows_aligned(fj->mat0 + (size_t)r * cols, xv, fj->out0 + r, r1 - r, cols);
            return;
        }
        uint32_t next = r + take;
        uint32_t take_next = (r1 - next < tile) ? r1 - next : tile;
        uint32_t other = cur ^ 1u;
        if (take_next > 0u) {
            udma_desc_1d_t *d = &desc[other * 4u].d1;
            udma_build_1d(d, NULL, fj->mat0 + (size_t)next * cols, slot + other * UDMA_SLOT_BYTES, take_next * row_bytes, ctrl);
            udma_desc_publish(d);
            udma_start(d);
        }
        f32_gemv_rows_aligned((const float *)(slot + cur * UDMA_SLOT_BYTES), xv, fj->out0 + r, take, cols);
        r = next;
        take = take_next;
        cur = other;
    }
}

// One Hyper-Connection stream per thread: RMS norm, then quantize the part of the result this thread
// just wrote. `dsp_hc_mix` only selects it when the quantizer's split matches the streams.
__attribute__((noinline))
static void run_hc_norm_quant_slice(uint32_t tid) {
    const hc_norm_quant_job_t *j = &g_ctx.hc_nq_job;
    size_t off = (size_t)tid * j->hs;
    dsp_rmsnorm(j->h_streams + off, j->weight + off, j->hs, j->eps, j->out + off);
    run_quant_slice(tid);
}

// Throwaway loads, multiplies and stores; the results are never used. See hvx_enter().
static HVX_Vector g_hvx_settle_buf[MAX_WORKERS][16];
static void run_hvx_settle_slice(uint32_t tid) {
    volatile HVX_Vector *b = g_hvx_settle_buf[tid];
    HVX_Vector one = hvx_splat_f32(1.0f);
    for (uint32_t i = 0; i < 512u; i++) {
        HVX_Vector v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(b[i & 15u], one));
        b[i & 15u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v, one));
    }
}

// 4-thread pure-HVX Hyper-Connection sigmoid mix (eliminates 655,360 scalar expf@plt/tok on Qwen4!)
__attribute__((noinline))
static void run_hc_sigmoid_mix_slice(uint32_t tid) {
    const hc_sigmoid_mix_job_t *hj = &g_ctx.hc_mix_job;
    uint32_t hs = hj->hs;
    uint32_t hc = hj->hc;
    uint32_t nv = hs >> 5;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (nv + nt - 1u) / nt;
    uint32_t v0 = tid * chunk;
    uint32_t v1 = v0 + chunk;
    if (v0 >= nv) return;
    if (v1 > nv) v1 = nv;

    HVX_Vector v_inv_hc = hvx_splat_f32(hj->inv_hc);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector *mv = (HVX_Vector *)hj->mixed_out;

    for (uint32_t v = v0; v < v1; v++) {
        HVX_Vector acc = v_zero;
        for (uint32_t s = 0; s < hc; s++) {
            const HVX_Vector *up_s = (const HVX_Vector *)(hj->up_buf + (size_t)s * hs);
            const HVX_Vector *hn_s = (const HVX_Vector *)(hj->hc_norm_buf + (size_t)s * hs);
            HVX_Vector sg = hvx_sigmoid_fast(up_s[v]);
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(sg, hn_s[v]));
        }
        mv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(acc), v_inv_hc));
    }
}

// 4-thread batched pure-HVX Hyper-Connection sigmoid mix across `batch` tokens in ONE dispatch!
__attribute__((noinline))
static void run_hc_sigmoid_mix_batch_slice(uint32_t tid) {
    const hc_sigmoid_mix_job_t *hj = &g_ctx.hc_mix_job;
    uint32_t hs = hj->hs;
    uint32_t hc = hj->hc;
    uint32_t hc_hs = hc * hs;
    uint32_t batch = hj->batch;
    uint32_t nv = hs >> 5;
    uint32_t total = batch * nv;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (total + nt - 1u) / nt;
    uint32_t idx0 = tid * chunk;
    uint32_t idx1 = idx0 + chunk;
    if (idx0 >= total) return;
    if (idx1 > total) idx1 = total;

    HVX_Vector v_inv_hc = hvx_splat_f32(hj->inv_hc);
    HVX_Vector v_zero = Q6_V_vzero();
    uint32_t t = idx0 / nv;
    uint32_t v = idx0 - t * nv;

    for (uint32_t idx = idx0; idx < idx1; idx++) {
        const float *up_t = hj->up_buf + (size_t)t * hc_hs;
        const float *hn_t = hj->hc_norm_buf + (size_t)t * hc_hs;
        HVX_Vector *mv = (HVX_Vector *)(hj->mixed_out + (size_t)t * hs);
        HVX_Vector acc = v_zero;
        for (uint32_t s = 0; s < hc; s++) {
            const HVX_Vector *up_s = (const HVX_Vector *)(up_t + (size_t)s * hs);
            const HVX_Vector *hn_s = (const HVX_Vector *)(hn_t + (size_t)s * hs);
            HVX_Vector sg = hvx_sigmoid_fast(up_s[v]);
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(sg, hn_s[v]));
        }
        mv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(acc), v_inv_hc));
        if (++v == nv) { v = 0u; t++; }
    }
}

// Deal-Then-Add helper: pairs even/odd 32-bit words of [lo, hi] and adds them (zero vror!)
static __attribute__((always_inline)) inline HVX_Vector hvx_deal_add_w(HVX_Vector hi, HVX_Vector lo) {
    HVX_VectorPair p = Q6_W_vdeal_VVR(hi, lo, -4);
    return Q6_Vw_vadd_VwVw(Q6_V_lo_W(p), Q6_V_hi_W(p));
}

// Raw Q4_G32 8-group dot product (NO vror!): 4 words per group summed via Deal-Then-Add in hvx_pack32_dots_raw.
static __attribute__((always_inline)) inline HVX_Vector hvx_q4_dot8_unpacked_raw(
    HVX_Vector v_lo, HVX_Vector v_hi, HVX_Vector x_lo, HVX_Vector x_hi
) {
    return Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(v_lo, x_lo), v_hi, x_hi);
}

// Unpack 128B Q4_G32 vector using Q6_Vub_vlsr_VubR(packed, 4) (eliminates 1 vand + v_4 register!)
static __attribute__((always_inline)) inline HVX_Vector hvx_q4_dot8_raw(
    HVX_Vector packed, HVX_Vector x_lo, HVX_Vector x_hi, HVX_Vector v_0f
) {
    HVX_Vector v_lo = Q6_V_vand_VV(packed, v_0f);
    HVX_Vector v_hi = Q6_Vub_vlsr_VubR(packed, 4);
    return hvx_q4_dot8_unpacked_raw(v_lo, v_hi, x_lo, x_hi);
}

// Deal-Then-Add: pack & sum 4 raw dot vectors (4 words/group each) into ONE 32-lane int32 vector (ZERO vror!)
static __attribute__((always_inline)) inline HVX_Vector hvx_pack32_dots_raw(
    HVX_Vector d0, HVX_Vector d1, HVX_Vector d2, HVX_Vector d3
) {
    HVX_Vector s0 = hvx_deal_add_w(d1, d0);
    HVX_Vector s1 = hvx_deal_add_w(d3, d2);
    return hvx_deal_add_w(s1, s0);
}

// Transposed 11-op 2-row QF32 horizontal reduction + store
// Uses vdeal(-64) + vror(32,16,8,4) -> exact bit-identical reduction tree to hvx_reduce_qf32_scalar!
static __attribute__((always_inline)) inline void hvx_reduce2_qf32_store(
    HVX_Vector a0, HVX_Vector a1, float *out0, float *out1
) {
    HVX_VectorPair p = Q6_W_vdeal_VVR(a1, a0, -64);
    HVX_Vector s = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 32));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 16));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 8));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 4));
    HVX_Vector sf = Q6_Vsf_equals_Vqf32(s);
    union { int32_t i; float f; } o0, o1;
    o0.i = Q6_R_vextract_VR(sf, 0);
    o1.i = Q6_R_vextract_VR(sf, 64);
    *out0 = o0.f;
    *out1 = o1.f;
}

#include "q4_g32_hvx.inc"
#include "q4_stripe_hvx.inc"
#include "q8_g32_hvx.inc"

// 128B-aligned per-thread scratchpad for striped Q4_G32 kernels (keeps worker stacks < 4 KB).
static q4st_thr_scratch_t g_q4st_scratch[4] __attribute__((aligned(128)));

// Pure-HVX 4-thread GQA Attention (each thread runs n_heads/4 heads using pure HVX QF32!)
// Shared pure-HVX single-head GQA attention core:
// - Zero umodsi3@plt (incremental slot)
// - Hoisted q0..q7 / o0..o7 (hd=256) and q0..q15 / o0..o15 (hd=512) in HVX registers
// - 2D l2fetch_2d ahead of K and V loops
// - Vectorized 32-lane hvx_expf_fast softmax + hvx_sigmoid_fast output gate
static __attribute__((always_inline)) inline void hvx_attn_single_head(
    const float *qh_f,
    const float *kv_k_base,
    const float *kv_v_base,
    const float *gh_f,
    float *oh_f,
    float *scores,
    float attn_scale,
    uint32_t kvh,
    uint32_t hd,
    uint32_t kv_stride,
    uint32_t kv_cap,
    uint32_t is_sliding,
    uint32_t start_pos,
    uint32_t seq_len
) {
    HVX_Vector v_zero = Q6_V_vzero();
    uint32_t slot0 = start_pos;
    if (is_sliding && kv_cap > 0u) {
        if ((kv_cap & (kv_cap - 1u)) == 0u) slot0 &= (kv_cap - 1u);
        else { while (slot0 >= kv_cap) slot0 -= kv_cap; }
    }
    uint32_t width_b = hd << 2;
    uint32_t stride_b = kv_stride << 2;
    size_t kvh_off = (size_t)kvh * hd;
    const HVX_Vector *qh_v = (const HVX_Vector *)qh_f;
    HVX_Vector *oh_v = (HVX_Vector *)oh_f;

    // 1. Q * K^T with hoisted Q registers + 2D l2fetch_2d
    float max_s = -1e30f;
    uint32_t slot = slot0;
    if (seq_len > 0u) {
        uint32_t w0 = seq_len < 8u ? seq_len : 8u;
        if (is_sliding && slot0 + w0 > kv_cap) w0 = kv_cap - slot0;
        l2fetch_2d(kv_k_base + (size_t)slot0 * kv_stride + kvh_off, width_b, stride_b, w0);
    }

    if (hd == 256u) {
        HVX_Vector q0 = qh_v[0], q1 = qh_v[1], q2 = qh_v[2], q3 = qh_v[3];
        HVX_Vector q4 = qh_v[4], q5 = qh_v[5], q6 = qh_v[6], q7 = qh_v[7];
        for (uint32_t t = 0; t < seq_len; t++) {
            if ((t & 7u) == 0u && t + 8u < seq_len) {
                uint32_t pf_slot = slot + 8u;
                if (is_sliding && pf_slot >= kv_cap) pf_slot -= kv_cap;
                uint32_t pf_h = (seq_len - (t + 8u)) < 8u ? (seq_len - (t + 8u)) : 8u;
                if (is_sliding && pf_slot + pf_h > kv_cap) pf_h = kv_cap - pf_slot;
                l2fetch_2d(kv_k_base + (size_t)pf_slot * kv_stride + kvh_off, width_b, stride_b, pf_h);
            }
            const HVX_Vector *kh_v = (const HVX_Vector *)(kv_k_base + (size_t)slot * kv_stride + kvh_off);
            HVX_Vector a0 = Q6_Vqf32_vmpy_VsfVsf(q0, kh_v[0]);
            HVX_Vector a1 = Q6_Vqf32_vmpy_VsfVsf(q1, kh_v[1]);
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(q2, kh_v[2]));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(q3, kh_v[3]));
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(q4, kh_v[4]));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(q5, kh_v[5]));
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(q6, kh_v[6]));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(q7, kh_v[7]));
            float dot = hvx_reduce_qf32_scalar(Q6_Vqf32_vadd_Vqf32Vqf32(a0, a1)) * attn_scale;
            scores[t] = dot;
            if (dot > max_s) max_s = dot;
            if (++slot == kv_cap && is_sliding) slot = 0u;
        }
    } else if (hd == 512u) {
        HVX_Vector q0  = qh_v[0],  q1  = qh_v[1],  q2  = qh_v[2],  q3  = qh_v[3];
        HVX_Vector q4  = qh_v[4],  q5  = qh_v[5],  q6  = qh_v[6],  q7  = qh_v[7];
        HVX_Vector q8  = qh_v[8],  q9  = qh_v[9],  q10 = qh_v[10], q11 = qh_v[11];
        HVX_Vector q12 = qh_v[12], q13 = qh_v[13], q14 = qh_v[14], q15 = qh_v[15];
        for (uint32_t t = 0; t < seq_len; t++) {
            if ((t & 7u) == 0u && t + 8u < seq_len) {
                uint32_t pf_slot = slot + 8u;
                if (is_sliding && pf_slot >= kv_cap) pf_slot -= kv_cap;
                uint32_t pf_h = (seq_len - (t + 8u)) < 8u ? (seq_len - (t + 8u)) : 8u;
                if (is_sliding && pf_slot + pf_h > kv_cap) pf_h = kv_cap - pf_slot;
                l2fetch_2d(kv_k_base + (size_t)pf_slot * kv_stride + kvh_off, width_b, stride_b, pf_h);
            }
            const HVX_Vector *kh_v = (const HVX_Vector *)(kv_k_base + (size_t)slot * kv_stride + kvh_off);
            HVX_Vector a0 = Q6_Vqf32_vmpy_VsfVsf(q0, kh_v[0]);
            HVX_Vector a1 = Q6_Vqf32_vmpy_VsfVsf(q1, kh_v[1]);
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(q2,  kh_v[2]));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(q3,  kh_v[3]));
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(q4,  kh_v[4]));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(q5,  kh_v[5]));
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(q6,  kh_v[6]));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(q7,  kh_v[7]));
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(q8,  kh_v[8]));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(q9,  kh_v[9]));
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(q10, kh_v[10]));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(q11, kh_v[11]));
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(q12, kh_v[12]));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(q13, kh_v[13]));
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(q14, kh_v[14]));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(q15, kh_v[15]));
            float dot = hvx_reduce_qf32_scalar(Q6_Vqf32_vadd_Vqf32Vqf32(a0, a1)) * attn_scale;
            scores[t] = dot;
            if (dot > max_s) max_s = dot;
            if (++slot == kv_cap && is_sliding) slot = 0u;
        }
    } else {
        uint32_t n_vec = hd >> 5;
        for (uint32_t t = 0; t < seq_len; t++) {
            const HVX_Vector *kh_v = (const HVX_Vector *)(kv_k_base + (size_t)slot * kv_stride + kvh_off);
            HVX_Vector acc = v_zero;
            for (uint32_t v = 0; v < n_vec; v++) {
                acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(qh_v[v], kh_v[v]));
            }
            float dot = hvx_reduce_qf32_scalar(acc) * attn_scale;
            scores[t] = dot;
            if (dot > max_s) max_s = dot;
            if (++slot == kv_cap && is_sliding) slot = 0u;
        }
    }

    // 2. Vectorized Softmax via 32-lane hvx_expf_fast
    HVX_Vector v_max = hvx_splat_f32(max_s);
    HVX_Vector v_sum = v_zero;
    uint32_t t = 0u;
    for (; t + 32u <= seq_len; t += 32u) {
        HVX_Vector *sp = (HVX_Vector *)(scores + t);
        HVX_Vector diff = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(*sp, v_max));
        HVX_Vector ev = hvx_expf_fast(diff);
        *sp = ev;
        v_sum = Q6_Vqf32_vadd_Vqf32Vsf(v_sum, ev);
    }
    float sum_exp = hvx_reduce_qf32_scalar(v_sum);
    for (; t < seq_len; t++) {
        float e = dsp_expf_fast(scores[t] - max_s);
        scores[t] = e;
        sum_exp += e;
    }
    float inv_sum = 1.0f / sum_exp;
    HVX_Vector v_inv_sum = hvx_splat_f32(inv_sum);
    t = 0u;
    for (; t + 32u <= seq_len; t += 32u) {
        HVX_Vector *sp = (HVX_Vector *)(scores + t);
        *sp = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(*sp, v_inv_sum));
    }
    for (; t < seq_len; t++) scores[t] *= inv_sum;

    // 3. P * V with hoisted O accumulators + 2D l2fetch_2d + HVX sigmoid gate
    slot = slot0;
    if (seq_len > 0u) {
        uint32_t w0 = seq_len < 8u ? seq_len : 8u;
        if (is_sliding && slot0 + w0 > kv_cap) w0 = kv_cap - slot0;
        l2fetch_2d(kv_v_base + (size_t)slot0 * kv_stride + kvh_off, width_b, stride_b, w0);
    }

    if (hd == 256u) {
        HVX_Vector o0 = v_zero, o1 = v_zero, o2 = v_zero, o3 = v_zero;
        HVX_Vector o4 = v_zero, o5 = v_zero, o6 = v_zero, o7 = v_zero;
        for (uint32_t s = 0; s < seq_len; s++) {
            if ((s & 7u) == 0u && s + 8u < seq_len) {
                uint32_t pf_slot = slot + 8u;
                if (is_sliding && pf_slot >= kv_cap) pf_slot -= kv_cap;
                uint32_t pf_h = (seq_len - (s + 8u)) < 8u ? (seq_len - (s + 8u)) : 8u;
                if (is_sliding && pf_slot + pf_h > kv_cap) pf_h = kv_cap - pf_slot;
                l2fetch_2d(kv_v_base + (size_t)pf_slot * kv_stride + kvh_off, width_b, stride_b, pf_h);
            }
            HVX_Vector vw = hvx_splat_f32(scores[s]);
            const HVX_Vector *vh_v = (const HVX_Vector *)(kv_v_base + (size_t)slot * kv_stride + kvh_off);
            o0 = Q6_Vqf32_vadd_Vqf32Vqf32(o0, Q6_Vqf32_vmpy_VsfVsf(vw, vh_v[0]));
            o1 = Q6_Vqf32_vadd_Vqf32Vqf32(o1, Q6_Vqf32_vmpy_VsfVsf(vw, vh_v[1]));
            o2 = Q6_Vqf32_vadd_Vqf32Vqf32(o2, Q6_Vqf32_vmpy_VsfVsf(vw, vh_v[2]));
            o3 = Q6_Vqf32_vadd_Vqf32Vqf32(o3, Q6_Vqf32_vmpy_VsfVsf(vw, vh_v[3]));
            o4 = Q6_Vqf32_vadd_Vqf32Vqf32(o4, Q6_Vqf32_vmpy_VsfVsf(vw, vh_v[4]));
            o5 = Q6_Vqf32_vadd_Vqf32Vqf32(o5, Q6_Vqf32_vmpy_VsfVsf(vw, vh_v[5]));
            o6 = Q6_Vqf32_vadd_Vqf32Vqf32(o6, Q6_Vqf32_vmpy_VsfVsf(vw, vh_v[6]));
            o7 = Q6_Vqf32_vadd_Vqf32Vqf32(o7, Q6_Vqf32_vmpy_VsfVsf(vw, vh_v[7]));
            if (++slot == kv_cap && is_sliding) slot = 0u;
        }
        o0 = Q6_Vsf_equals_Vqf32(o0); o1 = Q6_Vsf_equals_Vqf32(o1);
        o2 = Q6_Vsf_equals_Vqf32(o2); o3 = Q6_Vsf_equals_Vqf32(o3);
        o4 = Q6_Vsf_equals_Vqf32(o4); o5 = Q6_Vsf_equals_Vqf32(o5);
        o6 = Q6_Vsf_equals_Vqf32(o6); o7 = Q6_Vsf_equals_Vqf32(o7);
        if (gh_f) {
            const HVX_Vector *gh_v = (const HVX_Vector *)gh_f;
            o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(o0, hvx_sigmoid_fast(gh_v[0])));
            o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(o1, hvx_sigmoid_fast(gh_v[1])));
            o2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(o2, hvx_sigmoid_fast(gh_v[2])));
            o3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(o3, hvx_sigmoid_fast(gh_v[3])));
            o4 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(o4, hvx_sigmoid_fast(gh_v[4])));
            o5 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(o5, hvx_sigmoid_fast(gh_v[5])));
            o6 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(o6, hvx_sigmoid_fast(gh_v[6])));
            o7 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(o7, hvx_sigmoid_fast(gh_v[7])));
        }
        oh_v[0] = o0; oh_v[1] = o1; oh_v[2] = o2; oh_v[3] = o3;
        oh_v[4] = o4; oh_v[5] = o5; oh_v[6] = o6; oh_v[7] = o7;
    } else if (hd == 512u) {
        HVX_Vector o0  = v_zero, o1  = v_zero, o2  = v_zero, o3  = v_zero;
        HVX_Vector o4  = v_zero, o5  = v_zero, o6  = v_zero, o7  = v_zero;
        HVX_Vector o8  = v_zero, o9  = v_zero, o10 = v_zero, o11 = v_zero;
        HVX_Vector o12 = v_zero, o13 = v_zero, o14 = v_zero, o15 = v_zero;
        for (uint32_t s = 0; s < seq_len; s++) {
            if ((s & 7u) == 0u && s + 8u < seq_len) {
                uint32_t pf_slot = slot + 8u;
                if (is_sliding && pf_slot >= kv_cap) pf_slot -= kv_cap;
                uint32_t pf_h = (seq_len - (s + 8u)) < 8u ? (seq_len - (s + 8u)) : 8u;
                if (is_sliding && pf_slot + pf_h > kv_cap) pf_h = kv_cap - pf_slot;
                l2fetch_2d(kv_v_base + (size_t)pf_slot * kv_stride + kvh_off, width_b, stride_b, pf_h);
            }
            HVX_Vector vw = hvx_splat_f32(scores[s]);
            const HVX_Vector *vh_v = (const HVX_Vector *)(kv_v_base + (size_t)slot * kv_stride + kvh_off);
            o0  = Q6_Vqf32_vadd_Vqf32Vqf32(o0,  Q6_Vqf32_vmpy_VsfVsf(vw, vh_v[0]));
            o1  = Q6_Vqf32_vadd_Vqf32Vqf32(o1,  Q6_Vqf32_vmpy_VsfVsf(vw, vh_v[1]));
            o2  = Q6_Vqf32_vadd_Vqf32Vqf32(o2,  Q6_Vqf32_vmpy_VsfVsf(vw, vh_v[2]));
            o3  = Q6_Vqf32_vadd_Vqf32Vqf32(o3,  Q6_Vqf32_vmpy_VsfVsf(vw, vh_v[3]));
            o4  = Q6_Vqf32_vadd_Vqf32Vqf32(o4,  Q6_Vqf32_vmpy_VsfVsf(vw, vh_v[4]));
            o5  = Q6_Vqf32_vadd_Vqf32Vqf32(o5,  Q6_Vqf32_vmpy_VsfVsf(vw, vh_v[5]));
            o6  = Q6_Vqf32_vadd_Vqf32Vqf32(o6,  Q6_Vqf32_vmpy_VsfVsf(vw, vh_v[6]));
            o7  = Q6_Vqf32_vadd_Vqf32Vqf32(o7,  Q6_Vqf32_vmpy_VsfVsf(vw, vh_v[7]));
            o8  = Q6_Vqf32_vadd_Vqf32Vqf32(o8,  Q6_Vqf32_vmpy_VsfVsf(vw, vh_v[8]));
            o9  = Q6_Vqf32_vadd_Vqf32Vqf32(o9,  Q6_Vqf32_vmpy_VsfVsf(vw, vh_v[9]));
            o10 = Q6_Vqf32_vadd_Vqf32Vqf32(o10, Q6_Vqf32_vmpy_VsfVsf(vw, vh_v[10]));
            o11 = Q6_Vqf32_vadd_Vqf32Vqf32(o11, Q6_Vqf32_vmpy_VsfVsf(vw, vh_v[11]));
            o12 = Q6_Vqf32_vadd_Vqf32Vqf32(o12, Q6_Vqf32_vmpy_VsfVsf(vw, vh_v[12]));
            o13 = Q6_Vqf32_vadd_Vqf32Vqf32(o13, Q6_Vqf32_vmpy_VsfVsf(vw, vh_v[13]));
            o14 = Q6_Vqf32_vadd_Vqf32Vqf32(o14, Q6_Vqf32_vmpy_VsfVsf(vw, vh_v[14]));
            o15 = Q6_Vqf32_vadd_Vqf32Vqf32(o15, Q6_Vqf32_vmpy_VsfVsf(vw, vh_v[15]));
            if (++slot == kv_cap && is_sliding) slot = 0u;
        }
        oh_v[0]  = Q6_Vsf_equals_Vqf32(o0);  oh_v[1]  = Q6_Vsf_equals_Vqf32(o1);
        oh_v[2]  = Q6_Vsf_equals_Vqf32(o2);  oh_v[3]  = Q6_Vsf_equals_Vqf32(o3);
        oh_v[4]  = Q6_Vsf_equals_Vqf32(o4);  oh_v[5]  = Q6_Vsf_equals_Vqf32(o5);
        oh_v[6]  = Q6_Vsf_equals_Vqf32(o6);  oh_v[7]  = Q6_Vsf_equals_Vqf32(o7);
        oh_v[8]  = Q6_Vsf_equals_Vqf32(o8);  oh_v[9]  = Q6_Vsf_equals_Vqf32(o9);
        oh_v[10] = Q6_Vsf_equals_Vqf32(o10); oh_v[11] = Q6_Vsf_equals_Vqf32(o11);
        oh_v[12] = Q6_Vsf_equals_Vqf32(o12); oh_v[13] = Q6_Vsf_equals_Vqf32(o13);
        oh_v[14] = Q6_Vsf_equals_Vqf32(o14); oh_v[15] = Q6_Vsf_equals_Vqf32(o15);
        if (gh_f) {
            const HVX_Vector *gh_v = (const HVX_Vector *)gh_f;
            for (uint32_t v = 0; v < 16u; v++) {
                oh_v[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(oh_v[v], hvx_sigmoid_fast(gh_v[v])));
            }
        }
    } else {
        uint32_t n_vec = hd >> 5;
        for (uint32_t v = 0; v < n_vec; v++) oh_v[v] = v_zero;
        for (uint32_t s = 0; s < seq_len; s++) {
            HVX_Vector vw = hvx_splat_f32(scores[s]);
            const HVX_Vector *vh_v = (const HVX_Vector *)(kv_v_base + (size_t)slot * kv_stride + kvh_off);
            for (uint32_t v = 0; v < n_vec; v++) {
                oh_v[v] = Q6_Vqf32_vadd_Vqf32Vqf32(oh_v[v], Q6_Vqf32_vmpy_VsfVsf(vw, vh_v[v]));
            }
            if (++slot == kv_cap && is_sliding) slot = 0u;
        }
        for (uint32_t v = 0; v < n_vec; v++) {
            HVX_Vector ov = Q6_Vsf_equals_Vqf32(oh_v[v]);
            if (gh_f) {
                HVX_Vector gv = hvx_load_unaligned(gh_f + (v << 5));
                ov = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ov, hvx_sigmoid_fast(gv)));
            }
            oh_v[v] = ov;
        }
    }
}

// Helper: finalize 2 QF32 vectors (hd=64) stored as (oe0, oo0) -> * (1/16384) -> optional sigmoid gate -> oh_v[0..1]
static __attribute__((always_inline)) inline void hvx_attn_fp16_finalize_64(
    HVX_Vector oe0, HVX_Vector oo0,
    const float *gh_f, HVX_Vector *oh_v
) {
    HVX_Vector v_unscale = hvx_splat_f32(1.0f / 16384.0f);
    oh_v[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oe0), v_unscale));
    oh_v[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oo0), v_unscale));
    if (gh_f) {
        const HVX_Vector *gh_v = (const HVX_Vector *)gh_f;
        oh_v[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(oh_v[0], hvx_sigmoid_fast(gh_v[0])));
        oh_v[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(oh_v[1], hvx_sigmoid_fast(gh_v[1])));
    }
}

// Helper: finalize 4 QF32 vectors (hd=128) stored as (oe0..oe1, oo0..oo1) -> * (1/16384) -> optional sigmoid gate -> oh_v[0..3]
static __attribute__((always_inline)) inline void hvx_attn_fp16_finalize_128(
    HVX_Vector oe0, HVX_Vector oo0, HVX_Vector oe1, HVX_Vector oo1,
    const float *gh_f, HVX_Vector *oh_v
) {
    HVX_Vector v_unscale = hvx_splat_f32(1.0f / 16384.0f);
    oh_v[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oe0), v_unscale));
    oh_v[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oo0), v_unscale));
    oh_v[2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oe1), v_unscale));
    oh_v[3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oo1), v_unscale));
    if (gh_f) {
        const HVX_Vector *gh_v = (const HVX_Vector *)gh_f;
        for (uint32_t v = 0; v < 4u; v++) {
            oh_v[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(oh_v[v], hvx_sigmoid_fast(gh_v[v])));
        }
    }
}

// Helper: finalize 8 QF32 vectors (hd=256) stored as (oe0..oe3, oo0..oo3) -> * (1/16384) -> optional sigmoid gate -> oh_v[0..7]
static __attribute__((always_inline)) inline void hvx_attn_fp16_finalize_256(
    HVX_Vector oe0, HVX_Vector oo0, HVX_Vector oe1, HVX_Vector oo1,
    HVX_Vector oe2, HVX_Vector oo2, HVX_Vector oe3, HVX_Vector oo3,
    const float *gh_f, HVX_Vector *oh_v
) {
    HVX_Vector v_unscale = hvx_splat_f32(1.0f / 16384.0f);
    oh_v[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oe0), v_unscale));
    oh_v[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oo0), v_unscale));
    oh_v[2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oe1), v_unscale));
    oh_v[3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oo1), v_unscale));
    oh_v[4] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oe2), v_unscale));
    oh_v[5] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oo2), v_unscale));
    oh_v[6] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oe3), v_unscale));
    oh_v[7] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oo3), v_unscale));
    if (gh_f) {
        const HVX_Vector *gh_v = (const HVX_Vector *)gh_f;
        for (uint32_t v = 0; v < 8u; v++) {
            oh_v[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(oh_v[v], hvx_sigmoid_fast(gh_v[v])));
        }
    }
}

// Helper: finalize 16 QF32 vectors (hd=512) stored in oh_v[0..15] -> * (1/16384) -> optional sigmoid gate
static __attribute__((always_inline)) inline void hvx_attn_fp16_finalize_512(
    HVX_Vector oe0, HVX_Vector oo0, HVX_Vector oe1, HVX_Vector oo1,
    HVX_Vector oe2, HVX_Vector oo2, HVX_Vector oe3, HVX_Vector oo3,
    HVX_Vector oe4, HVX_Vector oo4, HVX_Vector oe5, HVX_Vector oo5,
    HVX_Vector oe6, HVX_Vector oo6, HVX_Vector oe7, HVX_Vector oo7,
    const float *gh_f, HVX_Vector *oh_v
) {
    HVX_Vector v_unscale = hvx_splat_f32(1.0f / 16384.0f);
    oh_v[0]  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oe0), v_unscale));
    oh_v[1]  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oo0), v_unscale));
    oh_v[2]  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oe1), v_unscale));
    oh_v[3]  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oo1), v_unscale));
    oh_v[4]  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oe2), v_unscale));
    oh_v[5]  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oo2), v_unscale));
    oh_v[6]  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oe3), v_unscale));
    oh_v[7]  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oo3), v_unscale));
    oh_v[8]  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oe4), v_unscale));
    oh_v[9]  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oo4), v_unscale));
    oh_v[10] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oe5), v_unscale));
    oh_v[11] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oo5), v_unscale));
    oh_v[12] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oe6), v_unscale));
    oh_v[13] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oo6), v_unscale));
    oh_v[14] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oe7), v_unscale));
    oh_v[15] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oo7), v_unscale));
    if (gh_f) {
        const HVX_Vector *gh_v = (const HVX_Vector *)gh_f;
        for (uint32_t v = 0; v < 16u; v++) {
            oh_v[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(oh_v[v], hvx_sigmoid_fast(gh_v[v])));
        }
    }
}

// Helper: pack 64-dim FP32 Q head -> 1 zero-shuffle Vhf HVX register
static __attribute__((always_inline)) inline void hvx_pack_q64_hf(
    const HVX_Vector *qv, HVX_Vector v_zero, HVX_Vector *q0
) {
    *q0 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vadd_VsfVsf(qv[1], v_zero), Q6_Vqf32_vadd_VsfVsf(qv[0], v_zero)));
}

// Helper: pack 128-dim FP32 Q head -> 2 zero-shuffle Vhf HVX registers
static __attribute__((always_inline)) inline void hvx_pack_q128_hf(
    const HVX_Vector *qv, HVX_Vector v_zero, HVX_Vector *q0, HVX_Vector *q1
) {
    *q0 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vadd_VsfVsf(qv[1], v_zero), Q6_Vqf32_vadd_VsfVsf(qv[0], v_zero)));
    *q1 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vadd_VsfVsf(qv[3], v_zero), Q6_Vqf32_vadd_VsfVsf(qv[2], v_zero)));
}

// Helper: pack 256-dim FP32 Q head -> 4 zero-shuffle Vhf HVX registers
static __attribute__((always_inline)) inline void hvx_pack_q256_hf(
    const HVX_Vector *qv, HVX_Vector v_zero,
    HVX_Vector *q0, HVX_Vector *q1, HVX_Vector *q2, HVX_Vector *q3
) {
    *q0 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vadd_VsfVsf(qv[1], v_zero), Q6_Vqf32_vadd_VsfVsf(qv[0], v_zero)));
    *q1 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vadd_VsfVsf(qv[3], v_zero), Q6_Vqf32_vadd_VsfVsf(qv[2], v_zero)));
    *q2 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vadd_VsfVsf(qv[5], v_zero), Q6_Vqf32_vadd_VsfVsf(qv[4], v_zero)));
    *q3 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vadd_VsfVsf(qv[7], v_zero), Q6_Vqf32_vadd_VsfVsf(qv[6], v_zero)));
}

// Helper: pack 512-dim FP32 Q head -> 8 zero-shuffle Vhf HVX registers
static __attribute__((always_inline)) inline void hvx_pack_q512_hf(
    const HVX_Vector *qv, HVX_Vector v_zero,
    HVX_Vector *q0, HVX_Vector *q1, HVX_Vector *q2, HVX_Vector *q3,
    HVX_Vector *q4, HVX_Vector *q5, HVX_Vector *q6, HVX_Vector *q7
) {
    *q0 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vadd_VsfVsf(qv[1],  v_zero), Q6_Vqf32_vadd_VsfVsf(qv[0],  v_zero)));
    *q1 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vadd_VsfVsf(qv[3],  v_zero), Q6_Vqf32_vadd_VsfVsf(qv[2],  v_zero)));
    *q2 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vadd_VsfVsf(qv[5],  v_zero), Q6_Vqf32_vadd_VsfVsf(qv[4],  v_zero)));
    *q3 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vadd_VsfVsf(qv[7],  v_zero), Q6_Vqf32_vadd_VsfVsf(qv[6],  v_zero)));
    *q4 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vadd_VsfVsf(qv[9],  v_zero), Q6_Vqf32_vadd_VsfVsf(qv[8],  v_zero)));
    *q5 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vadd_VsfVsf(qv[11], v_zero), Q6_Vqf32_vadd_VsfVsf(qv[10], v_zero)));
    *q6 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vadd_VsfVsf(qv[13], v_zero), Q6_Vqf32_vadd_VsfVsf(qv[12], v_zero)));
    *q7 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vadd_VsfVsf(qv[15], v_zero), Q6_Vqf32_vadd_VsfVsf(qv[14], v_zero)));
}

// Helper: 2-head transposed QF32 reduction + attn_scale -> (out0, out1) (exact match to hvx_reduce_qf32_scalar!)
static __attribute__((always_inline)) inline void hvx_reduce2_qf32_scaled(
    HVX_Vector a0, HVX_Vector a1, float attn_scale, float *o0, float *o1
) {
    HVX_VectorPair p = Q6_W_vdeal_VVR(a1, a0, -64);
    HVX_Vector s = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 32));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 16));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 8));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 4));
    HVX_Vector sf = Q6_Vsf_equals_Vqf32(s);
    union { int32_t i; float f; } u0, u1;
    u0.i = Q6_R_vextract_VR(sf, 0);
    u1.i = Q6_R_vextract_VR(sf, 64);
    *o0 = u0.f * attn_scale;
    *o1 = u1.f * attn_scale;
}

// Helper: 4-head transposed QF32 reduction + attn_scale -> (o0, o1, o2, o3) (exact match to hvx_reduce_qf32_scalar!)
static __attribute__((always_inline)) inline void hvx_reduce4_qf32_scaled(
    HVX_Vector a0, HVX_Vector a1, HVX_Vector a2, HVX_Vector a3, float attn_scale,
    float *o0, float *o1, float *o2, float *o3
) {
    HVX_VectorPair p0 = Q6_W_vdeal_VVR(a1, a0, -64);
    HVX_Vector s01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0), Q6_V_hi_W(p0));
    HVX_VectorPair p1 = Q6_W_vdeal_VVR(a3, a2, -64);
    HVX_Vector s23 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1), Q6_V_hi_W(p1));
    HVX_VectorPair p2 = Q6_W_vdeal_VVR(s23, s01, -32);
    HVX_Vector s = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p2), Q6_V_hi_W(p2));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 16));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 8));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 4));
    HVX_Vector sf = Q6_Vsf_equals_Vqf32(s);
    union { int32_t i; float f; } u0, u1, u2, u3;
    u0.i = Q6_R_vextract_VR(sf, 0);
    u1.i = Q6_R_vextract_VR(sf, 32);
    u2.i = Q6_R_vextract_VR(sf, 64);
    u3.i = Q6_R_vextract_VR(sf, 96);
    *o0 = u0.f * attn_scale;
    *o1 = u1.f * attn_scale;
    *o2 = u2.f * attn_scale;
    *o3 = u3.f * attn_scale;
}

// Zero-Shuffle Native FP16 (Vhf) Head-Major GQA Multi-Head Lockstep Attention:
// - 2x smaller FP16 head-major KV cache [n_kv][kv_cap][hd] -> 100% 128B aligned & contiguous 1D l2fetch_1d
// - Multi-head GQA lockstep reuse (g_sz = 1, 2, or 4 Q heads sharing 1 K/V stream -> 4x-8x DRAM reduction!)
// - Zero shuffles on Q pack, QK^T, P*V, and output store via Q6_Vhf_equals_Wqf32 / Q6_Wqf32_vmpy_VhfVhf
// - P_SCALE = 16384.0f folded into softmax inv_sum prevents HVX FP16 subnormal FTZ down to p ~= 3.7e-9
// - Exact zero-skip on both P*V compute AND V l2fetch_1d!
// - Zero expf@plt, zero umodsi3@plt, zero valign(r) align-1 loads!
__attribute__((noinline))
static void hvx_attn_gqa_fp16(
    const float *q_base,
    const uint16_t *k_head_base,
    const uint16_t *v_head_base,
    const float *gate_base,
    float *out_base,
    float *scores,
    uint32_t scores_stride,
    float attn_scale,
    uint32_t g_sz,
    uint32_t hd,
    uint32_t kv_cap,
    uint32_t is_sliding,
    uint32_t start_pos,
    uint32_t seq_len
) {
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t slot0 = start_pos;
    if (is_sliding && kv_cap > 0u) {
        if ((kv_cap & (kv_cap - 1u)) == 0u) slot0 &= (kv_cap - 1u);
        else { while (slot0 >= kv_cap) slot0 -= kv_cap; }
    }
    uint32_t slot_bytes = hd << 1;

    float max_s[5] = { -1e30f, -1e30f, -1e30f, -1e30f, -1e30f };

    // ========================================================================
    // Phase 1: Q * K^T (Zero-Shuffle Vhf, Lockstep Multi-Head Reuse, 1D l2fetch)
    // ========================================================================
    if (hd == 64u && g_sz == 5u) {
        HVX_Vector q0, q1, q2, q3, q4;
        hvx_pack_q64_hf((const HVX_Vector *)(q_base +   0u), v_zero, &q0);
        hvx_pack_q64_hf((const HVX_Vector *)(q_base +  64u), v_zero, &q1);
        hvx_pack_q64_hf((const HVX_Vector *)(q_base + 128u), v_zero, &q2);
        hvx_pack_q64_hf((const HVX_Vector *)(q_base + 192u), v_zero, &q3);
        hvx_pack_q64_hf((const HVX_Vector *)(q_base + 256u), v_zero, &q4);
        float *sc0 = scores;
        float *sc1 = sc0 + scores_stride;
        float *sc2 = sc1 + scores_stride;
        float *sc3 = sc2 + scores_stride;
        float *sc4 = sc3 + scores_stride;
        float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f, m4 = -1e30f;
        uint32_t slot = slot0;
        if (seq_len > 0u) {
            uint32_t w0 = seq_len < 16u ? seq_len : 16u;
            if (is_sliding && slot0 + w0 > kv_cap) w0 = kv_cap - slot0;
            l2fetch_1d(k_head_base + (size_t)slot0 * 64u, w0 * 128u);
        }
        for (uint32_t t = 0; t < seq_len; t++) {
            if ((t & 15u) == 0u && t + 16u < seq_len) {
                uint32_t pf_slot = slot + 16u;
                if (is_sliding && pf_slot >= kv_cap) pf_slot -= kv_cap;
                uint32_t pf_n = (seq_len - (t + 16u)) < 16u ? (seq_len - (t + 16u)) : 16u;
                if (is_sliding && pf_slot + pf_n > kv_cap) pf_n = kv_cap - pf_slot;
                l2fetch_1d(k_head_base + (size_t)pf_slot * 64u, pf_n * 128u);
            }
            HVX_Vector kv = *(const HVX_Vector *)(k_head_base + (size_t)slot * 64u);
            HVX_VectorPair p;
            p = Q6_Wqf32_vmpy_VhfVhf(q0, kv); HVX_Vector a0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
            p = Q6_Wqf32_vmpy_VhfVhf(q1, kv); HVX_Vector a1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
            p = Q6_Wqf32_vmpy_VhfVhf(q2, kv); HVX_Vector a2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
            p = Q6_Wqf32_vmpy_VhfVhf(q3, kv); HVX_Vector a3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
            p = Q6_Wqf32_vmpy_VhfVhf(q4, kv); HVX_Vector a4 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
            float d0, d1, d2, d3;
            hvx_reduce4_qf32_scaled(a0, a1, a2, a3, attn_scale, &d0, &d1, &d2, &d3);
            float d4 = hvx_reduce_qf32_scalar(a4) * attn_scale;
            sc0[t] = d0; if (d0 > m0) m0 = d0;
            sc1[t] = d1; if (d1 > m1) m1 = d1;
            sc2[t] = d2; if (d2 > m2) m2 = d2;
            sc3[t] = d3; if (d3 > m3) m3 = d3;
            sc4[t] = d4; if (d4 > m4) m4 = d4;
            if (++slot == kv_cap && is_sliding) slot = 0u;
        }
        max_s[0] = m0; max_s[1] = m1; max_s[2] = m2; max_s[3] = m3; max_s[4] = m4;
    } else if (hd == 64u && g_sz == 4u) {
        HVX_Vector q0, q1, q2, q3;
        hvx_pack_q64_hf((const HVX_Vector *)(q_base +   0u), v_zero, &q0);
        hvx_pack_q64_hf((const HVX_Vector *)(q_base +  64u), v_zero, &q1);
        hvx_pack_q64_hf((const HVX_Vector *)(q_base + 128u), v_zero, &q2);
        hvx_pack_q64_hf((const HVX_Vector *)(q_base + 192u), v_zero, &q3);
        float *sc0 = scores;
        float *sc1 = sc0 + scores_stride;
        float *sc2 = sc1 + scores_stride;
        float *sc3 = sc2 + scores_stride;
        float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
        uint32_t slot = slot0;
        if (seq_len > 0u) {
            uint32_t w0 = seq_len < 16u ? seq_len : 16u;
            if (is_sliding && slot0 + w0 > kv_cap) w0 = kv_cap - slot0;
            l2fetch_1d(k_head_base + (size_t)slot0 * 64u, w0 * 128u);
        }
        for (uint32_t t = 0; t < seq_len; t++) {
            if ((t & 15u) == 0u && t + 16u < seq_len) {
                uint32_t pf_slot = slot + 16u;
                if (is_sliding && pf_slot >= kv_cap) pf_slot -= kv_cap;
                uint32_t pf_n = (seq_len - (t + 16u)) < 16u ? (seq_len - (t + 16u)) : 16u;
                if (is_sliding && pf_slot + pf_n > kv_cap) pf_n = kv_cap - pf_slot;
                l2fetch_1d(k_head_base + (size_t)pf_slot * 64u, pf_n * 128u);
            }
            HVX_Vector kv = *(const HVX_Vector *)(k_head_base + (size_t)slot * 64u);
            HVX_VectorPair p;
            p = Q6_Wqf32_vmpy_VhfVhf(q0, kv); HVX_Vector a0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
            p = Q6_Wqf32_vmpy_VhfVhf(q1, kv); HVX_Vector a1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
            p = Q6_Wqf32_vmpy_VhfVhf(q2, kv); HVX_Vector a2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
            p = Q6_Wqf32_vmpy_VhfVhf(q3, kv); HVX_Vector a3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
            float d0, d1, d2, d3;
            hvx_reduce4_qf32_scaled(a0, a1, a2, a3, attn_scale, &d0, &d1, &d2, &d3);
            sc0[t] = d0; if (d0 > m0) m0 = d0;
            sc1[t] = d1; if (d1 > m1) m1 = d1;
            sc2[t] = d2; if (d2 > m2) m2 = d2;
            sc3[t] = d3; if (d3 > m3) m3 = d3;
            if (++slot == kv_cap && is_sliding) slot = 0u;
        }
        max_s[0] = m0; max_s[1] = m1; max_s[2] = m2; max_s[3] = m3;
    } else if (hd == 64u && g_sz == 2u) {
        HVX_Vector q0, q1;
        hvx_pack_q64_hf((const HVX_Vector *)(q_base +  0u), v_zero, &q0);
        hvx_pack_q64_hf((const HVX_Vector *)(q_base + 64u), v_zero, &q1);
        float *sc0 = scores;
        float *sc1 = sc0 + scores_stride;
        float m0 = -1e30f, m1 = -1e30f;
        uint32_t slot = slot0;
        if (seq_len > 0u) {
            uint32_t w0 = seq_len < 16u ? seq_len : 16u;
            if (is_sliding && slot0 + w0 > kv_cap) w0 = kv_cap - slot0;
            l2fetch_1d(k_head_base + (size_t)slot0 * 64u, w0 * 128u);
        }
        for (uint32_t t = 0; t < seq_len; t++) {
            if ((t & 15u) == 0u && t + 16u < seq_len) {
                uint32_t pf_slot = slot + 16u;
                if (is_sliding && pf_slot >= kv_cap) pf_slot -= kv_cap;
                uint32_t pf_n = (seq_len - (t + 16u)) < 16u ? (seq_len - (t + 16u)) : 16u;
                if (is_sliding && pf_slot + pf_n > kv_cap) pf_n = kv_cap - pf_slot;
                l2fetch_1d(k_head_base + (size_t)pf_slot * 64u, pf_n * 128u);
            }
            HVX_Vector kv = *(const HVX_Vector *)(k_head_base + (size_t)slot * 64u);
            HVX_VectorPair p;
            p = Q6_Wqf32_vmpy_VhfVhf(q0, kv); HVX_Vector a0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
            p = Q6_Wqf32_vmpy_VhfVhf(q1, kv); HVX_Vector a1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
            float d0, d1;
            hvx_reduce2_qf32_scaled(a0, a1, attn_scale, &d0, &d1);
            sc0[t] = d0; if (d0 > m0) m0 = d0;
            sc1[t] = d1; if (d1 > m1) m1 = d1;
            if (++slot == kv_cap && is_sliding) slot = 0u;
        }
        max_s[0] = m0; max_s[1] = m1;
    } else if (hd == 64u && g_sz == 1u) {
        HVX_Vector q0;
        hvx_pack_q64_hf((const HVX_Vector *)q_base, v_zero, &q0);
        float *sc0 = scores;
        float m0 = -1e30f;
        uint32_t slot = slot0;
        if (seq_len > 0u) {
            uint32_t w0 = seq_len < 16u ? seq_len : 16u;
            if (is_sliding && slot0 + w0 > kv_cap) w0 = kv_cap - slot0;
            l2fetch_1d(k_head_base + (size_t)slot0 * 64u, w0 * 128u);
        }
        for (uint32_t t = 0; t < seq_len; t++) {
            if ((t & 15u) == 0u && t + 16u < seq_len) {
                uint32_t pf_slot = slot + 16u;
                if (is_sliding && pf_slot >= kv_cap) pf_slot -= kv_cap;
                uint32_t pf_n = (seq_len - (t + 16u)) < 16u ? (seq_len - (t + 16u)) : 16u;
                if (is_sliding && pf_slot + pf_n > kv_cap) pf_n = kv_cap - pf_slot;
                l2fetch_1d(k_head_base + (size_t)pf_slot * 64u, pf_n * 128u);
            }
            HVX_Vector kv = *(const HVX_Vector *)(k_head_base + (size_t)slot * 64u);
            HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(q0, kv);
            HVX_Vector a0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
            float d0 = hvx_reduce_qf32_scalar(a0) * attn_scale;
            sc0[t] = d0; if (d0 > m0) m0 = d0;
            if (++slot == kv_cap && is_sliding) slot = 0u;
        }
        max_s[0] = m0;
    } else if (hd == 128u && g_sz == 4u) {
        HVX_Vector q00, q01, q10, q11, q20, q21, q30, q31;
        hvx_pack_q128_hf((const HVX_Vector *)(q_base +   0u), v_zero, &q00, &q01);
        hvx_pack_q128_hf((const HVX_Vector *)(q_base + 128u), v_zero, &q10, &q11);
        hvx_pack_q128_hf((const HVX_Vector *)(q_base + 256u), v_zero, &q20, &q21);
        hvx_pack_q128_hf((const HVX_Vector *)(q_base + 384u), v_zero, &q30, &q31);
        float *sc0 = scores;
        float *sc1 = sc0 + scores_stride;
        float *sc2 = sc1 + scores_stride;
        float *sc3 = sc2 + scores_stride;
        float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
        uint32_t slot = slot0;
        if (seq_len > 0u) {
            uint32_t w0 = seq_len < 8u ? seq_len : 8u;
            if (is_sliding && slot0 + w0 > kv_cap) w0 = kv_cap - slot0;
            l2fetch_1d(k_head_base + (size_t)slot0 * 128u, w0 * 256u);
        }
        for (uint32_t t = 0; t < seq_len; t++) {
            if ((t & 7u) == 0u && t + 8u < seq_len) {
                uint32_t pf_slot = slot + 8u;
                if (is_sliding && pf_slot >= kv_cap) pf_slot -= kv_cap;
                uint32_t pf_n = (seq_len - (t + 8u)) < 8u ? (seq_len - (t + 8u)) : 8u;
                if (is_sliding && pf_slot + pf_n > kv_cap) pf_n = kv_cap - pf_slot;
                l2fetch_1d(k_head_base + (size_t)pf_slot * 128u, pf_n * 256u);
            }
            const HVX_Vector *kh = (const HVX_Vector *)(k_head_base + (size_t)slot * 128u);
            HVX_Vector kv = kh[0];
            HVX_VectorPair p;
            p = Q6_Wqf32_vmpy_VhfVhf(q00, kv); HVX_Vector a0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
            p = Q6_Wqf32_vmpy_VhfVhf(q10, kv); HVX_Vector a1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
            p = Q6_Wqf32_vmpy_VhfVhf(q20, kv); HVX_Vector a2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
            p = Q6_Wqf32_vmpy_VhfVhf(q30, kv); HVX_Vector a3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
            kv = kh[1];
            p = Q6_Wqf32_vmpy_VhfVhf(q01, kv); a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            p = Q6_Wqf32_vmpy_VhfVhf(q11, kv); a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            p = Q6_Wqf32_vmpy_VhfVhf(q21, kv); a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            p = Q6_Wqf32_vmpy_VhfVhf(q31, kv); a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            float d0, d1, d2, d3;
            hvx_reduce4_qf32_scaled(a0, a1, a2, a3, attn_scale, &d0, &d1, &d2, &d3);
            sc0[t] = d0; if (d0 > m0) m0 = d0;
            sc1[t] = d1; if (d1 > m1) m1 = d1;
            sc2[t] = d2; if (d2 > m2) m2 = d2;
            sc3[t] = d3; if (d3 > m3) m3 = d3;
            if (++slot == kv_cap && is_sliding) slot = 0u;
        }
        max_s[0] = m0; max_s[1] = m1; max_s[2] = m2; max_s[3] = m3;
    } else if (hd == 128u && g_sz == 2u) {
        HVX_Vector q00, q01, q10, q11;
        hvx_pack_q128_hf((const HVX_Vector *)(q_base +   0u), v_zero, &q00, &q01);
        hvx_pack_q128_hf((const HVX_Vector *)(q_base + 128u), v_zero, &q10, &q11);
        float *sc0 = scores;
        float *sc1 = sc0 + scores_stride;
        float m0 = -1e30f, m1 = -1e30f;
        uint32_t slot = slot0;
        if (seq_len > 0u) {
            uint32_t w0 = seq_len < 8u ? seq_len : 8u;
            if (is_sliding && slot0 + w0 > kv_cap) w0 = kv_cap - slot0;
            l2fetch_1d(k_head_base + (size_t)slot0 * 128u, w0 * 256u);
        }
        for (uint32_t t = 0; t < seq_len; t++) {
            if ((t & 7u) == 0u && t + 8u < seq_len) {
                uint32_t pf_slot = slot + 8u;
                if (is_sliding && pf_slot >= kv_cap) pf_slot -= kv_cap;
                uint32_t pf_n = (seq_len - (t + 8u)) < 8u ? (seq_len - (t + 8u)) : 8u;
                if (is_sliding && pf_slot + pf_n > kv_cap) pf_n = kv_cap - pf_slot;
                l2fetch_1d(k_head_base + (size_t)pf_slot * 128u, pf_n * 256u);
            }
            const HVX_Vector *kh = (const HVX_Vector *)(k_head_base + (size_t)slot * 128u);
            HVX_Vector kv = kh[0];
            HVX_VectorPair p;
            p = Q6_Wqf32_vmpy_VhfVhf(q00, kv); HVX_Vector a0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
            p = Q6_Wqf32_vmpy_VhfVhf(q10, kv); HVX_Vector a1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
            kv = kh[1];
            p = Q6_Wqf32_vmpy_VhfVhf(q01, kv); a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            p = Q6_Wqf32_vmpy_VhfVhf(q11, kv); a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            float d0, d1;
            hvx_reduce2_qf32_scaled(a0, a1, attn_scale, &d0, &d1);
            sc0[t] = d0; if (d0 > m0) m0 = d0;
            sc1[t] = d1; if (d1 > m1) m1 = d1;
            if (++slot == kv_cap && is_sliding) slot = 0u;
        }
        max_s[0] = m0; max_s[1] = m1;
    } else if (hd == 128u && g_sz == 1u) {
        HVX_Vector q00, q01;
        hvx_pack_q128_hf((const HVX_Vector *)q_base, v_zero, &q00, &q01);
        float *sc0 = scores;
        float m0 = -1e30f;
        uint32_t slot = slot0;
        if (seq_len > 0u) {
            uint32_t w0 = seq_len < 8u ? seq_len : 8u;
            if (is_sliding && slot0 + w0 > kv_cap) w0 = kv_cap - slot0;
            l2fetch_1d(k_head_base + (size_t)slot0 * 128u, w0 * 256u);
        }
        for (uint32_t t = 0; t < seq_len; t++) {
            if ((t & 7u) == 0u && t + 8u < seq_len) {
                uint32_t pf_slot = slot + 8u;
                if (is_sliding && pf_slot >= kv_cap) pf_slot -= kv_cap;
                uint32_t pf_n = (seq_len - (t + 8u)) < 8u ? (seq_len - (t + 8u)) : 8u;
                if (is_sliding && pf_slot + pf_n > kv_cap) pf_n = kv_cap - pf_slot;
                l2fetch_1d(k_head_base + (size_t)pf_slot * 128u, pf_n * 256u);
            }
            const HVX_Vector *kh = (const HVX_Vector *)(k_head_base + (size_t)slot * 128u);
            HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(q00, kh[0]);
            HVX_Vector a0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
            p = Q6_Wqf32_vmpy_VhfVhf(q01, kh[1]);
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            float d0 = hvx_reduce_qf32_scalar(a0) * attn_scale;
            sc0[t] = d0; if (d0 > m0) m0 = d0;
            if (++slot == kv_cap && is_sliding) slot = 0u;
        }
        max_s[0] = m0;
    } else if (hd == 256u && g_sz == 4u) {
        HVX_Vector q00, q01, q02, q03, q10, q11, q12, q13;
        HVX_Vector q20, q21, q22, q23, q30, q31, q32, q33;
        hvx_pack_q256_hf((const HVX_Vector *)(q_base +   0u), v_zero, &q00, &q01, &q02, &q03);
        hvx_pack_q256_hf((const HVX_Vector *)(q_base + 256u), v_zero, &q10, &q11, &q12, &q13);
        hvx_pack_q256_hf((const HVX_Vector *)(q_base + 512u), v_zero, &q20, &q21, &q22, &q23);
        hvx_pack_q256_hf((const HVX_Vector *)(q_base + 768u), v_zero, &q30, &q31, &q32, &q33);

        float *sc0 = scores;
        float *sc1 = sc0 + scores_stride;
        float *sc2 = sc1 + scores_stride;
        float *sc3 = sc2 + scores_stride;
        float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;

        uint32_t slot = slot0;
        if (seq_len > 0u) {
            uint32_t w0 = seq_len < 8u ? seq_len : 8u;
            if (is_sliding && slot0 + w0 > kv_cap) w0 = kv_cap - slot0;
            l2fetch_1d(k_head_base + (size_t)slot0 * 256u, w0 * 512u);
        }
        for (uint32_t t = 0; t < seq_len; t++) {
            if ((t & 7u) == 0u && t + 8u < seq_len) {
                uint32_t pf_slot = slot + 8u;
                if (is_sliding && pf_slot >= kv_cap) pf_slot -= kv_cap;
                uint32_t pf_n = (seq_len - (t + 8u)) < 8u ? (seq_len - (t + 8u)) : 8u;
                if (is_sliding && pf_slot + pf_n > kv_cap) pf_n = kv_cap - pf_slot;
                l2fetch_1d(k_head_base + (size_t)pf_slot * 256u, pf_n * 512u);
            }
            const HVX_Vector *kh = (const HVX_Vector *)(k_head_base + (size_t)slot * 256u);
            HVX_Vector kv = kh[0];
            HVX_VectorPair p;
            p = Q6_Wqf32_vmpy_VhfVhf(q00, kv); HVX_Vector a0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
            p = Q6_Wqf32_vmpy_VhfVhf(q10, kv); HVX_Vector a1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
            p = Q6_Wqf32_vmpy_VhfVhf(q20, kv); HVX_Vector a2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
            p = Q6_Wqf32_vmpy_VhfVhf(q30, kv); HVX_Vector a3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));

            kv = kh[1];
            p = Q6_Wqf32_vmpy_VhfVhf(q01, kv); a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            p = Q6_Wqf32_vmpy_VhfVhf(q11, kv); a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            p = Q6_Wqf32_vmpy_VhfVhf(q21, kv); a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            p = Q6_Wqf32_vmpy_VhfVhf(q31, kv); a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));

            kv = kh[2];
            p = Q6_Wqf32_vmpy_VhfVhf(q02, kv); a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            p = Q6_Wqf32_vmpy_VhfVhf(q12, kv); a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            p = Q6_Wqf32_vmpy_VhfVhf(q22, kv); a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            p = Q6_Wqf32_vmpy_VhfVhf(q32, kv); a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));

            kv = kh[3];
            p = Q6_Wqf32_vmpy_VhfVhf(q03, kv); a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            p = Q6_Wqf32_vmpy_VhfVhf(q13, kv); a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            p = Q6_Wqf32_vmpy_VhfVhf(q23, kv); a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            p = Q6_Wqf32_vmpy_VhfVhf(q33, kv); a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));

            float d0, d1, d2, d3;
            hvx_reduce4_qf32_scaled(a0, a1, a2, a3, attn_scale, &d0, &d1, &d2, &d3);
            sc0[t] = d0; if (d0 > m0) m0 = d0;
            sc1[t] = d1; if (d1 > m1) m1 = d1;
            sc2[t] = d2; if (d2 > m2) m2 = d2;
            sc3[t] = d3; if (d3 > m3) m3 = d3;
            if (++slot == kv_cap && is_sliding) slot = 0u;
        }
        max_s[0] = m0; max_s[1] = m1; max_s[2] = m2; max_s[3] = m3;
    } else if (hd == 256u && g_sz == 2u) {
        HVX_Vector q00, q01, q02, q03, q10, q11, q12, q13;
        hvx_pack_q256_hf((const HVX_Vector *)(q_base +   0u), v_zero, &q00, &q01, &q02, &q03);
        hvx_pack_q256_hf((const HVX_Vector *)(q_base + 256u), v_zero, &q10, &q11, &q12, &q13);

        float *sc0 = scores;
        float *sc1 = sc0 + scores_stride;
        float m0 = -1e30f, m1 = -1e30f;

        uint32_t slot = slot0;
        if (seq_len > 0u) {
            uint32_t w0 = seq_len < 8u ? seq_len : 8u;
            if (is_sliding && slot0 + w0 > kv_cap) w0 = kv_cap - slot0;
            l2fetch_1d(k_head_base + (size_t)slot0 * 256u, w0 * 512u);
        }
        for (uint32_t t = 0; t < seq_len; t++) {
            if ((t & 7u) == 0u && t + 8u < seq_len) {
                uint32_t pf_slot = slot + 8u;
                if (is_sliding && pf_slot >= kv_cap) pf_slot -= kv_cap;
                uint32_t pf_n = (seq_len - (t + 8u)) < 8u ? (seq_len - (t + 8u)) : 8u;
                if (is_sliding && pf_slot + pf_n > kv_cap) pf_n = kv_cap - pf_slot;
                l2fetch_1d(k_head_base + (size_t)pf_slot * 256u, pf_n * 512u);
            }
            const HVX_Vector *kh = (const HVX_Vector *)(k_head_base + (size_t)slot * 256u);
            HVX_Vector kv = kh[0];
            HVX_VectorPair p;
            p = Q6_Wqf32_vmpy_VhfVhf(q00, kv); HVX_Vector a0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
            p = Q6_Wqf32_vmpy_VhfVhf(q10, kv); HVX_Vector a1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));

            kv = kh[1];
            p = Q6_Wqf32_vmpy_VhfVhf(q01, kv); a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            p = Q6_Wqf32_vmpy_VhfVhf(q11, kv); a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));

            kv = kh[2];
            p = Q6_Wqf32_vmpy_VhfVhf(q02, kv); a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            p = Q6_Wqf32_vmpy_VhfVhf(q12, kv); a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));

            kv = kh[3];
            p = Q6_Wqf32_vmpy_VhfVhf(q03, kv); a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            p = Q6_Wqf32_vmpy_VhfVhf(q13, kv); a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));

            float d0, d1;
            hvx_reduce2_qf32_scaled(a0, a1, attn_scale, &d0, &d1);
            sc0[t] = d0; if (d0 > m0) m0 = d0;
            sc1[t] = d1; if (d1 > m1) m1 = d1;
            if (++slot == kv_cap && is_sliding) slot = 0u;
        }
        max_s[0] = m0; max_s[1] = m1;
    } else if (hd == 256u && g_sz == 1u) {
        HVX_Vector q00, q01, q02, q03;
        hvx_pack_q256_hf((const HVX_Vector *)q_base, v_zero, &q00, &q01, &q02, &q03);
        float *sc0 = scores;
        float m0 = -1e30f;
        uint32_t slot = slot0;
        if (seq_len > 0u) {
            uint32_t w0 = seq_len < 8u ? seq_len : 8u;
            if (is_sliding && slot0 + w0 > kv_cap) w0 = kv_cap - slot0;
            l2fetch_1d(k_head_base + (size_t)slot0 * 256u, w0 * 512u);
        }
        for (uint32_t t = 0; t < seq_len; t++) {
            if ((t & 7u) == 0u && t + 8u < seq_len) {
                uint32_t pf_slot = slot + 8u;
                if (is_sliding && pf_slot >= kv_cap) pf_slot -= kv_cap;
                uint32_t pf_n = (seq_len - (t + 8u)) < 8u ? (seq_len - (t + 8u)) : 8u;
                if (is_sliding && pf_slot + pf_n > kv_cap) pf_n = kv_cap - pf_slot;
                l2fetch_1d(k_head_base + (size_t)pf_slot * 256u, pf_n * 512u);
            }
            const HVX_Vector *kh = (const HVX_Vector *)(k_head_base + (size_t)slot * 256u);
            HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(q00, kh[0]);
            HVX_Vector a0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
            p = Q6_Wqf32_vmpy_VhfVhf(q01, kh[1]); a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            p = Q6_Wqf32_vmpy_VhfVhf(q02, kh[2]); a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            p = Q6_Wqf32_vmpy_VhfVhf(q03, kh[3]); a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            float d0 = hvx_reduce_qf32_scalar(a0) * attn_scale;
            sc0[t] = d0; if (d0 > m0) m0 = d0;
            if (++slot == kv_cap && is_sliding) slot = 0u;
        }
        max_s[0] = m0;
    } else if (hd == 512u && g_sz == 2u) {
        HVX_Vector q00, q01, q02, q03, q04, q05, q06, q07;
        HVX_Vector q10, q11, q12, q13, q14, q15, q16, q17;
        hvx_pack_q512_hf((const HVX_Vector *)(q_base +   0u), v_zero, &q00, &q01, &q02, &q03, &q04, &q05, &q06, &q07);
        hvx_pack_q512_hf((const HVX_Vector *)(q_base + 512u), v_zero, &q10, &q11, &q12, &q13, &q14, &q15, &q16, &q17);

        float *sc0 = scores;
        float *sc1 = sc0 + scores_stride;
        float m0 = -1e30f, m1 = -1e30f;

        uint32_t slot = slot0;
        if (seq_len > 0u) {
            uint32_t w0 = seq_len < 8u ? seq_len : 8u;
            if (is_sliding && slot0 + w0 > kv_cap) w0 = kv_cap - slot0;
            l2fetch_1d(k_head_base + (size_t)slot0 * 512u, w0 * 1024u);
        }
        for (uint32_t t = 0; t < seq_len; t++) {
            if ((t & 7u) == 0u && t + 8u < seq_len) {
                uint32_t pf_slot = slot + 8u;
                if (is_sliding && pf_slot >= kv_cap) pf_slot -= kv_cap;
                uint32_t pf_n = (seq_len - (t + 8u)) < 8u ? (seq_len - (t + 8u)) : 8u;
                if (is_sliding && pf_slot + pf_n > kv_cap) pf_n = kv_cap - pf_slot;
                l2fetch_1d(k_head_base + (size_t)pf_slot * 512u, pf_n * 1024u);
            }
            const HVX_Vector *kh = (const HVX_Vector *)(k_head_base + (size_t)slot * 512u);
            HVX_Vector kv = kh[0];
            HVX_VectorPair p;
            p = Q6_Wqf32_vmpy_VhfVhf(q00, kv); HVX_Vector a0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
            p = Q6_Wqf32_vmpy_VhfVhf(q10, kv); HVX_Vector a1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
            kv = kh[1];
            p = Q6_Wqf32_vmpy_VhfVhf(q01, kv); a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            p = Q6_Wqf32_vmpy_VhfVhf(q11, kv); a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            kv = kh[2];
            p = Q6_Wqf32_vmpy_VhfVhf(q02, kv); a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            p = Q6_Wqf32_vmpy_VhfVhf(q12, kv); a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            kv = kh[3];
            p = Q6_Wqf32_vmpy_VhfVhf(q03, kv); a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            p = Q6_Wqf32_vmpy_VhfVhf(q13, kv); a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            kv = kh[4];
            p = Q6_Wqf32_vmpy_VhfVhf(q04, kv); a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            p = Q6_Wqf32_vmpy_VhfVhf(q14, kv); a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            kv = kh[5];
            p = Q6_Wqf32_vmpy_VhfVhf(q05, kv); a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            p = Q6_Wqf32_vmpy_VhfVhf(q15, kv); a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            kv = kh[6];
            p = Q6_Wqf32_vmpy_VhfVhf(q06, kv); a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            p = Q6_Wqf32_vmpy_VhfVhf(q16, kv); a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            kv = kh[7];
            p = Q6_Wqf32_vmpy_VhfVhf(q07, kv); a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            p = Q6_Wqf32_vmpy_VhfVhf(q17, kv); a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));

            float d0, d1;
            hvx_reduce2_qf32_scaled(a0, a1, attn_scale, &d0, &d1);
            sc0[t] = d0; if (d0 > m0) m0 = d0;
            sc1[t] = d1; if (d1 > m1) m1 = d1;
            if (++slot == kv_cap && is_sliding) slot = 0u;
        }
        max_s[0] = m0; max_s[1] = m1;
    } else if (hd == 512u && g_sz == 1u) {
        HVX_Vector q00, q01, q02, q03, q04, q05, q06, q07;
        hvx_pack_q512_hf((const HVX_Vector *)q_base, v_zero, &q00, &q01, &q02, &q03, &q04, &q05, &q06, &q07);
        float *sc0 = scores;
        float m0 = -1e30f;
        uint32_t slot = slot0;
        if (seq_len > 0u) {
            uint32_t w0 = seq_len < 8u ? seq_len : 8u;
            if (is_sliding && slot0 + w0 > kv_cap) w0 = kv_cap - slot0;
            l2fetch_1d(k_head_base + (size_t)slot0 * 512u, w0 * 1024u);
        }
        for (uint32_t t = 0; t < seq_len; t++) {
            if ((t & 7u) == 0u && t + 8u < seq_len) {
                uint32_t pf_slot = slot + 8u;
                if (is_sliding && pf_slot >= kv_cap) pf_slot -= kv_cap;
                uint32_t pf_n = (seq_len - (t + 8u)) < 8u ? (seq_len - (t + 8u)) : 8u;
                if (is_sliding && pf_slot + pf_n > kv_cap) pf_n = kv_cap - pf_slot;
                l2fetch_1d(k_head_base + (size_t)pf_slot * 512u, pf_n * 1024u);
            }
            const HVX_Vector *kh = (const HVX_Vector *)(k_head_base + (size_t)slot * 512u);
            HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(q00, kh[0]);
            HVX_Vector a0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
            p = Q6_Wqf32_vmpy_VhfVhf(q01, kh[1]); a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            p = Q6_Wqf32_vmpy_VhfVhf(q02, kh[2]); a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            p = Q6_Wqf32_vmpy_VhfVhf(q03, kh[3]); a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            p = Q6_Wqf32_vmpy_VhfVhf(q04, kh[4]); a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            p = Q6_Wqf32_vmpy_VhfVhf(q05, kh[5]); a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            p = Q6_Wqf32_vmpy_VhfVhf(q06, kh[6]); a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            p = Q6_Wqf32_vmpy_VhfVhf(q07, kh[7]); a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
            float d0 = hvx_reduce_qf32_scalar(a0) * attn_scale;
            sc0[t] = d0; if (d0 > m0) m0 = d0;
            if (++slot == kv_cap && is_sliding) slot = 0u;
        }
        max_s[0] = m0;
    } else if (hd == 512u && g_sz == 4u) {
        // 128-token (128 KB) L2-tiled 2+2 lockstep pass -> 4x K DRAM reuse with ZERO spills!
        uint32_t slot_tile = slot0;
        for (uint32_t t0 = 0; t0 < seq_len; t0 += 128u) {
            uint32_t t_end = (t0 + 128u < seq_len) ? (t0 + 128u) : seq_len;
            uint32_t slot_next = slot_tile;
            for (uint32_t pass = 0; pass < 2u; pass++) {
                uint32_t hb = pass << 1;
                HVX_Vector q00, q01, q02, q03, q04, q05, q06, q07;
                HVX_Vector q10, q11, q12, q13, q14, q15, q16, q17;
                hvx_pack_q512_hf((const HVX_Vector *)(q_base + (size_t)(hb + 0u) * 512u), v_zero, &q00, &q01, &q02, &q03, &q04, &q05, &q06, &q07);
                hvx_pack_q512_hf((const HVX_Vector *)(q_base + (size_t)(hb + 1u) * 512u), v_zero, &q10, &q11, &q12, &q13, &q14, &q15, &q16, &q17);
                float *sc0 = scores + (size_t)(hb + 0u) * scores_stride;
                float *sc1 = scores + (size_t)(hb + 1u) * scores_stride;
                float m0 = max_s[hb + 0u], m1 = max_s[hb + 1u];
                uint32_t slot = slot_tile;
                if (pass == 0u && t0 < t_end) {
                    uint32_t w0 = (t_end - t0) < 8u ? (t_end - t0) : 8u;
                    if (is_sliding && slot + w0 > kv_cap) w0 = kv_cap - slot;
                    l2fetch_1d(k_head_base + (size_t)slot * 512u, w0 * 1024u);
                }
                for (uint32_t t = t0; t < t_end; t++) {
                    if (pass == 0u && ((t - t0) & 7u) == 0u && t + 8u < t_end) {
                        uint32_t pf_slot = slot + 8u;
                        if (is_sliding && pf_slot >= kv_cap) pf_slot -= kv_cap;
                        uint32_t pf_n = (t_end - (t + 8u)) < 8u ? (t_end - (t + 8u)) : 8u;
                        if (is_sliding && pf_slot + pf_n > kv_cap) pf_n = kv_cap - pf_slot;
                        l2fetch_1d(k_head_base + (size_t)pf_slot * 512u, pf_n * 1024u);
                    }
                    const HVX_Vector *kh = (const HVX_Vector *)(k_head_base + (size_t)slot * 512u);
                    HVX_Vector kv = kh[0];
                    HVX_VectorPair p;
                    p = Q6_Wqf32_vmpy_VhfVhf(q00, kv); HVX_Vector a0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
                    p = Q6_Wqf32_vmpy_VhfVhf(q10, kv); HVX_Vector a1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
                    kv = kh[1];
                    p = Q6_Wqf32_vmpy_VhfVhf(q01, kv); a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
                    p = Q6_Wqf32_vmpy_VhfVhf(q11, kv); a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
                    kv = kh[2];
                    p = Q6_Wqf32_vmpy_VhfVhf(q02, kv); a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
                    p = Q6_Wqf32_vmpy_VhfVhf(q12, kv); a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
                    kv = kh[3];
                    p = Q6_Wqf32_vmpy_VhfVhf(q03, kv); a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
                    p = Q6_Wqf32_vmpy_VhfVhf(q13, kv); a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
                    kv = kh[4];
                    p = Q6_Wqf32_vmpy_VhfVhf(q04, kv); a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
                    p = Q6_Wqf32_vmpy_VhfVhf(q14, kv); a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
                    kv = kh[5];
                    p = Q6_Wqf32_vmpy_VhfVhf(q05, kv); a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
                    p = Q6_Wqf32_vmpy_VhfVhf(q15, kv); a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
                    kv = kh[6];
                    p = Q6_Wqf32_vmpy_VhfVhf(q06, kv); a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
                    p = Q6_Wqf32_vmpy_VhfVhf(q16, kv); a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
                    kv = kh[7];
                    p = Q6_Wqf32_vmpy_VhfVhf(q07, kv); a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
                    p = Q6_Wqf32_vmpy_VhfVhf(q17, kv); a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
                    float d0, d1;
                    hvx_reduce2_qf32_scaled(a0, a1, attn_scale, &d0, &d1);
                    sc0[t] = d0; if (d0 > m0) m0 = d0;
                    sc1[t] = d1; if (d1 > m1) m1 = d1;
                    if (++slot == kv_cap && is_sliding) slot = 0u;
                }
                max_s[hb + 0u] = m0; max_s[hb + 1u] = m1;
                slot_next = slot;
            }
            slot_tile = slot_next;
        }
    } else {
        uint32_t n_hf = hd >> 6;
        HVX_Vector q_hf_tmp[16] __attribute__((aligned(128)));
        for (uint32_t h = 0; h < g_sz; h++) {
            const HVX_Vector *qv = (const HVX_Vector *)(q_base + (size_t)h * hd);
            for (uint32_t i = 0; i < n_hf; i++) {
                HVX_Vector qe = Q6_Vqf32_vadd_VsfVsf(qv[(i << 1) + 0u], v_zero);
                HVX_Vector qo = Q6_Vqf32_vadd_VsfVsf(qv[(i << 1) + 1u], v_zero);
                q_hf_tmp[i] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(qo, qe));
            }
            float *sc = scores + (size_t)h * scores_stride;
            float mh = -1e30f;
            uint32_t slot = slot0;
            for (uint32_t t = 0; t < seq_len; t++) {
                const HVX_Vector *kh = (const HVX_Vector *)(k_head_base + (size_t)slot * hd);
                HVX_Vector a0 = v_zero;
                for (uint32_t i = 0; i < n_hf; i++) {
                    HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(q_hf_tmp[i], kh[i]);
                    HVX_Vector s = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
                    a0 = (i == 0u) ? s : Q6_Vqf32_vadd_Vqf32Vqf32(a0, s);
                }
                float d = hvx_reduce_qf32_scalar(a0) * attn_scale;
                sc[t] = d;
                if (d > mh) mh = d;
                if (++slot == kv_cap && is_sliding) slot = 0u;
            }
            max_s[h] = mh;
        }
    }

    // ========================================================================
    // Phase 2: Vectorized 32-Lane hvx_expf_fast Softmax (with P_SCALE=16384.0f)
    // ========================================================================
    for (uint32_t h = 0; h < g_sz; h++) {
        float *sc = scores + (size_t)h * scores_stride;
        HVX_Vector v_max = hvx_splat_f32(max_s[h]);
        HVX_Vector v_sum = v_zero;
        uint32_t t = 0u;
        for (; t + 32u <= seq_len; t += 32u) {
            HVX_Vector *sp = (HVX_Vector *)(sc + t);
            HVX_Vector diff = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(*sp, v_max));
            HVX_Vector ev = hvx_expf_fast(diff);
            *sp = ev;
            v_sum = Q6_Vqf32_vadd_Vqf32Vsf(v_sum, ev);
        }
        float sum_exp = hvx_reduce_qf32_scalar(v_sum);
        for (; t < seq_len; t++) {
            float e = dsp_expf_fast(sc[t] - max_s[h]);
            sc[t] = e;
            sum_exp += e;
        }
        float inv_sum = 16384.0f / sum_exp;
        HVX_Vector v_inv_sum = hvx_splat_f32(inv_sum);
        t = 0u;
        for (; t + 32u <= seq_len; t += 32u) {
            HVX_Vector *sp = (HVX_Vector *)(sc + t);
            *sp = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(*sp, v_inv_sum));
        }
        for (; t < seq_len; t++) sc[t] *= inv_sum;
    }

    // ========================================================================
    // Phase 3: P * V (Zero-Shuffle Vhf, Exact Zero-Skip, L2-Tiled Lockstep)
    // ========================================================================
    if (hd == 64u && g_sz == 5u) {
        const float *sc0 = scores;
        const float *sc1 = sc0 + scores_stride;
        const float *sc2 = sc1 + scores_stride;
        const float *sc3 = sc2 + scores_stride;
        const float *sc4 = sc3 + scores_stride;
        HVX_Vector o0_e0 = v_zero, o0_o0 = v_zero;
        HVX_Vector o1_e0 = v_zero, o1_o0 = v_zero;
        HVX_Vector o2_e0 = v_zero, o2_o0 = v_zero;
        HVX_Vector o3_e0 = v_zero, o3_o0 = v_zero;
        HVX_Vector o4_e0 = v_zero, o4_o0 = v_zero;
        uint32_t slot = slot0;
        if (seq_len > 0u) {
            uint32_t w0 = seq_len < 16u ? seq_len : 16u;
            if (is_sliding && slot0 + w0 > kv_cap) w0 = kv_cap - slot0;
            l2fetch_1d(v_head_base + (size_t)slot0 * 64u, w0 * 128u);
        }
        for (uint32_t s = 0; s < seq_len; s++) {
            if ((s & 15u) == 0u && s + 16u < seq_len) {
                uint32_t pf_n = (seq_len - (s + 16u)) < 16u ? (seq_len - (s + 16u)) : 16u;
                float m_pf = 0.0f;
                for (uint32_t k = 0; k < pf_n; k++) {
                    m_pf += sc0[s + 16u + k] + sc1[s + 16u + k] + sc2[s + 16u + k] + sc3[s + 16u + k] + sc4[s + 16u + k];
                }
                if (m_pf >= 6.1035156e-5f) {
                    uint32_t pf_slot = slot + 16u;
                    if (is_sliding && pf_slot >= kv_cap) pf_slot -= kv_cap;
                    if (is_sliding && pf_slot + pf_n > kv_cap) pf_n = kv_cap - pf_slot;
                    l2fetch_1d(v_head_base + (size_t)pf_slot * 64u, pf_n * 128u);
                }
            }
            uint16_t w0 = pv_weight_to_f16_bits(sc0[s]);
            uint16_t w1 = pv_weight_to_f16_bits(sc1[s]);
            uint16_t w2 = pv_weight_to_f16_bits(sc2[s]);
            uint16_t w3 = pv_weight_to_f16_bits(sc3[s]);
            uint16_t w4 = pv_weight_to_f16_bits(sc4[s]);
            if ((w0 | w1 | w2 | w3 | w4) != 0u) {
                HVX_Vector v0 = *(const HVX_Vector *)(v_head_base + (size_t)slot * 64u);
                HVX_VectorPair p;
                if (w0 != 0u) { p = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vsplat_R((int32_t)(uint32_t)w0), v0); o0_e0 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_e0, Q6_V_lo_W(p)); o0_o0 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_o0, Q6_V_hi_W(p)); }
                if (w1 != 0u) { p = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vsplat_R((int32_t)(uint32_t)w1), v0); o1_e0 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_e0, Q6_V_lo_W(p)); o1_o0 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_o0, Q6_V_hi_W(p)); }
                if (w2 != 0u) { p = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vsplat_R((int32_t)(uint32_t)w2), v0); o2_e0 = Q6_Vqf32_vadd_Vqf32Vqf32(o2_e0, Q6_V_lo_W(p)); o2_o0 = Q6_Vqf32_vadd_Vqf32Vqf32(o2_o0, Q6_V_hi_W(p)); }
                if (w3 != 0u) { p = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vsplat_R((int32_t)(uint32_t)w3), v0); o3_e0 = Q6_Vqf32_vadd_Vqf32Vqf32(o3_e0, Q6_V_lo_W(p)); o3_o0 = Q6_Vqf32_vadd_Vqf32Vqf32(o3_o0, Q6_V_hi_W(p)); }
                if (w4 != 0u) { p = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vsplat_R((int32_t)(uint32_t)w4), v0); o4_e0 = Q6_Vqf32_vadd_Vqf32Vqf32(o4_e0, Q6_V_lo_W(p)); o4_o0 = Q6_Vqf32_vadd_Vqf32Vqf32(o4_o0, Q6_V_hi_W(p)); }
            }
            if (++slot == kv_cap && is_sliding) slot = 0u;
        }
        hvx_attn_fp16_finalize_64(o0_e0, o0_o0, gate_base ? (gate_base +   0u) : NULL, (HVX_Vector *)(out_base +   0u));
        hvx_attn_fp16_finalize_64(o1_e0, o1_o0, gate_base ? (gate_base +  64u) : NULL, (HVX_Vector *)(out_base +  64u));
        hvx_attn_fp16_finalize_64(o2_e0, o2_o0, gate_base ? (gate_base + 128u) : NULL, (HVX_Vector *)(out_base + 128u));
        hvx_attn_fp16_finalize_64(o3_e0, o3_o0, gate_base ? (gate_base + 192u) : NULL, (HVX_Vector *)(out_base + 192u));
        hvx_attn_fp16_finalize_64(o4_e0, o4_o0, gate_base ? (gate_base + 256u) : NULL, (HVX_Vector *)(out_base + 256u));
    } else if (hd == 64u && g_sz == 4u) {
        const float *sc0 = scores;
        const float *sc1 = sc0 + scores_stride;
        const float *sc2 = sc1 + scores_stride;
        const float *sc3 = sc2 + scores_stride;
        HVX_Vector o0_e0 = v_zero, o0_o0 = v_zero;
        HVX_Vector o1_e0 = v_zero, o1_o0 = v_zero;
        HVX_Vector o2_e0 = v_zero, o2_o0 = v_zero;
        HVX_Vector o3_e0 = v_zero, o3_o0 = v_zero;
        uint32_t slot = slot0;
        if (seq_len > 0u) {
            uint32_t w0 = seq_len < 16u ? seq_len : 16u;
            if (is_sliding && slot0 + w0 > kv_cap) w0 = kv_cap - slot0;
            l2fetch_1d(v_head_base + (size_t)slot0 * 64u, w0 * 128u);
        }
        for (uint32_t s = 0; s < seq_len; s++) {
            if ((s & 15u) == 0u && s + 16u < seq_len) {
                uint32_t pf_n = (seq_len - (s + 16u)) < 16u ? (seq_len - (s + 16u)) : 16u;
                float m_pf = 0.0f;
                for (uint32_t k = 0; k < pf_n; k++) {
                    m_pf += sc0[s + 16u + k] + sc1[s + 16u + k] + sc2[s + 16u + k] + sc3[s + 16u + k];
                }
                if (m_pf >= 6.1035156e-5f) {
                    uint32_t pf_slot = slot + 16u;
                    if (is_sliding && pf_slot >= kv_cap) pf_slot -= kv_cap;
                    if (is_sliding && pf_slot + pf_n > kv_cap) pf_n = kv_cap - pf_slot;
                    l2fetch_1d(v_head_base + (size_t)pf_slot * 64u, pf_n * 128u);
                }
            }
            uint16_t w0 = pv_weight_to_f16_bits(sc0[s]);
            uint16_t w1 = pv_weight_to_f16_bits(sc1[s]);
            uint16_t w2 = pv_weight_to_f16_bits(sc2[s]);
            uint16_t w3 = pv_weight_to_f16_bits(sc3[s]);
            if ((w0 | w1 | w2 | w3) != 0u) {
                HVX_Vector v0 = *(const HVX_Vector *)(v_head_base + (size_t)slot * 64u);
                HVX_VectorPair p;
                if (w0 != 0u) { p = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vsplat_R((int32_t)(uint32_t)w0), v0); o0_e0 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_e0, Q6_V_lo_W(p)); o0_o0 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_o0, Q6_V_hi_W(p)); }
                if (w1 != 0u) { p = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vsplat_R((int32_t)(uint32_t)w1), v0); o1_e0 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_e0, Q6_V_lo_W(p)); o1_o0 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_o0, Q6_V_hi_W(p)); }
                if (w2 != 0u) { p = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vsplat_R((int32_t)(uint32_t)w2), v0); o2_e0 = Q6_Vqf32_vadd_Vqf32Vqf32(o2_e0, Q6_V_lo_W(p)); o2_o0 = Q6_Vqf32_vadd_Vqf32Vqf32(o2_o0, Q6_V_hi_W(p)); }
                if (w3 != 0u) { p = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vsplat_R((int32_t)(uint32_t)w3), v0); o3_e0 = Q6_Vqf32_vadd_Vqf32Vqf32(o3_e0, Q6_V_lo_W(p)); o3_o0 = Q6_Vqf32_vadd_Vqf32Vqf32(o3_o0, Q6_V_hi_W(p)); }
            }
            if (++slot == kv_cap && is_sliding) slot = 0u;
        }
        hvx_attn_fp16_finalize_64(o0_e0, o0_o0, gate_base ? (gate_base +   0u) : NULL, (HVX_Vector *)(out_base +   0u));
        hvx_attn_fp16_finalize_64(o1_e0, o1_o0, gate_base ? (gate_base +  64u) : NULL, (HVX_Vector *)(out_base +  64u));
        hvx_attn_fp16_finalize_64(o2_e0, o2_o0, gate_base ? (gate_base + 128u) : NULL, (HVX_Vector *)(out_base + 128u));
        hvx_attn_fp16_finalize_64(o3_e0, o3_o0, gate_base ? (gate_base + 192u) : NULL, (HVX_Vector *)(out_base + 192u));
    } else if (hd == 64u && g_sz == 2u) {
        const float *sc0 = scores;
        const float *sc1 = sc0 + scores_stride;
        HVX_Vector o0_e0 = v_zero, o0_o0 = v_zero;
        HVX_Vector o1_e0 = v_zero, o1_o0 = v_zero;
        uint32_t slot = slot0;
        if (seq_len > 0u) {
            uint32_t w0 = seq_len < 16u ? seq_len : 16u;
            if (is_sliding && slot0 + w0 > kv_cap) w0 = kv_cap - slot0;
            l2fetch_1d(v_head_base + (size_t)slot0 * 64u, w0 * 128u);
        }
        for (uint32_t s = 0; s < seq_len; s++) {
            if ((s & 15u) == 0u && s + 16u < seq_len) {
                uint32_t pf_n = (seq_len - (s + 16u)) < 16u ? (seq_len - (s + 16u)) : 16u;
                float m_pf = 0.0f;
                for (uint32_t k = 0; k < pf_n; k++) m_pf += sc0[s + 16u + k] + sc1[s + 16u + k];
                if (m_pf >= 6.1035156e-5f) {
                    uint32_t pf_slot = slot + 16u;
                    if (is_sliding && pf_slot >= kv_cap) pf_slot -= kv_cap;
                    if (is_sliding && pf_slot + pf_n > kv_cap) pf_n = kv_cap - pf_slot;
                    l2fetch_1d(v_head_base + (size_t)pf_slot * 64u, pf_n * 128u);
                }
            }
            uint16_t w0 = pv_weight_to_f16_bits(sc0[s]);
            uint16_t w1 = pv_weight_to_f16_bits(sc1[s]);
            if ((w0 | w1) != 0u) {
                HVX_Vector v0 = *(const HVX_Vector *)(v_head_base + (size_t)slot * 64u);
                HVX_VectorPair p;
                if (w0 != 0u) { p = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vsplat_R((int32_t)(uint32_t)w0), v0); o0_e0 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_e0, Q6_V_lo_W(p)); o0_o0 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_o0, Q6_V_hi_W(p)); }
                if (w1 != 0u) { p = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vsplat_R((int32_t)(uint32_t)w1), v0); o1_e0 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_e0, Q6_V_lo_W(p)); o1_o0 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_o0, Q6_V_hi_W(p)); }
            }
            if (++slot == kv_cap && is_sliding) slot = 0u;
        }
        hvx_attn_fp16_finalize_64(o0_e0, o0_o0, gate_base ? (gate_base +  0u) : NULL, (HVX_Vector *)(out_base +  0u));
        hvx_attn_fp16_finalize_64(o1_e0, o1_o0, gate_base ? (gate_base + 64u) : NULL, (HVX_Vector *)(out_base + 64u));
    } else if (hd == 64u && g_sz == 1u) {
        const float *sc0 = scores;
        HVX_Vector oe0 = v_zero, oo0 = v_zero;
        uint32_t slot = slot0;
        if (seq_len > 0u) {
            uint32_t w0 = seq_len < 16u ? seq_len : 16u;
            if (is_sliding && slot0 + w0 > kv_cap) w0 = kv_cap - slot0;
            l2fetch_1d(v_head_base + (size_t)slot0 * 64u, w0 * 128u);
        }
        for (uint32_t s = 0; s < seq_len; s++) {
            if ((s & 15u) == 0u && s + 16u < seq_len) {
                uint32_t pf_n = (seq_len - (s + 16u)) < 16u ? (seq_len - (s + 16u)) : 16u;
                float m_pf = 0.0f;
                for (uint32_t k = 0; k < pf_n; k++) m_pf += sc0[s + 16u + k];
                if (m_pf >= 6.1035156e-5f) {
                    uint32_t pf_slot = slot + 16u;
                    if (is_sliding && pf_slot >= kv_cap) pf_slot -= kv_cap;
                    if (is_sliding && pf_slot + pf_n > kv_cap) pf_n = kv_cap - pf_slot;
                    l2fetch_1d(v_head_base + (size_t)pf_slot * 64u, pf_n * 128u);
                }
            }
            uint16_t wh = pv_weight_to_f16_bits(sc0[s]);
            if (wh != 0u) {
                HVX_Vector vw = Q6_Vh_vsplat_R((int32_t)(uint32_t)wh);
                HVX_Vector v0 = *(const HVX_Vector *)(v_head_base + (size_t)slot * 64u);
                HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(vw, v0);
                oe0 = Q6_Vqf32_vadd_Vqf32Vqf32(oe0, Q6_V_lo_W(p));
                oo0 = Q6_Vqf32_vadd_Vqf32Vqf32(oo0, Q6_V_hi_W(p));
            }
            if (++slot == kv_cap && is_sliding) slot = 0u;
        }
        hvx_attn_fp16_finalize_64(oe0, oo0, gate_base, (HVX_Vector *)out_base);
    } else if (hd == 128u && g_sz == 4u) {
        const float *sc0 = scores;
        const float *sc1 = sc0 + scores_stride;
        const float *sc2 = sc1 + scores_stride;
        const float *sc3 = sc2 + scores_stride;
        HVX_Vector o0_e0 = v_zero, o0_o0 = v_zero, o0_e1 = v_zero, o0_o1 = v_zero;
        HVX_Vector o1_e0 = v_zero, o1_o0 = v_zero, o1_e1 = v_zero, o1_o1 = v_zero;
        HVX_Vector o2_e0 = v_zero, o2_o0 = v_zero, o2_e1 = v_zero, o2_o1 = v_zero;
        HVX_Vector o3_e0 = v_zero, o3_o0 = v_zero, o3_e1 = v_zero, o3_o1 = v_zero;
        uint32_t slot = slot0;
        if (seq_len > 0u) {
            uint32_t w0 = seq_len < 8u ? seq_len : 8u;
            if (is_sliding && slot0 + w0 > kv_cap) w0 = kv_cap - slot0;
            l2fetch_1d(v_head_base + (size_t)slot0 * 128u, w0 * 256u);
        }
        for (uint32_t s = 0; s < seq_len; s++) {
            if ((s & 7u) == 0u && s + 8u < seq_len) {
                uint32_t pf_n = (seq_len - (s + 8u)) < 8u ? (seq_len - (s + 8u)) : 8u;
                float m_pf = 0.0f;
                for (uint32_t k = 0; k < pf_n; k++) {
                    m_pf += sc0[s + 8u + k] + sc1[s + 8u + k] + sc2[s + 8u + k] + sc3[s + 8u + k];
                }
                if (m_pf >= 6.1035156e-5f) {
                    uint32_t pf_slot = slot + 8u;
                    if (is_sliding && pf_slot >= kv_cap) pf_slot -= kv_cap;
                    if (is_sliding && pf_slot + pf_n > kv_cap) pf_n = kv_cap - pf_slot;
                    l2fetch_1d(v_head_base + (size_t)pf_slot * 128u, pf_n * 256u);
                }
            }
            uint16_t w0 = pv_weight_to_f16_bits(sc0[s]);
            uint16_t w1 = pv_weight_to_f16_bits(sc1[s]);
            uint16_t w2 = pv_weight_to_f16_bits(sc2[s]);
            uint16_t w3 = pv_weight_to_f16_bits(sc3[s]);
            if ((w0 | w1 | w2 | w3) != 0u) {
                const HVX_Vector *vv = (const HVX_Vector *)(v_head_base + (size_t)slot * 128u);
                HVX_Vector v0 = vv[0], v1 = vv[1];
                HVX_VectorPair p;
                if (w0 != 0u) {
                    HVX_Vector vw = Q6_Vh_vsplat_R((int32_t)(uint32_t)w0);
                    p = Q6_Wqf32_vmpy_VhfVhf(vw, v0); o0_e0 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_e0, Q6_V_lo_W(p)); o0_o0 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_o0, Q6_V_hi_W(p));
                    p = Q6_Wqf32_vmpy_VhfVhf(vw, v1); o0_e1 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_e1, Q6_V_lo_W(p)); o0_o1 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_o1, Q6_V_hi_W(p));
                }
                if (w1 != 0u) {
                    HVX_Vector vw = Q6_Vh_vsplat_R((int32_t)(uint32_t)w1);
                    p = Q6_Wqf32_vmpy_VhfVhf(vw, v0); o1_e0 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_e0, Q6_V_lo_W(p)); o1_o0 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_o0, Q6_V_hi_W(p));
                    p = Q6_Wqf32_vmpy_VhfVhf(vw, v1); o1_e1 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_e1, Q6_V_lo_W(p)); o1_o1 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_o1, Q6_V_hi_W(p));
                }
                if (w2 != 0u) {
                    HVX_Vector vw = Q6_Vh_vsplat_R((int32_t)(uint32_t)w2);
                    p = Q6_Wqf32_vmpy_VhfVhf(vw, v0); o2_e0 = Q6_Vqf32_vadd_Vqf32Vqf32(o2_e0, Q6_V_lo_W(p)); o2_o0 = Q6_Vqf32_vadd_Vqf32Vqf32(o2_o0, Q6_V_hi_W(p));
                    p = Q6_Wqf32_vmpy_VhfVhf(vw, v1); o2_e1 = Q6_Vqf32_vadd_Vqf32Vqf32(o2_e1, Q6_V_lo_W(p)); o2_o1 = Q6_Vqf32_vadd_Vqf32Vqf32(o2_o1, Q6_V_hi_W(p));
                }
                if (w3 != 0u) {
                    HVX_Vector vw = Q6_Vh_vsplat_R((int32_t)(uint32_t)w3);
                    p = Q6_Wqf32_vmpy_VhfVhf(vw, v0); o3_e0 = Q6_Vqf32_vadd_Vqf32Vqf32(o3_e0, Q6_V_lo_W(p)); o3_o0 = Q6_Vqf32_vadd_Vqf32Vqf32(o3_o0, Q6_V_hi_W(p));
                    p = Q6_Wqf32_vmpy_VhfVhf(vw, v1); o3_e1 = Q6_Vqf32_vadd_Vqf32Vqf32(o3_e1, Q6_V_lo_W(p)); o3_o1 = Q6_Vqf32_vadd_Vqf32Vqf32(o3_o1, Q6_V_hi_W(p));
                }
            }
            if (++slot == kv_cap && is_sliding) slot = 0u;
        }
        hvx_attn_fp16_finalize_128(o0_e0, o0_o0, o0_e1, o0_o1, gate_base ? (gate_base +   0u) : NULL, (HVX_Vector *)(out_base +   0u));
        hvx_attn_fp16_finalize_128(o1_e0, o1_o0, o1_e1, o1_o1, gate_base ? (gate_base + 128u) : NULL, (HVX_Vector *)(out_base + 128u));
        hvx_attn_fp16_finalize_128(o2_e0, o2_o0, o2_e1, o2_o1, gate_base ? (gate_base + 256u) : NULL, (HVX_Vector *)(out_base + 256u));
        hvx_attn_fp16_finalize_128(o3_e0, o3_o0, o3_e1, o3_o1, gate_base ? (gate_base + 384u) : NULL, (HVX_Vector *)(out_base + 384u));
    } else if (hd == 128u && g_sz == 2u) {
        const float *sc0 = scores;
        const float *sc1 = sc0 + scores_stride;
        HVX_Vector o0_e0 = v_zero, o0_o0 = v_zero, o0_e1 = v_zero, o0_o1 = v_zero;
        HVX_Vector o1_e0 = v_zero, o1_o0 = v_zero, o1_e1 = v_zero, o1_o1 = v_zero;
        uint32_t slot = slot0;
        if (seq_len > 0u) {
            uint32_t w0 = seq_len < 8u ? seq_len : 8u;
            if (is_sliding && slot0 + w0 > kv_cap) w0 = kv_cap - slot0;
            l2fetch_1d(v_head_base + (size_t)slot0 * 128u, w0 * 256u);
        }
        for (uint32_t s = 0; s < seq_len; s++) {
            if ((s & 7u) == 0u && s + 8u < seq_len) {
                uint32_t pf_n = (seq_len - (s + 8u)) < 8u ? (seq_len - (s + 8u)) : 8u;
                float m_pf = 0.0f;
                for (uint32_t k = 0; k < pf_n; k++) m_pf += sc0[s + 8u + k] + sc1[s + 8u + k];
                if (m_pf >= 6.1035156e-5f) {
                    uint32_t pf_slot = slot + 8u;
                    if (is_sliding && pf_slot >= kv_cap) pf_slot -= kv_cap;
                    if (is_sliding && pf_slot + pf_n > kv_cap) pf_n = kv_cap - pf_slot;
                    l2fetch_1d(v_head_base + (size_t)pf_slot * 128u, pf_n * 256u);
                }
            }
            uint16_t w0 = pv_weight_to_f16_bits(sc0[s]);
            uint16_t w1 = pv_weight_to_f16_bits(sc1[s]);
            if ((w0 | w1) != 0u) {
                const HVX_Vector *vv = (const HVX_Vector *)(v_head_base + (size_t)slot * 128u);
                HVX_Vector v0 = vv[0], v1 = vv[1];
                HVX_VectorPair p;
                if (w0 != 0u) {
                    HVX_Vector vw = Q6_Vh_vsplat_R((int32_t)(uint32_t)w0);
                    p = Q6_Wqf32_vmpy_VhfVhf(vw, v0); o0_e0 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_e0, Q6_V_lo_W(p)); o0_o0 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_o0, Q6_V_hi_W(p));
                    p = Q6_Wqf32_vmpy_VhfVhf(vw, v1); o0_e1 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_e1, Q6_V_lo_W(p)); o0_o1 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_o1, Q6_V_hi_W(p));
                }
                if (w1 != 0u) {
                    HVX_Vector vw = Q6_Vh_vsplat_R((int32_t)(uint32_t)w1);
                    p = Q6_Wqf32_vmpy_VhfVhf(vw, v0); o1_e0 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_e0, Q6_V_lo_W(p)); o1_o0 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_o0, Q6_V_hi_W(p));
                    p = Q6_Wqf32_vmpy_VhfVhf(vw, v1); o1_e1 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_e1, Q6_V_lo_W(p)); o1_o1 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_o1, Q6_V_hi_W(p));
                }
            }
            if (++slot == kv_cap && is_sliding) slot = 0u;
        }
        hvx_attn_fp16_finalize_128(o0_e0, o0_o0, o0_e1, o0_o1, gate_base ? (gate_base +   0u) : NULL, (HVX_Vector *)(out_base +   0u));
        hvx_attn_fp16_finalize_128(o1_e0, o1_o0, o1_e1, o1_o1, gate_base ? (gate_base + 128u) : NULL, (HVX_Vector *)(out_base + 128u));
    } else if (hd == 128u && g_sz == 1u) {
        const float *sc0 = scores;
        HVX_Vector oe0 = v_zero, oo0 = v_zero, oe1 = v_zero, oo1 = v_zero;
        uint32_t slot = slot0;
        if (seq_len > 0u) {
            uint32_t w0 = seq_len < 8u ? seq_len : 8u;
            if (is_sliding && slot0 + w0 > kv_cap) w0 = kv_cap - slot0;
            l2fetch_1d(v_head_base + (size_t)slot0 * 128u, w0 * 256u);
        }
        for (uint32_t s = 0; s < seq_len; s++) {
            if ((s & 7u) == 0u && s + 8u < seq_len) {
                uint32_t pf_n = (seq_len - (s + 8u)) < 8u ? (seq_len - (s + 8u)) : 8u;
                float m_pf = 0.0f;
                for (uint32_t k = 0; k < pf_n; k++) m_pf += sc0[s + 8u + k];
                if (m_pf >= 6.1035156e-5f) {
                    uint32_t pf_slot = slot + 8u;
                    if (is_sliding && pf_slot >= kv_cap) pf_slot -= kv_cap;
                    if (is_sliding && pf_slot + pf_n > kv_cap) pf_n = kv_cap - pf_slot;
                    l2fetch_1d(v_head_base + (size_t)pf_slot * 128u, pf_n * 256u);
                }
            }
            uint16_t wh = pv_weight_to_f16_bits(sc0[s]);
            if (wh != 0u) {
                HVX_Vector vw = Q6_Vh_vsplat_R((int32_t)(uint32_t)wh);
                const HVX_Vector *vv = (const HVX_Vector *)(v_head_base + (size_t)slot * 128u);
                HVX_VectorPair p;
                p = Q6_Wqf32_vmpy_VhfVhf(vw, vv[0]); oe0 = Q6_Vqf32_vadd_Vqf32Vqf32(oe0, Q6_V_lo_W(p)); oo0 = Q6_Vqf32_vadd_Vqf32Vqf32(oo0, Q6_V_hi_W(p));
                p = Q6_Wqf32_vmpy_VhfVhf(vw, vv[1]); oe1 = Q6_Vqf32_vadd_Vqf32Vqf32(oe1, Q6_V_lo_W(p)); oo1 = Q6_Vqf32_vadd_Vqf32Vqf32(oo1, Q6_V_hi_W(p));
            }
            if (++slot == kv_cap && is_sliding) slot = 0u;
        }
        hvx_attn_fp16_finalize_128(oe0, oo0, oe1, oo1, gate_base, (HVX_Vector *)out_base);
    } else if (hd == 256u && g_sz == 1u) {
        const float *sc0 = scores;
        HVX_Vector oe0 = v_zero, oo0 = v_zero, oe1 = v_zero, oo1 = v_zero;
        HVX_Vector oe2 = v_zero, oo2 = v_zero, oe3 = v_zero, oo3 = v_zero;
        uint32_t slot = slot0;
        if (seq_len > 0u) {
            uint32_t w0 = seq_len < 8u ? seq_len : 8u;
            if (is_sliding && slot0 + w0 > kv_cap) w0 = kv_cap - slot0;
            l2fetch_1d(v_head_base + (size_t)slot0 * 256u, w0 * 512u);
        }
        for (uint32_t s = 0; s < seq_len; s++) {
            if ((s & 7u) == 0u && s + 8u < seq_len) {
                uint32_t pf_n = (seq_len - (s + 8u)) < 8u ? (seq_len - (s + 8u)) : 8u;
                float m_pf = 0.0f;
                for (uint32_t k = 0; k < pf_n; k++) m_pf += sc0[s + 8u + k];
                if (m_pf >= 6.1035156e-5f) {
                    uint32_t pf_slot = slot + 8u;
                    if (is_sliding && pf_slot >= kv_cap) pf_slot -= kv_cap;
                    if (is_sliding && pf_slot + pf_n > kv_cap) pf_n = kv_cap - pf_slot;
                    l2fetch_1d(v_head_base + (size_t)pf_slot * 256u, pf_n * 512u);
                }
            }
            uint16_t wh = pv_weight_to_f16_bits(sc0[s]);
            if (wh != 0u) {
                HVX_Vector vw = Q6_Vh_vsplat_R((int32_t)(uint32_t)wh);
                const HVX_Vector *vv = (const HVX_Vector *)(v_head_base + (size_t)slot * 256u);
                HVX_VectorPair p;
                p = Q6_Wqf32_vmpy_VhfVhf(vw, vv[0]); oe0 = Q6_Vqf32_vadd_Vqf32Vqf32(oe0, Q6_V_lo_W(p)); oo0 = Q6_Vqf32_vadd_Vqf32Vqf32(oo0, Q6_V_hi_W(p));
                p = Q6_Wqf32_vmpy_VhfVhf(vw, vv[1]); oe1 = Q6_Vqf32_vadd_Vqf32Vqf32(oe1, Q6_V_lo_W(p)); oo1 = Q6_Vqf32_vadd_Vqf32Vqf32(oo1, Q6_V_hi_W(p));
                p = Q6_Wqf32_vmpy_VhfVhf(vw, vv[2]); oe2 = Q6_Vqf32_vadd_Vqf32Vqf32(oe2, Q6_V_lo_W(p)); oo2 = Q6_Vqf32_vadd_Vqf32Vqf32(oo2, Q6_V_hi_W(p));
                p = Q6_Wqf32_vmpy_VhfVhf(vw, vv[3]); oe3 = Q6_Vqf32_vadd_Vqf32Vqf32(oe3, Q6_V_lo_W(p)); oo3 = Q6_Vqf32_vadd_Vqf32Vqf32(oo3, Q6_V_hi_W(p));
            }
            if (++slot == kv_cap && is_sliding) slot = 0u;
        }
        hvx_attn_fp16_finalize_256(oe0, oo0, oe1, oo1, oe2, oo2, oe3, oo3, gate_base, (HVX_Vector *)out_base);
    } else if (hd == 256u && g_sz == 2u) {
        const float *sc0 = scores;
        const float *sc1 = sc0 + scores_stride;
        HVX_Vector o0_e0 = v_zero, o0_o0 = v_zero, o0_e1 = v_zero, o0_o1 = v_zero;
        HVX_Vector o0_e2 = v_zero, o0_o2 = v_zero, o0_e3 = v_zero, o0_o3 = v_zero;
        HVX_Vector o1_e0 = v_zero, o1_o0 = v_zero, o1_e1 = v_zero, o1_o1 = v_zero;
        HVX_Vector o1_e2 = v_zero, o1_o2 = v_zero, o1_e3 = v_zero, o1_o3 = v_zero;
        uint32_t slot = slot0;
        if (seq_len > 0u) {
            uint32_t w0 = seq_len < 8u ? seq_len : 8u;
            if (is_sliding && slot0 + w0 > kv_cap) w0 = kv_cap - slot0;
            l2fetch_1d(v_head_base + (size_t)slot0 * 256u, w0 * 512u);
        }
        for (uint32_t s = 0; s < seq_len; s++) {
            if ((s & 7u) == 0u && s + 8u < seq_len) {
                uint32_t pf_n = (seq_len - (s + 8u)) < 8u ? (seq_len - (s + 8u)) : 8u;
                float m_pf = 0.0f;
                for (uint32_t k = 0; k < pf_n; k++) m_pf += sc0[s + 8u + k] + sc1[s + 8u + k];
                if (m_pf >= 6.1035156e-5f) {
                    uint32_t pf_slot = slot + 8u;
                    if (is_sliding && pf_slot >= kv_cap) pf_slot -= kv_cap;
                    if (is_sliding && pf_slot + pf_n > kv_cap) pf_n = kv_cap - pf_slot;
                    l2fetch_1d(v_head_base + (size_t)pf_slot * 256u, pf_n * 512u);
                }
            }
            uint16_t w0 = pv_weight_to_f16_bits(sc0[s]);
            uint16_t w1 = pv_weight_to_f16_bits(sc1[s]);
            if ((w0 | w1) != 0u) {
                const HVX_Vector *vv = (const HVX_Vector *)(v_head_base + (size_t)slot * 256u);
                HVX_Vector v0 = vv[0], v1 = vv[1], v2 = vv[2], v3 = vv[3];
                if (w0 != 0u) {
                    HVX_Vector vw0 = Q6_Vh_vsplat_R((int32_t)(uint32_t)w0);
                    HVX_VectorPair p;
                    p = Q6_Wqf32_vmpy_VhfVhf(vw0, v0); o0_e0 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_e0, Q6_V_lo_W(p)); o0_o0 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_o0, Q6_V_hi_W(p));
                    p = Q6_Wqf32_vmpy_VhfVhf(vw0, v1); o0_e1 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_e1, Q6_V_lo_W(p)); o0_o1 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_o1, Q6_V_hi_W(p));
                    p = Q6_Wqf32_vmpy_VhfVhf(vw0, v2); o0_e2 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_e2, Q6_V_lo_W(p)); o0_o2 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_o2, Q6_V_hi_W(p));
                    p = Q6_Wqf32_vmpy_VhfVhf(vw0, v3); o0_e3 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_e3, Q6_V_lo_W(p)); o0_o3 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_o3, Q6_V_hi_W(p));
                }
                if (w1 != 0u) {
                    HVX_Vector vw1 = Q6_Vh_vsplat_R((int32_t)(uint32_t)w1);
                    HVX_VectorPair p;
                    p = Q6_Wqf32_vmpy_VhfVhf(vw1, v0); o1_e0 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_e0, Q6_V_lo_W(p)); o1_o0 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_o0, Q6_V_hi_W(p));
                    p = Q6_Wqf32_vmpy_VhfVhf(vw1, v1); o1_e1 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_e1, Q6_V_lo_W(p)); o1_o1 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_o1, Q6_V_hi_W(p));
                    p = Q6_Wqf32_vmpy_VhfVhf(vw1, v2); o1_e2 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_e2, Q6_V_lo_W(p)); o1_o2 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_o2, Q6_V_hi_W(p));
                    p = Q6_Wqf32_vmpy_VhfVhf(vw1, v3); o1_e3 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_e3, Q6_V_lo_W(p)); o1_o3 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_o3, Q6_V_hi_W(p));
                }
            }
            if (++slot == kv_cap && is_sliding) slot = 0u;
        }
        hvx_attn_fp16_finalize_256(o0_e0, o0_o0, o0_e1, o0_o1, o0_e2, o0_o2, o0_e3, o0_o3, gate_base ? (gate_base +   0u) : NULL, (HVX_Vector *)(out_base +   0u));
        hvx_attn_fp16_finalize_256(o1_e0, o1_o0, o1_e1, o1_o1, o1_e2, o1_o2, o1_e3, o1_o3, gate_base ? (gate_base + 256u) : NULL, (HVX_Vector *)(out_base + 256u));
    } else if (hd == 256u && g_sz == 4u) {
        // 256-slot (128 KB) L2-tiled 2+2 lockstep P*V -> 4x V DRAM reuse, ZERO stack spills!
        uint32_t slot_tile = slot0;
        for (uint32_t s0 = 0; s0 < seq_len; s0 += 256u) {
            uint32_t s_end = (s0 + 256u < seq_len) ? (s0 + 256u) : seq_len;
            uint32_t is_last = (s_end == seq_len);
            uint32_t slot_next = slot_tile;
            for (uint32_t pass = 0; pass < 2u; pass++) {
                uint32_t hb = pass << 1;
                const float *sc0 = scores + (size_t)(hb + 0u) * scores_stride;
                const float *sc1 = scores + (size_t)(hb + 1u) * scores_stride;
                HVX_Vector *oh0 = (HVX_Vector *)(out_base + (size_t)(hb + 0u) * 256u);
                HVX_Vector *oh1 = (HVX_Vector *)(out_base + (size_t)(hb + 1u) * 256u);
                HVX_Vector o0_e0, o0_o0, o0_e1, o0_o1, o0_e2, o0_o2, o0_e3, o0_o3;
                HVX_Vector o1_e0, o1_o0, o1_e1, o1_o1, o1_e2, o1_o2, o1_e3, o1_o3;
                if (s0 == 0u) {
                    o0_e0 = v_zero; o0_o0 = v_zero; o0_e1 = v_zero; o0_o1 = v_zero;
                    o0_e2 = v_zero; o0_o2 = v_zero; o0_e3 = v_zero; o0_o3 = v_zero;
                    o1_e0 = v_zero; o1_o0 = v_zero; o1_e1 = v_zero; o1_o1 = v_zero;
                    o1_e2 = v_zero; o1_o2 = v_zero; o1_e3 = v_zero; o1_o3 = v_zero;
                } else {
                    o0_e0 = oh0[0]; o0_o0 = oh0[1]; o0_e1 = oh0[2]; o0_o1 = oh0[3];
                    o0_e2 = oh0[4]; o0_o2 = oh0[5]; o0_e3 = oh0[6]; o0_o3 = oh0[7];
                    o1_e0 = oh1[0]; o1_o0 = oh1[1]; o1_e1 = oh1[2]; o1_o1 = oh1[3];
                    o1_e2 = oh1[4]; o1_o2 = oh1[5]; o1_e3 = oh1[6]; o1_o3 = oh1[7];
                }
                uint32_t slot = slot_tile;
                if (pass == 0u && s0 < s_end) {
                    uint32_t w0 = (s_end - s0) < 8u ? (s_end - s0) : 8u;
                    if (is_sliding && slot + w0 > kv_cap) w0 = kv_cap - slot;
                    l2fetch_1d(v_head_base + (size_t)slot * 256u, w0 * 512u);
                }
                for (uint32_t s = s0; s < s_end; s++) {
                    if (pass == 0u && ((s - s0) & 7u) == 0u && s + 8u < s_end) {
                        uint32_t pf_n = (s_end - (s + 8u)) < 8u ? (s_end - (s + 8u)) : 8u;
                        float m_pf = 0.0f;
                        const float *sc2 = scores + (size_t)2u * scores_stride;
                        const float *sc3 = scores + (size_t)3u * scores_stride;
                        for (uint32_t k = 0; k < pf_n; k++) {
                            m_pf += sc0[s + 8u + k] + sc1[s + 8u + k] + sc2[s + 8u + k] + sc3[s + 8u + k];
                        }
                        if (m_pf >= 6.1035156e-5f) {
                            uint32_t pf_slot = slot + 8u;
                            if (is_sliding && pf_slot >= kv_cap) pf_slot -= kv_cap;
                            if (is_sliding && pf_slot + pf_n > kv_cap) pf_n = kv_cap - pf_slot;
                            l2fetch_1d(v_head_base + (size_t)pf_slot * 256u, pf_n * 512u);
                        }
                    }
                    uint16_t w0 = pv_weight_to_f16_bits(sc0[s]);
                    uint16_t w1 = pv_weight_to_f16_bits(sc1[s]);
                    if ((w0 | w1) != 0u) {
                        const HVX_Vector *vv = (const HVX_Vector *)(v_head_base + (size_t)slot * 256u);
                        HVX_Vector v0 = vv[0], v1 = vv[1], v2 = vv[2], v3 = vv[3];
                        if (w0 != 0u) {
                            HVX_Vector vw0 = Q6_Vh_vsplat_R((int32_t)(uint32_t)w0);
                            HVX_VectorPair p;
                            p = Q6_Wqf32_vmpy_VhfVhf(vw0, v0); o0_e0 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_e0, Q6_V_lo_W(p)); o0_o0 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_o0, Q6_V_hi_W(p));
                            p = Q6_Wqf32_vmpy_VhfVhf(vw0, v1); o0_e1 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_e1, Q6_V_lo_W(p)); o0_o1 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_o1, Q6_V_hi_W(p));
                            p = Q6_Wqf32_vmpy_VhfVhf(vw0, v2); o0_e2 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_e2, Q6_V_lo_W(p)); o0_o2 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_o2, Q6_V_hi_W(p));
                            p = Q6_Wqf32_vmpy_VhfVhf(vw0, v3); o0_e3 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_e3, Q6_V_lo_W(p)); o0_o3 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_o3, Q6_V_hi_W(p));
                        }
                        if (w1 != 0u) {
                            HVX_Vector vw1 = Q6_Vh_vsplat_R((int32_t)(uint32_t)w1);
                            HVX_VectorPair p;
                            p = Q6_Wqf32_vmpy_VhfVhf(vw1, v0); o1_e0 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_e0, Q6_V_lo_W(p)); o1_o0 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_o0, Q6_V_hi_W(p));
                            p = Q6_Wqf32_vmpy_VhfVhf(vw1, v1); o1_e1 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_e1, Q6_V_lo_W(p)); o1_o1 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_o1, Q6_V_hi_W(p));
                            p = Q6_Wqf32_vmpy_VhfVhf(vw1, v2); o1_e2 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_e2, Q6_V_lo_W(p)); o1_o2 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_o2, Q6_V_hi_W(p));
                            p = Q6_Wqf32_vmpy_VhfVhf(vw1, v3); o1_e3 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_e3, Q6_V_lo_W(p)); o1_o3 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_o3, Q6_V_hi_W(p));
                        }
                    }
                    if (++slot == kv_cap && is_sliding) slot = 0u;
                }
                if (is_last) {
                    hvx_attn_fp16_finalize_256(o0_e0, o0_o0, o0_e1, o0_o1, o0_e2, o0_o2, o0_e3, o0_o3, gate_base ? (gate_base + (size_t)(hb + 0u) * 256u) : NULL, oh0);
                    hvx_attn_fp16_finalize_256(o1_e0, o1_o0, o1_e1, o1_o1, o1_e2, o1_o2, o1_e3, o1_o3, gate_base ? (gate_base + (size_t)(hb + 1u) * 256u) : NULL, oh1);
                } else {
                    oh0[0] = o0_e0; oh0[1] = o0_o0; oh0[2] = o0_e1; oh0[3] = o0_o1;
                    oh0[4] = o0_e2; oh0[5] = o0_o2; oh0[6] = o0_e3; oh0[7] = o0_o3;
                    oh1[0] = o1_e0; oh1[1] = o1_o0; oh1[2] = o1_e1; oh1[3] = o1_o1;
                    oh1[4] = o1_e2; oh1[5] = o1_o2; oh1[6] = o1_e3; oh1[7] = o1_o3;
                }
                slot_next = slot;
            }
            slot_tile = slot_next;
        }
    } else if (hd == 512u && g_sz == 1u) {
        const float *sc0 = scores;
        HVX_Vector oe0 = v_zero, oo0 = v_zero, oe1 = v_zero, oo1 = v_zero;
        HVX_Vector oe2 = v_zero, oo2 = v_zero, oe3 = v_zero, oo3 = v_zero;
        HVX_Vector oe4 = v_zero, oo4 = v_zero, oe5 = v_zero, oo5 = v_zero;
        HVX_Vector oe6 = v_zero, oo6 = v_zero, oe7 = v_zero, oo7 = v_zero;
        uint32_t slot = slot0;
        if (seq_len > 0u) {
            uint32_t w0 = seq_len < 8u ? seq_len : 8u;
            if (is_sliding && slot0 + w0 > kv_cap) w0 = kv_cap - slot0;
            l2fetch_1d(v_head_base + (size_t)slot0 * 512u, w0 * 1024u);
        }
        for (uint32_t s = 0; s < seq_len; s++) {
            if ((s & 7u) == 0u && s + 8u < seq_len) {
                uint32_t pf_n = (seq_len - (s + 8u)) < 8u ? (seq_len - (s + 8u)) : 8u;
                float m_pf = 0.0f;
                for (uint32_t k = 0; k < pf_n; k++) m_pf += sc0[s + 8u + k];
                if (m_pf >= 6.1035156e-5f) {
                    uint32_t pf_slot = slot + 8u;
                    if (is_sliding && pf_slot >= kv_cap) pf_slot -= kv_cap;
                    if (is_sliding && pf_slot + pf_n > kv_cap) pf_n = kv_cap - pf_slot;
                    l2fetch_1d(v_head_base + (size_t)pf_slot * 512u, pf_n * 1024u);
                }
            }
            uint16_t wh = pv_weight_to_f16_bits(sc0[s]);
            if (wh != 0u) {
                HVX_Vector vw = Q6_Vh_vsplat_R((int32_t)(uint32_t)wh);
                const HVX_Vector *vv = (const HVX_Vector *)(v_head_base + (size_t)slot * 512u);
                HVX_VectorPair p;
                p = Q6_Wqf32_vmpy_VhfVhf(vw, vv[0]); oe0 = Q6_Vqf32_vadd_Vqf32Vqf32(oe0, Q6_V_lo_W(p)); oo0 = Q6_Vqf32_vadd_Vqf32Vqf32(oo0, Q6_V_hi_W(p));
                p = Q6_Wqf32_vmpy_VhfVhf(vw, vv[1]); oe1 = Q6_Vqf32_vadd_Vqf32Vqf32(oe1, Q6_V_lo_W(p)); oo1 = Q6_Vqf32_vadd_Vqf32Vqf32(oo1, Q6_V_hi_W(p));
                p = Q6_Wqf32_vmpy_VhfVhf(vw, vv[2]); oe2 = Q6_Vqf32_vadd_Vqf32Vqf32(oe2, Q6_V_lo_W(p)); oo2 = Q6_Vqf32_vadd_Vqf32Vqf32(oo2, Q6_V_hi_W(p));
                p = Q6_Wqf32_vmpy_VhfVhf(vw, vv[3]); oe3 = Q6_Vqf32_vadd_Vqf32Vqf32(oe3, Q6_V_lo_W(p)); oo3 = Q6_Vqf32_vadd_Vqf32Vqf32(oo3, Q6_V_hi_W(p));
                p = Q6_Wqf32_vmpy_VhfVhf(vw, vv[4]); oe4 = Q6_Vqf32_vadd_Vqf32Vqf32(oe4, Q6_V_lo_W(p)); oo4 = Q6_Vqf32_vadd_Vqf32Vqf32(oo4, Q6_V_hi_W(p));
                p = Q6_Wqf32_vmpy_VhfVhf(vw, vv[5]); oe5 = Q6_Vqf32_vadd_Vqf32Vqf32(oe5, Q6_V_lo_W(p)); oo5 = Q6_Vqf32_vadd_Vqf32Vqf32(oo5, Q6_V_hi_W(p));
                p = Q6_Wqf32_vmpy_VhfVhf(vw, vv[6]); oe6 = Q6_Vqf32_vadd_Vqf32Vqf32(oe6, Q6_V_lo_W(p)); oo6 = Q6_Vqf32_vadd_Vqf32Vqf32(oo6, Q6_V_hi_W(p));
                p = Q6_Wqf32_vmpy_VhfVhf(vw, vv[7]); oe7 = Q6_Vqf32_vadd_Vqf32Vqf32(oe7, Q6_V_lo_W(p)); oo7 = Q6_Vqf32_vadd_Vqf32Vqf32(oo7, Q6_V_hi_W(p));
            }
            if (++slot == kv_cap && is_sliding) slot = 0u;
        }
        hvx_attn_fp16_finalize_512(
            oe0, oo0, oe1, oo1, oe2, oo2, oe3, oo3,
            oe4, oo4, oe5, oo5, oe6, oo6, oe7, oo7,
            gate_base, (HVX_Vector *)out_base
        );
    } else if (hd == 512u) {
        // 128-slot (128 KB) L2-tiled P*V across g_sz (2 or 4) heads -> 16 O regs (ZERO spills, L2-hot V!)
        uint32_t slot_tile = slot0;
        for (uint32_t s0 = 0; s0 < seq_len; s0 += 128u) {
            uint32_t s_end = (s0 + 128u < seq_len) ? (s0 + 128u) : seq_len;
            uint32_t is_last = (s_end == seq_len);
            uint32_t slot_next = slot_tile;
            for (uint32_t h = 0; h < g_sz; h++) {
                const float *sc = scores + (size_t)h * scores_stride;
                HVX_Vector *oh = (HVX_Vector *)(out_base + (size_t)h * 512u);
                HVX_Vector oe0, oo0, oe1, oo1, oe2, oo2, oe3, oo3;
                HVX_Vector oe4, oo4, oe5, oo5, oe6, oo6, oe7, oo7;
                if (s0 == 0u) {
                    oe0 = v_zero; oo0 = v_zero; oe1 = v_zero; oo1 = v_zero;
                    oe2 = v_zero; oo2 = v_zero; oe3 = v_zero; oo3 = v_zero;
                    oe4 = v_zero; oo4 = v_zero; oe5 = v_zero; oo5 = v_zero;
                    oe6 = v_zero; oo6 = v_zero; oe7 = v_zero; oo7 = v_zero;
                } else {
                    oe0 = oh[0];  oo0 = oh[1];  oe1 = oh[2];  oo1 = oh[3];
                    oe2 = oh[4];  oo2 = oh[5];  oe3 = oh[6];  oo3 = oh[7];
                    oe4 = oh[8];  oo4 = oh[9];  oe5 = oh[10]; oo5 = oh[11];
                    oe6 = oh[12]; oo6 = oh[13]; oe7 = oh[14]; oo7 = oh[15];
                }
                uint32_t slot = slot_tile;
                if (h == 0u && s0 < s_end) {
                    uint32_t w0 = (s_end - s0) < 8u ? (s_end - s0) : 8u;
                    if (is_sliding && slot + w0 > kv_cap) w0 = kv_cap - slot;
                    l2fetch_1d(v_head_base + (size_t)slot * 512u, w0 * 1024u);
                }
                for (uint32_t s = s0; s < s_end; s++) {
                    if (h == 0u && ((s - s0) & 7u) == 0u && s + 8u < s_end) {
                        uint32_t pf_n = (s_end - (s + 8u)) < 8u ? (s_end - (s + 8u)) : 8u;
                        float m_pf = 0.0f;
                        for (uint32_t hh = 0; hh < g_sz; hh++) {
                            const float *sh = scores + (size_t)hh * scores_stride + s + 8u;
                            for (uint32_t k = 0; k < pf_n; k++) m_pf += sh[k];
                        }
                        if (m_pf >= 6.1035156e-5f) {
                            uint32_t pf_slot = slot + 8u;
                            if (is_sliding && pf_slot >= kv_cap) pf_slot -= kv_cap;
                            if (is_sliding && pf_slot + pf_n > kv_cap) pf_n = kv_cap - pf_slot;
                            l2fetch_1d(v_head_base + (size_t)pf_slot * 512u, pf_n * 1024u);
                        }
                    }
                    uint16_t wh = pv_weight_to_f16_bits(sc[s]);
                    if (wh != 0u) {
                        HVX_Vector vw = Q6_Vh_vsplat_R((int32_t)(uint32_t)wh);
                        const HVX_Vector *vv = (const HVX_Vector *)(v_head_base + (size_t)slot * 512u);
                        HVX_VectorPair p;
                        p = Q6_Wqf32_vmpy_VhfVhf(vw, vv[0]); oe0 = Q6_Vqf32_vadd_Vqf32Vqf32(oe0, Q6_V_lo_W(p)); oo0 = Q6_Vqf32_vadd_Vqf32Vqf32(oo0, Q6_V_hi_W(p));
                        p = Q6_Wqf32_vmpy_VhfVhf(vw, vv[1]); oe1 = Q6_Vqf32_vadd_Vqf32Vqf32(oe1, Q6_V_lo_W(p)); oo1 = Q6_Vqf32_vadd_Vqf32Vqf32(oo1, Q6_V_hi_W(p));
                        p = Q6_Wqf32_vmpy_VhfVhf(vw, vv[2]); oe2 = Q6_Vqf32_vadd_Vqf32Vqf32(oe2, Q6_V_lo_W(p)); oo2 = Q6_Vqf32_vadd_Vqf32Vqf32(oo2, Q6_V_hi_W(p));
                        p = Q6_Wqf32_vmpy_VhfVhf(vw, vv[3]); oe3 = Q6_Vqf32_vadd_Vqf32Vqf32(oe3, Q6_V_lo_W(p)); oo3 = Q6_Vqf32_vadd_Vqf32Vqf32(oo3, Q6_V_hi_W(p));
                        p = Q6_Wqf32_vmpy_VhfVhf(vw, vv[4]); oe4 = Q6_Vqf32_vadd_Vqf32Vqf32(oe4, Q6_V_lo_W(p)); oo4 = Q6_Vqf32_vadd_Vqf32Vqf32(oo4, Q6_V_hi_W(p));
                        p = Q6_Wqf32_vmpy_VhfVhf(vw, vv[5]); oe5 = Q6_Vqf32_vadd_Vqf32Vqf32(oe5, Q6_V_lo_W(p)); oo5 = Q6_Vqf32_vadd_Vqf32Vqf32(oo5, Q6_V_hi_W(p));
                        p = Q6_Wqf32_vmpy_VhfVhf(vw, vv[6]); oe6 = Q6_Vqf32_vadd_Vqf32Vqf32(oe6, Q6_V_lo_W(p)); oo6 = Q6_Vqf32_vadd_Vqf32Vqf32(oo6, Q6_V_hi_W(p));
                        p = Q6_Wqf32_vmpy_VhfVhf(vw, vv[7]); oe7 = Q6_Vqf32_vadd_Vqf32Vqf32(oe7, Q6_V_lo_W(p)); oo7 = Q6_Vqf32_vadd_Vqf32Vqf32(oo7, Q6_V_hi_W(p));
                    }
                    if (++slot == kv_cap && is_sliding) slot = 0u;
                }
                if (is_last) {
                    hvx_attn_fp16_finalize_512(
                        oe0, oo0, oe1, oo1, oe2, oo2, oe3, oo3,
                        oe4, oo4, oe5, oo5, oe6, oo6, oe7, oo7,
                        gate_base ? (gate_base + (size_t)h * 512u) : NULL, oh
                    );
                } else {
                    oh[0]  = oe0; oh[1]  = oo0; oh[2]  = oe1; oh[3]  = oo1;
                    oh[4]  = oe2; oh[5]  = oo2; oh[6]  = oe3; oh[7]  = oo3;
                    oh[8]  = oe4; oh[9]  = oo4; oh[10] = oe5; oh[11] = oo5;
                    oh[12] = oe6; oh[13] = oo6; oh[14] = oe7; oh[15] = oo7;
                }
                slot_next = slot;
            }
            slot_tile = slot_next;
        }
    } else {
        uint32_t n_hf = hd >> 6;
        uint32_t n_vec = hd >> 5;
        for (uint32_t h = 0; h < g_sz; h++) {
            const float *sc = scores + (size_t)h * scores_stride;
            HVX_Vector *oh = (HVX_Vector *)(out_base + (size_t)h * hd);
            for (uint32_t v = 0; v < n_vec; v++) oh[v] = v_zero;
            uint32_t slot = slot0;
            for (uint32_t s = 0; s < seq_len; s++) {
                uint16_t wh = pv_weight_to_f16_bits(sc[s]);
                if (wh != 0u) {
                    HVX_Vector vw = Q6_Vh_vsplat_R((int32_t)(uint32_t)wh);
                    const HVX_Vector *vv = (const HVX_Vector *)(v_head_base + (size_t)slot * hd);
                    for (uint32_t i = 0; i < n_hf; i++) {
                        HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(vw, vv[i]);
                        oh[(i << 1) + 0u] = Q6_Vqf32_vadd_Vqf32Vqf32(oh[(i << 1) + 0u], Q6_V_lo_W(p));
                        oh[(i << 1) + 1u] = Q6_Vqf32_vadd_Vqf32Vqf32(oh[(i << 1) + 1u], Q6_V_hi_W(p));
                    }
                }
                if (++slot == kv_cap && is_sliding) slot = 0u;
            }
            HVX_Vector v_unscale = hvx_splat_f32(1.0f / 16384.0f);
            const HVX_Vector *gh = gate_base ? (const HVX_Vector *)(gate_base + (size_t)h * hd) : NULL;
            for (uint32_t v = 0; v < n_vec; v++) {
                HVX_Vector ov = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oh[v]), v_unscale));
                if (gh) ov = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ov, hvx_sigmoid_fast(gh[v])));
                oh[v] = ov;
            }
        }
    }
    (void)slot_bytes;
}

__attribute__((noinline))
static void run_attn_slice(uint32_t tid) {
    const attn_job_t *aj = &g_ctx.attn_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t n_heads = aj->n_heads;
    uint32_t hd = aj->hd;
    float *scores = aj->scores_base + (size_t)tid * 16384u;

    if (aj->kv_fmt == KV_FMT_Q8) {
        uint32_t n_kv = aj->n_kv;
        uint32_t G = n_heads / n_kv;
        uint32_t seq_len = aj->seq_len;

        uint32_t g_sz = 1u;
        if (G == 5u && (n_heads / 5u) >= nt) {
            g_sz = 5u;
        } else if ((G & 3u) == 0u && (n_heads >> 2) >= nt) {
            g_sz = 4u;
        } else if ((G & 1u) == 0u && (n_heads >> 1) >= nt) {
            g_sz = 2u;
        }
        uint32_t n_groups = n_heads / g_sz;
        uint32_t chunk = (n_groups + nt - 1u) / nt;
        uint32_t grp0 = tid * chunk;
        uint32_t grp1 = grp0 + chunk;
        if (grp0 >= n_groups) return;
        if (grp1 > n_groups) grp1 = n_groups;

        uint32_t sub_per_kv = G / g_sz;
        uint32_t kvh = grp0 / sub_per_kv;
        uint32_t sub = grp0 - kvh * sub_per_kv;
        size_t sc_off = kv_q8_scale_offset(n_kv, aj->kv_capacity, hd);
        uint32_t n_grp = hd >> 5;
        const int8_t   *kv_k_q  = (const int8_t *)aj->kv_k_base;
        const uint16_t *kv_k_sc = (const uint16_t *)((const uint8_t *)aj->kv_k_base + sc_off);
        const int8_t   *kv_v_q  = (const int8_t *)aj->kv_v_base;
        const uint16_t *kv_v_sc = (const uint16_t *)((const uint8_t *)aj->kv_v_base + sc_off);

        for (uint32_t grp = grp0; grp < grp1; grp++) {
            uint32_t head0 = grp * g_sz;
            size_t head_slot_off = (size_t)kvh * aj->kv_capacity;
            hvx_attn_gqa_q8(
                aj->q_buf + (size_t)head0 * hd,
                kv_k_q  + head_slot_off * hd,
                kv_k_sc + head_slot_off * n_grp,
                kv_v_q  + head_slot_off * hd,
                kv_v_sc + head_slot_off * n_grp,
                aj->gate_buf ? (aj->gate_buf + (size_t)head0 * hd) : NULL,
                aj->attn_out + (size_t)head0 * hd,
                scores,
                aj->attn_scale,
                g_sz,
                hd,
                aj->kv_capacity,
                aj->is_sliding,
                aj->start_pos,
                seq_len
            );
            if (aj->head_gate_buf != NULL) {
                uint32_t hd_v = hd >> 5;
                for (uint32_t g = 0u; g < g_sz; g++) {
                    HVX_Vector vg = hvx_splat_f32(dsp_sigmoid(aj->head_gate_buf[head0 + g]));
                    HVX_Vector *ov = (HVX_Vector *)(aj->attn_out + (size_t)(head0 + g) * hd);
                    for (uint32_t v = 0u; v < hd_v; v++) {
                        ov[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ov[v], vg));
                    }
                }
            }
            if (++sub == sub_per_kv) { sub = 0u; kvh++; }
        }
        return;
    }

    if (aj->kv_fmt == KV_FMT_F16) {
        uint32_t n_kv = aj->n_kv;
        uint32_t G = n_heads / n_kv;
        uint32_t seq_len = aj->seq_len;
        uint32_t scores_stride = (seq_len + 31u) & ~31u;
        if (scores_stride == 0u) scores_stride = 32u;

        uint32_t g_sz = 1u;
        if (G == 5u && hd == 64u && (n_heads / 5u) >= nt && (5u * scores_stride <= 16384u)) {
            g_sz = 5u;
        } else if ((G & 3u) == 0u && (n_heads >> 2) >= nt && (4u * scores_stride <= 16384u)) {
            g_sz = 4u;
        } else if ((G & 1u) == 0u && (n_heads >> 1) >= nt && (2u * scores_stride <= 16384u)) {
            g_sz = 2u;
        }
        uint32_t n_groups = n_heads / g_sz;
        uint32_t chunk = (n_groups + nt - 1u) / nt;
        uint32_t grp0 = tid * chunk;
        uint32_t grp1 = grp0 + chunk;
        if (grp0 >= n_groups) return;
        if (grp1 > n_groups) grp1 = n_groups;

        uint32_t sub_per_kv = G / g_sz;
        uint32_t kvh = grp0 / sub_per_kv;
        uint32_t sub = grp0 - kvh * sub_per_kv;
        const uint16_t *kv_k_hf = (const uint16_t *)aj->kv_k_base;
        const uint16_t *kv_v_hf = (const uint16_t *)aj->kv_v_base;

        for (uint32_t grp = grp0; grp < grp1; grp++) {
            uint32_t head0 = grp * g_sz;
            hvx_attn_gqa_fp16(
                aj->q_buf + (size_t)head0 * hd,
                kv_k_hf + (size_t)kvh * aj->kv_capacity * hd,
                kv_v_hf + (size_t)kvh * aj->kv_capacity * hd,
                aj->gate_buf ? (aj->gate_buf + (size_t)head0 * hd) : NULL,
                aj->attn_out + (size_t)head0 * hd,
                scores,
                scores_stride,
                aj->attn_scale,
                g_sz,
                hd,
                aj->kv_capacity,
                aj->is_sliding,
                aj->start_pos,
                seq_len
            );
            if (aj->head_gate_buf != NULL) {
                uint32_t hd_v = hd >> 5;
                for (uint32_t g = 0u; g < g_sz; g++) {
                    HVX_Vector vg = hvx_splat_f32(dsp_sigmoid(aj->head_gate_buf[head0 + g]));
                    HVX_Vector *ov = (HVX_Vector *)(aj->attn_out + (size_t)(head0 + g) * hd);
                    for (uint32_t v = 0u; v < hd_v; v++) {
                        ov[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ov[v], vg));
                    }
                }
            }
            if (++sub == sub_per_kv) { sub = 0u; kvh++; }
        }
        return;
    }

    uint32_t chunk = (n_heads + nt - 1u) / nt;
    uint32_t h0 = tid * chunk;
    uint32_t h1 = h0 + chunk;
    if (h0 >= n_heads) return;
    if (h1 > n_heads) h1 = n_heads;

    uint32_t gqa_group = n_heads / aj->n_kv;

    for (uint32_t head = h0; head < h1; head++) {
        uint32_t kvh = head / gqa_group;
        hvx_attn_single_head(
            aj->q_buf + (size_t)head * hd,
            aj->kv_k_base,
            aj->kv_v_base,
            aj->gate_buf ? (aj->gate_buf + (size_t)head * hd) : NULL,
            aj->attn_out + (size_t)head * hd,
            scores,
            aj->attn_scale,
            kvh,
            hd,
            aj->kv_stride,
            aj->kv_capacity,
            aj->is_sliding,
            aj->start_pos,
            aj->seq_len
        );
    }
}

// Pure-HVX 4-thread BATCHED Causal GQA Attention across (batch * n_heads) in ONE thread-pool dispatch!
__attribute__((noinline))
static void run_attn_batch_slice(uint32_t tid) {
    const attn_job_t *aj = &g_ctx.attn_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t batch = aj->batch;
    uint32_t n_heads = aj->n_heads;
    uint32_t hd = aj->hd;
    uint32_t q_dim = n_heads * hd;
    uint32_t is_sliding = aj->is_sliding;
    uint32_t pos0 = aj->pos0;
    uint32_t sw = aj->sliding_window;
    float *scores = aj->scores_base + (size_t)tid * 16384u;

    if (aj->kv_fmt == KV_FMT_Q8) {
        uint32_t n_kv = aj->n_kv;
        uint32_t G = n_heads / n_kv;

        uint32_t g_sz = 1u;
        if (G == 5u && (batch * (n_heads / 5u)) >= nt) {
            g_sz = 5u;
        } else if ((G & 3u) == 0u && (batch * (n_heads >> 2)) >= nt) {
            g_sz = 4u;
        } else if ((G & 1u) == 0u && (batch * (n_heads >> 1)) >= nt) {
            g_sz = 2u;
        }
        uint32_t groups_per_tok = n_heads / g_sz;
        uint32_t sub_per_kv = G / g_sz;
        uint32_t total = batch * groups_per_tok;
        size_t sc_off = kv_q8_scale_offset(n_kv, aj->kv_capacity, hd);
        uint32_t n_grp = hd >> 5;
        const int8_t   *kv_k_q  = (const int8_t *)aj->kv_k_base;
        const uint16_t *kv_k_sc = (const uint16_t *)((const uint8_t *)aj->kv_k_base + sc_off);
        const int8_t   *kv_v_q  = (const int8_t *)aj->kv_v_base;
        const uint16_t *kv_v_sc = (const uint16_t *)((const uint8_t *)aj->kv_v_base + sc_off);

        uint32_t bt = tid / groups_per_tok;
        uint32_t g_in_tok = tid - bt * groups_per_tok;
        for (uint32_t idx = tid; idx < total; idx += nt) {
            uint32_t head0 = g_in_tok * g_sz;
            uint32_t kvh = g_in_tok / sub_per_kv;
            uint32_t p_cur = pos0 + bt;
            uint32_t win = (is_sliding && sw > 0u) ? sw : (p_cur + 1u);
            uint32_t start_pos = (p_cur + 1u > win) ? (p_cur + 1u - win) : 0u;
            uint32_t seq_len = p_cur + 1u - start_pos;
            size_t head_slot_off = (size_t)kvh * aj->kv_capacity;

            hvx_attn_gqa_q8(
                aj->q_buf + (size_t)bt * q_dim + (size_t)head0 * hd,
                kv_k_q  + head_slot_off * hd,
                kv_k_sc + head_slot_off * n_grp,
                kv_v_q  + head_slot_off * hd,
                kv_v_sc + head_slot_off * n_grp,
                aj->gate_buf ? (aj->gate_buf + (size_t)bt * q_dim + (size_t)head0 * hd) : NULL,
                aj->attn_out + (size_t)bt * q_dim + (size_t)head0 * hd,
                scores,
                aj->attn_scale,
                g_sz,
                hd,
                aj->kv_capacity,
                is_sliding,
                start_pos,
                seq_len
            );
            if (aj->head_gate_buf != NULL) {
                uint32_t hd_v = hd >> 5;
                const float *hg_t = aj->head_gate_buf + (size_t)bt * aj->head_gate_stride;
                for (uint32_t g = 0u; g < g_sz; g++) {
                    HVX_Vector vg = hvx_splat_f32(dsp_sigmoid(hg_t[head0 + g]));
                    HVX_Vector *ov = (HVX_Vector *)(aj->attn_out + (size_t)bt * q_dim + (size_t)(head0 + g) * hd);
                    for (uint32_t v = 0u; v < hd_v; v++) {
                        ov[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ov[v], vg));
                    }
                }
            }
            g_in_tok += nt;
            while (g_in_tok >= groups_per_tok) {
                g_in_tok -= groups_per_tok;
                bt++;
            }
        }
        return;
    }

    if (aj->kv_fmt == KV_FMT_F16) {
        uint32_t n_kv = aj->n_kv;
        uint32_t G = n_heads / n_kv;
        uint32_t max_seq = pos0 + batch;
        if (is_sliding && sw > 0u && max_seq > sw) max_seq = sw;
        uint32_t max_scores_stride = (max_seq + 31u) & ~31u;
        if (max_scores_stride == 0u) max_scores_stride = 32u;

        uint32_t g_sz = 1u;
        if (G == 5u && hd == 64u && (batch * (n_heads / 5u)) >= nt && (5u * max_scores_stride <= 16384u)) {
            g_sz = 5u;
        } else if ((G & 3u) == 0u && (batch * (n_heads >> 2)) >= nt && (4u * max_scores_stride <= 16384u)) {
            g_sz = 4u;
        } else if ((G & 1u) == 0u && (batch * (n_heads >> 1)) >= nt && (2u * max_scores_stride <= 16384u)) {
            g_sz = 2u;
        }
        uint32_t groups_per_tok = n_heads / g_sz;
        uint32_t sub_per_kv = G / g_sz;
        uint32_t total = batch * groups_per_tok;
        const uint16_t *kv_k_hf = (const uint16_t *)aj->kv_k_base;
        const uint16_t *kv_v_hf = (const uint16_t *)aj->kv_v_base;

        // Striped assignment across threads balances causal triangle seq_len AND maximizes L2 KV sharing!
        uint32_t bt = tid / groups_per_tok;
        uint32_t g_in_tok = tid - bt * groups_per_tok;
        for (uint32_t idx = tid; idx < total; idx += nt) {
            uint32_t head0 = g_in_tok * g_sz;
            uint32_t kvh = g_in_tok / sub_per_kv;
            uint32_t p_cur = pos0 + bt;
            uint32_t win = (is_sliding && sw > 0u) ? sw : (p_cur + 1u);
            uint32_t start_pos = (p_cur + 1u > win) ? (p_cur + 1u - win) : 0u;
            uint32_t seq_len = p_cur + 1u - start_pos;
            uint32_t scores_stride = (seq_len + 31u) & ~31u;
            if (scores_stride == 0u) scores_stride = 32u;

            hvx_attn_gqa_fp16(
                aj->q_buf + (size_t)bt * q_dim + (size_t)head0 * hd,
                kv_k_hf + (size_t)kvh * aj->kv_capacity * hd,
                kv_v_hf + (size_t)kvh * aj->kv_capacity * hd,
                aj->gate_buf ? (aj->gate_buf + (size_t)bt * q_dim + (size_t)head0 * hd) : NULL,
                aj->attn_out + (size_t)bt * q_dim + (size_t)head0 * hd,
                scores,
                scores_stride,
                aj->attn_scale,
                g_sz,
                hd,
                aj->kv_capacity,
                is_sliding,
                start_pos,
                seq_len
            );
            if (aj->head_gate_buf != NULL) {
                uint32_t hd_v = hd >> 5;
                const float *hg_t = aj->head_gate_buf + (size_t)bt * aj->head_gate_stride;
                for (uint32_t g = 0u; g < g_sz; g++) {
                    HVX_Vector vg = hvx_splat_f32(dsp_sigmoid(hg_t[head0 + g]));
                    HVX_Vector *ov = (HVX_Vector *)(aj->attn_out + (size_t)bt * q_dim + (size_t)(head0 + g) * hd);
                    for (uint32_t v = 0u; v < hd_v; v++) {
                        ov[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ov[v], vg));
                    }
                }
            }
            g_in_tok += nt;
            while (g_in_tok >= groups_per_tok) {
                g_in_tok -= groups_per_tok;
                bt++;
            }
        }
        return;
    }

    uint32_t total = batch * n_heads;
    uint32_t chunk = (total + nt - 1u) / nt;
    uint32_t idx0 = tid * chunk;
    uint32_t idx1 = idx0 + chunk;
    if (idx0 >= total) return;
    if (idx1 > total) idx1 = total;

    uint32_t gqa_group = n_heads / aj->n_kv;

    uint32_t bt = idx0 / n_heads;
    uint32_t head = idx0 - bt * n_heads;
    for (uint32_t idx = idx0; idx < idx1; idx++) {
        uint32_t kvh = head / gqa_group;
        uint32_t p_cur = pos0 + bt;
        uint32_t win = (is_sliding && sw > 0u) ? sw : (p_cur + 1u);
        uint32_t start_pos = (p_cur + 1u > win) ? (p_cur + 1u - win) : 0u;
        uint32_t seq_len = p_cur + 1u - start_pos;

        hvx_attn_single_head(
            aj->q_buf + (size_t)bt * q_dim + (size_t)head * hd,
            aj->kv_k_base,
            aj->kv_v_base,
            aj->gate_buf ? (aj->gate_buf + (size_t)bt * q_dim + (size_t)head * hd) : NULL,
            aj->attn_out + (size_t)bt * q_dim + (size_t)head * hd,
            scores,
            aj->attn_scale,
            kvh,
            hd,
            aj->kv_stride,
            aj->kv_capacity,
            is_sliding,
            start_pos,
            seq_len
        );
        if (++head == n_heads) { head = 0u; bt++; }
    }
}

// 4-HVX causal gated ShortConv (LFM3 k=7, LFM2.5 k=3; supports k in 2..=8, B in 1..=32).
// Single codepath for B=1 decode and B>=2 verify/prefill -> 0-bit identical!
// Input bcx_in[t] = [B[hs], C[hs], x[hs]]; conv_w_t[j * hs + d] (j=0 oldest .. j=k-1 current);
// conv_hist[j * hs + d] holds last (k-1) rows of u = B * x, oldest first, updated in place.
// When snap_conv_base != NULL and batch >= 2, captures post-token state for t = 0..batch-2.
__attribute__((noinline))
static void run_shortconv_slice(uint32_t tid) {
    const shortconv_job_t *sj = &g_ctx.shortconv_job;
    uint32_t hs = sj->hs;
    uint32_t k = sj->kernel;
    if (k < 2u || k > 8u) return;
    uint32_t hist_len = k - 1u;
    uint32_t batch = sj->batch;
    uint32_t n_vec = hs >> 5;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (n_vec + nt - 1u) / nt;
    uint32_t v0 = tid * chunk;
    uint32_t v1 = v0 + chunk;
    if (v0 >= n_vec) return;
    if (v1 > n_vec) v1 = n_vec;

    const float *bcx_in = sj->bcx_in;
    const float *conv_w_t = sj->conv_w_t;
    float *conv_hist = sj->conv_hist;
    float *y_out = sj->y_out;
    float *snap_base = sj->snap_conv_base;
    uint32_t snap_stride = sj->snap_stride_f32;
    size_t bcx_stride = (size_t)hs * 3u;

    for (uint32_t v = v0; v < v1; v++) {
        uint32_t d = v << 5;
        HVX_Vector h_reg[7];
        HVX_Vector w_reg[8];
        for (uint32_t j = 0u; j < hist_len; j++) {
            h_reg[j] = hvx_load_unaligned(conv_hist + (size_t)j * hs + d);
        }
        for (uint32_t j = 0u; j < k; j++) {
            w_reg[j] = hvx_load_unaligned(conv_w_t + (size_t)j * hs + d);
        }

        for (uint32_t t = 0u; t < batch; t++) {
            const float *tok = bcx_in + (size_t)t * bcx_stride + d;
            HVX_Vector vB = hvx_load_unaligned(tok);
            HVX_Vector vC = hvx_load_unaligned(tok + hs);
            HVX_Vector vX = hvx_load_unaligned(tok + ((size_t)hs << 1));
            HVX_Vector vU = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vB, vX));
            HVX_Vector acc = Q6_Vqf32_vmpy_VsfVsf(h_reg[0], w_reg[0]);
            for (uint32_t j = 1u; j < hist_len; j++) {
                acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(h_reg[j], w_reg[j]));
            }
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(vU, w_reg[hist_len]));
            HVX_Vector vAcc = Q6_Vsf_equals_Vqf32(acc);
            HVX_Vector vY = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vC, vAcc));
            hvx_store_unaligned(y_out + (size_t)t * hs + d, vY);
            for (uint32_t j = 0u; j + 1u < hist_len; j++) {
                h_reg[j] = h_reg[j + 1u];
            }
            h_reg[hist_len - 1u] = vU;
            if (snap_base != NULL && (t + 1u) < batch) {
                float *sn = snap_base + (size_t)t * snap_stride + d;
                for (uint32_t j = 0u; j < hist_len; j++) {
                    hvx_store_unaligned(sn + (size_t)j * hs, h_reg[j]);
                }
            }
        }

        for (uint32_t j = 0u; j < hist_len; j++) {
            hvx_store_unaligned(conv_hist + (size_t)j * hs + d, h_reg[j]);
        }
    }
}

// Shared pure-HVX Gated DeltaNet recurrent step (d_k = d_v = 128 = 4 HVX vectors):
// - Algebraic factoring: Pass 1 is READ-ONLY (cuts 50% of 64 KB state writes!), Pass 2 fuses dec*S + k*u!
// - l2fetch_1d ahead of Pass 1 rows
// - HVX L2 norm of q/k + inline HVX d_v=128 RMSNorm + HVX hvx_sigmoid_fast/hvx_silu_fast gate
// - Zero expf@plt / logf@plt / umodsi3@plt!
static __attribute__((always_inline)) inline void hvx_deltanet_step_128(
    const float *q_src,
    const float *k_src,
    const float *v_src,
    const float *z_src,
    const float *ssm_norm,
    float *y_dst,
    HVX_Vector *s_base,
    float ssm_a_h,
    float dt_bias_h,
    float alpha_ht,
    float beta_ht,
    float q_scale,
    float eps,
    uint32_t use_sigmoid_gate,
    float *qn,
    float *kn
) {
    HVX_Vector v_zero = Q6_V_vzero();

    // 1. Vectorized HVX L2 normalization of q & k (d_k == 128 = 4 vectors)
    const HVX_Vector *qv_in = (const HVX_Vector *)q_src;
    const HVX_Vector *kv_in = (const HVX_Vector *)k_src;
    HVX_Vector q0 = qv_in[0], q1 = qv_in[1], q2 = qv_in[2], q3 = qv_in[3];
    HVX_Vector k0 = kv_in[0], k1 = kv_in[1], k2 = kv_in[2], k3 = kv_in[3];
    HVX_Vector qsq_v = Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(q0, q0), Q6_Vqf32_vmpy_VsfVsf(q1, q1)),
        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(q2, q2), Q6_Vqf32_vmpy_VsfVsf(q3, q3))
    );
    HVX_Vector ksq_v = Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(k0, k0), Q6_Vqf32_vmpy_VsfVsf(k1, k1)),
        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(k2, k2), Q6_Vqf32_vmpy_VsfVsf(k3, k3))
    );
    HVX_Vector v_qinv = hvx_splat_f32(q_scale / dsp_sqrtf(hvx_reduce_qf32_scalar(qsq_v) + 1e-6f));
    HVX_Vector v_kinv = hvx_splat_f32(1.0f / dsp_sqrtf(hvx_reduce_qf32_scalar(ksq_v) + 1e-6f));
    HVX_Vector *qnv = (HVX_Vector *)qn;
    HVX_Vector *knv = (HVX_Vector *)kn;
    qnv[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(q0, v_qinv));
    qnv[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(q1, v_qinv));
    qnv[2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(q2, v_qinv));
    qnv[3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(q3, v_qinv));
    knv[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(k0, v_kinv));
    knv[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(k1, v_kinv));
    knv[2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(k2, v_kinv));
    knv[3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(k3, v_kinv));

    float g = ssm_a_h * dsp_softplus_fast(alpha_ht + dt_bias_h);
    HVX_Vector v_dec = hvx_splat_f32(dsp_expf_fast(g));
    HVX_Vector v_bet = hvx_splat_f32(dsp_sigmoid_fast(beta_ht));

    // 2. Pass 1 (READ-ONLY!): r_raw = sum_i k[i] * S[i], with l2fetch_1d ahead!
    l2fetch_1d(s_base, 8u * 512u);
    HVX_Vector r0 = v_zero, r1 = v_zero, r2 = v_zero, r3 = v_zero;
    for (uint32_t i = 0; i < 128u; i++) {
        if ((i & 7u) == 0u && i + 8u < 128u) {
            l2fetch_1d(s_base + ((i + 8u) << 2), 8u * 512u);
        }
        const HVX_Vector *sr = s_base + (i << 2);
        HVX_Vector v_ki = hvx_splat_f32(kn[i]);
        r0 = Q6_Vqf32_vadd_Vqf32Vqf32(r0, Q6_Vqf32_vmpy_VsfVsf(sr[0], v_ki));
        r1 = Q6_Vqf32_vadd_Vqf32Vqf32(r1, Q6_Vqf32_vmpy_VsfVsf(sr[1], v_ki));
        r2 = Q6_Vqf32_vadd_Vqf32Vqf32(r2, Q6_Vqf32_vmpy_VsfVsf(sr[2], v_ki));
        r3 = Q6_Vqf32_vadd_Vqf32Vqf32(r3, Q6_Vqf32_vmpy_VsfVsf(sr[3], v_ki));
    }

    // Scale r *= v_dec ONCE after Pass 1, then u = v_bet * (v - r)
    const HVX_Vector *vv = (const HVX_Vector *)v_src;
    HVX_Vector dr0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(r0), v_dec));
    HVX_Vector dr1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(r1), v_dec));
    HVX_Vector dr2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(r2), v_dec));
    HVX_Vector dr3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(r3), v_dec));
    HVX_Vector u0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_bet, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vv[0], dr0))));
    HVX_Vector u1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_bet, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vv[1], dr1))));
    HVX_Vector u2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_bet, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vv[2], dr2))));
    HVX_Vector u3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_bet, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vv[3], dr3))));

    // 3. Pass 2 (Single RMW!): s_new = v_dec * sr + v_ki * u, o += s_new * v_qi
    HVX_Vector o0 = v_zero, o1 = v_zero, o2 = v_zero, o3 = v_zero;
    for (uint32_t i = 0; i < 128u; i++) {
        HVX_Vector *sr = s_base + (i << 2);
        HVX_Vector v_ki = hvx_splat_f32(kn[i]);
        HVX_Vector v_qi = hvx_splat_f32(qn[i]);
        HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(sr[0], v_dec), Q6_Vqf32_vmpy_VsfVsf(v_ki, u0)));
        HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(sr[1], v_dec), Q6_Vqf32_vmpy_VsfVsf(v_ki, u1)));
        HVX_Vector s2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(sr[2], v_dec), Q6_Vqf32_vmpy_VsfVsf(v_ki, u2)));
        HVX_Vector s3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(sr[3], v_dec), Q6_Vqf32_vmpy_VsfVsf(v_ki, u3)));
        sr[0] = s0; sr[1] = s1; sr[2] = s2; sr[3] = s3;
        o0 = Q6_Vqf32_vadd_Vqf32Vqf32(o0, Q6_Vqf32_vmpy_VsfVsf(s0, v_qi));
        o1 = Q6_Vqf32_vadd_Vqf32Vqf32(o1, Q6_Vqf32_vmpy_VsfVsf(s1, v_qi));
        o2 = Q6_Vqf32_vadd_Vqf32Vqf32(o2, Q6_Vqf32_vmpy_VsfVsf(s2, v_qi));
        o3 = Q6_Vqf32_vadd_Vqf32Vqf32(o3, Q6_Vqf32_vmpy_VsfVsf(s3, v_qi));
    }

    // 4. Inline HVX d_v == 128 RMSNorm + HVX sigmoid/SiLU gate directly into y_dst (zero stack bounce!)
    HVX_Vector os0 = Q6_Vsf_equals_Vqf32(o0);
    HVX_Vector os1 = Q6_Vsf_equals_Vqf32(o1);
    HVX_Vector os2 = Q6_Vsf_equals_Vqf32(o2);
    HVX_Vector os3 = Q6_Vsf_equals_Vqf32(o3);
    HVX_Vector ss_v = Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(os0, os0), Q6_Vqf32_vmpy_VsfVsf(os1, os1)),
        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(os2, os2), Q6_Vqf32_vmpy_VsfVsf(os3, os3))
    );
    HVX_Vector v_inv = hvx_splat_f32(1.0f / dsp_sqrtf(hvx_reduce_qf32_scalar(ss_v) * (1.0f / 128.0f) + eps));
    HVX_Vector nw0 = hvx_load_unaligned(ssm_norm +  0);
    HVX_Vector nw1 = hvx_load_unaligned(ssm_norm + 32);
    HVX_Vector nw2 = hvx_load_unaligned(ssm_norm + 64);
    HVX_Vector nw3 = hvx_load_unaligned(ssm_norm + 96);
    os0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(os0, v_inv)), nw0));
    os1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(os1, v_inv)), nw1));
    os2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(os2, v_inv)), nw2));
    os3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(os3, v_inv)), nw3));

    const HVX_Vector *zv = (const HVX_Vector *)z_src;
    HVX_Vector *yv = (HVX_Vector *)y_dst;
    if (use_sigmoid_gate) {
        yv[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(os0, hvx_sigmoid_fast(zv[0])));
        yv[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(os1, hvx_sigmoid_fast(zv[1])));
        yv[2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(os2, hvx_sigmoid_fast(zv[2])));
        yv[3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(os3, hvx_sigmoid_fast(zv[3])));
    } else {
        yv[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(os0, hvx_silu_fast(zv[0])));
        yv[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(os1, hvx_silu_fast(zv[1])));
        yv[2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(os2, hvx_silu_fast(zv[2])));
        yv[3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(os3, hvx_silu_fast(zv[3])));
    }
}

// Pure-HVX 4-thread Gated DeltaNet recurrent step (d_k = d_v = 128 = 4 HVX vectors per row!)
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
    float qn[128] __attribute__((aligned(128)));
    float kn[128] __attribute__((aligned(128)));

    uint32_t kh = h0;
    while (kh >= n_kh) kh -= n_kh;

    for (uint32_t h = h0; h < h1; h++) {
        hvx_deltanet_step_128(
            dj->q_all + (size_t)kh * d_k,
            dj->k_all + (size_t)kh * d_k,
            dj->v_all + (size_t)h * d_v,
            dj->z_all + (size_t)h * d_v,
            dj->ssm_norm,
            dj->y_out + (size_t)h * d_v,
            (HVX_Vector *)(dj->s_state + (size_t)h * d_k * d_v),
            dj->ssm_a[h],
            dj->ssm_dt_bias[h],
            dj->alpha[h],
            dj->beta_raw[h],
            q_scale,
            dj->eps,
            dj->use_sigmoid_gate,
            qn,
            kn
        );
        if (++kh == n_kh) kh = 0u;
    }
}

// Pure-HVX 4-thread BATCHED Gated DeltaNet across B tokens!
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
    float qn[128] __attribute__((aligned(128)));
    float kn[128] __attribute__((aligned(128)));

    uint32_t kh = h0;
    while (kh >= n_kh) kh -= n_kh;

    float *snap_s_base = dj->snap_s_base;
    uint32_t snap_s_stride = dj->snap_s_stride_f32;
    uint32_t s_head_vecs = (d_k * d_v) >> 5;

    for (uint32_t h = h0; h < h1; h++) {
        HVX_Vector *s_base = (HVX_Vector *)(dj->s_state + (size_t)h * d_k * d_v);
        float ssm_a_h = dj->ssm_a[h];
        float dt_bias_h = dj->ssm_dt_bias[h];

        for (uint32_t t = 0; t < batch; t++) {
            const float *qkv_t = dj->q_all + (size_t)t * qkv_stride;
            hvx_deltanet_step_128(
                qkv_t + (size_t)kh * d_k,
                qkv_t + (size_t)qk_dim + (size_t)kh * d_k,
                qkv_t + (size_t)(2u * qk_dim) + (size_t)h * d_v,
                dj->z_all + (size_t)t * z_stride + (size_t)h * d_v,
                dj->ssm_norm,
                dj->y_out + (size_t)t * z_stride + (size_t)h * d_v,
                s_base,
                ssm_a_h,
                dt_bias_h,
                dj->alpha[(size_t)t * ab_stride + h],
                dj->beta_raw[(size_t)t * ab_stride + h],
                q_scale,
                dj->eps,
                dj->use_sigmoid_gate,
                qn,
                kn
            );
            if (__builtin_expect(snap_s_base != NULL && t + 1u < batch, 0)) {
                HVX_Vector *dst = (HVX_Vector *)(snap_s_base + (size_t)t * snap_s_stride + (size_t)h * d_k * d_v);
                for (uint32_t v = 0; v < s_head_vecs; v++) {
                    dst[v] = s_base[v];
                }
            }
        }
        if (++kh == n_kh) kh = 0u;
    }
}

static void run_q4_gemv_fallback_top2(
    const gemv_job_t *job, uint32_t r_start, uint32_t r_end,
    HVX_Vector v_tail_mask, uint64_t *sc_pad64,
    aegon_top2_t *st, float *tile_out
);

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
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    uint32_t n_hvx = cols >> 8;
    uint32_t n_blk64 = n_hvx >> 3;
    uint32_t rem_hvx = n_hvx & 7u;
    uint32_t rem_u64 = rem_hvx << 1;
    uint32_t row_stride = job->row_stride;
    uint32_t aligned_q = (row_stride == 0) ? 1u : 0u;

    if (job->top2_mode != 0u) {
        HVX_Vector v_tm = v_zero;
        if (rem_hvx > 0u) {
            *(HVX_Vector *)sc_pad64 = v_zero;
            for (uint32_t k = 0; k < rem_u64; k++) sc_pad64[k] = ~0ULL;
            v_tm = *(const HVX_Vector *)sc_pad64;
        }
        run_q4_gemv_fallback_top2(job, r0, r1, v_tm, sc_pad64, &g_ctx.thr_top2[tid][0], g_top2_tile_out[tid]);
        return;
    }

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
    if (rem_hvx > 0) {
        uint32_t row_sc_bytes = n_groups * 2u;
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
    } else if (row_stride == 0 && cols == 512u && g_q4_short_fast && r1_fast > r0) {
        q4s_gemv_512_l2fetch(job->qs_all, job->sc_all, job->out, r0, r1_fast, v_tail_mask);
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
        if (aligned_q) {
            const HVX_Vector *qv = (const HVX_Vector *)q_row;
            for (uint32_t sb = 0; sb < n_blk64; sb++) {
                uint32_t b = sb << 3;
                acc_qf32 = hvx_accum_sb64_aligned(
                    acc_qf32, qv + b, s_row + (sb << 6),
                    x_lo_v + b, x_hi_v + b, x_sum_v[sb * 2], x_sum_v[sb * 2 + 1], x_sc_hf_v[sb], v_0f
                );
            }
        } else {
            for (uint32_t sb = 0; sb < n_blk64; sb++) {
                uint32_t b = sb << 3;
                acc_qf32 = hvx_accum_sb64_unaligned(
                    acc_qf32, q_row + (b << 7), s_row + (sb << 6),
                    x_lo_v + b, x_hi_v + b, x_sum_v[sb * 2], x_sum_v[sb * 2 + 1], x_sc_hf_v[sb], v_0f
                );
            }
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
                acc_qf32, q_row + (b << 7), w_sc_hf, rem_hvx, aligned_q, (n_blk64 == 0u),
                x_lo_v + b, x_hi_v + b, x_sum_v[n_blk64 * 2], x_sum_v[n_blk64 * 2 + 1], x_sc_hf_v[n_blk64],
                v_0f, v_zero
            );
        }

        if (cols == 256u) {
            acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_V_vror_VR(acc_qf32, 8));
            acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_V_vror_VR(acc_qf32, 4));
            union { int32_t i; float f; } o;
            o.i = Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(acc_qf32), 0);
            job->out[r] = o.f;
        } else {
            job->out[r] = hvx_reduce_qf32_scalar(acc_qf32);
        }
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

// Pure-HVX lossless Q2_K row dot product (Deal-Then-Add + Q6_Vub_vlsr_VubR!)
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
    uint16_t sc_ord[64] __attribute__((aligned(128)));

    for (uint32_t p = 0; p < n_pairs; p++) {
        const uint8_t *blk0 = row_bytes + (size_t)(p * 2u) * 84u;
        const uint8_t *blk1 = blk0 + 84u;

        HVX_Vector raw0 = hvx_load_unaligned(blk0 + 16);
        HVX_Vector raw1 = hvx_load_unaligned(blk1 + 16);
        HVX_Vector v_qs = Q6_V_vmux_QVV(q_lo64, raw0, Q6_V_vror_VR(raw1, 64));

        HVX_Vector w0 = Q6_V_vand_VV(v_qs, v_03);
        HVX_Vector w1 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_qs, 2), v_03);
        HVX_Vector w2 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_qs, 4), v_03);
        HVX_Vector w3 = Q6_Vub_vlsr_VubR(v_qs, 6);

        const HVX_Vector *xp = x_vec + (p << 2);
        HVX_Vector d0 = Q6_Vw_vrmpy_VubVb(w0, xp[0]);
        HVX_Vector d1 = Q6_Vw_vrmpy_VubVb(w1, xp[1]);
        HVX_Vector d2 = Q6_Vw_vrmpy_VubVb(w2, xp[2]);
        HVX_Vector d3 = Q6_Vw_vrmpy_VubVb(w3, xp[3]);
        HVX_Vector dots32 = hvx_pack32_dots_raw(d0, d1, d2, d3);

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

        HVX_Vector v_d  = Q6_V_vmux_QVV(q_sb1, hvx_splat_f32(dsp_f16_to_f32_reg(*(const uint16_t *)(blk1 + 80))), hvx_splat_f32(dsp_f16_to_f32_reg(*(const uint16_t *)(blk0 + 80))));
        HVX_Vector v_dm = Q6_V_vmux_QVV(q_sb1, hvx_splat_f32(dsp_f16_to_f32_reg(*(const uint16_t *)(blk1 + 82))), hvx_splat_f32(dsp_f16_to_f32_reg(*(const uint16_t *)(blk0 + 82))));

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
        HVX_Vector w_hi = Q6_Vub_vlsr_VubR(qs, 4);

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
        uint32_t slot = (uint32_t)ej->exp_slot[k];
        float *exp_dst = ej->exp_out_base + (size_t)slot * hs;
        ej->exp_w_base[slot] = ej->top_w[k];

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
            exp_dst[r] = dv;
        }
    }
}

// 4-HVX Batched Multi-Token Q4_G32 GEMM (2x4 peak-GOPS + bank-staggered VTCM + tid-staggered tiles!)
__attribute__((noinline))
static void run_q4_gemm_batch_fallback_top2(
    const q4_gemm_batch_job_t *jb, uint32_t r_start, uint32_t r_end,
    HVX_Vector v_tail_mask, uint64_t *sc_pad64, uint32_t tid,
    aegon_top2_t *thr_top2, float *tile_out
) {
    uint32_t rows = jb->rows;
    uint32_t cols = jb->cols;
    uint32_t batch = jb->batch;
    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    uint32_t rem_hvx = (cols >> 8) & 7u;

    uint32_t r1_fast_global = r_end;
    if (rem_hvx > 0u) {
        uint32_t row_sc_bytes = n_groups << 1;
        uint32_t tail_safe = (256u + row_sc_bytes - 1u) / row_sc_bytes;
        uint32_t limit = (rows > tail_safe) ? (rows - tail_safe) : 0u;
        if (r1_fast_global > limit) r1_fast_global = (limit > r_start) ? limit : r_start;
    }

    for (uint32_t r_cur = r_start; r_cur < r_end; ) {
        uint32_t take = r_end - r_cur;
        if (take > AEGON_TOP2_TILE_ROWS) take = AEGON_TOP2_TILE_ROWS;
        uint32_t fast_take = 0u;
        if (r_cur < r1_fast_global) {
            fast_take = r1_fast_global - r_cur;
            if (fast_take > take) fast_take = take;
        }
        run_q4_gemm_batch_range_core(
            jb->qs_all + (size_t)r_cur * q_stride,
            jb->sc_all + (size_t)r_cur * n_groups,
            tile_out, AEGON_TOP2_TILE_ROWS, 0u, take, fast_take,
            cols, batch, v_tail_mask, sc_pad64, tid, 1u
        );
        for (uint32_t t = 0u; t < batch; t++) {
            aegon_top2_update_slice(&thr_top2[t], tile_out + (size_t)t * AEGON_TOP2_TILE_ROWS, r_cur, take);
        }
        r_cur += take;
    }
}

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

    uint32_t n_groups = cols >> 5;
    uint32_t rem_hvx = (cols >> 8) & 7u;
    uint32_t rem_u64 = rem_hvx << 1;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_tail_mask = v_zero;
    if (rem_hvx > 0u) {
        *(HVX_Vector *)sc_pad64 = v_zero;
        for (uint32_t k = 0; k < rem_u64; k++) sc_pad64[k] = ~0ULL;
        v_tail_mask = *(const HVX_Vector *)sc_pad64;
    }

    if (jb->top2_mode != 0u) {
        run_q4_gemm_batch_fallback_top2(jb, r0, r1, v_tail_mask, sc_pad64, tid, g_ctx.thr_top2[tid], g_top2_tile_out[tid]);
        return;
    }

    uint32_t r1_fast = r1;
    if (rem_hvx > 0u) {
        uint32_t row_sc_bytes = n_groups * 2u;
        uint32_t tail_safe = (256u + row_sc_bytes - 1u) / row_sc_bytes;
        uint32_t limit = (rows > tail_safe) ? (rows - tail_safe) : 0u;
        if (r1_fast > limit) r1_fast = (limit > r0) ? limit : r0;
    }

    run_q4_gemm_batch_range_core(
        jb->qs_all, jb->sc_all, jb->out, rows, r0, r1, r1_fast,
        cols, batch, v_tail_mask, sc_pad64, tid, 1u
    );
}

// Hardware User DMA (hvx_udma.inc) double-buffered LPDDR5X -> 8 MB VTCM Batched Q4_G32 GEMM (SpecVerify B=2..4+!).
// Each HVX thread ping-pongs 128 KB weight tiles (qs + sc chained in 1 DMA launch) straight into VTCM
// while computing 2x4 HVX batched dots from VTCM with ZERO l2fetch!
__attribute__((noinline))
static void run_q4_gemm_batch_udma_slice(uint32_t tid) {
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
    uint32_t sc_row_bytes = n_groups * 2u;

    uint32_t max_q_rows = (96u * 1024u) / q_stride;
    uint32_t max_s_rows = (31u * 1024u) / sc_row_bytes; // leaves >= 1024B safe tail padding in VTCM
    uint32_t tile_rows = max_q_rows < max_s_rows ? max_q_rows : max_s_rows;
    uint32_t tile_cap = jb->udma_tile_cap ? jb->udma_tile_cap : UDMA_DEFAULT_TILE_CAP;
    if (tile_rows > tile_cap) tile_rows = tile_cap;
    if (jb->top2_mode != 0u && tile_rows > AEGON_TOP2_TILE_ROWS) tile_rows = AEGON_TOP2_TILE_ROWS;
    tile_rows &= ~1u;

    if (__atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) != 0u
        || g_ctx.vtcm_bytes < UDMA_VTCM_MIN_BYTES
        || (cols & 255u) != 0u
        || tile_rows < 2u) {
        __atomic_fetch_or(&g_ctx.gemm_b_job.udma_flags, UDMA_STAT_FLAG_FALLBACK, __ATOMIC_RELAXED);
        run_q4_gemm_batch_slice(tid);
        return;
    }

    uint32_t rem_hvx = (cols >> 8) & 7u;
    uint32_t rem_u64 = rem_hvx << 1;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_tail_mask = v_zero;
    if (rem_hvx > 0u) {
        *(HVX_Vector *)sc_pad64 = v_zero;
        for (uint32_t k = 0; k < rem_u64; k++) sc_pad64[k] = ~0ULL;
        v_tail_mask = *(const HVX_Vector *)sc_pad64;
    }

    uint8_t *slot_buf[2];
    slot_buf[0] = g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES;
    slot_buf[1] = slot_buf[0] + UDMA_SLOT_BYTES;
    udma_desc_slot_t *desc_bank[2];
    desc_bank[0] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 0u;
    desc_bank[1] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 4u;

    uint32_t ctrl_flags = udma_mode_ctrl_flags(jb->udma_mode);
    uint32_t dm_st = 0u;
    uint32_t sw_flags = UDMA_STAT_FLAG_USED;

    uint32_t cur = 0u;
    uint32_t r_cur = r0;
    uint32_t take_cur = (r1 - r_cur) < tile_rows ? (r1 - r_cur) : tile_rows;
    {
        udma_desc_1d_t *dq = &desc_bank[0][0].d1;
        udma_desc_1d_t *ds = &desc_bank[0][1].d1;
        udma_build_1d(dq, ds,   jb->qs_all + (size_t)r_cur * q_stride, slot_buf[0] + 0u,          take_cur * q_stride,     ctrl_flags);
        udma_build_1d(ds, NULL, jb->sc_all + (size_t)r_cur * n_groups, slot_buf[0] + 96u * 1024u, take_cur * sc_row_bytes, ctrl_flags);
        udma_desc_publish(dq);
        udma_desc_publish(ds);
        udma_start(dq);
    }

    while (r_cur < r1) {
        uint32_t dm_raw = 0u;
        int rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
        dm_st |= dm_raw;
        if (rc != UDMA_OK) {
            sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
            __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
            if (jb->top2_mode != 0u) {
                run_q4_gemm_batch_fallback_top2(jb, r_cur, r1, v_tail_mask, sc_pad64, tid, g_ctx.thr_top2[tid], g_top2_tile_out[tid]);
            } else {
                uint32_t r1_fast_fb = r1;
                if (rem_hvx > 0u) {
                    uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
                    uint32_t limit = (rows > tail_safe) ? (rows - tail_safe) : 0u;
                    if (r1_fast_fb > limit) r1_fast_fb = (limit > r_cur) ? limit : r_cur;
                }
                run_q4_gemm_batch_range_core(
                    jb->qs_all, jb->sc_all, jb->out, rows, r_cur, r1, r1_fast_fb,
                    cols, batch, v_tail_mask, sc_pad64, tid, 1u
                );
            }
            break;
        }

        uint32_t r_next = r_cur + take_cur;
        uint32_t take_next = 0u;
        uint32_t nxt = cur ^ 1u;
        if (r_next < r1) {
            take_next = (r1 - r_next) < tile_rows ? (r1 - r_next) : tile_rows;
            udma_desc_1d_t *dq = &desc_bank[nxt][0].d1;
            udma_desc_1d_t *ds = &desc_bank[nxt][1].d1;
            udma_build_1d(dq, ds,   jb->qs_all + (size_t)r_next * q_stride, slot_buf[nxt] + 0u,          take_next * q_stride,     ctrl_flags);
            udma_build_1d(ds, NULL, jb->sc_all + (size_t)r_next * n_groups, slot_buf[nxt] + 96u * 1024u, take_next * sc_row_bytes, ctrl_flags);
            udma_desc_publish(dq);
            udma_desc_publish(ds);
            udma_start(dq);
        }

        const uint8_t *qs_tile = slot_buf[cur];
        const uint16_t *sc_tile = (const uint16_t *)(slot_buf[cur] + 96u * 1024u);
        if (jb->top2_mode != 0u) {
            float *tile_out = g_top2_tile_out[tid];
            run_q4_gemm_batch_range_core(
                qs_tile, sc_tile, tile_out, AEGON_TOP2_TILE_ROWS, 0u, take_cur, take_cur,
                cols, batch, v_tail_mask, sc_pad64, tid, 0u
            );
            for (uint32_t t = 0u; t < batch; t++) {
                aegon_top2_update_slice(&g_ctx.thr_top2[tid][t], tile_out + (size_t)t * AEGON_TOP2_TILE_ROWS, r_cur, take_cur);
            }
        } else {
            run_q4_gemm_batch_range_core(
                qs_tile, sc_tile, jb->out + r_cur, rows, 0u, take_cur, take_cur,
                cols, batch, v_tail_mask, sc_pad64, tid, 0u
            );
        }

        r_cur = r_next;
        take_cur = take_next;
        cur = nxt;
    }

    __atomic_fetch_or(&g_ctx.gemm_b_job.udma_status, dm_st, __ATOMIC_RELAXED);
    __atomic_fetch_or(&g_ctx.gemm_b_job.udma_flags, sw_flags, __ATOMIC_RELAXED);
}

// 4-thread HVX batched Q8_G32 quantization + word-stripe transpose into xb_lohi_vtcm
// for striped-weight Q4_G32 kernels (bit-identical scales/sums to run_quant_batch_slice).
__attribute__((noinline))
static void run_q4_stripe_quant_batch_slice(uint32_t tid) {
    const quant_job_t *qj = &g_ctx.quant_job;
    uint32_t cols = qj->cols;
    uint32_t batch = qj->batch;
    uint32_t n_groups = cols >> 5;
    uint32_t n_hvx = cols >> 8;
    uint32_t n_blk32 = n_hvx >> 2;
    uint32_t has_t2 = (n_hvx & 2u) != 0u;
    uint32_t has_t1 = (n_hvx & 1u) != 0u;
    uint32_t n_chunks = n_blk32 + has_t2 + has_t1;
    uint32_t total = batch * n_chunks;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (total + nt - 1u) / nt;
    uint32_t idx0 = tid * chunk;
    uint32_t idx1 = idx0 + chunk;
    if (idx1 > total) idx1 = total;

    uint32_t x_al = (((uintptr_t)qj->src0) & 127u) == 0u;
    // Fast 4-thread split for B=1, cols=2048 (n_blk32=2 -> 4 half-blocks of 16 groups).
    // Each thread quantizes 16 groups and writes its disjoint 64B half of each transposed vector via Q6_vmaskedstoreq_QAV.
    if (batch == 1u && cols == 2048u && nt == 4u && tid < 4u) {
        HVX_Vector *vout_tok = (HVX_Vector *)g_ctx.xb_lohi_st_vtcm;
        uint32_t blk32 = tid >> 1;      // 0 or 1
        uint32_t half  = tid & 1u;      // 0: groups 0..15 -> bytes 0..63; 1: groups 16..31 -> bytes 64..127
        uint32_t g8_base = (blk32 << 2) + (half << 1);
        HVX_Vector lo0, lo1, hi0, hi1;
        for (uint32_t w = 0u; w < 2u; w++) {
            uint32_t g_base = (g8_base + w) << 3;
            const float *x_base = qj->src0 + (g_base << 5);
            HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
            if (x_al) {
                const HVX_Vector *xv = (const HVX_Vector *)x_base;
                for (uint32_t k = 0u; k < 8u; k++) {
                    uint32_t g = g_base + k;
                    HVX_Vector vb = hvx_quant_group32_vec(xv[k], &g_xb_sc[0][g], NULL, &g_xb_sum[0][g]);
                    acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                    acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                }
            } else {
                for (uint32_t k = 0u; k < 8u; k++) {
                    uint32_t g = g_base + k;
                    HVX_Vector vb = hvx_quant_group32_vec(hvx_load_unaligned(x_base + (k << 5)), &g_xb_sc[0][g], NULL, &g_xb_sum[0][g]);
                    acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                    acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                }
            }
            if (w == 0u) { lo0 = acc_lo; hi0 = acc_hi; }
            else         { lo1 = acc_lo; hi1 = acc_hi; }
        }
        HVX_VectorPair pl = Q6_W_vdeal_VVR(lo1, lo0, -4);
        HVX_VectorPair ql0 = Q6_W_vdeal_VVR(Q6_V_lo_W(pl), Q6_V_lo_W(pl), -4);
        HVX_VectorPair ql1 = Q6_W_vdeal_VVR(Q6_V_hi_W(pl), Q6_V_hi_W(pl), -4);
        HVX_VectorPair ph = Q6_W_vdeal_VVR(hi1, hi0, -4);
        HVX_VectorPair qh0 = Q6_W_vdeal_VVR(Q6_V_lo_W(ph), Q6_V_lo_W(ph), -4);
        HVX_VectorPair qh1 = Q6_W_vdeal_VVR(Q6_V_hi_W(ph), Q6_V_hi_W(ph), -4);
        HVX_VectorPred qm = half ? Q6_Q_not_Q(Q6_Q_vsetq_R(64)) : Q6_Q_vsetq_R(64);
        HVX_Vector *vo = vout_tok + (blk32 << 3);
        Q6_vmaskedstoreq_QAV(qm, &vo[0], Q6_V_lo_W(ql0));
        Q6_vmaskedstoreq_QAV(qm, &vo[1], Q6_V_lo_W(qh0));
        Q6_vmaskedstoreq_QAV(qm, &vo[2], Q6_V_lo_W(ql1));
        Q6_vmaskedstoreq_QAV(qm, &vo[3], Q6_V_lo_W(qh1));
        Q6_vmaskedstoreq_QAV(qm, &vo[4], Q6_V_hi_W(ql0));
        Q6_vmaskedstoreq_QAV(qm, &vo[5], Q6_V_hi_W(qh0));
        Q6_vmaskedstoreq_QAV(qm, &vo[6], Q6_V_hi_W(ql1));
        Q6_vmaskedstoreq_QAV(qm, &vo[7], Q6_V_hi_W(qh1));
        return;
    }

    uint32_t t = (n_chunks > 0u) ? (idx0 / n_chunks) : 0u;
    uint32_t c = (n_chunks > 0u) ? (idx0 - t * n_chunks) : 0u;
    HVX_Vector * __restrict tmp_vtcm = (g_ctx.udma_buf_vtcm != NULL)
        ? (HVX_Vector *)(g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES)
        : g_q4st_scratch[tid].s_buf[0];

    for (uint32_t idx = idx0; idx < idx1; idx++) {
        HVX_Vector *vout_tok = (HVX_Vector *)(g_ctx.xb_lohi_st_vtcm + (size_t)t * XB_LOHI_STRIDE_BYTES);
        if (c < n_blk32) {
            uint32_t g8_base = c << 2;
            HVX_Vector * __restrict lo = tmp_vtcm;
            HVX_Vector * __restrict hi = tmp_vtcm + 4u;
            for (uint32_t w = 0u; w < 4u; w++) {
                uint32_t g_base = (g8_base + w) << 3;
                const float *x_base = qj->src0 + (size_t)t * cols + (g_base << 5);
                HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
                if (x_al) {
                    const HVX_Vector *xv = (const HVX_Vector *)x_base;
                    for (uint32_t k = 0u; k < 8u; k++) {
                        uint32_t g = g_base + k;
                        HVX_Vector vb = hvx_quant_group32_vec(xv[k], &g_xb_sc[t][g], NULL, &g_xb_sum[t][g]);
                        acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                        acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                    }
                } else {
                    for (uint32_t k = 0u; k < 8u; k++) {
                        uint32_t g = g_base + k;
                        HVX_Vector vb = hvx_quant_group32_vec(hvx_load_unaligned(x_base + (k << 5)), &g_xb_sc[t][g], NULL, &g_xb_sum[t][g]);
                        acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                        acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                    }
                }
                lo[w] = acc_lo;
                hi[w] = acc_hi;
            }
            HVX_Vector tl0, tl1, tl2, tl3, th0, th1, th2, th3;
            q4st_transpose4(lo[0], lo[1], lo[2], lo[3], &tl0, &tl1, &tl2, &tl3);
            q4st_transpose4(hi[0], hi[1], hi[2], hi[3], &th0, &th1, &th2, &th3);
            HVX_Vector *vo = vout_tok + (g8_base << 1);
            vo[0] = tl0; vo[1] = th0;
            vo[2] = tl1; vo[3] = th1;
            vo[4] = tl2; vo[5] = th2;
            vo[6] = tl3; vo[7] = th3;
        } else if (has_t2 && c == n_blk32) {
            uint32_t g8_base = n_blk32 << 2;
            HVX_Vector * __restrict lo = tmp_vtcm;
            HVX_Vector * __restrict hi = tmp_vtcm + 4u;
            for (uint32_t w = 0u; w < 2u; w++) {
                uint32_t g_base = (g8_base + w) << 3;
                const float *x_base = qj->src0 + (size_t)t * cols + (g_base << 5);
                HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
                if (x_al) {
                    const HVX_Vector *xv = (const HVX_Vector *)x_base;
                    for (uint32_t k = 0u; k < 8u; k++) {
                        uint32_t g = g_base + k;
                        HVX_Vector vb = hvx_quant_group32_vec(xv[k], &g_xb_sc[t][g], NULL, &g_xb_sum[t][g]);
                        acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                        acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                    }
                } else {
                    for (uint32_t k = 0u; k < 8u; k++) {
                        uint32_t g = g_base + k;
                        HVX_Vector vb = hvx_quant_group32_vec(hvx_load_unaligned(x_base + (k << 5)), &g_xb_sc[t][g], NULL, &g_xb_sum[t][g]);
                        acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                        acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                    }
                }
                lo[w] = acc_lo;
                hi[w] = acc_hi;
            }
            HVX_Vector tl0, tl1, th0, th1;
            q4st_transpose2(lo[0], lo[1], &tl0, &tl1);
            q4st_transpose2(hi[0], hi[1], &th0, &th1);
            HVX_Vector *vo = vout_tok + (g8_base << 1);
            vo[0] = tl0; vo[1] = th0;
            vo[2] = tl1; vo[3] = th1;
        } else {
            uint32_t g8_base = n_hvx - 1u;
            uint32_t g_base = g8_base << 3;
            const float *x_base = qj->src0 + (size_t)t * cols + (g_base << 5);
            HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
            if (x_al) {
                const HVX_Vector *xv = (const HVX_Vector *)x_base;
                for (uint32_t k = 0u; k < 8u; k++) {
                    uint32_t g = g_base + k;
                    HVX_Vector vb = hvx_quant_group32_vec(xv[k], &g_xb_sc[t][g], NULL, &g_xb_sum[t][g]);
                    acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                    acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                }
            } else {
                for (uint32_t k = 0u; k < 8u; k++) {
                    uint32_t g = g_base + k;
                    HVX_Vector vb = hvx_quant_group32_vec(hvx_load_unaligned(x_base + (k << 5)), &g_xb_sc[t][g], NULL, &g_xb_sum[t][g]);
                    acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                    acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                }
            }
            HVX_Vector *vo = vout_tok + (g8_base << 1);
            vo[0] = acc_lo;
            vo[1] = acc_hi;
        }
        if (++c == n_chunks) { c = 0u; t++; }
    }
    if (tid == 0u) {
        uint32_t pad_groups = (n_groups + 63u) & ~63u;
        for (uint32_t bt = 0u; bt < batch; bt++) {
            for (uint32_t pg = n_groups; pg < pad_groups; pg++) {
                g_xb_sc[bt][pg] = 0u;
                g_xb_sum[bt][pg] = 0;
            }
        }
    }
}

__attribute__((noinline))
static void run_q4_stripe_gemm_batch_slice(uint32_t tid) {
    const q4_gemm_batch_job_t *jb = &g_ctx.gemm_b_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = jb->rows;
    uint32_t cols = jb->cols;
    uint32_t batch = jb->batch;
    uint32_t chunk = (rows + nt - 1u) / nt;
    uint32_t r0 = tid * chunk;
    uint32_t r1 = r0 + chunk;
    if (tid >= 4u || r0 >= rows) return;
    if (r1 > rows) r1 = rows;

    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    uint32_t sc_bytes = n_groups << 1;
    uint32_t pf_rows  = (cols <= 2560u) ? 32u : 16u;
    if (jb->top2_mode != 0u && pf_rows > AEGON_TOP2_TILE_ROWS) pf_rows = AEGON_TOP2_TILE_ROWS;

    uint32_t r = r0;
    uint32_t warm = (r1 - r) < pf_rows ? (r1 - r) : pf_rows;
    l2fetch_1d(jb->qs_all + (size_t)r * q_stride, warm * q_stride);
    l2fetch_1d(jb->sc_all + (size_t)r * n_groups, warm * sc_bytes);

    while (r < r1) {
        uint32_t take = (r1 - r) < pf_rows ? (r1 - r) : pf_rows;
        uint32_t r_next = r + take;
        if (r_next < r1) {
            uint32_t pf = (r1 - r_next) < pf_rows ? (r1 - r_next) : pf_rows;
            l2fetch_1d(jb->qs_all + (size_t)r_next * q_stride, pf * q_stride);
            l2fetch_1d(jb->sc_all + (size_t)r_next * n_groups, pf * sc_bytes);
        }
        if (jb->top2_mode != 0u) {
            float *tile_out = g_top2_tile_out[tid];
            run_q4_stripe_gemm_batch_range_core(
                jb->qs_all + (size_t)r * q_stride, jb->sc_all + (size_t)r * n_groups,
                (const uint8_t *)g_ctx.xb_lohi_st_vtcm, XB_LOHI_STRIDE_BYTES,
                g_xb_sc, g_xb_sum,
                tile_out, AEGON_TOP2_TILE_ROWS, 0u, take, cols, batch, &g_q4st_scratch[tid]
            );
            for (uint32_t t = 0u; t < batch; t++) {
                aegon_top2_update_slice(&g_ctx.thr_top2[tid][t], tile_out + (size_t)t * AEGON_TOP2_TILE_ROWS, r, take);
            }
        } else {
            run_q4_stripe_gemm_batch_range_core(
                jb->qs_all, jb->sc_all,
                (const uint8_t *)g_ctx.xb_lohi_st_vtcm, XB_LOHI_STRIDE_BYTES,
                g_xb_sc, g_xb_sum,
                jb->out, rows, r, r_next, cols, batch, &g_q4st_scratch[tid]
            );
        }
        r = r_next;
    }
}

// 4-thread double-buffered User DMA + striped Q4_G32 batched GEMM slice (supports optional top2_mode).
// Reuses the exact ping-pong UDMA slot/descriptor machinery of run_q4_gemm_batch_udma_slice.
__attribute__((noinline))
static void run_q4_stripe_gemm_batch_udma_slice(uint32_t tid) {
    const q4_gemm_batch_job_t *jb = &g_ctx.gemm_b_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = jb->rows;
    uint32_t cols = jb->cols;
    uint32_t batch = jb->batch;
    uint32_t chunk = (rows + nt - 1u) / nt;
    uint32_t r0 = tid * chunk;
    uint32_t r1 = r0 + chunk;
    if (tid >= 4u || r0 >= rows) return;
    if (r1 > rows) r1 = rows;

    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups * 2u;

    uint32_t max_q_rows = (96u * 1024u) / q_stride;
    uint32_t max_s_rows = (31u * 1024u) / sc_row_bytes;
    uint32_t tile_rows = max_q_rows < max_s_rows ? max_q_rows : max_s_rows;
    uint32_t default_cap = (batch == 1u && cols == 2048u) ? 96u : UDMA_DEFAULT_TILE_CAP;
    uint32_t tile_cap = jb->udma_tile_cap ? jb->udma_tile_cap : default_cap;
    if (tile_rows > tile_cap) tile_rows = tile_cap;
    if (jb->top2_mode != 0u && tile_rows > AEGON_TOP2_TILE_ROWS) tile_rows = AEGON_TOP2_TILE_ROWS;
    if (cols >= 4096u && (cols & 1023u) == 0u) {
        if (tile_rows >= 4u) tile_rows &= ~3u;
        else tile_rows &= ~1u;
    } else if (tile_rows >= 32u) {
        tile_rows &= ~31u;
    } else {
        tile_rows &= ~1u;
    }

    if (__atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) != 0u
        || g_ctx.vtcm_bytes < UDMA_VTCM_MIN_BYTES
        || (cols & 255u) != 0u
        || tile_rows < 2u) {
        __atomic_fetch_or(&g_ctx.gemm_b_job.udma_flags, UDMA_STAT_FLAG_FALLBACK, __ATOMIC_RELAXED);
        run_q4_stripe_gemm_batch_slice(tid);
        return;
    }

    uint8_t *slot_buf[2];
    slot_buf[0] = g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES;
    slot_buf[1] = slot_buf[0] + UDMA_SLOT_BYTES;
    udma_desc_slot_t *desc_bank[2];
    desc_bank[0] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 0u;
    desc_bank[1] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 4u;

    uint32_t ctrl_flags = udma_mode_ctrl_flags(jb->udma_mode);
    uint32_t dm_st = 0u;
    uint32_t sw_flags = UDMA_STAT_FLAG_USED;
    uint32_t fast_b1_2048 = (batch == 1u && cols == 2048u) ? 1u : 0u;

    uint32_t cur = 0u;
    uint32_t r_cur = r0;
    uint32_t take_cur = (r1 - r_cur) < tile_rows ? (r1 - r_cur) : tile_rows;
    {
        udma_desc_1d_t *dq = &desc_bank[0][0].d1;
        udma_desc_1d_t *ds = &desc_bank[0][1].d1;
        udma_build_1d(dq, ds,   jb->qs_all + (size_t)r_cur * q_stride, slot_buf[0] + 0u,          take_cur * q_stride,     ctrl_flags);
        udma_build_1d(ds, NULL, jb->sc_all + (size_t)r_cur * n_groups, slot_buf[0] + 96u * 1024u, take_cur * sc_row_bytes, ctrl_flags);
        udma_desc_publish(dq);
        udma_desc_publish(ds);
        udma_start(dq);
    }
    // Build B=1 act metadata while Tile 0 UDMA is in flight.
    if (fast_b1_2048) {
        q4st_build_act1(&g_q4st_scratch[tid].act.a1, (const uint8_t *)g_ctx.xb_lohi_st_vtcm, XB_LOHI_STRIDE_BYTES, g_xb_sc, g_xb_sum, 0u, 0u);
    }

    while (r_cur < r1) {
        uint32_t dm_raw = 0u;
        int rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
        dm_st |= dm_raw;
        if (rc != UDMA_OK) {
            sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
            __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
            if (jb->top2_mode != 0u) {
                float *tile_out = g_top2_tile_out[tid];
                for (uint32_t rf = r_cur; rf < r1; rf += AEGON_TOP2_TILE_ROWS) {
                    uint32_t tk = (r1 - rf) < AEGON_TOP2_TILE_ROWS ? (r1 - rf) : AEGON_TOP2_TILE_ROWS;
                    run_q4_stripe_gemm_batch_range_core(
                        jb->qs_all + (size_t)rf * q_stride, jb->sc_all + (size_t)rf * n_groups,
                        (const uint8_t *)g_ctx.xb_lohi_st_vtcm, XB_LOHI_STRIDE_BYTES,
                        g_xb_sc, g_xb_sum,
                        tile_out, AEGON_TOP2_TILE_ROWS, 0u, tk, cols, batch, &g_q4st_scratch[tid]
                    );
                    for (uint32_t t = 0u; t < batch; t++) {
                        aegon_top2_update_slice(&g_ctx.thr_top2[tid][t], tile_out + (size_t)t * AEGON_TOP2_TILE_ROWS, rf, tk);
                    }
                }
            } else {
                run_q4_stripe_gemm_batch_range_core(
                    jb->qs_all, jb->sc_all,
                    (const uint8_t *)g_ctx.xb_lohi_st_vtcm, XB_LOHI_STRIDE_BYTES,
                    g_xb_sc, g_xb_sum,
                    jb->out, rows, r_cur, r1, cols, batch, &g_q4st_scratch[tid]
                );
            }
            break;
        }

        uint32_t r_next = r_cur + take_cur;
        uint32_t take_next = 0u;
        uint32_t nxt = cur ^ 1u;
        if (r_next < r1) {
            take_next = (r1 - r_next) < tile_rows ? (r1 - r_next) : tile_rows;
            udma_desc_1d_t *dq = &desc_bank[nxt][0].d1;
            udma_desc_1d_t *ds = &desc_bank[nxt][1].d1;
            udma_build_1d(dq, ds,   jb->qs_all + (size_t)r_next * q_stride, slot_buf[nxt] + 0u,          take_next * q_stride,     ctrl_flags);
            udma_build_1d(ds, NULL, jb->sc_all + (size_t)r_next * n_groups, slot_buf[nxt] + 96u * 1024u, take_next * sc_row_bytes, ctrl_flags);
            udma_desc_publish(dq);
            udma_desc_publish(ds);
            udma_start(dq);
        }

        const uint8_t *qs_tile = slot_buf[cur];
        const uint16_t *sc_tile = (const uint16_t *)(slot_buf[cur] + 96u * 1024u);
        if (jb->top2_mode != 0u) {
            float *tile_out = g_top2_tile_out[tid];
            if (fast_b1_2048 && (take_cur & 31u) == 0u) {
                q4st_2048_4x1_blk32(
                    (const HVX_Vector *)qs_tile, (const HVX_Vector *)sc_tile,
                    &g_q4st_scratch[tid], tile_out, take_cur >> 5
                );
            } else {
                run_q4_stripe_gemm_batch_range_core(
                    qs_tile, sc_tile,
                    (const uint8_t *)g_ctx.xb_lohi_st_vtcm, XB_LOHI_STRIDE_BYTES,
                    g_xb_sc, g_xb_sum,
                    tile_out, AEGON_TOP2_TILE_ROWS, 0u, take_cur, cols, batch, &g_q4st_scratch[tid]
                );
            }
            for (uint32_t t = 0u; t < batch; t++) {
                aegon_top2_update_slice(&g_ctx.thr_top2[tid][t], tile_out + (size_t)t * AEGON_TOP2_TILE_ROWS, r_cur, take_cur);
            }
        } else if (fast_b1_2048 && (take_cur & 31u) == 0u) {
            q4st_2048_4x1_blk32(
                (const HVX_Vector *)qs_tile, (const HVX_Vector *)sc_tile,
                &g_q4st_scratch[tid], jb->out + r_cur, take_cur >> 5
            );
        } else {
            run_q4_stripe_gemm_batch_range_core(
                qs_tile, sc_tile,
                (const uint8_t *)g_ctx.xb_lohi_st_vtcm, XB_LOHI_STRIDE_BYTES,
                g_xb_sc, g_xb_sum,
                jb->out + r_cur, rows, 0u, take_cur, cols, batch, &g_q4st_scratch[tid]
            );
        }

        r_cur = r_next;
        take_cur = take_next;
        cur = nxt;
    }

    __atomic_fetch_or(&g_ctx.gemm_b_job.udma_status, dm_st, __ATOMIC_RELAXED);
    __atomic_fetch_or(&g_ctx.gemm_b_job.udma_flags, sw_flags, __ATOMIC_RELAXED);
}

// Pure-HVX 16-group (512-weight = 128B) Q2_G32 raw dot-product helper (NO vror!).
// Uses Q6_Vub_vlsr_VubR (eliminates 1 vand for w3!) and returns raw adjacent-pair word sums
// to be combined via Deal-Then-Add hvx_deal_add_w(d1, d0).
static __attribute__((always_inline)) inline HVX_Vector hvx_q2_dot16(
    HVX_Vector p, HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3, HVX_Vector v_03
) {
    HVX_Vector w0 = Q6_V_vand_VV(p, v_03);
    HVX_Vector w1 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p, 2), v_03);
    HVX_Vector w2 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p, 4), v_03);
    HVX_Vector w3 = Q6_Vub_vlsr_VubR(p, 6);
    HVX_Vector d = Q6_Vw_vrmpy_VubVb(w0, x0);
    d = Q6_Vw_vrmpyacc_VwVubVb(d, w1, x1);
    d = Q6_Vw_vrmpyacc_VwVubVb(d, w2, x2);
    d = Q6_Vw_vrmpyacc_VwVubVb(d, w3, x3);
    return d;
}

// Pure-HVX quantizer for Q2_G32 quarter-packed format (0.5*scale f16 + 3*sum_x i32) with optional in-register FWHT.
// Never mutates `x` (safe for async MoE hits + finish paths that both read g_q4_mixed_in!).
static void quantize_act_q2g32_had(
    const float *x, uint32_t cols, uint32_t had_log2,
    int8_t *xq0, int8_t *xq1, int8_t *xq2, int8_t *xq3,
    uint16_t *x_sc_hf, int32_t *x_sum_x3
) {
    uint32_t n_groups = cols >> 5;
    uint32_t n_g16 = n_groups >> 4;
    uint32_t x_al = (((uintptr_t)x) & 127u) == 0u;
    HVX_Vector *vq0 = (HVX_Vector *)xq0;
    HVX_Vector *vq1 = (HVX_Vector *)xq1;
    HVX_Vector *vq2 = (HVX_Vector *)xq2;
    HVX_Vector *vq3 = (HVX_Vector *)xq3;
    HVX_Vector v_zero = Q6_V_vzero();

    for (uint32_t g16 = 0; g16 < n_g16; g16++) {
        uint32_t g_base = g16 << 4;
        HVX_Vector acc0 = v_zero, acc1 = v_zero, acc2 = v_zero, acc3 = v_zero;
        for (uint32_t q4 = 0; q4 < 16u; q4 += 4u) {
            uint32_t g0 = g_base + q4;
            HVX_Vector v[4];
            for (uint32_t j = 0; j < 4u; j++) {
                const float *p = x + ((g0 + j) << 5);
                v[j] = x_al ? *(const HVX_Vector *)p : hvx_load_unaligned(p);
            }
            hvx_fwht_apply4(&v[0], &v[1], &v[2], &v[3], had_log2);
            for (uint32_t j = 0; j < 4u; j++) {
                uint32_t g = g0 + j;
                HVX_Vector vb = hvx_quant_group32_q2_vec(v[j], &x_sc_hf[g], &x_sum_x3[g]);
                acc0 = Q6_V_valign_VVR(vb, acc0, 8);
                acc1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 8), acc1, 8);
                acc2 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc2, 8);
                acc3 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 24), acc3, 8);
            }
        }
        vq0[g16] = acc0;
        vq1[g16] = acc1;
        vq2[g16] = acc2;
        vq3[g16] = acc3;
    }

    uint32_t pad_end = (n_groups + 63u) & ~63u;
    for (uint32_t g = n_groups; g < pad_end; g++) {
        x_sc_hf[g] = 0;
        x_sum_x3[g] = 0;
    }
}

static inline void quantize_act_q2g32(
    const float *x, uint32_t cols,
    int8_t *xq0, int8_t *xq1, int8_t *xq2, int8_t *xq3,
    uint16_t *x_sc_hf, int32_t *x_sum_x3
) {
    quantize_act_q2g32_had(x, cols, 0u, xq0, xq1, xq2, xq3, x_sc_hf, x_sum_x3);
}

// Fast-path always_inline Q2_G32 row accumulator (returns unreduced QF32 acc for 2-row reduction!).
// Uses Deal-Then-Add hvx_deal_add_w and masked unaligned scale tail (ZERO sc_pad64 copy, ZERO memmove@plt!).
static __attribute__((always_inline)) inline HVX_Vector hvx_q2g32_dot_row_fast_acc(
    const HVX_Vector * __restrict qv, const uint16_t * __restrict sc_row, uint32_t n_hvx,
    const HVX_Vector * __restrict xq0, const HVX_Vector * __restrict xq1,
    const HVX_Vector * __restrict xq2, const HVX_Vector * __restrict xq3,
    const HVX_Vector * __restrict x_sc_hf_v, const HVX_Vector * __restrict x_sum_x3_v,
    HVX_Vector v_03, HVX_Vector v_zero, HVX_Vector v_tail_mask
) {
    uint32_t n_sb = n_hvx >> 2;
    uint32_t rem = n_hvx & 3u;
    HVX_Vector acc = v_zero;

    for (uint32_t sb = 0; sb < n_sb; sb++) {
        uint32_t b = sb << 2;
        HVX_Vector d0 = hvx_q2_dot16(qv[b + 0u], xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03);
        HVX_Vector d1 = hvx_q2_dot16(qv[b + 1u], xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03);
        HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
        dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x3_v[sb * 2u + 0u]);

        HVX_Vector d2 = hvx_q2_dot16(qv[b + 2u], xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03);
        HVX_Vector d3 = hvx_q2_dot16(qv[b + 3u], xq0[b + 3u], xq1[b + 3u], xq2[b + 3u], xq3[b + 3u], v_03);
        HVX_Vector dots_hi = hvx_deal_add_w(d3, d2);
        dots_hi = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_hi, dots_hi), x_sum_x3_v[sb * 2u + 1u]);

        HVX_VectorPair eo = Q6_W_vdeal_VVR(dots_hi, dots_lo, -4);
        HVX_Vector w_sc_hf = hvx_load_unaligned(sc_row + (sb << 6));
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, x_sc_hf_v[sb]);
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }

    if (rem > 0u) {
        uint32_t b = n_sb << 2;
        HVX_Vector d0 = hvx_q2_dot16(qv[b + 0u], xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03);
        HVX_Vector d1 = (rem >= 2u) ? hvx_q2_dot16(qv[b + 1u], xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03) : v_zero;
        HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
        dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x3_v[n_sb * 2u + 0u]);

        HVX_Vector dots_hi = v_zero;
        if (rem >= 3u) {
            HVX_Vector d2 = hvx_q2_dot16(qv[b + 2u], xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03);
            dots_hi = hvx_deal_add_w(v_zero, d2);
            dots_hi = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_hi, dots_hi), x_sum_x3_v[n_sb * 2u + 1u]);
        }

        HVX_Vector w_sc_hf = Q6_V_vand_VV(hvx_load_unaligned(sc_row + (n_sb << 6)), v_tail_mask);
        HVX_VectorPair eo = Q6_W_vdeal_VVR(dots_hi, dots_lo, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, x_sc_hf_v[n_sb]);
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
    return acc;
}

// Boundary-safe Q2_G32 row dot product for the final 1..2 rows when rem > 0.
// Unrolled 32B scalar copies prevent LLVM LoopIdiomRecognize from emitting memmove@plt!
__attribute__((noinline))
static float hvx_q2g32_dot_row_safe(
    const HVX_Vector * __restrict qv, const uint16_t * __restrict sc_row, uint32_t n_hvx,
    const HVX_Vector * __restrict xq0, const HVX_Vector * __restrict xq1,
    const HVX_Vector * __restrict xq2, const HVX_Vector * __restrict xq3,
    const HVX_Vector * __restrict x_sc_hf_v, const HVX_Vector * __restrict x_sum_x3_v,
    HVX_Vector v_03, HVX_Vector v_zero, uint64_t * __restrict sc_pad64
) {
    uint32_t n_sb = n_hvx >> 2;
    uint32_t rem = n_hvx & 3u;
    HVX_Vector acc = v_zero;

    for (uint32_t sb = 0; sb < n_sb; sb++) {
        uint32_t b = sb << 2;
        HVX_Vector d0 = hvx_q2_dot16(qv[b + 0u], xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03);
        HVX_Vector d1 = hvx_q2_dot16(qv[b + 1u], xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03);
        HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
        dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x3_v[sb * 2u + 0u]);

        HVX_Vector d2 = hvx_q2_dot16(qv[b + 2u], xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03);
        HVX_Vector d3 = hvx_q2_dot16(qv[b + 3u], xq0[b + 3u], xq1[b + 3u], xq2[b + 3u], xq3[b + 3u], v_03);
        HVX_Vector dots_hi = hvx_deal_add_w(d3, d2);
        dots_hi = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_hi, dots_hi), x_sum_x3_v[sb * 2u + 1u]);

        HVX_VectorPair eo = Q6_W_vdeal_VVR(dots_hi, dots_lo, -4);
        HVX_Vector w_sc_hf = hvx_load_unaligned(sc_row + (sb << 6));
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, x_sc_hf_v[sb]);
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }

    if (rem > 0u) {
        uint32_t b = n_sb << 2;
        HVX_Vector d0 = hvx_q2_dot16(qv[b + 0u], xq0[b + 0u], xq1[b + 0u], xq2[b + 0u], xq3[b + 0u], v_03);
        HVX_Vector d1 = (rem >= 2u) ? hvx_q2_dot16(qv[b + 1u], xq0[b + 1u], xq1[b + 1u], xq2[b + 1u], xq3[b + 1u], v_03) : v_zero;
        HVX_Vector dots_lo = hvx_deal_add_w(d1, d0);
        dots_lo = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_lo, dots_lo), x_sum_x3_v[n_sb * 2u + 0u]);

        HVX_Vector dots_hi = v_zero;
        if (rem >= 3u) {
            HVX_Vector d2 = hvx_q2_dot16(qv[b + 2u], xq0[b + 2u], xq1[b + 2u], xq2[b + 2u], xq3[b + 2u], v_03);
            dots_hi = hvx_deal_add_w(v_zero, d2);
            dots_hi = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(dots_hi, dots_hi), x_sum_x3_v[n_sb * 2u + 1u]);
        }

        *(HVX_Vector *)sc_pad64 = v_zero;
        const uint64_t * __restrict s_tail64 = (const uint64_t *)(sc_row + (n_sb << 6));
        sc_pad64[0] = s_tail64[0]; sc_pad64[1] = s_tail64[1];
        sc_pad64[2] = s_tail64[2]; sc_pad64[3] = s_tail64[3];
        if (rem >= 2u) {
            sc_pad64[4] = s_tail64[4]; sc_pad64[5] = s_tail64[5];
            sc_pad64[6] = s_tail64[6]; sc_pad64[7] = s_tail64[7];
        }
        if (rem >= 3u) {
            sc_pad64[8]  = s_tail64[8];  sc_pad64[9]  = s_tail64[9];
            sc_pad64[10] = s_tail64[10]; sc_pad64[11] = s_tail64[11];
        }
        HVX_Vector w_sc_hf = *(const HVX_Vector *)sc_pad64;
        HVX_VectorPair eo = Q6_W_vdeal_VVR(dots_hi, dots_lo, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, x_sc_hf_v[n_sb]);
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
    return hvx_reduce_qf32_scalar(acc);
}

// Helper: execute a row range [r0..r1) of Q2_G32 GEMV via l2fetch.
// Shared by run_q2_g32_gemv_slice and the Q2_G32 UDMA fallback path.
static void run_q2_g32_gemv_range(const q2_g32_job_t *jb, uint32_t r0, uint32_t r1, uint32_t tid) {
    if (r0 >= r1) return;
    uint32_t rows = jb->rows;
    uint32_t cols = jb->cols;

    uint32_t q_stride = cols >> 2;
    uint32_t n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups * 2u;
    uint32_t n_hvx = cols >> 9;
    uint32_t rem = n_hvx & 3u;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];

    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_tail_mask = v_zero;
    if (rem > 0u) {
        *(HVX_Vector *)sc_pad64 = v_zero;
        for (uint32_t k = 0; k < (rem << 2); k++) sc_pad64[k] = ~0ULL;
        v_tail_mask = *(const HVX_Vector *)sc_pad64;
    }

    uint32_t r1_fast = r1;
    if (rem > 0u) {
        uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
        uint32_t limit = (rows > tail_safe) ? (rows - tail_safe) : 0u;
        if (r1_fast > limit) r1_fast = (limit > r0) ? limit : r0;
    }

    const HVX_Vector *xq0 = (const HVX_Vector *)g_x_q2g[0];
    const HVX_Vector *xq1 = (const HVX_Vector *)g_x_q2g[1];
    const HVX_Vector *xq2 = (const HVX_Vector *)g_x_q2g[2];
    const HVX_Vector *xq3 = (const HVX_Vector *)g_x_q2g[3];
    const HVX_Vector *x_sc_hf_v = (const HVX_Vector *)g_x_q2g_sc_hf;
    const HVX_Vector *x_sum_x3_v = (const HVX_Vector *)g_x_q2g_sum_x3;

    // Warmup L2 prefetch for first 16 rows (qs + sc)
    uint32_t warm = (r1 - r0) < 16u ? (r1 - r0) : 16u;
    l2fetch_1d(jb->qs_all + (size_t)r0 * q_stride, warm * q_stride);
    l2fetch_1d(jb->sc_all + (size_t)r0 * n_groups, warm * sc_row_bytes);

    uint32_t r = r0;
    for (; r + 1u < r1_fast; r += 2u) {
        if (((r - r0) & 15u) == 0u && r + 16u < r1) {
            uint32_t pf = (r1 - (r + 16u)) < 16u ? (r1 - (r + 16u)) : 16u;
            l2fetch_1d(jb->qs_all + (size_t)(r + 16u) * q_stride, pf * q_stride);
            l2fetch_1d(jb->sc_all + (size_t)(r + 16u) * n_groups, pf * sc_row_bytes);
        }
        HVX_Vector a0 = hvx_q2g32_dot_row_fast_acc(
            (const HVX_Vector *)(jb->qs_all + (size_t)(r + 0u) * q_stride),
            jb->sc_all + (size_t)(r + 0u) * n_groups,
            n_hvx, xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x3_v, v_03, v_zero, v_tail_mask
        );
        HVX_Vector a1 = hvx_q2g32_dot_row_fast_acc(
            (const HVX_Vector *)(jb->qs_all + (size_t)(r + 1u) * q_stride),
            jb->sc_all + (size_t)(r + 1u) * n_groups,
            n_hvx, xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x3_v, v_03, v_zero, v_tail_mask
        );
        hvx_reduce2_qf32_store(a0, a1, &jb->out[r + 0u], &jb->out[r + 1u]);
    }
    if (r < r1_fast) {
        HVX_Vector a0 = hvx_q2g32_dot_row_fast_acc(
            (const HVX_Vector *)(jb->qs_all + (size_t)r * q_stride),
            jb->sc_all + (size_t)r * n_groups,
            n_hvx, xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x3_v, v_03, v_zero, v_tail_mask
        );
        jb->out[r] = hvx_reduce_qf32_scalar(a0);
        r++;
    }
    for (; r < r1; r++) {
        jb->out[r] = hvx_q2g32_dot_row_safe(
            (const HVX_Vector *)(jb->qs_all + (size_t)r * q_stride),
            jb->sc_all + (size_t)r * n_groups,
            n_hvx, xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x3_v, v_03, v_zero, sc_pad64
        );
    }
}

// 4-HVX Symmetric 2.5 bpw Q2_G32 GEMV (2-row interleaved, Deal-Then-Add, scale prefetch, ZERO memmove@plt!)
__attribute__((noinline))
static void run_q2_g32_gemv_slice(uint32_t tid) {
    const q2_g32_job_t *jb = &g_ctx.q2g_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = jb->rows;
    uint32_t chunk = (rows + nt - 1u) / nt;
    uint32_t r0 = tid * chunk;
    uint32_t r1 = r0 + chunk;
    if (r0 >= rows) return;
    if (r1 > rows) r1 = rows;
    run_q2_g32_gemv_range(jb, r0, r1, tid);
}

// Dedicated VTCM no-l2fetch Q2_G32 tile compute leaf (ZERO l2fetch, ZERO HVX spills!).
// Caller guarantees qs_sub is 128B-aligned in VTCM and sc_sub has >= 256B safe tail padding in VTCM.
__attribute__((noinline))
static void run_q2_g32_gemv_subblock_vtcm(
    const uint8_t * __restrict qs_sub, const uint16_t * __restrict sc_sub,
    float * __restrict out_sub, uint32_t n_rows, uint32_t cols, HVX_Vector v_tail_mask
) {
    uint32_t q_stride = cols >> 2;
    uint32_t n_groups = cols >> 5;
    uint32_t n_hvx    = cols >> 9;

    const HVX_Vector *xq0       = (const HVX_Vector *)g_x_q2g[0];
    const HVX_Vector *xq1       = (const HVX_Vector *)g_x_q2g[1];
    const HVX_Vector *xq2       = (const HVX_Vector *)g_x_q2g[2];
    const HVX_Vector *xq3       = (const HVX_Vector *)g_x_q2g[3];
    const HVX_Vector *x_sc_hf_v = (const HVX_Vector *)g_x_q2g_sc_hf;
    const HVX_Vector *x_sum_x3_v = (const HVX_Vector *)g_x_q2g_sum_x3;
    HVX_Vector v_03   = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t r = 0u;
    for (; r + 1u < n_rows; r += 2u) {
#ifdef __hexagon__
        __asm__ volatile("" : "+r"(xq0), "+r"(xq1), "+r"(xq2), "+r"(xq3), "+r"(x_sc_hf_v), "+r"(x_sum_x3_v));
#endif
        HVX_Vector a0 = hvx_q2g32_dot_row_fast_acc(
            (const HVX_Vector *)(qs_sub + (size_t)(r + 0u) * q_stride),
            sc_sub + (size_t)(r + 0u) * n_groups,
            n_hvx, xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x3_v, v_03, v_zero, v_tail_mask
        );
        HVX_Vector a1 = hvx_q2g32_dot_row_fast_acc(
            (const HVX_Vector *)(qs_sub + (size_t)(r + 1u) * q_stride),
            sc_sub + (size_t)(r + 1u) * n_groups,
            n_hvx, xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x3_v, v_03, v_zero, v_tail_mask
        );
        hvx_reduce2_qf32_store(a0, a1, &out_sub[r + 0u], &out_sub[r + 1u]);
    }
    if (r < n_rows) {
        HVX_Vector a0 = hvx_q2g32_dot_row_fast_acc(
            (const HVX_Vector *)(qs_sub + (size_t)r * q_stride),
            sc_sub + (size_t)r * n_groups,
            n_hvx, xq0, xq1, xq2, xq3, x_sc_hf_v, x_sum_x3_v, v_03, v_zero, v_tail_mask
        );
        out_sub[r] = hvx_reduce_qf32_scalar(a0);
    }
}

// Hardware User DMA double-buffered LPDDR5X -> 8 MB VTCM Q2_G32 GEMV!
// Per-thread 128 KB ping-pong slot layout:
//   [0  ..  96 KB) : qs (128B aligned)
//   [96 .. 128 KB) : sc (128B aligned, >= 1024 B safe tail padding in VTCM)
__attribute__((noinline))
static void run_q2_g32_gemv_udma_slice(uint32_t tid) {
    const q2_g32_job_t *jb = &g_ctx.q2g_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = jb->rows;
    uint32_t cols = jb->cols;
    uint32_t chunk = (rows + nt - 1u) / nt;
    uint32_t r0 = tid * chunk;
    uint32_t r1 = r0 + chunk;
    if (r0 >= rows) return;
    if (r1 > rows) r1 = rows;

    uint32_t q_stride     = cols >> 2;
    uint32_t n_groups     = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1;

    uint32_t max_q_rows = (96u * 1024u) / q_stride;
    uint32_t max_s_rows = (31u * 1024u) / sc_row_bytes; // leaves >= 1024B safe tail padding
    uint32_t tile_rows  = max_q_rows < max_s_rows ? max_q_rows : max_s_rows;
    uint32_t tile_cap   = jb->udma_tile_cap ? jb->udma_tile_cap : UDMA_DEFAULT_TILE_CAP;
    if (tile_rows > tile_cap) tile_rows = tile_cap;
    tile_rows &= ~1u;

    if (__atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) != 0u
        || g_ctx.vtcm_bytes < UDMA_VTCM_MIN_BYTES
        || (cols & 511u) != 0u
        || tile_rows < 2u) {
        __atomic_fetch_or(&g_ctx.q2g_job.udma_flags, UDMA_STAT_FLAG_FALLBACK, __ATOMIC_RELAXED);
        run_q2_g32_gemv_range(jb, r0, r1, tid);
        return;
    }

    uint32_t n_hvx = cols >> 9;
    uint32_t rem = n_hvx & 3u;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_tail_mask = v_zero;
    if (rem > 0u) {
        *(HVX_Vector *)sc_pad64 = v_zero;
        for (uint32_t k = 0; k < (rem << 2); k++) sc_pad64[k] = ~0ULL;
        v_tail_mask = *(const HVX_Vector *)sc_pad64;
    }

    uint8_t *slot_buf[2];
    slot_buf[0] = g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES;
    slot_buf[1] = slot_buf[0] + UDMA_SLOT_BYTES;
    udma_desc_slot_t *desc_bank[2];
    desc_bank[0] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 0u;
    desc_bank[1] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 4u;

    uint32_t ctrl_flags = udma_mode_ctrl_flags(jb->udma_mode);
    uint32_t dm_st = 0u;
    uint32_t sw_flags = UDMA_STAT_FLAG_USED;

    uint32_t cur = 0u;
    uint32_t r_cur = r0;
    uint32_t take_cur = (r1 - r_cur) < tile_rows ? (r1 - r_cur) : tile_rows;
    {
        udma_desc_1d_t *dq = &desc_bank[0][0].d1;
        udma_desc_1d_t *ds = &desc_bank[0][1].d1;
        udma_build_1d(dq, ds,   jb->qs_all + (size_t)r_cur * q_stride, slot_buf[0] + 0u,          take_cur * q_stride,     ctrl_flags);
        udma_build_1d(ds, NULL, jb->sc_all + (size_t)r_cur * n_groups, slot_buf[0] + 96u * 1024u, take_cur * sc_row_bytes, ctrl_flags);
        udma_desc_publish(dq);
        udma_desc_publish(ds);
        udma_start(dq);
    }

    while (r_cur < r1) {
        uint32_t dm_raw = 0u;
        int rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
        dm_st |= dm_raw;
        if (rc != UDMA_OK) {
            sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
            __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
            run_q2_g32_gemv_range(jb, r_cur, r1, tid);
            break;
        }

        uint32_t r_next = r_cur + take_cur;
        uint32_t take_next = 0u;
        uint32_t nxt = cur ^ 1u;
        if (r_next < r1) {
            take_next = (r1 - r_next) < tile_rows ? (r1 - r_next) : tile_rows;
            udma_desc_1d_t *dq = &desc_bank[nxt][0].d1;
            udma_desc_1d_t *ds = &desc_bank[nxt][1].d1;
            udma_build_1d(dq, ds,   jb->qs_all + (size_t)r_next * q_stride, slot_buf[nxt] + 0u,          take_next * q_stride,     ctrl_flags);
            udma_build_1d(ds, NULL, jb->sc_all + (size_t)r_next * n_groups, slot_buf[nxt] + 96u * 1024u, take_next * sc_row_bytes, ctrl_flags);
            udma_desc_publish(dq);
            udma_desc_publish(ds);
            udma_start(dq);
        }

        run_q2_g32_gemv_subblock_vtcm(
            slot_buf[cur],
            (const uint16_t *)(slot_buf[cur] + 96u * 1024u),
            jb->out + r_cur,
            take_cur, cols, v_tail_mask
        );

        r_cur = r_next;
        take_cur = take_next;
        cur = nxt;
    }

    __atomic_fetch_or(&g_ctx.q2g_job.udma_status, dm_st, __ATOMIC_RELAXED);
    __atomic_fetch_or(&g_ctx.q2g_job.udma_flags, sw_flags, __ATOMIC_RELAXED);
}

// 4-HVX Pure-HVX `.aegon` Q2_G32 MoE Experts (sequential gate->up->down, 2-row interleaved,
// cross-handoff l2fetch, pure-HVX SiLU + quantize, ZERO memmove@plt, ZERO stack bloat!)
__attribute__((noinline))
static void run_q2g32_experts_slice(uint32_t tid) {
    const q2k_experts_job_t *ej = &g_ctx.q2k_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t top_k = ej->top_k;
    uint32_t hs = ej->hs;
    uint32_t inter = ej->inter;

    uint32_t g_q_stride = hs >> 2;
    uint32_t g_n_groups = hs >> 5;
    uint32_t g_sc_row_bytes = g_n_groups * 2u;
    uint32_t g_n_hvx = hs >> 9;
    uint32_t g_rem = g_n_hvx & 3u;
    uint32_t g_sc_off = ((inter * g_q_stride) + 127u) & ~127u;

    uint32_t d_q_stride = inter >> 2;
    uint32_t d_n_groups = inter >> 5;
    uint32_t d_sc_row_bytes = d_n_groups * 2u;
    uint32_t d_n_hvx = inter >> 9;
    uint32_t d_sc_off = ((hs * d_q_stride) + 127u) & ~127u;
    uint32_t d_rem = d_n_hvx & 3u;

    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_zero = Q6_V_vzero();
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    HVX_Vector v_g_mask = v_zero;
    if (g_rem > 0u) {
        *(HVX_Vector *)sc_pad64 = v_zero;
        for (uint32_t j = 0; j < (g_rem << 2); j++) sc_pad64[j] = ~0ULL;
        v_g_mask = *(const HVX_Vector *)sc_pad64;
    }
    uint32_t g_r1_fast = inter;
    if (g_rem > 0u) {
        uint32_t tail_safe = (256u + g_sc_row_bytes - 1u) / g_sc_row_bytes;
        g_r1_fast = (inter > tail_safe) ? (inter - tail_safe) : 0u;
    }

    HVX_Vector v_d_mask = v_zero;
    if (d_rem > 0u) {
        *(HVX_Vector *)sc_pad64 = v_zero;
        for (uint32_t j = 0; j < (d_rem << 2); j++) sc_pad64[j] = ~0ULL;
        v_d_mask = *(const HVX_Vector *)sc_pad64;
    }
    uint32_t d_r1_fast = hs;
    if (d_rem > 0u) {
        uint32_t tail_safe = (256u + d_sc_row_bytes - 1u) / d_sc_row_bytes;
        d_r1_fast = (hs > tail_safe) ? (hs - tail_safe) : 0u;
    }

    const HVX_Vector *gx0 = (const HVX_Vector *)g_x_q2g[0];
    const HVX_Vector *gx1 = (const HVX_Vector *)g_x_q2g[1];
    const HVX_Vector *gx2 = (const HVX_Vector *)g_x_q2g[2];
    const HVX_Vector *gx3 = (const HVX_Vector *)g_x_q2g[3];
    const HVX_Vector *g_xsc = (const HVX_Vector *)g_x_q2g_sc_hf;
    const HVX_Vector *g_xsum = (const HVX_Vector *)g_x_q2g_sum_x3;

    float *gate_buf = g_q4_thr_gate[tid];
    float *up_buf   = g_q4_thr_up[tid];
    int8_t in_q0[256] __attribute__((aligned(128)));
    int8_t in_q1[256] __attribute__((aligned(128)));
    int8_t in_q2[256] __attribute__((aligned(128)));
    int8_t in_q3[256] __attribute__((aligned(128)));
    uint16_t in_sc[64] __attribute__((aligned(128)));
    int32_t in_sum[64] __attribute__((aligned(128)));

    for (uint32_t k = tid; k < top_k; k += nt) {
        const uint8_t *base = (const uint8_t *)(uintptr_t)ej->exp_dsp_va[k];
        uint32_t slot = (uint32_t)ej->exp_slot[k];
        float *exp_dst = ej->exp_out_base + (size_t)slot * hs;
        ej->exp_w_base[slot] = ej->top_w[k];
        const uint8_t *gate_qs = base;
        const uint16_t *gate_sc = (const uint16_t *)(base + g_sc_off);
        const uint8_t *up_qs = base + ej->gate_bytes;
        const uint16_t *up_sc = (const uint16_t *)(up_qs + g_sc_off);
        const uint8_t *down_qs = up_qs + ej->up_bytes;
        const uint16_t *down_sc = (const uint16_t *)(down_qs + d_sc_off);

        // Phase 1: Sequential gate[0..inter] (2-row interleaved + scale prefetch + handoff to up)
        uint32_t g_warm = inter < 16u ? inter : 16u;
        l2fetch_1d(gate_qs, g_warm * g_q_stride);
        l2fetch_1d(gate_sc, g_warm * g_sc_row_bytes);
        uint32_t r = 0u;
        for (; r + 1u < g_r1_fast; r += 2u) {
            if ((r & 15u) == 0u) {
                if (r + 16u < inter) {
                    uint32_t pf = (inter - (r + 16u)) < 16u ? (inter - (r + 16u)) : 16u;
                    l2fetch_1d(gate_qs + (size_t)(r + 16u) * g_q_stride, pf * g_q_stride);
                    l2fetch_1d(gate_sc + (size_t)(r + 16u) * g_n_groups, pf * g_sc_row_bytes);
                } else {
                    l2fetch_1d(up_qs, g_warm * g_q_stride);
                    l2fetch_1d(up_sc, g_warm * g_sc_row_bytes);
                }
            }
            HVX_Vector a0 = hvx_q2g32_dot_row_fast_acc(
                (const HVX_Vector *)(gate_qs + (size_t)(r + 0u) * g_q_stride),
                gate_sc + (size_t)(r + 0u) * g_n_groups,
                g_n_hvx, gx0, gx1, gx2, gx3, g_xsc, g_xsum, v_03, v_zero, v_g_mask
            );
            HVX_Vector a1 = hvx_q2g32_dot_row_fast_acc(
                (const HVX_Vector *)(gate_qs + (size_t)(r + 1u) * g_q_stride),
                gate_sc + (size_t)(r + 1u) * g_n_groups,
                g_n_hvx, gx0, gx1, gx2, gx3, g_xsc, g_xsum, v_03, v_zero, v_g_mask
            );
            hvx_reduce2_qf32_store(a0, a1, &gate_buf[r + 0u], &gate_buf[r + 1u]);
        }
        for (; r < inter; r++) {
            gate_buf[r] = hvx_q2g32_dot_row_safe(
                (const HVX_Vector *)(gate_qs + (size_t)r * g_q_stride),
                gate_sc + (size_t)r * g_n_groups,
                g_n_hvx, gx0, gx1, gx2, gx3, g_xsc, g_xsum, v_03, v_zero, sc_pad64
            );
        }

        // Phase 2: Sequential up[0..inter] (2-row interleaved + scale prefetch + handoff to down)
        uint32_t d_warm = hs < 32u ? hs : 32u;
        r = 0u;
        for (; r + 1u < g_r1_fast; r += 2u) {
            if ((r & 15u) == 0u) {
                if (r + 16u < inter) {
                    uint32_t pf = (inter - (r + 16u)) < 16u ? (inter - (r + 16u)) : 16u;
                    l2fetch_1d(up_qs + (size_t)(r + 16u) * g_q_stride, pf * g_q_stride);
                    l2fetch_1d(up_sc + (size_t)(r + 16u) * g_n_groups, pf * g_sc_row_bytes);
                } else {
                    l2fetch_1d(down_qs, d_warm * d_q_stride);
                    l2fetch_1d(down_sc, d_warm * d_sc_row_bytes);
                }
            }
            HVX_Vector a0 = hvx_q2g32_dot_row_fast_acc(
                (const HVX_Vector *)(up_qs + (size_t)(r + 0u) * g_q_stride),
                up_sc + (size_t)(r + 0u) * g_n_groups,
                g_n_hvx, gx0, gx1, gx2, gx3, g_xsc, g_xsum, v_03, v_zero, v_g_mask
            );
            HVX_Vector a1 = hvx_q2g32_dot_row_fast_acc(
                (const HVX_Vector *)(up_qs + (size_t)(r + 1u) * g_q_stride),
                up_sc + (size_t)(r + 1u) * g_n_groups,
                g_n_hvx, gx0, gx1, gx2, gx3, g_xsc, g_xsum, v_03, v_zero, v_g_mask
            );
            hvx_reduce2_qf32_store(a0, a1, &up_buf[r + 0u], &up_buf[r + 1u]);
        }
        for (; r < inter; r++) {
            up_buf[r] = hvx_q2g32_dot_row_safe(
                (const HVX_Vector *)(up_qs + (size_t)r * g_q_stride),
                up_sc + (size_t)r * g_n_groups,
                g_n_hvx, gx0, gx1, gx2, gx3, g_xsc, g_xsum, v_03, v_zero, sc_pad64
            );
        }

        // Phase 3: Pure-HVX 32-lane SwiGLU + optional FWHT + HVX Q2_G32 quantize
        HVX_Vector *gv = (HVX_Vector *)gate_buf;
        const HVX_Vector *uv = (const HVX_Vector *)up_buf;
        uint32_t inter_v = inter >> 5;
        for (uint32_t v = 0; v < inter_v; v++) {
            gv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_silu_fast(gv[v]), uv[v]));
        }
        quantize_act_q2g32_had(gate_buf, inter, ej->exps_had_log2, in_q0, in_q1, in_q2, in_q3, in_sc, in_sum);
        const HVX_Vector *dx0 = (const HVX_Vector *)in_q0;
        const HVX_Vector *dx1 = (const HVX_Vector *)in_q1;
        const HVX_Vector *dx2 = (const HVX_Vector *)in_q2;
        const HVX_Vector *dx3 = (const HVX_Vector *)in_q3;
        const HVX_Vector *d_xsc = (const HVX_Vector *)in_sc;
        const HVX_Vector *d_xsum = (const HVX_Vector *)in_sum;

        // Phase 4: 2-row interleaved down[0..hs] with scale prefetch & r < d_r1_fast split
        r = 0u;
        for (; r + 1u < d_r1_fast; r += 2u) {
            if ((r & 31u) == 0u && r + 32u < hs) {
                uint32_t pf = (hs - (r + 32u)) < 32u ? (hs - (r + 32u)) : 32u;
                l2fetch_1d(down_qs + (size_t)(r + 32u) * d_q_stride, pf * d_q_stride);
                l2fetch_1d(down_sc + (size_t)(r + 32u) * d_n_groups, pf * d_sc_row_bytes);
            }
            HVX_Vector a0 = hvx_q2g32_dot_row_fast_acc(
                (const HVX_Vector *)(down_qs + (size_t)(r + 0u) * d_q_stride),
                down_sc + (size_t)(r + 0u) * d_n_groups,
                d_n_hvx, dx0, dx1, dx2, dx3, d_xsc, d_xsum, v_03, v_zero, v_d_mask
            );
            HVX_Vector a1 = hvx_q2g32_dot_row_fast_acc(
                (const HVX_Vector *)(down_qs + (size_t)(r + 1u) * d_q_stride),
                down_sc + (size_t)(r + 1u) * d_n_groups,
                d_n_hvx, dx0, dx1, dx2, dx3, d_xsc, d_xsum, v_03, v_zero, v_d_mask
            );
            hvx_reduce2_qf32_store(a0, a1, &exp_dst[r + 0u], &exp_dst[r + 1u]);
        }
        if (r < d_r1_fast) {
            HVX_Vector a0 = hvx_q2g32_dot_row_fast_acc(
                (const HVX_Vector *)(down_qs + (size_t)r * d_q_stride),
                down_sc + (size_t)r * d_n_groups,
                d_n_hvx, dx0, dx1, dx2, dx3, d_xsc, d_xsum, v_03, v_zero, v_d_mask
            );
            exp_dst[r] = hvx_reduce_qf32_scalar(a0);
            r++;
        }
        for (; r < hs; r++) {
            exp_dst[r] = hvx_q2g32_dot_row_safe(
                (const HVX_Vector *)(down_qs + (size_t)r * d_q_stride),
                down_sc + (size_t)r * d_n_groups,
                d_n_hvx, dx0, dx1, dx2, dx3, d_xsc, d_xsum, v_03, v_zero, sc_pad64
            );
        }
    }
}

// Dedicated VTCM no-l2fetch Q4_G32 compute leaves for UDMA double-buffered tiles!
// Split into noinline leaves per rem_hvx so every inner loop has ZERO HVX stack spills and ZERO l2fetch!
// Caller guarantees qs_sub is 128B-aligned in VTCM and sc_sub has >= 256B safe tail padding in VTCM.
__attribute__((noinline))
static void run_q4_gemv_vtcm_rem0(
    const uint8_t * __restrict qs_sub, const uint16_t * __restrict sc_sub, float * __restrict out_sub,
    uint32_t n_rows, uint32_t cols
) {
    if (g_q4_short_fast && cols == 2048u) {
        q4s_gemv_2048_vtcm(qs_sub, sc_sub, out_sub, n_rows);
        return;
    }
    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    uint32_t n_blk64  = cols >> 11;
    const HVX_Vector * __restrict x_lo_v    = (const HVX_Vector *)g_ctx.x_lo;
    const HVX_Vector * __restrict x_hi_v    = (const HVX_Vector *)g_ctx.x_hi;
    const HVX_Vector * __restrict x_sc_hf_v = (const HVX_Vector *)g_ctx.x_sc_hf;
    const HVX_Vector * __restrict x_sum_v   = (const HVX_Vector *)g_ctx.x_sum_x8;
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t r = 0u;
    for (; r + 1u < n_rows; r += 2u) {
        const HVX_Vector *q0 = (const HVX_Vector *)(qs_sub + (size_t)(r + 0u) * q_stride);
        const HVX_Vector *q1 = (const HVX_Vector *)(qs_sub + (size_t)(r + 1u) * q_stride);
        const uint16_t *s0 = sc_sub + (size_t)(r + 0u) * n_groups;
        const uint16_t *s1 = sc_sub + (size_t)(r + 1u) * n_groups;
        HVX_Vector a0 = v_zero, a1 = v_zero;
        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            HVX_Vector xs_lo = x_sum_v[sb * 2u], xs_hi = x_sum_v[sb * 2u + 1u], xsc = x_sc_hf_v[sb];
            a0 = hvx_accum_sb64_aligned(a0, q0 + b, s0 + (sb << 6), x_lo_v + b, x_hi_v + b, xs_lo, xs_hi, xsc, v_0f);
            a1 = hvx_accum_sb64_aligned(a1, q1 + b, s1 + (sb << 6), x_lo_v + b, x_hi_v + b, xs_lo, xs_hi, xsc, v_0f);
        }
        hvx_reduce2_qf32_store(a0, a1, &out_sub[r + 0u], &out_sub[r + 1u]);
    }
    if (r < n_rows) {
        const HVX_Vector *q0 = (const HVX_Vector *)(qs_sub + (size_t)r * q_stride);
        const uint16_t *s0 = sc_sub + (size_t)r * n_groups;
        HVX_Vector a0 = v_zero;
        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            a0 = hvx_accum_sb64_aligned(a0, q0 + b, s0 + (sb << 6), x_lo_v + b, x_hi_v + b, x_sum_v[sb * 2u], x_sum_v[sb * 2u + 1u], x_sc_hf_v[sb], v_0f);
        }
        out_sub[r] = hvx_reduce_qf32_scalar(a0);
    }
}

__attribute__((noinline))
static void run_q4_gemv_vtcm_rem2(
    const uint8_t * __restrict qs_sub, const uint16_t * __restrict sc_sub, float * __restrict out_sub,
    uint32_t n_rows, uint32_t cols, HVX_Vector v_tail_mask
) {
    if (g_q4_short_fast && cols == 512u) {
        q4s_gemv_512_vtcm(qs_sub, sc_sub, out_sub, n_rows, v_tail_mask);
        return;
    }
    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    uint32_t n_blk64  = cols >> 11;
    uint32_t tb       = n_blk64 << 3;
    const HVX_Vector * __restrict x_lo_v    = (const HVX_Vector *)g_ctx.x_lo;
    const HVX_Vector * __restrict x_hi_v    = (const HVX_Vector *)g_ctx.x_hi;
    const HVX_Vector * __restrict x_sc_hf_v = (const HVX_Vector *)g_ctx.x_sc_hf;
    const HVX_Vector * __restrict x_sum_v   = (const HVX_Vector *)g_ctx.x_sum_x8;
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t r = 0u;
    for (; r + 1u < n_rows; r += 2u) {
#ifdef __hexagon__
        __asm__ volatile("" : "+r"(x_lo_v), "+r"(x_hi_v), "+r"(x_sc_hf_v), "+r"(x_sum_v));
#endif
        const HVX_Vector *q0 = (const HVX_Vector *)(qs_sub + (size_t)(r + 0u) * q_stride);
        const HVX_Vector *q1 = (const HVX_Vector *)(qs_sub + (size_t)(r + 1u) * q_stride);
        const uint16_t *s0 = sc_sub + (size_t)(r + 0u) * n_groups;
        const uint16_t *s1 = sc_sub + (size_t)(r + 1u) * n_groups;
        HVX_Vector a0 = v_zero, a1 = v_zero;
        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            HVX_Vector xs_lo = x_sum_v[sb * 2u], xs_hi = x_sum_v[sb * 2u + 1u], xsc = x_sc_hf_v[sb];
            a0 = hvx_accum_sb64_aligned(a0, q0 + b, s0 + (sb << 6), x_lo_v + b, x_hi_v + b, xs_lo, xs_hi, xsc, v_0f);
            a1 = hvx_accum_sb64_aligned(a1, q1 + b, s1 + (sb << 6), x_lo_v + b, x_hi_v + b, xs_lo, xs_hi, xsc, v_0f);
        }
        HVX_Vector tx_sum = x_sum_v[n_blk64 * 2u];
        HVX_Vector tx_sc  = x_sc_hf_v[n_blk64];
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0 + (n_blk64 << 6)), v_tail_mask);
        HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(s1 + (n_blk64 << 6)), v_tail_mask);
        if (n_blk64 == 0u) {
            a0 = hvx_accum_tail2_first_aligned(q0 + tb, ws0, x_lo_v + tb, x_hi_v + tb, tx_sum, tx_sc, v_0f, v_zero);
            a1 = hvx_accum_tail2_first_aligned(q1 + tb, ws1, x_lo_v + tb, x_hi_v + tb, tx_sum, tx_sc, v_0f, v_zero);
        } else {
            a0 = hvx_accum_tail2_aligned(a0, q0 + tb, ws0, x_lo_v + tb, x_hi_v + tb, tx_sum, tx_sc, v_0f, v_zero);
            a1 = hvx_accum_tail2_aligned(a1, q1 + tb, ws1, x_lo_v + tb, x_hi_v + tb, tx_sum, tx_sc, v_0f, v_zero);
        }
        hvx_reduce2_qf32_store(a0, a1, &out_sub[r + 0u], &out_sub[r + 1u]);
    }
    if (r < n_rows) {
        const HVX_Vector *q0 = (const HVX_Vector *)(qs_sub + (size_t)r * q_stride);
        const uint16_t *s0 = sc_sub + (size_t)r * n_groups;
        HVX_Vector a0 = v_zero;
        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            a0 = hvx_accum_sb64_aligned(a0, q0 + b, s0 + (sb << 6), x_lo_v + b, x_hi_v + b, x_sum_v[sb * 2u], x_sum_v[sb * 2u + 1u], x_sc_hf_v[sb], v_0f);
        }
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0 + (n_blk64 << 6)), v_tail_mask);
        if (n_blk64 == 0u) {
            a0 = hvx_accum_tail2_first_aligned(q0 + tb, ws0, x_lo_v + tb, x_hi_v + tb, x_sum_v[n_blk64 * 2u], x_sc_hf_v[n_blk64], v_0f, v_zero);
        } else {
            a0 = hvx_accum_tail2_aligned(a0, q0 + tb, ws0, x_lo_v + tb, x_hi_v + tb, x_sum_v[n_blk64 * 2u], x_sc_hf_v[n_blk64], v_0f, v_zero);
        }
        out_sub[r] = hvx_reduce_qf32_scalar(a0);
    }
}

__attribute__((noinline))
static void run_q4_gemv_vtcm_rem4(
    const uint8_t * __restrict qs_sub, const uint16_t * __restrict sc_sub, float * __restrict out_sub,
    uint32_t n_rows, uint32_t cols, HVX_Vector v_tail_mask
) {
    if (g_q4_short_fast && cols == 1024u) {
        q4s_gemv_1024_vtcm(qs_sub, sc_sub, out_sub, n_rows, v_tail_mask);
        return;
    }
    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    uint32_t n_blk64  = cols >> 11;
    uint32_t tb       = n_blk64 << 3;
    const HVX_Vector * __restrict x_lo_v    = (const HVX_Vector *)g_ctx.x_lo;
    const HVX_Vector * __restrict x_hi_v    = (const HVX_Vector *)g_ctx.x_hi;
    const HVX_Vector * __restrict x_sc_hf_v = (const HVX_Vector *)g_ctx.x_sc_hf;
    const HVX_Vector * __restrict x_sum_v   = (const HVX_Vector *)g_ctx.x_sum_x8;
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t r = 0u;
    for (; r + 1u < n_rows; r += 2u) {
#ifdef __hexagon__
        __asm__ volatile("" : "+r"(x_lo_v), "+r"(x_hi_v), "+r"(x_sc_hf_v), "+r"(x_sum_v));
#endif
        const HVX_Vector *q0 = (const HVX_Vector *)(qs_sub + (size_t)(r + 0u) * q_stride);
        const HVX_Vector *q1 = (const HVX_Vector *)(qs_sub + (size_t)(r + 1u) * q_stride);
        const uint16_t *s0 = sc_sub + (size_t)(r + 0u) * n_groups;
        const uint16_t *s1 = sc_sub + (size_t)(r + 1u) * n_groups;
        HVX_Vector a0 = v_zero, a1 = v_zero;
        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            HVX_Vector xs_lo = x_sum_v[sb * 2u], xs_hi = x_sum_v[sb * 2u + 1u], xsc = x_sc_hf_v[sb];
            a0 = hvx_accum_sb64_aligned(a0, q0 + b, s0 + (sb << 6), x_lo_v + b, x_hi_v + b, xs_lo, xs_hi, xsc, v_0f);
            a1 = hvx_accum_sb64_aligned(a1, q1 + b, s1 + (sb << 6), x_lo_v + b, x_hi_v + b, xs_lo, xs_hi, xsc, v_0f);
        }
        HVX_Vector tx_sum = x_sum_v[n_blk64 * 2u];
        HVX_Vector tx_sc  = x_sc_hf_v[n_blk64];
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0 + (n_blk64 << 6)), v_tail_mask);
        HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(s1 + (n_blk64 << 6)), v_tail_mask);
        a0 = hvx_accum_tail4_aligned(a0, q0 + tb, ws0, x_lo_v + tb, x_hi_v + tb, tx_sum, tx_sc, v_0f, v_zero);
        a1 = hvx_accum_tail4_aligned(a1, q1 + tb, ws1, x_lo_v + tb, x_hi_v + tb, tx_sum, tx_sc, v_0f, v_zero);
        hvx_reduce2_qf32_store(a0, a1, &out_sub[r + 0u], &out_sub[r + 1u]);
    }
    if (r < n_rows) {
        const HVX_Vector *q0 = (const HVX_Vector *)(qs_sub + (size_t)r * q_stride);
        const uint16_t *s0 = sc_sub + (size_t)r * n_groups;
        HVX_Vector a0 = v_zero;
        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            a0 = hvx_accum_sb64_aligned(a0, q0 + b, s0 + (sb << 6), x_lo_v + b, x_hi_v + b, x_sum_v[sb * 2u], x_sum_v[sb * 2u + 1u], x_sc_hf_v[sb], v_0f);
        }
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0 + (n_blk64 << 6)), v_tail_mask);
        a0 = hvx_accum_tail4_aligned(a0, q0 + tb, ws0, x_lo_v + tb, x_hi_v + tb, x_sum_v[n_blk64 * 2u], x_sc_hf_v[n_blk64], v_0f, v_zero);
        out_sub[r] = hvx_reduce_qf32_scalar(a0);
    }
}

// Fast zero-spill 2-row VTCM leaf for cols == 1536 (Gemma 4 E2B, ZERO l2fetch!).
__attribute__((noinline))
static void run_q4_gemv_vtcm_1536(
    const uint8_t * __restrict qs_sub, const uint16_t * __restrict sc_sub, float * __restrict out_sub,
    uint32_t n_rows, HVX_Vector v_tail_mask
) {
    const HVX_Vector * __restrict x_lo_v    = (const HVX_Vector *)g_ctx.x_lo;
    const HVX_Vector * __restrict x_hi_v    = (const HVX_Vector *)g_ctx.x_hi;
    const HVX_Vector * __restrict x_sum_v   = (const HVX_Vector *)g_ctx.x_sum_x8;
    const HVX_Vector * __restrict x_sc_hf_v = (const HVX_Vector *)g_ctx.x_sc_hf;
    HVX_Vector v_0f   = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t r = 0u;
    for (; r + 1u < n_rows; r += 2u) {
        // Keep row 0 and row 1 live ranges separate so peak HVX reg pressure stays < 16 (ZERO stack spills!).
#ifdef __hexagon__
        __asm__ volatile("" : "+r"(x_lo_v), "+r"(x_hi_v), "+r"(x_sum_v), "+r"(x_sc_hf_v));
#endif
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_sub + (size_t)r * 768u);
        const HVX_Vector *qv1 = qv0 + 6;
        const uint16_t *s0 = sc_sub + (size_t)r * 48u;
        const uint16_t *s1 = s0 + 48u;

        HVX_Vector x_sum0 = x_sum_v[0];
        HVX_Vector x_sum1 = x_sum_v[1];
        HVX_Vector x_sc0  = x_sc_hf_v[0];

        HVX_Vector d00 = hvx_q4_dot8_raw(qv0[0], x_lo_v[0], x_hi_v[0], v_0f);
        HVX_Vector d01 = hvx_q4_dot8_raw(qv0[1], x_lo_v[1], x_hi_v[1], v_0f);
        HVX_Vector d02 = hvx_q4_dot8_raw(qv0[2], x_lo_v[2], x_hi_v[2], v_0f);
        HVX_Vector d03 = hvx_q4_dot8_raw(qv0[3], x_lo_v[3], x_hi_v[3], v_0f);
        HVX_Vector dl0 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d00, d01, d02, d03), x_sum0);
        HVX_Vector d04 = hvx_q4_dot8_raw(qv0[4], x_lo_v[4], x_hi_v[4], v_0f);
        HVX_Vector d05 = hvx_q4_dot8_raw(qv0[5], x_lo_v[5], x_hi_v[5], v_0f);
        HVX_Vector dh0 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d04, d05, v_zero, v_zero), x_sum1);
        HVX_VectorPair eo0 = Q6_W_vdeal_VVR(dh0, dl0, -4);
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0), v_tail_mask);
        HVX_VectorPair sc0 = Q6_Wqf32_vmpy_VhfVhf(ws0, x_sc0);
        HVX_Vector acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc0))),
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc0)))
        );

#ifdef __hexagon__
        __asm__ volatile("" : "+v"(acc0), "+r"(qv1), "+r"(s1));
#endif

        HVX_Vector d10 = hvx_q4_dot8_raw(qv1[0], x_lo_v[0], x_hi_v[0], v_0f);
        HVX_Vector d11 = hvx_q4_dot8_raw(qv1[1], x_lo_v[1], x_hi_v[1], v_0f);
        HVX_Vector d12 = hvx_q4_dot8_raw(qv1[2], x_lo_v[2], x_hi_v[2], v_0f);
        HVX_Vector d13 = hvx_q4_dot8_raw(qv1[3], x_lo_v[3], x_hi_v[3], v_0f);
        HVX_Vector dl1 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d10, d11, d12, d13), x_sum0);
        HVX_Vector d14 = hvx_q4_dot8_raw(qv1[4], x_lo_v[4], x_hi_v[4], v_0f);
        HVX_Vector d15 = hvx_q4_dot8_raw(qv1[5], x_lo_v[5], x_hi_v[5], v_0f);
        HVX_Vector dh1 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d14, d15, v_zero, v_zero), x_sum1);
        HVX_VectorPair eo1 = Q6_W_vdeal_VVR(dh1, dl1, -4);
        HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(s1), v_tail_mask);
        HVX_VectorPair sc1 = Q6_Wqf32_vmpy_VhfVhf(ws1, x_sc0);
        HVX_Vector acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc1))),
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo1)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc1)))
        );

        hvx_reduce2_qf32_store(acc0, acc1, &out_sub[r + 0u], &out_sub[r + 1u]);
    }
    if (r < n_rows) {
        HVX_Vector x_sum0 = x_sum_v[0];
        HVX_Vector x_sum1 = x_sum_v[1];
        HVX_Vector x_sc0  = x_sc_hf_v[0];
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_sub + (size_t)r * 768u);
        const uint16_t *s0 = sc_sub + (size_t)r * 48u;
        HVX_Vector d00 = hvx_q4_dot8_raw(qv0[0], x_lo_v[0], x_hi_v[0], v_0f);
        HVX_Vector d01 = hvx_q4_dot8_raw(qv0[1], x_lo_v[1], x_hi_v[1], v_0f);
        HVX_Vector d02 = hvx_q4_dot8_raw(qv0[2], x_lo_v[2], x_hi_v[2], v_0f);
        HVX_Vector d03 = hvx_q4_dot8_raw(qv0[3], x_lo_v[3], x_hi_v[3], v_0f);
        HVX_Vector dl0 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d00, d01, d02, d03), x_sum0);
        HVX_Vector d04 = hvx_q4_dot8_raw(qv0[4], x_lo_v[4], x_hi_v[4], v_0f);
        HVX_Vector d05 = hvx_q4_dot8_raw(qv0[5], x_lo_v[5], x_hi_v[5], v_0f);
        HVX_Vector dh0 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d04, d05, v_zero, v_zero), x_sum1);
        HVX_VectorPair eo0 = Q6_W_vdeal_VVR(dh0, dl0, -4);
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0), v_tail_mask);
        HVX_VectorPair sc0 = Q6_Wqf32_vmpy_VhfVhf(ws0, x_sc0);
        HVX_Vector acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc0))),
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo0)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc0)))
        );
        out_sub[r] = hvx_reduce_qf32_scalar(acc0);
    }
}

__attribute__((noinline))
static void run_q4_gemv_vtcm_gen(
    const uint8_t * __restrict qs_sub, const uint16_t * __restrict sc_sub, float * __restrict out_sub,
    uint32_t n_rows, uint32_t cols, HVX_Vector v_tail_mask
) {
    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    uint32_t n_hvx    = cols >> 8;
    uint32_t n_blk64  = n_hvx >> 3;
    uint32_t rem_hvx  = n_hvx & 7u;
    const HVX_Vector * __restrict x_lo_v    = (const HVX_Vector *)g_ctx.x_lo;
    const HVX_Vector * __restrict x_hi_v    = (const HVX_Vector *)g_ctx.x_hi;
    const HVX_Vector * __restrict x_sc_hf_v = (const HVX_Vector *)g_ctx.x_sc_hf;
    const HVX_Vector * __restrict x_sum_v   = (const HVX_Vector *)g_ctx.x_sum_x8;
    HVX_Vector v_0f   = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    for (uint32_t r = 0; r < n_rows; r++) {
        const uint8_t *q_row = qs_sub + (size_t)r * q_stride;
        const HVX_Vector *qv = (const HVX_Vector *)q_row;
        const uint16_t *s_row = sc_sub + (size_t)r * n_groups;
        HVX_Vector acc_qf32 = v_zero;
        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            acc_qf32 = hvx_accum_sb64_aligned(
                acc_qf32, qv + b, s_row + (sb << 6),
                x_lo_v + b, x_hi_v + b, x_sum_v[sb * 2u], x_sum_v[sb * 2u + 1u], x_sc_hf_v[sb], v_0f
            );
        }
        uint32_t b = n_blk64 << 3;
        HVX_Vector w_sc_hf = Q6_V_vand_VV(hvx_load_unaligned(s_row + (n_blk64 << 6)), v_tail_mask);
        acc_qf32 = hvx_accum_tail_gen(
            acc_qf32, q_row + (b << 7), w_sc_hf, rem_hvx, 1u, (n_blk64 == 0u),
            x_lo_v + b, x_hi_v + b, x_sum_v[n_blk64 * 2u], x_sum_v[n_blk64 * 2u + 1u], x_sc_hf_v[n_blk64],
            v_0f, v_zero
        );
        if (cols == 256u) {
            acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_V_vror_VR(acc_qf32, 8));
            acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_V_vror_VR(acc_qf32, 4));
            union { int32_t i; float f; } o;
            o.i = Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(acc_qf32), 0);
            out_sub[r] = o.f;
        } else {
            out_sub[r] = hvx_reduce_qf32_scalar(acc_qf32);
        }
    }
}

static void run_q4_gemv_subblock_vtcm(
    const uint8_t * __restrict qs_sub, const uint16_t * __restrict sc_sub, float * __restrict out_sub,
    uint32_t n_rows, uint32_t cols, HVX_Vector v_tail_mask
) {
    uint32_t rem_hvx = (cols >> 8) & 7u;
    if (rem_hvx == 0u) {
        run_q4_gemv_vtcm_rem0(qs_sub, sc_sub, out_sub, n_rows, cols);
    } else if (rem_hvx == 2u) {
        run_q4_gemv_vtcm_rem2(qs_sub, sc_sub, out_sub, n_rows, cols, v_tail_mask);
    } else if (rem_hvx == 4u) {
        run_q4_gemv_vtcm_rem4(qs_sub, sc_sub, out_sub, n_rows, cols, v_tail_mask);
    } else if (cols == 1536u) {
        run_q4_gemv_vtcm_1536(qs_sub, sc_sub, out_sub, n_rows, v_tail_mask);
    } else if (cols == 256u) {
        if (g_q4_short_fast) {
            q4s_gemv_256_vtcm(qs_sub, sc_sub, out_sub, n_rows, v_tail_mask);
        } else {
            run_q4_gemv_soa_256(qs_sub, sc_sub, out_sub, 0u, n_rows, v_tail_mask);
        }
    } else {
        run_q4_gemv_vtcm_gen(qs_sub, sc_sub, out_sub, n_rows, cols, v_tail_mask);
    }
}

// Helper: execute a contiguous slice of Q4_G32 rows [0..n_rows) from (qs_sub, sc_sub) into out_sub[0..n_rows).
// Caller guarantees all n_rows are safe for unaligned scale tail loads when fast_safe == 1.
static void run_q4_gemv_subblock(
    const uint8_t *qs_sub, const uint16_t *sc_sub, float *out_sub,
    uint32_t n_rows, uint32_t cols, uint32_t fast_safe,
    HVX_Vector v_tail_mask, uint64_t *sc_pad64
) {
    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    uint32_t n_hvx = cols >> 8;
    uint32_t n_blk64 = n_hvx >> 3;
    uint32_t rem_hvx = n_hvx & 7u;
    uint32_t rem_u64 = rem_hvx << 1;

    if (rem_hvx == 0u) {
        if (n_blk64 == 1u) {
            run_q4_gemv_soa_2048(qs_sub, sc_sub, out_sub, 0u, n_rows);
        } else {
            run_q4_gemv_soa_blk64(qs_sub, sc_sub, out_sub, 0u, n_rows, n_blk64);
        }
        return;
    }
    if (fast_safe) {
        if (cols == 2560u) {
            run_q4_gemv_soa_2560(qs_sub, sc_sub, out_sub, 0u, n_rows, v_tail_mask);
            return;
        } else if (cols == 1536u) {
            run_q4_gemv_soa_1536(qs_sub, sc_sub, out_sub, 0u, n_rows, v_tail_mask);
            return;
        } else if (cols == 256u) {
            run_q4_gemv_soa_256(qs_sub, sc_sub, out_sub, 0u, n_rows, v_tail_mask);
            return;
        } else if (cols == 512u && g_q4_short_fast) {
            q4s_gemv_512_l2fetch(qs_sub, sc_sub, out_sub, 0u, n_rows, v_tail_mask);
            return;
        } else if (rem_hvx == 4u) {
            run_q4_gemv_soa_tail4(qs_sub, sc_sub, out_sub, 0u, n_rows, n_blk64, v_tail_mask);
            return;
        }
    }

    const HVX_Vector *x_lo_v = (const HVX_Vector *)g_ctx.x_lo;
    const HVX_Vector *x_hi_v = (const HVX_Vector *)g_ctx.x_hi;
    const HVX_Vector *x_sc_hf_v = (const HVX_Vector *)g_ctx.x_sc_hf;
    const HVX_Vector *x_sum_v = (const HVX_Vector *)g_ctx.x_sum_x8;
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();
    for (uint32_t r = 0u; r < n_rows; r++) {
        const uint8_t *q_row = qs_sub + (size_t)r * q_stride;
        const HVX_Vector *qv = (const HVX_Vector *)q_row;
        const uint16_t *s_row = sc_sub + (size_t)r * n_groups;
        HVX_Vector acc_qf32 = v_zero;
        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            acc_qf32 = hvx_accum_sb64_aligned(
                acc_qf32, qv + b, s_row + (sb << 6),
                x_lo_v + b, x_hi_v + b, x_sum_v[sb * 2u], x_sum_v[sb * 2u + 1u], x_sc_hf_v[sb], v_0f
            );
        }
        uint32_t b = n_blk64 << 3;
        HVX_Vector w_sc_hf;
        if (fast_safe) {
            w_sc_hf = Q6_V_vand_VV(hvx_load_unaligned(s_row + (n_blk64 << 6)), v_tail_mask);
        } else {
            *(HVX_Vector *)sc_pad64 = v_zero;
            const uint64_t * __restrict s_tail64 = (const uint64_t *)(s_row + (n_blk64 << 6));
            for (uint32_t k = 0; k < rem_u64; k++) sc_pad64[k] = s_tail64[k];
            w_sc_hf = *(const HVX_Vector *)sc_pad64;
        }
        acc_qf32 = hvx_accum_tail_gen(
            acc_qf32, q_row + (b << 7), w_sc_hf, rem_hvx, 1u, (n_blk64 == 0u),
            x_lo_v + b, x_hi_v + b, x_sum_v[n_blk64 * 2u], x_sum_v[n_blk64 * 2u + 1u], x_sc_hf_v[n_blk64],
            v_0f, v_zero
        );
        if (cols == 256u) {
            acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_V_vror_VR(acc_qf32, 8));
            acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_V_vror_VR(acc_qf32, 4));
            union { int32_t i; float f; } o;
            o.i = Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(acc_qf32), 0);
            out_sub[r] = o.f;
        } else {
            out_sub[r] = hvx_reduce_qf32_scalar(acc_qf32);
        }
    }
}

// Forward declarations for shared GLU+FWHT+Quant store helpers defined in q2_hvx.inc
static void hvx_glu_fwht_quant_store_block(
    const float * __restrict g_buf, const float * __restrict u_buf,
    uint32_t g, uint32_t ng,
    uint32_t is_silu, uint32_t dst_dtype, uint32_t dst_had_log2,
    const q2_glu_dst_t * __restrict dst
);
static inline void hvx_glu_pad_dst_tail(uint32_t n_row_groups, uint32_t dst_dtype, const q2_glu_dst_t *dst);

// Shared l2fetch Q4_G32 fused gate+up+GLU+FWHT+quant loop over row-groups [g_start..g_end).
__attribute__((noinline))
static void run_q4_gemv_glu_quant_range(
    const gemv_glu_job_t *gj, uint32_t g_start, uint32_t g_end, uint32_t unit_g, uint32_t tid
) {
    if (g_start >= g_end) return;
    uint32_t rows = gj->rows;
    uint32_t cols = gj->cols;
    uint32_t q_stride = cols >> 1;
    uint32_t n_col_groups = cols >> 5;
    uint32_t sc_row_bytes = n_col_groups * 2u;
    uint32_t rem_hvx = (cols >> 8) & 7u;
    uint32_t rem_u64 = rem_hvx << 1;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_tail_mask = v_zero;
    if (rem_hvx > 0u) {
        *(HVX_Vector *)sc_pad64 = v_zero;
        for (uint32_t k = 0; k < rem_u64; k++) sc_pad64[k] = ~0ULL;
        v_tail_mask = *(const HVX_Vector *)sc_pad64;
    }

    uint32_t r_safe_limit = rows;
    if (rem_hvx > 0u) {
        uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
        r_safe_limit = (rows > tail_safe) ? (rows - tail_safe) : 0u;
    }

    float g128[128] __attribute__((aligned(128)));
    float u128[128] __attribute__((aligned(128)));

    // Warmup L2 prefetch for the first gate block
    {
        uint32_t first_rows = unit_g << 5;
        uint32_t r_first = g_start << 5;
        l2fetch_1d(gj->gate_qs + (size_t)r_first * q_stride, first_rows * q_stride);
        l2fetch_1d(gj->gate_sc + (size_t)r_first * n_col_groups, first_rows * sc_row_bytes);
    }

    for (uint32_t g = g_start; g < g_end; g += unit_g) {
        uint32_t blk_rows = unit_g << 5;
        uint32_t r_base = g << 5;
        uint32_t fast_safe = (r_base + blk_rows <= r_safe_limit) ? 1u : 0u;
        size_t q_off = (size_t)r_base * q_stride;
        size_t s_off = (size_t)r_base * n_col_groups;

        l2fetch_1d(gj->up_qs + q_off, blk_rows * q_stride);
        l2fetch_1d(gj->up_sc + s_off, blk_rows * sc_row_bytes);
        run_q4_gemv_subblock(gj->gate_qs + q_off, gj->gate_sc + s_off, g128, blk_rows, cols, fast_safe, v_tail_mask, sc_pad64);

        // Cross-handoff prefetch: while running up, prefetch next gate block
        if (g + unit_g < g_end) {
            uint32_t r_next = (g + unit_g) << 5;
            l2fetch_1d(gj->gate_qs + (size_t)r_next * q_stride, blk_rows * q_stride);
            l2fetch_1d(gj->gate_sc + (size_t)r_next * n_col_groups, blk_rows * sc_row_bytes);
        }
        run_q4_gemv_subblock(gj->up_qs + q_off, gj->up_sc + s_off, u128, blk_rows, cols, fast_safe, v_tail_mask, sc_pad64);

        hvx_glu_fwht_quant_store_block(g128, u128, g, unit_g, gj->is_silu, gj->dst_dtype, gj->dst_had_log2, &gj->dst);
    }
}

// Fused 4-HVX Gate + Up + (GeGLU/SwiGLU) + optional FWHT + Q4/Q3/Q2 Quantization in ONE dispatch!
__attribute__((noinline))
static void run_q4_gemv_glu_quant_slice(uint32_t tid) {
    const gemv_glu_job_t *gj = &g_ctx.glu_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = gj->rows;
    uint32_t n_row_groups = rows >> 5;
    uint32_t unit_g = ((n_row_groups & 3u) == 0u) ? 4u : (((n_row_groups & 1u) == 0u) ? 2u : 1u);
    uint32_t n_units = n_row_groups / unit_g;
    uint32_t chunk_u = (n_units + nt - 1u) / nt;
    uint32_t g0 = (tid * chunk_u) * unit_g;
    uint32_t g1 = ((tid + 1u) * chunk_u) * unit_g;
    if (g0 >= n_row_groups) return;
    if (g1 > n_row_groups) g1 = n_row_groups;

    run_q4_gemv_glu_quant_range(gj, g0, g1, unit_g, tid);
    if (tid == 0u) hvx_glu_pad_dst_tail(n_row_groups, gj->dst_dtype, &gj->dst);
}

// Hardware User DMA double-buffered Q4_G32 fused gate+up+GeGLU/SwiGLU+FWHT+quant!
// Streams gate (qs+sc) + up (qs+sc) for the same row block in ONE 4-desc chained launch.
// Per-thread 128 KB ping-pong slot layout:
//   [0   ..  48 KB) : gate_qs  (128B aligned)
//   [48  ..  64 KB) : gate_sc  (128B aligned, >= 1024B safe tail padding)
//   [64  .. 112 KB) : up_qs    (128B aligned)
//   [112 .. 128 KB) : up_sc    (128B aligned, >= 1024B safe tail padding)
__attribute__((noinline))
static void run_q4_gemv_glu_quant_udma_slice(uint32_t tid) {
    const gemv_glu_job_t *gj = &g_ctx.glu_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = gj->rows;
    uint32_t cols = gj->cols;
    uint32_t n_row_groups = rows >> 5;
    uint32_t unit_g = ((n_row_groups & 3u) == 0u) ? 4u : (((n_row_groups & 1u) == 0u) ? 2u : 1u);
    uint32_t unit_rows = unit_g << 5;
    uint32_t n_units = n_row_groups / unit_g;
    uint32_t chunk_u = (n_units + nt - 1u) / nt;
    uint32_t g0 = (tid * chunk_u) * unit_g;
    uint32_t g1 = ((tid + 1u) * chunk_u) * unit_g;
    if (g0 >= n_row_groups) return;
    if (g1 > n_row_groups) g1 = n_row_groups;

    uint32_t q_stride     = cols >> 1;
    uint32_t n_col_groups = cols >> 5;
    uint32_t sc_row_bytes = n_col_groups << 1;

    uint32_t sub_rows = (unit_rows < 64u) ? unit_rows : 64u;
    while (sub_rows >= 2u) {
        if (sub_rows * q_stride <= 48u * 1024u
            && sub_rows * sc_row_bytes <= 15u * 1024u) {
            break;
        }
        sub_rows >>= 1;
    }

    if (__atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) != 0u
        || g_ctx.vtcm_bytes < UDMA_VTCM_MIN_BYTES
        || (cols & 255u) != 0u
        || sub_rows < 2u) {
        __atomic_fetch_or(&g_ctx.glu_job.udma_flags, UDMA_STAT_FLAG_FALLBACK, __ATOMIC_RELAXED);
        run_q4_gemv_glu_quant_range(gj, g0, g1, unit_g, tid);
        if (tid == 0u) hvx_glu_pad_dst_tail(n_row_groups, gj->dst_dtype, &gj->dst);
        return;
    }

    uint32_t rem_hvx = (cols >> 8) & 7u;
    uint32_t rem_u64 = rem_hvx << 1;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_tail_mask = v_zero;
    if (rem_hvx > 0u) {
        *(HVX_Vector *)sc_pad64 = v_zero;
        for (uint32_t k = 0; k < rem_u64; k++) sc_pad64[k] = ~0ULL;
        v_tail_mask = *(const HVX_Vector *)sc_pad64;
    }

    uint8_t *slot_buf[2];
    slot_buf[0] = g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES;
    slot_buf[1] = slot_buf[0] + UDMA_SLOT_BYTES;
    udma_desc_slot_t *desc_bank[2];
    desc_bank[0] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 0u;
    desc_bank[1] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 8u;

    uint32_t ctrl_flags = udma_mode_ctrl_flags(gj->udma_mode);
    uint32_t dm_st = 0u;
    uint32_t sw_flags = UDMA_STAT_FLAG_USED;

    float g128[128] __attribute__((aligned(128)));
    float u128[128] __attribute__((aligned(128)));

    uint32_t r0 = g0 << 5;
    uint32_t r1 = g1 << 5;
    uint32_t cur = 0u;
    uint32_t r_cur = r0;
    uint32_t take_cur = (r1 - r_cur) < sub_rows ? (r1 - r_cur) : sub_rows;
    {
        udma_desc_1d_t *d0 = &desc_bank[0][0].d1;
        udma_desc_1d_t *d1 = &desc_bank[0][1].d1;
        udma_desc_1d_t *d2 = &desc_bank[0][2].d1;
        udma_desc_1d_t *d3 = &desc_bank[0][3].d1;
        udma_build_1d(d0, d1,   gj->gate_qs + (size_t)r_cur * q_stride,     slot_buf[0] + 0u,           take_cur * q_stride,     ctrl_flags);
        udma_build_1d(d1, d2,   gj->gate_sc + (size_t)r_cur * n_col_groups, slot_buf[0] + 48u * 1024u,  take_cur * sc_row_bytes, ctrl_flags);
        udma_build_1d(d2, d3,   gj->up_qs   + (size_t)r_cur * q_stride,     slot_buf[0] + 64u * 1024u,  take_cur * q_stride,     ctrl_flags);
        udma_build_1d(d3, NULL, gj->up_sc   + (size_t)r_cur * n_col_groups, slot_buf[0] + 112u * 1024u, take_cur * sc_row_bytes, ctrl_flags);
        udma_desc_publish(d0); udma_desc_publish(d1); udma_desc_publish(d2); udma_desc_publish(d3);
        udma_start(d0);
    }

    while (r_cur < r1) {
        uint32_t dm_raw = 0u;
        int rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
        dm_st |= dm_raw;
        if (rc != UDMA_OK) {
            sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
            __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
            run_q4_gemv_glu_quant_range(gj, (r_cur & ~(unit_rows - 1u)) >> 5, g1, unit_g, tid);
            break;
        }

        uint32_t r_next = r_cur + take_cur;
        uint32_t take_next = 0u;
        uint32_t nxt = cur ^ 1u;
        if (r_next < r1) {
            take_next = (r1 - r_next) < sub_rows ? (r1 - r_next) : sub_rows;
            udma_desc_1d_t *d0 = &desc_bank[nxt][0].d1;
            udma_desc_1d_t *d1 = &desc_bank[nxt][1].d1;
            udma_desc_1d_t *d2 = &desc_bank[nxt][2].d1;
            udma_desc_1d_t *d3 = &desc_bank[nxt][3].d1;
            udma_build_1d(d0, d1,   gj->gate_qs + (size_t)r_next * q_stride,     slot_buf[nxt] + 0u,           take_next * q_stride,     ctrl_flags);
            udma_build_1d(d1, d2,   gj->gate_sc + (size_t)r_next * n_col_groups, slot_buf[nxt] + 48u * 1024u,  take_next * sc_row_bytes, ctrl_flags);
            udma_build_1d(d2, d3,   gj->up_qs   + (size_t)r_next * q_stride,     slot_buf[nxt] + 64u * 1024u,  take_next * q_stride,     ctrl_flags);
            udma_build_1d(d3, NULL, gj->up_sc   + (size_t)r_next * n_col_groups, slot_buf[nxt] + 112u * 1024u, take_next * sc_row_bytes, ctrl_flags);
            udma_desc_publish(d0); udma_desc_publish(d1); udma_desc_publish(d2); udma_desc_publish(d3);
            udma_start(d0);
        }

        uint32_t acc_off = r_cur & (unit_rows - 1u);
        run_q4_gemv_subblock_vtcm(
            slot_buf[cur] + 0u, (const uint16_t *)(slot_buf[cur] + 48u * 1024u),
            g128 + acc_off, take_cur, cols, v_tail_mask
        );
        run_q4_gemv_subblock_vtcm(
            slot_buf[cur] + 64u * 1024u, (const uint16_t *)(slot_buf[cur] + 112u * 1024u),
            u128 + acc_off, take_cur, cols, v_tail_mask
        );
        if (acc_off + take_cur == unit_rows) {
            hvx_glu_fwht_quant_store_block(
                g128, u128, (r_cur + take_cur - unit_rows) >> 5, unit_g,
                gj->is_silu, gj->dst_dtype, gj->dst_had_log2, &gj->dst
            );
        }

        r_cur = r_next;
        take_cur = take_next;
        cur = nxt;
    }

    if (tid == 0u) hvx_glu_pad_dst_tail(n_row_groups, gj->dst_dtype, &gj->dst);
    __atomic_fetch_or(&g_ctx.glu_job.udma_status, dm_st, __ATOMIC_RELAXED);
    __atomic_fetch_or(&g_ctx.glu_job.udma_flags, sw_flags, __ATOMIC_RELAXED);
}

// Fallback helper: execute Q4_G32 rows [r_start..r_end) via l2fetch safely (respecting matrix end-of-buffer!).
static void run_q4_gemv_fallback_range(
    const gemv_job_t *job, uint32_t r_start, uint32_t r_end,
    HVX_Vector v_tail_mask, uint64_t *sc_pad64
) {
    if (r_start >= r_end) return;
    uint32_t rows = job->rows;
    uint32_t cols = job->cols;
    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1;
    uint32_t rem_hvx = (cols >> 8) & 7u;

    uint32_t r_fast_end = r_end;
    if (rem_hvx > 0u) {
        uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
        uint32_t limit = (rows > tail_safe) ? (rows - tail_safe) : 0u;
        if (r_fast_end > limit) r_fast_end = (limit > r_start) ? limit : r_start;
    }
    if (r_fast_end > r_start) {
        run_q4_gemv_subblock(
            job->qs_all + (size_t)r_start * q_stride,
            job->sc_all + (size_t)r_start * n_groups,
            job->out + r_start,
            r_fast_end - r_start, cols, 1u, v_tail_mask, sc_pad64
        );
    }
    if (r_end > r_fast_end) {
        run_q4_gemv_subblock(
            job->qs_all + (size_t)r_fast_end * q_stride,
            job->sc_all + (size_t)r_fast_end * n_groups,
            job->out + r_fast_end,
            r_end - r_fast_end, cols, 0u, v_tail_mask, sc_pad64
        );
    }
}

static void run_q4_gemv_fallback_top2(
    const gemv_job_t *job, uint32_t r_start, uint32_t r_end,
    HVX_Vector v_tail_mask, uint64_t *sc_pad64,
    aegon_top2_t *st, float *tile_out
) {
    if (r_start >= r_end) return;
    uint32_t rows = job->rows;
    uint32_t cols = job->cols;
    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1;
    uint32_t rem_hvx = (cols >> 8) & 7u;

    uint32_t r_fast_end = r_end;
    if (rem_hvx > 0u) {
        uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
        uint32_t limit = (rows > tail_safe) ? (rows - tail_safe) : 0u;
        if (r_fast_end > limit) r_fast_end = (limit > r_start) ? limit : r_start;
    }

    for (uint32_t r_cur = r_start; r_cur < r_fast_end; ) {
        uint32_t take = r_fast_end - r_cur;
        if (take > AEGON_TOP2_TILE_ROWS) take = AEGON_TOP2_TILE_ROWS;
        run_q4_gemv_subblock(
            job->qs_all + (size_t)r_cur * q_stride,
            job->sc_all + (size_t)r_cur * n_groups,
            tile_out, take, cols, 1u, v_tail_mask, sc_pad64
        );
        aegon_top2_update_slice(st, tile_out, r_cur, take);
        r_cur += take;
    }
    for (uint32_t r_cur = r_fast_end; r_cur < r_end; ) {
        uint32_t take = r_end - r_cur;
        if (take > AEGON_TOP2_TILE_ROWS) take = AEGON_TOP2_TILE_ROWS;
        run_q4_gemv_subblock(
            job->qs_all + (size_t)r_cur * q_stride,
            job->sc_all + (size_t)r_cur * n_groups,
            tile_out, take, cols, 0u, v_tail_mask, sc_pad64
        );
        aegon_top2_update_slice(st, tile_out, r_cur, take);
        r_cur += take;
    }
}

// Hardware User DMA (hvx_udma.inc) double-buffered LPDDR5X -> 8 MB VTCM Q4_G32 GEMV!
// Each HVX thread ping-pongs 128 KB tiles (qs + sc chained in 1 DMA launch) straight into 318 GB/s VTCM!
// Uses bounded dmpoll wait + sticky g_udma_disabled + seamless l2fetch fallback on timeout/error.
__attribute__((noinline))
static void run_q4_gemv_udma_slice(uint32_t tid) {
    const gemv_job_t *job = &g_ctx.job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = job->rows;
    uint32_t cols = job->cols;
    uint32_t chunk = (rows + nt - 1u) / nt;
    uint32_t r0 = tid * chunk;
    uint32_t r1 = r0 + chunk;
    if (r0 >= rows) return;
    if (r1 > rows) r1 = rows;

    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups * 2u;

    uint32_t max_q_rows = (96u * 1024u) / q_stride;
    uint32_t max_s_rows = (31u * 1024u) / sc_row_bytes; // leaves >= 1024B safe tail padding in VTCM
    uint32_t tile_rows = max_q_rows < max_s_rows ? max_q_rows : max_s_rows;
    uint32_t tile_cap = job->udma_tile_cap ? job->udma_tile_cap : UDMA_DEFAULT_TILE_CAP;
    if (tile_rows > tile_cap) tile_rows = tile_cap;
    if (job->top2_mode != 0u && tile_rows > AEGON_TOP2_TILE_ROWS) tile_rows = AEGON_TOP2_TILE_ROWS;
    tile_rows &= ~1u;

    if (__atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) != 0u
        || g_ctx.vtcm_bytes < UDMA_VTCM_MIN_BYTES
        || job->row_stride != 0u
        || (cols & 255u) != 0u
        || tile_rows < 2u) {
        __atomic_fetch_or(&g_ctx.job.udma_flags, UDMA_STAT_FLAG_FALLBACK, __ATOMIC_RELAXED);
        run_q4_gemv_slice(tid);
        return;
    }

    uint32_t rem_hvx = (cols >> 8) & 7u;
    uint32_t rem_u64 = rem_hvx << 1;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_tail_mask = v_zero;
    if (rem_hvx > 0u) {
        *(HVX_Vector *)sc_pad64 = v_zero;
        for (uint32_t k = 0; k < rem_u64; k++) sc_pad64[k] = ~0ULL;
        v_tail_mask = *(const HVX_Vector *)sc_pad64;
    }

    // Per-thread ping-pong VTCM buffers: 2 * 128 KB (qs in [0..96KB), sc in [96KB..128KB))
    uint8_t *slot_buf[2];
    slot_buf[0] = g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES;
    slot_buf[1] = slot_buf[0] + UDMA_SLOT_BYTES;
    udma_desc_slot_t *desc_bank[2];
    desc_bank[0] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 0u;
    desc_bank[1] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 4u;

    uint32_t ctrl_flags = udma_mode_ctrl_flags(job->udma_mode);
    uint32_t dm_st = 0u;
    uint32_t sw_flags = UDMA_STAT_FLAG_USED;

    // Kick off first tile into slot 0
    uint32_t cur = 0u;
    uint32_t r_cur = r0;
    uint32_t take_cur = (r1 - r_cur) < tile_rows ? (r1 - r_cur) : tile_rows;
    {
        udma_desc_1d_t *dq = &desc_bank[0][0].d1;
        udma_desc_1d_t *ds = &desc_bank[0][1].d1;
        udma_build_1d(dq, ds,   job->qs_all + (size_t)r_cur * q_stride, slot_buf[0] + 0u,          take_cur * q_stride,     ctrl_flags);
        udma_build_1d(ds, NULL, job->sc_all + (size_t)r_cur * n_groups, slot_buf[0] + 96u * 1024u, take_cur * sc_row_bytes, ctrl_flags);
        udma_desc_publish(dq);
        udma_desc_publish(ds);
        udma_start(dq);
    }

    while (r_cur < r1) {
        uint32_t dm_raw = 0u;
        int rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
        dm_st |= dm_raw;
        if (rc != UDMA_OK) {
            sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
            __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
            if (job->top2_mode != 0u) {
                run_q4_gemv_fallback_top2(job, r_cur, r1, v_tail_mask, sc_pad64, &g_ctx.thr_top2[tid][0], g_top2_tile_out[tid]);
            } else {
                run_q4_gemv_fallback_range(job, r_cur, r1, v_tail_mask, sc_pad64);
            }
            break;
        }

        uint32_t r_next = r_cur + take_cur;
        uint32_t take_next = 0u;
        uint32_t nxt = cur ^ 1u;
        if (r_next < r1) {
            take_next = (r1 - r_next) < tile_rows ? (r1 - r_next) : tile_rows;
            udma_desc_1d_t *dq = &desc_bank[nxt][0].d1;
            udma_desc_1d_t *ds = &desc_bank[nxt][1].d1;
            udma_build_1d(dq, ds,   job->qs_all + (size_t)r_next * q_stride, slot_buf[nxt] + 0u,          take_next * q_stride,     ctrl_flags);
            udma_build_1d(ds, NULL, job->sc_all + (size_t)r_next * n_groups, slot_buf[nxt] + 96u * 1024u, take_next * sc_row_bytes, ctrl_flags);
            udma_desc_publish(dq);
            udma_desc_publish(ds);
            udma_start(dq);
        }

        // Compute current tile directly from 318 GB/s VTCM (ZERO l2fetch!) while next tile streams!
        const uint8_t *qs_tile = slot_buf[cur];
        const uint16_t *sc_tile = (const uint16_t *)(slot_buf[cur] + 96u * 1024u);
        if (job->top2_mode != 0u) {
            float *tile_out = g_top2_tile_out[tid];
            run_q4_gemv_subblock_vtcm(qs_tile, sc_tile, tile_out, take_cur, cols, v_tail_mask);
            aegon_top2_update_slice(&g_ctx.thr_top2[tid][0], tile_out, r_cur, take_cur);
        } else {
            run_q4_gemv_subblock_vtcm(qs_tile, sc_tile, job->out + r_cur, take_cur, cols, v_tail_mask);
        }

        r_cur = r_next;
        take_cur = take_next;
        cur = nxt;
    }
    __atomic_fetch_or(&g_ctx.job.udma_status, dm_st, __ATOMIC_RELAXED);
    __atomic_fetch_or(&g_ctx.job.udma_flags, sw_flags, __ATOMIC_RELAXED);
}

static inline void udma_probe_record_dstate(
    udma_probe_job_t *pj, uint32_t tid, const udma_desc_1d_t *head, const udma_desc_1d_t *tail
) {
    uint32_t h_done = udma_desc_is_done(head);
    uint32_t t_done = tail ? udma_desc_is_done(tail) : h_done;
    if (h_done || t_done) {
        __atomic_store_n(&pj->dstate_any_set, 1u, __ATOMIC_RELAXED);
    }
    if (!h_done || !t_done) {
        __atomic_store_n(&pj->dstate_all_fail, 1u, __ATOMIC_RELAXED);
    }
    uint32_t bits = (t_done ? (1u << (tid & 3u)) : 0u) | (h_done ? (1u << (4u + (tid & 3u))) : 0u);
    if (bits) __atomic_fetch_or(&pj->dstate_tid_bits, bits, __ATOMIC_RELAXED);
}

// 4-HVX User DMA hardware probe worker (Method 20: op_udma_probe & op_init self-probe).
// Subtest 0: 1D small + static 2-desc chain (4T x 2 x 2 KB) + safe dmwait-after-idle check
// Subtest 1: 1D dynamic dmlink (4T x 2 x 4 KB)
// Subtest 2: 2D strided copy (4T x 16 rows x 128 B, src_stride=256 -> dst_stride=128)
// Subtest 3: 1D large DDR->VTCM throughput (4T x 256 KB x bw_iters; verified by op_udma_probe after timing)
__attribute__((noinline))
static void run_udma_probe_slice(uint32_t tid) {
    udma_probe_job_t *pj = &g_ctx.udma_probe_job;
    uint8_t *slot_base = g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES;
    udma_desc_slot_t *desc_base = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR;
    uint32_t ctrl_flags = pj->ctrl_flags;
    uint64_t timeout_ticks = pj->timeout_ticks;

    if (pj->subtest == 0u) {
        // 1D small static 2-descriptor chain: 2 x 2048 B = 4096 B per thread
        uint32_t base_off = tid * 4096u;
        __builtin_memset(slot_base, 0x5A, 4096u);
        udma_desc_1d_t *d0 = &desc_base[0].d1;
        udma_desc_1d_t *d1 = &desc_base[1].d1;
        udma_build_1d(d0, d1,   pj->src_ddr + base_off,         slot_base,         2048u, ctrl_flags);
        udma_build_1d(d1, NULL, pj->src_ddr + base_off + 2048u, slot_base + 2048u, 2048u, ctrl_flags);
        udma_desc_publish(d0);
        udma_desc_publish(d1);
        udma_start(d0);

        uint32_t st = 0u;
        int rc = udma_wait_bounded(timeout_ticks, &st);
        if (rc == UDMA_OK) {
            // Engine is already confirmed IDLE by dmpoll -> safe, non-hanging check of dmwait!
            uint32_t wst = udma_wait();
            st |= wst;
            if (udma_status_is_error(wst)) rc = UDMA_ERR_DM;
        }
        __atomic_fetch_or(&pj->dm_status_acc, st, __ATOMIC_RELAXED);
        if (rc == UDMA_ERR_TIMEOUT) {
            __atomic_store_n(&pj->timeout_acc, 1u, __ATOMIC_RELAXED);
            return;
        }
        if (rc != UDMA_OK) {
            __atomic_store_n(&pj->err_acc, 1u, __ATOMIC_RELAXED);
            return;
        }
        udma_probe_record_dstate(pj, tid, d0, d1);
        uint32_t bad = 0u;
        for (uint32_t i = 0u; i < 4096u; i++) {
            if (slot_base[i] != udma_probe_pattern_byte(base_off + i)) {
                if (bad == 0u) __atomic_store_n(&pj->first_bad_off, base_off + i, __ATOMIC_RELAXED);
                bad++;
            }
        }
        if (bad) __atomic_fetch_add(&pj->mismatch_acc, bad, __ATOMIC_RELAXED);
        return;
    }

    if (pj->subtest == 1u) {
        // 1D dynamic dmlink: 2 x 4096 B = 8192 B per thread
        uint32_t base_off = tid * 8192u;
        __builtin_memset(slot_base, 0xA5, 8192u);
        udma_desc_1d_t *d0 = &desc_base[0].d1;
        udma_desc_1d_t *d1 = &desc_base[1].d1;
        udma_build_1d(d0, NULL, pj->src_ddr + base_off,         slot_base,         4096u, ctrl_flags);
        udma_build_1d(d1, NULL, pj->src_ddr + base_off + 4096u, slot_base + 4096u, 4096u, ctrl_flags);
        udma_desc_publish(d0);
        udma_desc_publish(d1);
        udma_start(d0);
        udma_link(d0, d1);

        uint32_t st = 0u;
        int rc = udma_wait_bounded(timeout_ticks, &st);
        __atomic_fetch_or(&pj->dm_status_acc, st, __ATOMIC_RELAXED);
        if (rc == UDMA_ERR_TIMEOUT) {
            __atomic_store_n(&pj->timeout_acc, 1u, __ATOMIC_RELAXED);
            return;
        }
        if (rc != UDMA_OK) {
            __atomic_store_n(&pj->err_acc, 1u, __ATOMIC_RELAXED);
            return;
        }
        udma_probe_record_dstate(pj, tid, d0, d1);
        uint32_t bad = 0u;
        for (uint32_t i = 0u; i < 8192u; i++) {
            if (slot_base[i] != udma_probe_pattern_byte(base_off + i)) {
                if (bad == 0u) __atomic_store_n(&pj->first_bad_off, base_off + i, __ATOMIC_RELAXED);
                bad++;
            }
        }
        if (bad) __atomic_fetch_add(&pj->mismatch_acc, bad, __ATOMIC_RELAXED);
        return;
    }

    if (pj->subtest == 2u) {
        // 2D strided copy: 16 rows x 128 B, src_stride=256 B -> dst_stride=128 B
        uint32_t rows_2d = 16u;
        uint32_t w_2d    = 128u;
        uint32_t s_str   = 256u;
        uint32_t d_str   = 128u;
        uint32_t base_off = tid * (rows_2d * s_str);
        __builtin_memset(slot_base, 0x3C, rows_2d * d_str);
        udma_desc_2d_t *d2 = &desc_base[0].d2;
        udma_build_2d(
            d2, NULL,
            pj->src_ddr + base_off, slot_base,
            (uint16_t)w_2d, (uint16_t)rows_2d, (uint16_t)s_str, (uint16_t)d_str,
            ctrl_flags
        );
        udma_desc_publish(d2);
        udma_start(d2);

        uint32_t st = 0u;
        int rc = udma_wait_bounded(timeout_ticks, &st);
        __atomic_fetch_or(&pj->dm_status_acc, st, __ATOMIC_RELAXED);
        if (rc == UDMA_ERR_TIMEOUT) {
            __atomic_store_n(&pj->timeout_acc, 1u, __ATOMIC_RELAXED);
            return;
        }
        if (rc != UDMA_OK) {
            __atomic_store_n(&pj->err_acc, 1u, __ATOMIC_RELAXED);
            return;
        }
        udma_probe_record_dstate(pj, tid, &desc_base[0].d1, NULL);
        uint32_t bad = 0u;
        for (uint32_t r = 0u; r < rows_2d; r++) {
            for (uint32_t c = 0u; c < w_2d; c++) {
                uint32_t src_idx = base_off + r * s_str + c;
                if (slot_base[r * d_str + c] != udma_probe_pattern_byte(src_idx)) {
                    if (bad == 0u) __atomic_store_n(&pj->first_bad_off, src_idx, __ATOMIC_RELAXED);
                    bad++;
                }
            }
        }
        if (bad) __atomic_fetch_add(&pj->mismatch_acc, bad, __ATOMIC_RELAXED);
        return;
    }

    if (pj->subtest == 3u) {
        // 1D large DDR->VTCM throughput: 256 KB per thread (1 MB total across 4 threads) x bw_iters
        uint32_t chunk_len = pj->src_bytes / g_ctx.n_threads;
        if (chunk_len > UDMA_THR_BUF_BYTES) chunk_len = UDMA_THR_BUF_BYTES;
        chunk_len &= ~127u;
        uint32_t base_off = tid * chunk_len;
        udma_desc_1d_t *d0 = &desc_base[0].d1;

        for (uint32_t it = 0u; it < pj->bw_iters; it++) {
            udma_build_1d(d0, NULL, pj->src_ddr + base_off, slot_base, chunk_len, ctrl_flags);
            udma_desc_publish(d0);
            udma_start(d0);
            uint32_t st = 0u;
            int rc = udma_wait_bounded(timeout_ticks, &st);
            __atomic_fetch_or(&pj->dm_status_acc, st, __ATOMIC_RELAXED);
            if (rc == UDMA_ERR_TIMEOUT) {
                __atomic_store_n(&pj->timeout_acc, 1u, __ATOMIC_RELAXED);
                return;
            }
            if (rc != UDMA_OK) {
                __atomic_store_n(&pj->err_acc, 1u, __ATOMIC_RELAXED);
                return;
            }
        }
        udma_probe_record_dstate(pj, tid, d0, NULL);
        return;
    }
}

// 4-HVX parallel 128B vector scatter-restore for Qwen3.5 DeltaNet speculative verify rollback (< 0.8 ms!)
__attribute__((noinline))
static void run_memcpy_list_slice(uint32_t tid) {
    const memcpy_list_job_t *mj = &g_ctx.memcpy_list_job;
    uint32_t nt = g_ctx.n_threads;
    uint8_t *dst_base = mj->dst_base;
    const uint8_t *src_base = mj->src_base;
    const memcpy_entry_t *entries = mj->entries;
    uint32_t num_entries = mj->num_entries;

    for (uint32_t i = 0; i < num_entries; i++) {
        uint32_t n_bytes = entries[i].n_bytes;
        uint32_t n_vecs = n_bytes >> 7;
        uint8_t *d_ptr = dst_base + entries[i].dst_off;
        const uint8_t *s_ptr = src_base + entries[i].src_off;

        if (n_vecs > 0u) {
            uint32_t chunk = (n_vecs + nt - 1u) / nt;
            uint32_t v0 = tid * chunk;
            uint32_t v1 = v0 + chunk;
            if (v1 > n_vecs) v1 = n_vecs;
            if (v0 < v1) {
                HVX_Vector *dv = (HVX_Vector *)d_ptr;
                const HVX_Vector *sv = (const HVX_Vector *)s_ptr;
                uint32_t warm = (v1 - v0) < 32u ? (v1 - v0) : 32u;
                l2fetch_1d(sv + v0, warm << 7);
                uint32_t v = v0;
                for (; v + 4u <= v1; v += 4u) {
                    if (((v - v0) & 31u) == 0u && v + 32u < v1) {
                        uint32_t pf = (v1 - (v + 32u)) < 32u ? (v1 - (v + 32u)) : 32u;
                        l2fetch_1d(sv + v + 32u, pf << 7);
                    }
                    HVX_Vector x0 = sv[v + 0u];
                    HVX_Vector x1 = sv[v + 1u];
                    HVX_Vector x2 = sv[v + 2u];
                    HVX_Vector x3 = sv[v + 3u];
                    dv[v + 0u] = x0;
                    dv[v + 1u] = x1;
                    dv[v + 2u] = x2;
                    dv[v + 3u] = x3;
                }
                for (; v < v1; v++) {
                    dv[v] = sv[v];
                }
            }
        }
        if (tid == 0u) {
            uint32_t done_b = n_vecs << 7;
            if (done_b < n_bytes) {
                __builtin_memcpy(d_ptr + done_b, s_ptr + done_b, n_bytes - done_b);
            }
        }
    }
}

#include "q3_g32_hvx.inc"
#include "q3_stripe_hvx.inc"

// 128B-aligned per-thread scratchpad for striped Q3_G32 kernels (keeps worker stacks < 4 KB).
static q3st_thr_scratch_t g_q3st_scratch[4] __attribute__((aligned(128)));

// 4-thread HVX batched Q3_G32 activation quantization + 2-way word-stripe transpose
// directly into xb_q3_vtcm (bit-identical scales & sum_x7 to run_quant_q3_batch_common).
__attribute__((noinline))
static void run_q3_stripe_quant_batch_slice(uint32_t tid) {
    const quant_job_t *qj = &g_ctx.quant_job;
    uint32_t cols = qj->cols;
    uint32_t batch = qj->batch;
    uint32_t had_log2 = qj->had_log2;
    uint32_t n_groups = cols >> 5;
    uint32_t n_g16    = n_groups >> 4;
    uint32_t n_blk32  = n_g16 >> 1;
    uint32_t has_t16  = n_g16 & 1u;
    uint32_t n_chunks = n_blk32 + has_t16;
    uint32_t total = batch * n_chunks;
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (total + nt - 1u) / nt;
    uint32_t idx0 = tid * chunk;
    uint32_t idx1 = idx0 + chunk;
    if (idx1 > total) idx1 = total;

    uint32_t x_al = (((uintptr_t)qj->src0) & 127u) == 0u;
    uint32_t t = (n_chunks > 0u) ? (idx0 / n_chunks) : 0u;
    uint32_t c = (n_chunks > 0u) ? (idx0 - t * n_chunks) : 0u;
    HVX_Vector v_zero = Q6_V_vzero();

    for (uint32_t idx = idx0; idx < idx1; idx++) {
        HVX_Vector *vout_tok = (HVX_Vector *)(g_ctx.xb_q3_st_vtcm + (size_t)t * XB_Q3_STRIDE_BYTES);
        if (c < n_blk32) {
            HVX_Vector qa[4], qb[4];
            for (uint32_t half = 0u; half < 2u; half++) {
                uint32_t g_base = ((c << 1) + half) << 4;
                const float *p0 = qj->src0 + (size_t)t * cols + (g_base << 5);
                HVX_Vector acc0 = v_zero, acc1 = v_zero, acc2 = v_zero, acc3 = v_zero;
                for (uint32_t q4 = 0u; q4 < 16u; q4 += 4u) {
                    HVX_Vector v[4];
                    for (uint32_t j = 0u; j < 4u; j++) {
                        uint32_t k = q4 + j;
                        v[j] = x_al ? ((const HVX_Vector *)p0)[k] : hvx_load_unaligned(p0 + (k << 5));
                    }
                    hvx_fwht_apply4(&v[0], &v[1], &v[2], &v[3], had_log2);
                    for (uint32_t j = 0u; j < 4u; j++) {
                        uint32_t g = g_base + q4 + j;
                        HVX_Vector vb = hvx_quant_group32_q3_vec(v[j], &g_xb_q3_sc[t][g], &g_xb_q3_sum_x7[t][g]);
                        acc0 = Q6_V_valign_VVR(vb, acc0, 8);
                        acc1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 8), acc1, 8);
                        acc2 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc2, 8);
                        acc3 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 24), acc3, 8);
                    }
                }
                if (half == 0u) {
                    qa[0] = acc0; qa[1] = acc1; qa[2] = acc2; qa[3] = acc3;
                } else {
                    qb[0] = acc0; qb[1] = acc1; qb[2] = acc2; qb[3] = acc3;
                }
            }
            q3st_transpose_blk32(qa, qb, vout_tok + (c << 3));
        } else {
            uint32_t g_base = (n_blk32 << 1) << 4;
            const float *p0 = qj->src0 + (size_t)t * cols + (g_base << 5);
            HVX_Vector qa[4];
            HVX_Vector acc0 = v_zero, acc1 = v_zero, acc2 = v_zero, acc3 = v_zero;
            for (uint32_t q4 = 0u; q4 < 16u; q4 += 4u) {
                HVX_Vector v[4];
                for (uint32_t j = 0u; j < 4u; j++) {
                    uint32_t k = q4 + j;
                    v[j] = x_al ? ((const HVX_Vector *)p0)[k] : hvx_load_unaligned(p0 + (k << 5));
                }
                hvx_fwht_apply4(&v[0], &v[1], &v[2], &v[3], had_log2);
                for (uint32_t j = 0u; j < 4u; j++) {
                    uint32_t g = g_base + q4 + j;
                    HVX_Vector vb = hvx_quant_group32_q3_vec(v[j], &g_xb_q3_sc[t][g], &g_xb_q3_sum_x7[t][g]);
                    acc0 = Q6_V_valign_VVR(vb, acc0, 8);
                    acc1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 8), acc1, 8);
                    acc2 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc2, 8);
                    acc3 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 24), acc3, 8);
                }
            }
            qa[0] = acc0; qa[1] = acc1; qa[2] = acc2; qa[3] = acc3;
            q3st_transpose_tail16(qa, vout_tok + (n_blk32 << 3));
        }
        if (++c == n_chunks) { c = 0u; t++; }
    }

    if (tid == 0u) {
        uint32_t pad_groups = (n_groups + 63u) & ~63u;
        for (uint32_t bt = 0u; bt < batch; bt++) {
            for (uint32_t pg = n_groups; pg < pad_groups; pg++) {
                g_xb_q3_sc[bt][pg] = 0u;
                g_xb_q3_sum_x7[bt][pg] = 0;
            }
        }
    }
}

__attribute__((noinline))
static void run_q3_stripe_gemm_batch_slice(uint32_t tid) {
    const q3_gemm_batch_job_t *jb = &g_ctx.q3_gemm_b_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = jb->rows;
    uint32_t cols = jb->cols;
    uint32_t batch = jb->batch;
    uint32_t chunk = (rows + nt - 1u) / nt;
    uint32_t r0 = tid * chunk;
    uint32_t r1 = r0 + chunk;
    if (tid >= 4u || r0 >= rows) return;
    if (r1 > rows) r1 = rows;

    uint32_t lo2_stride = cols >> 2;
    uint32_t hi1_stride = cols >> 3;
    uint32_t n_groups   = cols >> 5;
    uint32_t sc_bytes   = n_groups << 1;
    uint32_t pf_rows    = 32u;

    uint32_t r = r0;
    uint32_t warm = (r1 - r) < pf_rows ? (r1 - r) : pf_rows;
    l2fetch_1d(jb->lo2_all + (size_t)r * lo2_stride, warm * lo2_stride);
    l2fetch_1d(jb->hi1_all + (size_t)r * hi1_stride, warm * hi1_stride);
    l2fetch_1d(jb->sc_all  + (size_t)r * n_groups,   warm * sc_bytes);

    while (r < r1) {
        uint32_t take = (r1 - r) < pf_rows ? (r1 - r) : pf_rows;
        uint32_t r_next = r + take;
        if (r_next < r1) {
            uint32_t pf = (r1 - r_next) < pf_rows ? (r1 - r_next) : pf_rows;
            l2fetch_1d(jb->lo2_all + (size_t)r_next * lo2_stride, pf * lo2_stride);
            l2fetch_1d(jb->hi1_all + (size_t)r_next * hi1_stride, pf * hi1_stride);
            l2fetch_1d(jb->sc_all  + (size_t)r_next * n_groups,   pf * sc_bytes);
        }
        run_q3_stripe_gemm_batch_range_core(
            jb->lo2_all, jb->hi1_all, jb->sc_all,
            (const uint8_t *)g_ctx.xb_q3_st_vtcm, XB_Q3_STRIDE_BYTES,
            g_xb_q3_sc, g_xb_q3_sum_x7, &g_q3st_scratch[tid],
            jb->out, rows, r, r_next, cols, batch
        );
        r = r_next;
    }
}

__attribute__((noinline))
static void run_q3_stripe_gemm_batch_udma_slice(uint32_t tid) {
    const q3_gemm_batch_job_t *jb = &g_ctx.q3_gemm_b_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = jb->rows;
    uint32_t cols = jb->cols;
    uint32_t batch = jb->batch;
    uint32_t chunk = (rows + nt - 1u) / nt;
    uint32_t r0 = tid * chunk;
    uint32_t r1 = r0 + chunk;
    if (tid >= 4u || r0 >= rows) return;
    if (r1 > rows) r1 = rows;

    uint32_t lo2_stride   = cols >> 2;
    uint32_t hi1_stride   = cols >> 3;
    uint32_t n_groups     = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1;

    uint32_t max_lo_rows = (64u * 1024u) / lo2_stride;
    uint32_t max_hi_rows = (32u * 1024u) / hi1_stride;
    uint32_t max_sc_rows = (31u * 1024u) / sc_row_bytes;
    uint32_t tile_rows = max_lo_rows < max_hi_rows ? max_lo_rows : max_hi_rows;
    if (max_sc_rows < tile_rows) tile_rows = max_sc_rows;
    uint32_t tile_cap = jb->udma_tile_cap ? jb->udma_tile_cap : UDMA_DEFAULT_TILE_CAP;
    if (tile_rows > tile_cap) tile_rows = tile_cap;
    if (tile_rows >= 32u) {
        tile_rows &= ~31u;
    } else {
        tile_rows &= ~1u;
    }

    if (__atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) != 0u
        || g_ctx.vtcm_bytes < UDMA_VTCM_MIN_BYTES
        || (cols & 511u) != 0u
        || tile_rows < 2u) {
        __atomic_fetch_or(&g_ctx.q3_gemm_b_job.udma_flags, UDMA_STAT_FLAG_FALLBACK, __ATOMIC_RELAXED);
        run_q3_stripe_gemm_batch_slice(tid);
        return;
    }

    uint8_t *slot_buf[2];
    slot_buf[0] = g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES;
    slot_buf[1] = slot_buf[0] + UDMA_SLOT_BYTES;
    udma_desc_slot_t *desc_bank[2];
    desc_bank[0] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 0u;
    desc_bank[1] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 4u;

    uint32_t ctrl_flags = udma_mode_ctrl_flags(jb->udma_mode);
    uint32_t dm_st = 0u;
    uint32_t sw_flags = UDMA_STAT_FLAG_USED;

    uint32_t cur = 0u;
    uint32_t r_cur = r0;
    uint32_t take_cur = (r1 - r_cur) < tile_rows ? (r1 - r_cur) : tile_rows;
    udma_kick_q3_slot(
        desc_bank[0], slot_buf[0], jb->lo2_all, jb->hi1_all, jb->sc_all,
        r_cur, take_cur, lo2_stride, hi1_stride, n_groups, sc_row_bytes, ctrl_flags
    );

    while (r_cur < r1) {
        uint32_t dm_raw = 0u;
        int rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
        dm_st |= dm_raw;
        if (rc != UDMA_OK) {
            sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
            __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
            run_q3_stripe_gemm_batch_range_core(
                jb->lo2_all, jb->hi1_all, jb->sc_all,
                (const uint8_t *)g_ctx.xb_q3_st_vtcm, XB_Q3_STRIDE_BYTES,
                g_xb_q3_sc, g_xb_q3_sum_x7, &g_q3st_scratch[tid],
                jb->out, rows, r_cur, r1, cols, batch
            );
            break;
        }

        uint32_t r_next = r_cur + take_cur;
        uint32_t take_next = 0u;
        uint32_t nxt = cur ^ 1u;
        if (r_next < r1) {
            take_next = (r1 - r_next) < tile_rows ? (r1 - r_next) : tile_rows;
            udma_kick_q3_slot(
                desc_bank[nxt], slot_buf[nxt], jb->lo2_all, jb->hi1_all, jb->sc_all,
                r_next, take_next, lo2_stride, hi1_stride, n_groups, sc_row_bytes, ctrl_flags
            );
        }

        run_q3_stripe_gemm_batch_range_core(
            slot_buf[cur] + 0u, slot_buf[cur] + 64u * 1024u, (const uint16_t *)(slot_buf[cur] + 96u * 1024u),
            (const uint8_t *)g_ctx.xb_q3_st_vtcm, XB_Q3_STRIDE_BYTES,
            g_xb_q3_sc, g_xb_q3_sum_x7, &g_q3st_scratch[tid],
            jb->out + r_cur, rows, 0u, take_cur, cols, batch
        );

        r_cur = r_next;
        take_cur = take_next;
        cur = nxt;
    }

    __atomic_fetch_or(&g_ctx.q3_gemm_b_job.udma_status, dm_st, __ATOMIC_RELAXED);
    __atomic_fetch_or(&g_ctx.q3_gemm_b_job.udma_flags, sw_flags, __ATOMIC_RELAXED);
}
#include "q2_hvx.inc"

// ============================================================================
// Fused Batched Gate+Up+GeGLU/SwiGLU+FWHT+Quant (B = 2..4 SpecVerify hot path!)
//
// Eliminates 2 thread-pool barriers/layer AND 100% of intermediate mlp_gate_b /
// mlp_up_b L2 write+read traffic (640 KB/layer on Gemma 4 E4B B=4!).
// Uses disjoint VTCM staging slots [dst_t_off .. dst_t_off + batch - 1] when
// dst_dtype shares the input activation bank, then copies in ~0.25 us after barrier.
// Thread boundaries align to 16 groups (512 rows) for zero VTCM false sharing.
// ============================================================================
static float g_glu_b_tmp[MAX_WORKERS][2][4u * 128u] __attribute__((aligned(128)));

__attribute__((noinline))
static void hvx_glu_fwht_quant_store_block_batch(
    const float * __restrict g_blk,
    const float * __restrict u_blk,
    uint32_t blk_stride,
    uint32_t batch,
    uint32_t g,
    uint32_t ng,
    uint32_t is_silu,
    uint32_t dst_dtype,
    uint32_t dst_had_log2,
    uint32_t dst_t_off
) {
    for (uint32_t t = 0; t < batch; t++) {
        const float *gt = g_blk + (size_t)t * blk_stride;
        const float *ut = u_blk + (size_t)t * blk_stride;
        HVX_Vector v[4];
        for (uint32_t k = 0; k < ng; k++) {
            HVX_Vector vg = *(const HVX_Vector *)(gt + (k << 5));
            HVX_Vector vu = *(const HVX_Vector *)(ut + (k << 5));
            v[k] = is_silu
                ? Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_silu_fast(vg), vu))
                : Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_gelu_tanh(vg), vu));
        }
        if (ng == 4u) {
            hvx_fwht_apply4(&v[0], &v[1], &v[2], &v[3], dst_had_log2);
        } else if (ng == 2u && dst_had_log2 == 6u) {
            hvx_fwht64_pair(&v[0], &v[1]);
        }

        uint32_t td = dst_t_off + t;
        if (dst_dtype == MAT_DTYPE_Q3_G32) {
            uint8_t *base = (uint8_t *)(g_ctx.xb_q3_vtcm + (size_t)td * XB_Q3_STRIDE_BYTES);
            for (uint32_t k = 0; k < ng; k++) {
                uint32_t gk = g + k;
                uint32_t g16 = gk >> 4, r16 = gk & 15u;
                uint8_t *vbase = base + (g16 << 9);
                HVX_Vector vb = hvx_quant_group32_q3_vec(v[k], &g_xb_q3_sc[td][gk], &g_xb_q3_sum_x7[td][gk]);
                hvx_store_group32_q3(
                    vb,
                    (uint32_t *)(vbase +   0u + (r16 << 3)),
                    (uint32_t *)(vbase + 128u + (r16 << 3)),
                    (uint32_t *)(vbase + 256u + (r16 << 3)),
                    (uint32_t *)(vbase + 384u + (r16 << 3))
                );
            }
        } else {
            uint8_t *base = (uint8_t *)(g_ctx.xb_lohi_vtcm + (size_t)td * XB_LOHI_STRIDE_BYTES);
            for (uint32_t k = 0; k < ng; k++) {
                uint32_t gk = g + k;
                uint32_t g8 = gk >> 3, r8 = gk & 7u;
                uint8_t *vbase = base + (g8 << 8);
                HVX_Vector vb = hvx_quant_group32_vec(v[k], &g_xb_sc[td][gk], NULL, &g_xb_sum[td][gk]);
                hvx_store_group32_lohi(
                    vb,
                    (uint32_t *)(vbase +   0u + (r8 << 4)),
                    (uint32_t *)(vbase + 128u + (r8 << 4))
                );
            }
        }
    }
}

static inline void hvx_glu_pad_dst_tail_batch(
    uint32_t n_row_groups, uint32_t batch, uint32_t dst_dtype, uint32_t dst_t_off
) {
    uint32_t pad_end = (n_row_groups + 63u) & ~63u;
    for (uint32_t t = 0; t < batch; t++) {
        uint32_t td = dst_t_off + t;
        if (dst_dtype == MAT_DTYPE_Q3_G32) {
            for (uint32_t pg = n_row_groups; pg < pad_end; pg++) {
                g_xb_q3_sc[td][pg] = 0;
                g_xb_q3_sum_x7[td][pg] = 0;
            }
        } else {
            for (uint32_t pg = n_row_groups; pg < pad_end; pg++) {
                g_xb_sc[td][pg] = 0;
                g_xb_sum[td][pg] = 0;
            }
        }
    }
}

static void hvx_glu_commit_dst_batch(
    uint32_t n_row_groups, uint32_t batch, uint32_t dst_dtype, uint32_t dst_t_off
) {
    if (dst_t_off == 0u) return;
    uint32_t pad_end = (n_row_groups + 63u) & ~63u;
    if (dst_dtype == MAT_DTYPE_Q3_G32) {
        uint32_t n_vecs = ((n_row_groups + 15u) >> 4) << 2;
        for (uint32_t t = 0; t < batch; t++) {
            uint32_t td = dst_t_off + t;
            const HVX_Vector *src = (const HVX_Vector *)(g_ctx.xb_q3_vtcm + (size_t)td * XB_Q3_STRIDE_BYTES);
            HVX_Vector *dst = (HVX_Vector *)(g_ctx.xb_q3_vtcm + (size_t)t * XB_Q3_STRIDE_BYTES);
            for (uint32_t v = 0; v < n_vecs; v++) dst[v] = src[v];
            __builtin_memcpy(g_xb_q3_sc[t],     g_xb_q3_sc[td],     (size_t)pad_end * sizeof(uint16_t));
            __builtin_memcpy(g_xb_q3_sum_x7[t], g_xb_q3_sum_x7[td], (size_t)pad_end * sizeof(int32_t));
        }
    } else {
        uint32_t n_vecs = ((n_row_groups + 7u) >> 3) << 1;
        for (uint32_t t = 0; t < batch; t++) {
            uint32_t td = dst_t_off + t;
            const HVX_Vector *src = (const HVX_Vector *)(g_ctx.xb_lohi_vtcm + (size_t)td * XB_LOHI_STRIDE_BYTES);
            HVX_Vector *dst = (HVX_Vector *)(g_ctx.xb_lohi_vtcm + (size_t)t * XB_LOHI_STRIDE_BYTES);
            for (uint32_t v = 0; v < n_vecs; v++) dst[v] = src[v];
            __builtin_memcpy(g_xb_sc[t],  g_xb_sc[td],  (size_t)pad_end * sizeof(uint16_t));
            __builtin_memcpy(g_xb_sum[t], g_xb_sum[td], (size_t)pad_end * sizeof(int32_t));
        }
    }
}

// Shared l2fetch batched Q4_G32 fused gate+up+GLU+FWHT+quant over row-groups [g_start..g_end).
__attribute__((noinline))
static void run_q4_gemm_glu_quant_b_range(
    const gemv_glu_job_t *gj, uint32_t g_start, uint32_t g_end, uint32_t unit_g, uint32_t tid
) {
    if (g_start >= g_end) return;
    uint32_t rows = gj->rows;
    uint32_t cols = gj->cols;
    uint32_t batch = gj->batch;
    uint32_t q_stride = cols >> 1;
    uint32_t n_col_groups = cols >> 5;
    uint32_t sc_row_bytes = n_col_groups << 1;
    uint32_t rem_hvx = (cols >> 8) & 7u;
    uint32_t rem_u64 = rem_hvx << 1;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_tail_mask = v_zero;
    if (rem_hvx > 0u) {
        *(HVX_Vector *)sc_pad64 = v_zero;
        for (uint32_t k = 0; k < rem_u64; k++) sc_pad64[k] = ~0ULL;
        v_tail_mask = *(const HVX_Vector *)sc_pad64;
    }
    uint32_t r_safe_limit = rows;
    if (rem_hvx > 0u) {
        uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
        r_safe_limit = (rows > tail_safe) ? (rows - tail_safe) : 0u;
    }

    float *g_blk = g_glu_b_tmp[tid][0];
    float *u_blk = g_glu_b_tmp[tid][1];
    uint32_t blk_rows = unit_g << 5;

    {
        uint32_t r_first = g_start << 5;
        l2fetch_1d(gj->gate_qs + (size_t)r_first * q_stride,     blk_rows * q_stride);
        l2fetch_1d(gj->gate_sc + (size_t)r_first * n_col_groups, blk_rows * sc_row_bytes);
    }

    for (uint32_t g = g_start; g < g_end; g += unit_g) {
        uint32_t r_base = g << 5;
        uint32_t r_fast_local = (r_base + blk_rows <= r_safe_limit)
            ? blk_rows
            : ((r_safe_limit > r_base) ? (r_safe_limit - r_base) : 0u);
        size_t q_off = (size_t)r_base * q_stride;
        size_t s_off = (size_t)r_base * n_col_groups;

        l2fetch_1d(gj->up_qs + q_off, blk_rows * q_stride);
        l2fetch_1d(gj->up_sc + s_off, blk_rows * sc_row_bytes);
        run_q4_gemm_batch_range_core(
            gj->gate_qs + q_off, gj->gate_sc + s_off, g_blk, blk_rows, 0u, blk_rows, r_fast_local,
            cols, batch, v_tail_mask, sc_pad64, tid, 0u
        );

        if (g + unit_g < g_end) {
            uint32_t r_next = (g + unit_g) << 5;
            l2fetch_1d(gj->gate_qs + (size_t)r_next * q_stride,     blk_rows * q_stride);
            l2fetch_1d(gj->gate_sc + (size_t)r_next * n_col_groups, blk_rows * sc_row_bytes);
        }
        run_q4_gemm_batch_range_core(
            gj->up_qs + q_off, gj->up_sc + s_off, u_blk, blk_rows, 0u, blk_rows, r_fast_local,
            cols, batch, v_tail_mask, sc_pad64, tid, 0u
        );

        hvx_glu_fwht_quant_store_block_batch(
            g_blk, u_blk, blk_rows, batch, g, unit_g,
            gj->is_silu, gj->dst_dtype, gj->dst_had_log2, gj->dst_t_off
        );
    }
}

__attribute__((noinline))
static void run_q4_gemm_glu_quant_b_slice(uint32_t tid) {
    const gemv_glu_job_t *gj = &g_ctx.glu_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t n_row_groups = gj->rows >> 5;
    uint32_t n_g16 = n_row_groups >> 4;
    uint32_t chunk_16 = (n_g16 + nt - 1u) / nt;
    uint32_t g0 = (tid * chunk_16) << 4;
    uint32_t g1 = ((tid + 1u) * chunk_16) << 4;
    if (g0 >= n_row_groups) return;
    if (g1 > n_row_groups) g1 = n_row_groups;

    run_q4_gemm_glu_quant_b_range(gj, g0, g1, 4u, tid);
    if (tid == 0u) hvx_glu_pad_dst_tail_batch(n_row_groups, gj->batch, gj->dst_dtype, gj->dst_t_off);
}

static __attribute__((always_inline)) inline void udma_kick_q4_slot(
    udma_desc_slot_t *bank, uint8_t *slot,
    const uint8_t *qs_all, const uint16_t *sc_all,
    uint32_t r_off, uint32_t take,
    uint32_t q_stride, uint32_t n_col_groups, uint32_t sc_row_bytes,
    uint32_t ctrl_flags
) {
    udma_desc_1d_t *dq = &bank[0].d1;
    udma_desc_1d_t *ds = &bank[1].d1;
    udma_build_1d(dq, ds,   qs_all + (size_t)r_off * q_stride,     slot + 0u,          take * q_stride,     ctrl_flags);
    udma_build_1d(ds, NULL, sc_all + (size_t)r_off * n_col_groups, slot + 96u * 1024u, take * sc_row_bytes, ctrl_flags);
    udma_desc_publish(dq);
    udma_desc_publish(ds);
    udma_start(dq);
}

// Hardware User DMA double-buffered batched Q4_G32 fused gate+up+GeGLU/SwiGLU+FWHT+quant (B=2..4)!
// Alternates full 128 KB VTCM slots between gate (slot 0) and up (slot 1) with 2-desc chains in DDR!
__attribute__((noinline))
static void run_q4_gemm_glu_quant_b_udma_slice(uint32_t tid) {
    const gemv_glu_job_t *gj = &g_ctx.glu_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = gj->rows;
    uint32_t cols = gj->cols;
    uint32_t batch = gj->batch;
    uint32_t n_row_groups = rows >> 5;
    uint32_t n_g16 = n_row_groups >> 4;
    uint32_t chunk_16 = (n_g16 + nt - 1u) / nt;
    uint32_t g0 = (tid * chunk_16) << 4;
    uint32_t g1 = ((tid + 1u) * chunk_16) << 4;
    if (g0 >= n_row_groups) return;
    if (g1 > n_row_groups) g1 = n_row_groups;

    uint32_t unit_g = 4u;
    uint32_t unit_rows = unit_g << 5; // 128 rows
    uint32_t q_stride = cols >> 1;
    uint32_t n_col_groups = cols >> 5;
    uint32_t sc_row_bytes = n_col_groups << 1;

    uint32_t sub_rows = UDMA_DEFAULT_TILE_CAP; // cap at 64 rows (divides 128)
    if (sub_rows > unit_rows) sub_rows = unit_rows;
    while (sub_rows >= 2u) {
        if (sub_rows * q_stride <= 96u * 1024u && sub_rows * sc_row_bytes <= 31u * 1024u) {
            break;
        }
        sub_rows >>= 1;
    }

    if (__atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) != 0u
        || g_ctx.vtcm_bytes < UDMA_VTCM_MIN_BYTES
        || (cols & 255u) != 0u
        || sub_rows < 2u) {
        __atomic_fetch_or(&g_ctx.glu_job.udma_flags, UDMA_STAT_FLAG_FALLBACK, __ATOMIC_RELAXED);
        run_q4_gemm_glu_quant_b_range(gj, g0, g1, unit_g, tid);
        goto done_pad_q4;
    }

    {
        uint32_t rem_hvx = (cols >> 8) & 7u;
        uint32_t rem_u64 = rem_hvx << 1;
        uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
        HVX_Vector v_zero = Q6_V_vzero();
        HVX_Vector v_tail_mask = v_zero;
        if (rem_hvx > 0u) {
            *(HVX_Vector *)sc_pad64 = v_zero;
            for (uint32_t k = 0; k < rem_u64; k++) sc_pad64[k] = ~0ULL;
            v_tail_mask = *(const HVX_Vector *)sc_pad64;
        }

        uint8_t *slot_gate = g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES;
        uint8_t *slot_up   = slot_gate + UDMA_SLOT_BYTES;
        udma_desc_slot_t *bank_gate = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 0u;
        udma_desc_slot_t *bank_up   = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 4u;

        uint32_t ctrl_flags = udma_mode_ctrl_flags(gj->udma_mode);
        uint32_t dm_st = 0u;
        uint32_t sw_flags = UDMA_STAT_FLAG_USED;

        float *g_blk = g_glu_b_tmp[tid][0];
        float *u_blk = g_glu_b_tmp[tid][1];

        uint32_t r0 = g0 << 5;
        uint32_t r1 = g1 << 5;
        uint32_t r_cur = r0;
        uint32_t take_cur = (r1 - r_cur) < sub_rows ? (r1 - r_cur) : sub_rows;

        udma_kick_q4_slot(
            bank_gate, slot_gate, gj->gate_qs, gj->gate_sc,
            r_cur, take_cur, q_stride, n_col_groups, sc_row_bytes, ctrl_flags
        );

        while (r_cur < r1) {
            uint32_t dm_raw = 0u;
            int rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
            dm_st |= dm_raw;
            if (rc != UDMA_OK) {
                sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
                __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
                run_q4_gemm_glu_quant_b_range(gj, (r_cur & ~(unit_rows - 1u)) >> 5, g1, unit_g, tid);
                break;
            }
            udma_kick_q4_slot(
                bank_up, slot_up, gj->up_qs, gj->up_sc,
                r_cur, take_cur, q_stride, n_col_groups, sc_row_bytes, ctrl_flags
            );
            uint32_t acc_off = r_cur & (unit_rows - 1u);
            run_q4_gemm_batch_range_core(
                slot_gate + 0u, (const uint16_t *)(slot_gate + 96u * 1024u),
                g_blk + acc_off, unit_rows, 0u, take_cur, take_cur,
                cols, batch, v_tail_mask, sc_pad64, tid, 0u
            );

            dm_raw = 0u;
            rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
            dm_st |= dm_raw;
            if (rc != UDMA_OK) {
                sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
                __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
                run_q4_gemm_glu_quant_b_range(gj, (r_cur & ~(unit_rows - 1u)) >> 5, g1, unit_g, tid);
                break;
            }
            uint32_t r_next = r_cur + take_cur;
            uint32_t take_next = 0u;
            if (r_next < r1) {
                take_next = (r1 - r_next) < sub_rows ? (r1 - r_next) : sub_rows;
                udma_kick_q4_slot(
                    bank_gate, slot_gate, gj->gate_qs, gj->gate_sc,
                    r_next, take_next, q_stride, n_col_groups, sc_row_bytes, ctrl_flags
                );
            }
            run_q4_gemm_batch_range_core(
                slot_up + 0u, (const uint16_t *)(slot_up + 96u * 1024u),
                u_blk + acc_off, unit_rows, 0u, take_cur, take_cur,
                cols, batch, v_tail_mask, sc_pad64, tid, 0u
            );
            if (acc_off + take_cur == unit_rows) {
                hvx_glu_fwht_quant_store_block_batch(
                    g_blk, u_blk, unit_rows, batch, (r_cur + take_cur - unit_rows) >> 5, unit_g,
                    gj->is_silu, gj->dst_dtype, gj->dst_had_log2, gj->dst_t_off
                );
            }
            r_cur = r_next;
            take_cur = take_next;
        }

        __atomic_fetch_or(&g_ctx.glu_job.udma_status, dm_st, __ATOMIC_RELAXED);
        __atomic_fetch_or(&g_ctx.glu_job.udma_flags, sw_flags, __ATOMIC_RELAXED);
    }

done_pad_q4:
    if (tid == 0u) hvx_glu_pad_dst_tail_batch(n_row_groups, batch, gj->dst_dtype, gj->dst_t_off);
}

// Shared l2fetch batched Q3_G32 fused gate+up+GLU+FWHT+quant over row-groups [g_start..g_end).
__attribute__((noinline))
static void run_q3_gemm_glu_quant_b_range(
    const q3_gemv_glu_job_t *gj, uint32_t g_start, uint32_t g_end, uint32_t unit_g, uint32_t tid
) {
    if (g_start >= g_end) return;
    uint32_t rows = gj->rows;
    uint32_t cols = gj->cols;
    uint32_t batch = gj->batch;
    uint32_t lo2_stride = cols >> 2;
    uint32_t hi1_stride = cols >> 3;
    uint32_t n_col_groups = cols >> 5;
    uint32_t sc_row_bytes = n_col_groups << 1;
    uint32_t rem = (cols >> 9) & 3u;
    uint64_t *pad64 = (uint64_t *)g_ctx.thr_out_v[tid];

    uint32_t r_safe_limit = rows;
    if (rem > 0u) {
        uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
        r_safe_limit = (rows > tail_safe) ? (rows - tail_safe) : 0u;
    }

    float *g_blk = g_glu_b_tmp[tid][0];
    float *u_blk = g_glu_b_tmp[tid][1];
    uint32_t blk_rows = unit_g << 5;

    {
        uint32_t r_first = g_start << 5;
        l2fetch_1d(gj->gate_lo2 + (size_t)r_first * lo2_stride,   blk_rows * lo2_stride);
        l2fetch_1d(gj->gate_hi1 + (size_t)r_first * hi1_stride,   blk_rows * hi1_stride);
        l2fetch_1d(gj->gate_sc  + (size_t)r_first * n_col_groups, blk_rows * sc_row_bytes);
    }

    for (uint32_t g = g_start; g < g_end; g += unit_g) {
        uint32_t r_base = g << 5;
        uint32_t r_fast_local = (r_base + blk_rows <= r_safe_limit)
            ? blk_rows
            : ((r_safe_limit > r_base) ? (r_safe_limit - r_base) : 0u);
        size_t lo_off = (size_t)r_base * lo2_stride;
        size_t hi_off = (size_t)r_base * hi1_stride;
        size_t sc_off = (size_t)r_base * n_col_groups;

        l2fetch_1d(gj->up_lo2 + lo_off, blk_rows * lo2_stride);
        l2fetch_1d(gj->up_hi1 + hi_off, blk_rows * hi1_stride);
        l2fetch_1d(gj->up_sc  + sc_off, blk_rows * sc_row_bytes);
        run_q3_gemm_batch_range_core(
            gj->gate_lo2 + lo_off, gj->gate_hi1 + hi_off, gj->gate_sc + sc_off,
            g_blk, blk_rows, 0u, blk_rows, r_fast_local, cols, batch, pad64, 0u
        );

        if (g + unit_g < g_end) {
            uint32_t r_next = (g + unit_g) << 5;
            l2fetch_1d(gj->gate_lo2 + (size_t)r_next * lo2_stride,   blk_rows * lo2_stride);
            l2fetch_1d(gj->gate_hi1 + (size_t)r_next * hi1_stride,   blk_rows * hi1_stride);
            l2fetch_1d(gj->gate_sc  + (size_t)r_next * n_col_groups, blk_rows * sc_row_bytes);
        }
        run_q3_gemm_batch_range_core(
            gj->up_lo2 + lo_off, gj->up_hi1 + hi_off, gj->up_sc + sc_off,
            u_blk, blk_rows, 0u, blk_rows, r_fast_local, cols, batch, pad64, 0u
        );

        hvx_glu_fwht_quant_store_block_batch(
            g_blk, u_blk, blk_rows, batch, g, unit_g,
            gj->is_silu, gj->dst_dtype, gj->dst_had_log2, gj->dst_t_off
        );
    }
}

__attribute__((noinline))
static void run_q3_gemm_glu_quant_b_slice(uint32_t tid) {
    const q3_gemv_glu_job_t *gj = &g_ctx.q3_glu_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t n_row_groups = gj->rows >> 5;
    uint32_t n_g16 = n_row_groups >> 4;
    uint32_t chunk_16 = (n_g16 + nt - 1u) / nt;
    uint32_t g0 = (tid * chunk_16) << 4;
    uint32_t g1 = ((tid + 1u) * chunk_16) << 4;
    if (g0 >= n_row_groups) return;
    if (g1 > n_row_groups) g1 = n_row_groups;

    run_q3_gemm_glu_quant_b_range(gj, g0, g1, 4u, tid);
    if (tid == 0u) hvx_glu_pad_dst_tail_batch(n_row_groups, gj->batch, gj->dst_dtype, gj->dst_t_off);
}

// Hardware User DMA double-buffered batched Q3_G32 fused gate+up+GeGLU/SwiGLU+FWHT+quant (B=2..4)!
// Alternates full 128 KB VTCM slots between gate (slot 0) and up (slot 1) with 3-desc chains in DDR!
__attribute__((noinline))
static void run_q3_gemm_glu_quant_b_udma_slice(uint32_t tid) {
    const q3_gemv_glu_job_t *gj = &g_ctx.q3_glu_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = gj->rows;
    uint32_t cols = gj->cols;
    uint32_t batch = gj->batch;
    uint32_t n_row_groups = rows >> 5;
    uint32_t n_g16 = n_row_groups >> 4;
    uint32_t chunk_16 = (n_g16 + nt - 1u) / nt;
    uint32_t g0 = (tid * chunk_16) << 4;
    uint32_t g1 = ((tid + 1u) * chunk_16) << 4;
    if (g0 >= n_row_groups) return;
    if (g1 > n_row_groups) g1 = n_row_groups;

    uint32_t unit_g = 4u;
    uint32_t unit_rows = unit_g << 5; // 128 rows
    uint32_t lo2_stride   = cols >> 2;
    uint32_t hi1_stride   = cols >> 3;
    uint32_t n_col_groups = cols >> 5;
    uint32_t sc_row_bytes = n_col_groups << 1;

    uint32_t sub_rows = UDMA_DEFAULT_TILE_CAP; // cap at 64 rows (divides 128, even!)
    if (sub_rows > unit_rows) sub_rows = unit_rows;
    while (sub_rows >= 2u) {
        if (sub_rows * lo2_stride <= 64u * 1024u
            && sub_rows * hi1_stride <= 32u * 1024u
            && sub_rows * sc_row_bytes <= 31u * 1024u) {
            break;
        }
        sub_rows >>= 1;
    }

    if (__atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) != 0u
        || g_ctx.vtcm_bytes < UDMA_VTCM_MIN_BYTES
        || (cols & 511u) != 0u
        || sub_rows < 2u) {
        __atomic_fetch_or(&g_ctx.q3_glu_job.udma_flags, UDMA_STAT_FLAG_FALLBACK, __ATOMIC_RELAXED);
        run_q3_gemm_glu_quant_b_range(gj, g0, g1, unit_g, tid);
        goto done_pad_q3;
    }

    {
        uint64_t *pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
        uint8_t *slot_gate = g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES;
        uint8_t *slot_up   = slot_gate + UDMA_SLOT_BYTES;
        udma_desc_slot_t *bank_gate = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 0u;
        udma_desc_slot_t *bank_up   = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 4u;

        uint32_t ctrl_flags = udma_mode_ctrl_flags(gj->udma_mode);
        uint32_t dm_st = 0u;
        uint32_t sw_flags = UDMA_STAT_FLAG_USED;

        float *g_blk = g_glu_b_tmp[tid][0];
        float *u_blk = g_glu_b_tmp[tid][1];

        uint32_t r0 = g0 << 5;
        uint32_t r1 = g1 << 5;
        uint32_t r_cur = r0;
        uint32_t take_cur = (r1 - r_cur) < sub_rows ? (r1 - r_cur) : sub_rows;

        udma_kick_q3_slot(
            bank_gate, slot_gate, gj->gate_lo2, gj->gate_hi1, gj->gate_sc,
            r_cur, take_cur, lo2_stride, hi1_stride, n_col_groups, sc_row_bytes, ctrl_flags
        );

        while (r_cur < r1) {
            uint32_t dm_raw = 0u;
            int rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
            dm_st |= dm_raw;
            if (rc != UDMA_OK) {
                sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
                __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
                run_q3_gemm_glu_quant_b_range(gj, (r_cur & ~(unit_rows - 1u)) >> 5, g1, unit_g, tid);
                break;
            }
            udma_kick_q3_slot(
                bank_up, slot_up, gj->up_lo2, gj->up_hi1, gj->up_sc,
                r_cur, take_cur, lo2_stride, hi1_stride, n_col_groups, sc_row_bytes, ctrl_flags
            );
            uint32_t acc_off = r_cur & (unit_rows - 1u);
            run_q3_gemm_batch_range_core(
                slot_gate + 0u, slot_gate + 64u * 1024u, (const uint16_t *)(slot_gate + 96u * 1024u),
                g_blk + acc_off, unit_rows, 0u, take_cur, take_cur,
                cols, batch, pad64, 0u
            );

            dm_raw = 0u;
            rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
            dm_st |= dm_raw;
            if (rc != UDMA_OK) {
                sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
                __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
                run_q3_gemm_glu_quant_b_range(gj, (r_cur & ~(unit_rows - 1u)) >> 5, g1, unit_g, tid);
                break;
            }
            uint32_t r_next = r_cur + take_cur;
            uint32_t take_next = 0u;
            if (r_next < r1) {
                take_next = (r1 - r_next) < sub_rows ? (r1 - r_next) : sub_rows;
                udma_kick_q3_slot(
                    bank_gate, slot_gate, gj->gate_lo2, gj->gate_hi1, gj->gate_sc,
                    r_next, take_next, lo2_stride, hi1_stride, n_col_groups, sc_row_bytes, ctrl_flags
                );
            }
            run_q3_gemm_batch_range_core(
                slot_up + 0u, slot_up + 64u * 1024u, (const uint16_t *)(slot_up + 96u * 1024u),
                u_blk + acc_off, unit_rows, 0u, take_cur, take_cur,
                cols, batch, pad64, 0u
            );
            if (acc_off + take_cur == unit_rows) {
                hvx_glu_fwht_quant_store_block_batch(
                    g_blk, u_blk, unit_rows, batch, (r_cur + take_cur - unit_rows) >> 5, unit_g,
                    gj->is_silu, gj->dst_dtype, gj->dst_had_log2, gj->dst_t_off
                );
            }
            r_cur = r_next;
            take_cur = take_next;
        }

        __atomic_fetch_or(&g_ctx.q3_glu_job.udma_status, dm_st, __ATOMIC_RELAXED);
        __atomic_fetch_or(&g_ctx.q3_glu_job.udma_flags, sw_flags, __ATOMIC_RELAXED);
    }

done_pad_q3:
    if (tid == 0u) hvx_glu_pad_dst_tail_batch(n_row_groups, batch, gj->dst_dtype, gj->dst_t_off);
}

// Store GLU+FWHT+quant block for striped fused GLU jobs:
// - dst_b1_plain != 0: B=1 plain down_proj (writes directly to g_ctx.x_q3 or g_ctx.x_lo/x_hi; disjoint from xb_*_st_vtcm)
// - dst_striped != 0 && dst_dtype == Q4: writes directly to xb_lohi_st_vtcm via hvx_store_group32_lohi_striped (race-free)
// - otherwise: delegates to hvx_glu_fwht_quant_store_block_batch (writes plain xb_lohi_vtcm / xb_q3_vtcm)
__attribute__((noinline))
static void hvx_glu_fwht_quant_store_block_batch_st(
    const float * __restrict g_blk,
    const float * __restrict u_blk,
    uint32_t blk_stride,
    uint32_t batch,
    uint32_t g,
    uint32_t ng,
    uint32_t is_silu,
    uint32_t dst_dtype,
    uint32_t dst_had_log2,
    uint32_t dst_t_off,
    uint32_t dst_b1_plain,
    uint32_t n_row_groups
) {
    for (uint32_t t = 0u; t < batch; t++) {
        const float *gt = g_blk + (size_t)t * blk_stride;
        const float *ut = u_blk + (size_t)t * blk_stride;
        HVX_Vector v[4];
        for (uint32_t k = 0u; k < ng; k++) {
            HVX_Vector vg = *(const HVX_Vector *)(gt + (k << 5));
            HVX_Vector vu = *(const HVX_Vector *)(ut + (k << 5));
            v[k] = is_silu
                ? Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_silu_fast(vg), vu))
                : Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_gelu_tanh(vg), vu));
        }
        if (ng == 4u) {
            hvx_fwht_apply4(&v[0], &v[1], &v[2], &v[3], dst_had_log2);
        } else if (ng == 2u && dst_had_log2 == 6u) {
            hvx_fwht64_pair(&v[0], &v[1]);
        }

        if (dst_b1_plain) {
            if (dst_dtype == MAT_DTYPE_Q3_G32) {
                for (uint32_t k = 0u; k < ng; k++) {
                    uint32_t gk = g + k;
                    uint32_t off = gk << 3;
                    HVX_Vector vb = hvx_quant_group32_q3_vec(v[k], &g_ctx.x_q3_sc_hf[gk], &g_ctx.x_q3_sum_x7[gk]);
                    hvx_store_group32_q3(
                        vb,
                        (uint32_t *)(g_ctx.x_q3[0] + off),
                        (uint32_t *)(g_ctx.x_q3[1] + off),
                        (uint32_t *)(g_ctx.x_q3[2] + off),
                        (uint32_t *)(g_ctx.x_q3[3] + off)
                    );
                }
            } else {
                for (uint32_t k = 0u; k < ng; k++) {
                    uint32_t gk = g + k;
                    uint32_t off = gk << 4;
                    HVX_Vector vb = hvx_quant_group32_vec(v[k], &g_ctx.x_sc_hf[gk], &g_ctx.x_sc_f32[gk], &g_ctx.x_sum_x8[gk]);
                    hvx_store_group32_lohi(vb, (uint32_t *)(g_ctx.x_lo + off), (uint32_t *)(g_ctx.x_hi + off));
                }
            }
        } else {
            uint32_t td = dst_t_off + t;
            HVX_Vector *vout_tok = (HVX_Vector *)(g_ctx.xb_lohi_st_vtcm + (size_t)td * XB_LOHI_STRIDE_BYTES);
            for (uint32_t k = 0u; k < ng; k++) {
                uint32_t gk = g + k;
                HVX_Vector vb = hvx_quant_group32_vec(v[k], &g_xb_sc[td][gk], NULL, &g_xb_sum[td][gk]);
                hvx_store_group32_lohi_striped(vb, vout_tok, gk, n_row_groups);
            }
        }
    }
}

static __attribute__((always_inline)) inline void hvx_glu_fwht_quant_store_block_batch_ex(
    const float * __restrict g_blk,
    const float * __restrict u_blk,
    uint32_t blk_stride,
    uint32_t batch,
    uint32_t g,
    uint32_t ng,
    uint32_t is_silu,
    uint32_t dst_dtype,
    uint32_t dst_had_log2,
    uint32_t dst_t_off,
    uint32_t dst_striped,
    uint32_t dst_b1_plain,
    uint32_t n_row_groups
) {
    if (!dst_b1_plain && !(dst_striped && dst_dtype == MAT_DTYPE_Q4_G32)) {
        hvx_glu_fwht_quant_store_block_batch(
            g_blk, u_blk, blk_stride, batch, g, ng, is_silu, dst_dtype, dst_had_log2, dst_t_off
        );
    } else {
        hvx_glu_fwht_quant_store_block_batch_st(
            g_blk, u_blk, blk_stride, batch, g, ng, is_silu, dst_dtype, dst_had_log2, dst_t_off,
            dst_b1_plain, n_row_groups
        );
    }
}

static inline void hvx_glu_pad_dst_tail_batch_ex(
    uint32_t n_row_groups, uint32_t batch, uint32_t dst_dtype, uint32_t dst_t_off, uint32_t dst_b1_plain
) {
    if (!dst_b1_plain) {
        hvx_glu_pad_dst_tail_batch(n_row_groups, batch, dst_dtype, dst_t_off);
        return;
    }
    uint32_t pad_end = (n_row_groups + 63u) & ~63u;
    if (dst_dtype == MAT_DTYPE_Q3_G32) {
        for (uint32_t pg = n_row_groups; pg < pad_end; pg++) {
            g_ctx.x_q3_sc_hf[pg] = 0;
            g_ctx.x_q3_sum_x7[pg] = 0;
        }
    } else {
        for (uint32_t pg = n_row_groups; pg < pad_end; pg++) {
            g_ctx.x_sc_f32[pg] = 0.0f;
            g_ctx.x_sc_hf[pg] = 0;
            g_ctx.x_sum_x8[pg] = 0;
        }
    }
}

// Post-barrier commit of fused GLU+quant output for striped GLU jobs.
static void hvx_glu_commit_dst_batch_ex(
    uint32_t n_row_groups, uint32_t batch, uint32_t dst_dtype, uint32_t dst_t_off, uint32_t dst_striped, uint32_t dst_b1_plain
) {
    if (dst_b1_plain) return;
    if (!dst_striped) {
        hvx_glu_commit_dst_batch(n_row_groups, batch, dst_dtype, dst_t_off);
        return;
    }
    uint32_t cols_out = n_row_groups << 5;
    uint32_t pad_end = (n_row_groups + 63u) & ~63u;
    if (dst_dtype == MAT_DTYPE_Q3_G32) {
        for (uint32_t t = 0u; t < batch; t++) {
            uint32_t td = dst_t_off + t;
            const uint8_t *src = (const uint8_t *)(g_ctx.xb_q3_vtcm    + (size_t)td * XB_Q3_STRIDE_BYTES);
            uint8_t *dst       = (uint8_t *)(g_ctx.xb_q3_st_vtcm + (size_t)t  * XB_Q3_STRIDE_BYTES);
            q3st_transpose_token_from_q3(src, dst, cols_out);
            if (dst_t_off != 0u) {
                __builtin_memcpy(g_xb_q3_sc[t],     g_xb_q3_sc[td],     (size_t)pad_end * sizeof(uint16_t));
                __builtin_memcpy(g_xb_q3_sum_x7[t], g_xb_q3_sum_x7[td], (size_t)pad_end * sizeof(int32_t));
            }
        }
    } else if (dst_t_off != 0u) {
        // Already stored in word-striped Q4 layout inside xb_lohi_st_vtcm[dst_t_off..]; copy to [0..batch).
        uint32_t n_vecs = ((n_row_groups + 7u) >> 3) << 1;
        for (uint32_t t = 0u; t < batch; t++) {
            uint32_t td = dst_t_off + t;
            const HVX_Vector *src = (const HVX_Vector *)(g_ctx.xb_lohi_st_vtcm + (size_t)td * XB_LOHI_STRIDE_BYTES);
            HVX_Vector *dst       = (HVX_Vector *)(g_ctx.xb_lohi_st_vtcm + (size_t)t  * XB_LOHI_STRIDE_BYTES);
            for (uint32_t v = 0u; v < n_vecs; v++) dst[v] = src[v];
            __builtin_memcpy(g_xb_sc[t],  g_xb_sc[td],  (size_t)pad_end * sizeof(uint16_t));
            __builtin_memcpy(g_xb_sum[t], g_xb_sum[td], (size_t)pad_end * sizeof(int32_t));
        }
    }
}

// Striped Q4_G32 fused gate+up+GLU+FWHT+quant (l2fetch fallback, B=1..4)
__attribute__((noinline))
static void run_q4_stripe_gemm_glu_quant_b_range(
    const gemv_glu_job_t *gj, uint32_t g_start, uint32_t g_end, uint32_t unit_g, uint32_t tid
) {
    if (tid >= 4u || g_start >= g_end) return;
    uint32_t cols = gj->cols;
    uint32_t batch = gj->batch;
    uint32_t n_row_groups = gj->rows >> 5;
    uint32_t q_stride = cols >> 1;
    uint32_t n_col_groups = cols >> 5;
    uint32_t sc_row_bytes = n_col_groups << 1;

    float *g_blk = g_glu_b_tmp[tid][0];
    float *u_blk = g_glu_b_tmp[tid][1];
    uint32_t blk_rows = unit_g << 5;

    {
        uint32_t r_first = g_start << 5;
        l2fetch_1d(gj->gate_qs + (size_t)r_first * q_stride,     blk_rows * q_stride);
        l2fetch_1d(gj->gate_sc + (size_t)r_first * n_col_groups, blk_rows * sc_row_bytes);
    }

    for (uint32_t g = g_start; g < g_end; g += unit_g) {
        uint32_t r_base = g << 5;
        size_t q_off = (size_t)r_base * q_stride;
        size_t s_off = (size_t)r_base * n_col_groups;

        l2fetch_1d(gj->up_qs + q_off, blk_rows * q_stride);
        l2fetch_1d(gj->up_sc + s_off, blk_rows * sc_row_bytes);
        run_q4_stripe_gemm_batch_range_core(
            gj->gate_qs + q_off, gj->gate_sc + s_off,
            (const uint8_t *)g_ctx.xb_lohi_st_vtcm, XB_LOHI_STRIDE_BYTES,
            g_xb_sc, g_xb_sum, g_blk, blk_rows, 0u, blk_rows, cols, batch, &g_q4st_scratch[tid]
        );

        if (g + unit_g < g_end) {
            uint32_t r_next = (g + unit_g) << 5;
            l2fetch_1d(gj->gate_qs + (size_t)r_next * q_stride,     blk_rows * q_stride);
            l2fetch_1d(gj->gate_sc + (size_t)r_next * n_col_groups, blk_rows * sc_row_bytes);
        }
        run_q4_stripe_gemm_batch_range_core(
            gj->up_qs + q_off, gj->up_sc + s_off,
            (const uint8_t *)g_ctx.xb_lohi_st_vtcm, XB_LOHI_STRIDE_BYTES,
            g_xb_sc, g_xb_sum, u_blk, blk_rows, 0u, blk_rows, cols, batch, &g_q4st_scratch[tid]
        );

        hvx_glu_fwht_quant_store_block_batch_ex(
            g_blk, u_blk, blk_rows, batch, g, unit_g,
            gj->is_silu, gj->dst_dtype, gj->dst_had_log2, gj->dst_t_off,
            gj->dst_striped, gj->dst_b1_plain, n_row_groups
        );
    }
}

__attribute__((noinline))
static void run_q4_stripe_gemm_glu_quant_b_slice(uint32_t tid) {
    const gemv_glu_job_t *gj = &g_ctx.glu_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t n_row_groups = gj->rows >> 5;
    uint32_t n_g4 = n_row_groups >> 2;
    uint32_t chunk_4 = (n_g4 + nt - 1u) / nt;
    uint32_t g0 = (tid * chunk_4) << 2;
    uint32_t g1 = ((tid + 1u) * chunk_4) << 2;
    if (tid >= 4u || g0 >= n_row_groups) return;
    if (g1 > n_row_groups) g1 = n_row_groups;

    run_q4_stripe_gemm_glu_quant_b_range(gj, g0, g1, 4u, tid);
    if (tid == 0u) hvx_glu_pad_dst_tail_batch_ex(n_row_groups, gj->batch, gj->dst_dtype, gj->dst_t_off, gj->dst_b1_plain);
}

// Striped Q4_G32 fused gate+up+GLU+FWHT+quant with double-buffered UDMA (B=1..4)
__attribute__((noinline))
static void run_q4_stripe_gemm_glu_quant_b_udma_slice(uint32_t tid) {
    const gemv_glu_job_t *gj = &g_ctx.glu_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = gj->rows;
    uint32_t cols = gj->cols;
    uint32_t batch = gj->batch;
    uint32_t n_row_groups = rows >> 5;
    uint32_t n_g4 = n_row_groups >> 2;
    uint32_t chunk_4 = (n_g4 + nt - 1u) / nt;
    uint32_t g0 = (tid * chunk_4) << 2;
    uint32_t g1 = ((tid + 1u) * chunk_4) << 2;
    if (tid >= 4u || g0 >= n_row_groups) return;
    if (g1 > n_row_groups) g1 = n_row_groups;

    uint32_t unit_g = 4u;
    uint32_t unit_rows = unit_g << 5; // 128 rows
    uint32_t q_stride = cols >> 1;
    uint32_t n_col_groups = cols >> 5;
    uint32_t sc_row_bytes = n_col_groups << 1;

    uint32_t sub_rows = UDMA_DEFAULT_TILE_CAP;
    if (sub_rows > unit_rows) sub_rows = unit_rows;
    while (sub_rows >= 2u) {
        if (sub_rows * q_stride <= 96u * 1024u && sub_rows * sc_row_bytes <= 31u * 1024u) break;
        sub_rows >>= 1;
    }

    if (__atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) != 0u
        || g_ctx.vtcm_bytes < UDMA_VTCM_MIN_BYTES
        || (cols & 255u) != 0u
        || sub_rows < 2u) {
        __atomic_fetch_or(&g_ctx.glu_job.udma_flags, UDMA_STAT_FLAG_FALLBACK, __ATOMIC_RELAXED);
        run_q4_stripe_gemm_glu_quant_b_range(gj, g0, g1, unit_g, tid);
        goto done_pad_q4st;
    }

    {
        uint8_t *slot_gate = g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES;
        uint8_t *slot_up   = slot_gate + UDMA_SLOT_BYTES;
        udma_desc_slot_t *bank_gate = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 0u;
        udma_desc_slot_t *bank_up   = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 4u;

        uint32_t ctrl_flags = udma_mode_ctrl_flags(gj->udma_mode);
        uint32_t dm_st = 0u;
        uint32_t sw_flags = UDMA_STAT_FLAG_USED;
        uint32_t fast_b1_2048 = (batch == 1u && cols == 2048u) ? 1u : 0u;

        float *g_blk = g_glu_b_tmp[tid][0];
        float *u_blk = g_glu_b_tmp[tid][1];

        uint32_t r0 = g0 << 5;
        uint32_t r1 = g1 << 5;
        uint32_t r_cur = r0;
        uint32_t take_cur = (r1 - r_cur) < sub_rows ? (r1 - r_cur) : sub_rows;

        udma_kick_q4_slot(
            bank_gate, slot_gate, gj->gate_qs, gj->gate_sc,
            r_cur, take_cur, q_stride, n_col_groups, sc_row_bytes, ctrl_flags
        );
        if (fast_b1_2048) {
            q4st_build_act1(&g_q4st_scratch[tid].act.a1, (const uint8_t *)g_ctx.xb_lohi_st_vtcm, XB_LOHI_STRIDE_BYTES, g_xb_sc, g_xb_sum, 0u, 0u);
        }

        while (r_cur < r1) {
            uint32_t dm_raw = 0u;
            int rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
            dm_st |= dm_raw;
            if (rc != UDMA_OK) {
                sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
                __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
                run_q4_stripe_gemm_glu_quant_b_range(gj, (r_cur & ~(unit_rows - 1u)) >> 5, g1, unit_g, tid);
                break;
            }
            udma_kick_q4_slot(
                bank_up, slot_up, gj->up_qs, gj->up_sc,
                r_cur, take_cur, q_stride, n_col_groups, sc_row_bytes, ctrl_flags
            );
            uint32_t acc_off = r_cur & (unit_rows - 1u);
            if (fast_b1_2048 && (take_cur & 31u) == 0u) {
                q4st_2048_4x1_blk32(
                    (const HVX_Vector *)slot_gate, (const HVX_Vector *)(slot_gate + 96u * 1024u),
                    &g_q4st_scratch[tid], g_blk + acc_off, take_cur >> 5
                );
            } else {
                run_q4_stripe_gemm_batch_range_core(
                    slot_gate + 0u, (const uint16_t *)(slot_gate + 96u * 1024u),
                    (const uint8_t *)g_ctx.xb_lohi_st_vtcm, XB_LOHI_STRIDE_BYTES,
                    g_xb_sc, g_xb_sum, g_blk + acc_off, unit_rows, 0u, take_cur, cols, batch, &g_q4st_scratch[tid]
                );
            }

            dm_raw = 0u;
            rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
            dm_st |= dm_raw;
            if (rc != UDMA_OK) {
                sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
                __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
                run_q4_stripe_gemm_glu_quant_b_range(gj, (r_cur & ~(unit_rows - 1u)) >> 5, g1, unit_g, tid);
                break;
            }
            uint32_t r_next = r_cur + take_cur;
            uint32_t take_next = 0u;
            if (r_next < r1) {
                take_next = (r1 - r_next) < sub_rows ? (r1 - r_next) : sub_rows;
                udma_kick_q4_slot(
                    bank_gate, slot_gate, gj->gate_qs, gj->gate_sc,
                    r_next, take_next, q_stride, n_col_groups, sc_row_bytes, ctrl_flags
                );
            }
            if (fast_b1_2048 && (take_cur & 31u) == 0u) {
                q4st_2048_4x1_blk32(
                    (const HVX_Vector *)slot_up, (const HVX_Vector *)(slot_up + 96u * 1024u),
                    &g_q4st_scratch[tid], u_blk + acc_off, take_cur >> 5
                );
            } else {
                run_q4_stripe_gemm_batch_range_core(
                    slot_up + 0u, (const uint16_t *)(slot_up + 96u * 1024u),
                    (const uint8_t *)g_ctx.xb_lohi_st_vtcm, XB_LOHI_STRIDE_BYTES,
                    g_xb_sc, g_xb_sum, u_blk + acc_off, unit_rows, 0u, take_cur, cols, batch, &g_q4st_scratch[tid]
                );
            }
            if (acc_off + take_cur == unit_rows) {
                hvx_glu_fwht_quant_store_block_batch_ex(
                    g_blk, u_blk, unit_rows, batch, (r_cur + take_cur - unit_rows) >> 5, unit_g,
                    gj->is_silu, gj->dst_dtype, gj->dst_had_log2, gj->dst_t_off,
                    gj->dst_striped, gj->dst_b1_plain, n_row_groups
                );
            }
            r_cur = r_next;
            take_cur = take_next;
        }

        __atomic_fetch_or(&g_ctx.glu_job.udma_status, dm_st, __ATOMIC_RELAXED);
        __atomic_fetch_or(&g_ctx.glu_job.udma_flags, sw_flags, __ATOMIC_RELAXED);
    }

done_pad_q4st:
    if (tid == 0u) hvx_glu_pad_dst_tail_batch_ex(n_row_groups, batch, gj->dst_dtype, gj->dst_t_off, gj->dst_b1_plain);
}

// Striped Q3_G32 fused gate+up+GLU+FWHT+quant (l2fetch fallback, B=1..4)
__attribute__((noinline))
static void run_q3_stripe_gemm_glu_quant_b_range(
    const q3_gemv_glu_job_t *gj, uint32_t g_start, uint32_t g_end, uint32_t unit_g, uint32_t tid
) {
    if (tid >= 4u || g_start >= g_end) return;
    uint32_t cols = gj->cols;
    uint32_t batch = gj->batch;
    uint32_t n_row_groups = gj->rows >> 5;
    uint32_t lo2_stride = cols >> 2;
    uint32_t hi1_stride = cols >> 3;
    uint32_t n_col_groups = cols >> 5;
    uint32_t sc_row_bytes = n_col_groups << 1;

    float *g_blk = g_glu_b_tmp[tid][0];
    float *u_blk = g_glu_b_tmp[tid][1];
    uint32_t blk_rows = unit_g << 5;

    {
        uint32_t r_first = g_start << 5;
        l2fetch_1d(gj->gate_lo2 + (size_t)r_first * lo2_stride,   blk_rows * lo2_stride);
        l2fetch_1d(gj->gate_hi1 + (size_t)r_first * hi1_stride,   blk_rows * hi1_stride);
        l2fetch_1d(gj->gate_sc  + (size_t)r_first * n_col_groups, blk_rows * sc_row_bytes);
    }

    for (uint32_t g = g_start; g < g_end; g += unit_g) {
        uint32_t r_base = g << 5;
        size_t lo_off = (size_t)r_base * lo2_stride;
        size_t hi_off = (size_t)r_base * hi1_stride;
        size_t sc_off = (size_t)r_base * n_col_groups;

        l2fetch_1d(gj->up_lo2 + lo_off, blk_rows * lo2_stride);
        l2fetch_1d(gj->up_hi1 + hi_off, blk_rows * hi1_stride);
        l2fetch_1d(gj->up_sc  + sc_off, blk_rows * sc_row_bytes);
        run_q3_stripe_gemm_batch_range_core(
            gj->gate_lo2 + lo_off, gj->gate_hi1 + hi_off, gj->gate_sc + sc_off,
            (const uint8_t *)g_ctx.xb_q3_st_vtcm, XB_Q3_STRIDE_BYTES,
            g_xb_q3_sc, g_xb_q3_sum_x7, &g_q3st_scratch[tid],
            g_blk, blk_rows, 0u, blk_rows, cols, batch
        );

        if (g + unit_g < g_end) {
            uint32_t r_next = (g + unit_g) << 5;
            l2fetch_1d(gj->gate_lo2 + (size_t)r_next * lo2_stride,   blk_rows * lo2_stride);
            l2fetch_1d(gj->gate_hi1 + (size_t)r_next * hi1_stride,   blk_rows * hi1_stride);
            l2fetch_1d(gj->gate_sc  + (size_t)r_next * n_col_groups, blk_rows * sc_row_bytes);
        }
        run_q3_stripe_gemm_batch_range_core(
            gj->up_lo2 + lo_off, gj->up_hi1 + hi_off, gj->up_sc + sc_off,
            (const uint8_t *)g_ctx.xb_q3_st_vtcm, XB_Q3_STRIDE_BYTES,
            g_xb_q3_sc, g_xb_q3_sum_x7, &g_q3st_scratch[tid],
            u_blk, blk_rows, 0u, blk_rows, cols, batch
        );

        hvx_glu_fwht_quant_store_block_batch_ex(
            g_blk, u_blk, blk_rows, batch, g, unit_g,
            gj->is_silu, gj->dst_dtype, gj->dst_had_log2, gj->dst_t_off,
            gj->dst_striped, gj->dst_b1_plain, n_row_groups
        );
    }
}

__attribute__((noinline))
static void run_q3_stripe_gemm_glu_quant_b_slice(uint32_t tid) {
    const q3_gemv_glu_job_t *gj = &g_ctx.q3_glu_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t n_row_groups = gj->rows >> 5;
    uint32_t n_g4 = n_row_groups >> 2;
    uint32_t chunk_4 = (n_g4 + nt - 1u) / nt;
    uint32_t g0 = (tid * chunk_4) << 2;
    uint32_t g1 = ((tid + 1u) * chunk_4) << 2;
    if (tid >= 4u || g0 >= n_row_groups) return;
    if (g1 > n_row_groups) g1 = n_row_groups;

    run_q3_stripe_gemm_glu_quant_b_range(gj, g0, g1, 4u, tid);
    if (tid == 0u) hvx_glu_pad_dst_tail_batch_ex(n_row_groups, gj->batch, gj->dst_dtype, gj->dst_t_off, gj->dst_b1_plain);
}

// Striped Q3_G32 fused gate+up+GLU+FWHT+quant with double-buffered UDMA (B=1..4)
__attribute__((noinline))
static void run_q3_stripe_gemm_glu_quant_b_udma_slice(uint32_t tid) {
    const q3_gemv_glu_job_t *gj = &g_ctx.q3_glu_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = gj->rows;
    uint32_t cols = gj->cols;
    uint32_t batch = gj->batch;
    uint32_t n_row_groups = rows >> 5;
    uint32_t n_g4 = n_row_groups >> 2;
    uint32_t chunk_4 = (n_g4 + nt - 1u) / nt;
    uint32_t g0 = (tid * chunk_4) << 2;
    uint32_t g1 = ((tid + 1u) * chunk_4) << 2;
    if (tid >= 4u || g0 >= n_row_groups) return;
    if (g1 > n_row_groups) g1 = n_row_groups;

    uint32_t unit_g = 4u;
    uint32_t unit_rows = unit_g << 5; // 128 rows
    uint32_t lo2_stride   = cols >> 2;
    uint32_t hi1_stride   = cols >> 3;
    uint32_t n_col_groups = cols >> 5;
    uint32_t sc_row_bytes = n_col_groups << 1;

    uint32_t sub_rows = UDMA_DEFAULT_TILE_CAP;
    if (sub_rows > unit_rows) sub_rows = unit_rows;
    while (sub_rows >= 2u) {
        if (sub_rows * lo2_stride <= 64u * 1024u
            && sub_rows * hi1_stride <= 32u * 1024u
            && sub_rows * sc_row_bytes <= 31u * 1024u) {
            break;
        }
        sub_rows >>= 1;
    }

    if (__atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) != 0u
        || g_ctx.vtcm_bytes < UDMA_VTCM_MIN_BYTES
        || (cols & 511u) != 0u
        || sub_rows < 2u) {
        __atomic_fetch_or(&g_ctx.q3_glu_job.udma_flags, UDMA_STAT_FLAG_FALLBACK, __ATOMIC_RELAXED);
        run_q3_stripe_gemm_glu_quant_b_range(gj, g0, g1, unit_g, tid);
        goto done_pad_q3st;
    }

    {
        uint8_t *slot_gate = g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES;
        uint8_t *slot_up   = slot_gate + UDMA_SLOT_BYTES;
        udma_desc_slot_t *bank_gate = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 0u;
        udma_desc_slot_t *bank_up   = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 4u;

        uint32_t ctrl_flags = udma_mode_ctrl_flags(gj->udma_mode);
        uint32_t dm_st = 0u;
        uint32_t sw_flags = UDMA_STAT_FLAG_USED;

        float *g_blk = g_glu_b_tmp[tid][0];
        float *u_blk = g_glu_b_tmp[tid][1];

        uint32_t r0 = g0 << 5;
        uint32_t r1 = g1 << 5;
        uint32_t r_cur = r0;
        uint32_t take_cur = (r1 - r_cur) < sub_rows ? (r1 - r_cur) : sub_rows;

        udma_kick_q3_slot(
            bank_gate, slot_gate, gj->gate_lo2, gj->gate_hi1, gj->gate_sc,
            r_cur, take_cur, lo2_stride, hi1_stride, n_col_groups, sc_row_bytes, ctrl_flags
        );

        while (r_cur < r1) {
            uint32_t dm_raw = 0u;
            int rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
            dm_st |= dm_raw;
            if (rc != UDMA_OK) {
                sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
                __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
                run_q3_stripe_gemm_glu_quant_b_range(gj, (r_cur & ~(unit_rows - 1u)) >> 5, g1, unit_g, tid);
                break;
            }
            udma_kick_q3_slot(
                bank_up, slot_up, gj->up_lo2, gj->up_hi1, gj->up_sc,
                r_cur, take_cur, lo2_stride, hi1_stride, n_col_groups, sc_row_bytes, ctrl_flags
            );
            uint32_t acc_off = r_cur & (unit_rows - 1u);
            run_q3_stripe_gemm_batch_range_core(
                slot_gate + 0u, slot_gate + 64u * 1024u, (const uint16_t *)(slot_gate + 96u * 1024u),
                (const uint8_t *)g_ctx.xb_q3_st_vtcm, XB_Q3_STRIDE_BYTES,
                g_xb_q3_sc, g_xb_q3_sum_x7, &g_q3st_scratch[tid],
                g_blk + acc_off, unit_rows, 0u, take_cur, cols, batch
            );

            dm_raw = 0u;
            rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
            dm_st |= dm_raw;
            if (rc != UDMA_OK) {
                sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
                __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
                run_q3_stripe_gemm_glu_quant_b_range(gj, (r_cur & ~(unit_rows - 1u)) >> 5, g1, unit_g, tid);
                break;
            }
            uint32_t r_next = r_cur + take_cur;
            uint32_t take_next = 0u;
            if (r_next < r1) {
                take_next = (r1 - r_next) < sub_rows ? (r1 - r_next) : sub_rows;
                udma_kick_q3_slot(
                    bank_gate, slot_gate, gj->gate_lo2, gj->gate_hi1, gj->gate_sc,
                    r_next, take_next, lo2_stride, hi1_stride, n_col_groups, sc_row_bytes, ctrl_flags
                );
            }
            run_q3_stripe_gemm_batch_range_core(
                slot_up + 0u, slot_up + 64u * 1024u, (const uint16_t *)(slot_up + 96u * 1024u),
                (const uint8_t *)g_ctx.xb_q3_st_vtcm, XB_Q3_STRIDE_BYTES,
                g_xb_q3_sc, g_xb_q3_sum_x7, &g_q3st_scratch[tid],
                u_blk + acc_off, unit_rows, 0u, take_cur, cols, batch
            );
            if (acc_off + take_cur == unit_rows) {
                hvx_glu_fwht_quant_store_block_batch_ex(
                    g_blk, u_blk, unit_rows, batch, (r_cur + take_cur - unit_rows) >> 5, unit_g,
                    gj->is_silu, gj->dst_dtype, gj->dst_had_log2, gj->dst_t_off,
                    gj->dst_striped, gj->dst_b1_plain, n_row_groups
                );
            }
            r_cur = r_next;
            take_cur = take_next;
        }

        __atomic_fetch_or(&g_ctx.q3_glu_job.udma_status, dm_st, __ATOMIC_RELAXED);
        __atomic_fetch_or(&g_ctx.q3_glu_job.udma_flags, sw_flags, __ATOMIC_RELAXED);
    }

done_pad_q3st:
    if (tid == 0u) hvx_glu_pad_dst_tail_batch_ex(n_row_groups, batch, gj->dst_dtype, gj->dst_t_off, gj->dst_b1_plain);
}

// 4-HVX Pure-HVX `.aegon` Q2_G64 (2.25 bpw) MoE Experts (sequential gate->up->down,
// 2-row interleaved, cross-handoff l2fetch, pure-HVX SiLU + FWHT + Q2_G64 quantize).
__attribute__((noinline))
static void run_q2g64_experts_slice(uint32_t tid) {
    const q2k_experts_job_t *ej = &g_ctx.q2k_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t top_k = ej->top_k;
    uint32_t hs = ej->hs;
    uint32_t inter = ej->inter;

    uint32_t g_q_stride = hs >> 2;
    uint32_t g_n_groups = hs >> 6;
    uint32_t g_sc_row_bytes = g_n_groups << 1;
    uint32_t g_n_hvx = hs >> 9;
    uint32_t g_rem = g_n_hvx & 3u;
    uint32_t g_sc_off = ((inter * g_q_stride) + 127u) & ~127u;

    uint32_t d_q_stride = inter >> 2;
    uint32_t d_n_groups = inter >> 6;
    uint32_t d_sc_row_bytes = d_n_groups << 1;
    uint32_t d_n_hvx = inter >> 9;
    uint32_t d_rem = d_n_hvx & 3u;
    uint32_t d_sc_off = ((hs * d_q_stride) + 127u) & ~127u;

    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_zero = Q6_V_vzero();
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    HVX_Vector v_g_mask = hvx_make_tail_mask_q2g64(g_rem);
    HVX_Vector v_d_mask = hvx_make_tail_mask_q2g64(d_rem);

    uint32_t g_tail_safe = (256u + g_sc_row_bytes - 1u) / g_sc_row_bytes;
    uint32_t g_r1_fast = (inter > g_tail_safe) ? (inter - g_tail_safe) : 0u;
    uint32_t d_tail_safe = (256u + d_sc_row_bytes - 1u) / d_sc_row_bytes;
    uint32_t d_r1_fast = (hs > d_tail_safe) ? (hs - d_tail_safe) : 0u;

    const HVX_Vector *gx0 = (const HVX_Vector *)g_ctx.x_q2g64[0];
    const HVX_Vector *gx1 = (const HVX_Vector *)g_ctx.x_q2g64[1];
    const HVX_Vector *gx2 = (const HVX_Vector *)g_ctx.x_q2g64[2];
    const HVX_Vector *gx3 = (const HVX_Vector *)g_ctx.x_q2g64[3];
    const HVX_Vector *g_xsc = (const HVX_Vector *)g_ctx.x_q2g64_sc_hf;
    const HVX_Vector *g_xse = (const HVX_Vector *)g_ctx.x_q2g64_sum_even_x3;
    const HVX_Vector *g_xso = (const HVX_Vector *)g_ctx.x_q2g64_sum_odd_x3;

    float *gate_buf = g_q4_thr_gate[tid];
    float *up_buf   = g_q4_thr_up[tid];
    int8_t in_q0[256] __attribute__((aligned(128)));
    int8_t in_q1[256] __attribute__((aligned(128)));
    int8_t in_q2[256] __attribute__((aligned(128)));
    int8_t in_q3[256] __attribute__((aligned(128)));
    uint16_t in_sc[64] __attribute__((aligned(128)));
    int32_t in_sum_e[32] __attribute__((aligned(128)));
    int32_t in_sum_o[32] __attribute__((aligned(128)));

    for (uint32_t k = tid; k < top_k; k += nt) {
        const uint8_t *base = (const uint8_t *)(uintptr_t)ej->exp_dsp_va[k];
        uint32_t slot = (uint32_t)ej->exp_slot[k];
        float *exp_dst = ej->exp_out_base + (size_t)slot * hs;
        ej->exp_w_base[slot] = ej->top_w[k];
        const uint8_t *gate_qs = base;
        const uint8_t *gate_sc_b = base + g_sc_off;
        const uint16_t *gate_sc = (const uint16_t *)gate_sc_b;
        const uint8_t *up_qs = base + ej->gate_bytes;
        const uint8_t *up_sc_b = up_qs + g_sc_off;
        const uint16_t *up_sc = (const uint16_t *)up_sc_b;
        const uint8_t *down_qs = up_qs + ej->up_bytes;
        const uint8_t *down_sc_b = down_qs + d_sc_off;
        const uint16_t *down_sc = (const uint16_t *)down_sc_b;

        // Phase 1: Sequential gate[0..inter]
        uint32_t g_warm = inter < 16u ? inter : 16u;
        l2fetch_1d(gate_qs, g_warm * g_q_stride);
        l2fetch_1d(gate_sc_b, g_warm * g_sc_row_bytes);
        uint32_t r = 0u;
        for (; r + 1u < g_r1_fast; r += 2u) {
            if ((r & 15u) == 0u) {
                if (r + 16u < inter) {
                    uint32_t pf = (inter - (r + 16u)) < 16u ? (inter - (r + 16u)) : 16u;
                    l2fetch_1d(gate_qs + (size_t)(r + 16u) * g_q_stride, pf * g_q_stride);
                    l2fetch_1d(gate_sc_b + (size_t)(r + 16u) * g_sc_row_bytes, pf * g_sc_row_bytes);
                } else {
                    l2fetch_1d(up_qs, g_warm * g_q_stride);
                    l2fetch_1d(up_sc_b, g_warm * g_sc_row_bytes);
                }
            }
            HVX_Vector a0 = hvx_q2g64_dot_row_mod16(
                (const HVX_Vector *)(gate_qs + (size_t)(r + 0u) * g_q_stride),
                gate_sc_b, (size_t)(r + 0u) * g_sc_row_bytes,
                g_n_hvx, gx0, gx1, gx2, gx3, g_xsc, g_xse, g_xso, v_03, v_zero, v_g_mask
            );
            HVX_Vector a1 = hvx_q2g64_dot_row_mod16(
                (const HVX_Vector *)(gate_qs + (size_t)(r + 1u) * g_q_stride),
                gate_sc_b, (size_t)(r + 1u) * g_sc_row_bytes,
                g_n_hvx, gx0, gx1, gx2, gx3, g_xsc, g_xse, g_xso, v_03, v_zero, v_g_mask
            );
            hvx_reduce2_qf32_store(a0, a1, &gate_buf[r + 0u], &gate_buf[r + 1u]);
        }
        for (; r < inter; r++) {
            gate_buf[r] = hvx_q2g64_dot_row_safe_raw(
                (const HVX_Vector *)(gate_qs + (size_t)r * g_q_stride),
                gate_sc + (size_t)r * g_n_groups,
                hs, gx0, gx1, gx2, gx3, g_xsc, g_xse, g_xso, sc_pad64
            );
        }

        // Phase 2: Sequential up[0..inter]
        uint32_t d_warm = hs < 32u ? hs : 32u;
        r = 0u;
        for (; r + 1u < g_r1_fast; r += 2u) {
            if ((r & 15u) == 0u) {
                if (r + 16u < inter) {
                    uint32_t pf = (inter - (r + 16u)) < 16u ? (inter - (r + 16u)) : 16u;
                    l2fetch_1d(up_qs + (size_t)(r + 16u) * g_q_stride, pf * g_q_stride);
                    l2fetch_1d(up_sc_b + (size_t)(r + 16u) * g_sc_row_bytes, pf * g_sc_row_bytes);
                } else {
                    l2fetch_1d(down_qs, d_warm * d_q_stride);
                    l2fetch_1d(down_sc_b, d_warm * d_sc_row_bytes);
                }
            }
            HVX_Vector a0 = hvx_q2g64_dot_row_mod16(
                (const HVX_Vector *)(up_qs + (size_t)(r + 0u) * g_q_stride),
                up_sc_b, (size_t)(r + 0u) * g_sc_row_bytes,
                g_n_hvx, gx0, gx1, gx2, gx3, g_xsc, g_xse, g_xso, v_03, v_zero, v_g_mask
            );
            HVX_Vector a1 = hvx_q2g64_dot_row_mod16(
                (const HVX_Vector *)(up_qs + (size_t)(r + 1u) * g_q_stride),
                up_sc_b, (size_t)(r + 1u) * g_sc_row_bytes,
                g_n_hvx, gx0, gx1, gx2, gx3, g_xsc, g_xse, g_xso, v_03, v_zero, v_g_mask
            );
            hvx_reduce2_qf32_store(a0, a1, &up_buf[r + 0u], &up_buf[r + 1u]);
        }
        for (; r < inter; r++) {
            up_buf[r] = hvx_q2g64_dot_row_safe_raw(
                (const HVX_Vector *)(up_qs + (size_t)r * g_q_stride),
                up_sc + (size_t)r * g_n_groups,
                hs, gx0, gx1, gx2, gx3, g_xsc, g_xse, g_xso, sc_pad64
            );
        }

        // Phase 3: Fused SwiGLU + optional FWHT + Q2_G64 quantize
        hvx_quantize_act_q2g64_range(
            gate_buf, up_buf, 1u, ej->exps_had_log2, 0u, d_n_hvx,
            (HVX_Vector *)in_q0, (HVX_Vector *)in_q1, (HVX_Vector *)in_q2, (HVX_Vector *)in_q3,
            in_sc, in_sum_e, in_sum_o
        );
        hvx_quantize_act_q2g64_pad_tail(inter, in_sc, in_sum_e, in_sum_o);
        const HVX_Vector *dx0 = (const HVX_Vector *)in_q0;
        const HVX_Vector *dx1 = (const HVX_Vector *)in_q1;
        const HVX_Vector *dx2 = (const HVX_Vector *)in_q2;
        const HVX_Vector *dx3 = (const HVX_Vector *)in_q3;
        const HVX_Vector *d_xsc = (const HVX_Vector *)in_sc;
        const HVX_Vector *d_xse = (const HVX_Vector *)in_sum_e;
        const HVX_Vector *d_xso = (const HVX_Vector *)in_sum_o;

        // Phase 4: 2-row interleaved down[0..hs]
        r = 0u;
        for (; r + 1u < d_r1_fast; r += 2u) {
            if ((r & 31u) == 0u && r + 32u < hs) {
                uint32_t pf = (hs - (r + 32u)) < 32u ? (hs - (r + 32u)) : 32u;
                l2fetch_1d(down_qs + (size_t)(r + 32u) * d_q_stride, pf * d_q_stride);
                l2fetch_1d(down_sc_b + (size_t)(r + 32u) * d_sc_row_bytes, pf * d_sc_row_bytes);
            }
            HVX_Vector a0 = hvx_q2g64_dot_row_mod16(
                (const HVX_Vector *)(down_qs + (size_t)(r + 0u) * d_q_stride),
                down_sc_b, (size_t)(r + 0u) * d_sc_row_bytes,
                d_n_hvx, dx0, dx1, dx2, dx3, d_xsc, d_xse, d_xso, v_03, v_zero, v_d_mask
            );
            HVX_Vector a1 = hvx_q2g64_dot_row_mod16(
                (const HVX_Vector *)(down_qs + (size_t)(r + 1u) * d_q_stride),
                down_sc_b, (size_t)(r + 1u) * d_sc_row_bytes,
                d_n_hvx, dx0, dx1, dx2, dx3, d_xsc, d_xse, d_xso, v_03, v_zero, v_d_mask
            );
            hvx_reduce2_qf32_store(a0, a1, &exp_dst[r + 0u], &exp_dst[r + 1u]);
        }
        if (r < d_r1_fast) {
            HVX_Vector a0 = hvx_q2g64_dot_row_mod16(
                (const HVX_Vector *)(down_qs + (size_t)r * d_q_stride),
                down_sc_b, (size_t)r * d_sc_row_bytes,
                d_n_hvx, dx0, dx1, dx2, dx3, d_xsc, d_xse, d_xso, v_03, v_zero, v_d_mask
            );
            exp_dst[r] = hvx_reduce_qf32_scalar(a0);
            r++;
        }
        for (; r < hs; r++) {
            exp_dst[r] = hvx_q2g64_dot_row_safe_raw(
                (const HVX_Vector *)(down_qs + (size_t)r * d_q_stride),
                down_sc + (size_t)r * d_n_groups,
                inter, dx0, dx1, dx2, dx3, d_xsc, d_xse, d_xso, sc_pad64
            );
        }
    }
}

#include "q2_experts_hvx.inc"
#include "q3_experts_hvx.inc"
#include "q34_experts_hvx.inc"

// Canonical cache-invariant & batch-invariant MoE reduction + HC stream injection.
// Used identically by Method 9, Method 15, and Method 16!
static __attribute__((always_inline)) inline void hvx_qwen4_moe_reduce_and_inject(
    const float * __restrict shexp_out,
    const float * __restrict exp_out_base,
    const float * __restrict exp_w,
    uint32_t total_top_k,
    const float * __restrict ffn_inj,
    float * __restrict h_streams,
    uint32_t hs, uint32_t hc
) {
    uint32_t hs_v = hs >> 5;
    const HVX_Vector *sh_v = (const HVX_Vector *)shexp_out;
    HVX_Vector vw[16];
    for (uint32_t k = 0; k < total_top_k; k++) vw[k] = hvx_splat_f32(exp_w[k]);
    HVX_Vector vinj[4];
    for (uint32_t s = 0; s < hc; s++) vinj[s] = hvx_splat_f32(ffn_inj[s]);
    for (uint32_t v = 0; v < hs_v; v++) {
        HVX_Vector acc = sh_v[v];
        for (uint32_t k = 0; k < total_top_k; k++) {
            const HVX_Vector *ev = (const HVX_Vector *)(exp_out_base + (size_t)k * hs);
            acc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(ev[v], vw[k]), acc));
        }
        for (uint32_t s = 0; s < hc; s++) {
            HVX_Vector *hv = (HVX_Vector *)(h_streams + (size_t)s * hs);
            hv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(acc, vinj[s]), hv[v]));
        }
    }
}

// 1-dispatch 4-HVX work-stealing batched MoE expert runner (Q2_G32 & Q2_G64)!
// Shares weight loads & unpacks across up to 4 tokens per expert, runs SwiGLU+quant in parallel
// across all 4 HVX threads, and writes directly to canonical [tok][tok_k] output slots.
// Scratch layout inside g_l2_scratch (768 KB, unused during op_code == 1):
//   [  0 KB ..  64 KB): thr_gate[4][4][1024] f32
//   [ 64 KB .. 128 KB): thr_up[4][4][1024]   f32
//   [128 KB .. 192 KB): thr_dn_q[4][4][2048] bytes (down quantized views: 4*256B q + 128B sc + 256B sum)
#define Q4P_MOE_Q2G_TOK_STRIDE 2432u
#define Q4P_MOE_Q3G_TOK_STRIDE 2688u
#define Q4P_MOE_DN_SLOT_STRIDE 2048u

__attribute__((noinline))
static void run_q2g_experts_batch_slice(uint32_t tid) {
    q2g_experts_batch_job_t *jb = &g_ctx.q2g_batch_job;
    uint32_t n_groups = jb->n_groups;
    uint32_t batch = jb->batch;
    uint32_t top_k = jb->top_k;
    uint32_t hs = jb->hs;
    uint32_t inter = jb->inter;
    uint32_t is_g64 = jb->is_g64;
    uint32_t g_q_stride = hs >> 2;
    uint32_t g_sc_off = ((inter * g_q_stride) + 127u) & ~127u;
    uint32_t d_q_stride = inter >> 2;
    uint32_t d_sc_off = ((hs * d_q_stride) + 127u) & ~127u;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];

    float *thr_gate = (float *)(g_l2_scratch + (size_t)tid * (4u * 1024u * 4u));
    float *thr_up   = (float *)(g_l2_scratch + 64u * 1024u + (size_t)tid * (4u * 1024u * 4u));
    uint8_t *thr_dn = g_l2_scratch + 128u * 1024u + (size_t)tid * (4u * Q4P_MOE_DN_SLOT_STRIDE);

    for (;;) {
        uint32_t g = __atomic_fetch_add(&jb->next_group, 1u, __ATOMIC_RELAXED);
        if (g >= n_groups) break;
        const qwen4_exp_group_t *grp = &jb->groups[g];
        uint32_t m_tot = grp->n_toks;
        if (m_tot == 0u || m_tot > batch) continue;

        const uint8_t *base = (const uint8_t *)(uintptr_t)grp->exp_dsp_va;
        const uint8_t *gate_qs = base;
        const uint16_t *gate_sc = (const uint16_t *)(base + g_sc_off);
        const uint8_t *up_qs = base + jb->gate_bytes;
        const uint16_t *up_sc = (const uint16_t *)(up_qs + g_sc_off);
        const uint8_t *down_qs = up_qs + jb->up_bytes;
        const uint16_t *down_sc = (const uint16_t *)(down_qs + d_sc_off);

        for (uint32_t j0 = 0u; j0 < m_tot; j0 += 4u) {
            uint32_t mc = (m_tot - j0) < 4u ? (m_tot - j0) : 4u;
            float *g_out[4], *u_out[4], *d_out[4];
            for (uint32_t c = 0; c < mc; c++) {
                g_out[c] = thr_gate + (size_t)c * 1024u;
                u_out[c] = thr_up + (size_t)c * 1024u;
                uint32_t tok = (uint32_t)grp->tok_idx[j0 + c];
                uint32_t tk  = (uint32_t)grp->tok_k[j0 + c];
                d_out[c] = jb->exp_out_b + ((size_t)tok * top_k + tk) * hs;
                jb->exp_w_b[(size_t)tok * 16u + tk] = grp->tok_w[j0 + c];
            }

            if (!is_g64) {
                q2g32_act_view_t g_views[4];
                for (uint32_t c = 0; c < mc; c++) {
                    const uint8_t *slot = jb->q2g_table + (size_t)grp->tok_idx[j0 + c] * Q4P_MOE_Q2G_TOK_STRIDE;
                    g_views[c].x0   = (const HVX_Vector *)(slot +    0u);
                    g_views[c].x1   = (const HVX_Vector *)(slot +  512u);
                    g_views[c].x2   = (const HVX_Vector *)(slot + 1024u);
                    g_views[c].x3   = (const HVX_Vector *)(slot + 1536u);
                    g_views[c].xsc  = (const HVX_Vector *)(slot + 2048u);
                    g_views[c].xsum = (const HVX_Vector *)(slot + 2176u);
                }
                hvx_q2g32_moe_rows_m(gate_qs, gate_sc, inter, hs, 0u, inter, g_views, mc, g_out, sc_pad64, 1u);
                hvx_q2g32_moe_rows_m(up_qs, up_sc, inter, hs, 0u, inter, g_views, mc, u_out, sc_pad64, 1u);

                q2g32_act_view_t d_views[4];
                uint32_t inter_v = inter >> 5;
                for (uint32_t c = 0; c < mc; c++) {
                    HVX_Vector *gv = (HVX_Vector *)g_out[c];
                    const HVX_Vector *uv = (const HVX_Vector *)u_out[c];
                    for (uint32_t v = 0; v < inter_v; v++) {
                        gv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_silu_fast(gv[v]), uv[v]));
                    }
                    uint8_t *ds = thr_dn + (size_t)c * Q4P_MOE_DN_SLOT_STRIDE;
                    quantize_act_q2g32_had(
                        g_out[c], inter, jb->exps_had_log2,
                        (int8_t *)(ds +    0u), (int8_t *)(ds +  256u),
                        (int8_t *)(ds +  512u), (int8_t *)(ds +  768u),
                        (uint16_t *)(ds + 1024u), (int32_t *)(ds + 1152u)
                    );
                    d_views[c].x0   = (const HVX_Vector *)(ds +    0u);
                    d_views[c].x1   = (const HVX_Vector *)(ds +  256u);
                    d_views[c].x2   = (const HVX_Vector *)(ds +  512u);
                    d_views[c].x3   = (const HVX_Vector *)(ds +  768u);
                    d_views[c].xsc  = (const HVX_Vector *)(ds + 1024u);
                    d_views[c].xsum = (const HVX_Vector *)(ds + 1152u);
                }
                hvx_q2g32_moe_rows_m(down_qs, down_sc, hs, inter, 0u, hs, d_views, mc, d_out, sc_pad64, 1u);
            } else {
                q2g64_act_view_t g_views[4];
                for (uint32_t c = 0; c < mc; c++) {
                    const uint8_t *slot = jb->q2g_table + (size_t)grp->tok_idx[j0 + c] * Q4P_MOE_Q2G_TOK_STRIDE;
                    g_views[c].x0  = (const HVX_Vector *)(slot +    0u);
                    g_views[c].x1  = (const HVX_Vector *)(slot +  512u);
                    g_views[c].x2  = (const HVX_Vector *)(slot + 1024u);
                    g_views[c].x3  = (const HVX_Vector *)(slot + 1536u);
                    g_views[c].xsc = (const HVX_Vector *)(slot + 2048u);
                    g_views[c].xse = (const HVX_Vector *)(slot + 2176u);
                    g_views[c].xso = (const HVX_Vector *)(slot + 2304u);
                }
                hvx_q2g64_moe_rows_m(gate_qs, gate_sc, inter, hs, 0u, inter, g_views, mc, g_out, sc_pad64, 1u);
                hvx_q2g64_moe_rows_m(up_qs, up_sc, inter, hs, 0u, inter, g_views, mc, u_out, sc_pad64, 1u);

                q2g64_act_view_t d_views[4];
                for (uint32_t c = 0; c < mc; c++) {
                    uint8_t *ds = thr_dn + (size_t)c * Q4P_MOE_DN_SLOT_STRIDE;
                    hvx_quantize_act_q2g64_range(
                        g_out[c], u_out[c], 1u, jb->exps_had_log2, 0u, inter >> 9,
                        (HVX_Vector *)(ds +   0u), (HVX_Vector *)(ds + 256u),
                        (HVX_Vector *)(ds + 512u), (HVX_Vector *)(ds + 768u),
                        (uint16_t *)(ds + 1024u), (int32_t *)(ds + 1152u), (int32_t *)(ds + 1280u)
                    );
                    hvx_quantize_act_q2g64_pad_tail(inter, (uint16_t *)(ds + 1024u), (int32_t *)(ds + 1152u), (int32_t *)(ds + 1280u));
                    d_views[c].x0  = (const HVX_Vector *)(ds +    0u);
                    d_views[c].x1  = (const HVX_Vector *)(ds +  256u);
                    d_views[c].x2  = (const HVX_Vector *)(ds +  512u);
                    d_views[c].x3  = (const HVX_Vector *)(ds +  768u);
                    d_views[c].xsc = (const HVX_Vector *)(ds + 1024u);
                    d_views[c].xse = (const HVX_Vector *)(ds + 1152u);
                    d_views[c].xso = (const HVX_Vector *)(ds + 1280u);
                }
                hvx_q2g64_moe_rows_m(down_qs, down_sc, hs, inter, 0u, hs, d_views, mc, d_out, sc_pad64, 1u);
            }
        }
    }
}

// 1-dispatch 4-HVX work-stealing batched MoE expert runner (homogeneous Q3_G32).
__attribute__((noinline))
static void run_q3g32_experts_batch_slice(uint32_t tid) {
    q2g_experts_batch_job_t *jb = &g_ctx.q2g_batch_job;
    uint32_t n_groups = jb->n_groups;
    uint32_t batch = jb->batch;
    uint32_t top_k = jb->top_k;
    uint32_t hs = jb->hs;
    uint32_t inter = jb->inter;
    uint32_t g_hi1_off, g_sc_off, g_bytes, d_hi1_off, d_sc_off, d_bytes;
    aegon_q3g32_mat_layout(inter, hs, &g_hi1_off, &g_sc_off, &g_bytes);
    aegon_q3g32_mat_layout(hs, inter, &d_hi1_off, &d_sc_off, &d_bytes);
    (void)d_bytes;
    uint32_t gate_bytes = jb->gate_bytes ? jb->gate_bytes : g_bytes;
    uint32_t up_bytes   = jb->up_bytes   ? jb->up_bytes   : g_bytes;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];

    float *thr_gate = (float *)(g_l2_scratch + (size_t)tid * (4u * 1024u * 4u));
    float *thr_up   = (float *)(g_l2_scratch + 64u * 1024u + (size_t)tid * (4u * 1024u * 4u));
    uint8_t *thr_dn = g_l2_scratch + 128u * 1024u + (size_t)tid * (4u * Q4P_MOE_DN_SLOT_STRIDE);

    for (;;) {
        uint32_t g = __atomic_fetch_add(&jb->next_group, 1u, __ATOMIC_RELAXED);
        if (g >= n_groups) break;
        const qwen4_exp_group_t *grp = &jb->groups[g];
        uint32_t m_tot = AEGON_GRP_NTOKS(grp->n_toks);
        if (m_tot == 0u || m_tot > batch) continue;

        const uint8_t *base = (const uint8_t *)(uintptr_t)grp->exp_dsp_va;
        const uint8_t *gate_lo2 = base;
        const uint8_t *gate_hi1 = base + g_hi1_off;
        const uint16_t *gate_sc = (const uint16_t *)(base + g_sc_off);
        const uint8_t *up_lo2   = base + gate_bytes;
        const uint8_t *up_hi1   = up_lo2 + g_hi1_off;
        const uint16_t *up_sc   = (const uint16_t *)(up_lo2 + g_sc_off);
        const uint8_t *down_lo2 = up_lo2 + up_bytes;
        const uint8_t *down_hi1 = down_lo2 + d_hi1_off;
        const uint16_t *down_sc = (const uint16_t *)(down_lo2 + d_sc_off);

        for (uint32_t j0 = 0u; j0 < m_tot; j0 += 4u) {
            uint32_t mc = (m_tot - j0) < 4u ? (m_tot - j0) : 4u;
            float *g_out[4], *u_out[4], *d_out[4];
            q2g32_act_view_t g_views[4];
            for (uint32_t c = 0; c < mc; c++) {
                g_out[c] = thr_gate + (size_t)c * 1024u;
                u_out[c] = thr_up + (size_t)c * 1024u;
                uint32_t tok = (uint32_t)grp->tok_idx[j0 + c];
                uint32_t tk  = (uint32_t)grp->tok_k[j0 + c];
                d_out[c] = jb->exp_out_b + ((size_t)tok * top_k + tk) * hs;
                jb->exp_w_b[(size_t)tok * 16u + tk] = grp->tok_w[j0 + c];
                const uint8_t *slot = jb->q2g_table + (size_t)tok * Q4P_MOE_Q2G_TOK_STRIDE;
                g_views[c].x0   = (const HVX_Vector *)(slot +    0u);
                g_views[c].x1   = (const HVX_Vector *)(slot +  512u);
                g_views[c].x2   = (const HVX_Vector *)(slot + 1024u);
                g_views[c].x3   = (const HVX_Vector *)(slot + 1536u);
                g_views[c].xsc  = (const HVX_Vector *)(slot + 2048u);
                g_views[c].xsum = (const HVX_Vector *)(slot + 2176u);
            }
            hvx_q3g32_moe_rows_m(gate_lo2, gate_hi1, gate_sc, inter, hs, 0u, inter, g_views, mc, g_out, sc_pad64, 1u);
            hvx_q3g32_moe_rows_m(up_lo2, up_hi1, up_sc, inter, hs, 0u, inter, g_views, mc, u_out, sc_pad64, 1u);

            q2g32_act_view_t d_views[4];
            for (uint32_t c = 0; c < mc; c++) {
                uint8_t *ds = thr_dn + (size_t)c * Q4P_MOE_DN_SLOT_STRIDE;
                hvx_quantize_act_q3g32_range(
                    g_out[c], u_out[c], 1u, jb->exps_had_log2, 0u, inter >> 9,
                    (HVX_Vector *)(ds +    0u), (HVX_Vector *)(ds +  256u),
                    (HVX_Vector *)(ds +  512u), (HVX_Vector *)(ds +  768u),
                    (uint16_t *)(ds + 1024u), (int32_t *)(ds + 1152u)
                );
                hvx_quantize_act_q3g32_pad_tail(inter, (uint16_t *)(ds + 1024u), (int32_t *)(ds + 1152u));
                d_views[c].x0   = (const HVX_Vector *)(ds +    0u);
                d_views[c].x1   = (const HVX_Vector *)(ds +  256u);
                d_views[c].x2   = (const HVX_Vector *)(ds +  512u);
                d_views[c].x3   = (const HVX_Vector *)(ds +  768u);
                d_views[c].xsc  = (const HVX_Vector *)(ds + 1024u);
                d_views[c].xsum = (const HVX_Vector *)(ds + 1152u);
            }
            hvx_q3g32_moe_rows_m(down_lo2, down_hi1, down_sc, hs, inter, 0u, hs, d_views, mc, d_out, sc_pad64, 1u);
        }
    }
}

// 1-dispatch 4-HVX work-stealing batched MoE expert runner for mixed-dtype groups
// (each group carries 2-bit dtype in `grp->n_toks[31:30]`: 0=Q2_G64, 1=Q2_G32, 2=Q3_G32).
__attribute__((noinline))
static void run_mixed_aegon_experts_batch_slice(uint32_t tid) {
    q2g_experts_batch_job_t *jb = &g_ctx.q2g_batch_job;
    uint32_t n_groups = jb->n_groups;
    uint32_t batch = jb->batch;
    uint32_t top_k = jb->top_k;
    uint32_t hs = jb->hs;
    uint32_t inter = jb->inter;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];

    float *thr_gate = (float *)(g_l2_scratch + (size_t)tid * (4u * 1024u * 4u));
    float *thr_up   = (float *)(g_l2_scratch + 64u * 1024u + (size_t)tid * (4u * 1024u * 4u));
    uint8_t *thr_dn = g_l2_scratch + 128u * 1024u + (size_t)tid * (4u * Q4P_MOE_DN_SLOT_STRIDE);

    for (;;) {
        uint32_t g = __atomic_fetch_add(&jb->next_group, 1u, __ATOMIC_RELAXED);
        if (g >= n_groups) break;
        const qwen4_exp_group_t *grp = &jb->groups[g];
        uint32_t m_tot = AEGON_GRP_NTOKS(grp->n_toks);
        uint32_t dt = AEGON_GRP_DTYPE(grp->n_toks);
        if (m_tot == 0u || m_tot > batch) continue;

        const uint8_t *base = (const uint8_t *)(uintptr_t)grp->exp_dsp_va;

        for (uint32_t j0 = 0u; j0 < m_tot; j0 += 4u) {
            uint32_t mc = (m_tot - j0) < 4u ? (m_tot - j0) : 4u;
            float *g_out[4], *u_out[4], *d_out[4];
            for (uint32_t c = 0; c < mc; c++) {
                g_out[c] = thr_gate + (size_t)c * 1024u;
                u_out[c] = thr_up + (size_t)c * 1024u;
                uint32_t tok = (uint32_t)grp->tok_idx[j0 + c];
                uint32_t tk  = (uint32_t)grp->tok_k[j0 + c];
                d_out[c] = jb->exp_out_b + ((size_t)tok * top_k + tk) * hs;
                jb->exp_w_b[(size_t)tok * 16u + tk] = grp->tok_w[j0 + c];
            }

            if (dt == AEGON_EXP_DTYPE_Q2_G64) {
                uint32_t g_sc_off, g_bytes, d_sc_off, d_bytes;
                aegon_q2g64_mat_layout(inter, hs, &g_sc_off, &g_bytes);
                aegon_q2g64_mat_layout(hs, inter, &d_sc_off, &d_bytes);
                (void)d_bytes;
                const uint8_t *gate_qs = base;
                const uint16_t *gate_sc = (const uint16_t *)(base + g_sc_off);
                const uint8_t *up_qs = base + g_bytes;
                const uint16_t *up_sc = (const uint16_t *)(up_qs + g_sc_off);
                const uint8_t *down_qs = up_qs + g_bytes;
                const uint16_t *down_sc = (const uint16_t *)(down_qs + d_sc_off);

                q2g64_act_view_t g_views[4];
                for (uint32_t c = 0; c < mc; c++) {
                    const uint8_t *slot = jb->q2g_table + (size_t)grp->tok_idx[j0 + c] * Q4P_MOE_Q2G_TOK_STRIDE;
                    g_views[c].x0  = (const HVX_Vector *)(slot +    0u);
                    g_views[c].x1  = (const HVX_Vector *)(slot +  512u);
                    g_views[c].x2  = (const HVX_Vector *)(slot + 1024u);
                    g_views[c].x3  = (const HVX_Vector *)(slot + 1536u);
                    g_views[c].xsc = (const HVX_Vector *)(slot + 2048u);
                    g_views[c].xse = (const HVX_Vector *)(slot + 2176u);
                    g_views[c].xso = (const HVX_Vector *)(slot + 2304u);
                }
                hvx_q2g64_moe_rows_m(gate_qs, gate_sc, inter, hs, 0u, inter, g_views, mc, g_out, sc_pad64, 1u);
                hvx_q2g64_moe_rows_m(up_qs, up_sc, inter, hs, 0u, inter, g_views, mc, u_out, sc_pad64, 1u);

                q2g64_act_view_t d_views[4];
                for (uint32_t c = 0; c < mc; c++) {
                    uint8_t *ds = thr_dn + (size_t)c * Q4P_MOE_DN_SLOT_STRIDE;
                    hvx_quantize_act_q2g64_range(
                        g_out[c], u_out[c], 1u, jb->exps_had_log2, 0u, inter >> 9,
                        (HVX_Vector *)(ds +   0u), (HVX_Vector *)(ds + 256u),
                        (HVX_Vector *)(ds + 512u), (HVX_Vector *)(ds + 768u),
                        (uint16_t *)(ds + 1024u), (int32_t *)(ds + 1152u), (int32_t *)(ds + 1280u)
                    );
                    hvx_quantize_act_q2g64_pad_tail(inter, (uint16_t *)(ds + 1024u), (int32_t *)(ds + 1152u), (int32_t *)(ds + 1280u));
                    d_views[c].x0  = (const HVX_Vector *)(ds +    0u);
                    d_views[c].x1  = (const HVX_Vector *)(ds +  256u);
                    d_views[c].x2  = (const HVX_Vector *)(ds +  512u);
                    d_views[c].x3  = (const HVX_Vector *)(ds +  768u);
                    d_views[c].xsc = (const HVX_Vector *)(ds + 1024u);
                    d_views[c].xse = (const HVX_Vector *)(ds + 1152u);
                    d_views[c].xso = (const HVX_Vector *)(ds + 1280u);
                }
                hvx_q2g64_moe_rows_m(down_qs, down_sc, hs, inter, 0u, hs, d_views, mc, d_out, sc_pad64, 1u);
            } else if (dt == AEGON_EXP_DTYPE_Q2_G32) {
                uint32_t g_sc_off, g_bytes, d_sc_off, d_bytes;
                aegon_q2g32_mat_layout(inter, hs, &g_sc_off, &g_bytes);
                aegon_q2g32_mat_layout(hs, inter, &d_sc_off, &d_bytes);
                (void)d_bytes;
                const uint8_t *gate_qs = base;
                const uint16_t *gate_sc = (const uint16_t *)(base + g_sc_off);
                const uint8_t *up_qs = base + g_bytes;
                const uint16_t *up_sc = (const uint16_t *)(up_qs + g_sc_off);
                const uint8_t *down_qs = up_qs + g_bytes;
                const uint16_t *down_sc = (const uint16_t *)(down_qs + d_sc_off);

                q2g32_act_view_t g_views[4];
                for (uint32_t c = 0; c < mc; c++) {
                    const uint8_t *slot = jb->q3g_table + (size_t)grp->tok_idx[j0 + c] * Q4P_MOE_Q3G_TOK_STRIDE;
                    g_views[c].x0   = (const HVX_Vector *)(slot +    0u);
                    g_views[c].x1   = (const HVX_Vector *)(slot +  512u);
                    g_views[c].x2   = (const HVX_Vector *)(slot + 1024u);
                    g_views[c].x3   = (const HVX_Vector *)(slot + 1536u);
                    g_views[c].xsc  = (const HVX_Vector *)(slot + 2048u);
                    g_views[c].xsum = (const HVX_Vector *)(slot + 2176u);
                }
                hvx_q2g32_moe_rows_m(gate_qs, gate_sc, inter, hs, 0u, inter, g_views, mc, g_out, sc_pad64, 1u);
                hvx_q2g32_moe_rows_m(up_qs, up_sc, inter, hs, 0u, inter, g_views, mc, u_out, sc_pad64, 1u);

                q2g32_act_view_t d_views[4];
                for (uint32_t c = 0; c < mc; c++) {
                    uint8_t *ds = thr_dn + (size_t)c * Q4P_MOE_DN_SLOT_STRIDE;
                    hvx_quantize_act_q2g32_range(
                        g_out[c], u_out[c], 1u, jb->exps_had_log2, 0u, inter >> 9,
                        (HVX_Vector *)(ds +    0u), (HVX_Vector *)(ds +  256u),
                        (HVX_Vector *)(ds +  512u), (HVX_Vector *)(ds +  768u),
                        (uint16_t *)(ds + 1024u), (int32_t *)(ds + 1152u)
                    );
                    hvx_quantize_act_q3g32_pad_tail(inter, (uint16_t *)(ds + 1024u), (int32_t *)(ds + 1152u));
                    d_views[c].x0   = (const HVX_Vector *)(ds +    0u);
                    d_views[c].x1   = (const HVX_Vector *)(ds +  256u);
                    d_views[c].x2   = (const HVX_Vector *)(ds +  512u);
                    d_views[c].x3   = (const HVX_Vector *)(ds +  768u);
                    d_views[c].xsc  = (const HVX_Vector *)(ds + 1024u);
                    d_views[c].xsum = (const HVX_Vector *)(ds + 1152u);
                }
                hvx_q2g32_moe_rows_m(down_qs, down_sc, hs, inter, 0u, hs, d_views, mc, d_out, sc_pad64, 1u);
            } else {
                uint32_t g_hi1_off, g_sc_off, g_bytes, d_hi1_off, d_sc_off, d_bytes;
                aegon_q3g32_mat_layout(inter, hs, &g_hi1_off, &g_sc_off, &g_bytes);
                aegon_q3g32_mat_layout(hs, inter, &d_hi1_off, &d_sc_off, &d_bytes);
                (void)d_bytes;
                const uint8_t *gate_lo2 = base;
                const uint8_t *gate_hi1 = base + g_hi1_off;
                const uint16_t *gate_sc = (const uint16_t *)(base + g_sc_off);
                const uint8_t *up_lo2   = base + g_bytes;
                const uint8_t *up_hi1   = up_lo2 + g_hi1_off;
                const uint16_t *up_sc   = (const uint16_t *)(up_lo2 + g_sc_off);
                const uint8_t *down_lo2 = up_lo2 + g_bytes;
                const uint8_t *down_hi1 = down_lo2 + d_hi1_off;
                const uint16_t *down_sc = (const uint16_t *)(down_lo2 + d_sc_off);

                q2g32_act_view_t g_views[4];
                for (uint32_t c = 0; c < mc; c++) {
                    const uint8_t *slot = jb->q3g_table + (size_t)grp->tok_idx[j0 + c] * Q4P_MOE_Q3G_TOK_STRIDE;
                    g_views[c].x0   = (const HVX_Vector *)(slot +    0u);
                    g_views[c].x1   = (const HVX_Vector *)(slot +  512u);
                    g_views[c].x2   = (const HVX_Vector *)(slot + 1024u);
                    g_views[c].x3   = (const HVX_Vector *)(slot + 1536u);
                    g_views[c].xsc  = (const HVX_Vector *)(slot + 2048u);
                    g_views[c].xsum = (const HVX_Vector *)(slot + 2432u);
                }
                hvx_q3g32_moe_rows_m(gate_lo2, gate_hi1, gate_sc, inter, hs, 0u, inter, g_views, mc, g_out, sc_pad64, 1u);
                hvx_q3g32_moe_rows_m(up_lo2, up_hi1, up_sc, inter, hs, 0u, inter, g_views, mc, u_out, sc_pad64, 1u);

                q2g32_act_view_t d_views[4];
                for (uint32_t c = 0; c < mc; c++) {
                    uint8_t *ds = thr_dn + (size_t)c * Q4P_MOE_DN_SLOT_STRIDE;
                    hvx_quantize_act_q3g32_range(
                        g_out[c], u_out[c], 1u, jb->exps_had_log2, 0u, inter >> 9,
                        (HVX_Vector *)(ds +    0u), (HVX_Vector *)(ds +  256u),
                        (HVX_Vector *)(ds +  512u), (HVX_Vector *)(ds +  768u),
                        (uint16_t *)(ds + 1024u), (int32_t *)(ds + 1152u)
                    );
                    hvx_quantize_act_q3g32_pad_tail(inter, (uint16_t *)(ds + 1024u), (int32_t *)(ds + 1152u));
                    d_views[c].x0   = (const HVX_Vector *)(ds +    0u);
                    d_views[c].x1   = (const HVX_Vector *)(ds +  256u);
                    d_views[c].x2   = (const HVX_Vector *)(ds +  512u);
                    d_views[c].x3   = (const HVX_Vector *)(ds +  768u);
                    d_views[c].xsc  = (const HVX_Vector *)(ds + 1024u);
                    d_views[c].xsum = (const HVX_Vector *)(ds + 1152u);
                }
                hvx_q3g32_moe_rows_m(down_lo2, down_hi1, down_sc, hs, inter, 0u, hs, d_views, mc, d_out, sc_pad64, 1u);
            }
        }
    }
}

// 4-thread row-sliced multi-token Q2_G32/Q2_G64 GEMM for small chunks (n_groups < nt)
// so even a 1..3 expert chunk utilizes all 4 HVX threads while sharing weights across m tokens!
__attribute__((noinline))
static void run_q2g_moe_rows_batch_slice(uint32_t tid) {
    const q2g_moe_rows_batch_job_t *jb = &g_ctx.q2g_rows_b_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = jb->rows;
    uint32_t pairs = rows >> 1;
    uint32_t chunk_p = (nt == 4u) ? ((pairs + 3u) >> 2) : ((pairs + nt - 1u) / nt);
    uint32_t r0 = (tid * chunk_p) << 1;
    uint32_t r1 = ((tid + 1u) * chunk_p) << 1;
    if (tid + 1u == nt || r1 > rows) r1 = rows;
    if (r0 >= rows) return;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    if (jb->is_g64 == 0u) {
        hvx_q2g32_moe_rows_m(
            jb->qs_all, jb->sc_all, rows, jb->cols, r0, r1,
            (const q2g32_act_view_t *)jb->views, jb->m, jb->out_ptrs, sc_pad64, 1u
        );
    } else if (jb->is_g64 == 1u) {
        hvx_q2g64_moe_rows_m(
            jb->qs_all, jb->sc_all, rows, jb->cols, r0, r1,
            (const q2g64_act_view_t *)jb->views, jb->m, jb->out_ptrs, sc_pad64, 1u
        );
    } else {
        hvx_q3g32_moe_rows_m(
            jb->qs_all, jb->hi1_all, jb->sc_all, rows, jb->cols, r0, r1,
            (const q2g32_act_view_t *)jb->views, jb->m, jb->out_ptrs, sc_pad64, 1u
        );
    }
}

static void run_step_link_sync_slice(uint32_t tid); // step_link.inc

// 4-thread canonical MoE reduction + HC inject across `batch` tokens in ONE dispatch!
__attribute__((noinline))
static void run_q4_moe_reduce_batch_slice(uint32_t tid) {
    const q4_moe_reduce_batch_job_t *rj = &g_ctx.q4_red_b_job;
    uint32_t batch = rj->batch;
    uint32_t nt = g_ctx.n_threads;
    uint32_t hs = rj->hs;
    uint32_t hc = rj->hc;
    uint32_t top_k = rj->top_k;
    for (uint32_t t = tid; t < batch; t += nt) {
        hvx_qwen4_moe_reduce_and_inject(
            rj->shexp_out_b + (size_t)t * hs,
            rj->exp_out_b + (size_t)t * top_k * hs,
            rj->exp_w_b + (size_t)t * 16u,
            top_k,
            rj->ffn_inj_b + (size_t)t * hc,
            rj->h_streams_b + (size_t)t * hc * hs,
            hs, hc
        );
    }
}

static void run_q4_gather_rows_slice(uint32_t tid) {
    const uint8_t  *qs_all     = g_ctx.q4_gather_job.qs_all;
    const uint16_t *sc_all     = g_ctx.q4_gather_job.sc_all;
    const uint32_t *row_ids    = g_ctx.q4_gather_job.row_ids;
    uint32_t n_ids             = g_ctx.q4_gather_job.n_ids;
    uint32_t vocab_rows        = g_ctx.q4_gather_job.vocab_rows;
    uint32_t cols              = g_ctx.q4_gather_job.cols;
    uint32_t layout            = g_ctx.q4_gather_job.layout;
    float *out                 = g_ctx.q4_gather_job.out;

    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (n_ids + nt - 1u) / nt;
    uint32_t i0 = tid * chunk;
    uint32_t i1 = i0 + chunk;
    if (i0 >= n_ids) return;
    if (i1 > n_ids) i1 = n_ids;

    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    if (layout == MTP_Q4_LAYOUT_STRIPED) {
        const uint8_t *xb_st = (const uint8_t *)g_ctx.xb_lohi_st_vtcm;
        for (uint32_t i = i0; i < i1; i++) {
            uint32_t r = row_ids[i];
            if (r >= vocab_rows) {
                uint32_t ninf = 0xff800000u;
                __builtin_memcpy(&out[i], &ninf, sizeof(ninf));
                continue;
            }
            q4st_generic_range(
                qs_all + (size_t)r * q_stride,
                sc_all + (size_t)r * n_groups,
                xb_st, XB_LOHI_STRIDE_BYTES,
                (const uint16_t (*)[512])g_xb_sc,
                (const int32_t (*)[512])g_xb_sum,
                &out[i], 1u, 0u, 1u, cols, 1u
            );
        }
        return;
    }

    uint32_t rem_hvx = (cols >> 8) & 7u;
    uint32_t rem_u64 = rem_hvx << 1;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_tail_mask = v_zero;
    uint32_t tail_safe = 0u;
    if (rem_hvx > 0u) {
        *(HVX_Vector *)sc_pad64 = v_zero;
        for (uint32_t k = 0u; k < rem_u64; k++) sc_pad64[k] = ~0ULL;
        v_tail_mask = *(const HVX_Vector *)sc_pad64;
        uint32_t row_sc_bytes = n_groups << 1;
        tail_safe = (256u + row_sc_bytes - 1u) / row_sc_bytes;
    }

    for (uint32_t i = i0; i < i1; i++) {
        uint32_t r = row_ids[i];
        if (r >= vocab_rows) {
            uint32_t ninf = 0xff800000u;
            __builtin_memcpy(&out[i], &ninf, sizeof(ninf));
            continue;
        }
        uint32_t fast_safe = (rem_hvx == 0u || (r + tail_safe <= vocab_rows)) ? 1u : 0u;
        run_q4_gemv_subblock(
            qs_all + (size_t)r * q_stride,
            sc_all + (size_t)r * n_groups,
            &out[i], 1u, cols, fast_safe, v_tail_mask, sc_pad64
        );
    }
}

static void run_mtp_shortlist_stats_slice(uint32_t tid) {
    const float *vals = g_ctx.mtp_stats_job.vals;
    uint32_t count    = g_ctx.mtp_stats_job.count;
    uint32_t mode     = g_ctx.mtp_stats_job.mode;
    uint32_t nt       = g_ctx.n_threads;
    uint32_t chunk    = (count + nt - 1u) / nt;
    uint32_t i0       = tid * chunk;
    uint32_t i1       = i0 + chunk;
    if (i0 >= count) {
        if (mode == 0u) aegon_top2_init(&g_ctx.thr_top2[tid][0]);
        else g_ctx.mtp_thr_sum[tid] = 0.0f;
        return;
    }
    if (i1 > count) i1 = count;
    if (mode == 0u) {
        aegon_top2_init(&g_ctx.thr_top2[tid][0]);
        aegon_top2_update_slice(&g_ctx.thr_top2[tid][0], vals + i0, i0, i1 - i0);
    } else {
        g_ctx.mtp_thr_sum[tid] = mtp_shortlist_sum_exp_slice(vals + i0, i1 - i0, g_ctx.mtp_stats_job.best_val);
    }
}

// 4-thread pure-HVX linear Q8_G32 activation quantization into g_ctx.x_q8 + g_ctx.x_sc_hf.
// Optional fused GLU when src1 != NULL: qmask == 1 => SiLU(src0)*src1, qmask == 2 => GeLU(src0)*src1.
__attribute__((noinline))
static void run_quant_q8_slice(uint32_t tid) {
    const quant_job_t *qj = &g_ctx.quant_job;
    uint32_t n_groups = qj->cols >> 5;
    uint32_t n_g4 = n_groups >> 2;
    uint32_t nt = g_ctx.n_threads;
    uint32_t x_al = (((uintptr_t)qj->src0) & 127u) == 0u;
    uint32_t u_al = (qj->src1 != NULL) && ((((uintptr_t)qj->src1) & 127u) == 0u);
    uint32_t glu  = (qj->src1 != NULL) ? qj->qmask : 0u;
    uint32_t chunk = (n_g4 + nt - 1u) / nt;
    uint32_t b0 = tid * chunk;
    uint32_t b1 = b0 + chunk;
    if (b1 > n_g4) b1 = n_g4;
    HVX_Vector *vq8_dst = (HVX_Vector *)g_ctx.x_q8;
    for (uint32_t g4 = b0; g4 < b1; g4++) {
        uint32_t g_base = g4 << 2;
        HVX_Vector acc_q8 = Q6_V_vzero();
        for (uint32_t k = 0u; k < 4u; k++) {
            uint32_t g = g_base + k;
            const float *p = qj->src0 + (g << 5);
            HVX_Vector v = x_al ? *(const HVX_Vector *)p : hvx_load_unaligned(p);
            if (glu != 0u) {
                const float *pu = qj->src1 + (g << 5);
                HVX_Vector vu = u_al ? *(const HVX_Vector *)pu : hvx_load_unaligned(pu);
                HVX_Vector va = (glu == 1u) ? hvx_silu_fast(v) : hvx_gelu_tanh(v);
                v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(va, vu));
            }
            HVX_Vector vb = hvx_quant_group32_vec(v, &g_ctx.x_sc_hf[g], &g_ctx.x_sc_f32[g], &g_ctx.x_sum_x8[g]);
            acc_q8 = Q6_V_valign_VVR(vb, acc_q8, 32);
        }
        vq8_dst[g4] = acc_q8;
    }
    if (tid == 0u) {
        uint32_t pad_end = (n_groups + 63u) & ~63u;
        for (uint32_t g = n_groups; g < pad_end; g++) {
            g_ctx.x_sc_f32[g] = 0.0f;
            g_ctx.x_sc_hf[g] = 0;
            g_ctx.x_sum_x8[g] = 0;
        }
    }
}

__attribute__((noinline))
static void run_q8_gemv_slice(uint32_t tid) {
    uint32_t nt   = g_ctx.n_threads;
    uint32_t rows = g_ctx.q8_job.rows;
    uint32_t cols = g_ctx.q8_job.cols;
    uint32_t chunk = (rows + nt - 1u) / nt;
    uint32_t r0 = tid * chunk;
    uint32_t r1 = r0 + chunk;
    if (r0 >= rows) return;
    if (r1 > rows) r1 = rows;

    uint32_t rem_g8 = (cols >> 8) & 7u;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    HVX_Vector v_tail_mask = Q6_V_vzero();
    if (rem_g8 > 0u) {
        *(HVX_Vector *)sc_pad64 = Q6_V_vzero();
        for (uint32_t k = 0u; k < (rem_g8 << 1); k++) sc_pad64[k] = ~0ULL;
        v_tail_mask = *(const HVX_Vector *)sc_pad64;
    }
    run_q8_gemv_range_core(
        g_ctx.q8_job.qs_all, g_ctx.q8_job.sc_all, g_ctx.q8_job.out,
        rows, r0, r1, cols, 1u, v_tail_mask, sc_pad64
    );
}

__attribute__((noinline))
static void run_q8_gemv_udma_slice(uint32_t tid) {
    uint32_t nt   = g_ctx.n_threads;
    uint32_t rows = g_ctx.q8_job.rows;
    uint32_t cols = g_ctx.q8_job.cols;
    uint32_t chunk = (rows + nt - 1u) / nt;
    uint32_t r0 = tid * chunk;
    uint32_t r1 = r0 + chunk;
    if (r0 >= rows) return;
    if (r1 > rows) r1 = rows;

    uint32_t q_stride     = cols;
    uint32_t n_groups     = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1;

    uint32_t max_q_rows = (96u * 1024u) / q_stride;
    uint32_t max_s_rows = (31u * 1024u) / sc_row_bytes;
    uint32_t tile_rows  = max_q_rows < max_s_rows ? max_q_rows : max_s_rows;
    uint32_t def_cap    = (cols == 256u) ? 384u : (cols == 512u) ? 192u : (cols == 1024u) ? 96u : UDMA_DEFAULT_TILE_CAP;
    uint32_t tile_cap   = g_ctx.q8_job.udma_tile_cap ? g_ctx.q8_job.udma_tile_cap : def_cap;
    if (tile_rows > tile_cap) tile_rows = tile_cap;
    if (tile_rows >= 32u) tile_rows &= ~31u;
    else tile_rows &= ~1u;

    if (__atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) != 0u
        || g_ctx.vtcm_bytes < UDMA_VTCM_MIN_BYTES
        || (cols & 255u) != 0u
        || tile_rows < 2u) {
        __atomic_fetch_or(&g_ctx.q8_job.udma_flags, UDMA_STAT_FLAG_FALLBACK, __ATOMIC_RELAXED);
        run_q8_gemv_slice(tid);
        return;
    }

    uint32_t rem_g8 = (cols >> 8) & 7u;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    HVX_Vector v_tail_mask = Q6_V_vzero();
    if (rem_g8 > 0u) {
        *(HVX_Vector *)sc_pad64 = Q6_V_vzero();
        for (uint32_t k = 0u; k < (rem_g8 << 1); k++) sc_pad64[k] = ~0ULL;
        v_tail_mask = *(const HVX_Vector *)sc_pad64;
    }

    uint8_t *slot_buf[2];
    slot_buf[0] = g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES;
    slot_buf[1] = slot_buf[0] + UDMA_SLOT_BYTES;
    udma_desc_slot_t *desc_bank[2];
    desc_bank[0] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 0u;
    desc_bank[1] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 4u;

    uint32_t ctrl_flags = udma_mode_ctrl_flags(g_ctx.q8_job.udma_mode);
    uint32_t dm_st = 0u;
    uint32_t sw_flags = UDMA_STAT_FLAG_USED;

    uint32_t cur = 0u;
    uint32_t r_cur = r0;
    uint32_t take_cur = (r1 - r_cur) < tile_rows ? (r1 - r_cur) : tile_rows;
    {
        udma_desc_1d_t *dq = &desc_bank[0][0].d1;
        udma_desc_1d_t *ds = &desc_bank[0][1].d1;
        udma_build_1d(dq, ds,   g_ctx.q8_job.qs_all + (size_t)r_cur * q_stride, slot_buf[0] + 0u,          take_cur * q_stride,     ctrl_flags);
        udma_build_1d(ds, NULL, g_ctx.q8_job.sc_all + (size_t)r_cur * n_groups, slot_buf[0] + 96u * 1024u, take_cur * sc_row_bytes, ctrl_flags);
        udma_desc_publish(dq);
        udma_desc_publish(ds);
        udma_start(dq);
    }

    while (r_cur < r1) {
        uint32_t dm_raw = 0u;
        int rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
        dm_st |= dm_raw;
        if (rc != UDMA_OK) {
            sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
            __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
            run_q8_gemv_range_core(
                g_ctx.q8_job.qs_all, g_ctx.q8_job.sc_all, g_ctx.q8_job.out,
                rows, r_cur, r1, cols, 1u, v_tail_mask, sc_pad64
            );
            break;
        }

        uint32_t r_next = r_cur + take_cur;
        uint32_t take_next = 0u;
        uint32_t nxt = cur ^ 1u;
        if (r_next < r1) {
            take_next = (r1 - r_next) < tile_rows ? (r1 - r_next) : tile_rows;
            udma_desc_1d_t *dq = &desc_bank[nxt][0].d1;
            udma_desc_1d_t *ds = &desc_bank[nxt][1].d1;
            udma_build_1d(dq, ds,   g_ctx.q8_job.qs_all + (size_t)r_next * q_stride, slot_buf[nxt] + 0u,          take_next * q_stride,     ctrl_flags);
            udma_build_1d(ds, NULL, g_ctx.q8_job.sc_all + (size_t)r_next * n_groups, slot_buf[nxt] + 96u * 1024u, take_next * sc_row_bytes, ctrl_flags);
            udma_desc_publish(dq);
            udma_desc_publish(ds);
            udma_start(dq);
        }

        const uint8_t  *qs_tile = slot_buf[cur];
        const uint16_t *sc_tile = (const uint16_t *)(slot_buf[cur] + 96u * 1024u);
        run_q8_gemv_range_core(
            qs_tile, sc_tile, g_ctx.q8_job.out + r_cur,
            take_cur, 0u, take_cur, cols, 0u, v_tail_mask, sc_pad64
        );

        r_cur = r_next;
        take_cur = take_next;
        cur = nxt;
    }

    __atomic_fetch_or(&g_ctx.q8_job.udma_status, dm_st, __ATOMIC_RELAXED);
    __atomic_fetch_or(&g_ctx.q8_job.udma_flags, sw_flags, __ATOMIC_RELAXED);
}

// Clustered 256-col Q8_G32 GEMV (Gemma 4 centroid-reordered candidate head: 32 x [128, 256]).
__attribute__((noinline))
static void run_q8_cluster256_slice(uint32_t tid) {
    uint32_t nt    = g_ctx.n_threads;
    uint32_t n_cls = g_ctx.q8_cluster_job.n_clusters;
    uint32_t rpc   = g_ctx.q8_cluster_job.rows_per_cluster;
    uint32_t chunk = (n_cls + nt - 1u) / nt;
    uint32_t c0    = tid * chunk;
    uint32_t c1    = c0 + chunk;
    if (c0 >= n_cls) return;
    if (c1 > n_cls) c1 = n_cls;

    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    for (uint32_t c = c0; c < c1; c++) {
        uint32_t cid = g_ctx.q8_cluster_job.cluster_ids[c];
        if (cid >= g_ctx.q8_cluster_job.total_clusters) continue;
        size_t r_off = (size_t)cid * rpc;
        q8_gemv_256_l2fetch(
            g_ctx.q8_cluster_job.qs_all + (r_off << 8),
            g_ctx.q8_cluster_job.sc_all + (r_off << 3),
            g_ctx.q8_cluster_job.out + (size_t)c * rpc,
            0u, rpc, sc_pad64
        );
    }
}

__attribute__((noinline))
static void run_q8_cluster256_udma_slice(uint32_t tid) {
    uint32_t nt    = g_ctx.n_threads;
    uint32_t n_cls = g_ctx.q8_cluster_job.n_clusters;
    uint32_t rpc   = g_ctx.q8_cluster_job.rows_per_cluster;
    uint32_t chunk = (n_cls + nt - 1u) / nt;
    uint32_t c0    = tid * chunk;
    uint32_t c1    = c0 + chunk;
    if (c0 >= n_cls) return;
    if (c1 > n_cls) c1 = n_cls;

    uint32_t q_bytes = rpc << 8;
    uint32_t s_bytes = rpc << 4;
    if (__atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) != 0u
        || g_ctx.vtcm_bytes < UDMA_VTCM_MIN_BYTES
        || q_bytes > 96u * 1024u
        || s_bytes > 31u * 1024u) {
        __atomic_fetch_or(&g_ctx.q8_cluster_job.udma_flags, UDMA_STAT_FLAG_FALLBACK, __ATOMIC_RELAXED);
        run_q8_cluster256_slice(tid);
        return;
    }

    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    uint8_t *slot_buf[2];
    slot_buf[0] = g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES;
    slot_buf[1] = slot_buf[0] + UDMA_SLOT_BYTES;
    udma_desc_slot_t *desc_bank[2];
    desc_bank[0] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 0u;
    desc_bank[1] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 4u;

    uint32_t ctrl_flags = udma_mode_ctrl_flags(g_ctx.q8_cluster_job.udma_mode);
    uint32_t dm_st = 0u;
    uint32_t sw_flags = UDMA_STAT_FLAG_USED;

    uint32_t cur = 0u;
    uint32_t c_cur = c0;
    {
        uint32_t cid = g_ctx.q8_cluster_job.cluster_ids[c_cur];
        if (cid >= g_ctx.q8_cluster_job.total_clusters) cid = 0u;
        size_t r_off = (size_t)cid * rpc;
        udma_desc_1d_t *dq = &desc_bank[0][0].d1;
        udma_desc_1d_t *ds = &desc_bank[0][1].d1;
        udma_build_1d(dq, ds,   g_ctx.q8_cluster_job.qs_all + (r_off << 8), slot_buf[0] + 0u,          q_bytes, ctrl_flags);
        udma_build_1d(ds, NULL, g_ctx.q8_cluster_job.sc_all + (r_off << 3), slot_buf[0] + 96u * 1024u, s_bytes, ctrl_flags);
        udma_desc_publish(dq);
        udma_desc_publish(ds);
        udma_start(dq);
    }

    while (c_cur < c1) {
        uint32_t dm_raw = 0u;
        int rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
        dm_st |= dm_raw;
        if (rc != UDMA_OK) {
            sw_flags |= UDMA_STAT_FLAG_FALLBACK | ((rc == UDMA_ERR_TIMEOUT) ? UDMA_STAT_FLAG_TIMEOUT : UDMA_STAT_FLAG_DM_ERROR);
            __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
            for (uint32_t c = c_cur; c < c1; c++) {
                uint32_t cid = g_ctx.q8_cluster_job.cluster_ids[c];
                if (cid >= g_ctx.q8_cluster_job.total_clusters) continue;
                size_t r_off = (size_t)cid * rpc;
                q8_gemv_256_l2fetch(
                    g_ctx.q8_cluster_job.qs_all + (r_off << 8),
                    g_ctx.q8_cluster_job.sc_all + (r_off << 3),
                    g_ctx.q8_cluster_job.out + (size_t)c * rpc,
                    0u, rpc, sc_pad64
                );
            }
            break;
        }

        uint32_t c_next = c_cur + 1u;
        uint32_t nxt = cur ^ 1u;
        if (c_next < c1) {
            uint32_t cid = g_ctx.q8_cluster_job.cluster_ids[c_next];
            if (cid >= g_ctx.q8_cluster_job.total_clusters) cid = 0u;
            size_t r_off = (size_t)cid * rpc;
            udma_desc_1d_t *dq = &desc_bank[nxt][0].d1;
            udma_desc_1d_t *ds = &desc_bank[nxt][1].d1;
            udma_build_1d(dq, ds,   g_ctx.q8_cluster_job.qs_all + (r_off << 8), slot_buf[nxt] + 0u,          q_bytes, ctrl_flags);
            udma_build_1d(ds, NULL, g_ctx.q8_cluster_job.sc_all + (r_off << 3), slot_buf[nxt] + 96u * 1024u, s_bytes, ctrl_flags);
            udma_desc_publish(dq);
            udma_desc_publish(ds);
            udma_start(dq);
        }

        q8_gemv_256_vtcm(
            slot_buf[cur],
            (const uint16_t *)(slot_buf[cur] + 96u * 1024u),
            g_ctx.q8_cluster_job.out + (size_t)c_cur * rpc,
            rpc, sc_pad64
        );

        c_cur = c_next;
        cur = nxt;
    }

    __atomic_fetch_or(&g_ctx.q8_cluster_job.udma_status, dm_st, __ATOMIC_RELAXED);
    __atomic_fetch_or(&g_ctx.q8_cluster_job.udma_flags, sw_flags, __ATOMIC_RELAXED);
}

static void run_hmx_pack_act_slice(uint32_t tid);
static void run_hmx_q4_gemm_b_slice(uint32_t tid);
static void run_hmx_bench_wexp_slice(uint32_t tid);
static void run_hmx_bench_outcvt_slice(uint32_t tid);
static void run_hmx_attn_pack_q_slice(uint32_t tid);
static void run_hmx_attn_exp_k_slice(uint32_t tid);
static void run_hmx_attn_softmax_slice(uint32_t tid);
static void run_hmx_attn_exp_v_slice(uint32_t tid);
static void run_hmx_attn_acc_o_slice(uint32_t tid);
static void run_hmx_fused_gu_geglu_slice(uint32_t tid);
static void run_hmx_fused_rescale_act_slice(uint32_t tid);
static void run_hmx_attn_scan_sc_slice(uint32_t tid);
static void hmx_release_op_lock(void);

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
        default: break;
    }
}

// Wait until this thread's earlier memory accesses are complete, so the other threads see them.
// LLVM emits no barrier for release or seq_cst atomics on Hexagon, and HVX reads can still miss another
// thread's recent stores. On S24 Ultra a worker read `g_q4_h_streams` before the caller's copy had
// landed; `barrier` made it rarer, `syncht` stopped it. (For wrong first jobs after a pause see hvx_enter().)
static inline void thread_handoff_sync(void) {
#ifdef __hexagon__
    __asm__ volatile("syncht" ::: "memory");
#endif
}

#ifdef __hexagon__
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
        thread_handoff_sync();
        run_worker_job(tid);
        thread_handoff_sync();
        __atomic_fetch_add(&g_ctx.done_count, 1u, __ATOMIC_RELEASE);
    }
}

static inline void dispatch_current_job(void) {
    __atomic_store_n(&g_ctx.done_count, 0u, __ATOMIC_RELEASE);
    thread_handoff_sync();
    __atomic_fetch_add(&g_ctx.job_epoch, 1u, __ATOMIC_SEQ_CST);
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
         || g_ctx.job_kind == JOB_KIND_HMX_FUSED_GU_GEGLU)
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

// Lock HVX for an op. Returns 1 if the caller must unlock.
//
// The first HVX work after a pause can go wrong on S24 Ultra: one vector instruction on a worker thread
// loses its result, so 32 floats come out as whatever the register held before. On the 35B this hit
// up to 1 in 50 tokens and changed the text. Waiting does not help (16 of 1679 first jobs wrong after a
// 20 us wait); doing HVX work does (0 of 1725 after this job, which takes 10 us).
#define HVX_IDLE_TICKS 1920u // 100 us at 19.2 MHz
static uint64_t g_hvx_last_op_end; // utimer at the end of the last op, 0 before the first one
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

// S24 Ultra (2026-12-17): UDMA loses on [512x2048] (0.64-0.87x, setup latency dominates) and wins
// from [1024x2048] fused GLU / [6144x1536] GEMV up. Plain GEMVs below 1.5 M weights stay on l2fetch.
#define UDMA_MIN_GEMV_ELEMS (1536u * 1024u)
// Batched GEMMs: on S24 Ultra (2026-12-18) UDMA beat l2fetch on all 7 benchmarked shapes for Q4 and
// Q3 at B=2..32 (1.1-1.6x at B<=4, 1.02-1.2x at B=32), so the cap is the full prefill batch.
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

#include "hmx_f16.inc"
#include "hmx_attn.inc"

static void dispatch_q4_gemv(const uint8_t *qs_all, const uint16_t *sc_all, uint32_t rows, uint32_t cols, uint32_t row_stride, float *out) {
    g_ctx.job_kind = JOB_KIND_GEMV;
    g_ctx.job.qs_all = qs_all;
    g_ctx.job.sc_all = sc_all;
    g_ctx.job.rows = rows;
    g_ctx.job.cols = cols;
    g_ctx.job.row_stride = row_stride;
    g_ctx.job.udma_mode = 0u;
    g_ctx.job.udma_tile_cap = UDMA_DEFAULT_TILE_CAP;
    g_ctx.job.top2_mode = 0u;
    g_ctx.job.udma_status = 0u;
    g_ctx.job.udma_flags = 0u;
    g_ctx.job.out = out;
    dispatch_current_job();
}

static void dispatch_q4_gemv_udma(
    const uint8_t *qs_all, const uint16_t *sc_all, uint32_t rows, uint32_t cols,
    uint32_t row_stride, float *out, uint32_t udma_mode, uint32_t tile_cap,
    uint32_t *out_dm_status, uint32_t *out_sw_flags
) {
    g_ctx.job_kind = JOB_KIND_GEMV_UDMA;
    g_ctx.job.qs_all = qs_all;
    g_ctx.job.sc_all = sc_all;
    g_ctx.job.rows = rows;
    g_ctx.job.cols = cols;
    g_ctx.job.row_stride = row_stride;
    g_ctx.job.udma_mode = udma_mode;
    g_ctx.job.udma_tile_cap = tile_cap ? tile_cap : UDMA_DEFAULT_TILE_CAP;
    g_ctx.job.top2_mode = 0u;
    g_ctx.job.udma_status = 0u;
    g_ctx.job.udma_flags = 0u;
    g_ctx.job.out = out;
    dispatch_current_job();
    if (out_dm_status) *out_dm_status |= g_ctx.job.udma_status;
    if (out_sw_flags)  *out_sw_flags  |= g_ctx.job.udma_flags;
}

static void dispatch_q4_gemv_top2_mode(
    const uint8_t *qs_all, const uint16_t *sc_all, uint32_t rows, uint32_t cols,
    aegon_top2_t *out_top2, uint32_t udma_mode, uint32_t tile_cap,
    uint32_t *out_dm_status, uint32_t *out_sw_flags
) {
    for (uint32_t t = 0u; t < MAX_WORKERS; t++) aegon_top2_init(&g_ctx.thr_top2[t][0]);
    g_ctx.job_kind = (udma_mode != 0u) ? JOB_KIND_GEMV_UDMA : JOB_KIND_GEMV;
    g_ctx.job.qs_all = qs_all;
    g_ctx.job.sc_all = sc_all;
    g_ctx.job.rows = rows;
    g_ctx.job.cols = cols;
    g_ctx.job.row_stride = 0u;
    g_ctx.job.udma_mode = udma_mode;
    g_ctx.job.udma_tile_cap = tile_cap ? tile_cap : UDMA_DEFAULT_TILE_CAP;
    g_ctx.job.top2_mode = 1u;
    g_ctx.job.udma_status = 0u;
    g_ctx.job.udma_flags = 0u;
    g_ctx.job.out = NULL;
    dispatch_current_job();
    if (out_dm_status) *out_dm_status |= g_ctx.job.udma_status;
    if (out_sw_flags)  *out_sw_flags  |= g_ctx.job.udma_flags;
    aegon_top2_t merged = g_ctx.thr_top2[0][0];
    for (uint32_t tid = 1u; tid < g_ctx.n_threads; tid++) {
        aegon_top2_merge(&merged, &g_ctx.thr_top2[tid][0]);
    }
    *out_top2 = merged;
}

static void dispatch_q4_gemv_top2_maybe_udma(
    const uint8_t *qs_all, const uint16_t *sc_all, uint32_t rows, uint32_t cols,
    aegon_top2_t *out_top2
) {
    uint32_t mode = (udma_runtime_ready()
        && udma_gemv_big_enough(rows, cols)
        && cols >= 256u
        && (cols & 255u) == 0u) ? g_udma_default_mode : 0u;
    dispatch_q4_gemv_top2_mode(qs_all, sc_all, rows, cols, out_top2, mode, UDMA_DEFAULT_TILE_CAP, NULL, NULL);
}

// Reusable Phase B entry point: automatically selects UDMA when globally enabled, probed OK, and not tripped.
static void dispatch_q4_gemv_maybe_udma(
    const uint8_t *qs_all, const uint16_t *sc_all, uint32_t rows, uint32_t cols,
    uint32_t row_stride, float *out
) {
    if (udma_runtime_ready() && udma_gemv_big_enough(rows, cols) && row_stride == 0u && cols >= 256u && (cols & 255u) == 0u) {
        dispatch_q4_gemv_udma(qs_all, sc_all, rows, cols, 0u, out, g_udma_default_mode, UDMA_DEFAULT_TILE_CAP, NULL, NULL);
    } else {
        dispatch_q4_gemv(qs_all, sc_all, rows, cols, row_stride, out);
    }
}

static inline uint32_t mat_dtype_at(uint32_t mat_dtypes, uint32_t slot) {
    return (mat_dtypes >> (slot << 1)) & 3u;
}
static inline uint32_t qmask_for_dtype(uint32_t dtype) {
    return 1u << (dtype & 3u);
}
static inline uint32_t had_at(uint32_t had_pack, uint32_t grp) {
    return (had_pack >> (grp << 2)) & 0x0fu;
}

static inline void prepare_glu_dst_bank(uint32_t dst_dtype, q2_glu_dst_t *dst, uint32_t *out_nxt) {
    if (dst_dtype == MAT_DTYPE_Q2_G64) {
        uint32_t nxt = g_ctx.q2g64_act_bank ^ 1u;
        for (uint32_t q = 0; q < 4u; q++) dst->q2g64[q] = g_x_q2g64_q[nxt][q];
        dst->q2g64_sc_hf = g_x_q2g64_sc_hf[nxt];
        dst->q2g64_sum_e = g_x_q2g64_sum_even_x3[nxt];
        dst->q2g64_sum_o = g_x_q2g64_sum_odd_x3[nxt];
        *out_nxt = nxt;
    } else if (dst_dtype == MAT_DTYPE_Q3_G32 || dst_dtype == MAT_DTYPE_Q2_G32) {
        uint32_t nxt = g_ctx.q3_act_bank ^ 1u;
        for (uint32_t q = 0; q < 4u; q++) dst->q3[q] = g_x_q3_q[nxt][q];
        dst->q3_sc_hf = g_x_q3_sc_hf[nxt];
        dst->q3_sum_x7 = g_x_q3_sum_x7[nxt];
        dst->q2_sum_x3 = g_x_q2_sum_x3[nxt];
        *out_nxt = nxt;
    } else {
        uint32_t nxt = g_ctx.act_bank ^ 1u;
        dst->q4_lo = g_x_lo_l2[nxt];
        dst->q4_hi = g_x_hi_l2[nxt];
        dst->q4_sc_hf = g_x_sc_hf_l2[nxt];
        dst->q4_sc_f32 = g_x_sc_f32_l2[nxt];
        dst->q4_sum_x8 = g_x_sum_l2[nxt];
        *out_nxt = nxt;
    }
}

static inline void commit_glu_dst_bank(uint32_t dst_dtype, uint32_t nxt) {
    if (dst_dtype == MAT_DTYPE_Q2_G64) {
        g_ctx.q2g64_act_bank = nxt;
        for (uint32_t q = 0; q < 4u; q++) g_ctx.x_q2g64[q] = g_x_q2g64_q[nxt][q];
        g_ctx.x_q2g64_sc_hf = g_x_q2g64_sc_hf[nxt];
        g_ctx.x_q2g64_sum_even_x3 = g_x_q2g64_sum_even_x3[nxt];
        g_ctx.x_q2g64_sum_odd_x3 = g_x_q2g64_sum_odd_x3[nxt];
    } else if (dst_dtype == MAT_DTYPE_Q3_G32 || dst_dtype == MAT_DTYPE_Q2_G32) {
        g_ctx.q3_act_bank = nxt;
        for (uint32_t q = 0; q < 4u; q++) g_ctx.x_q3[q] = g_x_q3_q[nxt][q];
        g_ctx.x_q3_sc_hf = g_x_q3_sc_hf[nxt];
        g_ctx.x_q3_sum_x7 = g_x_q3_sum_x7[nxt];
        g_ctx.x_q2_sum_x3 = g_x_q2_sum_x3[nxt];
    } else {
        g_ctx.act_bank = nxt;
        g_ctx.x_lo = g_x_lo_l2[nxt];
        g_ctx.x_hi = g_x_hi_l2[nxt];
        g_ctx.x_sc_hf = g_x_sc_hf_l2[nxt];
        g_ctx.x_sc_f32 = g_x_sc_f32_l2[nxt];
        g_ctx.x_sum_x8 = g_x_sum_l2[nxt];
    }
}

static void dispatch_q4_gemv_glu_quant_common(
    const uint8_t *gate_qs, const uint16_t *gate_sc,
    const uint8_t *up_qs, const uint16_t *up_sc,
    uint32_t rows, uint32_t cols, uint32_t is_silu, uint32_t dst_dtype, uint32_t dst_had_log2,
    uint32_t udma_mode, uint32_t *out_dm_status, uint32_t *out_sw_flags
) {
    uint32_t nxt = 0u;
    g_ctx.job_kind = (udma_mode != 0u) ? JOB_KIND_GEMV_GLU_QUANT_UDMA : JOB_KIND_GEMV_GLU_QUANT;
    g_ctx.glu_job.gate_qs      = gate_qs;
    g_ctx.glu_job.gate_sc      = gate_sc;
    g_ctx.glu_job.up_qs        = up_qs;
    g_ctx.glu_job.up_sc        = up_sc;
    g_ctx.glu_job.rows         = rows;
    g_ctx.glu_job.cols         = cols;
    g_ctx.glu_job.is_silu      = is_silu;
    g_ctx.glu_job.dst_dtype    = dst_dtype;
    g_ctx.glu_job.dst_had_log2 = dst_had_log2;
    g_ctx.glu_job.udma_mode    = udma_mode;
    g_ctx.glu_job.udma_status  = 0u;
    g_ctx.glu_job.udma_flags   = 0u;
    prepare_glu_dst_bank(dst_dtype, &g_ctx.glu_job.dst, &nxt);
    dispatch_current_job();
    commit_glu_dst_bank(dst_dtype, nxt);
    if (out_dm_status) *out_dm_status |= g_ctx.glu_job.udma_status;
    if (out_sw_flags)  *out_sw_flags  |= g_ctx.glu_job.udma_flags;
}

static void dispatch_q4_gemv_glu_quant_full(
    const uint8_t *gate_qs, const uint16_t *gate_sc,
    const uint8_t *up_qs, const uint16_t *up_sc,
    uint32_t rows, uint32_t cols, uint32_t is_silu, uint32_t dst_dtype, uint32_t dst_had_log2
) {
    uint32_t mode = (udma_runtime_ready() && cols >= 256u && (cols & 255u) == 0u) ? g_udma_default_mode : 0u;
    dispatch_q4_gemv_glu_quant_common(
        gate_qs, gate_sc, up_qs, up_sc, rows, cols, is_silu, dst_dtype, dst_had_log2, mode, NULL, NULL
    );
}

static void dispatch_q3_gemv_glu_quant_common(
    const uint8_t *gate_lo2, const uint8_t *gate_hi1, const uint16_t *gate_sc,
    const uint8_t *up_lo2,   const uint8_t *up_hi1,   const uint16_t *up_sc,
    uint32_t rows, uint32_t cols, uint32_t is_silu, uint32_t dst_dtype, uint32_t dst_had_log2,
    uint32_t udma_mode, uint32_t *out_dm_status, uint32_t *out_sw_flags
) {
    uint32_t nxt = 0u;
    g_ctx.job_kind = (udma_mode != 0u) ? JOB_KIND_Q3_GEMV_GLU_QUANT_UDMA : JOB_KIND_Q3_GEMV_GLU_QUANT;
    g_ctx.q3_glu_job.gate_lo2     = gate_lo2;
    g_ctx.q3_glu_job.gate_hi1     = gate_hi1;
    g_ctx.q3_glu_job.gate_sc      = gate_sc;
    g_ctx.q3_glu_job.up_lo2       = up_lo2;
    g_ctx.q3_glu_job.up_hi1       = up_hi1;
    g_ctx.q3_glu_job.up_sc        = up_sc;
    g_ctx.q3_glu_job.rows         = rows;
    g_ctx.q3_glu_job.cols         = cols;
    g_ctx.q3_glu_job.is_silu      = is_silu;
    g_ctx.q3_glu_job.dst_dtype    = dst_dtype;
    g_ctx.q3_glu_job.dst_had_log2 = dst_had_log2;
    g_ctx.q3_glu_job.udma_mode    = udma_mode;
    g_ctx.q3_glu_job.udma_status  = 0u;
    g_ctx.q3_glu_job.udma_flags   = 0u;
    prepare_glu_dst_bank(dst_dtype, &g_ctx.q3_glu_job.dst, &nxt);
    dispatch_current_job();
    commit_glu_dst_bank(dst_dtype, nxt);
    if (out_dm_status) *out_dm_status |= g_ctx.q3_glu_job.udma_status;
    if (out_sw_flags)  *out_sw_flags  |= g_ctx.q3_glu_job.udma_flags;
}

static void dispatch_q3_gemv_glu_quant_full(
    const uint8_t *gate_lo2, const uint8_t *gate_hi1, const uint16_t *gate_sc,
    const uint8_t *up_lo2,   const uint8_t *up_hi1,   const uint16_t *up_sc,
    uint32_t rows, uint32_t cols, uint32_t is_silu, uint32_t dst_dtype, uint32_t dst_had_log2
) {
    uint32_t mode = (udma_runtime_ready() && cols >= 512u && (cols & 511u) == 0u) ? g_udma_default_mode : 0u;
    dispatch_q3_gemv_glu_quant_common(
        gate_lo2, gate_hi1, gate_sc, up_lo2, up_hi1, up_sc, rows, cols, is_silu, dst_dtype, dst_had_log2, mode, NULL, NULL
    );
}

static void dispatch_q4_gemm_glu_quant_b(
    const uint8_t *gate_qs, const uint16_t *gate_sc,
    const uint8_t *up_qs,   const uint16_t *up_sc,
    uint32_t rows, uint32_t cols, uint32_t batch,
    uint32_t is_silu, uint32_t dst_dtype, uint32_t dst_had_log2
) {
    uint32_t mode = (udma_runtime_ready() && batch <= UDMA_MAX_GEMM_B && cols >= 256u && (cols & 255u) == 0u)
        ? g_udma_default_mode : 0u;
    uint32_t dst_t_off = (dst_dtype == MAT_DTYPE_Q4_G32) ? 16u : 0u;
    g_ctx.job_kind = (mode != 0u) ? JOB_KIND_Q4_GEMM_GLU_QUANT_B_UDMA : JOB_KIND_Q4_GEMM_GLU_QUANT_B;
    g_ctx.glu_job.gate_qs      = gate_qs;
    g_ctx.glu_job.gate_sc      = gate_sc;
    g_ctx.glu_job.up_qs        = up_qs;
    g_ctx.glu_job.up_sc        = up_sc;
    g_ctx.glu_job.rows         = rows;
    g_ctx.glu_job.cols         = cols;
    g_ctx.glu_job.batch        = batch;
    g_ctx.glu_job.is_silu      = is_silu;
    g_ctx.glu_job.dst_dtype    = dst_dtype;
    g_ctx.glu_job.dst_had_log2 = dst_had_log2;
    g_ctx.glu_job.dst_t_off    = dst_t_off;
    g_ctx.glu_job.udma_mode    = mode;
    g_ctx.glu_job.udma_status  = 0u;
    g_ctx.glu_job.udma_flags   = 0u;
    dispatch_current_job();
    hvx_glu_commit_dst_batch(rows >> 5, batch, dst_dtype, dst_t_off);
}

static void dispatch_q3_gemm_glu_quant_b(
    const uint8_t *gate_lo2, const uint8_t *gate_hi1, const uint16_t *gate_sc,
    const uint8_t *up_lo2,   const uint8_t *up_hi1,   const uint16_t *up_sc,
    uint32_t rows, uint32_t cols, uint32_t batch,
    uint32_t is_silu, uint32_t dst_dtype, uint32_t dst_had_log2
) {
    uint32_t mode = (udma_runtime_ready() && batch <= UDMA_MAX_GEMM_B && cols >= 512u && (cols & 511u) == 0u)
        ? g_udma_default_mode : 0u;
    uint32_t dst_t_off = (dst_dtype == MAT_DTYPE_Q3_G32) ? 16u : 0u;
    g_ctx.job_kind = (mode != 0u) ? JOB_KIND_Q3_GEMM_GLU_QUANT_B_UDMA : JOB_KIND_Q3_GEMM_GLU_QUANT_B;
    g_ctx.q3_glu_job.gate_lo2     = gate_lo2;
    g_ctx.q3_glu_job.gate_hi1     = gate_hi1;
    g_ctx.q3_glu_job.gate_sc      = gate_sc;
    g_ctx.q3_glu_job.up_lo2       = up_lo2;
    g_ctx.q3_glu_job.up_hi1       = up_hi1;
    g_ctx.q3_glu_job.up_sc        = up_sc;
    g_ctx.q3_glu_job.rows         = rows;
    g_ctx.q3_glu_job.cols         = cols;
    g_ctx.q3_glu_job.batch        = batch;
    g_ctx.q3_glu_job.is_silu      = is_silu;
    g_ctx.q3_glu_job.dst_dtype    = dst_dtype;
    g_ctx.q3_glu_job.dst_had_log2 = dst_had_log2;
    g_ctx.q3_glu_job.dst_t_off    = dst_t_off;
    g_ctx.q3_glu_job.udma_mode    = mode;
    g_ctx.q3_glu_job.udma_status  = 0u;
    g_ctx.q3_glu_job.udma_flags   = 0u;
    dispatch_current_job();
    hvx_glu_commit_dst_batch(rows >> 5, batch, dst_dtype, dst_t_off);
}

static void dispatch_q2_gemv_glu_quant(
    const uint8_t *gate_qs, const uint16_t *gate_sc,
    const uint8_t *up_qs,   const uint16_t *up_sc,
    uint32_t rows, uint32_t cols, uint32_t is_g64, uint32_t is_silu, uint32_t dst_dtype, uint32_t dst_had_log2
) {
    uint32_t nxt = 0u;
    g_ctx.job_kind = JOB_KIND_Q2_GEMV_GLU_QUANT;
    g_ctx.q2_glu_job.gate_qs = gate_qs;
    g_ctx.q2_glu_job.gate_sc = gate_sc;
    g_ctx.q2_glu_job.up_qs = up_qs;
    g_ctx.q2_glu_job.up_sc = up_sc;
    g_ctx.q2_glu_job.rows = rows;
    g_ctx.q2_glu_job.cols = cols;
    g_ctx.q2_glu_job.is_g64 = is_g64;
    g_ctx.q2_glu_job.is_silu = is_silu;
    g_ctx.q2_glu_job.dst_dtype = dst_dtype;
    g_ctx.q2_glu_job.dst_had_log2 = dst_had_log2;
    prepare_glu_dst_bank(dst_dtype, &g_ctx.q2_glu_job.dst, &nxt);
    dispatch_current_job();
    commit_glu_dst_bank(dst_dtype, nxt);
}

static void dispatch_fwht_f32(const float *src, float *dst, uint32_t cols, uint32_t batch, uint32_t had_log2) {
    g_ctx.job_kind = JOB_KIND_FWHT;
    g_ctx.fwht_job.src = src;
    g_ctx.fwht_job.dst = dst;
    g_ctx.fwht_job.cols = cols;
    g_ctx.fwht_job.batch = batch;
    g_ctx.fwht_job.had_log2 = had_log2;
    dispatch_current_job();
}

static void dispatch_quant_q3_act(const float *x, uint32_t cols) {
    g_ctx.job_kind = JOB_KIND_QUANT_Q3;
    g_ctx.quant_job.src0 = x;
    g_ctx.quant_job.src1 = NULL;
    g_ctx.quant_job.cols = cols;
    g_ctx.quant_job.batch = 1u;
    g_ctx.quant_job.had_log2 = 0u;
    g_ctx.quant_job.qmask = QMASK_Q3;
    dispatch_current_job();
}

static void dispatch_q3_gemv(
    const uint8_t *lo2_all, const uint8_t *hi1_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, float *out
) {
    g_ctx.job_kind = JOB_KIND_Q3_G32_GEMV;
    g_ctx.q3g_job.lo2_all       = lo2_all;
    g_ctx.q3g_job.hi1_all       = hi1_all;
    g_ctx.q3g_job.sc_all        = sc_all;
    g_ctx.q3g_job.rows          = rows;
    g_ctx.q3g_job.cols          = cols;
    g_ctx.q3g_job.out           = out;
    g_ctx.q3g_job.udma_mode     = 0u;
    g_ctx.q3g_job.udma_tile_cap = UDMA_DEFAULT_TILE_CAP;
    g_ctx.q3g_job.udma_status   = 0u;
    g_ctx.q3g_job.udma_flags    = 0u;
    dispatch_current_job();
}

static void dispatch_q3_gemv_udma(
    const uint8_t *lo2_all, const uint8_t *hi1_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, float *out, uint32_t udma_mode, uint32_t tile_cap,
    uint32_t *out_dm_status, uint32_t *out_sw_flags
) {
    g_ctx.job_kind = JOB_KIND_Q3_G32_UDMA;
    g_ctx.q3g_job.lo2_all       = lo2_all;
    g_ctx.q3g_job.hi1_all       = hi1_all;
    g_ctx.q3g_job.sc_all        = sc_all;
    g_ctx.q3g_job.rows          = rows;
    g_ctx.q3g_job.cols          = cols;
    g_ctx.q3g_job.out           = out;
    g_ctx.q3g_job.udma_mode     = udma_mode;
    g_ctx.q3g_job.udma_tile_cap = tile_cap ? tile_cap : UDMA_DEFAULT_TILE_CAP;
    g_ctx.q3g_job.udma_status   = 0u;
    g_ctx.q3g_job.udma_flags    = 0u;
    dispatch_current_job();
    if (out_dm_status) *out_dm_status |= g_ctx.q3g_job.udma_status;
    if (out_sw_flags)  *out_sw_flags  |= g_ctx.q3g_job.udma_flags;
}

static void dispatch_q3_gemv_maybe_udma(
    const uint8_t *lo2_all, const uint8_t *hi1_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, float *out
) {
    if (udma_runtime_ready() && udma_gemv_big_enough(rows, cols) && cols >= 512u && (cols & 511u) == 0u) {
        dispatch_q3_gemv_udma(lo2_all, hi1_all, sc_all, rows, cols, out, g_udma_default_mode, UDMA_DEFAULT_TILE_CAP, NULL, NULL);
    } else {
        dispatch_q3_gemv(lo2_all, hi1_all, sc_all, rows, cols, out);
    }
}

static void dispatch_q2_g32_gemv(
    const uint8_t *qs_all, const uint16_t *sc_all, uint32_t rows, uint32_t cols, float *out
) {
    g_ctx.job_kind = JOB_KIND_Q2_G32_GEMV;
    g_ctx.q2g_job.qs_all        = qs_all;
    g_ctx.q2g_job.sc_all        = sc_all;
    g_ctx.q2g_job.rows          = rows;
    g_ctx.q2g_job.cols          = cols;
    g_ctx.q2g_job.out           = out;
    g_ctx.q2g_job.udma_mode     = 0u;
    g_ctx.q2g_job.udma_tile_cap = UDMA_DEFAULT_TILE_CAP;
    g_ctx.q2g_job.udma_status   = 0u;
    g_ctx.q2g_job.udma_flags    = 0u;
    dispatch_current_job();
}

static void dispatch_q2_g32_gemv_udma(
    const uint8_t *qs_all, const uint16_t *sc_all, uint32_t rows, uint32_t cols,
    float *out, uint32_t udma_mode, uint32_t tile_cap, uint32_t *out_dm_status, uint32_t *out_sw_flags
) {
    g_ctx.job_kind = JOB_KIND_Q2_G32_UDMA;
    g_ctx.q2g_job.qs_all        = qs_all;
    g_ctx.q2g_job.sc_all        = sc_all;
    g_ctx.q2g_job.rows          = rows;
    g_ctx.q2g_job.cols          = cols;
    g_ctx.q2g_job.out           = out;
    g_ctx.q2g_job.udma_mode     = udma_mode;
    g_ctx.q2g_job.udma_tile_cap = tile_cap ? tile_cap : UDMA_DEFAULT_TILE_CAP;
    g_ctx.q2g_job.udma_status   = 0u;
    g_ctx.q2g_job.udma_flags    = 0u;
    dispatch_current_job();
    if (out_dm_status) *out_dm_status |= g_ctx.q2g_job.udma_status;
    if (out_sw_flags)  *out_sw_flags  |= g_ctx.q2g_job.udma_flags;
}

__attribute__((unused))
static void dispatch_q2_g32_gemv_maybe_udma(
    const uint8_t *qs_all, const uint16_t *sc_all, uint32_t rows, uint32_t cols, float *out
) {
    if (udma_runtime_ready() && udma_gemv_big_enough(rows, cols)) {
        dispatch_q2_g32_gemv_udma(qs_all, sc_all, rows, cols, out, g_udma_default_mode, UDMA_DEFAULT_TILE_CAP, NULL, NULL);
    } else {
        dispatch_q2_g32_gemv(qs_all, sc_all, rows, cols, out);
    }
}

static void dispatch_q2g32_trunk_gemv(
    const uint8_t *qs_all, const uint16_t *sc_all, uint32_t rows, uint32_t cols, float *out
) {
    g_ctx.job_kind = JOB_KIND_Q2_G32_TRUNK_GEMV;
    g_ctx.q2g_job.qs_all      = qs_all;
    g_ctx.q2g_job.sc_all      = sc_all;
    g_ctx.q2g_job.rows        = rows;
    g_ctx.q2g_job.cols        = cols;
    g_ctx.q2g_job.out         = out;
    g_ctx.q2g_job.udma_mode   = 0u;
    g_ctx.q2g_job.udma_status = 0u;
    g_ctx.q2g_job.udma_flags  = 0u;
    dispatch_current_job();
}

static void dispatch_q2g64_gemv(
    const uint8_t *qs_all, const uint16_t *sc_all, uint32_t rows, uint32_t cols, float *out
) {
    g_ctx.job_kind = JOB_KIND_Q2_G64_GEMV;
    g_ctx.q2g_job.qs_all = qs_all;
    g_ctx.q2g_job.sc_all = sc_all;
    g_ctx.q2g_job.rows   = rows;
    g_ctx.q2g_job.cols   = cols;
    g_ctx.q2g_job.out    = out;
    dispatch_current_job();
}

static inline uint32_t striped_vtcm_ready(void) {
    return (g_ctx.xb_lohi_st_vtcm != NULL && g_ctx.xb_q3_st_vtcm != NULL) ? 1u : 0u;
}

static inline void dispatch_q4_stripe_quant_xb(const float *x_all, uint32_t batch, uint32_t cols) {
    g_ctx.job_kind = JOB_KIND_Q4_STRIPE_QUANT_B;
    g_ctx.quant_job.src0 = x_all;
    g_ctx.quant_job.src1 = NULL;
    g_ctx.quant_job.cols = cols;
    g_ctx.quant_job.batch = batch;
    g_ctx.quant_job.had_log2 = 0u;
    g_ctx.quant_job.qmask = QMASK_Q4_STRIPE;
    dispatch_current_job();
}

static inline void dispatch_q4_stripe_gemm_b_mode(
    const uint8_t *qs_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out,
    uint32_t udma_mode, uint32_t tile_cap, uint32_t *out_dm_status, uint32_t *out_sw_flags
) {
    g_ctx.job_kind = (udma_mode != 0u) ? JOB_KIND_Q4_STRIPE_GEMM_B_UDMA : JOB_KIND_Q4_STRIPE_GEMM_B;
    g_ctx.gemm_b_job.qs_all = qs_all;
    g_ctx.gemm_b_job.sc_all = sc_all;
    g_ctx.gemm_b_job.rows = rows;
    g_ctx.gemm_b_job.cols = cols;
    g_ctx.gemm_b_job.batch = batch;
    g_ctx.gemm_b_job.out = out;
    g_ctx.gemm_b_job.udma_mode = udma_mode;
    g_ctx.gemm_b_job.udma_tile_cap = tile_cap;
    g_ctx.gemm_b_job.top2_mode = 0u;
    g_ctx.gemm_b_job.udma_status = 0u;
    g_ctx.gemm_b_job.udma_flags = 0u;
    dispatch_current_job();
    if (out_dm_status) *out_dm_status |= g_ctx.gemm_b_job.udma_status;
    if (out_sw_flags)  *out_sw_flags  |= g_ctx.gemm_b_job.udma_flags;
}

static inline void dispatch_q4_stripe_gemm_b(
    const uint8_t *qs_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out
) {
    uint32_t mode = (udma_runtime_ready()
        && udma_gemv_big_enough(rows, cols)
        && batch <= UDMA_MAX_GEMM_B
        && cols >= 256u
        && (cols & 255u) == 0u) ? g_udma_default_mode : 0u;
    dispatch_q4_stripe_gemm_b_mode(qs_all, sc_all, rows, cols, batch, out, mode, 0u, NULL, NULL);
}

static inline void dispatch_q4_stripe_gemm_b_top2_mode(
    const uint8_t *qs_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, aegon_top2_t *out_top2,
    uint32_t udma_mode, uint32_t tile_cap, uint32_t *out_dm_status, uint32_t *out_sw_flags
) {
    for (uint32_t tid = 0u; tid < MAX_WORKERS; tid++) {
        for (uint32_t t = 0u; t < batch; t++) aegon_top2_init(&g_ctx.thr_top2[tid][t]);
    }
    g_ctx.job_kind = (udma_mode != 0u) ? JOB_KIND_Q4_STRIPE_GEMM_B_UDMA : JOB_KIND_Q4_STRIPE_GEMM_B;
    g_ctx.gemm_b_job.qs_all = qs_all;
    g_ctx.gemm_b_job.sc_all = sc_all;
    g_ctx.gemm_b_job.rows = rows;
    g_ctx.gemm_b_job.cols = cols;
    g_ctx.gemm_b_job.batch = batch;
    g_ctx.gemm_b_job.out = NULL;
    g_ctx.gemm_b_job.udma_mode = udma_mode;
    g_ctx.gemm_b_job.udma_tile_cap = tile_cap;
    g_ctx.gemm_b_job.top2_mode = 1u;
    g_ctx.gemm_b_job.udma_status = 0u;
    g_ctx.gemm_b_job.udma_flags = 0u;
    dispatch_current_job();
    if (out_dm_status) *out_dm_status |= g_ctx.gemm_b_job.udma_status;
    if (out_sw_flags)  *out_sw_flags  |= g_ctx.gemm_b_job.udma_flags;
    for (uint32_t t = 0u; t < batch; t++) {
        aegon_top2_t merged = g_ctx.thr_top2[0][t];
        for (uint32_t tid = 1u; tid < g_ctx.n_threads; tid++) {
            aegon_top2_merge(&merged, &g_ctx.thr_top2[tid][t]);
        }
        out_top2[t] = merged;
    }
}

static inline void dispatch_q4_stripe_gemm_b_top2(
    const uint8_t *qs_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, aegon_top2_t *out_top2
) {
    uint32_t mode = (udma_runtime_ready()
        && udma_gemv_big_enough(rows, cols)
        && batch <= UDMA_MAX_GEMM_B
        && cols >= 256u
        && (cols & 255u) == 0u) ? g_udma_default_mode : 0u;
    dispatch_q4_stripe_gemm_b_top2_mode(qs_all, sc_all, rows, cols, batch, out_top2, mode, 0u, NULL, NULL);
}

static inline void dispatch_q3_stripe_quant_xb(const float *x_all, uint32_t batch, uint32_t cols, uint32_t had_log2) {
    g_ctx.job_kind = JOB_KIND_Q3_STRIPE_QUANT_B;
    g_ctx.quant_job.src0 = x_all;
    g_ctx.quant_job.src1 = NULL;
    g_ctx.quant_job.cols = cols;
    g_ctx.quant_job.batch = batch;
    g_ctx.quant_job.had_log2 = had_log2;
    g_ctx.quant_job.qmask = QMASK_Q3_STRIPE;
    dispatch_current_job();
}

static inline void dispatch_q3_stripe_gemm_b_mode(
    const uint8_t *lo2_all, const uint8_t *hi1_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out,
    uint32_t udma_mode, uint32_t tile_cap, uint32_t *out_dm_status, uint32_t *out_sw_flags
) {
    g_ctx.job_kind = (udma_mode != 0u) ? JOB_KIND_Q3_STRIPE_GEMM_B_UDMA : JOB_KIND_Q3_STRIPE_GEMM_B;
    g_ctx.q3_gemm_b_job.lo2_all = lo2_all;
    g_ctx.q3_gemm_b_job.hi1_all = hi1_all;
    g_ctx.q3_gemm_b_job.sc_all  = sc_all;
    g_ctx.q3_gemm_b_job.rows    = rows;
    g_ctx.q3_gemm_b_job.cols    = cols;
    g_ctx.q3_gemm_b_job.batch   = batch;
    g_ctx.q3_gemm_b_job.out     = out;
    g_ctx.q3_gemm_b_job.udma_mode = udma_mode;
    g_ctx.q3_gemm_b_job.udma_tile_cap = tile_cap ? tile_cap : UDMA_DEFAULT_TILE_CAP;
    g_ctx.q3_gemm_b_job.udma_status = 0u;
    g_ctx.q3_gemm_b_job.udma_flags  = 0u;
    dispatch_current_job();
    if (out_dm_status) *out_dm_status |= g_ctx.q3_gemm_b_job.udma_status;
    if (out_sw_flags)  *out_sw_flags  |= g_ctx.q3_gemm_b_job.udma_flags;
}

static inline void dispatch_q3_stripe_gemm_b(
    const uint8_t *lo2_all, const uint8_t *hi1_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out
) {
    uint32_t mode = (udma_runtime_ready()
        && udma_gemv_big_enough(rows, cols)
        && batch <= UDMA_MAX_GEMM_B
        && cols >= 512u
        && (cols & 511u) == 0u) ? g_udma_default_mode : 0u;
    dispatch_q3_stripe_gemm_b_mode(lo2_all, hi1_all, sc_all, rows, cols, batch, out, mode, UDMA_DEFAULT_TILE_CAP, NULL, NULL);
}

static inline void dispatch_q4_stripe_glu_b_mode(
    const uint8_t *gate_qs, const uint16_t *gate_sc,
    const uint8_t *up_qs,   const uint16_t *up_sc,
    uint32_t rows, uint32_t cols, uint32_t batch,
    uint32_t is_silu, uint32_t dst_dtype, uint32_t dst_had_log2,
    uint32_t dst_striped, uint32_t dst_b1_plain,
    uint32_t udma_mode, uint32_t *out_dm_status, uint32_t *out_sw_flags
) {
    uint32_t dst_t_off = (!dst_b1_plain && dst_dtype == MAT_DTYPE_Q4_G32) ? 16u : 0u;
    g_ctx.job_kind = (udma_mode != 0u) ? JOB_KIND_Q4_STRIPE_GLU_B_UDMA : JOB_KIND_Q4_STRIPE_GLU_B;
    g_ctx.glu_job.gate_qs      = gate_qs;
    g_ctx.glu_job.gate_sc      = gate_sc;
    g_ctx.glu_job.up_qs        = up_qs;
    g_ctx.glu_job.up_sc        = up_sc;
    g_ctx.glu_job.rows         = rows;
    g_ctx.glu_job.cols         = cols;
    g_ctx.glu_job.batch        = batch;
    g_ctx.glu_job.is_silu      = is_silu;
    g_ctx.glu_job.dst_dtype    = dst_dtype;
    g_ctx.glu_job.dst_had_log2 = dst_had_log2;
    g_ctx.glu_job.dst_t_off    = dst_t_off;
    g_ctx.glu_job.dst_striped  = dst_striped;
    g_ctx.glu_job.dst_b1_plain = dst_b1_plain;
    g_ctx.glu_job.udma_mode    = udma_mode;
    g_ctx.glu_job.udma_status  = 0u;
    g_ctx.glu_job.udma_flags   = 0u;
    dispatch_current_job();
    hvx_glu_commit_dst_batch_ex(rows >> 5, batch, dst_dtype, dst_t_off, dst_striped, dst_b1_plain);
    if (out_dm_status) *out_dm_status |= g_ctx.glu_job.udma_status;
    if (out_sw_flags)  *out_sw_flags  |= g_ctx.glu_job.udma_flags;
}

static inline void dispatch_q4_stripe_glu_b(
    const uint8_t *gate_qs, const uint16_t *gate_sc,
    const uint8_t *up_qs,   const uint16_t *up_sc,
    uint32_t rows, uint32_t cols, uint32_t batch,
    uint32_t is_silu, uint32_t dst_dtype, uint32_t dst_had_log2,
    uint32_t dst_striped, uint32_t dst_b1_plain
) {
    uint32_t mode = (udma_runtime_ready()
        && batch <= UDMA_MAX_GEMM_B
        && cols >= 256u
        && (cols & 255u) == 0u) ? g_udma_default_mode : 0u;
    dispatch_q4_stripe_glu_b_mode(
        gate_qs, gate_sc, up_qs, up_sc, rows, cols, batch,
        is_silu, dst_dtype, dst_had_log2, dst_striped, dst_b1_plain, mode, NULL, NULL
    );
}

static inline void dispatch_q3_stripe_glu_b_mode(
    const uint8_t *gate_lo2, const uint8_t *gate_hi1, const uint16_t *gate_sc,
    const uint8_t *up_lo2,   const uint8_t *up_hi1,   const uint16_t *up_sc,
    uint32_t rows, uint32_t cols, uint32_t batch,
    uint32_t is_silu, uint32_t dst_dtype, uint32_t dst_had_log2,
    uint32_t dst_striped, uint32_t dst_b1_plain,
    uint32_t udma_mode, uint32_t *out_dm_status, uint32_t *out_sw_flags
) {
    uint32_t dst_t_off = (!dst_b1_plain && dst_dtype == MAT_DTYPE_Q3_G32) ? 16u : 0u;
    g_ctx.job_kind = (udma_mode != 0u) ? JOB_KIND_Q3_STRIPE_GLU_B_UDMA : JOB_KIND_Q3_STRIPE_GLU_B;
    g_ctx.q3_glu_job.gate_lo2     = gate_lo2;
    g_ctx.q3_glu_job.gate_hi1     = gate_hi1;
    g_ctx.q3_glu_job.gate_sc      = gate_sc;
    g_ctx.q3_glu_job.up_lo2       = up_lo2;
    g_ctx.q3_glu_job.up_hi1       = up_hi1;
    g_ctx.q3_glu_job.up_sc        = up_sc;
    g_ctx.q3_glu_job.rows         = rows;
    g_ctx.q3_glu_job.cols         = cols;
    g_ctx.q3_glu_job.batch        = batch;
    g_ctx.q3_glu_job.is_silu      = is_silu;
    g_ctx.q3_glu_job.dst_dtype    = dst_dtype;
    g_ctx.q3_glu_job.dst_had_log2 = dst_had_log2;
    g_ctx.q3_glu_job.dst_t_off    = dst_t_off;
    g_ctx.q3_glu_job.dst_striped  = dst_striped;
    g_ctx.q3_glu_job.dst_b1_plain = dst_b1_plain;
    g_ctx.q3_glu_job.udma_mode    = udma_mode;
    g_ctx.q3_glu_job.udma_status  = 0u;
    g_ctx.q3_glu_job.udma_flags   = 0u;
    dispatch_current_job();
    hvx_glu_commit_dst_batch_ex(rows >> 5, batch, dst_dtype, dst_t_off, dst_striped, dst_b1_plain);
    if (out_dm_status) *out_dm_status |= g_ctx.q3_glu_job.udma_status;
    if (out_sw_flags)  *out_sw_flags  |= g_ctx.q3_glu_job.udma_flags;
}

static inline void dispatch_q3_stripe_glu_b(
    const uint8_t *gate_lo2, const uint8_t *gate_hi1, const uint16_t *gate_sc,
    const uint8_t *up_lo2,   const uint8_t *up_hi1,   const uint16_t *up_sc,
    uint32_t rows, uint32_t cols, uint32_t batch,
    uint32_t is_silu, uint32_t dst_dtype, uint32_t dst_had_log2,
    uint32_t dst_striped, uint32_t dst_b1_plain
) {
    uint32_t mode = (udma_runtime_ready()
        && batch <= UDMA_MAX_GEMM_B
        && cols >= 512u
        && (cols & 511u) == 0u) ? g_udma_default_mode : 0u;
    dispatch_q3_stripe_glu_b_mode(
        gate_lo2, gate_hi1, gate_sc, up_lo2, up_hi1, up_sc, rows, cols, batch,
        is_silu, dst_dtype, dst_had_log2, dst_striped, dst_b1_plain, mode, NULL, NULL
    );
}

static inline void dispatch_mat_gemv(
    uint32_t dtype,
    const uint8_t *qs, const uint8_t *hi, const uint16_t *sc,
    uint32_t rows, uint32_t cols, float *out
) {
    if (dtype == MAT_DTYPE_Q2_G64) {
        dispatch_q2g64_gemv(qs, sc, rows, cols, out);
    } else if (dtype == MAT_DTYPE_Q2_G32) {
        dispatch_q2g32_trunk_gemv(qs, sc, rows, cols, out);
    } else if (dtype == MAT_DTYPE_Q3_G32) {
        dispatch_q3_gemv_maybe_udma(qs, hi, sc, rows, cols, out);
    } else {
        dispatch_q4_gemv_maybe_udma(qs, sc, rows, cols, 0, out);
    }
}

static inline void dispatch_mat_gemv_ex(
    uint32_t dtype, uint32_t striped,
    const uint8_t *qs, const uint8_t *hi, const uint16_t *sc,
    uint32_t rows, uint32_t cols, float *out
) {
    if (striped) {
        if (dtype == MAT_DTYPE_Q3_G32) {
            dispatch_q3_stripe_gemm_b(qs, hi, sc, rows, cols, 1u, out);
            return;
        }
        if (dtype == MAT_DTYPE_Q4_G32) {
            dispatch_q4_stripe_gemm_b(qs, sc, rows, cols, 1u, out);
            return;
        }
    }
    dispatch_mat_gemv(dtype, qs, hi, sc, rows, cols, out);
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
    g_ctx.quant_job.batch = 1u;
    g_ctx.quant_job.had_log2 = 0u;
    g_ctx.quant_job.qmask = QMASK_Q4;
    dispatch_current_job();
}

static void dispatch_quant_act_ex(const float *x, uint32_t cols, uint32_t qmask, uint32_t had_log2) {
    if (qmask == QMASK_Q4 && had_log2 == 0u) {
        dispatch_quant_act(x, cols);
        return;
    }
    if (qmask == QMASK_Q4_STRIPE && had_log2 == 0u) {
        dispatch_q4_stripe_quant_xb(x, 1u, cols);
        return;
    }
    if (qmask == QMASK_Q3_STRIPE) {
        dispatch_q3_stripe_quant_xb(x, 1u, cols, had_log2);
        return;
    }
    g_ctx.quant_job.src0 = x;
    g_ctx.quant_job.src1 = NULL;
    g_ctx.quant_job.cols = cols;
    g_ctx.quant_job.batch = 1u;
    g_ctx.quant_job.had_log2 = had_log2;
    g_ctx.quant_job.qmask = qmask;
    if (qmask == QMASK_Q2_G64) {
        g_ctx.job_kind = JOB_KIND_QUANT_Q2_G64;
    } else if (qmask == QMASK_Q2_G32) {
        g_ctx.job_kind = JOB_KIND_QUANT_Q2_G32;
    } else if (qmask == QMASK_Q3) {
        g_ctx.job_kind = JOB_KIND_QUANT_Q3;
    } else {
        g_ctx.job_kind = JOB_KIND_QUANT_MULTI;
    }
    dispatch_current_job();
}

static void dispatch_glu_quant_ex_st(
    const float *gate, const float *up, uint32_t cols,
    uint32_t is_silu, uint32_t dst_dtype, uint32_t had_log2, uint32_t dst_striped
) {
    g_ctx.quant_job.src0 = gate;
    g_ctx.quant_job.src1 = up;
    g_ctx.quant_job.cols = cols;
    g_ctx.quant_job.batch = 1u;
    g_ctx.quant_job.had_log2 = had_log2;
    g_ctx.quant_job.qmask = qmask_for_mat(dst_dtype, dst_striped);
    if (dst_striped != 0u) {
        g_ctx.job_kind = is_silu ? JOB_KIND_SWIGLU_MULTI : JOB_KIND_GEGLU_MULTI;
    } else if (dst_dtype == MAT_DTYPE_Q2_G64) {
        g_ctx.job_kind = is_silu ? JOB_KIND_SWIGLU_QUANT_Q2G64 : JOB_KIND_GEGLU_QUANT_Q2G64;
    } else if (dst_dtype == MAT_DTYPE_Q2_G32) {
        g_ctx.job_kind = is_silu ? JOB_KIND_SWIGLU_QUANT_Q2G32 : JOB_KIND_GEGLU_QUANT_Q2G32;
    } else if (dst_dtype == MAT_DTYPE_Q3_G32) {
        g_ctx.job_kind = is_silu ? JOB_KIND_SWIGLU_QUANT_Q3 : JOB_KIND_GEGLU_QUANT_Q3;
    } else if (had_log2 == 0u) {
        g_ctx.job_kind = is_silu ? JOB_KIND_SWIGLU_QUANT : JOB_KIND_GEGLU_QUANT;
    } else {
        g_ctx.job_kind = is_silu ? JOB_KIND_SWIGLU_MULTI : JOB_KIND_GEGLU_MULTI;
    }
    dispatch_current_job();
}

static inline void dispatch_glu_quant_ex(
    const float *gate, const float *up, uint32_t cols,
    uint32_t is_silu, uint32_t dst_dtype, uint32_t had_log2
) {
    dispatch_glu_quant_ex_st(gate, up, cols, is_silu, dst_dtype, had_log2, 0u);
}

static void dispatch_geglu_f32_b(float *gate_io, const float *up_src, uint32_t batch, uint32_t cols) {
    g_ctx.job_kind = JOB_KIND_GEGLU_F32_B;
    g_ctx.geglu_f32_job.gate_io = gate_io;
    g_ctx.geglu_f32_job.up_src  = up_src;
    g_ctx.geglu_f32_job.batch   = batch;
    g_ctx.geglu_f32_job.cols    = cols;
    dispatch_current_job();
}

static void dispatch_norm_fuse_b_ex(
    float *h_b, const float *add_src, const float *post_nw,
    const float *pre_nw, float *norm_out,
    float eps, float layer_scalar, uint32_t batch, uint32_t cols, uint32_t do_quant_qmask, uint32_t had_log2
) {
    g_ctx.job_kind = JOB_KIND_NORM_FUSE_B;
    g_ctx.norm_fuse_job.h_b = h_b;
    g_ctx.norm_fuse_job.add_src = add_src;
    g_ctx.norm_fuse_job.post_nw = post_nw;
    g_ctx.norm_fuse_job.pre_nw = pre_nw;
    g_ctx.norm_fuse_job.norm_out = norm_out;
    g_ctx.norm_fuse_job.eps = eps;
    g_ctx.norm_fuse_job.layer_scalar = layer_scalar;
    g_ctx.norm_fuse_job.batch = batch;
    g_ctx.norm_fuse_job.cols = cols;
    g_ctx.norm_fuse_job.do_quant = do_quant_qmask;
    g_ctx.norm_fuse_job.had_log2 = had_log2;
    dispatch_current_job();
}

// Fast single-thread L1D-hot HVX pass: h = (h + [post_norm(add_src)]) * layer_scalar, returning sum(h^2).
// Avoids intermediate norm_buf round-trips AND avoids extra worker-pool barriers when do_quant == 0!
static float hvx_norm_res_scale_l1(
    float *h, const float *add_src, const float *post_nw,
    float eps, float layer_scalar, uint32_t cols, uint32_t need_ss
) {
    uint32_t nv = cols >> 5;
    HVX_Vector *hv = (HVX_Vector *)h;
    HVX_Vector v_zero = Q6_V_vzero();
    uint32_t do_lsc = (layer_scalar != 1.0f);
    HVX_Vector v_lsc = hvx_splat_f32(layer_scalar);
    HVX_Vector ss_h = v_zero;

    if (add_src && post_nw) {
        const HVX_Vector *av = (const HVX_Vector *)add_src;
        HVX_Vector ss_a = v_zero;
        for (uint32_t i = 0; i < nv; i++) {
            HVX_Vector ai = av[i];
            ss_a = Q6_Vqf32_vadd_Vqf32Vqf32(ss_a, Q6_Vqf32_vmpy_VsfVsf(ai, ai));
        }
        HVX_Vector v_inv = hvx_splat_f32(1.0f / dsp_sqrtf(hvx_reduce_qf32_scalar(ss_a) / (float)cols + eps));
        if ((((uintptr_t)post_nw) & 127u) == 0u) {
            const HVX_Vector *pw = (const HVX_Vector *)post_nw;
            for (uint32_t i = 0; i < nv; i++) {
                HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(av[i], v_inv));
                HVX_Vector nrm = Q6_Vqf32_vmpy_VsfVsf(xi, pw[i]);
                HVX_Vector hn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(nrm, hv[i]));
                if (do_lsc) hn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hn, v_lsc));
                hv[i] = hn;
                if (need_ss) ss_h = Q6_Vqf32_vadd_Vqf32Vqf32(ss_h, Q6_Vqf32_vmpy_VsfVsf(hn, hn));
            }
        } else {
            for (uint32_t i = 0; i < nv; i++) {
                HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(av[i], v_inv));
                HVX_Vector wi = hvx_load_unaligned(post_nw + (i << 5));
                HVX_Vector nrm = Q6_Vqf32_vmpy_VsfVsf(xi, wi);
                HVX_Vector hn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(nrm, hv[i]));
                if (do_lsc) hn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hn, v_lsc));
                hv[i] = hn;
                if (need_ss) ss_h = Q6_Vqf32_vadd_Vqf32Vqf32(ss_h, Q6_Vqf32_vmpy_VsfVsf(hn, hn));
            }
        }
    } else if (add_src) {
        const HVX_Vector *av = (const HVX_Vector *)add_src;
        for (uint32_t i = 0; i < nv; i++) {
            HVX_Vector hn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(hv[i], av[i]));
            if (do_lsc) hn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hn, v_lsc));
            hv[i] = hn;
            if (need_ss) ss_h = Q6_Vqf32_vadd_Vqf32Vqf32(ss_h, Q6_Vqf32_vmpy_VsfVsf(hn, hn));
        }
    } else if (do_lsc) {
        for (uint32_t i = 0; i < nv; i++) {
            HVX_Vector hn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hv[i], v_lsc));
            hv[i] = hn;
            if (need_ss) ss_h = Q6_Vqf32_vadd_Vqf32Vqf32(ss_h, Q6_Vqf32_vmpy_VsfVsf(hn, hn));
        }
    } else if (need_ss) {
        for (uint32_t i = 0; i < nv; i++) {
            HVX_Vector hn = hv[i];
            ss_h = Q6_Vqf32_vadd_Vqf32Vqf32(ss_h, Q6_Vqf32_vmpy_VsfVsf(hn, hn));
        }
    }
    return need_ss ? hvx_reduce_qf32_scalar(ss_h) : 0.0f;
}

// Fused decode [post_norm(add_src) -> h = (h + delta)*lsc] + [pre_norm(h)] + optional FWHT -> 4-thread quant (1 barrier!)
static void dispatch_norm_res_quant_ex(
    float *h, const float *add_src, const float *post_nw,
    const float *pre_nw, float *norm_out,
    float eps, float layer_scalar, uint32_t cols, uint32_t quant_qmask, uint32_t had_log2
) {
    float inv_post = 1.0f;
    float inv_pre = 1.0f;
    if (pre_nw) {
        // Thread 0 fuses residual update + sum(h^2) in L1D, then 4 HVX threads run pre_norm + FWHT + quant in 1 barrier!
        float ss = hvx_norm_res_scale_l1(h, add_src, post_nw, eps, layer_scalar, cols, 1u);
        inv_pre = 1.0f / dsp_sqrtf(ss / (float)cols + eps);
        g_ctx.norm_rq_job.add_src = NULL;
        g_ctx.norm_rq_job.post_nw = NULL;
        g_ctx.norm_rq_job.layer_scalar = 1.0f;
    } else {
        // No pre_nw: compute only inv_post (if post_nw) and let all 4 threads run post_norm+res+lsc+FWHT+quant in 1 barrier!
        if (add_src && post_nw) {
            uint32_t nv = cols >> 5;
            const HVX_Vector *av = (const HVX_Vector *)add_src;
            HVX_Vector ss_a = Q6_V_vzero();
            for (uint32_t i = 0; i < nv; i++) {
                HVX_Vector ai = av[i];
                ss_a = Q6_Vqf32_vadd_Vqf32Vqf32(ss_a, Q6_Vqf32_vmpy_VsfVsf(ai, ai));
            }
            inv_post = 1.0f / dsp_sqrtf(hvx_reduce_qf32_scalar(ss_a) / (float)cols + eps);
        }
        g_ctx.norm_rq_job.add_src = add_src;
        g_ctx.norm_rq_job.post_nw = post_nw;
        g_ctx.norm_rq_job.layer_scalar = layer_scalar;
    }
    g_ctx.job_kind = JOB_KIND_NORM_RES_QUANT;
    g_ctx.norm_rq_job.h = h;
    g_ctx.norm_rq_job.pre_nw = pre_nw;
    g_ctx.norm_rq_job.norm_out = norm_out;
    g_ctx.norm_rq_job.inv_post = inv_post;
    g_ctx.norm_rq_job.inv_pre = inv_pre;
    g_ctx.norm_rq_job.cols = cols;
    g_ctx.norm_rq_job.quant_mode = quant_qmask;
    g_ctx.norm_rq_job.had_log2 = had_log2;
    dispatch_current_job();
}

static void dispatch_f32_gemm_ab_b(
    const float *w_alpha, const float *w_beta, const float *x_b,
    float *alpha_out, float *beta_out,
    uint32_t n_vh, uint32_t hs, uint32_t batch, uint32_t out_stride
) {
    g_ctx.job_kind = JOB_KIND_F32_GEMM_AB_B;
    g_ctx.f32_ab_job.w_alpha = w_alpha;
    g_ctx.f32_ab_job.w_beta = w_beta;
    g_ctx.f32_ab_job.x_b = x_b;
    g_ctx.f32_ab_job.alpha_out = alpha_out;
    g_ctx.f32_ab_job.beta_out = beta_out;
    g_ctx.f32_ab_job.n_vh = n_vh;
    g_ctx.f32_ab_job.hs = hs;
    g_ctx.f32_ab_job.batch = batch;
    g_ctx.f32_ab_job.out_stride = out_stride;
    dispatch_current_job();
}

#define UDMA_MIN_F32_BYTES (2048u * 1024u)
static void dispatch_f32_gemv(
    const float *mat0, const float *mat1, const float *x,
    float *out0, float *out1, uint32_t rows, uint32_t cols
) {
    uint32_t use_udma = mat1 == NULL && rows * cols * 4u >= UDMA_MIN_F32_BYTES && (cols & 31u) == 0u
        && cols * 8u <= UDMA_SLOT_BYTES && ((((uintptr_t)mat0) | ((uintptr_t)x)) & 127u) == 0u
        && udma_runtime_ready();
    g_ctx.job_kind = use_udma ? JOB_KIND_F32_GEMV_UDMA : JOB_KIND_F32_GEMV;
    g_ctx.f32_gemv_job.mat0 = mat0;
    g_ctx.f32_gemv_job.mat1 = mat1;
    g_ctx.f32_gemv_job.x = x;
    g_ctx.f32_gemv_job.out0 = out0;
    g_ctx.f32_gemv_job.out1 = out1;
    g_ctx.f32_gemv_job.rows = rows;
    g_ctx.f32_gemv_job.cols = cols;
    dispatch_current_job();
}

static void dispatch_hc_sigmoid_mix(
    const float *up_buf, const float *hc_norm_buf, float *mixed_out,
    uint32_t hs, uint32_t hc, float inv_hc
) {
    g_ctx.job_kind = JOB_KIND_HC_SIGMOID_MIX;
    g_ctx.hc_mix_job.up_buf = up_buf;
    g_ctx.hc_mix_job.hc_norm_buf = hc_norm_buf;
    g_ctx.hc_mix_job.mixed_out = mixed_out;
    g_ctx.hc_mix_job.hs = hs;
    g_ctx.hc_mix_job.hc = hc;
    g_ctx.hc_mix_job.batch = 1u;
    g_ctx.hc_mix_job.inv_hc = inv_hc;
    dispatch_current_job();
}

static void dispatch_hc_sigmoid_mix_b(
    const float *up_buf, const float *hc_norm_buf, float *mixed_out,
    uint32_t hs, uint32_t hc, uint32_t batch, float inv_hc
) {
    g_ctx.job_kind = JOB_KIND_HC_SIGMOID_MIX_B;
    g_ctx.hc_mix_job.up_buf = up_buf;
    g_ctx.hc_mix_job.hc_norm_buf = hc_norm_buf;
    g_ctx.hc_mix_job.mixed_out = mixed_out;
    g_ctx.hc_mix_job.hs = hs;
    g_ctx.hc_mix_job.hc = hc;
    g_ctx.hc_mix_job.batch = batch;
    g_ctx.hc_mix_job.inv_hc = inv_hc;
    dispatch_current_job();
}

static uint32_t vote_turbo_power(void) {
    if (!HAP_power_set) return 0;
    uint32_t ok_mask = 0;
    void *ctx = (void *)&g_ctx;

    // 0. HAP_power_set_apptype (type = 3, HAP_POWER_COMPUTE_CLIENT_CLASS = 2) FIRST!
    struct {
        uint32_t type;
        uint32_t _pad;
        uint32_t apptype;
        uint32_t _pad2;
    } req_app = { 3u, 0u, 2u, 0u };
    if (HAP_power_set(ctx, &req_app) == 0) ok_mask |= 8u;

    // 1. HAP_power_set_mips_bw (type = 1) — exact Hexagon ABI with uint8_t booleans!
    // bwBytePerSec MUST land at offset +24 (NOT +32!).
    typedef struct {
        uint32_t type;                 // +0
        uint32_t _union_pad;           // +4
        uint8_t  set_mips;             // +8
        uint32_t mipsPerThread;        // +12
        uint32_t mipsTotal;            // +16
        uint8_t  set_bus_bw;           // +20
        uint64_t bwBytePerSec;         // +24
        uint16_t busbwUsagePercentage; // +32
        uint8_t  set_latency;          // +34
        int32_t  latency;              // +36
    } hap_req_bw_t;
    _Static_assert(__builtin_offsetof(hap_req_bw_t, bwBytePerSec) == 24, "HAP_power_set_mips_bw bwBytePerSec must be at offset +24");
    _Static_assert(__builtin_offsetof(hap_req_bw_t, busbwUsagePercentage) == 32, "HAP_power_set_mips_bw busbwUsagePercentage must be at offset +32");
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
    req_bw.set_latency = 1u;
    req_bw.latency = 100;
    if (HAP_power_set(ctx, &req_bw) == 0) ok_mask |= 1u;

    // 2. HAP_power_set_HVX (type = 2)
    struct { uint32_t type; uint32_t _union_pad; uint32_t power_up; uint32_t _pad2; } req_hvx = { 2u, 0u, 1u, 0u };
    if (HAP_power_set(ctx, &req_hvx) == 0) ok_mask |= 2u;

    // 3. HAP_power_set_DCVS_v2 (type = 6, optional — some v75 CDSP firmwares satisfy
    //    Turbo clocks & 60 GB/s bus votes directly via apptype + mips_bw + HVX above).
    typedef struct {
        uint32_t type;             // +0
        uint32_t _union_pad;       // +4
        uint8_t  dcvs_enable;      // +8
        uint32_t dcvs_option;      // +12
        uint8_t  set_latency;      // +16
        uint32_t latency;          // +20
        uint8_t  set_dcvs_params;  // +24
        uint32_t target_corner;    // +28
        uint32_t min_corner;       // +32
        uint32_t max_corner;       // +36
        uint32_t _extra[16];
    } hap_req_dcvs_v2_t;
    hap_req_dcvs_v2_t req_dcvs;
    __builtin_memset(&req_dcvs, 0, sizeof(req_dcvs));
    req_dcvs.type = 6u;
    req_dcvs.dcvs_enable = 1u;
    req_dcvs.dcvs_option = 4u; // HAP_DCVS_V2_PERFORMANCE_MODE
    req_dcvs.set_latency = 1u;
    req_dcvs.latency = 100u;
    req_dcvs.set_dcvs_params = 1u;
    req_dcvs.target_corner = 0xA0u;
    req_dcvs.min_corner = 0x90u;
    req_dcvs.max_corner = 0xA0u;
    if (HAP_power_set(ctx, &req_dcvs) == 0) ok_mask |= 4u;

    return ok_mask;
}

// Apply optional op_init UDMA toggle (0=off, 1=enable src_bypass=1, 2=enable src_bypass=0).
// Runs a bounded 1D self-probe across all HVX threads (reusing JOB_KIND_UDMA_PROBE subtest 0)
// on a DSP-side DDR buffer cleaned via dccleaninva+syncht before DMA. Never hangs; never enables on fail.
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

// DDR-resident UDMA descriptor pool (4 threads x 16 slots x 32 B), 64B aligned so threads never share a cache line.
static udma_desc_slot_t g_udma_desc_ddr[4u * UDMA_DESC_SLOTS_PER_THR] __attribute__((aligned(64)));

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
    // Keep ping-pong quantization banks in L1D/L2-cached SRAM (2 * 24 KB total, 100% L1/L2 resident)
    // so fused GEMV+GLU+Quant writes into bank (1 - cur) with zero data races!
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
    // 32-token batched prefill activations in VTCM (+320 KB .. +836 KB, 516 KB)
    g_ctx.xb_lohi_vtcm = (int8_t *)(base + VTCM_XB_LOHI_OFF);
    // UDMA descriptors MUST be in DDR: dmstart on a VTCM descriptor kills the unsigned PD (S24 Ultra, measured).
    g_ctx.udma_desc_vtcm = g_udma_desc_ddr;
    g_ctx.udma_buf_vtcm  = (uint8_t *)(base + VTCM_UDMA_BUF_OFF);
    // 32-token batched Q3_G32 / Q2_G32 prefill activations in VTCM @ +2048 KB (516 KB)
    g_ctx.xb_q3_vtcm = (int8_t *)(base + VTCM_XB_Q3_OFF);
    // 32-token batched Q2_G64 prefill activations in VTCM @ +2688 KB (516 KB, base VTCM used = 3204 KB <= 4 MB!)
    g_ctx.xb_q2g64_vtcm = (int8_t *)(base + VTCM_XB_Q2G64_OFF);
    // Optional word-striped Q4/Q3 activation VTCM regions @ +3264 KB .. +4356 KB (NULL if VTCM < VTCM_STRIPE_END_BYTES)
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
            // Driver/legacy callers (e.g. lm_head decode) automatically follow AEGON_HVX_UDMA when probed OK.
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
    // Q3_G32 mixed-precision descriptors (q3_mask bit 0=q,1=k,2=v,3=o,4=gate,5=up,6=down,7=ple_gate,8=ple_proj)
    uint32_t q3_mask;
    uint32_t q_hi_off;
    uint32_t k_hi_off;
    uint32_t v_hi_off;
    uint32_t o_hi_off;
    uint32_t gate_hi_off;
    uint32_t up_hi_off;
    uint32_t down_hi_off;
    uint32_t ple_gate_hi_off;
    uint32_t ple_proj_hi_off;
    // Sub-3-bit Q2 + Hadamard extensions:
    // mat_dtypes: 2 bits/slot (0=Q4,1=Q3,2=Q2_G32,3=Q2_G64) for slots 0=q,1=k,2=v,3=o,4=gate,5=up,6=down,7=ple_gate,8=ple_proj
    // had_log2_pack: 4 bits/group: [3:0]=qkv, [7:4]=o, [11:8]=gu, [15:12]=down, [19:16]=ple_gate, [23:20]=ple_proj
    uint32_t mat_dtypes;
    uint32_t had_log2_pack;
} layer_desc_t;
_Static_assert(sizeof(layer_desc_t) == 192, "layer_desc_t ABI size mismatch with Rust LayerDesc");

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
    uint32_t sliding_window;
    uint32_t kv_format;          // KV_FMT_F16 (1) or KV_FMT_Q8 (2)
    layer_desc_t layers[MAX_SLAB_LAYERS];
} slab_desc_t;
_Static_assert(sizeof(slab_desc_t) == 48u + MAX_SLAB_LAYERS * 192u,
               "slab_desc_t ABI size mismatch with Rust SlabDesc");

// in[0]: slab_buf (or 4-byte dummy when sd->slab_dsp_va != 0 via remote_mem_map)
// in[1]: slab_desc_t
// in[2]: aux_buf [cos_s(128), sin_s(128), cos_f(256), sin_f(256), ple_slab(num_layers * ple_dim)]
// in[3]: h_in[hidden_size] (float)
// out[0]: h_out[hidden_size] (float)
// out[1]: kv_buf (or 4-byte dummy when sd->kv_dsp_va != 0 via remote_mem_map)
// out[2]: uint64_t[11] { cycles, utimer_ticks, layers_run, status, sub-op ticks[7] }
static inline int gemma4_slab_check_striped(const slab_desc_t *sd) {
    if (sd->num_layers > MAX_SLAB_LAYERS) return -2;
    if (sd->kv_format != KV_FMT_F16 && sd->kv_format != KV_FMT_Q8) return -2;
    uint32_t cap_lim = kv_max_capacity_for_fmt(sd->kv_format);
    for (uint32_t li = 0u; li < sd->num_layers; li++) {
        const layer_desc_t *L = &sd->layers[li];
        if ((L->mat_dtypes & MAT_STRIPE_MASK_ALL) != 0u && !striped_vtcm_ready()) {
            return -2;
        }
        if (L->kv_capacity == 0u || L->kv_capacity > cap_lim) return -2;
        if (L->head_dim < 64u || L->head_dim > 512u || (L->head_dim & 63u) != 0u) return -2;
        if (sd->kv_format == KV_FMT_Q8 && !kv_q8_valid_hd(L->head_dim)) return -2;
    }
    return 0;
}

static void run_gemma4_slab_b1_body(
    const uint8_t *slab,
    const slab_desc_t *sd,
    uint32_t pos,
    const float *cos_s,
    const float *sin_s,
    const float *cos_f,
    const float *sin_f,
    const float *ple_slab,
    uint8_t *kv_buf,
    uint64_t sub_ticks[7]
) {
    uint32_t hs = sd->hidden_size;
    uint32_t inter = sd->intermediate_size;
    uint32_t n_heads = sd->num_heads;
    uint32_t n_kv = sd->num_kv_heads;
    uint32_t ple_dim = sd->ple_dim;
    float eps = sd->rms_norm_eps;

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

    uint64_t acc_qkv = 0, acc_attn = 0, acc_o = 0, acc_gu = 0, acc_geglu = 0, acc_down = 0, acc_ple = 0;

    (void)norm_buf;
    if (sd->num_layers > 0u) {
        const layer_desc_t *L0 = &sd->layers[0];
        uint32_t md0 = L0->mat_dtypes;
        uint32_t qm0 = qmask_for_mat(mat_dtype_at(md0, 0u), mat_is_striped(md0, 0u));
        if (!L0->is_kv_shared) {
            qm0 |= qmask_for_mat(mat_dtype_at(md0, 1u), mat_is_striped(md0, 1u));
            qm0 |= qmask_for_mat(mat_dtype_at(md0, 2u), mat_is_striped(md0, 2u));
        }
        dispatch_norm_res_quant_ex(h, NULL, NULL, (const float *)(slab + L0->in_norm_off), NULL, eps, 1.0f, hs, qm0, had_at(L0->had_log2_pack, 0u));
    }

    for (uint32_t li = 0; li < sd->num_layers; li++) {
        uint64_t ts0 = read_utimer();
        const layer_desc_t *L = &sd->layers[li];
        uint32_t md = L->mat_dtypes;
        uint32_t hp = L->had_log2_pack;
        uint32_t hd = L->head_dim;
        uint32_t q_dim = L->q_dim;
        uint32_t kv_dim = L->kv_dim;
        const float *cos_t = L->is_sliding ? cos_s : cos_f;
        const float *sin_t = L->is_sliding ? sin_s : sin_f;

        // 1. Q/K/V projections (pre-quantized & rotated in_norm(h) already hot in g_ctx!)
        dispatch_mat_gemv_ex(mat_dtype_at(md, 0u), mat_is_striped(md, 0u), slab + L->q_qs_off, slab + L->q_hi_off, (const uint16_t *)(slab + L->q_sc_off), q_dim, hs, q_buf);

        const float *q_nw = (const float *)(slab + L->q_norm_off);
        for (uint32_t head = 0; head < n_heads; head++) {
            float *qh = q_buf + head * hd;
            dsp_rmsnorm(qh, q_nw, hd, eps, qh);
            hvx_rope_head(qh, hd, cos_t, sin_t);
        }

        uint8_t *kv_k_raw = kv_buf + L->kv_k_off;
        uint8_t *kv_v_raw = kv_buf + L->kv_v_off;
        uint32_t kv_fmt = sd->kv_format;
        uint32_t kv_stride = n_kv * hd;

        if (!L->is_kv_shared) {
            dispatch_mat_gemv_ex(mat_dtype_at(md, 1u), mat_is_striped(md, 1u), slab + L->k_qs_off, slab + L->k_hi_off, (const uint16_t *)(slab + L->k_sc_off), kv_dim, hs, k_buf);
            dispatch_mat_gemv_ex(mat_dtype_at(md, 2u), mat_is_striped(md, 2u), slab + L->v_qs_off, slab + L->v_hi_off, (const uint16_t *)(slab + L->v_sc_off), kv_dim, hs, v_buf);
            const float *k_nw = (const float *)(slab + L->k_norm_off);
            uint32_t slot = pos;
            if (L->is_sliding && L->kv_capacity > 0u) {
                while (slot >= L->kv_capacity) slot -= L->kv_capacity;
            }
            if (kv_fmt == KV_FMT_Q8) {
                for (uint32_t head = 0; head < n_kv; head++) {
                    size_t hs_idx = (size_t)head * L->kv_capacity + slot;
                    float *kh = k_buf + head * hd;
                    dsp_rmsnorm(kh, k_nw, hd, eps, kh);
                    hvx_rope_head(kh, hd, cos_t, sin_t);
                    float *vh = v_buf + head * hd;
                    dsp_rmsnorm(vh, NULL, hd, eps, vh);
                    kv_q8_store_kv_row(kv_k_raw, kv_v_raw, kh, vh, hs_idx, n_kv, L->kv_capacity, hd);
                }
            } else {
                uint16_t *kv_k_hf = (uint16_t *)kv_k_raw;
                uint16_t *kv_v_hf = (uint16_t *)kv_v_raw;
                for (uint32_t head = 0; head < n_kv; head++) {
                    float *kh = k_buf + head * hd;
                    dsp_rmsnorm(kh, k_nw, hd, eps, kh);
                    hvx_rope_head(kh, hd, cos_t, sin_t);
                    hvx_store_f32_as_vhf(kh, kv_k_hf + ((size_t)head * L->kv_capacity + slot) * hd, hd);
                    float *vh = v_buf + head * hd;
                    dsp_rmsnorm(vh, NULL, hd, eps, vh);
                    hvx_store_f32_as_vhf(vh, kv_v_hf + ((size_t)head * L->kv_capacity + slot) * hd, hd);
                }
            }
        }
        (void)head_tmp;
        uint64_t ts1 = read_utimer(); acc_qkv += ts1 - ts0;

        // 2. 4-HVX Head-Major GQA Attention (Gemma 4 scaling = 1.0, F16 or Q8)
        uint32_t sw = sd->sliding_window ? sd->sliding_window : L->kv_capacity;
        uint32_t start_pos = (L->is_sliding && pos + 1u > sw) ? (pos + 1u - sw) : 0u;
        uint32_t seq_len = pos + 1u - start_pos;
        g_ctx.job_kind = JOB_KIND_ATTN;
        g_ctx.attn_job.q_buf = q_buf;
        g_ctx.attn_job.kv_k_base = (const float *)kv_k_raw;
        g_ctx.attn_job.kv_v_base = (const float *)kv_v_raw;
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
        g_ctx.attn_job.kv_fmt = kv_fmt;
        g_ctx.attn_job.head_gate_buf = NULL;
        dispatch_current_job();
        uint64_t ts2 = read_utimer(); acc_attn += ts2 - ts1;

        // 3. O projection + FUSED (post_attn_norm + residual + pre_ffn_norm + FWHT + 4T quant in 1 barrier!)
        {
            uint32_t o_dt = mat_dtype_at(md, 3u);
            uint32_t o_st = mat_is_striped(md, 3u);
            dispatch_quant_act_ex(attn_out, q_dim, qmask_for_mat(o_dt, o_st), had_at(hp, 1u));
            dispatch_mat_gemv_ex(o_dt, o_st, slab + L->o_qs_off, slab + L->o_hi_off, (const uint16_t *)(slab + L->o_sc_off), hs, q_dim, o_buf);
        }
        uint32_t gate_dt = mat_dtype_at(md, 4u), gate_st = mat_is_striped(md, 4u);
        uint32_t up_dt   = mat_dtype_at(md, 5u), up_st   = mat_is_striped(md, 5u);
        uint32_t down_dt = mat_dtype_at(md, 6u), down_st = mat_is_striped(md, 6u);
        uint32_t gu_qmask = qmask_for_mat(gate_dt, gate_st) | qmask_for_mat(up_dt, up_st);
        dispatch_norm_res_quant_ex(
            h, o_buf, (const float *)(slab + L->post_attn_norm_off),
            (const float *)(slab + L->pre_ffn_norm_off), NULL, eps, 1.0f, hs, gu_qmask, had_at(hp, 2u)
        );
        uint64_t ts3 = read_utimer(); acc_o += ts3 - ts2;

        // 4. MLP (GeGLU): FUSED 1-dispatch gate+up+GeGLU+FWHT+quant -> down (Q4/Q3/Q2_G32/Q2_G64!)
        uint32_t down_had = had_at(hp, 3u);
        if (gate_dt == up_dt && gate_st == up_st && gate_st != 0u
            && (inter & 511u) == 0u
            && (down_dt == MAT_DTYPE_Q3_G32 || down_dt == MAT_DTYPE_Q4_G32)
            && !(down_dt == MAT_DTYPE_Q3_G32 && down_st != 0u)) {
            uint32_t dst_b1_plain = (down_st == 0u) ? 1u : 0u;
            if (gate_dt == MAT_DTYPE_Q3_G32) {
                dispatch_q3_stripe_glu_b(
                    slab + L->gate_qs_off, slab + L->gate_hi_off, (const uint16_t *)(slab + L->gate_sc_off),
                    slab + L->up_qs_off,   slab + L->up_hi_off,   (const uint16_t *)(slab + L->up_sc_off),
                    inter, hs, 1u, 0u, down_dt, down_had, down_st, dst_b1_plain
                );
            } else {
                dispatch_q4_stripe_glu_b(
                    slab + L->gate_qs_off, (const uint16_t *)(slab + L->gate_sc_off),
                    slab + L->up_qs_off,   (const uint16_t *)(slab + L->up_sc_off),
                    inter, hs, 1u, 0u, down_dt, down_had, down_st, dst_b1_plain
                );
            }
        } else if (gate_dt == up_dt && gate_st == 0u && up_st == 0u && down_st == 0u) {
            if (gate_dt == MAT_DTYPE_Q2_G64 || gate_dt == MAT_DTYPE_Q2_G32) {
                dispatch_q2_gemv_glu_quant(
                    slab + L->gate_qs_off, (const uint16_t *)(slab + L->gate_sc_off),
                    slab + L->up_qs_off,   (const uint16_t *)(slab + L->up_sc_off),
                    inter, hs, (gate_dt == MAT_DTYPE_Q2_G64) ? 1u : 0u, 0u, down_dt, down_had
                );
            } else if (gate_dt == MAT_DTYPE_Q3_G32) {
                dispatch_q3_gemv_glu_quant_full(
                    slab + L->gate_qs_off, slab + L->gate_hi_off, (const uint16_t *)(slab + L->gate_sc_off),
                    slab + L->up_qs_off,   slab + L->up_hi_off,   (const uint16_t *)(slab + L->up_sc_off),
                    inter, hs, 0u, down_dt, down_had
                );
            } else {
                dispatch_q4_gemv_glu_quant_full(
                    slab + L->gate_qs_off, (const uint16_t *)(slab + L->gate_sc_off),
                    slab + L->up_qs_off,   (const uint16_t *)(slab + L->up_sc_off),
                    inter, hs, 0u, down_dt, down_had
                );
            }
        } else {
            dispatch_mat_gemv_ex(gate_dt, gate_st, slab + L->gate_qs_off, slab + L->gate_hi_off, (const uint16_t *)(slab + L->gate_sc_off), inter, hs, gate_buf);
            dispatch_mat_gemv_ex(up_dt,   up_st,   slab + L->up_qs_off,   slab + L->up_hi_off,   (const uint16_t *)(slab + L->up_sc_off),   inter, hs, up_buf);
            dispatch_glu_quant_ex_st(gate_buf, up_buf, inter, 0u, down_dt, down_had, down_st);
        }
        uint64_t ts4 = read_utimer(); acc_gu += ts4 - ts3;
        uint64_t ts5 = ts4;
        dispatch_mat_gemv_ex(down_dt, down_st, slab + L->down_qs_off, slab + L->down_hi_off, (const uint16_t *)(slab + L->down_sc_off), hs, inter, down_buf);

        // 5 & 6. PLE Residual Injection + Layer Scalar + fused next-layer in_norm + FWHT + quant!
        const float *next_in_nw = (li + 1u < sd->num_layers)
            ? (const float *)(slab + sd->layers[li + 1u].in_norm_off)
            : NULL;
        uint32_t next_qmask = QMASK_Q4;
        uint32_t next_had = 0u;
        if (li + 1u < sd->num_layers) {
            const layer_desc_t *Ln = &sd->layers[li + 1u];
            uint32_t mdn = Ln->mat_dtypes;
            next_qmask = qmask_for_mat(mat_dtype_at(mdn, 0u), mat_is_striped(mdn, 0u));
            if (!Ln->is_kv_shared) {
                next_qmask |= qmask_for_mat(mat_dtype_at(mdn, 1u), mat_is_striped(mdn, 1u));
                next_qmask |= qmask_for_mat(mat_dtype_at(mdn, 2u), mat_is_striped(mdn, 2u));
            }
            next_had = had_at(Ln->had_log2_pack, 0u);
        }
        if (ple_dim > 0) {
            uint32_t pg_dt = mat_dtype_at(md, 7u), pg_st = mat_is_striped(md, 7u);
            uint32_t pp_dt = mat_dtype_at(md, 8u), pp_st = mat_is_striped(md, 8u);
            dispatch_norm_res_quant_ex(
                h, down_buf, (const float *)(slab + L->post_ffn_norm_off),
                NULL, NULL, eps, 1.0f, hs, qmask_for_mat(pg_dt, pg_st), had_at(hp, 4u)
            );
            uint64_t ts6 = read_utimer(); acc_down += ts6 - ts5;
            dispatch_mat_gemv_ex(pg_dt, pg_st, slab + L->ple_gate_qs_off, slab + L->ple_gate_hi_off, (const uint16_t *)(slab + L->ple_gate_sc_off), ple_dim, hs, ple_gate);
            const float *ple_l = ple_slab + li * ple_dim;
            if ((ple_dim & 31u) == 0u) {
                HVX_Vector *pgv = (HVX_Vector *)ple_gate;
                uint32_t nv = ple_dim >> 5;
                uint32_t pl_al = (((uintptr_t)ple_l) & 127u) == 0u;
                for (uint32_t v = 0; v < nv; v++) {
                    HVX_Vector vp = pl_al ? ((const HVX_Vector *)ple_l)[v] : hvx_load_unaligned(ple_l + (v << 5));
                    pgv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_gelu_tanh(pgv[v]), vp));
                }
            } else {
                for (uint32_t i = 0; i < ple_dim; i++) {
                    ple_gate[i] = dsp_gelu_tanh(ple_gate[i]) * ple_l[i];
                }
            }
            dispatch_quant_act_ex(ple_gate, ple_dim, qmask_for_mat(pp_dt, pp_st), had_at(hp, 5u));
            dispatch_mat_gemv_ex(pp_dt, pp_st, slab + L->ple_proj_qs_off, slab + L->ple_proj_hi_off, (const uint16_t *)(slab + L->ple_proj_sc_off), hs, ple_dim, ple_proj);
            if (next_in_nw) {
                dispatch_norm_res_quant_ex(
                    h, ple_proj, (const float *)(slab + L->post_ple_norm_off),
                    next_in_nw, NULL, eps, L->layer_scalar, hs, next_qmask, next_had
                );
            } else {
                hvx_norm_res_scale_l1(h, ple_proj, (const float *)(slab + L->post_ple_norm_off), eps, L->layer_scalar, hs, 0u);
            }
            uint64_t ts7 = read_utimer(); acc_ple += ts7 - ts6;
        } else {
            if (next_in_nw) {
                dispatch_norm_res_quant_ex(
                    h, down_buf, (const float *)(slab + L->post_ffn_norm_off),
                    next_in_nw, NULL, eps, L->layer_scalar, hs, next_qmask, next_had
                );
            } else {
                hvx_norm_res_scale_l1(h, down_buf, (const float *)(slab + L->post_ffn_norm_off), eps, L->layer_scalar, hs, 0u);
            }
            uint64_t ts6 = read_utimer(); acc_down += ts6 - ts5;
        }
    }

    sub_ticks[0] += acc_qkv;
    sub_ticks[1] += acc_attn;
    sub_ticks[2] += acc_o;
    sub_ticks[3] += acc_gu;
    sub_ticks[4] += acc_geglu;
    sub_ticks[5] += acc_down;
    sub_ticks[6] += acc_ple;
}

static int op_run_layer_slab(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 4 || n_out < 3) return -1;
    const slab_desc_t *sd = (const slab_desc_t *)pra[1].buf.pv;
    if (gemma4_slab_check_striped(sd) != 0) return -2;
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
    float *h = (float *)(g_l2_scratch + 0u);
    uint64_t sub_ticks[7] = {0};

    __builtin_memcpy(h, h_in, hs * sizeof(float));

    int locked = 0;
    locked = hvx_enter();

    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    run_gemma4_slab_b1_body(
        slab, sd, sd->pos, aux + 0, aux + 128, aux + 256, aux + 512, aux + 768,
        kv_buf, sub_ticks
    );
    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    hvx_leave(locked);

    __builtin_memcpy(h_out, h, hs * sizeof(float));
    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = sd->num_layers;
    stats[3] = 0;
    if (pra[n_in + 2].buf.nLen >= 11u * sizeof(uint64_t)) {
        for (uint32_t k = 0u; k < 7u; k++) stats[4u + k] = sub_ticks[k];
    }
    return 0;
}

// ============================================================================
// Target-side auxiliary hidden-state tap (for DSpark / EAGLE-3 speculative drafting).
// Configured via Method 16 (op_code == 2, flags == 6). Zero overhead when num_taps == 0.
// Layout in tap_buf: [B, num_taps, hs] row-major FP32 (row_stride_f32 == num_taps * hs).
// ============================================================================
#define AEGON_AUX_TAP_MAX_LAYERS 8u
typedef struct {
    uint32_t tap_buf_dsp_va;                       // 0 => disabled
    uint32_t row_stride_f32;                       // num_taps * hs
    uint32_t hs;                                   // hidden_size
    uint32_t num_taps;                             // 0..=AEGON_AUX_TAP_MAX_LAYERS
    uint32_t tap_layers[AEGON_AUX_TAP_MAX_LAYERS]; // ordered layer indices
} aegon_aux_tap_cfg_t;
_Static_assert(sizeof(aegon_aux_tap_cfg_t) == 48u, "aegon_aux_tap_cfg_t ABI size mismatch");

static aegon_aux_tap_cfg_t g_aux_tap;
static uint32_t g_q4_cur_layer_idx = 0u;

static inline uint32_t dsp_mod_u32(uint32_t x, uint32_t cap) {
    if ((cap & (cap - 1u)) == 0u) return x & (cap - 1u);
    while (x >= cap) x -= cap;
    return x;
}

static inline void aegon_aux_tap_record_b1(uint32_t layer_idx, const float *h, uint32_t hs) {
    if (__builtin_expect(g_aux_tap.num_taps == 0u, 1)) return;
    uint32_t n = g_aux_tap.num_taps;
    for (uint32_t k = 0u; k < n; k++) {
        if (g_aux_tap.tap_layers[k] == layer_idx) {
            float *dst = (float *)(uintptr_t)g_aux_tap.tap_buf_dsp_va + (size_t)k * hs;
            __builtin_memcpy(dst, h, (size_t)hs * sizeof(float));
            udma_dcache_clean_range(dst, (size_t)hs * sizeof(float));
            return;
        }
    }
}

static inline void aegon_aux_tap_record_batch(
    uint32_t layer_idx, const float *h_b, uint32_t batch, uint32_t hs, uint32_t h_stride_f32
) {
    if (__builtin_expect(g_aux_tap.num_taps == 0u, 1)) return;
    uint32_t n = g_aux_tap.num_taps;
    for (uint32_t k = 0u; k < n; k++) {
        if (g_aux_tap.tap_layers[k] == layer_idx) {
            float *base = (float *)(uintptr_t)g_aux_tap.tap_buf_dsp_va;
            uint32_t rstride = g_aux_tap.row_stride_f32;
            for (uint32_t t = 0u; t < batch; t++) {
                float *dst = base + (size_t)t * rstride + (size_t)k * hs;
                __builtin_memcpy(dst, h_b + (size_t)t * h_stride_f32, (size_t)hs * sizeof(float));
                udma_dcache_clean_range(dst, (size_t)hs * sizeof(float));
            }
            return;
        }
    }
}

// ============================================================================
// Method 7: Run a contiguous slab of Qwen3.5 / LFM3 / LFM2.5 dense layers
// inside ONE FastRPC call! Supports DeltaNet, Full GQA, Sliding GQA, ShortConv.
// ============================================================================
#define QWEN35_LAYER_DELTANET     0u
#define QWEN35_LAYER_FULL_ATTN    1u
#define QWEN35_LAYER_SLIDING_ATTN 2u
#define QWEN35_LAYER_SHORTCONV    3u

typedef struct {
    uint32_t layer_idx;
    uint32_t is_full_attn;       // QWEN35_LAYER_* (0=DeltaNet, 1=FullAttn, 2=SlidingAttn, 3=ShortConv)
    uint32_t attn_norm_off;
    uint32_t post_attn_norm_off;
    // DeltaNet / ShortConv offsets (when is_full_attn == 0 or 3)
    // ShortConv reuses: qkv_* = in_proj [3*hs, hs], ssm_out_* = out_proj [hs, hs],
    //                   ssm_conv1d_off = transposed [k, hs] F32 conv weight,
    //                   state_conv_off = [(k-1)*hs] F32 history, snap_conv_off = snapshot.
    // SlidingAttn also uses snap_conv_off / snap_s_off for saved overwritten K / V ring slots.
    uint32_t qkv_qs_off, qkv_sc_off;
    uint32_t gate_dn_qs_off, gate_dn_sc_off;
    uint32_t ssm_out_qs_off, ssm_out_sc_off;
    uint32_t ssm_alpha_f32_off;  // [n_v_heads * hs] exact F32
    uint32_t ssm_beta_f32_off;   // [n_v_heads * hs] exact F32
    uint32_t ssm_conv1d_off;     // DeltaNet: [qkv_dim * 4] F32; ShortConv: [k * hs] transposed F32
    uint32_t ssm_a_off;          // [n_v_heads] F32
    uint32_t ssm_dt_bias_off;    // [n_v_heads] F32
    uint32_t ssm_norm_off;       // [d_v] F32
    uint32_t state_conv_off;     // in state_buf: DeltaNet [3 * qkv_dim], ShortConv [(k-1) * hs] F32
    uint32_t state_s_off;        // in state_buf: [n_v_heads * d_k * d_v] F32 (128B aligned)
    uint32_t snap_conv_off;      // in snap_buf slot (128B aligned)
    uint32_t snap_s_off;         // in snap_buf slot (128B aligned)
    // Full / Sliding Attention offsets (when is_full_attn == 1 or 2)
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
    // Q3_G32 mixed-precision descriptors (q3_mask bit 0=qkv/q, 1=gate_dn/k, 2=v, 3=ssm_out/o, 4=ffn_gate, 5=ffn_up, 6=ffn_down)
    uint32_t q3_mask;
    uint32_t qkv_hi_off;
    uint32_t gate_dn_hi_off;
    uint32_t ssm_out_hi_off;
    uint32_t q_hi_off;
    uint32_t k_hi_off;
    uint32_t v_hi_off;
    uint32_t o_hi_off;
    uint32_t ffn_gate_hi_off;
    uint32_t ffn_up_hi_off;
    uint32_t ffn_down_hi_off;
    // Sub-3-bit Q2 + Hadamard extensions:
    // mat_dtypes: 2 bits/slot (0=Q4,1=Q3,2=Q2_G32,3=Q2_G64) for slots 0=qkv/q,1=gate_dn/k,2=v,3=ssm_out/o,4=ffn_gate,5=ffn_up,6=ffn_down
    // had_log2_pack: 4 bits/group: [3:0]=in, [7:4]=out, [11:8]=gu, [15:12]=down
    uint32_t mat_dtypes;
    uint32_t had_log2_pack;
    // LFM3 sandwich norms + per-head sigmoid attention gate (0 when unused):
    uint32_t post_op_norm_off;   // [hs] F32 when QWEN35_SLAB_FLAG_SANDWICH_NORM
    uint32_t post_ffn_norm_off;  // [hs] F32 when QWEN35_SLAB_FLAG_SANDWICH_NORM
    uint32_t head_gate_f32_off;  // [n_heads * hs] F32 when QWEN35_SLAB_FLAG_HEAD_GATE
} qwen35_layer_desc_t;
_Static_assert(sizeof(qwen35_layer_desc_t) == 216, "qwen35_layer_desc_t ABI size mismatch with Rust Qwen35LayerDesc");

#define QWEN35_SLAB_FLAG_QK_NORM       (1u << 0)
#define QWEN35_SLAB_FLAG_GATED_ATTN    (1u << 1)
#define QWEN35_SLAB_FLAG_SANDWICH_NORM (1u << 2)
#define QWEN35_SLAB_FLAG_HEAD_GATE     (1u << 3)
#define QWEN35_SLAB_FLAG_DUAL_ROPE     (1u << 4)
#define QWEN35_SLAB_FLAG_KV_Q8         (1u << 5)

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
    uint32_t snap_dsp_va;        // 0 during normal prefill; non-zero for speculative verify (B=2..8)
    uint32_t snap_step_stride;   // byte stride between snapshot slots (128B aligned)
    float    attention_scale;    // multiplier on q.k before softmax (0 -> fallback 1/sqrt(head_dim))
    uint32_t flags;              // QWEN35_SLAB_FLAG_*
    uint32_t conv_kernel;        // ShortConv kernel size (0 if none, 2..=8)
    uint32_t sliding_window;     // SlidingAttn window / ring capacity (0 if none, e.g. 256)
    qwen35_layer_desc_t layers[MAX_SLAB_LAYERS];
} qwen35_slab_desc_t;
_Static_assert(sizeof(qwen35_slab_desc_t) == 88u + MAX_SLAB_LAYERS * 216u,
               "qwen35_slab_desc_t ABI size mismatch with Rust Qwen35SlabDesc");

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
static inline int qwen35_slab_check_striped(const qwen35_slab_desc_t *sd) {
    if (sd->num_layers > MAX_SLAB_LAYERS) return -2;
    if (sd->hidden_size == 0u || sd->hidden_size > 4096u || (sd->hidden_size & 255u) != 0u) return -2;
    if (sd->intermediate_size == 0u || sd->intermediate_size > 16384u || (sd->intermediate_size & 255u) != 0u) return -2;
    if (sd->head_dim == 0u || (sd->head_dim & 63u) != 0u || sd->head_dim > 512u) return -2;
    if (sd->rotary_dim > 128u || sd->rotary_dim > sd->head_dim || (sd->rotary_dim & 1u) != 0u) return -2;
    if (sd->num_kv_heads == 0u || sd->num_heads < sd->num_kv_heads || (sd->num_heads % sd->num_kv_heads) != 0u) return -2;
    uint32_t q_dim = sd->num_heads * sd->head_dim;
    uint32_t kv_dim = sd->num_kv_heads * sd->head_dim;
    if (q_dim == 0u || q_dim > 8192u || (q_dim & 255u) != 0u) return -2;
    if (kv_dim == 0u || kv_dim > 4096u) return -2;
    uint32_t kv_fmt = (sd->flags & QWEN35_SLAB_FLAG_KV_Q8) ? KV_FMT_Q8 : KV_FMT_F16;
    if (kv_fmt == KV_FMT_Q8 && !kv_q8_valid_hd(sd->head_dim)) return -2;
    uint32_t cap_lim = kv_max_capacity_for_fmt(kv_fmt);
    for (uint32_t li = 0u; li < sd->num_layers; li++) {
        uint32_t lk = sd->layers[li].is_full_attn;
        if (lk > QWEN35_LAYER_SHORTCONV) return -2;
        if ((sd->layers[li].mat_dtypes & MAT_STRIPE_MASK_ALL) != 0u && !striped_vtcm_ready()) {
            return -2;
        }
        if (lk == QWEN35_LAYER_DELTANET && (sd->ssm_num_v_heads == 0u || sd->ssm_num_k_heads == 0u)) {
            return -2;
        }
        if (lk == QWEN35_LAYER_FULL_ATTN && (sd->kv_capacity == 0u || sd->kv_capacity > cap_lim)) {
            return -2;
        }
        if (lk == QWEN35_LAYER_SLIDING_ATTN && (sd->sliding_window == 0u || sd->sliding_window > cap_lim)) {
            return -2;
        }
        if (lk == QWEN35_LAYER_SHORTCONV && (sd->conv_kernel < 2u || sd->conv_kernel > 8u)) {
            return -2;
        }
    }
    if ((sd->flags & QWEN35_SLAB_FLAG_HEAD_GATE) != 0u && sd->num_heads > 64u) return -2;
    return 0;
}

static inline uint32_t qwen35_layer_in_qmask(const qwen35_layer_desc_t *L) {
    uint32_t md = L->mat_dtypes;
    uint32_t lk = L->is_full_attn;
    uint32_t qm = qmask_for_mat(mat_dtype_at(md, 0u), mat_is_striped(md, 0u));
    if (lk == QWEN35_LAYER_DELTANET) {
        qm |= qmask_for_mat(mat_dtype_at(md, 1u), mat_is_striped(md, 1u));
    } else if (lk == QWEN35_LAYER_FULL_ATTN || lk == QWEN35_LAYER_SLIDING_ATTN) {
        qm |= qmask_for_mat(mat_dtype_at(md, 1u), mat_is_striped(md, 1u))
            | qmask_for_mat(mat_dtype_at(md, 2u), mat_is_striped(md, 2u));
    }
    return qm;
}

static inline uint32_t qwen35_layer_needs_norm(const qwen35_layer_desc_t *L, uint32_t head_gate) {
    uint32_t lk = L->is_full_attn;
    if (lk == QWEN35_LAYER_DELTANET) return 1u;
    if ((lk == QWEN35_LAYER_FULL_ATTN || lk == QWEN35_LAYER_SLIDING_ATTN) && head_gate != 0u) return 1u;
    return 0u;
}

static void run_qwen35_slab_b1_body(
    const uint8_t *slab,
    const qwen35_slab_desc_t *sd,
    uint32_t pos,
    const float *aux,
    uint8_t *state_buf,
    uint64_t sub_ticks[3]
) {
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
    uint32_t d_v = n_vh ? (inner / n_vh) : 0u;
    uint32_t qk_dim = n_kh * d_k;
    uint32_t qkv_dim = 2u * qk_dim + inner;
    uint32_t qk_norm = (sd->flags & QWEN35_SLAB_FLAG_QK_NORM) != 0u;
    uint32_t gated_attn = (sd->flags & QWEN35_SLAB_FLAG_GATED_ATTN) != 0u;
    uint32_t sandwich = (sd->flags & QWEN35_SLAB_FLAG_SANDWICH_NORM) != 0u;
    uint32_t head_gate = (sd->flags & QWEN35_SLAB_FLAG_HEAD_GATE) != 0u;
    uint32_t dual_rope = (sd->flags & QWEN35_SLAB_FLAG_DUAL_ROPE) != 0u;
    const float *cos_t = aux + 0;
    const float *sin_t = aux + 64;
    const float *cos_s = dual_rope ? (aux + 128) : cos_t;
    const float *sin_s = dual_rope ? (aux + 192) : sin_t;
    float eps = sd->rms_norm_eps;
    float attn_scale = (sd->attention_scale > 0.0f) ? sd->attention_scale : (1.0f / dsp_sqrtf((float)hd));

    // L1D+L2-cached activation scratchpad (676 KB <= 768 KB g_l2_scratch!)
    uint8_t *vbase = g_l2_scratch;
    float *h             = (float *)(vbase +   0u * 1024u); // 16 KB
    float *norm_buf      = (float *)(vbase +  16u * 1024u); // 16 KB
    float *qkv_buf       = (float *)(vbase +  32u * 1024u); // 64 KB (shared with q_gate_buf & shortconv bcx)
    float *conv_out      = (float *)(vbase +  96u * 1024u); // 64 KB (shared with q_buf)
    float *z_buf         = (float *)(vbase + 160u * 1024u); // 32 KB (shared with gate_attn_buf)
    float *k_buf         = (float *)(vbase + 192u * 1024u); // 16 KB
    float *v_buf         = (float *)(vbase + 208u * 1024u); // 16 KB
    float *attn_out      = (float *)(vbase + 224u * 1024u); // 32 KB (shared with ssm_y & shortconv y)
    float *o_buf         = (float *)(vbase + 256u * 1024u); // 16 KB
    float *mlp_gate      = (float *)(vbase + 272u * 1024u); // 64 KB
    float *mlp_up        = (float *)(vbase + 336u * 1024u); // 64 KB
    float *mlp_down      = (float *)(vbase + 400u * 1024u); // 16 KB
    float *head_tmp      = (float *)(vbase + 416u * 1024u); //  4 KB
    float *scores        = (float *)(vbase + 420u * 1024u); // 256 KB (4 * 64 KB)
    float alpha_buf[64], beta_buf[64];

    uint64_t acc_dn = 0, acc_attn = 0, acc_mlp = 0;

    if (sd->num_layers > 0u) {
        const qwen35_layer_desc_t *L0 = &sd->layers[0];
        dispatch_norm_res_quant_ex(
            h, NULL, NULL, (const float *)(slab + L0->attn_norm_off),
            qwen35_layer_needs_norm(L0, head_gate) ? norm_buf : NULL,
            eps, 1.0f, hs, qwen35_layer_in_qmask(L0), had_at(L0->had_log2_pack, 0u)
        );
    }

    for (uint32_t li = 0; li < sd->num_layers; li++) {
        const qwen35_layer_desc_t *L = &sd->layers[li];
        uint32_t lk = L->is_full_attn;
        uint32_t md = L->mat_dtypes;
        uint32_t hp = L->had_log2_pack;
        uint64_t ts0 = read_utimer();

        if (lk == QWEN35_LAYER_DELTANET) {
            // === Gated DeltaNet Layer ===
            dispatch_mat_gemv_ex(mat_dtype_at(md, 0u), mat_is_striped(md, 0u), slab + L->qkv_qs_off, slab + L->qkv_hi_off, (const uint16_t *)(slab + L->qkv_sc_off), qkv_dim, hs, qkv_buf);
            dispatch_mat_gemv_ex(mat_dtype_at(md, 1u), mat_is_striped(md, 1u), slab + L->gate_dn_qs_off, slab + L->gate_dn_hi_off, (const uint16_t *)(slab + L->gate_dn_sc_off), inner, hs, z_buf);
            dispatch_f32_gemv(
                (const float *)(slab + L->ssm_alpha_f32_off),
                (const float *)(slab + L->ssm_beta_f32_off),
                norm_buf, alpha_buf, beta_buf, n_vh, hs
            );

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

            {
                uint32_t out_dt = mat_dtype_at(md, 3u), out_st = mat_is_striped(md, 3u);
                dispatch_quant_act_ex(attn_out, inner, qmask_for_mat(out_dt, out_st), had_at(hp, 1u));
                dispatch_mat_gemv_ex(out_dt, out_st, slab + L->ssm_out_qs_off, slab + L->ssm_out_hi_off, (const uint16_t *)(slab + L->ssm_out_sc_off), hs, inner, o_buf);
            }
            acc_dn += read_utimer() - ts0;
        } else if (lk == QWEN35_LAYER_SHORTCONV) {
            // === Causal Gated ShortConv Layer (k=3 or k=7) ===
            dispatch_mat_gemv_ex(
                mat_dtype_at(md, 0u), mat_is_striped(md, 0u),
                slab + L->qkv_qs_off, slab + L->qkv_hi_off, (const uint16_t *)(slab + L->qkv_sc_off),
                3u * hs, hs, qkv_buf
            );
            g_ctx.job_kind = JOB_KIND_SHORTCONV;
            g_ctx.shortconv_job.bcx_in = qkv_buf;
            g_ctx.shortconv_job.conv_w_t = (const float *)(slab + L->ssm_conv1d_off);
            g_ctx.shortconv_job.conv_hist = (float *)(state_buf + L->state_conv_off);
            g_ctx.shortconv_job.y_out = attn_out;
            g_ctx.shortconv_job.hs = hs;
            g_ctx.shortconv_job.kernel = sd->conv_kernel;
            g_ctx.shortconv_job.batch = 1u;
            g_ctx.shortconv_job.snap_conv_base = NULL;
            g_ctx.shortconv_job.snap_stride_f32 = 0u;
            dispatch_current_job();
            {
                uint32_t out_dt = mat_dtype_at(md, 3u), out_st = mat_is_striped(md, 3u);
                dispatch_quant_act_ex(attn_out, hs, qmask_for_mat(out_dt, out_st), had_at(hp, 1u));
                dispatch_mat_gemv_ex(
                    out_dt, out_st,
                    slab + L->ssm_out_qs_off, slab + L->ssm_out_hi_off, (const uint16_t *)(slab + L->ssm_out_sc_off),
                    hs, hs, o_buf
                );
            }
            acc_dn += read_utimer() - ts0;
        } else {
            // === Full or Sliding GQA Attention Layer (Zero-Shuffle Native FP16 Head-Major KV) ===
            uint32_t is_sliding = (lk == QWEN35_LAYER_SLIDING_ATTN) ? 1u : 0u;
            uint32_t layer_kv_cap = is_sliding ? sd->sliding_window : sd->kv_capacity;
            uint32_t layer_rot = (is_sliding && dual_rope) ? hd : rotary_dim;
            const float *layer_cos = (is_sliding && dual_rope) ? cos_s : cos_t;
            const float *layer_sin = (is_sliding && dual_rope) ? sin_s : sin_t;
            uint32_t kv_slot = is_sliding ? dsp_mod_u32(pos, layer_kv_cap) : pos;
            uint32_t start_pos = (is_sliding && (pos + 1u) > layer_kv_cap) ? (pos + 1u - layer_kv_cap) : 0u;
            uint32_t seq_len = (pos + 1u) - start_pos;

            float *q_gate_buf = qkv_buf;
            float *q_buf = conv_out;
            float *gate_attn_buf = z_buf;
            const float *q_nw = qk_norm ? (const float *)(slab + L->q_norm_off) : NULL;
            const float *k_nw = qk_norm ? (const float *)(slab + L->k_norm_off) : NULL;

            dispatch_mat_gemv_ex(
                mat_dtype_at(md, 0u), mat_is_striped(md, 0u),
                slab + L->q_qs_off, slab + L->q_hi_off, (const uint16_t *)(slab + L->q_sc_off),
                gated_attn ? (q_dim * 2u) : q_dim, hs, gated_attn ? q_gate_buf : q_buf
            );
            dispatch_mat_gemv_ex(mat_dtype_at(md, 1u), mat_is_striped(md, 1u), slab + L->k_qs_off, slab + L->k_hi_off, (const uint16_t *)(slab + L->k_sc_off), kv_dim, hs, k_buf);
            dispatch_mat_gemv_ex(mat_dtype_at(md, 2u), mat_is_striped(md, 2u), slab + L->v_qs_off, slab + L->v_hi_off, (const uint16_t *)(slab + L->v_sc_off), kv_dim, hs, v_buf);
            if (head_gate) {
                dispatch_f32_gemv(
                    (const float *)(slab + L->head_gate_f32_off), NULL,
                    norm_buf, alpha_buf, NULL, n_heads, hs
                );
            }

            if (gated_attn) {
                for (uint32_t head = 0; head < n_heads; head++) {
                    const float *q_src = q_gate_buf + head * (hd * 2u);
                    const float *g_src = q_src + hd;
                    __builtin_memcpy(gate_attn_buf + head * hd, g_src, hd * sizeof(float));
                    float *qd = q_buf + head * hd;
                    if (q_nw) {
                        dsp_rmsnorm(q_src, q_nw, hd, eps, qd);
                    } else {
                        __builtin_memcpy(qd, q_src, hd * sizeof(float));
                    }
                    hvx_rope_head(qd, layer_rot, layer_cos, layer_sin);
                }
            } else {
                for (uint32_t head = 0; head < n_heads; head++) {
                    float *qd = q_buf + head * hd;
                    if (q_nw) dsp_rmsnorm(qd, q_nw, hd, eps, qd);
                    hvx_rope_head(qd, layer_rot, layer_cos, layer_sin);
                }
            }
            uint32_t kv_fmt = (sd->flags & QWEN35_SLAB_FLAG_KV_Q8) ? KV_FMT_Q8 : KV_FMT_F16;
            uint8_t *kv_k_raw = state_buf + L->kv_k_off;
            uint8_t *kv_v_raw = state_buf + L->kv_v_off;
            if (kv_fmt == KV_FMT_Q8) {
                for (uint32_t head = 0; head < n_kv; head++) {
                    size_t hs_idx = (size_t)head * layer_kv_cap + kv_slot;
                    float *kh = k_buf + head * hd;
                    if (k_nw) dsp_rmsnorm(kh, k_nw, hd, eps, kh);
                    hvx_rope_head(kh, layer_rot, layer_cos, layer_sin);
                    kv_q8_store_kv_row(kv_k_raw, kv_v_raw, kh, v_buf + head * hd, hs_idx, n_kv, layer_kv_cap, hd);
                }
            } else {
                uint16_t *kv_k_hf = (uint16_t *)kv_k_raw;
                uint16_t *kv_v_hf = (uint16_t *)kv_v_raw;
                for (uint32_t head = 0; head < n_kv; head++) {
                    float *kh = k_buf + head * hd;
                    if (k_nw) dsp_rmsnorm(kh, k_nw, hd, eps, kh);
                    hvx_rope_head(kh, layer_rot, layer_cos, layer_sin);
                    hvx_store_f32_as_vhf(kh, kv_k_hf + ((size_t)head * layer_kv_cap + kv_slot) * hd, hd);
                    hvx_store_f32_as_vhf(v_buf + head * hd, kv_v_hf + ((size_t)head * layer_kv_cap + kv_slot) * hd, hd);
                }
            }
            (void)head_tmp;

            g_ctx.job_kind = JOB_KIND_ATTN;
            g_ctx.attn_job.q_buf = q_buf;
            g_ctx.attn_job.kv_k_base = (const float *)kv_k_raw;
            g_ctx.attn_job.kv_v_base = (const float *)kv_v_raw;
            g_ctx.attn_job.gate_buf = gated_attn ? gate_attn_buf : NULL;
            g_ctx.attn_job.head_gate_buf = head_gate ? alpha_buf : NULL;
            g_ctx.attn_job.head_gate_stride = 64u;
            g_ctx.attn_job.attn_out = attn_out;
            g_ctx.attn_job.scores_base = scores;
            g_ctx.attn_job.attn_scale = attn_scale;
            g_ctx.attn_job.n_heads = n_heads;
            g_ctx.attn_job.n_kv = n_kv;
            g_ctx.attn_job.hd = hd;
            g_ctx.attn_job.kv_stride = kv_dim;
            g_ctx.attn_job.kv_capacity = layer_kv_cap;
            g_ctx.attn_job.is_sliding = is_sliding;
            g_ctx.attn_job.start_pos = start_pos;
            g_ctx.attn_job.seq_len = seq_len;
            g_ctx.attn_job.kv_fmt = kv_fmt;
            dispatch_current_job();
            g_ctx.attn_job.head_gate_buf = NULL;

            {
                uint32_t out_dt = mat_dtype_at(md, 3u), out_st = mat_is_striped(md, 3u);
                dispatch_quant_act_ex(attn_out, q_dim, qmask_for_mat(out_dt, out_st), had_at(hp, 1u));
                dispatch_mat_gemv_ex(out_dt, out_st, slab + L->o_qs_off, slab + L->o_hi_off, (const uint16_t *)(slab + L->o_sc_off), hs, q_dim, o_buf);
            }
            acc_attn += read_utimer() - ts0;
        }

        // === SwiGLU MLP + fused residual/norm/FWHT/quant (FUSED 1-dispatch gate+up+SwiGLU+FWHT+quant!) ===
        uint64_t ts1 = read_utimer();
        uint32_t gate_dt = mat_dtype_at(md, 4u), gate_st = mat_is_striped(md, 4u);
        uint32_t up_dt   = mat_dtype_at(md, 5u), up_st   = mat_is_striped(md, 5u);
        uint32_t down_dt = mat_dtype_at(md, 6u), down_st = mat_is_striped(md, 6u);
        uint32_t gu_qmask = qmask_for_mat(gate_dt, gate_st) | qmask_for_mat(up_dt, up_st);
        const float *post_op_nw = sandwich ? (const float *)(slab + L->post_op_norm_off) : NULL;
        dispatch_norm_res_quant_ex(
            h, o_buf, post_op_nw, (const float *)(slab + L->post_attn_norm_off), NULL, eps, 1.0f, hs, gu_qmask, had_at(hp, 2u)
        );
        uint32_t down_had = had_at(hp, 3u);
        if (gate_dt == up_dt && gate_st == up_st && gate_st != 0u
            && (inter & 511u) == 0u
            && (down_dt == MAT_DTYPE_Q3_G32 || down_dt == MAT_DTYPE_Q4_G32)
            && !(down_dt == MAT_DTYPE_Q3_G32 && down_st != 0u)) {
            uint32_t dst_b1_plain = (down_st == 0u) ? 1u : 0u;
            if (gate_dt == MAT_DTYPE_Q3_G32) {
                dispatch_q3_stripe_glu_b(
                    slab + L->ffn_gate_qs_off, slab + L->ffn_gate_hi_off, (const uint16_t *)(slab + L->ffn_gate_sc_off),
                    slab + L->ffn_up_qs_off,   slab + L->ffn_up_hi_off,   (const uint16_t *)(slab + L->ffn_up_sc_off),
                    inter, hs, 1u, 1u, down_dt, down_had, down_st, dst_b1_plain
                );
            } else {
                dispatch_q4_stripe_glu_b(
                    slab + L->ffn_gate_qs_off, (const uint16_t *)(slab + L->ffn_gate_sc_off),
                    slab + L->ffn_up_qs_off,   (const uint16_t *)(slab + L->ffn_up_sc_off),
                    inter, hs, 1u, 1u, down_dt, down_had, down_st, dst_b1_plain
                );
            }
        } else if (gate_dt == up_dt && gate_st == 0u && up_st == 0u && down_st == 0u) {
            if (gate_dt == MAT_DTYPE_Q2_G64 || gate_dt == MAT_DTYPE_Q2_G32) {
                dispatch_q2_gemv_glu_quant(
                    slab + L->ffn_gate_qs_off, (const uint16_t *)(slab + L->ffn_gate_sc_off),
                    slab + L->ffn_up_qs_off,   (const uint16_t *)(slab + L->ffn_up_sc_off),
                    inter, hs, (gate_dt == MAT_DTYPE_Q2_G64) ? 1u : 0u, 1u, down_dt, down_had
                );
            } else if (gate_dt == MAT_DTYPE_Q3_G32) {
                dispatch_q3_gemv_glu_quant_full(
                    slab + L->ffn_gate_qs_off, slab + L->ffn_gate_hi_off, (const uint16_t *)(slab + L->ffn_gate_sc_off),
                    slab + L->ffn_up_qs_off,   slab + L->ffn_up_hi_off,   (const uint16_t *)(slab + L->ffn_up_sc_off),
                    inter, hs, 1u, down_dt, down_had
                );
            } else {
                dispatch_q4_gemv_glu_quant_full(
                    slab + L->ffn_gate_qs_off, (const uint16_t *)(slab + L->ffn_gate_sc_off),
                    slab + L->ffn_up_qs_off,   (const uint16_t *)(slab + L->ffn_up_sc_off),
                    inter, hs, 1u, down_dt, down_had
                );
            }
        } else {
            dispatch_mat_gemv_ex(gate_dt, gate_st, slab + L->ffn_gate_qs_off, slab + L->ffn_gate_hi_off, (const uint16_t *)(slab + L->ffn_gate_sc_off), inter, hs, mlp_gate);
            dispatch_mat_gemv_ex(up_dt,   up_st,   slab + L->ffn_up_qs_off,   slab + L->ffn_up_hi_off,   (const uint16_t *)(slab + L->ffn_up_sc_off),   inter, hs, mlp_up);
            dispatch_glu_quant_ex_st(mlp_gate, mlp_up, inter, 1u, down_dt, down_had, down_st);
        }
        dispatch_mat_gemv_ex(down_dt, down_st, slab + L->ffn_down_qs_off, slab + L->ffn_down_hi_off, (const uint16_t *)(slab + L->ffn_down_sc_off), hs, inter, mlp_down);
        {
            const float *post_ffn_nw = sandwich ? (const float *)(slab + L->post_ffn_norm_off) : NULL;
            if (li + 1u < sd->num_layers) {
                const qwen35_layer_desc_t *Ln = &sd->layers[li + 1u];
                dispatch_norm_res_quant_ex(
                    h, mlp_down, post_ffn_nw, (const float *)(slab + Ln->attn_norm_off),
                    qwen35_layer_needs_norm(Ln, head_gate) ? norm_buf : NULL,
                    eps, 1.0f, hs, qwen35_layer_in_qmask(Ln), had_at(Ln->had_log2_pack, 0u)
                );
            } else if (post_ffn_nw != NULL) {
                hvx_norm_res_scale_l1(h, mlp_down, post_ffn_nw, eps, 1.0f, hs, 0u);
            } else {
                hvx_vec_add_inplace(h, mlp_down, hs);
            }
            aegon_aux_tap_record_b1(L->layer_idx, h, hs);
        }
        acc_mlp += read_utimer() - ts1;
    }

    sub_ticks[0] += acc_dn;
    sub_ticks[1] += acc_attn;
    sub_ticks[2] += acc_mlp;
}

static int op_run_qwen35_slab(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 4 || n_out < 3) return -1;
    const qwen35_slab_desc_t *sd = (const qwen35_slab_desc_t *)pra[1].buf.pv;
    if (qwen35_slab_check_striped(sd) != 0) return -2;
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
    float *h = (float *)(g_l2_scratch + 0u);
    uint64_t sub_ticks[3] = {0};

    __builtin_memcpy(h, h_in, hs * sizeof(float));

    int locked = 0;
    locked = hvx_enter();

    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    run_qwen35_slab_b1_body(slab, sd, sd->pos, aux, state_buf, sub_ticks);
    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    hvx_leave(locked);

    __builtin_memcpy(h_out, h, hs * sizeof(float));
    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = sd->num_layers;
    stats[3] = 0;
    if (pra[n_in + 2].buf.nLen >= 7u * sizeof(uint64_t)) {
        stats[4] = sub_ticks[0];
        stats[5] = sub_ticks[1];
        stats[6] = sub_ticks[2];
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
    // Sub-3-bit Q3/Q2 + Hadamard extensions:
    // mat_dtypes: 2 bits/slot (0=Q4,1=Q3,2=Q2_G32,3=Q2_G64) for slots 0=qkv_gate/q, 1=k, 2=v, 3=ssm_out/o, 4=shexp_gate, 5=shexp_up, 6=shexp_down
    // had_log2_pack: 4 bits/group: [3:0]=in, [7:4]=out, [11:8]=shexp_in, [15:12]=shexp_down
    uint32_t mat_dtypes;
    uint32_t had_log2_pack;
    uint32_t qkv_gate_hi_off;
    uint32_t ssm_out_hi_off;
    uint32_t q_hi_off;
    uint32_t k_hi_off;
    uint32_t v_hi_off;
    uint32_t o_hi_off;
    uint32_t shexp_gate_hi_off;
    uint32_t shexp_up_hi_off;
    uint32_t shexp_down_hi_off;
    // Generic MoE extensions (0 for Qwen4-35B -> bit-identical legacy behavior):
    //   bit 0: standard 1-stream residual (hc_count==1, skip HC down/up mix)
    //   bit 1: Zero-Shuffle Vhf FP16 head-major KV cache
    //   bit 2: skip Q/K RMSNorm (qk_norm == false)
    //   bit 3: ungated attention (attn_q rows = q_dim, no sigmoid gate)
    //   bit 4: sigmoid + bias router with normalized weights * routed_scaling
    //   bit 5: shared expert has no scalar sigmoid gate (sh_scale = 1.0)
    uint32_t layer_flags;
    float    attention_scale;    // 0 -> fallback 1/sqrt(head_dim)
    uint32_t router_bias_f32_off;// offset of f32[num_experts] bias (0 if none)
    float    routed_scaling;     // multiplier on normalized chosen weights (0 -> 1.0)
    float    router_norm_eps;    // epsilon added to chosen weight sum before dividing
    uint32_t layer_idx;          // global layer index (for aux-hidden tap; formerly _pad_moe)
} qwen4_layer_desc_t;
_Static_assert(sizeof(qwen4_layer_desc_t) == 312, "qwen4_layer_desc_t ABI size mismatch with Rust Qwen4LayerDesc");

#define Q4_LAYER_FLAG_STD_RESIDUAL        (1u << 0)
#define Q4_LAYER_FLAG_KV_FP16             (1u << 1)
#define Q4_LAYER_FLAG_NO_QK_NORM          (1u << 2)
#define Q4_LAYER_FLAG_UNGATED_ATTN        (1u << 3)
#define Q4_LAYER_FLAG_ROUTER_SIGMOID_BIAS (1u << 4)
#define Q4_LAYER_FLAG_NO_SHEXP_GATE       (1u << 5)
#define Q4_LAYER_FLAG_SHORTCONV           (1u << 6)
#define Q4_LAYER_FLAG_KV_Q8               (1u << 7)

static inline uint32_t qwen4_kv_fmt_from_flags(uint32_t lflags) {
    if (lflags & Q4_LAYER_FLAG_KV_Q8) return KV_FMT_Q8;
    if (lflags & Q4_LAYER_FLAG_KV_FP16) return KV_FMT_F16;
    return KV_FMT_F32;
}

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
    uint32_t exps_had_log2;  // 0, 6 (B=64), or 7 (B=128) for rotated Q2_G32 MoE experts
    uint32_t total_top_k;    // canonical top_k to reduce at finish (0 => top_k)
    uint32_t exp_dsp_va[16];
    float    top_w[16];
    uint8_t  exp_slot[16];   // canonical rank k in 0..total_top_k-1 for each item
    qwen4_layer_desc_t next_layer;
} qwen4_moe_step_desc_t;
_Static_assert(sizeof(qwen4_moe_step_desc_t) == 508, "qwen4_moe_step_desc_t ABI size mismatch with Rust Qwen4MoeStepDesc");

// Validate `qwen4_layer_desc_t` against the fixed `g_l2_scratch` and `g_q4_*` slices
// used by `run_qwen4_trunk_inplace`.
static int qwen4_layer_desc_ok(const qwen4_layer_desc_t *L) {
    uint32_t hs = L->hidden_size;
    uint32_t hc = L->hc_count;
    uint32_t lr = L->hc_lowrank;
    uint32_t std_res = (L->layer_flags & Q4_LAYER_FLAG_STD_RESIDUAL) != 0u;
    uint32_t is_shortconv = (L->layer_flags & Q4_LAYER_FLAG_SHORTCONV) != 0u;
    if (hs == 0u || hs > 2048u || (hs & 255u) != 0u) return 0;
    if (hc == 0u || hc > 4u || (uint64_t)hc * (uint64_t)hs > 8192u) return 0;
    if (!std_res && (lr == 0u || lr + hc > 1024u || (lr & 255u) != 0u)) return 0;
    if (L->num_experts == 0u || L->num_experts > 1024u) return 0;
    if (L->top_k == 0u || L->top_k > 16u || L->top_k > L->num_experts) return 0;
    if (L->shexp_inter > 2048u || (L->shexp_inter & 255u) != 0u) return 0;
    if (is_shortconv) {
        if (L->ssm_state_size < 2u || L->ssm_state_size > 8u) return 0;
    } else if (!L->is_full_attn) {
        uint32_t n_kh = L->ssm_num_k_heads;
        uint32_t n_vh = L->ssm_num_v_heads;
        uint32_t d_k = L->ssm_state_size;
        uint32_t inner = L->ssm_inner_size;
        if (n_kh == 0u || n_vh == 0u || n_vh > 32u || d_k == 0u) return 0;
        if (inner == 0u || inner > 4096u || (inner & 255u) != 0u || (inner % n_vh) != 0u) return 0;
        uint64_t qk_dim = (uint64_t)n_kh * (uint64_t)d_k;
        uint64_t qkv_dim = 2u * qk_dim + (uint64_t)inner;
        if (qkv_dim > 8192u || qkv_dim + (uint64_t)inner > 12288u) return 0;
    } else {
        uint32_t n_heads = L->num_heads;
        uint32_t n_kv = L->num_kv_heads;
        uint32_t hd = L->head_dim;
        uint32_t rot = L->rotary_dim;
        if (n_kv == 0u || n_heads < n_kv || (n_heads % n_kv) != 0u) return 0;
        if (hd == 0u || hd > 512u || (hd & 63u) != 0u) return 0;
        if (rot > hd || rot > 128u || (rot & 1u) != 0u) return 0;
        uint64_t q_dim = (uint64_t)n_heads * (uint64_t)hd;
        uint64_t kv_dim = (uint64_t)n_kv * (uint64_t)hd;
        if (q_dim == 0u || q_dim > 4096u || (q_dim & 255u) != 0u) return 0;
        if (kv_dim == 0u || kv_dim > 2048u) return 0;
        uint32_t kv_fmt = qwen4_kv_fmt_from_flags(L->layer_flags);
        if (kv_fmt == KV_FMT_Q8 && !kv_q8_valid_hd(hd)) return 0;
        uint32_t cap_lim = kv_max_capacity_for_fmt(kv_fmt);
        if (L->kv_capacity == 0u || L->kv_capacity > cap_lim) return 0;
    }
    return 1;
}

// Every expert must land inside g_q4_exp_out[16][2048], and each expert kernel's
// fixed stack/scratch buffers and vector alignment requirements must be satisfied.
static int qwen4_moe_step_desc_ok(const qwen4_moe_step_desc_t *D) {
    if (D->top_k > 16u || D->total_top_k > 16u || D->hs > 2048u || D->hc > 4u || D->inter > 2048u) return 0;
    if (D->gate_is_q4k > 7u) return 0;
    for (uint32_t k = 0; k < D->top_k; k++) if (D->exp_slot[k] >= 16u) return 0;
    if (D->has_next_layer && !qwen4_layer_desc_ok(&D->next_layer)) return 0;
    if (D->top_k > 0u) {
        if (D->gate_is_q4k <= 1u) {
            // GGUF Q2_K / Q4_K: run_q2k_experts_slice allocates float inter_buf[512]
            if (D->hs == 0u || (D->hs & 255u) != 0u) return 0;
            if (D->inter == 0u || D->inter > 512u || (D->inter & 255u) != 0u) return 0;
        } else if (D->gate_is_q4k <= 5u) {
            // .aegon Q2_G32 (2), Q2_G64 (3), Q3_G32 (4), mixed (5): in_q0..3[256] holds 1024 elems
            if (D->hs == 0u || (D->hs & 511u) != 0u) return 0;
            if (D->inter == 0u || D->inter > 1024u || (D->inter & 511u) != 0u) return 0;
            if (D->gate_is_q4k == 5u) {
                for (uint32_t k = 0; k < D->top_k; k++) {
                    if (aegon_exp_dtype_at(D->up_is_q4k, k) > AEGON_EXP_DTYPE_Q3_G32) return 0;
                }
            }
        } else {
            // Striped Q4_G32 (6) / Q3_G32 (7): g_l2_scratch holds hs<=2048, inter<=2048.
            // down_is_q4k may override the down-projection format (e.g. LFM2.5 Q3 gate/up + Q4 down with inter=1792).
            if (D->down_is_q4k > 7u) return 0;
            uint32_t in_align_mask = (D->gate_is_q4k == 7u) ? 511u : 255u;
            if (D->hs == 0u || (D->hs & in_align_mask) != 0u) return 0;
            uint32_t dn_fmt = (D->down_is_q4k >= 4u) ? D->down_is_q4k : D->gate_is_q4k;
            uint32_t dn_align_mask = (dn_fmt == 5u || dn_fmt == 7u) ? 511u : 255u;
            if (D->inter == 0u || (D->inter & dn_align_mask) != 0u) return 0;
        }
    }
    return 1;
}

// Quantize `g_q4_mixed_in` and dispatch routed MoE experts for Methods 9, 14, and 15.
// gate_is_q4k:
//   0/1 = GGUF Q2_K / Q4_K (legacy)
//   2   = homogeneous .aegon Q2_G32 (legacy)
//   3   = homogeneous .aegon Q2_G64 (legacy)
//   4   = homogeneous .aegon Q3_G32
//   5   = mixed .aegon (per-item 2-bit dtype packed in `up_is_q4k`: 0=Q2_G64, 1=Q2_G32, 2=Q3_G32)
//   6/7 = EXP_FMT_Q4_STRIPE / EXP_FMT_Q3_STRIPE (MiniCPM5 / LFM2.5)
static inline int q4_dispatch_single_token_experts(const qwen4_moe_step_desc_t *D) {
    uint32_t top_k = D->top_k;
    uint32_t hs = D->hs;
    if (D->gate_is_q4k == EXP_FMT_Q4_STRIPE || D->gate_is_q4k == EXP_FMT_Q3_STRIPE) {
        if (!striped_vtcm_ready()) return -2;
        if (D->gate_is_q4k == EXP_FMT_Q3_STRIPE) {
            dispatch_q3_stripe_quant_xb(g_q4_mixed_in, 1u, hs, 0u);
        } else {
            dispatch_q4_stripe_quant_xb(g_q4_mixed_in, 1u, hs);
        }
        __atomic_store_n(&g_ctx.q2g_batch_job.next_group, 0u, __ATOMIC_RELAXED);
        g_ctx.job_kind = JOB_KIND_Q34_EXPERTS;
    } else if (D->gate_is_q4k == 2u) {
        quantize_act_q2g32_had(
            g_q4_mixed_in, hs, D->exps_had_log2,
            g_x_q2g[0], g_x_q2g[1], g_x_q2g[2], g_x_q2g[3],
            g_x_q2g_sc_hf, g_x_q2g_sum_x3
        );
        g_ctx.job_kind = JOB_KIND_Q2G32_EXPERTS;
    } else if (D->gate_is_q4k == 3u) {
        hvx_quantize_act_q2g64_range(
            g_q4_mixed_in, NULL, 0u, D->exps_had_log2, 0u, hs >> 9,
            (HVX_Vector *)g_ctx.x_q2g64[0], (HVX_Vector *)g_ctx.x_q2g64[1],
            (HVX_Vector *)g_ctx.x_q2g64[2], (HVX_Vector *)g_ctx.x_q2g64[3],
            g_ctx.x_q2g64_sc_hf, g_ctx.x_q2g64_sum_even_x3, g_ctx.x_q2g64_sum_odd_x3
        );
        hvx_quantize_act_q2g64_pad_tail(hs, g_ctx.x_q2g64_sc_hf, g_ctx.x_q2g64_sum_even_x3, g_ctx.x_q2g64_sum_odd_x3);
        g_ctx.job_kind = JOB_KIND_Q2G64_EXPERTS;
    } else if (D->gate_is_q4k == 4u) {
        hvx_quantize_act_g32_dual_had(
            g_q4_mixed_in, hs, D->exps_had_log2,
            g_x_q2g[0], g_x_q2g[1], g_x_q2g[2], g_x_q2g[3],
            g_x_q2g_sc_hf, NULL, g_x_q2g_sum_x7
        );
        g_ctx.job_kind = JOB_KIND_Q3G32_EXPERTS;
    } else if (D->gate_is_q4k == 5u) {
        uint32_t need_g64 = 0u, need_g32 = 0u, need_q3 = 0u;
        for (uint32_t k = 0; k < top_k; k++) {
            uint32_t dt = aegon_exp_dtype_at(D->up_is_q4k, k);
            if (dt == AEGON_EXP_DTYPE_Q2_G64) need_g64 = 1u;
            else if (dt == AEGON_EXP_DTYPE_Q2_G32) need_g32 = 1u;
            else need_q3 = 1u;
        }
        if (need_g64) {
            hvx_quantize_act_q2g64_range(
                g_q4_mixed_in, NULL, 0u, D->exps_had_log2, 0u, hs >> 9,
                (HVX_Vector *)g_ctx.x_q2g64[0], (HVX_Vector *)g_ctx.x_q2g64[1],
                (HVX_Vector *)g_ctx.x_q2g64[2], (HVX_Vector *)g_ctx.x_q2g64[3],
                g_ctx.x_q2g64_sc_hf, g_ctx.x_q2g64_sum_even_x3, g_ctx.x_q2g64_sum_odd_x3
            );
            hvx_quantize_act_q2g64_pad_tail(hs, g_ctx.x_q2g64_sc_hf, g_ctx.x_q2g64_sum_even_x3, g_ctx.x_q2g64_sum_odd_x3);
        }
        if (need_g32 || need_q3) {
            hvx_quantize_act_g32_dual_had(
                g_q4_mixed_in, hs, D->exps_had_log2,
                g_x_q2g[0], g_x_q2g[1], g_x_q2g[2], g_x_q2g[3],
                g_x_q2g_sc_hf,
                need_g32 ? g_x_q2g_sum_x3 : NULL,
                need_q3  ? g_x_q2g_sum_x7 : NULL
            );
        }
        g_ctx.job_kind = JOB_KIND_MIXED_AEGON_EXPERTS;
    } else {
        if (!D->gate_is_q4k || !D->up_is_q4k) {
            quantize_act_q2k(g_q4_mixed_in, hs, g_q2k_x_vec, g_q2k_x_sc, g_q2k_x_msum);
        }
        if (D->gate_is_q4k || D->up_is_q4k) {
            quantize_act_q4k(g_q4_mixed_in, hs, g_q4k_x_lo, g_q4k_x_hi, g_q4k_x_sc, g_q4k_x_msum);
        }
        g_ctx.job_kind = JOB_KIND_Q2K_EXPERTS;
    }
    g_ctx.q2k_job.top_k = top_k;
    g_ctx.q2k_job.hs = hs;
    g_ctx.q2k_job.inter = D->inter;
    g_ctx.q2k_job.gate_bytes = D->gate_bytes;
    g_ctx.q2k_job.up_bytes = D->up_bytes;
    g_ctx.q2k_job.gate_is_q4k = D->gate_is_q4k;
    g_ctx.q2k_job.up_is_q4k = D->up_is_q4k;
    g_ctx.q2k_job.down_is_q4k = D->down_is_q4k;
    g_ctx.q2k_job.exps_had_log2 = D->exps_had_log2;
    g_ctx.q2k_job.exp_out_base = g_q4_exp_out[0];
    g_ctx.q2k_job.exp_w_base = g_q4_exp_w;
    for (uint32_t k = 0; k < top_k; k++) {
        g_ctx.q2k_job.exp_dsp_va[k] = D->exp_dsp_va[k];
        g_ctx.q2k_job.top_w[k] = D->top_w[k];
        g_ctx.q2k_job.exp_slot[k] = D->exp_slot[k];
    }
    dispatch_current_job();
    return 0;
}

// Deterministic MoE router shared verbatim by B=1 and B=2..32 trunks:
//   - is_sigmoid_bias == 0: Qwen4-35B softmax -> top-k -> renormalize (bit-identical legacy)
//   - is_sigmoid_bias == 1: exact f32 sigmoid -> top-k by (s + bias) with lower-index tie-break
//                           -> w_k = (s_{idx[k]} / (sum + norm_eps)) * routed_scaling
static void q4_route_select(
    float *logits,
    const float *bias,
    uint32_t n_exp,
    uint32_t top_k,
    uint32_t is_sigmoid_bias,
    float routed_scaling,
    float norm_eps,
    qwen4_route_out_t *ro
) {
    if (!is_sigmoid_bias) {
        float max_r = -1e30f;
        for (uint32_t e = 0u; e < n_exp; e++) {
            if (logits[e] > max_r) max_r = logits[e];
        }
        float sum_r = 0.0f;
        for (uint32_t e = 0u; e < n_exp; e++) {
            logits[e] = dsp_expf_fast(logits[e] - max_r);
            sum_r += logits[e];
        }
        float inv_r = 1.0f / sum_r;
        for (uint32_t e = 0u; e < n_exp; e++) logits[e] *= inv_r;

        for (uint32_t k = 0u; k < top_k; k++) {
            ro->top_idx[k] = 0u;
            ro->top_w[k] = -1e30f;
        }
        for (uint32_t e = 0u; e < n_exp; e++) {
            float p = logits[e];
            if (p > ro->top_w[top_k - 1u]) {
                uint32_t ins = top_k - 1u;
                while (ins > 0u && p > ro->top_w[ins - 1u]) {
                    ro->top_idx[ins] = ro->top_idx[ins - 1u];
                    ro->top_w[ins] = ro->top_w[ins - 1u];
                    ins--;
                }
                ro->top_idx[ins] = e;
                ro->top_w[ins] = p;
            }
        }
        float top_sum = 0.0f;
        for (uint32_t k = 0u; k < top_k; k++) top_sum += ro->top_w[k];
        float inv_top = top_sum > 0.0f ? (1.0f / top_sum) : 1.0f;
        for (uint32_t k = 0u; k < top_k; k++) ro->top_w[k] *= inv_top;
        return;
    }

    float choice[16];
    for (uint32_t k = 0u; k < top_k; k++) {
        ro->top_idx[k] = 0u;
        ro->top_w[k] = 0.0f;
        choice[k] = -1e38f;
    }
    for (uint32_t e = 0u; e < n_exp; e++) {
        float s = 1.0f / (1.0f + dsp_expf(-logits[e]));
        float c = bias ? (s + bias[e]) : s;
        if (c > choice[top_k - 1u]) {
            uint32_t ins = top_k - 1u;
            while (ins > 0u && c > choice[ins - 1u]) {
                ro->top_idx[ins] = ro->top_idx[ins - 1u];
                ro->top_w[ins]   = ro->top_w[ins - 1u];
                choice[ins]      = choice[ins - 1u];
                ins--;
            }
            ro->top_idx[ins] = e;
            ro->top_w[ins]   = s;
            choice[ins]      = c;
        }
    }
    float top_sum = 0.0f;
    for (uint32_t k = 0u; k < top_k; k++) top_sum += ro->top_w[k];
    float denom = top_sum + norm_eps;
    float scale = (routed_scaling != 0.0f) ? routed_scaling : 1.0f;
    for (uint32_t k = 0u; k < top_k; k++) {
        ro->top_w[k] = (denom > 0.0f) ? ((ro->top_w[k] / denom) * scale) : 0.0f;
    }
}

// Time per step of the single-token trunk, in utimer ticks (19.2 MHz). Read and reset by the host
// through Method 16 op_code 2, flags 5. Names are in `Q4_TRUNK_STEPS` in qwen4_moe_dsp.rs.
enum {
    Q4T_HC_NORM, Q4T_HC_DOWN, Q4T_HC_UP, Q4T_HC_MIX, Q4T_QKV, Q4T_BETA, Q4T_CONV, Q4T_DELTANET, Q4T_SSM_OUT,
    Q4T_ATTN_QKV, Q4T_ATTN, Q4T_ATTN_OUT, Q4T_INJECT, Q4T_ROUTER, Q4T_TOPK, Q4T_SHEXP, Q4T_LAYERS, Q4T_COUNT
};
static uint64_t g_q4_step_ticks[Q4T_COUNT];
static uint64_t g_q4_step_last;
static inline void q4_step_done(uint32_t step) {
    uint64_t now = read_utimer();
    g_q4_step_ticks[step] += now - g_q4_step_last;
    g_q4_step_last = now;
}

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
    if (hc == g_ctx.n_threads && (hs & 255u) == 0u && hc_hs > 256u) {
        g_ctx.job_kind = JOB_KIND_HC_NORM_QUANT;
        g_ctx.hc_nq_job.h_streams = h_streams;
        g_ctx.hc_nq_job.weight = nw;
        g_ctx.hc_nq_job.out = hc_norm_buf;
        g_ctx.hc_nq_job.hs = hs;
        g_ctx.hc_nq_job.eps = eps;
        g_ctx.quant_job.src0 = hc_norm_buf;
        g_ctx.quant_job.src1 = NULL;
        g_ctx.quant_job.cols = hc_hs;
        g_ctx.quant_job.batch = 1u;
        g_ctx.quant_job.had_log2 = 0u;
        g_ctx.quant_job.qmask = QMASK_Q4;
        dispatch_current_job();
    } else {
        for (uint32_t s = 0; s < hc; s++) {
            dsp_rmsnorm(h_streams + s * hs, nw + s * hs, hs, eps, hc_norm_buf + s * hs);
        }
        dispatch_quant_act(hc_norm_buf, hc_hs);
    }
    q4_step_done(Q4T_HC_NORM);
    dispatch_q4_gemv_maybe_udma(slab + down_qs_off, (const uint16_t *)(slab + down_sc_off), lr + hc, hc_hs, 0, down_buf);
    q4_step_done(Q4T_HC_DOWN);

    for (uint32_t i = 0; i < lr; i++) {
        down_buf[i] = dsp_silu_fast(down_buf[i] * inv_hc);
    }
    for (uint32_t s = 0; s < hc; s++) {
        inj_out[s] = 2.0f * dsp_sigmoid_fast(down_buf[lr + s] * inv_hc);
    }
    dispatch_quant_act(down_buf, lr);
    dispatch_q4_gemv_maybe_udma(slab + up_qs_off, (const uint16_t *)(slab + up_sc_off), hc_hs, lr, 0, up_buf);
    q4_step_done(Q4T_HC_UP);

    // 4-HVX parallel sigmoid mix (kills 655,360 scalar expf@plt/tok on Qwen4!)
    dispatch_hc_sigmoid_mix(up_buf, hc_norm_buf, mixed_out, hs, hc, inv_hc);
    q4_step_done(Q4T_HC_MIX);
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
    uint32_t d_v = n_vh ? (inner / n_vh) : 0u;
    uint32_t qk_dim = n_kh * d_k;
    uint32_t qkv_dim = 2u * qk_dim + inner;
    uint32_t pos = L->pos;
    uint32_t lflags = L->layer_flags;
    uint32_t std_res = (lflags & Q4_LAYER_FLAG_STD_RESIDUAL) != 0u;
    uint32_t kv_fmt = qwen4_kv_fmt_from_flags(lflags);
    uint32_t qk_norm = (lflags & Q4_LAYER_FLAG_NO_QK_NORM) == 0u;
    uint32_t gated_attn = (lflags & Q4_LAYER_FLAG_UNGATED_ATTN) == 0u;
    uint32_t sig_bias_router = (lflags & Q4_LAYER_FLAG_ROUTER_SIGMOID_BIAS) != 0u;
    uint32_t no_shexp_gate = (lflags & Q4_LAYER_FLAG_NO_SHEXP_GATE) != 0u;
    uint32_t is_shortconv = (lflags & Q4_LAYER_FLAG_SHORTCONV) != 0u;
    g_q4_cur_layer_idx = L->layer_idx;
    float eps = L->rms_norm_eps;
    float attn_scale = (L->attention_scale > 0.0f) ? L->attention_scale : (1.0f / dsp_sqrtf((float)hd));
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

    g_q4_step_last = read_utimer();
    g_q4_step_ticks[Q4T_LAYERS]++; // A count, not a time.

    // 1. Attention Hyper-Connection mix (or standard 1-stream RMSNorm)
    if (std_res) {
        dsp_rmsnorm(g_q4_h_streams, (const float *)(slab + L->hc_attn_norm_off), hs, eps, g_q4_mixed_in);
        attn_inj[0] = 1.0f;
        q4_step_done(Q4T_HC_MIX);
    } else {
        dsp_hc_mix(
            g_q4_h_streams, slab,
            L->hc_attn_norm_off,
            L->hc_attn_down_qs_off, L->hc_attn_down_sc_off,
            L->hc_attn_up_qs_off, L->hc_attn_up_sc_off,
            hs, hc, lr, eps,
            hc_norm_buf, down_buf, hc_up_buf,
            g_q4_mixed_in, attn_inj
        );
    }
    if (__builtin_expect(g_q4_dbg_enabled, 0)) {
        q4_dbg_record_f32(g_q4_dbg_layer, g_q4_dbg_tok, 0u, g_q4_mixed_in, hs);
    }
    uint32_t md = L->mat_dtypes;
    uint32_t hp = L->had_log2_pack;
    {
        uint32_t in_qmask = qmask_for_mat(mat_dtype_at(md, 0u), mat_is_striped(md, 0u));
        if (L->is_full_attn) {
            in_qmask |= qmask_for_mat(mat_dtype_at(md, 1u), mat_is_striped(md, 1u));
            in_qmask |= qmask_for_mat(mat_dtype_at(md, 2u), mat_is_striped(md, 2u));
        }
        dispatch_quant_act_ex(g_q4_mixed_in, hs, in_qmask, had_at(hp, 0u));
    }

    // 2. DeltaNet, ShortConv, or Full GQA
    if (is_shortconv) {
        dispatch_mat_gemv_ex(
            mat_dtype_at(md, 0u), mat_is_striped(md, 0u),
            slab + L->qkv_gate_qs_off, slab + L->qkv_gate_hi_off, (const uint16_t *)(slab + L->qkv_gate_sc_off),
            3u * hs, hs, qkv_gate_buf
        );
        q4_step_done(Q4T_QKV);

        g_ctx.job_kind = JOB_KIND_SHORTCONV;
        g_ctx.shortconv_job.bcx_in = qkv_gate_buf;
        g_ctx.shortconv_job.conv_w_t = (const float *)(slab + L->ssm_conv1d_off);
        g_ctx.shortconv_job.conv_hist = (float *)(state_buf + L->state_conv_off);
        g_ctx.shortconv_job.y_out = attn_out;
        g_ctx.shortconv_job.hs = hs;
        g_ctx.shortconv_job.kernel = L->ssm_state_size;
        g_ctx.shortconv_job.batch = 1u;
        g_ctx.shortconv_job.snap_conv_base = NULL;
        g_ctx.shortconv_job.snap_stride_f32 = 0u;
        dispatch_current_job();
        q4_step_done(Q4T_CONV);

        {
            uint32_t out_dt = mat_dtype_at(md, 3u), out_st = mat_is_striped(md, 3u);
            dispatch_quant_act_ex(attn_out, hs, qmask_for_mat(out_dt, out_st), had_at(hp, 1u));
            dispatch_mat_gemv_ex(
                out_dt, out_st,
                slab + L->ssm_out_qs_off, slab + L->ssm_out_hi_off, (const uint16_t *)(slab + L->ssm_out_sc_off),
                hs, hs, sublayer_out
            );
        }
        q4_step_done(Q4T_SSM_OUT);
    } else if (!L->is_full_attn) {
        dispatch_mat_gemv(
            mat_dtype_at(md, 0u),
            slab + L->qkv_gate_qs_off, slab + L->qkv_gate_hi_off, (const uint16_t *)(slab + L->qkv_gate_sc_off),
            qkv_dim + inner, hs, qkv_gate_buf
        );
        q4_step_done(Q4T_QKV);
        dispatch_f32_gemv(
            (const float *)(slab + L->beta_alpha_f32_off), NULL,
            g_q4_mixed_in, beta_alpha, NULL, 2u * n_vh, hs
        );
        q4_step_done(Q4T_BETA);

        g_ctx.job_kind = JOB_KIND_CONV_SILU;
        g_ctx.conv_job.qkv_in = qkv_gate_buf;
        g_ctx.conv_job.conv_w = (const float *)(slab + L->ssm_conv1d_off);
        g_ctx.conv_job.conv_hist = (float *)(state_buf + L->state_conv_off);
        g_ctx.conv_job.conv_out = conv_out;
        g_ctx.conv_job.qkv_dim = qkv_dim;
        dispatch_current_job();
        q4_step_done(Q4T_CONV);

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
        q4_step_done(Q4T_DELTANET);

        {
            uint32_t out_dt = mat_dtype_at(md, 3u);
            dispatch_quant_act_ex(attn_out, inner, qmask_for_dtype(out_dt), had_at(hp, 1u));
            dispatch_mat_gemv(
                out_dt,
                slab + L->ssm_out_qs_off, slab + L->ssm_out_hi_off, (const uint16_t *)(slab + L->ssm_out_sc_off),
                hs, inner, sublayer_out
            );
        }
        q4_step_done(Q4T_SSM_OUT);
    } else {
        float *q_gate_buf = qkv_gate_buf;
        float *q_buf = conv_out;
        float *gate_attn_buf = conv_out + q_dim;
        const float *q_nw = qk_norm ? (const float *)(slab + L->q_norm_off) : NULL;
        const float *k_nw = qk_norm ? (const float *)(slab + L->k_norm_off) : NULL;

        dispatch_mat_gemv_ex(
            mat_dtype_at(md, 0u), mat_is_striped(md, 0u),
            slab + L->q_qs_off, slab + L->q_hi_off, (const uint16_t *)(slab + L->q_sc_off),
            gated_attn ? (q_dim * 2u) : q_dim, hs, gated_attn ? q_gate_buf : q_buf
        );
        dispatch_mat_gemv_ex(mat_dtype_at(md, 1u), mat_is_striped(md, 1u), slab + L->k_qs_off, slab + L->k_hi_off, (const uint16_t *)(slab + L->k_sc_off), kv_dim, hs, k_buf);
        dispatch_mat_gemv_ex(mat_dtype_at(md, 2u), mat_is_striped(md, 2u), slab + L->v_qs_off, slab + L->v_hi_off, (const uint16_t *)(slab + L->v_sc_off), kv_dim, hs, v_buf);
        q4_step_done(Q4T_ATTN_QKV);

        if (gated_attn) {
            for (uint32_t head = 0; head < n_heads; head++) {
                const float *q_src = q_gate_buf + head * (hd * 2u);
                const float *g_src = q_src + hd;
                __builtin_memcpy(gate_attn_buf + head * hd, g_src, hd * sizeof(float));
                float *qd = q_buf + head * hd;
                if (q_nw) {
                    dsp_rmsnorm(q_src, q_nw, hd, eps, qd);
                } else {
                    __builtin_memcpy(qd, q_src, hd * sizeof(float));
                }
                hvx_rope_head(qd, rotary_dim, cos_t, sin_t);
            }
        } else {
            for (uint32_t head = 0; head < n_heads; head++) {
                float *qd = q_buf + head * hd;
                if (q_nw) dsp_rmsnorm(qd, q_nw, hd, eps, qd);
                hvx_rope_head(qd, rotary_dim, cos_t, sin_t);
            }
        }

        const float *kv_k_arg = NULL;
        const float *kv_v_arg = NULL;
        if (kv_fmt == KV_FMT_Q8) {
            uint8_t *kv_k_raw = state_buf + L->kv_k_off;
            uint8_t *kv_v_raw = state_buf + L->kv_v_off;
            for (uint32_t head = 0; head < n_kv; head++) {
                size_t hs_idx = (size_t)head * L->kv_capacity + pos;
                float *kh = k_buf + head * hd;
                if (k_nw) dsp_rmsnorm(kh, k_nw, hd, eps, kh);
                hvx_rope_head(kh, rotary_dim, cos_t, sin_t);
                kv_q8_store_kv_row(kv_k_raw, kv_v_raw, kh, v_buf + head * hd, hs_idx, n_kv, L->kv_capacity, hd);
            }
            kv_k_arg = (const float *)kv_k_raw;
            kv_v_arg = (const float *)kv_v_raw;
        } else if (kv_fmt == KV_FMT_F16) {
            uint16_t *kv_k_hf = (uint16_t *)(state_buf + L->kv_k_off);
            uint16_t *kv_v_hf = (uint16_t *)(state_buf + L->kv_v_off);
            for (uint32_t head = 0; head < n_kv; head++) {
                float *kh = k_buf + head * hd;
                if (k_nw) dsp_rmsnorm(kh, k_nw, hd, eps, kh);
                hvx_rope_head(kh, rotary_dim, cos_t, sin_t);
                hvx_store_f32_as_vhf(kh, kv_k_hf + ((size_t)head * L->kv_capacity + pos) * hd, hd);
                hvx_store_f32_as_vhf(v_buf + head * hd, kv_v_hf + ((size_t)head * L->kv_capacity + pos) * hd, hd);
            }
            kv_k_arg = (const float *)kv_k_hf;
            kv_v_arg = (const float *)kv_v_hf;
        } else {
            float *kv_k_base = (float *)(state_buf + L->kv_k_off);
            float *kv_v_base = (float *)(state_buf + L->kv_v_off);
            float *k_dst = kv_k_base + (size_t)pos * kv_dim;
            for (uint32_t head = 0; head < n_kv; head++) {
                float *kd = k_dst + head * hd;
                if (k_nw) {
                    dsp_rmsnorm(k_buf + head * hd, k_nw, hd, eps, kd);
                } else {
                    __builtin_memcpy(kd, k_buf + head * hd, hd * sizeof(float));
                }
                hvx_rope_head(kd, rotary_dim, cos_t, sin_t);
            }
            __builtin_memcpy(kv_v_base + (size_t)pos * kv_dim, v_buf, kv_dim * sizeof(float));
            kv_k_arg = kv_k_base;
            kv_v_arg = kv_v_base;
        }
        (void)head_tmp;

        g_ctx.job_kind = JOB_KIND_ATTN;
        g_ctx.attn_job.q_buf = q_buf;
        g_ctx.attn_job.kv_k_base = kv_k_arg;
        g_ctx.attn_job.kv_v_base = kv_v_arg;
        g_ctx.attn_job.gate_buf = gated_attn ? gate_attn_buf : NULL;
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
        g_ctx.attn_job.kv_fmt = kv_fmt;
        g_ctx.attn_job.head_gate_buf = NULL;
        dispatch_current_job();
        q4_step_done(Q4T_ATTN);

        {
            uint32_t out_dt = mat_dtype_at(md, 3u), out_st = mat_is_striped(md, 3u);
            dispatch_quant_act_ex(attn_out, q_dim, qmask_for_mat(out_dt, out_st), had_at(hp, 1u));
            dispatch_mat_gemv_ex(out_dt, out_st, slab + L->o_qs_off, slab + L->o_hi_off, (const uint16_t *)(slab + L->o_sc_off), hs, q_dim, sublayer_out);
        }
        q4_step_done(Q4T_ATTN_OUT);
    }

    // 3. Inject attention output into Hyper-Connection / residual stream (HVX vectorized!)
    if (__builtin_expect(g_q4_dbg_enabled, 0)) {
        q4_dbg_record_f32(g_q4_dbg_layer, g_q4_dbg_tok, 1u, sublayer_out, hs);
    }
    {
        uint32_t hs_v = hs >> 5;
        const HVX_Vector *sub_v = (const HVX_Vector *)sublayer_out;
        for (uint32_t s = 0; s < hc; s++) {
            HVX_Vector vw = hvx_splat_f32(attn_inj[s]);
            HVX_Vector *hv = (HVX_Vector *)(g_q4_h_streams + (size_t)s * hs);
            for (uint32_t v = 0; v < hs_v; v++) {
                hv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sub_v[v], vw), hv[v]));
            }
        }
    }
    if (__builtin_expect(g_q4_dbg_enabled, 0)) {
        q4_dbg_record_f32(g_q4_dbg_layer, g_q4_dbg_tok, 2u, g_q4_h_streams, hc * hs);
    }

    q4_step_done(Q4T_INJECT);

    // 4. FFN Hyper-Connection mix (or standard 1-stream post-attn RMSNorm)
    if (std_res) {
        dsp_rmsnorm(g_q4_h_streams, (const float *)(slab + L->hc_ffn_norm_off), hs, eps, g_q4_mixed_in);
        g_q4_ffn_inj[0] = 1.0f;
    } else {
        dsp_hc_mix(
            g_q4_h_streams, slab,
            L->hc_ffn_norm_off,
            L->hc_ffn_down_qs_off, L->hc_ffn_down_sc_off,
            L->hc_ffn_up_qs_off, L->hc_ffn_up_sc_off,
            hs, hc, lr, eps,
            hc_norm_buf, down_buf, hc_up_buf,
            g_q4_mixed_in, g_q4_ffn_inj
        );
    }
    if (__builtin_expect(g_q4_dbg_enabled, 0)) {
        q4_dbg_record_f32(g_q4_dbg_layer, g_q4_dbg_tok, 3u, g_q4_mixed_in, hs);
    }

    // 5. Router (4-thread HVX exact F32 GEMV -> softmax or sigmoid+bias -> Top-K normalized)
    uint32_t n_exp = L->num_experts;
    uint32_t top_k = L->top_k;
    dispatch_f32_gemv(
        (const float *)(slab + L->router_f32_off), NULL,
        g_q4_mixed_in, router_logits, NULL, n_exp, hs
    );
    q4_step_done(Q4T_ROUTER);
    const float *r_bias = (L->router_bias_f32_off != 0u) ? (const float *)(slab + L->router_bias_f32_off) : NULL;
    q4_route_select(
        router_logits, r_bias, n_exp, top_k,
        sig_bias_router, L->routed_scaling, L->router_norm_eps, route_out
    );
    if (__builtin_expect(g_q4_dbg_enabled, 0)) {
        uint32_t rwords[32];
        for (uint32_t k = 0; k < top_k; k++) {
            rwords[k] = route_out->top_idx[k];
            union { float f; uint32_t u; } wf = { route_out->top_w[k] };
            rwords[top_k + k] = wf.u;
        }
        q4_dbg_record_u32(g_q4_dbg_layer, g_q4_dbg_tok, 4u, rwords, top_k * 2u);
    }

    q4_step_done(Q4T_TOPK);

    // 6. Optional Shared Expert (gated, ungated, or absent when shexp_inter == 0)
    if (L->shexp_inter == 0u) {
        __builtin_memset(g_q4_shexp_out, 0, (size_t)hs * sizeof(float));
    } else {
        float sh_scale = 1.0f;
        if (!no_shexp_gate) {
            const float *sh_inp = (const float *)(slab + L->shexp_gate_inp_off);
            uint32_t hs_v = hs >> 5;
            const HVX_Vector *mv = (const HVX_Vector *)g_q4_mixed_in;
            uint32_t sh_al = (((uintptr_t)sh_inp) & 127u) == 0u;
            HVX_Vector acc = Q6_V_vzero();
            if (sh_al) {
                const HVX_Vector *sv = (const HVX_Vector *)sh_inp;
                for (uint32_t v = 0; v < hs_v; v++) acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(mv[v], sv[v]));
            } else {
                for (uint32_t v = 0; v < hs_v; v++) acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(mv[v], hvx_load_unaligned(sh_inp + (v << 5))));
            }
            sh_scale = dsp_sigmoid_fast(hvx_reduce_qf32_scalar(acc));
        }

        {
            uint32_t sg_dt = mat_dtype_at(md, 4u), sg_st = mat_is_striped(md, 4u);
            uint32_t su_dt = mat_dtype_at(md, 5u), su_st = mat_is_striped(md, 5u);
            uint32_t sd_dt = mat_dtype_at(md, 6u), sd_st = mat_is_striped(md, 6u);
            uint32_t s_in_had = had_at(hp, 2u);
            uint32_t s_dn_had = had_at(hp, 3u);
            dispatch_quant_act_ex(g_q4_mixed_in, hs, qmask_for_mat(sg_dt, sg_st) | qmask_for_mat(su_dt, su_st), s_in_had);
            if (sg_dt == su_dt && sg_st == 0u && su_st == 0u && sd_st == 0u) {
                if (sg_dt == MAT_DTYPE_Q2_G64 || sg_dt == MAT_DTYPE_Q2_G32) {
                    dispatch_q2_gemv_glu_quant(
                        slab + L->shexp_gate_qs_off, (const uint16_t *)(slab + L->shexp_gate_sc_off),
                        slab + L->shexp_up_qs_off,   (const uint16_t *)(slab + L->shexp_up_sc_off),
                        L->shexp_inter, hs, (sg_dt == MAT_DTYPE_Q2_G64) ? 1u : 0u, 1u, sd_dt, s_dn_had
                    );
                } else if (sg_dt == MAT_DTYPE_Q3_G32) {
                    dispatch_q3_gemv_glu_quant_full(
                        slab + L->shexp_gate_qs_off, slab + L->shexp_gate_hi_off, (const uint16_t *)(slab + L->shexp_gate_sc_off),
                        slab + L->shexp_up_qs_off,   slab + L->shexp_up_hi_off,   (const uint16_t *)(slab + L->shexp_up_sc_off),
                        L->shexp_inter, hs, 1u, sd_dt, s_dn_had
                    );
                } else {
                    dispatch_q4_gemv_glu_quant_full(
                        slab + L->shexp_gate_qs_off, (const uint16_t *)(slab + L->shexp_gate_sc_off),
                        slab + L->shexp_up_qs_off,   (const uint16_t *)(slab + L->shexp_up_sc_off),
                        L->shexp_inter, hs, 1u, sd_dt, s_dn_had
                    );
                }
            } else {
                dispatch_mat_gemv_ex(sg_dt, sg_st, slab + L->shexp_gate_qs_off, slab + L->shexp_gate_hi_off, (const uint16_t *)(slab + L->shexp_gate_sc_off), L->shexp_inter, hs, shexp_gate);
                dispatch_mat_gemv_ex(su_dt, su_st, slab + L->shexp_up_qs_off,   slab + L->shexp_up_hi_off,   (const uint16_t *)(slab + L->shexp_up_sc_off),   L->shexp_inter, hs, shexp_up);
                dispatch_glu_quant_ex_st(shexp_gate, shexp_up, L->shexp_inter, 1u, sd_dt, s_dn_had, sd_st);
            }
            dispatch_mat_gemv_ex(sd_dt, sd_st, slab + L->shexp_down_qs_off, slab + L->shexp_down_hi_off, (const uint16_t *)(slab + L->shexp_down_sc_off), hs, L->shexp_inter, sublayer_out);
        }
        if (no_shexp_gate) {
            __builtin_memcpy(g_q4_shexp_out, sublayer_out, (size_t)hs * sizeof(float));
        } else {
            uint32_t hs_v = hs >> 5;
            HVX_Vector vsc = hvx_splat_f32(sh_scale);
            const HVX_Vector *sv = (const HVX_Vector *)sublayer_out;
            HVX_Vector *dv = (HVX_Vector *)g_q4_shexp_out;
            for (uint32_t v = 0; v < hs_v; v++) {
                dv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(sv[v], vsc));
            }
        }
    }
    q4_step_done(Q4T_SHEXP);
    if (__builtin_expect(g_q4_dbg_enabled, 0)) {
        q4_dbg_record_f32(g_q4_dbg_layer, g_q4_dbg_tok, 5u, g_q4_shexp_out, hs);
    }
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
    if (!qwen4_layer_desc_ok(L)) return -2;
    const float *aux = (const float *)pra[1].buf.pv;
    const float *h_in = (const float *)pra[2].buf.pv;
    qwen4_route_out_t *ro = (qwen4_route_out_t *)pra[n_in].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 1].buf.pv;

    __builtin_memcpy(g_q4_h_streams, h_in, (size_t)L->hc_count * L->hidden_size * sizeof(float));

    int locked = 0;
    locked = hvx_enter();
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();

    run_qwen4_trunk_inplace(L, aux, ro);

    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    hvx_leave(locked);

    if (n_out >= 3u && pra[n_in + 2u].buf.nLen >= (size_t)L->hidden_size * sizeof(float)) {
        __builtin_memcpy(pra[n_in + 2u].buf.pv, g_q4_mixed_in, (size_t)L->hidden_size * sizeof(float));
    }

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
    if (!qwen4_moe_step_desc_ok(D)) return -2;
    const float *aux = (const float *)pra[1].buf.pv;
    qwen4_route_out_t *ro = (qwen4_route_out_t *)pra[n_in].buf.pv;
    float *h_out = (float *)pra[n_in + 1].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 2].buf.pv;

    uint32_t hs = D->hs;
    uint32_t hc = D->hc;

    int locked = 0;
    locked = hvx_enter();
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();

    // 1. Quantize g_q4_mixed_in into expert format & run top_k experts in one 4-HVX dispatch!
    uint32_t total_top_k = D->total_top_k ? D->total_top_k : D->top_k;
    if (D->top_k > 0u) {
        int rc = q4_dispatch_single_token_experts(D);
        if (rc != 0) { hvx_leave(locked); return rc; }
    }

    // 2. Canonical rank-order reduction (k = 0..total_top_k-1) + shared expert + HC inject!
    hvx_qwen4_moe_reduce_and_inject(
        g_q4_shexp_out, g_q4_exp_out[0], g_q4_exp_w, total_top_k,
        g_q4_ffn_inj, g_q4_h_streams, hs, hc
    );
    aegon_aux_tap_record_b1(g_q4_cur_layer_idx, g_q4_h_streams, hs);
    if (__builtin_expect(g_q4_dbg_enabled, 0)) {
        q4_dbg_record_f32(g_q4_dbg_layer, g_q4_dbg_tok, 6u, g_q4_h_streams, hc * hs);
        g_q4_dbg_layer++;
    }
    uint64_t t_moe = read_utimer();

    // 3. Optionally fuse the entire next layer's dense trunk right inside the same RPC!
    if (D->has_next_layer) {
        run_qwen4_trunk_inplace(&D->next_layer, aux, ro);
    }
    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    hvx_leave(locked);

    if (D->return_h_streams == 1u) {
        __builtin_memcpy(h_out, g_q4_h_streams, (size_t)hc * hs * sizeof(float));
    } else if (D->return_h_streams == 2u) {
        __builtin_memcpy(h_out, g_q4_mixed_in, (size_t)hs * sizeof(float));
    }
    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = t_moe - t0;
    stats[3] = t1 - t_moe;
    return 0;
}

static inline void dispatch_quant_xb(const float *x_all, uint32_t batch, uint32_t cols) {
    g_ctx.job_kind = JOB_KIND_QUANT_B;
    g_ctx.quant_job.src0 = x_all;
    g_ctx.quant_job.src1 = NULL;
    g_ctx.quant_job.cols = cols;
    g_ctx.quant_job.batch = batch;
    g_ctx.quant_job.had_log2 = 0u;
    g_ctx.quant_job.qmask = QMASK_Q4;
    dispatch_current_job();
}

static inline void dispatch_q4_gemm_b_mode(
    const uint8_t *qs_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out,
    uint32_t udma_mode, uint32_t tile_cap, uint32_t *out_dm_status, uint32_t *out_sw_flags
) {
    g_ctx.job_kind = (udma_mode != 0u) ? JOB_KIND_Q4_GEMM_B_UDMA : JOB_KIND_Q4_GEMM_B;
    g_ctx.gemm_b_job.qs_all = qs_all;
    g_ctx.gemm_b_job.sc_all = sc_all;
    g_ctx.gemm_b_job.rows = rows;
    g_ctx.gemm_b_job.cols = cols;
    g_ctx.gemm_b_job.batch = batch;
    g_ctx.gemm_b_job.out = out;
    g_ctx.gemm_b_job.udma_mode = udma_mode;
    g_ctx.gemm_b_job.udma_tile_cap = tile_cap ? tile_cap : UDMA_DEFAULT_TILE_CAP;
    g_ctx.gemm_b_job.top2_mode = 0u;
    g_ctx.gemm_b_job.udma_status = 0u;
    g_ctx.gemm_b_job.udma_flags = 0u;
    dispatch_current_job();
    if (out_dm_status) *out_dm_status |= g_ctx.gemm_b_job.udma_status;
    if (out_sw_flags)  *out_sw_flags  |= g_ctx.gemm_b_job.udma_flags;
}

static inline void dispatch_q4_gemm_b_top2_mode(
    const uint8_t *qs_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, aegon_top2_t *out_top2,
    uint32_t udma_mode, uint32_t tile_cap, uint32_t *out_dm_status, uint32_t *out_sw_flags
) {
    for (uint32_t tid = 0u; tid < MAX_WORKERS; tid++) {
        for (uint32_t t = 0u; t < batch; t++) aegon_top2_init(&g_ctx.thr_top2[tid][t]);
    }
    g_ctx.job_kind = (udma_mode != 0u) ? JOB_KIND_Q4_GEMM_B_UDMA : JOB_KIND_Q4_GEMM_B;
    g_ctx.gemm_b_job.qs_all = qs_all;
    g_ctx.gemm_b_job.sc_all = sc_all;
    g_ctx.gemm_b_job.rows = rows;
    g_ctx.gemm_b_job.cols = cols;
    g_ctx.gemm_b_job.batch = batch;
    g_ctx.gemm_b_job.out = NULL;
    g_ctx.gemm_b_job.udma_mode = udma_mode;
    g_ctx.gemm_b_job.udma_tile_cap = tile_cap ? tile_cap : UDMA_DEFAULT_TILE_CAP;
    g_ctx.gemm_b_job.top2_mode = 1u;
    g_ctx.gemm_b_job.udma_status = 0u;
    g_ctx.gemm_b_job.udma_flags = 0u;
    dispatch_current_job();
    if (out_dm_status) *out_dm_status |= g_ctx.gemm_b_job.udma_status;
    if (out_sw_flags)  *out_sw_flags  |= g_ctx.gemm_b_job.udma_flags;
    for (uint32_t t = 0u; t < batch; t++) {
        aegon_top2_t merged = g_ctx.thr_top2[0][t];
        for (uint32_t tid = 1u; tid < g_ctx.n_threads; tid++) {
            aegon_top2_merge(&merged, &g_ctx.thr_top2[tid][t]);
        }
        out_top2[t] = merged;
    }
}

static inline void dispatch_q4_gemm_b_top2(
    const uint8_t *qs_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, aegon_top2_t *out_top2
) {
    uint32_t mode = (udma_runtime_ready()
        && udma_gemv_big_enough(rows, cols)
        && batch <= UDMA_MAX_GEMM_B
        && cols >= 256u
        && (cols & 255u) == 0u) ? g_udma_default_mode : 0u;
    dispatch_q4_gemm_b_top2_mode(qs_all, sc_all, rows, cols, batch, out_top2, mode, UDMA_DEFAULT_TILE_CAP, NULL, NULL);
}

static inline void dispatch_q4_gemm_b(
    const uint8_t *qs_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out
) {
    uint32_t mode = (udma_runtime_ready()
        && udma_gemv_big_enough(rows, cols)
        && batch <= UDMA_MAX_GEMM_B
        && cols >= 256u
        && (cols & 255u) == 0u) ? g_udma_default_mode : 0u;
    dispatch_q4_gemm_b_mode(qs_all, sc_all, rows, cols, batch, out, mode, UDMA_DEFAULT_TILE_CAP, NULL, NULL);
}

static inline void dispatch_quant_q3_xb(const float *x_all, uint32_t batch, uint32_t cols) {
    g_ctx.job_kind = JOB_KIND_QUANT_Q3_B;
    g_ctx.quant_job.src0 = x_all;
    g_ctx.quant_job.src1 = NULL;
    g_ctx.quant_job.cols = cols;
    g_ctx.quant_job.batch = batch;
    g_ctx.quant_job.had_log2 = 0u;
    g_ctx.quant_job.qmask = QMASK_Q3;
    dispatch_current_job();
}

static inline void dispatch_q3_gemm_b_mode(
    const uint8_t *lo2_all, const uint8_t *hi1_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out,
    uint32_t udma_mode, uint32_t tile_cap, uint32_t *out_dm_status, uint32_t *out_sw_flags
) {
    g_ctx.job_kind = (udma_mode != 0u) ? JOB_KIND_Q3_GEMM_B_UDMA : JOB_KIND_Q3_GEMM_B;
    g_ctx.q3_gemm_b_job.lo2_all = lo2_all;
    g_ctx.q3_gemm_b_job.hi1_all = hi1_all;
    g_ctx.q3_gemm_b_job.sc_all  = sc_all;
    g_ctx.q3_gemm_b_job.rows    = rows;
    g_ctx.q3_gemm_b_job.cols    = cols;
    g_ctx.q3_gemm_b_job.batch   = batch;
    g_ctx.q3_gemm_b_job.out     = out;
    g_ctx.q3_gemm_b_job.udma_mode = udma_mode;
    g_ctx.q3_gemm_b_job.udma_tile_cap = tile_cap ? tile_cap : UDMA_DEFAULT_TILE_CAP;
    g_ctx.q3_gemm_b_job.udma_status = 0u;
    g_ctx.q3_gemm_b_job.udma_flags = 0u;
    dispatch_current_job();
    if (out_dm_status) *out_dm_status |= g_ctx.q3_gemm_b_job.udma_status;
    if (out_sw_flags)  *out_sw_flags  |= g_ctx.q3_gemm_b_job.udma_flags;
}

static inline void dispatch_q3_gemm_b(
    const uint8_t *lo2_all, const uint8_t *hi1_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out
) {
    uint32_t mode = (udma_runtime_ready()
        && udma_gemv_big_enough(rows, cols)
        && batch <= UDMA_MAX_GEMM_B
        && cols >= 512u
        && (cols & 511u) == 0u) ? g_udma_default_mode : 0u;
    dispatch_q3_gemm_b_mode(lo2_all, hi1_all, sc_all, rows, cols, batch, out, mode, UDMA_DEFAULT_TILE_CAP, NULL, NULL);
}

static inline void dispatch_q2g32_gemm_b(
    const uint8_t *qs_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out
) {
    g_ctx.job_kind = JOB_KIND_Q2_G32_GEMM_B;
    g_ctx.gemm_b_job.qs_all = qs_all;
    g_ctx.gemm_b_job.sc_all = sc_all;
    g_ctx.gemm_b_job.rows = rows;
    g_ctx.gemm_b_job.cols = cols;
    g_ctx.gemm_b_job.batch = batch;
    g_ctx.gemm_b_job.out = out;
    dispatch_current_job();
}

static inline void dispatch_q2g64_gemm_b(
    const uint8_t *qs_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out
) {
    g_ctx.job_kind = JOB_KIND_Q2_G64_GEMM_B;
    g_ctx.gemm_b_job.qs_all = qs_all;
    g_ctx.gemm_b_job.sc_all = sc_all;
    g_ctx.gemm_b_job.rows = rows;
    g_ctx.gemm_b_job.cols = cols;
    g_ctx.gemm_b_job.batch = batch;
    g_ctx.gemm_b_job.out = out;
    dispatch_current_job();
}

static inline void dispatch_mat_gemm_b(
    uint32_t dtype,
    const uint8_t *qs, const uint8_t *hi, const uint16_t *sc,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out
) {
    if (dtype == MAT_DTYPE_Q2_G64) {
        dispatch_q2g64_gemm_b(qs, sc, rows, cols, batch, out);
    } else if (dtype == MAT_DTYPE_Q2_G32) {
        dispatch_q2g32_gemm_b(qs, sc, rows, cols, batch, out);
    } else if (dtype == MAT_DTYPE_Q3_G32) {
        dispatch_q3_gemm_b(qs, hi, sc, rows, cols, batch, out);
    } else {
        dispatch_q4_gemm_b(qs, sc, rows, cols, batch, out);
    }
}

static inline void dispatch_mat_gemm_b_ex(
    uint32_t dtype, uint32_t striped,
    const uint8_t *qs, const uint8_t *hi, const uint16_t *sc,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out
) {
    if (striped) {
        if (dtype == MAT_DTYPE_Q3_G32) {
            dispatch_q3_stripe_gemm_b(qs, hi, sc, rows, cols, batch, out);
            return;
        }
        if (dtype == MAT_DTYPE_Q4_G32) {
            dispatch_q4_stripe_gemm_b(qs, sc, rows, cols, batch, out);
            return;
        }
    }
    dispatch_mat_gemm_b(dtype, qs, hi, sc, rows, cols, batch, out);
}

static inline void dispatch_quant_xb_ex(
    const float *x_all, uint32_t batch, uint32_t cols, uint32_t qmask, uint32_t had_log2
) {
    g_ctx.quant_job.src0 = x_all;
    g_ctx.quant_job.src1 = NULL;
    g_ctx.quant_job.cols = cols;
    g_ctx.quant_job.batch = batch;
    g_ctx.quant_job.had_log2 = had_log2;
    g_ctx.quant_job.qmask = qmask;
    if (qmask == QMASK_Q4 && had_log2 == 0u) {
        g_ctx.job_kind = JOB_KIND_QUANT_B;
    } else if (qmask == QMASK_Q4_STRIPE && had_log2 == 0u) {
        g_ctx.job_kind = JOB_KIND_Q4_STRIPE_QUANT_B;
    } else if (qmask == QMASK_Q3) {
        g_ctx.job_kind = JOB_KIND_QUANT_Q3_B;
    } else if (qmask == QMASK_Q3_STRIPE) {
        g_ctx.job_kind = JOB_KIND_Q3_STRIPE_QUANT_B;
    } else if (qmask == QMASK_Q2_G32) {
        g_ctx.job_kind = JOB_KIND_QUANT_Q2G32_B;
    } else if (qmask == QMASK_Q2_G64) {
        g_ctx.job_kind = JOB_KIND_QUANT_Q2G64_B;
    } else {
        g_ctx.job_kind = JOB_KIND_QUANT_MULTI_B;
    }
    dispatch_current_job();
}

static inline void dispatch_glu_quant_xb_ex_st(
    const float *gate_all, const float *up_all, uint32_t batch, uint32_t cols,
    uint32_t is_silu, uint32_t dst_dtype, uint32_t had_log2, uint32_t dst_striped
) {
    g_ctx.quant_job.src0 = gate_all;
    g_ctx.quant_job.src1 = up_all;
    g_ctx.quant_job.cols = cols;
    g_ctx.quant_job.batch = batch;
    g_ctx.quant_job.had_log2 = had_log2;
    g_ctx.quant_job.qmask = qmask_for_mat(dst_dtype, dst_striped);
    if (dst_striped != 0u) {
        g_ctx.job_kind = is_silu ? JOB_KIND_SWIGLU_MULTI_B : JOB_KIND_GEGLU_MULTI_B;
    } else if (dst_dtype == MAT_DTYPE_Q2_G64) {
        g_ctx.job_kind = is_silu ? JOB_KIND_SWIGLU_Q2G64_B : JOB_KIND_GEGLU_Q2G64_B;
    } else if (dst_dtype == MAT_DTYPE_Q2_G32) {
        g_ctx.job_kind = is_silu ? JOB_KIND_SWIGLU_Q2G32_B : JOB_KIND_GEGLU_Q2G32_B;
    } else if (dst_dtype == MAT_DTYPE_Q3_G32) {
        g_ctx.job_kind = is_silu ? JOB_KIND_SWIGLU_Q3_B : JOB_KIND_GEGLU_Q3_B;
    } else if (had_log2 == 0u) {
        g_ctx.job_kind = is_silu ? JOB_KIND_SWIGLU_QB : JOB_KIND_GEGLU_QB;
    } else {
        g_ctx.job_kind = is_silu ? JOB_KIND_SWIGLU_MULTI_B : JOB_KIND_GEGLU_MULTI_B;
    }
    dispatch_current_job();
}

static inline void dispatch_glu_quant_xb_ex(
    const float *gate_all, const float *up_all, uint32_t batch, uint32_t cols,
    uint32_t is_silu, uint32_t dst_dtype, uint32_t had_log2
) {
    dispatch_glu_quant_xb_ex_st(gate_all, up_all, batch, cols, is_silu, dst_dtype, had_log2, 0u);
}

#include "qwen4_moe_async.inc"
#include "step_link.inc"

// Method 10: Batched Multi-Token Q4_G32 Prefill/SpecVerify GEMM on 4-HVX (up to 32 tokens per call, VTCM-backed!)
// in[0]: dummy (if dsp_va != 0) or weight_buf
// in[1]: x_batch[batch * cols] f32
// in[2]: uint32_t[6..7] { rows, cols, sc_off, batch, dsp_va, udma_mode, [udma_tile_cap] }
//        udma_mode: 0=auto (follows AEGON_HVX_UDMA & B<=UDMA_MAX_GEMM_B), 1=force UDMA bypass=1,
//                   2=force UDMA bypass=0, 3=force l2fetch
// out[0]: y_batch[batch * rows] f32
// out[1]: uint64_t[4] stats (stats[3] = udma_pack_stats when udma_mode==1 or 2, else 0)
static void copy_glu_quant_out_for_bench(
    uint8_t *dst, uint32_t dst_len,
    uint32_t rows, uint32_t batch, uint32_t dst_dtype, uint32_t from_b1_bank, uint32_t dst_striped
) {
    uint32_t n_row_groups = rows >> 5;
    uint32_t q_bytes   = rows;
    uint32_t sc_bytes  = n_row_groups * (uint32_t)sizeof(uint16_t);
    uint32_t sum_bytes = n_row_groups * (uint32_t)sizeof(int32_t);
    uint32_t tok_bytes = q_bytes + sc_bytes + sum_bytes;
    if (dst_len < tok_bytes * batch) return;

    for (uint32_t t = 0u; t < batch; t++) {
        uint8_t *out_t = dst + (size_t)t * tok_bytes;
        if (dst_dtype == MAT_DTYPE_Q3_G32) {
            if (from_b1_bank) {
                uint32_t n_g16 = rows >> 9;
                for (uint32_t g16 = 0u; g16 < n_g16; g16++) {
                    for (uint32_t q = 0u; q < 4u; q++) {
                        __builtin_memcpy(
                            out_t + (size_t)(g16 * 4u + q) * 128u,
                            g_ctx.x_q3[q] + (size_t)g16 * 128u,
                            128u
                        );
                    }
                }
                __builtin_memcpy(out_t + q_bytes,            g_ctx.x_q3_sc_hf,  sc_bytes);
                __builtin_memcpy(out_t + q_bytes + sc_bytes, g_ctx.x_q3_sum_x7, sum_bytes);
            } else {
                const int8_t *qsrc = dst_striped ? g_ctx.xb_q3_st_vtcm : g_ctx.xb_q3_vtcm;
                __builtin_memcpy(out_t,                      qsrc + (size_t)t * XB_Q3_STRIDE_BYTES, q_bytes);
                __builtin_memcpy(out_t + q_bytes,            g_xb_q3_sc[t],     sc_bytes);
                __builtin_memcpy(out_t + q_bytes + sc_bytes, g_xb_q3_sum_x7[t], sum_bytes);
            }
        } else {
            if (from_b1_bank) {
                uint32_t n_g8 = rows >> 8;
                for (uint32_t g8 = 0u; g8 < n_g8; g8++) {
                    __builtin_memcpy(out_t + (size_t)(g8 * 2u + 0u) * 128u, g_ctx.x_lo + (size_t)g8 * 128u, 128u);
                    __builtin_memcpy(out_t + (size_t)(g8 * 2u + 1u) * 128u, g_ctx.x_hi + (size_t)g8 * 128u, 128u);
                }
                __builtin_memcpy(out_t + q_bytes,            g_ctx.x_sc_hf,  sc_bytes);
                __builtin_memcpy(out_t + q_bytes + sc_bytes, g_ctx.x_sum_x8, sum_bytes);
            } else {
                const int8_t *qsrc = dst_striped ? g_ctx.xb_lohi_st_vtcm : g_ctx.xb_lohi_vtcm;
                __builtin_memcpy(out_t,                      qsrc + (size_t)t * XB_LOHI_STRIDE_BYTES, q_bytes);
                __builtin_memcpy(out_t + q_bytes,            g_xb_sc[t],  sc_bytes);
                __builtin_memcpy(out_t + q_bytes + sc_bytes, g_xb_sum[t], sum_bytes);
            }
        }
    }
}

// Method 30: Striped-weight Q4/Q3 & fused GLU+quant benchmark dispatcher (subop in params[7]).
// subop=0 (or nLen < 32): Q4 striped plain GEMM
// subop=1: Q3 striped plain GEMM (params[8]=hi1_off)
// subop=2: Q3 striped fused GLU+quant (B=1..4; params[8..13]={hi1_off, up_off, is_silu, dst_dtype, dst_had_log2, dst_striped})
// subop=3: Q4 striped fused GLU+quant (B=1..4; params[9..13]={up_off, is_silu, dst_dtype, dst_had_log2, dst_striped})
// subop=4: Q3 legacy fused GLU+quant  (B=1..4; same params as subop=2)
// subop=5: Q4 legacy fused GLU+quant  (B=1..4; same params as subop=3)
static int op_q4_stripe_bench(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 3u || n_out < 2u) return -1;
    if (pra[2].buf.nLen < 20u || pra[n_in + 1u].buf.nLen < 32u) return -2;
    const uint32_t *params = (const uint32_t *)pra[2].buf.pv;
    uint32_t rows = params[0];
    uint32_t cols = params[1];
    uint32_t sc_off = params[2];
    uint32_t batch = params[3];
    uint32_t dsp_va = params[4];
    uint32_t udma_req = (pra[2].buf.nLen >= 24u) ? params[5] : 1u;
    uint32_t udma_tile_cap = (pra[2].buf.nLen >= 28u) ? params[6] : 0u;
    uint32_t subop = (pra[2].buf.nLen >= 32u) ? params[7] : 0u;
    if (rows == 0u || batch == 0u || batch > MAX_PREFILL_B || cols < 256u || cols > 16384u || (cols & 255u) != 0u) return -2;
    if ((subop <= 3u || (subop >= 2u && pra[2].buf.nLen >= 56u && params[13] != 0u)) && !striped_vtcm_ready()) return -2;

    const uint8_t *w_base = dsp_va ? (const uint8_t *)(uintptr_t)dsp_va : (const uint8_t *)pra[0].buf.pv;
    const float *x_all = (const float *)pra[1].buf.pv;
    void *out_pv = pra[n_in].buf.pv;
    uint32_t out_len = (uint32_t)pra[n_in].buf.nLen;
    uint64_t *stats = (uint64_t *)pra[n_in + 1u].buf.pv;
    uint32_t eff_mode = (udma_req == 1u || udma_req == 2u) ? udma_req : 0u;

    int locked = hvx_enter();
    uint32_t udma_status_acc = 0u;
    uint32_t udma_flags_acc = 0u;
    uint64_t c0 = 0, c1 = 0, t0 = 0, t1 = 0;

    if (subop == 0u) {
        c0 = read_upcycle(); t0 = read_utimer();
        dispatch_q4_stripe_quant_xb(x_all, batch, cols);
        dispatch_q4_stripe_gemm_b_mode(
            w_base, (const uint16_t *)(w_base + sc_off), rows, cols, batch, (float *)out_pv,
            eff_mode, udma_tile_cap, &udma_status_acc, &udma_flags_acc
        );
        t1 = read_utimer(); c1 = read_upcycle();
    } else if (subop == 1u) {
        if (pra[2].buf.nLen < 36u || cols < 512u || (cols & 511u) != 0u) {
            hvx_leave(locked);
            return -2;
        }
        uint32_t hi1_off = params[8];
        c0 = read_upcycle(); t0 = read_utimer();
        dispatch_q3_stripe_quant_xb(x_all, batch, cols, 0u);
        dispatch_q3_stripe_gemm_b_mode(
            w_base, w_base + hi1_off, (const uint16_t *)(w_base + sc_off),
            rows, cols, batch, (float *)out_pv,
            eff_mode, udma_tile_cap, &udma_status_acc, &udma_flags_acc
        );
        t1 = read_utimer(); c1 = read_upcycle();
    } else if (subop >= 2u && subop <= 5u) {
        if (pra[2].buf.nLen < 52u || batch > 4u || (rows & 511u) != 0u) {
            hvx_leave(locked);
            return -2;
        }
        uint32_t hi1_off      = params[8];
        uint32_t up_off       = params[9];
        uint32_t is_silu      = params[10];
        uint32_t dst_dtype    = params[11];
        uint32_t dst_had_log2 = params[12];
        uint32_t dst_striped  = (pra[2].buf.nLen >= 56u) ? params[13] : 0u;
        const uint8_t *g_base = w_base;
        const uint8_t *u_base = w_base + up_off;
        uint32_t from_b1_bank = 0u;

        if (subop == 2u) {
            if (cols < 512u || (cols & 511u) != 0u) {
                hvx_leave(locked);
                return -2;
            }
            c0 = read_upcycle(); t0 = read_utimer();
            dispatch_q3_stripe_quant_xb(x_all, batch, cols, 0u);
            dispatch_q3_stripe_glu_b_mode(
                g_base, g_base + hi1_off, (const uint16_t *)(g_base + sc_off),
                u_base, u_base + hi1_off, (const uint16_t *)(u_base + sc_off),
                rows, cols, batch, is_silu, dst_dtype, dst_had_log2, dst_striped, 0u,
                eff_mode, &udma_status_acc, &udma_flags_acc
            );
            t1 = read_utimer(); c1 = read_upcycle();
        } else if (subop == 3u) {
            c0 = read_upcycle(); t0 = read_utimer();
            dispatch_q4_stripe_quant_xb(x_all, batch, cols);
            dispatch_q4_stripe_glu_b_mode(
                g_base, (const uint16_t *)(g_base + sc_off),
                u_base, (const uint16_t *)(u_base + sc_off),
                rows, cols, batch, is_silu, dst_dtype, dst_had_log2, dst_striped, 0u,
                eff_mode, &udma_status_acc, &udma_flags_acc
            );
            t1 = read_utimer(); c1 = read_upcycle();
        } else if (subop == 4u) {
            if (cols < 512u || (cols & 511u) != 0u) {
                hvx_leave(locked);
                return -2;
            }
            c0 = read_upcycle(); t0 = read_utimer();
            if (batch == 1u) {
                from_b1_bank = 1u;
                dispatch_quant_q3_act(x_all, cols);
                dispatch_q3_gemv_glu_quant_common(
                    g_base, g_base + hi1_off, (const uint16_t *)(g_base + sc_off),
                    u_base, u_base + hi1_off, (const uint16_t *)(u_base + sc_off),
                    rows, cols, is_silu, dst_dtype, dst_had_log2,
                    eff_mode, &udma_status_acc, &udma_flags_acc
                );
            } else {
                dispatch_quant_q3_xb(x_all, batch, cols);
                uint32_t dst_t_off = (dst_dtype == MAT_DTYPE_Q3_G32) ? 16u : 0u;
                g_ctx.job_kind = (eff_mode != 0u) ? JOB_KIND_Q3_GEMM_GLU_QUANT_B_UDMA : JOB_KIND_Q3_GEMM_GLU_QUANT_B;
                g_ctx.q3_glu_job.gate_lo2     = g_base;
                g_ctx.q3_glu_job.gate_hi1     = g_base + hi1_off;
                g_ctx.q3_glu_job.gate_sc      = (const uint16_t *)(g_base + sc_off);
                g_ctx.q3_glu_job.up_lo2       = u_base;
                g_ctx.q3_glu_job.up_hi1       = u_base + hi1_off;
                g_ctx.q3_glu_job.up_sc        = (const uint16_t *)(u_base + sc_off);
                g_ctx.q3_glu_job.rows         = rows;
                g_ctx.q3_glu_job.cols         = cols;
                g_ctx.q3_glu_job.batch        = batch;
                g_ctx.q3_glu_job.is_silu      = is_silu;
                g_ctx.q3_glu_job.dst_dtype    = dst_dtype;
                g_ctx.q3_glu_job.dst_had_log2 = dst_had_log2;
                g_ctx.q3_glu_job.dst_t_off    = dst_t_off;
                g_ctx.q3_glu_job.udma_mode    = eff_mode;
                g_ctx.q3_glu_job.udma_status  = 0u;
                g_ctx.q3_glu_job.udma_flags   = 0u;
                dispatch_current_job();
                hvx_glu_commit_dst_batch(rows >> 5, batch, dst_dtype, dst_t_off);
                udma_status_acc |= g_ctx.q3_glu_job.udma_status;
                udma_flags_acc  |= g_ctx.q3_glu_job.udma_flags;
            }
            t1 = read_utimer(); c1 = read_upcycle();
        } else {
            // subop == 5u: legacy Q4 fused GLU+quant
            c0 = read_upcycle(); t0 = read_utimer();
            if (batch == 1u) {
                from_b1_bank = 1u;
                dispatch_quant_act(x_all, cols);
                dispatch_q4_gemv_glu_quant_common(
                    g_base, (const uint16_t *)(g_base + sc_off),
                    u_base, (const uint16_t *)(u_base + sc_off),
                    rows, cols, is_silu, dst_dtype, dst_had_log2,
                    eff_mode, &udma_status_acc, &udma_flags_acc
                );
            } else {
                dispatch_quant_xb(x_all, batch, cols);
                uint32_t dst_t_off = (dst_dtype == MAT_DTYPE_Q4_G32) ? 16u : 0u;
                g_ctx.job_kind = (eff_mode != 0u) ? JOB_KIND_Q4_GEMM_GLU_QUANT_B_UDMA : JOB_KIND_Q4_GEMM_GLU_QUANT_B;
                g_ctx.glu_job.gate_qs      = g_base;
                g_ctx.glu_job.gate_sc      = (const uint16_t *)(g_base + sc_off);
                g_ctx.glu_job.up_qs        = u_base;
                g_ctx.glu_job.up_sc        = (const uint16_t *)(u_base + sc_off);
                g_ctx.glu_job.rows         = rows;
                g_ctx.glu_job.cols         = cols;
                g_ctx.glu_job.batch        = batch;
                g_ctx.glu_job.is_silu      = is_silu;
                g_ctx.glu_job.dst_dtype    = dst_dtype;
                g_ctx.glu_job.dst_had_log2 = dst_had_log2;
                g_ctx.glu_job.dst_t_off    = dst_t_off;
                g_ctx.glu_job.udma_mode    = eff_mode;
                g_ctx.glu_job.udma_status  = 0u;
                g_ctx.glu_job.udma_flags   = 0u;
                dispatch_current_job();
                hvx_glu_commit_dst_batch(rows >> 5, batch, dst_dtype, dst_t_off);
                udma_status_acc |= g_ctx.glu_job.udma_status;
                udma_flags_acc  |= g_ctx.glu_job.udma_flags;
            }
            t1 = read_utimer(); c1 = read_upcycle();
        }
        // Copy quantized output to out[0] AFTER timer stops for 0-bit verification
        copy_glu_quant_out_for_bench((uint8_t *)out_pv, out_len, rows, batch, dst_dtype, from_b1_bank, (subop <= 3u) ? dst_striped : 0u);
    } else {
        hvx_leave(locked);
        return -2;
    }

    hvx_leave(locked);

    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = batch;
    stats[3] = (eff_mode != 0u) ? udma_pack_stats(udma_status_acc, udma_flags_acc) : 0u;
    return 0;
}

static void run_q4_gemm_batch_hvx_chunked(
    const uint8_t *w_base, const uint16_t *sc_all, const float *x_all,
    uint32_t rows, uint32_t cols, uint32_t batch, float *y_all,
    uint32_t stripe_mode, uint32_t udma_req, uint32_t raw_tile_cap, uint32_t udma_tile_cap,
    uint32_t *udma_status_acc, uint32_t *udma_flags_acc
) {
    for (uint32_t t0 = 0u; t0 < batch; t0 += MAX_PREFILL_B) {
        uint32_t tb = batch - t0;
        if (tb > MAX_PREFILL_B) tb = MAX_PREFILL_B;
        const float *x_sub = x_all + (size_t)t0 * cols;
        float *y_sub = y_all + (size_t)t0 * rows;
        if (stripe_mode) {
            dispatch_q4_stripe_quant_xb(x_sub, tb, cols);
            if (udma_req == 1u || udma_req == 2u) {
                dispatch_q4_stripe_gemm_b_mode(
                    w_base, sc_all, rows, cols, tb, y_sub,
                    udma_req, raw_tile_cap, udma_status_acc, udma_flags_acc
                );
            } else if (udma_req == 3u) {
                dispatch_q4_stripe_gemm_b_mode(w_base, sc_all, rows, cols, tb, y_sub, 0u, 0u, NULL, NULL);
            } else {
                dispatch_q4_stripe_gemm_b(w_base, sc_all, rows, cols, tb, y_sub);
            }
        } else {
            dispatch_quant_xb(x_sub, tb, cols);
            if (udma_req == 1u || udma_req == 2u) {
                dispatch_q4_gemm_b_mode(
                    w_base, sc_all, rows, cols, tb, y_sub,
                    udma_req, udma_tile_cap, udma_status_acc, udma_flags_acc
                );
            } else if (udma_req == 3u) {
                dispatch_q4_gemm_b_mode(w_base, sc_all, rows, cols, tb, y_sub, 0u, UDMA_DEFAULT_TILE_CAP, NULL, NULL);
            } else {
                dispatch_q4_gemm_b(w_base, sc_all, rows, cols, tb, y_sub);
            }
        }
    }
}

static int op_q4_gemm_batch(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 3 || n_out < 2) return -1;
    const uint32_t *params = (const uint32_t *)pra[2].buf.pv;
    uint32_t rows = params[0];
    uint32_t cols = params[1];
    uint32_t sc_off = params[2];
    uint32_t batch = params[3];
    uint32_t dsp_va = params[4];
    uint32_t udma_req = (pra[2].buf.nLen >= 24u) ? params[5] : 0u;
    uint32_t raw_tile_cap = (pra[2].buf.nLen >= 28u) ? params[6] : 0u;
    uint32_t udma_tile_cap = raw_tile_cap ? raw_tile_cap : UDMA_DEFAULT_TILE_CAP;
    uint32_t flags = (pra[2].buf.nLen >= 32u) ? params[7] : 0u;
    if ((flags & ~(AEGON_GEMV_FLAG_TOP2 | AEGON_GEMV_FLAG_STRIPE | AEGON_GEMV_FLAG_HMX | AEGON_GEMV_FLAG_HMX_BENCH)) != 0u) return -2;
    uint32_t top2_mode      = (flags & AEGON_GEMV_FLAG_TOP2) ? 1u : 0u;
    uint32_t stripe_mode    = (flags & AEGON_GEMV_FLAG_STRIPE) ? 1u : 0u;
    uint32_t hmx_mode       = (flags & AEGON_GEMV_FLAG_HMX) ? 1u : 0u;
    uint32_t hmx_bench_mode = (flags & AEGON_GEMV_FLAG_HMX_BENCH) ? 1u : 0u;
    if (batch == 0u || batch > HMX_MAX_BATCH || cols > 16384u || (cols & 255u) != 0u) return -2;
    if (top2_mode && (hmx_mode || hmx_bench_mode || rows == 0u || batch > AEGON_TOP2_MAX_B || pra[n_in].buf.nLen < (size_t)batch * sizeof(aegon_top2_t))) return -2;
    if (stripe_mode && (!striped_vtcm_ready() || rows == 0u || cols < 256u)) return -2;
    if (hmx_bench_mode && pra[n_in + 1].buf.nLen < 16u * sizeof(uint64_t)) return -2;

    const uint8_t *w_base = dsp_va ? (const uint8_t *)(uintptr_t)dsp_va : (const uint8_t *)pra[0].buf.pv;
    const uint16_t *sc_all = (const uint16_t *)(w_base + sc_off);
    const float *x_all = (const float *)pra[1].buf.pv;
    float *y_all = (float *)pra[n_in].buf.pv;
    aegon_top2_t *y_top2 = (aegon_top2_t *)pra[n_in].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 1].buf.pv;

    int locked = 0;
    locked = hvx_enter();
    uint32_t udma_status_acc = 0u;
    uint32_t udma_flags_acc = 0u;

    if (hmx_bench_mode) {
        // Measure HVX on the same matrix first, then run full HMX breakdown + verified HMX into y_all.
        uint64_t hc0 = read_upcycle();
        uint64_t ht0 = read_utimer();
        run_q4_gemm_batch_hvx_chunked(
            w_base, sc_all, x_all, rows, cols, batch, y_all,
            stripe_mode, udma_req, raw_tile_cap, udma_tile_cap,
            &udma_status_acc, &udma_flags_acc
        );
        uint64_t ht1 = read_utimer();
        uint64_t hc1 = read_upcycle();

        hmx_bench_breakdown(x_all, w_base, sc_all, rows, cols, batch, y_all, stripe_mode, stats);
        stats[11] = hc1 - hc0;
        stats[12] = ht1 - ht0;
        if ((stats[2] & 1u) == 0u) {
            // HMX did not run (unavailable/disabled/failed): leave HVX output in y_all
            run_q4_gemm_batch_hvx_chunked(
                w_base, sc_all, x_all, rows, cols, batch, y_all,
                stripe_mode, udma_req, raw_tile_cap, udma_tile_cap,
                &udma_status_acc, &udma_flags_acc
            );
        }
        hvx_leave(locked);
        return 0;
    }

    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();

    if (hmx_mode) {
        hmx_prepare_act_f32(x_all, batch, cols);
        int ran = dispatch_q4_hmx_gemm_b(w_base, sc_all, rows, cols, batch, y_all, stripe_mode);
        if (!ran) {
            run_q4_gemm_batch_hvx_chunked(
                w_base, sc_all, x_all, rows, cols, batch, y_all,
                stripe_mode, udma_req, raw_tile_cap, udma_tile_cap,
                &udma_status_acc, &udma_flags_acc
            );
        }
        uint64_t t1 = read_utimer();
        uint64_t c1 = read_upcycle();
        hvx_leave(locked);
        stats[0] = c1 - c0;
        stats[1] = t1 - t0;
        stats[2] = batch;
        stats[3] = (uint64_t)(ran ? 1u : 0u) | ((uint64_t)(g_hmx.step & 0xffu) << 32);
        return 0;
    }

    if (top2_mode) {
        if (stripe_mode) {
            dispatch_q4_stripe_quant_xb(x_all, batch, cols);
            if (udma_req == 1u || udma_req == 2u) {
                dispatch_q4_stripe_gemm_b_top2_mode(
                    w_base, sc_all, rows, cols, batch, y_top2,
                    udma_req, raw_tile_cap, &udma_status_acc, &udma_flags_acc
                );
            } else if (udma_req == 3u) {
                dispatch_q4_stripe_gemm_b_top2_mode(w_base, sc_all, rows, cols, batch, y_top2, 0u, 0u, NULL, NULL);
            } else {
                dispatch_q4_stripe_gemm_b_top2(w_base, sc_all, rows, cols, batch, y_top2);
            }
        } else {
            dispatch_quant_xb(x_all, batch, cols);
            if (udma_req == 1u || udma_req == 2u) {
                dispatch_q4_gemm_b_top2_mode(
                    w_base, sc_all, rows, cols, batch, y_top2,
                    udma_req, udma_tile_cap, &udma_status_acc, &udma_flags_acc
                );
            } else if (udma_req == 3u) {
                dispatch_q4_gemm_b_top2_mode(w_base, sc_all, rows, cols, batch, y_top2, 0u, UDMA_DEFAULT_TILE_CAP, NULL, NULL);
            } else {
                dispatch_q4_gemm_b_top2(w_base, sc_all, rows, cols, batch, y_top2);
            }
        }
    } else {
        run_q4_gemm_batch_hvx_chunked(
            w_base, sc_all, x_all, rows, cols, batch, y_all,
            stripe_mode, udma_req, raw_tile_cap, udma_tile_cap,
            &udma_status_acc, &udma_flags_acc
        );
    }

    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    hvx_leave(locked);

    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = batch;
    stats[3] = (udma_req == 1u || udma_req == 2u)
        ? udma_pack_stats(udma_status_acc, udma_flags_acc)
        : 0u;
    return 0;
}

// Method 11: Sub-4-bit Symmetric 2.5 bpw Q2_G32 GEMV on 4-HVX (44.4% less DRAM than Q4_G32!)
// in[0]: dummy (if dsp_va != 0) or weight_buf
// in[1]: x[cols] f32
// in[2]: uint32_t[4..7] { rows, cols, sc_off, dsp_va, [iters], [udma_mode], [udma_tile_cap] }
// out[0]: y[rows] f32
// out[1]: uint64_t[4] stats:
//   legacy (in[2] < 20B): { cycles, utimer_ticks, rows, cols }
//   extended (in[2] >= 20B): { cycles, utimer_ticks, mat_bytes * iters, udma_packed_stats }
static int op_q2_g32_gemv(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 3 || n_out < 2) return -1;
    if (pra[2].buf.nLen < 16u || pra[n_in + 1].buf.nLen < 32u) return -2;
    const uint32_t *params = (const uint32_t *)pra[2].buf.pv;
    uint32_t rows          = params[0];
    uint32_t cols          = params[1];
    uint32_t sc_off        = params[2];
    uint32_t dsp_va        = params[3];
    uint32_t extended      = (pra[2].buf.nLen >= 20u) ? 1u : 0u;
    uint32_t iters         = (extended && params[4] > 0u) ? params[4] : 1u;
    uint32_t udma_mode     = (pra[2].buf.nLen >= 24u) ? params[5] : 0u;
    uint32_t udma_tile_cap = (pra[2].buf.nLen >= 28u && params[6] > 0u) ? params[6] : UDMA_DEFAULT_TILE_CAP;
    if (rows == 0u || cols < 512u || cols > 12288u || (cols & 511u) != 0u) return -2;

    const uint8_t *w_base = dsp_va ? (const uint8_t *)(uintptr_t)dsp_va : (const uint8_t *)pra[0].buf.pv;
    const float *x = (const float *)pra[1].buf.pv;
    float *y = (float *)pra[n_in].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 1].buf.pv;

    int locked = 0;
    locked = hvx_enter();
    uint32_t udma_status_acc = 0u;
    uint32_t udma_flags_acc  = 0u;

    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    for (uint32_t it = 0u; it < iters; it++) {
        quantize_act_q2g32(x, cols, g_x_q2g[0], g_x_q2g[1], g_x_q2g[2], g_x_q2g[3], g_x_q2g_sc_hf, g_x_q2g_sum_x3);
        if (udma_mode != 0u && g_ctx.vtcm_bytes >= UDMA_VTCM_MIN_BYTES) {
            dispatch_q2_g32_gemv_udma(
                w_base, (const uint16_t *)(w_base + sc_off), rows, cols, y,
                udma_mode, udma_tile_cap, &udma_status_acc, &udma_flags_acc
            );
        } else {
            dispatch_q2_g32_gemv(w_base, (const uint16_t *)(w_base + sc_off), rows, cols, y);
        }
    }
    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    hvx_leave(locked);

    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    if (extended) {
        uint64_t mat_bytes = (uint64_t)rows * (uint64_t)((cols >> 2) + ((cols >> 5) << 1));
        stats[2] = mat_bytes * (uint64_t)iters;
        stats[3] = udma_pack_stats(udma_status_acc, udma_flags_acc);
    } else {
        stats[2] = rows;
        stats[3] = cols;
    }
    return 0;
}

// Method 12: Batched Multi-Token Qwen3.5 Slab Prefill on 4-HVX + 8 MB VTCM (up to 32 prompt tokens per pass!)
// Streams every Q4 weight matrix from LPDDR5X ONCE per B prompt tokens via INT8 vrmpybusv!
// in[0]: slab_buf (or 4B dummy if slab_dsp_va != 0)
// in[1]: qwen35_slab_desc_t (sd->pos = starting position pos0)
// in[2]: aux_batch[B * 128] ([cos(64), sin(64)] per token)
// in[3]: h_in_batch[B * hidden_size]
// out[0]: h_out_batch[B * hidden_size]
// out[1]: state_buf (or 4B dummy if state_dsp_va != 0)
// out[2]: uint64_t[8] stats
static int run_qwen35_slab_batch_body(
    const uint8_t *slab,
    const qwen35_slab_desc_t *sd,
    uint32_t pos0,
    uint32_t batch,
    const float *aux_all,
    uint8_t *state_buf,
    uint8_t *snap_buf,
    uint32_t snap_stride_f32,
    uint64_t sub_ticks[3]
) {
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
    uint32_t d_v = n_vh ? (inner / n_vh) : 0u;
    uint32_t qk_dim = n_kh * d_k;
    uint32_t qkv_dim = 2u * qk_dim + inner;
    uint32_t qk_norm = (sd->flags & QWEN35_SLAB_FLAG_QK_NORM) != 0u;
    uint32_t gated_attn = (sd->flags & QWEN35_SLAB_FLAG_GATED_ATTN) != 0u;
    uint32_t sandwich = (sd->flags & QWEN35_SLAB_FLAG_SANDWICH_NORM) != 0u;
    uint32_t head_gate = (sd->flags & QWEN35_SLAB_FLAG_HEAD_GATE) != 0u;
    uint32_t dual_rope = (sd->flags & QWEN35_SLAB_FLAG_DUAL_ROPE) != 0u;
    float eps = sd->rms_norm_eps;
    float attn_scale = (sd->attention_scale > 0.0f) ? sd->attention_scale : (1.0f / dsp_sqrtf((float)hd));

    uint32_t has_dn = 0u, has_sc = 0u, has_attn = 0u;
    for (uint32_t li = 0u; li < sd->num_layers; li++) {
        uint32_t lk = sd->layers[li].is_full_attn;
        if (lk == QWEN35_LAYER_DELTANET) has_dn = 1u;
        else if (lk == QWEN35_LAYER_SHORTCONV) has_sc = 1u;
        else has_attn = 1u;
    }
    uint32_t need_norm_b = (has_dn || (has_attn && head_gate)) ? 1u : 0u;

    // Phase-overlaid scratchpad in 4 MB g_prefill_l2 (supports B=32 up to hs=4096, inter=12800!).
    size_t off = 0;
    #define ALLOC_B(n_f32) ({ float *_p = (float *)(g_prefill_l2 + off); off += (((size_t)(n_f32) * 4u) + 127u) & ~127u; _p; })
    float *h_b    = ALLOC_B(batch * hs);
    float *norm_b = need_norm_b ? ALLOC_B(batch * hs) : NULL;
    size_t off_phase = off;

    // Phase A: Attention / DeltaNet / ShortConv overlay (o_b is only written after attn_b is quantized into VTCM)
    uint32_t qkv_max = has_dn ? qkv_dim : 0u;
    if (has_sc && (3u * hs) > qkv_max) qkv_max = 3u * hs;
    if (has_attn && gated_attn && (q_dim * 2u) > qkv_max) qkv_max = q_dim * 2u;
    uint32_t z_max = has_dn ? inner : 0u;
    if (has_attn && gated_attn && q_dim > z_max) z_max = q_dim;
    uint32_t attn_max = hs;
    if (has_dn && inner > attn_max) attn_max = inner;
    if (has_attn && q_dim > attn_max) attn_max = q_dim;
    float *qkv_b   = qkv_max  ? ALLOC_B(batch * qkv_max) : NULL;
    float *z_b     = z_max    ? ALLOC_B(batch * z_max)   : NULL;
    float *attn_b  = ALLOC_B(batch * attn_max);
    float *k_b     = has_attn ? ALLOC_B(batch * kv_dim)  : NULL;
    float *v_b     = has_attn ? ALLOC_B(batch * kv_dim)  : NULL;
    float *q_buf_b = has_attn ? ALLOC_B(batch * q_dim)   : NULL;
    size_t max_off = off;

    off = off_phase;
    float *o_b = ALLOC_B(batch * hs);
    if (off > max_off) max_off = off;

    // Phase B: MLP overlay (reuses off_phase; mlp_o_b is only written after mlp_gate_b/mlp_up_b are quantized)
    off = off_phase;
    float *mlp_gate_b = ALLOC_B(batch * inter);
    float *mlp_up_b   = ALLOC_B(batch * inter);
    if (off > max_off) max_off = off;

    off = off_phase;
    float *mlp_o_b    = ALLOC_B(batch * hs);
    if (off > max_off) max_off = off;
    #undef ALLOC_B
    if (max_off > sizeof(g_prefill_l2)) return -3;

    float *head_tmp  = (float *)(g_l2_scratch + 160u * 1024u); //   4 KB
    float *scores    = (float *)(g_l2_scratch + 164u * 1024u); // 256 KB
    float *alpha_buf = (float *)(g_l2_scratch + 420u * 1024u); //   8 KB (32 * 64 f32, off stack!)
    float *beta_buf  = (float *)(g_l2_scratch + 428u * 1024u); //   8 KB (32 * 64 f32, off stack!)

    uint64_t acc_dn = 0, acc_attn = 0, acc_mlp = 0;

    if (sd->num_layers > 0u) {
        const qwen35_layer_desc_t *L0 = &sd->layers[0];
        dispatch_norm_fuse_b_ex(
            h_b, NULL, NULL, (const float *)(slab + L0->attn_norm_off),
            qwen35_layer_needs_norm(L0, head_gate) ? norm_b : NULL,
            eps, 1.0f, batch, hs, qwen35_layer_in_qmask(L0), had_at(L0->had_log2_pack, 0u)
        );
    }

    for (uint32_t li = 0; li < sd->num_layers; li++) {
        const qwen35_layer_desc_t *L = &sd->layers[li];
        uint32_t lk = L->is_full_attn;
        uint32_t md = L->mat_dtypes;
        uint32_t hp = L->had_log2_pack;
        uint64_t ts0 = read_utimer();

        if (lk == QWEN35_LAYER_DELTANET) {
            dispatch_mat_gemm_b_ex(mat_dtype_at(md, 0u), mat_is_striped(md, 0u), slab + L->qkv_qs_off, slab + L->qkv_hi_off, (const uint16_t *)(slab + L->qkv_sc_off), qkv_dim, hs, batch, qkv_b);
            dispatch_mat_gemm_b_ex(mat_dtype_at(md, 1u), mat_is_striped(md, 1u), slab + L->gate_dn_qs_off, slab + L->gate_dn_hi_off, (const uint16_t *)(slab + L->gate_dn_sc_off), inner, hs, batch, z_b);
            // 4-thread row-outer x4 F32 GEMM for alpha + beta (32x less L2 weight traffic!)
            dispatch_f32_gemm_ab_b(
                (const float *)(slab + L->ssm_alpha_f32_off),
                (const float *)(slab + L->ssm_beta_f32_off),
                norm_b, alpha_buf, beta_buf, n_vh, hs, batch, 64u
            );

            // Batched Conv1D+SiLU in-place across all B tokens (32-ch HVX + hvx_silu_fast!)
            g_ctx.job_kind = JOB_KIND_CONV_SILU_B;
            g_ctx.conv_job.conv_w = (const float *)(slab + L->ssm_conv1d_off);
            g_ctx.conv_job.conv_hist = (float *)(state_buf + L->state_conv_off);
            g_ctx.conv_job.conv_out = qkv_b;
            g_ctx.conv_job.qkv_dim = qkv_dim;
            g_ctx.conv_job.batch = batch;
            g_ctx.conv_job.snap_conv_base = snap_buf ? (float *)(snap_buf + L->snap_conv_off) : NULL;
            g_ctx.conv_job.snap_conv_stride_f32 = snap_stride_f32;
            dispatch_current_job();

            // Batched L2-resident DeltaNet recurrence across all B tokens (1 dispatch, 64 KB state hot in L2!)
            g_ctx.job_kind = JOB_KIND_DELTANET_B;
            g_ctx.dn_job.q_all = qkv_b;
            g_ctx.dn_job.z_all = z_b;
            g_ctx.dn_job.alpha = alpha_buf;
            g_ctx.dn_job.beta_raw = beta_buf;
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
            g_ctx.dn_job.snap_s_base = snap_buf ? (float *)(snap_buf + L->snap_s_off) : NULL;
            g_ctx.dn_job.snap_s_stride_f32 = snap_stride_f32;
            dispatch_current_job();

            {
                uint32_t out_dt = mat_dtype_at(md, 3u), out_st = mat_is_striped(md, 3u);
                dispatch_quant_xb_ex(attn_b, batch, inner, qmask_for_mat(out_dt, out_st), had_at(hp, 1u));
                dispatch_mat_gemm_b_ex(out_dt, out_st, slab + L->ssm_out_qs_off, slab + L->ssm_out_hi_off, (const uint16_t *)(slab + L->ssm_out_sc_off), hs, inner, batch, o_b);
            }
            acc_dn += read_utimer() - ts0;
        } else if (lk == QWEN35_LAYER_SHORTCONV) {
            dispatch_mat_gemm_b_ex(
                mat_dtype_at(md, 0u), mat_is_striped(md, 0u),
                slab + L->qkv_qs_off, slab + L->qkv_hi_off, (const uint16_t *)(slab + L->qkv_sc_off),
                3u * hs, hs, batch, qkv_b
            );
            g_ctx.job_kind = JOB_KIND_SHORTCONV;
            g_ctx.shortconv_job.bcx_in = qkv_b;
            g_ctx.shortconv_job.conv_w_t = (const float *)(slab + L->ssm_conv1d_off);
            g_ctx.shortconv_job.conv_hist = (float *)(state_buf + L->state_conv_off);
            g_ctx.shortconv_job.y_out = attn_b;
            g_ctx.shortconv_job.hs = hs;
            g_ctx.shortconv_job.kernel = sd->conv_kernel;
            g_ctx.shortconv_job.batch = batch;
            g_ctx.shortconv_job.snap_conv_base = snap_buf ? (float *)(snap_buf + L->snap_conv_off) : NULL;
            g_ctx.shortconv_job.snap_stride_f32 = snap_stride_f32;
            dispatch_current_job();
            {
                uint32_t out_dt = mat_dtype_at(md, 3u), out_st = mat_is_striped(md, 3u);
                dispatch_quant_xb_ex(attn_b, batch, hs, qmask_for_mat(out_dt, out_st), had_at(hp, 1u));
                dispatch_mat_gemm_b_ex(
                    out_dt, out_st,
                    slab + L->ssm_out_qs_off, slab + L->ssm_out_hi_off, (const uint16_t *)(slab + L->ssm_out_sc_off),
                    hs, hs, batch, o_b
                );
            }
            acc_dn += read_utimer() - ts0;
        } else {
            uint32_t is_sliding = (lk == QWEN35_LAYER_SLIDING_ATTN) ? 1u : 0u;
            uint32_t layer_kv_cap = is_sliding ? sd->sliding_window : sd->kv_capacity;
            uint32_t layer_rot = (is_sliding && dual_rope) ? hd : rotary_dim;
            const float *layer_aux = (is_sliding && dual_rope) ? (aux_all + (size_t)batch * 128u) : aux_all;

            dispatch_mat_gemm_b_ex(
                mat_dtype_at(md, 0u), mat_is_striped(md, 0u),
                slab + L->q_qs_off, slab + L->q_hi_off, (const uint16_t *)(slab + L->q_sc_off),
                gated_attn ? (q_dim * 2u) : q_dim, hs, batch, gated_attn ? qkv_b : q_buf_b
            );
            dispatch_mat_gemm_b_ex(mat_dtype_at(md, 1u), mat_is_striped(md, 1u), slab + L->k_qs_off, slab + L->k_hi_off, (const uint16_t *)(slab + L->k_sc_off), kv_dim, hs, batch, k_b);
            dispatch_mat_gemm_b_ex(mat_dtype_at(md, 2u), mat_is_striped(md, 2u), slab + L->v_qs_off, slab + L->v_hi_off, (const uint16_t *)(slab + L->v_sc_off), kv_dim, hs, batch, v_b);
            if (head_gate) {
                dispatch_f32_gemm_ab_b(
                    (const float *)(slab + L->head_gate_f32_off), NULL,
                    norm_b, alpha_buf, NULL, n_heads, hs, batch, 64u
                );
            }

            uint32_t kv_fmt = (sd->flags & QWEN35_SLAB_FLAG_KV_Q8) ? KV_FMT_Q8 : KV_FMT_F16;
            float *kv_k_base = (float *)(state_buf + L->kv_k_off);
            float *kv_v_base = (float *)(state_buf + L->kv_v_off);

            // Save ring slots (pos0 + 1..B-1) % sw before overwriting so verify rollback past sw is 0-bit lossless!
            if (snap_buf != NULL && is_sliding && layer_kv_cap > 0u && batch >= 2u) {
                size_t snap_step_bytes = (size_t)snap_stride_f32 * 4u;
                if (kv_fmt == KV_FMT_Q8) {
                    for (uint32_t t = 1u; t < batch; t++) {
                        uint32_t s = dsp_mod_u32(pos0 + t, layer_kv_cap);
                        uint8_t *dst = snap_buf + (size_t)(t - 1u) * snap_step_bytes;
                        kv_q8_save_slot(dst + L->snap_conv_off, kv_k_base, s, n_kv, layer_kv_cap, hd);
                        kv_q8_save_slot(dst + L->snap_s_off, kv_v_base, s, n_kv, layer_kv_cap, hd);
                    }
                } else {
                    const uint16_t *kv_k_hf = (const uint16_t *)kv_k_base;
                    const uint16_t *kv_v_hf = (const uint16_t *)kv_v_base;
                    for (uint32_t t = 1u; t < batch; t++) {
                        uint32_t s = dsp_mod_u32(pos0 + t, layer_kv_cap);
                        uint16_t *dst_k = (uint16_t *)(snap_buf + (size_t)(t - 1u) * snap_step_bytes + L->snap_conv_off);
                        uint16_t *dst_v = (uint16_t *)(snap_buf + (size_t)(t - 1u) * snap_step_bytes + L->snap_s_off);
                        for (uint32_t head = 0u; head < n_kv; head++) {
                            __builtin_memcpy(dst_k + (size_t)head * hd, kv_k_hf + ((size_t)head * layer_kv_cap + s) * hd, (size_t)hd * 2u);
                            __builtin_memcpy(dst_v + (size_t)head * hd, kv_v_hf + ((size_t)head * layer_kv_cap + s) * hd, (size_t)hd * 2u);
                        }
                    }
                }
            }

            // When a sliding-window batch crosses pos0 + batch > sw, writing all B tokens into
            // the sw-slot ring before attention would overwrite slots still needed by earlier
            // tokens in the same batch! Defer the ring write and step (write slot -> ATTN) per
            // token in order -> 0-bit identical to sequential B=1 with exact cap=sw ring layout!
            uint32_t sw_wrap_hazard = (is_sliding && layer_kv_cap > 0u && (pos0 + batch) > layer_kv_cap) ? 1u : 0u;

            // 4-thread HVX optional Q/K norm + vectorized RoPE + direct KV write!
            g_ctx.job_kind = JOB_KIND_QKV_NORM_ROPE_B;
            g_ctx.qkv_rope_job.mode = 1u;
            g_ctx.qkv_rope_job.q_src = gated_attn ? qkv_b : q_buf_b;
            g_ctx.qkv_rope_job.q_dst = q_buf_b;
            g_ctx.qkv_rope_job.gate_dst = gated_attn ? z_b : NULL;
            g_ctx.qkv_rope_job.k_src = k_b;
            g_ctx.qkv_rope_job.v_src = v_b;
            g_ctx.qkv_rope_job.q_nw = qk_norm ? (const float *)(slab + L->q_norm_off) : NULL;
            g_ctx.qkv_rope_job.k_nw = qk_norm ? (const float *)(slab + L->k_norm_off) : NULL;
            g_ctx.qkv_rope_job.cos_base = layer_aux;
            g_ctx.qkv_rope_job.sin_base = NULL;
            g_ctx.qkv_rope_job.kv_k_base = sw_wrap_hazard ? NULL : kv_k_base;
            g_ctx.qkv_rope_job.kv_v_base = sw_wrap_hazard ? NULL : kv_v_base;
            g_ctx.qkv_rope_job.eps = eps;
            g_ctx.qkv_rope_job.batch = batch;
            g_ctx.qkv_rope_job.n_heads = n_heads;
            g_ctx.qkv_rope_job.n_kv = n_kv;
            g_ctx.qkv_rope_job.hd = hd;
            g_ctx.qkv_rope_job.rotary_dim = layer_rot;
            g_ctx.qkv_rope_job.rope_stride = 128u;
            g_ctx.qkv_rope_job.kv_stride = kv_dim;
            g_ctx.qkv_rope_job.kv_capacity = layer_kv_cap;
            g_ctx.qkv_rope_job.is_sliding = is_sliding;
            g_ctx.qkv_rope_job.pos0 = pos0;
            g_ctx.qkv_rope_job.kv_fmt = kv_fmt;
            dispatch_current_job();
            (void)head_tmp;

            if (sw_wrap_hazard) {
                uint16_t *kv_k_hf = (uint16_t *)kv_k_base;
                uint16_t *kv_v_hf = (uint16_t *)kv_v_base;
                for (uint32_t t = 0u; t < batch; t++) {
                    uint32_t p_cur = pos0 + t;
                    uint32_t s = dsp_mod_u32(p_cur, layer_kv_cap);
                    const float *kt = k_b + (size_t)t * kv_dim;
                    const float *vt = v_b + (size_t)t * kv_dim;
                    if (kv_fmt == KV_FMT_Q8) {
                        for (uint32_t head = 0u; head < n_kv; head++) {
                            size_t hs_idx = (size_t)head * layer_kv_cap + s;
                            kv_q8_store_kv_row(kv_k_base, kv_v_base, kt + (size_t)head * hd, vt + (size_t)head * hd, hs_idx, n_kv, layer_kv_cap, hd);
                        }
                    } else {
                        for (uint32_t head = 0u; head < n_kv; head++) {
                            hvx_store_f32_as_vhf(kt + (size_t)head * hd, kv_k_hf + ((size_t)head * layer_kv_cap + s) * hd, hd);
                            hvx_store_f32_as_vhf(vt + (size_t)head * hd, kv_v_hf + ((size_t)head * layer_kv_cap + s) * hd, hd);
                        }
                    }
                    uint32_t st_p = (p_cur + 1u > layer_kv_cap) ? (p_cur + 1u - layer_kv_cap) : 0u;
                    uint32_t slen = (p_cur + 1u) - st_p;
                    g_ctx.job_kind = JOB_KIND_ATTN;
                    g_ctx.attn_job.q_buf = q_buf_b + (size_t)t * q_dim;
                    g_ctx.attn_job.kv_k_base = kv_k_base;
                    g_ctx.attn_job.kv_v_base = kv_v_base;
                    g_ctx.attn_job.gate_buf = gated_attn ? (z_b + (size_t)t * q_dim) : NULL;
                    g_ctx.attn_job.head_gate_buf = head_gate ? (alpha_buf + (size_t)t * 64u) : NULL;
                    g_ctx.attn_job.head_gate_stride = 64u;
                    g_ctx.attn_job.attn_out = attn_b + (size_t)t * q_dim;
                    g_ctx.attn_job.scores_base = scores;
                    g_ctx.attn_job.attn_scale = attn_scale;
                    g_ctx.attn_job.n_heads = n_heads;
                    g_ctx.attn_job.n_kv = n_kv;
                    g_ctx.attn_job.hd = hd;
                    g_ctx.attn_job.kv_stride = kv_dim;
                    g_ctx.attn_job.kv_capacity = layer_kv_cap;
                    g_ctx.attn_job.is_sliding = 1u;
                    g_ctx.attn_job.start_pos = st_p;
                    g_ctx.attn_job.seq_len = slen;
                    g_ctx.attn_job.kv_fmt = kv_fmt;
                    dispatch_current_job();
                }
                g_ctx.attn_job.head_gate_buf = NULL;
            } else {
                // ONE batched 4-HVX Head-Major GQA attention dispatch across all (batch * n_heads)!
                g_ctx.job_kind = JOB_KIND_ATTN_B;
                g_ctx.attn_job.q_buf = q_buf_b;
                g_ctx.attn_job.kv_k_base = kv_k_base;
                g_ctx.attn_job.kv_v_base = kv_v_base;
                g_ctx.attn_job.gate_buf = gated_attn ? z_b : NULL;
                g_ctx.attn_job.head_gate_buf = head_gate ? alpha_buf : NULL;
                g_ctx.attn_job.head_gate_stride = 64u;
                g_ctx.attn_job.attn_out = attn_b;
                g_ctx.attn_job.scores_base = scores;
                g_ctx.attn_job.attn_scale = attn_scale;
                g_ctx.attn_job.n_heads = n_heads;
                g_ctx.attn_job.n_kv = n_kv;
                g_ctx.attn_job.hd = hd;
                g_ctx.attn_job.kv_stride = kv_dim;
                g_ctx.attn_job.kv_capacity = layer_kv_cap;
                g_ctx.attn_job.is_sliding = is_sliding;
                g_ctx.attn_job.batch = batch;
                g_ctx.attn_job.pos0 = pos0;
                g_ctx.attn_job.sliding_window = is_sliding ? layer_kv_cap : 0u;
                g_ctx.attn_job.kv_fmt = kv_fmt;
                dispatch_current_job();
                g_ctx.attn_job.head_gate_buf = NULL;
            }

            {
                uint32_t out_dt = mat_dtype_at(md, 3u), out_st = mat_is_striped(md, 3u);
                dispatch_quant_xb_ex(attn_b, batch, q_dim, qmask_for_mat(out_dt, out_st), had_at(hp, 1u));
                dispatch_mat_gemm_b_ex(out_dt, out_st, slab + L->o_qs_off, slab + L->o_hi_off, (const uint16_t *)(slab + L->o_sc_off), hs, q_dim, batch, o_b);
            }
            acc_attn += read_utimer() - ts0;
        }

        // === Batched SwiGLU MLP + fused 4-thread residual/norm/FWHT/quant ===
        uint64_t ts1 = read_utimer();
        uint32_t gate_dt = mat_dtype_at(md, 4u), gate_st = mat_is_striped(md, 4u);
        uint32_t up_dt   = mat_dtype_at(md, 5u), up_st   = mat_is_striped(md, 5u);
        uint32_t down_dt = mat_dtype_at(md, 6u), down_st = mat_is_striped(md, 6u);
        uint32_t gu_qmask = qmask_for_mat(gate_dt, gate_st) | qmask_for_mat(up_dt, up_st);
        const float *post_op_nw = sandwich ? (const float *)(slab + L->post_op_norm_off) : NULL;
        dispatch_norm_fuse_b_ex(
            h_b, o_b, post_op_nw, (const float *)(slab + L->post_attn_norm_off), NULL,
            eps, 1.0f, batch, hs, gu_qmask, had_at(hp, 2u)
        );
        if (batch >= 2u && batch <= 4u && gate_dt == up_dt && gate_st == up_st && (inter & 511u) == 0u
            && (down_dt == MAT_DTYPE_Q3_G32 || down_dt == MAT_DTYPE_Q4_G32)
            && (gate_dt == MAT_DTYPE_Q3_G32 || gate_dt == MAT_DTYPE_Q4_G32)
            && ((gate_st != 0u && !(down_dt == MAT_DTYPE_Q3_G32 && down_st != 0u))
                || (gate_st == 0u && down_st == 0u))) {
            if (gate_st != 0u) {
                if (gate_dt == MAT_DTYPE_Q3_G32) {
                    dispatch_q3_stripe_glu_b(
                        slab + L->ffn_gate_qs_off, slab + L->ffn_gate_hi_off, (const uint16_t *)(slab + L->ffn_gate_sc_off),
                        slab + L->ffn_up_qs_off,   slab + L->ffn_up_hi_off,   (const uint16_t *)(slab + L->ffn_up_sc_off),
                        inter, hs, batch, 1u, down_dt, had_at(hp, 3u), down_st, 0u
                    );
                } else {
                    dispatch_q4_stripe_glu_b(
                        slab + L->ffn_gate_qs_off, (const uint16_t *)(slab + L->ffn_gate_sc_off),
                        slab + L->ffn_up_qs_off,   (const uint16_t *)(slab + L->ffn_up_sc_off),
                        inter, hs, batch, 1u, down_dt, had_at(hp, 3u), down_st, 0u
                    );
                }
            } else if (gate_dt == MAT_DTYPE_Q3_G32) {
                dispatch_q3_gemm_glu_quant_b(
                    slab + L->ffn_gate_qs_off, slab + L->ffn_gate_hi_off, (const uint16_t *)(slab + L->ffn_gate_sc_off),
                    slab + L->ffn_up_qs_off,   slab + L->ffn_up_hi_off,   (const uint16_t *)(slab + L->ffn_up_sc_off),
                    inter, hs, batch, 1u, down_dt, had_at(hp, 3u)
                );
            } else {
                dispatch_q4_gemm_glu_quant_b(
                    slab + L->ffn_gate_qs_off, (const uint16_t *)(slab + L->ffn_gate_sc_off),
                    slab + L->ffn_up_qs_off,   (const uint16_t *)(slab + L->ffn_up_sc_off),
                    inter, hs, batch, 1u, down_dt, had_at(hp, 3u)
                );
            }
        } else {
            dispatch_mat_gemm_b_ex(gate_dt, gate_st, slab + L->ffn_gate_qs_off, slab + L->ffn_gate_hi_off, (const uint16_t *)(slab + L->ffn_gate_sc_off), inter, hs, batch, mlp_gate_b);
            dispatch_mat_gemm_b_ex(up_dt,   up_st,   slab + L->ffn_up_qs_off,   slab + L->ffn_up_hi_off,   (const uint16_t *)(slab + L->ffn_up_sc_off),   inter, hs, batch, mlp_up_b);
            dispatch_glu_quant_xb_ex_st(mlp_gate_b, mlp_up_b, batch, inter, 1u, down_dt, had_at(hp, 3u), down_st);
        }
        dispatch_mat_gemm_b_ex(down_dt, down_st, slab + L->ffn_down_qs_off, slab + L->ffn_down_hi_off, (const uint16_t *)(slab + L->ffn_down_sc_off), hs, inter, batch, mlp_o_b);
        {
            const float *post_ffn_nw = sandwich ? (const float *)(slab + L->post_ffn_norm_off) : NULL;
            if (li + 1u < sd->num_layers) {
                const qwen35_layer_desc_t *Ln = &sd->layers[li + 1u];
                dispatch_norm_fuse_b_ex(
                    h_b, mlp_o_b, post_ffn_nw, (const float *)(slab + Ln->attn_norm_off),
                    qwen35_layer_needs_norm(Ln, head_gate) ? norm_b : NULL,
                    eps, 1.0f, batch, hs, qwen35_layer_in_qmask(Ln), had_at(Ln->had_log2_pack, 0u)
                );
            } else {
                dispatch_norm_fuse_b_ex(h_b, mlp_o_b, post_ffn_nw, NULL, NULL, eps, 1.0f, batch, hs, 0u, 0u);
            }
            aegon_aux_tap_record_batch(L->layer_idx, h_b, batch, hs, hs);
        }
        acc_mlp += read_utimer() - ts1;
    }

    sub_ticks[0] += acc_dn;
    sub_ticks[1] += acc_attn;
    sub_ticks[2] += acc_mlp;
    return 0;
}

static int op_run_qwen35_slab_prefill(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 4 || n_out < 3) return -1;
    const qwen35_slab_desc_t *sd = (const qwen35_slab_desc_t *)pra[1].buf.pv;
    if (qwen35_slab_check_striped(sd) != 0) return -2;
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
    uint32_t batch = pra[3].buf.nLen / (hs * (uint32_t)sizeof(float));
    if (batch == 0u || batch > MAX_PREFILL_B) return -2;
    uint8_t *snap_buf = NULL;
    if (sd->snap_dsp_va != 0u && batch >= 2u) {
        uint32_t has_dn = 0u;
        for (uint32_t li = 0u; li < sd->num_layers; li++) {
            if (sd->layers[li].is_full_attn == QWEN35_LAYER_DELTANET) { has_dn = 1u; break; }
        }
        uint32_t max_snap_b = has_dn ? 4u : AEGON_TOP2_MAX_B;
        if (batch > max_snap_b) return -2;
        snap_buf = (uint8_t *)(uintptr_t)sd->snap_dsp_va;
    }
    uint32_t snap_stride_f32 = sd->snap_step_stride >> 2;
    float *h_b = (float *)(g_prefill_l2 + 0u);
    uint64_t sub_ticks[3] = {0};

    __builtin_memcpy(h_b, h_in, (size_t)batch * hs * sizeof(float));

    int locked = 0;
    locked = hvx_enter();
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    int rc = run_qwen35_slab_batch_body(
        slab, sd, sd->pos, batch, aux_all, state_buf, snap_buf, snap_stride_f32, sub_ticks
    );
    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    hvx_leave(locked);
    if (rc != 0) return rc;

    __builtin_memcpy(h_out, h_b, (size_t)batch * hs * sizeof(float));
    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = sd->num_layers;
    stats[3] = batch;
    if (pra[n_in + 2].buf.nLen >= 7u * sizeof(uint64_t)) {
        stats[4] = sub_ticks[0];
        stats[5] = sub_ticks[1];
        stats[6] = sub_ticks[2];
    }
    return 0;
}

// Method 13: Batched Multi-Token Gemma 4 Slab Prefill on 4-HVX + 8 MB VTCM (up to 32 prompt tokens per pass!)
// in[0]: slab_buf (or 4B dummy if slab_dsp_va != 0)
// in[1]: slab_desc_t (sd->pos = starting position pos0, sd->sliding_window = sliding window length)
// in[2]: aux_batch [cos_s(B*128), sin_s(B*128), cos_f(B*256), sin_f(B*256), ple_slab(num_layers * B * ple_dim)]
// in[3]: h_in_batch[B * hidden_size]
// out[0]: h_out_batch[B * hidden_size]
// out[1]: kv_buf (or 4B dummy if kv_dsp_va != 0)
// out[2]: uint64_t[11] stats
static int run_gemma4_slab_batch_body(
    const uint8_t *slab,
    const slab_desc_t *sd,
    uint32_t pos0,
    uint32_t batch,
    const float *cos_s_b,
    const float *sin_s_b,
    const float *cos_f_b,
    const float *sin_f_b,
    const float *ple_slab,
    uint8_t *kv_buf,
    uint64_t sub_ticks[7]
) {
    uint32_t hs = sd->hidden_size;
    uint32_t inter = sd->intermediate_size;
    uint32_t n_heads = sd->num_heads;
    uint32_t n_kv = sd->num_kv_heads;
    uint32_t ple_dim = sd->ple_dim;
    float eps = sd->rms_norm_eps;
    uint32_t sw = sd->sliding_window;

    uint32_t max_q_dim = 0, max_kv_dim = 0;
    for (uint32_t li = 0; li < sd->num_layers; li++) {
        if (sd->layers[li].q_dim > max_q_dim) max_q_dim = sd->layers[li].q_dim;
        if (sd->layers[li].kv_dim > max_kv_dim) max_kv_dim = sd->layers[li].kv_dim;
    }

    size_t off = 0;
    #define ALLOC_B(n_f32) ({ float *_p = (float *)(g_prefill_l2 + off); off += (((size_t)(n_f32) * 4u) + 127u) & ~127u; _p; })
    float *h_b    = ALLOC_B(batch * hs);
    float *norm_b = ALLOC_B(batch * hs);
    size_t off_phase = off;

    // Phase A: Attention overlay
    float *q_b    = ALLOC_B(batch * max_q_dim);
    float *k_b    = ALLOC_B(batch * max_kv_dim);
    float *v_b    = ALLOC_B(batch * max_kv_dim);
    float *attn_b = ALLOC_B(batch * max_q_dim);
    float *o_b    = ALLOC_B(batch * hs);
    size_t max_off = off;

    // Phase B: MLP overlay (reuses off_phase!)
    off = off_phase;
    float *mlp_gate_b = ALLOC_B(batch * inter);
    float *mlp_up_b   = ALLOC_B(batch * inter);
    float *mlp_o_b    = ALLOC_B(batch * hs);
    if (off > max_off) max_off = off;

    // Phase C: PLE overlay (reuses off_phase!)
    off = off_phase;
    float *ple_gate_b = ALLOC_B(batch * (ple_dim > 0u ? ple_dim : 1u));
    float *ple_proj_b = ALLOC_B(batch * hs);
    if (off > max_off) max_off = off;
    #undef ALLOC_B
    if (max_off > sizeof(g_prefill_l2)) return -3;

    float *head_tmp = (float *)(g_l2_scratch + 308u * 1024u); //   4 KB
    float *scores   = (float *)(g_l2_scratch + 320u * 1024u); // 256 KB

    uint64_t acc_qkv = 0, acc_attn = 0, acc_o = 0, acc_gu = 0, acc_geglu = 0, acc_down = 0, acc_ple = 0;

    (void)norm_b;
    (void)head_tmp;
    if (sd->num_layers > 0u) {
        const layer_desc_t *L0 = &sd->layers[0];
        uint32_t md0 = L0->mat_dtypes;
        uint32_t qm0 = qmask_for_mat(mat_dtype_at(md0, 0u), mat_is_striped(md0, 0u));
        if (!L0->is_kv_shared) {
            qm0 |= qmask_for_mat(mat_dtype_at(md0, 1u), mat_is_striped(md0, 1u));
            qm0 |= qmask_for_mat(mat_dtype_at(md0, 2u), mat_is_striped(md0, 2u));
        }
        dispatch_norm_fuse_b_ex(
            h_b, NULL, NULL, (const float *)(slab + L0->in_norm_off), NULL,
            eps, 1.0f, batch, hs, qm0, had_at(L0->had_log2_pack, 0u)
        );
    }

    for (uint32_t li = 0; li < sd->num_layers; li++) {
        uint64_t ts0 = read_utimer();
        const layer_desc_t *L = &sd->layers[li];
        uint32_t md = L->mat_dtypes;
        uint32_t hp = L->had_log2_pack;
        uint32_t hd = L->head_dim;
        uint32_t q_dim = L->q_dim;
        uint32_t kv_dim = L->kv_dim;
        uint32_t rope_stride = L->is_sliding ? 128u : 256u;
        const float *cos_base = L->is_sliding ? cos_s_b : cos_f_b;
        const float *sin_base = L->is_sliding ? sin_s_b : sin_f_b;

        // 1. Batched Q/K/V projections + 4-thread HVX Q/K/V norm + vectorized RoPE + direct KV write
        dispatch_mat_gemm_b_ex(mat_dtype_at(md, 0u), mat_is_striped(md, 0u), slab + L->q_qs_off, slab + L->q_hi_off, (const uint16_t *)(slab + L->q_sc_off), q_dim, hs, batch, q_b);

        float *kv_k_base = (float *)(kv_buf + L->kv_k_off);
        float *kv_v_base = (float *)(kv_buf + L->kv_v_off);
        uint32_t kv_stride = n_kv * hd;

        if (!L->is_kv_shared) {
            dispatch_mat_gemm_b_ex(mat_dtype_at(md, 1u), mat_is_striped(md, 1u), slab + L->k_qs_off, slab + L->k_hi_off, (const uint16_t *)(slab + L->k_sc_off), kv_dim, hs, batch, k_b);
            dispatch_mat_gemm_b_ex(mat_dtype_at(md, 2u), mat_is_striped(md, 2u), slab + L->v_qs_off, slab + L->v_hi_off, (const uint16_t *)(slab + L->v_sc_off), kv_dim, hs, batch, v_b);
        }

        g_ctx.job_kind = JOB_KIND_QKV_NORM_ROPE_B;
        g_ctx.qkv_rope_job.mode = 0u;
        g_ctx.qkv_rope_job.q_src = q_b;
        g_ctx.qkv_rope_job.q_dst = NULL;
        g_ctx.qkv_rope_job.gate_dst = NULL;
        g_ctx.qkv_rope_job.k_src = (!L->is_kv_shared) ? k_b : NULL;
        g_ctx.qkv_rope_job.v_src = (!L->is_kv_shared) ? v_b : NULL;
        g_ctx.qkv_rope_job.q_nw = (const float *)(slab + L->q_norm_off);
        g_ctx.qkv_rope_job.k_nw = (const float *)(slab + L->k_norm_off);
        g_ctx.qkv_rope_job.cos_base = cos_base;
        g_ctx.qkv_rope_job.sin_base = sin_base;
        g_ctx.qkv_rope_job.kv_k_base = kv_k_base;
        g_ctx.qkv_rope_job.kv_v_base = kv_v_base;
        g_ctx.qkv_rope_job.eps = eps;
        g_ctx.qkv_rope_job.batch = batch;
        g_ctx.qkv_rope_job.n_heads = n_heads;
        g_ctx.qkv_rope_job.n_kv = n_kv;
        g_ctx.qkv_rope_job.hd = hd;
        g_ctx.qkv_rope_job.rotary_dim = hd;
        g_ctx.qkv_rope_job.rope_stride = rope_stride;
        g_ctx.qkv_rope_job.kv_stride = kv_stride;
        g_ctx.qkv_rope_job.kv_capacity = L->kv_capacity;
        g_ctx.qkv_rope_job.is_sliding = L->is_sliding;
        g_ctx.qkv_rope_job.pos0 = pos0;
        g_ctx.qkv_rope_job.kv_fmt = sd->kv_format;
        dispatch_current_job();
        uint64_t ts1 = read_utimer(); acc_qkv += ts1 - ts0;

        // 2. ONE batched 4-HVX Head-Major GQA Attention dispatch across all (batch * n_heads)!
        g_ctx.job_kind = JOB_KIND_ATTN_B;
        g_ctx.attn_job.q_buf = q_b;
        g_ctx.attn_job.kv_k_base = kv_k_base;
        g_ctx.attn_job.kv_v_base = kv_v_base;
        g_ctx.attn_job.gate_buf = NULL;
        g_ctx.attn_job.attn_out = attn_b;
        g_ctx.attn_job.scores_base = scores;
        g_ctx.attn_job.attn_scale = 1.0f;
        g_ctx.attn_job.n_heads = n_heads;
        g_ctx.attn_job.n_kv = n_kv;
        g_ctx.attn_job.hd = hd;
        g_ctx.attn_job.kv_stride = kv_stride;
        g_ctx.attn_job.kv_capacity = L->kv_capacity;
        g_ctx.attn_job.is_sliding = L->is_sliding;
        g_ctx.attn_job.batch = batch;
        g_ctx.attn_job.pos0 = pos0;
        g_ctx.attn_job.sliding_window = sw ? sw : L->kv_capacity;
        g_ctx.attn_job.kv_fmt = sd->kv_format;
        g_ctx.attn_job.head_gate_buf = NULL;
        dispatch_current_job();
        uint64_t ts2 = read_utimer(); acc_attn += ts2 - ts1;

        // 3. O projection + FUSED 4-thread (post_attn_norm + residual + pre_ffn_norm + FWHT + direct VTCM quant)!
        {
            uint32_t o_dt = mat_dtype_at(md, 3u), o_st = mat_is_striped(md, 3u);
            dispatch_quant_xb_ex(attn_b, batch, q_dim, qmask_for_mat(o_dt, o_st), had_at(hp, 1u));
            dispatch_mat_gemm_b_ex(o_dt, o_st, slab + L->o_qs_off, slab + L->o_hi_off, (const uint16_t *)(slab + L->o_sc_off), hs, q_dim, batch, o_b);
        }
        uint32_t gate_dt = mat_dtype_at(md, 4u), gate_st = mat_is_striped(md, 4u);
        uint32_t up_dt   = mat_dtype_at(md, 5u), up_st   = mat_is_striped(md, 5u);
        uint32_t down_dt = mat_dtype_at(md, 6u), down_st = mat_is_striped(md, 6u);
        uint32_t gu_qmask = qmask_for_mat(gate_dt, gate_st) | qmask_for_mat(up_dt, up_st);
        dispatch_norm_fuse_b_ex(
            h_b, o_b, (const float *)(slab + L->post_attn_norm_off),
            (const float *)(slab + L->pre_ffn_norm_off), NULL,
            eps, 1.0f, batch, hs, gu_qmask, had_at(hp, 2u)
        );
        uint64_t ts3 = read_utimer(); acc_o += ts3 - ts2;

        // 4. Batched MLP (GeGLU): fused Gate+Up+GeGLU+FWHT+quant for B=2..4 (Q3/Q4) -> down
        uint64_t ts5;
        if (batch >= 2u && batch <= 4u && gate_dt == up_dt && gate_st == up_st && (inter & 511u) == 0u
            && (down_dt == MAT_DTYPE_Q3_G32 || down_dt == MAT_DTYPE_Q4_G32)
            && (gate_dt == MAT_DTYPE_Q3_G32 || gate_dt == MAT_DTYPE_Q4_G32)
            && ((gate_st != 0u && !(down_dt == MAT_DTYPE_Q3_G32 && down_st != 0u))
                || (gate_st == 0u && down_st == 0u))) {
            if (gate_st != 0u) {
                if (gate_dt == MAT_DTYPE_Q3_G32) {
                    dispatch_q3_stripe_glu_b(
                        slab + L->gate_qs_off, slab + L->gate_hi_off, (const uint16_t *)(slab + L->gate_sc_off),
                        slab + L->up_qs_off,   slab + L->up_hi_off,   (const uint16_t *)(slab + L->up_sc_off),
                        inter, hs, batch, 0u, down_dt, had_at(hp, 3u), down_st, 0u
                    );
                } else {
                    dispatch_q4_stripe_glu_b(
                        slab + L->gate_qs_off, (const uint16_t *)(slab + L->gate_sc_off),
                        slab + L->up_qs_off,   (const uint16_t *)(slab + L->up_sc_off),
                        inter, hs, batch, 0u, down_dt, had_at(hp, 3u), down_st, 0u
                    );
                }
            } else if (gate_dt == MAT_DTYPE_Q3_G32) {
                dispatch_q3_gemm_glu_quant_b(
                    slab + L->gate_qs_off, slab + L->gate_hi_off, (const uint16_t *)(slab + L->gate_sc_off),
                    slab + L->up_qs_off,   slab + L->up_hi_off,   (const uint16_t *)(slab + L->up_sc_off),
                    inter, hs, batch, 0u, down_dt, had_at(hp, 3u)
                );
            } else {
                dispatch_q4_gemm_glu_quant_b(
                    slab + L->gate_qs_off, (const uint16_t *)(slab + L->gate_sc_off),
                    slab + L->up_qs_off,   (const uint16_t *)(slab + L->up_sc_off),
                    inter, hs, batch, 0u, down_dt, had_at(hp, 3u)
                );
            }
            ts5 = read_utimer(); acc_gu += ts5 - ts3;
        } else {
            dispatch_mat_gemm_b_ex(gate_dt, gate_st, slab + L->gate_qs_off, slab + L->gate_hi_off, (const uint16_t *)(slab + L->gate_sc_off), inter, hs, batch, mlp_gate_b);
            dispatch_mat_gemm_b_ex(up_dt,   up_st,   slab + L->up_qs_off,   slab + L->up_hi_off,   (const uint16_t *)(slab + L->up_sc_off),   inter, hs, batch, mlp_up_b);
            uint64_t ts4 = read_utimer(); acc_gu += ts4 - ts3;
            dispatch_glu_quant_xb_ex_st(mlp_gate_b, mlp_up_b, batch, inter, 0u, down_dt, had_at(hp, 3u), down_st);
            ts5 = read_utimer(); acc_geglu += ts5 - ts4;
        }
        dispatch_mat_gemm_b_ex(down_dt, down_st, slab + L->down_qs_off, slab + L->down_hi_off, (const uint16_t *)(slab + L->down_sc_off), hs, inter, batch, mlp_o_b);

        // 5 & 6. Batched PLE + Layer Scalar + fused next-layer pre_norm + FWHT + VTCM quant!
        const float *next_in_nw = (li + 1u < sd->num_layers)
            ? (const float *)(slab + sd->layers[li + 1u].in_norm_off)
            : NULL;
        uint32_t next_qmask = 0u;
        uint32_t next_had = 0u;
        if (li + 1u < sd->num_layers) {
            const layer_desc_t *Ln = &sd->layers[li + 1u];
            uint32_t mdn = Ln->mat_dtypes;
            next_qmask = qmask_for_mat(mat_dtype_at(mdn, 0u), mat_is_striped(mdn, 0u));
            if (!Ln->is_kv_shared) {
                next_qmask |= qmask_for_mat(mat_dtype_at(mdn, 1u), mat_is_striped(mdn, 1u));
                next_qmask |= qmask_for_mat(mat_dtype_at(mdn, 2u), mat_is_striped(mdn, 2u));
            }
            next_had = had_at(Ln->had_log2_pack, 0u);
        }
        if (ple_dim > 0) {
            uint32_t pg_dt = mat_dtype_at(md, 7u), pg_st = mat_is_striped(md, 7u);
            uint32_t pp_dt = mat_dtype_at(md, 8u), pp_st = mat_is_striped(md, 8u);
            dispatch_norm_fuse_b_ex(
                h_b, mlp_o_b, (const float *)(slab + L->post_ffn_norm_off),
                NULL, NULL, eps, 1.0f, batch, hs, qmask_for_mat(pg_dt, pg_st), had_at(hp, 4u)
            );
            uint64_t ts6 = read_utimer(); acc_down += ts6 - ts5;
            dispatch_mat_gemm_b_ex(pg_dt, pg_st, slab + L->ple_gate_qs_off, slab + L->ple_gate_hi_off, (const uint16_t *)(slab + L->ple_gate_sc_off), ple_dim, hs, batch, ple_gate_b);
            const float *ple_l = ple_slab + (size_t)li * batch * ple_dim;
            dispatch_glu_quant_xb_ex_st(ple_gate_b, ple_l, batch, ple_dim, 0u, pp_dt, had_at(hp, 5u), pp_st);
            dispatch_mat_gemm_b_ex(pp_dt, pp_st, slab + L->ple_proj_qs_off, slab + L->ple_proj_hi_off, (const uint16_t *)(slab + L->ple_proj_sc_off), hs, ple_dim, batch, ple_proj_b);
            dispatch_norm_fuse_b_ex(
                h_b, ple_proj_b, (const float *)(slab + L->post_ple_norm_off),
                next_in_nw, NULL, eps, L->layer_scalar, batch, hs, next_qmask, next_had
            );
            uint64_t ts7 = read_utimer(); acc_ple += ts7 - ts6;
        } else {
            dispatch_norm_fuse_b_ex(
                h_b, mlp_o_b, (const float *)(slab + L->post_ffn_norm_off),
                next_in_nw, NULL, eps, L->layer_scalar, batch, hs, next_qmask, next_had
            );
            uint64_t ts6 = read_utimer(); acc_down += ts6 - ts5;
        }
    }

    sub_ticks[0] += acc_qkv;
    sub_ticks[1] += acc_attn;
    sub_ticks[2] += acc_o;
    sub_ticks[3] += acc_gu;
    sub_ticks[4] += acc_geglu;
    sub_ticks[5] += acc_down;
    sub_ticks[6] += acc_ple;
    return 0;
}

static inline int gemma4_hmx_mat_eligible(
    uint32_t dtype, uint32_t had_log2, uint32_t rows, uint32_t cols, uint32_t batch
) {
    return (dtype == MAT_DTYPE_Q4_G32)
        && (had_log2 == 0u)
        && (batch >= HMX_PREFILL_MIN_B)
        && hmx_can_handle(rows, cols, batch);
}

// Run one Gemma 4 prefill matmul on HMX when eligible, or fall back to HVX in sub-batches of 32
// from f32 input x_f32 (never exceeding g_xb_*[MAX_PREFILL_B]). If HMX fails mid-matmul, disables
// HMX for the remainder of the session and redoes this matmul cleanly on HVX.
static __attribute__((noinline)) void gemma4_prefill_mat(
    uint32_t dtype, uint32_t striped, uint32_t had_log2,
    const uint8_t *qs, const uint8_t *hi, const uint16_t *sc,
    const float *x_f32, uint32_t rows, uint32_t cols, uint32_t batch, float *out,
    uint64_t hmx_counts[2]
) {
    if (gemma4_hmx_mat_eligible(dtype, had_log2, rows, cols, batch)) {
        if (dispatch_q4_hmx_gemm_b(qs, sc, rows, cols, batch, out, striped)) {
            hmx_counts[0]++;
            return;
        }
        // Mid-slab HMX failure: permanently disable HMX for this session and redo on HVX.
        __atomic_store_n(&g_hmx.ok, 0u, __ATOMIC_RELEASE);
        g_hmx.step = HMX_STEP_RUNTIME_OFF;
        hmx_release_op_lock();
        hmx_counts[1]++;
    }
    uint32_t qm = qmask_for_mat(dtype, striped);
    for (uint32_t t0 = 0u; t0 < batch; t0 += MAX_PREFILL_B) {
        uint32_t tb = batch - t0;
        if (tb > MAX_PREFILL_B) tb = MAX_PREFILL_B;
        dispatch_quant_xb_ex(x_f32 + (size_t)t0 * cols, tb, cols, qm, had_log2);
        dispatch_mat_gemm_b_ex(dtype, striped, qs, hi, sc, rows, cols, tb, out + (size_t)t0 * rows);
    }
}

static void run_gemma4_qkv_norm_rope_sub(
    const uint8_t *slab, const layer_desc_t *L, uint32_t kv_fmt, float eps,
    uint32_t n_heads, uint32_t n_kv, uint32_t rope_stride, uint32_t kv_stride,
    const float *cos_base, const float *sin_base,
    float *q_b, float *k_b, float *v_b,
    float *kv_k_base, float *kv_v_base,
    uint32_t t0, uint32_t tb, uint32_t pos0
) {
    uint32_t hd = L->head_dim;
    uint32_t q_dim = L->q_dim;
    uint32_t kv_dim = L->kv_dim;
    g_ctx.job_kind = JOB_KIND_QKV_NORM_ROPE_B;
    g_ctx.qkv_rope_job.mode = 0u;
    g_ctx.qkv_rope_job.q_src = q_b + (size_t)t0 * q_dim;
    g_ctx.qkv_rope_job.q_dst = NULL;
    g_ctx.qkv_rope_job.gate_dst = NULL;
    g_ctx.qkv_rope_job.k_src = (!L->is_kv_shared) ? (k_b + (size_t)t0 * kv_dim) : NULL;
    g_ctx.qkv_rope_job.v_src = (!L->is_kv_shared) ? (v_b + (size_t)t0 * kv_dim) : NULL;
    g_ctx.qkv_rope_job.q_nw = (const float *)(slab + L->q_norm_off);
    g_ctx.qkv_rope_job.k_nw = (const float *)(slab + L->k_norm_off);
    g_ctx.qkv_rope_job.cos_base = cos_base + (size_t)t0 * rope_stride;
    g_ctx.qkv_rope_job.sin_base = sin_base + (size_t)t0 * rope_stride;
    g_ctx.qkv_rope_job.kv_k_base = kv_k_base;
    g_ctx.qkv_rope_job.kv_v_base = kv_v_base;
    g_ctx.qkv_rope_job.eps = eps;
    g_ctx.qkv_rope_job.batch = tb;
    g_ctx.qkv_rope_job.n_heads = n_heads;
    g_ctx.qkv_rope_job.n_kv = n_kv;
    g_ctx.qkv_rope_job.hd = hd;
    g_ctx.qkv_rope_job.rotary_dim = hd;
    g_ctx.qkv_rope_job.rope_stride = rope_stride;
    g_ctx.qkv_rope_job.kv_stride = kv_stride;
    g_ctx.qkv_rope_job.kv_capacity = L->kv_capacity;
    g_ctx.qkv_rope_job.is_sliding = L->is_sliding;
    g_ctx.qkv_rope_job.pos0 = pos0 + t0;
    g_ctx.qkv_rope_job.kv_fmt = kv_fmt;
    dispatch_current_job();
}

static void run_gemma4_attn_hvx_chunked(
    const layer_desc_t *L, uint32_t kv_fmt, uint32_t sw,
    uint32_t n_heads, uint32_t n_kv, uint32_t kv_stride,
    float *q_b, float *attn_b, float *scores,
    float *kv_k_base, float *kv_v_base,
    uint32_t t_base, uint32_t sub_batch, uint32_t pos0
) {
    uint32_t hd = L->head_dim;
    uint32_t q_dim = L->q_dim;
    for (uint32_t off_t = 0u; off_t < sub_batch; off_t += MAX_PREFILL_B) {
        uint32_t tb = sub_batch - off_t;
        if (tb > MAX_PREFILL_B) tb = MAX_PREFILL_B;
        uint32_t t0 = t_base + off_t;
        g_ctx.job_kind = JOB_KIND_ATTN_B;
        g_ctx.attn_job.q_buf = q_b + (size_t)t0 * q_dim;
        g_ctx.attn_job.kv_k_base = kv_k_base;
        g_ctx.attn_job.kv_v_base = kv_v_base;
        g_ctx.attn_job.gate_buf = NULL;
        g_ctx.attn_job.attn_out = attn_b + (size_t)t0 * q_dim;
        g_ctx.attn_job.scores_base = scores;
        g_ctx.attn_job.attn_scale = 1.0f;
        g_ctx.attn_job.n_heads = n_heads;
        g_ctx.attn_job.n_kv = n_kv;
        g_ctx.attn_job.hd = hd;
        g_ctx.attn_job.kv_stride = kv_stride;
        g_ctx.attn_job.kv_capacity = L->kv_capacity;
        g_ctx.attn_job.is_sliding = L->is_sliding;
        g_ctx.attn_job.batch = tb;
        g_ctx.attn_job.pos0 = pos0 + t0;
        g_ctx.attn_job.sliding_window = sw ? sw : L->kv_capacity;
        g_ctx.attn_job.kv_fmt = kv_fmt;
        g_ctx.attn_job.head_gate_buf = NULL;
        dispatch_current_job();
    }
}

// Method 13 HMX / large-batch (B up to 128) Gemma 4 slab prefill body.
// Kept separate from run_gemma4_slab_batch_body so HMX-off (B <= 32) stays bit-identical and
// both bodies keep small FastRPC stack frames (<= 1100 B).
static __attribute__((noinline)) int run_gemma4_slab_batch_hmx_body(
    const uint8_t *slab,
    const slab_desc_t *sd,
    uint32_t pos0,
    uint32_t batch,
    const float *cos_s_b,
    const float *sin_s_b,
    const float *cos_f_b,
    const float *sin_f_b,
    const float *ple_slab,
    uint8_t *kv_buf,
    uint64_t sub_ticks[7],
    uint64_t hmx_counts[2],
    uint64_t attn_sub[4]
) {
    uint32_t hs = sd->hidden_size;
    uint32_t inter = sd->intermediate_size;
    uint32_t n_heads = sd->num_heads;
    uint32_t n_kv = sd->num_kv_heads;
    uint32_t ple_dim = sd->ple_dim;
    float eps = sd->rms_norm_eps;
    uint32_t sw = sd->sliding_window;

    uint32_t max_q_dim = 0u, max_kv_dim = 0u;
    for (uint32_t li = 0u; li < sd->num_layers; li++) {
        if (sd->layers[li].q_dim > max_q_dim) max_q_dim = sd->layers[li].q_dim;
        if (sd->layers[li].kv_dim > max_kv_dim) max_kv_dim = sd->layers[li].kv_dim;
    }

    size_t off = 0u;
    #define ALIGN128_F32(n_f32) ((((size_t)(n_f32) * 4u) + 127u) & ~(size_t)127u)
    #define ALLOC_B(n_f32) ({ float *_p = (float *)(g_prefill_l2 + off); off += ALIGN128_F32(n_f32); _p; })
    float *h_b    = ALLOC_B(batch * hs);
    float *norm_b = ALLOC_B(batch * hs);
    size_t off_phase = off;

    // Phase A: Attention overlay. o_b is only written after ATTN finishes reading q_b/k_b/v_b,
    // so o_b reuses q_b..v_b space (saves B*hs*4 B); attn_b sits after max(qkv_end, o_end).
    float *q_b = ALLOC_B(batch * max_q_dim);
    float *k_b = ALLOC_B(batch * max_kv_dim);
    float *v_b = ALLOC_B(batch * max_kv_dim);
    float *o_b = (float *)(g_prefill_l2 + off_phase);
    size_t o_end = off_phase + ALIGN128_F32(batch * hs);
    if (o_end > off) off = o_end;
    float *attn_b = ALLOC_B(batch * max_q_dim);
    size_t max_off = off;

    // Phase B: MLP overlay. GeGLU writes in-place into mlp_gate_b, making mlp_up_b dead before
    // down runs, so mlp_o_b aliases mlp_up_b (saves B*hs*4 B: E4B B=128 = 12.5 MiB).
    off = off_phase;
    float *mlp_gate_b = ALLOC_B(batch * inter);
    float *mlp_up_b   = (float *)(g_prefill_l2 + off);
    float *mlp_o_b    = mlp_up_b;
    size_t up_bytes   = ALIGN128_F32(batch * inter);
    size_t mo_bytes   = ALIGN128_F32(batch * hs);
    off += (up_bytes > mo_bytes) ? up_bytes : mo_bytes;
    if (off > max_off) max_off = off;

    // Phase C: PLE overlay
    off = off_phase;
    float *ple_gate_b = ALLOC_B(batch * (ple_dim > 0u ? ple_dim : 1u));
    float *ple_proj_b = ALLOC_B(batch * hs);
    if (off > max_off) max_off = off;
    #undef ALLOC_B
    #undef ALIGN128_F32
    if (max_off > sizeof(g_prefill_l2)) return -3;

    float *scores = (float *)(g_l2_scratch + 320u * 1024u); // 256 KB
    uint64_t acc_qkv = 0, acc_attn = 0, acc_o = 0, acc_gu = 0, acc_geglu = 0, acc_down = 0, acc_ple = 0;

    if (sd->num_layers > 0u) {
        const layer_desc_t *L0 = &sd->layers[0];
        dispatch_norm_fuse_b_ex(
            h_b, NULL, NULL, (const float *)(slab + L0->in_norm_off), norm_b,
            eps, 1.0f, batch, hs, 0u, 0u
        );
    }

    for (uint32_t li = 0u; li < sd->num_layers; li++) {
        uint64_t ts0 = read_utimer();
        const layer_desc_t *L = &sd->layers[li];
        uint32_t md = L->mat_dtypes;
        uint32_t hp = L->had_log2_pack;
        uint32_t hd = L->head_dim;
        uint32_t q_dim = L->q_dim;
        uint32_t kv_dim = L->kv_dim;
        uint32_t rope_stride = L->is_sliding ? 128u : 256u;
        const float *cos_base = L->is_sliding ? cos_s_b : cos_f_b;
        const float *sin_base = L->is_sliding ? sin_s_b : sin_f_b;
        uint32_t qkv_had = had_at(hp, 0u);

        // 1. Full-batch Q/K/V matmuls sharing one packed norm_b activation in HMX VTCM
        uint32_t q_dt = mat_dtype_at(md, 0u), q_st = mat_is_striped(md, 0u);
        uint32_t k_dt = mat_dtype_at(md, 1u), k_st = mat_is_striped(md, 1u);
        uint32_t v_dt = mat_dtype_at(md, 2u), v_st = mat_is_striped(md, 2u);
        int qkv_any_hmx = gemma4_hmx_mat_eligible(q_dt, qkv_had, q_dim, hs, batch)
            || (!L->is_kv_shared && (gemma4_hmx_mat_eligible(k_dt, qkv_had, kv_dim, hs, batch)
                                     || gemma4_hmx_mat_eligible(v_dt, qkv_had, kv_dim, hs, batch)));
        if (qkv_any_hmx) {
            hmx_prepare_act_f32(norm_b, batch, hs);
        }
        gemma4_prefill_mat(q_dt, q_st, qkv_had, slab + L->q_qs_off, slab + L->q_hi_off, (const uint16_t *)(slab + L->q_sc_off), norm_b, q_dim, hs, batch, q_b, hmx_counts);
        if (!L->is_kv_shared) {
            gemma4_prefill_mat(k_dt, k_st, qkv_had, slab + L->k_qs_off, slab + L->k_hi_off, (const uint16_t *)(slab + L->k_sc_off), norm_b, kv_dim, hs, batch, k_b, hmx_counts);
            gemma4_prefill_mat(v_dt, v_st, qkv_had, slab + L->v_qs_off, slab + L->v_hi_off, (const uint16_t *)(slab + L->v_sc_off), norm_b, kv_dim, hs, batch, v_b, hmx_counts);
        }
        uint64_t ts_qkv_mat = read_utimer();
        acc_qkv += ts_qkv_mat - ts0;

        // 2. Norm + RoPE + KV write + Attention:
        //    - Full layers (linear KV): write all `batch` K/V rows first, then attend at full `batch`
        //      on HMX (Q8_G32, batch >= 16, HMX attn enabled) or HVX in sub-batches of 32.
        //    - Sliding layers (ring capacity = sliding_window + 32): always keep sub-batches of at most
        //      MAX_PREFILL_B (32) so early tokens attend before later tokens overwrite them.
        float *kv_k_base = (float *)(kv_buf + L->kv_k_off);
        float *kv_v_base = (float *)(kv_buf + L->kv_v_off);
        uint32_t kv_stride = n_kv * hd;
        uint32_t eff_sw = sw ? sw : L->kv_capacity;

        if (!L->is_sliding) {
            uint64_t tsa0 = read_utimer();
            run_gemma4_qkv_norm_rope_sub(
                slab, L, sd->kv_format, eps, n_heads, n_kv, rope_stride, kv_stride,
                cos_base, sin_base, q_b, k_b, v_b, kv_k_base, kv_v_base, 0u, batch, pos0
            );
            uint64_t tsa1 = read_utimer();
            acc_qkv += tsa1 - tsa0;

            if (hmx_attn_can_handle(sd->kv_format, batch, hd)) {
                if (!hmx_attn_q8_gqa(
                        q_b, kv_k_base, kv_v_base, attn_b, 1.0f,
                        n_heads, n_kv, hd, L->kv_capacity, 0u, batch, pos0, eff_sw, attn_sub)) {
                    __atomic_store_n(&g_hmx.ok, 0u, __ATOMIC_RELEASE);
                    g_hmx.step = HMX_STEP_RUNTIME_OFF;
                    hmx_release_op_lock();
                    hmx_counts[1]++;
                    uint64_t tfb0 = read_utimer();
                    run_gemma4_attn_hvx_chunked(
                        L, sd->kv_format, sw, n_heads, n_kv, kv_stride,
                        q_b, attn_b, scores, kv_k_base, kv_v_base, 0u, batch, pos0
                    );
                    attn_sub[3] += read_utimer() - tfb0;
                }
            } else {
                uint64_t thv0 = read_utimer();
                run_gemma4_attn_hvx_chunked(
                    L, sd->kv_format, sw, n_heads, n_kv, kv_stride,
                    q_b, attn_b, scores, kv_k_base, kv_v_base, 0u, batch, pos0
                );
                attn_sub[3] += read_utimer() - thv0;
            }
            acc_attn += read_utimer() - tsa1;
        } else {
            for (uint32_t t0 = 0u; t0 < batch; t0 += MAX_PREFILL_B) {
                uint32_t tb = batch - t0;
                if (tb > MAX_PREFILL_B) tb = MAX_PREFILL_B;
                uint64_t tsa0 = read_utimer();
                run_gemma4_qkv_norm_rope_sub(
                    slab, L, sd->kv_format, eps, n_heads, n_kv, rope_stride, kv_stride,
                    cos_base, sin_base, q_b, k_b, v_b, kv_k_base, kv_v_base, t0, tb, pos0
                );
                uint64_t tsa1 = read_utimer();
                acc_qkv += tsa1 - tsa0;

                if (hmx_attn_can_handle(sd->kv_format, tb, hd)) {
                    if (!hmx_attn_q8_gqa(
                            q_b + (size_t)t0 * q_dim, kv_k_base, kv_v_base,
                            attn_b + (size_t)t0 * q_dim, 1.0f,
                            n_heads, n_kv, hd, L->kv_capacity, 1u, tb, pos0 + t0, eff_sw, attn_sub)) {
                        __atomic_store_n(&g_hmx.ok, 0u, __ATOMIC_RELEASE);
                        g_hmx.step = HMX_STEP_RUNTIME_OFF;
                        hmx_release_op_lock();
                        hmx_counts[1]++;
                        uint64_t tfb0 = read_utimer();
                        run_gemma4_attn_hvx_chunked(
                            L, sd->kv_format, sw, n_heads, n_kv, kv_stride,
                            q_b, attn_b, scores, kv_k_base, kv_v_base, t0, tb, pos0
                        );
                        attn_sub[3] += read_utimer() - tfb0;
                    }
                } else {
                    uint64_t thv0 = read_utimer();
                    run_gemma4_attn_hvx_chunked(
                        L, sd->kv_format, sw, n_heads, n_kv, kv_stride,
                        q_b, attn_b, scores, kv_k_base, kv_v_base, t0, tb, pos0
                    );
                    attn_sub[3] += read_utimer() - thv0;
                }
                acc_attn += read_utimer() - tsa1;
            }
        }

        // 3. O projection + fused post_attn_norm + residual + pre_ffn_norm -> f32 norm_b
        uint64_t ts2 = read_utimer();
        {
            uint32_t o_dt = mat_dtype_at(md, 3u), o_st = mat_is_striped(md, 3u), o_had = had_at(hp, 1u);
            if (gemma4_hmx_mat_eligible(o_dt, o_had, hs, q_dim, batch)) {
                hmx_prepare_act_f32(attn_b, batch, q_dim);
            }
            gemma4_prefill_mat(o_dt, o_st, o_had, slab + L->o_qs_off, slab + L->o_hi_off, (const uint16_t *)(slab + L->o_sc_off), attn_b, hs, q_dim, batch, o_b, hmx_counts);
        }
        dispatch_norm_fuse_b_ex(
            h_b, o_b, (const float *)(slab + L->post_attn_norm_off),
            (const float *)(slab + L->pre_ffn_norm_off), norm_b,
            eps, 1.0f, batch, hs, 0u, 0u
        );
        uint64_t ts3 = read_utimer();
        acc_o += ts3 - ts2;

        // 4. Batched MLP: fused HMX gate/up -> f32/qf32 GeGLU -> VTCM FP16 down_act -> down
        //    (zero DDR f32 round trip for gate, up, or GeGLU; falls back cleanly to HVX from intact norm_b).
        uint32_t gate_dt = mat_dtype_at(md, 4u), gate_st = mat_is_striped(md, 4u);
        uint32_t up_dt   = mat_dtype_at(md, 5u), up_st   = mat_is_striped(md, 5u);
        uint32_t down_dt = mat_dtype_at(md, 6u), down_st = mat_is_striped(md, 6u);
        uint32_t gu_had  = had_at(hp, 2u);
        uint32_t dn_had  = had_at(hp, 3u);

        int mlp_fused_ok = 0;
        if (gemma4_hmx_mat_eligible(gate_dt, gu_had, inter, hs, batch)
            && gemma4_hmx_mat_eligible(up_dt, gu_had, inter, hs, batch)
            && gemma4_hmx_mat_eligible(down_dt, dn_had, hs, inter, batch)) {
            if (dispatch_q4_hmx_fused_mlp_b(
                    norm_b,
                    slab + L->gate_qs_off, (const uint16_t *)(slab + L->gate_sc_off), gate_st,
                    slab + L->up_qs_off,   (const uint16_t *)(slab + L->up_sc_off),   up_st,
                    slab + L->down_qs_off, (const uint16_t *)(slab + L->down_sc_off), down_st,
                    hs, inter, batch, mlp_o_b,
                    &acc_gu, &acc_geglu, &acc_down)) {
                hmx_counts[0] += 3u;
                mlp_fused_ok = 1;
            } else if (!hmx_is_ready()) {
                hmx_release_op_lock();
                hmx_counts[1]++;
            }
        }
        if (!mlp_fused_ok) {
            uint64_t tf3 = read_utimer();
            if (gemma4_hmx_mat_eligible(gate_dt, gu_had, inter, hs, batch)
                || gemma4_hmx_mat_eligible(up_dt, gu_had, inter, hs, batch)) {
                hmx_prepare_act_f32(norm_b, batch, hs);
            }
            gemma4_prefill_mat(gate_dt, gate_st, gu_had, slab + L->gate_qs_off, slab + L->gate_hi_off, (const uint16_t *)(slab + L->gate_sc_off), norm_b, inter, hs, batch, mlp_gate_b, hmx_counts);
            gemma4_prefill_mat(up_dt,   up_st,   gu_had, slab + L->up_qs_off,   slab + L->up_hi_off,   (const uint16_t *)(slab + L->up_sc_off),   norm_b, inter, hs, batch, mlp_up_b,   hmx_counts);
            uint64_t tf4 = read_utimer();
            acc_gu += tf4 - tf3;

            dispatch_geglu_f32_b(mlp_gate_b, mlp_up_b, batch, inter);
            uint64_t tf5 = read_utimer();
            acc_geglu += tf5 - tf4;

            if (gemma4_hmx_mat_eligible(down_dt, dn_had, hs, inter, batch)) {
                hmx_prepare_act_f32(mlp_gate_b, batch, inter);
            }
            gemma4_prefill_mat(down_dt, down_st, dn_had, slab + L->down_qs_off, slab + L->down_hi_off, (const uint16_t *)(slab + L->down_sc_off), mlp_gate_b, hs, inter, batch, mlp_o_b, hmx_counts);
            acc_down += read_utimer() - tf5;
        }

        // 5 & 6. Batched PLE + Layer Scalar + next-layer pre_norm -> f32 norm_b
        const float *next_in_nw = (li + 1u < sd->num_layers)
            ? (const float *)(slab + sd->layers[li + 1u].in_norm_off)
            : NULL;
        uint64_t ts_pfn = read_utimer();
        if (ple_dim > 0u) {
            uint32_t pg_dt = mat_dtype_at(md, 7u), pg_st = mat_is_striped(md, 7u), pg_had = had_at(hp, 4u);
            uint32_t pp_dt = mat_dtype_at(md, 8u), pp_st = mat_is_striped(md, 8u), pp_had = had_at(hp, 5u);
            dispatch_norm_fuse_b_ex(
                h_b, mlp_o_b, (const float *)(slab + L->post_ffn_norm_off),
                NULL, NULL, eps, 1.0f, batch, hs, 0u, 0u
            );
            uint64_t ts6 = read_utimer();
            acc_down += ts6 - ts_pfn;

            const float *ple_l = ple_slab + (size_t)li * batch * ple_dim;
            int ple_fused_ok = 0;
            if (gemma4_hmx_mat_eligible(pg_dt, pg_had, ple_dim, hs, batch)
                && gemma4_hmx_mat_eligible(pp_dt, pp_had, hs, ple_dim, batch)) {
                if (dispatch_q4_hmx_fused_ple_b(
                        h_b, ple_l,
                        slab + L->ple_gate_qs_off, (const uint16_t *)(slab + L->ple_gate_sc_off), pg_st,
                        slab + L->ple_proj_qs_off, (const uint16_t *)(slab + L->ple_proj_sc_off), pp_st,
                        hs, ple_dim, batch, ple_proj_b)) {
                    hmx_counts[0] += 2u;
                    ple_fused_ok = 1;
                } else if (!hmx_is_ready()) {
                    hmx_release_op_lock();
                    hmx_counts[1]++;
                }
            }
            if (!ple_fused_ok) {
                if (gemma4_hmx_mat_eligible(pg_dt, pg_had, ple_dim, hs, batch)) {
                    hmx_prepare_act_f32(h_b, batch, hs);
                }
                gemma4_prefill_mat(pg_dt, pg_st, pg_had, slab + L->ple_gate_qs_off, slab + L->ple_gate_hi_off, (const uint16_t *)(slab + L->ple_gate_sc_off), h_b, ple_dim, hs, batch, ple_gate_b, hmx_counts);
                dispatch_geglu_f32_b(ple_gate_b, ple_l, batch, ple_dim);
                if (gemma4_hmx_mat_eligible(pp_dt, pp_had, hs, ple_dim, batch)) {
                    hmx_prepare_act_f32(ple_gate_b, batch, ple_dim);
                }
                gemma4_prefill_mat(pp_dt, pp_st, pp_had, slab + L->ple_proj_qs_off, slab + L->ple_proj_hi_off, (const uint16_t *)(slab + L->ple_proj_sc_off), ple_gate_b, hs, ple_dim, batch, ple_proj_b, hmx_counts);
            }
            dispatch_norm_fuse_b_ex(
                h_b, ple_proj_b, (const float *)(slab + L->post_ple_norm_off),
                next_in_nw, next_in_nw ? norm_b : NULL, eps, L->layer_scalar, batch, hs, 0u, 0u
            );
            uint64_t ts7 = read_utimer();
            acc_ple += ts7 - ts6;
        } else {
            dispatch_norm_fuse_b_ex(
                h_b, mlp_o_b, (const float *)(slab + L->post_ffn_norm_off),
                next_in_nw, next_in_nw ? norm_b : NULL, eps, L->layer_scalar, batch, hs, 0u, 0u
            );
            uint64_t ts6 = read_utimer();
            acc_down += ts6 - ts_pfn;
        }
    }

    sub_ticks[0] += acc_qkv;
    sub_ticks[1] += acc_attn;
    sub_ticks[2] += acc_o;
    sub_ticks[3] += acc_gu;
    sub_ticks[4] += acc_geglu;
    sub_ticks[5] += acc_down;
    sub_ticks[6] += acc_ple;
    return 0;
}

static int op_run_gemma4_slab_prefill(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 4 || n_out < 3) return -1;
    const slab_desc_t *sd = (const slab_desc_t *)pra[1].buf.pv;
    if (gemma4_slab_check_striped(sd) != 0) return -2;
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
    uint32_t batch = pra[3].buf.nLen / (hs * (uint32_t)sizeof(float));
    if (batch == 0u || batch > HMX_MAX_BATCH) return -2;

    const float *cos_s_b = aux;
    const float *sin_s_b = cos_s_b + (size_t)batch * 128u;
    const float *cos_f_b = sin_s_b + (size_t)batch * 128u;
    const float *sin_f_b = cos_f_b + (size_t)batch * 256u;
    const float *ple_slab = sin_f_b + (size_t)batch * 256u;
    float *h_b = (float *)(g_prefill_l2 + 0u);
    uint64_t sub_ticks[7] = {0};
    uint64_t hmx_counts[2] = {0, 0};
    uint64_t attn_sub[4] = {0, 0, 0, 0};

    __builtin_memcpy(h_b, h_in, (size_t)batch * hs * sizeof(float));

    int locked = 0;
    locked = hvx_enter();
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    int rc;
    if (batch > MAX_PREFILL_B || (batch >= HMX_PREFILL_MIN_B && hmx_is_ready())) {
        rc = run_gemma4_slab_batch_hmx_body(
            slab, sd, sd->pos, batch, cos_s_b, sin_s_b, cos_f_b, sin_f_b, ple_slab, kv_buf, sub_ticks, hmx_counts, attn_sub
        );
    } else {
        rc = run_gemma4_slab_batch_body(
            slab, sd, sd->pos, batch, cos_s_b, sin_s_b, cos_f_b, sin_f_b, ple_slab, kv_buf, sub_ticks
        );
    }
    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    hvx_leave(locked);
    if (rc != 0) return rc;

    __builtin_memcpy(h_out, h_b, (size_t)batch * hs * sizeof(float));
    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = sd->num_layers;
    stats[3] = batch;
    if (pra[n_in + 2].buf.nLen >= 11u * sizeof(uint64_t)) {
        for (uint32_t k = 0u; k < 7u; k++) stats[4u + k] = sub_ticks[k];
    }
    if (pra[n_in + 2].buf.nLen >= 13u * sizeof(uint64_t)) {
        stats[11] = hmx_counts[0];
        stats[12] = hmx_counts[1];
    }
    if (pra[n_in + 2].buf.nLen >= 17u * sizeof(uint64_t)) {
        for (uint32_t k = 0u; k < 4u; k++) stats[13u + k] = attn_sub[k];
    }
    return 0;
}

// ============================================================================
// Method 29: Single-call whole-model dense decode/verify step (B=1..4)
// Executes optional Gemma4 PLE projection + norm, all slabs, final RMSNorm,
// and Q4_G32 lm_head top-2 under a single qurt_hvx_lock(1) by invoking the
// existing slab/GEMV/GEMM op bodies directly.
// ============================================================================
#define DENSE_ARCH_GEMMA4 0u
#define DENSE_ARCH_QWEN35 1u
#define DENSE_PLE_MAX_FLOATS 65536u
#define DENSE_NORM_MAX_HS    4096u
#define DENSE_STEP_FLAG_LM_HEAD_STRIPED 1u
#define DENSE_STEP_FLAG_PLE_MP_STRIPED  2u

typedef struct {
    uint32_t arch;              // 0 = Gemma4, 1 = Qwen35
    uint32_t batch;             // 1..4
    uint32_t pos0;              // starting token position
    uint32_t num_slabs;         // number of slabs in slab_descs_dsp_va
    uint32_t hidden_size;       // hs
    uint32_t vocab_size;        // lm_head rows
    uint32_t num_layers;        // total model layers (for Gemma4 PLE)
    uint32_t ple_dim;           // Gemma4 ple_dim (0 if none)
    float    rms_norm_eps;      // eps
    float    mp_scale;          // Gemma4 hs^-0.5
    float    inv_sqrt2;         // Gemma4 1/sqrt(2)
    uint32_t slab_descs_dsp_va; // static rpcmem VA of slab_desc_t[num_slabs] or qwen35_slab_desc_t[num_slabs]
    uint32_t kv_state_dsp_va;   // kv_dsp_va (Gemma4) or state_dsp_va (Qwen35)
    uint32_t snap_dsp_va;       // Qwen35 snap_dsp_va (0 for Gemma4 or B==1)
    uint32_t snap_step_stride;  // Qwen35 snap_step_stride
    uint32_t final_norm_dsp_va; // static rpcmem VA of float[hs]
    uint32_t ple_norm_dsp_va;   // static rpcmem VA of float[ple_dim] (0 if none)
    uint32_t ple_mp_dsp_va;     // static rpcmem VA of ple_model_proj weights (0 if none)
    uint32_t ple_mp_is_q3;      // 0=Q4, 1=Q3
    uint32_t ple_mp_hi_off;
    uint32_t ple_mp_sc_off;
    uint32_t lm_head_dsp_va;    // static rpcmem VA of lm_head weights (Q4_G32)
    uint32_t lm_head_sc_off;
    uint32_t flags;             // bit 0 = lm_head striped, bit 1 = ple_model_proj striped
} dense_step_desc_t;
_Static_assert(sizeof(dense_step_desc_t) == 96u, "dense_step_desc_t ABI size mismatch");

static float g_dense_ple_all[DENSE_PLE_MAX_FLOATS] __attribute__((aligned(128)));
static float g_dense_norm_tmp[AEGON_TOP2_MAX_B * DENSE_NORM_MAX_HS] __attribute__((aligned(128)));

// Sequential IEEE-754 f32 RMSNorm (no FMA contraction) matching host rmsnorm_exact bit-for-bit.
static void dsp_rmsnorm_exact(const float *x, const float *w, float eps, uint32_t n, float *out) {
#ifdef __clang__
#pragma clang fp contract(off)
#endif
    float ss = 0.0f;
    for (uint32_t i = 0u; i < n; i++) {
        float v = x[i];
        ss = ss + (v * v);
    }
    float inv = 1.0f / dsp_sqrtf(ss / (float)n + eps);
    for (uint32_t i = 0u; i < n; i++) {
        out[i] = (x[i] * inv) * w[i];
    }
}

static void dsp_ple_combine_exact(
    const float *ple_raw, const float *ple_tok, const float *ple_norm_w,
    float mp_scale, float inv_sqrt2, float eps,
    uint32_t batch, uint32_t num_layers, uint32_t ple_dim,
    float *ple_out_lbt
) {
#ifdef __clang__
#pragma clang fp contract(off)
#endif
    uint32_t ple_total = num_layers * ple_dim;
    float tmp_scaled[512];
    float tmp_norm[512];
    for (uint32_t t = 0u; t < batch; t++) {
        uint32_t base = t * ple_total;
        for (uint32_t l = 0u; l < num_layers; l++) {
            const float *src = ple_raw + base + l * ple_dim;
            const float *tok = ple_tok + base + l * ple_dim;
            for (uint32_t i = 0u; i < ple_dim; i++) {
                tmp_scaled[i] = src[i] * mp_scale;
            }
            dsp_rmsnorm_exact(tmp_scaled, ple_norm_w, eps, ple_dim, tmp_norm);
            float *dst = ple_out_lbt + ((size_t)l * batch + t) * ple_dim;
            for (uint32_t i = 0u; i < ple_dim; i++) {
                dst[i] = (tmp_norm[i] + tok[i]) * inv_sqrt2;
            }
        }
    }
}

// in[0]: dense_step_desc_t (96B)
// in[1]: aux (Gemma4: cos/sin + ple_tok[B*num_layers*ple_dim]; Qwen3.5: cos/sin[B*128])
// in[2]: h_in[B * hs]
// out[0]: norm_out[B * hs] (post-final-RMSNorm hidden states for MTP & softcap fallback)
// out[1]: top2_out[B] (aegon_top2_t[B])
// out[2]: stats[16] { cycles, total_ticks, ple_ticks, lm_ticks, sub_ticks[7], slabs_ticks, ... }
static int op_run_dense_step(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 3 || n_out < 3) return -1;
    if (pra[0].buf.nLen < sizeof(dense_step_desc_t)) return -2;
    const dense_step_desc_t *D = (const dense_step_desc_t *)pra[0].buf.pv;
    uint32_t batch = D->batch;
    uint32_t hs = D->hidden_size;
    uint32_t vocab = D->vocab_size;
    if (batch == 0u || batch > AEGON_TOP2_MAX_B || hs == 0u || hs > DENSE_NORM_MAX_HS || (hs & 255u) != 0u) return -2;
    if (vocab == 0u || D->num_slabs == 0u || D->slab_descs_dsp_va == 0u || D->kv_state_dsp_va == 0u
        || D->final_norm_dsp_va == 0u || D->lm_head_dsp_va == 0u) return -2;
    if ((D->flags & ~(DENSE_STEP_FLAG_LM_HEAD_STRIPED | DENSE_STEP_FLAG_PLE_MP_STRIPED)) != 0u) return -2;
    uint32_t lm_st = (D->flags & DENSE_STEP_FLAG_LM_HEAD_STRIPED) ? 1u : 0u;
    uint32_t pm_st = (D->flags & DENSE_STEP_FLAG_PLE_MP_STRIPED) ? 1u : 0u;
    if ((lm_st || pm_st) && !striped_vtcm_ready()) return -2;
    if (pra[2].buf.nLen < (size_t)batch * hs * sizeof(float)) return -2;
    if (pra[n_in].buf.nLen < (size_t)batch * hs * sizeof(float)) return -2;
    if (pra[n_in + 1].buf.nLen < (size_t)batch * sizeof(aegon_top2_t)) return -2;
    if (pra[n_in + 2].buf.nLen < 12u * sizeof(uint64_t)) return -2;

    if (D->arch == DENSE_ARCH_GEMMA4) {
        const slab_desc_t *slabs_chk = (const slab_desc_t *)(uintptr_t)D->slab_descs_dsp_va;
        for (uint32_t si = 0u; si < D->num_slabs; si++) {
            if (gemma4_slab_check_striped(&slabs_chk[si]) != 0) return -2;
        }
    } else if (D->arch == DENSE_ARCH_QWEN35) {
        const qwen35_slab_desc_t *slabs_chk = (const qwen35_slab_desc_t *)(uintptr_t)D->slab_descs_dsp_va;
        uint32_t any_dn = 0u;
        for (uint32_t si = 0u; si < D->num_slabs; si++) {
            if (qwen35_slab_check_striped(&slabs_chk[si]) != 0) return -2;
            for (uint32_t li = 0u; li < slabs_chk[si].num_layers; li++) {
                if (slabs_chk[si].layers[li].is_full_attn == QWEN35_LAYER_DELTANET) any_dn = 1u;
            }
        }
        if (D->snap_dsp_va != 0u && batch >= 2u && any_dn && batch > 4u) return -2;
    } else {
        return -2;
    }

    const float *aux = (const float *)pra[1].buf.pv;
    const float *h_in = (const float *)pra[2].buf.pv;
    float *norm_out = (float *)pra[n_in].buf.pv;
    aegon_top2_t *top2_out = (aegon_top2_t *)pra[n_in + 1].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 2].buf.pv;
    uint8_t *kv_state_buf = (uint8_t *)(uintptr_t)D->kv_state_dsp_va;
    const float *final_norm_w = (const float *)(uintptr_t)D->final_norm_dsp_va;
    const uint8_t *lm_base = (const uint8_t *)(uintptr_t)D->lm_head_dsp_va;

    uint64_t sub_ticks[7] = {0};
    uint64_t ple_ticks = 0u;
    uint64_t slabs_ticks = 0u;
    uint64_t lm_ticks = 0u;
    int rc = 0;

    int locked = 0;
    locked = hvx_enter();
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();

    if (D->arch == DENSE_ARCH_GEMMA4) {
        const slab_desc_t *slabs = (const slab_desc_t *)(uintptr_t)D->slab_descs_dsp_va;
        uint32_t ple_dim = D->ple_dim;
        uint32_t ple_total = D->num_layers * ple_dim;
        const float *cos_s = aux;
        const float *sin_s = cos_s + (size_t)batch * 128u;
        const float *cos_f = sin_s + (size_t)batch * 128u;
        const float *sin_f = cos_f + (size_t)batch * 256u;
        const float *ple_tok = sin_f + (size_t)batch * 256u;

        // 1. Optional PLE model projection + norm + combine (into [layer][batch][ple_dim])
        if (ple_dim > 0u) {
            if (ple_dim > 512u || (size_t)batch * ple_total > DENSE_PLE_MAX_FLOATS
                || D->ple_mp_dsp_va == 0u || D->ple_norm_dsp_va == 0u) {
                rc = -2;
                goto done;
            }
            uint64_t tp0 = read_utimer();
            __builtin_memcpy(g_dense_norm_tmp, h_in, (size_t)batch * hs * sizeof(float));
            const uint8_t *pm_base = (const uint8_t *)(uintptr_t)D->ple_mp_dsp_va;
            float *ple_raw = (float *)(g_prefill_l2 + 0u);
            if (pm_st) {
                if (D->ple_mp_is_q3) {
                    dispatch_q3_stripe_quant_xb(g_dense_norm_tmp, batch, hs, 0u);
                    dispatch_q3_stripe_gemm_b(pm_base, pm_base + D->ple_mp_hi_off, (const uint16_t *)(pm_base + D->ple_mp_sc_off), ple_total, hs, batch, ple_raw);
                } else {
                    dispatch_q4_stripe_quant_xb(g_dense_norm_tmp, batch, hs);
                    dispatch_q4_stripe_gemm_b(pm_base, (const uint16_t *)(pm_base + D->ple_mp_sc_off), ple_total, hs, batch, ple_raw);
                }
            } else if (batch == 1u) {
                if (D->ple_mp_is_q3) {
                    dispatch_quant_q3_act(g_dense_norm_tmp, hs);
                    dispatch_q3_gemv_maybe_udma(pm_base, pm_base + D->ple_mp_hi_off, (const uint16_t *)(pm_base + D->ple_mp_sc_off), ple_total, hs, ple_raw);
                } else {
                    dispatch_quant_act(g_dense_norm_tmp, hs);
                    dispatch_q4_gemv_maybe_udma(pm_base, (const uint16_t *)(pm_base + D->ple_mp_sc_off), ple_total, hs, 0u, ple_raw);
                }
            } else {
                if (D->ple_mp_is_q3) {
                    dispatch_quant_q3_xb(g_dense_norm_tmp, batch, hs);
                    dispatch_q3_gemm_b(pm_base, pm_base + D->ple_mp_hi_off, (const uint16_t *)(pm_base + D->ple_mp_sc_off), ple_total, hs, batch, ple_raw);
                } else {
                    dispatch_quant_xb(g_dense_norm_tmp, batch, hs);
                    dispatch_q4_gemm_b(pm_base, (const uint16_t *)(pm_base + D->ple_mp_sc_off), ple_total, hs, batch, ple_raw);
                }
            }
            dsp_ple_combine_exact(
                ple_raw, ple_tok, (const float *)(uintptr_t)D->ple_norm_dsp_va,
                D->mp_scale, D->inv_sqrt2, D->rms_norm_eps,
                batch, D->num_layers, ple_dim, g_dense_ple_all
            );
            ple_ticks = read_utimer() - tp0;
        }

        // 2. All slabs in place (zero inter-slab h copies!)
        uint64_t ts0 = read_utimer();
        uint32_t layer_cursor = 0u;
        if (batch == 1u) {
            float *h = (float *)(g_l2_scratch + 0u);
            __builtin_memcpy(h, h_in, (size_t)hs * sizeof(float));
            for (uint32_t si = 0u; si < D->num_slabs; si++) {
                const slab_desc_t *sd = &slabs[si];
                const uint8_t *slab = (const uint8_t *)(uintptr_t)sd->slab_dsp_va;
                const float *ple_slab = g_dense_ple_all + (size_t)layer_cursor * ple_dim;
                run_gemma4_slab_b1_body(
                    slab, sd, D->pos0, cos_s, sin_s, cos_f, sin_f, ple_slab, kv_state_buf, sub_ticks
                );
                layer_cursor += sd->num_layers;
            }
            slabs_ticks = read_utimer() - ts0;
            // 3. Final RMSNorm + Q4 lm_head top-2
            uint64_t tl0 = read_utimer();
            dsp_rmsnorm_exact(h, final_norm_w, D->rms_norm_eps, hs, g_dense_norm_tmp);
            __builtin_memcpy(norm_out, g_dense_norm_tmp, (size_t)hs * sizeof(float));
            if (lm_st) {
                dispatch_q4_stripe_quant_xb(g_dense_norm_tmp, 1u, hs);
                dispatch_q4_stripe_gemm_b_top2(lm_base, (const uint16_t *)(lm_base + D->lm_head_sc_off), vocab, hs, 1u, &top2_out[0]);
            } else {
                dispatch_quant_act(g_dense_norm_tmp, hs);
                dispatch_q4_gemv_top2_maybe_udma(lm_base, (const uint16_t *)(lm_base + D->lm_head_sc_off), vocab, hs, &top2_out[0]);
            }
            lm_ticks = read_utimer() - tl0;
        } else {
            float *h_b = (float *)(g_prefill_l2 + 0u);
            __builtin_memcpy(h_b, h_in, (size_t)batch * hs * sizeof(float));
            for (uint32_t si = 0u; si < D->num_slabs; si++) {
                const slab_desc_t *sd = &slabs[si];
                const uint8_t *slab = (const uint8_t *)(uintptr_t)sd->slab_dsp_va;
                const float *ple_slab = g_dense_ple_all + (size_t)layer_cursor * batch * ple_dim;
                rc = run_gemma4_slab_batch_body(
                    slab, sd, D->pos0, batch, cos_s, sin_s, cos_f, sin_f, ple_slab, kv_state_buf, sub_ticks
                );
                if (rc != 0) goto done;
                layer_cursor += sd->num_layers;
            }
            slabs_ticks = read_utimer() - ts0;
            uint64_t tl0 = read_utimer();
            for (uint32_t t = 0u; t < batch; t++) {
                dsp_rmsnorm_exact(h_b + (size_t)t * hs, final_norm_w, D->rms_norm_eps, hs, g_dense_norm_tmp + (size_t)t * hs);
            }
            __builtin_memcpy(norm_out, g_dense_norm_tmp, (size_t)batch * hs * sizeof(float));
            if (lm_st) {
                dispatch_q4_stripe_quant_xb(g_dense_norm_tmp, batch, hs);
                dispatch_q4_stripe_gemm_b_top2(lm_base, (const uint16_t *)(lm_base + D->lm_head_sc_off), vocab, hs, batch, top2_out);
            } else {
                dispatch_quant_xb(g_dense_norm_tmp, batch, hs);
                dispatch_q4_gemm_b_top2(lm_base, (const uint16_t *)(lm_base + D->lm_head_sc_off), vocab, hs, batch, top2_out);
            }
            lm_ticks = read_utimer() - tl0;
        }
    } else if (D->arch == DENSE_ARCH_QWEN35) {
        const qwen35_slab_desc_t *slabs = (const qwen35_slab_desc_t *)(uintptr_t)D->slab_descs_dsp_va;
        uint64_t ts0 = read_utimer();
        if (batch == 1u) {
            float *h = (float *)(g_l2_scratch + 0u);
            __builtin_memcpy(h, h_in, (size_t)hs * sizeof(float));
            for (uint32_t si = 0u; si < D->num_slabs; si++) {
                const qwen35_slab_desc_t *sd = &slabs[si];
                const uint8_t *slab = (const uint8_t *)(uintptr_t)sd->slab_dsp_va;
                run_qwen35_slab_b1_body(slab, sd, D->pos0, aux, kv_state_buf, sub_ticks);
            }
            slabs_ticks = read_utimer() - ts0;
            uint64_t tl0 = read_utimer();
            dsp_rmsnorm_exact(h, final_norm_w, D->rms_norm_eps, hs, g_dense_norm_tmp);
            __builtin_memcpy(norm_out, g_dense_norm_tmp, (size_t)hs * sizeof(float));
            if (lm_st) {
                dispatch_q4_stripe_quant_xb(g_dense_norm_tmp, 1u, hs);
                dispatch_q4_stripe_gemm_b_top2(lm_base, (const uint16_t *)(lm_base + D->lm_head_sc_off), vocab, hs, 1u, &top2_out[0]);
            } else {
                dispatch_quant_act(g_dense_norm_tmp, hs);
                dispatch_q4_gemv_top2_maybe_udma(lm_base, (const uint16_t *)(lm_base + D->lm_head_sc_off), vocab, hs, &top2_out[0]);
            }
            lm_ticks = read_utimer() - tl0;
        } else {
            uint8_t *snap_buf = (D->snap_dsp_va != 0u && batch >= 2u) ? (uint8_t *)(uintptr_t)D->snap_dsp_va : NULL;
            uint32_t snap_stride_f32 = D->snap_step_stride >> 2;
            float *h_b = (float *)(g_prefill_l2 + 0u);
            __builtin_memcpy(h_b, h_in, (size_t)batch * hs * sizeof(float));
            for (uint32_t si = 0u; si < D->num_slabs; si++) {
                const qwen35_slab_desc_t *sd = &slabs[si];
                const uint8_t *slab = (const uint8_t *)(uintptr_t)sd->slab_dsp_va;
                rc = run_qwen35_slab_batch_body(
                    slab, sd, D->pos0, batch, aux, kv_state_buf, snap_buf, snap_stride_f32, sub_ticks
                );
                if (rc != 0) goto done;
            }
            slabs_ticks = read_utimer() - ts0;
            uint64_t tl0 = read_utimer();
            for (uint32_t t = 0u; t < batch; t++) {
                dsp_rmsnorm_exact(h_b + (size_t)t * hs, final_norm_w, D->rms_norm_eps, hs, g_dense_norm_tmp + (size_t)t * hs);
            }
            __builtin_memcpy(norm_out, g_dense_norm_tmp, (size_t)batch * hs * sizeof(float));
            if (lm_st) {
                dispatch_q4_stripe_quant_xb(g_dense_norm_tmp, batch, hs);
                dispatch_q4_stripe_gemm_b_top2(lm_base, (const uint16_t *)(lm_base + D->lm_head_sc_off), vocab, hs, batch, top2_out);
            } else {
                dispatch_quant_xb(g_dense_norm_tmp, batch, hs);
                dispatch_q4_gemm_b_top2(lm_base, (const uint16_t *)(lm_base + D->lm_head_sc_off), vocab, hs, batch, top2_out);
            }
            lm_ticks = read_utimer() - tl0;
        }
    } else {
        rc = -2;
    }

done:
    {
        uint64_t t1 = read_utimer();
        uint64_t c1 = read_upcycle();
        hvx_leave(locked);
        if (rc != 0) return rc;
        stats[0] = c1 - c0;
        stats[1] = t1 - t0;
        stats[2] = ple_ticks;
        stats[3] = lm_ticks;
        for (uint32_t k = 0u; k < 7u; k++) stats[4u + k] = sub_ticks[k];
        stats[11] = slabs_ticks;
    }
    return 0;
}

static inline void dispatch_quant_q8(const float *x, uint32_t cols) {
    g_ctx.job_kind = JOB_KIND_QUANT_Q8;
    g_ctx.quant_job.src0     = x;
    g_ctx.quant_job.src1     = NULL;
    g_ctx.quant_job.cols     = cols;
    g_ctx.quant_job.batch    = 1u;
    g_ctx.quant_job.had_log2 = 0u;
    g_ctx.quant_job.qmask    = 0u;
    dispatch_current_job();
}

// Fused 4-thread GLU + linear Q8 quantization: glu_mode 1 = SiLU(gate)*up, 2 = GeLU(gate)*up.
static inline void dispatch_glu_quant_q8(const float *gate, const float *up, uint32_t cols, uint32_t glu_mode) {
    g_ctx.job_kind = JOB_KIND_QUANT_Q8;
    g_ctx.quant_job.src0     = gate;
    g_ctx.quant_job.src1     = up;
    g_ctx.quant_job.cols     = cols;
    g_ctx.quant_job.batch    = 1u;
    g_ctx.quant_job.had_log2 = 0u;
    g_ctx.quant_job.qmask    = glu_mode;
    dispatch_current_job();
}

static inline void dispatch_q8_gemv_maybe_udma(
    const uint8_t *qs, const uint16_t *sc, uint32_t rows, uint32_t cols, float *out
) {
    uint32_t use_udma = (udma_runtime_ready() && g_ctx.vtcm_bytes >= UDMA_VTCM_MIN_BYTES) ? 1u : 0u;
    g_ctx.job_kind             = use_udma ? JOB_KIND_Q8_GEMV_UDMA : JOB_KIND_Q8_GEMV;
    g_ctx.q8_job.qs_all        = qs;
    g_ctx.q8_job.sc_all        = sc;
    g_ctx.q8_job.rows          = rows;
    g_ctx.q8_job.cols          = cols;
    g_ctx.q8_job.out           = out;
    g_ctx.q8_job.udma_mode     = use_udma ? g_udma_default_mode : 0u;
    g_ctx.q8_job.udma_tile_cap = 0u;
    g_ctx.q8_job.udma_status   = 0u;
    g_ctx.q8_job.udma_flags    = 0u;
    dispatch_current_job();
}

static inline void dispatch_q8_cluster256_maybe_udma(
    const uint8_t *qs, const uint16_t *sc, const uint32_t *cluster_ids,
    uint32_t n_clusters, uint32_t rows_per_cluster, uint32_t total_clusters, float *out
) {
    uint32_t use_udma = (udma_runtime_ready() && g_ctx.vtcm_bytes >= UDMA_VTCM_MIN_BYTES) ? 1u : 0u;
    g_ctx.job_kind                        = use_udma ? JOB_KIND_Q8_CLUSTER256_UDMA : JOB_KIND_Q8_CLUSTER256;
    g_ctx.q8_cluster_job.qs_all           = qs;
    g_ctx.q8_cluster_job.sc_all           = sc;
    g_ctx.q8_cluster_job.cluster_ids      = cluster_ids;
    g_ctx.q8_cluster_job.n_clusters       = n_clusters;
    g_ctx.q8_cluster_job.rows_per_cluster = rows_per_cluster;
    g_ctx.q8_cluster_job.total_clusters   = total_clusters;
    g_ctx.q8_cluster_job.out              = out;
    g_ctx.q8_cluster_job.udma_mode        = use_udma ? g_udma_default_mode : 0u;
    g_ctx.q8_cluster_job.udma_status      = 0u;
    g_ctx.q8_cluster_job.udma_flags       = 0u;
    dispatch_current_job();
}

static inline void hvx_add_inplace_f32(float * __restrict dst, const float * __restrict src, uint32_t n) {
    uint32_t nv = n >> 5;
    HVX_Vector *dv = (HVX_Vector *)dst;
    const HVX_Vector *sv = (const HVX_Vector *)src;
    for (uint32_t i = 0u; i < nv; i++) {
        dv[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(dv[i], sv[i]));
    }
}

static inline void hvx_scale_inplace_f32(float * __restrict dst, float scalar, uint32_t n) {
    uint32_t nv = n >> 5;
    HVX_Vector *dv = (HVX_Vector *)dst;
    HVX_Vector vs = hvx_splat_f32(scalar);
    for (uint32_t i = 0u; i < nv; i++) {
        dv[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(dv[i], vs));
    }
}

// Unified MTP GEMV dispatcher supporting Q4_G32 and Q8_G32 drafter trunks.
static inline void mtp_dispatch_gemv(
    uint32_t mat_dtype, const uint8_t *qs, const uint16_t *sc, uint32_t rows, uint32_t cols, float *out
) {
    if (mat_dtype == MAT_DTYPE_Q8_G32) {
        dispatch_q8_gemv_maybe_udma(qs, sc, rows, cols, out);
    } else {
        dispatch_q4_gemv_maybe_udma(qs, sc, rows, cols, 0u, out);
    }
}

// Layout-flagged prefix shortlist GEMV for target Q4_G32 lm_head.
static inline void mtp_dispatch_target_lm_head(
    const uint8_t *qs, const uint16_t *sc, uint32_t rows, uint32_t cols, uint32_t layout, float *out
) {
    if (layout == MTP_Q4_LAYOUT_STRIPED) {
        dispatch_q4_stripe_gemm_b(qs, sc, rows, cols, 1u, out);
    } else {
        dispatch_q4_gemv_maybe_udma(qs, sc, rows, cols, 0u, out);
    }
}

static inline void mtp_dispatch_gemm_b(
    uint32_t mat_dtype, const uint8_t *qs, const uint16_t *sc,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out
) {
    (void)mat_dtype;
    dispatch_q4_gemm_b(qs, sc, rows, cols, batch, out);
}

// Append n_commit (tok, hidden) pairs into MTP's own Vhf KV cache starting at *io_kv_len.
// Q4 batches up to MAX_PREFILL_B (32) pairs via dispatch_q4_gemm_b; Q8 runs B=1 (~0.22 ms/pair).
__attribute__((noinline))
static int mtp_qwen35_commit_pairs(
    const mtp_qwen35_desc_t *D,
    const uint32_t *commit_tokens,
    const float *commit_hiddens,
    const float *rope_cs,
    uint32_t *io_kv_len
) {
    uint32_t n_commit = D->n_commit;
    if (n_commit == 0u) return 0;

    uint32_t hs     = D->hidden_size;
    uint32_t n_kv   = D->num_kv_heads;
    uint32_t hd     = D->head_dim;
    uint32_t rot    = D->rotary_dim;
    uint32_t kv_dim = n_kv * hd;
    uint32_t kv_cap = D->kv_capacity;
    float    eps    = D->rms_norm_eps;
    uint32_t is_q8  = (D->mat_dtype == MAT_DTYPE_Q8_G32) ? 1u : 0u;

    const uint8_t  *slab  = (const uint8_t *)(uintptr_t)D->weight_slab_va;
    const uint8_t  *lm_qs = (const uint8_t *)(uintptr_t)D->lm_head_va;
    const uint16_t *lm_sc = (const uint16_t *)(lm_qs + D->lm_head_sc_off);
    uint16_t *kv_k_hf     = (uint16_t *)(uintptr_t)D->kv_buf_va;
    uint16_t *kv_v_hf     = (uint16_t *)((uint8_t *)(uintptr_t)D->kv_buf_va + D->kv_v_off);
    float *embed_tmp      = (float *)(g_l2_scratch +  0u * 1024u); // 16 KB
    float *norm_tmp       = (float *)(g_l2_scratch + 16u * 1024u); // 16 KB

    uint32_t kv_len = *io_kv_len;
    if (kv_len + n_commit > kv_cap) return -3;

    uint32_t off = 0u;
    while (off < n_commit) {
        uint32_t chunk = n_commit - off;
        if (is_q8) {
            chunk = 1u;
        } else {
            if (chunk > MAX_PREFILL_B) chunk = MAX_PREFILL_B;
            // Keep batched chunks even (split odd >1 into even + 1) so commit never invokes
            // q4_2row_2560_2x3_loop's 10 KB stack frame on the 16 KB FastRPC server thread.
            if (chunk > 1u && (chunk & 1u) != 0u) chunk -= 1u;
        }

        size_t p_off = 0u;
        #define ALLOC_C(n_f32) ({ float *_p = (float *)(g_prefill_l2 + p_off); p_off += (((size_t)(n_f32) * 4u) + 127u) & ~127u; _p; })
        float *concat_b = ALLOC_C(chunk * 2u * hs);
        float *x_b      = ALLOC_C(chunk * hs);
        float *k_b      = ALLOC_C(chunk * kv_dim);
        float *v_b      = ALLOC_C(chunk * kv_dim);
        #undef ALLOC_C
        if (p_off > sizeof(g_prefill_l2)) return -3;

        const float *pre_fc_e = (const float *)(slab + D->pre_fc_norm_e_off);
        const float *pre_fc_h = (const float *)(slab + D->pre_fc_norm_h_off);
        for (uint32_t t = 0u; t < chunk; t++) {
            uint32_t tok = commit_tokens[off + t];
            if (tok >= D->vocab_size) return -2;
            mtp_dequant_q4_target_row(lm_qs, lm_sc, tok, hs, D->lm_head_layout, 1.0f, embed_tmp);
            thread_handoff_sync();
            float *c_row = concat_b + (size_t)t * (2u * hs);
            dsp_rmsnorm(embed_tmp, pre_fc_e, hs, eps, c_row);
            dsp_rmsnorm(commit_hiddens + (size_t)(off + t) * hs, pre_fc_h, hs, eps, c_row + hs);
        }

        const float *input_ln = (const float *)(slab + D->input_ln_off);
        if (is_q8) {
            dispatch_quant_q8(concat_b, 2u * hs);
            mtp_dispatch_gemv(MAT_DTYPE_Q8_G32, slab + D->fc_qs_off, (const uint16_t *)(slab + D->fc_sc_off), hs, 2u * hs, x_b);
            dsp_rmsnorm(x_b, input_ln, hs, eps, norm_tmp);
            dispatch_quant_q8(norm_tmp, hs);
            mtp_dispatch_gemv(MAT_DTYPE_Q8_G32, slab + D->k_qs_off, (const uint16_t *)(slab + D->k_sc_off), kv_dim, hs, k_b);
            mtp_dispatch_gemv(MAT_DTYPE_Q8_G32, slab + D->v_qs_off, (const uint16_t *)(slab + D->v_sc_off), kv_dim, hs, v_b);
        } else if (chunk == 1u) {
            dispatch_quant_act(concat_b, 2u * hs);
            mtp_dispatch_gemv(D->mat_dtype, slab + D->fc_qs_off, (const uint16_t *)(slab + D->fc_sc_off), hs, 2u * hs, x_b);
            dispatch_norm_res_quant_ex(x_b, NULL, NULL, input_ln, NULL, eps, 1.0f, hs, QMASK_Q4, 0u);
            mtp_dispatch_gemv(D->mat_dtype, slab + D->k_qs_off, (const uint16_t *)(slab + D->k_sc_off), kv_dim, hs, k_b);
            mtp_dispatch_gemv(D->mat_dtype, slab + D->v_qs_off, (const uint16_t *)(slab + D->v_sc_off), kv_dim, hs, v_b);
        } else {
            dispatch_quant_xb(concat_b, chunk, 2u * hs);
            mtp_dispatch_gemm_b(D->mat_dtype, slab + D->fc_qs_off, (const uint16_t *)(slab + D->fc_sc_off), hs, 2u * hs, chunk, x_b);
            dispatch_norm_fuse_b_ex(x_b, NULL, NULL, input_ln, NULL, eps, 1.0f, chunk, hs, QMASK_Q4, 0u);
            mtp_dispatch_gemm_b(D->mat_dtype, slab + D->k_qs_off, (const uint16_t *)(slab + D->k_sc_off), kv_dim, hs, chunk, k_b);
            mtp_dispatch_gemm_b(D->mat_dtype, slab + D->v_qs_off, (const uint16_t *)(slab + D->v_sc_off), kv_dim, hs, chunk, v_b);
        }

        const float *k_nw = (const float *)(slab + D->k_norm_off);
        uint32_t kv_fmt = D->kv_format;
        for (uint32_t t = 0u; t < chunk; t++) {
            uint32_t slot = kv_len + t;
            const float *cos_t = rope_cs + (size_t)(off + t) * 128u;
            const float *sin_t = cos_t + 64u;
            for (uint32_t head = 0u; head < n_kv; head++) {
                float *kh = k_b + (size_t)t * kv_dim + (size_t)head * hd;
                float *vh = v_b + (size_t)t * kv_dim + (size_t)head * hd;
                dsp_rmsnorm(kh, k_nw, hd, eps, kh);
                hvx_rope_head(kh, rot, cos_t, sin_t);
                if ((rot & 63u) != 0u) thread_handoff_sync();
                if (kv_fmt == KV_FMT_Q8) {
                    size_t hs_idx = (size_t)head * kv_cap + slot;
                    kv_q8_store_kv_row(kv_k_hf, kv_v_hf, kh, vh, hs_idx, n_kv, kv_cap, hd);
                } else {
                    hvx_store_f32_as_vhf(kh, kv_k_hf + ((size_t)head * kv_cap + slot) * hd, hd);
                    hvx_store_f32_as_vhf(vh, kv_v_hf + ((size_t)head * kv_cap + slot) * hd, hd);
                }
            }
        }
        kv_len += chunk;
        off += chunk;
    }

    *io_kv_len = kv_len;
    return 0;
}

// Run k_max autoregressive MTP draft steps inside its own noinline frame so op_mtp_qwen35's
// caller frame stays tiny (~128 B) when invoking mtp_qwen35_commit_pairs -> dispatch_q4_gemm_b.
__attribute__((noinline))
static int mtp_qwen35_draft_steps(
    const mtp_qwen35_desc_t *D,
    const float *last_hidden,
    const float *rope_cs,
    const uint32_t *extra_ids,
    uint32_t kv_len,
    mtp_draft_out_t *out,
    uint64_t *out_layer_ticks,
    uint64_t *out_head_ticks,
    uint64_t *out_reduce_ticks
) {
    uint32_t hs      = D->hidden_size;
    uint32_t inter   = D->intermediate_size;
    uint32_t n_heads = D->num_heads;
    uint32_t n_kv    = D->num_kv_heads;
    uint32_t hd      = D->head_dim;
    uint32_t rot     = D->rotary_dim;
    uint32_t q_dim   = n_heads * hd;
    uint32_t kv_dim  = n_kv * hd;
    uint32_t vocab   = D->vocab_size;
    uint32_t sl_n    = D->shortlist_n;
    uint32_t k_max   = D->k_max;
    uint32_t n_extra = D->n_extra;

    const uint8_t  *slab     = (const uint8_t *)(uintptr_t)D->weight_slab_va;
    const uint8_t  *lm_qs    = (const uint8_t *)(uintptr_t)D->lm_head_va;
    const uint16_t *lm_sc    = (const uint16_t *)(lm_qs + D->lm_head_sc_off);
    const float    *pre_fc_e = (const float *)(slab + D->pre_fc_norm_e_off);
    const float    *pre_fc_h = (const float *)(slab + D->pre_fc_norm_h_off);
    const float    *input_ln = (const float *)(slab + D->input_ln_off);
    const float    *q_nw     = (const float *)(slab + D->q_norm_off);
    const float    *k_nw     = (const float *)(slab + D->k_norm_off);
    const float    *post_ln  = (const float *)(slab + D->post_attn_ln_off);
    const float    *final_nw = (const float *)(slab + D->final_norm_off);

    const uint8_t  *fc_qs   = slab + D->fc_qs_off;
    const uint16_t *fc_sc   = (const uint16_t *)(slab + D->fc_sc_off);
    const uint8_t  *q_qs    = slab + D->q_qs_off;
    const uint16_t *q_sc    = (const uint16_t *)(slab + D->q_sc_off);
    const uint8_t  *k_qs    = slab + D->k_qs_off;
    const uint16_t *k_sc    = (const uint16_t *)(slab + D->k_sc_off);
    const uint8_t  *v_qs    = slab + D->v_qs_off;
    const uint16_t *v_sc    = (const uint16_t *)(slab + D->v_sc_off);
    const uint8_t  *o_qs    = slab + D->o_qs_off;
    const uint16_t *o_sc    = (const uint16_t *)(slab + D->o_sc_off);
    const uint8_t  *gate_qs = slab + D->gate_qs_off;
    const uint16_t *gate_sc = (const uint16_t *)(slab + D->gate_sc_off);
    const uint8_t  *up_qs   = slab + D->up_qs_off;
    const uint16_t *up_sc   = (const uint16_t *)(slab + D->up_sc_off);
    const uint8_t  *down_qs = slab + D->down_qs_off;
    const uint16_t *down_sc = (const uint16_t *)(slab + D->down_sc_off);

    uint16_t *kv_k_hf = (uint16_t *)(uintptr_t)D->kv_buf_va;
    uint16_t *kv_v_hf = (uint16_t *)((uint8_t *)(uintptr_t)D->kv_buf_va + D->kv_v_off);
    float eps = D->rms_norm_eps;
    float attn_scale = 1.0f / dsp_sqrtf((float)hd);

    // Static L1D+L2-cached scratchpad layout (720 KB <= 768 KB g_l2_scratch)
    uint8_t *vbase       = g_l2_scratch;
    float *cur_h         = (float *)(vbase +   0u * 1024u); //  16 KB
    float *nxt_h         = (float *)(vbase +  16u * 1024u); //  16 KB
    float *embed_buf     = (float *)(vbase +  32u * 1024u); //  16 KB
    float *concat_buf    = (float *)(vbase +  48u * 1024u); //  32 KB
    float *x_buf         = (float *)(vbase +  80u * 1024u); //  16 KB
    float *norm_tmp      = (float *)(vbase +  96u * 1024u); //  16 KB
    float *q_gate_buf    = (float *)(vbase + 112u * 1024u); //  64 KB
    float *q_buf         = (float *)(vbase + 176u * 1024u); //  32 KB
    float *gate_attn_buf = (float *)(vbase + 208u * 1024u); //  32 KB
    float *k_buf         = (float *)(vbase + 240u * 1024u); //  16 KB
    float *v_buf         = (float *)(vbase + 256u * 1024u); //  16 KB
    float *attn_out      = (float *)(vbase + 272u * 1024u); //  32 KB
    float *o_buf         = (float *)(vbase + 304u * 1024u); //  16 KB
    float *mlp_down      = (float *)(vbase + 320u * 1024u); //  16 KB
    float *scores        = (float *)(vbase + 336u * 1024u); // 256 KB
    float *mlp_gate      = (float *)(vbase + 592u * 1024u); //  64 KB
    float *mlp_up        = (float *)(vbase + 656u * 1024u); //  64 KB
    uint32_t is_q8       = (D->mat_dtype == MAT_DTYPE_Q8_G32) ? 1u : 0u;

    // Shortlist logits buffer in g_prefill_l2 (4 MB, 128B aligned)
    float *prefix_logits = (float *)(g_prefill_l2 + 0u);
    size_t extra_off     = (((size_t)sl_n * sizeof(float)) + 127u) & ~127u;
    float *extra_logits  = (float *)(g_prefill_l2 + extra_off);
    if (extra_off + (size_t)MTP_MAX_EXTRA_SHORTLIST * sizeof(float) > sizeof(g_prefill_l2)) {
        return -3;
    }

    __builtin_memcpy(cur_h, last_hidden, (size_t)hs * sizeof(float));
    uint32_t tok = D->last_token;
    uint32_t committed_kv = kv_len + 1u;
    uint64_t layer_ticks = 0u, head_ticks = 0u, reduce_ticks = 0u;

    for (uint32_t step = 0u; step < k_max; step++) {
        if (kv_len >= D->kv_capacity) break;
        if (tok >= vocab) return -2;

        uint64_t tl0 = read_utimer();

        // 1. Dequantize tied target embedding + Pre-FC RMSNorms -> FC
        mtp_dequant_q4_target_row(lm_qs, lm_sc, tok, hs, D->lm_head_layout, 1.0f, embed_buf);
        thread_handoff_sync();
        dsp_rmsnorm(embed_buf, pre_fc_e, hs, eps, concat_buf);
        dsp_rmsnorm(cur_h,     pre_fc_h, hs, eps, concat_buf + hs);
        if (is_q8) dispatch_quant_q8(concat_buf, 2u * hs);
        else       dispatch_quant_act(concat_buf, 2u * hs);
        mtp_dispatch_gemv(D->mat_dtype, fc_qs, fc_sc, hs, 2u * hs, x_buf);

        // 2. Input RMSNorm + Q/K/V projections
        if (is_q8) {
            dsp_rmsnorm(x_buf, input_ln, hs, eps, norm_tmp);
            dispatch_quant_q8(norm_tmp, hs);
        } else {
            dispatch_norm_res_quant_ex(x_buf, NULL, NULL, input_ln, NULL, eps, 1.0f, hs, QMASK_Q4, 0u);
        }
        mtp_dispatch_gemv(D->mat_dtype, q_qs, q_sc, q_dim * 2u, hs, q_gate_buf);
        mtp_dispatch_gemv(D->mat_dtype, k_qs, k_sc, kv_dim,     hs, k_buf);
        mtp_dispatch_gemv(D->mat_dtype, v_qs, v_sc, kv_dim,     hs, v_buf);

        // 3. Q/K RMSNorm + partial RoPE + Vhf KV append at slot kv_len
        const float *cos_t = rope_cs + (size_t)step * 128u;
        const float *sin_t = cos_t + 64u;
        for (uint32_t head = 0u; head < n_heads; head++) {
            const float *q_src = q_gate_buf + (size_t)head * (hd * 2u);
            const float *g_src = q_src + hd;
            __builtin_memcpy(gate_attn_buf + (size_t)head * hd, g_src, (size_t)hd * sizeof(float));
            float *qd = q_buf + (size_t)head * hd;
            dsp_rmsnorm(q_src, q_nw, hd, eps, qd);
            hvx_rope_head(qd, rot, cos_t, sin_t);
        }
        uint32_t kv_fmt = D->kv_format;
        for (uint32_t head = 0u; head < n_kv; head++) {
            float *kh = k_buf + (size_t)head * hd;
            dsp_rmsnorm(kh, k_nw, hd, eps, kh);
            hvx_rope_head(kh, rot, cos_t, sin_t);
            if ((rot & 63u) != 0u) thread_handoff_sync();
            if (kv_fmt == KV_FMT_Q8) {
                size_t hs_idx = (size_t)head * D->kv_capacity + kv_len;
                kv_q8_store_kv_row(kv_k_hf, kv_v_hf, kh, v_buf + (size_t)head * hd, hs_idx, n_kv, D->kv_capacity, hd);
            } else {
                hvx_store_f32_as_vhf(kh, kv_k_hf + ((size_t)head * D->kv_capacity + kv_len) * hd, hd);
                hvx_store_f32_as_vhf(v_buf + (size_t)head * hd, kv_v_hf + ((size_t)head * D->kv_capacity + kv_len) * hd, hd);
            }
        }
        kv_len += 1u;

        // 4. 4-HVX Head-Major GQA Attention (F16 or Q8) + sigmoid output gate
        g_ctx.job_kind = JOB_KIND_ATTN;
        g_ctx.attn_job.q_buf       = q_buf;
        g_ctx.attn_job.kv_k_base   = (const float *)kv_k_hf;
        g_ctx.attn_job.kv_v_base   = (const float *)kv_v_hf;
        g_ctx.attn_job.gate_buf    = gate_attn_buf;
        g_ctx.attn_job.attn_out    = attn_out;
        g_ctx.attn_job.scores_base = scores;
        g_ctx.attn_job.attn_scale  = attn_scale;
        g_ctx.attn_job.n_heads     = n_heads;
        g_ctx.attn_job.n_kv        = n_kv;
        g_ctx.attn_job.hd          = hd;
        g_ctx.attn_job.kv_stride   = kv_dim;
        g_ctx.attn_job.kv_capacity = D->kv_capacity;
        g_ctx.attn_job.is_sliding  = 0u;
        g_ctx.attn_job.start_pos   = 0u;
        g_ctx.attn_job.seq_len     = kv_len;
        g_ctx.attn_job.kv_fmt      = kv_fmt;
        g_ctx.attn_job.head_gate_buf = NULL;
        dispatch_current_job();

        // 5. O projection + residual + post_attn_ln + quant
        if (is_q8) {
            dispatch_quant_q8(attn_out, q_dim);
            mtp_dispatch_gemv(MAT_DTYPE_Q8_G32, o_qs, o_sc, hs, q_dim, o_buf);
            hvx_add_inplace_f32(x_buf, o_buf, hs);
            dsp_rmsnorm(x_buf, post_ln, hs, eps, norm_tmp);
            dispatch_quant_q8(norm_tmp, hs);
        } else {
            dispatch_quant_act(attn_out, q_dim);
            mtp_dispatch_gemv(D->mat_dtype, o_qs, o_sc, hs, q_dim, o_buf);
            dispatch_norm_res_quant_ex(x_buf, o_buf, NULL, post_ln, NULL, eps, 1.0f, hs, QMASK_Q4, 0u);
        }

        // 6. SwiGLU MLP -> down -> final mtp.norm + Q4 quant for target lm_head
        if (is_q8) {
            mtp_dispatch_gemv(MAT_DTYPE_Q8_G32, gate_qs, gate_sc, inter, hs, mlp_gate);
            mtp_dispatch_gemv(MAT_DTYPE_Q8_G32, up_qs,   up_sc,   inter, hs, mlp_up);
            dispatch_glu_quant_q8(mlp_gate, mlp_up, inter, 1u);
        } else if ((inter & 511u) == 0u) {
            dispatch_q4_gemv_glu_quant_full(gate_qs, gate_sc, up_qs, up_sc, inter, hs, 1u, MAT_DTYPE_Q4_G32, 0u);
        } else {
            mtp_dispatch_gemv(D->mat_dtype, gate_qs, gate_sc, inter, hs, mlp_gate);
            mtp_dispatch_gemv(D->mat_dtype, up_qs,   up_sc,   inter, hs, mlp_up);
            dispatch_glu_quant_ex(mlp_gate, mlp_up, inter, 1u, MAT_DTYPE_Q4_G32, 0u);
        }
        mtp_dispatch_gemv(D->mat_dtype, down_qs, down_sc, hs, inter, mlp_down);
        uint32_t lm_striped = (D->lm_head_layout == MTP_LM_HEAD_LAYOUT_STRIPED) ? 1u : 0u;
        uint32_t lm_qmask = lm_striped ? QMASK_Q4_STRIPE : QMASK_Q4;
        dispatch_norm_res_quant_ex(x_buf, mlp_down, NULL, final_nw, nxt_h, eps, 1.0f, hs, lm_qmask, 0u);

        uint64_t th0 = read_utimer();
        layer_ticks += th0 - tl0;

        // 7. Shortlist target lm_head GEMV [0..sl_n) + optional gathered extra_ids
        //    (nxt_h is already quantized in g_ctx.x_lo/x_hi or g_ctx.xb_lohi_st_vtcm!)
        mtp_dispatch_target_lm_head(lm_qs, lm_sc, sl_n, hs, D->lm_head_layout, prefix_logits);
        if (n_extra > 0u) {
            g_ctx.job_kind                 = JOB_KIND_Q4_GATHER_ROWS;
            g_ctx.q4_gather_job.qs_all     = lm_qs;
            g_ctx.q4_gather_job.sc_all     = lm_sc;
            g_ctx.q4_gather_job.row_ids    = extra_ids;
            g_ctx.q4_gather_job.n_ids      = n_extra;
            g_ctx.q4_gather_job.vocab_rows = vocab;
            g_ctx.q4_gather_job.cols       = hs;
            g_ctx.q4_gather_job.layout     = D->lm_head_layout;
            g_ctx.q4_gather_job.out        = extra_logits;
            dispatch_current_job();
        }

        uint64_t tr0 = read_utimer();
        head_ticks += tr0 - th0;

        // 8. 4-thread shortlist argmax + softmax top-1 probability (d > -20.0f)
        g_ctx.job_kind = JOB_KIND_MTP_SHORTLIST_STATS;
        g_ctx.mtp_stats_job.vals     = prefix_logits;
        g_ctx.mtp_stats_job.count    = sl_n;
        g_ctx.mtp_stats_job.mode     = 0u;
        g_ctx.mtp_stats_job.best_val = 0.0f;
        dispatch_current_job();

        aegon_top2_t merged = g_ctx.thr_top2[0][0];
        for (uint32_t tid = 1u; tid < g_ctx.n_threads; tid++) {
            aegon_top2_merge(&merged, &g_ctx.thr_top2[tid][0]);
        }
        uint32_t best_tok  = merged.best_id;
        uint32_t best_bits = merged.best_bits;
        uint32_t best_key  = aegon_f32_bits_order_key(best_bits);
        for (uint32_t i = 0u; i < n_extra; i++) {
            uint32_t r = extra_ids[i];
            if (r < sl_n || r >= vocab) continue;
            uint32_t u;
            __builtin_memcpy(&u, &extra_logits[i], sizeof(u));
            if (aegon_f32_bits_is_nan(u)) continue;
            uint32_t k = aegon_f32_bits_order_key(u);
            if (k > best_key || (k == best_key && r < best_tok)) {
                best_key  = k;
                best_bits = u;
                best_tok  = r;
            }
        }
        float best_val;
        __builtin_memcpy(&best_val, &best_bits, sizeof(best_val));

        g_ctx.job_kind = JOB_KIND_MTP_SHORTLIST_STATS;
        g_ctx.mtp_stats_job.vals     = prefix_logits;
        g_ctx.mtp_stats_job.count    = sl_n;
        g_ctx.mtp_stats_job.mode     = 1u;
        g_ctx.mtp_stats_job.best_val = best_val;
        dispatch_current_job();

        float sum_exp = 0.0f;
        for (uint32_t tid = 0u; tid < g_ctx.n_threads; tid++) {
            sum_exp += g_ctx.mtp_thr_sum[tid];
        }
        for (uint32_t i = 0u; i < n_extra; i++) {
            uint32_t r = extra_ids[i];
            if (r < sl_n || r >= vocab) continue;
            uint32_t u;
            __builtin_memcpy(&u, &extra_logits[i], sizeof(u));
            if (aegon_f32_bits_is_non_finite(u)) continue;
            float d = extra_logits[i] - best_val;
            if (d > -20.0f) sum_exp += dsp_expf(d);
        }
        float prob = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;

        reduce_ticks += read_utimer() - tr0;

        out->tokens[step] = best_tok;
        out->probs[step]  = prob;
        out->produced     = step + 1u;

        if (D->conf_threshold > 0.0f && prob < D->conf_threshold) {
            break;
        }
        tok = best_tok;
        float *tmp_h = cur_h;
        cur_h = nxt_h;
        nxt_h = tmp_h;
    }

    out->kv_len_after_commit = committed_kv;
    *out_layer_ticks  = layer_ticks;
    *out_head_ticks   = head_ticks;
    *out_reduce_ticks = reduce_ticks;
    return 0;
}

// Method 31: Unified Hexagon NPU MTP drafter dispatcher (sub-op in first u32 of in[0]).
// Qwen3.5 sub-ops (MTP_SUBOP_QWEN35_COMMIT = 1, MTP_SUBOP_QWEN35_DRAFT = 2):
//   in[0]: mtp_qwen35_desc_t (200 B)
//   in[1]: commit_tokens[n_commit] (u32, or 4 B dummy when n_commit == 0)
//   in[2]: commit_hiddens[n_commit * H] (+ last_hidden[H] for DRAFT)
//   in[3]: rope_cs[(n_commit + k_max) * 128] (f32: [cos[0..64], sin[0..64]] per step)
//   in[4]: extra_ids[n_extra] (u32, or 4 B dummy when n_extra == 0)
//   out[0]: mtp_draft_out_t (136 B)
//   out[1]: uint64_t[8] stats { cycles, total_ticks, commit_ticks, layer_ticks, head_ticks, reduce_ticks, produced, 0 }
__attribute__((noinline))
static int op_mtp_qwen35(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 5u || n_out < 2u) return -1;
    if (pra[0].buf.nLen < sizeof(mtp_qwen35_desc_t)) return -2;
    if (pra[n_in].buf.nLen < sizeof(mtp_draft_out_t)) return -2;
    if (pra[n_in + 1u].buf.nLen < 8u * sizeof(uint64_t)) return -2;

    const mtp_qwen35_desc_t *D = (const mtp_qwen35_desc_t *)pra[0].buf.pv;
    uint32_t subop   = D->subop;
    uint32_t hs      = D->hidden_size;
    uint32_t inter   = D->intermediate_size;
    uint32_t n_heads = D->num_heads;
    uint32_t n_kv    = D->num_kv_heads;
    uint32_t hd      = D->head_dim;
    uint32_t rot     = D->rotary_dim;
    uint32_t q_dim   = n_heads * hd;
    uint32_t kv_dim  = n_kv * hd;
    uint32_t vocab   = D->vocab_size;
    uint32_t sl_n    = D->shortlist_n;

    if ((D->mat_dtype != MAT_DTYPE_Q4_G32 && D->mat_dtype != MAT_DTYPE_Q8_G32)
        || D->lm_head_dtype != MAT_DTYPE_Q4_G32
        || D->lm_head_layout > MTP_Q4_LAYOUT_STRIPED) return -2;
    if (D->lm_head_layout == MTP_Q4_LAYOUT_STRIPED
        && (g_ctx.xb_lohi_st_vtcm == NULL || (hs & 511u) != 0u)) return -2;
    if (hs == 0u || hs > 4096u || (hs & 255u) != 0u) return -2;
    if (inter == 0u || inter > 16384u || (inter & 255u) != 0u) return -2;
    if (n_heads == 0u || n_kv == 0u || n_heads > 64u || q_dim > 8192u || kv_dim > 4096u) return -2;
    {
        uint32_t rem = n_heads;
        while (rem >= n_kv) rem -= n_kv;
        if (rem != 0u) return -2;
    }
    if (hd < 64u || hd > 512u || (hd & 63u) != 0u || rot == 0u || rot > 128u || (rot & 1u) != 0u) return -2;
    if (vocab == 0u || sl_n == 0u || sl_n > vocab || sl_n > 1000000u) return -2;
    if (D->kv_format != KV_FMT_F16 && D->kv_format != KV_FMT_Q8) return -2;
    if (D->kv_format == KV_FMT_Q8 && !kv_q8_valid_hd(hd)) return -2;
    if (D->kv_capacity == 0u || D->kv_capacity > kv_max_capacity_for_fmt(D->kv_format)) return -2;
    if (D->k_max > MTP_MAX_DRAFT_K || D->n_extra > MTP_MAX_EXTRA_SHORTLIST) return -2;
    if (D->weight_slab_va == 0u || D->kv_buf_va == 0u || D->lm_head_va == 0u) return -2;
    if (subop == MTP_SUBOP_QWEN35_COMMIT && D->k_max != 0u) return -2;

    uint32_t n_commit = D->n_commit;
    uint32_t k_max    = D->k_max;
    uint32_t n_extra  = D->n_extra;
    uint32_t need_h   = n_commit + ((subop == MTP_SUBOP_QWEN35_DRAFT && k_max > 0u) ? 1u : 0u);
    uint32_t need_cs  = n_commit + k_max;
    if (n_commit > 0u && pra[1].buf.nLen < (size_t)n_commit * sizeof(uint32_t)) return -2;
    if (need_h > 0u && pra[2].buf.nLen < (size_t)need_h * hs * sizeof(float)) return -2;
    if (need_cs > 0u && pra[3].buf.nLen < (size_t)need_cs * 128u * sizeof(float)) return -2;
    if (n_extra > 0u && pra[4].buf.nLen < (size_t)n_extra * sizeof(uint32_t)) return -2;

    const uint32_t *commit_tokens  = (const uint32_t *)pra[1].buf.pv;
    const float    *hiddens_in     = (const float *)pra[2].buf.pv;
    const float    *rope_cs        = (const float *)pra[3].buf.pv;
    const uint32_t *extra_ids      = (const uint32_t *)pra[4].buf.pv;
    mtp_draft_out_t *out           = (mtp_draft_out_t *)pra[n_in].buf.pv;
    uint64_t *stats                = (uint64_t *)pra[n_in + 1u].buf.pv;

    __builtin_memset(out, 0, sizeof(*out));

    int locked = hvx_enter();
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    uint64_t commit_ticks = 0u, layer_ticks = 0u, head_ticks = 0u, reduce_ticks = 0u;

    uint32_t kv_len = D->kv_len0;
    int rc = 0;

    if (n_commit > 0u) {
        uint64_t tc0 = read_utimer();
        rc = mtp_qwen35_commit_pairs(D, commit_tokens, hiddens_in, rope_cs, &kv_len);
        commit_ticks = read_utimer() - tc0;
        if (rc != 0) goto done;
    }

    if (subop == MTP_SUBOP_QWEN35_COMMIT || k_max == 0u) {
        out->produced = 0u;
        out->kv_len_after_commit = kv_len;
        goto done;
    }

    if (kv_len >= D->kv_capacity) {
        rc = -3;
        goto done;
    }

    rc = mtp_qwen35_draft_steps(
        D,
        hiddens_in + (size_t)n_commit * hs,
        rope_cs + (size_t)n_commit * 128u,
        extra_ids,
        kv_len,
        out,
        &layer_ticks,
        &head_ticks,
        &reduce_ticks
    );

done:
    {
        uint64_t t1 = read_utimer();
        uint64_t c1 = read_upcycle();
        hvx_leave(locked);
        if (rc != 0) return rc;
        stats[0] = c1 - c0;
        stats[1] = t1 - t0;
        stats[2] = commit_ticks;
        stats[3] = layer_ticks;
        stats[4] = head_ticks;
        stats[5] = reduce_ticks;
        stats[6] = out->produced;
        stats[7] = 0u;
    }
    return 0;
}

// Method 31 sub-op 3 (MTP_SUBOP_Q8_BENCH): Q8_G32 HVX kernel gate benchmark & oracle.
//   in[0]: uint32_t[14] { subop(3), mode(0..5), rows, cols, pool_va, sc_off, mat_stride, num_pool,
//                         iters, udma_mode, n_clusters, total_clusters, slot0, quant_each }
//          mode 0 = GEMV l2fetch, 1 = GEMV UDMA, 2 = GEMV single-row HVX ref oracle,
//          mode 3 = Cluster256 l2fetch, 4 = Cluster256 UDMA, 5 = Cluster256 single-row HVX ref oracle
//   in[1]: x[cols] (f32)
//   in[2]: cluster_ids[n_clusters] (u32, or 4 B dummy)
//   out[0]: y_out[out_rows] (f32)
//   out[1]: uint64_t[8] { cycles, utimer_ticks, total_weight_bytes, udma_packed, canary_bad, 0, 0, 0 }
__attribute__((noinline))
static int op_mtp_q8_bench(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 3u || n_out < 2u) return -1;
    if (pra[0].buf.nLen < 14u * sizeof(uint32_t)) return -2;
    if (pra[n_in + 1u].buf.nLen < 8u * sizeof(uint64_t)) return -2;

    const uint32_t *p = (const uint32_t *)pra[0].buf.pv;
    uint32_t mode           = p[1];
    uint32_t rows           = p[2];
    uint32_t cols           = p[3];
    uint32_t pool_va        = p[4];
    uint32_t sc_off         = p[5];
    uint32_t mat_stride     = p[6];
    uint32_t num_pool       = p[7];
    uint32_t iters          = p[8] ? p[8] : 1u;
    uint32_t udma_mode_req  = p[9];
    uint32_t n_clusters     = p[10];
    uint32_t total_clusters = p[11];
    uint32_t slot0          = p[12];
    uint32_t quant_each     = p[13];

    if (pool_va == 0u || rows == 0u || cols == 0u || cols > 16384u || (cols & 255u) != 0u) return -2;
    if (num_pool == 0u || mat_stride == 0u) return -2;
    uint32_t is_cluster = (mode >= 3u && mode <= 5u) ? 1u : 0u;
    if (mode > 5u) return -2;
    if (is_cluster && (cols != 256u || n_clusters == 0u || total_clusters == 0u)) return -2;

    uint32_t out_rows = is_cluster ? (n_clusters * rows) : rows;
    if (pra[1].buf.nLen < (size_t)cols * sizeof(float)) return -2;
    if (is_cluster && pra[2].buf.nLen < (size_t)n_clusters * sizeof(uint32_t)) return -2;
    if (pra[n_in].buf.nLen < (size_t)out_rows * sizeof(float)) return -2;

    const uint32_t CANARY_N = 64u;
    const uint32_t CANARY_V = 0xDEADBEEFu;
    if ((size_t)(out_rows + 2u * CANARY_N) * sizeof(uint32_t) > sizeof(g_prefill_l2)) return -3;

    const uint8_t  *pool_base   = (const uint8_t *)(uintptr_t)pool_va;
    const float    *x_in        = (const float *)pra[1].buf.pv;
    const uint32_t *cluster_ids = (const uint32_t *)pra[2].buf.pv;
    float          *y_host      = (float *)pra[n_in].buf.pv;
    uint64_t       *stats       = (uint64_t *)pra[n_in + 1u].buf.pv;

    uint32_t *y_guard = (uint32_t *)g_prefill_l2;
    for (uint32_t i = 0u; i < CANARY_N; i++) y_guard[i] = CANARY_V;
    for (uint32_t i = 0u; i < out_rows; i++) y_guard[CANARY_N + i] = 0u;
    for (uint32_t i = 0u; i < CANARY_N; i++) y_guard[CANARY_N + out_rows + i] = CANARY_V;
    float *y_work = (float *)(y_guard + CANARY_N);

    int locked = hvx_enter();

    // Quantize activation once up-front (or per iteration if quant_each != 0)
    g_ctx.job_kind = JOB_KIND_QUANT_Q8;
    g_ctx.quant_job.src0 = x_in;
    g_ctx.quant_job.src1 = NULL;
    g_ctx.quant_job.cols = cols;
    g_ctx.quant_job.batch = 1u;
    g_ctx.quant_job.had_log2 = 0u;
    g_ctx.quant_job.qmask = 0u;
    dispatch_current_job();

    uint32_t eff_udma_mode = udma_mode_req ? udma_mode_req : g_udma_default_mode;
    uint32_t dm_st = 0u;
    uint32_t sw_flags = 0u;
    uint32_t slot = slot0;
    while (slot >= num_pool) slot -= num_pool;

    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();

    for (uint32_t it = 0u; it < iters; it++) {
        if (quant_each) {
            g_ctx.job_kind = JOB_KIND_QUANT_Q8;
            g_ctx.quant_job.src0 = x_in;
            g_ctx.quant_job.cols = cols;
            dispatch_current_job();
        }
        const uint8_t  *mat_base = pool_base + (size_t)slot * mat_stride;
        const uint16_t *sc_base  = (const uint16_t *)(mat_base + sc_off);

        if (mode == 0u || mode == 1u) {
            g_ctx.job_kind = (mode == 1u) ? JOB_KIND_Q8_GEMV_UDMA : JOB_KIND_Q8_GEMV;
            g_ctx.q8_job.qs_all = mat_base;
            g_ctx.q8_job.sc_all = sc_base;
            g_ctx.q8_job.rows   = rows;
            g_ctx.q8_job.cols   = cols;
            g_ctx.q8_job.out    = y_work;
            g_ctx.q8_job.udma_mode = (mode == 1u) ? eff_udma_mode : 0u;
            g_ctx.q8_job.udma_tile_cap = 0u;
            g_ctx.q8_job.udma_status = 0u;
            g_ctx.q8_job.udma_flags = 0u;
            dispatch_current_job();
            dm_st    |= g_ctx.q8_job.udma_status;
            sw_flags |= g_ctx.q8_job.udma_flags;
        } else if (mode == 2u) {
            uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[0];
            uint32_t n_groups = cols >> 5;
            const HVX_Vector *xv    = (const HVX_Vector *)g_ctx.x_q8;
            const HVX_Vector *xsc_v = (const HVX_Vector *)g_ctx.x_sc_hf;
            for (uint32_t r = 0u; r < rows; r++) {
                y_work[r] = q8_gemv_ref_row(
                    mat_base + (size_t)r * cols,
                    sc_base + (size_t)r * n_groups,
                    cols, xv, xsc_v, sc_pad64
                );
            }
        } else if (mode == 3u || mode == 4u) {
            g_ctx.job_kind = (mode == 4u) ? JOB_KIND_Q8_CLUSTER256_UDMA : JOB_KIND_Q8_CLUSTER256;
            g_ctx.q8_cluster_job.qs_all           = mat_base;
            g_ctx.q8_cluster_job.sc_all           = sc_base;
            g_ctx.q8_cluster_job.cluster_ids      = cluster_ids;
            g_ctx.q8_cluster_job.n_clusters       = n_clusters;
            g_ctx.q8_cluster_job.rows_per_cluster = rows;
            g_ctx.q8_cluster_job.total_clusters   = total_clusters;
            g_ctx.q8_cluster_job.out              = y_work;
            g_ctx.q8_cluster_job.udma_mode        = (mode == 4u) ? eff_udma_mode : 0u;
            g_ctx.q8_cluster_job.udma_status      = 0u;
            g_ctx.q8_cluster_job.udma_flags       = 0u;
            dispatch_current_job();
            dm_st    |= g_ctx.q8_cluster_job.udma_status;
            sw_flags |= g_ctx.q8_cluster_job.udma_flags;
        } else {
            uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[0];
            const HVX_Vector *xv    = (const HVX_Vector *)g_ctx.x_q8;
            const HVX_Vector *xsc_v = (const HVX_Vector *)g_ctx.x_sc_hf;
            for (uint32_t c = 0u; c < n_clusters; c++) {
                uint32_t cid = cluster_ids[c];
                if (cid >= total_clusters) cid = 0u;
                size_t r_off = (size_t)cid * rows;
                for (uint32_t r = 0u; r < rows; r++) {
                    y_work[(size_t)c * rows + r] = q8_gemv_ref_row(
                        mat_base + ((r_off + r) << 8),
                        sc_base + ((r_off + r) << 3),
                        256u, xv, xsc_v, sc_pad64
                    );
                }
            }
        }

        if (++slot >= num_pool) slot = 0u;
    }

    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    hvx_leave(locked);

    uint32_t canary_bad = 0u;
    for (uint32_t i = 0u; i < CANARY_N; i++) {
        if (y_guard[i] != CANARY_V) canary_bad++;
        if (y_guard[CANARY_N + out_rows + i] != CANARY_V) canary_bad++;
    }
    __builtin_memcpy(y_host, y_work, (size_t)out_rows * sizeof(float));

    uint64_t bytes_per_iter = (uint64_t)out_rows * ((uint64_t)cols + (uint64_t)(cols >> 4));
    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = bytes_per_iter * (uint64_t)iters;
    stats[3] = udma_pack_stats(dm_st, sw_flags);
    stats[4] = canary_bad;
    stats[5] = 0u;
    stats[6] = 0u;
    stats[7] = 0u;
    return 0;
}

// Select top-K centroids from cent_scores[0..n_cent) into out_ids[0..k_cent) using L2 scratch (0 stack).
static inline void mtp_gemma4_select_top_k(
    const float *cent_scores, uint32_t n_cent, uint32_t k_cent,
    uint32_t *out_ids, uint32_t *tmp_keys
) {
    if (k_cent >= n_cent) {
        for (uint32_t i = 0u; i < n_cent; i++) out_ids[i] = i;
        return;
    }
    uint32_t min_pos = 0u;
    uint32_t min_key = 0xffffffffu;
    uint32_t min_id  = 0u;
    for (uint32_t i = 0u; i < k_cent; i++) {
        uint32_t u;
        __builtin_memcpy(&u, &cent_scores[i], sizeof(u));
        uint32_t key = aegon_f32_bits_is_nan(u) ? 0u : aegon_f32_bits_order_key(u);
        out_ids[i]  = i;
        tmp_keys[i] = key;
        if (key < min_key || (key == min_key && i > min_id)) {
            min_key = key;
            min_id  = i;
            min_pos = i;
        }
    }
    for (uint32_t c = k_cent; c < n_cent; c++) {
        uint32_t u;
        __builtin_memcpy(&u, &cent_scores[c], sizeof(u));
        if (aegon_f32_bits_is_nan(u)) continue;
        uint32_t key = aegon_f32_bits_order_key(u);
        if (key < min_key || (key == min_key && c >= min_id)) continue;
        out_ids[min_pos]  = c;
        tmp_keys[min_pos] = key;
        // Recompute new minimum in [0..k_cent) (k_cent == 32 => ~32 cycles)
        uint32_t nm_pos = 0u;
        uint32_t nm_key = tmp_keys[0];
        uint32_t nm_id  = out_ids[0];
        for (uint32_t j = 1u; j < k_cent; j++) {
            uint32_t kj = tmp_keys[j];
            uint32_t ij = out_ids[j];
            if (kj < nm_key || (kj == nm_key && ij > nm_id)) {
                nm_key = kj;
                nm_id  = ij;
                nm_pos = j;
            }
        }
        min_key = nm_key;
        min_id  = nm_id;
        min_pos = nm_pos;
    }
}

// Run k_max Gemma 4 Assistant draft steps in ONE FastRPC call using target KV & embeddings in place.
__attribute__((noinline))
static int mtp_gemma4_draft_steps(
    const mtp_gemma4_desc_t *D,
    const float *last_hidden,
    const float *rope_cs,
    mtp_draft_out_t *out,
    uint64_t *out_trunk_ticks,
    uint64_t *out_attn_ticks,
    uint64_t *out_head_ticks,
    uint64_t *out_reduce_ticks
) {
    uint32_t bh      = D->backbone_hidden_size;
    uint32_t h       = D->hidden_size;
    uint32_t inter   = D->intermediate_size;
    uint32_t n_lay   = D->num_layers;
    uint32_t n_heads = D->num_heads;
    uint32_t n_kv    = D->num_kv_heads;
    uint32_t hd_s    = D->head_dim;
    uint32_t hd_f    = D->global_head_dim;
    uint32_t vocab   = D->vocab_size;
    uint32_t k_max   = D->k_max;
    uint32_t kv_len  = D->kv_len;
    float    eps     = D->rms_norm_eps;

    const uint8_t  *slab    = (const uint8_t *)(uintptr_t)D->weight_slab_va;
    const uint8_t  *head_qs = (const uint8_t *)(uintptr_t)D->head_qs_va;
    const uint16_t *head_sc = (const uint16_t *)(head_qs + D->head_sc_off);
    const uint8_t  *kv_base = (const uint8_t *)(uintptr_t)D->target_kv_va;
    const uint8_t  *lm_qs   = (const uint8_t *)(uintptr_t)D->target_lm_head_va;
    const uint16_t *lm_sc   = (const uint16_t *)(lm_qs + D->target_lm_head_sc_off);

    const uint8_t  *pre_qs   = slab + D->pre_qs_off;
    const uint16_t *pre_sc   = (const uint16_t *)(slab + D->pre_sc_off);
    const uint8_t  *post_qs  = slab + D->post_qs_off;
    const uint16_t *post_sc  = (const uint16_t *)(slab + D->post_sc_off);
    const float    *final_nw = (const float *)(slab + D->final_norm_off);
    const uint8_t  *cent_qs  = slab + D->centroids_qs_off;
    const uint16_t *cent_sc  = (const uint16_t *)(slab + D->centroids_sc_off);
    const uint32_t *tok_ord  = (const uint32_t *)(slab + D->token_ordering_off);

    const uint16_t *sw_k_hf = (const uint16_t *)(kv_base + D->sw_k_off);
    const uint16_t *sw_v_hf = (const uint16_t *)(kv_base + D->sw_v_off);
    const uint16_t *fl_k_hf = (const uint16_t *)(kv_base + D->fl_k_off);
    const uint16_t *fl_v_hf = (const uint16_t *)(kv_base + D->fl_v_off);

    // Precomputed RoPE tables for constant position_id = kv_len:
    // [cos_s(hd_s/2), sin_s(hd_s/2), cos_f(hd_f/2), sin_f(hd_f/2)]
    uint32_t half_s = hd_s >> 1;
    uint32_t half_f = hd_f >> 1;
    const float *cos_s = rope_cs;
    const float *sin_s = cos_s + half_s;
    const float *cos_f = sin_s + half_s;
    const float *sin_f = cos_f + half_f;

    // Static L1D+L2-cached scratchpad layout (512 KB <= 768 KB g_l2_scratch)
    uint8_t *vbase        = g_l2_scratch;
    float    *cur_h       = (float    *)(vbase +   0u * 1024u); //  16 KB (bh <= 4096)
    float    *concat_buf  = (float    *)(vbase +  16u * 1024u); //  32 KB (2*bh <= 8192)
    float    *h_buf       = (float    *)(vbase +  48u * 1024u); //   4 KB (h <= 1024)
    float    *norm_buf    = (float    *)(vbase +  52u * 1024u); //   4 KB (h <= 1024)
    float    *q_buf       = (float    *)(vbase +  56u * 1024u); //  16 KB (q_dim <= 4096)
    float    *attn_out    = (float    *)(vbase +  72u * 1024u); //  16 KB (q_dim <= 4096)
    float    *o_buf       = (float    *)(vbase +  88u * 1024u); //   4 KB (h <= 1024)
    float    *gate_buf    = (float    *)(vbase +  92u * 1024u); //  16 KB (inter <= 4096)
    float    *up_buf      = (float    *)(vbase + 108u * 1024u); //  16 KB (inter <= 4096)
    float    *down_buf    = (float    *)(vbase + 124u * 1024u); //   4 KB (h <= 1024)
    float    *cent_scores = (float    *)(vbase + 128u * 1024u); //  32 KB (num_centroids <= 8192)
    uint32_t *cluster_ids = (uint32_t *)(vbase + 160u * 1024u); //   4 KB (top_k <= 1024)
    uint32_t *cluster_tmp = (uint32_t *)(vbase + 164u * 1024u); //   4 KB (top_k <= 1024)
    float    *cand_logits = (float    *)(vbase + 168u * 1024u); //  64 KB (<= 16384 candidates)
    float    *scores      = (float    *)(vbase + 256u * 1024u); // 256 KB (4 * 16384 floats)

    if (!D->use_ordered_embeddings) {
        if ((size_t)vocab * sizeof(float) > sizeof(g_prefill_l2)) return -3;
        cand_logits = (float *)g_prefill_l2;
    }

    __builtin_memcpy(cur_h, last_hidden, (size_t)bh * sizeof(float));
    uint32_t tok = D->last_token;
    uint64_t trunk_ticks = 0u, attn_ticks = 0u, head_ticks = 0u, reduce_ticks = 0u;

    uint32_t eff_win = (D->sliding_window > 0u && D->sliding_window < D->sw_kv_cap)
        ? D->sliding_window
        : D->sw_kv_cap;
    uint32_t sw_start = (kv_len > eff_win) ? (kv_len - eff_win) : 0u;
    uint32_t sw_seq   = kv_len - sw_start;

    for (uint32_t step = 0u; step < k_max; step++) {
        if (tok >= vocab) return -2;

        uint64_t t_step0 = read_utimer();

        // 1. Target embedding row * sqrt(bh) concatenated with cur_h -> pre_projection -> h_buf[h]
        mtp_dequant_q4_target_row(lm_qs, lm_sc, tok, bh, D->lm_head_layout, D->embed_scale, concat_buf);
        __builtin_memcpy(concat_buf + bh, cur_h, (size_t)bh * sizeof(float));
        thread_handoff_sync();
        dispatch_quant_q8(concat_buf, 2u * bh);
        dispatch_q8_gemv_maybe_udma(pre_qs, pre_sc, h, 2u * bh, h_buf);

        // 2. Four Q-only KV-shared cross-attention decoder layers
        for (uint32_t li = 0u; li < n_lay; li++) {
            const mtp_gemma4_layer_desc_t *L = &D->layers[li];
            uint32_t hd    = L->head_dim;
            uint32_t q_dim = n_heads * hd;

            // Attention Q projection + q_norm + RoPE
            dsp_rmsnorm(h_buf, (const float *)(slab + L->in_ln_off), h, eps, norm_buf);
            dispatch_quant_q8(norm_buf, h);
            dispatch_q8_gemv_maybe_udma(slab + L->q_qs_off, (const uint16_t *)(slab + L->q_sc_off), q_dim, h, q_buf);

            const float *q_nw  = (const float *)(slab + L->q_norm_off);
            const float *cos_t = L->is_sliding ? cos_s : cos_f;
            const float *sin_t = L->is_sliding ? sin_s : sin_f;
            for (uint32_t head = 0u; head < n_heads; head++) {
                float *qh = q_buf + (size_t)head * hd;
                dsp_rmsnorm(qh, q_nw, hd, eps, qh);
                hvx_rope_head(qh, hd, cos_t, sin_t);
            }

            // Cross-attention over target's live committed Vhf KV cache (scaling = 1.0)
            uint64_t ta0 = read_utimer();
            uint32_t seq_len   = L->is_sliding ? sw_seq   : kv_len;
            uint32_t start_pos = L->is_sliding ? sw_start : 0u;
            if (seq_len == 0u) {
                __builtin_memset(attn_out, 0, (size_t)q_dim * sizeof(float));
            } else {
                g_ctx.job_kind             = JOB_KIND_ATTN;
                g_ctx.attn_job.q_buf       = q_buf;
                g_ctx.attn_job.kv_k_base   = (const float *)(L->is_sliding ? sw_k_hf : fl_k_hf);
                g_ctx.attn_job.kv_v_base   = (const float *)(L->is_sliding ? sw_v_hf : fl_v_hf);
                g_ctx.attn_job.gate_buf    = NULL;
                g_ctx.attn_job.attn_out    = attn_out;
                g_ctx.attn_job.scores_base = scores;
                g_ctx.attn_job.attn_scale  = 1.0f;
                g_ctx.attn_job.n_heads     = n_heads;
                g_ctx.attn_job.n_kv        = n_kv;
                g_ctx.attn_job.hd          = hd;
                g_ctx.attn_job.kv_stride   = n_kv * hd;
                g_ctx.attn_job.kv_capacity = L->is_sliding ? D->sw_kv_cap : D->fl_kv_cap;
                g_ctx.attn_job.is_sliding  = L->is_sliding;
                g_ctx.attn_job.start_pos   = start_pos;
                g_ctx.attn_job.seq_len     = seq_len;
                g_ctx.attn_job.kv_fmt      = D->kv_format;
                g_ctx.attn_job.head_gate_buf = NULL;
                dispatch_current_job();
            }
            attn_ticks += read_utimer() - ta0;

            // O projection + post_attn_norm + residual add
            dispatch_quant_q8(attn_out, q_dim);
            dispatch_q8_gemv_maybe_udma(slab + L->o_qs_off, (const uint16_t *)(slab + L->o_sc_off), h, q_dim, o_buf);
            dsp_rmsnorm(o_buf, (const float *)(slab + L->post_attn_ln_off), h, eps, norm_buf);
            hvx_add_inplace_f32(h_buf, norm_buf, h);

            // GeGLU MLP + post_ffn_norm + residual add
            dsp_rmsnorm(h_buf, (const float *)(slab + L->pre_ffn_ln_off), h, eps, norm_buf);
            dispatch_quant_q8(norm_buf, h);
            dispatch_q8_gemv_maybe_udma(slab + L->gate_qs_off, (const uint16_t *)(slab + L->gate_sc_off), inter, h, gate_buf);
            dispatch_q8_gemv_maybe_udma(slab + L->up_qs_off,   (const uint16_t *)(slab + L->up_sc_off),   inter, h, up_buf);
            dispatch_glu_quant_q8(gate_buf, up_buf, inter, 2u);
            dispatch_q8_gemv_maybe_udma(slab + L->down_qs_off, (const uint16_t *)(slab + L->down_sc_off), h, inter, down_buf);
            dsp_rmsnorm(down_buf, (const float *)(slab + L->post_ffn_ln_off), h, eps, norm_buf);
            hvx_add_inplace_f32(h_buf, norm_buf, h);

            if (L->layer_scalar != 1.0f) {
                hvx_scale_inplace_f32(h_buf, L->layer_scalar, h);
            }
        }

        // 3. Final RMSNorm -> quantize draft_hidden once for centroids, head, and post_projection
        dsp_rmsnorm(h_buf, final_nw, h, eps, norm_buf);
        dispatch_quant_q8(norm_buf, h);

        uint64_t th0 = read_utimer();
        trunk_ticks += (th0 - t_step0);

        // 4. Clustered (or full) head GEMV
        uint32_t n_cand = 0u;
        uint32_t k_cent = 0u;
        if (D->use_ordered_embeddings) {
            k_cent = (D->top_k < D->num_centroids) ? D->top_k : D->num_centroids;
            dispatch_q8_gemv_maybe_udma(cent_qs, cent_sc, D->num_centroids, h, cent_scores);
            mtp_gemma4_select_top_k(cent_scores, D->num_centroids, k_cent, cluster_ids, cluster_tmp);
            thread_handoff_sync();
            dispatch_q8_cluster256_maybe_udma(
                head_qs, head_sc, cluster_ids, k_cent, D->per_centroid, D->num_centroids, cand_logits
            );
            n_cand = k_cent * D->per_centroid;
        } else {
            dispatch_q8_gemv_maybe_udma(head_qs, head_sc, vocab, h, cand_logits);
            n_cand = vocab;
        }

        uint64_t tr0 = read_utimer();
        head_ticks += (tr0 - th0);

        // 5. Argmax (tie-break: lowest token ID) + top-1 softmax probability (d > -20.0f)
        uint32_t best_tok  = 0u;
        uint32_t best_bits = 0xff800000u;
        uint32_t best_key  = 0u;
        if (D->use_ordered_embeddings) {
            uint32_t per_c = D->per_centroid;
            for (uint32_t ci = 0u; ci < k_cent; ci++) {
                uint32_t cid = cluster_ids[ci];
                const uint32_t *ord_c = tok_ord + (size_t)cid * per_c;
                const float *val_c    = cand_logits + (size_t)ci * per_c;
                for (uint32_t j = 0u; j < per_c; j++) {
                    uint32_t u;
                    __builtin_memcpy(&u, &val_c[j], sizeof(u));
                    if (aegon_f32_bits_is_nan(u)) continue;
                    uint32_t key = aegon_f32_bits_order_key(u);
                    uint32_t tid_tok = ord_c[j];
                    if (key > best_key || (key == best_key && tid_tok < best_tok)) {
                        best_key  = key;
                        best_bits = u;
                        best_tok  = tid_tok;
                    }
                }
            }
        } else {
            aegon_top2_t t2;
            aegon_top2_init(&t2);
            aegon_top2_update_slice(&t2, cand_logits, 0u, n_cand);
            best_tok  = t2.best_id;
            best_bits = t2.best_bits;
        }
        float best_val;
        __builtin_memcpy(&best_val, &best_bits, sizeof(best_val));
        float sum_exp = mtp_shortlist_sum_exp_slice(cand_logits, n_cand, best_val);
        float prob    = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;

        reduce_ticks += (read_utimer() - tr0);

        out->tokens[step] = best_tok;
        out->probs[step]  = prob;
        out->produced     = step + 1u;

        if ((D->conf_threshold > 0.0f && prob < D->conf_threshold) || (step + 1u >= k_max)) {
            break;
        }

        // 6. post_projection into cur_h for next autoregressive step (norm_buf is still quantized in g_ctx.x_q8!)
        uint64_t tp0 = read_utimer();
        dispatch_q8_gemv_maybe_udma(post_qs, post_sc, bh, h, cur_h);
        trunk_ticks += (read_utimer() - tp0);
        tok = best_tok;
    }

    out->kv_len_after_commit = kv_len;
    *out_trunk_ticks  = trunk_ticks;
    *out_attn_ticks   = attn_ticks;
    *out_head_ticks   = head_ticks;
    *out_reduce_ticks = reduce_ticks;
    return 0;
}

// Method 31 sub-op 4 (MTP_SUBOP_GEMMA4_DRAFT): Gemma 4 Assistant K-token draft in ONE FastRPC call.
//   in[0]: mtp_gemma4_desc_t (752 B)
//   in[1]: last_hidden[backbone_hidden_size] (f32)
//   in[2]: rope_cs[head_dim + global_head_dim] (f32: cos_s, sin_s, cos_f, sin_f for position_id = kv_len)
//   out[0]: mtp_draft_out_t (136 B)
//   out[1]: uint64_t[8] stats { cycles, total_ticks, trunk_ticks, attn_ticks, head_ticks, reduce_ticks, produced, 0 }
__attribute__((noinline))
static int op_mtp_gemma4(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 3u || n_out < 2u) return -1;
    if (pra[0].buf.nLen < sizeof(mtp_gemma4_desc_t)) return -2;
    if (pra[n_in].buf.nLen < sizeof(mtp_draft_out_t)) return -2;
    if (pra[n_in + 1u].buf.nLen < 8u * sizeof(uint64_t)) return -2;

    const mtp_gemma4_desc_t *D = (const mtp_gemma4_desc_t *)pra[0].buf.pv;
    uint32_t bh      = D->backbone_hidden_size;
    uint32_t h       = D->hidden_size;
    uint32_t inter   = D->intermediate_size;
    uint32_t n_lay   = D->num_layers;
    uint32_t n_heads = D->num_heads;
    uint32_t n_kv    = D->num_kv_heads;
    uint32_t hd_s    = D->head_dim;
    uint32_t hd_f    = D->global_head_dim;

    if (D->lm_head_dtype != MAT_DTYPE_Q4_G32 || D->lm_head_layout > MTP_Q4_LAYOUT_STRIPED) return -2;
    if (bh == 0u || bh > 4096u || (bh & 255u) != 0u) return -2;
    if (h == 0u || h > 1024u || (h & 255u) != 0u) return -2;
    if (inter == 0u || inter > 4096u || (inter & 255u) != 0u) return -2;
    if (n_lay == 0u || n_lay > MTP_GEMMA4_MAX_LAYERS) return -2;
    if (n_heads == 0u || n_kv == 0u || n_heads > 16u) return -2;
    {
        uint32_t rem = n_heads;
        while (rem >= n_kv) rem -= n_kv;
        if (rem != 0u) return -2;
    }
    if (hd_s < 64u || hd_s > 512u || (hd_s & 63u) != 0u || hd_f < 64u || hd_f > 512u || (hd_f & 63u) != 0u) return -2;
    if (n_heads * hd_s > 4096u || n_heads * hd_f > 4096u) return -2;
    if (D->vocab_size == 0u || D->k_max > MTP_MAX_DRAFT_K) return -2;
    if (D->weight_slab_va == 0u || D->head_qs_va == 0u || D->target_lm_head_va == 0u) return -2;
    if (D->kv_format != KV_FMT_F16 && D->kv_format != KV_FMT_Q8) return -2;
    if (D->kv_format == KV_FMT_Q8 && (!kv_q8_valid_hd(hd_s) || !kv_q8_valid_hd(hd_f))) return -2;
    uint32_t cap_lim = kv_max_capacity_for_fmt(D->kv_format);
    if (D->kv_len > 0u && D->target_kv_va == 0u) return -2;
    if (D->kv_len > D->fl_kv_cap || D->sw_kv_cap == 0u || D->fl_kv_cap == 0u
        || D->sw_kv_cap > cap_lim || D->fl_kv_cap > cap_lim) return -2;
    if (D->use_ordered_embeddings) {
        if (h != 256u) return -2;
        if (D->num_centroids == 0u || D->num_centroids > 8192u) return -2;
        if (D->top_k == 0u || D->top_k > 1024u || D->per_centroid == 0u) return -2;
        if ((size_t)D->top_k * D->per_centroid > 16384u) return -2;
        if ((size_t)D->num_centroids * D->per_centroid != (size_t)D->vocab_size) return -2;
    }

    size_t rope_floats = (size_t)hd_s + (size_t)hd_f;
    if (pra[1].buf.nLen < (size_t)bh * sizeof(float)) return -2;
    if (pra[2].buf.nLen < rope_floats * sizeof(float)) return -2;

    const float *last_hidden = (const float *)pra[1].buf.pv;
    const float *rope_cs     = (const float *)pra[2].buf.pv;
    mtp_draft_out_t *out     = (mtp_draft_out_t *)pra[n_in].buf.pv;
    uint64_t *stats          = (uint64_t *)pra[n_in + 1u].buf.pv;
    __builtin_memset(out, 0, sizeof(*out));

    if (D->k_max == 0u) {
        out->kv_len_after_commit = D->kv_len;
        __builtin_memset(stats, 0, 8u * sizeof(uint64_t));
        return 0;
    }

    int locked = hvx_enter();
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    uint64_t trunk_ticks = 0u, attn_ticks = 0u, head_ticks = 0u, reduce_ticks = 0u;

    int rc = mtp_gemma4_draft_steps(
        D, last_hidden, rope_cs, out,
        &trunk_ticks, &attn_ticks, &head_ticks, &reduce_ticks
    );

    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    hvx_leave(locked);
    if (rc != 0) return rc;

    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = trunk_ticks;
    stats[3] = attn_ticks;
    stats[4] = head_ticks;
    stats[5] = reduce_ticks;
    stats[6] = out->produced;
    stats[7] = 0u;
    return 0;
}

#include "dspark_hvx.inc"

static int op_mtp_dispatch(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (n_in < 1u || pra[0].buf.nLen < sizeof(uint32_t)) return -2;
    uint32_t subop = *(const uint32_t *)pra[0].buf.pv;
    switch (subop) {
        case MTP_SUBOP_QWEN35_COMMIT:
        case MTP_SUBOP_QWEN35_DRAFT:
            return op_mtp_qwen35(pra, n_in, n_out);
        case MTP_SUBOP_Q8_BENCH:
            return op_mtp_q8_bench(pra, n_in, n_out);
        case MTP_SUBOP_GEMMA4_DRAFT:
            return op_mtp_gemma4(pra, n_in, n_out);
        case DSPARK_SUBOP_INGEST:
        case DSPARK_SUBOP_DRAFT:
            return op_dspark(pra, n_in, n_out);
        default:
            return -2;
    }
}

// Method 17: Head-Major GQA Attention Oracle & Bandwidth Benchmark (FP16 Vhf & Q8_G32)
// in[0]: q_f32[n_heads * hd]
// in[1]: k_f32[n_kv * kv_cap * hd] (head-major)
// in[2]: v_f32[n_kv * kv_cap * hd] (head-major)
// in[3]: uint32_t[8..9] { n_heads, n_kv, hd, seq_len, iters, is_sliding, start_pos, kv_cap, [kv_fmt] }
//        kv_fmt omitted or 0 -> KV_FMT_F16 (legacy default); 1 -> KV_FMT_F16; 2 -> KV_FMT_Q8
// out[0]: attn_out[n_heads * hd]
// out[1]: kv_buf scratch in rpcmem (F16: 2*n_kv*kv_cap*hd*2B; Q8: 2*align128(kv_q8_tensor_bytes))
// out[2]: uint64_t[4..5] { cycles, utimer_ticks, unique_kv_bytes_read * iters, g_sz, [store_ticks] }
static int op_attn_fp16_bench(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 4 || n_out < 3) return -1;
    const float *q_in = (const float *)pra[0].buf.pv;
    const float *k_in = (const float *)pra[1].buf.pv;
    const float *v_in = (const float *)pra[2].buf.pv;
    const uint32_t *p = (const uint32_t *)pra[3].buf.pv;
    float *out = (float *)pra[n_in].buf.pv;
    uint8_t *kv_buf = (uint8_t *)pra[n_in + 1].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 2].buf.pv;

    uint32_t n_heads = p[0];
    uint32_t n_kv = p[1];
    uint32_t hd = p[2];
    uint32_t seq_len = p[3];
    uint32_t iters = p[4] ? p[4] : 1u;
    uint32_t is_sliding = (pra[3].buf.nLen >= 24u) ? p[5] : 0u;
    uint32_t start_pos  = (pra[3].buf.nLen >= 28u) ? p[6] : 0u;
    uint32_t kv_cap     = (pra[3].buf.nLen >= 32u && p[7] > 0u) ? p[7] : seq_len;
    uint32_t kv_fmt     = (pra[3].buf.nLen >= 36u && p[8] != 0u) ? p[8] : KV_FMT_F16;
    if (kv_fmt != KV_FMT_F16 && kv_fmt != KV_FMT_Q8) return -2;
    if (n_heads == 0u || n_kv == 0u || (n_heads % n_kv) != 0u) return -2;
    if (hd < 64u || hd > 512u || (hd & 63u) != 0u) return -2;
    if (kv_fmt == KV_FMT_Q8 && !kv_q8_valid_hd(hd)) return -2;
    if ((size_t)n_heads * hd > 16384u) return -2;
    if (seq_len == 0u || seq_len > kv_cap || kv_cap > kv_max_capacity_for_fmt(kv_fmt)) return -2;

    const void *kv_k_ptr = NULL;
    const void *kv_v_ptr = NULL;
    if (kv_fmt == KV_FMT_Q8) {
        size_t t_bytes = kv_q8_tensor_bytes(n_kv, kv_cap, hd);
        size_t t_stride = (t_bytes + 127u) & ~(size_t)127u;
        if ((size_t)pra[n_in + 1].buf.nLen < 2u * t_stride) return -3;
        kv_k_ptr = kv_buf;
        kv_v_ptr = kv_buf + t_stride;
    } else {
        size_t kv_half_bytes = (size_t)n_kv * kv_cap * hd * 2u;
        if ((size_t)pra[n_in + 1].buf.nLen < 2u * kv_half_bytes) return -3;
        kv_k_ptr = kv_buf;
        kv_v_ptr = kv_buf + kv_half_bytes;
    }

    // 128B-aligned scratch in g_l2_scratch (768 KB total)
    float *q_buf    = (float *)(g_l2_scratch +   0u * 1024u); // 64 KB (up to 16384 f32)
    float *attn_out = (float *)(g_l2_scratch +  64u * 1024u); // 64 KB
    float *scores   = (float *)(g_l2_scratch + 128u * 1024u); // 256 KB (4 * 64 KB)
    __builtin_memcpy(q_buf, q_in, (size_t)n_heads * hd * sizeof(float));

    int locked = 0;
    locked = hvx_enter();

    uint64_t ts0 = read_utimer();
    if (kv_fmt == KV_FMT_Q8) {
        size_t sc_off = kv_q8_scale_offset(n_kv, kv_cap, hd);
        uint32_t n_grp = hd >> 5;
        int8_t   *kv_k_q  = (int8_t *)kv_k_ptr;
        uint16_t *kv_k_sc = (uint16_t *)((uint8_t *)kv_k_ptr + sc_off);
        int8_t   *kv_v_q  = (int8_t *)kv_v_ptr;
        uint16_t *kv_v_sc = (uint16_t *)((uint8_t *)kv_v_ptr + sc_off);
        for (uint32_t h = 0; h < n_kv; h++) {
            for (uint32_t s = 0; s < kv_cap; s++) {
                size_t hs_idx = (size_t)h * kv_cap + s;
                size_t off = hs_idx * hd;
                hvx_store_f32_as_kv_q8(k_in + off, kv_k_q + off, kv_k_sc + hs_idx * n_grp, hd);
                hvx_store_f32_as_kv_q8(v_in + off, kv_v_q + off, kv_v_sc + hs_idx * n_grp, hd);
            }
        }
    } else {
        uint16_t *kv_k_hf = (uint16_t *)kv_k_ptr;
        uint16_t *kv_v_hf = (uint16_t *)kv_v_ptr;
        for (uint32_t h = 0; h < n_kv; h++) {
            for (uint32_t s = 0; s < kv_cap; s++) {
                size_t off = ((size_t)h * kv_cap + s) * hd;
                hvx_store_f32_as_vhf(k_in + off, kv_k_hf + off, hd);
                hvx_store_f32_as_vhf(v_in + off, kv_v_hf + off, hd);
            }
        }
    }
    uint64_t store_ticks = read_utimer() - ts0;

    float attn_scale = 1.0f / dsp_sqrtf((float)hd);
    g_ctx.job_kind = JOB_KIND_ATTN;
    g_ctx.attn_job.q_buf = q_buf;
    g_ctx.attn_job.kv_k_base = (const float *)kv_k_ptr;
    g_ctx.attn_job.kv_v_base = (const float *)kv_v_ptr;
    g_ctx.attn_job.gate_buf = NULL;
    g_ctx.attn_job.attn_out = attn_out;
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
    g_ctx.attn_job.kv_fmt = kv_fmt;
    g_ctx.attn_job.head_gate_buf = NULL;

    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    for (uint32_t it = 0; it < iters; it++) {
        dispatch_current_job();
    }
    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();

    hvx_leave(locked);

    __builtin_memcpy(out, attn_out, (size_t)n_heads * hd * sizeof(float));

    uint32_t G = n_heads / n_kv;
    uint32_t g_sz = 1u;
    if (kv_fmt == KV_FMT_Q8) {
        if (G == 5u && (n_heads / 5u) >= g_ctx.n_threads) g_sz = 5u;
        else if ((G & 3u) == 0u && (n_heads >> 2) >= g_ctx.n_threads) g_sz = 4u;
        else if ((G & 1u) == 0u && (n_heads >> 1) >= g_ctx.n_threads) g_sz = 2u;
    } else {
        uint32_t scores_stride = (seq_len + 31u) & ~31u;
        if (G == 5u && hd == 64u && (n_heads / 5u) >= g_ctx.n_threads && (5u * scores_stride <= 16384u)) g_sz = 5u;
        else if ((G & 3u) == 0u && (n_heads >> 2) >= g_ctx.n_threads && (4u * scores_stride <= 16384u)) g_sz = 4u;
        else if ((G & 1u) == 0u && (n_heads >> 1) >= g_ctx.n_threads && (2u * scores_stride <= 16384u)) g_sz = 2u;
    }

    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = (kv_fmt == KV_FMT_Q8)
        ? ((uint64_t)n_kv * (uint64_t)seq_len * (uint64_t)(hd + (hd >> 4)) * 2ULL * (uint64_t)iters)
        : ((uint64_t)n_kv * (uint64_t)seq_len * (uint64_t)hd * 4ULL * (uint64_t)iters);
    stats[3] = g_sz;
    if (pra[n_in + 2].buf.nLen >= 5u * sizeof(uint64_t)) {
        stats[4] = store_ticks;
    }
    return 0;
}

// Method 18: 4-HVX Parallel DeltaNet Snapshot Restore for Qwen3.5 Speculative Decoding (< 0.8 ms!)
// in[0]: qwen35_restore_desc_t { state_dsp_va, snap_slot_dsp_va, num_entries, entries[...] }
// out[0]: uint64_t[2] stats { cycles, utimer_ticks }
static int op_qwen35_restore_deltanet_snap(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 1 || n_out < 1) return -1;
    if (pra[0].buf.nLen < 16u || pra[n_in].buf.nLen < 16u) return -2;
    const qwen35_restore_desc_t *desc = (const qwen35_restore_desc_t *)pra[0].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in].buf.pv;
    if (desc->num_entries > MAX_RESTORE_ENTRIES) {
        return -3;
    }
    if (desc->num_entries == 0u) {
        stats[0] = 0u;
        stats[1] = 0u;
        return 0;
    }
    if (desc->state_dsp_va == 0u || desc->snap_slot_dsp_va == 0u) {
        return -3;
    }

    int locked = 0;
    locked = hvx_enter();
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();

    if (desc->num_entries > 0u) {
        g_ctx.job_kind = JOB_KIND_MEMCPY_LIST;
        g_ctx.memcpy_list_job.dst_base = (uint8_t *)(uintptr_t)desc->state_dsp_va;
        g_ctx.memcpy_list_job.src_base = (const uint8_t *)(uintptr_t)desc->snap_slot_dsp_va;
        g_ctx.memcpy_list_job.entries = desc->entries;
        g_ctx.memcpy_list_job.num_entries = desc->num_entries;
        dispatch_current_job();
    }

    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    hvx_leave(locked);

    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    return 0;
}

// Method 19: Pure-HVX Q3_G32 GEMV (batch == 1) & Batched GEMM (batch = 2..32) Oracle & Benchmark!
// in[0]: mat_buf (or 4B dummy if dsp_va != 0)
// in[1]: x[batch * cols] f32
// in[2]: uint32_t[7..9] { rows, cols, hi1_off, sc_off, batch, iters, dsp_va, [udma_mode], [udma_tile_cap] }
// out[0]: y[batch * rows] f32
// out[1]: uint64_t[4] { cycles, utimer_ticks, total_weight_bytes * iters, (udma_mode) ? udma_packed_stats : batch }
static int op_q3_g32_bench(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 3 || n_out < 2) return -1;
    if (pra[2].buf.nLen < 16u || pra[n_in + 1].buf.nLen < 32u) return -2;
    const uint32_t *p = (const uint32_t *)pra[2].buf.pv;
    uint32_t rows      = p[0];
    uint32_t cols      = p[1];
    uint32_t hi1_off   = p[2];
    uint32_t sc_off    = p[3];
    uint32_t batch     = (pra[2].buf.nLen >= 20u && p[4] > 0u) ? p[4] : 1u;
    uint32_t iters     = (pra[2].buf.nLen >= 24u && p[5] > 0u) ? p[5] : 1u;
    uint32_t dsp_va    = (pra[2].buf.nLen >= 28u) ? p[6] : 0u;
    uint32_t has_udma_mode = (pra[2].buf.nLen >= 32u && p[7] != 0xffffffffu) ? 1u : 0u;
    uint32_t udma_mode     = has_udma_mode ? p[7] : 0u;
    uint32_t udma_tile_cap = (pra[2].buf.nLen >= 36u && p[8] > 0u) ? p[8] : UDMA_DEFAULT_TILE_CAP;
    uint32_t flags         = (pra[2].buf.nLen >= 40u) ? p[9] : 0u;
    if ((flags & ~AEGON_GEMV_FLAG_STRIPE) != 0u) return -2;
    uint32_t stripe_mode   = (flags & AEGON_GEMV_FLAG_STRIPE) ? 1u : 0u;
    if (rows == 0u || cols < 512u || cols > 16384u || (cols & 511u) != 0u || batch > MAX_PREFILL_B) return -3;
    if (stripe_mode && !striped_vtcm_ready()) return -2;

    const uint8_t *w_base = dsp_va ? (const uint8_t *)(uintptr_t)dsp_va : (const uint8_t *)pra[0].buf.pv;
    const float *x = (const float *)pra[1].buf.pv;
    float *y = (float *)pra[n_in].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 1].buf.pv;

    int locked = 0;
    locked = hvx_enter();

    uint32_t udma_status_acc = 0u;
    uint32_t udma_flags_acc  = 0u;
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    for (uint32_t it = 0; it < iters; it++) {
        if (stripe_mode) {
            dispatch_q3_stripe_quant_xb(x, batch, cols, 0u);
            if (has_udma_mode) {
                uint32_t eff_mode = (udma_mode != 0u && g_ctx.vtcm_bytes >= UDMA_VTCM_MIN_BYTES) ? udma_mode : 0u;
                dispatch_q3_stripe_gemm_b_mode(
                    w_base, w_base + hi1_off, (const uint16_t *)(w_base + sc_off),
                    rows, cols, batch, y, eff_mode, udma_tile_cap, &udma_status_acc, &udma_flags_acc
                );
            } else {
                dispatch_q3_stripe_gemm_b(w_base, w_base + hi1_off, (const uint16_t *)(w_base + sc_off), rows, cols, batch, y);
            }
            continue;
        }
        if (batch == 1u) {
            dispatch_quant_q3_act(x, cols);
            if (has_udma_mode) {
                if (udma_mode != 0u && g_ctx.vtcm_bytes >= UDMA_VTCM_MIN_BYTES) {
                    dispatch_q3_gemv_udma(
                        w_base, w_base + hi1_off, (const uint16_t *)(w_base + sc_off),
                        rows, cols, y, udma_mode, udma_tile_cap, &udma_status_acc, &udma_flags_acc
                    );
                } else {
                    dispatch_q3_gemv(w_base, w_base + hi1_off, (const uint16_t *)(w_base + sc_off), rows, cols, y);
                }
            } else {
                dispatch_q3_gemv_maybe_udma(w_base, w_base + hi1_off, (const uint16_t *)(w_base + sc_off), rows, cols, y);
            }
        } else {
            dispatch_quant_q3_xb(x, batch, cols);
            if (has_udma_mode) {
                if (udma_mode != 0u && g_ctx.vtcm_bytes >= UDMA_VTCM_MIN_BYTES) {
                    dispatch_q3_gemm_b_mode(
                        w_base, w_base + hi1_off, (const uint16_t *)(w_base + sc_off),
                        rows, cols, batch, y, udma_mode, udma_tile_cap, &udma_status_acc, &udma_flags_acc
                    );
                } else {
                    dispatch_q3_gemm_b_mode(
                        w_base, w_base + hi1_off, (const uint16_t *)(w_base + sc_off),
                        rows, cols, batch, y, 0u, UDMA_DEFAULT_TILE_CAP, NULL, NULL
                    );
                }
            } else {
                dispatch_q3_gemm_b(w_base, w_base + hi1_off, (const uint16_t *)(w_base + sc_off), rows, cols, batch, y);
            }
        }
    }
    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();

    hvx_leave(locked);

    uint64_t mat_bytes = (uint64_t)rows * (uint64_t)((cols >> 2) + (cols >> 3) + ((cols >> 5) << 1));
    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = mat_bytes * (uint64_t)iters;
    stats[3] = (has_udma_mode && udma_mode != 0u)
        ? udma_pack_stats(udma_status_acc, udma_flags_acc)
        : (uint64_t)batch;
    return 0;
}

// Method 20: Hardware User-DMA (uDMA) Self-Test & DDR->VTCM Bandwidth Probe (4-HVX, bounded polling!)
// in[0]: src_ddr (>= 1 MB rpcmem buffer filled with udma_probe_pattern_byte(idx))
// in[1]: uint32_t[4] { flags, timeout_ms, bw_iters, reserved }
//        flags: bit 0 = src_bypass (default 1 when nLen < 4), bit 1 = run_2d, bit 2 = run_dmlink, bit 3 = clear g_udma_disabled
// out[0]: udma_probe_report_t (320 bytes = 40 x uint64_t)
static int op_udma_probe(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 2 || n_out < 1) return -1;
    if (pra[0].buf.nLen < (64u * 1024u) || pra[n_in].buf.nLen < sizeof(udma_probe_report_t)) return -2;

    const uint8_t *src_ddr = (const uint8_t *)pra[0].buf.pv;
    uint32_t src_bytes = pra[0].buf.nLen;
    uint32_t flags      = (pra[1].buf.nLen >= 4u)  ? ((const uint32_t *)pra[1].buf.pv)[0] : 0x7u;
    uint32_t timeout_ms = (pra[1].buf.nLen >= 8u)  ? ((const uint32_t *)pra[1].buf.pv)[1] : 0u;
    uint32_t bw_iters   = (pra[1].buf.nLen >= 12u) ? ((const uint32_t *)pra[1].buf.pv)[2] : 0u;
    if (timeout_ms == 0u) timeout_ms = UDMA_DEFAULT_TIMEOUT_MS;
    if (bw_iters == 0u)   bw_iters   = 16u;
    if (flags & (1u << 3)) {
        __atomic_store_n(&g_udma_disabled, 0u, __ATOMIC_RELEASE);
    }

    udma_probe_report_t *rep = (udma_probe_report_t *)pra[n_in].buf.pv;
    __builtin_memset(rep, 0, sizeof(*rep));
    rep->version    = 1u;
    rep->n_threads  = g_ctx.n_threads;
    rep->vtcm_bytes = g_ctx.vtcm_bytes;
    rep->src_bypass = (flags & 1u) ? 1u : 0u;

    if (g_ctx.vtcm_bytes < VTCM_TOTAL_USED_BYTES || __atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) != 0u) {
        rep->g_udma_ok_val  = __atomic_load_n(&g_udma_ok, __ATOMIC_ACQUIRE);
        rep->g_udma_dis_val = __atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE);
        return 0;
    }

    // Diagnostic staged bring-up (flags bits [7:4]), caller thread only, no worker pool:
    //   1 = dry run (dispatch check), 2 = build descriptors, 3 = + release publish,
    //   4 = + dmpoll (no start), 5 = + dmstart of a single 2 KB 1D descriptor + bounded wait.
    // Result: tests[0].pass = stage reached, tests[0].dm_status = last DM0 word.
    {
        uint32_t stage = (flags >> 4) & 0xFu;
        if (stage != 0u) {
            udma_probe_test_t *tr = &rep->tests[0];
            tr->pass = 1u;
            if (stage >= 2u) {
                // stage 6: desc DDR, dst VTCM; 7: desc DDR, dst DDR; 8: desc VTCM, dst DDR
                static udma_desc_1d_t s_diag_desc __attribute__((aligned(64)));
                static uint8_t s_diag_dst[2048] __attribute__((aligned(128)));
                udma_desc_1d_t *d0 = (stage == 6u || stage == 7u) ? &s_diag_desc : &g_ctx.udma_desc_vtcm[0].d1;
                uint8_t *dst = (stage == 7u || stage == 8u) ? s_diag_dst : g_ctx.udma_buf_vtcm;
                __builtin_memset(dst, 0x5A, 2048u);
                udma_build_1d(d0, NULL, src_ddr, dst, 2048u, (flags & 1u) ? UDMA_CTRL_SRC_BYPASS : 0u);
                tr->pass = 2u;
                if (stage >= 6u) { udma_dcache_clean_range(d0, sizeof(*d0)); udma_dcache_clean_range(dst, 2048u); }
                if (stage >= 3u) { udma_desc_publish(d0); tr->pass = 3u; }
                if (stage >= 4u) { tr->dm_status = udma_poll(); tr->pass = 4u; }
                if (stage >= 5u) {
                    uint32_t st = 0u;
                    uint64_t t0 = read_utimer();
                    udma_start(d0);
                    int rc = udma_wait_bounded((uint64_t)timeout_ms * UDMA_UTIMER_TICKS_PER_MS, &st);
                    tr->utimer_ticks = read_utimer() - t0;
                    tr->dm_status = st;
                    tr->timeout_flag = (rc == UDMA_ERR_TIMEOUT) ? 1u : 0u;
                    uint32_t bad = 0u;
                    for (uint32_t i = 0u; i < 2048u; i++) if (dst[i] != src_ddr[i]) bad++;
                    tr->mismatch_count = bad;
                    tr->bytes = 2048u;
                    tr->first_bad_off = (uint64_t)(uint32_t)rc;
                    tr->pass = 5u;
                }
            }
            return 0;
        }
    }

    uint32_t ctrl_flags = (flags & 1u) ? UDMA_CTRL_SRC_BYPASS : 0u;
    uint64_t timeout_ticks = (uint64_t)timeout_ms * UDMA_UTIMER_TICKS_PER_MS;
    uint32_t run_2d     = (flags & (1u << 1)) ? 1u : 0u;
    uint32_t run_dmlink = (flags & (1u << 2)) ? 1u : 0u;

    int locked = 0;
    locked = hvx_enter();

    uint32_t nt = g_ctx.n_threads;
    uint32_t fatal_trip = 0u;
    uint64_t dstate_mask = 0ULL;

    // Subtest 0: 1D small + static 2-desc chain + dmwait-after-idle (4T x 4 KB)
    {
        udma_probe_job_t *pj = &g_ctx.udma_probe_job;
        __builtin_memset(pj, 0, sizeof(*pj));
        pj->src_ddr       = src_ddr;
        pj->src_bytes     = src_bytes;
        pj->subtest       = 0u;
        pj->ctrl_flags    = ctrl_flags;
        pj->bw_iters      = 1u;
        pj->timeout_ticks = timeout_ticks;
        g_ctx.job_kind    = JOB_KIND_UDMA_PROBE;

        uint64_t c0 = read_upcycle();
        uint64_t t0 = read_utimer();
        dispatch_current_job();
        uint64_t t1 = read_utimer();
        uint64_t c1 = read_upcycle();

        udma_probe_test_t *tr = &rep->tests[0];
        tr->dm_status      = pj->dm_status_acc;
        tr->timeout_flag   = pj->timeout_acc;
        tr->bytes          = (uint64_t)nt * 4096ULL;
        tr->cycles         = c1 - c0;
        tr->utimer_ticks   = t1 - t0;
        tr->mismatch_count = pj->mismatch_acc;
        tr->first_bad_off  = pj->first_bad_off;
        tr->pass = (pj->timeout_acc == 0u && pj->err_acc == 0u && pj->mismatch_acc == 0u) ? 1u : 0u;
        if (pj->timeout_acc == 0u && pj->err_acc == 0u) {
            if (pj->dstate_all_fail == 0u && pj->dstate_any_set != 0u) dstate_mask |= (1ULL << 0);
            if (pj->dstate_any_set != 0u) dstate_mask |= (1ULL << 4);
            dstate_mask |= ((uint64_t)(pj->dstate_tid_bits & 0xFFu)) << 8;
        }
        if (pj->timeout_acc != 0u || pj->err_acc != 0u) {
            __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
            fatal_trip = 1u;
        }
    }

    // Subtest 1: 1D dynamic dmlink (4T x 8 KB)
    if (!fatal_trip && run_dmlink && src_bytes >= nt * 8192u) {
        udma_probe_job_t *pj = &g_ctx.udma_probe_job;
        __builtin_memset(pj, 0, sizeof(*pj));
        pj->src_ddr       = src_ddr;
        pj->src_bytes     = src_bytes;
        pj->subtest       = 1u;
        pj->ctrl_flags    = ctrl_flags;
        pj->bw_iters      = 1u;
        pj->timeout_ticks = timeout_ticks;
        g_ctx.job_kind    = JOB_KIND_UDMA_PROBE;

        uint64_t c0 = read_upcycle();
        uint64_t t0 = read_utimer();
        dispatch_current_job();
        uint64_t t1 = read_utimer();
        uint64_t c1 = read_upcycle();

        udma_probe_test_t *tr = &rep->tests[1];
        tr->dm_status      = pj->dm_status_acc;
        tr->timeout_flag   = pj->timeout_acc;
        tr->bytes          = (uint64_t)nt * 8192ULL;
        tr->cycles         = c1 - c0;
        tr->utimer_ticks   = t1 - t0;
        tr->mismatch_count = pj->mismatch_acc;
        tr->first_bad_off  = pj->first_bad_off;
        tr->pass = (pj->timeout_acc == 0u && pj->err_acc == 0u && pj->mismatch_acc == 0u) ? 1u : 0u;
        if (pj->timeout_acc == 0u && pj->err_acc == 0u) {
            if (pj->dstate_all_fail == 0u && pj->dstate_any_set != 0u) dstate_mask |= (1ULL << 1);
            if (pj->dstate_any_set != 0u) dstate_mask |= (1ULL << 5);
            dstate_mask |= ((uint64_t)(pj->dstate_tid_bits & 0xFFu)) << 16;
        }
        if (pj->timeout_acc != 0u || pj->err_acc != 0u) {
            __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
            fatal_trip = 1u;
        }
    }

    // Subtest 2: 2D strided copy (4T x 16 rows x 128 B, src_stride=256 -> dst_stride=128)
    if (!fatal_trip && run_2d && src_bytes >= nt * 4096u) {
        udma_probe_job_t *pj = &g_ctx.udma_probe_job;
        __builtin_memset(pj, 0, sizeof(*pj));
        pj->src_ddr       = src_ddr;
        pj->src_bytes     = src_bytes;
        pj->subtest       = 2u;
        pj->ctrl_flags    = ctrl_flags;
        pj->bw_iters      = 1u;
        pj->timeout_ticks = timeout_ticks;
        g_ctx.job_kind    = JOB_KIND_UDMA_PROBE;

        uint64_t c0 = read_upcycle();
        uint64_t t0 = read_utimer();
        dispatch_current_job();
        uint64_t t1 = read_utimer();
        uint64_t c1 = read_upcycle();

        udma_probe_test_t *tr = &rep->tests[2];
        tr->dm_status      = pj->dm_status_acc;
        tr->timeout_flag   = pj->timeout_acc;
        tr->bytes          = (uint64_t)nt * 2048ULL;
        tr->cycles         = c1 - c0;
        tr->utimer_ticks   = t1 - t0;
        tr->mismatch_count = pj->mismatch_acc;
        tr->first_bad_off  = pj->first_bad_off;
        tr->pass = (pj->timeout_acc == 0u && pj->err_acc == 0u && pj->mismatch_acc == 0u) ? 1u : 0u;
        if (pj->timeout_acc == 0u && pj->err_acc == 0u) {
            if (pj->dstate_all_fail == 0u && pj->dstate_any_set != 0u) dstate_mask |= (1ULL << 2);
            if (pj->dstate_any_set != 0u) dstate_mask |= (1ULL << 6);
            dstate_mask |= ((uint64_t)(pj->dstate_tid_bits & 0xFFu)) << 24;
        }
        if (pj->timeout_acc != 0u || pj->err_acc != 0u) {
            __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
            fatal_trip = 1u;
        }
    }

    // Subtest 3: 1D large DDR->VTCM throughput (~1 MB across 4 threads x bw_iters) + full byte verification
    if (!fatal_trip) {
        uint32_t chunk_len = src_bytes / nt;
        if (chunk_len > UDMA_THR_BUF_BYTES) chunk_len = UDMA_THR_BUF_BYTES;
        chunk_len &= ~127u;

        // Pre-poison VTCM destination outside the timed window so verification is 100% honest
        for (uint32_t t = 0u; t < nt; t++) {
            __builtin_memset(g_ctx.udma_buf_vtcm + (size_t)t * UDMA_THR_BUF_BYTES, 0x5A, chunk_len);
        }

        udma_probe_job_t *pj = &g_ctx.udma_probe_job;
        __builtin_memset(pj, 0, sizeof(*pj));
        pj->src_ddr       = src_ddr;
        pj->src_bytes     = src_bytes;
        pj->subtest       = 3u;
        pj->ctrl_flags    = ctrl_flags;
        pj->bw_iters      = bw_iters;
        pj->timeout_ticks = timeout_ticks;
        g_ctx.job_kind    = JOB_KIND_UDMA_PROBE;

        uint64_t c0 = read_upcycle();
        uint64_t t0 = read_utimer();
        dispatch_current_job();
        uint64_t t1 = read_utimer();
        uint64_t c1 = read_upcycle();

        uint64_t bad = 0u;
        uint64_t first_bad = 0u;
        if (pj->timeout_acc == 0u && pj->err_acc == 0u) {
            if (pj->dstate_all_fail == 0u && pj->dstate_any_set != 0u) dstate_mask |= (1ULL << 3);
            if (pj->dstate_any_set != 0u) dstate_mask |= (1ULL << 7);
            dstate_mask |= ((uint64_t)(pj->dstate_tid_bits & 0xFFu)) << 32;
            for (uint32_t t = 0u; t < nt; t++) {
                const uint8_t *dst_t = g_ctx.udma_buf_vtcm + (size_t)t * UDMA_THR_BUF_BYTES;
                uint32_t base_off = t * chunk_len;
                for (uint32_t i = 0u; i < chunk_len; i++) {
                    if (dst_t[i] != udma_probe_pattern_byte(base_off + i)) {
                        if (bad == 0u) first_bad = (uint64_t)(base_off + i);
                        bad++;
                    }
                }
            }
        } else {
            __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
        }

        udma_probe_test_t *tr = &rep->tests[3];
        tr->dm_status      = pj->dm_status_acc;
        tr->timeout_flag   = pj->timeout_acc;
        tr->bytes          = (uint64_t)nt * (uint64_t)chunk_len * (uint64_t)bw_iters;
        tr->cycles         = c1 - c0;
        tr->utimer_ticks   = t1 - t0;
        tr->mismatch_count = bad;
        tr->first_bad_off  = first_bad;
        tr->pass = (pj->timeout_acc == 0u && pj->err_acc == 0u && bad == 0u && chunk_len > 0u) ? 1u : 0u;
    }

    hvx_leave(locked);

    // Mark DSP-side g_udma_ok if the core 1D chained + 1 MB throughput checks passed without tripping g_udma_disabled.
    uint32_t ok = (rep->tests[0].pass == 1u && rep->tests[3].pass == 1u
                   && __atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) == 0u) ? 1u : 0u;
    __atomic_store_n(&g_udma_ok, ok, __ATOMIC_RELEASE);

    rep->overall_pass   = ok;
    rep->g_udma_ok_val  = __atomic_load_n(&g_udma_ok, __ATOMIC_ACQUIRE);
    rep->g_udma_dis_val = __atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE);
    rep->dstate_mask    = dstate_mask;
    return 0;
}

// Method 21: Fused Gate+Up+(GeGLU/SwiGLU)+Quant Benchmark & Oracle (Q4_G32 & Q3_G32, l2fetch vs UDMA!)
// in[0]: gate_buf
// in[1]: up_buf
// in[2]: x[cols] f32
// in[3]: uint32_t[9] { rows, cols, hi1_off, sc_off, is_q3, is_silu, dst_is_q3, iters, udma_mode }
// out[0]: y_deq[rows] f32 (dequantized quantized-GLU output from active bank for exact verification!)
// out[1]: uint64_t[4] { cycles, utimer_ticks, total_weight_bytes * iters, packed_udma_stats }
static int op_glu_bench(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 4 || n_out < 2) return -1;
    if (pra[3].buf.nLen < 36u || pra[n_in + 1].buf.nLen < 32u) return -2;
    const uint32_t *p = (const uint32_t *)pra[3].buf.pv;
    uint32_t rows      = p[0];
    uint32_t cols      = p[1];
    uint32_t hi1_off   = p[2];
    uint32_t sc_off    = p[3];
    uint32_t is_q3     = p[4];
    uint32_t is_silu   = p[5];
    uint32_t dst_is_q3 = p[6];
    uint32_t iters     = p[7] ? p[7] : 1u;
    uint32_t udma_mode = p[8];
    if (rows == 0u || (rows & 31u) != 0u || rows > 16384u) return -3;
    if (is_q3 ? (cols < 512u || cols > 16384u || (cols & 511u) != 0u)
              : (cols < 256u || cols > 16384u || (cols & 255u) != 0u)) return -4;

    const uint8_t *gate_base = (const uint8_t *)pra[0].buf.pv;
    const uint8_t *up_base   = (const uint8_t *)pra[1].buf.pv;
    const float *x           = (const float *)pra[2].buf.pv;
    float *y_deq             = (float *)pra[n_in].buf.pv;
    uint64_t *stats          = (uint64_t *)pra[n_in + 1].buf.pv;

    int locked = 0;
    locked = hvx_enter();

    uint32_t udma_status_acc = 0u;
    uint32_t udma_flags_acc  = 0u;
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    uint32_t dst_dtype = dst_is_q3 ? MAT_DTYPE_Q3_G32 : MAT_DTYPE_Q4_G32;
    for (uint32_t it = 0u; it < iters; it++) {
        if (is_q3) {
            dispatch_quant_q3_act(x, cols);
            dispatch_q3_gemv_glu_quant_common(
                gate_base, gate_base + hi1_off, (const uint16_t *)(gate_base + sc_off),
                up_base,   up_base + hi1_off,   (const uint16_t *)(up_base + sc_off),
                rows, cols, is_silu, dst_dtype, 0u, udma_mode, &udma_status_acc, &udma_flags_acc
            );
        } else {
            dispatch_quant_act(x, cols);
            dispatch_q4_gemv_glu_quant_common(
                gate_base, (const uint16_t *)(gate_base + sc_off),
                up_base,   (const uint16_t *)(up_base + sc_off),
                rows, cols, is_silu, dst_dtype, 0u, udma_mode, &udma_status_acc, &udma_flags_acc
            );
        }
    }
    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    hvx_leave(locked);

    // Unpack active quantized bank to f32 for exact verification outside timing window!
    uint32_t n_groups = rows >> 5;
    if (dst_is_q3) {
        for (uint32_t g = 0u; g < n_groups; g++) {
            float sc = 2.0f * f16_bits_to_f32(g_ctx.x_q3_sc_hf[g]);
            for (uint32_t q = 0u; q < 4u; q++) {
                const int8_t *src = g_ctx.x_q3[q] + (g << 3);
                for (uint32_t j = 0u; j < 8u; j++) {
                    y_deq[(g << 5) + (q << 3) + j] = (float)src[j] * sc;
                }
            }
        }
    } else {
        for (uint32_t g = 0u; g < n_groups; g++) {
            float sc = g_ctx.x_sc_f32[g];
            const int8_t *lo = g_ctx.x_lo + (g << 4);
            const int8_t *hi = g_ctx.x_hi + (g << 4);
            for (uint32_t j = 0u; j < 16u; j++) {
                y_deq[(g << 5) + j]       = (float)lo[j] * sc;
                y_deq[(g << 5) + 16u + j] = (float)hi[j] * sc;
            }
        }
    }

    uint64_t mat_bytes = is_q3
        ? (2ULL * (uint64_t)rows * (uint64_t)((cols >> 2) + (cols >> 3) + ((cols >> 5) << 1)))
        : (2ULL * (uint64_t)rows * (uint64_t)((cols >> 1) + ((cols >> 5) << 1)));
    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = mat_bytes * (uint64_t)iters;
    stats[3] = udma_pack_stats(udma_status_acc, udma_flags_acc);
    return 0;
}

// Method 22: Pure-HVX FWHT (B = 64 or 128) Oracle & Benchmark!
// in[0]: x[batch * cols] f32
// in[1]: uint32_t[4] { cols, had_log2, batch, iters }
// out[0]: y[batch * cols] f32
// out[1]: uint64_t[4] { cycles, utimer_ticks, total_bytes * iters, batch }
static int op_fwht_bench(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 2 || n_out < 2) return -1;
    if (pra[1].buf.nLen < 16u || pra[n_in + 1].buf.nLen < 32u) return -2;
    const uint32_t *p = (const uint32_t *)pra[1].buf.pv;
    uint32_t cols     = p[0];
    uint32_t had_log2 = p[1];
    uint32_t batch    = p[2] ? p[2] : 1u;
    uint32_t iters    = p[3] ? p[3] : 1u;
    if ((had_log2 != 0u && had_log2 != 6u && had_log2 != 7u) || cols == 0u) return -3;
    uint32_t blk = had_log2 ? (1u << had_log2) : 32u;
    if ((cols & (blk - 1u)) != 0u) return -3;

    const float *x = (const float *)pra[0].buf.pv;
    float *y = (float *)pra[n_in].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 1].buf.pv;

    int locked = 0;
    locked = hvx_enter();
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    for (uint32_t it = 0; it < iters; it++) {
        dispatch_fwht_f32(x, y, cols, batch, had_log2);
    }
    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    hvx_leave(locked);

    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = (uint64_t)cols * (uint64_t)batch * 4ULL * (uint64_t)iters;
    stats[3] = batch;
    return 0;
}

// Method 23: Pure-HVX Q2_G32 / Q2_G64 Trunk GEMV (batch==1) & Batched GEMM (batch=2..32) + FWHT Oracle & Benchmark!
// in[0]: mat_buf (or 4B dummy if dsp_va != 0)
// in[1]: x[batch * cols] f32
// in[2]: uint32_t[8] { rows, cols, sc_off, is_g64, had_log2, batch, iters, dsp_va }
// out[0]: y[batch * rows] f32
// out[1]: uint64_t[4] { cycles, utimer_ticks, total_weight_bytes * iters, batch }
static int op_q2_trunk_bench(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 3 || n_out < 2) return -1;
    if (pra[2].buf.nLen < 20u || pra[n_in + 1].buf.nLen < 32u) return -2;
    const uint32_t *p = (const uint32_t *)pra[2].buf.pv;
    uint32_t rows     = p[0];
    uint32_t cols     = p[1];
    uint32_t sc_off   = p[2];
    uint32_t is_g64   = p[3];
    uint32_t had_log2 = p[4];
    uint32_t batch    = (pra[2].buf.nLen >= 24u && p[5] > 0u) ? p[5] : 1u;
    uint32_t iters    = (pra[2].buf.nLen >= 28u && p[6] > 0u) ? p[6] : 1u;
    uint32_t dsp_va   = (pra[2].buf.nLen >= 32u) ? p[7] : 0u;
    uint32_t moe_mode = (pra[2].buf.nLen >= 36u) ? p[8] : 0u;
    if (rows == 0u || cols < 512u || cols > 16384u || (cols & 511u) != 0u || batch > MAX_PREFILL_B) return -3;
    if (had_log2 != 0u && had_log2 != 6u && had_log2 != 7u) return -3;
    if (moe_mode != 0u && (batch > 4u || cols > 2048u)) return -3;

    const uint8_t *w_base = dsp_va ? (const uint8_t *)(uintptr_t)dsp_va : (const uint8_t *)pra[0].buf.pv;
    const float *x = (const float *)pra[1].buf.pv;
    float *y = (float *)pra[n_in].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 1].buf.pv;
    uint32_t dtype = is_g64 ? MAT_DTYPE_Q2_G64 : MAT_DTYPE_Q2_G32;
    uint32_t qmask = qmask_for_dtype(dtype);

    int locked = 0;
    locked = hvx_enter();
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    for (uint32_t it = 0; it < iters; it++) {
        if (moe_mode != 0u) {
            uint8_t *qtab = g_l2_scratch;
            if (!is_g64) {
                q2g32_act_view_t views[4];
                for (uint32_t t = 0; t < batch; t++) {
                    uint8_t *slot = qtab + (size_t)t * 2560u;
                    quantize_act_q2g32_had(
                        x + (size_t)t * cols, cols, had_log2,
                        (int8_t *)(slot +    0u), (int8_t *)(slot +  512u),
                        (int8_t *)(slot + 1024u), (int8_t *)(slot + 1536u),
                        (uint16_t *)(slot + 2048u), (int32_t *)(slot + 2176u)
                    );
                    views[t].x0   = (const HVX_Vector *)(slot +    0u);
                    views[t].x1   = (const HVX_Vector *)(slot +  512u);
                    views[t].x2   = (const HVX_Vector *)(slot + 1024u);
                    views[t].x3   = (const HVX_Vector *)(slot + 1536u);
                    views[t].xsc  = (const HVX_Vector *)(slot + 2048u);
                    views[t].xsum = (const HVX_Vector *)(slot + 2176u);
                }
                g_ctx.job_kind = JOB_KIND_Q2G_MOE_ROWS_B;
                g_ctx.q2g_rows_b_job.qs_all = w_base;
                g_ctx.q2g_rows_b_job.sc_all = (const uint16_t *)(w_base + sc_off);
                g_ctx.q2g_rows_b_job.rows = rows;
                g_ctx.q2g_rows_b_job.cols = cols;
                g_ctx.q2g_rows_b_job.m = batch;
                g_ctx.q2g_rows_b_job.is_g64 = 0u;
                g_ctx.q2g_rows_b_job.views = views;
                for (uint32_t t = 0; t < batch; t++) g_ctx.q2g_rows_b_job.out_ptrs[t] = y + (size_t)t * rows;
                dispatch_current_job();
            } else {
                q2g64_act_view_t views[4];
                for (uint32_t t = 0; t < batch; t++) {
                    uint8_t *slot = qtab + (size_t)t * 2560u;
                    hvx_quantize_act_q2g64_range(
                        x + (size_t)t * cols, NULL, 0u, had_log2, 0u, cols >> 9,
                        (HVX_Vector *)(slot +    0u), (HVX_Vector *)(slot +  512u),
                        (HVX_Vector *)(slot + 1024u), (HVX_Vector *)(slot + 1536u),
                        (uint16_t *)(slot + 2048u), (int32_t *)(slot + 2176u), (int32_t *)(slot + 2304u)
                    );
                    hvx_quantize_act_q2g64_pad_tail(
                        cols, (uint16_t *)(slot + 2048u), (int32_t *)(slot + 2176u), (int32_t *)(slot + 2304u)
                    );
                    views[t].x0  = (const HVX_Vector *)(slot +    0u);
                    views[t].x1  = (const HVX_Vector *)(slot +  512u);
                    views[t].x2  = (const HVX_Vector *)(slot + 1024u);
                    views[t].x3  = (const HVX_Vector *)(slot + 1536u);
                    views[t].xsc = (const HVX_Vector *)(slot + 2048u);
                    views[t].xse = (const HVX_Vector *)(slot + 2176u);
                    views[t].xso = (const HVX_Vector *)(slot + 2304u);
                }
                g_ctx.job_kind = JOB_KIND_Q2G_MOE_ROWS_B;
                g_ctx.q2g_rows_b_job.qs_all = w_base;
                g_ctx.q2g_rows_b_job.sc_all = (const uint16_t *)(w_base + sc_off);
                g_ctx.q2g_rows_b_job.rows = rows;
                g_ctx.q2g_rows_b_job.cols = cols;
                g_ctx.q2g_rows_b_job.m = batch;
                g_ctx.q2g_rows_b_job.is_g64 = 1u;
                g_ctx.q2g_rows_b_job.views = views;
                for (uint32_t t = 0; t < batch; t++) g_ctx.q2g_rows_b_job.out_ptrs[t] = y + (size_t)t * rows;
                dispatch_current_job();
            }
        } else if (batch == 1u) {
            dispatch_quant_act_ex(x, cols, qmask, had_log2);
            dispatch_mat_gemv(dtype, w_base, NULL, (const uint16_t *)(w_base + sc_off), rows, cols, y);
        } else {
            dispatch_quant_xb_ex(x, batch, cols, qmask, had_log2);
            dispatch_mat_gemm_b(dtype, w_base, NULL, (const uint16_t *)(w_base + sc_off), rows, cols, batch, y);
        }
    }
    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    hvx_leave(locked);

    uint64_t sc_bytes_row = is_g64 ? ((cols >> 6) << 1) : ((cols >> 5) << 1);
    uint64_t mat_bytes = (uint64_t)rows * ((uint64_t)(cols >> 2) + sc_bytes_row);
    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = mat_bytes * (uint64_t)iters;
    stats[3] = batch;
    return 0;
}

// Method 24: Fused Q2_G32 / Q2_G64 Gate + Up + GeGLU/SwiGLU + FWHT + Quant + Down Oracle & Benchmark!
// in[0]: gate_buf, in[1]: up_buf, in[2]: down_buf, in[3]: x[hs] f32
// in[4]: uint32_t[10] { inter, hs, gate_sc_off, up_sc_off, down_sc_off, is_g64, is_silu, gu_had_log2, down_had_log2, iters }
// out[0]: y[hs] f32
// out[1]: uint64_t[4] { cycles, utimer_ticks, total_weight_bytes * iters, 0 }
static int op_q2_glu_bench(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 5 || n_out < 2) return -1;
    if (pra[4].buf.nLen < 36u || pra[n_in + 1].buf.nLen < 32u) return -2;
    const uint32_t *p = (const uint32_t *)pra[4].buf.pv;
    uint32_t inter       = p[0];
    uint32_t hs          = p[1];
    uint32_t gate_sc_off = p[2];
    uint32_t up_sc_off   = p[3];
    uint32_t down_sc_off = p[4];
    uint32_t is_g64      = p[5];
    uint32_t is_silu     = p[6];
    uint32_t gu_had      = p[7];
    uint32_t dn_had      = p[8];
    uint32_t iters       = (pra[4].buf.nLen >= 40u && p[9] > 0u) ? p[9] : 1u;
    if (inter < 512u || hs < 512u || (inter & 511u) != 0u || (hs & 511u) != 0u) return -3;

    const uint8_t *gate_b = (const uint8_t *)pra[0].buf.pv;
    const uint8_t *up_b   = (const uint8_t *)pra[1].buf.pv;
    const uint8_t *down_b = (const uint8_t *)pra[2].buf.pv;
    const float *x = (const float *)pra[3].buf.pv;
    float *y = (float *)pra[n_in].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 1].buf.pv;
    uint32_t dtype = is_g64 ? MAT_DTYPE_Q2_G64 : MAT_DTYPE_Q2_G32;
    uint32_t qmask = qmask_for_dtype(dtype);

    int locked = 0;
    locked = hvx_enter();
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    for (uint32_t it = 0; it < iters; it++) {
        dispatch_quant_act_ex(x, hs, qmask, gu_had);
        dispatch_q2_gemv_glu_quant(
            gate_b, (const uint16_t *)(gate_b + gate_sc_off),
            up_b,   (const uint16_t *)(up_b   + up_sc_off),
            inter, hs, is_g64, is_silu, dtype, dn_had
        );
        dispatch_mat_gemv(dtype, down_b, NULL, (const uint16_t *)(down_b + down_sc_off), hs, inter, y);
    }
    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    hvx_leave(locked);

    uint64_t b_gu = (uint64_t)inter * ((uint64_t)(hs >> 2) + (is_g64 ? ((hs >> 6) << 1) : ((hs >> 5) << 1)));
    uint64_t b_dn = (uint64_t)hs * ((uint64_t)(inter >> 2) + (is_g64 ? ((inter >> 6) << 1) : ((inter >> 5) << 1)));
    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = (2ULL * b_gu + b_dn) * (uint64_t)iters;
    stats[3] = 0;
    return 0;
}

// Method 25: Fast L2-hot readback of Gemma 4 MTP KV slots (last non-shared sliding & full layers)
// Avoids flushing the entire 100+ MB KV cache buffer on every verify/decode step.
// in[0]: uint32_t[14..15] { kv_dsp_va, sw_k_off, sw_v_off, sw_n_kv, sw_hd, sw_cap,
//                           fl_k_off, fl_v_off, fl_n_kv, fl_hd, fl_cap, from, to, sw_phys_start,
//                           [kv_format (optional; omitted -> KV_FMT_F16)] }
// out[0]:
//   KV_FMT_F16: raw Vhf FP16 bytes [sw_k, sw_v, fl_k, fl_v], each [slot_idx][head][hd * 2B].
//   KV_FMT_Q8 : raw Q8_G32 bytes [sw_k, sw_v, fl_k, fl_v], each [slot_idx][head] laid out as
//               i8 q[hd] immediately followed by u16 sc[hd/32] (row_bytes = hd + hd/16).
static int op_read_gemma4_mtp_kv(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 1u || n_out < 1u) return -1;
    if (pra[0].buf.nLen < 14u * sizeof(uint32_t)) return -2;
    const uint32_t *p = (const uint32_t *)pra[0].buf.pv;
    uint32_t kv_va   = p[0];
    uint32_t sw_k    = p[1];
    uint32_t sw_v    = p[2];
    uint32_t sw_n_kv = p[3];
    uint32_t sw_hd   = p[4];
    uint32_t sw_cap  = p[5];
    uint32_t fl_k    = p[6];
    uint32_t fl_v    = p[7];
    uint32_t fl_n_kv = p[8];
    uint32_t fl_hd   = p[9];
    uint32_t fl_cap  = p[10];
    uint32_t from    = p[11];
    uint32_t to      = p[12];
    uint32_t phys_start = p[13];
    uint32_t kv_fmt  = (pra[0].buf.nLen >= 15u * sizeof(uint32_t)) ? p[14] : KV_FMT_F16;
    if (kv_fmt != KV_FMT_F16 && kv_fmt != KV_FMT_Q8) return -2;
    if (kv_va == 0u || sw_cap == 0u || fl_cap == 0u || to < from || to > fl_cap || phys_start >= sw_cap) return -3;
    if (kv_fmt == KV_FMT_Q8 && (!kv_q8_valid_hd(sw_hd) || !kv_q8_valid_hd(fl_hd))) return -3;
    uint32_t n_slots = to - from;
    if (n_slots == 0u) return 0;

    uint64_t sw_row_b = (kv_fmt == KV_FMT_Q8) ? ((uint64_t)sw_hd + ((uint64_t)sw_hd >> 4)) : ((uint64_t)sw_hd * 2u);
    uint64_t fl_row_b = (kv_fmt == KV_FMT_Q8) ? ((uint64_t)fl_hd + ((uint64_t)fl_hd >> 4)) : ((uint64_t)fl_hd * 2u);
    uint64_t sw_tot   = (uint64_t)n_slots * (uint64_t)sw_n_kv * sw_row_b;
    uint64_t fl_tot   = (uint64_t)n_slots * (uint64_t)fl_n_kv * fl_row_b;
    uint64_t need_b   = 2u * (sw_tot + fl_tot);
    if ((uint64_t)pra[n_in].buf.nLen < need_b) return -4;

    const uint8_t *kv_base = (const uint8_t *)(uintptr_t)kv_va;
    uint8_t *dst = (uint8_t *)pra[n_in].buf.pv;

    if (kv_fmt == KV_FMT_Q8) {
        size_t sw_sc_off = kv_q8_scale_offset(sw_n_kv, sw_cap, sw_hd);
        size_t fl_sc_off = kv_q8_scale_offset(fl_n_kv, fl_cap, fl_hd);
        size_t sw_sc_row_b = (size_t)(sw_hd >> 5) * 2u;
        size_t fl_sc_row_b = (size_t)(fl_hd >> 5) * 2u;
        // 1. Sliding K and V
        for (uint32_t is_v = 0u; is_v < 2u; is_v++) {
            const uint8_t *base = kv_base + (is_v ? sw_v : sw_k);
            const uint8_t *sc_base = base + sw_sc_off;
            uint32_t phys = phys_start;
            for (uint32_t s = 0u; s < n_slots; s++) {
                for (uint32_t h = 0u; h < sw_n_kv; h++) {
                    size_t idx = (size_t)h * sw_cap + phys;
                    __builtin_memcpy(dst, base + idx * sw_hd, (size_t)sw_hd);
                    dst += (size_t)sw_hd;
                    __builtin_memcpy(dst, sc_base + idx * sw_sc_row_b, sw_sc_row_b);
                    dst += sw_sc_row_b;
                }
                if (++phys == sw_cap) phys = 0u;
            }
        }
        // 2. Full K and V
        for (uint32_t is_v = 0u; is_v < 2u; is_v++) {
            const uint8_t *base = kv_base + (is_v ? fl_v : fl_k);
            const uint8_t *sc_base = base + fl_sc_off;
            for (uint32_t s = 0u; s < n_slots; s++) {
                uint32_t phys = from + s;
                for (uint32_t h = 0u; h < fl_n_kv; h++) {
                    size_t idx = (size_t)h * fl_cap + phys;
                    __builtin_memcpy(dst, base + idx * fl_hd, (size_t)fl_hd);
                    dst += (size_t)fl_hd;
                    __builtin_memcpy(dst, sc_base + idx * fl_sc_row_b, fl_sc_row_b);
                    dst += fl_sc_row_b;
                }
            }
        }
        return 0;
    }

    // 1. Sliding K and V (head-major [h][phys][hd*2], ring-wrapped mod sw_cap)
    for (uint32_t is_v = 0u; is_v < 2u; is_v++) {
        const uint8_t *base = kv_base + (is_v ? sw_v : sw_k);
        size_t head_stride = (size_t)sw_cap * (size_t)sw_row_b;
        uint32_t phys = phys_start;
        for (uint32_t s = 0u; s < n_slots; s++) {
            for (uint32_t h = 0u; h < sw_n_kv; h++) {
                const uint8_t *src = base + (size_t)h * head_stride + (size_t)phys * (size_t)sw_row_b;
                __builtin_memcpy(dst, src, (size_t)sw_row_b);
                dst += (size_t)sw_row_b;
            }
            if (++phys == sw_cap) phys = 0u;
        }
    }

    // 2. Full K and V (head-major [h][p][hd*2], linear)
    for (uint32_t is_v = 0u; is_v < 2u; is_v++) {
        const uint8_t *base = kv_base + (is_v ? fl_v : fl_k);
        size_t head_stride = (size_t)fl_cap * (size_t)fl_row_b;
        for (uint32_t s = 0u; s < n_slots; s++) {
            uint32_t phys = from + s;
            for (uint32_t h = 0u; h < fl_n_kv; h++) {
                const uint8_t *src = base + (size_t)h * head_stride + (size_t)phys * (size_t)fl_row_b;
                __builtin_memcpy(dst, src, (size_t)fl_row_b);
                dst += (size_t)fl_row_b;
            }
        }
    }

    return 0;
}

// Method 26: Q2_G32 / Q2_G64 MoE Experts Old-vs-New Benchmark & Bit-Exact Canary Verifier.
// in[0]: exp_pool (rpcmem, num_pool_experts * (gate_bytes + up_bytes + down_bytes))
// in[1]: x[hs] f32
// in[2]: uint32_t[42] { is_g64, hs, inter, top_k, exps_had_log2, gate_bytes, up_bytes, down_bytes,
//                       num_pool_experts, iters, exp_slot[0..16], top_w_bits[0..16] }
// out[0]: optional float[16 * hs] (new kernel verification-pass slot outputs if nLen >= 16*hs*4)
// out[1]: uint64_t[8] { old_ticks, new_ticks, diff_words, canary_status,
//                       total_weight_bytes, first_diff_info, old_cycles, new_cycles }
static uint32_t s_q2e_bench_out[32u + 16u * 2048u + 32u] __attribute__((aligned(128)));
static uint32_t s_q2e_bench_ref[16u * 2048u] __attribute__((aligned(128)));
static uint32_t s_q2e_bench_w[32u + 16u + 32u] __attribute__((aligned(128)));
static uint32_t s_q2e_bench_w_ref[16u] __attribute__((aligned(128)));

static int op_q2_experts_bench(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 3u || n_out < 2u) return -1;
    if (pra[2].buf.nLen < 42u * sizeof(uint32_t) || pra[n_in + 1u].buf.nLen < 8u * sizeof(uint64_t)) return -2;

    const uint32_t *p = (const uint32_t *)pra[2].buf.pv;
    uint32_t is_g64           = p[0];
    uint32_t hs               = p[1];
    uint32_t inter            = p[2];
    uint32_t top_k            = p[3];
    uint32_t exps_had_log2    = p[4];
    uint32_t gate_bytes       = p[5];
    uint32_t up_bytes         = p[6];
    uint32_t down_bytes       = p[7];
    uint32_t num_pool_experts = p[8];
    uint32_t iters            = p[9] > 0u ? p[9] : 1u;

    if (hs < 512u || hs > 2048u || (hs & 511u) != 0u) return -3;
    if (inter < 512u || inter > 1024u || (inter & 511u) != 0u) return -3;
    if (top_k == 0u || top_k > 16u || num_pool_experts == 0u) return -3;
    if ((gate_bytes & 127u) != 0u || (up_bytes & 127u) != 0u || (down_bytes & 127u) != 0u) return -3;
    if (pra[1].buf.nLen < (size_t)hs * sizeof(float)) return -3;

    uint64_t exp_stride = (uint64_t)gate_bytes + (uint64_t)up_bytes + (uint64_t)down_bytes;
    if (exp_stride == 0u || exp_stride * (uint64_t)num_pool_experts > (uint64_t)pra[0].buf.nLen) return -4;

    uint32_t active_slot_mask = 0u;
    for (uint32_t k = 0; k < top_k; k++) {
        uint32_t sl = p[10u + k];
        if (sl >= 16u || (active_slot_mask & (1u << sl))) return -5;
        active_slot_mask |= (1u << sl);
    }

    const uint8_t *pool_base = (const uint8_t *)pra[0].buf.pv;
    const float *x = (const float *)pra[1].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 1u].buf.pv;

    const uint32_t CANARY_OUT = 0xA5C35A3Cu;
    const uint32_t CANARY_SCR = 0xC0FFEE42u;
    const uint32_t out_total = 32u + 16u * 2048u + 32u;
    const uint32_t w_total = 32u + 16u + 32u;
    uint32_t saved_fast = g_q2_experts_fast;
    uint64_t canary_status = 0ULL;
    uint64_t diff_words = 0ULL;
    uint64_t first_diff_info = ~0ULL;

    int locked = 0;
    locked = hvx_enter();

    // 1. Verification pass: run old (fast=0) then new (fast=1) with output & scratch canaries.
    for (uint32_t pass = 0u; pass < 2u; pass++) {
        for (uint32_t i = 0; i < out_total; i++) s_q2e_bench_out[i] = CANARY_OUT;
        for (uint32_t i = 0; i < w_total; i++) s_q2e_bench_w[i] = CANARY_OUT;
        for (uint32_t t = 0; t < g_ctx.n_threads; t++) {
            uint32_t *gb = (uint32_t *)g_q4_thr_gate[t];
            uint32_t *ub = (uint32_t *)g_q4_thr_up[t];
            for (uint32_t i = inter; i < 1024u; i++) {
                gb[i] = CANARY_SCR;
                ub[i] = CANARY_SCR;
            }
        }

        if (is_g64) {
            hvx_quantize_act_q2g64_range(
                x, NULL, 0u, exps_had_log2, 0u, hs >> 9,
                (HVX_Vector *)g_ctx.x_q2g64[0], (HVX_Vector *)g_ctx.x_q2g64[1],
                (HVX_Vector *)g_ctx.x_q2g64[2], (HVX_Vector *)g_ctx.x_q2g64[3],
                g_ctx.x_q2g64_sc_hf, g_ctx.x_q2g64_sum_even_x3, g_ctx.x_q2g64_sum_odd_x3
            );
            hvx_quantize_act_q2g64_pad_tail(hs, g_ctx.x_q2g64_sc_hf, g_ctx.x_q2g64_sum_even_x3, g_ctx.x_q2g64_sum_odd_x3);
            g_ctx.job_kind = JOB_KIND_Q2G64_EXPERTS;
        } else {
            quantize_act_q2g32_had(
                x, hs, exps_had_log2,
                g_x_q2g[0], g_x_q2g[1], g_x_q2g[2], g_x_q2g[3], g_x_q2g_sc_hf, g_x_q2g_sum_x3
            );
            g_ctx.job_kind = JOB_KIND_Q2G32_EXPERTS;
        }

        g_ctx.q2k_job.top_k = top_k;
        g_ctx.q2k_job.hs = hs;
        g_ctx.q2k_job.inter = inter;
        g_ctx.q2k_job.gate_bytes = gate_bytes;
        g_ctx.q2k_job.up_bytes = up_bytes;
        g_ctx.q2k_job.gate_is_q4k = is_g64 ? 3u : 2u;
        g_ctx.q2k_job.up_is_q4k = is_g64 ? 3u : 2u;
        g_ctx.q2k_job.down_is_q4k = is_g64 ? 3u : 2u;
        g_ctx.q2k_job.exps_had_log2 = exps_had_log2;
        g_ctx.q2k_job.exp_out_base = (float *)(s_q2e_bench_out + 32u);
        g_ctx.q2k_job.exp_w_base = (float *)(s_q2e_bench_w + 32u);
        for (uint32_t k = 0u, e_idx = 0u; k < top_k; k++) {
            g_ctx.q2k_job.exp_dsp_va[k] = (uint32_t)(uintptr_t)(pool_base + (size_t)e_idx * (size_t)exp_stride);
            g_ctx.q2k_job.exp_slot[k] = (uint8_t)p[10u + k];
            union { uint32_t u; float f; } wf;
            wf.u = p[26u + k];
            g_ctx.q2k_job.top_w[k] = wf.f;
            if (++e_idx == num_pool_experts) e_idx = 0u;
        }

        g_q2_experts_fast = pass;
        dispatch_current_job();

        uint32_t bit_shift = pass * 4u;
        for (uint32_t i = 0; i < 32u; i++) {
            if (s_q2e_bench_out[i] != CANARY_OUT || s_q2e_bench_out[32u + 16u * 2048u + i] != CANARY_OUT) {
                canary_status |= (1ULL << (bit_shift + 0u));
            }
            if (s_q2e_bench_w[i] != CANARY_OUT || s_q2e_bench_w[32u + 16u + i] != CANARY_OUT) {
                canary_status |= (1ULL << (bit_shift + 2u));
            }
        }
        const uint32_t *out_w = s_q2e_bench_out + 32u;
        const uint32_t *w_w = s_q2e_bench_w + 32u;
        for (uint32_t s = 0; s < 16u; s++) {
            if (!(active_slot_mask & (1u << s))) {
                for (uint32_t r = 0; r < hs; r++) {
                    if (out_w[s * hs + r] != CANARY_OUT) canary_status |= (1ULL << (bit_shift + 1u));
                }
                if (w_w[s] != CANARY_OUT) canary_status |= (1ULL << (bit_shift + 2u));
            }
        }
        for (uint32_t i = 16u * hs; i < 16u * 2048u; i++) {
            if (out_w[i] != CANARY_OUT) canary_status |= (1ULL << (bit_shift + 1u));
        }
        for (uint32_t t = 0; t < g_ctx.n_threads; t++) {
            const uint32_t *gb = (const uint32_t *)g_q4_thr_gate[t];
            const uint32_t *ub = (const uint32_t *)g_q4_thr_up[t];
            for (uint32_t i = inter; i < 1024u; i++) {
                if (gb[i] != CANARY_SCR || ub[i] != CANARY_SCR) {
                    canary_status |= (1ULL << (bit_shift + 3u));
                }
            }
        }

        if (pass == 0u) {
            for (uint32_t i = 0; i < 16u * hs; i++) s_q2e_bench_ref[i] = out_w[i];
            for (uint32_t i = 0; i < 16u; i++) s_q2e_bench_w_ref[i] = w_w[i];
        } else {
            for (uint32_t s = 0; s < 16u; s++) {
                if (active_slot_mask & (1u << s)) {
                    for (uint32_t r = 0; r < hs; r++) {
                        uint32_t idx = s * hs + r;
                        if (out_w[idx] != s_q2e_bench_ref[idx]) {
                            if (diff_words == 0ULL) first_diff_info = ((uint64_t)s << 16) | (uint64_t)r;
                            diff_words++;
                        }
                    }
                    if (w_w[s] != s_q2e_bench_w_ref[s]) diff_words++;
                }
            }
            if (pra[n_in].buf.nLen >= (size_t)16u * hs * sizeof(float)) {
                __builtin_memcpy(pra[n_in].buf.pv, out_w, (size_t)16u * hs * sizeof(float));
            }
        }
    }

    // 2. Timed DDR benchmark passes: stream across num_pool_experts for old (fast=0) and new (fast=1).
    uint64_t old_ticks = 0ULL, new_ticks = 0ULL;
    uint64_t old_cycles = 0ULL, new_cycles = 0ULL;
    for (uint32_t pass = 0u; pass < 2u; pass++) {
        g_q2_experts_fast = pass;
        uint32_t e_idx = 0u;
        uint64_t c0 = read_upcycle();
        uint64_t t0 = read_utimer();
        for (uint32_t it = 0; it < iters; it++) {
            if (is_g64) {
                hvx_quantize_act_q2g64_range(
                    x, NULL, 0u, exps_had_log2, 0u, hs >> 9,
                    (HVX_Vector *)g_ctx.x_q2g64[0], (HVX_Vector *)g_ctx.x_q2g64[1],
                    (HVX_Vector *)g_ctx.x_q2g64[2], (HVX_Vector *)g_ctx.x_q2g64[3],
                    g_ctx.x_q2g64_sc_hf, g_ctx.x_q2g64_sum_even_x3, g_ctx.x_q2g64_sum_odd_x3
                );
                hvx_quantize_act_q2g64_pad_tail(hs, g_ctx.x_q2g64_sc_hf, g_ctx.x_q2g64_sum_even_x3, g_ctx.x_q2g64_sum_odd_x3);
                g_ctx.job_kind = JOB_KIND_Q2G64_EXPERTS;
            } else {
                quantize_act_q2g32_had(
                    x, hs, exps_had_log2,
                    g_x_q2g[0], g_x_q2g[1], g_x_q2g[2], g_x_q2g[3], g_x_q2g_sc_hf, g_x_q2g_sum_x3
                );
                g_ctx.job_kind = JOB_KIND_Q2G32_EXPERTS;
            }
            for (uint32_t k = 0; k < top_k; k++) {
                g_ctx.q2k_job.exp_dsp_va[k] = (uint32_t)(uintptr_t)(pool_base + (size_t)e_idx * (size_t)exp_stride);
                if (++e_idx == num_pool_experts) e_idx = 0u;
            }
            dispatch_current_job();
        }
        uint64_t t1 = read_utimer();
        uint64_t c1 = read_upcycle();
        if (pass == 0u) {
            old_ticks = t1 - t0;
            old_cycles = c1 - c0;
        } else {
            new_ticks = t1 - t0;
            new_cycles = c1 - c0;
        }
    }

    g_q2_experts_fast = saved_fast;
    hvx_leave(locked);

    stats[0] = old_ticks;
    stats[1] = new_ticks;
    stats[2] = diff_words;
    stats[3] = canary_status;
    stats[4] = exp_stride * (uint64_t)top_k * (uint64_t)iters;
    stats[5] = first_diff_info;
    stats[6] = old_cycles;
    stats[7] = new_cycles;
    return 0;
}

static uint32_t s_q4s_bench_out[32u + 8192u + 32u] __attribute__((aligned(128)));
static uint32_t s_q4s_bench_ref[8192u] __attribute__((aligned(128)));

// Method 28: Q4_G32 short-row DDR benchmark & bit-exactness verification.
// in[0]:  pool of num_pool distinct matrices (modes 0/1) or (gate, up) pairs (modes 2/3)
// in[1]:  x[cols] f32 input activation
// in[2]:  uint32_t[10] { mode, rows, cols, sc_off, mat_bytes, num_pool, iters, udma_mode_req, is_silu, reserved }
//         mode 0 = plain GEMV l2fetch, 1 = plain GEMV UDMA, 2 = fused GLU l2fetch, 3 = fused GLU UDMA
// out[0]: y[rows] f32 (new output; dequantized active bank for GLU)
// out[1]: uint64_t[8] { old_ticks, new_ticks, diff_words, canary_status, total_weight_bytes, first_diff_info, packed_udma_flags, new_cycles }
static int op_q4_short_bench(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 3u || n_out < 2u) return -1;
    if (pra[2].buf.nLen < 10u * sizeof(uint32_t) || pra[n_in + 1u].buf.nLen < 8u * sizeof(uint64_t)) return -2;

    const uint32_t *p = (const uint32_t *)pra[2].buf.pv;
    uint32_t mode          = p[0];
    uint32_t rows          = p[1];
    uint32_t cols          = p[2];
    uint32_t sc_off        = p[3];
    uint32_t mat_bytes     = p[4];
    uint32_t num_pool      = p[5];
    uint32_t iters         = p[6] > 0u ? p[6] : 1u;
    uint32_t udma_mode_req = p[7];
    uint32_t is_silu       = p[8];

    if (mode > 3u || rows == 0u || rows > 8192u) return -3;
    if (cols < 256u || cols > 16384u || (cols & 255u) != 0u) return -3;
    if (num_pool == 0u || mat_bytes == 0u || (mat_bytes & 127u) != 0u || sc_off >= mat_bytes) return -3;
    if ((mode == 2u || mode == 3u) && ((rows & 31u) != 0u || rows > 4096u)) return -3;
    if (pra[1].buf.nLen < (size_t)cols * sizeof(float)) return -3;

    uint32_t is_glu = (mode == 2u || mode == 3u) ? 1u : 0u;
    uint32_t is_udma = (mode == 1u || mode == 3u) ? 1u : 0u;
    uint64_t slot_stride = is_glu ? ((uint64_t)mat_bytes * 2ULL) : (uint64_t)mat_bytes;
    if (slot_stride * (uint64_t)num_pool > (uint64_t)pra[0].buf.nLen) return -4;

    uint32_t eff_udma_mode = is_udma ? (udma_mode_req ? udma_mode_req : (g_udma_default_mode ? g_udma_default_mode : 1u)) : 0u;

    const uint8_t *pool_base = (const uint8_t *)pra[0].buf.pv;
    const float *x = (const float *)pra[1].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 1u].buf.pv;

    const uint32_t CANARY_OUT = 0xA5C35A3Cu;
    const uint32_t CANARY_GLU = 0x5A3CA5C3u;
    const uint8_t  CANARY_B   = 0xA5u;
    const uint16_t CANARY_H   = 0xA55Au;
    const uint32_t out_total  = 32u + 8192u + 32u;

    uint32_t saved_fast = g_q4_short_fast;
    uint64_t canary_status = 0ULL;
    uint64_t diff_words = 0ULL;
    uint64_t first_diff_info = ~0ULL;
    uint32_t udma_flags_old = 0u, udma_flags_new = 0u;

    int locked = 0;
    locked = hvx_enter();

    // 1. Verification pass: old (fast=0) vs new (fast=1) on slot 0 with full canaries.
    uint32_t n_row_groups = rows >> 5;
    uint32_t glu_pad_end  = (n_row_groups + 63u) & ~63u;
    uint32_t glu_half     = rows >> 1;

    for (uint32_t pass = 0u; pass < 2u; pass++) {
        uint32_t bit_shift = pass * 4u;
        uint32_t dm_st = 0u, sw_fl = 0u;
        g_q4_short_fast = pass;

        if (!is_glu) {
            for (uint32_t i = 0u; i < out_total; i++) s_q4s_bench_out[i] = CANARY_OUT;
            dispatch_quant_act(x, cols);
            const uint8_t *qs0 = pool_base;
            const uint16_t *sc0 = (const uint16_t *)(pool_base + sc_off);
            if (is_udma) {
                dispatch_q4_gemv_udma(qs0, sc0, rows, cols, 0u, (float *)(s_q4s_bench_out + 32u), eff_udma_mode, UDMA_DEFAULT_TILE_CAP, &dm_st, &sw_fl);
            } else {
                dispatch_q4_gemv(qs0, sc0, rows, cols, 0u, (float *)(s_q4s_bench_out + 32u));
            }
            if (pass == 0u) udma_flags_old |= sw_fl;
            else            udma_flags_new |= sw_fl;

            for (uint32_t i = 0u; i < 32u; i++) {
                if (s_q4s_bench_out[i] != CANARY_OUT || s_q4s_bench_out[32u + 8192u + i] != CANARY_OUT) {
                    canary_status |= (1ULL << (bit_shift + 0u));
                }
            }
            const uint32_t *out_w = s_q4s_bench_out + 32u;
            for (uint32_t i = rows; i < 8192u; i++) {
                if (out_w[i] != CANARY_OUT) canary_status |= (1ULL << (bit_shift + 1u));
            }

            if (pass == 0u) {
                for (uint32_t i = 0u; i < rows; i++) s_q4s_bench_ref[i] = out_w[i];
            } else {
                for (uint32_t i = 0u; i < rows; i++) {
                    if (out_w[i] != s_q4s_bench_ref[i]) {
                        if (diff_words == 0ULL) first_diff_info = (uint64_t)i;
                        diff_words++;
                    }
                }
                if (pra[n_in].buf.nLen >= (size_t)rows * sizeof(float)) {
                    __builtin_memcpy(pra[n_in].buf.pv, out_w, (size_t)rows * sizeof(float));
                }
            }
        } else {
            dispatch_quant_act(x, cols);
            // Plant tail canaries in the destination Q4 bank that prepare_glu_dst_bank will pick.
            uint32_t nxt = g_ctx.act_bank ^ 1u;
            for (uint32_t i = 0u; i < 64u; i++) {
                ((uint8_t *)g_x_lo_l2[nxt])[glu_half + i] = CANARY_B;
                ((uint8_t *)g_x_hi_l2[nxt])[glu_half + i] = CANARY_B;
            }
            for (uint32_t g = 0u; g < 32u; g++) {
                g_x_sc_hf_l2[nxt][glu_pad_end + g] = CANARY_H;
                ((uint32_t *)g_x_sc_f32_l2[nxt])[glu_pad_end + g] = CANARY_GLU;
                ((uint32_t *)g_x_sum_l2[nxt])[glu_pad_end + g] = CANARY_GLU;
            }

            const uint8_t *g_qs = pool_base;
            const uint16_t *g_sc = (const uint16_t *)(pool_base + sc_off);
            const uint8_t *u_qs = pool_base + mat_bytes;
            const uint16_t *u_sc = (const uint16_t *)(pool_base + mat_bytes + sc_off);
            dispatch_q4_gemv_glu_quant_common(
                g_qs, g_sc, u_qs, u_sc, rows, cols, is_silu, MAT_DTYPE_Q4_G32, 0u,
                eff_udma_mode, &dm_st, &sw_fl
            );
            if (pass == 0u) udma_flags_old |= sw_fl;
            else            udma_flags_new |= sw_fl;

            for (uint32_t i = 0u; i < 64u; i++) {
                if (((const uint8_t *)g_ctx.x_lo)[glu_half + i] != CANARY_B ||
                    ((const uint8_t *)g_ctx.x_hi)[glu_half + i] != CANARY_B) {
                    canary_status |= (1ULL << (bit_shift + 0u));
                }
            }
            for (uint32_t g = 0u; g < 32u; g++) {
                if (g_ctx.x_sc_hf[glu_pad_end + g] != CANARY_H ||
                    ((const uint32_t *)g_ctx.x_sc_f32)[glu_pad_end + g] != CANARY_GLU ||
                    ((const uint32_t *)g_ctx.x_sum_x8)[glu_pad_end + g] != CANARY_GLU) {
                    canary_status |= (1ULL << (bit_shift + 1u));
                }
            }

            // Pack committed bank into word array for bit-exact comparison:
            // [0 .. rows/8): x_lo words, [rows/8 .. rows/4): x_hi words,
            // then sc_f32[n_row_groups], sum_x8[n_row_groups], sc_hf[n_row_groups/2]
            uint32_t w_half = glu_half >> 2;
            uint32_t w_off = 0u;
            if (pass == 0u) {
                const uint32_t *lo_w = (const uint32_t *)g_ctx.x_lo;
                const uint32_t *hi_w = (const uint32_t *)g_ctx.x_hi;
                const uint32_t *sf_w = (const uint32_t *)g_ctx.x_sc_f32;
                const uint32_t *sm_w = (const uint32_t *)g_ctx.x_sum_x8;
                for (uint32_t i = 0u; i < w_half; i++) s_q4s_bench_ref[w_off++] = lo_w[i];
                for (uint32_t i = 0u; i < w_half; i++) s_q4s_bench_ref[w_off++] = hi_w[i];
                for (uint32_t g = 0u; g < n_row_groups; g++) s_q4s_bench_ref[w_off++] = sf_w[g];
                for (uint32_t g = 0u; g < n_row_groups; g++) s_q4s_bench_ref[w_off++] = sm_w[g];
                for (uint32_t g = 0u; g < n_row_groups; g++) s_q4s_bench_ref[w_off++] = (uint32_t)g_ctx.x_sc_hf[g];
            } else {
                const uint32_t *lo_w = (const uint32_t *)g_ctx.x_lo;
                const uint32_t *hi_w = (const uint32_t *)g_ctx.x_hi;
                const uint32_t *sf_w = (const uint32_t *)g_ctx.x_sc_f32;
                const uint32_t *sm_w = (const uint32_t *)g_ctx.x_sum_x8;
                for (uint32_t i = 0u; i < w_half; i++, w_off++) {
                    if (lo_w[i] != s_q4s_bench_ref[w_off]) {
                        if (diff_words == 0ULL) first_diff_info = (1ULL << 32) | i;
                        diff_words++;
                    }
                }
                for (uint32_t i = 0u; i < w_half; i++, w_off++) {
                    if (hi_w[i] != s_q4s_bench_ref[w_off]) {
                        if (diff_words == 0ULL) first_diff_info = (2ULL << 32) | i;
                        diff_words++;
                    }
                }
                for (uint32_t g = 0u; g < n_row_groups; g++, w_off++) {
                    if (sf_w[g] != s_q4s_bench_ref[w_off]) {
                        if (diff_words == 0ULL) first_diff_info = (3ULL << 32) | g;
                        diff_words++;
                    }
                }
                for (uint32_t g = 0u; g < n_row_groups; g++, w_off++) {
                    if (sm_w[g] != s_q4s_bench_ref[w_off]) {
                        if (diff_words == 0ULL) first_diff_info = (4ULL << 32) | g;
                        diff_words++;
                    }
                }
                for (uint32_t g = 0u; g < n_row_groups; g++, w_off++) {
                    if ((uint32_t)g_ctx.x_sc_hf[g] != s_q4s_bench_ref[w_off]) {
                        if (diff_words == 0ULL) first_diff_info = (5ULL << 32) | g;
                        diff_words++;
                    }
                }
                if (pra[n_in].buf.nLen >= (size_t)rows * sizeof(float)) {
                    float *y_deq = (float *)pra[n_in].buf.pv;
                    for (uint32_t g = 0u; g < n_row_groups; g++) {
                        float sc = g_ctx.x_sc_f32[g];
                        const int8_t *lo = g_ctx.x_lo + (g << 4);
                        const int8_t *hi = g_ctx.x_hi + (g << 4);
                        for (uint32_t j = 0u; j < 16u; j++) {
                            y_deq[(g << 5) + j]       = (float)lo[j] * sc;
                            y_deq[(g << 5) + 16u + j] = (float)hi[j] * sc;
                        }
                    }
                }
            }
        }
    }

    // 2. Timed DDR benchmark passes: stream across num_pool copies for old (fast=0) and new (fast=1).
    uint64_t old_ticks = 0ULL, new_ticks = 0ULL, new_cycles = 0ULL;
    for (uint32_t pass = 0u; pass < 2u; pass++) {
        g_q4_short_fast = pass;
        uint32_t s_idx = 0u;
        uint32_t dm_st = 0u, sw_fl = 0u;
        if (!is_glu) {
            dispatch_quant_act(x, cols);
        }
        uint64_t c0 = read_upcycle();
        uint64_t t0 = read_utimer();
        for (uint32_t it = 0u; it < iters; it++) {
            const uint8_t *base = pool_base + (size_t)s_idx * (size_t)slot_stride;
            if (!is_glu) {
                const uint16_t *sc = (const uint16_t *)(base + sc_off);
                if (is_udma) {
                    dispatch_q4_gemv_udma(base, sc, rows, cols, 0u, (float *)(s_q4s_bench_out + 32u), eff_udma_mode, UDMA_DEFAULT_TILE_CAP, &dm_st, &sw_fl);
                } else {
                    dispatch_q4_gemv(base, sc, rows, cols, 0u, (float *)(s_q4s_bench_out + 32u));
                }
            } else {
                dispatch_quant_act(x, cols);
                const uint8_t *g_qs = base;
                const uint16_t *g_sc = (const uint16_t *)(base + sc_off);
                const uint8_t *u_qs = base + mat_bytes;
                const uint16_t *u_sc = (const uint16_t *)(base + mat_bytes + sc_off);
                dispatch_q4_gemv_glu_quant_common(
                    g_qs, g_sc, u_qs, u_sc, rows, cols, is_silu, MAT_DTYPE_Q4_G32, 0u,
                    eff_udma_mode, &dm_st, &sw_fl
                );
            }
            if (++s_idx == num_pool) s_idx = 0u;
        }
        uint64_t t1 = read_utimer();
        uint64_t c1 = read_upcycle();
        if (pass == 0u) {
            old_ticks = t1 - t0;
            udma_flags_old |= sw_fl;
        } else {
            new_ticks = t1 - t0;
            new_cycles = c1 - c0;
            udma_flags_new |= sw_fl;
        }
    }

    g_q4_short_fast = saved_fast;
    hvx_leave(locked);

    stats[0] = old_ticks;
    stats[1] = new_ticks;
    stats[2] = diff_words;
    stats[3] = canary_status;
    stats[4] = slot_stride * (uint64_t)iters;
    stats[5] = first_diff_info;
    stats[6] = (uint64_t)udma_flags_old | ((uint64_t)udma_flags_new << 32);
    stats[7] = new_cycles;
    return 0;
}

static int op_shutdown(void) {
    if (!g_ctx.initialized) return 0;
#ifdef __hexagon__
    __atomic_store_n(&g_ctx.stop_flag, 1u, __ATOMIC_SEQ_CST);
    thread_handoff_sync();
    __atomic_fetch_add(&g_ctx.job_epoch, 1u, __ATOMIC_SEQ_CST);
    for (uint32_t t = 1; t < g_ctx.n_threads; t++) {
        if (pthread_join) pthread_join(g_ctx.worker_tids[t], NULL);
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
        case 31: return op_mtp_dispatch(pra, n_in, n_out);
        default: return -99;
    }
}
