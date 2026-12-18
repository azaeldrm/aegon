// Zero-SDK bare-metal Hexagon v75 4-HVX + 8 MB VTCM inference engine for `aegon`.
// Compiled exclusively with upstream Apache-2.0 LLVM/Clang + ld.lld.

#include <stdint.h>
#include <stddef.h>
#include <hexagon_types.h>
#include <hexagon_protos.h>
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
static __attribute__((always_inline)) inline HVX_Vector hvx_expf_fast(HVX_Vector x) {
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
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p, v_scale));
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
    uint32_t h = (bytes + 127u) >> 7;
    if (h == 0u) h = 1u;
    if (h > 255u) h = 255u;
    uint32_t cfg = (128u << 16) | (128u << 8) | h;
    __asm__ volatile("l2fetch(%0, %1)" : : "r"(addr), "r"(cfg));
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

_Static_assert((VTCM_F16_LUT_OFF   & 127u) == 0u, "VTCM f16_lut 128B aligned");
_Static_assert((VTCM_THR_OUT_OFF   & 127u) == 0u, "VTCM thr_out_v 128B aligned");
_Static_assert((VTCM_XB_LOHI_OFF   & 127u) == 0u, "VTCM xb_lohi_vtcm 128B aligned");
_Static_assert((VTCM_UDMA_DESC_OFF & 127u) == 0u, "VTCM udma_desc_vtcm 128B aligned");
_Static_assert((VTCM_UDMA_BUF_OFF  & 127u) == 0u, "VTCM udma_buf_vtcm 128B aligned");
_Static_assert((VTCM_XB_Q3_OFF     & 127u) == 0u, "VTCM xb_q3_vtcm 128B aligned");
_Static_assert((VTCM_XB_Q2G64_OFF  & 127u) == 0u, "VTCM xb_q2g64_vtcm 128B aligned");
_Static_assert(VTCM_F16_LUT_OFF   + VTCM_F16_LUT_SIZE   <= VTCM_THR_OUT_OFF,   "VTCM overlap: f16_lut -> thr_out");
_Static_assert(VTCM_THR_OUT_OFF   + VTCM_THR_OUT_SIZE   <= VTCM_XB_LOHI_OFF,   "VTCM overlap: thr_out -> xb_lohi");
_Static_assert(VTCM_XB_LOHI_OFF   + VTCM_XB_LOHI_SIZE   <= VTCM_UDMA_DESC_OFF, "VTCM overlap: xb_lohi -> udma_desc");
_Static_assert(VTCM_UDMA_DESC_OFF + VTCM_UDMA_DESC_SIZE <= VTCM_UDMA_BUF_OFF,  "VTCM overlap: udma_desc -> udma_buf");
_Static_assert(VTCM_UDMA_BUF_OFF  + VTCM_UDMA_BUF_SIZE  <= VTCM_XB_Q3_OFF,     "VTCM overlap: udma_buf -> xb_q3");
_Static_assert(VTCM_XB_Q3_OFF     + VTCM_XB_Q3_SIZE     <= VTCM_XB_Q2G64_OFF,  "VTCM overlap: xb_q3 -> xb_q2g64");
_Static_assert(VTCM_TOTAL_USED_BYTES < (7u * 1024u * 1024u + 512u * 1024u),    "VTCM budget must stay < 7.5 MB");
_Static_assert(VTCM_TOTAL_USED_BYTES <= (4u * 1024u * 1024u),                  "VTCM budget must fit 4 MB fallback");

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

// 2-bit per-projection weight dtype encoding (in LayerDesc::mat_dtypes)
#define MAT_DTYPE_Q4_G32 0u
#define MAT_DTYPE_Q3_G32 1u
#define MAT_DTYPE_Q2_G32 2u
#define MAT_DTYPE_Q2_G64 3u

// 4-bit activation quantization format bitmask (1u << MAT_DTYPE_*)
#define QMASK_Q4     (1u << 0)
#define QMASK_Q3     (1u << 1)
#define QMASK_Q2_G32 (1u << 2)
#define QMASK_Q2_G64 (1u << 3)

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
    uint32_t kv_is_fp16;     // 0 = FP32 token-major (Qwen4); 1 = Zero-Shuffle FP16 head-major (Gemma4/Qwen3.5)
} attn_job_t;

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
    float   *thr_out[4];     // 4 * 2048 f32 per-thread accumulated expert outputs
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
    volatile uint32_t udma_status;
    volatile uint32_t udma_flags;
} q4_gemm_batch_job_t;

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
    float *k_src;            // NULL if is_kv_shared; else k_b [B*n_kv*hd] (normed in-place when kv_is_fp16)
    float *v_src;            // NULL if is_kv_shared; else v_b [B*n_kv*hd] (normed in-place when kv_is_fp16)
    const float *q_nw;       // [hd]
    const float *k_nw;       // [hd]
    const float *cos_base;   // mode 0: [B * rope_stride]; mode 1: aux_all [B * 128]
    const float *sin_base;   // mode 0: [B * rope_stride]; mode 1: unused (cos_t + 64)
    void *kv_k_base;         // float* (kv_is_fp16==0) or uint16_t* (kv_is_fp16==1)
    void *kv_v_base;         // float* (kv_is_fp16==0) or uint16_t* (kv_is_fp16==1)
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
    uint32_t kv_is_fp16;     // 1 = Zero-Shuffle FP16 head-major [n_kv][kv_cap][hd]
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
    const float *up_buf;     // [hc * hs]
    const float *hc_norm_buf;// [hc * hs]
    float *mixed_out;        // [hs]
    uint32_t hs;
    uint32_t hc;
    float inv_hc;
} hc_sigmoid_mix_job_t;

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
    int8_t *xb_lohi_vtcm;    // Interleaved [lo_0, hi_0, ...] bank-staggered: MAX_PREFILL_B * 16512 B (516 KB) @ +320 KB!
    int8_t *xb_q3_vtcm;      // Quarter-packed Q3_G32/Q2_G32 prefill VTCM: MAX_PREFILL_B * 16512 B (516 KB) @ +2048 KB!
    int8_t *xb_q2g64_vtcm;   // Quarter-packed Q2_G64 prefill VTCM: MAX_PREFILL_B * 16512 B (516 KB) @ +2688 KB!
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
    deltanet_job_t dn_job;
    q2k_experts_job_t q2k_job;
    q4_gemm_batch_job_t gemm_b_job;
    q2_g32_job_t q2g_job;
    norm_fuse_job_t norm_fuse_job;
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
} dsp_ctx_t;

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
// 4 MB L2/DDR-cached batched prefill activation scratchpad (supports B=32 across Gemma 4 E4B & Qwen3.5-4B via phase overlay!)
static uint8_t  g_prefill_l2[4096u * 1024u] __attribute__((aligned(128)));
// Q2_G32 quarter-packed activation buffers (cols up to 12288 -> 4 quarters x 3072 B):
static int8_t   g_x_q2g[4][3072]    __attribute__((aligned(128)));
static uint16_t g_x_q2g_sc_hf[384]  __attribute__((aligned(128))); // f16(0.5 * x_scale) for exact (2*dot - 3*sum) HVX path!
static int32_t  g_x_q2g_sum_x3[384] __attribute__((aligned(128))); // 3 * sum(x_q) per 32-el group!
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
static float   g_q4_thr_moe[4][2048]  __attribute__((aligned(128)));
static float   g_q4_thr_gate[4][1024] __attribute__((aligned(128)));
static float   g_q4_thr_up[4][1024]   __attribute__((aligned(128)));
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
static uint16_t g_x_sc_hf_l2[2][2u * 1024u] __attribute__((aligned(128)));
static float    g_x_sc_f32_l2[2][2u * 1024u] __attribute__((aligned(128)));
static int32_t  g_x_sum_l2[2][2u * 1024u] __attribute__((aligned(128)));

static __attribute__((always_inline)) inline void hvx_store_unaligned(void *ptr, HVX_Vector v) {
    typedef HVX_Vector hvx_u_t __attribute__((aligned(1)));
    *(hvx_u_t *)ptr = v;
}

// Transposed 17-op horizontal reduction of 4 QF32 accumulators (tokens t0..t0+3 for row r).
static __attribute__((always_inline)) inline void hvx_reduce4_qf32_store(
    HVX_Vector a0, HVX_Vector a1, HVX_Vector a2, HVX_Vector a3,
    float *out, uint32_t out_stride, uint32_t t0, uint32_t r
) {
    HVX_VectorPair p0 = Q6_W_vdeal_VVR(a1, a0, -4);
    HVX_Vector s01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0), Q6_V_hi_W(p0));
    HVX_VectorPair p1 = Q6_W_vdeal_VVR(a3, a2, -4);
    HVX_Vector s23 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1), Q6_V_hi_W(p1));
    HVX_VectorPair p2 = Q6_W_vdeal_VVR(s23, s01, -4);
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
    HVX_VectorPair p0 = Q6_W_vdeal_VVR(a1, a0, -4);
    HVX_Vector s01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0), Q6_V_hi_W(p0));
    HVX_VectorPair p1 = Q6_W_vdeal_VVR(a3, a2, -4);
    HVX_Vector s23 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1), Q6_V_hi_W(p1));
    HVX_VectorPair p2 = Q6_W_vdeal_VVR(s23, s01, -4);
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
    float inv_n = 1.0f / (float)cols;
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
                HVX_Vector v_inv = hvx_splat_f32(1.0f / dsp_sqrtf(hvx_reduce_qf32_scalar(ss_v) * inv_n + eps));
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
                HVX_Vector v_inv = hvx_splat_f32(1.0f / dsp_sqrtf(hvx_reduce_qf32_scalar(ss_v) * inv_n + eps));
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
            uint32_t need_q3    = (qmask & QMASK_Q3) != 0u;
            uint32_t need_q2g32 = (qmask & QMASK_Q2_G32) != 0u;
            uint32_t need_q3q2  = need_q3 || need_q2g32;
            uint32_t need_q2g64 = (qmask & QMASK_Q2_G64) != 0u;
            uint32_t n_g16 = nv >> 4;
            HVX_Vector *vq4  = (HVX_Vector *)(g_ctx.xb_lohi_vtcm  + (size_t)t * XB_LOHI_STRIDE_BYTES);
            HVX_Vector *vq3  = (HVX_Vector *)(g_ctx.xb_q3_vtcm    + (size_t)t * XB_Q3_STRIDE_BYTES);
            HVX_Vector *vg64 = (HVX_Vector *)(g_ctx.xb_q2g64_vtcm + (size_t)t * XB_Q2G64_STRIDE_BYTES);
            HVX_Vector v_zero = Q6_V_vzero();
            HVX_Vector v_inv = v_zero;
            HVX_Vector *nout = nj->norm_out ? (HVX_Vector *)(nj->norm_out + (size_t)t * cols) : NULL;
            if (nj->pre_nw) {
                HVX_Vector ss_v = v_zero;
                for (uint32_t i = 0; i < nv; i++) {
                    HVX_Vector hi = hv[i];
                    ss_v = Q6_Vqf32_vadd_Vqf32Vqf32(ss_v, Q6_Vqf32_vmpy_VsfVsf(hi, hi));
                }
                v_inv = hvx_splat_f32(1.0f / dsp_sqrtf(hvx_reduce_qf32_scalar(ss_v) * inv_n + eps));
            }
            for (uint32_t g16 = 0; g16 < n_g16; g16++) {
                uint32_t g_base = g16 << 4;
                HVX_Vector acc_lo = v_zero, acc_hi = v_zero;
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
                        } else if (qmask == QMASK_Q3) {
                            HVX_Vector vb = hvx_quant_group32_q3_vec(v[j], &g_xb_q3_sc[t][g], &g_xb_q3_sum_x7[t][g]);
                            q3_0 = Q6_V_valign_VVR(vb, q3_0, 8);
                            q3_1 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 8), q3_1, 8);
                            q3_2 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), q3_2, 8);
                            q3_3 = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 24), q3_3, 8);
                        } else {
                            float scale;
                            int32_t s;
                            HVX_Vector vb = hvx_quant_group32_core(v[j], &scale, &s);
                            uint16_t sc_half = (need_q3q2 || need_q2g64) ? f32_to_f16_bits(scale * 0.5f) : 0u;
                            if (need_q4) {
                                g_xb_sc[t][g] = f32_to_f16_bits(scale);
                                g_xb_sum[t][g] = s << 3;
                                acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                                acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                                if (k == 7u) {
                                    uint32_t g8 = g16 << 1;
                                    vq4[(g8 << 1) + 0u] = acc_lo;
                                    vq4[(g8 << 1) + 1u] = acc_hi;
                                    acc_lo = v_zero; acc_hi = v_zero;
                                } else if (k == 15u) {
                                    uint32_t g8 = (g16 << 1) + 1u;
                                    vq4[(g8 << 1) + 0u] = acc_lo;
                                    vq4[(g8 << 1) + 1u] = acc_hi;
                                }
                            }
                            if (need_q3q2) {
                                g_xb_q3_sc[t][g] = sc_half;
                                if (need_q3) g_xb_q3_sum_x7[t][g] = (s << 3) - s;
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
                if (need_q3q2) {
                    vq3[(g16 << 2) + 0u] = q3_0;
                    vq3[(g16 << 2) + 1u] = q3_1;
                    vq3[(g16 << 2) + 2u] = q3_2;
                    vq3[(g16 << 2) + 3u] = q3_3;
                }
                if (need_q2g64) {
                    vg64[(g16 << 2) + 0u] = g64_0;
                    vg64[(g16 << 2) + 1u] = g64_1;
                    vg64[(g16 << 2) + 2u] = g64_2;
                    vg64[(g16 << 2) + 3u] = g64_3;
                }
            }
            for (uint32_t pg = nv; pg < pad_groups; pg++) {
                if (need_q4) { g_xb_sc[t][pg] = 0; g_xb_sum[t][pg] = 0; }
                if (need_q3q2) {
                    g_xb_q3_sc[t][pg] = 0;
                    if (need_q3) g_xb_q3_sum_x7[t][pg] = 0;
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
        }
    }
}

// 4-thread row-outer x4 F32 GEMM for Qwen3.5 prefill alpha + beta (32x less L2 weight traffic!)
__attribute__((noinline))
static void run_f32_gemm_ab_batch_slice(uint32_t tid) {
    const f32_gemm_ab_job_t *aj = &g_ctx.f32_ab_job;
    uint32_t n_vh = aj->n_vh;
    uint32_t total_rows = n_vh << 1; // [0..n_vh) = alpha, [n_vh..2*n_vh) = beta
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
                if (rj->kv_is_fp16) {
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
        // Qwen3.5: split packed [Q, Gate] -> q_dst (norm+RoPE) & gate_dst, K norm+RoPE -> kv_k_base, V -> kv_v_base
        uint32_t hd_v = hd >> 5;
        uint32_t kv_v = kv_dim >> 5;
        for (uint32_t t = t0; t < t1; t++) {
            const float *cos_t = rj->cos_base + (size_t)t * 128u;
            const float *sin_t = cos_t + 64u;
            const float *qg = rj->q_src + (size_t)t * (q_dim * 2u);
            float *qt = rj->q_dst + (size_t)t * q_dim;
            float *gt = rj->gate_dst + (size_t)t * q_dim;
            for (uint32_t head = 0; head < n_heads; head++) {
                const float *q_s = qg + (size_t)head * (hd * 2u);
                const HVX_Vector *g_sv = (const HVX_Vector *)(q_s + hd);
                HVX_Vector *g_dv = (HVX_Vector *)(gt + (size_t)head * hd);
                for (uint32_t v = 0; v < hd_v; v++) g_dv[v] = g_sv[v];
                float *qd = qt + (size_t)head * hd;
                dsp_rmsnorm(q_s, rj->q_nw, hd, eps, qd);
                hvx_rope_head(qd, rot, cos_t, sin_t);
            }
            float *kt = rj->k_src + (size_t)t * kv_dim;
            float *vt = rj->v_src + (size_t)t * kv_dim;
            if (rj->kv_is_fp16) {
                uint16_t *kv_k_hf = (uint16_t *)rj->kv_k_base;
                uint16_t *kv_v_hf = (uint16_t *)rj->kv_v_base;
                for (uint32_t head = 0; head < n_kv; head++) {
                    float *kh = kt + (size_t)head * hd;
                    dsp_rmsnorm(kh, rj->k_nw, hd, eps, kh);
                    hvx_rope_head(kh, rot, cos_t, sin_t);
                    hvx_store_f32_as_vhf(kh, kv_k_hf + ((size_t)head * kv_cap + slot) * hd, hd);
                    hvx_store_f32_as_vhf(vt + (size_t)head * hd, kv_v_hf + ((size_t)head * kv_cap + slot) * hd, hd);
                }
            } else {
                float *k_dst = (float *)rj->kv_k_base + (size_t)slot * kv_stride;
                float *v_dst = (float *)rj->kv_v_base + (size_t)slot * kv_stride;
                for (uint32_t head = 0; head < n_kv; head++) {
                    float *kd = k_dst + (size_t)head * hd;
                    dsp_rmsnorm(kt + (size_t)head * hd, rj->k_nw, hd, eps, kd);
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
        uint32_t need_q3    = (qmask & QMASK_Q3) != 0u;
        uint32_t need_q2g32 = (qmask & QMASK_Q2_G32) != 0u;
        uint32_t need_q3q2  = need_q3 || need_q2g32;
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
        HVX_Vector *vq3_0 = (HVX_Vector *)g_ctx.x_q3[0];
        HVX_Vector *vq3_1 = (HVX_Vector *)g_ctx.x_q3[1];
        HVX_Vector *vq3_2 = (HVX_Vector *)g_ctx.x_q3[2];
        HVX_Vector *vq3_3 = (HVX_Vector *)g_ctx.x_q3[3];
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
                    } else {
                        float scale;
                        int32_t s;
                        HVX_Vector vb = hvx_quant_group32_core(v[j], &scale, &s);
                        uint16_t sc_half = (need_q3q2 || need_q2g64) ? f32_to_f16_bits(scale * 0.5f) : 0u;
                        if (need_q4) {
                            g_ctx.x_sc_f32[g] = scale;
                            g_ctx.x_sc_hf[g] = f32_to_f16_bits(scale);
                            g_ctx.x_sum_x8[g] = s << 3;
                            acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
                            acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
                            if (k == 7u) {
                                uint32_t g8 = g16 << 1;
                                vlo_dst[g8] = acc_lo;
                                vhi_dst[g8] = acc_hi;
                                acc_lo = v_zero; acc_hi = v_zero;
                            } else if (k == 15u) {
                                uint32_t g8 = (g16 << 1) + 1u;
                                vlo_dst[g8] = acc_lo;
                                vhi_dst[g8] = acc_hi;
                            }
                        }
                        if (need_q3q2) {
                            g_ctx.x_q3_sc_hf[g] = sc_half;
                            if (need_q3) g_ctx.x_q3_sum_x7[g] = (s << 3) - s;
                            if (need_q2g32) g_ctx.x_q2_sum_x3[g] = (s << 1) + s;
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
            if (need_q3q2) {
                vq3_0[g16] = q3_0; vq3_1[g16] = q3_1; vq3_2[g16] = q3_2; vq3_3[g16] = q3_3;
            }
            if (need_q2g64) {
                vg64_0[g16] = g64_0; vg64_1[g16] = g64_1; vg64_2[g16] = g64_2; vg64_3[g16] = g64_3;
            }
        }
        if (tid == 0) {
            uint32_t pad_end = (n_groups + 63u) & ~63u;
            for (uint32_t g = n_groups; g < pad_end; g++) {
                if (need_q4) { g_ctx.x_sc_f32[g] = 0.0f; g_ctx.x_sc_hf[g] = 0; g_ctx.x_sum_x8[g] = 0; }
                if (need_q3q2) {
                    g_ctx.x_q3_sc_hf[g] = 0;
                    if (need_q3) g_ctx.x_q3_sum_x7[g] = 0;
                    if (need_q2g32) g_ctx.x_q2_sum_x3[g] = 0;
                }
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
static __attribute__((always_inline)) inline void hvx_reduce2_qf32_store(
    HVX_Vector a0, HVX_Vector a1, float *out0, float *out1
) {
    HVX_VectorPair p = Q6_W_vdeal_VVR(a1, a0, -4);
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

// Aligned-only always_inline superblock accumulator (NO aligned_q ternary -> kills LLVM 23 valign downgrade!)
static __attribute__((always_inline)) inline HVX_Vector hvx_accum_sb64_aligned(
    HVX_Vector acc_qf32,
    const HVX_Vector * __restrict qv,
    const uint16_t * __restrict s_ptr,
    const HVX_Vector * __restrict x_lo_v,
    const HVX_Vector * __restrict x_hi_v,
    HVX_Vector x_sum_lo,
    HVX_Vector x_sum_hi,
    HVX_Vector x_sc_hf,
    HVX_Vector v_0f
) {
    HVX_Vector d0 = hvx_q4_dot8_raw(qv[0], x_lo_v[0], x_hi_v[0], v_0f);
    HVX_Vector d1 = hvx_q4_dot8_raw(qv[1], x_lo_v[1], x_hi_v[1], v_0f);
    HVX_Vector d2 = hvx_q4_dot8_raw(qv[2], x_lo_v[2], x_hi_v[2], v_0f);
    HVX_Vector d3 = hvx_q4_dot8_raw(qv[3], x_lo_v[3], x_hi_v[3], v_0f);
    HVX_Vector dots_lo = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d0, d1, d2, d3), x_sum_lo);

    d0 = hvx_q4_dot8_raw(qv[4], x_lo_v[4], x_hi_v[4], v_0f);
    d1 = hvx_q4_dot8_raw(qv[5], x_lo_v[5], x_hi_v[5], v_0f);
    d2 = hvx_q4_dot8_raw(qv[6], x_lo_v[6], x_hi_v[6], v_0f);
    d3 = hvx_q4_dot8_raw(qv[7], x_lo_v[7], x_hi_v[7], v_0f);
    HVX_Vector dots_hi = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d0, d1, d2, d3), x_sum_hi);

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

// Generic (possibly unaligned) superblock accumulator for row_stride != 0 fallback only
static inline HVX_Vector hvx_accum_sb64_unaligned(
    HVX_Vector acc_qf32,
    const uint8_t *q_ptr,
    const uint16_t *s_ptr,
    const HVX_Vector *x_lo_v,
    const HVX_Vector *x_hi_v,
    HVX_Vector x_sum_lo,
    HVX_Vector x_sum_hi,
    HVX_Vector x_sc_hf,
    HVX_Vector v_0f
) {
    HVX_Vector d0 = hvx_q4_dot8_raw(hvx_load_unaligned(q_ptr +   0), x_lo_v[0], x_hi_v[0], v_0f);
    HVX_Vector d1 = hvx_q4_dot8_raw(hvx_load_unaligned(q_ptr + 128), x_lo_v[1], x_hi_v[1], v_0f);
    HVX_Vector d2 = hvx_q4_dot8_raw(hvx_load_unaligned(q_ptr + 256), x_lo_v[2], x_hi_v[2], v_0f);
    HVX_Vector d3 = hvx_q4_dot8_raw(hvx_load_unaligned(q_ptr + 384), x_lo_v[3], x_hi_v[3], v_0f);
    HVX_Vector dots_lo = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d0, d1, d2, d3), x_sum_lo);

    d0 = hvx_q4_dot8_raw(hvx_load_unaligned(q_ptr + 512), x_lo_v[4], x_hi_v[4], v_0f);
    d1 = hvx_q4_dot8_raw(hvx_load_unaligned(q_ptr + 640), x_lo_v[5], x_hi_v[5], v_0f);
    d2 = hvx_q4_dot8_raw(hvx_load_unaligned(q_ptr + 768), x_lo_v[6], x_hi_v[6], v_0f);
    d3 = hvx_q4_dot8_raw(hvx_load_unaligned(q_ptr + 896), x_lo_v[7], x_hi_v[7], v_0f);
    HVX_Vector dots_hi = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d0, d1, d2, d3), x_sum_hi);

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

// Aligned-only always_inline tail for rem_hvx == 2 (exact Gemma 4 E4B / Qwen3.5-4B cols=2560 shape!)
static __attribute__((always_inline)) inline HVX_Vector hvx_accum_tail2_aligned(
    HVX_Vector acc_qf32,
    const HVX_Vector * __restrict qv,
    HVX_Vector w_sc_hf,
    const HVX_Vector * __restrict x_lo_v,
    const HVX_Vector * __restrict x_hi_v,
    HVX_Vector x_sum_lo,
    HVX_Vector x_sc_hf,
    HVX_Vector v_0f,
    HVX_Vector v_zero
) {
    HVX_Vector d0 = hvx_q4_dot8_raw(qv[0], x_lo_v[0], x_hi_v[0], v_0f);
    HVX_Vector d1 = hvx_q4_dot8_raw(qv[1], x_lo_v[1], x_hi_v[1], v_0f);
    HVX_Vector dots_lo = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d0, d1, v_zero, v_zero), x_sum_lo);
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

// Aligned-only always_inline tail for rem_hvx == 4 (Qwen3.5-4B ffn_down cols=9216!)
static __attribute__((always_inline)) inline HVX_Vector hvx_accum_tail4_aligned(
    HVX_Vector acc_qf32,
    const HVX_Vector * __restrict qv,
    HVX_Vector w_sc_hf,
    const HVX_Vector * __restrict x_lo_v,
    const HVX_Vector * __restrict x_hi_v,
    HVX_Vector x_sum_lo,
    HVX_Vector x_sc_hf,
    HVX_Vector v_0f,
    HVX_Vector v_zero
) {
    HVX_Vector d0 = hvx_q4_dot8_raw(qv[0], x_lo_v[0], x_hi_v[0], v_0f);
    HVX_Vector d1 = hvx_q4_dot8_raw(qv[1], x_lo_v[1], x_hi_v[1], v_0f);
    HVX_Vector d2 = hvx_q4_dot8_raw(qv[2], x_lo_v[2], x_hi_v[2], v_0f);
    HVX_Vector d3 = hvx_q4_dot8_raw(qv[3], x_lo_v[3], x_hi_v[3], v_0f);
    HVX_Vector dots_lo = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d0, d1, d2, d3), x_sum_lo);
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
    HVX_Vector v_zero
) {
    HVX_Vector d0 = v_zero, d1 = v_zero, d2 = v_zero, d3 = v_zero;
    HVX_Vector dots_hi = v_zero;
    if (aligned_q) {
        const HVX_Vector *qv = (const HVX_Vector *)q_ptr;
        if (rem_hvx >= 1) d0 = hvx_q4_dot8_raw(qv[0], x_lo_v[0], x_hi_v[0], v_0f);
        if (rem_hvx >= 2) d1 = hvx_q4_dot8_raw(qv[1], x_lo_v[1], x_hi_v[1], v_0f);
        if (rem_hvx >= 3) d2 = hvx_q4_dot8_raw(qv[2], x_lo_v[2], x_hi_v[2], v_0f);
        if (rem_hvx >= 4) d3 = hvx_q4_dot8_raw(qv[3], x_lo_v[3], x_hi_v[3], v_0f);
        if (rem_hvx > 4) {
            HVX_Vector d4 = v_zero, d5 = v_zero, d6 = v_zero;
            if (rem_hvx >= 5) d4 = hvx_q4_dot8_raw(qv[4], x_lo_v[4], x_hi_v[4], v_0f);
            if (rem_hvx >= 6) d5 = hvx_q4_dot8_raw(qv[5], x_lo_v[5], x_hi_v[5], v_0f);
            if (rem_hvx >= 7) d6 = hvx_q4_dot8_raw(qv[6], x_lo_v[6], x_hi_v[6], v_0f);
            dots_hi = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d4, d5, d6, v_zero), x_sum_hi);
        }
    } else {
        if (rem_hvx >= 1) d0 = hvx_q4_dot8_raw(hvx_load_unaligned(q_ptr +   0), x_lo_v[0], x_hi_v[0], v_0f);
        if (rem_hvx >= 2) d1 = hvx_q4_dot8_raw(hvx_load_unaligned(q_ptr + 128), x_lo_v[1], x_hi_v[1], v_0f);
        if (rem_hvx >= 3) d2 = hvx_q4_dot8_raw(hvx_load_unaligned(q_ptr + 256), x_lo_v[2], x_hi_v[2], v_0f);
        if (rem_hvx >= 4) d3 = hvx_q4_dot8_raw(hvx_load_unaligned(q_ptr + 384), x_lo_v[3], x_hi_v[3], v_0f);
        if (rem_hvx > 4) {
            HVX_Vector d4 = v_zero, d5 = v_zero, d6 = v_zero;
            if (rem_hvx >= 5) d4 = hvx_q4_dot8_raw(hvx_load_unaligned(q_ptr + 512), x_lo_v[4], x_hi_v[4], v_0f);
            if (rem_hvx >= 6) d5 = hvx_q4_dot8_raw(hvx_load_unaligned(q_ptr + 640), x_lo_v[5], x_hi_v[5], v_0f);
            if (rem_hvx >= 7) d6 = hvx_q4_dot8_raw(hvx_load_unaligned(q_ptr + 768), x_lo_v[6], x_hi_v[6], v_0f);
            dots_hi = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d4, d5, d6, v_zero), x_sum_hi);
        }
    }
    HVX_Vector dots_lo = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d0, d1, d2, d3), x_sum_lo);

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

// Fast zero-spill specialized path for cols == 1536 (n_blk64 == 0, rem_hvx == 6 — Gemma 4 E2B!)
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
    HVX_Vector v_zero = Q6_V_vzero();

    if (r0 < r1_fast) {
        uint32_t warm = (r1_fast - r0) < 8u ? (r1_fast - r0) : 8u;
        l2fetch_1d(qs_all + (size_t)r0 * 768u, warm * 768u);
    }

    uint32_t r = r0;
    for (; r + 2u <= r1_fast; r += 2u) {
        uint32_t dr = r - r0;
        if ((dr & 7u) == 0u && r + 8u < r1_fast) {
            uint32_t pf = (r1_fast - (r + 8u)) < 8u ? (r1_fast - (r + 8u)) : 8u;
            l2fetch_1d(qs_all + (size_t)(r + 8u) * 768u, pf * 768u);
        } else if ((dr & 7u) == 6u && r + 2u < r1_fast) {
            uint32_t pf = (r1_fast - (r + 2u)) < 8u ? (r1_fast - (r + 2u)) : 8u;
            l2fetch_1d(sc_all + (size_t)(r + 2u) * 48u, pf * 96u);
        }
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_all + (size_t)r * 768u);
        const HVX_Vector *qv1 = qv0 + 6;
        const uint16_t *s0 = sc_all + (size_t)r * 48u;
        const uint16_t *s1 = s0 + 48u;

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

        hvx_reduce2_qf32_store(acc0, acc1, &out[r + 0u], &out[r + 1u]);
    }
    for (; r < r1_fast; r++) {
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_all + (size_t)r * 768u);
        const uint16_t *s0 = sc_all + (size_t)r * 48u;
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
        out[r] = hvx_reduce_qf32_scalar(acc0);
    }
}

// Fast zero-spill specialized path for cols == 2560 (n_blk64 == 1, rem_hvx == 2) — Gemma 4 E4B & Qwen3.5-4B!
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
    HVX_Vector v_zero = Q6_V_vzero();

    if (r0 < r1_fast) {
        uint32_t warm = (r1_fast - r0) < 8u ? (r1_fast - r0) : 8u;
        l2fetch_1d(qs_all + (size_t)r0 * 1280u, warm * 1280u);
    }

    uint32_t r = r0;
    for (; r + 2u <= r1_fast; r += 2u) {
        uint32_t dr = r - r0;
        if ((dr & 7u) == 0u && r + 8u < r1_fast) {
            uint32_t pf = (r1_fast - (r + 8u)) < 8u ? (r1_fast - (r + 8u)) : 8u;
            l2fetch_1d(qs_all + (size_t)(r + 8u) * 1280u, pf * 1280u);
        } else if ((dr & 7u) == 6u && r + 2u < r1_fast) {
            uint32_t pf = (r1_fast - (r + 2u)) < 8u ? (r1_fast - (r + 2u)) : 8u;
            l2fetch_1d(sc_all + (size_t)(r + 2u) * 80u, pf * 160u);
        }
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_all + (size_t)r * 1280u);
        const HVX_Vector *qv1 = qv0 + 10;
        const uint16_t *s0 = sc_all + (size_t)r * 80u;
        const uint16_t *s1 = s0 + 80u;

        HVX_Vector acc0 = hvx_accum_sb64_aligned(v_zero, qv0, s0, x_lo_v, x_hi_v, x_sum0, x_sum1, x_sc0, v_0f);
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0 + 64), v_tail_mask);
        acc0 = hvx_accum_tail2_aligned(acc0, qv0 + 8, ws0, x_lo_v + 8, x_hi_v + 8, x_sum2, x_sc1, v_0f, v_zero);

        HVX_Vector acc1 = hvx_accum_sb64_aligned(v_zero, qv1, s1, x_lo_v, x_hi_v, x_sum0, x_sum1, x_sc0, v_0f);
        HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(s1 + 64), v_tail_mask);
        acc1 = hvx_accum_tail2_aligned(acc1, qv1 + 8, ws1, x_lo_v + 8, x_hi_v + 8, x_sum2, x_sc1, v_0f, v_zero);

        hvx_reduce2_qf32_store(acc0, acc1, &out[r + 0u], &out[r + 1u]);
    }
    for (; r < r1_fast; r++) {
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_all + (size_t)r * 1280u);
        const uint16_t *s0 = sc_all + (size_t)r * 80u;
        HVX_Vector acc0 = hvx_accum_sb64_aligned(v_zero, qv0, s0, x_lo_v, x_hi_v, x_sum0, x_sum1, x_sc0, v_0f);
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0 + 64), v_tail_mask);
        acc0 = hvx_accum_tail2_aligned(acc0, qv0 + 8, ws0, x_lo_v + 8, x_hi_v + 8, x_sum2, x_sc1, v_0f, v_zero);
        out[r] = hvx_reduce_qf32_scalar(acc0);
    }
}

// Fast zero-spill specialized path for cols == 2048 (n_blk64 == 1, rem_hvx == 0 — Qwen3.5-2B & Gemma 4 sliding o_proj!)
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
    HVX_Vector v_zero = Q6_V_vzero();

    if (r0 < r1) {
        uint32_t warm = (r1 - r0) < 8u ? (r1 - r0) : 8u;
        l2fetch_1d(qs_all + (size_t)r0 * 1024u, warm * 1024u);
    }

    uint32_t r = r0;
    for (; r + 2u <= r1; r += 2u) {
        uint32_t dr = r - r0;
        if ((dr & 7u) == 0u && r + 8u < r1) {
            uint32_t pf = (r1 - (r + 8u)) < 8u ? (r1 - (r + 8u)) : 8u;
            l2fetch_1d(qs_all + (size_t)(r + 8u) * 1024u, pf * 1024u);
        } else if ((dr & 7u) == 6u && r + 2u < r1) {
            uint32_t pf = (r1 - (r + 2u)) < 8u ? (r1 - (r + 2u)) : 8u;
            l2fetch_1d(sc_all + (size_t)(r + 2u) * 64u, pf * 128u);
        }
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_all + (size_t)r * 1024u);
        const HVX_Vector *qv1 = qv0 + 8;
        const uint16_t *s0 = sc_all + (size_t)r * 64u;
        const uint16_t *s1 = s0 + 64u;

        HVX_Vector acc0 = hvx_accum_sb64_aligned(v_zero, qv0, s0, x_lo_v, x_hi_v, x_sum0, x_sum1, x_sc0, v_0f);
        HVX_Vector acc1 = hvx_accum_sb64_aligned(v_zero, qv1, s1, x_lo_v, x_hi_v, x_sum0, x_sum1, x_sc0, v_0f);
        hvx_reduce2_qf32_store(acc0, acc1, &out[r + 0u], &out[r + 1u]);
    }
    for (; r < r1; r++) {
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_all + (size_t)r * 1024u);
        const uint16_t *s0 = sc_all + (size_t)r * 64u;
        HVX_Vector acc0 = hvx_accum_sb64_aligned(v_zero, qv0, s0, x_lo_v, x_hi_v, x_sum0, x_sum1, x_sc0, v_0f);
        out[r] = hvx_reduce_qf32_scalar(acc0);
    }
}

// Fast zero-spill 2-row specialized path for rem_hvx == 0 (cols = 4096, 6144, 8192, 10240)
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
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t q_stride = n_blk64 << 10;
    uint32_t n_groups = n_blk64 << 6;
    if (r0 < r1) {
        uint32_t warm = (r1 - r0) < 4u ? (r1 - r0) : 4u;
        l2fetch_1d(qs_all + (size_t)r0 * q_stride, warm * q_stride);
    }

    uint32_t r = r0;
    for (; r + 2u <= r1; r += 2u) {
        uint32_t dr = r - r0;
        if ((dr & 3u) == 0u && r + 4u < r1) {
            uint32_t pf = (r1 - (r + 4u)) < 4u ? (r1 - (r + 4u)) : 4u;
            l2fetch_1d(qs_all + (size_t)(r + 4u) * q_stride, pf * q_stride);
        } else if ((dr & 3u) == 2u && r + 2u < r1) {
            uint32_t pf = (r1 - (r + 2u)) < 4u ? (r1 - (r + 2u)) : 4u;
            l2fetch_1d(sc_all + (size_t)(r + 2u) * n_groups, pf * (n_groups << 1));
        }
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_all + (size_t)r * q_stride);
        const HVX_Vector *qv1 = qv0 + (n_blk64 << 3);
        const uint16_t *s0 = sc_all + (size_t)r * n_groups;
        const uint16_t *s1 = s0 + n_groups;
        HVX_Vector acc0 = v_zero, acc1 = v_zero;
        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            acc0 = hvx_accum_sb64_aligned(
                acc0, qv0 + b, s0 + (sb << 6),
                x_lo_v + b, x_hi_v + b, x_sum_v[sb * 2], x_sum_v[sb * 2 + 1], x_sc_hf_v[sb], v_0f
            );
        }
        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            acc1 = hvx_accum_sb64_aligned(
                acc1, qv1 + b, s1 + (sb << 6),
                x_lo_v + b, x_hi_v + b, x_sum_v[sb * 2], x_sum_v[sb * 2 + 1], x_sc_hf_v[sb], v_0f
            );
        }
        hvx_reduce2_qf32_store(acc0, acc1, &out[r + 0u], &out[r + 1u]);
    }
    for (; r < r1; r++) {
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_all + (size_t)r * q_stride);
        const uint16_t *s0 = sc_all + (size_t)r * n_groups;
        HVX_Vector acc = v_zero;
        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            acc = hvx_accum_sb64_aligned(
                acc, qv0 + b, s0 + (sb << 6),
                x_lo_v + b, x_hi_v + b, x_sum_v[sb * 2], x_sum_v[sb * 2 + 1], x_sc_hf_v[sb], v_0f
            );
        }
        out[r] = hvx_reduce_qf32_scalar(acc);
    }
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
    HVX_Vector v_zero = Q6_V_vzero();

    uint32_t q_stride = (n_blk64 << 10) + 512u;
    uint32_t n_groups = (n_blk64 << 6) + 32u;
    uint32_t tb = n_blk64 << 3;
    uint32_t tgb = n_blk64 << 6;
    HVX_Vector xsum_t = x_sum_v[n_blk64 * 2];
    HVX_Vector xsc_t  = x_sc_hf_v[n_blk64];

    if (r0 < r1_fast) {
        uint32_t warm = (r1_fast - r0) < 4u ? (r1_fast - r0) : 4u;
        l2fetch_1d(qs_all + (size_t)r0 * q_stride, warm * q_stride);
    }

    uint32_t r = r0;
    for (; r + 2u <= r1_fast; r += 2u) {
        uint32_t dr = r - r0;
        if ((dr & 3u) == 0u && r + 4u < r1_fast) {
            uint32_t pf = (r1_fast - (r + 4u)) < 4u ? (r1_fast - (r + 4u)) : 4u;
            l2fetch_1d(qs_all + (size_t)(r + 4u) * q_stride, pf * q_stride);
        } else if ((dr & 3u) == 2u && r + 2u < r1_fast) {
            uint32_t pf = (r1_fast - (r + 2u)) < 4u ? (r1_fast - (r + 2u)) : 4u;
            l2fetch_1d(sc_all + (size_t)(r + 2u) * n_groups, pf * (n_groups << 1));
        }
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_all + (size_t)r * q_stride);
        const HVX_Vector *qv1 = qv0 + tb + 4u;
        const uint16_t *s0 = sc_all + (size_t)r * n_groups;
        const uint16_t *s1 = s0 + n_groups;

        HVX_Vector acc0 = v_zero, acc1 = v_zero;
        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            acc0 = hvx_accum_sb64_aligned(
                acc0, qv0 + b, s0 + (sb << 6),
                x_lo_v + b, x_hi_v + b, x_sum_v[sb * 2], x_sum_v[sb * 2 + 1], x_sc_hf_v[sb], v_0f
            );
        }
        HVX_Vector ws0 = Q6_V_vand_VV(hvx_load_unaligned(s0 + tgb), v_tail_mask);
        acc0 = hvx_accum_tail4_aligned(acc0, qv0 + tb, ws0, x_lo_v + tb, x_hi_v + tb, xsum_t, xsc_t, v_0f, v_zero);

        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            acc1 = hvx_accum_sb64_aligned(
                acc1, qv1 + b, s1 + (sb << 6),
                x_lo_v + b, x_hi_v + b, x_sum_v[sb * 2], x_sum_v[sb * 2 + 1], x_sc_hf_v[sb], v_0f
            );
        }
        HVX_Vector ws1 = Q6_V_vand_VV(hvx_load_unaligned(s1 + tgb), v_tail_mask);
        acc1 = hvx_accum_tail4_aligned(acc1, qv1 + tb, ws1, x_lo_v + tb, x_hi_v + tb, xsum_t, xsc_t, v_0f, v_zero);

        hvx_reduce2_qf32_store(acc0, acc1, &out[r + 0u], &out[r + 1u]);
    }
    for (; r < r1_fast; r++) {
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_all + (size_t)r * q_stride);
        const uint16_t *s0 = sc_all + (size_t)r * n_groups;
        HVX_Vector acc = v_zero;
        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            acc = hvx_accum_sb64_aligned(
                acc, qv0 + b, s0 + (sb << 6),
                x_lo_v + b, x_hi_v + b, x_sum_v[sb * 2], x_sum_v[sb * 2 + 1], x_sc_hf_v[sb], v_0f
            );
        }
        HVX_Vector ws = Q6_V_vand_VV(hvx_load_unaligned(s0 + tgb), v_tail_mask);
        acc = hvx_accum_tail4_aligned(acc, qv0 + tb, ws, x_lo_v + tb, x_hi_v + tb, xsum_t, xsc_t, v_0f, v_zero);
        out[r] = hvx_reduce_qf32_scalar(acc);
    }
}

// Fast zero-spill 4-row packed path for cols == 256 (1 HVX vector = 8 groups, e.g. Gemma 4 ple_proj!)
// Packs all 4 rows into ONE 32-lane int32/QF32 vector (~22 pkts per 4 rows vs 71 previously!).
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
    HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector *qv = (const HVX_Vector *)qs_all;

    // Replicate 8-element x_sum0 and x_sc0 4x across all 4 row slots before loop!
    int32_t xsum_buf[32] __attribute__((aligned(128)));
    uint16_t xsc_buf[64] __attribute__((aligned(128)));
    uint64_t m64_buf[16] __attribute__((aligned(128)));
    for (uint32_t k = 0; k < 4u; k++) {
        for (uint32_t g = 0; g < 8u; g++) {
            xsum_buf[k * 8u + g] = g_ctx.x_sum_x8[g];
            xsc_buf[k * 8u + g]  = g_ctx.x_sc_hf[g];
            xsc_buf[(k + 4u) * 8u + g] = 0u;
        }
    }
    for (uint32_t k = 0; k < 8u; k++) m64_buf[k] = ~0ULL;
    for (uint32_t k = 8u; k < 16u; k++) m64_buf[k] = 0ULL;
    HVX_Vector x_sum_rep = *(const HVX_Vector *)xsum_buf;
    HVX_Vector x_sc_rep  = *(const HVX_Vector *)xsc_buf;
    HVX_Vector v_mask_lo64 = *(const HVX_Vector *)m64_buf;

    if (r0 < r1_fast) {
        uint32_t warm = (r1_fast - r0) < 16u ? (r1_fast - r0) : 16u;
        l2fetch_1d(qs_all + (size_t)r0 * 128u, warm * 128u);
    }

    uint32_t r = r0;
    for (; r + 4u <= r1_fast; r += 4u) {
        uint32_t dr = r - r0;
        if ((dr & 15u) == 0u && r + 16u < r1_fast) {
            uint32_t pf = (r1_fast - (r + 16u)) < 16u ? (r1_fast - (r + 16u)) : 16u;
            l2fetch_1d(qs_all + (size_t)(r + 16u) * 128u, pf * 128u);
        } else if ((dr & 15u) == 12u && r + 4u < r1_fast) {
            uint32_t pf = (r1_fast - (r + 4u)) < 16u ? (r1_fast - (r + 4u)) : 16u;
            l2fetch_1d(sc_all + (size_t)(r + 4u) * 8u, pf * 16u);
        }
        HVX_Vector d0 = hvx_q4_dot8_raw(qv[r + 0u], x_lo0, x_hi0, v_0f);
        HVX_Vector d1 = hvx_q4_dot8_raw(qv[r + 1u], x_lo0, x_hi0, v_0f);
        HVX_Vector d2 = hvx_q4_dot8_raw(qv[r + 2u], x_lo0, x_hi0, v_0f);
        HVX_Vector d3 = hvx_q4_dot8_raw(qv[r + 3u], x_lo0, x_hi0, v_0f);

        HVX_Vector dots_all = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d0, d1, d2, d3), x_sum_rep);
        HVX_VectorPair eo = Q6_W_vdeal_VVR(v_zero, dots_all, -4);
        HVX_Vector ws_all = Q6_V_vand_VV(hvx_load_unaligned(sc_all + (size_t)r * 8u), v_mask_lo64);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(ws_all, x_sc_rep);

        HVX_Vector acc = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))),
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc)))
        );
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vror_VR(acc, 8));
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vror_VR(acc, 4));
        HVX_Vector sf = Q6_Vsf_equals_Vqf32(acc);
        union { int32_t i; float f; } o0, o1, o2, o3;
        o0.i = Q6_R_vextract_VR(sf, 0);
        o1.i = Q6_R_vextract_VR(sf, 16);
        o2.i = Q6_R_vextract_VR(sf, 32);
        o3.i = Q6_R_vextract_VR(sf, 48);
        out[r + 0u] = o0.f;
        out[r + 1u] = o1.f;
        out[r + 2u] = o2.f;
        out[r + 3u] = o3.f;
    }
    for (; r < r1_fast; r++) {
        HVX_Vector d0 = hvx_q4_dot8_raw(qv[r], x_lo0, x_hi0, v_0f);
        HVX_Vector dots_lo = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d0, v_zero, v_zero, v_zero), x_sum0);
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

// Helper: 2-head transposed QF32 reduction + attn_scale -> (out0, out1) (zero extra HVX reg!)
static __attribute__((always_inline)) inline void hvx_reduce2_qf32_scaled(
    HVX_Vector a0, HVX_Vector a1, float attn_scale, float *o0, float *o1
) {
    HVX_VectorPair p = Q6_W_vdeal_VVR(a1, a0, -4);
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

// Helper: 4-head transposed QF32 reduction + attn_scale -> (o0, o1, o2, o3) (zero extra HVX reg!)
static __attribute__((always_inline)) inline void hvx_reduce4_qf32_scaled(
    HVX_Vector a0, HVX_Vector a1, HVX_Vector a2, HVX_Vector a3, float attn_scale,
    float *o0, float *o1, float *o2, float *o3
) {
    HVX_VectorPair p0 = Q6_W_vdeal_VVR(a1, a0, -4);
    HVX_Vector s01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0), Q6_V_hi_W(p0));
    HVX_VectorPair p1 = Q6_W_vdeal_VVR(a3, a2, -4);
    HVX_Vector s23 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1), Q6_V_hi_W(p1));
    HVX_VectorPair p2 = Q6_W_vdeal_VVR(s23, s01, -4);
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

    float max_s[4] = { -1e30f, -1e30f, -1e30f, -1e30f };

    // ========================================================================
    // Phase 1: Q * K^T (Zero-Shuffle Vhf, Lockstep Multi-Head Reuse, 1D l2fetch)
    // ========================================================================
    if (hd == 256u && g_sz == 4u) {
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
            HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(q00, kv);
            HVX_Vector a0_l = Q6_V_lo_W(p0), a0_h = Q6_V_hi_W(p0);
            HVX_VectorPair p1 = Q6_Wqf32_vmpy_VhfVhf(q10, kv);
            HVX_Vector a1_l = Q6_V_lo_W(p1), a1_h = Q6_V_hi_W(p1);

            kv = kh[1];
            p0 = Q6_Wqf32_vmpy_VhfVhf(q01, kv); a0_l = Q6_Vqf32_vadd_Vqf32Vqf32(a0_l, Q6_V_lo_W(p0)); a0_h = Q6_Vqf32_vadd_Vqf32Vqf32(a0_h, Q6_V_hi_W(p0));
            p1 = Q6_Wqf32_vmpy_VhfVhf(q11, kv); a1_l = Q6_Vqf32_vadd_Vqf32Vqf32(a1_l, Q6_V_lo_W(p1)); a1_h = Q6_Vqf32_vadd_Vqf32Vqf32(a1_h, Q6_V_hi_W(p1));

            kv = kh[2];
            p0 = Q6_Wqf32_vmpy_VhfVhf(q02, kv); a0_l = Q6_Vqf32_vadd_Vqf32Vqf32(a0_l, Q6_V_lo_W(p0)); a0_h = Q6_Vqf32_vadd_Vqf32Vqf32(a0_h, Q6_V_hi_W(p0));
            p1 = Q6_Wqf32_vmpy_VhfVhf(q12, kv); a1_l = Q6_Vqf32_vadd_Vqf32Vqf32(a1_l, Q6_V_lo_W(p1)); a1_h = Q6_Vqf32_vadd_Vqf32Vqf32(a1_h, Q6_V_hi_W(p1));

            kv = kh[3];
            p0 = Q6_Wqf32_vmpy_VhfVhf(q03, kv); a0_l = Q6_Vqf32_vadd_Vqf32Vqf32(a0_l, Q6_V_lo_W(p0)); a0_h = Q6_Vqf32_vadd_Vqf32Vqf32(a0_h, Q6_V_hi_W(p0));
            p1 = Q6_Wqf32_vmpy_VhfVhf(q13, kv); a1_l = Q6_Vqf32_vadd_Vqf32Vqf32(a1_l, Q6_V_lo_W(p1)); a1_h = Q6_Vqf32_vadd_Vqf32Vqf32(a1_h, Q6_V_hi_W(p1));

            float d0, d1;
            hvx_reduce2_qf32_scaled(
                Q6_Vqf32_vadd_Vqf32Vqf32(a0_l, a0_h),
                Q6_Vqf32_vadd_Vqf32Vqf32(a1_l, a1_h),
                attn_scale, &d0, &d1
            );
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
            HVX_Vector al = Q6_V_lo_W(p), ah = Q6_V_hi_W(p);
            p = Q6_Wqf32_vmpy_VhfVhf(q01, kh[1]); al = Q6_Vqf32_vadd_Vqf32Vqf32(al, Q6_V_lo_W(p)); ah = Q6_Vqf32_vadd_Vqf32Vqf32(ah, Q6_V_hi_W(p));
            p = Q6_Wqf32_vmpy_VhfVhf(q02, kh[2]); al = Q6_Vqf32_vadd_Vqf32Vqf32(al, Q6_V_lo_W(p)); ah = Q6_Vqf32_vadd_Vqf32Vqf32(ah, Q6_V_hi_W(p));
            p = Q6_Wqf32_vmpy_VhfVhf(q03, kh[3]); al = Q6_Vqf32_vadd_Vqf32Vqf32(al, Q6_V_lo_W(p)); ah = Q6_Vqf32_vadd_Vqf32Vqf32(ah, Q6_V_hi_W(p));
            float d0 = hvx_reduce_qf32_scalar(Q6_Vqf32_vadd_Vqf32Vqf32(al, ah)) * attn_scale;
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
            HVX_Vector al = Q6_V_lo_W(p), ah = Q6_V_hi_W(p);
            p = Q6_Wqf32_vmpy_VhfVhf(q01, kh[1]); al = Q6_Vqf32_vadd_Vqf32Vqf32(al, Q6_V_lo_W(p)); ah = Q6_Vqf32_vadd_Vqf32Vqf32(ah, Q6_V_hi_W(p));
            p = Q6_Wqf32_vmpy_VhfVhf(q02, kh[2]); al = Q6_Vqf32_vadd_Vqf32Vqf32(al, Q6_V_lo_W(p)); ah = Q6_Vqf32_vadd_Vqf32Vqf32(ah, Q6_V_hi_W(p));
            p = Q6_Wqf32_vmpy_VhfVhf(q03, kh[3]); al = Q6_Vqf32_vadd_Vqf32Vqf32(al, Q6_V_lo_W(p)); ah = Q6_Vqf32_vadd_Vqf32Vqf32(ah, Q6_V_hi_W(p));
            p = Q6_Wqf32_vmpy_VhfVhf(q04, kh[4]); al = Q6_Vqf32_vadd_Vqf32Vqf32(al, Q6_V_lo_W(p)); ah = Q6_Vqf32_vadd_Vqf32Vqf32(ah, Q6_V_hi_W(p));
            p = Q6_Wqf32_vmpy_VhfVhf(q05, kh[5]); al = Q6_Vqf32_vadd_Vqf32Vqf32(al, Q6_V_lo_W(p)); ah = Q6_Vqf32_vadd_Vqf32Vqf32(ah, Q6_V_hi_W(p));
            p = Q6_Wqf32_vmpy_VhfVhf(q06, kh[6]); al = Q6_Vqf32_vadd_Vqf32Vqf32(al, Q6_V_lo_W(p)); ah = Q6_Vqf32_vadd_Vqf32Vqf32(ah, Q6_V_hi_W(p));
            p = Q6_Wqf32_vmpy_VhfVhf(q07, kh[7]); al = Q6_Vqf32_vadd_Vqf32Vqf32(al, Q6_V_lo_W(p)); ah = Q6_Vqf32_vadd_Vqf32Vqf32(ah, Q6_V_hi_W(p));
            float d0 = hvx_reduce_qf32_scalar(Q6_Vqf32_vadd_Vqf32Vqf32(al, ah)) * attn_scale;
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
                HVX_Vector al = v_zero, ah = v_zero;
                for (uint32_t i = 0; i < n_hf; i++) {
                    HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(q_hf_tmp[i], kh[i]);
                    al = Q6_Vqf32_vadd_Vqf32Vqf32(al, Q6_V_lo_W(p));
                    ah = Q6_Vqf32_vadd_Vqf32Vqf32(ah, Q6_V_hi_W(p));
                }
                float d = hvx_reduce_qf32_scalar(Q6_Vqf32_vadd_Vqf32Vqf32(al, ah)) * attn_scale;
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
    if (hd == 256u && g_sz == 1u) {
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

    if (aj->kv_is_fp16) {
        uint32_t n_kv = aj->n_kv;
        uint32_t G = n_heads / n_kv;
        uint32_t seq_len = aj->seq_len;
        uint32_t scores_stride = (seq_len + 31u) & ~31u;
        if (scores_stride == 0u) scores_stride = 32u;

        uint32_t g_sz = 1u;
        if ((G & 3u) == 0u && (n_heads >> 2) >= nt && (4u * scores_stride <= 16384u)) {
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

    if (aj->kv_is_fp16) {
        uint32_t n_kv = aj->n_kv;
        uint32_t G = n_heads / n_kv;
        uint32_t max_seq = pos0 + batch;
        if (is_sliding && sw > 0u && max_seq > sw) max_seq = sw;
        uint32_t max_scores_stride = (max_seq + 31u) & ~31u;
        if (max_scores_stride == 0u) max_scores_stride = 32u;

        uint32_t g_sz = 1u;
        if ((G & 3u) == 0u && (batch * (n_heads >> 2)) >= nt && (4u * max_scores_stride <= 16384u)) {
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
                acc_qf32, q_row + (b << 7), w_sc_hf, rem_hvx, aligned_q,
                x_lo_v + b, x_hi_v + b, x_sum_v[n_blk64 * 2], x_sum_v[n_blk64 * 2 + 1], x_sc_hf_v[n_blk64],
                v_0f, v_zero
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

// Aligned-only always_inline 1-row x 4-token (1x4) helpers using Deal-Then-Add + interleaved xb_lohi_vtcm!
static __attribute__((always_inline)) inline void hvx_accum_sb64_1x4(
    HVX_Vector *a0, HVX_Vector *a1, HVX_Vector *a2, HVX_Vector *a3,
    const HVX_Vector * __restrict qv, const uint16_t * __restrict s_ptr,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    const HVX_Vector * __restrict xt3, const HVX_Vector * __restrict xs3, const HVX_Vector * __restrict xc3,
    HVX_Vector v_0f
) {
    HVX_Vector p, v_lo, v_hi;
    HVX_Vector d0, d1, d2, d3, s0, s1, s2, s3;

    // k = 0
    p = qv[0]; v_lo = Q6_V_vand_VV(p, v_0f); v_hi = Q6_Vub_vlsr_VubR(p, 4);
    d0 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt0[0], xt0[1]);
    d1 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt1[0], xt1[1]);
    d2 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt2[0], xt2[1]);
    d3 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt3[0], xt3[1]);

    // k = 1 -> Deal-Then-Add into s0..s3
    p = qv[1]; v_lo = Q6_V_vand_VV(p, v_0f); v_hi = Q6_Vub_vlsr_VubR(p, 4);
    s0 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt0[2], xt0[3]), d0);
    s1 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt1[2], xt1[3]), d1);
    s2 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt2[2], xt2[3]), d2);
    s3 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt3[2], xt3[3]), d3);

    // k = 2
    p = qv[2]; v_lo = Q6_V_vand_VV(p, v_0f); v_hi = Q6_Vub_vlsr_VubR(p, 4);
    d0 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt0[4], xt0[5]);
    d1 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt1[4], xt1[5]);
    d2 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt2[4], xt2[5]);
    d3 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt3[4], xt3[5]);

    // k = 3 -> dl0..dl3
    p = qv[3]; v_lo = Q6_V_vand_VV(p, v_0f); v_hi = Q6_Vub_vlsr_VubR(p, 4);
    HVX_Vector dl0 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt0[6], xt0[7]), d0), s0), xs0[0]);
    HVX_Vector dl1 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt1[6], xt1[7]), d1), s1), xs1[0]);
    HVX_Vector dl2 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt2[6], xt2[7]), d2), s2), xs2[0]);
    HVX_Vector dl3 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt3[6], xt3[7]), d3), s3), xs3[0]);

    // k = 4
    p = qv[4]; v_lo = Q6_V_vand_VV(p, v_0f); v_hi = Q6_Vub_vlsr_VubR(p, 4);
    d0 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt0[8], xt0[9]);
    d1 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt1[8], xt1[9]);
    d2 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt2[8], xt2[9]);
    d3 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt3[8], xt3[9]);

    // k = 5
    p = qv[5]; v_lo = Q6_V_vand_VV(p, v_0f); v_hi = Q6_Vub_vlsr_VubR(p, 4);
    s0 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt0[10], xt0[11]), d0);
    s1 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt1[10], xt1[11]), d1);
    s2 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt2[10], xt2[11]), d2);
    s3 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt3[10], xt3[11]), d3);

    // k = 6
    p = qv[6]; v_lo = Q6_V_vand_VV(p, v_0f); v_hi = Q6_Vub_vlsr_VubR(p, 4);
    d0 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt0[12], xt0[13]);
    d1 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt1[12], xt1[13]);
    d2 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt2[12], xt2[13]);
    d3 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt3[12], xt3[13]);

    // k = 7 -> dh0..dh3
    p = qv[7]; v_lo = Q6_V_vand_VV(p, v_0f); v_hi = Q6_Vub_vlsr_VubR(p, 4);
    HVX_Vector dh0 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt0[14], xt0[15]), d0), s0), xs0[1]);
    HVX_Vector dh1 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt1[14], xt1[15]), d1), s1), xs1[1]);
    HVX_Vector dh2 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt2[14], xt2[15]), d2), s2), xs2[1]);
    HVX_Vector dh3 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt3[14], xt3[15]), d3), s3), xs3[1]);

    HVX_Vector w_sc_hf = hvx_load_unaligned(s_ptr);
    {
        HVX_VectorPair eo = Q6_W_vdeal_VVR(dh0, dl0, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, xc0[0]);
        *a0 = Q6_Vqf32_vadd_Vqf32Vqf32(*a0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        *a0 = Q6_Vqf32_vadd_Vqf32Vqf32(*a0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
    {
        HVX_VectorPair eo = Q6_W_vdeal_VVR(dh1, dl1, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, xc1[0]);
        *a1 = Q6_Vqf32_vadd_Vqf32Vqf32(*a1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        *a1 = Q6_Vqf32_vadd_Vqf32Vqf32(*a1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
    {
        HVX_VectorPair eo = Q6_W_vdeal_VVR(dh2, dl2, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, xc2[0]);
        *a2 = Q6_Vqf32_vadd_Vqf32Vqf32(*a2, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        *a2 = Q6_Vqf32_vadd_Vqf32Vqf32(*a2, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
    {
        HVX_VectorPair eo = Q6_W_vdeal_VVR(dh3, dl3, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, xc3[0]);
        *a3 = Q6_Vqf32_vadd_Vqf32Vqf32(*a3, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        *a3 = Q6_Vqf32_vadd_Vqf32Vqf32(*a3, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
}

static __attribute__((always_inline)) inline void hvx_accum_tail2_1x4(
    HVX_Vector *a0, HVX_Vector *a1, HVX_Vector *a2, HVX_Vector *a3,
    const HVX_Vector * __restrict qv, HVX_Vector w_sc_hf,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    const HVX_Vector * __restrict xt3, const HVX_Vector * __restrict xs3, const HVX_Vector * __restrict xc3,
    HVX_Vector v_0f, HVX_Vector v_zero
) {
    HVX_Vector p = qv[0];
    HVX_Vector v_lo = Q6_V_vand_VV(p, v_0f);
    HVX_Vector v_hi = Q6_Vub_vlsr_VubR(p, 4);
    HVX_Vector d0 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt0[0], xt0[1]);
    HVX_Vector d1 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt1[0], xt1[1]);
    HVX_Vector d2 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt2[0], xt2[1]);
    HVX_Vector d3 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt3[0], xt3[1]);

    p = qv[1];
    v_lo = Q6_V_vand_VV(p, v_0f);
    v_hi = Q6_Vub_vlsr_VubR(p, 4);
    HVX_Vector dl0 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d0, hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt0[2], xt0[3]), v_zero, v_zero), xs0[0]);
    HVX_Vector dl1 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d1, hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt1[2], xt1[3]), v_zero, v_zero), xs1[0]);
    HVX_Vector dl2 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d2, hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt2[2], xt2[3]), v_zero, v_zero), xs2[0]);
    HVX_Vector dl3 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d3, hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt3[2], xt3[3]), v_zero, v_zero), xs3[0]);

    {
        HVX_VectorPair eo = Q6_W_vdeal_VVR(v_zero, dl0, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, xc0[0]);
        *a0 = Q6_Vqf32_vadd_Vqf32Vqf32(*a0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        *a0 = Q6_Vqf32_vadd_Vqf32Vqf32(*a0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
    {
        HVX_VectorPair eo = Q6_W_vdeal_VVR(v_zero, dl1, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, xc1[0]);
        *a1 = Q6_Vqf32_vadd_Vqf32Vqf32(*a1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        *a1 = Q6_Vqf32_vadd_Vqf32Vqf32(*a1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
    {
        HVX_VectorPair eo = Q6_W_vdeal_VVR(v_zero, dl2, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, xc2[0]);
        *a2 = Q6_Vqf32_vadd_Vqf32Vqf32(*a2, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        *a2 = Q6_Vqf32_vadd_Vqf32Vqf32(*a2, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
    {
        HVX_VectorPair eo = Q6_W_vdeal_VVR(v_zero, dl3, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, xc3[0]);
        *a3 = Q6_Vqf32_vadd_Vqf32Vqf32(*a3, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        *a3 = Q6_Vqf32_vadd_Vqf32Vqf32(*a3, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
}

static __attribute__((always_inline)) inline void hvx_accum_tail4_1x4(
    HVX_Vector *a0, HVX_Vector *a1, HVX_Vector *a2, HVX_Vector *a3,
    const HVX_Vector * __restrict qv, HVX_Vector w_sc_hf,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    const HVX_Vector * __restrict xt3, const HVX_Vector * __restrict xs3, const HVX_Vector * __restrict xc3,
    HVX_Vector v_0f, HVX_Vector v_zero
) {
    HVX_Vector p, v_lo, v_hi;
    HVX_Vector d0, d1, d2, d3, s0, s1, s2, s3;

    p = qv[0]; v_lo = Q6_V_vand_VV(p, v_0f); v_hi = Q6_Vub_vlsr_VubR(p, 4);
    d0 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt0[0], xt0[1]);
    d1 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt1[0], xt1[1]);
    d2 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt2[0], xt2[1]);
    d3 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt3[0], xt3[1]);

    p = qv[1]; v_lo = Q6_V_vand_VV(p, v_0f); v_hi = Q6_Vub_vlsr_VubR(p, 4);
    s0 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt0[2], xt0[3]), d0);
    s1 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt1[2], xt1[3]), d1);
    s2 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt2[2], xt2[3]), d2);
    s3 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt3[2], xt3[3]), d3);

    p = qv[2]; v_lo = Q6_V_vand_VV(p, v_0f); v_hi = Q6_Vub_vlsr_VubR(p, 4);
    d0 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt0[4], xt0[5]);
    d1 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt1[4], xt1[5]);
    d2 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt2[4], xt2[5]);
    d3 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt3[4], xt3[5]);

    p = qv[3]; v_lo = Q6_V_vand_VV(p, v_0f); v_hi = Q6_Vub_vlsr_VubR(p, 4);
    HVX_Vector dl0 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt0[6], xt0[7]), d0), s0), xs0[0]);
    HVX_Vector dl1 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt1[6], xt1[7]), d1), s1), xs1[0]);
    HVX_Vector dl2 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt2[6], xt2[7]), d2), s2), xs2[0]);
    HVX_Vector dl3 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt3[6], xt3[7]), d3), s3), xs3[0]);

    {
        HVX_VectorPair eo = Q6_W_vdeal_VVR(v_zero, dl0, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, xc0[0]);
        *a0 = Q6_Vqf32_vadd_Vqf32Vqf32(*a0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        *a0 = Q6_Vqf32_vadd_Vqf32Vqf32(*a0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
    {
        HVX_VectorPair eo = Q6_W_vdeal_VVR(v_zero, dl1, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, xc1[0]);
        *a1 = Q6_Vqf32_vadd_Vqf32Vqf32(*a1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        *a1 = Q6_Vqf32_vadd_Vqf32Vqf32(*a1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
    {
        HVX_VectorPair eo = Q6_W_vdeal_VVR(v_zero, dl2, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, xc2[0]);
        *a2 = Q6_Vqf32_vadd_Vqf32Vqf32(*a2, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        *a2 = Q6_Vqf32_vadd_Vqf32Vqf32(*a2, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
    {
        HVX_VectorPair eo = Q6_W_vdeal_VVR(v_zero, dl3, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, xc3[0]);
        *a3 = Q6_Vqf32_vadd_Vqf32Vqf32(*a3, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        *a3 = Q6_Vqf32_vadd_Vqf32Vqf32(*a3, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
}

static __attribute__((always_inline)) inline void hvx_accum_tail1_1x4(
    HVX_Vector *a0, HVX_Vector *a1, HVX_Vector *a2, HVX_Vector *a3,
    const HVX_Vector * __restrict qv, HVX_Vector w_sc_hf,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    const HVX_Vector * __restrict xt3, const HVX_Vector * __restrict xs3, const HVX_Vector * __restrict xc3,
    HVX_Vector v_0f, HVX_Vector v_zero
) {
    HVX_Vector p = qv[0];
    HVX_Vector v_lo = Q6_V_vand_VV(p, v_0f);
    HVX_Vector v_hi = Q6_Vub_vlsr_VubR(p, 4);
    HVX_Vector dl0 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt0[0], xt0[1]), v_zero, v_zero, v_zero), xs0[0]);
    HVX_Vector dl1 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt1[0], xt1[1]), v_zero, v_zero, v_zero), xs1[0]);
    HVX_Vector dl2 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt2[0], xt2[1]), v_zero, v_zero, v_zero), xs2[0]);
    HVX_Vector dl3 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt3[0], xt3[1]), v_zero, v_zero, v_zero), xs3[0]);
    {
        HVX_VectorPair eo = Q6_W_vdeal_VVR(v_zero, dl0, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, xc0[0]);
        *a0 = Q6_Vqf32_vadd_Vqf32Vqf32(*a0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        *a0 = Q6_Vqf32_vadd_Vqf32Vqf32(*a0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
    {
        HVX_VectorPair eo = Q6_W_vdeal_VVR(v_zero, dl1, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, xc1[0]);
        *a1 = Q6_Vqf32_vadd_Vqf32Vqf32(*a1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        *a1 = Q6_Vqf32_vadd_Vqf32Vqf32(*a1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
    {
        HVX_VectorPair eo = Q6_W_vdeal_VVR(v_zero, dl2, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, xc2[0]);
        *a2 = Q6_Vqf32_vadd_Vqf32Vqf32(*a2, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        *a2 = Q6_Vqf32_vadd_Vqf32Vqf32(*a2, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
    {
        HVX_VectorPair eo = Q6_W_vdeal_VVR(v_zero, dl3, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, xc3[0]);
        *a3 = Q6_Vqf32_vadd_Vqf32Vqf32(*a3, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        *a3 = Q6_Vqf32_vadd_Vqf32Vqf32(*a3, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
}

static __attribute__((always_inline)) inline void hvx_accum_tail6_1x4(
    HVX_Vector *a0, HVX_Vector *a1, HVX_Vector *a2, HVX_Vector *a3,
    const HVX_Vector * __restrict qv, HVX_Vector w_sc_hf,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    const HVX_Vector * __restrict xt3, const HVX_Vector * __restrict xs3, const HVX_Vector * __restrict xc3,
    HVX_Vector v_0f, HVX_Vector v_zero
) {
    HVX_Vector p, v_lo, v_hi;
    HVX_Vector d0, d1, d2, d3, s0, s1, s2, s3;

    p = qv[0]; v_lo = Q6_V_vand_VV(p, v_0f); v_hi = Q6_Vub_vlsr_VubR(p, 4);
    d0 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt0[0], xt0[1]);
    d1 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt1[0], xt1[1]);
    d2 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt2[0], xt2[1]);
    d3 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt3[0], xt3[1]);

    p = qv[1]; v_lo = Q6_V_vand_VV(p, v_0f); v_hi = Q6_Vub_vlsr_VubR(p, 4);
    s0 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt0[2], xt0[3]), d0);
    s1 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt1[2], xt1[3]), d1);
    s2 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt2[2], xt2[3]), d2);
    s3 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt3[2], xt3[3]), d3);

    p = qv[2]; v_lo = Q6_V_vand_VV(p, v_0f); v_hi = Q6_Vub_vlsr_VubR(p, 4);
    d0 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt0[4], xt0[5]);
    d1 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt1[4], xt1[5]);
    d2 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt2[4], xt2[5]);
    d3 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt3[4], xt3[5]);

    p = qv[3]; v_lo = Q6_V_vand_VV(p, v_0f); v_hi = Q6_Vub_vlsr_VubR(p, 4);
    HVX_Vector dl0 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt0[6], xt0[7]), d0), s0), xs0[0]);
    HVX_Vector dl1 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt1[6], xt1[7]), d1), s1), xs1[0]);
    HVX_Vector dl2 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt2[6], xt2[7]), d2), s2), xs2[0]);
    HVX_Vector dl3 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt3[6], xt3[7]), d3), s3), xs3[0]);

    p = qv[4]; v_lo = Q6_V_vand_VV(p, v_0f); v_hi = Q6_Vub_vlsr_VubR(p, 4);
    d0 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt0[8], xt0[9]);
    d1 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt1[8], xt1[9]);
    d2 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt2[8], xt2[9]);
    d3 = hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt3[8], xt3[9]);

    p = qv[5]; v_lo = Q6_V_vand_VV(p, v_0f); v_hi = Q6_Vub_vlsr_VubR(p, 4);
    HVX_Vector dh0 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d0, hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt0[10], xt0[11]), v_zero, v_zero), xs0[1]);
    HVX_Vector dh1 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d1, hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt1[10], xt1[11]), v_zero, v_zero), xs1[1]);
    HVX_Vector dh2 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d2, hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt2[10], xt2[11]), v_zero, v_zero), xs2[1]);
    HVX_Vector dh3 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d3, hvx_q4_dot8_unpacked_raw(v_lo, v_hi, xt3[10], xt3[11]), v_zero, v_zero), xs3[1]);

    {
        HVX_VectorPair eo = Q6_W_vdeal_VVR(dh0, dl0, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, xc0[0]);
        *a0 = Q6_Vqf32_vadd_Vqf32Vqf32(*a0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        *a0 = Q6_Vqf32_vadd_Vqf32Vqf32(*a0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
    {
        HVX_VectorPair eo = Q6_W_vdeal_VVR(dh1, dl1, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, xc1[0]);
        *a1 = Q6_Vqf32_vadd_Vqf32Vqf32(*a1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        *a1 = Q6_Vqf32_vadd_Vqf32Vqf32(*a1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
    {
        HVX_VectorPair eo = Q6_W_vdeal_VVR(dh2, dl2, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, xc2[0]);
        *a2 = Q6_Vqf32_vadd_Vqf32Vqf32(*a2, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        *a2 = Q6_Vqf32_vadd_Vqf32Vqf32(*a2, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
    {
        HVX_VectorPair eo = Q6_W_vdeal_VVR(dh3, dl3, -4);
        HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, xc3[0]);
        *a3 = Q6_Vqf32_vadd_Vqf32Vqf32(*a3, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
        *a3 = Q6_Vqf32_vadd_Vqf32Vqf32(*a3, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    }
}

// Peak-GOPS 2-Row x 4-Token (2x4) helpers:
// Every VTCM activation pair (xlo, xhi) is loaded ONCE and reused across BOTH row 0 and row 1 (halves VTCM BW: 431 -> 215 GB/s!).
// Uses 2-token split on k=2,3 + late scale/sum loads so peak HVX register pressure <= 27 (ZERO inner-loop spills!).
static __attribute__((always_inline)) inline void hvx_accum_half32_2x4(
    HVX_Vector *a00, HVX_Vector *a01, HVX_Vector *a02, HVX_Vector *a03,
    HVX_Vector *a10, HVX_Vector *a11, HVX_Vector *a12, HVX_Vector *a13,
    const HVX_Vector * __restrict qv0, const HVX_Vector * __restrict qv1,
    const uint16_t * __restrict s0, const uint16_t * __restrict s1,
    HVX_Vector v_sc_mask, uint32_t do_mask, uint32_t is_hi,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    const HVX_Vector * __restrict xt3, const HVX_Vector * __restrict xs3, const HVX_Vector * __restrict xc3,
    uint32_t sum_idx, uint32_t sc_idx, HVX_Vector v_0f
) {
    HVX_Vector p0, p1, lo0, hi0, lo1, hi1, xl, xh;
    HVX_Vector d00, d01, d02, d03, d10, d11, d12, d13;
    HVX_Vector s00, s01, s02, s03, s10, s11, s12, s13;

    // k = 0 (all 4 tokens share lo0/hi0/lo1/hi1)
    p0 = qv0[0]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    p1 = qv1[0]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    xl = xt0[0]; xh = xt0[1]; d00 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d10 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
    xl = xt1[0]; xh = xt1[1]; d01 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d11 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
    xl = xt2[0]; xh = xt2[1]; d02 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d12 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
    xl = xt3[0]; xh = xt3[1]; d03 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d13 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);

    // k = 1 -> Deal-Then-Add into s00..s03, s10..s13 (frees d00..d13 immediately!)
    p0 = qv0[1]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    p1 = qv1[1]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    xl = xt0[2]; xh = xt0[3]; s00 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d00); s10 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d10);
    xl = xt1[2]; xh = xt1[3]; s01 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d01); s11 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d11);
    xl = xt2[2]; xh = xt2[3]; s02 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d02); s12 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d12);
    xl = xt3[2]; xh = xt3[3]; s03 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d03); s13 = hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh), d13);

    #define FOLD_TOK_2X4(XT, XS_P, XC_P, D0, S0, A0, D1, S1, A1, WSC0, WSC1) do { \
        HVX_Vector _xl = (XT)[6], _xh = (XT)[7]; \
        HVX_Vector _xs = (XS_P)[sum_idx]; \
        HVX_Vector _xc = (XC_P)[sc_idx]; \
        HVX_Vector _vz = Q6_V_vzero(); \
        HVX_Vector _dot0 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo0, hi0, _xl, _xh), (D0)), (S0)), _xs); \
        HVX_Vector _dot1 = Q6_Vw_vsub_VwVw(hvx_deal_add_w(hvx_deal_add_w(hvx_q4_dot8_unpacked_raw(lo1, hi1, _xl, _xh), (D1)), (S1)), _xs); \
        HVX_VectorPair _eo0 = is_hi ? Q6_W_vdeal_VVR(_dot0, _vz, -4) : Q6_W_vdeal_VVR(_vz, _dot0, -4); \
        HVX_VectorPair _sc0 = Q6_Wqf32_vmpy_VhfVhf((WSC0), _xc); \
        *(A0) = Q6_Vqf32_vadd_Vqf32Vqf32(*(A0), Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(_eo0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(_sc0)))); \
        *(A0) = Q6_Vqf32_vadd_Vqf32Vqf32(*(A0), Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(_eo0)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(_sc0)))); \
        HVX_VectorPair _eo1 = is_hi ? Q6_W_vdeal_VVR(_dot1, _vz, -4) : Q6_W_vdeal_VVR(_vz, _dot1, -4); \
        HVX_VectorPair _sc1 = Q6_Wqf32_vmpy_VhfVhf((WSC1), _xc); \
        *(A1) = Q6_Vqf32_vadd_Vqf32Vqf32(*(A1), Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(_eo1)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(_sc1)))); \
        *(A1) = Q6_Vqf32_vadd_Vqf32Vqf32(*(A1), Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(_eo1)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(_sc1)))); \
    } while (0)

    // Pair A (tokens 0 & 1): k = 2 then k = 3 + fold (peak live <= 27 HVX regs!)
    p0 = qv0[2]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    p1 = qv1[2]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    xl = xt0[4]; xh = xt0[5]; d00 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d10 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
    xl = xt1[4]; xh = xt1[5]; d01 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d11 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);

    p0 = qv0[3]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    p1 = qv1[3]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    HVX_Vector w_sc0 = do_mask ? Q6_V_vand_VV(hvx_load_unaligned(s0), v_sc_mask) : hvx_load_unaligned(s0);
    HVX_Vector w_sc1 = do_mask ? Q6_V_vand_VV(hvx_load_unaligned(s1), v_sc_mask) : hvx_load_unaligned(s1);
    FOLD_TOK_2X4(xt0, xs0, xc0, d00, s00, a00, d10, s10, a10, w_sc0, w_sc1);
    FOLD_TOK_2X4(xt1, xs1, xc1, d01, s01, a01, d11, s11, a11, w_sc0, w_sc1);

    // Pair B (tokens 2 & 3): k = 2 then k = 3 + fold (s00..s11 already dead -> peak live <= 25!)
    p0 = qv0[2]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    p1 = qv1[2]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    xl = xt2[4]; xh = xt2[5]; d02 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d12 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
    xl = xt3[4]; xh = xt3[5]; d03 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh); d13 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);

    p0 = qv0[3]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    p1 = qv1[3]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    FOLD_TOK_2X4(xt2, xs2, xc2, d02, s02, a02, d12, s12, a12, w_sc0, w_sc1);
    FOLD_TOK_2X4(xt3, xs3, xc3, d03, s03, a03, d13, s13, a13, w_sc0, w_sc1);
    #undef FOLD_TOK_2X4
}

static __attribute__((always_inline)) inline void hvx_accum_sb64_2x4(
    HVX_Vector *a00, HVX_Vector *a01, HVX_Vector *a02, HVX_Vector *a03,
    HVX_Vector *a10, HVX_Vector *a11, HVX_Vector *a12, HVX_Vector *a13,
    const HVX_Vector * __restrict qv0, const HVX_Vector * __restrict qv1,
    const uint16_t * __restrict s0, const uint16_t * __restrict s1,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    const HVX_Vector * __restrict xt3, const HVX_Vector * __restrict xs3, const HVX_Vector * __restrict xc3,
    HVX_Vector v_0f
) {
    hvx_accum_half32_2x4(
        a00, a01, a02, a03, a10, a11, a12, a13,
        qv0, qv1, s0, s1, v_0f, 0u, 0u,
        xt0, xs0, xc0, xt1, xs1, xc1, xt2, xs2, xc2, xt3, xs3, xc3,
        0u, 0u, v_0f
    );
    hvx_accum_half32_2x4(
        a00, a01, a02, a03, a10, a11, a12, a13,
        qv0 + 4, qv1 + 4, s0, s1, v_0f, 0u, 1u,
        xt0 + 8, xs0, xc0, xt1 + 8, xs1, xc1, xt2 + 8, xs2, xc2, xt3 + 8, xs3, xc3,
        1u, 0u, v_0f
    );
}

static __attribute__((always_inline)) inline void hvx_accum_tail2_2x4(
    HVX_Vector *a00, HVX_Vector *a01, HVX_Vector *a02, HVX_Vector *a03,
    HVX_Vector *a10, HVX_Vector *a11, HVX_Vector *a12, HVX_Vector *a13,
    const HVX_Vector * __restrict qv0, const HVX_Vector * __restrict qv1,
    const uint16_t * __restrict s0, const uint16_t * __restrict s1,
    HVX_Vector v_sc_mask, uint32_t is_hi,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    const HVX_Vector * __restrict xt3, const HVX_Vector * __restrict xs3, const HVX_Vector * __restrict xc3,
    uint32_t sum_idx, uint32_t sc_idx, HVX_Vector v_0f
) {
    HVX_Vector p0 = qv0[0], lo0 = Q6_V_vand_VV(p0, v_0f), hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    HVX_Vector p1 = qv1[0], lo1 = Q6_V_vand_VV(p1, v_0f), hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    HVX_Vector xl, xh;
    xl = xt0[0]; xh = xt0[1]; HVX_Vector d00 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d10 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
    xl = xt1[0]; xh = xt1[1]; HVX_Vector d01 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d11 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
    xl = xt2[0]; xh = xt2[1]; HVX_Vector d02 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d12 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);
    xl = xt3[0]; xh = xt3[1]; HVX_Vector d03 = hvx_q4_dot8_unpacked_raw(lo0, hi0, xl, xh), d13 = hvx_q4_dot8_unpacked_raw(lo1, hi1, xl, xh);

    p0 = qv0[1]; lo0 = Q6_V_vand_VV(p0, v_0f); hi0 = Q6_Vub_vlsr_VubR(p0, 4);
    p1 = qv1[1]; lo1 = Q6_V_vand_VV(p1, v_0f); hi1 = Q6_Vub_vlsr_VubR(p1, 4);
    HVX_Vector w_sc0 = Q6_V_vand_VV(hvx_load_unaligned(s0), v_sc_mask);
    HVX_Vector w_sc1 = Q6_V_vand_VV(hvx_load_unaligned(s1), v_sc_mask);

    #define FOLD_T2_2X4(XT, XS_P, XC_P, D0, A0, D1, A1) do { \
        HVX_Vector _xl = (XT)[2], _xh = (XT)[3]; \
        HVX_Vector _xs = (XS_P)[sum_idx]; \
        HVX_Vector _xc = (XC_P)[sc_idx]; \
        HVX_Vector _vz = Q6_V_vzero(); \
        HVX_Vector _dot0 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw((D0), hvx_q4_dot8_unpacked_raw(lo0, hi0, _xl, _xh), _vz, _vz), _xs); \
        HVX_Vector _dot1 = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw((D1), hvx_q4_dot8_unpacked_raw(lo1, hi1, _xl, _xh), _vz, _vz), _xs); \
        HVX_VectorPair _eo0 = is_hi ? Q6_W_vdeal_VVR(_dot0, _vz, -4) : Q6_W_vdeal_VVR(_vz, _dot0, -4); \
        HVX_VectorPair _sc0 = Q6_Wqf32_vmpy_VhfVhf(w_sc0, _xc); \
        *(A0) = Q6_Vqf32_vadd_Vqf32Vqf32(*(A0), Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(_eo0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(_sc0)))); \
        *(A0) = Q6_Vqf32_vadd_Vqf32Vqf32(*(A0), Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(_eo0)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(_sc0)))); \
        HVX_VectorPair _eo1 = is_hi ? Q6_W_vdeal_VVR(_dot1, _vz, -4) : Q6_W_vdeal_VVR(_vz, _dot1, -4); \
        HVX_VectorPair _sc1 = Q6_Wqf32_vmpy_VhfVhf(w_sc1, _xc); \
        *(A1) = Q6_Vqf32_vadd_Vqf32Vqf32(*(A1), Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(_eo1)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(_sc1)))); \
        *(A1) = Q6_Vqf32_vadd_Vqf32Vqf32(*(A1), Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(_eo1)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(_sc1)))); \
    } while (0)

    FOLD_T2_2X4(xt0, xs0, xc0, d00, a00, d10, a10);
    FOLD_T2_2X4(xt1, xs1, xc1, d01, a01, d11, a11);
    FOLD_T2_2X4(xt2, xs2, xc2, d02, a02, d12, a12);
    FOLD_T2_2X4(xt3, xs3, xc3, d03, a03, d13, a13);
    #undef FOLD_T2_2X4
}

static __attribute__((always_inline)) inline void hvx_accum_tail6_2x4(
    HVX_Vector *a00, HVX_Vector *a01, HVX_Vector *a02, HVX_Vector *a03,
    HVX_Vector *a10, HVX_Vector *a11, HVX_Vector *a12, HVX_Vector *a13,
    const HVX_Vector * __restrict qv0, const HVX_Vector * __restrict qv1,
    const uint16_t * __restrict s0, const uint16_t * __restrict s1,
    HVX_Vector v_sc_mask,
    const HVX_Vector * __restrict xt0, const HVX_Vector * __restrict xs0, const HVX_Vector * __restrict xc0,
    const HVX_Vector * __restrict xt1, const HVX_Vector * __restrict xs1, const HVX_Vector * __restrict xc1,
    const HVX_Vector * __restrict xt2, const HVX_Vector * __restrict xs2, const HVX_Vector * __restrict xc2,
    const HVX_Vector * __restrict xt3, const HVX_Vector * __restrict xs3, const HVX_Vector * __restrict xc3,
    HVX_Vector v_0f
) {
    hvx_accum_half32_2x4(
        a00, a01, a02, a03, a10, a11, a12, a13,
        qv0, qv1, s0, s1, v_sc_mask, 1u, 0u,
        xt0, xs0, xc0, xt1, xs1, xc1, xt2, xs2, xc2, xt3, xs3, xc3,
        0u, 0u, v_0f
    );
    hvx_accum_tail2_2x4(
        a00, a01, a02, a03, a10, a11, a12, a13,
        qv0 + 4, qv1 + 4, s0, s1, v_sc_mask, 1u,
        xt0 + 8, xs0, xc0, xt1 + 8, xs1, xc1, xt2 + 8, xs2, xc2, xt3 + 8, xs3, xc3,
        1u, 0u, v_0f
    );
}

// Peak-GOPS 2-Row x 4-Token Batched Q4 GEMM for rem_hvx == 0 (cols = 2048, 4096, 6144, 8192, 10240, 12288)
__attribute__((noinline))
static void run_q4_gemm_batch_2x4_blk64(
    const uint8_t *qs_all, const uint16_t *sc_all, float *out,
    uint32_t rows, uint32_t r0, uint32_t r1, uint32_t n_blk64, uint32_t batch4, uint32_t tid, uint32_t do_pf
) {
    if (batch4 == 0u) return;
    uint32_t n_tiles = batch4 >> 2;
    uint32_t tile_start = tid;
    while (tile_start >= n_tiles) tile_start -= n_tiles;

    uint32_t q_stride = n_blk64 << 10;
    uint32_t n_groups = n_blk64 << 6;
    uint32_t q_vecs = n_blk64 << 3;
    uint32_t pf_rows = (q_stride <= 2048u) ? 8u : 4u;
    const int8_t *xb_base = g_ctx.xb_lohi_vtcm;
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    if (do_pf && r0 < r1) {
        uint32_t warm = (r1 - r0) < pf_rows ? (r1 - r0) : pf_rows;
        l2fetch_1d(qs_all + (size_t)r0 * q_stride, warm * q_stride);
    }

    uint32_t r = r0;
    for (; r + 2u <= r1; r += 2u) {
        if (do_pf) {
            uint32_t dr = r - r0;
            if ((dr & (pf_rows - 1u)) == 0u && r + pf_rows < r1) {
                uint32_t pf = (r1 - (r + pf_rows)) < pf_rows ? (r1 - (r + pf_rows)) : pf_rows;
                l2fetch_1d(qs_all + (size_t)(r + pf_rows) * q_stride, pf * q_stride);
            } else if ((dr & (pf_rows - 1u)) == (pf_rows - 2u) && r + 2u < r1) {
                uint32_t pf = (r1 - (r + 2u)) < pf_rows ? (r1 - (r + 2u)) : pf_rows;
                l2fetch_1d(sc_all + (size_t)(r + 2u) * n_groups, pf * (n_groups << 1));
            }
        }
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_all + (size_t)r * q_stride);
        const HVX_Vector *qv1 = qv0 + q_vecs;
        const uint16_t *s0 = sc_all + (size_t)r * n_groups;
        const uint16_t *s1 = s0 + n_groups;

        uint32_t tile = tile_start;
        for (uint32_t step = 0; step < n_tiles; step++) {
            uint32_t t0 = tile << 2;
            const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 0u) * XB_LOHI_STRIDE_BYTES);
            const HVX_Vector *xt1 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 1u) * XB_LOHI_STRIDE_BYTES);
            const HVX_Vector *xt2 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 2u) * XB_LOHI_STRIDE_BYTES);
            const HVX_Vector *xt3 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 3u) * XB_LOHI_STRIDE_BYTES);
            const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_sum[t0 + 0u];
            const HVX_Vector *xc0 = (const HVX_Vector *)g_xb_sc[t0 + 0u];
            const HVX_Vector *xs1 = (const HVX_Vector *)g_xb_sum[t0 + 1u];
            const HVX_Vector *xc1 = (const HVX_Vector *)g_xb_sc[t0 + 1u];
            const HVX_Vector *xs2 = (const HVX_Vector *)g_xb_sum[t0 + 2u];
            const HVX_Vector *xc2 = (const HVX_Vector *)g_xb_sc[t0 + 2u];
            const HVX_Vector *xs3 = (const HVX_Vector *)g_xb_sum[t0 + 3u];
            const HVX_Vector *xc3 = (const HVX_Vector *)g_xb_sc[t0 + 3u];

            const HVX_Vector *qv0_s = qv0;
            const HVX_Vector *qv1_s = qv1;
            const uint16_t *s0_s = s0;
            const uint16_t *s1_s = s1;
            __asm__ volatile("" : "+r"(qv0_s), "+r"(qv1_s), "+r"(s0_s), "+r"(s1_s));
            HVX_Vector a00 = v_zero, a01 = v_zero, a02 = v_zero, a03 = v_zero;
            HVX_Vector a10 = v_zero, a11 = v_zero, a12 = v_zero, a13 = v_zero;
            for (uint32_t sb = 0; sb < n_blk64; sb++) {
                uint32_t b = sb << 3;
                uint32_t xb = sb << 4;
                hvx_accum_sb64_2x4(
                    &a00, &a01, &a02, &a03, &a10, &a11, &a12, &a13,
                    qv0_s + b, qv1_s + b, s0_s + (sb << 6), s1_s + (sb << 6),
                    xt0 + xb, xs0 + sb * 2, xc0 + sb,
                    xt1 + xb, xs1 + sb * 2, xc1 + sb,
                    xt2 + xb, xs2 + sb * 2, xc2 + sb,
                    xt3 + xb, xs3 + sb * 2, xc3 + sb,
                    v_0f
                );
            }
            hvx_reduce4_qf32_store(a00, a01, a02, a03, out, rows, t0, r + 0u);
            hvx_reduce4_qf32_store(a10, a11, a12, a13, out, rows, t0, r + 1u);
            if (++tile == n_tiles) tile = 0u;
        }
    }
    for (; r < r1; r++) {
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_all + (size_t)r * q_stride);
        const uint16_t *s0 = sc_all + (size_t)r * n_groups;
        uint32_t tile = tile_start;
        for (uint32_t step = 0; step < n_tiles; step++) {
            uint32_t t0 = tile << 2;
            const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 0u) * XB_LOHI_STRIDE_BYTES);
            const HVX_Vector *xt1 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 1u) * XB_LOHI_STRIDE_BYTES);
            const HVX_Vector *xt2 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 2u) * XB_LOHI_STRIDE_BYTES);
            const HVX_Vector *xt3 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 3u) * XB_LOHI_STRIDE_BYTES);
            const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_sum[t0 + 0u];
            const HVX_Vector *xc0 = (const HVX_Vector *)g_xb_sc[t0 + 0u];
            const HVX_Vector *xs1 = (const HVX_Vector *)g_xb_sum[t0 + 1u];
            const HVX_Vector *xc1 = (const HVX_Vector *)g_xb_sc[t0 + 1u];
            const HVX_Vector *xs2 = (const HVX_Vector *)g_xb_sum[t0 + 2u];
            const HVX_Vector *xc2 = (const HVX_Vector *)g_xb_sc[t0 + 2u];
            const HVX_Vector *xs3 = (const HVX_Vector *)g_xb_sum[t0 + 3u];
            const HVX_Vector *xc3 = (const HVX_Vector *)g_xb_sc[t0 + 3u];

            HVX_Vector a0 = v_zero, a1 = v_zero, a2 = v_zero, a3 = v_zero;
            for (uint32_t sb = 0; sb < n_blk64; sb++) {
                uint32_t b = sb << 3;
                uint32_t xb = sb << 4;
                hvx_accum_sb64_1x4(
                    &a0, &a1, &a2, &a3, qv0 + b, s0 + (sb << 6),
                    xt0 + xb, xs0 + sb * 2, xc0 + sb,
                    xt1 + xb, xs1 + sb * 2, xc1 + sb,
                    xt2 + xb, xs2 + sb * 2, xc2 + sb,
                    xt3 + xb, xs3 + sb * 2, xc3 + sb,
                    v_0f
                );
            }
            hvx_reduce4_qf32_store(a0, a1, a2, a3, out, rows, t0, r);
            if (++tile == n_tiles) tile = 0u;
        }
    }
}

// Single-DRAM-pass 2-Row x (rem=2,3) tail for rem_hvx == 0 (B=2, 3 speculative verify!)
__attribute__((noinline))
static void run_q4_gemm_batch_2x4_blk64_rem(
    const uint8_t *qs_all, const uint16_t *sc_all, float *out,
    uint32_t rows, uint32_t r0, uint32_t r1, uint32_t n_blk64, uint32_t t0, uint32_t rem, uint32_t do_pf
) {
    uint32_t q_stride = n_blk64 << 10;
    uint32_t n_groups = n_blk64 << 6;
    uint32_t q_vecs = n_blk64 << 3;
    uint32_t pf_rows = (q_stride <= 2048u) ? 8u : 4u;
    const int8_t *xb_base = g_ctx.xb_lohi_vtcm;
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    if (do_pf && r0 < r1) {
        uint32_t warm = (r1 - r0) < pf_rows ? (r1 - r0) : pf_rows;
        l2fetch_1d(qs_all + (size_t)r0 * q_stride, warm * q_stride);
    }

    uint32_t r = r0;
    for (; r + 2u <= r1; r += 2u) {
        if (do_pf) {
            uint32_t dr = r - r0;
            if ((dr & (pf_rows - 1u)) == 0u && r + pf_rows < r1) {
                uint32_t pf = (r1 - (r + pf_rows)) < pf_rows ? (r1 - (r + pf_rows)) : pf_rows;
                l2fetch_1d(qs_all + (size_t)(r + pf_rows) * q_stride, pf * q_stride);
            } else if ((dr & (pf_rows - 1u)) == (pf_rows - 2u) && r + 2u < r1) {
                uint32_t pf = (r1 - (r + 2u)) < pf_rows ? (r1 - (r + 2u)) : pf_rows;
                l2fetch_1d(sc_all + (size_t)(r + 2u) * n_groups, pf * (n_groups << 1));
            }
        }
        const HVX_Vector *qv0_s = (const HVX_Vector *)(qs_all + (size_t)r * q_stride);
        const HVX_Vector *qv1_s = qv0_s + q_vecs;
        const uint16_t *s0_s = sc_all + (size_t)r * n_groups;
        const uint16_t *s1_s = s0_s + n_groups;
        uint32_t t0_r = t0;
        uint32_t rem_r = rem;
        __asm__ volatile("" : "+r"(qv0_s), "+r"(qv1_s), "+r"(s0_s), "+r"(s1_s), "+r"(t0_r), "+r"(rem_r));
        uint32_t i1 = t0_r + 1u;
        uint32_t i2 = (rem_r >= 3u) ? (t0_r + 2u) : t0_r;
        const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)t0_r * XB_LOHI_STRIDE_BYTES);
        const HVX_Vector *xt1 = (const HVX_Vector *)(xb_base + (size_t)i1 * XB_LOHI_STRIDE_BYTES);
        const HVX_Vector *xt2 = (const HVX_Vector *)(xb_base + (size_t)i2 * XB_LOHI_STRIDE_BYTES);
        const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_sum[t0_r];
        const HVX_Vector *xc0 = (const HVX_Vector *)g_xb_sc[t0_r];
        const HVX_Vector *xs1 = (const HVX_Vector *)g_xb_sum[i1];
        const HVX_Vector *xc1 = (const HVX_Vector *)g_xb_sc[i1];
        const HVX_Vector *xs2 = (const HVX_Vector *)g_xb_sum[i2];
        const HVX_Vector *xc2 = (const HVX_Vector *)g_xb_sc[i2];

        HVX_Vector a00 = v_zero, a01 = v_zero, a02 = v_zero, a03 = v_zero;
        HVX_Vector a10 = v_zero, a11 = v_zero, a12 = v_zero, a13 = v_zero;
        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            uint32_t xb = sb << 4;
            hvx_accum_sb64_2x4(
                &a00, &a01, &a02, &a03, &a10, &a11, &a12, &a13,
                qv0_s + b, qv1_s + b, s0_s + (sb << 6), s1_s + (sb << 6),
                xt0 + xb, xs0 + sb * 2, xc0 + sb,
                xt1 + xb, xs1 + sb * 2, xc1 + sb,
                xt2 + xb, xs2 + sb * 2, xc2 + sb,
                xt0 + xb, xs0 + sb * 2, xc0 + sb,
                v_0f
            );
        }
        hvx_reduce4_qf32_store_rem(a00, a01, a02, a03, out, rows, t0_r, r + 0u, rem_r);
        hvx_reduce4_qf32_store_rem(a10, a11, a12, a13, out, rows, t0_r, r + 1u, rem_r);
    }
    for (; r < r1; r++) {
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_all + (size_t)r * q_stride);
        const uint16_t *s0 = sc_all + (size_t)r * n_groups;
        uint32_t t0_r = t0, rem_r = rem;
        __asm__ volatile("" : "+r"(t0_r), "+r"(rem_r));
        uint32_t i1 = t0_r + 1u;
        uint32_t i2 = (rem_r >= 3u) ? (t0_r + 2u) : t0_r;
        const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)t0_r * XB_LOHI_STRIDE_BYTES);
        const HVX_Vector *xt1 = (const HVX_Vector *)(xb_base + (size_t)i1 * XB_LOHI_STRIDE_BYTES);
        const HVX_Vector *xt2 = (const HVX_Vector *)(xb_base + (size_t)i2 * XB_LOHI_STRIDE_BYTES);
        const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_sum[t0_r];
        const HVX_Vector *xc0 = (const HVX_Vector *)g_xb_sc[t0_r];
        const HVX_Vector *xs1 = (const HVX_Vector *)g_xb_sum[i1];
        const HVX_Vector *xc1 = (const HVX_Vector *)g_xb_sc[i1];
        const HVX_Vector *xs2 = (const HVX_Vector *)g_xb_sum[i2];
        const HVX_Vector *xc2 = (const HVX_Vector *)g_xb_sc[i2];
        HVX_Vector a0 = v_zero, a1 = v_zero, a2 = v_zero, a3 = v_zero;
        for (uint32_t sb = 0; sb < n_blk64; sb++) {
            uint32_t b = sb << 3;
            uint32_t xb = sb << 4;
            hvx_accum_sb64_1x4(
                &a0, &a1, &a2, &a3, qv0 + b, s0 + (sb << 6),
                xt0 + xb, xs0 + sb * 2, xc0 + sb,
                xt1 + xb, xs1 + sb * 2, xc1 + sb,
                xt2 + xb, xs2 + sb * 2, xc2 + sb,
                xt0 + xb, xs0 + sb * 2, xc0 + sb,
                v_0f
            );
        }
        hvx_reduce4_qf32_store_rem(a0, a1, a2, a3, out, rows, t0_r, r, rem_r);
    }
}

// Peak-GOPS 2-Row x 4-Token Batched Q4 GEMM for cols == 1536 (70% of Gemma 4 E2B!)
__attribute__((noinline))
static void run_q4_gemm_batch_2x4_1536(
    const uint8_t *qs_all, const uint16_t *sc_all, float *out,
    uint32_t rows, uint32_t r0, uint32_t r1_fast, uint32_t batch4, HVX_Vector v_tail_mask, uint32_t tid, uint32_t do_pf
) {
    if (batch4 == 0u) return;
    uint32_t n_tiles = batch4 >> 2;
    uint32_t tile_start = tid;
    while (tile_start >= n_tiles) tile_start -= n_tiles;

    const int8_t *xb_base = g_ctx.xb_lohi_vtcm;
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    if (do_pf && r0 < r1_fast) {
        uint32_t warm = (r1_fast - r0) < 8u ? (r1_fast - r0) : 8u;
        l2fetch_1d(qs_all + (size_t)r0 * 768u, warm * 768u);
    }

    uint32_t r = r0;
    for (; r + 2u <= r1_fast; r += 2u) {
        if (do_pf) {
            uint32_t dr = r - r0;
            if ((dr & 7u) == 0u && r + 8u < r1_fast) {
                uint32_t pf = (r1_fast - (r + 8u)) < 8u ? (r1_fast - (r + 8u)) : 8u;
                l2fetch_1d(qs_all + (size_t)(r + 8u) * 768u, pf * 768u);
            } else if ((dr & 7u) == 6u && r + 2u < r1_fast) {
                uint32_t pf = (r1_fast - (r + 2u)) < 8u ? (r1_fast - (r + 2u)) : 8u;
                l2fetch_1d(sc_all + (size_t)(r + 2u) * 48u, pf * 96u);
            }
        }
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_all + (size_t)r * 768u);
        const HVX_Vector *qv1 = qv0 + 6;
        const uint16_t *s0 = sc_all + (size_t)(r + 0u) * 48u;
        const uint16_t *s1 = sc_all + (size_t)(r + 1u) * 48u;

        uint32_t tile = tile_start;
        for (uint32_t step = 0; step < n_tiles; step++) {
            uint32_t t0 = tile << 2;
            const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 0u) * XB_LOHI_STRIDE_BYTES);
            const HVX_Vector *xt1 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 1u) * XB_LOHI_STRIDE_BYTES);
            const HVX_Vector *xt2 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 2u) * XB_LOHI_STRIDE_BYTES);
            const HVX_Vector *xt3 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 3u) * XB_LOHI_STRIDE_BYTES);
            const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_sum[t0 + 0u];
            const HVX_Vector *xc0 = (const HVX_Vector *)g_xb_sc[t0 + 0u];
            const HVX_Vector *xs1 = (const HVX_Vector *)g_xb_sum[t0 + 1u];
            const HVX_Vector *xc1 = (const HVX_Vector *)g_xb_sc[t0 + 1u];
            const HVX_Vector *xs2 = (const HVX_Vector *)g_xb_sum[t0 + 2u];
            const HVX_Vector *xc2 = (const HVX_Vector *)g_xb_sc[t0 + 2u];
            const HVX_Vector *xs3 = (const HVX_Vector *)g_xb_sum[t0 + 3u];
            const HVX_Vector *xc3 = (const HVX_Vector *)g_xb_sc[t0 + 3u];

            const HVX_Vector *qv0_s = qv0;
            const HVX_Vector *qv1_s = qv1;
            const uint16_t *s0_s = s0;
            const uint16_t *s1_s = s1;
            __asm__ volatile("" : "+r"(qv0_s), "+r"(qv1_s), "+r"(s0_s), "+r"(s1_s));
            HVX_Vector a00 = v_zero, a01 = v_zero, a02 = v_zero, a03 = v_zero;
            HVX_Vector a10 = v_zero, a11 = v_zero, a12 = v_zero, a13 = v_zero;
            hvx_accum_tail6_2x4(
                &a00, &a01, &a02, &a03, &a10, &a11, &a12, &a13,
                qv0_s, qv1_s, s0_s, s1_s, v_tail_mask,
                xt0, xs0, xc0, xt1, xs1, xc1, xt2, xs2, xc2, xt3, xs3, xc3,
                v_0f
            );
            hvx_reduce4_qf32_store(a00, a01, a02, a03, out, rows, t0, r + 0u);
            hvx_reduce4_qf32_store(a10, a11, a12, a13, out, rows, t0, r + 1u);
            if (++tile == n_tiles) tile = 0u;
        }
    }
    for (; r < r1_fast; r++) {
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_all + (size_t)r * 768u);
        HVX_Vector w_sc0 = Q6_V_vand_VV(hvx_load_unaligned(sc_all + (size_t)r * 48u), v_tail_mask);
        uint32_t tile = tile_start;
        for (uint32_t step = 0; step < n_tiles; step++) {
            uint32_t t0 = tile << 2;
            const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 0u) * XB_LOHI_STRIDE_BYTES);
            const HVX_Vector *xt1 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 1u) * XB_LOHI_STRIDE_BYTES);
            const HVX_Vector *xt2 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 2u) * XB_LOHI_STRIDE_BYTES);
            const HVX_Vector *xt3 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 3u) * XB_LOHI_STRIDE_BYTES);
            const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_sum[t0 + 0u];
            const HVX_Vector *xc0 = (const HVX_Vector *)g_xb_sc[t0 + 0u];
            const HVX_Vector *xs1 = (const HVX_Vector *)g_xb_sum[t0 + 1u];
            const HVX_Vector *xc1 = (const HVX_Vector *)g_xb_sc[t0 + 1u];
            const HVX_Vector *xs2 = (const HVX_Vector *)g_xb_sum[t0 + 2u];
            const HVX_Vector *xc2 = (const HVX_Vector *)g_xb_sc[t0 + 2u];
            const HVX_Vector *xs3 = (const HVX_Vector *)g_xb_sum[t0 + 3u];
            const HVX_Vector *xc3 = (const HVX_Vector *)g_xb_sc[t0 + 3u];

            HVX_Vector a0 = v_zero, a1 = v_zero, a2 = v_zero, a3 = v_zero;
            hvx_accum_tail6_1x4(
                &a0, &a1, &a2, &a3, qv0, w_sc0,
                xt0, xs0, xc0, xt1, xs1, xc1, xt2, xs2, xc2, xt3, xs3, xc3,
                v_0f, v_zero
            );
            hvx_reduce4_qf32_store(a0, a1, a2, a3, out, rows, t0, r);
            if (++tile == n_tiles) tile = 0u;
        }
    }
}

// Single-DRAM-pass 2-Row x (rem=2,3) tail for cols == 1536 (Gemma 4 E2B speculative verify B=2, 3!)
__attribute__((noinline))
static void run_q4_gemm_batch_2x4_1536_rem(
    const uint8_t *qs_all, const uint16_t *sc_all, float *out,
    uint32_t rows, uint32_t r0, uint32_t r1_fast, uint32_t t0, uint32_t rem, HVX_Vector v_tail_mask, uint32_t do_pf
) {
    const int8_t *xb_base = g_ctx.xb_lohi_vtcm;
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    if (do_pf && r0 < r1_fast) {
        uint32_t warm = (r1_fast - r0) < 8u ? (r1_fast - r0) : 8u;
        l2fetch_1d(qs_all + (size_t)r0 * 768u, warm * 768u);
    }

    uint32_t r = r0;
    for (; r + 2u <= r1_fast; r += 2u) {
        if (do_pf) {
            uint32_t dr = r - r0;
            if ((dr & 7u) == 0u && r + 8u < r1_fast) {
                uint32_t pf = (r1_fast - (r + 8u)) < 8u ? (r1_fast - (r + 8u)) : 8u;
                l2fetch_1d(qs_all + (size_t)(r + 8u) * 768u, pf * 768u);
            } else if ((dr & 7u) == 6u && r + 2u < r1_fast) {
                uint32_t pf = (r1_fast - (r + 2u)) < 8u ? (r1_fast - (r + 2u)) : 8u;
                l2fetch_1d(sc_all + (size_t)(r + 2u) * 48u, pf * 96u);
            }
        }
        const HVX_Vector *qv0_s = (const HVX_Vector *)(qs_all + (size_t)r * 768u);
        const HVX_Vector *qv1_s = qv0_s + 6;
        const uint16_t *s0_s = sc_all + (size_t)(r + 0u) * 48u;
        const uint16_t *s1_s = sc_all + (size_t)(r + 1u) * 48u;
        uint32_t t0_r = t0, rem_r = rem;
        __asm__ volatile("" : "+r"(qv0_s), "+r"(qv1_s), "+r"(s0_s), "+r"(s1_s), "+r"(t0_r), "+r"(rem_r));
        uint32_t i1 = t0_r + 1u;
        uint32_t i2 = (rem_r >= 3u) ? (t0_r + 2u) : t0_r;
        const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)t0_r * XB_LOHI_STRIDE_BYTES);
        const HVX_Vector *xt1 = (const HVX_Vector *)(xb_base + (size_t)i1 * XB_LOHI_STRIDE_BYTES);
        const HVX_Vector *xt2 = (const HVX_Vector *)(xb_base + (size_t)i2 * XB_LOHI_STRIDE_BYTES);
        const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_sum[t0_r];
        const HVX_Vector *xc0 = (const HVX_Vector *)g_xb_sc[t0_r];
        const HVX_Vector *xs1 = (const HVX_Vector *)g_xb_sum[i1];
        const HVX_Vector *xc1 = (const HVX_Vector *)g_xb_sc[i1];
        const HVX_Vector *xs2 = (const HVX_Vector *)g_xb_sum[i2];
        const HVX_Vector *xc2 = (const HVX_Vector *)g_xb_sc[i2];
        HVX_Vector a00 = v_zero, a01 = v_zero, a02 = v_zero, a03 = v_zero;
        HVX_Vector a10 = v_zero, a11 = v_zero, a12 = v_zero, a13 = v_zero;
        hvx_accum_tail6_2x4(
            &a00, &a01, &a02, &a03, &a10, &a11, &a12, &a13,
            qv0_s, qv1_s, s0_s, s1_s, v_tail_mask,
            xt0, xs0, xc0, xt1, xs1, xc1, xt2, xs2, xc2, xt0, xs0, xc0,
            v_0f
        );
        hvx_reduce4_qf32_store_rem(a00, a01, a02, a03, out, rows, t0_r, r + 0u, rem_r);
        hvx_reduce4_qf32_store_rem(a10, a11, a12, a13, out, rows, t0_r, r + 1u, rem_r);
    }
    for (; r < r1_fast; r++) {
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_all + (size_t)r * 768u);
        HVX_Vector w_sc0 = Q6_V_vand_VV(hvx_load_unaligned(sc_all + (size_t)r * 48u), v_tail_mask);
        uint32_t t0_r = t0, rem_r = rem;
        __asm__ volatile("" : "+r"(t0_r), "+r"(rem_r));
        uint32_t i1 = t0_r + 1u;
        uint32_t i2 = (rem_r >= 3u) ? (t0_r + 2u) : t0_r;
        const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)t0_r * XB_LOHI_STRIDE_BYTES);
        const HVX_Vector *xt1 = (const HVX_Vector *)(xb_base + (size_t)i1 * XB_LOHI_STRIDE_BYTES);
        const HVX_Vector *xt2 = (const HVX_Vector *)(xb_base + (size_t)i2 * XB_LOHI_STRIDE_BYTES);
        const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_sum[t0_r];
        const HVX_Vector *xc0 = (const HVX_Vector *)g_xb_sc[t0_r];
        const HVX_Vector *xs1 = (const HVX_Vector *)g_xb_sum[i1];
        const HVX_Vector *xc1 = (const HVX_Vector *)g_xb_sc[i1];
        const HVX_Vector *xs2 = (const HVX_Vector *)g_xb_sum[i2];
        const HVX_Vector *xc2 = (const HVX_Vector *)g_xb_sc[i2];
        HVX_Vector a0 = v_zero, a1 = v_zero, a2 = v_zero, a3 = v_zero;
        hvx_accum_tail6_1x4(
            &a0, &a1, &a2, &a3, qv0, w_sc0,
            xt0, xs0, xc0, xt1, xs1, xc1, xt2, xs2, xc2, xt0, xs0, xc0,
            v_0f, v_zero
        );
        hvx_reduce4_qf32_store_rem(a0, a1, a2, a3, out, rows, t0_r, r, rem_r);
    }
}

// Peak-GOPS 2-Row x 4-Token Batched Q4 GEMM for cols == 2560 (70% of Gemma 4 E4B & Qwen3.5-4B!)
__attribute__((noinline))
static void run_q4_gemm_batch_2x4_2560(
    const uint8_t *qs_all, const uint16_t *sc_all, float *out,
    uint32_t rows, uint32_t r0, uint32_t r1_fast, uint32_t batch4, HVX_Vector v_tail_mask, uint32_t tid, uint32_t do_pf
) {
    if (batch4 == 0u) return;
    uint32_t n_tiles = batch4 >> 2;
    uint32_t tile_start = tid;
    while (tile_start >= n_tiles) tile_start -= n_tiles;

    const int8_t *xb_base = g_ctx.xb_lohi_vtcm;
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    if (do_pf && r0 < r1_fast) {
        uint32_t warm = (r1_fast - r0) < 8u ? (r1_fast - r0) : 8u;
        l2fetch_1d(qs_all + (size_t)r0 * 1280u, warm * 1280u);
    }

    uint32_t r = r0;
    for (; r + 2u <= r1_fast; r += 2u) {
        if (do_pf) {
            uint32_t dr = r - r0;
            if ((dr & 7u) == 0u && r + 8u < r1_fast) {
                uint32_t pf = (r1_fast - (r + 8u)) < 8u ? (r1_fast - (r + 8u)) : 8u;
                l2fetch_1d(qs_all + (size_t)(r + 8u) * 1280u, pf * 1280u);
            } else if ((dr & 7u) == 6u && r + 2u < r1_fast) {
                uint32_t pf = (r1_fast - (r + 2u)) < 8u ? (r1_fast - (r + 2u)) : 8u;
                l2fetch_1d(sc_all + (size_t)(r + 2u) * 80u, pf * 160u);
            }
        }
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_all + (size_t)r * 1280u);
        const HVX_Vector *qv1 = qv0 + 10;
        const uint16_t *s0 = sc_all + (size_t)r * 80u;
        const uint16_t *s1 = s0 + 80u;

        uint32_t tile = tile_start;
        for (uint32_t step = 0; step < n_tiles; step++) {
            uint32_t t0 = tile << 2;
            const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 0u) * XB_LOHI_STRIDE_BYTES);
            const HVX_Vector *xt1 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 1u) * XB_LOHI_STRIDE_BYTES);
            const HVX_Vector *xt2 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 2u) * XB_LOHI_STRIDE_BYTES);
            const HVX_Vector *xt3 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 3u) * XB_LOHI_STRIDE_BYTES);
            const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_sum[t0 + 0u];
            const HVX_Vector *xc0 = (const HVX_Vector *)g_xb_sc[t0 + 0u];
            const HVX_Vector *xs1 = (const HVX_Vector *)g_xb_sum[t0 + 1u];
            const HVX_Vector *xc1 = (const HVX_Vector *)g_xb_sc[t0 + 1u];
            const HVX_Vector *xs2 = (const HVX_Vector *)g_xb_sum[t0 + 2u];
            const HVX_Vector *xc2 = (const HVX_Vector *)g_xb_sc[t0 + 2u];
            const HVX_Vector *xs3 = (const HVX_Vector *)g_xb_sum[t0 + 3u];
            const HVX_Vector *xc3 = (const HVX_Vector *)g_xb_sc[t0 + 3u];

            const HVX_Vector *qv0_s = qv0;
            const HVX_Vector *qv1_s = qv1;
            const uint16_t *s0_s = s0;
            const uint16_t *s1_s = s1;
            __asm__ volatile("" : "+r"(qv0_s), "+r"(qv1_s), "+r"(s0_s), "+r"(s1_s));
            HVX_Vector a00 = v_zero, a01 = v_zero, a02 = v_zero, a03 = v_zero;
            HVX_Vector a10 = v_zero, a11 = v_zero, a12 = v_zero, a13 = v_zero;
            hvx_accum_sb64_2x4(
                &a00, &a01, &a02, &a03, &a10, &a11, &a12, &a13,
                qv0_s, qv1_s, s0_s, s1_s,
                xt0, xs0, xc0, xt1, xs1, xc1, xt2, xs2, xc2, xt3, xs3, xc3,
                v_0f
            );
            hvx_accum_tail2_2x4(
                &a00, &a01, &a02, &a03, &a10, &a11, &a12, &a13,
                qv0_s + 8, qv1_s + 8, s0_s + 64, s1_s + 64, v_tail_mask, 0u,
                xt0 + 16, xs0, xc0, xt1 + 16, xs1, xc1,
                xt2 + 16, xs2, xc2, xt3 + 16, xs3, xc3,
                2u, 1u, v_0f
            );
            hvx_reduce4_qf32_store(a00, a01, a02, a03, out, rows, t0, r + 0u);
            hvx_reduce4_qf32_store(a10, a11, a12, a13, out, rows, t0, r + 1u);
            if (++tile == n_tiles) tile = 0u;
        }
    }
    for (; r < r1_fast; r++) {
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_all + (size_t)r * 1280u);
        const uint16_t *s0 = sc_all + (size_t)r * 80u;
        HVX_Vector wt0 = Q6_V_vand_VV(hvx_load_unaligned(s0 + 64), v_tail_mask);
        uint32_t tile = tile_start;
        for (uint32_t step = 0; step < n_tiles; step++) {
            uint32_t t0 = tile << 2;
            const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 0u) * XB_LOHI_STRIDE_BYTES);
            const HVX_Vector *xt1 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 1u) * XB_LOHI_STRIDE_BYTES);
            const HVX_Vector *xt2 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 2u) * XB_LOHI_STRIDE_BYTES);
            const HVX_Vector *xt3 = (const HVX_Vector *)(xb_base + (size_t)(t0 + 3u) * XB_LOHI_STRIDE_BYTES);
            const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_sum[t0 + 0u];
            const HVX_Vector *xc0 = (const HVX_Vector *)g_xb_sc[t0 + 0u];
            const HVX_Vector *xs1 = (const HVX_Vector *)g_xb_sum[t0 + 1u];
            const HVX_Vector *xc1 = (const HVX_Vector *)g_xb_sc[t0 + 1u];
            const HVX_Vector *xs2 = (const HVX_Vector *)g_xb_sum[t0 + 2u];
            const HVX_Vector *xc2 = (const HVX_Vector *)g_xb_sc[t0 + 2u];
            const HVX_Vector *xs3 = (const HVX_Vector *)g_xb_sum[t0 + 3u];
            const HVX_Vector *xc3 = (const HVX_Vector *)g_xb_sc[t0 + 3u];

            HVX_Vector a0 = v_zero, a1 = v_zero, a2 = v_zero, a3 = v_zero;
            hvx_accum_sb64_1x4(
                &a0, &a1, &a2, &a3, qv0, s0,
                xt0, xs0, xc0, xt1, xs1, xc1, xt2, xs2, xc2, xt3, xs3, xc3,
                v_0f
            );
            hvx_accum_tail2_1x4(
                &a0, &a1, &a2, &a3, qv0 + 8, wt0,
                xt0 + 16, xs0 + 2, xc0 + 1, xt1 + 16, xs1 + 2, xc1 + 1,
                xt2 + 16, xs2 + 2, xc2 + 1, xt3 + 16, xs3 + 2, xc3 + 1,
                v_0f, v_zero
            );
            hvx_reduce4_qf32_store(a0, a1, a2, a3, out, rows, t0, r);
            if (++tile == n_tiles) tile = 0u;
        }
    }
}

// Single-DRAM-pass 2-Row x (rem=2,3) tail for cols == 2560 (Gemma 4 E4B & Qwen3.5-4B speculative verify B=2, 3!)
__attribute__((noinline))
static void run_q4_gemm_batch_2x4_2560_rem(
    const uint8_t *qs_all, const uint16_t *sc_all, float *out,
    uint32_t rows, uint32_t r0, uint32_t r1_fast, uint32_t t0, uint32_t rem, HVX_Vector v_tail_mask, uint32_t do_pf
) {
    const int8_t *xb_base = g_ctx.xb_lohi_vtcm;
    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    if (do_pf && r0 < r1_fast) {
        uint32_t warm = (r1_fast - r0) < 8u ? (r1_fast - r0) : 8u;
        l2fetch_1d(qs_all + (size_t)r0 * 1280u, warm * 1280u);
    }

    uint32_t r = r0;
    for (; r + 2u <= r1_fast; r += 2u) {
        if (do_pf) {
            uint32_t dr = r - r0;
            if ((dr & 7u) == 0u && r + 8u < r1_fast) {
                uint32_t pf = (r1_fast - (r + 8u)) < 8u ? (r1_fast - (r + 8u)) : 8u;
                l2fetch_1d(qs_all + (size_t)(r + 8u) * 1280u, pf * 1280u);
            } else if ((dr & 7u) == 6u && r + 2u < r1_fast) {
                uint32_t pf = (r1_fast - (r + 2u)) < 8u ? (r1_fast - (r + 2u)) : 8u;
                l2fetch_1d(sc_all + (size_t)(r + 2u) * 80u, pf * 160u);
            }
        }
        const HVX_Vector *qv0_s = (const HVX_Vector *)(qs_all + (size_t)r * 1280u);
        const HVX_Vector *qv1_s = qv0_s + 10;
        const uint16_t *s0_s = sc_all + (size_t)r * 80u;
        const uint16_t *s1_s = s0_s + 80u;
        uint32_t t0_r = t0, rem_r = rem;
        __asm__ volatile("" : "+r"(qv0_s), "+r"(qv1_s), "+r"(s0_s), "+r"(s1_s), "+r"(t0_r), "+r"(rem_r));
        uint32_t i1 = t0_r + 1u;
        uint32_t i2 = (rem_r >= 3u) ? (t0_r + 2u) : t0_r;
        const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)t0_r * XB_LOHI_STRIDE_BYTES);
        const HVX_Vector *xt1 = (const HVX_Vector *)(xb_base + (size_t)i1 * XB_LOHI_STRIDE_BYTES);
        const HVX_Vector *xt2 = (const HVX_Vector *)(xb_base + (size_t)i2 * XB_LOHI_STRIDE_BYTES);
        const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_sum[t0_r];
        const HVX_Vector *xc0 = (const HVX_Vector *)g_xb_sc[t0_r];
        const HVX_Vector *xs1 = (const HVX_Vector *)g_xb_sum[i1];
        const HVX_Vector *xc1 = (const HVX_Vector *)g_xb_sc[i1];
        const HVX_Vector *xs2 = (const HVX_Vector *)g_xb_sum[i2];
        const HVX_Vector *xc2 = (const HVX_Vector *)g_xb_sc[i2];
        HVX_Vector a00 = v_zero, a01 = v_zero, a02 = v_zero, a03 = v_zero;
        HVX_Vector a10 = v_zero, a11 = v_zero, a12 = v_zero, a13 = v_zero;
        hvx_accum_sb64_2x4(
            &a00, &a01, &a02, &a03, &a10, &a11, &a12, &a13,
            qv0_s, qv1_s, s0_s, s1_s,
            xt0, xs0, xc0, xt1, xs1, xc1, xt2, xs2, xc2, xt0, xs0, xc0,
            v_0f
        );
        hvx_accum_tail2_2x4(
            &a00, &a01, &a02, &a03, &a10, &a11, &a12, &a13,
            qv0_s + 8, qv1_s + 8, s0_s + 64, s1_s + 64, v_tail_mask, 0u,
            xt0 + 16, xs0, xc0, xt1 + 16, xs1, xc1,
            xt2 + 16, xs2, xc2, xt0 + 16, xs0, xc0,
            2u, 1u, v_0f
        );
        hvx_reduce4_qf32_store_rem(a00, a01, a02, a03, out, rows, t0_r, r + 0u, rem_r);
        hvx_reduce4_qf32_store_rem(a10, a11, a12, a13, out, rows, t0_r, r + 1u, rem_r);
    }
    for (; r < r1_fast; r++) {
        const HVX_Vector *qv0 = (const HVX_Vector *)(qs_all + (size_t)r * 1280u);
        const uint16_t *s0 = sc_all + (size_t)r * 80u;
        HVX_Vector wt0 = Q6_V_vand_VV(hvx_load_unaligned(s0 + 64), v_tail_mask);
        uint32_t t0_r = t0, rem_r = rem;
        __asm__ volatile("" : "+r"(t0_r), "+r"(rem_r));
        uint32_t i1 = t0_r + 1u;
        uint32_t i2 = (rem_r >= 3u) ? (t0_r + 2u) : t0_r;
        const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)t0_r * XB_LOHI_STRIDE_BYTES);
        const HVX_Vector *xt1 = (const HVX_Vector *)(xb_base + (size_t)i1 * XB_LOHI_STRIDE_BYTES);
        const HVX_Vector *xt2 = (const HVX_Vector *)(xb_base + (size_t)i2 * XB_LOHI_STRIDE_BYTES);
        const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_sum[t0_r];
        const HVX_Vector *xc0 = (const HVX_Vector *)g_xb_sc[t0_r];
        const HVX_Vector *xs1 = (const HVX_Vector *)g_xb_sum[i1];
        const HVX_Vector *xc1 = (const HVX_Vector *)g_xb_sc[i1];
        const HVX_Vector *xs2 = (const HVX_Vector *)g_xb_sum[i2];
        const HVX_Vector *xc2 = (const HVX_Vector *)g_xb_sc[i2];
        HVX_Vector a0 = v_zero, a1 = v_zero, a2 = v_zero, a3 = v_zero;
        hvx_accum_sb64_1x4(
            &a0, &a1, &a2, &a3, qv0, s0,
            xt0, xs0, xc0, xt1, xs1, xc1, xt2, xs2, xc2, xt0, xs0, xc0,
            v_0f
        );
        hvx_accum_tail2_1x4(
            &a0, &a1, &a2, &a3, qv0 + 8, wt0,
            xt0 + 16, xs0 + 2, xc0 + 1, xt1 + 16, xs1 + 2, xc1 + 1,
            xt2 + 16, xs2 + 2, xc2 + 1, xt0 + 16, xs0 + 2, xc0 + 1,
            v_0f, v_zero
        );
        hvx_reduce4_qf32_store_rem(a0, a1, a2, a3, out, rows, t0_r, r, rem_r);
    }
}

// Single-token interleaved-VTCM helper for batch % 4 remainder and arbitrary rem_hvx
static inline HVX_Vector hvx_accum_sb64_interleaved(
    HVX_Vector acc_qf32, const HVX_Vector * __restrict qv, const uint16_t * __restrict s_ptr,
    const HVX_Vector * __restrict xt, HVX_Vector x_sum_lo, HVX_Vector x_sum_hi, HVX_Vector x_sc_hf, HVX_Vector v_0f
) {
    HVX_Vector d0 = hvx_q4_dot8_raw(qv[0], xt[0], xt[1], v_0f);
    HVX_Vector d1 = hvx_q4_dot8_raw(qv[1], xt[2], xt[3], v_0f);
    HVX_Vector d2 = hvx_q4_dot8_raw(qv[2], xt[4], xt[5], v_0f);
    HVX_Vector d3 = hvx_q4_dot8_raw(qv[3], xt[6], xt[7], v_0f);
    HVX_Vector dots_lo = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d0, d1, d2, d3), x_sum_lo);

    d0 = hvx_q4_dot8_raw(qv[4], xt[8],  xt[9],  v_0f);
    d1 = hvx_q4_dot8_raw(qv[5], xt[10], xt[11], v_0f);
    d2 = hvx_q4_dot8_raw(qv[6], xt[12], xt[13], v_0f);
    d3 = hvx_q4_dot8_raw(qv[7], xt[14], xt[15], v_0f);
    HVX_Vector dots_hi = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d0, d1, d2, d3), x_sum_hi);

    HVX_VectorPair dots_eo = Q6_W_vdeal_VVR(dots_hi, dots_lo, -4);
    HVX_Vector w_sc_hf = hvx_load_unaligned(s_ptr);
    HVX_VectorPair sc_eo = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, x_sc_hf);
    acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(dots_eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_eo))));
    acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(dots_eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_eo))));
    return acc_qf32;
}

__attribute__((noinline))
static HVX_Vector hvx_accum_tail_gen_interleaved(
    HVX_Vector acc_qf32, const HVX_Vector *qv, HVX_Vector w_sc_hf, uint32_t rem_hvx,
    const HVX_Vector *xt, HVX_Vector x_sum_lo, HVX_Vector x_sum_hi, HVX_Vector x_sc_hf,
    HVX_Vector v_0f, HVX_Vector v_zero
) {
    HVX_Vector d0 = v_zero, d1 = v_zero, d2 = v_zero, d3 = v_zero;
    if (rem_hvx >= 1) d0 = hvx_q4_dot8_raw(qv[0], xt[0], xt[1], v_0f);
    if (rem_hvx >= 2) d1 = hvx_q4_dot8_raw(qv[1], xt[2], xt[3], v_0f);
    if (rem_hvx >= 3) d2 = hvx_q4_dot8_raw(qv[2], xt[4], xt[5], v_0f);
    if (rem_hvx >= 4) d3 = hvx_q4_dot8_raw(qv[3], xt[6], xt[7], v_0f);
    HVX_Vector dots_lo = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d0, d1, d2, d3), x_sum_lo);

    HVX_Vector dots_hi = v_zero;
    if (rem_hvx > 4) {
        HVX_Vector d4 = v_zero, d5 = v_zero, d6 = v_zero;
        if (rem_hvx >= 5) d4 = hvx_q4_dot8_raw(qv[4], xt[8],  xt[9],  v_0f);
        if (rem_hvx >= 6) d5 = hvx_q4_dot8_raw(qv[5], xt[10], xt[11], v_0f);
        if (rem_hvx >= 7) d6 = hvx_q4_dot8_raw(qv[6], xt[12], xt[13], v_0f);
        dots_hi = Q6_Vw_vsub_VwVw(hvx_pack32_dots_raw(d4, d5, d6, v_zero), x_sum_hi);
    }
    HVX_VectorPair dots_eo = Q6_W_vdeal_VVR(dots_hi, dots_lo, -4);
    HVX_VectorPair sc_eo = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, x_sc_hf);
    acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(dots_eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc_eo))));
    acc_qf32 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(dots_eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc_eo))));
    return acc_qf32;
}

// Core batched Q4_G32 GEMM range runner (shared by DDR l2fetch path and VTCM UDMA tiles).
// `out` points to row 0 of the range (`jb->out` for DDR, `jb->out + r_cur` for a VTCM tile),
// and `out_stride` is the full matrix `rows` so `out[t * out_stride + r]` writes exact token-major output.
__attribute__((noinline))
static void run_q4_gemm_batch_range_core(
    const uint8_t *qs_all, const uint16_t *sc_all, float *out,
    uint32_t out_stride, uint32_t r0, uint32_t r1, uint32_t r1_fast,
    uint32_t cols, uint32_t batch, HVX_Vector v_tail_mask, uint64_t *sc_pad64,
    uint32_t tid, uint32_t do_pf
) {
    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    uint32_t n_hvx = cols >> 8;
    uint32_t n_blk64 = n_hvx >> 3;
    uint32_t rem_hvx = n_hvx & 7u;
    uint32_t rem_u64 = rem_hvx << 1;
    uint32_t pf_rows = (q_stride <= 2048u) ? 8u : 4u;

    HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    HVX_Vector v_zero = Q6_V_vzero();

    // Fast peak-GOPS 2x4 leaf dispatch for batch4 = batch & ~3u AND single-DRAM-pass 2x4_rem for rem = 2, 3!
    uint32_t batch4 = batch & ~3u;
    uint32_t rem = batch & 3u;
    uint32_t r_start = r0;
    uint32_t r_done_b4 = r0;
    if (rem_hvx == 0u) {
        if (batch4 > 0u) {
            run_q4_gemm_batch_2x4_blk64(qs_all, sc_all, out, out_stride, r0, r1, n_blk64, batch4, tid, do_pf);
            r_done_b4 = r1;
        }
        if (rem >= 2u) {
            run_q4_gemm_batch_2x4_blk64_rem(qs_all, sc_all, out, out_stride, r0, r1, n_blk64, batch4, rem, do_pf);
            return;
        }
        if (rem == 0u) return;
    } else if (cols == 1536u && r1_fast > r0) {
        if (batch4 > 0u) {
            run_q4_gemm_batch_2x4_1536(qs_all, sc_all, out, out_stride, r0, r1_fast, batch4, v_tail_mask, tid, do_pf);
            r_done_b4 = r1_fast;
        }
        if (rem >= 2u) {
            run_q4_gemm_batch_2x4_1536_rem(qs_all, sc_all, out, out_stride, r0, r1_fast, batch4, rem, v_tail_mask, do_pf);
            r_start = r1_fast;
        } else if (rem == 0u) {
            r_start = r1_fast;
        }
    } else if (cols == 2560u && r1_fast > r0) {
        if (batch4 > 0u) {
            run_q4_gemm_batch_2x4_2560(qs_all, sc_all, out, out_stride, r0, r1_fast, batch4, v_tail_mask, tid, do_pf);
            r_done_b4 = r1_fast;
        }
        if (rem >= 2u) {
            run_q4_gemm_batch_2x4_2560_rem(qs_all, sc_all, out, out_stride, r0, r1_fast, batch4, rem, v_tail_mask, do_pf);
            r_start = r1_fast;
        } else if (rem == 0u) {
            r_start = r1_fast;
        }
    }

    const int8_t *xb_base = g_ctx.xb_lohi_vtcm;

    for (uint32_t r = r_start; r < r1; r++) {
        if (do_pf) {
            uint32_t dr = r - r_start;
            if ((dr & (pf_rows - 1u)) == 0u && r + pf_rows < r1) {
                uint32_t pf = (r1 - (r + pf_rows)) < pf_rows ? (r1 - (r + pf_rows)) : pf_rows;
                l2fetch_1d(qs_all + (size_t)(r + pf_rows) * q_stride, pf * q_stride);
            } else if ((dr & (pf_rows - 1u)) == (pf_rows - 1u) && r + 1u < r1) {
                uint32_t pf = (r1 - (r + 1u)) < pf_rows ? (r1 - (r + 1u)) : pf_rows;
                l2fetch_1d(sc_all + (size_t)(r + 1u) * n_groups, pf * (n_groups << 1));
            }
        }
        const HVX_Vector *qv = (const HVX_Vector *)(qs_all + (size_t)r * q_stride);
        const uint16_t *s_row = sc_all + (size_t)r * n_groups;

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

        uint32_t t0 = (r < r_done_b4) ? batch4 : 0u;
        for (; t0 + 2u <= batch; t0 += 4u) {
            uint32_t rem_t = batch - t0;
            uint32_t i1 = t0 + 1u;
            uint32_t i2 = (rem_t >= 3u) ? (t0 + 2u) : t0;
            uint32_t i3 = (rem_t >= 4u) ? (t0 + 3u) : t0;
            const HVX_Vector *xt0 = (const HVX_Vector *)(xb_base + (size_t)t0 * XB_LOHI_STRIDE_BYTES);
            const HVX_Vector *xt1 = (const HVX_Vector *)(xb_base + (size_t)i1 * XB_LOHI_STRIDE_BYTES);
            const HVX_Vector *xt2 = (const HVX_Vector *)(xb_base + (size_t)i2 * XB_LOHI_STRIDE_BYTES);
            const HVX_Vector *xt3 = (const HVX_Vector *)(xb_base + (size_t)i3 * XB_LOHI_STRIDE_BYTES);
            const HVX_Vector *xs0 = (const HVX_Vector *)g_xb_sum[t0];
            const HVX_Vector *xc0 = (const HVX_Vector *)g_xb_sc[t0];
            const HVX_Vector *xs1 = (const HVX_Vector *)g_xb_sum[i1];
            const HVX_Vector *xc1 = (const HVX_Vector *)g_xb_sc[i1];
            const HVX_Vector *xs2 = (const HVX_Vector *)g_xb_sum[i2];
            const HVX_Vector *xc2 = (const HVX_Vector *)g_xb_sc[i2];
            const HVX_Vector *xs3 = (const HVX_Vector *)g_xb_sum[i3];
            const HVX_Vector *xc3 = (const HVX_Vector *)g_xb_sc[i3];

            HVX_Vector a0 = v_zero, a1 = v_zero, a2 = v_zero, a3 = v_zero;
            for (uint32_t sb = 0; sb < n_blk64; sb++) {
                uint32_t b = sb << 3;
                uint32_t xb = sb << 4;
                hvx_accum_sb64_1x4(
                    &a0, &a1, &a2, &a3, qv + b, s_row + (sb << 6),
                    xt0 + xb, xs0 + sb * 2, xc0 + sb,
                    xt1 + xb, xs1 + sb * 2, xc1 + sb,
                    xt2 + xb, xs2 + sb * 2, xc2 + sb,
                    xt3 + xb, xs3 + sb * 2, xc3 + sb,
                    v_0f
                );
            }
            if (rem_hvx == 1u) {
                uint32_t b = n_blk64 << 3, xb = n_blk64 << 4;
                hvx_accum_tail1_1x4(
                    &a0, &a1, &a2, &a3, qv + b, w_sc_tail,
                    xt0 + xb, xs0 + n_blk64 * 2, xc0 + n_blk64,
                    xt1 + xb, xs1 + n_blk64 * 2, xc1 + n_blk64,
                    xt2 + xb, xs2 + n_blk64 * 2, xc2 + n_blk64,
                    xt3 + xb, xs3 + n_blk64 * 2, xc3 + n_blk64,
                    v_0f, v_zero
                );
            } else if (rem_hvx == 2u) {
                uint32_t b = n_blk64 << 3, xb = n_blk64 << 4;
                hvx_accum_tail2_1x4(
                    &a0, &a1, &a2, &a3, qv + b, w_sc_tail,
                    xt0 + xb, xs0 + n_blk64 * 2, xc0 + n_blk64,
                    xt1 + xb, xs1 + n_blk64 * 2, xc1 + n_blk64,
                    xt2 + xb, xs2 + n_blk64 * 2, xc2 + n_blk64,
                    xt3 + xb, xs3 + n_blk64 * 2, xc3 + n_blk64,
                    v_0f, v_zero
                );
            } else if (rem_hvx == 4u) {
                uint32_t b = n_blk64 << 3, xb = n_blk64 << 4;
                hvx_accum_tail4_1x4(
                    &a0, &a1, &a2, &a3, qv + b, w_sc_tail,
                    xt0 + xb, xs0 + n_blk64 * 2, xc0 + n_blk64,
                    xt1 + xb, xs1 + n_blk64 * 2, xc1 + n_blk64,
                    xt2 + xb, xs2 + n_blk64 * 2, xc2 + n_blk64,
                    xt3 + xb, xs3 + n_blk64 * 2, xc3 + n_blk64,
                    v_0f, v_zero
                );
            } else if (rem_hvx == 6u) {
                uint32_t b = n_blk64 << 3, xb = n_blk64 << 4;
                hvx_accum_tail6_1x4(
                    &a0, &a1, &a2, &a3, qv + b, w_sc_tail,
                    xt0 + xb, xs0 + n_blk64 * 2, xc0 + n_blk64,
                    xt1 + xb, xs1 + n_blk64 * 2, xc1 + n_blk64,
                    xt2 + xb, xs2 + n_blk64 * 2, xc2 + n_blk64,
                    xt3 + xb, xs3 + n_blk64 * 2, xc3 + n_blk64,
                    v_0f, v_zero
                );
            } else if (rem_hvx > 0u) {
                uint32_t b = n_blk64 << 3, xb = n_blk64 << 4;
                a0 = hvx_accum_tail_gen_interleaved(a0, qv + b, w_sc_tail, rem_hvx, xt0 + xb, xs0[n_blk64 * 2], xs0[n_blk64 * 2 + 1], xc0[n_blk64], v_0f, v_zero);
                a1 = hvx_accum_tail_gen_interleaved(a1, qv + b, w_sc_tail, rem_hvx, xt1 + xb, xs1[n_blk64 * 2], xs1[n_blk64 * 2 + 1], xc1[n_blk64], v_0f, v_zero);
                a2 = hvx_accum_tail_gen_interleaved(a2, qv + b, w_sc_tail, rem_hvx, xt2 + xb, xs2[n_blk64 * 2], xs2[n_blk64 * 2 + 1], xc2[n_blk64], v_0f, v_zero);
                a3 = hvx_accum_tail_gen_interleaved(a3, qv + b, w_sc_tail, rem_hvx, xt3 + xb, xs3[n_blk64 * 2], xs3[n_blk64 * 2 + 1], xc3[n_blk64], v_0f, v_zero);
            }
            hvx_reduce4_qf32_store_rem(a0, a1, a2, a3, out, out_stride, t0, r, rem_t);
        }
        if (t0 < batch) {
            uint32_t t = t0;
            const HVX_Vector *xt = (const HVX_Vector *)(xb_base + (size_t)t * XB_LOHI_STRIDE_BYTES);
            const HVX_Vector *xs = (const HVX_Vector *)g_xb_sum[t];
            const HVX_Vector *xc = (const HVX_Vector *)g_xb_sc[t];
            HVX_Vector a = v_zero;
            for (uint32_t sb = 0; sb < n_blk64; sb++) {
                uint32_t b = sb << 3, xb = sb << 4;
                a = hvx_accum_sb64_interleaved(a, qv + b, s_row + (sb << 6), xt + xb, xs[sb * 2], xs[sb * 2 + 1], xc[sb], v_0f);
            }
            if (rem_hvx > 0u) {
                uint32_t b = n_blk64 << 3, xb = n_blk64 << 4;
                a = hvx_accum_tail_gen_interleaved(a, qv + b, w_sc_tail, rem_hvx, xt + xb, xs[n_blk64 * 2], xs[n_blk64 * 2 + 1], xc[n_blk64], v_0f, v_zero);
            }
            out[(size_t)t * out_stride + r] = hvx_reduce_qf32_scalar(a);
        }
    }
}

// 4-HVX Batched Multi-Token Q4_G32 GEMM (2x4 peak-GOPS + bank-staggered VTCM + tid-staggered tiles!)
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

    uint32_t r1_fast = r1;
    if (rem_hvx > 0u && r1_fast == rows) {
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
            uint32_t r1_fast_fb = r1;
            if (rem_hvx > 0u && r1_fast_fb == rows) {
                uint32_t tail_safe = (256u + sc_row_bytes - 1u) / sc_row_bytes;
                uint32_t limit = (rows > tail_safe) ? (rows - tail_safe) : 0u;
                if (r1_fast_fb > limit) r1_fast_fb = (limit > r_cur) ? limit : r_cur;
            }
            run_q4_gemm_batch_range_core(
                jb->qs_all, jb->sc_all, jb->out, rows, r_cur, r1, r1_fast_fb,
                cols, batch, v_tail_mask, sc_pad64, tid, 1u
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
            udma_build_1d(dq, ds,   jb->qs_all + (size_t)r_next * q_stride, slot_buf[nxt] + 0u,          take_next * q_stride,     ctrl_flags);
            udma_build_1d(ds, NULL, jb->sc_all + (size_t)r_next * n_groups, slot_buf[nxt] + 96u * 1024u, take_next * sc_row_bytes, ctrl_flags);
            udma_desc_publish(dq);
            udma_desc_publish(ds);
            udma_start(dq);
        }

        const uint8_t *qs_tile = slot_buf[cur];
        const uint16_t *sc_tile = (const uint16_t *)(slot_buf[cur] + 96u * 1024u);
        run_q4_gemm_batch_range_core(
            qs_tile, sc_tile, jb->out + r_cur, rows, 0u, take_cur, take_cur,
            cols, batch, v_tail_mask, sc_pad64, tid, 0u
        );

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
    if (rem > 0u && r1_fast == rows) {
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
        __asm__ volatile("" : "+r"(xq0), "+r"(xq1), "+r"(xq2), "+r"(xq3), "+r"(x_sc_hf_v), "+r"(x_sum_x3_v));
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
    float *thr_acc = ej->thr_out[tid];
    __builtin_memset(thr_acc, 0, (size_t)hs * sizeof(float));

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
        float w_k = ej->top_w[k];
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
            float dv0, dv1;
            hvx_reduce2_qf32_store(a0, a1, &dv0, &dv1);
            thr_acc[r + 0u] += w_k * dv0;
            thr_acc[r + 1u] += w_k * dv1;
        }
        if (r < d_r1_fast) {
            HVX_Vector a0 = hvx_q2g32_dot_row_fast_acc(
                (const HVX_Vector *)(down_qs + (size_t)r * d_q_stride),
                down_sc + (size_t)r * d_n_groups,
                d_n_hvx, dx0, dx1, dx2, dx3, d_xsc, d_xsum, v_03, v_zero, v_d_mask
            );
            thr_acc[r] += w_k * hvx_reduce_qf32_scalar(a0);
            r++;
        }
        for (; r < hs; r++) {
            float dv = hvx_q2g32_dot_row_safe(
                (const HVX_Vector *)(down_qs + (size_t)r * d_q_stride),
                down_sc + (size_t)r * d_n_groups,
                d_n_hvx, dx0, dx1, dx2, dx3, d_xsc, d_xsum, v_03, v_zero, sc_pad64
            );
            thr_acc[r] += w_k * dv;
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
        __asm__ volatile("" : "+r"(x_lo_v), "+r"(x_hi_v), "+r"(x_sc_hf_v), "+r"(x_sum_v));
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
        a0 = hvx_accum_tail2_aligned(a0, q0 + tb, ws0, x_lo_v + tb, x_hi_v + tb, tx_sum, tx_sc, v_0f, v_zero);
        a1 = hvx_accum_tail2_aligned(a1, q1 + tb, ws1, x_lo_v + tb, x_hi_v + tb, tx_sum, tx_sc, v_0f, v_zero);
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
        a0 = hvx_accum_tail2_aligned(a0, q0 + tb, ws0, x_lo_v + tb, x_hi_v + tb, x_sum_v[n_blk64 * 2u], x_sc_hf_v[n_blk64], v_0f, v_zero);
        out_sub[r] = hvx_reduce_qf32_scalar(a0);
    }
}

__attribute__((noinline))
static void run_q4_gemv_vtcm_rem4(
    const uint8_t * __restrict qs_sub, const uint16_t * __restrict sc_sub, float * __restrict out_sub,
    uint32_t n_rows, uint32_t cols, HVX_Vector v_tail_mask
) {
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
        __asm__ volatile("" : "+r"(x_lo_v), "+r"(x_hi_v), "+r"(x_sc_hf_v), "+r"(x_sum_v));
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
        __asm__ volatile("" : "+r"(x_lo_v), "+r"(x_hi_v), "+r"(x_sum_v), "+r"(x_sc_hf_v));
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

        __asm__ volatile("" : "+v"(acc0), "+r"(qv1), "+r"(s1));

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
            acc_qf32, q_row + (b << 7), w_sc_hf, rem_hvx, 1u,
            x_lo_v + b, x_hi_v + b, x_sum_v[n_blk64 * 2u], x_sum_v[n_blk64 * 2u + 1u], x_sc_hf_v[n_blk64],
            v_0f, v_zero
        );
        out_sub[r] = hvx_reduce_qf32_scalar(acc_qf32);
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
            acc_qf32, q_row + (b << 7), w_sc_hf, rem_hvx, 1u,
            x_lo_v + b, x_hi_v + b, x_sum_v[n_blk64 * 2u], x_sum_v[n_blk64 * 2u + 1u], x_sc_hf_v[n_blk64],
            v_0f, v_zero
        );
        out_sub[r] = hvx_reduce_qf32_scalar(acc_qf32);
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
    if (rem_hvx > 0u && r_fast_end == rows) {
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
            run_q4_gemv_fallback_range(job, r_cur, r1, v_tail_mask, sc_pad64);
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
        run_q4_gemv_subblock_vtcm(qs_tile, sc_tile, job->out + r_cur, take_cur, cols, v_tail_mask);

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
#include "q2_hvx.inc"

// 4-HVX Pure-HVX `.aegon` Q2_G64 (2.25 bpw) MoE Experts (sequential gate->up->down,
// 2-row interleaved, cross-handoff l2fetch, pure-HVX SiLU + FWHT + Q2_G64 quantize).
__attribute__((noinline))
static void run_q2g64_experts_slice(uint32_t tid) {
    const q2k_experts_job_t *ej = &g_ctx.q2k_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t top_k = ej->top_k;
    uint32_t hs = ej->hs;
    uint32_t inter = ej->inter;
    float *thr_acc = ej->thr_out[tid];
    __builtin_memset(thr_acc, 0, (size_t)hs * sizeof(float));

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
        float w_k = ej->top_w[k];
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
            float dv0, dv1;
            hvx_reduce2_qf32_store(a0, a1, &dv0, &dv1);
            thr_acc[r + 0u] += w_k * dv0;
            thr_acc[r + 1u] += w_k * dv1;
        }
        if (r < d_r1_fast) {
            HVX_Vector a0 = hvx_q2g64_dot_row_mod16(
                (const HVX_Vector *)(down_qs + (size_t)r * d_q_stride),
                down_sc_b, (size_t)r * d_sc_row_bytes,
                d_n_hvx, dx0, dx1, dx2, dx3, d_xsc, d_xse, d_xso, v_03, v_zero, v_d_mask
            );
            thr_acc[r] += w_k * hvx_reduce_qf32_scalar(a0);
            r++;
        }
        for (; r < hs; r++) {
            float dv = hvx_q2g64_dot_row_safe_raw(
                (const HVX_Vector *)(down_qs + (size_t)r * d_q_stride),
                down_sc + (size_t)r * d_n_groups,
                inter, dx0, dx1, dx2, dx3, d_xsc, d_xse, d_xso, sc_pad64
            );
            thr_acc[r] += w_k * dv;
        }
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
        case JOB_KIND_GEGLU_QB:       run_geglu_quant_batch_slice(tid); break;
        case JOB_KIND_ATTN_B:         run_attn_batch_slice(tid); break;
        case JOB_KIND_GEMV_GLU_QUANT: run_q4_gemv_glu_quant_slice(tid); break;
        case JOB_KIND_GEMV_UDMA:      run_q4_gemv_udma_slice(tid); break;
        case JOB_KIND_Q2G32_EXPERTS:  run_q2g32_experts_slice(tid); break;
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
        case JOB_KIND_Q2G64_EXPERTS:          run_q2g64_experts_slice(tid); break;
        case JOB_KIND_Q4_GEMM_B_UDMA:         run_q4_gemm_batch_udma_slice(tid); break;
        case JOB_KIND_Q3_GEMM_B_UDMA:         run_q3_gemm_batch_udma_slice(tid); break;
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

static void dispatch_q4_gemv(const uint8_t *qs_all, const uint16_t *sc_all, uint32_t rows, uint32_t cols, uint32_t row_stride, float *out) {
    g_ctx.job_kind = JOB_KIND_GEMV;
    g_ctx.job.qs_all = qs_all;
    g_ctx.job.sc_all = sc_all;
    g_ctx.job.rows = rows;
    g_ctx.job.cols = cols;
    g_ctx.job.row_stride = row_stride;
    g_ctx.job.udma_mode = 0u;
    g_ctx.job.udma_tile_cap = UDMA_DEFAULT_TILE_CAP;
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
    g_ctx.job.udma_status = 0u;
    g_ctx.job.udma_flags = 0u;
    g_ctx.job.out = out;
    dispatch_current_job();
    if (out_dm_status) *out_dm_status |= g_ctx.job.udma_status;
    if (out_sw_flags)  *out_sw_flags  |= g_ctx.job.udma_flags;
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

static void dispatch_glu_quant_ex(
    const float *gate, const float *up, uint32_t cols,
    uint32_t is_silu, uint32_t dst_dtype, uint32_t had_log2
) {
    g_ctx.quant_job.src0 = gate;
    g_ctx.quant_job.src1 = up;
    g_ctx.quant_job.cols = cols;
    g_ctx.quant_job.batch = 1u;
    g_ctx.quant_job.had_log2 = had_log2;
    g_ctx.quant_job.qmask = qmask_for_dtype(dst_dtype);
    if (dst_dtype == MAT_DTYPE_Q2_G64) {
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

static void dispatch_f32_gemv(
    const float *mat0, const float *mat1, const float *x,
    float *out0, float *out1, uint32_t rows, uint32_t cols
) {
    g_ctx.job_kind = JOB_KIND_F32_GEMV;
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
    if (qurt_hvx_lock && qurt_hvx_lock(1) == 0) locked = 1;
    dispatch_current_job();
    if (locked && qurt_hvx_unlock) qurt_hvx_unlock();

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
    if (req_thr < 1) req_thr = 1;
    if (req_thr > MAX_WORKERS) req_thr = MAX_WORKERS;
    if (req_vtcm == 0) req_vtcm = 8u * 1024u * 1024u;

    uint64_t *out = (uint64_t *)pra[n_in].buf.pv;
    uint32_t has_out4 = (pra[n_in].buf.nLen >= 40u) ? 1u : 0u;
    if (g_ctx.initialized) {
        out[0] = 0; out[1] = g_ctx.vtcm_bytes; out[2] = g_ctx.n_threads; out[3] = 0xff;
        uint64_t udma_res = has_udma_param ? udma_apply_init_flags(udma_flags) : 0ULL;
        if (has_out4) out[4] = udma_res;
        return 0;
    }

    uint32_t pmask = vote_turbo_power();

    void *vtcm = HAP_request_VTCM ? HAP_request_VTCM(req_vtcm, 0) : NULL;
    if (!vtcm && HAP_request_VTCM) {
        req_vtcm = 4u * 1024u * 1024u;
        vtcm = HAP_request_VTCM(req_vtcm, 0);
    }
    if (!vtcm || req_vtcm < VTCM_TOTAL_USED_BYTES) {
        if (vtcm && HAP_release_VTCM) HAP_release_VTCM(vtcm);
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
    // 32-token batched Q2_G64 prefill activations in VTCM @ +2688 KB (516 KB, total VTCM used = 3204 KB <= 4 MB!)
    g_ctx.xb_q2g64_vtcm = (int8_t *)(base + VTCM_XB_Q2G64_OFF);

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
    uint64_t udma_res = has_udma_param ? udma_apply_init_flags(udma_flags) : 0ULL;
    out[0] = 0;
    out[1] = g_ctx.vtcm_bytes;
    out[2] = g_ctx.n_threads;
    out[3] = pmask;
    if (has_out4) out[4] = udma_res;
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
    uint32_t has_udma_mode = (pra[2].buf.nLen >= 24u) ? 1u : 0u;
    uint32_t udma_mode     = has_udma_mode ? p[5] : 0u;
    uint32_t udma_tile_cap = (pra[2].buf.nLen >= 28u && p[6] > 0u) ? p[6] : UDMA_DEFAULT_TILE_CAP;
    const uint8_t *mat = mat_dsp_va ? (const uint8_t *)(uintptr_t)mat_dsp_va : (const uint8_t *)pra[0].buf.pv;
    const float *x = (const float *)pra[1].buf.pv;

    float *y = (float *)pra[n_in].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 1].buf.pv;

    int locked = 0;
    if (qurt_hvx_lock && qurt_hvx_lock(1) == 0) locked = 1;

    uint32_t udma_status_acc = 0u;
    uint32_t udma_flags_acc  = 0u;
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    for (uint32_t it = 0; it < iters; it++) {
        dispatch_quant_act(x, cols);
        if (has_udma_mode) {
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

    if (locked && qurt_hvx_unlock) qurt_hvx_unlock();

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

    (void)norm_buf;
    if (sd->num_layers > 0u) {
        const layer_desc_t *L0 = &sd->layers[0];
        uint32_t qm0 = qmask_for_dtype(mat_dtype_at(L0->mat_dtypes, 0u));
        if (!L0->is_kv_shared) {
            qm0 |= qmask_for_dtype(mat_dtype_at(L0->mat_dtypes, 1u));
            qm0 |= qmask_for_dtype(mat_dtype_at(L0->mat_dtypes, 2u));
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
        dispatch_mat_gemv(mat_dtype_at(md, 0u), slab + L->q_qs_off, slab + L->q_hi_off, (const uint16_t *)(slab + L->q_sc_off), q_dim, hs, q_buf);

        const float *q_nw = (const float *)(slab + L->q_norm_off);
        for (uint32_t head = 0; head < n_heads; head++) {
            float *qh = q_buf + head * hd;
            dsp_rmsnorm(qh, q_nw, hd, eps, qh);
            hvx_rope_head(qh, hd, cos_t, sin_t);
        }

        uint16_t *kv_k_hf = (uint16_t *)(kv_buf + L->kv_k_off);
        uint16_t *kv_v_hf = (uint16_t *)(kv_buf + L->kv_v_off);
        uint32_t kv_stride = n_kv * hd;

        if (!L->is_kv_shared) {
            dispatch_mat_gemv(mat_dtype_at(md, 1u), slab + L->k_qs_off, slab + L->k_hi_off, (const uint16_t *)(slab + L->k_sc_off), kv_dim, hs, k_buf);
            dispatch_mat_gemv(mat_dtype_at(md, 2u), slab + L->v_qs_off, slab + L->v_hi_off, (const uint16_t *)(slab + L->v_sc_off), kv_dim, hs, v_buf);
            const float *k_nw = (const float *)(slab + L->k_norm_off);
            uint32_t slot = pos;
            if (L->is_sliding && L->kv_capacity > 0u) {
                while (slot >= L->kv_capacity) slot -= L->kv_capacity;
            }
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
        (void)head_tmp;
        uint64_t ts1 = read_utimer(); acc_qkv += ts1 - ts0;

        // 2. 4-HVX Zero-Shuffle Native FP16 Head-Major GQA Attention (Gemma 4 scaling = 1.0)
        uint32_t sw = sd->sliding_window ? sd->sliding_window : L->kv_capacity;
        uint32_t start_pos = (L->is_sliding && pos + 1u > sw) ? (pos + 1u - sw) : 0u;
        uint32_t seq_len = pos + 1u - start_pos;
        g_ctx.job_kind = JOB_KIND_ATTN;
        g_ctx.attn_job.q_buf = q_buf;
        g_ctx.attn_job.kv_k_base = (const float *)kv_k_hf;
        g_ctx.attn_job.kv_v_base = (const float *)kv_v_hf;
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
        g_ctx.attn_job.kv_is_fp16 = 1u;
        dispatch_current_job();
        uint64_t ts2 = read_utimer(); acc_attn += ts2 - ts1;

        // 3. O projection + FUSED (post_attn_norm + residual + pre_ffn_norm + FWHT + 4T quant in 1 barrier!)
        {
            uint32_t o_dt = mat_dtype_at(md, 3u);
            dispatch_quant_act_ex(attn_out, q_dim, qmask_for_dtype(o_dt), had_at(hp, 1u));
            dispatch_mat_gemv(o_dt, slab + L->o_qs_off, slab + L->o_hi_off, (const uint16_t *)(slab + L->o_sc_off), hs, q_dim, o_buf);
        }
        uint32_t gate_dt = mat_dtype_at(md, 4u);
        uint32_t up_dt   = mat_dtype_at(md, 5u);
        uint32_t down_dt = mat_dtype_at(md, 6u);
        uint32_t gu_qmask = qmask_for_dtype(gate_dt) | qmask_for_dtype(up_dt);
        dispatch_norm_res_quant_ex(
            h, o_buf, (const float *)(slab + L->post_attn_norm_off),
            (const float *)(slab + L->pre_ffn_norm_off), NULL, eps, 1.0f, hs, gu_qmask, had_at(hp, 2u)
        );
        uint64_t ts3 = read_utimer(); acc_o += ts3 - ts2;

        // 4. MLP (GeGLU): FUSED 1-dispatch gate+up+GeGLU+FWHT+quant -> down (Q4/Q3/Q2_G32/Q2_G64!)
        uint32_t down_had = had_at(hp, 3u);
        if (gate_dt == up_dt) {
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
            dispatch_mat_gemv(gate_dt, slab + L->gate_qs_off, slab + L->gate_hi_off, (const uint16_t *)(slab + L->gate_sc_off), inter, hs, gate_buf);
            dispatch_mat_gemv(up_dt,   slab + L->up_qs_off,   slab + L->up_hi_off,   (const uint16_t *)(slab + L->up_sc_off),   inter, hs, up_buf);
            dispatch_glu_quant_ex(gate_buf, up_buf, inter, 0u, down_dt, down_had);
        }
        uint64_t ts4 = read_utimer(); acc_gu += ts4 - ts3;
        uint64_t ts5 = ts4;
        dispatch_mat_gemv(down_dt, slab + L->down_qs_off, slab + L->down_hi_off, (const uint16_t *)(slab + L->down_sc_off), hs, inter, down_buf);

        // 5 & 6. PLE Residual Injection + Layer Scalar + fused next-layer in_norm + FWHT + quant!
        const float *next_in_nw = (li + 1u < sd->num_layers)
            ? (const float *)(slab + sd->layers[li + 1u].in_norm_off)
            : NULL;
        uint32_t next_qmask = QMASK_Q4;
        uint32_t next_had = 0u;
        if (li + 1u < sd->num_layers) {
            const layer_desc_t *Ln = &sd->layers[li + 1u];
            next_qmask = qmask_for_dtype(mat_dtype_at(Ln->mat_dtypes, 0u));
            if (!Ln->is_kv_shared) {
                next_qmask |= qmask_for_dtype(mat_dtype_at(Ln->mat_dtypes, 1u));
                next_qmask |= qmask_for_dtype(mat_dtype_at(Ln->mat_dtypes, 2u));
            }
            next_had = had_at(Ln->had_log2_pack, 0u);
        }
        if (ple_dim > 0) {
            uint32_t pg_dt = mat_dtype_at(md, 7u);
            uint32_t pp_dt = mat_dtype_at(md, 8u);
            dispatch_norm_res_quant_ex(
                h, down_buf, (const float *)(slab + L->post_ffn_norm_off),
                NULL, NULL, eps, 1.0f, hs, qmask_for_dtype(pg_dt), had_at(hp, 4u)
            );
            uint64_t ts6 = read_utimer(); acc_down += ts6 - ts5;
            dispatch_mat_gemv(pg_dt, slab + L->ple_gate_qs_off, slab + L->ple_gate_hi_off, (const uint16_t *)(slab + L->ple_gate_sc_off), ple_dim, hs, ple_gate);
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
            dispatch_quant_act_ex(ple_gate, ple_dim, qmask_for_dtype(pp_dt), had_at(hp, 5u));
            dispatch_mat_gemv(pp_dt, slab + L->ple_proj_qs_off, slab + L->ple_proj_hi_off, (const uint16_t *)(slab + L->ple_proj_sc_off), hs, ple_dim, ple_proj);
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
    uint32_t snap_conv_off;      // in snap_buf slot: [3 * qkv_dim] F32 (128B aligned)
    uint32_t snap_s_off;         // in snap_buf slot: [n_v_heads * d_k * d_v] F32 (128B aligned)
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
} qwen35_layer_desc_t;
_Static_assert(sizeof(qwen35_layer_desc_t) == 204, "qwen35_layer_desc_t ABI size mismatch with Rust Qwen35LayerDesc");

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
    uint32_t snap_dsp_va;        // 0 during normal prefill; non-zero for speculative verify (B=2..4)
    uint32_t snap_step_stride;   // byte stride between snapshot slots (128B aligned)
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

    if (sd->num_layers > 0u) {
        const qwen35_layer_desc_t *L0 = &sd->layers[0];
        uint32_t qm0 = qmask_for_dtype(mat_dtype_at(L0->mat_dtypes, 0u))
                     | qmask_for_dtype(mat_dtype_at(L0->mat_dtypes, 1u));
        if (L0->is_full_attn) qm0 |= qmask_for_dtype(mat_dtype_at(L0->mat_dtypes, 2u));
        dispatch_norm_res_quant_ex(
            h, NULL, NULL, (const float *)(slab + L0->attn_norm_off),
            !L0->is_full_attn ? norm_buf : NULL, eps, 1.0f, hs, qm0, had_at(L0->had_log2_pack, 0u)
        );
    }

    for (uint32_t li = 0; li < sd->num_layers; li++) {
        const qwen35_layer_desc_t *L = &sd->layers[li];
        uint32_t md = L->mat_dtypes;
        uint32_t hp = L->had_log2_pack;
        uint64_t ts0 = read_utimer();

        if (!L->is_full_attn) {
            // === Gated DeltaNet Layer ===
            dispatch_mat_gemv(mat_dtype_at(md, 0u), slab + L->qkv_qs_off, slab + L->qkv_hi_off, (const uint16_t *)(slab + L->qkv_sc_off), qkv_dim, hs, qkv_buf);
            dispatch_mat_gemv(mat_dtype_at(md, 1u), slab + L->gate_dn_qs_off, slab + L->gate_dn_hi_off, (const uint16_t *)(slab + L->gate_dn_sc_off), inner, hs, z_buf);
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
                uint32_t out_dt = mat_dtype_at(md, 3u);
                dispatch_quant_act_ex(attn_out, inner, qmask_for_dtype(out_dt), had_at(hp, 1u));
                dispatch_mat_gemv(out_dt, slab + L->ssm_out_qs_off, slab + L->ssm_out_hi_off, (const uint16_t *)(slab + L->ssm_out_sc_off), hs, inner, o_buf);
            }
            acc_dn += read_utimer() - ts0;
        } else {
            // === Full GQA Attention Layer (Zero-Shuffle Native FP16 Head-Major KV + Sigmoid Gate) ===
            float *q_gate_buf = qkv_buf;
            float *q_buf = conv_out;
            float *gate_attn_buf = z_buf;

            dispatch_mat_gemv(mat_dtype_at(md, 0u), slab + L->q_qs_off, slab + L->q_hi_off, (const uint16_t *)(slab + L->q_sc_off), q_dim * 2u, hs, q_gate_buf);
            dispatch_mat_gemv(mat_dtype_at(md, 1u), slab + L->k_qs_off, slab + L->k_hi_off, (const uint16_t *)(slab + L->k_sc_off), kv_dim, hs, k_buf);
            dispatch_mat_gemv(mat_dtype_at(md, 2u), slab + L->v_qs_off, slab + L->v_hi_off, (const uint16_t *)(slab + L->v_sc_off), kv_dim, hs, v_buf);

            const float *q_nw = (const float *)(slab + L->q_norm_off);
            for (uint32_t head = 0; head < n_heads; head++) {
                const float *q_src = q_gate_buf + head * (hd * 2u);
                const float *g_src = q_src + hd;
                __builtin_memcpy(gate_attn_buf + head * hd, g_src, hd * sizeof(float));
                float *qd = q_buf + head * hd;
                dsp_rmsnorm(q_src, q_nw, hd, eps, qd);
                hvx_rope_head(qd, rotary_dim, cos_t, sin_t);
            }
            const float *k_nw = (const float *)(slab + L->k_norm_off);
            uint16_t *kv_k_hf = (uint16_t *)(state_buf + L->kv_k_off);
            uint16_t *kv_v_hf = (uint16_t *)(state_buf + L->kv_v_off);
            for (uint32_t head = 0; head < n_kv; head++) {
                float *kh = k_buf + head * hd;
                dsp_rmsnorm(kh, k_nw, hd, eps, kh);
                hvx_rope_head(kh, rotary_dim, cos_t, sin_t);
                hvx_store_f32_as_vhf(kh, kv_k_hf + ((size_t)head * sd->kv_capacity + pos) * hd, hd);
                hvx_store_f32_as_vhf(v_buf + head * hd, kv_v_hf + ((size_t)head * sd->kv_capacity + pos) * hd, hd);
            }
            (void)head_tmp;

            g_ctx.job_kind = JOB_KIND_ATTN;
            g_ctx.attn_job.q_buf = q_buf;
            g_ctx.attn_job.kv_k_base = (const float *)kv_k_hf;
            g_ctx.attn_job.kv_v_base = (const float *)kv_v_hf;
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
            g_ctx.attn_job.kv_is_fp16 = 1u;
            dispatch_current_job();

            {
                uint32_t out_dt = mat_dtype_at(md, 3u);
                dispatch_quant_act_ex(attn_out, q_dim, qmask_for_dtype(out_dt), had_at(hp, 1u));
                dispatch_mat_gemv(out_dt, slab + L->o_qs_off, slab + L->o_hi_off, (const uint16_t *)(slab + L->o_sc_off), hs, q_dim, o_buf);
            }
            acc_attn += read_utimer() - ts0;
        }

        // === SwiGLU MLP + fused residual/norm/FWHT/quant (FUSED 1-dispatch gate+up+SwiGLU+FWHT+quant!) ===
        uint64_t ts1 = read_utimer();
        uint32_t gate_dt = mat_dtype_at(md, 4u);
        uint32_t up_dt   = mat_dtype_at(md, 5u);
        uint32_t down_dt = mat_dtype_at(md, 6u);
        uint32_t gu_qmask = qmask_for_dtype(gate_dt) | qmask_for_dtype(up_dt);
        dispatch_norm_res_quant_ex(
            h, o_buf, NULL, (const float *)(slab + L->post_attn_norm_off), NULL, eps, 1.0f, hs, gu_qmask, had_at(hp, 2u)
        );
        uint32_t down_had = had_at(hp, 3u);
        if (gate_dt == up_dt) {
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
            dispatch_mat_gemv(gate_dt, slab + L->ffn_gate_qs_off, slab + L->ffn_gate_hi_off, (const uint16_t *)(slab + L->ffn_gate_sc_off), inter, hs, mlp_gate);
            dispatch_mat_gemv(up_dt,   slab + L->ffn_up_qs_off,   slab + L->ffn_up_hi_off,   (const uint16_t *)(slab + L->ffn_up_sc_off),   inter, hs, mlp_up);
            dispatch_glu_quant_ex(mlp_gate, mlp_up, inter, 1u, down_dt, down_had);
        }
        dispatch_mat_gemv(down_dt, slab + L->ffn_down_qs_off, slab + L->ffn_down_hi_off, (const uint16_t *)(slab + L->ffn_down_sc_off), hs, inter, mlp_down);
        if (li + 1u < sd->num_layers) {
            const qwen35_layer_desc_t *Ln = &sd->layers[li + 1u];
            uint32_t next_qmask = qmask_for_dtype(mat_dtype_at(Ln->mat_dtypes, 0u))
                                | qmask_for_dtype(mat_dtype_at(Ln->mat_dtypes, 1u));
            if (Ln->is_full_attn) next_qmask |= qmask_for_dtype(mat_dtype_at(Ln->mat_dtypes, 2u));
            dispatch_norm_res_quant_ex(
                h, mlp_down, NULL, (const float *)(slab + Ln->attn_norm_off),
                !Ln->is_full_attn ? norm_buf : NULL, eps, 1.0f, hs, next_qmask, had_at(Ln->had_log2_pack, 0u)
            );
        } else {
            hvx_vec_add_inplace(h, mlp_down, hs);
        }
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
} qwen4_layer_desc_t;
_Static_assert(sizeof(qwen4_layer_desc_t) == 288, "qwen4_layer_desc_t ABI size mismatch with Rust Qwen4LayerDesc");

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
    uint32_t exp_dsp_va[16];
    float    top_w[16];
    qwen4_layer_desc_t next_layer;
} qwen4_moe_step_desc_t;
_Static_assert(sizeof(qwen4_moe_step_desc_t) == 464, "qwen4_moe_step_desc_t ABI size mismatch with Rust Qwen4MoeStepDesc");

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
    dispatch_q4_gemv_maybe_udma(slab + down_qs_off, (const uint16_t *)(slab + down_sc_off), lr + hc, hc_hs, 0, down_buf);

    for (uint32_t i = 0; i < lr; i++) {
        down_buf[i] = dsp_silu_fast(down_buf[i] * inv_hc);
    }
    for (uint32_t s = 0; s < hc; s++) {
        inj_out[s] = 2.0f * dsp_sigmoid_fast(down_buf[lr + s] * inv_hc);
    }
    dispatch_quant_act(down_buf, lr);
    dispatch_q4_gemv_maybe_udma(slab + up_qs_off, (const uint16_t *)(slab + up_sc_off), hc_hs, lr, 0, up_buf);

    // 4-HVX parallel sigmoid mix (kills 655,360 scalar expf@plt/tok on Qwen4!)
    dispatch_hc_sigmoid_mix(up_buf, hc_norm_buf, mixed_out, hs, hc, inv_hc);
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
    uint32_t md = L->mat_dtypes;
    uint32_t hp = L->had_log2_pack;
    {
        uint32_t in_qmask = qmask_for_dtype(mat_dtype_at(md, 0u));
        if (L->is_full_attn) {
            in_qmask |= qmask_for_dtype(mat_dtype_at(md, 1u));
            in_qmask |= qmask_for_dtype(mat_dtype_at(md, 2u));
        }
        dispatch_quant_act_ex(g_q4_mixed_in, hs, in_qmask, had_at(hp, 0u));
    }

    // 2. DeltaNet or Full GQA
    if (!L->is_full_attn) {
        dispatch_mat_gemv(
            mat_dtype_at(md, 0u),
            slab + L->qkv_gate_qs_off, slab + L->qkv_gate_hi_off, (const uint16_t *)(slab + L->qkv_gate_sc_off),
            qkv_dim + inner, hs, qkv_gate_buf
        );
        dispatch_f32_gemv(
            (const float *)(slab + L->beta_alpha_f32_off), NULL,
            g_q4_mixed_in, beta_alpha, NULL, 2u * n_vh, hs
        );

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

        {
            uint32_t out_dt = mat_dtype_at(md, 3u);
            dispatch_quant_act_ex(attn_out, inner, qmask_for_dtype(out_dt), had_at(hp, 1u));
            dispatch_mat_gemv(
                out_dt,
                slab + L->ssm_out_qs_off, slab + L->ssm_out_hi_off, (const uint16_t *)(slab + L->ssm_out_sc_off),
                hs, inner, sublayer_out
            );
        }
    } else {
        float *q_gate_buf = qkv_gate_buf;
        float *q_buf = conv_out;
        float *gate_attn_buf = conv_out + q_dim;

        dispatch_mat_gemv(mat_dtype_at(md, 0u), slab + L->q_qs_off, slab + L->q_hi_off, (const uint16_t *)(slab + L->q_sc_off), q_dim * 2u, hs, q_gate_buf);
        dispatch_mat_gemv(mat_dtype_at(md, 1u), slab + L->k_qs_off, slab + L->k_hi_off, (const uint16_t *)(slab + L->k_sc_off), kv_dim, hs, k_buf);
        dispatch_mat_gemv(mat_dtype_at(md, 2u), slab + L->v_qs_off, slab + L->v_hi_off, (const uint16_t *)(slab + L->v_sc_off), kv_dim, hs, v_buf);

        const float *q_nw = (const float *)(slab + L->q_norm_off);
        for (uint32_t head = 0; head < n_heads; head++) {
            const float *q_src = q_gate_buf + head * (hd * 2u);
            const float *g_src = q_src + hd;
            __builtin_memcpy(gate_attn_buf + head * hd, g_src, hd * sizeof(float));
            float *qd = q_buf + head * hd;
            dsp_rmsnorm(q_src, q_nw, hd, eps, qd);
            hvx_rope_head(qd, rotary_dim, cos_t, sin_t);
        }
        const float *k_nw = (const float *)(slab + L->k_norm_off);
        float *kv_k_base = (float *)(state_buf + L->kv_k_off);
        float *kv_v_base = (float *)(state_buf + L->kv_v_off);
        float *k_dst = kv_k_base + (size_t)pos * kv_dim;
        for (uint32_t head = 0; head < n_kv; head++) {
            float *kd = k_dst + head * hd;
            dsp_rmsnorm(k_buf + head * hd, k_nw, hd, eps, kd);
            hvx_rope_head(kd, rotary_dim, cos_t, sin_t);
        }
        __builtin_memcpy(kv_v_base + (size_t)pos * kv_dim, v_buf, kv_dim * sizeof(float));
        (void)head_tmp;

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
        g_ctx.attn_job.kv_is_fp16 = 0u;
        dispatch_current_job();

        {
            uint32_t out_dt = mat_dtype_at(md, 3u);
            dispatch_quant_act_ex(attn_out, q_dim, qmask_for_dtype(out_dt), had_at(hp, 1u));
            dispatch_mat_gemv(out_dt, slab + L->o_qs_off, slab + L->o_hi_off, (const uint16_t *)(slab + L->o_sc_off), hs, q_dim, sublayer_out);
        }
    }

    // 3. Inject attention output into 4 Hyper-Connection streams (HVX vectorized!)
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

    // 5. Router (4-thread HVX exact F32 GEMV -> fast softmax -> Top-K normalized)
    uint32_t n_exp = L->num_experts;
    uint32_t top_k = L->top_k;
    dispatch_f32_gemv(
        (const float *)(slab + L->router_f32_off), NULL,
        g_q4_mixed_in, router_logits, NULL, n_exp, hs
    );
    float max_r = -1e30f;
    for (uint32_t e = 0; e < n_exp; e++) {
        if (router_logits[e] > max_r) max_r = router_logits[e];
    }
    float sum_r = 0.0f;
    for (uint32_t e = 0; e < n_exp; e++) {
        router_logits[e] = dsp_expf_fast(router_logits[e] - max_r);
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
    float sh_dot;
    {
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
        sh_dot = hvx_reduce_qf32_scalar(acc);
    }
    float sh_scale = dsp_sigmoid_fast(sh_dot);

    {
        uint32_t sg_dt = mat_dtype_at(md, 4u);
        uint32_t su_dt = mat_dtype_at(md, 5u);
        uint32_t sd_dt = mat_dtype_at(md, 6u);
        uint32_t s_in_had = had_at(hp, 2u);
        uint32_t s_dn_had = had_at(hp, 3u);
        dispatch_quant_act_ex(g_q4_mixed_in, hs, qmask_for_dtype(sg_dt) | qmask_for_dtype(su_dt), s_in_had);
        if (sg_dt == su_dt) {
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
            dispatch_mat_gemv(sg_dt, slab + L->shexp_gate_qs_off, slab + L->shexp_gate_hi_off, (const uint16_t *)(slab + L->shexp_gate_sc_off), L->shexp_inter, hs, shexp_gate);
            dispatch_mat_gemv(su_dt, slab + L->shexp_up_qs_off,   slab + L->shexp_up_hi_off,   (const uint16_t *)(slab + L->shexp_up_sc_off),   L->shexp_inter, hs, shexp_up);
            dispatch_glu_quant_ex(shexp_gate, shexp_up, L->shexp_inter, 1u, sd_dt, s_dn_had);
        }
        dispatch_mat_gemv(sd_dt, slab + L->shexp_down_qs_off, slab + L->shexp_down_hi_off, (const uint16_t *)(slab + L->shexp_down_sc_off), hs, L->shexp_inter, sublayer_out);
    }
    {
        uint32_t hs_v = hs >> 5;
        HVX_Vector vsc = hvx_splat_f32(sh_scale);
        const HVX_Vector *sv = (const HVX_Vector *)sublayer_out;
        HVX_Vector *dv = (HVX_Vector *)g_q4_shexp_out;
        for (uint32_t v = 0; v < hs_v; v++) {
            dv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(sv[v], vsc));
        }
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

    // 1. Quantize g_q4_mixed_in[2048] into HVX Q2_G32/Q2_G64 (.aegon, with optional FWHT) OR Q2_K/Q4_K (GGUF) format & run 8 experts!
    if (D->gate_is_q4k == 2u) {
        quantize_act_q2g32_had(g_q4_mixed_in, hs, D->exps_had_log2, g_x_q2g[0], g_x_q2g[1], g_x_q2g[2], g_x_q2g[3], g_x_q2g_sc_hf, g_x_q2g_sum_x3);
        g_ctx.job_kind = JOB_KIND_Q2G32_EXPERTS;
    } else if (D->gate_is_q4k == 3u) {
        hvx_quantize_act_q2g64_range(
            g_q4_mixed_in, NULL, 0u, D->exps_had_log2, 0u, hs >> 9,
            (HVX_Vector *)g_ctx.x_q2g64[0], (HVX_Vector *)g_ctx.x_q2g64[1],
            (HVX_Vector *)g_ctx.x_q2g64[2], (HVX_Vector *)g_ctx.x_q2g64[3],
            g_ctx.x_q2g64_sc_hf, g_ctx.x_q2g64_sum_even_x3, g_ctx.x_q2g64_sum_odd_x3
        );
        g_ctx.job_kind = JOB_KIND_Q2G64_EXPERTS;
    } else {
        if (!D->gate_is_q4k || !D->up_is_q4k) {
            quantize_act_q2k(g_q4_mixed_in, hs, g_q2k_x_vec, g_q2k_x_sc, g_q2k_x_msum);
        }
        if (D->gate_is_q4k || D->up_is_q4k) {
            quantize_act_q4k(g_q4_mixed_in, hs, g_q4k_x_lo, g_q4k_x_hi, g_q4k_x_sc, g_q4k_x_msum);
        }
        g_ctx.job_kind = JOB_KIND_Q2K_EXPERTS;
    }
    g_ctx.q2k_job.top_k = D->top_k;
    g_ctx.q2k_job.hs = hs;
    g_ctx.q2k_job.inter = D->inter;
    g_ctx.q2k_job.gate_bytes = D->gate_bytes;
    g_ctx.q2k_job.up_bytes = D->up_bytes;
    g_ctx.q2k_job.gate_is_q4k = D->gate_is_q4k;
    g_ctx.q2k_job.up_is_q4k = D->up_is_q4k;
    g_ctx.q2k_job.down_is_q4k = D->down_is_q4k;
    g_ctx.q2k_job.exps_had_log2 = D->exps_had_log2;
    for (uint32_t k = 0; k < D->top_k; k++) {
        g_ctx.q2k_job.exp_dsp_va[k] = D->exp_dsp_va[k];
        g_ctx.q2k_job.top_w[k] = D->top_w[k];
    }
    for (uint32_t t = 0; t < g_ctx.n_threads; t++) {
        g_ctx.q2k_job.thr_out[t] = g_q4_thr_moe[t];
    }
    dispatch_current_job();

    // 2. Reduce 4 per-thread expert accumulators + shared expert and inject into 4 HC streams (HVX vectorized!)
    {
        uint32_t nt = g_ctx.n_threads;
        uint32_t hs_v = hs >> 5;
        const HVX_Vector *sh_v = (const HVX_Vector *)g_q4_shexp_out;
        HVX_Vector vinj[4];
        for (uint32_t s = 0; s < hc; s++) vinj[s] = hvx_splat_f32(g_q4_ffn_inj[s]);
        for (uint32_t v = 0; v < hs_v; v++) {
            HVX_Vector acc = sh_v[v];
            for (uint32_t t = 0; t < nt; t++) {
                const HVX_Vector *tv = (const HVX_Vector *)g_q4_thr_moe[t];
                acc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(acc, tv[v]));
            }
            for (uint32_t s = 0; s < hc; s++) {
                HVX_Vector *hv = (HVX_Vector *)(g_q4_h_streams + (size_t)s * hs);
                hv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(acc, vinj[s]), hv[v]));
            }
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
    g_ctx.gemm_b_job.udma_status = 0u;
    g_ctx.gemm_b_job.udma_flags = 0u;
    dispatch_current_job();
    if (out_dm_status) *out_dm_status |= g_ctx.gemm_b_job.udma_status;
    if (out_sw_flags)  *out_sw_flags  |= g_ctx.gemm_b_job.udma_flags;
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
    } else if (qmask == QMASK_Q3) {
        g_ctx.job_kind = JOB_KIND_QUANT_Q3_B;
    } else if (qmask == QMASK_Q2_G32) {
        g_ctx.job_kind = JOB_KIND_QUANT_Q2G32_B;
    } else if (qmask == QMASK_Q2_G64) {
        g_ctx.job_kind = JOB_KIND_QUANT_Q2G64_B;
    } else {
        g_ctx.job_kind = JOB_KIND_QUANT_MULTI_B;
    }
    dispatch_current_job();
}

static inline void dispatch_glu_quant_xb_ex(
    const float *gate_all, const float *up_all, uint32_t batch, uint32_t cols,
    uint32_t is_silu, uint32_t dst_dtype, uint32_t had_log2
) {
    g_ctx.quant_job.src0 = gate_all;
    g_ctx.quant_job.src1 = up_all;
    g_ctx.quant_job.cols = cols;
    g_ctx.quant_job.batch = batch;
    g_ctx.quant_job.had_log2 = had_log2;
    g_ctx.quant_job.qmask = qmask_for_dtype(dst_dtype);
    if (dst_dtype == MAT_DTYPE_Q2_G64) {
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

#include "qwen4_moe_async.inc"

// Method 10: Batched Multi-Token Q4_G32 Prefill/SpecVerify GEMM on 4-HVX (up to 32 tokens per call, VTCM-backed!)
// in[0]: dummy (if dsp_va != 0) or weight_buf
// in[1]: x_batch[batch * cols] f32
// in[2]: uint32_t[6..7] { rows, cols, sc_off, batch, dsp_va, udma_mode, [udma_tile_cap] }
//        udma_mode: 0=auto (follows AEGON_HVX_UDMA & B<=UDMA_MAX_GEMM_B), 1=force UDMA bypass=1,
//                   2=force UDMA bypass=0, 3=force l2fetch
// out[0]: y_batch[batch * rows] f32
// out[1]: uint64_t[4] stats (stats[3] = udma_pack_stats when udma_mode==1 or 2, else 0)
static int op_q4_gemm_batch(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 3 || n_out < 2) return -1;
    const uint32_t *params = (const uint32_t *)pra[2].buf.pv;
    uint32_t rows = params[0];
    uint32_t cols = params[1];
    uint32_t sc_off = params[2];
    uint32_t batch = params[3];
    uint32_t dsp_va = params[4];
    uint32_t udma_req = (pra[2].buf.nLen >= 24u) ? params[5] : 0u;
    uint32_t udma_tile_cap = (pra[2].buf.nLen >= 28u && params[6] > 0u) ? params[6] : UDMA_DEFAULT_TILE_CAP;
    if (batch == 0u || batch > MAX_PREFILL_B || cols > 16384u || (cols & 255u) != 0u) return -2;

    const uint8_t *w_base = dsp_va ? (const uint8_t *)(uintptr_t)dsp_va : (const uint8_t *)pra[0].buf.pv;
    const float *x_all = (const float *)pra[1].buf.pv;
    float *y_all = (float *)pra[n_in].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 1].buf.pv;

    int locked = 0;
    if (qurt_hvx_lock && qurt_hvx_lock(1) == 0) locked = 1;
    uint32_t udma_status_acc = 0u;
    uint32_t udma_flags_acc = 0u;
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();

    dispatch_quant_xb(x_all, batch, cols);
    if (udma_req == 1u || udma_req == 2u) {
        dispatch_q4_gemm_b_mode(
            w_base, (const uint16_t *)(w_base + sc_off), rows, cols, batch, y_all,
            udma_req, udma_tile_cap, &udma_status_acc, &udma_flags_acc
        );
    } else if (udma_req == 3u) {
        dispatch_q4_gemm_b_mode(
            w_base, (const uint16_t *)(w_base + sc_off), rows, cols, batch, y_all,
            0u, UDMA_DEFAULT_TILE_CAP, NULL, NULL
        );
    } else {
        dispatch_q4_gemm_b(w_base, (const uint16_t *)(w_base + sc_off), rows, cols, batch, y_all);
    }

    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    if (locked && qurt_hvx_unlock) qurt_hvx_unlock();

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
    if (qurt_hvx_lock && qurt_hvx_lock(1) == 0) locked = 1;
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
    if (locked && qurt_hvx_unlock) qurt_hvx_unlock();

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
    uint8_t *snap_buf = (sd->snap_dsp_va != 0u && batch >= 2u && batch <= 4u)
        ? (uint8_t *)(uintptr_t)sd->snap_dsp_va
        : NULL;
    uint32_t snap_stride_f32 = sd->snap_step_stride >> 2;

    // Phase-overlaid scratchpad in 4 MB g_prefill_l2 (supports B=32 on Qwen3.5-4B!)
    size_t off = 0;
    #define ALLOC_B(n_f32) ({ float *_p = (float *)(g_prefill_l2 + off); off += (((size_t)(n_f32) * 4u) + 127u) & ~127u; _p; })
    float *h_b    = ALLOC_B(batch * hs);
    float *norm_b = ALLOC_B(batch * hs);
    size_t off_phase = off;

    // Phase A: Attention / DeltaNet overlay
    uint32_t qkv_max = qkv_dim > (q_dim * 2u) ? qkv_dim : (q_dim * 2u);
    uint32_t z_max   = inner > q_dim ? inner : q_dim;
    float *qkv_b   = ALLOC_B(batch * qkv_max);
    float *z_b     = ALLOC_B(batch * z_max);
    float *attn_b  = ALLOC_B(batch * z_max);
    float *o_b     = ALLOC_B(batch * hs);
    float *k_b     = ALLOC_B(batch * kv_dim);
    float *v_b     = ALLOC_B(batch * kv_dim);
    float *q_buf_b = ALLOC_B(batch * q_dim);
    size_t max_off = off;

    // Phase B: MLP overlay (reuses off_phase!)
    off = off_phase;
    float *mlp_gate_b = ALLOC_B(batch * inter);
    float *mlp_up_b   = ALLOC_B(batch * inter);
    float *mlp_o_b    = ALLOC_B(batch * hs);
    if (off > max_off) max_off = off;
    #undef ALLOC_B
    if (max_off > sizeof(g_prefill_l2)) return -3;

    float *head_tmp  = (float *)(g_l2_scratch + 160u * 1024u); //   4 KB
    float *scores    = (float *)(g_l2_scratch + 164u * 1024u); // 256 KB
    float *alpha_buf = (float *)(g_l2_scratch + 420u * 1024u); //   8 KB (32 * 64 f32, off stack!)
    float *beta_buf  = (float *)(g_l2_scratch + 428u * 1024u); //   8 KB (32 * 64 f32, off stack!)

    __builtin_memcpy(h_b, h_in, (size_t)batch * hs * sizeof(float));

    int locked = 0;
    if (qurt_hvx_lock && qurt_hvx_lock(1) == 0) locked = 1;

    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    uint64_t acc_dn = 0, acc_attn = 0, acc_mlp = 0;

    if (sd->num_layers > 0u) {
        const qwen35_layer_desc_t *L0 = &sd->layers[0];
        uint32_t qm0 = qmask_for_dtype(mat_dtype_at(L0->mat_dtypes, 0u))
                     | qmask_for_dtype(mat_dtype_at(L0->mat_dtypes, 1u));
        if (L0->is_full_attn) qm0 |= qmask_for_dtype(mat_dtype_at(L0->mat_dtypes, 2u));
        dispatch_norm_fuse_b_ex(
            h_b, NULL, NULL, (const float *)(slab + L0->attn_norm_off),
            !L0->is_full_attn ? norm_b : NULL,
            eps, 1.0f, batch, hs, qm0, had_at(L0->had_log2_pack, 0u)
        );
    }

    for (uint32_t li = 0; li < sd->num_layers; li++) {
        const qwen35_layer_desc_t *L = &sd->layers[li];
        uint32_t md = L->mat_dtypes;
        uint32_t hp = L->had_log2_pack;
        uint64_t ts0 = read_utimer();

        if (!L->is_full_attn) {
            dispatch_mat_gemm_b(mat_dtype_at(md, 0u), slab + L->qkv_qs_off, slab + L->qkv_hi_off, (const uint16_t *)(slab + L->qkv_sc_off), qkv_dim, hs, batch, qkv_b);
            dispatch_mat_gemm_b(mat_dtype_at(md, 1u), slab + L->gate_dn_qs_off, slab + L->gate_dn_hi_off, (const uint16_t *)(slab + L->gate_dn_sc_off), inner, hs, batch, z_b);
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
                uint32_t out_dt = mat_dtype_at(md, 3u);
                dispatch_quant_xb_ex(attn_b, batch, inner, qmask_for_dtype(out_dt), had_at(hp, 1u));
                dispatch_mat_gemm_b(out_dt, slab + L->ssm_out_qs_off, slab + L->ssm_out_hi_off, (const uint16_t *)(slab + L->ssm_out_sc_off), hs, inner, batch, o_b);
            }
            acc_dn += read_utimer() - ts0;
        } else {
            dispatch_mat_gemm_b(mat_dtype_at(md, 0u), slab + L->q_qs_off, slab + L->q_hi_off, (const uint16_t *)(slab + L->q_sc_off), q_dim * 2u, hs, batch, qkv_b);
            dispatch_mat_gemm_b(mat_dtype_at(md, 1u), slab + L->k_qs_off, slab + L->k_hi_off, (const uint16_t *)(slab + L->k_sc_off), kv_dim, hs, batch, k_b);
            dispatch_mat_gemm_b(mat_dtype_at(md, 2u), slab + L->v_qs_off, slab + L->v_hi_off, (const uint16_t *)(slab + L->v_sc_off), kv_dim, hs, batch, v_b);

            float *kv_k_base = (float *)(state_buf + L->kv_k_off);
            float *kv_v_base = (float *)(state_buf + L->kv_v_off);

            // 4-thread HVX Q/K norm + vectorized RoPE + direct KV write!
            g_ctx.job_kind = JOB_KIND_QKV_NORM_ROPE_B;
            g_ctx.qkv_rope_job.mode = 1u;
            g_ctx.qkv_rope_job.q_src = qkv_b;
            g_ctx.qkv_rope_job.q_dst = q_buf_b;
            g_ctx.qkv_rope_job.gate_dst = z_b;
            g_ctx.qkv_rope_job.k_src = k_b;
            g_ctx.qkv_rope_job.v_src = v_b;
            g_ctx.qkv_rope_job.q_nw = (const float *)(slab + L->q_norm_off);
            g_ctx.qkv_rope_job.k_nw = (const float *)(slab + L->k_norm_off);
            g_ctx.qkv_rope_job.cos_base = aux_all;
            g_ctx.qkv_rope_job.sin_base = NULL;
            g_ctx.qkv_rope_job.kv_k_base = kv_k_base;
            g_ctx.qkv_rope_job.kv_v_base = kv_v_base;
            g_ctx.qkv_rope_job.eps = eps;
            g_ctx.qkv_rope_job.batch = batch;
            g_ctx.qkv_rope_job.n_heads = n_heads;
            g_ctx.qkv_rope_job.n_kv = n_kv;
            g_ctx.qkv_rope_job.hd = hd;
            g_ctx.qkv_rope_job.rotary_dim = rotary_dim;
            g_ctx.qkv_rope_job.rope_stride = 128u;
            g_ctx.qkv_rope_job.kv_stride = kv_dim;
            g_ctx.qkv_rope_job.kv_capacity = sd->kv_capacity;
            g_ctx.qkv_rope_job.is_sliding = 0u;
            g_ctx.qkv_rope_job.pos0 = pos0;
            g_ctx.qkv_rope_job.kv_is_fp16 = 1u;
            dispatch_current_job();
            (void)head_tmp;

            // ONE batched 4-HVX Zero-Shuffle FP16 GQA attention dispatch across all (batch * n_heads)!
            g_ctx.job_kind = JOB_KIND_ATTN_B;
            g_ctx.attn_job.q_buf = q_buf_b;
            g_ctx.attn_job.kv_k_base = kv_k_base;
            g_ctx.attn_job.kv_v_base = kv_v_base;
            g_ctx.attn_job.gate_buf = z_b;
            g_ctx.attn_job.attn_out = attn_b;
            g_ctx.attn_job.scores_base = scores;
            g_ctx.attn_job.attn_scale = attn_scale;
            g_ctx.attn_job.n_heads = n_heads;
            g_ctx.attn_job.n_kv = n_kv;
            g_ctx.attn_job.hd = hd;
            g_ctx.attn_job.kv_stride = kv_dim;
            g_ctx.attn_job.kv_capacity = sd->kv_capacity;
            g_ctx.attn_job.is_sliding = 0;
            g_ctx.attn_job.batch = batch;
            g_ctx.attn_job.pos0 = pos0;
            g_ctx.attn_job.sliding_window = 0;
            g_ctx.attn_job.kv_is_fp16 = 1u;
            dispatch_current_job();

            {
                uint32_t out_dt = mat_dtype_at(md, 3u);
                dispatch_quant_xb_ex(attn_b, batch, q_dim, qmask_for_dtype(out_dt), had_at(hp, 1u));
                dispatch_mat_gemm_b(out_dt, slab + L->o_qs_off, slab + L->o_hi_off, (const uint16_t *)(slab + L->o_sc_off), hs, q_dim, batch, o_b);
            }
            acc_attn += read_utimer() - ts0;
        }

        // === Batched SwiGLU MLP + fused 4-thread residual/norm/FWHT/quant ===
        uint64_t ts1 = read_utimer();
        uint32_t gate_dt = mat_dtype_at(md, 4u);
        uint32_t up_dt   = mat_dtype_at(md, 5u);
        uint32_t down_dt = mat_dtype_at(md, 6u);
        uint32_t gu_qmask = qmask_for_dtype(gate_dt) | qmask_for_dtype(up_dt);
        dispatch_norm_fuse_b_ex(
            h_b, o_b, NULL, (const float *)(slab + L->post_attn_norm_off), NULL,
            eps, 1.0f, batch, hs, gu_qmask, had_at(hp, 2u)
        );
        dispatch_mat_gemm_b(gate_dt, slab + L->ffn_gate_qs_off, slab + L->ffn_gate_hi_off, (const uint16_t *)(slab + L->ffn_gate_sc_off), inter, hs, batch, mlp_gate_b);
        dispatch_mat_gemm_b(up_dt,   slab + L->ffn_up_qs_off,   slab + L->ffn_up_hi_off,   (const uint16_t *)(slab + L->ffn_up_sc_off),   inter, hs, batch, mlp_up_b);
        dispatch_glu_quant_xb_ex(mlp_gate_b, mlp_up_b, batch, inter, 1u, down_dt, had_at(hp, 3u));
        dispatch_mat_gemm_b(down_dt, slab + L->ffn_down_qs_off, slab + L->ffn_down_hi_off, (const uint16_t *)(slab + L->ffn_down_sc_off), hs, inter, batch, mlp_o_b);
        if (li + 1u < sd->num_layers) {
            const qwen35_layer_desc_t *Ln = &sd->layers[li + 1u];
            uint32_t next_qmask = qmask_for_dtype(mat_dtype_at(Ln->mat_dtypes, 0u))
                                | qmask_for_dtype(mat_dtype_at(Ln->mat_dtypes, 1u));
            if (Ln->is_full_attn) next_qmask |= qmask_for_dtype(mat_dtype_at(Ln->mat_dtypes, 2u));
            dispatch_norm_fuse_b_ex(
                h_b, mlp_o_b, NULL, (const float *)(slab + Ln->attn_norm_off),
                !Ln->is_full_attn ? norm_b : NULL,
                eps, 1.0f, batch, hs, next_qmask, had_at(Ln->had_log2_pack, 0u)
            );
        } else {
            dispatch_norm_fuse_b_ex(h_b, mlp_o_b, NULL, NULL, NULL, eps, 1.0f, batch, hs, 0u, 0u);
        }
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

// Method 13: Batched Multi-Token Gemma 4 Slab Prefill on 4-HVX + 8 MB VTCM (up to 32 prompt tokens per pass!)
// in[0]: slab_buf (or 4B dummy if slab_dsp_va != 0)
// in[1]: slab_desc_t (sd->pos = starting position pos0, sd->sliding_window = sliding window length)
// in[2]: aux_batch [cos_s(B*128), sin_s(B*128), cos_f(B*256), sin_f(B*256), ple_slab(num_layers * B * ple_dim)]
// in[3]: h_in_batch[B * hidden_size]
// out[0]: h_out_batch[B * hidden_size]
// out[1]: kv_buf (or 4B dummy if kv_dsp_va != 0)
// out[2]: uint64_t[11] stats
static int op_run_gemma4_slab_prefill(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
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
    uint32_t pos0 = sd->pos;
    float eps = sd->rms_norm_eps;
    uint32_t sw = sd->sliding_window;

    uint32_t batch = pra[3].buf.nLen / (hs * (uint32_t)sizeof(float));
    if (batch == 0u || batch > MAX_PREFILL_B) return -2;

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

    const float *cos_s_b = aux;
    const float *sin_s_b = cos_s_b + (size_t)batch * 128u;
    const float *cos_f_b = sin_s_b + (size_t)batch * 128u;
    const float *sin_f_b = cos_f_b + (size_t)batch * 256u;
    const float *ple_slab = sin_f_b + (size_t)batch * 256u;

    float *head_tmp = (float *)(g_l2_scratch + 308u * 1024u); //   4 KB
    float *scores   = (float *)(g_l2_scratch + 320u * 1024u); // 256 KB

    __builtin_memcpy(h_b, h_in, (size_t)batch * hs * sizeof(float));

    int locked = 0;
    if (qurt_hvx_lock && qurt_hvx_lock(1) == 0) locked = 1;

    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    uint64_t acc_qkv = 0, acc_attn = 0, acc_o = 0, acc_gu = 0, acc_geglu = 0, acc_down = 0, acc_ple = 0;

    (void)norm_b;
    (void)head_tmp;
    if (sd->num_layers > 0u) {
        const layer_desc_t *L0 = &sd->layers[0];
        uint32_t qm0 = qmask_for_dtype(mat_dtype_at(L0->mat_dtypes, 0u));
        if (!L0->is_kv_shared) {
            qm0 |= qmask_for_dtype(mat_dtype_at(L0->mat_dtypes, 1u));
            qm0 |= qmask_for_dtype(mat_dtype_at(L0->mat_dtypes, 2u));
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
        dispatch_mat_gemm_b(mat_dtype_at(md, 0u), slab + L->q_qs_off, slab + L->q_hi_off, (const uint16_t *)(slab + L->q_sc_off), q_dim, hs, batch, q_b);

        float *kv_k_base = (float *)(kv_buf + L->kv_k_off);
        float *kv_v_base = (float *)(kv_buf + L->kv_v_off);
        uint32_t kv_stride = n_kv * hd;

        if (!L->is_kv_shared) {
            dispatch_mat_gemm_b(mat_dtype_at(md, 1u), slab + L->k_qs_off, slab + L->k_hi_off, (const uint16_t *)(slab + L->k_sc_off), kv_dim, hs, batch, k_b);
            dispatch_mat_gemm_b(mat_dtype_at(md, 2u), slab + L->v_qs_off, slab + L->v_hi_off, (const uint16_t *)(slab + L->v_sc_off), kv_dim, hs, batch, v_b);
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
        g_ctx.qkv_rope_job.kv_is_fp16 = 1u;
        dispatch_current_job();
        uint64_t ts1 = read_utimer(); acc_qkv += ts1 - ts0;

        // 2. ONE batched 4-HVX Zero-Shuffle FP16 GQA Attention dispatch across all (batch * n_heads)!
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
        g_ctx.attn_job.kv_is_fp16 = 1u;
        dispatch_current_job();
        uint64_t ts2 = read_utimer(); acc_attn += ts2 - ts1;

        // 3. O projection + FUSED 4-thread (post_attn_norm + residual + pre_ffn_norm + FWHT + direct VTCM quant)!
        {
            uint32_t o_dt = mat_dtype_at(md, 3u);
            dispatch_quant_xb_ex(attn_b, batch, q_dim, qmask_for_dtype(o_dt), had_at(hp, 1u));
            dispatch_mat_gemm_b(o_dt, slab + L->o_qs_off, slab + L->o_hi_off, (const uint16_t *)(slab + L->o_sc_off), hs, q_dim, batch, o_b);
        }
        uint32_t gate_dt = mat_dtype_at(md, 4u);
        uint32_t up_dt   = mat_dtype_at(md, 5u);
        uint32_t down_dt = mat_dtype_at(md, 6u);
        uint32_t gu_qmask = qmask_for_dtype(gate_dt) | qmask_for_dtype(up_dt);
        dispatch_norm_fuse_b_ex(
            h_b, o_b, (const float *)(slab + L->post_attn_norm_off),
            (const float *)(slab + L->pre_ffn_norm_off), NULL,
            eps, 1.0f, batch, hs, gu_qmask, had_at(hp, 2u)
        );
        uint64_t ts3 = read_utimer(); acc_o += ts3 - ts2;

        // 4. Batched MLP (GeGLU): gate/up -> 4T GeGLU+FWHT+quant -> down
        dispatch_mat_gemm_b(gate_dt, slab + L->gate_qs_off, slab + L->gate_hi_off, (const uint16_t *)(slab + L->gate_sc_off), inter, hs, batch, mlp_gate_b);
        dispatch_mat_gemm_b(up_dt,   slab + L->up_qs_off,   slab + L->up_hi_off,   (const uint16_t *)(slab + L->up_sc_off),   inter, hs, batch, mlp_up_b);
        uint64_t ts4 = read_utimer(); acc_gu += ts4 - ts3;
        dispatch_glu_quant_xb_ex(mlp_gate_b, mlp_up_b, batch, inter, 0u, down_dt, had_at(hp, 3u));
        uint64_t ts5 = read_utimer(); acc_geglu += ts5 - ts4;
        dispatch_mat_gemm_b(down_dt, slab + L->down_qs_off, slab + L->down_hi_off, (const uint16_t *)(slab + L->down_sc_off), hs, inter, batch, mlp_o_b);

        // 5 & 6. Batched PLE + Layer Scalar + fused next-layer pre_norm + FWHT + VTCM quant!
        const float *next_in_nw = (li + 1u < sd->num_layers)
            ? (const float *)(slab + sd->layers[li + 1u].in_norm_off)
            : NULL;
        uint32_t next_qmask = 0u;
        uint32_t next_had = 0u;
        if (li + 1u < sd->num_layers) {
            const layer_desc_t *Ln = &sd->layers[li + 1u];
            next_qmask = qmask_for_dtype(mat_dtype_at(Ln->mat_dtypes, 0u));
            if (!Ln->is_kv_shared) {
                next_qmask |= qmask_for_dtype(mat_dtype_at(Ln->mat_dtypes, 1u));
                next_qmask |= qmask_for_dtype(mat_dtype_at(Ln->mat_dtypes, 2u));
            }
            next_had = had_at(Ln->had_log2_pack, 0u);
        }
        if (ple_dim > 0) {
            uint32_t pg_dt = mat_dtype_at(md, 7u);
            uint32_t pp_dt = mat_dtype_at(md, 8u);
            dispatch_norm_fuse_b_ex(
                h_b, mlp_o_b, (const float *)(slab + L->post_ffn_norm_off),
                NULL, NULL, eps, 1.0f, batch, hs, qmask_for_dtype(pg_dt), had_at(hp, 4u)
            );
            uint64_t ts6 = read_utimer(); acc_down += ts6 - ts5;
            dispatch_mat_gemm_b(pg_dt, slab + L->ple_gate_qs_off, slab + L->ple_gate_hi_off, (const uint16_t *)(slab + L->ple_gate_sc_off), ple_dim, hs, batch, ple_gate_b);
            const float *ple_l = ple_slab + (size_t)li * batch * ple_dim;
            dispatch_glu_quant_xb_ex(ple_gate_b, ple_l, batch, ple_dim, 0u, pp_dt, had_at(hp, 5u));
            dispatch_mat_gemm_b(pp_dt, slab + L->ple_proj_qs_off, slab + L->ple_proj_hi_off, (const uint16_t *)(slab + L->ple_proj_sc_off), hs, ple_dim, batch, ple_proj_b);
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

    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    if (locked && qurt_hvx_unlock) qurt_hvx_unlock();

    __builtin_memcpy(h_out, h_b, (size_t)batch * hs * sizeof(float));
    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = sd->num_layers;
    stats[3] = batch;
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

// Method 17: Zero-Shuffle Native FP16 Head-Major GQA Attention Oracle & Bandwidth Benchmark
// (Methods 14/15/16 are reserved; Method 17 tests both hvx_store_f32_as_vhf and hvx_attn_gqa_fp16!)
// in[0]: q_f32[n_heads * hd]
// in[1]: k_f32[n_kv * kv_cap * hd] (head-major)
// in[2]: v_f32[n_kv * kv_cap * hd] (head-major)
// in[3]: uint32_t[8] { n_heads, n_kv, hd, seq_len, iters, is_sliding, start_pos, kv_cap }
// out[0]: attn_out[n_heads * hd]
// out[1]: kv_hf_buf[2 * n_kv * kv_cap * hd] (uint16_t scratch in rpcmem)
// out[2]: uint64_t[4] { cycles, utimer_ticks, unique_kv_bytes_read * iters, g_sz }
static int op_attn_fp16_bench(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 4 || n_out < 3) return -1;
    const float *q_in = (const float *)pra[0].buf.pv;
    const float *k_in = (const float *)pra[1].buf.pv;
    const float *v_in = (const float *)pra[2].buf.pv;
    const uint32_t *p = (const uint32_t *)pra[3].buf.pv;
    float *out = (float *)pra[n_in].buf.pv;
    uint16_t *kv_hf = (uint16_t *)pra[n_in + 1].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 2].buf.pv;

    uint32_t n_heads = p[0];
    uint32_t n_kv = p[1];
    uint32_t hd = p[2];
    uint32_t seq_len = p[3];
    uint32_t iters = p[4] ? p[4] : 1u;
    uint32_t is_sliding = (pra[3].buf.nLen >= 24u) ? p[5] : 0u;
    uint32_t start_pos  = (pra[3].buf.nLen >= 28u) ? p[6] : 0u;
    uint32_t kv_cap     = (pra[3].buf.nLen >= 32u && p[7] > 0u) ? p[7] : seq_len;
    if (n_heads == 0u || n_kv == 0u || (hd & 63u) != 0u || seq_len == 0u || seq_len > kv_cap) return -2;

    size_t kv_half_elems = (size_t)n_kv * kv_cap * hd;
    uint16_t *kv_k_hf = kv_hf;
    uint16_t *kv_v_hf = kv_hf + kv_half_elems;

    // 128B-aligned scratch in g_l2_scratch (768 KB total)
    float *q_buf    = (float *)(g_l2_scratch +   0u * 1024u); // 64 KB (up to 16384 f32)
    float *attn_out = (float *)(g_l2_scratch +  64u * 1024u); // 64 KB
    float *scores   = (float *)(g_l2_scratch + 128u * 1024u); // 256 KB (4 * 64 KB)
    __builtin_memcpy(q_buf, q_in, (size_t)n_heads * hd * sizeof(float));

    int locked = 0;
    if (qurt_hvx_lock && qurt_hvx_lock(1) == 0) locked = 1;

    // Pack K and V into Zero-Shuffle Native FP16 using the exact production hvx_store_f32_as_vhf!
    for (uint32_t h = 0; h < n_kv; h++) {
        for (uint32_t s = 0; s < kv_cap; s++) {
            size_t off = ((size_t)h * kv_cap + s) * hd;
            hvx_store_f32_as_vhf(k_in + off, kv_k_hf + off, hd);
            hvx_store_f32_as_vhf(v_in + off, kv_v_hf + off, hd);
        }
    }

    float attn_scale = 1.0f / dsp_sqrtf((float)hd);
    g_ctx.job_kind = JOB_KIND_ATTN;
    g_ctx.attn_job.q_buf = q_buf;
    g_ctx.attn_job.kv_k_base = (const float *)kv_k_hf;
    g_ctx.attn_job.kv_v_base = (const float *)kv_v_hf;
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
    g_ctx.attn_job.kv_is_fp16 = 1u;

    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    for (uint32_t it = 0; it < iters; it++) {
        dispatch_current_job();
    }
    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();

    if (locked && qurt_hvx_unlock) qurt_hvx_unlock();

    __builtin_memcpy(out, attn_out, (size_t)n_heads * hd * sizeof(float));

    uint32_t G = n_heads / n_kv;
    uint32_t scores_stride = (seq_len + 31u) & ~31u;
    uint32_t g_sz = 1u;
    if ((G & 3u) == 0u && (n_heads >> 2) >= g_ctx.n_threads && (4u * scores_stride <= 16384u)) g_sz = 4u;
    else if ((G & 1u) == 0u && (n_heads >> 1) >= g_ctx.n_threads && (2u * scores_stride <= 16384u)) g_sz = 2u;

    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = (uint64_t)n_kv * (uint64_t)seq_len * (uint64_t)hd * 4ULL * (uint64_t)iters; // K+V FP16 bytes
    stats[3] = g_sz;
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
    if (desc->state_dsp_va == 0u || desc->snap_slot_dsp_va == 0u || desc->num_entries > MAX_RESTORE_ENTRIES) {
        return -3;
    }

    int locked = 0;
    if (qurt_hvx_lock && qurt_hvx_lock(1) == 0) locked = 1;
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
    if (locked && qurt_hvx_unlock) qurt_hvx_unlock();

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
    uint32_t has_udma_mode = (pra[2].buf.nLen >= 32u) ? 1u : 0u;
    uint32_t udma_mode     = has_udma_mode ? p[7] : 0u;
    uint32_t udma_tile_cap = (pra[2].buf.nLen >= 36u && p[8] > 0u) ? p[8] : UDMA_DEFAULT_TILE_CAP;
    if (rows == 0u || cols < 512u || cols > 16384u || (cols & 511u) != 0u || batch > MAX_PREFILL_B) return -3;

    const uint8_t *w_base = dsp_va ? (const uint8_t *)(uintptr_t)dsp_va : (const uint8_t *)pra[0].buf.pv;
    const float *x = (const float *)pra[1].buf.pv;
    float *y = (float *)pra[n_in].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 1].buf.pv;

    int locked = 0;
    if (qurt_hvx_lock && qurt_hvx_lock(1) == 0) locked = 1;

    uint32_t udma_status_acc = 0u;
    uint32_t udma_flags_acc  = 0u;
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    for (uint32_t it = 0; it < iters; it++) {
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

    if (locked && qurt_hvx_unlock) qurt_hvx_unlock();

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
    if (qurt_hvx_lock && qurt_hvx_lock(1) == 0) locked = 1;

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

    if (locked && qurt_hvx_unlock) qurt_hvx_unlock();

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
    if (qurt_hvx_lock && qurt_hvx_lock(1) == 0) locked = 1;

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
    if (locked && qurt_hvx_unlock) qurt_hvx_unlock();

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
    if (qurt_hvx_lock && qurt_hvx_lock(1) == 0) locked = 1;
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    for (uint32_t it = 0; it < iters; it++) {
        dispatch_fwht_f32(x, y, cols, batch, had_log2);
    }
    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    if (locked && qurt_hvx_unlock) qurt_hvx_unlock();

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
    if (rows == 0u || cols < 512u || cols > 16384u || (cols & 511u) != 0u || batch > MAX_PREFILL_B) return -3;
    if (had_log2 != 0u && had_log2 != 6u && had_log2 != 7u) return -3;

    const uint8_t *w_base = dsp_va ? (const uint8_t *)(uintptr_t)dsp_va : (const uint8_t *)pra[0].buf.pv;
    const float *x = (const float *)pra[1].buf.pv;
    float *y = (float *)pra[n_in].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 1].buf.pv;
    uint32_t dtype = is_g64 ? MAT_DTYPE_Q2_G64 : MAT_DTYPE_Q2_G32;
    uint32_t qmask = qmask_for_dtype(dtype);

    int locked = 0;
    if (qurt_hvx_lock && qurt_hvx_lock(1) == 0) locked = 1;
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    for (uint32_t it = 0; it < iters; it++) {
        if (batch == 1u) {
            dispatch_quant_act_ex(x, cols, qmask, had_log2);
            dispatch_mat_gemv(dtype, w_base, NULL, (const uint16_t *)(w_base + sc_off), rows, cols, y);
        } else {
            dispatch_quant_xb_ex(x, batch, cols, qmask, had_log2);
            dispatch_mat_gemm_b(dtype, w_base, NULL, (const uint16_t *)(w_base + sc_off), rows, cols, batch, y);
        }
    }
    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    if (locked && qurt_hvx_unlock) qurt_hvx_unlock();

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
    if (qurt_hvx_lock && qurt_hvx_lock(1) == 0) locked = 1;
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
    if (locked && qurt_hvx_unlock) qurt_hvx_unlock();

    uint64_t b_gu = (uint64_t)inter * ((uint64_t)(hs >> 2) + (is_g64 ? ((hs >> 6) << 1) : ((hs >> 5) << 1)));
    uint64_t b_dn = (uint64_t)hs * ((uint64_t)(inter >> 2) + (is_g64 ? ((inter >> 6) << 1) : ((inter >> 5) << 1)));
    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = (2ULL * b_gu + b_dn) * (uint64_t)iters;
    stats[3] = 0;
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
        default: return -99;
    }
}
