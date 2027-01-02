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

static __attribute__((always_inline)) inline HVX_Vector aegon_vsf_from_vw_v68_emu(HVX_Vector w) {
    HVX_Vector sign = Q6_V_vand_VV(w, Q6_V_vsplat_R((int32_t)0x80000000u));
    HVX_Vector abs_w = Q6_Vw_vabs_Vw(w);
    HVX_Vector lz = Q6_Vuw_vcl0_Vuw(abs_w);
    HVX_Vector norm = Q6_Vw_vasl_VwVw(abs_w, lz);
    HVX_Vector mant24 = Q6_Vuw_vlsr_VuwR(norm, 8);
    HVX_Vector rem = Q6_V_vand_VV(norm, Q6_V_vsplat_R(0xFF));
    HVX_Vector lsb = Q6_V_vand_VV(mant24, Q6_V_vsplat_R(1));
    HVX_Vector round_up = Q6_Vuw_vlsr_VuwR(
        Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(rem, Q6_V_vsplat_R(0x7F)), lsb),
        8
    );
    HVX_Vector mant_r = Q6_Vw_vadd_VwVw(mant24, round_up);
    HVX_Vector exp_m1 = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(157), lz);
    HVX_Vector bits = Q6_V_vor_VV(
        sign,
        Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(exp_m1, 23), mant_r)
    );
    HVX_VectorPred p_zero = Q6_Q_vcmp_eq_VwVw(w, Q6_V_vzero());
    return Q6_V_vmux_QVV(p_zero, Q6_V_vzero(), bits);
}

static __attribute__((always_inline)) inline HVX_Vector aegon_vsf_from_vw_s22_v68_emu(HVX_Vector w) {
    HVX_Vector sign = Q6_V_vand_VV(w, Q6_V_vsplat_R((int32_t)0x80000000u));
    HVX_Vector abs_w = Q6_Vw_vabs_Vw(w);
    HVX_Vector lz = Q6_Vuw_vcl0_Vuw(abs_w);
    HVX_Vector norm = Q6_Vw_vasl_VwVw(abs_w, lz);
    HVX_Vector mant24 = Q6_Vuw_vlsr_VuwR(norm, 8);
    HVX_Vector exp_m1 = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(157), lz);
    HVX_Vector bits = Q6_V_vor_VV(
        sign,
        Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(exp_m1, 23), mant24)
    );
    HVX_VectorPred p_zero = Q6_Q_vcmp_eq_VwVw(w, Q6_V_vzero());
    return Q6_V_vmux_QVV(p_zero, Q6_V_vzero(), bits);
}

static __attribute__((always_inline)) inline HVX_Vector aegon_vsf_from_vw(HVX_Vector w) {
#if !defined(__hexagon__) || __HVX_ARCH__ >= 73
    return Q6_Vsf_equals_Vw(w);
#else
    return aegon_vsf_from_vw_v68_emu(w);
#endif
}

static __attribute__((always_inline)) inline HVX_Vector aegon_vsf_from_vw_s22(HVX_Vector w) {
#if !defined(__hexagon__) || __HVX_ARCH__ >= 73
    return Q6_Vsf_equals_Vw(w);
#else
    return aegon_vsf_from_vw_s22_v68_emu(w);
#endif
}

static __attribute__((always_inline)) inline HVX_Vector aegon_vw_from_vsf(HVX_Vector f) {
#if !defined(__hexagon__) || __HVX_ARCH__ >= 73
    return Q6_Vw_equals_Vsf(f);
#else
    HVX_Vector sign = Q6_Vw_vasr_VwR(f, 31);
    HVX_Vector abs_bits = Q6_V_vand_VV(f, Q6_V_vsplat_R(0x7FFFFFFF));
    HVX_Vector exp = Q6_Vuw_vlsr_VuwR(abs_bits, 23);
    HVX_Vector mant = Q6_V_vor_VV(
        Q6_V_vand_VV(abs_bits, Q6_V_vsplat_R(0x007FFFFF)),
        Q6_V_vsplat_R(0x00800000)
    );
    HVX_Vector v_0 = Q6_V_vzero();
    HVX_Vector v_31 = Q6_V_vsplat_R(31);
    HVX_Vector v_150 = Q6_V_vsplat_R(150);
    HVX_Vector sh_r = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(v_150, exp), v_0), v_31);
    HVX_Vector sh_l = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(exp, v_150), v_0), v_31);
    HVX_Vector mag_r = Q6_Vw_vlsr_VwVw(mant, sh_r);
    HVX_Vector mag_l = Q6_Vw_vasl_VwVw(mant, sh_l);
    HVX_VectorPred p_gt150 = Q6_Q_vcmp_gt_VwVw(exp, v_150);
    HVX_VectorPred p_ge127 = Q6_Q_vcmp_gt_VwVw(exp, Q6_V_vsplat_R(126));
    HVX_VectorPred p_ge158 = Q6_Q_vcmp_gt_VwVw(exp, Q6_V_vsplat_R(157));
    HVX_Vector mag = Q6_V_vmux_QVV(p_gt150, mag_l, mag_r);
    mag = Q6_V_vmux_QVV(p_ge127, mag, v_0);
    HVX_Vector signed_val = Q6_Vw_vsub_VwVw(Q6_V_vxor_VV(mag, sign), sign);
    HVX_Vector sat_val = Q6_V_vxor_VV(Q6_V_vsplat_R(0x7FFFFFFF), sign);
    return Q6_V_vmux_QVV(p_ge158, sat_val, signed_val);
#endif
}

static __attribute__((always_inline)) inline HVX_Vector aegon_vhf_from_vh_s10(HVX_Vector h) {
#if !defined(__hexagon__) || __HVX_ARCH__ >= 73
    return Q6_Vhf_equals_Vh(h);
#else
    HVX_Vector c = Q6_Vh_vsplat_R(0x6600);
    return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(Q6_Vh_vadd_VhVh(h, c), c));
#endif
}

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

static __attribute__((always_inline)) inline HVX_Vector hvx_expf_fast_qf32(HVX_Vector x) {
    HVX_Vector xc = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmin_VsfVsf(x, hvx_splat_f32(88.0f)), hvx_splat_f32(-88.0f));
    HVX_Vector k = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xc, hvx_splat_f32(1.4426950408889634f)));
    HVX_Vector rnd = Q6_V_vor_VV(
        Q6_V_vand_VV(k, Q6_V_vsplat_R((int32_t)0x80000000u)),
        Q6_V_vsplat_R(0x3f000000)
    );
    HVX_Vector ki = aegon_vw_from_vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(k, rnd)));
    HVX_Vector kf = aegon_vsf_from_vw(ki);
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
