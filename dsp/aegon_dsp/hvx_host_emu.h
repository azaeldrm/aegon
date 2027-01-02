#ifndef AEGON_HVX_HOST_EMU_H
#define AEGON_HVX_HOST_EMU_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>

typedef struct __attribute__((aligned(128))) {
    uint8_t b[128];
} HVX_Vector;

typedef struct __attribute__((aligned(128))) {
    HVX_Vector lo;
    HVX_Vector hi;
} HVX_VectorPair;

typedef struct __attribute__((aligned(128))) {
    uint8_t b[128];
} HVX_VectorPred;

static inline HVX_Vector Q6_V_lo_W(HVX_VectorPair p) { return p.lo; }
static inline HVX_Vector Q6_V_hi_W(HVX_VectorPair p) { return p.hi; }

static inline HVX_VectorPair Q6_W_vcombine_VV(HVX_Vector vu, HVX_Vector vv) {
    HVX_VectorPair p;
    p.lo = vv;
    p.hi = vu;
    return p;
}

static inline HVX_VectorPred Q6_Q_vsetq_R(int32_t r) {
    HVX_VectorPred q;
    uint32_t n = (uint32_t)(r & 127);
    for (uint32_t i = 0; i < 128; i++) q.b[i] = (i < n) ? 0xffu : 0x00u;
    return q;
}

static inline HVX_VectorPred Q6_Q_not_Q(HVX_VectorPred a) {
    HVX_VectorPred q;
    for (uint32_t i = 0; i < 128; i++) q.b[i] = (uint8_t)(~a.b[i]);
    return q;
}

static inline HVX_VectorPred Q6_Q_and_QQ(HVX_VectorPred a, HVX_VectorPred b) {
    HVX_VectorPred q;
    for (uint32_t i = 0; i < 128; i++) q.b[i] = (uint8_t)(a.b[i] & b.b[i]);
    return q;
}

static inline HVX_VectorPred Q6_Q_vcmp_gt_VwVw(HVX_Vector a, HVX_Vector b) {
    HVX_VectorPred q;
    for (int w = 0; w < 32; w++) {
        int32_t wa, wb;
        memcpy(&wa, a.b + w * 4, 4);
        memcpy(&wb, b.b + w * 4, 4);
        uint8_t m = (wa > wb) ? 0xffu : 0x00u;
        memset(q.b + w * 4, m, 4);
    }
    return q;
}

static inline HVX_Vector Q6_V_vmux_QVV(HVX_VectorPred q, HVX_Vector vu, HVX_Vector vv) {
    HVX_Vector out;
    for (int i = 0; i < 128; i++) out.b[i] = q.b[i] ? vu.b[i] : vv.b[i];
    return out;
}

static inline void Q6_vmaskedstoreq_QAV(HVX_VectorPred q, void *ptr, HVX_Vector v) {
    uint8_t *dst = (uint8_t *)ptr;
    for (int i = 0; i < 128; i++) {
        if (q.b[i]) dst[i] = v.b[i];
    }
}

static inline void Q6_l2fetch_AP(void *addr, int64_t cfg) {
    (void)addr;
    (void)cfg;
}

static inline HVX_Vector Q6_V_vzero(void) {
    HVX_Vector v;
    memset(&v, 0, sizeof(v));
    return v;
}

static inline HVX_Vector Q6_V_vsplat_R(int32_t r) {
    HVX_Vector v;
    for (int i = 0; i < 32; i++) memcpy(v.b + i * 4, &r, 4);
    return v;
}

static inline HVX_Vector Q6_Vb_vsplat_R(int32_t r) {
    HVX_Vector v;
    memset(v.b, (uint8_t)(r & 0xff), 128);
    return v;
}

static inline HVX_Vector Q6_Vh_vsplat_R(int32_t r) {
    HVX_Vector v;
    uint16_t h = (uint16_t)(r & 0xffff);
    for (int i = 0; i < 64; i++) memcpy(v.b + i * 2, &h, 2);
    return v;
}

static inline HVX_Vector Q6_V_vand_VV(HVX_Vector a, HVX_Vector b) {
    HVX_Vector v;
    for (int i = 0; i < 128; i++) v.b[i] = (uint8_t)(a.b[i] & b.b[i]);
    return v;
}

static inline HVX_Vector Q6_V_vor_VV(HVX_Vector a, HVX_Vector b) {
    HVX_Vector v;
    for (int i = 0; i < 128; i++) v.b[i] = (uint8_t)(a.b[i] | b.b[i]);
    return v;
}

static inline HVX_Vector Q6_V_vxor_VV(HVX_Vector a, HVX_Vector b) {
    HVX_Vector v;
    for (int i = 0; i < 128; i++) v.b[i] = (uint8_t)(a.b[i] ^ b.b[i]);
    return v;
}

static inline HVX_Vector Q6_Vw_vasl_VwR(HVX_Vector a, int32_t r) {
    HVX_Vector out;
    uint32_t s = (uint32_t)(r & 31);
    for (int w = 0; w < 32; w++) {
        uint32_t wa;
        memcpy(&wa, a.b + w * 4, 4);
        uint32_t res = wa << s;
        memcpy(out.b + w * 4, &res, 4);
    }
    return out;
}

static inline HVX_Vector Q6_Vw_vasl_VwVw(HVX_Vector a, HVX_Vector b) {
    HVX_Vector out;
    for (int w = 0; w < 32; w++) {
        uint32_t wa, wb;
        memcpy(&wa, a.b + w * 4, 4);
        memcpy(&wb, b.b + w * 4, 4);
        uint32_t s = wb & 31u;
        uint32_t res = wa << s;
        memcpy(out.b + w * 4, &res, 4);
    }
    return out;
}

static inline HVX_Vector Q6_Vw_vabs_Vw(HVX_Vector a) {
    HVX_Vector out;
    for (int w = 0; w < 32; w++) {
        int32_t wa;
        memcpy(&wa, a.b + w * 4, 4);
        uint32_t u = (uint32_t)wa;
        uint32_t res = (wa < 0) ? (uint32_t)(0u - u) : u;
        memcpy(out.b + w * 4, &res, 4);
    }
    return out;
}

static inline HVX_Vector Q6_Vuw_vcl0_Vuw(HVX_Vector a) {
    HVX_Vector out;
    for (int w = 0; w < 32; w++) {
        uint32_t wa;
        memcpy(&wa, a.b + w * 4, 4);
        uint32_t cnt = (wa == 0u) ? 32u : (uint32_t)__builtin_clz(wa);
        memcpy(out.b + w * 4, &cnt, 4);
    }
    return out;
}

static inline HVX_VectorPred Q6_Q_vcmp_eq_VwVw(HVX_Vector a, HVX_Vector b) {
    HVX_VectorPred q;
    for (int w = 0; w < 32; w++) {
        uint32_t wa, wb;
        memcpy(&wa, a.b + w * 4, 4);
        memcpy(&wb, b.b + w * 4, 4);
        uint8_t m = (wa == wb) ? 0xffu : 0x00u;
        memset(q.b + w * 4, m, 4);
    }
    return q;
}

static inline HVX_Vector Q6_Vw_vasr_VwR(HVX_Vector a, int32_t r) {
    HVX_Vector out;
    uint32_t s = (uint32_t)(r & 31);
    for (int w = 0; w < 32; w++) {
        int32_t wa;
        memcpy(&wa, a.b + w * 4, 4);
        int32_t res = wa >> s;
        memcpy(out.b + w * 4, &res, 4);
    }
    return out;
}

static inline HVX_VectorPair Q6_Wuh_vunpack_Vub(HVX_Vector a) {
    HVX_VectorPair out;
    for (int i = 0; i < 64; i++) {
        uint16_t lo = (uint16_t)a.b[i];
        uint16_t hi = (uint16_t)a.b[64 + i];
        memcpy(out.lo.b + i * 2, &lo, 2);
        memcpy(out.hi.b + i * 2, &hi, 2);
    }
    return out;
}

static inline HVX_VectorPair Q6_Wh_vunpack_Vb(HVX_Vector a) {
    HVX_VectorPair out;
    for (int i = 0; i < 64; i++) {
        int16_t lo = (int16_t)(int8_t)a.b[i];
        int16_t hi = (int16_t)(int8_t)a.b[64 + i];
        memcpy(out.lo.b + i * 2, &lo, 2);
        memcpy(out.hi.b + i * 2, &hi, 2);
    }
    return out;
}

static inline HVX_VectorPair Q6_Wuw_vunpack_Vuh(HVX_Vector a) {
    HVX_VectorPair out;
    for (int i = 0; i < 32; i++) {
        uint16_t h_lo, h_hi;
        memcpy(&h_lo, a.b + i * 2, 2);
        memcpy(&h_hi, a.b + 64 + i * 2, 2);
        uint32_t lo = (uint32_t)h_lo;
        uint32_t hi = (uint32_t)h_hi;
        memcpy(out.lo.b + i * 4, &lo, 4);
        memcpy(out.hi.b + i * 4, &hi, 4);
    }
    return out;
}

static inline HVX_Vector Q6_Vub_vlsr_VubR(HVX_Vector a, int32_t r) {
    HVX_Vector v;
    uint32_t s = (uint32_t)(r & 7);
    for (int i = 0; i < 128; i++) v.b[i] = (uint8_t)(a.b[i] >> s);
    return v;
}

static inline HVX_Vector Q6_Vh_vasl_VhR(HVX_Vector a, int32_t r) {
    HVX_Vector out;
    uint32_t s = (uint32_t)(r & 15);
    for (int h = 0; h < 64; h++) {
        uint16_t ha;
        memcpy(&ha, a.b + h * 2, 2);
        uint16_t res = (uint16_t)(ha << s);
        memcpy(out.b + h * 2, &res, 2);
    }
    return out;
}

static inline HVX_Vector Q6_Vuh_vlsr_VuhR(HVX_Vector a, int32_t r) {
    HVX_Vector out;
    uint32_t s = (uint32_t)(r & 15);
    for (int h = 0; h < 64; h++) {
        uint16_t ha;
        memcpy(&ha, a.b + h * 2, 2);
        uint16_t res = (uint16_t)(ha >> s);
        memcpy(out.b + h * 2, &res, 2);
    }
    return out;
}

static inline HVX_Vector Q6_Vh_vasl_VhVh(HVX_Vector a, HVX_Vector b) {
    HVX_Vector out;
    for (int h = 0; h < 64; h++) {
        uint16_t ha, hb;
        memcpy(&ha, a.b + h * 2, 2);
        memcpy(&hb, b.b + h * 2, 2);
        uint32_t s = (uint32_t)(hb & 15u);
        uint16_t res = (uint16_t)(ha << s);
        memcpy(out.b + h * 2, &res, 2);
    }
    return out;
}

static inline HVX_Vector Q6_Vh_vasr_VhVh(HVX_Vector a, HVX_Vector b) {
    HVX_Vector out;
    for (int h = 0; h < 64; h++) {
        int16_t ha;
        uint16_t hb;
        memcpy(&ha, a.b + h * 2, 2);
        memcpy(&hb, b.b + h * 2, 2);
        uint32_t s = (uint32_t)(hb & 15u);
        int16_t res = (int16_t)(ha >> s);
        memcpy(out.b + h * 2, &res, 2);
    }
    return out;
}

static inline HVX_Vector Q6_Vuh_vcl0_Vuh(HVX_Vector a) {
    HVX_Vector out;
    for (int h = 0; h < 64; h++) {
        uint16_t ha;
        memcpy(&ha, a.b + h * 2, 2);
        uint16_t cnt = 0u;
        if (ha == 0u) {
            cnt = 16u;
        } else {
            uint16_t mask = 0x8000u;
            while ((ha & mask) == 0u) { cnt++; mask >>= 1; }
        }
        memcpy(out.b + h * 2, &cnt, 2);
    }
    return out;
}

static inline HVX_Vector Q6_Vh_vadd_VhVh(HVX_Vector a, HVX_Vector b) {
    HVX_Vector out;
    for (int h = 0; h < 64; h++) {
        uint16_t ha, hb;
        memcpy(&ha, a.b + h * 2, 2);
        memcpy(&hb, b.b + h * 2, 2);
        uint16_t res = (uint16_t)(ha + hb);
        memcpy(out.b + h * 2, &res, 2);
    }
    return out;
}

static inline HVX_Vector Q6_Vh_vsub_VhVh(HVX_Vector a, HVX_Vector b) {
    HVX_Vector out;
    for (int h = 0; h < 64; h++) {
        uint16_t ha, hb;
        memcpy(&ha, a.b + h * 2, 2);
        memcpy(&hb, b.b + h * 2, 2);
        uint16_t res = (uint16_t)(ha - hb);
        memcpy(out.b + h * 2, &res, 2);
    }
    return out;
}

static inline HVX_Vector Q6_Vh_vmax_VhVh(HVX_Vector a, HVX_Vector b) {
    HVX_Vector out;
    for (int h = 0; h < 64; h++) {
        int16_t ha, hb;
        memcpy(&ha, a.b + h * 2, 2);
        memcpy(&hb, b.b + h * 2, 2);
        int16_t res = (ha > hb) ? ha : hb;
        memcpy(out.b + h * 2, &res, 2);
    }
    return out;
}

static inline HVX_Vector Q6_Vh_vmin_VhVh(HVX_Vector a, HVX_Vector b) {
    HVX_Vector out;
    for (int h = 0; h < 64; h++) {
        int16_t ha, hb;
        memcpy(&ha, a.b + h * 2, 2);
        memcpy(&hb, b.b + h * 2, 2);
        int16_t res = (ha < hb) ? ha : hb;
        memcpy(out.b + h * 2, &res, 2);
    }
    return out;
}

static inline HVX_Vector Q6_Vuh_vmax_VuhVuh(HVX_Vector a, HVX_Vector b) {
    HVX_Vector out;
    for (int h = 0; h < 64; h++) {
        uint16_t ha, hb;
        memcpy(&ha, a.b + h * 2, 2);
        memcpy(&hb, b.b + h * 2, 2);
        uint16_t res = (ha > hb) ? ha : hb;
        memcpy(out.b + h * 2, &res, 2);
    }
    return out;
}

static inline HVX_VectorPred Q6_Q_vcmp_eq_VhVh(HVX_Vector a, HVX_Vector b) {
    HVX_VectorPred q;
    for (int h = 0; h < 64; h++) {
        uint16_t ha, hb;
        memcpy(&ha, a.b + h * 2, 2);
        memcpy(&hb, b.b + h * 2, 2);
        uint8_t m = (ha == hb) ? 0xffu : 0x00u;
        q.b[h * 2] = m;
        q.b[h * 2 + 1] = m;
    }
    return q;
}

static inline HVX_VectorPred Q6_Q_vcmp_gt_VhVh(HVX_Vector a, HVX_Vector b) {
    HVX_VectorPred q;
    for (int h = 0; h < 64; h++) {
        int16_t ha, hb;
        memcpy(&ha, a.b + h * 2, 2);
        memcpy(&hb, b.b + h * 2, 2);
        uint8_t m = (ha > hb) ? 0xffu : 0x00u;
        q.b[h * 2] = m;
        q.b[h * 2 + 1] = m;
    }
    return q;
}

static inline HVX_Vector Q6_Vb_vadd_VbVb(HVX_Vector a, HVX_Vector b) {
    HVX_Vector v;
    for (int i = 0; i < 128; i++) v.b[i] = (uint8_t)(a.b[i] + b.b[i]);
    return v;
}

static inline HVX_Vector Q6_Vub_vavg_VubVub(HVX_Vector a, HVX_Vector b) {
    HVX_Vector v;
    for (int i = 0; i < 128; i++) v.b[i] = (uint8_t)(((uint32_t)a.b[i] + (uint32_t)b.b[i]) >> 1);
    return v;
}

static inline HVX_Vector Q6_V_valign_VVR(HVX_Vector vu, HVX_Vector vv, int32_t r) {
    HVX_Vector v;
    uint32_t s = (uint32_t)(r & 127);
    for (uint32_t i = 0; i < 128; i++) {
        uint32_t idx = i + s;
        v.b[i] = (idx < 128u) ? vv.b[idx] : vu.b[idx - 128u];
    }
    return v;
}

static inline HVX_Vector Q6_V_vror_VR(HVX_Vector a, int32_t r) {
    HVX_Vector v;
    uint32_t s = (uint32_t)(r & 127);
    for (uint32_t i = 0; i < 128; i++) v.b[i] = a.b[(i + s) & 127u];
    return v;
}

static inline int32_t Q6_R_vextract_VR(HVX_Vector a, int32_t byte_off) {
    uint32_t off = (uint32_t)(byte_off & 124);
    int32_t w;
    memcpy(&w, a.b + off, 4);
    return w;
}

static inline HVX_VectorPair Q6_W_vdeal_VVR(HVX_Vector vu, HVX_Vector vv, int32_t rt) {
    HVX_VectorPair out;
    uint32_t elem = (rt < 0) ? (uint32_t)(-rt) : (uint32_t)rt;
    uint32_t n = 128u / elem;
    uint8_t cat[256];
    memcpy(cat, vv.b, 128);
    memcpy(cat + 128, vu.b, 128);
    for (uint32_t k = 0; k < n; k++) {
        memcpy(out.lo.b + k * elem, cat + (2u * k) * elem, elem);
        memcpy(out.hi.b + k * elem, cat + (2u * k + 1u) * elem, elem);
    }
    return out;
}

static inline HVX_VectorPair Q6_W_vshuff_VVR(HVX_Vector vu, HVX_Vector vv, int32_t rt) {
    HVX_VectorPair out;
    uint32_t elem = (rt < 0) ? (uint32_t)(-rt) : (uint32_t)rt;
    uint32_t n = 128u / elem;
    uint8_t cat[256];
    for (uint32_t k = 0; k < n; k++) {
        memcpy(cat + (2u * k) * elem, vv.b + k * elem, elem);
        memcpy(cat + (2u * k + 1u) * elem, vu.b + k * elem, elem);
    }
    memcpy(out.lo.b, cat, 128);
    memcpy(out.hi.b, cat + 128, 128);
    return out;
}

static inline HVX_Vector Q6_Vuw_vlsr_VuwR(HVX_Vector a, int32_t r) {
    HVX_Vector out;
    uint32_t sh = (uint32_t)r & 31u;
    for (int i = 0; i < 32; i++) {
        uint32_t x;
        memcpy(&x, a.b + i * 4, 4);
        x = (sh == 0u) ? x : (x >> sh);
        memcpy(out.b + i * 4, &x, 4);
    }
    return out;
}

static inline HVX_Vector Q6_Vw_vmpyieo_VhVh(HVX_Vector u, HVX_Vector v) {
    HVX_Vector out;
    for (int i = 0; i < 32; i++) {
        uint32_t uw, vw;
        memcpy(&uw, u.b + i * 4, 4);
        memcpy(&vw, v.b + i * 4, 4);
        int32_t ulo = (int32_t)(int16_t)(uw & 0xffffu);
        int32_t vhi = (int32_t)(int16_t)(vw >> 16);
        uint32_t res = (uint32_t)(ulo * vhi) << 16;
        memcpy(out.b + i * 4, &res, 4);
    }
    return out;
}

static inline HVX_Vector Q6_Vw_vmpyieacc_VwVwVuh(HVX_Vector acc, HVX_Vector u, HVX_Vector v) {
    HVX_Vector out;
    for (int i = 0; i < 32; i++) {
        uint32_t aw, uw, vw;
        memcpy(&aw, acc.b + i * 4, 4);
        memcpy(&uw, u.b + i * 4, 4);
        memcpy(&vw, v.b + i * 4, 4);
        uint32_t vlo = vw & 0xffffu;
        uint32_t res = aw + uw * vlo;
        memcpy(out.b + i * 4, &res, 4);
    }
    return out;
}

static inline HVX_Vector Q6_Vw_vrmpy_VubRb(HVX_Vector vub, int32_t rb) {
    HVX_Vector out;
    uint32_t u = (uint32_t)rb;
    for (int w = 0; w < 32; w++) {
        int32_t sum = 0;
        for (int j = 0; j < 4; j++) {
            uint8_t a = vub.b[w * 4 + j];
            int8_t b = (int8_t)((u >> (8 * j)) & 0xffu);
            sum += (int32_t)a * (int32_t)b;
        }
        memcpy(out.b + w * 4, &sum, 4);
    }
    return out;
}

static inline HVX_Vector Q6_Vw_vrmpyacc_VwVubRb(HVX_Vector acc, HVX_Vector vub, int32_t rb) {
    HVX_Vector out;
    uint32_t u = (uint32_t)rb;
    for (int w = 0; w < 32; w++) {
        int32_t sum;
        memcpy(&sum, acc.b + w * 4, 4);
        for (int j = 0; j < 4; j++) {
            uint8_t a = vub.b[w * 4 + j];
            int8_t b = (int8_t)((u >> (8 * j)) & 0xffu);
            sum += (int32_t)a * (int32_t)b;
        }
        memcpy(out.b + w * 4, &sum, 4);
    }
    return out;
}

static inline HVX_Vector Q6_Vw_vrmpy_VubVb(HVX_Vector vub, HVX_Vector vb) {
    HVX_Vector out;
    for (int w = 0; w < 32; w++) {
        int32_t sum = 0;
        for (int j = 0; j < 4; j++) {
            uint8_t a = vub.b[w * 4 + j];
            int8_t b = (int8_t)vb.b[w * 4 + j];
            sum += (int32_t)a * (int32_t)b;
        }
        memcpy(out.b + w * 4, &sum, 4);
    }
    return out;
}

static inline HVX_Vector Q6_Vw_vrmpyacc_VwVubVb(HVX_Vector acc, HVX_Vector vub, HVX_Vector vb) {
    HVX_Vector out;
    for (int w = 0; w < 32; w++) {
        int32_t sum;
        memcpy(&sum, acc.b + w * 4, 4);
        for (int j = 0; j < 4; j++) {
            uint8_t a = vub.b[w * 4 + j];
            int8_t b = (int8_t)vb.b[w * 4 + j];
            sum += (int32_t)a * (int32_t)b;
        }
        memcpy(out.b + w * 4, &sum, 4);
    }
    return out;
}

static inline HVX_Vector Q6_Vw_vrmpy_VbVb(HVX_Vector vb0, HVX_Vector vb1) {
    HVX_Vector out;
    for (int w = 0; w < 32; w++) {
        int32_t sum = 0;
        for (int j = 0; j < 4; j++) {
            int8_t a = (int8_t)vb0.b[w * 4 + j];
            int8_t b = (int8_t)vb1.b[w * 4 + j];
            sum += (int32_t)a * (int32_t)b;
        }
        memcpy(out.b + w * 4, &sum, 4);
    }
    return out;
}

static inline HVX_Vector Q6_Vw_vrmpyacc_VwVbVb(HVX_Vector acc, HVX_Vector vb0, HVX_Vector vb1) {
    HVX_Vector out;
    for (int w = 0; w < 32; w++) {
        int32_t sum;
        memcpy(&sum, acc.b + w * 4, 4);
        for (int j = 0; j < 4; j++) {
            int8_t a = (int8_t)vb0.b[w * 4 + j];
            int8_t b = (int8_t)vb1.b[w * 4 + j];
            sum += (int32_t)a * (int32_t)b;
        }
        memcpy(out.b + w * 4, &sum, 4);
    }
    return out;
}

static inline HVX_VectorPair Q6_Ww_vmpy_VhVh(HVX_Vector a, HVX_Vector b) {
    HVX_VectorPair out;
    for (int k = 0; k < 32; k++) {
        int16_t ae, be, ao, bo;
        memcpy(&ae, a.b + (2 * k) * 2, 2);
        memcpy(&be, b.b + (2 * k) * 2, 2);
        memcpy(&ao, a.b + (2 * k + 1) * 2, 2);
        memcpy(&bo, b.b + (2 * k + 1) * 2, 2);
        int32_t pe = (int32_t)ae * (int32_t)be;
        int32_t po = (int32_t)ao * (int32_t)bo;
        memcpy(out.lo.b + k * 4, &pe, 4);
        memcpy(out.hi.b + k * 4, &po, 4);
    }
    return out;
}

static inline HVX_VectorPair Q6_Ww_vmpyacc_WwVhVh(HVX_VectorPair acc, HVX_Vector a, HVX_Vector b) {
    HVX_VectorPair out;
    for (int k = 0; k < 32; k++) {
        int16_t ae, be, ao, bo;
        int32_t pe, po;
        memcpy(&pe, acc.lo.b + k * 4, 4);
        memcpy(&po, acc.hi.b + k * 4, 4);
        memcpy(&ae, a.b + (2 * k) * 2, 2);
        memcpy(&be, b.b + (2 * k) * 2, 2);
        memcpy(&ao, a.b + (2 * k + 1) * 2, 2);
        memcpy(&bo, b.b + (2 * k + 1) * 2, 2);
        pe = (int32_t)((uint32_t)pe + (uint32_t)((int32_t)ae * (int32_t)be));
        po = (int32_t)((uint32_t)po + (uint32_t)((int32_t)ao * (int32_t)bo));
        memcpy(out.lo.b + k * 4, &pe, 4);
        memcpy(out.hi.b + k * 4, &po, 4);
    }
    return out;
}

static inline HVX_Vector Q6_Vw_vadd_VwVw(HVX_Vector a, HVX_Vector b) {
    HVX_Vector out;
    for (int w = 0; w < 32; w++) {
        int32_t wa, wb;
        memcpy(&wa, a.b + w * 4, 4);
        memcpy(&wb, b.b + w * 4, 4);
        int32_t r = (int32_t)((uint32_t)wa + (uint32_t)wb);
        memcpy(out.b + w * 4, &r, 4);
    }
    return out;
}

static inline HVX_Vector Q6_Vw_vsub_VwVw(HVX_Vector a, HVX_Vector b) {
    HVX_Vector out;
    for (int w = 0; w < 32; w++) {
        int32_t wa, wb;
        memcpy(&wa, a.b + w * 4, 4);
        memcpy(&wb, b.b + w * 4, 4);
        int32_t r = (int32_t)((uint32_t)wa - (uint32_t)wb);
        memcpy(out.b + w * 4, &r, 4);
    }
    return out;
}

static inline HVX_Vector Q6_Vw_vmax_VwVw(HVX_Vector a, HVX_Vector b) {
    HVX_Vector out;
    for (int w = 0; w < 32; w++) {
        int32_t wa, wb;
        memcpy(&wa, a.b + w * 4, 4);
        memcpy(&wb, b.b + w * 4, 4);
        int32_t r = wa > wb ? wa : wb;
        memcpy(out.b + w * 4, &r, 4);
    }
    return out;
}

static inline HVX_Vector Q6_Vw_vmin_VwVw(HVX_Vector a, HVX_Vector b) {
    HVX_Vector out;
    for (int w = 0; w < 32; w++) {
        int32_t wa, wb;
        memcpy(&wa, a.b + w * 4, 4);
        memcpy(&wb, b.b + w * 4, 4);
        int32_t r = wa < wb ? wa : wb;
        memcpy(out.b + w * 4, &r, 4);
    }
    return out;
}

static inline HVX_Vector Q6_Vh_vpacke_VwVw(HVX_Vector vu, HVX_Vector vv) {
    HVX_Vector out;
    for (int w = 0; w < 32; w++) {
        memcpy(out.b + w * 2, vv.b + w * 4, 2);
        memcpy(out.b + 64 + w * 2, vu.b + w * 4, 2);
    }
    return out;
}

static inline HVX_Vector Q6_Vb_vpacke_VhVh(HVX_Vector vu, HVX_Vector vv) {
    HVX_Vector out;
    for (int h = 0; h < 64; h++) {
        out.b[h] = vv.b[h * 2];
        out.b[64 + h] = vu.b[h * 2];
    }
    return out;
}

static inline HVX_Vector Q6_Vqf32_vadd_VsfVsf(HVX_Vector a, HVX_Vector b) {
    HVX_Vector out;
    for (int w = 0; w < 32; w++) {
        float fa, fb;
        memcpy(&fa, a.b + w * 4, 4);
        memcpy(&fb, b.b + w * 4, 4);
        float r = fa + fb;
        memcpy(out.b + w * 4, &r, 4);
    }
    return out;
}

static inline HVX_Vector Q6_Vqf32_vsub_VsfVsf(HVX_Vector a, HVX_Vector b) {
    HVX_Vector out;
    for (int w = 0; w < 32; w++) {
        float fa, fb;
        memcpy(&fa, a.b + w * 4, 4);
        memcpy(&fb, b.b + w * 4, 4);
        float r = fa - fb;
        memcpy(out.b + w * 4, &r, 4);
    }
    return out;
}

static inline HVX_Vector Q6_Vqf32_vmpy_VsfVsf(HVX_Vector a, HVX_Vector b) {
    HVX_Vector out;
    for (int w = 0; w < 32; w++) {
        float fa, fb;
        memcpy(&fa, a.b + w * 4, 4);
        memcpy(&fb, b.b + w * 4, 4);
        float r = fa * fb;
        memcpy(out.b + w * 4, &r, 4);
    }
    return out;
}

static inline HVX_Vector Q6_Vqf32_vadd_Vqf32Vqf32(HVX_Vector a, HVX_Vector b) {
    return Q6_Vqf32_vadd_VsfVsf(a, b);
}

static inline HVX_Vector Q6_Vqf32_vsub_Vqf32Vqf32(HVX_Vector a, HVX_Vector b) {
    return Q6_Vqf32_vsub_VsfVsf(a, b);
}

static inline HVX_Vector Q6_Vqf32_vadd_Vqf32Vsf(HVX_Vector a, HVX_Vector b) {
    return Q6_Vqf32_vadd_VsfVsf(a, b);
}

static inline HVX_Vector Q6_Vsf_vmax_VsfVsf(HVX_Vector a, HVX_Vector b) {
    HVX_Vector out;
    for (int w = 0; w < 32; w++) {
        float fa, fb;
        memcpy(&fa, a.b + w * 4, 4);
        memcpy(&fb, b.b + w * 4, 4);
        float r = fa > fb ? fa : fb;
        memcpy(out.b + w * 4, &r, 4);
    }
    return out;
}

static inline HVX_Vector Q6_Vsf_vmin_VsfVsf(HVX_Vector a, HVX_Vector b) {
    HVX_Vector out;
    for (int w = 0; w < 32; w++) {
        float fa, fb;
        memcpy(&fa, a.b + w * 4, 4);
        memcpy(&fb, b.b + w * 4, 4);
        float r = fa < fb ? fa : fb;
        memcpy(out.b + w * 4, &r, 4);
    }
    return out;
}

static inline HVX_Vector Q6_Vsf_equals_Vqf32(HVX_Vector a) { return a; }

static inline HVX_Vector Q6_Vsf_equals_Vw(HVX_Vector a) {
    HVX_Vector out;
    for (int w = 0; w < 32; w++) {
        int32_t iw;
        memcpy(&iw, a.b + w * 4, 4);
        float f = (float)iw;
        memcpy(out.b + w * 4, &f, 4);
    }
    return out;
}

static inline HVX_Vector Q6_Vw_equals_Vsf(HVX_Vector a) {
    HVX_Vector out;
    for (int w = 0; w < 32; w++) {
        float f;
        memcpy(&f, a.b + w * 4, 4);
        int32_t iw = (int32_t)f;
        memcpy(out.b + w * 4, &iw, 4);
    }
    return out;
}

static inline float emu_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (uint32_t)((h >> 10) & 0x1fu);
    uint32_t mant = (uint32_t)(h & 0x3ffu);
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            float v = (float)mant * (1.0f / 16777216.0f);
            return sign ? -v : v;
        }
    } else if (exp == 31u) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static inline uint16_t emu_f32_to_f16_bits(float x) {
    uint32_t bits;
    memcpy(&bits, &x, 4);
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = (int32_t)((bits >> 23) & 0xffu) - 127;
    uint32_t mant = bits & 0x7fffffu;
    if (exp > 15) return (uint16_t)(sign | 0x7bffu);
    if (exp < -24) return (uint16_t)sign;
    if (exp < -14) {
        uint32_t m = mant | 0x800000u;
        int32_t shift = -exp - 1;
        uint32_t h = (m + (1u << (shift - 1))) >> shift;
        return (uint16_t)(sign | h);
    }
    uint32_t round_mant = mant + 0x1000u;
    if (round_mant >= 0x800000u) {
        round_mant = 0u;
        exp += 1;
        if (exp > 15) return (uint16_t)(sign | 0x7bffu);
    }
    return (uint16_t)(sign | ((uint32_t)(exp + 15) << 10) | (round_mant >> 13));
}

static inline HVX_Vector Q6_Vhf_equals_Vh(HVX_Vector a) {
    HVX_Vector out;
    for (int i = 0; i < 64; i++) {
        int16_t v;
        memcpy(&v, a.b + i * 2, 2);
        uint16_t h = emu_f32_to_f16_bits((float)v);
        memcpy(out.b + i * 2, &h, 2);
    }
    return out;
}

static inline HVX_Vector Q6_Vhf_equals_Wqf32(HVX_VectorPair w) {
    HVX_Vector out;
    for (int k = 0; k < 32; k++) {
        float fe, fo;
        memcpy(&fe, w.lo.b + k * 4, 4);
        memcpy(&fo, w.hi.b + k * 4, 4);
        uint16_t he = emu_f32_to_f16_bits(fe);
        uint16_t ho = emu_f32_to_f16_bits(fo);
        memcpy(out.b + (2 * k) * 2, &he, 2);
        memcpy(out.b + (2 * k + 1) * 2, &ho, 2);
    }
    return out;
}

static inline HVX_VectorPair Q6_Wqf32_vmpy_VhfVhf(HVX_Vector a, HVX_Vector b) {
    HVX_VectorPair out;
    for (int k = 0; k < 32; k++) {
        uint16_t ha0, hb0, ha1, hb1;
        memcpy(&ha0, a.b + (2 * k) * 2, 2);
        memcpy(&hb0, b.b + (2 * k) * 2, 2);
        memcpy(&ha1, a.b + (2 * k + 1) * 2, 2);
        memcpy(&hb1, b.b + (2 * k + 1) * 2, 2);
        float p0 = emu_f16_to_f32(ha0) * emu_f16_to_f32(hb0);
        float p1 = emu_f16_to_f32(ha1) * emu_f16_to_f32(hb1);
        memcpy(out.lo.b + k * 4, &p0, 4);
        memcpy(out.hi.b + k * 4, &p1, 4);
    }
    return out;
}

static inline HVX_VectorPair Q6_Wh_vlut16_VbVhR(HVX_Vector vu, HVX_Vector vv, int32_t rt) {
    HVX_VectorPair out;
    uint32_t matchval = (uint32_t)rt & 0xfu;
    uint32_t oddhalf  = ((uint32_t)rt >> 1) & 1u;
    for (int i = 0; i < 64; i++) {
        uint8_t idx0 = vu.b[2 * i];
        uint8_t idx1 = vu.b[2 * i + 1];
        uint16_t h0 = 0u, h1 = 0u;
        if ((idx0 & 0xf0u) == (matchval << 4)) {
            uint32_t w = (uint32_t)(idx0 & 31u);
            memcpy(&h0, vv.b + w * 4u + oddhalf * 2u, 2);
        }
        if ((idx1 & 0xf0u) == (matchval << 4)) {
            uint32_t w = (uint32_t)(idx1 & 31u);
            memcpy(&h1, vv.b + w * 4u + oddhalf * 2u, 2);
        }
        memcpy(out.lo.b + i * 2, &h0, 2);
        memcpy(out.hi.b + i * 2, &h1, 2);
    }
    return out;
}

static inline HVX_VectorPair Q6_Wh_vlut16_VbVhI(HVX_Vector vu, HVX_Vector vv, int32_t iu3) {
    return Q6_Wh_vlut16_VbVhR(vu, vv, iu3 & 7);
}

static inline HVX_Vector Q6_Vqf16_vmpy_VhfVhf(HVX_Vector a, HVX_Vector b) {
    HVX_Vector out;
    for (int k = 0; k < 64; k++) {
        uint16_t ha, hb;
        memcpy(&ha, a.b + k * 2, 2);
        memcpy(&hb, b.b + k * 2, 2);
        uint16_t h = emu_f32_to_f16_bits(emu_f16_to_f32(ha) * emu_f16_to_f32(hb));
        memcpy(out.b + k * 2, &h, 2);
    }
    return out;
}

static inline HVX_Vector Q6_Vhf_equals_Vqf16(HVX_Vector a) {
    return a;
}

#ifndef AEGON_DSP_SKEL_HOST_EMU
static inline uint16_t f32_to_f16_bits(float x) {
    return emu_f32_to_f16_bits(x);
}

static inline HVX_Vector hvx_splat_f32(float f) {
    int32_t bits;
    memcpy(&bits, &f, 4);
    return Q6_V_vsplat_R(bits);
}

static inline HVX_Vector hvx_load_unaligned(const void *ptr) {
    HVX_Vector v;
    memcpy(v.b, ptr, 128);
    return v;
}

static inline void hvx_store_unaligned(void *ptr, HVX_Vector v) {
    memcpy(ptr, v.b, 128);
}

static inline HVX_Vector hvx_deal_add_w(HVX_Vector hi, HVX_Vector lo) {
    HVX_VectorPair p = Q6_W_vdeal_VVR(hi, lo, -4);
    return Q6_Vw_vadd_VwVw(Q6_V_lo_W(p), Q6_V_hi_W(p));
}

#define AEGON_Q3_FOLD64_DEFINED
static inline HVX_Vector hvx_q3_fold64(
    HVX_Vector acc, HVX_Vector dots_lo, HVX_Vector dots_hi,
    HVX_Vector w_sc_hf, HVX_Vector x_sc_hf
) {
    HVX_VectorPair eo = Q6_W_vdeal_VVR(dots_hi, dots_lo, -4);
    HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(w_sc_hf, x_sc_hf);
    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc))));
    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(eo)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc))));
    return acc;
}

static inline HVX_Vector hvx_make_tail_mask_q3(uint32_t rem) {
    HVX_Vector v_all1 = Q6_V_vsplat_R(-1);
    HVX_Vector v_zero = Q6_V_vzero();
    if (rem == 1u) return Q6_V_valign_VVR(v_zero, v_all1, 96);
    if (rem == 2u) return Q6_V_valign_VVR(v_zero, v_all1, 64);
    if (rem == 3u) return Q6_V_valign_VVR(v_zero, v_all1, 32);
    return v_all1;
}

#define AEGON_HVX_LOAD_SC_MOD32_DEFINED
static inline HVX_Vector hvx_load_sc_mod32(const uint8_t *sc_base, size_t byte_off) {
    const HVX_Vector *sv = (const HVX_Vector *)(sc_base + (byte_off & ~(size_t)127u));
    uint32_t rem = (uint32_t)(byte_off & 127u);
    if (rem == 0u) return sv[0];
    if (rem == 32u) return Q6_V_valign_VVR(sv[1], sv[0], 32);
    if (rem == 64u) return Q6_V_valign_VVR(sv[1], sv[0], 64);
    return Q6_V_valign_VVR(sv[1], sv[0], 96);
}

static inline float hvx_reduce_qf32_scalar(HVX_Vector acc) {
    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vror_VR(acc, 64));
    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vror_VR(acc, 32));
    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vror_VR(acc, 16));
    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vror_VR(acc, 8));
    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vror_VR(acc, 4));
    HVX_Vector sf = Q6_Vsf_equals_Vqf32(acc);
    union { int32_t i; float f; } u;
    u.i = Q6_R_vextract_VR(sf, 0);
    return u.f;
}

static inline void hvx_reduce2_qf32_store(HVX_Vector a0, HVX_Vector a1, float *out0, float *out1) {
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

static inline void hvx_reduce4_qf32_store(
    HVX_Vector a0, HVX_Vector a1, HVX_Vector a2, HVX_Vector a3,
    float *out, uint32_t rows, uint32_t t0, uint32_t r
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
    out[(size_t)(t0 + 0u) * rows + r] = o0.f;
    out[(size_t)(t0 + 1u) * rows + r] = o1.f;
    out[(size_t)(t0 + 2u) * rows + r] = o2.f;
    out[(size_t)(t0 + 3u) * rows + r] = o3.f;
}

static inline void hvx_reduce4_qf32_store_rem(
    HVX_Vector a0, HVX_Vector a1, HVX_Vector a2, HVX_Vector a3,
    float *out, uint32_t rows, uint32_t t0, uint32_t r, uint32_t rem_t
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
    out[(size_t)(t0 + 0u) * rows + r] = o0.f;
    if (rem_t >= 2u) out[(size_t)(t0 + 1u) * rows + r] = o1.f;
    if (rem_t >= 3u) out[(size_t)(t0 + 2u) * rows + r] = o2.f;
    if (rem_t >= 4u) out[(size_t)(t0 + 3u) * rows + r] = o3.f;
}

static inline HVX_Vector hvx_q2_dot16(
    HVX_Vector p,
    HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
    HVX_Vector v_03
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

static inline HVX_Vector hvx_rcpf_fast(HVX_Vector d) {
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

static inline HVX_Vector hvx_expf_fast_qf32(HVX_Vector x) {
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

static inline HVX_Vector hvx_expf_fast(HVX_Vector x) {
    return Q6_Vsf_equals_Vqf32(hvx_expf_fast_qf32(x));
}

static inline HVX_Vector hvx_sigmoid_fast(HVX_Vector x) {
    HVX_Vector xc = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmin_VsfVsf(x, hvx_splat_f32(18.0f)), hvx_splat_f32(-18.0f));
    HVX_Vector neg_x = Q6_V_vxor_VV(xc, Q6_V_vsplat_R((int32_t)0x80000000u));
    HVX_Vector denom = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(hvx_splat_f32(1.0f), hvx_expf_fast(neg_x)));
    return hvx_rcpf_fast(denom);
}

static inline HVX_Vector hvx_silu_fast(HVX_Vector x) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, hvx_sigmoid_fast(x)));
}

static inline HVX_Vector hvx_gelu_tanh(HVX_Vector x) {
    HVX_Vector xc = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmin_VsfVsf(x, hvx_splat_f32(10.0f)), hvx_splat_f32(-10.0f));
    HVX_Vector x2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xc, xc));
    HVX_Vector x3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2, xc));
    HVX_Vector inner = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(x3, hvx_splat_f32(0.044715f)), xc));
    HVX_Vector two_u = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(inner, hvx_splat_f32(1.5957691216057308f)));
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, hvx_sigmoid_fast(two_u)));
}

static inline HVX_Vector aegon_vsf_from_vw(HVX_Vector w) { return Q6_Vsf_equals_Vw(w); }
static inline HVX_Vector aegon_vsf_from_vw_s22(HVX_Vector w) { return Q6_Vsf_equals_Vw(w); }
static inline HVX_Vector aegon_vw_from_vsf(HVX_Vector f) { return Q6_Vw_equals_Vsf(f); }
static inline HVX_Vector aegon_vhf_from_vh_s10(HVX_Vector h) { return Q6_Vhf_equals_Vh(h); }
#endif

#endif
