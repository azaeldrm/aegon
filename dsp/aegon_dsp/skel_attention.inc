// GQA attention over FP16 and Q8 K/V.
// Part of aegon_dsp_skel.c, included there in order.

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
