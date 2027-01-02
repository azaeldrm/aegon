// HMX provenance:
//   No new HMX instruction sequences or tile layouts are added in this file.
//   It only dispatches existing helpers from `dsp/aegon_dsp/hmx_f16.inc`
//   (`hmx_can_handle`, `hmx_mat_eligible`, `hmx_f32_eligible`,
//   `hmx_prepare_act_f32`, `hmx_invalidate_act_cache`,
//   `dispatch_hmx_mat_gemm_b`, and `dispatch_hmx_f32_gemm_b`) and
//   `dsp/aegon_dsp/hmx_attn.inc` (`hmx_attn_can_handle` and
//   `hmx_attn_q8_gqa`), which cite Qualcomm Hexagon HMX Programmer's
//   Reference Manual 80-N2040-62 Rev AA, upstream LLVM a3d24e4a (Apache-2.0),
//   google/XNNPACK (BSD-3), qualcomm/hexagon-mlir (BSD-3), qualcomm/fastrpc
//   cee3789f (BSD-3), and oxstack/oxe fd0f0088 (MIT).

#define Q4P_L2S_TAIL_DEQ_OFF   (  0u * 1024u)
#define Q4P_L2S_TAIL_DEQ_BYTES (128u * 1024u)
#define Q4P_L2S_SCORES_OFF     (164u * 1024u)
#define Q4P_L2S_ALPHA_OFF      (420u * 1024u)
#define Q4P_L2S_BETA_OFF       (452u * 1024u)
#define Q4P_L2S_ATTN_INJ_OFF   (484u * 1024u)
#define Q4P_L2S_SH_SCALE_OFF   (488u * 1024u)
#define Q4P_L2S_GQA_K_OFF      (  0u * 1024u)
#define Q4P_L2S_GQA_V_OFF      (492u * 1024u)
#define Q4P_L2S_GQA_KV_MAX_B   (256u * 1024u)

_Static_assert(Q4P_L2S_TAIL_DEQ_OFF + Q4P_L2S_TAIL_DEQ_BYTES <= Q4P_L2S_SCORES_OFF, "Q4P g_l2_scratch overlap: tail_deq -> scores");
_Static_assert(Q4P_L2S_SCORES_OFF + (size_t)MAX_WORKERS * 16384u * sizeof(float) <= Q4P_L2S_ALPHA_OFF, "Q4P g_l2_scratch overlap: scores -> alpha");
_Static_assert(Q4P_L2S_ALPHA_OFF + (size_t)Q4P_TRUNK_MAX_SUB_B * 64u * sizeof(float) <= Q4P_L2S_BETA_OFF, "Q4P g_l2_scratch overlap: alpha -> beta");
_Static_assert(Q4P_L2S_BETA_OFF + (size_t)Q4P_TRUNK_MAX_SUB_B * 64u * sizeof(float) <= Q4P_L2S_ATTN_INJ_OFF, "Q4P g_l2_scratch overlap: beta -> attn_inj");
_Static_assert(Q4P_L2S_ATTN_INJ_OFF + (size_t)Q4P_TRUNK_MAX_SUB_B * 4u * sizeof(float) <= Q4P_L2S_SH_SCALE_OFF, "Q4P g_l2_scratch overlap: attn_inj -> sh_scale");
_Static_assert(Q4P_L2S_SH_SCALE_OFF + (size_t)Q4P_TRUNK_MAX_SUB_B * sizeof(float) <= Q4P_L2S_GQA_V_OFF, "Q4P g_l2_scratch overlap: sh_scale -> gqa_v");
_Static_assert(Q4P_L2S_GQA_K_OFF + Q4P_L2S_GQA_KV_MAX_B <= Q4P_L2S_ATTN_INJ_OFF, "Q4P g_l2_scratch overlap: gqa_k -> attn_inj");
_Static_assert(Q4P_L2S_GQA_V_OFF + Q4P_L2S_GQA_KV_MAX_B <= sizeof(g_l2_scratch), "Q4P g_l2_scratch overflow: gqa_v");
_Static_assert(((Q4P_L2S_TAIL_DEQ_OFF | Q4P_L2S_SCORES_OFF | Q4P_L2S_ALPHA_OFF | Q4P_L2S_BETA_OFF | Q4P_L2S_ATTN_INJ_OFF | Q4P_L2S_SH_SCALE_OFF | Q4P_L2S_GQA_K_OFF | Q4P_L2S_GQA_V_OFF) & 127u) == 0u, "Q4P g_l2_scratch offsets must be 128B aligned");

__attribute__((noinline))
static void run_q4_f32_tail_gemm_b_slice(uint32_t tid) {
    static const float k_q4_f32[16] = {
        -8.0f, -7.0f, -6.0f, -5.0f, -4.0f, -3.0f, -2.0f, -1.0f,
         0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f
    };
    const uint8_t *qs_all = g_ctx.q4_f32_tail_job.qs_all;
    const uint16_t *sc_all = g_ctx.q4_f32_tail_job.sc_all;
    const float *x_all = g_ctx.q4_f32_tail_job.x_all;
    float *deq_rows = g_ctx.q4_f32_tail_job.deq_rows;
    float *out = g_ctx.q4_f32_tail_job.out;
    uint32_t rows = g_ctx.q4_f32_tail_job.rows;
    uint32_t cols = g_ctx.q4_f32_tail_job.cols;
    uint32_t batch = g_ctx.q4_f32_tail_job.batch;
    uint32_t nt = g_ctx.n_threads;

    if (g_ctx.q4_f32_tail_job.phase == 0u) {
        uint32_t ng = cols >> 5;
        uint32_t q_stride = cols >> 1;
        if (rows >= nt) {
            for (uint32_t r = tid; r < rows; r += nt) {
                const uint8_t *qr = qs_all + (size_t)r * q_stride;
                const uint16_t *sr = sc_all + (size_t)r * ng;
                float *dst = deq_rows + (size_t)r * cols;
                l2fetch_1d(qr, q_stride);
                l2fetch_1d(sr, ng * 2u);
                for (uint32_t g = 0u; g < ng; g++) {
                    float sc = f16_bits_to_f32(sr[g]);
                    const uint8_t *qblk = qr + ((size_t)g << 4);
                    float *dg = dst + ((size_t)g << 5);
                    for (uint32_t i = 0u; i < 16u; i++) {
                        uint8_t byte = qblk[i];
                        dg[i]       = k_q4_f32[byte & 0x0fu] * sc;
                        dg[16u + i] = k_q4_f32[byte >> 4] * sc;
                    }
                }
            }
        } else {
            uint32_t total_g = rows * ng;
            for (uint32_t idx = tid; idx < total_g; idx += nt) {
                uint32_t r = idx / ng;
                uint32_t g = idx - r * ng;
                const uint8_t *qblk = qs_all + (size_t)r * q_stride + ((size_t)g << 4);
                float sc = f16_bits_to_f32(sc_all[(size_t)r * ng + g]);
                float *dg = deq_rows + (size_t)r * cols + ((size_t)g << 5);
                for (uint32_t i = 0u; i < 16u; i++) {
                    uint8_t byte = qblk[i];
                    dg[i]       = k_q4_f32[byte & 0x0fu] * sc;
                    dg[16u + i] = k_q4_f32[byte >> 4] * sc;
                }
            }
        }
        return;
    }

    uint32_t chunk = (batch + nt - 1u) / nt;
    uint32_t t0 = tid * chunk;
    uint32_t t1 = t0 + chunk;
    if (t0 >= batch) return;
    if (t1 > batch) t1 = batch;

    uint32_t nv = cols >> 5;
    uint32_t aligned = ((cols & 31u) == 0u)
        && ((((uintptr_t)x_all | (uintptr_t)deq_rows) & 127u) == 0u);
    uint32_t fetch_b = cols * 4u;

    if (rows == 4u && aligned) {
        const HVX_Vector *w0 = (const HVX_Vector *)(deq_rows + (size_t)0u * cols);
        const HVX_Vector *w1 = (const HVX_Vector *)(deq_rows + (size_t)1u * cols);
        const HVX_Vector *w2 = (const HVX_Vector *)(deq_rows + (size_t)2u * cols);
        const HVX_Vector *w3 = (const HVX_Vector *)(deq_rows + (size_t)3u * cols);
        l2fetch_1d(x_all + (size_t)t0 * cols, fetch_b);
        for (uint32_t t = t0; t < t1; t++) {
            const HVX_Vector *xv = (const HVX_Vector *)(x_all + (size_t)t * cols);
            if (t + 1u < t1) {
                l2fetch_1d(x_all + (size_t)(t + 1u) * cols, fetch_b);
            }
            HVX_Vector a0 = Q6_V_vzero();
            HVX_Vector a1 = Q6_V_vzero();
            HVX_Vector a2 = Q6_V_vzero();
            HVX_Vector a3 = Q6_V_vzero();
            for (uint32_t v = 0u; v < nv; v++) {
                HVX_Vector x = xv[v];
                a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(x, w0[v]));
                a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(x, w1[v]));
                a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_VsfVsf(x, w2[v]));
                a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_VsfVsf(x, w3[v]));
            }
            float *ot = out + (size_t)t * 4u;
            ot[0] = hvx_reduce_qf32_scalar(a0);
            ot[1] = hvx_reduce_qf32_scalar(a1);
            ot[2] = hvx_reduce_qf32_scalar(a2);
            ot[3] = hvx_reduce_qf32_scalar(a3);
        }
        return;
    }

    for (uint32_t t = t0; t < t1; t++) {
        const float *xt = x_all + (size_t)t * cols;
        float *ot = out + (size_t)t * rows;
        for (uint32_t r = 0u; r < rows; r++) {
            const float *wr = deq_rows + (size_t)r * cols;
            float sum = 0.0f;
            if (nv > 0u) {
                HVX_Vector acc = Q6_V_vzero();
                if (aligned) {
                    const HVX_Vector *xv = (const HVX_Vector *)xt;
                    const HVX_Vector *wv = (const HVX_Vector *)wr;
                    for (uint32_t v = 0u; v < nv; v++) {
                        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(xv[v], wv[v]));
                    }
                } else {
                    for (uint32_t v = 0u; v < nv; v++) {
                        acc = Q6_Vqf32_vadd_Vqf32Vqf32(
                            acc,
                            Q6_Vqf32_vmpy_VsfVsf(
                                hvx_load_unaligned(xt + (v << 5)),
                                hvx_load_unaligned(wr + (v << 5))
                            )
                        );
                    }
                }
                sum = hvx_reduce_qf32_scalar(acc);
            }
            for (uint32_t i = nv << 5; i < cols; i++) {
                sum += xt[i] * wr[i];
            }
            ot[r] = sum;
        }
    }
}

static inline void q4p_dispatch_q4_f32_tail_gemm_b(
    const uint8_t *qs_all, const uint16_t *sc_all, const float *x_all,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out
) {
    g_ctx.job_kind = JOB_KIND_Q4_F32_TAIL_GEMM_B;
    g_ctx.q4_f32_tail_job.qs_all = qs_all;
    g_ctx.q4_f32_tail_job.sc_all = sc_all;
    g_ctx.q4_f32_tail_job.x_all = x_all;
    g_ctx.q4_f32_tail_job.deq_rows = (float *)(g_l2_scratch + Q4P_L2S_TAIL_DEQ_OFF);
    g_ctx.q4_f32_tail_job.out = out;
    g_ctx.q4_f32_tail_job.rows = rows;
    g_ctx.q4_f32_tail_job.cols = cols;
    g_ctx.q4_f32_tail_job.batch = batch;
    g_ctx.q4_f32_tail_job.phase = 0u;
    dispatch_current_job();
    g_ctx.q4_f32_tail_job.phase = 1u;
    dispatch_current_job();
}

__attribute__((noinline))
static void run_q4p_hc_norm_b_slice(uint32_t tid) {
    const float *h_b = g_ctx.q4p_hc_norm_job.h_streams_b;
    const float *nw = g_ctx.q4p_hc_norm_job.nw;
    float *out_b = g_ctx.q4p_hc_norm_job.out_b;
    uint32_t batch = g_ctx.q4p_hc_norm_job.batch;
    uint32_t hs = g_ctx.q4p_hc_norm_job.hs;
    uint32_t hc = g_ctx.q4p_hc_norm_job.hc;
    float eps = g_ctx.q4p_hc_norm_job.eps;
    uint32_t nt = g_ctx.n_threads;
    uint32_t hc_hs = hc * hs;

    if (batch >= nt) {
        uint32_t chunk = (batch + nt - 1u) / nt;
        uint32_t t0 = tid * chunk;
        uint32_t t1 = t0 + chunk;
        if (t0 >= batch) return;
        if (t1 > batch) t1 = batch;
        uint32_t tok_b = hc_hs * 4u;
        l2fetch_1d(h_b + (size_t)t0 * hc_hs, tok_b);
        for (uint32_t t = t0; t < t1; t++) {
            const float *ht = h_b + (size_t)t * hc_hs;
            float *ot = out_b + (size_t)t * hc_hs;
            if (t + 1u < t1) {
                l2fetch_1d(ht + hc_hs, tok_b);
            }
            for (uint32_t s = 0u; s < hc; s++) {
                dsp_rmsnorm(ht + (size_t)s * hs, nw + (size_t)s * hs, hs, eps, ot + (size_t)s * hs);
            }
        }
        return;
    }

    uint32_t total = batch * hc;
    for (uint32_t idx = tid; idx < total; idx += nt) {
        uint32_t t = idx / hc;
        uint32_t s = idx - t * hc;
        size_t off = ((size_t)t * hc + s) * hs;
        dsp_rmsnorm(h_b + off, nw + (size_t)s * hs, hs, eps, out_b + off);
    }
}

static inline void q4p_dispatch_hc_norm_b(
    const float *h_streams_b, const float *nw, float *out_b,
    uint32_t batch, uint32_t hs, uint32_t hc, float eps
) {
    g_ctx.job_kind = JOB_KIND_Q4P_HC_NORM_B;
    g_ctx.q4p_hc_norm_job.h_streams_b = h_streams_b;
    g_ctx.q4p_hc_norm_job.nw = nw;
    g_ctx.q4p_hc_norm_job.out_b = out_b;
    g_ctx.q4p_hc_norm_job.batch = batch;
    g_ctx.q4p_hc_norm_job.hs = hs;
    g_ctx.q4p_hc_norm_job.hc = hc;
    g_ctx.q4p_hc_norm_job.eps = eps;
    dispatch_current_job();
}

__attribute__((noinline))
static void run_q4p_trunk_elem_b_slice(uint32_t tid) {
    uint32_t mode = g_ctx.q4p_elem_job.mode;
    const float *src0 = g_ctx.q4p_elem_job.src0;
    const float *src1 = g_ctx.q4p_elem_job.src1;
    float *dst0 = g_ctx.q4p_elem_job.dst0;
    float *dst1 = g_ctx.q4p_elem_job.dst1;
    void *aux_ptr = g_ctx.q4p_elem_job.aux_ptr;
    uint32_t batch = g_ctx.q4p_elem_job.batch;
    uint32_t dim0 = g_ctx.q4p_elem_job.dim0;
    uint32_t dim1 = g_ctx.q4p_elem_job.dim1;
    uint32_t stride0 = g_ctx.q4p_elem_job.stride0;
    uint32_t flag0 = g_ctx.q4p_elem_job.flag0;
    float f0 = g_ctx.q4p_elem_job.f0;
    float f1 = g_ctx.q4p_elem_job.f1;
    uint32_t nt = g_ctx.n_threads;

    if (mode == Q4P_ELEM_HC_ACT_DOWN) {
        uint32_t lr = dim0;
        uint32_t hc = dim1;
        uint32_t chunk = (batch + nt - 1u) / nt;
        uint32_t t0 = tid * chunk;
        uint32_t t1 = t0 + chunk;
        if (t0 >= batch) return;
        if (t1 > batch) t1 = batch;
        for (uint32_t t = t0; t < t1; t++) {
            const float *dt = src0 + (size_t)t * stride0;
            const float *tt = src1 ? (src1 + (size_t)t * hc) : (dt + lr);
            float *da = dst0 + (size_t)t * lr;
            float *inj = dst1 + (size_t)t * hc;
            for (uint32_t i = 0u; i < lr; i++) {
                da[i] = dsp_silu_fast(dt[i] * f0);
            }
            for (uint32_t s = 0u; s < hc; s++) {
                inj[s] = 2.0f * dsp_sigmoid_fast(tt[s] * f0);
            }
        }
        return;
    }

    if (mode == Q4P_ELEM_INJECT) {
        uint32_t hs = dim0;
        uint32_t hc = dim1;
        uint32_t hs_v = hs >> 5;
        uint32_t chunk = (batch + nt - 1u) / nt;
        uint32_t t0 = tid * chunk;
        uint32_t t1 = t0 + chunk;
        if (t0 >= batch) return;
        if (t1 > batch) t1 = batch;
        uint32_t aligned = ((hs & 31u) == 0u)
            && ((((uintptr_t)src0 | (uintptr_t)dst0) & 127u) == 0u);
        if (hc == 4u && aligned) {
            uint32_t sub_b = hs * 4u;
            uint32_t h_b = 4u * sub_b;
            l2fetch_1d(src0 + (size_t)t0 * hs, sub_b);
            l2fetch_1d(dst0 + (size_t)t0 * 4u * hs, h_b);
            for (uint32_t t = t0; t < t1; t++) {
                const HVX_Vector *sub_v = (const HVX_Vector *)(src0 + (size_t)t * hs);
                const float *inj_t = src1 + (size_t)t * 4u;
                HVX_Vector w0 = hvx_splat_f32(inj_t[0]);
                HVX_Vector w1 = hvx_splat_f32(inj_t[1]);
                HVX_Vector w2 = hvx_splat_f32(inj_t[2]);
                HVX_Vector w3 = hvx_splat_f32(inj_t[3]);
                float *ht = dst0 + (size_t)t * 4u * hs;
                HVX_Vector *hv0 = (HVX_Vector *)(ht + (size_t)0u * hs);
                HVX_Vector *hv1 = (HVX_Vector *)(ht + (size_t)1u * hs);
                HVX_Vector *hv2 = (HVX_Vector *)(ht + (size_t)2u * hs);
                HVX_Vector *hv3 = (HVX_Vector *)(ht + (size_t)3u * hs);
                if (t + 1u < t1) {
                    l2fetch_1d(src0 + (size_t)(t + 1u) * hs, sub_b);
                    l2fetch_1d(ht + 4u * hs, h_b);
                }
                for (uint32_t v = 0u; v < hs_v; v++) {
                    HVX_Vector sv = sub_v[v];
                    hv0[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sv, w0), hv0[v]));
                    hv1[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sv, w1), hv1[v]));
                    hv2[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sv, w2), hv2[v]));
                    hv3[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sv, w3), hv3[v]));
                }
            }
            return;
        }
        for (uint32_t t = t0; t < t1; t++) {
            const HVX_Vector *sub_v = (const HVX_Vector *)(src0 + (size_t)t * hs);
            const float *inj_t = src1 + (size_t)t * hc;
            for (uint32_t s = 0u; s < hc; s++) {
                HVX_Vector vw = hvx_splat_f32(inj_t[s]);
                HVX_Vector *hv = (HVX_Vector *)(dst0 + ((size_t)t * hc + s) * hs);
                for (uint32_t v = 0u; v < hs_v; v++) {
                    hv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sub_v[v], vw), hv[v]));
                }
            }
        }
        return;
    }

    if (mode == Q4P_ELEM_TOPK) {
        qwen4_route_out_t *ro_b = (qwen4_route_out_t *)aux_ptr;
        for (uint32_t t = tid; t < batch; t += nt) {
            q4_route_select(dst0 + (size_t)t * dim0, src1, dim0, dim1, flag0, f0, f1, &ro_b[t]);
        }
        return;
    }

    if (mode == Q4P_ELEM_SHEXP_GATE_DOT) {
        uint32_t hs = dim0;
        uint32_t hs_v = hs >> 5;
        uint32_t sh_al = (((uintptr_t)src1) & 127u) == 0u;
        for (uint32_t t = tid; t < batch; t += nt) {
            const HVX_Vector *mv = (const HVX_Vector *)(src0 + (size_t)t * hs);
            HVX_Vector acc = Q6_V_vzero();
            if (sh_al) {
                const HVX_Vector *sv = (const HVX_Vector *)src1;
                for (uint32_t v = 0u; v < hs_v; v++) {
                    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(mv[v], sv[v]));
                }
            } else {
                for (uint32_t v = 0u; v < hs_v; v++) {
                    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(mv[v], hvx_load_unaligned(src1 + (v << 5))));
                }
            }
            dst0[t] = dsp_sigmoid_fast(hvx_reduce_qf32_scalar(acc));
        }
        return;
    }

    if (mode == Q4P_ELEM_SHEXP_SILU_MUL) {
        uint32_t n = dim0;
        uint32_t nv = n >> 5;
        uint32_t chunk = (nv + nt - 1u) / nt;
        uint32_t v0 = tid * chunk;
        uint32_t v1 = v0 + chunk;
        if (v1 > nv) v1 = nv;
        HVX_Vector *dv = (HVX_Vector *)dst0;
        const HVX_Vector *uv = (const HVX_Vector *)src1;
        for (uint32_t v = v0; v < v1; v++) {
            dv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_silu_fast(dv[v]), uv[v]));
        }
        if (tid == 0u) {
            for (uint32_t i = nv << 5; i < n; i++) {
                dst0[i] = dsp_silu_fast(dst0[i]) * src1[i];
            }
        }
        return;
    }

    if (mode == Q4P_ELEM_SHEXP_SCALE) {
        uint32_t hs = dim0;
        uint32_t hs_v = hs >> 5;
        for (uint32_t t = tid; t < batch; t += nt) {
            HVX_Vector vsc = hvx_splat_f32(src1[t]);
            HVX_Vector *dv = (HVX_Vector *)(dst0 + (size_t)t * hs);
            for (uint32_t v = 0u; v < hs_v; v++) {
                dv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(dv[v], vsc));
            }
        }
        return;
    }

    if (mode == Q4P_ELEM_ATTN_SIGMOID_GATE) {
        uint32_t n = dim0;
        uint32_t nv = n >> 5;
        uint32_t chunk = (nv + nt - 1u) / nt;
        uint32_t v0 = tid * chunk;
        uint32_t v1 = v0 + chunk;
        if (v1 > nv) v1 = nv;
        HVX_Vector *dv = (HVX_Vector *)dst0;
        const HVX_Vector *zv = (const HVX_Vector *)src1;
        for (uint32_t v = v0; v < v1; v++) {
            dv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(dv[v], hvx_sigmoid_fast(zv[v])));
        }
        if (tid == 0u) {
            for (uint32_t i = nv << 5; i < n; i++) {
                dst0[i] *= dsp_sigmoid_fast(src1[i]);
            }
        }
        return;
    }
}

static inline void q4p_dispatch_elem_b(
    uint32_t mode, const float *src0, const float *src1,
    float *dst0, float *dst1, void *aux_ptr,
    uint32_t batch, uint32_t dim0, uint32_t dim1, uint32_t stride0,
    uint32_t flag0, float f0, float f1
) {
    g_ctx.job_kind = JOB_KIND_Q4P_TRUNK_ELEM_B;
    g_ctx.q4p_elem_job.mode = mode;
    g_ctx.q4p_elem_job.src0 = src0;
    g_ctx.q4p_elem_job.src1 = src1;
    g_ctx.q4p_elem_job.dst0 = dst0;
    g_ctx.q4p_elem_job.dst1 = dst1;
    g_ctx.q4p_elem_job.aux_ptr = aux_ptr;
    g_ctx.q4p_elem_job.batch = batch;
    g_ctx.q4p_elem_job.dim0 = dim0;
    g_ctx.q4p_elem_job.dim1 = dim1;
    g_ctx.q4p_elem_job.stride0 = stride0;
    g_ctx.q4p_elem_job.flag0 = flag0;
    g_ctx.q4p_elem_job.f0 = f0;
    g_ctx.q4p_elem_job.f1 = f1;
    dispatch_current_job();
}

static void q4p_hvx_mat_gemm_b_chunked(
    uint32_t dt, uint32_t st, uint32_t had,
    const uint8_t *qs, const uint8_t *hi, const uint16_t *sc,
    const float *x_f32, uint32_t rows, uint32_t cols, uint32_t batch, float *out
) {
    uint32_t qm = qmask_for_mat(dt, st);
    for (uint32_t t0 = 0u; t0 < batch; t0 += MAX_PREFILL_B) {
        uint32_t tb = batch - t0;
        if (tb > MAX_PREFILL_B) tb = MAX_PREFILL_B;
        dispatch_quant_xb_ex(x_f32 + (size_t)t0 * cols, tb, cols, qm, had);
        dispatch_mat_gemm_b_ex(dt, st, qs, hi, sc, rows, cols, tb, out + (size_t)t0 * rows);
    }
}

static void q4p_hvx_glu_gemm_b_chunked(
    const float *gate_b, const float *up_b, uint32_t batch, uint32_t cols,
    uint32_t is_silu, uint32_t dt, uint32_t had, uint32_t st,
    const uint8_t *qs, const uint8_t *hi, const uint16_t *sc,
    uint32_t rows, float *out
) {
    for (uint32_t t0 = 0u; t0 < batch; t0 += MAX_PREFILL_B) {
        uint32_t tb = batch - t0;
        if (tb > MAX_PREFILL_B) tb = MAX_PREFILL_B;
        dispatch_glu_quant_xb_ex_st(
            gate_b + (size_t)t0 * cols,
            up_b + (size_t)t0 * cols,
            tb, cols, is_silu, dt, had, st
        );
        dispatch_mat_gemm_b_ex(dt, st, qs, hi, sc, rows, cols, tb, out + (size_t)t0 * rows);
    }
}

static inline void q4p_dispatch_quant_xb(const float *x_all, uint32_t batch, uint32_t cols) {
    g_ctx.job_kind = JOB_KIND_QUANT_B;
    g_ctx.quant_job.src0 = x_all;
    g_ctx.quant_job.src1 = NULL;
    g_ctx.quant_job.cols = cols;
    g_ctx.quant_job.batch = batch;
    g_ctx.quant_job.had_log2 = 0u;
    g_ctx.quant_job.qmask = QMASK_Q4;
    dispatch_current_job();
}

static inline void q4p_dispatch_swiglu_quant_xb(
    const float *gate_all, const float *up_all, uint32_t batch, uint32_t cols
) {
    g_ctx.job_kind = JOB_KIND_SWIGLU_QB;
    g_ctx.quant_job.src0 = gate_all;
    g_ctx.quant_job.src1 = up_all;
    g_ctx.quant_job.cols = cols;
    g_ctx.quant_job.batch = batch;
    g_ctx.quant_job.had_log2 = 0u;
    g_ctx.quant_job.qmask = QMASK_Q4;
    dispatch_current_job();
}

static inline void q4p_dispatch_q4_gemm_b(
    const uint8_t *qs_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out
) {
    uint32_t mode = (udma_runtime_ready()
        && udma_gemv_big_enough(rows, cols)
        && batch <= UDMA_MAX_GEMM_B
        && cols >= 256u
        && (cols & 255u) == 0u) ? g_udma_default_mode : 0u;
    g_ctx.job_kind = (mode != 0u) ? JOB_KIND_Q4_GEMM_B_UDMA : JOB_KIND_Q4_GEMM_B;
    g_ctx.gemm_b_job.qs_all = qs_all;
    g_ctx.gemm_b_job.sc_all = sc_all;
    g_ctx.gemm_b_job.rows = rows;
    g_ctx.gemm_b_job.cols = cols;
    g_ctx.gemm_b_job.batch = batch;
    g_ctx.gemm_b_job.out = out;
    g_ctx.gemm_b_job.udma_mode = mode;
    g_ctx.gemm_b_job.udma_tile_cap = UDMA_DEFAULT_TILE_CAP;
    g_ctx.gemm_b_job.top2_mode = 0u;
    g_ctx.gemm_b_job.udma_status = 0u;
    g_ctx.gemm_b_job.udma_flags = 0u;
    dispatch_current_job();
}

static int op_run_qwen4_moe_hits(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 1 || n_out < 1) return -1;
    const qwen4_moe_step_desc_t *D = (const qwen4_moe_step_desc_t *)pra[0].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in].buf.pv;

    uint32_t top_k = D->top_k;
    if (!qwen4_moe_step_desc_ok(D)) return -2;

    int locked = 0;
    locked = hvx_enter();
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();

    if (top_k > 0u) {
        int rc = q4_dispatch_single_token_experts(D);
        if (rc != 0) { hvx_leave(locked); return rc; }
    }

    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    hvx_leave(locked);

    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = top_k;
    stats[3] = 0;
    return 0;
}

static int op_run_qwen4_moe_finish(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 2 || n_out < 3) return -1;
    const qwen4_moe_step_desc_t *D = (const qwen4_moe_step_desc_t *)pra[0].buf.pv;
    const float *aux = (const float *)pra[1].buf.pv;
    qwen4_route_out_t *ro = (qwen4_route_out_t *)pra[n_in].buf.pv;
    float *h_out = (float *)pra[n_in + 1].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 2].buf.pv;

    uint32_t top_k = D->top_k;
    uint32_t hs = D->hs;
    uint32_t hc = D->hc;
    if (!qwen4_moe_step_desc_ok(D)) return -2;

    int locked = 0;
    locked = hvx_enter();
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();

    uint32_t total_top_k = D->total_top_k ? D->total_top_k : top_k;
    if (top_k > 0u) {
        int rc = q4_dispatch_single_token_experts(D);
        if (rc != 0) { hvx_leave(locked); return rc; }
    }

    hvx_qwen4_moe_reduce_and_inject(
        g_q4_shexp_out, g_q4_exp_out[0], g_q4_exp_w, total_top_k,
        g_q4_ffn_inj, g_q4_h_streams, hs, hc
    );
    if (g_q4_cur_std_res) {
        aegon_aux_tap_record_b1(g_q4_cur_layer_idx, g_q4_h_streams, hs);
    }
    if (__builtin_expect(g_q4_dbg_enabled, 0)) {
        q4_dbg_record_f32(g_q4_dbg_layer, g_q4_dbg_tok, 6u, g_q4_h_streams, hc * hs);
        g_q4_dbg_layer++;
    }
    uint64_t t_moe = read_utimer();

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

typedef struct {
    uint32_t op_code;
    uint32_t batch;
    uint32_t flags;
    uint32_t hs;
    uint32_t hc;
    uint32_t inter;
    uint32_t gate_bytes;
    uint32_t up_bytes;
    uint32_t n_groups;
    uint32_t snap_dsp_va;
    uint32_t snap_step_stride;
    uint32_t snap_conv_off;
    uint32_t snap_s_off;
    uint32_t exps_had_log2;
    uint32_t top_k;
    qwen4_layer_desc_t layer;
} qwen4_prefill_desc_t;

_Static_assert(sizeof(qwen4_layer_desc_t) == 312u, "qwen4_layer_desc_t ABI size mismatch");
_Static_assert(sizeof(qwen4_prefill_desc_t) == 372u, "qwen4_prefill_desc_t ABI size mismatch");
_Static_assert(__builtin_offsetof(qwen4_prefill_desc_t, layer) == 60u, "qwen4_prefill_desc_t layer offset mismatch");

#define Q4P_FLAG_EXP_Q4_STRIPE    (1u << 6)
#define Q4P_FLAG_EXP_Q3_STRIPE    (1u << 7)
#define Q4P_FLAG_EXP_DN_Q4_STRIPE (1u << 8)
#define Q4P_FLAG_IS_Q3G32         (1u << 9)
#define Q4P_FLAG_MIXED_DTYPE      (1u << 10)
#define Q4P_FLAG_SNAP_REPLAY      (1u << 11)
#define Q4P_FLAG_TRUNK_HMX        (1u << 12)
#define Q4P_FLAG_FITQ             (1u << 13)
#define Q4P_FLAG_FITQ_SHARED_GU   (1u << 14)

static uint32_t g_q4p_fitq_a8_ready = 0u;

static inline int q4p_hmx_try_prep_act(
    uint32_t use_hmx, const float *x_all, uint32_t batch, uint32_t cols
) {
#if AEGON_HMX_ACTIVE
    if (use_hmx && batch >= HMX_PREFILL_MIN_B && hmx_can_handle(32u, cols, batch)) {
        hmx_prepare_act_f32(x_all, batch, cols);
        return 1;
    }
#else
    (void)use_hmx; (void)x_all; (void)batch; (void)cols;
#endif
    return 0;
}

static inline int q4p_hmx_try_mat_gemm_b(
    uint32_t use_hmx, uint32_t dt, uint32_t st, uint32_t had,
    const uint8_t *qs, const uint8_t *hi, const uint16_t *sc,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out
) {
#if AEGON_HMX_ACTIVE
    if (use_hmx && had == 0u && batch >= HMX_PREFILL_MIN_B
        && hmx_mat_eligible(dt, had, rows, cols, batch)) {
#if defined(__hexagon__) && (__HVX_ARCH__ < 75)
        int ok = dispatch_hmx_mat_gemm_b(dt, qs, hi, sc, rows, cols, batch, out, st);
        if (!ok && !hmx_is_ready()) hmx_release_op_lock();
        return ok;
#else
        return dispatch_hmx_mat_gemm_b(dt, qs, hi, sc, rows, cols, batch, out, st);
#endif
    }
#else
    (void)use_hmx; (void)dt; (void)st; (void)had;
    (void)qs; (void)hi; (void)sc; (void)rows; (void)cols; (void)batch; (void)out;
#endif
    return 0;
}

static inline void q4p_silu_mul_f32(float *dst, const float *up, uint32_t n) {
    uint32_t nv = n >> 5;
    HVX_Vector *dv = (HVX_Vector *)dst;
    const HVX_Vector *uv = (const HVX_Vector *)up;
    for (uint32_t v = 0u; v < nv; v++) {
        dv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_silu_fast(dv[v]), uv[v]));
    }
    for (uint32_t i = nv << 5; i < n; i++) {
        dst[i] = dsp_silu_fast(dst[i]) * up[i];
    }
}

typedef struct {
    uint32_t state_dsp_va;
    uint32_t snap_dsp_va;
    uint32_t keep_tokens;
    uint32_t num_layers;
    uint32_t n_kh;
    uint32_t n_vh;
    uint32_t d_k;
    uint32_t inner;
    float    eps;
    uint32_t _pad;
} qwen4_dn_replay_hdr_t;

typedef struct {
    uint32_t slab_dsp_va;
    uint32_t ssm_conv1d_off;
    uint32_t ssm_a_off;
    uint32_t ssm_dt_bias_off;
    uint32_t ssm_norm_off;
    uint32_t state_conv_off;
    uint32_t state_s_off;
    uint32_t snap_conv_off;
    uint32_t snap_s_off;
    uint32_t snap_inputs_off;
} qwen4_dn_replay_entry_t;

_Static_assert(sizeof(qwen4_dn_replay_hdr_t) == 40u, "qwen4_dn_replay_hdr_t ABI size mismatch");
_Static_assert(sizeof(qwen4_dn_replay_entry_t) == 40u, "qwen4_dn_replay_entry_t ABI size mismatch");

static void q4p_hvx_copy_bytes(void * __restrict dst, const void * __restrict src, size_t n_bytes) {
    if ((((uintptr_t)dst | (uintptr_t)src) & 127u) == 0u && (n_bytes & 127u) == 0u) {
        HVX_Vector * __restrict dv = (HVX_Vector *)dst;
        const HVX_Vector * __restrict sv = (const HVX_Vector *)src;
        size_t n_vec = n_bytes >> 7;
        if (n_vec >= 32u) {
            l2fetch_1d(sv, 4096u);
        }
        size_t v = 0u;
        for (; v + 4u <= n_vec; v += 4u) {
            if ((v & 31u) == 0u && v + 32u < n_vec) {
                size_t rem_b = (n_vec - (v + 32u)) << 7;
                l2fetch_1d(sv + v + 32u, rem_b > 4096u ? 4096u : (uint32_t)rem_b);
            }
            dv[v + 0u] = sv[v + 0u];
            dv[v + 1u] = sv[v + 1u];
            dv[v + 2u] = sv[v + 2u];
            dv[v + 3u] = sv[v + 3u];
        }
        for (; v < n_vec; v++) {
            dv[v] = sv[v];
        }
    } else {
        __builtin_memcpy(dst, src, n_bytes);
    }
}

#define Q4P_OFF_H_STREAMS   (   0u * 1024u)
#define Q4P_OFF_MIXED_IN    (1024u * 1024u)
#define Q4P_OFF_SHEXP_OUT   (1280u * 1024u)
#define Q4P_OFF_FFN_INJ     (1536u * 1024u)
#define Q4P_OFF_Q2G_TABLE   (1540u * 1024u)
#define Q4P_OFF_Q3G_TABLE   (1616u * 1024u)
#define Q4P_OFF_SCRATCH     (1700u * 1024u)
#define Q4P_Q2G_TOK_STRIDE  2432u
#define Q4P_Q3G_TOK_STRIDE  2688u
_Static_assert((Q4P_OFF_H_STREAMS & 127u) == 0u && (Q4P_OFF_MIXED_IN & 127u) == 0u && (Q4P_OFF_SHEXP_OUT & 127u) == 0u && (Q4P_OFF_FFN_INJ & 127u) == 0u && (Q4P_OFF_Q2G_TABLE & 127u) == 0u && (Q4P_OFF_Q3G_TABLE & 127u) == 0u && (Q4P_OFF_SCRATCH & 127u) == 0u, "Q4P L2 offsets must be 128B aligned");
_Static_assert(Q4P_OFF_H_STREAMS + Q4_PREFILL_MAX_B * 8192u * sizeof(float) <= Q4P_OFF_MIXED_IN, "Q4P L2 overlap: h_streams -> mixed_in");
_Static_assert(Q4P_OFF_MIXED_IN + Q4_PREFILL_MAX_B * 2048u * sizeof(float) <= Q4P_OFF_SHEXP_OUT, "Q4P L2 overlap: mixed_in -> shexp_out");
_Static_assert(Q4P_OFF_SHEXP_OUT + Q4_PREFILL_MAX_B * 2048u * sizeof(float) <= Q4P_OFF_FFN_INJ, "Q4P L2 overlap: shexp_out -> ffn_inj");
_Static_assert(Q4P_OFF_FFN_INJ + Q4_PREFILL_MAX_B * 4u * sizeof(float) <= Q4P_OFF_Q2G_TABLE, "Q4P L2 overlap: ffn_inj -> q2g_table");
_Static_assert(Q4P_OFF_Q2G_TABLE + Q4_PREFILL_MAX_B * Q4P_Q2G_TOK_STRIDE <= Q4P_OFF_Q3G_TABLE, "Q4P L2 overlap: q2g_table -> q3g_table");
_Static_assert(Q4P_OFF_Q3G_TABLE + Q4_PREFILL_MAX_B * Q4P_Q3G_TOK_STRIDE <= Q4P_OFF_SCRATCH, "Q4P L2 overlap: q3g_table -> scratch");
_Static_assert(Q4P_OFF_SCRATCH < sizeof(g_prefill_l2), "Q4P_OFF_SCRATCH exceeds g_prefill_l2");
_Static_assert(Q4P_Q2G_TOK_STRIDE == Q4P_MOE_Q2G_TOK_STRIDE && Q4P_Q3G_TOK_STRIDE == Q4P_MOE_Q3G_TOK_STRIDE, "Q4P activation table strides must match skel_expert_jobs.inc");
_Static_assert((Q4P_Q2G_TOK_STRIDE & 127u) == 0u && (Q4P_Q3G_TOK_STRIDE & 127u) == 0u, "Q4P activation table strides must be 128B aligned");

static inline size_t q4p_align128(size_t x) {
    return (x + 127u) & ~((size_t)127u);
}

enum {
    Q4PT_HC_NORM = 0,
    Q4PT_HC_DOWN,
    Q4PT_HC_UP,
    Q4PT_HC_MIX,
    Q4PT_QKV,
    Q4PT_BETA,
    Q4PT_CONV,
    Q4PT_DELTANET,
    Q4PT_SSM_OUT,
    Q4PT_ATTN_QKV,
    Q4PT_ATTN_ROPE,
    Q4PT_ATTN,
    Q4PT_ATTN_OUT,
    Q4PT_INJECT,
    Q4PT_ROUTER,
    Q4PT_TOPK,
    Q4PT_SHEXP,
    Q4PT_TRUNK_OTHER,
    Q4PT_MOE_QUANT,
    Q4PT_MOE_EXPERTS,
    Q4PT_MOE_REDUCE,
    Q4PT_MOE_OTHER,
    Q4PT_DSP_TOTAL,
    Q4PT_DSP_LAYERS,
    Q4PT_DSP_TOKENS,
    Q4PT_DSP_CALLS,
    Q4PT_COUNT
};
static uint32_t g_q4p_prof_enabled = 0u;
static uint64_t g_q4p_prof_ticks[Q4PT_COUNT];
static uint64_t g_q4p_prof_last;

static inline void q4p_prof_begin(void) {
    if (__builtin_expect(g_q4p_prof_enabled, 0)) {
        g_q4p_prof_last = read_utimer();
    }
}

static inline void q4p_prof_mark(uint32_t slot) {
    if (__builtin_expect(g_q4p_prof_enabled, 0)) {
        uint64_t now = read_utimer();
        g_q4p_prof_ticks[slot] += now - g_q4p_prof_last;
        g_q4p_prof_last = now;
    }
}

typedef struct {
    float   *h_streams_b;
    float   *mixed_in_b;
    float   *shexp_out_b;
    float   *ffn_inj_b;
    uint8_t *q2g_table;
    uint8_t *q3g_table;
    size_t   scratch_off;
} q4p_layout_t;

static inline void q4p_default_layout(q4p_layout_t *L) {
    L->h_streams_b = (float *)(g_prefill_l2 + Q4P_OFF_H_STREAMS);
    L->mixed_in_b  = (float *)(g_prefill_l2 + Q4P_OFF_MIXED_IN);
    L->shexp_out_b = (float *)(g_prefill_l2 + Q4P_OFF_SHEXP_OUT);
    L->ffn_inj_b   = (float *)(g_prefill_l2 + Q4P_OFF_FFN_INJ);
    L->q2g_table   = g_prefill_l2 + Q4P_OFF_Q2G_TABLE;
    L->q3g_table   = g_prefill_l2 + Q4P_OFF_Q3G_TABLE;
    L->scratch_off = Q4P_OFF_SCRATCH;
}

static inline int q4p_big_layout_ex(
    uint32_t big_b, uint32_t hs, uint32_t hc, uint32_t is_mixed, uint32_t is_fitq, q4p_layout_t *L
) {
    if (big_b == 0u || big_b > Q4P_BIG_MAX_B || hs == 0u || hc == 0u || hc > 4u) return -2;
    size_t off = 0u;
    size_t h_bytes = q4p_align128((size_t)big_b * hc * hs * 4u);
    size_t s_bytes = q4p_align128((size_t)big_b * hs * 4u);
    size_t i_bytes = q4p_align128((size_t)big_b * hc * 4u);
    if (off + h_bytes > sizeof(g_prefill_l2)) return -3;
    L->h_streams_b = (float *)(g_prefill_l2 + off); off += h_bytes;
    if (off + i_bytes > sizeof(g_prefill_l2)) return -3;
    L->ffn_inj_b   = (float *)(g_prefill_l2 + off); off += i_bytes;
    if (off + s_bytes > sizeof(g_prefill_l2)) return -3;
    L->shexp_out_b = (float *)(g_prefill_l2 + off); off += s_bytes;
    if (is_fitq) {
        if (off >= sizeof(g_prefill_l2)) return -3;
        L->mixed_in_b  = (float *)(g_prefill_l2 + off);
        L->q2g_table   = g_prefill_l2 + off;
        L->q3g_table   = g_prefill_l2 + off;
        L->scratch_off = off;
        return 0;
    }
    size_t q2_bytes = q4p_align128((size_t)big_b * Q4P_Q2G_TOK_STRIDE);
    size_t q3_bytes = is_mixed ? q4p_align128((size_t)big_b * Q4P_Q3G_TOK_STRIDE) : 0u;
    if (off + q2_bytes > sizeof(g_prefill_l2)) return -3;
    L->q2g_table   = g_prefill_l2 + off; off += q2_bytes;
    if (is_mixed) {
        if (off + q3_bytes > sizeof(g_prefill_l2)) return -3;
        L->q3g_table = g_prefill_l2 + off; off += q3_bytes;
    } else {
        L->q3g_table = NULL;
    }
    if (off >= sizeof(g_prefill_l2)) return -3;
    L->mixed_in_b  = (float *)(g_prefill_l2 + off);
    L->scratch_off = off;
    return 0;
}

static inline int q4p_big_layout(
    uint32_t big_b, uint32_t hs, uint32_t hc, uint32_t is_mixed, q4p_layout_t *L
) {
    return q4p_big_layout_ex(big_b, hs, hc, is_mixed, 0u, L);
}

static void q4p_quant_q2g_rows(
    const float *mixed_in_b, uint32_t batch, uint32_t hs,
    uint32_t exps_had_log2, uint32_t is_g64, uint32_t is_q3, uint32_t is_mixed,
    uint8_t *q2g_table, uint8_t *q3g_table
) {
    if (is_mixed) {
        for (uint32_t t = 0; t < batch; t++) {
            uint8_t *s64 = q2g_table + (size_t)t * Q4P_Q2G_TOK_STRIDE;
            uint8_t *s32 = q3g_table + (size_t)t * Q4P_Q3G_TOK_STRIDE;
            hvx_quantize_act_mixed_all_had(
                mixed_in_b + (size_t)t * hs, hs, exps_had_log2,
                (HVX_Vector *)(s64 +    0u), (HVX_Vector *)(s64 +  512u),
                (HVX_Vector *)(s64 + 1024u), (HVX_Vector *)(s64 + 1536u),
                (uint16_t *)(s64 + 2048u), (int32_t *)(s64 + 2176u), (int32_t *)(s64 + 2304u),
                (HVX_Vector *)(s32 +    0u), (HVX_Vector *)(s32 +  512u),
                (HVX_Vector *)(s32 + 1024u), (HVX_Vector *)(s32 + 1536u),
                (uint16_t *)(s32 + 2048u), (int32_t *)(s32 + 2176u), (int32_t *)(s32 + 2432u)
            );
        }
    } else if (is_q3) {
        for (uint32_t t = 0; t < batch; t++) {
            uint8_t *slot = q2g_table + (size_t)t * Q4P_Q2G_TOK_STRIDE;
            hvx_quantize_act_g32_dual_had(
                mixed_in_b + (size_t)t * hs, hs, exps_had_log2,
                (int8_t *)(slot +    0u), (int8_t *)(slot +  512u),
                (int8_t *)(slot + 1024u), (int8_t *)(slot + 1536u),
                (uint16_t *)(slot + 2048u), NULL, (int32_t *)(slot + 2176u)
            );
        }
    } else {
        for (uint32_t t = 0; t < batch; t++) {
            uint8_t *slot = q2g_table + (size_t)t * Q4P_Q2G_TOK_STRIDE;
            if (is_g64) {
                hvx_quantize_act_q2g64_range(
                    mixed_in_b + (size_t)t * hs, NULL, 0u, exps_had_log2, 0u, hs >> 9,
                    (HVX_Vector *)(slot +    0u),
                    (HVX_Vector *)(slot +  512u),
                    (HVX_Vector *)(slot + 1024u),
                    (HVX_Vector *)(slot + 1536u),
                    (uint16_t *)(slot + 2048u),
                    (int32_t *)(slot + 2176u),
                    (int32_t *)(slot + 2304u)
                );
                hvx_quantize_act_q2g64_pad_tail(
                    hs, (uint16_t *)(slot + 2048u), (int32_t *)(slot + 2176u), (int32_t *)(slot + 2304u)
                );
            } else {
                quantize_act_q2g32_had(
                    mixed_in_b + (size_t)t * hs, hs, exps_had_log2,
                    (int8_t *)(slot +    0u),
                    (int8_t *)(slot +  512u),
                    (int8_t *)(slot + 1024u),
                    (int8_t *)(slot + 1536u),
                    (uint16_t *)(slot + 2048u),
                    (int32_t *)(slot + 2176u)
                );
            }
        }
    }
}

static int q4p_hc_mix_batch_lim(
    const float *h_streams_b,
    const uint8_t *slab,
    uint32_t norm_off,
    uint32_t down_qs_off, uint32_t down_sc_off,
    uint32_t up_qs_off, uint32_t up_sc_off,
    uint32_t batch, uint32_t hs, uint32_t hc, uint32_t lr, float eps,
    size_t scratch_off,
    size_t l2_limit,
    uint32_t use_hmx,
    float *mixed_out_b, float *inj_out_b
) {
    uint32_t hc_hs = hc * hs;
    float inv_hc = 1.0f / (float)hc;
    const float *nw = (const float *)(slab + norm_off);

    size_t off = scratch_off;
    float *hc_norm_b   = (float *)(g_prefill_l2 + off); off += q4p_align128((size_t)batch * hc_hs * 4u);
    float *down_b      = (float *)(g_prefill_l2 + off); off += q4p_align128((size_t)batch * (lr + hc) * 4u);
    float *down_act_b  = (float *)(g_prefill_l2 + off); off += q4p_align128((size_t)batch * lr * 4u);
    float *up_b        = (float *)(g_prefill_l2 + off); off += q4p_align128((size_t)batch * hc_hs * 4u);
    float *down_tail_b = (float *)(g_prefill_l2 + off); off += q4p_align128((size_t)batch * hc * 4u);
    if (off > l2_limit) return -3;

    q4p_prof_begin();
    q4p_dispatch_hc_norm_b(h_streams_b, nw, hc_norm_b, batch, hs, hc, eps);
    q4p_prof_mark(Q4PT_HC_NORM);

    uint32_t down_hmx_ok = 0u;
    if (use_hmx && lr >= 32u && (lr & 31u) == 0u) {
        if (q4p_hmx_try_prep_act(use_hmx, hc_norm_b, batch, hc_hs)) {
            if (q4p_hmx_try_mat_gemm_b(
                use_hmx, MAT_DTYPE_Q4_G32, 0u, 0u,
                slab + down_qs_off, NULL, (const uint16_t *)(slab + down_sc_off),
                lr, hc_hs, batch, down_b
            )) {
                const uint8_t *tail_qs = slab + down_qs_off + (size_t)lr * (hc_hs >> 1);
                const uint16_t *tail_sc = (const uint16_t *)(slab + down_sc_off) + (size_t)lr * (hc_hs >> 5);
                if (hc <= 4u && (size_t)hc * hc_hs * sizeof(float) <= Q4P_L2S_TAIL_DEQ_BYTES) {
                    q4p_dispatch_q4_f32_tail_gemm_b(tail_qs, tail_sc, hc_norm_b, hc, hc_hs, batch, down_tail_b);
                } else {
                    q4p_hvx_mat_gemm_b_chunked(
                        MAT_DTYPE_Q4_G32, 0u, 0u, tail_qs, NULL, tail_sc,
                        hc_norm_b, hc, hc_hs, batch, down_tail_b
                    );
                }
                down_hmx_ok = 1u;
            }
        }
    }
    if (!down_hmx_ok) {
        q4p_hvx_mat_gemm_b_chunked(
            MAT_DTYPE_Q4_G32, 0u, 0u,
            slab + down_qs_off, NULL, (const uint16_t *)(slab + down_sc_off),
            hc_norm_b, lr + hc, hc_hs, batch, down_b
        );
    }
    q4p_prof_mark(Q4PT_HC_DOWN);

    q4p_dispatch_elem_b(
        Q4P_ELEM_HC_ACT_DOWN,
        down_b,
        down_hmx_ok ? down_tail_b : NULL,
        down_act_b,
        inj_out_b,
        NULL,
        batch,
        lr,
        hc,
        down_hmx_ok ? lr : (lr + hc),
        0u,
        inv_hc,
        0.0f
    );
    q4p_prof_mark(Q4PT_HC_MIX);

    uint32_t up_hmx_ok = 0u;
    if (use_hmx && q4p_hmx_try_prep_act(use_hmx, down_act_b, batch, lr)) {
        up_hmx_ok = (uint32_t)q4p_hmx_try_mat_gemm_b(
            use_hmx, MAT_DTYPE_Q4_G32, 0u, 0u,
            slab + up_qs_off, NULL, (const uint16_t *)(slab + up_sc_off),
            hc_hs, lr, batch, up_b
        );
    }
    if (!up_hmx_ok) {
        q4p_hvx_mat_gemm_b_chunked(
            MAT_DTYPE_Q4_G32, 0u, 0u,
            slab + up_qs_off, NULL, (const uint16_t *)(slab + up_sc_off),
            down_act_b, hc_hs, lr, batch, up_b
        );
    }
    q4p_prof_mark(Q4PT_HC_UP);

    dispatch_hc_sigmoid_mix_b(up_b, hc_norm_b, mixed_out_b, hs, hc, batch, inv_hc);
    q4p_prof_mark(Q4PT_HC_MIX);
    return 0;
}

static inline int q4p_hc_mix_batch(
    const float *h_streams_b,
    const uint8_t *slab,
    uint32_t norm_off,
    uint32_t down_qs_off, uint32_t down_sc_off,
    uint32_t up_qs_off, uint32_t up_sc_off,
    uint32_t batch, uint32_t hs, uint32_t hc, uint32_t lr, float eps,
    size_t scratch_off,
    uint32_t use_hmx,
    float *mixed_out_b, float *inj_out_b
) {
    return q4p_hc_mix_batch_lim(
        h_streams_b, slab, norm_off, down_qs_off, down_sc_off,
        up_qs_off, up_sc_off, batch, hs, hc, lr, eps,
        scratch_off, sizeof(g_prefill_l2), use_hmx, mixed_out_b, inj_out_b
    );
}

__attribute__((noinline))
static int q4p_run_trunk_batch_into_ex(
    const qwen4_prefill_desc_t *D,
    const float *aux_all,
    const float *h_in,
    qwen4_route_out_t *route_out_b,
    const q4p_layout_t *lay,
    uint32_t single_pass
) {
    const qwen4_layer_desc_t *L = &D->layer;
    const uint8_t *slab = (const uint8_t *)(uintptr_t)L->slab_dsp_va;
    uint8_t *state_buf = (uint8_t *)(uintptr_t)L->state_dsp_va;

    uint32_t batch = D->batch;
    uint32_t hs = L->hidden_size;
    uint32_t hc = L->hc_count;
    uint32_t lr = L->hc_lowrank;
    uint32_t hc_hs = hc * hs;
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
    uint32_t pos0 = L->pos;
    uint32_t lflags = L->layer_flags;
    uint32_t std_res = (lflags & Q4_LAYER_FLAG_STD_RESIDUAL) != 0u;
    uint32_t kv_fmt = qwen4_kv_fmt_from_flags(lflags);
    uint32_t qk_norm = (lflags & Q4_LAYER_FLAG_NO_QK_NORM) == 0u;
    uint32_t gated_attn = (lflags & Q4_LAYER_FLAG_UNGATED_ATTN) == 0u;
    uint32_t sig_bias_router = (lflags & Q4_LAYER_FLAG_ROUTER_SIGMOID_BIAS) != 0u;
    uint32_t no_shexp_gate = (lflags & Q4_LAYER_FLAG_NO_SHEXP_GATE) != 0u;
    uint32_t is_shortconv = (lflags & Q4_LAYER_FLAG_SHORTCONV) != 0u;
    uint32_t use_hmx = (D->flags & Q4P_FLAG_TRUNK_HMX) != 0u;
    g_q4_cur_layer_idx = L->layer_idx;
    g_q4_cur_std_res = std_res;
    float eps = L->rms_norm_eps;
    float attn_scale = (L->attention_scale > 0.0f) ? L->attention_scale : (1.0f / dsp_sqrtf((float)hd));

    if (hs > 2048u || hc > 4u || (hs & 255u) != 0u || (!std_res && (lr & 255u) != 0u)) return -2;
    if (batch > Q4P_TRUNK_MAX_SUB_B) return -2;
    if (!is_shortconv && L->is_full_attn) {
        uint32_t cap_lim = kv_max_capacity_for_fmt(kv_fmt);
        if (L->kv_capacity == 0u || L->kv_capacity > cap_lim) return -2;
    }
    if (D->snap_dsp_va != 0u && batch >= 2u) {
        if (is_shortconv || !L->is_full_attn) {
            if (batch > AEGON_TOP2_MAX_B) return -2;
        }
    }

    size_t mixed_bytes = q4p_align128((size_t)batch * hs * 4u);
    size_t trunk_scratch_off = lay->scratch_off;
    size_t l2_limit = sizeof(g_prefill_l2);
    float *h_streams_b = lay->h_streams_b;
    float *mixed_in_b  = lay->mixed_in_b;
    float *mixed_work_b = mixed_in_b;
    float *shexp_out_b = lay->shexp_out_b;
    float *ffn_inj_b   = lay->ffn_inj_b;

    if (single_pass) {
        if (mixed_bytes >= sizeof(g_prefill_l2)) return -3;
        l2_limit = sizeof(g_prefill_l2) - mixed_bytes;
        trunk_scratch_off = (size_t)((uint8_t *)shexp_out_b - g_prefill_l2);
        if (trunk_scratch_off >= l2_limit) return -3;
        mixed_work_b = (float *)(g_prefill_l2 + l2_limit);
    }

    float *scores      = (float *)(g_l2_scratch + Q4P_L2S_SCORES_OFF);
    float *alpha_buf   = (float *)(g_l2_scratch + Q4P_L2S_ALPHA_OFF);
    float *beta_buf    = (float *)(g_l2_scratch + Q4P_L2S_BETA_OFF);
    float *attn_inj_b  = (float *)(g_l2_scratch + Q4P_L2S_ATTN_INJ_OFF);

    q4p_prof_begin();
    if (aux_all != g_q4p_aux_b) {
        __builtin_memcpy(g_q4p_aux_b, aux_all, (size_t)batch * 128u * sizeof(float));
    }
    if ((D->op_code == 0u || D->op_code == 3u) && (D->flags & 1u)) {
        q4p_hvx_copy_bytes(h_streams_b, h_in, (size_t)batch * hc_hs * sizeof(float));
    }
    q4p_prof_mark(Q4PT_TRUNK_OTHER);

    if (std_res) {
        const float *nw = (const float *)(slab + L->hc_attn_norm_off);
        q4p_dispatch_hc_norm_b(h_streams_b, nw, mixed_work_b, batch, hs, 1u, eps);
        for (uint32_t t = 0u; t < batch; t++) attn_inj_b[t] = 1.0f;
        q4p_prof_mark(Q4PT_HC_NORM);
    } else if (q4p_hc_mix_batch_lim(
        h_streams_b, slab,
        L->hc_attn_norm_off,
        L->hc_attn_down_qs_off, L->hc_attn_down_sc_off,
        L->hc_attn_up_qs_off, L->hc_attn_up_sc_off,
        batch, hs, hc, lr, eps,
        trunk_scratch_off,
        l2_limit,
        use_hmx,
        mixed_work_b, attn_inj_b
    ) != 0) {
        return -3;
    } else {
        aegon_aux_tap_record_batch(g_q4_cur_layer_idx, mixed_work_b, batch, hs, hs);
        q4p_prof_mark(Q4PT_TRUNK_OTHER);
    }
    if (__builtin_expect(g_q4_dbg_enabled, 0)) {
        uint32_t nb = batch < Q4_DBG_MAX_TOKS ? batch : Q4_DBG_MAX_TOKS;
        for (uint32_t t = 0; t < nb; t++) q4_dbg_record_f32(g_q4_dbg_layer, t, 0u, mixed_work_b + (size_t)t * hs, hs);
    }
    q4p_prof_mark(Q4PT_TRUNK_OTHER);

    uint32_t md = L->mat_dtypes;
    uint32_t hp = L->had_log2_pack;
    float *sublayer_b = NULL;
    if (is_shortconv) {
        size_t bcx_bytes = q4p_align128((size_t)batch * 3u * hs * 4u);
        size_t hs_bytes  = q4p_align128((size_t)batch * hs * 4u);
        if (trunk_scratch_off + bcx_bytes + hs_bytes > l2_limit) return -3;
        float *bcx_b = (float *)(g_prefill_l2 + trunk_scratch_off);
        float *y_b   = (float *)(g_prefill_l2 + trunk_scratch_off + bcx_bytes);
        sublayer_b   = bcx_b;

        uint32_t in_dt = mat_dtype_at(md, 0u), in_st = mat_is_striped(md, 0u);
        q4p_hvx_mat_gemm_b_chunked(
            in_dt, in_st, had_at(hp, 0u),
            slab + L->qkv_gate_qs_off, slab + L->qkv_gate_hi_off, (const uint16_t *)(slab + L->qkv_gate_sc_off),
            mixed_work_b, 3u * hs, hs, batch, bcx_b
        );
        q4p_prof_mark(Q4PT_QKV);

        uint8_t *snap_buf = (D->snap_dsp_va != 0u && batch >= 2u)
            ? (uint8_t *)(uintptr_t)D->snap_dsp_va
            : NULL;
        uint32_t snap_stride_f32 = D->snap_step_stride >> 2;

        g_ctx.job_kind = JOB_KIND_SHORTCONV;
        g_ctx.shortconv_job.bcx_in = bcx_b;
        g_ctx.shortconv_job.conv_w_t = (const float *)(slab + L->ssm_conv1d_off);
        g_ctx.shortconv_job.conv_hist = (float *)(state_buf + L->state_conv_off);
        g_ctx.shortconv_job.y_out = y_b;
        g_ctx.shortconv_job.hs = hs;
        g_ctx.shortconv_job.kernel = L->ssm_state_size;
        g_ctx.shortconv_job.batch = batch;
        g_ctx.shortconv_job.snap_conv_base = snap_buf ? (float *)(snap_buf + D->snap_conv_off) : NULL;
        g_ctx.shortconv_job.snap_stride_f32 = snap_stride_f32;
        dispatch_current_job();
        q4p_prof_mark(Q4PT_CONV);

        uint32_t out_dt = mat_dtype_at(md, 3u), out_st = mat_is_striped(md, 3u);
        q4p_hvx_mat_gemm_b_chunked(
            out_dt, out_st, had_at(hp, 1u),
            slab + L->ssm_out_qs_off, slab + L->ssm_out_hi_off, (const uint16_t *)(slab + L->ssm_out_sc_off),
            y_b, hs, hs, batch, sublayer_b
        );
        q4p_prof_mark(Q4PT_SSM_OUT);
    } else if (!L->is_full_attn) {
        uint8_t *snap_buf = (D->snap_dsp_va != 0u && batch >= 2u)
            ? (uint8_t *)(uintptr_t)D->snap_dsp_va
            : NULL;
        uint32_t snap_replay = (snap_buf != NULL && (D->flags & Q4P_FLAG_SNAP_REPLAY) != 0u) ? 1u : 0u;
        uint32_t snap_stride_f32 = D->snap_step_stride >> 2;
        uint32_t inplace_dn = (snap_replay == 0u) ? 1u : 0u;

        size_t qkv_gate_bytes = q4p_align128((size_t)batch * (qkv_dim + inner) * 4u);
        size_t qkv_bytes      = q4p_align128((size_t)batch * qkv_dim * 4u);
        size_t inner_bytes    = q4p_align128((size_t)batch * inner * 4u);
        size_t hs_bytes       = q4p_align128((size_t)batch * hs * 4u);

        float *qkv_gate_b = (float *)(g_prefill_l2 + trunk_scratch_off);
        float *qkv_b      = qkv_gate_b;
        float *attn_b     = NULL;
        float *z_b        = NULL;
        if (inplace_dn) {
            if (trunk_scratch_off + qkv_gate_bytes + inner_bytes > l2_limit) return -3;
            size_t sub_off = (hs_bytes <= qkv_gate_bytes) ? trunk_scratch_off : (trunk_scratch_off + qkv_gate_bytes + inner_bytes);
            if (sub_off + hs_bytes > l2_limit) return -3;
            attn_b     = (float *)(g_prefill_l2 + trunk_scratch_off + qkv_gate_bytes);
            z_b        = qkv_gate_b + qkv_dim;
            sublayer_b = (float *)(g_prefill_l2 + sub_off);
        } else {
            size_t z_off = trunk_scratch_off + (qkv_gate_bytes >= (qkv_bytes + inner_bytes)
                                              ? qkv_gate_bytes
                                              : (qkv_bytes + inner_bytes));
            if (z_off + inner_bytes > l2_limit) return -3;
            size_t sub_off = (hs_bytes <= qkv_bytes) ? trunk_scratch_off : (trunk_scratch_off + qkv_bytes + inner_bytes);
            if (sub_off + hs_bytes > l2_limit) return -3;
            attn_b     = (float *)(g_prefill_l2 + trunk_scratch_off + qkv_bytes);
            z_b        = (float *)(g_prefill_l2 + z_off);
            sublayer_b = (float *)(g_prefill_l2 + sub_off);
        }

        uint32_t in_dt = mat_dtype_at(md, 0u);
        uint32_t in_had = had_at(hp, 0u);
        uint32_t qkv_hmx_ok = 0u;
        if (use_hmx && in_had == 0u && q4p_hmx_try_prep_act(use_hmx, mixed_work_b, batch, hs)) {
            qkv_hmx_ok = (uint32_t)q4p_hmx_try_mat_gemm_b(
                use_hmx, in_dt, 0u, in_had,
                slab + L->qkv_gate_qs_off, slab + L->qkv_gate_hi_off, (const uint16_t *)(slab + L->qkv_gate_sc_off),
                qkv_dim + inner, hs, batch, qkv_gate_b
            );
        }
        if (!qkv_hmx_ok) {
            q4p_hvx_mat_gemm_b_chunked(
                in_dt, 0u, in_had,
                slab + L->qkv_gate_qs_off, slab + L->qkv_gate_hi_off, (const uint16_t *)(slab + L->qkv_gate_sc_off),
                mixed_work_b, qkv_dim + inner, hs, batch, qkv_gate_b
            );
        }
        q4p_prof_mark(Q4PT_QKV);

        const float *ba_f32 = (const float *)(slab + L->beta_alpha_f32_off);
        dispatch_f32_gemm_ab_b(
            ba_f32 + (size_t)n_vh * hs,
            ba_f32,
            mixed_work_b,
            alpha_buf, beta_buf,
            n_vh, hs, batch, 64u
        );

        if (!inplace_dn) {
            for (uint32_t t = 0; t < batch; t++) {
                const float *src = qkv_gate_b + (size_t)t * (qkv_dim + inner);
                __builtin_memcpy(z_b + (size_t)t * inner, src + qkv_dim, (size_t)inner * sizeof(float));
                if (t > 0u) {
                    float *dst = qkv_b + (size_t)t * qkv_dim;
                    uint32_t i = 0u;
                    for (; i + 32u <= qkv_dim; i += 32u) {
                        hvx_store_unaligned(dst + i, hvx_load_unaligned(src + i));
                    }
                    for (; i < qkv_dim; i++) {
                        *(volatile float *)(dst + i) = src[i];
                    }
                }
            }
        }
        q4p_prof_mark(Q4PT_BETA);

        if (snap_replay) {
            size_t conv_bytes = (size_t)3u * (size_t)qkv_dim * sizeof(float);
            size_t s_bytes = (size_t)n_vh * (size_t)d_k * (size_t)d_v * sizeof(float);
            size_t row_bytes = q4p_align128(((size_t)qkv_dim + 128u) * sizeof(float));
            q4p_hvx_copy_bytes(snap_buf + D->snap_conv_off, state_buf + L->state_conv_off, conv_bytes);
            q4p_hvx_copy_bytes(snap_buf + D->snap_s_off, state_buf + L->state_s_off, s_bytes);
            uint8_t *inp_base = snap_buf + D->snap_step_stride;
            for (uint32_t t = 0u; t + 1u < batch; t++) {
                float *row = (float *)(inp_base + (size_t)t * row_bytes);
                q4p_hvx_copy_bytes(row, qkv_b + (size_t)t * qkv_dim, (size_t)qkv_dim * sizeof(float));
                __builtin_memcpy(row + qkv_dim, alpha_buf + (size_t)t * 64u, 64u * sizeof(float));
                __builtin_memcpy(row + qkv_dim + 64u, beta_buf + (size_t)t * 64u, 64u * sizeof(float));
            }
            q4p_prof_mark(Q4PT_TRUNK_OTHER);
        }

        uint32_t dn_qkv_stride = inplace_dn ? (qkv_dim + inner) : qkv_dim;
        uint32_t dn_z_stride = inplace_dn ? (qkv_dim + inner) : inner;

        g_ctx.job_kind = JOB_KIND_CONV_SILU_B;
        g_ctx.conv_job.conv_w = (const float *)(slab + L->ssm_conv1d_off);
        g_ctx.conv_job.conv_hist = (float *)(state_buf + L->state_conv_off);
        g_ctx.conv_job.conv_out = qkv_b;
        g_ctx.conv_job.qkv_dim = qkv_dim;
        g_ctx.conv_job.qkv_stride = inplace_dn ? dn_qkv_stride : 0u;
        g_ctx.conv_job.batch = batch;
        g_ctx.conv_job.snap_conv_base = (snap_buf && !snap_replay) ? (float *)(snap_buf + D->snap_conv_off) : NULL;
        g_ctx.conv_job.snap_conv_stride_f32 = snap_stride_f32;
        dispatch_current_job();
        g_ctx.conv_job.qkv_stride = 0u;
        q4p_prof_mark(Q4PT_CONV);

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
        g_ctx.dn_job.use_sigmoid_gate = 1u;
        g_ctx.dn_job.batch = batch;
        g_ctx.dn_job.qkv_stride = dn_qkv_stride;
        g_ctx.dn_job.z_stride = dn_z_stride;
        g_ctx.dn_job.ab_stride = 64u;
        g_ctx.dn_job.snap_s_base = (snap_buf && !snap_replay) ? (float *)(snap_buf + D->snap_s_off) : NULL;
        g_ctx.dn_job.snap_s_stride_f32 = snap_stride_f32;
        dispatch_current_job();
        q4p_prof_mark(Q4PT_DELTANET);

        uint32_t out_dt = mat_dtype_at(md, 3u);
        uint32_t out_had = had_at(hp, 1u);
        uint32_t ssm_out_hmx_ok = 0u;
        if (use_hmx && out_had == 0u && q4p_hmx_try_prep_act(use_hmx, attn_b, batch, inner)) {
            ssm_out_hmx_ok = (uint32_t)q4p_hmx_try_mat_gemm_b(
                use_hmx, out_dt, 0u, out_had,
                slab + L->ssm_out_qs_off, slab + L->ssm_out_hi_off, (const uint16_t *)(slab + L->ssm_out_sc_off),
                hs, inner, batch, sublayer_b
            );
        }
        if (!ssm_out_hmx_ok) {
            q4p_hvx_mat_gemm_b_chunked(
                out_dt, 0u, out_had,
                slab + L->ssm_out_qs_off, slab + L->ssm_out_hi_off, (const uint16_t *)(slab + L->ssm_out_sc_off),
                attn_b, hs, inner, batch, sublayer_b
            );
        }
        q4p_prof_mark(Q4PT_SSM_OUT);
    } else {
        size_t q_gate_bytes = gated_attn ? q4p_align128((size_t)batch * q_dim * 2u * 4u) : 0u;
        size_t kv_bytes     = q4p_align128((size_t)batch * kv_dim * 4u);
        size_t q_bytes      = q4p_align128((size_t)batch * q_dim * 4u);
        size_t hs_bytes     = q4p_align128((size_t)batch * hs * 4u);

        size_t off = trunk_scratch_off;
        float *q_gate_b = NULL;
        float *k_b      = NULL;
        float *v_b      = NULL;
        float *q_buf_b  = NULL;
        float *z_b      = NULL;
        float *attn_b   = NULL;
        if (gated_attn) {
            if (off + q_gate_bytes + 2u * kv_bytes + 2u * q_bytes <= l2_limit) {
                q_gate_b = (float *)(g_prefill_l2 + off); off += q_gate_bytes;
                k_b      = (float *)(g_prefill_l2 + off); off += kv_bytes;
                v_b      = (float *)(g_prefill_l2 + off); off += kv_bytes;
                q_buf_b  = (float *)(g_prefill_l2 + off); off += q_bytes;
                z_b      = (float *)(g_prefill_l2 + off); off += q_bytes;
            } else if (kv_bytes <= Q4P_L2S_GQA_KV_MAX_B && off + q_gate_bytes + 2u * q_bytes <= l2_limit) {
                q_gate_b = (float *)(g_prefill_l2 + off); off += q_gate_bytes;
                k_b      = (float *)(g_l2_scratch + Q4P_L2S_GQA_K_OFF);
                v_b      = (float *)(g_l2_scratch + Q4P_L2S_GQA_V_OFF);
                q_buf_b  = (float *)(g_prefill_l2 + off); off += q_bytes;
                z_b      = (float *)(g_prefill_l2 + off); off += q_bytes;
            } else {
                return -3;
            }
            if (trunk_scratch_off + q_bytes + hs_bytes > l2_limit) return -3;
            attn_b     = (float *)(g_prefill_l2 + trunk_scratch_off);
            sublayer_b = (float *)(g_prefill_l2 + trunk_scratch_off + q_bytes);
        } else {
            if (off + 2u * q_bytes + 2u * kv_bytes <= l2_limit) {
                q_buf_b = (float *)(g_prefill_l2 + off); off += q_bytes;
                k_b     = (float *)(g_prefill_l2 + off); off += kv_bytes;
                v_b     = (float *)(g_prefill_l2 + off); off += kv_bytes;
                attn_b  = (float *)(g_prefill_l2 + off); off += q_bytes;
            } else if (kv_bytes <= Q4P_L2S_GQA_KV_MAX_B && off + 2u * q_bytes <= l2_limit) {
                q_buf_b = (float *)(g_prefill_l2 + off); off += q_bytes;
                k_b     = (float *)(g_l2_scratch + Q4P_L2S_GQA_K_OFF);
                v_b     = (float *)(g_l2_scratch + Q4P_L2S_GQA_V_OFF);
                attn_b  = (float *)(g_prefill_l2 + off); off += q_bytes;
            } else {
                return -3;
            }
            if (trunk_scratch_off + hs_bytes > l2_limit) return -3;
            sublayer_b = (float *)(g_prefill_l2 + trunk_scratch_off);
        }

        uint32_t q_dt = mat_dtype_at(md, 0u), q_st = mat_is_striped(md, 0u);
        uint32_t k_dt = mat_dtype_at(md, 1u), k_st = mat_is_striped(md, 1u);
        uint32_t v_dt = mat_dtype_at(md, 2u), v_st = mat_is_striped(md, 2u);
        uint32_t in_had = had_at(hp, 0u);
        uint32_t in_qmask = qmask_for_mat(q_dt, q_st) | qmask_for_mat(k_dt, k_st) | qmask_for_mat(v_dt, v_st);
        uint32_t q_rows = gated_attn ? (q_dim * 2u) : q_dim;
        float *q_dst_p = gated_attn ? q_gate_b : q_buf_b;
        uint32_t act_prepped = (use_hmx && in_had == 0u) ? (uint32_t)q4p_hmx_try_prep_act(use_hmx, mixed_work_b, batch, hs) : 0u;
        uint32_t q_ok = act_prepped ? (uint32_t)q4p_hmx_try_mat_gemm_b(use_hmx, q_dt, q_st, in_had, slab + L->q_qs_off, slab + L->q_hi_off, (const uint16_t *)(slab + L->q_sc_off), q_rows, hs, batch, q_dst_p) : 0u;
        uint32_t k_ok = act_prepped ? (uint32_t)q4p_hmx_try_mat_gemm_b(use_hmx, k_dt, k_st, in_had, slab + L->k_qs_off, slab + L->k_hi_off, (const uint16_t *)(slab + L->k_sc_off), kv_dim, hs, batch, k_b) : 0u;
        uint32_t v_ok = act_prepped ? (uint32_t)q4p_hmx_try_mat_gemm_b(use_hmx, v_dt, v_st, in_had, slab + L->v_qs_off, slab + L->v_hi_off, (const uint16_t *)(slab + L->v_sc_off), kv_dim, hs, batch, v_b) : 0u;
        if (!q_ok || !k_ok || !v_ok) {
            for (uint32_t t0 = 0u; t0 < batch; t0 += MAX_PREFILL_B) {
                uint32_t tb = batch - t0;
                if (tb > MAX_PREFILL_B) tb = MAX_PREFILL_B;
                dispatch_quant_xb_ex(mixed_work_b + (size_t)t0 * hs, tb, hs, in_qmask, in_had);
                if (!q_ok) dispatch_mat_gemm_b_ex(q_dt, q_st, slab + L->q_qs_off, slab + L->q_hi_off, (const uint16_t *)(slab + L->q_sc_off), q_rows, hs, tb, q_dst_p + (size_t)t0 * q_rows);
                if (!k_ok) dispatch_mat_gemm_b_ex(k_dt, k_st, slab + L->k_qs_off, slab + L->k_hi_off, (const uint16_t *)(slab + L->k_sc_off), kv_dim, hs, tb, k_b + (size_t)t0 * kv_dim);
                if (!v_ok) dispatch_mat_gemm_b_ex(v_dt, v_st, slab + L->v_qs_off, slab + L->v_hi_off, (const uint16_t *)(slab + L->v_sc_off), kv_dim, hs, tb, v_b + (size_t)t0 * kv_dim);
            }
        }
        q4p_prof_mark(Q4PT_ATTN_QKV);

        float *kv_k_base = (float *)(state_buf + L->kv_k_off);
        float *kv_v_base = (float *)(state_buf + L->kv_v_off);

        g_ctx.job_kind = JOB_KIND_QKV_NORM_ROPE_B;
        g_ctx.qkv_rope_job.mode = 1u;
        g_ctx.qkv_rope_job.q_src = gated_attn ? q_gate_b : q_buf_b;
        g_ctx.qkv_rope_job.q_dst = q_buf_b;
        g_ctx.qkv_rope_job.gate_dst = gated_attn ? z_b : NULL;
        g_ctx.qkv_rope_job.k_src = k_b;
        g_ctx.qkv_rope_job.v_src = v_b;
        g_ctx.qkv_rope_job.q_nw = qk_norm ? (const float *)(slab + L->q_norm_off) : NULL;
        g_ctx.qkv_rope_job.k_nw = qk_norm ? (const float *)(slab + L->k_norm_off) : NULL;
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
        g_ctx.qkv_rope_job.kv_capacity = L->kv_capacity;
        g_ctx.qkv_rope_job.is_sliding = 0u;
        g_ctx.qkv_rope_job.pos0 = pos0;
        g_ctx.qkv_rope_job.kv_fmt = kv_fmt;
        dispatch_current_job();
        q4p_prof_mark(Q4PT_ATTN_ROPE);

        uint32_t attn_hmx_ok = 0u;
#if AEGON_HMX_ACTIVE
        if (use_hmx && hmx_attn_can_handle(kv_fmt, batch, hd)) {
            uint64_t attn_sub[4] = { 0u, 0u, 0u, 0u };
            if (hmx_attn_q8_gqa(
                q_buf_b, kv_k_base, kv_v_base, attn_b, attn_scale,
                n_heads, n_kv, hd, L->kv_capacity, 0u, batch, pos0, 0u, attn_sub
            )) {
                if (gated_attn) {
                    q4p_dispatch_elem_b(
                        Q4P_ELEM_ATTN_SIGMOID_GATE,
                        NULL, z_b, attn_b, NULL, NULL,
                        batch, batch * q_dim, 0u, 0u, 0u, 0.0f, 0.0f
                    );
                }
                hmx_invalidate_act_cache();
                attn_hmx_ok = 1u;
            } else {
                __atomic_store_n(&g_hmx.ok, 0u, __ATOMIC_RELEASE);
                g_hmx.step = HMX_STEP_RUNTIME_OFF;
                hmx_release_op_lock();
                use_hmx = 0u;
            }
        }
#endif
        if (!attn_hmx_ok) {
            g_ctx.job_kind = JOB_KIND_ATTN_B;
            g_ctx.attn_job.q_buf = q_buf_b;
            g_ctx.attn_job.kv_k_base = kv_k_base;
            g_ctx.attn_job.kv_v_base = kv_v_base;
            g_ctx.attn_job.gate_buf = gated_attn ? z_b : NULL;
            g_ctx.attn_job.attn_out = attn_b;
            g_ctx.attn_job.scores_base = scores;
            g_ctx.attn_job.attn_scale = attn_scale;
            g_ctx.attn_job.n_heads = n_heads;
            g_ctx.attn_job.n_kv = n_kv;
            g_ctx.attn_job.hd = hd;
            g_ctx.attn_job.kv_stride = kv_dim;
            g_ctx.attn_job.kv_capacity = L->kv_capacity;
            g_ctx.attn_job.is_sliding = 0u;
            g_ctx.attn_job.batch = batch;
            g_ctx.attn_job.pos0 = pos0;
            g_ctx.attn_job.sliding_window = 0u;
            g_ctx.attn_job.kv_fmt = kv_fmt;
            g_ctx.attn_job.head_gate_buf = NULL;
            dispatch_current_job();
        }
        q4p_prof_mark(Q4PT_ATTN);

        uint32_t out_dt = mat_dtype_at(md, 3u), out_st = mat_is_striped(md, 3u);
        uint32_t out_had = had_at(hp, 1u);
        uint32_t attn_out_hmx_ok = 0u;
        if (use_hmx && out_had == 0u && q4p_hmx_try_prep_act(use_hmx, attn_b, batch, q_dim)) {
            attn_out_hmx_ok = (uint32_t)q4p_hmx_try_mat_gemm_b(
                use_hmx, out_dt, out_st, out_had,
                slab + L->o_qs_off, slab + L->o_hi_off, (const uint16_t *)(slab + L->o_sc_off),
                hs, q_dim, batch, sublayer_b
            );
        }
        if (!attn_out_hmx_ok) {
            q4p_hvx_mat_gemm_b_chunked(
                out_dt, out_st, out_had,
                slab + L->o_qs_off, slab + L->o_hi_off, (const uint16_t *)(slab + L->o_sc_off),
                attn_b, hs, q_dim, batch, sublayer_b
            );
        }
        q4p_prof_mark(Q4PT_ATTN_OUT);
    }

    if (__builtin_expect(g_q4_dbg_enabled, 0)) {
        uint32_t nb = batch < Q4_DBG_MAX_TOKS ? batch : Q4_DBG_MAX_TOKS;
        for (uint32_t t = 0; t < nb; t++) q4_dbg_record_f32(g_q4_dbg_layer, t, 1u, sublayer_b + (size_t)t * hs, hs);
    }
    q4p_dispatch_elem_b(
        Q4P_ELEM_INJECT,
        sublayer_b, attn_inj_b, h_streams_b, NULL, NULL,
        batch, hs, hc, 0u, 0u, 0.0f, 0.0f
    );
    q4p_prof_mark(Q4PT_INJECT);
    if (__builtin_expect(g_q4_dbg_enabled, 0)) {
        uint32_t nb = batch < Q4_DBG_MAX_TOKS ? batch : Q4_DBG_MAX_TOKS;
        for (uint32_t t = 0; t < nb; t++) q4_dbg_record_f32(g_q4_dbg_layer, t, 2u, h_streams_b + (size_t)t * hc_hs, hc_hs);
    }

    if (std_res) {
        const float *nw = (const float *)(slab + L->hc_ffn_norm_off);
        q4p_dispatch_hc_norm_b(h_streams_b, nw, mixed_work_b, batch, hs, 1u, eps);
        for (uint32_t t = 0u; t < batch; t++) ffn_inj_b[t] = 1.0f;
        q4p_prof_mark(Q4PT_HC_NORM);
    } else if (q4p_hc_mix_batch_lim(
        h_streams_b, slab,
        L->hc_ffn_norm_off,
        L->hc_ffn_down_qs_off, L->hc_ffn_down_sc_off,
        L->hc_ffn_up_qs_off, L->hc_ffn_up_sc_off,
        batch, hs, hc, lr, eps,
        trunk_scratch_off,
        l2_limit,
        use_hmx,
        mixed_work_b, ffn_inj_b
    ) != 0) {
        return -3;
    }
    if (single_pass) {
        q4p_hvx_copy_bytes(mixed_in_b, mixed_work_b, (size_t)batch * hs * sizeof(float));
    }
    if (__builtin_expect(g_q4_dbg_enabled, 0)) {
        uint32_t nb = batch < Q4_DBG_MAX_TOKS ? batch : Q4_DBG_MAX_TOKS;
        for (uint32_t t = 0; t < nb; t++) q4_dbg_record_f32(g_q4_dbg_layer, t, 3u, mixed_in_b + (size_t)t * hs, hs);
    }
    q4p_prof_mark(Q4PT_TRUNK_OTHER);

    uint32_t n_exp = L->num_experts;
    uint32_t top_k = L->top_k;
    size_t off = lay->scratch_off;
    float *router_logits_b = (float *)(g_prefill_l2 + off); off += q4p_align128((size_t)batch * n_exp * 4u);
    float *shexp_gate_b    = L->shexp_inter ? (float *)(g_prefill_l2 + off) : NULL; off += q4p_align128((size_t)batch * L->shexp_inter * 4u);
    float *shexp_up_b      = L->shexp_inter ? (float *)(g_prefill_l2 + off) : NULL; off += q4p_align128((size_t)batch * L->shexp_inter * 4u);
    if (off > sizeof(g_prefill_l2)) return -3;

    const float *router_w = (const float *)(slab + L->router_f32_off);
    uint32_t router_hmx_ok = 0u;
#if AEGON_HMX_ACTIVE
    if (use_hmx && hmx_f32_eligible(n_exp, hs, batch)) {
        int rrc = dispatch_hmx_f32_gemm_b(router_w, mixed_in_b, n_exp, hs, batch, router_logits_b);
        if (rrc > 0) {
            router_hmx_ok = 1u;
        }
#if defined(__hexagon__) && (__HVX_ARCH__ < 75)
        else if (!hmx_is_ready()) {
            hmx_release_op_lock();
        }
#endif
    }
#endif
    if (!router_hmx_ok) {
        if ((n_exp & 1u) == 0u) {
            uint32_t half_e = n_exp >> 1;
            dispatch_f32_gemm_ab_b(
                router_w,
                router_w + (size_t)half_e * hs,
                mixed_in_b,
                router_logits_b,
                router_logits_b + half_e,
                half_e, hs, batch, n_exp
            );
        } else {
            for (uint32_t t = 0; t < batch; t++) {
                dispatch_f32_gemv(
                    router_w, NULL,
                    mixed_in_b + (size_t)t * hs,
                    router_logits_b + (size_t)t * n_exp, NULL,
                    n_exp, hs
                );
            }
        }
    }
    q4p_prof_mark(Q4PT_ROUTER);

    const float *r_bias = (L->router_bias_f32_off != 0u) ? (const float *)(slab + L->router_bias_f32_off) : NULL;
    q4p_dispatch_elem_b(
        Q4P_ELEM_TOPK,
        NULL, r_bias, router_logits_b, NULL, route_out_b,
        batch, n_exp, top_k, 0u, sig_bias_router, L->routed_scaling, L->router_norm_eps
    );
    if (__builtin_expect(g_q4_dbg_enabled, 0)) {
        uint32_t nb = batch < Q4_DBG_MAX_TOKS ? batch : Q4_DBG_MAX_TOKS;
        for (uint32_t t = 0u; t < nb; t++) {
            qwen4_route_out_t *ro = &route_out_b[t];
            uint32_t rwords[32];
            for (uint32_t k = 0; k < top_k; k++) {
                rwords[k] = ro->top_idx[k];
                union { float f; uint32_t u; } wf = { ro->top_w[k] };
                rwords[top_k + k] = wf.u;
            }
            q4_dbg_record_u32(g_q4_dbg_layer, t, 4u, rwords, top_k * 2u);
        }
    }
    q4p_prof_mark(Q4PT_TOPK);

    if (L->shexp_inter == 0u) {
        __builtin_memset(shexp_out_b, 0, (size_t)batch * hs * sizeof(float));
    } else {
        float *sh_scale = (float *)(g_l2_scratch + Q4P_L2S_SH_SCALE_OFF);
        if (!no_shexp_gate) {
            const float *sh_inp = (const float *)(slab + L->shexp_gate_inp_off);
            q4p_dispatch_elem_b(
                Q4P_ELEM_SHEXP_GATE_DOT,
                mixed_in_b, sh_inp, sh_scale, NULL, NULL,
                batch, hs, 0u, 0u, 0u, 0.0f, 0.0f
            );
        }

        {
            uint32_t sg_dt = mat_dtype_at(md, 4u), sg_st = mat_is_striped(md, 4u);
            uint32_t su_dt = mat_dtype_at(md, 5u), su_st = mat_is_striped(md, 5u);
            uint32_t sd_dt = mat_dtype_at(md, 6u), sd_st = mat_is_striped(md, 6u);
            uint32_t s_in_had = had_at(hp, 2u);
            uint32_t sd_had = had_at(hp, 3u);
            uint32_t s_in_qmask = qmask_for_mat(sg_dt, sg_st) | qmask_for_mat(su_dt, su_st);
            uint32_t act_prepped = (use_hmx && s_in_had == 0u) ? (uint32_t)q4p_hmx_try_prep_act(use_hmx, mixed_in_b, batch, hs) : 0u;
            uint32_t sg_ok = act_prepped ? (uint32_t)q4p_hmx_try_mat_gemm_b(
                use_hmx, sg_dt, sg_st, s_in_had,
                slab + L->shexp_gate_qs_off, slab + L->shexp_gate_hi_off, (const uint16_t *)(slab + L->shexp_gate_sc_off),
                L->shexp_inter, hs, batch, shexp_gate_b
            ) : 0u;
            uint32_t su_ok = act_prepped ? (uint32_t)q4p_hmx_try_mat_gemm_b(
                use_hmx, su_dt, su_st, s_in_had,
                slab + L->shexp_up_qs_off, slab + L->shexp_up_hi_off, (const uint16_t *)(slab + L->shexp_up_sc_off),
                L->shexp_inter, hs, batch, shexp_up_b
            ) : 0u;
            if (!sg_ok || !su_ok) {
                for (uint32_t t0 = 0u; t0 < batch; t0 += MAX_PREFILL_B) {
                    uint32_t tb = batch - t0;
                    if (tb > MAX_PREFILL_B) tb = MAX_PREFILL_B;
                    dispatch_quant_xb_ex(mixed_in_b + (size_t)t0 * hs, tb, hs, s_in_qmask, s_in_had);
                    if (!sg_ok) dispatch_mat_gemm_b_ex(
                        sg_dt, sg_st,
                        slab + L->shexp_gate_qs_off, slab + L->shexp_gate_hi_off, (const uint16_t *)(slab + L->shexp_gate_sc_off),
                        L->shexp_inter, hs, tb, shexp_gate_b + (size_t)t0 * L->shexp_inter
                    );
                    if (!su_ok) dispatch_mat_gemm_b_ex(
                        su_dt, su_st,
                        slab + L->shexp_up_qs_off, slab + L->shexp_up_hi_off, (const uint16_t *)(slab + L->shexp_up_sc_off),
                        L->shexp_inter, hs, tb, shexp_up_b + (size_t)t0 * L->shexp_inter
                    );
                }
            }
            uint32_t sd_hmx_ok = 0u;
            if (use_hmx && sd_had == 0u && batch >= HMX_PREFILL_MIN_B) {
                q4p_dispatch_elem_b(
                    Q4P_ELEM_SHEXP_SILU_MUL,
                    NULL, shexp_up_b, shexp_gate_b, NULL, NULL,
                    batch, batch * L->shexp_inter, 0u, 0u, 0u, 0.0f, 0.0f
                );
                if (q4p_hmx_try_prep_act(use_hmx, shexp_gate_b, batch, L->shexp_inter)) {
                    sd_hmx_ok = (uint32_t)q4p_hmx_try_mat_gemm_b(
                        use_hmx, sd_dt, sd_st, sd_had,
                        slab + L->shexp_down_qs_off, slab + L->shexp_down_hi_off, (const uint16_t *)(slab + L->shexp_down_sc_off),
                        hs, L->shexp_inter, batch, shexp_out_b
                    );
                }
                if (!sd_hmx_ok) {
                    q4p_hvx_mat_gemm_b_chunked(
                        sd_dt, sd_st, sd_had,
                        slab + L->shexp_down_qs_off, slab + L->shexp_down_hi_off, (const uint16_t *)(slab + L->shexp_down_sc_off),
                        shexp_gate_b, hs, L->shexp_inter, batch, shexp_out_b
                    );
                }
            } else {
                q4p_hvx_glu_gemm_b_chunked(
                    shexp_gate_b, shexp_up_b, batch, L->shexp_inter, 1u, sd_dt, sd_had, sd_st,
                    slab + L->shexp_down_qs_off, slab + L->shexp_down_hi_off, (const uint16_t *)(slab + L->shexp_down_sc_off),
                    hs, shexp_out_b
                );
            }
        }

        if (!no_shexp_gate) {
            q4p_dispatch_elem_b(
                Q4P_ELEM_SHEXP_SCALE,
                NULL, sh_scale, shexp_out_b, NULL, NULL,
                batch, hs, 0u, 0u, 0u, 0.0f, 0.0f
            );
        }
    }
    q4p_prof_mark(Q4PT_SHEXP);
    if (__builtin_expect(g_q4_dbg_enabled, 0)) {
        uint32_t nb = batch < Q4_DBG_MAX_TOKS ? batch : Q4_DBG_MAX_TOKS;
        for (uint32_t t = 0; t < nb; t++) q4_dbg_record_f32(g_q4_dbg_layer, t, 5u, shexp_out_b + (size_t)t * hs, hs);
    }
    return 0;
}

static inline int q4p_run_trunk_batch_into(
    const qwen4_prefill_desc_t *D,
    const float *aux_all,
    const float *h_in,
    qwen4_route_out_t *route_out_b,
    const q4p_layout_t *lay
) {
    return q4p_run_trunk_batch_into_ex(D, aux_all, h_in, route_out_b, lay, 0u);
}

static inline int q4p_run_trunk_batch(
    const qwen4_prefill_desc_t *D,
    const float *aux_all,
    const float *h_in,
    qwen4_route_out_t *route_out_b
) {
    q4p_layout_t lay;
    q4p_default_layout(&lay);
    return q4p_run_trunk_batch_into(D, aux_all, h_in, route_out_b, &lay);
}

__attribute__((noinline))
static void q4p_fma_scaled_add(float *dst, const float *src, float w, uint32_t hs) {
    uint32_t hs_v = hs >> 5;
    HVX_Vector vw = hvx_splat_f32(w);
    const HVX_Vector *dv = (const HVX_Vector *)src;
    HVX_Vector *acc_v = (HVX_Vector *)dst;
    for (uint32_t v = 0; v < hs_v; v++) {
        acc_v[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(dv[v], vw), acc_v[v]));
    }
}

static inline uint32_t fitq_expert_record_sync_bytes(
    const fitq_expert_hdr_t *hdr, uint32_t max_bytes
) {
    if (!hdr || hdr->magic != FITQ_EXPERT_MAGIC) return 128u;
    if (hdr->gu_code_id > FITQ_PLAIN8_CODE_ID || hdr->dn_code_id > FITQ_PLAIN8_CODE_ID) return 128u;
    uint32_t hs = hdr->hs;
    uint32_t inter = hdr->inter;
    if (hs == 0u || inter == 0u || hs > 2048u || inter > 2048u || (hs & 15u) != 0u || (inter & 15u) != 0u) {
        return 128u;
    }
    uint32_t gu_n = 2u * inter;
    uint32_t gu_w = (hdr->gu_code_id == FITQ_PLAIN8_CODE_ID)
        ? ((gu_n * hs) >> 2)
        : ((gu_n >> 4) * (hs >> 4) * g_fitq_codes[hdr->gu_code_id].words_per_tile);
    uint32_t dn_w = (hdr->dn_code_id == FITQ_PLAIN8_CODE_ID)
        ? ((hs * inter) >> 2)
        : ((hs >> 4) * (inter >> 4) * g_fitq_codes[hdr->dn_code_id].words_per_tile);
    uint32_t end_w = 20u;
    uint32_t e;
    e = hdr->gu_streams_off_w + gu_w; if (e > end_w) end_w = e;
    e = hdr->gu_srow_off_w + gu_n;    if (e > end_w) end_w = e;
    if (hdr->gu_rot_out > 1u) { e = hdr->gu_out_signs_off_w + ((gu_n + 31u) >> 5); if (e > end_w) end_w = e; }
    if (hdr->gu_rot_in > 1u)  { e = hdr->gu_in_signs_off_w + ((hs + 31u) >> 5);    if (e > end_w) end_w = e; }
    e = hdr->dn_streams_off_w + dn_w; if (e > end_w) end_w = e;
    e = hdr->dn_srow_off_w + hs;      if (e > end_w) end_w = e;
    if (hdr->dn_rot_out > 1u) { e = hdr->dn_out_signs_off_w + ((hs + 31u) >> 5);   if (e > end_w) end_w = e; }
    if (hdr->dn_rot_in > 1u)  { e = hdr->dn_in_signs_off_w + ((inter + 31u) >> 5); if (e > end_w) end_w = e; }
    uint32_t bytes = ((end_w << 2) + 127u) & ~127u;
    if (max_bytes > 0u && bytes > max_bytes) bytes = max_bytes;
    return bytes;
}

static void run_q4p_sync_groups_slice(uint32_t tid) {
    const qwen4_exp_group_t *groups = g_ctx.q4p_sync_job.groups;
    uint32_t n_groups = g_ctx.q4p_sync_job.n_groups;
    uint32_t max_sb = g_ctx.q4p_sync_job.sync_bytes;
    uint32_t nt = g_ctx.n_threads;
    if (max_sb == 0u || nt == 0u) return;
    for (uint32_t g = tid; g < n_groups; g += nt) {
        uint32_t va = groups[g].exp_dsp_va;
        if (va == 0u || (g > 0u && va == groups[g - 1u].exp_dsp_va)) continue;
        const uint8_t *rec = (const uint8_t *)(uintptr_t)va;
        udma_dcache_clean_range(rec, 128u);
        uint32_t sb = fitq_expert_record_sync_bytes((const fitq_expert_hdr_t *)rec, max_sb);
        if (sb > 128u) {
            udma_dcache_clean_range(rec + 128u, sb - 128u);
        }
    }
}

__attribute__((noinline))
static int q4p_run_moe_group_batch_into(
    const qwen4_prefill_desc_t *D,
    const qwen4_exp_group_t *groups,
    uint64_t *out_total_pairs,
    const q4p_layout_t *lay
) {
    uint32_t batch = D->batch;
    uint32_t hs = D->hs;
    uint32_t hc = D->hc;
    uint32_t inter = D->inter;
    uint32_t n_groups = D->n_groups;
    uint32_t top_k = D->top_k;
    size_t scratch_off = lay->scratch_off;

    uint32_t is_fitq = (D->flags & Q4P_FLAG_FITQ) != 0u;
    if (is_fitq) {
        if (hs == 0u || hs > 2048u || hc == 0u || hc > 4u || inter == 0u || inter > 2048u) return -2;
        if ((hs & 15u) != 0u || (inter & 15u) != 0u) return -2;
        if (n_groups > Q4_PREFILL_MAX_UNIQ || top_k > 16u) return -2;
        uint32_t shared_gu = (D->flags & Q4P_FLAG_FITQ_SHARED_GU) != 0u;
        uint32_t direct_accum = (D->flags & Q4P_FLAG_DIRECT_ACCUM) != 0u;
        float *h_streams_b = lay->h_streams_b;
        float *mixed_in_b  = lay->mixed_in_b;
        float *shexp_out_b = lay->shexp_out_b;
        float *ffn_inj_b   = lay->ffn_inj_b;
        uint8_t *a8_table  = lay->q2g_table;

        q4p_prof_begin();
        if (((D->flags & Q4P_FLAG_DSP_SYNC_GROUPS) != 0u) && n_groups > 0u) {
            uint32_t sync_bytes = (D->up_bytes + 127u) & ~127u;
            if (sync_bytes > 0u) {
                g_ctx.job_kind = JOB_KIND_Q4P_SYNC_GROUPS;
                g_ctx.q4p_sync_job.groups = groups;
                g_ctx.q4p_sync_job.n_groups = n_groups;
                g_ctx.q4p_sync_job.sync_bytes = sync_bytes;
                dispatch_current_job();
            }
        }
        size_t a8_stride = fitq_a8_tok_stride(hs);
        if (D->op_code != 4u && shared_gu && a8_stride > Q4P_Q2G_TOK_STRIDE) {
            shared_gu = 0u;
        }
        size_t exp_out_off = scratch_off;
        if (D->op_code == 4u) {
            exp_out_off = scratch_off + (shared_gu
                ? q4p_align128((size_t)batch * a8_stride)
                : q4p_align128((size_t)batch * hs * 4u));
        }
        float *exp_out_b = NULL;
        if (direct_accum) {
            if (!shexp_out_b) return -2;
        } else {
            size_t exp_out_bytes = (size_t)batch * (size_t)top_k * (size_t)hs * sizeof(float);
            if (top_k == 0u || exp_out_off + exp_out_bytes > sizeof(g_prefill_l2)) return -3;
            exp_out_b = (float *)(g_prefill_l2 + exp_out_off);
        }

        if (shared_gu && !g_q4p_fitq_a8_ready && n_groups > 0u) {
            const uint8_t *r0 = (const uint8_t *)(uintptr_t)groups[0].exp_dsp_va;
            if (!r0) return -2;
            const fitq_expert_hdr_t *h0 = (const fitq_expert_hdr_t *)r0;
            const uint32_t *s0 = (h0->gu_rot_in > 1u) ? (((const uint32_t *)r0) + h0->gu_in_signs_off_w) : NULL;
            size_t q_b = (hs + 127u) & ~((size_t)127u);
            uint32_t n_blk = fitq_a8_block_count(hs);
            size_t a8_total = (size_t)batch * a8_stride;
            size_t mixed_bytes = (size_t)batch * (size_t)hs * 4u;
            uintptr_t a8_lo = (uintptr_t)a8_table;
            uintptr_t a8_hi = a8_lo + a8_total;
            uintptr_t mx_lo = (uintptr_t)mixed_in_b;
            uintptr_t mx_hi = mx_lo + mixed_bytes;
            uint32_t overlaps = (a8_lo < mx_hi && mx_lo < a8_hi) ? 1u : 0u;
            if (!overlaps) {
                g_ctx.job_kind = JOB_KIND_FITQ_PREQUANT_B;
                g_ctx.fitq_prequant_job.mixed_in_b = mixed_in_b;
                g_ctx.fitq_prequant_job.a8_dst = a8_table;
                g_ctx.fitq_prequant_job.in_signs = s0;
                g_ctx.fitq_prequant_job.batch = batch;
                g_ctx.fitq_prequant_job.hs = hs;
                g_ctx.fitq_prequant_job.rot_in = h0->gu_rot_in;
                g_ctx.fitq_prequant_job.a8_stride = (uint32_t)a8_stride;
                dispatch_current_job();
            } else {
                size_t gap = (mixed_bytes > a8_total) ? mixed_bytes : a8_total;
                size_t tmp_off = scratch_off + q4p_align128(gap);
                if (tmp_off + a8_total <= sizeof(g_prefill_l2)) {
                    uint8_t *a8_dst = g_prefill_l2 + tmp_off;
                    g_ctx.job_kind = JOB_KIND_FITQ_PREQUANT_B;
                    g_ctx.fitq_prequant_job.mixed_in_b = mixed_in_b;
                    g_ctx.fitq_prequant_job.a8_dst = a8_dst;
                    g_ctx.fitq_prequant_job.in_signs = s0;
                    g_ctx.fitq_prequant_job.batch = batch;
                    g_ctx.fitq_prequant_job.hs = hs;
                    g_ctx.fitq_prequant_job.rot_in = h0->gu_rot_in;
                    g_ctx.fitq_prequant_job.a8_stride = (uint32_t)a8_stride;
                    dispatch_current_job();
                    q4p_hvx_copy_bytes(a8_table, a8_dst, a8_total);
                } else {
                    fitq_thr_ws_t ws;
                    fitq_bind_thr_ws(0u, &ws);
                    for (uint32_t t = 0u; t < batch; t++) {
                        fitq_fwht_transform_f32(mixed_in_b + (size_t)t * hs, ws.x_rot, hs, h0->gu_rot_in, s0, 0u, 1u);
                        uint8_t *aslot = a8_table + (size_t)t * a8_stride;
                        fitq_a8_quant_generic(
                            ws.x_rot, hs,
                            (int8_t *)aslot,
                            (float *)(aslot + q_b),
                            (int32_t *)(aslot + q_b + n_blk * 4u)
                        );
                    }
                }
            }
            g_q4p_fitq_a8_ready = 1u;
            q4p_prof_mark(Q4PT_MOE_QUANT);
        }

        if (direct_accum && n_groups > 0u) {
            for (uint32_t t = 0u; t < batch; t++) {
                g_q4p_tok_lock[t][0] = 0u;
            }
        }
        uint64_t total_pairs = 0u;
        uint32_t n_cold = 0u;
#if AEGON_HMX_ACTIVE
        uint32_t hmx_min_m = (D->exps_had_log2 != 0u) ? D->exps_had_log2 : 255u;
        uint32_t fitq_hmx_on = (hmx_min_m != 255u) && hmx_fitq_moe_ready();
        uint8_t done_mask[Q4_PREFILL_MAX_UNIQ];
        uint32_t n_hot = 0u;
        if (fitq_hmx_on) {
            __builtin_memset(done_mask, 0, n_groups);
            for (uint32_t g = 0u; g < n_groups; g++) {
                uint32_t m = groups[g].n_toks;
                if (m > 0u && m <= Q4_PREFILL_MAX_B && m <= batch) {
                    total_pairs += m;
                    const uint8_t *rec = (const uint8_t *)(uintptr_t)groups[g].exp_dsp_va;
                    if (m >= hmx_min_m && hmx_fitq_moe_eligible(rec, hs, inter)
                        && (!direct_accum || ((const fitq_expert_hdr_t *)rec)->dn_rot_out <= 1u)) {
                        n_hot++;
                    } else {
                        n_cold++;
                    }
                }
            }
        } else {
            for (uint32_t g = 0u; g < n_groups; g++) {
                uint32_t m = groups[g].n_toks;
                if (m > 0u && m <= Q4_PREFILL_MAX_B && m <= batch) total_pairs += m;
            }
            n_cold = n_groups;
        }
#else
        for (uint32_t g = 0u; g < n_groups; g++) {
            uint32_t m = groups[g].n_toks;
            if (m > 0u && m <= Q4_PREFILL_MAX_B && m <= batch) total_pairs += m;
        }
        n_cold = n_groups;
#endif
        q4p_prof_mark(Q4PT_MOE_OTHER);

#if AEGON_HMX_ACTIVE
        if (fitq_hmx_on && n_hot > 0u) {
            if (hmx_ensure_locked()) {
                for (uint32_t g = 0u; g < n_groups; g++) {
                    const qwen4_exp_group_t *grp = &groups[g];
                    uint32_t m_tot = grp->n_toks;
                    if (m_tot < hmx_min_m || m_tot > Q4_PREFILL_MAX_B || m_tot > batch || grp->exp_dsp_va == 0u) continue;
                    const uint8_t *rec = (const uint8_t *)(uintptr_t)grp->exp_dsp_va;
                    if (!hmx_fitq_moe_eligible(rec, hs, inter)) continue;
                    if (direct_accum && ((const fitq_expert_hdr_t *)rec)->dn_rot_out > 1u) continue;

                    uint16_t v_tok[Q4_PREFILL_MAX_B];
                    uint8_t v_k[Q4_PREFILL_MAX_B];
                    float v_w[Q4_PREFILL_MAX_B];
                    uint32_t valid = 0u;
                    for (uint32_t j = 0u; j < m_tot; j++) {
                        uint32_t tok = (uint32_t)grp->tok_idx[j] | (((uint32_t)grp->tok_k[j] & 0xF0u) << 4);
                        uint32_t tk  = (uint32_t)grp->tok_k[j] & 0x0Fu;
                        if (tok >= batch || tk >= top_k) continue;
                        if (!direct_accum) {
                            g_q4p_exp_w[tok][tk] = grp->tok_w[j];
                        }
                        v_tok[valid] = (uint16_t)tok;
                        v_k[valid] = (uint8_t)tk;
                        v_w[valid] = grp->tok_w[j];
                        valid++;
                    }
                    if (valid == 0u) {
                        done_mask[g] = 1u;
                        continue;
                    }
                    if (valid < hmx_min_m) {
                        n_cold++;
                        continue;
                    }
                    fitq_run_expert_blob_hmx(
                        rec, valid, v_tok, v_k, v_w, top_k, hs, inter,
                        shared_gu, shared_gu ? a8_table : NULL, mixed_in_b, exp_out_b, shexp_out_b
                    );
                    done_mask[g] = 1u;
                }
                hmx_release_op_lock();
                g_fitq_batch_skip_mask = done_mask;
            } else {
                n_cold = n_groups;
            }
        }
#endif

        if (n_cold > 0u) {
            g_ctx.job_kind = JOB_KIND_FITQ_EXPERTS_BATCH;
            g_ctx.q2g_batch_job.groups = groups;
            g_ctx.q2g_batch_job.n_groups = n_groups;
            g_ctx.q2g_batch_job.batch = batch;
            g_ctx.q2g_batch_job.top_k = top_k;
            g_ctx.q2g_batch_job.hs = hs;
            g_ctx.q2g_batch_job.inter = inter;
            g_ctx.q2g_batch_job.gate_bytes = 0u;
            g_ctx.q2g_batch_job.up_bytes = 0u;
            g_ctx.q2g_batch_job.exps_had_log2 = 0u;
            g_ctx.q2g_batch_job.is_g64 = shared_gu;
            g_ctx.q2g_batch_job.q2g_table = shared_gu ? a8_table : NULL;
            g_ctx.q2g_batch_job.q3g_table = (const uint8_t *)mixed_in_b;
            g_ctx.q2g_batch_job.exp_out_b = exp_out_b;
            g_ctx.q2g_batch_job.exp_w_b = &g_q4p_exp_w[0][0];
            g_ctx.q2g_batch_job.shexp_out_b = shexp_out_b;
            __atomic_store_n(&g_ctx.q2g_batch_job.next_group, 0u, __ATOMIC_RELAXED);
            dispatch_current_job();
        }
#if AEGON_HMX_ACTIVE
        g_fitq_batch_skip_mask = NULL;
#endif

        if (D->flags & 2u) {
            q4p_prof_mark(Q4PT_MOE_EXPERTS);
            g_ctx.job_kind = JOB_KIND_Q4_MOE_REDUCE_B;
            g_ctx.q4_red_b_job.shexp_out_b = shexp_out_b;
            g_ctx.q4_red_b_job.exp_out_b = direct_accum ? NULL : exp_out_b;
            g_ctx.q4_red_b_job.exp_w_b = &g_q4p_exp_w[0][0];
            g_ctx.q4_red_b_job.ffn_inj_b = ffn_inj_b;
            g_ctx.q4_red_b_job.h_streams_b = h_streams_b;
            g_ctx.q4_red_b_job.batch = batch;
            g_ctx.q4_red_b_job.top_k = direct_accum ? 0u : top_k;
            g_ctx.q4_red_b_job.hs = hs;
            g_ctx.q4_red_b_job.hc = hc;
            dispatch_current_job();
            q4p_prof_mark(Q4PT_MOE_REDUCE);
            if (g_q4_cur_std_res) {
                aegon_aux_tap_record_batch(g_q4_cur_layer_idx, h_streams_b, batch, hs, hc * hs);
            }
            q4p_prof_mark(Q4PT_MOE_OTHER);
        } else {
            q4p_prof_mark(Q4PT_MOE_EXPERTS);
        }
        *out_total_pairs = total_pairs;
        return 0;
    }

    uint32_t is_q34 = (D->flags & (Q4P_FLAG_EXP_Q4_STRIPE | Q4P_FLAG_EXP_Q3_STRIPE)) != 0u;
    if (is_q34) {
        if (!striped_vtcm_ready()) return -2;
        if (hs > 2048u || hc > 4u || inter > 2048u || (hs & 255u) != 0u || (inter & 255u) != 0u) return -2;
        if (n_groups > Q4_PREFILL_MAX_UNIQ || top_k > 16u) return -2;
        if (batch > Q4_PREFILL_MAX_B) return -2;

        uint32_t in_fmt = (D->flags & Q4P_FLAG_EXP_Q3_STRIPE) ? EXP_FMT_Q3_STRIPE : EXP_FMT_Q4_STRIPE;
        uint32_t dn_fmt = (D->flags & Q4P_FLAG_EXP_DN_Q4_STRIPE) ? EXP_FMT_Q4_STRIPE : in_fmt;
        uint32_t in_is_q3 = q34e_is_q3_fmt(in_fmt);
        uint32_t dn_is_q3 = q34e_is_q3_fmt(dn_fmt);
        if ((in_is_q3 && (hs & 511u) != 0u) || (dn_is_q3 && (inter & 511u) != 0u)) return -2;

        float *h_streams_b = lay->h_streams_b;
        float *mixed_in_b  = lay->mixed_in_b;
        float *shexp_out_b = lay->shexp_out_b;
        float *ffn_inj_b   = lay->ffn_inj_b;

        if (D->flags & 1u) {
            q4p_prof_begin();
            if (in_is_q3) {
                dispatch_q3_stripe_quant_xb(mixed_in_b, batch, hs, 0u);
            } else {
                dispatch_q4_stripe_quant_xb(mixed_in_b, batch, hs);
            }
            q4p_prof_mark(Q4PT_MOE_QUANT);
        } else {
            q4p_prof_begin();
        }

        size_t exp_out_bytes = (size_t)batch * (size_t)top_k * (size_t)hs * sizeof(float);
        uint32_t use_canonical = (top_k > 0u && (Q4P_OFF_SCRATCH + exp_out_bytes <= sizeof(g_prefill_l2))) ? 1u : 0u;
        float *exp_out_b = use_canonical ? (float *)(g_prefill_l2 + Q4P_OFF_SCRATCH) : NULL;

        uint64_t total_pairs = 0;
        for (uint32_t g = 0u; g < n_groups; g++) {
            uint32_t m = groups[g].n_toks;
            if (m > 0u && m <= batch) total_pairs += m;
        }

        if (use_canonical && n_groups >= g_ctx.n_threads) {
            g_ctx.job_kind = JOB_KIND_Q34_EXPERTS_BATCH;
            g_ctx.q2g_batch_job.groups = groups;
            g_ctx.q2g_batch_job.n_groups = n_groups;
            g_ctx.q2g_batch_job.batch = batch;
            g_ctx.q2g_batch_job.top_k = top_k;
            g_ctx.q2g_batch_job.hs = hs;
            g_ctx.q2g_batch_job.inter = inter;
            g_ctx.q2g_batch_job.gate_bytes = D->gate_bytes;
            g_ctx.q2g_batch_job.up_bytes = D->up_bytes;
            g_ctx.q2g_batch_job.exps_had_log2 = dn_fmt;
            g_ctx.q2g_batch_job.is_g64 = in_fmt;
            g_ctx.q2g_batch_job.q2g_table = NULL;
            g_ctx.q2g_batch_job.exp_out_b = exp_out_b;
            g_ctx.q2g_batch_job.exp_w_b = &g_q4p_exp_w[0][0];
            g_ctx.q2g_batch_job.shexp_out_b = shexp_out_b;
            __atomic_store_n(&g_ctx.q2g_batch_job.next_group, 0u, __ATOMIC_RELAXED);
            dispatch_current_job();
        } else if (n_groups > 0u) {
            const uint8_t *src_xb = in_is_q3 ? (const uint8_t *)g_ctx.xb_q3_st_vtcm : (const uint8_t *)g_ctx.xb_lohi_st_vtcm;
            size_t src_stride = in_is_q3 ? XB_Q3_STRIDE_BYTES : XB_LOHI_STRIDE_BYTES;
            const uint16_t (*src_sc)[512]  = in_is_q3 ? (const uint16_t (*)[512])g_xb_q3_sc     : (const uint16_t (*)[512])g_xb_sc;
            const int32_t  (*src_sum)[512] = in_is_q3 ? (const int32_t  (*)[512])g_xb_q3_sum_x7 : (const int32_t  (*)[512])g_xb_sum;
            uint32_t in_act_vecs = hs >> 7;
            uint32_t in_meta_g   = ((hs >> 5) + 63u) & ~63u;

            float *row_gate = (float *)(g_l2_scratch + Q34E_OFF_GATE);
            float *row_up   = (float *)(g_l2_scratch + Q34E_OFF_UP);
            float *row_out  = (float *)(g_l2_scratch + Q34E_OFF_OUT);
            uint8_t *in_act = g_l2_scratch + Q34E_OFF_IN_ACT;
            uint16_t (*in_sc)[512]  = (uint16_t (*)[512])(g_l2_scratch + Q34E_OFF_IN_SC);
            int32_t  (*in_sum)[512] = (int32_t  (*)[512])(g_l2_scratch + Q34E_OFF_IN_SUM);
            uint8_t *dn_act = g_l2_scratch + Q34E_OFF_DN_ACT;
            uint16_t (*dn_sc)[512]  = (uint16_t (*)[512])(g_l2_scratch + Q34E_OFF_DN_SC);
            int32_t  (*dn_sum)[512] = (int32_t  (*)[512])(g_l2_scratch + Q34E_OFF_DN_SUM);

            for (uint32_t g = 0u; g < n_groups; g++) {
                const qwen4_exp_group_t *grp = &groups[g];
                uint32_t m_tot = grp->n_toks;
                if (m_tot == 0u || m_tot > batch || grp->exp_dsp_va == 0u) continue;
                const uint8_t *exp_base = (const uint8_t *)(uintptr_t)grp->exp_dsp_va;
                const uint8_t *up_base  = exp_base + D->gate_bytes;
                const uint8_t *dn_base  = up_base  + D->up_bytes;

                for (uint32_t j0 = 0u; j0 < m_tot; j0 += 4u) {
                    uint32_t mc = (m_tot - j0) < 4u ? (m_tot - j0) : 4u;
                    for (uint32_t c = 0u; c < mc; c++) {
                        uint32_t tok = (uint32_t)grp->tok_idx[j0 + c];
                        const HVX_Vector *sv = (const HVX_Vector *)(src_xb + (size_t)tok * src_stride);
                        HVX_Vector *dv = (HVX_Vector *)(in_act + (size_t)c * Q34E_ACT_TOK_BYTES);
                        for (uint32_t v = 0u; v < in_act_vecs; v++) dv[v] = sv[v];
                        __builtin_memcpy(in_sc[c],  src_sc[tok],  (size_t)in_meta_g * sizeof(uint16_t));
                        __builtin_memcpy(in_sum[c], src_sum[tok], (size_t)in_meta_g * sizeof(int32_t));
                    }

                    g_ctx.job_kind = JOB_KIND_Q34_MOE_ROWS_B;
                    g_ctx.q2g_rows_b_job.qs_all = exp_base;
                    g_ctx.q2g_rows_b_job.rows = inter;
                    g_ctx.q2g_rows_b_job.cols = hs;
                    g_ctx.q2g_rows_b_job.m = mc;
                    g_ctx.q2g_rows_b_job.is_g64 = in_fmt;
                    g_ctx.q2g_rows_b_job.views = in_act;
                    g_ctx.q2g_rows_b_job.out_ptrs[0] = row_gate;
                    g_ctx.q2g_rows_b_job.out_ptrs[1] = (float *)in_sc;
                    g_ctx.q2g_rows_b_job.out_ptrs[2] = (float *)in_sum;
                    dispatch_current_job();

                    g_ctx.q2g_rows_b_job.qs_all = up_base;
                    g_ctx.q2g_rows_b_job.out_ptrs[0] = row_up;
                    dispatch_current_job();

                    for (uint32_t c = 0u; c < mc; c++) {
                        if (dn_is_q3) {
                            q34e_swiglu_quant_q3_stripe_tok(
                                row_gate + (size_t)c * inter, row_up + (size_t)c * inter, inter,
                                dn_act + (size_t)c * Q34E_ACT_TOK_BYTES, dn_sc[c], dn_sum[c]
                            );
                        } else {
                            q34e_swiglu_quant_q4_stripe_tok(
                                row_gate + (size_t)c * inter, row_up + (size_t)c * inter, inter,
                                dn_act + (size_t)c * Q34E_ACT_TOK_BYTES, dn_sc[c], dn_sum[c]
                            );
                        }
                    }

                    g_ctx.q2g_rows_b_job.qs_all = dn_base;
                    g_ctx.q2g_rows_b_job.rows = hs;
                    g_ctx.q2g_rows_b_job.cols = inter;
                    g_ctx.q2g_rows_b_job.is_g64 = dn_fmt;
                    g_ctx.q2g_rows_b_job.views = dn_act;
                    g_ctx.q2g_rows_b_job.out_ptrs[0] = row_out;
                    g_ctx.q2g_rows_b_job.out_ptrs[1] = (float *)dn_sc;
                    g_ctx.q2g_rows_b_job.out_ptrs[2] = (float *)dn_sum;
                    dispatch_current_job();

                    for (uint32_t c = 0u; c < mc; c++) {
                        uint32_t tok = (uint32_t)grp->tok_idx[j0 + c];
                        if (use_canonical) {
                            uint32_t tk = (uint32_t)grp->tok_k[j0 + c];
                            __builtin_memcpy(exp_out_b + ((size_t)tok * top_k + tk) * hs, row_out + (size_t)c * hs, (size_t)hs * sizeof(float));
                            g_q4p_exp_w[tok][tk] = grp->tok_w[j0 + c];
                        } else {
                            q4p_fma_scaled_add(shexp_out_b + (size_t)tok * hs, row_out + (size_t)c * hs, grp->tok_w[j0 + c], hs);
                        }
                    }
                }
            }
        }

        if (D->flags & 2u) {
            q4p_prof_mark(Q4PT_MOE_EXPERTS);
            if (use_canonical) {
                g_ctx.job_kind = JOB_KIND_Q4_MOE_REDUCE_B;
                g_ctx.q4_red_b_job.shexp_out_b = shexp_out_b;
                g_ctx.q4_red_b_job.exp_out_b = exp_out_b;
                g_ctx.q4_red_b_job.exp_w_b = &g_q4p_exp_w[0][0];
                g_ctx.q4_red_b_job.ffn_inj_b = ffn_inj_b;
                g_ctx.q4_red_b_job.h_streams_b = h_streams_b;
                g_ctx.q4_red_b_job.batch = batch;
                g_ctx.q4_red_b_job.top_k = top_k;
                g_ctx.q4_red_b_job.hs = hs;
                g_ctx.q4_red_b_job.hc = hc;
                dispatch_current_job();
            } else {
                for (uint32_t t = 0u; t < batch; t++) {
                    const float *acc_t = shexp_out_b + (size_t)t * hs;
                    const float *inj_t = ffn_inj_b + (size_t)t * hc;
                    for (uint32_t s = 0u; s < hc; s++) {
                        q4p_fma_scaled_add(h_streams_b + ((size_t)t * hc + s) * hs, acc_t, inj_t[s], hs);
                    }
                }
            }
            q4p_prof_mark(Q4PT_MOE_REDUCE);
            if (g_q4_cur_std_res) {
                aegon_aux_tap_record_batch(g_q4_cur_layer_idx, h_streams_b, batch, hs, hc * hs);
            }
            q4p_prof_mark(Q4PT_MOE_OTHER);
        } else {
            q4p_prof_mark(Q4PT_MOE_EXPERTS);
        }
        *out_total_pairs = total_pairs;
        return 0;
    }

    if (hs > 2048u || hc > 4u || inter > 1024u || (hs & 511u) != 0u || (inter & 511u) != 0u) return -2;
    if (n_groups > Q4_PREFILL_MAX_UNIQ || top_k > 16u) return -2;

    float *h_streams_b = lay->h_streams_b;
    float *mixed_in_b  = lay->mixed_in_b;
    float *shexp_out_b = lay->shexp_out_b;
    float *ffn_inj_b   = lay->ffn_inj_b;
    uint8_t *q2g_table = lay->q2g_table;
    uint8_t *q3g_table = lay->q3g_table;

    q4p_prof_begin();
    uint32_t is_g64   = (D->flags & 8u) != 0u;
    uint32_t is_q3    = (D->flags & Q4P_FLAG_IS_Q3G32) != 0u;
    uint32_t is_mixed = (D->flags & Q4P_FLAG_MIXED_DTYPE) != 0u;

    if (D->flags & 1u) {
        q4p_quant_q2g_rows(mixed_in_b, batch, hs, D->exps_had_log2, is_g64, is_q3, is_mixed, q2g_table, q3g_table);
        q4p_prof_mark(Q4PT_MOE_QUANT);
    }

    size_t exp_out_bytes = (size_t)batch * (size_t)top_k * (size_t)hs * sizeof(float);
    uint32_t use_canonical = (top_k > 0u && (scratch_off + exp_out_bytes <= sizeof(g_prefill_l2))) ? 1u : 0u;
    if (D->op_code == 4u && !use_canonical) return -3;
    float *exp_out_b = use_canonical ? (float *)(g_prefill_l2 + scratch_off) : NULL;

    uint64_t total_pairs = 0;
    for (uint32_t g = 0; g < n_groups; g++) {
        uint32_t raw_nt = groups[g].n_toks;
        uint32_t m = is_mixed ? AEGON_GRP_NTOKS(raw_nt) : raw_nt;
        if (is_mixed && AEGON_GRP_DTYPE(raw_nt) > AEGON_EXP_DTYPE_Q3_G32) return -2;
        if (m > 0u && m <= Q4_PREFILL_MAX_B && m <= batch) total_pairs += m;
    }
    q4p_prof_mark(Q4PT_MOE_OTHER);

    if (use_canonical && n_groups >= g_ctx.n_threads) {
        if (is_mixed) {
            g_ctx.job_kind = JOB_KIND_MIXED_AEGON_EXPERTS_BATCH;
        } else if (is_q3) {
            g_ctx.job_kind = JOB_KIND_Q3G32_EXPERTS_BATCH;
        } else {
            g_ctx.job_kind = is_g64 ? JOB_KIND_Q2G64_EXPERTS_BATCH : JOB_KIND_Q2G32_EXPERTS_BATCH;
        }
        g_ctx.q2g_batch_job.groups = groups;
        g_ctx.q2g_batch_job.n_groups = n_groups;
        g_ctx.q2g_batch_job.batch = batch;
        g_ctx.q2g_batch_job.top_k = top_k;
        g_ctx.q2g_batch_job.hs = hs;
        g_ctx.q2g_batch_job.inter = inter;
        g_ctx.q2g_batch_job.gate_bytes = D->gate_bytes;
        g_ctx.q2g_batch_job.up_bytes = D->up_bytes;
        g_ctx.q2g_batch_job.exps_had_log2 = D->exps_had_log2;
        g_ctx.q2g_batch_job.is_g64 = is_g64;
        g_ctx.q2g_batch_job.q2g_table = q2g_table;
        g_ctx.q2g_batch_job.q3g_table = q3g_table;
        g_ctx.q2g_batch_job.exp_out_b = exp_out_b;
        g_ctx.q2g_batch_job.exp_w_b = &g_q4p_exp_w[0][0];
        g_ctx.q2g_batch_job.shexp_out_b = shexp_out_b;
        __atomic_store_n(&g_ctx.q2g_batch_job.next_group, 0u, __ATOMIC_RELAXED);
        dispatch_current_job();
    } else if (n_groups > 0u) {
        float *row_gate = (float *)(g_l2_scratch +   0u * 1024u);
        float *row_up   = (float *)(g_l2_scratch +  16u * 1024u);
        uint8_t *row_dn = g_l2_scratch + 32u * 1024u;
        float *row_out  = (float *)(g_l2_scratch +  48u * 1024u);

        for (uint32_t g = 0; g < n_groups; g++) {
            const qwen4_exp_group_t *grp = &groups[g];
            uint32_t m_tot = is_mixed ? AEGON_GRP_NTOKS(grp->n_toks) : grp->n_toks;
            if (m_tot == 0u || m_tot > batch) continue;
            uint32_t grp_dt = is_mixed
                ? AEGON_GRP_DTYPE(grp->n_toks)
                : (is_q3 ? AEGON_EXP_DTYPE_Q3_G32 : (is_g64 ? AEGON_EXP_DTYPE_Q2_G64 : AEGON_EXP_DTYPE_Q2_G32));

            const uint8_t *base = (const uint8_t *)(uintptr_t)grp->exp_dsp_va;

            for (uint32_t j0 = 0u; j0 < m_tot; j0 += 4u) {
                uint32_t mc = (m_tot - j0) < 4u ? (m_tot - j0) : 4u;
                float *g_out[4], *u_out[4], *d_out[4];
                for (uint32_t c = 0; c < mc; c++) {
                    g_out[c] = row_gate + (size_t)c * 1024u;
                    u_out[c] = row_up + (size_t)c * 1024u;
                    if (use_canonical) {
                        uint32_t tok = (uint32_t)grp->tok_idx[j0 + c];
                        uint32_t tk  = (uint32_t)grp->tok_k[j0 + c];
                        d_out[c] = exp_out_b + ((size_t)tok * top_k + tk) * hs;
                        g_q4p_exp_w[tok][tk] = grp->tok_w[j0 + c];
                    } else {
                        d_out[c] = row_out + (size_t)c * hs;
                    }
                }

                if (grp_dt == AEGON_EXP_DTYPE_Q2_G32) {
                    uint32_t g_sc_off, g_bytes, d_sc_off, d_bytes;
                    aegon_q2g32_mat_layout(inter, hs, &g_sc_off, &g_bytes);
                    aegon_q2g32_mat_layout(hs, inter, &d_sc_off, &d_bytes);
                    (void)d_bytes;
                    uint32_t gb = (!is_mixed && D->gate_bytes) ? D->gate_bytes : g_bytes;
                    uint32_t ub = (!is_mixed && D->up_bytes)   ? D->up_bytes   : g_bytes;
                    const uint8_t *gate_qs = base;
                    const uint16_t *gate_sc = (const uint16_t *)(base + g_sc_off);
                    const uint8_t *up_qs = base + gb;
                    const uint16_t *up_sc = (const uint16_t *)(up_qs + g_sc_off);
                    const uint8_t *down_qs = up_qs + ub;
                    const uint16_t *down_sc = (const uint16_t *)(down_qs + d_sc_off);

                    q2g32_act_view_t g_views[4];
                    const uint8_t *tbl = is_mixed ? q3g_table : q2g_table;
                    uint32_t t_stride = is_mixed ? Q4P_Q3G_TOK_STRIDE : Q4P_Q2G_TOK_STRIDE;
                    for (uint32_t c = 0; c < mc; c++) {
                        const uint8_t *slot = tbl + (size_t)grp->tok_idx[j0 + c] * t_stride;
                        g_views[c].x0   = (const HVX_Vector *)(slot +    0u);
                        g_views[c].x1   = (const HVX_Vector *)(slot +  512u);
                        g_views[c].x2   = (const HVX_Vector *)(slot + 1024u);
                        g_views[c].x3   = (const HVX_Vector *)(slot + 1536u);
                        g_views[c].xsc  = (const HVX_Vector *)(slot + 2048u);
                        g_views[c].xsum = (const HVX_Vector *)(slot + 2176u);
                    }
                    g_ctx.job_kind = JOB_KIND_Q2G_MOE_ROWS_B;
                    g_ctx.q2g_rows_b_job.qs_all = gate_qs;
                    g_ctx.q2g_rows_b_job.hi1_all = NULL;
                    g_ctx.q2g_rows_b_job.sc_all = gate_sc;
                    g_ctx.q2g_rows_b_job.rows = inter;
                    g_ctx.q2g_rows_b_job.cols = hs;
                    g_ctx.q2g_rows_b_job.m = mc;
                    g_ctx.q2g_rows_b_job.is_g64 = 0u;
                    g_ctx.q2g_rows_b_job.views = g_views;
                    for (uint32_t c = 0; c < mc; c++) g_ctx.q2g_rows_b_job.out_ptrs[c] = g_out[c];
                    dispatch_current_job();

                    g_ctx.q2g_rows_b_job.qs_all = up_qs;
                    g_ctx.q2g_rows_b_job.sc_all = up_sc;
                    for (uint32_t c = 0; c < mc; c++) g_ctx.q2g_rows_b_job.out_ptrs[c] = u_out[c];
                    dispatch_current_job();

                    q2g32_act_view_t d_views[4];
                    uint32_t inter_v = inter >> 5;
                    for (uint32_t c = 0; c < mc; c++) {
                        HVX_Vector *gv = (HVX_Vector *)g_out[c];
                        const HVX_Vector *uv = (const HVX_Vector *)u_out[c];
                        for (uint32_t v = 0; v < inter_v; v++) {
                            gv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_silu_fast(gv[v]), uv[v]));
                        }
                        uint8_t *ds = row_dn + (size_t)c * Q4P_MOE_DN_SLOT_STRIDE;
                        quantize_act_q2g32_had(
                            g_out[c], inter, D->exps_had_log2,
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
                    g_ctx.q2g_rows_b_job.qs_all = down_qs;
                    g_ctx.q2g_rows_b_job.sc_all = down_sc;
                    g_ctx.q2g_rows_b_job.rows = hs;
                    g_ctx.q2g_rows_b_job.cols = inter;
                    g_ctx.q2g_rows_b_job.views = d_views;
                    for (uint32_t c = 0; c < mc; c++) g_ctx.q2g_rows_b_job.out_ptrs[c] = d_out[c];
                    dispatch_current_job();
                } else if (grp_dt == AEGON_EXP_DTYPE_Q2_G64) {
                    uint32_t g_sc_off, g_bytes, d_sc_off, d_bytes;
                    aegon_q2g64_mat_layout(inter, hs, &g_sc_off, &g_bytes);
                    aegon_q2g64_mat_layout(hs, inter, &d_sc_off, &d_bytes);
                    (void)d_bytes;
                    uint32_t gb = (!is_mixed && D->gate_bytes) ? D->gate_bytes : g_bytes;
                    uint32_t ub = (!is_mixed && D->up_bytes)   ? D->up_bytes   : g_bytes;
                    const uint8_t *gate_qs = base;
                    const uint16_t *gate_sc = (const uint16_t *)(base + g_sc_off);
                    const uint8_t *up_qs = base + gb;
                    const uint16_t *up_sc = (const uint16_t *)(up_qs + g_sc_off);
                    const uint8_t *down_qs = up_qs + ub;
                    const uint16_t *down_sc = (const uint16_t *)(down_qs + d_sc_off);

                    q2g64_act_view_t g_views[4];
                    for (uint32_t c = 0; c < mc; c++) {
                        const uint8_t *slot = q2g_table + (size_t)grp->tok_idx[j0 + c] * Q4P_Q2G_TOK_STRIDE;
                        g_views[c].x0  = (const HVX_Vector *)(slot +    0u);
                        g_views[c].x1  = (const HVX_Vector *)(slot +  512u);
                        g_views[c].x2  = (const HVX_Vector *)(slot + 1024u);
                        g_views[c].x3  = (const HVX_Vector *)(slot + 1536u);
                        g_views[c].xsc = (const HVX_Vector *)(slot + 2048u);
                        g_views[c].xse = (const HVX_Vector *)(slot + 2176u);
                        g_views[c].xso = (const HVX_Vector *)(slot + 2304u);
                    }
                    g_ctx.job_kind = JOB_KIND_Q2G_MOE_ROWS_B;
                    g_ctx.q2g_rows_b_job.qs_all = gate_qs;
                    g_ctx.q2g_rows_b_job.hi1_all = NULL;
                    g_ctx.q2g_rows_b_job.sc_all = gate_sc;
                    g_ctx.q2g_rows_b_job.rows = inter;
                    g_ctx.q2g_rows_b_job.cols = hs;
                    g_ctx.q2g_rows_b_job.m = mc;
                    g_ctx.q2g_rows_b_job.is_g64 = 1u;
                    g_ctx.q2g_rows_b_job.views = g_views;
                    for (uint32_t c = 0; c < mc; c++) g_ctx.q2g_rows_b_job.out_ptrs[c] = g_out[c];
                    dispatch_current_job();

                    g_ctx.q2g_rows_b_job.qs_all = up_qs;
                    g_ctx.q2g_rows_b_job.sc_all = up_sc;
                    for (uint32_t c = 0; c < mc; c++) g_ctx.q2g_rows_b_job.out_ptrs[c] = u_out[c];
                    dispatch_current_job();

                    q2g64_act_view_t d_views[4];
                    for (uint32_t c = 0; c < mc; c++) {
                        uint8_t *ds = row_dn + (size_t)c * Q4P_MOE_DN_SLOT_STRIDE;
                        hvx_quantize_act_q2g64_range(
                            g_out[c], u_out[c], 1u, D->exps_had_log2, 0u, inter >> 9,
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
                    g_ctx.q2g_rows_b_job.qs_all = down_qs;
                    g_ctx.q2g_rows_b_job.sc_all = down_sc;
                    g_ctx.q2g_rows_b_job.rows = hs;
                    g_ctx.q2g_rows_b_job.cols = inter;
                    g_ctx.q2g_rows_b_job.views = d_views;
                    for (uint32_t c = 0; c < mc; c++) g_ctx.q2g_rows_b_job.out_ptrs[c] = d_out[c];
                    dispatch_current_job();
                } else {
                    uint32_t g_hi1_off, g_sc_off, g_bytes, d_hi1_off, d_sc_off, d_bytes;
                    aegon_q3g32_mat_layout(inter, hs, &g_hi1_off, &g_sc_off, &g_bytes);
                    aegon_q3g32_mat_layout(hs, inter, &d_hi1_off, &d_sc_off, &d_bytes);
                    (void)d_bytes;
                    uint32_t gb = (!is_mixed && D->gate_bytes) ? D->gate_bytes : g_bytes;
                    uint32_t ub = (!is_mixed && D->up_bytes)   ? D->up_bytes   : g_bytes;
                    const uint8_t *gate_lo2 = base;
                    const uint8_t *gate_hi1 = base + g_hi1_off;
                    const uint16_t *gate_sc = (const uint16_t *)(base + g_sc_off);
                    const uint8_t *up_lo2   = base + gb;
                    const uint8_t *up_hi1   = up_lo2 + g_hi1_off;
                    const uint16_t *up_sc   = (const uint16_t *)(up_lo2 + g_sc_off);
                    const uint8_t *down_lo2 = up_lo2 + ub;
                    const uint8_t *down_hi1 = down_lo2 + d_hi1_off;
                    const uint16_t *down_sc = (const uint16_t *)(down_lo2 + d_sc_off);

                    q2g32_act_view_t g_views[4];
                    const uint8_t *tbl = is_mixed ? q3g_table : q2g_table;
                    uint32_t t_stride = is_mixed ? Q4P_Q3G_TOK_STRIDE : Q4P_Q2G_TOK_STRIDE;
                    uint32_t sum_off  = is_mixed ? 2432u : 2176u;
                    for (uint32_t c = 0; c < mc; c++) {
                        const uint8_t *slot = tbl + (size_t)grp->tok_idx[j0 + c] * t_stride;
                        g_views[c].x0   = (const HVX_Vector *)(slot +    0u);
                        g_views[c].x1   = (const HVX_Vector *)(slot +  512u);
                        g_views[c].x2   = (const HVX_Vector *)(slot + 1024u);
                        g_views[c].x3   = (const HVX_Vector *)(slot + 1536u);
                        g_views[c].xsc  = (const HVX_Vector *)(slot + 2048u);
                        g_views[c].xsum = (const HVX_Vector *)(slot + sum_off);
                    }
                    g_ctx.job_kind = JOB_KIND_Q2G_MOE_ROWS_B;
                    g_ctx.q2g_rows_b_job.qs_all = gate_lo2;
                    g_ctx.q2g_rows_b_job.hi1_all = gate_hi1;
                    g_ctx.q2g_rows_b_job.sc_all = gate_sc;
                    g_ctx.q2g_rows_b_job.rows = inter;
                    g_ctx.q2g_rows_b_job.cols = hs;
                    g_ctx.q2g_rows_b_job.m = mc;
                    g_ctx.q2g_rows_b_job.is_g64 = 2u;
                    g_ctx.q2g_rows_b_job.views = g_views;
                    for (uint32_t c = 0; c < mc; c++) g_ctx.q2g_rows_b_job.out_ptrs[c] = g_out[c];
                    dispatch_current_job();

                    g_ctx.q2g_rows_b_job.qs_all = up_lo2;
                    g_ctx.q2g_rows_b_job.hi1_all = up_hi1;
                    g_ctx.q2g_rows_b_job.sc_all = up_sc;
                    for (uint32_t c = 0; c < mc; c++) g_ctx.q2g_rows_b_job.out_ptrs[c] = u_out[c];
                    dispatch_current_job();

                    q2g32_act_view_t d_views[4];
                    for (uint32_t c = 0; c < mc; c++) {
                        uint8_t *ds = row_dn + (size_t)c * Q4P_MOE_DN_SLOT_STRIDE;
                        hvx_quantize_act_q3g32_range(
                            g_out[c], u_out[c], 1u, D->exps_had_log2, 0u, inter >> 9,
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
                    g_ctx.q2g_rows_b_job.qs_all = down_lo2;
                    g_ctx.q2g_rows_b_job.hi1_all = down_hi1;
                    g_ctx.q2g_rows_b_job.sc_all = down_sc;
                    g_ctx.q2g_rows_b_job.rows = hs;
                    g_ctx.q2g_rows_b_job.cols = inter;
                    g_ctx.q2g_rows_b_job.views = d_views;
                    for (uint32_t c = 0; c < mc; c++) g_ctx.q2g_rows_b_job.out_ptrs[c] = d_out[c];
                    dispatch_current_job();
                }

                if (!use_canonical) {
                    for (uint32_t c = 0; c < mc; c++) {
                        uint32_t tok = (uint32_t)grp->tok_idx[j0 + c];
                        q4p_fma_scaled_add(shexp_out_b + (size_t)tok * hs, d_out[c], grp->tok_w[j0 + c], hs);
                    }
                }
            }
        }
    }

    if (D->flags & 2u) {
        q4p_prof_mark(Q4PT_MOE_EXPERTS);
        if (use_canonical) {
            g_ctx.job_kind = JOB_KIND_Q4_MOE_REDUCE_B;
            g_ctx.q4_red_b_job.shexp_out_b = shexp_out_b;
            g_ctx.q4_red_b_job.exp_out_b = exp_out_b;
            g_ctx.q4_red_b_job.exp_w_b = &g_q4p_exp_w[0][0];
            g_ctx.q4_red_b_job.ffn_inj_b = ffn_inj_b;
            g_ctx.q4_red_b_job.h_streams_b = h_streams_b;
            g_ctx.q4_red_b_job.batch = batch;
            g_ctx.q4_red_b_job.top_k = top_k;
            g_ctx.q4_red_b_job.hs = hs;
            g_ctx.q4_red_b_job.hc = hc;
            dispatch_current_job();
        } else {
            for (uint32_t t = 0; t < batch; t++) {
                const float *acc_t = shexp_out_b + (size_t)t * hs;
                const float *inj_t = ffn_inj_b + (size_t)t * hc;
                for (uint32_t s = 0; s < hc; s++) {
                    q4p_fma_scaled_add(h_streams_b + ((size_t)t * hc + s) * hs, acc_t, inj_t[s], hs);
                }
            }
        }
        q4p_prof_mark(Q4PT_MOE_REDUCE);
        if (g_q4_cur_std_res) {
            aegon_aux_tap_record_batch(g_q4_cur_layer_idx, h_streams_b, batch, hs, hc * hs);
        }
        if (__builtin_expect(g_q4_dbg_enabled, 0)) {
            uint32_t nb = batch < Q4_DBG_MAX_TOKS ? batch : Q4_DBG_MAX_TOKS;
            uint32_t hc_hs = hc * hs;
            for (uint32_t t = 0; t < nb; t++) q4_dbg_record_f32(g_q4_dbg_layer, t, 6u, h_streams_b + (size_t)t * hc_hs, hc_hs);
            g_q4_dbg_layer++;
        }
        q4p_prof_mark(Q4PT_MOE_OTHER);
    } else {
        q4p_prof_mark(Q4PT_MOE_EXPERTS);
    }

    *out_total_pairs = total_pairs;
    return 0;
}

static inline int q4p_run_moe_group_batch(
    const qwen4_prefill_desc_t *D,
    const qwen4_exp_group_t *groups,
    uint64_t *out_total_pairs
) {
    q4p_layout_t lay;
    q4p_default_layout(&lay);
    return q4p_run_moe_group_batch_into(D, groups, out_total_pairs, &lay);
}

static int op_replay_qwen4_deltanet(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (n_in < 3u || pra[1].buf.nLen < sizeof(qwen4_dn_replay_hdr_t)) return -3;
    const qwen4_dn_replay_hdr_t *H = (const qwen4_dn_replay_hdr_t *)pra[1].buf.pv;
    uint32_t keep = H->keep_tokens;
    uint32_t n_layers = H->num_layers;
    if (keep == 0u || keep >= AEGON_TOP2_MAX_B || n_layers == 0u) return -2;
    if (H->state_dsp_va == 0u || H->snap_dsp_va == 0u) return -2;
    if (pra[2].buf.nLen < (size_t)n_layers * sizeof(qwen4_dn_replay_entry_t)) return -3;
    uint32_t n_kh = H->n_kh;
    uint32_t n_vh = H->n_vh;
    uint32_t d_k = H->d_k;
    uint32_t inner = H->inner;
    if (n_kh == 0u || n_vh == 0u || n_vh > 32u || d_k == 0u || inner == 0u || (inner % n_vh) != 0u) return -2;
    uint32_t d_v = inner / n_vh;
    uint32_t qk_dim = n_kh * d_k;
    uint32_t qkv_dim = 2u * qk_dim + inner;
    if (qkv_dim > 8192u) return -2;

    size_t qkv_bytes = q4p_align128((size_t)keep * (size_t)qkv_dim * sizeof(float));
    size_t inner_bytes = q4p_align128((size_t)keep * (size_t)inner * sizeof(float));
    if (Q4P_OFF_SCRATCH + qkv_bytes + 2u * inner_bytes > sizeof(g_prefill_l2)) return -3;

    const qwen4_dn_replay_entry_t *entries = (const qwen4_dn_replay_entry_t *)pra[2].buf.pv;
    uint8_t *state_buf = (uint8_t *)(uintptr_t)H->state_dsp_va;
    const uint8_t *snap_buf = (const uint8_t *)(uintptr_t)H->snap_dsp_va;
    size_t conv_bytes = (size_t)3u * (size_t)qkv_dim * sizeof(float);
    size_t s_bytes = (size_t)n_vh * (size_t)d_k * (size_t)d_v * sizeof(float);
    size_t row_bytes = q4p_align128(((size_t)qkv_dim + 128u) * sizeof(float));

    float *qkv_tmp = (float *)(g_prefill_l2 + Q4P_OFF_SCRATCH);
    float *dummy_z = (float *)(g_prefill_l2 + Q4P_OFF_SCRATCH + qkv_bytes);
    float *dummy_y = (float *)(g_prefill_l2 + Q4P_OFF_SCRATCH + qkv_bytes + inner_bytes);
    float *alpha_buf = (float *)(g_l2_scratch + Q4P_L2S_ALPHA_OFF);
    float *beta_buf = (float *)(g_l2_scratch + Q4P_L2S_BETA_OFF);

    int locked = hvx_enter();
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();

    __builtin_memset(dummy_z, 0, inner_bytes);
    for (uint32_t i = 0u; i < n_layers; i++) {
        const qwen4_dn_replay_entry_t *E = &entries[i];
        const uint8_t *slab = (const uint8_t *)(uintptr_t)E->slab_dsp_va;
        q4p_hvx_copy_bytes(state_buf + E->state_conv_off, snap_buf + E->snap_conv_off, conv_bytes);
        q4p_hvx_copy_bytes(state_buf + E->state_s_off, snap_buf + E->snap_s_off, s_bytes);
        const uint8_t *inp_base = snap_buf + E->snap_inputs_off;
        for (uint32_t t = 0u; t < keep; t++) {
            const float *row = (const float *)(inp_base + (size_t)t * row_bytes);
            q4p_hvx_copy_bytes(qkv_tmp + (size_t)t * qkv_dim, row, (size_t)qkv_dim * sizeof(float));
            __builtin_memcpy(alpha_buf + (size_t)t * 64u, row + qkv_dim, 64u * sizeof(float));
            __builtin_memcpy(beta_buf + (size_t)t * 64u, row + qkv_dim + 64u, 64u * sizeof(float));
        }

        g_ctx.job_kind = JOB_KIND_CONV_SILU_B;
        g_ctx.conv_job.conv_w = (const float *)(slab + E->ssm_conv1d_off);
        g_ctx.conv_job.conv_hist = (float *)(state_buf + E->state_conv_off);
        g_ctx.conv_job.conv_out = qkv_tmp;
        g_ctx.conv_job.qkv_dim = qkv_dim;
        g_ctx.conv_job.qkv_stride = 0u;
        g_ctx.conv_job.batch = keep;
        g_ctx.conv_job.snap_conv_base = NULL;
        g_ctx.conv_job.snap_conv_stride_f32 = 0u;
        dispatch_current_job();

        g_ctx.job_kind = JOB_KIND_DELTANET_B;
        g_ctx.dn_job.q_all = qkv_tmp;
        g_ctx.dn_job.z_all = dummy_z;
        g_ctx.dn_job.alpha = alpha_buf;
        g_ctx.dn_job.beta_raw = beta_buf;
        g_ctx.dn_job.ssm_a = (const float *)(slab + E->ssm_a_off);
        g_ctx.dn_job.ssm_dt_bias = (const float *)(slab + E->ssm_dt_bias_off);
        g_ctx.dn_job.ssm_norm = (const float *)(slab + E->ssm_norm_off);
        g_ctx.dn_job.s_state = (float *)(state_buf + E->state_s_off);
        g_ctx.dn_job.y_out = dummy_y;
        g_ctx.dn_job.n_k_heads = n_kh;
        g_ctx.dn_job.n_v_heads = n_vh;
        g_ctx.dn_job.d_k = d_k;
        g_ctx.dn_job.d_v = d_v;
        g_ctx.dn_job.eps = H->eps;
        g_ctx.dn_job.use_sigmoid_gate = 1u;
        g_ctx.dn_job.batch = keep;
        g_ctx.dn_job.qkv_stride = qkv_dim;
        g_ctx.dn_job.z_stride = inner;
        g_ctx.dn_job.ab_stride = 64u;
        g_ctx.dn_job.snap_s_base = NULL;
        g_ctx.dn_job.snap_s_stride_f32 = 0u;
        dispatch_current_job();
    }

    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    hvx_leave(locked);

    if (n_out >= 1u && pra[n_in].buf.nLen >= 16u) {
        uint64_t *st = (uint64_t *)pra[n_in].buf.pv;
        st[0] = c1 - c0;
        st[1] = t1 - t0;
    }
    return 0;
}

static int run_qwen4_ple_proj_batch(
    const qwen4_ple_proj_desc_t *P,
    const float *emb_all,
    uint32_t batch,
    uint32_t use_hmx,
    float *key_n_out,
    float *val_out
) {
    if (!g_ctx.initialized || !qwen4_ple_proj_desc_ok(P)) return -2;
    if (batch == 0u || batch > Q4P_TRUNK_MAX_SUB_B) return -2;
    uint32_t hs = P->hs;
    uint32_t hc = P->hc;
    uint32_t hc_hs = hc * hs;
    uint32_t emb_dim = P->emb_dim;
    const uint8_t *slab = (const uint8_t *)(uintptr_t)P->ple_slab_va;

    size_t off = 0u;
    size_t emb_bytes = q4p_align128((size_t)batch * emb_dim * sizeof(float));
    size_t key_bytes = q4p_align128((size_t)batch * hc_hs * sizeof(float));
    size_t val_bytes = q4p_align128((size_t)batch * hs * sizeof(float));
    if (off + emb_bytes + 2u * key_bytes + val_bytes > sizeof(g_prefill_l2)) return -3;
    float *emb_tmp   = (float *)(g_prefill_l2 + off); off += emb_bytes;
    float *key_buf   = (float *)(g_prefill_l2 + off); off += key_bytes;
    float *key_n_tmp = (float *)(g_prefill_l2 + off); off += key_bytes;
    float *val_tmp   = (float *)(g_prefill_l2 + off);

    q4p_hvx_copy_bytes(emb_tmp, emb_all, (size_t)batch * emb_dim * sizeof(float));

    const uint8_t *key_qs = slab + P->key_qs_off;
    const uint16_t *key_sc = (const uint16_t *)(slab + P->key_sc_off);
    const uint8_t *val_qs = slab + P->val_qs_off;
    const uint16_t *val_sc = (const uint16_t *)(slab + P->val_sc_off);

    uint32_t act_prepped = (uint32_t)q4p_hmx_try_prep_act(use_hmx, emb_tmp, batch, emb_dim);
    uint32_t key_ok = act_prepped ? (uint32_t)q4p_hmx_try_mat_gemm_b(
        use_hmx, MAT_DTYPE_Q4_G32, 0u, 0u,
        key_qs, NULL, key_sc, hc_hs, emb_dim, batch, key_buf
    ) : 0u;
    uint32_t val_ok = act_prepped ? (uint32_t)q4p_hmx_try_mat_gemm_b(
        use_hmx, MAT_DTYPE_Q4_G32, 0u, 0u,
        val_qs, NULL, val_sc, hs, emb_dim, batch, val_tmp
    ) : 0u;
    if (!key_ok) {
        q4p_hvx_mat_gemm_b_chunked(
            MAT_DTYPE_Q4_G32, 0u, 0u,
            key_qs, NULL, key_sc,
            emb_tmp, hc_hs, emb_dim, batch, key_buf
        );
    }
    if (!val_ok) {
        q4p_hvx_mat_gemm_b_chunked(
            MAT_DTYPE_Q4_G32, 0u, 0u,
            val_qs, NULL, val_sc,
            emb_tmp, hs, emb_dim, batch, val_tmp
        );
    }
#if AEGON_HMX_ACTIVE
    if (act_prepped) {
        hmx_invalidate_act_cache();
    }
#endif

    q4p_dispatch_hc_norm_b(
        key_buf, (const float *)(slab + P->norm_key_off), key_n_tmp,
        batch, hs, hc, P->eps
    );

    q4p_hvx_copy_bytes(key_n_out, key_n_tmp, (size_t)batch * hc_hs * sizeof(float));
    q4p_hvx_copy_bytes(val_out, val_tmp, (size_t)batch * hs * sizeof(float));
    return 0;
}

static int op_run_qwen4_prefill_step(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 1 || n_out < 1) return -1;
    const qwen4_prefill_desc_t *D = (const qwen4_prefill_desc_t *)pra[0].buf.pv;

    if (D->op_code == 2u) {
        if (D->flags == 0u) {
            g_q4_dbg_enabled = 0u;
            return 0;
        } else if (D->flags == 1u) {
            if (D->hc != 0u) __builtin_memset(g_q4_dbg_log, 0, sizeof(g_q4_dbg_log));
            g_q4_dbg_tok = D->batch;
            g_q4_dbg_layer = D->hs;
            g_q4_dbg_enabled = 1u;
            return 0;
        } else if (D->flags == 2u) {
            uint32_t n_layers = D->hs;
            if (n_layers > Q4_DBG_MAX_LAYERS) n_layers = Q4_DBG_MAX_LAYERS;
            size_t bytes = (size_t)n_layers * Q4_DBG_MAX_TOKS * Q4_DBG_NUM_STAGES * sizeof(qwen4_dbg_entry_t);
            if (pra[n_in].buf.nLen < bytes) return -3;
            __builtin_memcpy(pra[n_in].buf.pv, g_q4_dbg_log, bytes);
            return 0;
        } else if (D->flags == 3u) {
            const uint8_t *src = (const uint8_t *)(uintptr_t)D->gate_bytes;
            size_t bytes = (size_t)D->up_bytes;
            if (src == NULL || pra[n_in].buf.nLen < bytes) return -3;
            __builtin_memcpy(pra[n_in].buf.pv, src, bytes);
            return 0;
        } else if (D->flags == 4u) {
            if (n_in < 2u) return -1;
            uint8_t *dst = (uint8_t *)(uintptr_t)D->gate_bytes;
            size_t bytes = (size_t)D->up_bytes;
            if (dst == NULL || pra[1].buf.nLen < bytes) return -3;
            __builtin_memcpy(dst, pra[1].buf.pv, bytes);
            return 0;
        } else if (D->flags == 5u) {
            if (pra[n_in].buf.nLen < sizeof(g_q4_step_ticks)) return -3;
            __builtin_memcpy(pra[n_in].buf.pv, g_q4_step_ticks, sizeof(g_q4_step_ticks));
            __builtin_memset(g_q4_step_ticks, 0, sizeof(g_q4_step_ticks));
            return 0;
        } else if (D->flags == 6u) {
            if (n_in < 2u || pra[1].buf.nLen < sizeof(aegon_aux_tap_cfg_t)) return -3;
            const aegon_aux_tap_cfg_t *cfg = (const aegon_aux_tap_cfg_t *)pra[1].buf.pv;
            if (cfg->num_taps > AEGON_AUX_TAP_MAX_LAYERS) return -2;
            if (cfg->num_taps == 0u || cfg->tap_buf_dsp_va == 0u) {
                __builtin_memset(&g_aux_tap, 0, sizeof(g_aux_tap));
            } else {
                g_aux_tap = *cfg;
            }
            return 0;
        } else if (D->flags == 7u) {
            return op_replay_qwen4_deltanet(pra, n_in, n_out);
        } else if (D->flags == 8u) {
            if (D->batch == 1u) {
                __builtin_memset(g_q4p_prof_ticks, 0, sizeof(g_q4p_prof_ticks));
                g_q4p_prof_enabled = 1u;
                return 0;
            }
            if (pra[n_in].buf.nLen < sizeof(g_q4p_prof_ticks)) return -3;
            __builtin_memcpy(pra[n_in].buf.pv, g_q4p_prof_ticks, sizeof(g_q4p_prof_ticks));
            __builtin_memset(g_q4p_prof_ticks, 0, sizeof(g_q4p_prof_ticks));
            if (D->batch == 0u) g_q4p_prof_enabled = 0u;
            return 0;
        } else if (D->flags == 9u) {
            size_t bytes = (size_t)D->up_bytes;
            if (bytes > (size_t)Q4P_BIG_MAX_B * 8192u * sizeof(float)) return -2;
            uint8_t *hs_buf = g_prefill_l2 + Q4P_OFF_H_STREAMS;
            if (D->batch == 0u) {
                if (pra[n_in].buf.nLen < bytes) return -3;
                __builtin_memcpy(pra[n_in].buf.pv, hs_buf, bytes);
                return 0;
            } else if (D->batch == 1u) {
                if (n_in < 2u || pra[1].buf.nLen < bytes) return -3;
                __builtin_memcpy(hs_buf, pra[1].buf.pv, bytes);
                return 0;
            }
            return -4;
        }
        return -4;
    }

    if (n_in < 2 || n_out < 2) return -1;
    uint32_t batch = D->batch;
    uint32_t max_b = (D->op_code == 3u || D->op_code == 4u || D->op_code == 5u) ? Q4P_BIG_MAX_B : Q4_PREFILL_MAX_B;
    if (batch == 0u || batch > max_b) return -2;

    int locked = 0;
    locked = hvx_enter();
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();

    int rc = 0;
    uint64_t stat2 = 0;
    uint64_t stat3 = 0;

    if (D->op_code == 0u) {
        if (n_in < 3) {
            hvx_leave(locked);
            return -1;
        }
        const float *aux_all = (const float *)pra[1].buf.pv;
        const float *h_in = (const float *)pra[2].buf.pv;
        qwen4_route_out_t *ro_b = (qwen4_route_out_t *)pra[n_in].buf.pv;
        g_q4p_fitq_a8_ready = 0u;
        rc = q4p_run_trunk_batch(D, aux_all, h_in, ro_b);
        if (rc == 0 && (D->flags & 2u) && n_out >= 3u) {
            size_t mixed_bytes = (size_t)batch * (size_t)D->hs * sizeof(float);
            if (pra[n_in + 2u].buf.nLen >= mixed_bytes) {
                const float *mixed_in_b = (const float *)(g_prefill_l2 + Q4P_OFF_MIXED_IN);
                __builtin_memcpy(pra[n_in + 2u].buf.pv, mixed_in_b, mixed_bytes);
            }
        }
        stat2 = batch;
    } else if (D->op_code == 1u) {
        const qwen4_exp_group_t *groups = (const qwen4_exp_group_t *)pra[1].buf.pv;
        rc = q4p_run_moe_group_batch(D, groups, &stat3);
        stat2 = D->n_groups;
        if (rc == 0 && (D->flags & 16u)) {
            qwen4_route_out_t *ro_b = (qwen4_route_out_t *)pra[n_in].buf.pv;
            g_q4p_fitq_a8_ready = 0u;
            rc = q4p_run_trunk_batch(D, g_q4p_aux_b, NULL, ro_b);
            if (rc == 0 && (D->flags & 32u) && n_out >= 3u) {
                size_t mixed_bytes = (size_t)batch * (size_t)D->hs * sizeof(float);
                if (pra[n_in + 2u].buf.nLen >= mixed_bytes) {
                    const float *mixed_in_b = (const float *)(g_prefill_l2 + Q4P_OFF_MIXED_IN);
                    __builtin_memcpy(pra[n_in + 2u].buf.pv, mixed_in_b, mixed_bytes);
                }
            }
        } else if (rc == 0 && (D->flags & 4u)) {
            float *h_out = (float *)pra[n_in].buf.pv;
            const float *h_streams_b = (const float *)(g_prefill_l2 + Q4P_OFF_H_STREAMS);
            __builtin_memcpy(h_out, h_streams_b, (size_t)batch * D->hc * D->hs * sizeof(float));
        }
    } else if (D->op_code == 3u) {
        if (n_in < 3) {
            hvx_leave(locked);
            return -1;
        }
        uint32_t big_b = D->gate_bytes;
        uint32_t sub_off = D->up_bytes;
        uint32_t is_g64   = (D->flags & 8u) != 0u;
        uint32_t is_q3    = (D->flags & Q4P_FLAG_IS_Q3G32) != 0u;
        uint32_t is_mixed = (D->flags & Q4P_FLAG_MIXED_DTYPE) != 0u;
        uint32_t is_fitq  = (D->flags & Q4P_FLAG_FITQ) != 0u;
        uint32_t fused_big = (is_fitq && sub_off == 0u && batch == big_b && big_b > Q4P_TRUNK_MAX_SUB_B) ? 1u : 0u;
        if (big_b == 0u || big_b > Q4P_BIG_MAX_B || (!fused_big && (batch > Q4P_TRUNK_MAX_SUB_B || sub_off + batch > big_b))) {
            hvx_leave(locked);
            return -2;
        }
        if (is_fitq && sub_off == 0u) g_q4p_fitq_a8_ready = 0u;
        q4p_layout_t big_lay;
        rc = q4p_big_layout_ex(big_b, D->hs, D->hc, is_mixed, is_fitq, &big_lay);
        if (rc == 0 && fused_big) {
            uint32_t hc_hs = D->hc * D->hs;
            if (pra[1].buf.nLen < (size_t)big_b * 128u * sizeof(float)
                || pra[n_in].buf.nLen < (size_t)big_b * sizeof(qwen4_route_out_t)
                || ((D->flags & 1u) && pra[2].buf.nLen < (size_t)big_b * hc_hs * sizeof(float))) {
                rc = -3;
            } else {
                const float *aux_all = (const float *)pra[1].buf.pv;
                const float *h_in = (const float *)pra[2].buf.pv;
                qwen4_route_out_t *ro_b = (qwen4_route_out_t *)pra[n_in].buf.pv;
                uint32_t want_la_out = ((D->flags & 2u) && n_out >= 3u
                    && pra[n_in + 2u].buf.nLen >= (size_t)big_b * (size_t)D->hs * sizeof(float)) ? 1u : 0u;
                float *la_out = want_la_out ? (float *)pra[n_in + 2u].buf.pv : NULL;
                size_t scratch_off = big_lay.scratch_off + q4p_align128((size_t)big_b * D->hs * 4u);
                if (scratch_off >= sizeof(g_prefill_l2)) {
                    rc = -3;
                } else {
                    for (uint32_t s_off = 0u; s_off < big_b; s_off += Q4P_TRUNK_MAX_SUB_B) {
                        uint32_t sb = big_b - s_off;
                        if (sb > Q4P_TRUNK_MAX_SUB_B) sb = Q4P_TRUNK_MAX_SUB_B;
                        qwen4_prefill_desc_t sD = *D;
                        sD.batch = sb;
                        sD.up_bytes = s_off;
                        sD.layer.pos = D->layer.pos + s_off;
                        q4p_layout_t sub_lay;
                        sub_lay.h_streams_b = big_lay.h_streams_b + (size_t)s_off * hc_hs;
                        sub_lay.mixed_in_b  = big_lay.mixed_in_b + (size_t)s_off * D->hs;
                        sub_lay.shexp_out_b = big_lay.shexp_out_b + (size_t)s_off * D->hs;
                        sub_lay.ffn_inj_b   = big_lay.ffn_inj_b + (size_t)s_off * D->hc;
                        sub_lay.q2g_table   = big_lay.q2g_table;
                        sub_lay.q3g_table   = NULL;
                        sub_lay.scratch_off = scratch_off;
                        const float *h_in_s = (D->flags & 1u) ? (h_in + (size_t)s_off * hc_hs) : NULL;
                        rc = q4p_run_trunk_batch_into_ex(
                            &sD,
                            aux_all + (size_t)s_off * 128u,
                            h_in_s,
                            ro_b + s_off,
                            &sub_lay,
                            0u
                        );
                        if (rc != 0) break;
                        if (want_la_out) {
                            __builtin_memcpy(
                                la_out + (size_t)s_off * D->hs,
                                sub_lay.mixed_in_b,
                                (size_t)sb * (size_t)D->hs * sizeof(float)
                            );
                        }
                    }
                }
            }
        } else if (rc == 0) {
            q4p_layout_t sub_lay;
            sub_lay.h_streams_b = big_lay.h_streams_b + (size_t)sub_off * D->hc * D->hs;
            sub_lay.mixed_in_b  = is_fitq ? (big_lay.mixed_in_b + (size_t)sub_off * D->hs) : big_lay.mixed_in_b;
            sub_lay.shexp_out_b = big_lay.shexp_out_b + (size_t)sub_off * D->hs;
            sub_lay.ffn_inj_b   = big_lay.ffn_inj_b + (size_t)sub_off * D->hc;
            sub_lay.q2g_table   = is_fitq ? big_lay.q2g_table : (big_lay.q2g_table + (size_t)sub_off * Q4P_Q2G_TOK_STRIDE);
            sub_lay.q3g_table   = (!is_fitq && big_lay.q3g_table) ? (big_lay.q3g_table + (size_t)sub_off * Q4P_Q3G_TOK_STRIDE) : NULL;
            sub_lay.scratch_off = big_lay.scratch_off + q4p_align128((size_t)(is_fitq ? big_b : batch) * D->hs * 4u);
            if (sub_lay.scratch_off >= sizeof(g_prefill_l2)) {
                rc = -3;
            } else {
                const float *aux_all = (const float *)pra[1].buf.pv;
                const float *h_in = (const float *)pra[2].buf.pv;
                qwen4_route_out_t *ro_b = (qwen4_route_out_t *)pra[n_in].buf.pv;
                uint32_t single_pass = (sub_off == 0u && batch == big_b && batch > Q4_PREFILL_MAX_B) ? 1u : 0u;
                rc = q4p_run_trunk_batch_into_ex(D, aux_all, h_in, ro_b, &sub_lay, single_pass);
                if (rc == 0) {
                    if (!is_fitq) {
                        uint64_t q_t0 = __builtin_expect(g_q4p_prof_enabled, 0) ? read_utimer() : 0u;
                        q4p_quant_q2g_rows(
                            sub_lay.mixed_in_b, batch, D->hs, D->exps_had_log2,
                            is_g64, is_q3, is_mixed, sub_lay.q2g_table, sub_lay.q3g_table
                        );
                        if (__builtin_expect(g_q4p_prof_enabled, 0)) {
                            g_q4p_prof_ticks[Q4PT_MOE_QUANT] += read_utimer() - q_t0;
                        }
                    }
                    if ((D->flags & 2u) && n_out >= 3u) {
                        size_t mixed_bytes = (size_t)batch * (size_t)D->hs * sizeof(float);
                        if (pra[n_in + 2u].buf.nLen >= mixed_bytes) {
                            __builtin_memcpy(pra[n_in + 2u].buf.pv, sub_lay.mixed_in_b, mixed_bytes);
                        }
                    }
                }
            }
        }
        stat2 = batch;
    } else if (D->op_code == 4u) {
        uint32_t is_mixed = (D->flags & Q4P_FLAG_MIXED_DTYPE) != 0u;
        uint32_t is_fitq  = (D->flags & Q4P_FLAG_FITQ) != 0u;
        q4p_layout_t big_lay;
        rc = q4p_big_layout_ex(batch, D->hs, D->hc, is_mixed, is_fitq, &big_lay);
        if (rc == 0) {
            const qwen4_exp_group_t *groups = (const qwen4_exp_group_t *)pra[1].buf.pv;
            rc = q4p_run_moe_group_batch_into(D, groups, &stat3, &big_lay);
            stat2 = D->n_groups;
            if (rc == 0 && (D->flags & 4u)) {
                float *h_out = (float *)pra[n_in].buf.pv;
                __builtin_memcpy(h_out, big_lay.h_streams_b, (size_t)batch * D->hc * D->hs * sizeof(float));
            }
        }
    } else if (D->op_code == 5u) {
        if (n_in < 3u || n_out < 3u) {
            hvx_leave(locked);
            return -1;
        }
        if (pra[1].buf.nLen < sizeof(qwen4_ple_proj_desc_t)) {
            rc = -3;
        } else {
            const qwen4_ple_proj_desc_t *P = (const qwen4_ple_proj_desc_t *)pra[1].buf.pv;
            if (!qwen4_ple_proj_desc_ok(P)) {
                rc = -2;
            } else {
                uint32_t hc_hs = P->hc * P->hs;
                uint32_t emb_dim = P->emb_dim;
                if (pra[2].buf.nLen < (size_t)batch * emb_dim * sizeof(float)
                    || pra[n_in].buf.nLen < (size_t)batch * hc_hs * sizeof(float)
                    || pra[n_in + 2u].buf.nLen < (size_t)batch * P->hs * sizeof(float)) {
                    rc = -3;
                } else {
                    const float *emb_all = (const float *)pra[2].buf.pv;
                    float *key_n_out = (float *)pra[n_in].buf.pv;
                    float *val_out = (float *)pra[n_in + 2u].buf.pv;
                    uint32_t use_hmx = (D->flags & Q4P_FLAG_TRUNK_HMX) != 0u;
                    for (uint32_t s_off = 0u; s_off < batch; s_off += Q4P_TRUNK_MAX_SUB_B) {
                        uint32_t sb = batch - s_off;
                        if (sb > Q4P_TRUNK_MAX_SUB_B) sb = Q4P_TRUNK_MAX_SUB_B;
                        rc = run_qwen4_ple_proj_batch(
                            P,
                            emb_all + (size_t)s_off * emb_dim,
                            sb,
                            use_hmx,
                            key_n_out + (size_t)s_off * hc_hs,
                            val_out + (size_t)s_off * P->hs
                        );
                        if (rc != 0) break;
                    }
                    stat2 = batch;
                }
            }
        }
    } else {
        rc = -4;
    }

    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    if (__builtin_expect(g_q4p_prof_enabled, 0)) {
        g_q4p_prof_ticks[Q4PT_DSP_TOTAL] += t1 - t0;
        g_q4p_prof_ticks[Q4PT_DSP_CALLS] += 1u;
        if (rc == 0 && (D->op_code == 1u || D->op_code == 4u) && (D->flags & 2u)) {
            g_q4p_prof_ticks[Q4PT_DSP_LAYERS] += 1u;
            g_q4p_prof_ticks[Q4PT_DSP_TOKENS] += batch;
        }
    }
    hvx_leave(locked);

    uint64_t *stats = (uint64_t *)pra[n_in + 1].buf.pv;
    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = stat2;
    stats[3] = stat3;
    return rc;
}
