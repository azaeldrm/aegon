static uint32_t g_q4_cur_std_res = 0u;

static inline uint32_t qwen4_kv_fmt_from_flags(uint32_t lflags) {
    if (lflags & Q4_LAYER_FLAG_KV_Q8) return KV_FMT_Q8;
    if (lflags & Q4_LAYER_FLAG_KV_FP16) return KV_FMT_F16;
    return KV_FMT_F32;
}

typedef struct {
    uint32_t top_idx[16];
    float    top_w[16];
} qwen4_route_out_t;
_Static_assert(sizeof(qwen4_route_out_t) == 128u, "qwen4_route_out_t ABI size mismatch with Rust Qwen4RouteOut");
_Static_assert(__builtin_offsetof(qwen4_route_out_t, top_w) == 64u, "qwen4_route_out_t top_w offset mismatch");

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
    uint32_t exps_had_log2;
    uint32_t total_top_k;
    uint32_t exp_dsp_va[16];
    float    top_w[16];
    uint8_t  exp_slot[16];
    qwen4_layer_desc_t next_layer;
} qwen4_moe_step_desc_t;
_Static_assert(sizeof(qwen4_moe_step_desc_t) == 508, "qwen4_moe_step_desc_t ABI size mismatch with Rust Qwen4MoeStepDesc");
_Static_assert(__builtin_offsetof(qwen4_moe_step_desc_t, exp_dsp_va) == 52u, "qwen4_moe_step_desc_t exp_dsp_va offset mismatch");
_Static_assert(__builtin_offsetof(qwen4_moe_step_desc_t, top_w) == 116u, "qwen4_moe_step_desc_t top_w offset mismatch");
_Static_assert(__builtin_offsetof(qwen4_moe_step_desc_t, exp_slot) == 180u, "qwen4_moe_step_desc_t exp_slot offset mismatch");
_Static_assert(__builtin_offsetof(qwen4_moe_step_desc_t, next_layer) == 196u, "qwen4_moe_step_desc_t next_layer offset mismatch");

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

#define Q4_EXP_MODE_FITQ 8u

static int qwen4_moe_step_desc_ok(const qwen4_moe_step_desc_t *D) {
    if (D->top_k > 16u || D->total_top_k > 16u || D->hs > 2048u || D->hc > 4u || D->inter > 2048u) return 0;
    if (D->gate_is_q4k > Q4_EXP_MODE_FITQ) return 0;
    for (uint32_t k = 0; k < D->top_k; k++) if (D->exp_slot[k] >= 16u) return 0;
    if (D->has_next_layer && !qwen4_layer_desc_ok(&D->next_layer)) return 0;
    if (D->top_k > 0u) {
        if (D->gate_is_q4k <= 1u) {
            if (D->hs == 0u || (D->hs & 255u) != 0u) return 0;
            if (D->inter == 0u || D->inter > 512u || (D->inter & 255u) != 0u) return 0;
        } else if (D->gate_is_q4k <= 5u) {
            if (D->hs == 0u || (D->hs & 511u) != 0u) return 0;
            if (D->inter == 0u || D->inter > 1024u || (D->inter & 511u) != 0u) return 0;
            if (D->gate_is_q4k == 5u) {
                for (uint32_t k = 0; k < D->top_k; k++) {
                    if (aegon_exp_dtype_at(D->up_is_q4k, k) > AEGON_EXP_DTYPE_Q3_G32) return 0;
                }
            }
        } else if (D->gate_is_q4k == Q4_EXP_MODE_FITQ) {
            if (D->hs == 0u || (D->hs & 15u) != 0u) return 0;
            if (D->inter == 0u || (D->inter & 15u) != 0u) return 0;
        } else {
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

static inline int q4_dispatch_single_token_experts(const qwen4_moe_step_desc_t *D) {
    uint32_t top_k = D->top_k;
    uint32_t hs = D->hs;
    if (D->gate_is_q4k == Q4_EXP_MODE_FITQ) {
        g_ctx.q2k_job.top_k = top_k;
        g_ctx.q2k_job.hs = hs;
        g_ctx.q2k_job.inter = D->inter;
        g_ctx.q2k_job.gate_bytes = D->gate_bytes;
        g_ctx.q2k_job.up_bytes = D->up_bytes;
        g_ctx.q2k_job.gate_is_q4k = D->gate_is_q4k;
        g_ctx.q2k_job.up_is_q4k = 0u;
        g_ctx.q2k_job.down_is_q4k = 0u;
        g_ctx.q2k_job.exps_had_log2 = 0u;
        g_ctx.q2k_job.exp_out_base = g_q4_exp_out[0];
        g_ctx.q2k_job.exp_w_base = g_q4_exp_w;
        for (uint32_t k = 0; k < top_k; k++) {
            g_ctx.q2k_job.exp_dsp_va[k] = D->exp_dsp_va[k];
            g_ctx.q2k_job.top_w[k] = D->top_w[k];
            g_ctx.q2k_job.exp_slot[k] = D->exp_slot[k];
        }
        uint32_t shared_gu = fitq_shared_gu_check_single(&g_ctx.q2k_job);
        if (shared_gu) {
            const uint8_t *r0 = (const uint8_t *)(uintptr_t)D->exp_dsp_va[0];
            const fitq_expert_hdr_t *h0 = (const fitq_expert_hdr_t *)r0;
            const uint32_t *s0 = ((const uint32_t *)r0) + h0->gu_in_signs_off_w;
            fitq_thr_ws_t ws;
            fitq_bind_thr_ws(0u, &ws);
            uint8_t *sh_base = g_l2_scratch + FITQ_SHARED_GU_OFF;
            fitq_fwht_transform_f32(g_q4_mixed_in, ws.x_rot, hs, h0->gu_rot_in, s0, 0u, 1u);
            fitq_a8_quant_generic(
                ws.x_rot, hs,
                (int8_t *)(sh_base + 0u),
                (float *)(sh_base + 2048u),
                (int32_t *)(sh_base + 2176u)
            );
            g_ctx.q2k_job.up_is_q4k = 1u;
        }
        __atomic_store_n(&g_ctx.q2g_batch_job.next_group, 0u, __ATOMIC_RELAXED);
        g_ctx.job_kind = JOB_KIND_FITQ_EXPERTS;
        dispatch_current_job();
        return 0;
    }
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

static uint32_t dsp_hc_mix(
    const float *h_streams,
    const uint8_t *slab,
    uint32_t norm_off,
    uint32_t down_qs_off, uint32_t down_sc_off,
    uint32_t up_qs_off, uint32_t up_sc_off,
    uint32_t hs, uint32_t hc, uint32_t lr, float eps,
    float *hc_norm_buf, float *down_buf, float *up_buf,
    float *mixed_out, float *inj_out,
    float *h_streams_mut, const float *inject_src, const float *inject_w,
    uint32_t want_quant_q4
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
        g_ctx.hc_nq_job.h_streams_mut = h_streams_mut;
        g_ctx.hc_nq_job.inject_src = inject_src;
        g_ctx.hc_nq_job.inject_w = inject_w;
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
    if (g_q4_trunk_fuse && g_q4_short_fast && lr == 256u && hc <= 4u && (hs & 255u) == 0u) {
        dispatch_hc_up_mix_quant(
            slab + up_qs_off, (const uint16_t *)(slab + up_sc_off),
            hc_norm_buf, mixed_out, hs, hc, inv_hc, want_quant_q4
        );
        q4_step_done(Q4T_HC_UP);
        q4_step_done(Q4T_HC_MIX);
        return want_quant_q4;
    }
    dispatch_q4_gemv_maybe_udma(slab + up_qs_off, (const uint16_t *)(slab + up_sc_off), hc_hs, lr, 0, up_buf);
    q4_step_done(Q4T_HC_UP);

    dispatch_hc_sigmoid_mix(up_buf, hc_norm_buf, mixed_out, hs, hc, inv_hc);
    q4_step_done(Q4T_HC_MIX);
    return 0u;
}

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
    g_q4_cur_std_res = std_res;
    float eps = L->rms_norm_eps;
    float attn_scale = (L->attention_scale > 0.0f) ? L->attention_scale : (1.0f / dsp_sqrtf((float)hd));
    const float *cos_t = aux + 0;
    const float *sin_t = aux + 64;

    uint8_t *vbase = g_l2_scratch;
    float *hc_norm_buf   = (float *)(vbase +   0u * 1024u);
    float *hc_up_buf     = (float *)(vbase +  32u * 1024u);
    float *sublayer_out  = (float *)(vbase +  64u * 1024u);
    float *qkv_gate_buf  = (float *)(vbase +  72u * 1024u);
    float *conv_out      = (float *)(vbase + 120u * 1024u);
    float *attn_out      = (float *)(vbase + 152u * 1024u);
    float *k_buf         = (float *)(vbase + 168u * 1024u);
    float *v_buf         = (float *)(vbase + 176u * 1024u);
    float *shexp_gate    = (float *)(vbase + 184u * 1024u);
    float *shexp_up      = (float *)(vbase + 192u * 1024u);
    float *head_tmp      = (float *)(vbase + 200u * 1024u);
    float *down_buf      = (float *)(vbase + 204u * 1024u);
    float *router_logits = (float *)(vbase + 208u * 1024u);
    float *scores        = (float *)(vbase + 224u * 1024u);
    _Static_assert(224u * 1024u + 256u * 1024u <= sizeof(g_l2_scratch), "Qwen4 trunk scratch exceeds g_l2_scratch");
    float beta_alpha[64], attn_inj[4];

    g_q4_step_last = read_utimer();
    g_q4_step_ticks[Q4T_LAYERS]++;

    uint32_t md = L->mat_dtypes;
    uint32_t hp = L->had_log2_pack;
    uint32_t in_qmask = qmask_for_mat(mat_dtype_at(md, 0u), mat_is_striped(md, 0u));
    if (L->is_full_attn) {
        in_qmask |= qmask_for_mat(mat_dtype_at(md, 1u), mat_is_striped(md, 1u));
        in_qmask |= qmask_for_mat(mat_dtype_at(md, 2u), mat_is_striped(md, 2u));
    }
    uint32_t want_attn_q4 = (in_qmask == QMASK_Q4 && had_at(hp, 0u) == 0u) ? 1u : 0u;
    uint32_t attn_mixed_quant = 0u;

    if (std_res) {
        if (g_q4_trunk_fuse && want_attn_q4 && (hs & 255u) == 0u) {
            dispatch_norm_res_quant_ex(
                g_q4_h_streams, NULL, NULL,
                (const float *)(slab + L->hc_attn_norm_off), g_q4_mixed_in,
                eps, 1.0f, hs, QMASK_Q4, 0u
            );
            attn_mixed_quant = 1u;
        } else {
            dsp_rmsnorm(g_q4_h_streams, (const float *)(slab + L->hc_attn_norm_off), hs, eps, g_q4_mixed_in);
        }
        attn_inj[0] = 1.0f;
        q4_step_done(Q4T_HC_MIX);
    } else {
        attn_mixed_quant = dsp_hc_mix(
            g_q4_h_streams, slab,
            L->hc_attn_norm_off,
            L->hc_attn_down_qs_off, L->hc_attn_down_sc_off,
            L->hc_attn_up_qs_off, L->hc_attn_up_sc_off,
            hs, hc, lr, eps,
            hc_norm_buf, down_buf, hc_up_buf,
            g_q4_mixed_in, attn_inj,
            NULL, NULL, NULL,
            want_attn_q4
        );
        aegon_aux_tap_record_b1(g_q4_cur_layer_idx, g_q4_mixed_in, hs);
    }
    if (__builtin_expect(g_q4_dbg_enabled, 0)) {
        q4_dbg_record_f32(g_q4_dbg_layer, g_q4_dbg_tok, 0u, g_q4_mixed_in, hs);
    }
    if (!attn_mixed_quant) {
        dispatch_quant_act_ex(g_q4_mixed_in, hs, in_qmask, had_at(hp, 0u));
    }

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
        uint32_t qkv_total = qkv_dim + inner;
        uint32_t qkv_chunk = (qkv_total + g_ctx.n_threads - 1u) / g_ctx.n_threads;
        const float *ba_f32 = (const float *)(slab + L->beta_alpha_f32_off);
        if (g_q4_trunk_fuse
            && mat_dtype_at(md, 0u) == MAT_DTYPE_Q4_G32
            && (qkv_dim & 31u) == 0u
            && (qkv_total & 31u) == 0u
            && (qkv_chunk & 31u) == 0u
            && (hs & 255u) == 0u
            && (((uintptr_t)ba_f32) & 127u) == 0u) {
            dispatch_q4_dn_qkv_beta_conv(
                slab + L->qkv_gate_qs_off, (const uint16_t *)(slab + L->qkv_gate_sc_off),
                qkv_total, qkv_dim, hs,
                qkv_gate_buf,
                (const float *)(slab + L->ssm_conv1d_off),
                (float *)(state_buf + L->state_conv_off),
                conv_out,
                ba_f32, g_q4_mixed_in, beta_alpha, 2u * n_vh
            );
            q4_step_done(Q4T_QKV);
            q4_step_done(Q4T_BETA);
            q4_step_done(Q4T_CONV);
        } else {
            dispatch_mat_gemv(
                mat_dtype_at(md, 0u),
                slab + L->qkv_gate_qs_off, slab + L->qkv_gate_hi_off, (const uint16_t *)(slab + L->qkv_gate_sc_off),
                qkv_total, hs, qkv_gate_buf
            );
            q4_step_done(Q4T_QKV);
            dispatch_f32_gemv(
                ba_f32, NULL,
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
        }

        uint32_t out_dt = mat_dtype_at(md, 3u);
        uint32_t fuse_dn_quant = (g_q4_trunk_fuse
            && out_dt == MAT_DTYPE_Q4_G32
            && had_at(hp, 1u) == 0u
            && d_k == 128u
            && d_v == 128u
            && (n_vh % g_ctx.n_threads) == 0u
            && ((n_vh / g_ctx.n_threads) & 1u) == 0u) ? 1u : 0u;
        g_ctx.job_kind = fuse_dn_quant ? JOB_KIND_DELTANET_QUANT : JOB_KIND_DELTANET;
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

        if (!fuse_dn_quant) {
            dispatch_quant_act_ex(attn_out, inner, qmask_for_dtype(out_dt), had_at(hp, 1u));
        }
        dispatch_mat_gemv(
            out_dt,
            slab + L->ssm_out_qs_off, slab + L->ssm_out_hi_off, (const uint16_t *)(slab + L->ssm_out_sc_off),
            hs, inner, sublayer_out
        );
        q4_step_done(Q4T_SSM_OUT);
    } else {
        float *q_gate_buf = qkv_gate_buf;
        float *q_buf = conv_out;
        float *gate_attn_buf = conv_out + q_dim;
        const float *q_nw = qk_norm ? (const float *)(slab + L->q_norm_off) : NULL;
        const float *k_nw = qk_norm ? (const float *)(slab + L->k_norm_off) : NULL;

        if (g_q4_trunk_fuse
            && mat_dtype_at(md, 0u) == MAT_DTYPE_Q4_G32 && !mat_is_striped(md, 0u)
            && mat_dtype_at(md, 1u) == MAT_DTYPE_Q4_G32 && !mat_is_striped(md, 1u)
            && mat_dtype_at(md, 2u) == MAT_DTYPE_Q4_G32 && !mat_is_striped(md, 2u)
            && (hs & 255u) == 0u) {
            dispatch_q4_gemv_multi3(
                slab + L->q_qs_off, (const uint16_t *)(slab + L->q_sc_off), gated_attn ? (q_dim * 2u) : q_dim, gated_attn ? q_gate_buf : q_buf,
                slab + L->k_qs_off, (const uint16_t *)(slab + L->k_sc_off), kv_dim, k_buf,
                slab + L->v_qs_off, (const uint16_t *)(slab + L->v_sc_off), kv_dim, v_buf,
                hs
            );
        } else {
            dispatch_mat_gemv_ex(
                mat_dtype_at(md, 0u), mat_is_striped(md, 0u),
                slab + L->q_qs_off, slab + L->q_hi_off, (const uint16_t *)(slab + L->q_sc_off),
                gated_attn ? (q_dim * 2u) : q_dim, hs, gated_attn ? q_gate_buf : q_buf
            );
            dispatch_mat_gemv_ex(mat_dtype_at(md, 1u), mat_is_striped(md, 1u), slab + L->k_qs_off, slab + L->k_hi_off, (const uint16_t *)(slab + L->k_sc_off), kv_dim, hs, k_buf);
            dispatch_mat_gemv_ex(mat_dtype_at(md, 2u), mat_is_striped(md, 2u), slab + L->v_qs_off, slab + L->v_hi_off, (const uint16_t *)(slab + L->v_sc_off), kv_dim, hs, v_buf);
        }
        q4_step_done(Q4T_ATTN_QKV);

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

        uint32_t out_dt = mat_dtype_at(md, 3u), out_st = mat_is_striped(md, 3u);
        uint32_t attn_out_quant = 0u;
        if (g_q4_trunk_fuse) {
            attn_out_quant = (out_dt == MAT_DTYPE_Q4_G32
                && !out_st
                && had_at(hp, 1u) == 0u
                && attn_can_quant_out_q4(&g_ctx.attn_job, g_ctx.n_threads)) ? 1u : 0u;
            g_ctx.job_kind = JOB_KIND_ATTN_PREP_QUANT;
            g_ctx.attn_pq_job.q_src = gated_attn ? q_gate_buf : q_buf;
            g_ctx.attn_pq_job.q_dst = q_buf;
            g_ctx.attn_pq_job.gate_dst = gate_attn_buf;
            g_ctx.attn_pq_job.q_nw = q_nw;
            g_ctx.attn_pq_job.cos_t = cos_t;
            g_ctx.attn_pq_job.sin_t = sin_t;
            g_ctx.attn_pq_job.rotary_dim = rotary_dim;
            g_ctx.attn_pq_job.eps = eps;
            g_ctx.attn_pq_job.gated = gated_attn;
            g_ctx.attn_pq_job.quant_out_q4 = attn_out_quant;
            dispatch_current_job();
            q4_step_done(Q4T_ATTN);
        } else {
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
            g_ctx.job_kind = JOB_KIND_ATTN;
            dispatch_current_job();
            q4_step_done(Q4T_ATTN);
        }

        if (!attn_out_quant) {
            dispatch_quant_act_ex(attn_out, q_dim, qmask_for_mat(out_dt, out_st), had_at(hp, 1u));
        }
        dispatch_mat_gemv_ex(out_dt, out_st, slab + L->o_qs_off, slab + L->o_hi_off, (const uint16_t *)(slab + L->o_sc_off), hs, q_dim, sublayer_out);
        q4_step_done(Q4T_ATTN_OUT);
    }

    if (__builtin_expect(g_q4_dbg_enabled, 0)) {
        q4_dbg_record_f32(g_q4_dbg_layer, g_q4_dbg_tok, 1u, sublayer_out, hs);
    }
    uint32_t sg_dt = mat_dtype_at(md, 4u), sg_st = mat_is_striped(md, 4u);
    uint32_t su_dt = mat_dtype_at(md, 5u), su_st = mat_is_striped(md, 5u);
    uint32_t sd_dt = mat_dtype_at(md, 6u), sd_st = mat_is_striped(md, 6u);
    uint32_t s_in_had = had_at(hp, 2u);
    uint32_t s_dn_had = had_at(hp, 3u);
    uint32_t want_ffn_q4 = (L->shexp_inter > 0u
        && sg_dt == MAT_DTYPE_Q4_G32
        && su_dt == MAT_DTYPE_Q4_G32
        && !sg_st && !su_st
        && s_in_had == 0u) ? 1u : 0u;
    uint32_t fuse_inject = (g_q4_trunk_fuse
        && !g_q4_dbg_enabled
        && (hs & 255u) == 0u
        && (std_res ? want_ffn_q4 : (hc == g_ctx.n_threads && hc * hs > 256u))) ? 1u : 0u;
    if (!fuse_inject) {
        uint32_t hs_v = hs >> 5;
        const HVX_Vector *sub_v = (const HVX_Vector *)sublayer_out;
        for (uint32_t s = 0; s < hc; s++) {
            HVX_Vector vw = hvx_splat_f32(attn_inj[s]);
            HVX_Vector *hv = (HVX_Vector *)(g_q4_h_streams + (size_t)s * hs);
            for (uint32_t v = 0; v < hs_v; v++) {
                hv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sub_v[v], vw), hv[v]));
            }
        }
        if (__builtin_expect(g_q4_dbg_enabled, 0)) {
            q4_dbg_record_f32(g_q4_dbg_layer, g_q4_dbg_tok, 2u, g_q4_h_streams, hc * hs);
        }
    }

    q4_step_done(Q4T_INJECT);

    uint32_t ffn_mixed_quant = 0u;
    if (std_res) {
        if (fuse_inject) {
            dispatch_norm_res_quant_ex(
                g_q4_h_streams, sublayer_out, NULL,
                (const float *)(slab + L->hc_ffn_norm_off), g_q4_mixed_in,
                eps, 1.0f, hs, QMASK_Q4, 0u
            );
            ffn_mixed_quant = 1u;
        } else {
            dsp_rmsnorm(g_q4_h_streams, (const float *)(slab + L->hc_ffn_norm_off), hs, eps, g_q4_mixed_in);
        }
        g_q4_ffn_inj[0] = 1.0f;
    } else {
        ffn_mixed_quant = dsp_hc_mix(
            g_q4_h_streams, slab,
            L->hc_ffn_norm_off,
            L->hc_ffn_down_qs_off, L->hc_ffn_down_sc_off,
            L->hc_ffn_up_qs_off, L->hc_ffn_up_sc_off,
            hs, hc, lr, eps,
            hc_norm_buf, down_buf, hc_up_buf,
            g_q4_mixed_in, g_q4_ffn_inj,
            fuse_inject ? g_q4_h_streams : NULL,
            fuse_inject ? sublayer_out : NULL,
            fuse_inject ? attn_inj : NULL,
            want_ffn_q4
        );
    }
    if (__builtin_expect(g_q4_dbg_enabled, 0)) {
        q4_dbg_record_f32(g_q4_dbg_layer, g_q4_dbg_tok, 3u, g_q4_mixed_in, hs);
    }

    uint32_t n_exp = L->num_experts;
    uint32_t top_k = L->top_k;
    const float *router_w = (const float *)(slab + L->router_f32_off);
    const float *r_bias = (L->router_bias_f32_off != 0u) ? (const float *)(slab + L->router_bias_f32_off) : NULL;
    uint32_t fuse_router_shexp = (g_q4_trunk_fuse
        && !g_q4_dbg_enabled
        && L->shexp_inter > 0u
        && ffn_mixed_quant
        && sg_dt == su_dt
        && sg_dt == MAT_DTYPE_Q4_G32
        && sg_st == 0u
        && su_st == 0u
        && sd_st == 0u) ? 1u : 0u;

    if (!fuse_router_shexp) {
        dispatch_f32_gemv(router_w, NULL, g_q4_mixed_in, router_logits, NULL, n_exp, hs);
        q4_step_done(Q4T_ROUTER);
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
    }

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

        if (!ffn_mixed_quant) {
            dispatch_quant_act_ex(g_q4_mixed_in, hs, qmask_for_mat(sg_dt, sg_st) | qmask_for_mat(su_dt, su_st), s_in_had);
        }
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
                if (fuse_router_shexp) {
                    uint32_t router_udma = (n_exp * hs * 4u >= UDMA_MIN_F32_BYTES && (hs & 31u) == 0u
                        && hs * 8u <= UDMA_SLOT_BYTES
                        && ((((uintptr_t)router_w) | ((uintptr_t)g_q4_mixed_in)) & 127u) == 0u
                        && udma_runtime_ready()) ? 1u : 0u;
                    g_ctx.f32_gemv_job.mat0 = router_w;
                    g_ctx.f32_gemv_job.mat1 = NULL;
                    g_ctx.f32_gemv_job.x = g_q4_mixed_in;
                    g_ctx.f32_gemv_job.out0 = router_logits;
                    g_ctx.f32_gemv_job.out1 = NULL;
                    g_ctx.f32_gemv_job.rows = n_exp;
                    g_ctx.f32_gemv_job.cols = hs;
                    g_q4_fused_router_job.use_udma = router_udma;
                    g_q4_fused_router_job.active = 1u;
                }
                dispatch_q4_gemv_glu_quant_full(
                    slab + L->shexp_gate_qs_off, (const uint16_t *)(slab + L->shexp_gate_sc_off),
                    slab + L->shexp_up_qs_off,   (const uint16_t *)(slab + L->shexp_up_sc_off),
                    L->shexp_inter, hs, 1u, sd_dt, s_dn_had
                );
                if (fuse_router_shexp) {
                    g_q4_fused_router_job.active = 0u;
                    q4_step_done(Q4T_ROUTER);
                    q4_route_select(
                        router_logits, r_bias, n_exp, top_k,
                        sig_bias_router, L->routed_scaling, L->router_norm_eps, route_out
                    );
                    q4_step_done(Q4T_TOPK);
                }
            }
        } else {
            dispatch_mat_gemv_ex(sg_dt, sg_st, slab + L->shexp_gate_qs_off, slab + L->shexp_gate_hi_off, (const uint16_t *)(slab + L->shexp_gate_sc_off), L->shexp_inter, hs, shexp_gate);
            dispatch_mat_gemv_ex(su_dt, su_st, slab + L->shexp_up_qs_off,   slab + L->shexp_up_hi_off,   (const uint16_t *)(slab + L->shexp_up_sc_off),   L->shexp_inter, hs, shexp_up);
            dispatch_glu_quant_ex_st(shexp_gate, shexp_up, L->shexp_inter, 1u, sd_dt, s_dn_had, sd_st);
        }
        if (g_q4_trunk_fuse && sd_dt == MAT_DTYPE_Q4_G32 && sd_st == 0u && (L->shexp_inter & 255u) == 0u) {
            dispatch_q4_gemv_scaled_udma(
                slab + L->shexp_down_qs_off, (const uint16_t *)(slab + L->shexp_down_sc_off),
                hs, L->shexp_inter, g_q4_shexp_out, no_shexp_gate ? 0u : 1u, sh_scale
            );
        } else {
            dispatch_mat_gemv_ex(sd_dt, sd_st, slab + L->shexp_down_qs_off, slab + L->shexp_down_hi_off, (const uint16_t *)(slab + L->shexp_down_sc_off), hs, L->shexp_inter, sublayer_out);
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
    }
    q4_step_done(Q4T_SHEXP);
    if (__builtin_expect(g_q4_dbg_enabled, 0)) {
        q4_dbg_record_f32(g_q4_dbg_layer, g_q4_dbg_tok, 5u, g_q4_shexp_out, hs);
    }
}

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

    uint32_t total_top_k = D->total_top_k ? D->total_top_k : D->top_k;
    if (D->top_k > 0u) {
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

#define Q4_OUT_HEAD_FLAG_TOP2      1u
#define Q4_OUT_HEAD_FLAG_RET_MIXED 2u

typedef struct {
    uint32_t flags;
    uint32_t hs;
    uint32_t hc;
    uint32_t lr;
    uint32_t vocab;
    float    eps;
    uint32_t hc_slab_va;
    uint32_t norm_off;
    uint32_t down_qs_off;
    uint32_t down_sc_off;
    uint32_t up_qs_off;
    uint32_t up_sc_off;
    uint32_t lm_head_va;
    uint32_t lm_head_sc_off;
    uint32_t _pad[2];
} qwen4_output_head_desc_t;
_Static_assert(sizeof(qwen4_output_head_desc_t) == 64u, "qwen4_output_head_desc_t ABI size mismatch");

static int qwen4_output_head_desc_ok(const qwen4_output_head_desc_t *H) {
    if (H->hs == 0u || H->hs > 2048u || (H->hs & 255u) != 0u) return 0;
    if (H->hc == 0u || H->hc > 4u || (uint64_t)H->hc * (uint64_t)H->hs > 8192u) return 0;
    if (H->lr == 0u || H->lr > 1024u || (H->lr & 255u) != 0u) return 0;
    if (H->hc_slab_va == 0u) return 0;
    if ((H->flags & Q4_OUT_HEAD_FLAG_TOP2) != 0u) {
        if (H->vocab == 0u || H->lm_head_va == 0u || (H->lm_head_va & 127u) != 0u) return 0;
    }
    return 1;
}

static int run_qwen4_output_hc_lm_head(
    const qwen4_output_head_desc_t *H,
    const float *h_streams_in,
    aegon_top2_t *out_top2,
    float *out_mixed
) {
    if (!g_ctx.initialized || !qwen4_output_head_desc_ok(H)) return -2;
    const uint8_t *hc_slab = (const uint8_t *)(uintptr_t)H->hc_slab_va;
    const float *nw = (const float *)(hc_slab + H->norm_off);
    uint32_t hs = H->hs;
    uint32_t hc = H->hc;
    uint32_t lr = H->lr;
    uint32_t hc_hs = hc * hs;
    float inv_hc = 1.0f / (float)hc;

    uint8_t *vbase = g_l2_scratch;
    float *hc_norm_buf = (float *)(vbase + 0u * 1024u);
    float *hc_up_buf   = (float *)(vbase + 32u * 1024u);
    float *down_buf    = (float *)(vbase + 64u * 1024u);

    if (hc == g_ctx.n_threads && (hs & 255u) == 0u && hc_hs > 256u) {
        g_ctx.job_kind = JOB_KIND_HC_NORM_QUANT;
        g_ctx.hc_nq_job.h_streams = h_streams_in;
        g_ctx.hc_nq_job.weight = nw;
        g_ctx.hc_nq_job.out = hc_norm_buf;
        g_ctx.hc_nq_job.hs = hs;
        g_ctx.hc_nq_job.eps = H->eps;
        g_ctx.hc_nq_job.h_streams_mut = NULL;
        g_ctx.hc_nq_job.inject_src = NULL;
        g_ctx.hc_nq_job.inject_w = NULL;
        g_ctx.quant_job.src0 = hc_norm_buf;
        g_ctx.quant_job.src1 = NULL;
        g_ctx.quant_job.cols = hc_hs;
        g_ctx.quant_job.batch = 1u;
        g_ctx.quant_job.had_log2 = 0u;
        g_ctx.quant_job.qmask = QMASK_Q4;
        dispatch_current_job();
    } else {
        for (uint32_t s = 0u; s < hc; s++) {
            dsp_rmsnorm(h_streams_in + s * hs, nw + s * hs, hs, H->eps, hc_norm_buf + s * hs);
        }
        dispatch_quant_act(hc_norm_buf, hc_hs);
    }

    dispatch_q4_gemv_maybe_udma(
        hc_slab + H->down_qs_off, (const uint16_t *)(hc_slab + H->down_sc_off),
        lr, hc_hs, 0u, down_buf
    );
    for (uint32_t i = 0u; i < lr; i++) {
        down_buf[i] = dsp_silu_fast(down_buf[i] * inv_hc);
    }
    dispatch_quant_act(down_buf, lr);

    if (g_q4_trunk_fuse && g_q4_short_fast && lr == 256u && hc <= 4u && (hs & 255u) == 0u) {
        dispatch_hc_up_mix_quant(
            hc_slab + H->up_qs_off, (const uint16_t *)(hc_slab + H->up_sc_off),
            hc_norm_buf, g_q4_mixed_in, hs, hc, inv_hc, 1u
        );
    } else {
        dispatch_q4_gemv_maybe_udma(
            hc_slab + H->up_qs_off, (const uint16_t *)(hc_slab + H->up_sc_off),
            hc_hs, lr, 0u, hc_up_buf
        );
        dispatch_hc_sigmoid_mix(hc_up_buf, hc_norm_buf, g_q4_mixed_in, hs, hc, inv_hc);
        dispatch_quant_act(g_q4_mixed_in, hs);
    }

    if ((H->flags & Q4_OUT_HEAD_FLAG_RET_MIXED) != 0u && out_mixed != NULL) {
        __builtin_memcpy(out_mixed, g_q4_mixed_in, (size_t)hs * sizeof(float));
    }

    if ((H->flags & Q4_OUT_HEAD_FLAG_TOP2) != 0u && out_top2 != NULL) {
        const uint8_t *lm_qs = (const uint8_t *)(uintptr_t)H->lm_head_va;
        const uint16_t *lm_sc = (const uint16_t *)(lm_qs + H->lm_head_sc_off);
        dispatch_q4_gemv_top2_maybe_udma(lm_qs, lm_sc, H->vocab, hs, out_top2);
    }
    return 0;
}

typedef struct {
    uint32_t hs;
    uint32_t hc;
    uint32_t emb_dim;
    float    eps;
    uint32_t ple_slab_va;
    uint32_t norm_key_off;
    uint32_t key_qs_off;
    uint32_t key_sc_off;
    uint32_t val_qs_off;
    uint32_t val_sc_off;
    uint32_t val_out_off;
    uint32_t _pad;
} qwen4_ple_proj_desc_t;
_Static_assert(sizeof(qwen4_ple_proj_desc_t) == 48u, "qwen4_ple_proj_desc_t ABI size mismatch");

static int qwen4_ple_proj_desc_ok(const qwen4_ple_proj_desc_t *P) {
    if (P->hs == 0u || P->hs > 2048u || (P->hs & 255u) != 0u) return 0;
    if (P->hc == 0u || P->hc > 4u || (uint64_t)P->hc * (uint64_t)P->hs > 8192u) return 0;
    if (P->emb_dim == 0u || P->emb_dim > 2048u || (P->emb_dim & 255u) != 0u) return 0;
    if (P->ple_slab_va == 0u || (P->val_out_off & 127u) != 0u) return 0;
    return 1;
}

static int run_qwen4_ple_proj(
    const qwen4_ple_proj_desc_t *P,
    const float *emb_in,
    float *key_n_out
) {
    if (!g_ctx.initialized || !qwen4_ple_proj_desc_ok(P)) return -2;
    const uint8_t *slab = (const uint8_t *)(uintptr_t)P->ple_slab_va;
    uint8_t *slab_mut = (uint8_t *)(uintptr_t)P->ple_slab_va;
    uint32_t hs = P->hs;
    uint32_t hc = P->hc;
    uint32_t hc_hs = hc * hs;
    uint32_t emb_dim = P->emb_dim;
    float *key_buf = (float *)(g_l2_scratch + 0u * 1024u);
    float *val_out = (float *)(slab_mut + P->val_out_off);

    dispatch_quant_act(emb_in, emb_dim);
    dispatch_q4_gemv_maybe_udma(
        slab + P->key_qs_off, (const uint16_t *)(slab + P->key_sc_off),
        hc_hs, emb_dim, 0u, key_buf
    );
    dispatch_q4_gemv_maybe_udma(
        slab + P->val_qs_off, (const uint16_t *)(slab + P->val_sc_off),
        hs, emb_dim, 0u, val_out
    );
    const float *nw = (const float *)(slab + P->norm_key_off);
    for (uint32_t s = 0u; s < hc; s++) {
        dsp_rmsnorm(key_buf + s * hs, nw + s * hs, hs, P->eps, key_n_out + s * hs);
    }
    udma_dcache_clean_range(val_out, hs * (uint32_t)sizeof(float));
    return 0;
}
