// MTP drafters for Qwen3.5 and Gemma 4.
// Part of aegon_dsp_skel.c, included there in order.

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
    _Static_assert(656u * 1024u + 64u * 1024u <= sizeof(g_l2_scratch), "Qwen3.5 MTP scratch exceeds g_l2_scratch");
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
    _Static_assert(256u * 1024u + 256u * 1024u <= sizeof(g_l2_scratch), "Gemma 4 MTP scratch exceeds g_l2_scratch");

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
