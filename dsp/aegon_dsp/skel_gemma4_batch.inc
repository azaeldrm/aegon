// Gemma 4 layers, batched, on HMX or HVX.
// Part of aegon_dsp_skel.c, included there in order.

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
