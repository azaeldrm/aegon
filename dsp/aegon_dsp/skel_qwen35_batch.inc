static uint64_t *g_qwen35_dn_sub;

static inline void qwen35_mat_gemm_b_hvx(
    uint32_t dtype, uint32_t striped,
    const uint8_t *qs, const uint8_t *hi, const uint16_t *sc,
    const float *x_f32_b, uint32_t rows, uint32_t cols, uint32_t batch, float *out_b
) {
    if (dtype == MAT_DTYPE_FITQ) {
        dispatch_fitq_dense_gemm_hvx_b(qs, x_f32_b, rows, cols, batch, out_b);
        return;
    }
    dispatch_mat_gemm_b_ex(dtype, striped, qs, hi, sc, rows, cols, batch, out_b);
}

static __attribute__((noinline)) void qwen35_swiglu_f32_b_inplace(
    float * __restrict gate_io, const float * __restrict up_src, uint32_t batch, uint32_t cols
);

static __attribute__((noinline)) int run_qwen35_slab_batch_body(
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
    uint64_t *dn_sub = g_qwen35_dn_sub;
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

    uint32_t has_dn = 0u, has_sc = 0u, has_attn = 0u, need_norm_b = 0u;
    for (uint32_t li = 0u; li < sd->num_layers; li++) {
        const qwen35_layer_desc_t *Li = &sd->layers[li];
        uint32_t lk = Li->is_full_attn;
        if (lk == QWEN35_LAYER_DELTANET) has_dn = 1u;
        else if (lk == QWEN35_LAYER_SHORTCONV) has_sc = 1u;
        else has_attn = 1u;
        if (qwen35_layer_needs_norm(Li, head_gate) || qwen35_layer_needs_ffn_norm(Li)) {
            need_norm_b = 1u;
        }
    }

    size_t off = 0;
    #define ALLOC_B(n_f32) ({ float *_p = (float *)(g_prefill_l2 + off); off += (((size_t)(n_f32) * 4u) + 127u) & ~127u; _p; })
    float *h_b    = ALLOC_B(batch * hs);
    float *norm_b = need_norm_b ? ALLOC_B(batch * hs) : NULL;
    size_t off_phase = off;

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

    off = off_phase;
    float *mlp_gate_b = ALLOC_B(batch * inter);
    float *mlp_up_b   = ALLOC_B(batch * inter);
    if (off > max_off) max_off = off;

    off = off_phase;
    float *mlp_o_b    = ALLOC_B(batch * hs);
    if (off > max_off) max_off = off;
    #undef ALLOC_B
    if (max_off > sizeof(g_prefill_l2)) return -3;

    float *head_tmp  = (float *)(g_l2_scratch + 160u * 1024u);
    float *scores    = (float *)(g_l2_scratch + 164u * 1024u);
    float *alpha_buf = (float *)(g_l2_scratch + 420u * 1024u);
    float *beta_buf  = (float *)(g_l2_scratch + 428u * 1024u);

    uint64_t acc_dn = 0, acc_attn = 0, acc_mlp = 0;

    if (sd->num_layers > 0u) {
        const qwen35_layer_desc_t *L0 = &sd->layers[0];
        dispatch_norm_fuse_b_ex(
            h_b, NULL, NULL, (const float *)(slab + L0->attn_norm_off),
            qwen35_layer_needs_norm(L0, head_gate) ? norm_b : NULL,
            eps, 1.0f, batch, hs, qwen35_layer_in_qmask(L0), had_at(L0->had_log2_pack, 0u)
        );
        hmx_invalidate_act_cache();
    }

    for (uint32_t li = 0; li < sd->num_layers; li++) {
        const qwen35_layer_desc_t *L = &sd->layers[li];
        uint32_t lk = L->is_full_attn;
        uint32_t md = L->mat_dtypes;
        uint32_t hp = L->had_log2_pack;
        uint64_t ts0 = read_utimer();

        if (lk == QWEN35_LAYER_DELTANET) {
            uint64_t td0 = ts0;
            qwen35_mat_gemm_b_hvx(qwen35_mat_dtype_at(L, 0u), mat_is_striped(md, 0u), slab + L->qkv_qs_off, slab + L->qkv_hi_off, (const uint16_t *)(slab + L->qkv_sc_off), norm_b, qkv_dim, hs, batch, qkv_b);
            qwen35_mat_gemm_b_hvx(qwen35_mat_dtype_at(L, 1u), mat_is_striped(md, 1u), slab + L->gate_dn_qs_off, slab + L->gate_dn_hi_off, (const uint16_t *)(slab + L->gate_dn_sc_off), norm_b, inner, hs, batch, z_b);
            uint64_t td1 = read_utimer();
            if (dn_sub) dn_sub[0] += td1 - td0;
            dispatch_f32_gemm_ab_b(
                (const float *)(slab + L->ssm_alpha_f32_off),
                (const float *)(slab + L->ssm_beta_f32_off),
                norm_b, alpha_buf, beta_buf, n_vh, hs, batch, 64u
            );
            uint64_t td2 = read_utimer();
            if (dn_sub) dn_sub[1] += td2 - td1;

            g_ctx.job_kind = JOB_KIND_CONV_SILU_B;
            g_ctx.conv_job.conv_w = (const float *)(slab + L->ssm_conv1d_off);
            g_ctx.conv_job.conv_hist = (float *)(state_buf + L->state_conv_off);
            g_ctx.conv_job.conv_out = qkv_b;
            g_ctx.conv_job.qkv_dim = qkv_dim;
            g_ctx.conv_job.batch = batch;
            g_ctx.conv_job.snap_conv_base = snap_buf ? (float *)(snap_buf + L->snap_conv_off) : NULL;
            g_ctx.conv_job.snap_conv_stride_f32 = snap_stride_f32;
            dispatch_current_job();
            uint64_t td3 = read_utimer();
            if (dn_sub) dn_sub[2] += td3 - td2;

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
            uint64_t td4 = read_utimer();
            if (dn_sub) dn_sub[3] += td4 - td3;

            {
                uint32_t out_dt = qwen35_mat_dtype_at(L, 3u), out_st = mat_is_striped(md, 3u);
                if (out_dt != MAT_DTYPE_FITQ) {
                    dispatch_quant_xb_ex(attn_b, batch, inner, qmask_for_mat(out_dt, out_st), had_at(hp, 1u));
                }
                qwen35_mat_gemm_b_hvx(out_dt, out_st, slab + L->ssm_out_qs_off, slab + L->ssm_out_hi_off, (const uint16_t *)(slab + L->ssm_out_sc_off), attn_b, hs, inner, batch, o_b);
            }
            uint64_t td5 = read_utimer();
            if (dn_sub) dn_sub[0] += td5 - td4;
            acc_dn += td5 - ts0;
        } else if (lk == QWEN35_LAYER_SHORTCONV) {
            uint64_t td0 = ts0;
            qwen35_mat_gemm_b_hvx(
                qwen35_mat_dtype_at(L, 0u), mat_is_striped(md, 0u),
                slab + L->qkv_qs_off, slab + L->qkv_hi_off, (const uint16_t *)(slab + L->qkv_sc_off),
                norm_b, 3u * hs, hs, batch, qkv_b
            );
            uint64_t td1 = read_utimer();
            if (dn_sub) dn_sub[0] += td1 - td0;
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
            uint64_t td2 = read_utimer();
            if (dn_sub) dn_sub[2] += td2 - td1;
            {
                uint32_t out_dt = qwen35_mat_dtype_at(L, 3u), out_st = mat_is_striped(md, 3u);
                if (out_dt != MAT_DTYPE_FITQ) {
                    dispatch_quant_xb_ex(attn_b, batch, hs, qmask_for_mat(out_dt, out_st), had_at(hp, 1u));
                }
                qwen35_mat_gemm_b_hvx(
                    out_dt, out_st,
                    slab + L->ssm_out_qs_off, slab + L->ssm_out_hi_off, (const uint16_t *)(slab + L->ssm_out_sc_off),
                    attn_b, hs, hs, batch, o_b
                );
            }
            uint64_t td3 = read_utimer();
            if (dn_sub) dn_sub[0] += td3 - td2;
            acc_dn += td3 - ts0;
        } else {
            uint32_t is_sliding = (lk == QWEN35_LAYER_SLIDING_ATTN) ? 1u : 0u;
            uint32_t layer_kv_cap = is_sliding ? qwen35_sw_kv_cap(sd) : sd->kv_capacity;
            uint32_t eff_sw = is_sliding ? ((sd->sliding_window < layer_kv_cap) ? sd->sliding_window : layer_kv_cap) : 0u;
            uint32_t layer_rot = (is_sliding && dual_rope) ? hd : rotary_dim;
            const float *layer_aux = (is_sliding && dual_rope) ? (aux_all + (size_t)batch * 128u) : aux_all;

            qwen35_mat_gemm_b_hvx(
                qwen35_mat_dtype_at(L, 0u), mat_is_striped(md, 0u),
                slab + L->q_qs_off, slab + L->q_hi_off, (const uint16_t *)(slab + L->q_sc_off),
                norm_b, gated_attn ? (q_dim * 2u) : q_dim, hs, batch, gated_attn ? qkv_b : q_buf_b
            );
            qwen35_mat_gemm_b_hvx(qwen35_mat_dtype_at(L, 1u), mat_is_striped(md, 1u), slab + L->k_qs_off, slab + L->k_hi_off, (const uint16_t *)(slab + L->k_sc_off), norm_b, kv_dim, hs, batch, k_b);
            qwen35_mat_gemm_b_hvx(qwen35_mat_dtype_at(L, 2u), mat_is_striped(md, 2u), slab + L->v_qs_off, slab + L->v_hi_off, (const uint16_t *)(slab + L->v_sc_off), norm_b, kv_dim, hs, batch, v_b);
            if (head_gate) {
                dispatch_f32_gemm_ab_b(
                    (const float *)(slab + L->head_gate_f32_off), NULL,
                    norm_b, alpha_buf, NULL, n_heads, hs, batch, 64u
                );
            }

            uint32_t kv_fmt = (sd->flags & QWEN35_SLAB_FLAG_KV_Q8) ? KV_FMT_Q8 : KV_FMT_F16;
            float *kv_k_base = (float *)(state_buf + L->kv_k_off);
            float *kv_v_base = (float *)(state_buf + L->kv_v_off);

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

            uint32_t sw_wrap_hazard = (is_sliding && layer_kv_cap > 0u && (pos0 + batch) > layer_kv_cap && (eff_sw + batch - 1u) > layer_kv_cap) ? 1u : 0u;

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
                    uint32_t st_p = (p_cur + 1u > eff_sw) ? (p_cur + 1u - eff_sw) : 0u;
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
                g_ctx.attn_job.sliding_window = eff_sw;
                g_ctx.attn_job.kv_fmt = kv_fmt;
                dispatch_current_job();
                g_ctx.attn_job.head_gate_buf = NULL;
            }

            {
                uint32_t out_dt = qwen35_mat_dtype_at(L, 3u), out_st = mat_is_striped(md, 3u);
                if (out_dt != MAT_DTYPE_FITQ) {
                    dispatch_quant_xb_ex(attn_b, batch, q_dim, qmask_for_mat(out_dt, out_st), had_at(hp, 1u));
                }
                qwen35_mat_gemm_b_hvx(out_dt, out_st, slab + L->o_qs_off, slab + L->o_hi_off, (const uint16_t *)(slab + L->o_sc_off), attn_b, hs, q_dim, batch, o_b);
            }
            acc_attn += read_utimer() - ts0;
        }

        uint64_t ts1 = read_utimer();
        uint32_t gate_dt = qwen35_mat_dtype_at(L, 4u), gate_st = mat_is_striped(md, 4u);
        uint32_t up_dt   = qwen35_mat_dtype_at(L, 5u), up_st   = mat_is_striped(md, 5u);
        uint32_t down_dt = qwen35_mat_dtype_at(L, 6u), down_st = mat_is_striped(md, 6u);
        uint32_t gu_qmask = qmask_for_mat(gate_dt, gate_st) | qmask_for_mat(up_dt, up_st);
        const float *post_op_nw = sandwich ? (const float *)(slab + L->post_op_norm_off) : NULL;
        dispatch_norm_fuse_b_ex(
            h_b, o_b, post_op_nw, (const float *)(slab + L->post_attn_norm_off),
            qwen35_layer_needs_ffn_norm(L) ? norm_b : NULL,
            eps, 1.0f, batch, hs, gu_qmask, had_at(hp, 2u)
        );
        hmx_invalidate_act_cache();
        uint32_t any_fitq_ffn = (gate_dt == MAT_DTYPE_FITQ || up_dt == MAT_DTYPE_FITQ || down_dt == MAT_DTYPE_FITQ) ? 1u : 0u;
        if (!any_fitq_ffn && batch >= 2u && batch <= 4u && gate_dt == up_dt && gate_st == up_st && (inter & 511u) == 0u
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
            qwen35_mat_gemm_b_hvx(gate_dt, gate_st, slab + L->ffn_gate_qs_off, slab + L->ffn_gate_hi_off, (const uint16_t *)(slab + L->ffn_gate_sc_off), norm_b, inter, hs, batch, mlp_gate_b);
            qwen35_mat_gemm_b_hvx(up_dt,   up_st,   slab + L->ffn_up_qs_off,   slab + L->ffn_up_hi_off,   (const uint16_t *)(slab + L->ffn_up_sc_off),   norm_b, inter, hs, batch, mlp_up_b);
            if (down_dt == MAT_DTYPE_FITQ) {
                qwen35_swiglu_f32_b_inplace(mlp_gate_b, mlp_up_b, batch, inter);
            hmx_invalidate_act_cache();
            } else {
                dispatch_glu_quant_xb_ex_st(mlp_gate_b, mlp_up_b, batch, inter, 1u, down_dt, had_at(hp, 3u), down_st);
            }
        }
        qwen35_mat_gemm_b_hvx(down_dt, down_st, slab + L->ffn_down_qs_off, slab + L->ffn_down_hi_off, (const uint16_t *)(slab + L->ffn_down_sc_off), mlp_gate_b, hs, inter, batch, mlp_o_b);
        {
            const float *post_ffn_nw = sandwich ? (const float *)(slab + L->post_ffn_norm_off) : NULL;
            if (li + 1u < sd->num_layers) {
                const qwen35_layer_desc_t *Ln = &sd->layers[li + 1u];
                dispatch_norm_fuse_b_ex(
                    h_b, mlp_o_b, post_ffn_nw, (const float *)(slab + Ln->attn_norm_off),
                    qwen35_layer_needs_norm(Ln, head_gate) ? norm_b : NULL,
                    eps, 1.0f, batch, hs, qwen35_layer_in_qmask(Ln), had_at(Ln->had_log2_pack, 0u)
                );
                hmx_invalidate_act_cache();
            } else {
                dispatch_norm_fuse_b_ex(h_b, mlp_o_b, post_ffn_nw, NULL, NULL, eps, 1.0f, batch, hs, 0u, 0u);
                hmx_invalidate_act_cache();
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

static inline int qwen35_hmx_fitq_eligible(
    const uint8_t *qs, uint32_t rows, uint32_t cols, uint32_t batch
) {
    if (batch < HMX_PREFILL_MIN_B || !hmx_can_handle(rows, cols, batch)) return 0;
    if (!qs) return 0;
    const fitq_matrix_hdr_t *hdr = (const fitq_matrix_hdr_t *)qs;
    return fitq_dense_hdr_valid(hdr, rows, cols) && hmx_fitq_unit_f16_ok(hdr);
}

static inline int qwen35_hmx_mat_eligible(
    uint32_t dtype, uint32_t had_log2, uint32_t rows, uint32_t cols, uint32_t batch
) {
    return hmx_mat_eligible(dtype, had_log2, rows, cols, batch);
}

static __attribute__((noinline)) void qwen35_prefill_mat(
    uint32_t dtype, uint32_t striped, uint32_t had_log2,
    const uint8_t *qs, const uint8_t *hi, const uint16_t *sc,
    const float *x_f32, uint32_t rows, uint32_t cols, uint32_t batch, float *out,
    uint64_t hmx_counts[2]
) {
    if (dtype == MAT_DTYPE_FITQ) {
        if (qwen35_hmx_fitq_eligible(qs, rows, cols, batch)) {
            int rc = dispatch_hmx_fitq_gemm_b(qs, x_f32, rows, cols, batch, out);
            if (rc > 0) {
                hmx_counts[0]++;
                return;
            }
            if (rc < 0) {
                __atomic_store_n(&g_hmx.ok, 0u, __ATOMIC_RELEASE);
                g_hmx.step = HMX_STEP_RUNTIME_OFF;
                hmx_release_op_lock();
            }
            hmx_counts[1]++;
        }
        dispatch_fitq_dense_gemm_hvx_b(qs, x_f32, rows, cols, batch, out);
        return;
    }
    if (qwen35_hmx_mat_eligible(dtype, had_log2, rows, cols, batch)) {
        int rc = dispatch_hmx_mat_gemm_b_ex(dtype, qs, hi, sc, rows, cols, batch, out, striped);
        if (rc > 0) {
            hmx_counts[0]++;
            return;
        }
        if (rc < 0) {
            __atomic_store_n(&g_hmx.ok, 0u, __ATOMIC_RELEASE);
            g_hmx.step = HMX_STEP_RUNTIME_OFF;
            hmx_release_op_lock();
        }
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

static __attribute__((noinline)) void qwen35_swiglu_f32_b_inplace(
    float * __restrict gate_io, const float * __restrict up_src, uint32_t batch, uint32_t cols
) {
    if ((cols & 31u) == 0u && (((uintptr_t)gate_io | (uintptr_t)up_src) & 127u) == 0u) {
        uint32_t total_v = batch * (cols >> 5);
        HVX_Vector *gv = (HVX_Vector *)gate_io;
        const HVX_Vector *uv = (const HVX_Vector *)up_src;
        for (uint32_t v = 0u; v < total_v; v++) {
            if ((v & 15u) == 0u && v + 16u < total_v) {
                uint32_t rem = total_v - (v + 16u);
                uint32_t pf = (rem < 16u) ? rem : 16u;
                l2fetch_1d(gv + v + 16u, pf << 7);
                l2fetch_1d(uv + v + 16u, pf << 7);
            }
            gv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_silu_fast(gv[v]), uv[v]));
        }
    } else {
        size_t total = (size_t)batch * cols;
        for (size_t i = 0u; i < total; i++) {
            gate_io[i] = dsp_silu_fast(gate_io[i]) * up_src[i];
        }
    }
}

static __attribute__((noinline)) void qwen35_apply_attn_gate_f32_b(
    float * __restrict attn_io, const float * __restrict gate_src, uint32_t batch, uint32_t q_dim
) {
    uint32_t total_v = batch * (q_dim >> 5);
    HVX_Vector *av = (HVX_Vector *)attn_io;
    const HVX_Vector *gv = (const HVX_Vector *)gate_src;
    for (uint32_t v = 0u; v < total_v; v++) {
        if ((v & 15u) == 0u && v + 16u < total_v) {
            uint32_t rem = total_v - (v + 16u);
            uint32_t pf = (rem < 16u) ? rem : 16u;
            l2fetch_1d(av + v + 16u, pf << 7);
            l2fetch_1d(gv + v + 16u, pf << 7);
        }
        av[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(av[v], hvx_sigmoid_fast(gv[v])));
    }
}

static __attribute__((noinline)) void qwen35_apply_head_gate_f32_b(
    float * __restrict attn_io, const float * __restrict hg_buf,
    uint32_t batch, uint32_t n_heads, uint32_t hd, uint32_t hg_stride
) {
    uint32_t hd_v = hd >> 5;
    uint32_t q_dim = n_heads * hd;
    for (uint32_t bt = 0u; bt < batch; bt++) {
        const float *hg_t = hg_buf + (size_t)bt * hg_stride;
        float *at_t = attn_io + (size_t)bt * q_dim;
        for (uint32_t h = 0u; h < n_heads; h++) {
            HVX_Vector vg = hvx_splat_f32(dsp_sigmoid(hg_t[h]));
            HVX_Vector *ov = (HVX_Vector *)(at_t + (size_t)h * hd);
            for (uint32_t v = 0u; v < hd_v; v++) {
                ov[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ov[v], vg));
            }
        }
    }
}

static __attribute__((noinline)) void run_qwen35_attn_hvx_chunked(
    const float *q_buf_b, const float *at_gate_b, const float *alpha_buf,
    float *at_out_b, float *scores,
    float *kv_k_base, float *kv_v_base,
    float attn_scale, uint32_t n_heads, uint32_t n_kv, uint32_t hd,
    uint32_t layer_kv_cap, uint32_t is_sliding, uint32_t eff_sw, uint32_t kv_fmt,
    uint32_t batch, uint32_t pos0
) {
    uint32_t q_dim = n_heads * hd;
    uint32_t kv_dim = n_kv * hd;
    for (uint32_t t0 = 0u; t0 < batch; t0 += MAX_PREFILL_B) {
        uint32_t tb = batch - t0;
        if (tb > MAX_PREFILL_B) tb = MAX_PREFILL_B;
        g_ctx.job_kind = JOB_KIND_ATTN_B;
        g_ctx.attn_job.q_buf = q_buf_b + (size_t)t0 * q_dim;
        g_ctx.attn_job.kv_k_base = kv_k_base;
        g_ctx.attn_job.kv_v_base = kv_v_base;
        g_ctx.attn_job.gate_buf = at_gate_b ? (at_gate_b + (size_t)t0 * q_dim) : NULL;
        g_ctx.attn_job.head_gate_buf = alpha_buf ? (alpha_buf + (size_t)t0 * 64u) : NULL;
        g_ctx.attn_job.head_gate_stride = 64u;
        g_ctx.attn_job.attn_out = at_out_b + (size_t)t0 * q_dim;
        g_ctx.attn_job.scores_base = scores;
        g_ctx.attn_job.attn_scale = attn_scale;
        g_ctx.attn_job.n_heads = n_heads;
        g_ctx.attn_job.n_kv = n_kv;
        g_ctx.attn_job.hd = hd;
        g_ctx.attn_job.kv_stride = kv_dim;
        g_ctx.attn_job.kv_capacity = layer_kv_cap;
        g_ctx.attn_job.is_sliding = is_sliding;
        g_ctx.attn_job.batch = tb;
        g_ctx.attn_job.pos0 = pos0 + t0;
        g_ctx.attn_job.sliding_window = eff_sw;
        g_ctx.attn_job.kv_fmt = kv_fmt;
        dispatch_current_job();
    }
    g_ctx.attn_job.head_gate_buf = NULL;
}

static __attribute__((noinline)) void run_qwen35_attn_sw_wrap_loop(
    const float *q_buf_b, const float *at_gate_b, const float *alpha_buf,
    const float *k_b, const float *v_b,
    float *at_out_b, float *scores,
    float *kv_k_base, float *kv_v_base,
    float attn_scale, uint32_t n_heads, uint32_t n_kv, uint32_t hd,
    uint32_t layer_kv_cap, uint32_t eff_sw, uint32_t kv_fmt,
    uint32_t batch, uint32_t pos0
) {
    uint32_t q_dim = n_heads * hd;
    uint32_t kv_dim = n_kv * hd;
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
        uint32_t st_p = (p_cur + 1u > eff_sw) ? (p_cur + 1u - eff_sw) : 0u;
        uint32_t slen = (p_cur + 1u) - st_p;
        g_ctx.job_kind = JOB_KIND_ATTN;
        g_ctx.attn_job.q_buf = q_buf_b + (size_t)t * q_dim;
        g_ctx.attn_job.kv_k_base = kv_k_base;
        g_ctx.attn_job.kv_v_base = kv_v_base;
        g_ctx.attn_job.gate_buf = at_gate_b ? (at_gate_b + (size_t)t * q_dim) : NULL;
        g_ctx.attn_job.head_gate_buf = alpha_buf ? (alpha_buf + (size_t)t * 64u) : NULL;
        g_ctx.attn_job.head_gate_stride = 64u;
        g_ctx.attn_job.attn_out = at_out_b + (size_t)t * q_dim;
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
}

static __attribute__((noinline)) int run_qwen35_slab_batch_hmx_body(
    const uint8_t *slab,
    const qwen35_slab_desc_t *sd,
    uint32_t pos0,
    uint32_t batch,
    const float *aux_all,
    uint8_t *state_buf,
    uint64_t sub_ticks[3],
    uint64_t hmx_counts[2],
    uint64_t attn_sub[4],
    uint64_t dn_sub[4]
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

    size_t off = 0u;
    #define ALIGN128_F32(n_f32) ((((size_t)(n_f32) * 4u) + 127u) & ~(size_t)127u)
    #define ALLOC_B(n_f32) ({ float *_p = (float *)(g_prefill_l2 + off); off += ALIGN128_F32(n_f32); _p; })
    float *h_b    = ALLOC_B(batch * hs);
    float *norm_b = ALLOC_B(batch * hs);
    size_t off_phase = off;
    size_t max_off = off;

    float *dn_qkv_b = NULL, *dn_z_b = NULL, *dn_attn_b = NULL, *dn_o_b = NULL;
    if (has_dn) {
        off = off_phase;
        dn_qkv_b = ALLOC_B(batch * qkv_dim);
        dn_z_b   = ALLOC_B(batch * inner);
        dn_o_b   = (float *)(g_prefill_l2 + off_phase);
        size_t o_end = off_phase + ALIGN128_F32(batch * hs);
        if (o_end > off) off = o_end;
        dn_attn_b = ALLOC_B(batch * inner);
        if (off > max_off) max_off = off;
    }

    float *sc_bcx_b = NULL, *sc_y_b = NULL, *sc_o_b = NULL;
    if (has_sc) {
        off = off_phase;
        sc_bcx_b = ALLOC_B(batch * 3u * hs);
        sc_o_b   = sc_bcx_b;
        sc_y_b   = ALLOC_B(batch * hs);
        if (off > max_off) max_off = off;
    }

    float *q_raw_b = NULL, *q_buf_b = NULL, *at_gate_b = NULL, *k_b = NULL, *v_b = NULL, *at_out_b = NULL, *at_o_b = NULL;
    if (has_attn) {
        off = off_phase;
        if (gated_attn) {
            q_raw_b  = ALLOC_B(batch * (q_dim * 2u));
            at_out_b = q_raw_b;
            q_buf_b  = (float *)(g_prefill_l2 + off);
            at_o_b   = q_buf_b;
            size_t q_bytes = ALIGN128_F32(batch * q_dim);
            size_t o_bytes = ALIGN128_F32(batch * hs);
            off += (q_bytes > o_bytes) ? q_bytes : o_bytes;
            at_gate_b = ALLOC_B(batch * q_dim);
            k_b       = ALLOC_B(batch * kv_dim);
            v_b       = ALLOC_B(batch * kv_dim);
        } else {
            q_buf_b = ALLOC_B(batch * q_dim);
            k_b     = ALLOC_B(batch * kv_dim);
            v_b     = ALLOC_B(batch * kv_dim);
            at_o_b  = (float *)(g_prefill_l2 + off_phase);
            size_t o_end = off_phase + ALIGN128_F32(batch * hs);
            if (o_end > off) off = o_end;
            at_out_b = ALLOC_B(batch * q_dim);
        }
        if (off > max_off) max_off = off;
    }

    off = off_phase;
    float *mlp_gate_b = ALLOC_B(batch * inter);
    float *mlp_up_b   = (float *)(g_prefill_l2 + off);
    float *mlp_o_b    = mlp_up_b;
    size_t up_bytes   = ALIGN128_F32(batch * inter);
    size_t mo_bytes   = ALIGN128_F32(batch * hs);
    off += (up_bytes > mo_bytes) ? up_bytes : mo_bytes;
    if (off > max_off) max_off = off;
    #undef ALLOC_B
    #undef ALIGN128_F32
    if (max_off > sizeof(g_prefill_l2)) return -3;

    float *scores    = (float *)(g_l2_scratch + 164u * 1024u);
    float *alpha_buf = (float *)(g_l2_scratch + 420u * 1024u);
    float *beta_buf  = (float *)(g_l2_scratch + 452u * 1024u);
    _Static_assert(164u * 1024u + (size_t)MAX_WORKERS * 16384u * sizeof(float) <= 420u * 1024u,
                   "qwen35 HMX prefill scores overlaps alpha_buf");
    _Static_assert(420u * 1024u + (size_t)HMX_MAX_BATCH * 64u * sizeof(float) <= 452u * 1024u,
                   "qwen35 HMX prefill alpha_buf overlaps beta_buf");
    _Static_assert(452u * 1024u + (size_t)HMX_MAX_BATCH * 64u * sizeof(float) <= sizeof(g_l2_scratch),
                   "qwen35 HMX prefill beta_buf exceeds g_l2_scratch");

    uint64_t acc_dn = 0, acc_attn = 0, acc_mlp = 0;
    hmx_invalidate_act_cache();

    if (sd->num_layers > 0u) {
        const qwen35_layer_desc_t *L0 = &sd->layers[0];
        dispatch_norm_fuse_b_ex(
            h_b, NULL, NULL, (const float *)(slab + L0->attn_norm_off), norm_b,
            eps, 1.0f, batch, hs, 0u, 0u
        );
        hmx_invalidate_act_cache();
    }

    for (uint32_t li = 0u; li < sd->num_layers; li++) {
        const qwen35_layer_desc_t *L = &sd->layers[li];
        uint32_t lk = L->is_full_attn;
        uint32_t md = L->mat_dtypes;
        uint32_t hp = L->had_log2_pack;
        uint32_t in_had = had_at(hp, 0u);
        uint32_t out_had = had_at(hp, 1u);
        uint64_t ts0 = read_utimer();
        float *layer_o_b = NULL;

        if (lk == QWEN35_LAYER_DELTANET) {
            uint64_t td0 = ts0;
            uint32_t qkv_dt = qwen35_mat_dtype_at(L, 0u), qkv_st = mat_is_striped(md, 0u);
            uint32_t g_dt   = qwen35_mat_dtype_at(L, 1u), g_st   = mat_is_striped(md, 1u);
            if (qwen35_hmx_mat_eligible(qkv_dt, in_had, qkv_dim, hs, batch)
                || qwen35_hmx_mat_eligible(g_dt, in_had, inner, hs, batch)) {
                hmx_prepare_act_f32(norm_b, batch, hs);
            }
            qwen35_prefill_mat(qkv_dt, qkv_st, in_had, slab + L->qkv_qs_off, slab + L->qkv_hi_off, (const uint16_t *)(slab + L->qkv_sc_off), norm_b, qkv_dim, hs, batch, dn_qkv_b, hmx_counts);
            qwen35_prefill_mat(g_dt, g_st, in_had, slab + L->gate_dn_qs_off, slab + L->gate_dn_hi_off, (const uint16_t *)(slab + L->gate_dn_sc_off), norm_b, inner, hs, batch, dn_z_b, hmx_counts);
            uint64_t td1 = read_utimer();
            dn_sub[0] += td1 - td0;
            dispatch_f32_gemm_ab_b(
                (const float *)(slab + L->ssm_alpha_f32_off),
                (const float *)(slab + L->ssm_beta_f32_off),
                norm_b, alpha_buf, beta_buf, n_vh, hs, batch, 64u
            );
            uint64_t td2 = read_utimer();
            dn_sub[1] += td2 - td1;

            g_ctx.job_kind = JOB_KIND_CONV_SILU_B;
            g_ctx.conv_job.conv_w = (const float *)(slab + L->ssm_conv1d_off);
            g_ctx.conv_job.conv_hist = (float *)(state_buf + L->state_conv_off);
            g_ctx.conv_job.conv_out = dn_qkv_b;
            g_ctx.conv_job.qkv_dim = qkv_dim;
            g_ctx.conv_job.batch = batch;
            g_ctx.conv_job.snap_conv_base = NULL;
            g_ctx.conv_job.snap_conv_stride_f32 = 0u;
            dispatch_current_job();
            uint64_t td3 = read_utimer();
            dn_sub[2] += td3 - td2;

            g_ctx.job_kind = JOB_KIND_DELTANET_B;
            g_ctx.dn_job.q_all = dn_qkv_b;
            g_ctx.dn_job.z_all = dn_z_b;
            g_ctx.dn_job.alpha = alpha_buf;
            g_ctx.dn_job.beta_raw = beta_buf;
            g_ctx.dn_job.ssm_a = (const float *)(slab + L->ssm_a_off);
            g_ctx.dn_job.ssm_dt_bias = (const float *)(slab + L->ssm_dt_bias_off);
            g_ctx.dn_job.ssm_norm = (const float *)(slab + L->ssm_norm_off);
            g_ctx.dn_job.s_state = (float *)(state_buf + L->state_s_off);
            g_ctx.dn_job.y_out = dn_attn_b;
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
            g_ctx.dn_job.snap_s_base = NULL;
            g_ctx.dn_job.snap_s_stride_f32 = 0u;
            dispatch_current_job();
            uint64_t td4 = read_utimer();
            dn_sub[3] += td4 - td3;

            {
                hmx_invalidate_act_cache();
                uint32_t out_dt = qwen35_mat_dtype_at(L, 3u), out_st = mat_is_striped(md, 3u);
                if (qwen35_hmx_mat_eligible(out_dt, out_had, hs, inner, batch)) {
                    hmx_prepare_act_f32(dn_attn_b, batch, inner);
                }
                qwen35_prefill_mat(out_dt, out_st, out_had, slab + L->ssm_out_qs_off, slab + L->ssm_out_hi_off, (const uint16_t *)(slab + L->ssm_out_sc_off), dn_attn_b, hs, inner, batch, dn_o_b, hmx_counts);
            }
            uint64_t td5 = read_utimer();
            dn_sub[0] += td5 - td4;
            layer_o_b = dn_o_b;
            acc_dn += td5 - ts0;
        } else if (lk == QWEN35_LAYER_SHORTCONV) {
            uint64_t td0 = ts0;
            uint32_t in_dt = qwen35_mat_dtype_at(L, 0u), in_st = mat_is_striped(md, 0u);
            if (qwen35_hmx_mat_eligible(in_dt, in_had, 3u * hs, hs, batch)) {
                hmx_prepare_act_f32(norm_b, batch, hs);
            }
            qwen35_prefill_mat(in_dt, in_st, in_had, slab + L->qkv_qs_off, slab + L->qkv_hi_off, (const uint16_t *)(slab + L->qkv_sc_off), norm_b, 3u * hs, hs, batch, sc_bcx_b, hmx_counts);
            uint64_t td1 = read_utimer();
            dn_sub[0] += td1 - td0;
            g_ctx.job_kind = JOB_KIND_SHORTCONV;
            g_ctx.shortconv_job.bcx_in = sc_bcx_b;
            g_ctx.shortconv_job.conv_w_t = (const float *)(slab + L->ssm_conv1d_off);
            g_ctx.shortconv_job.conv_hist = (float *)(state_buf + L->state_conv_off);
            g_ctx.shortconv_job.y_out = sc_y_b;
            g_ctx.shortconv_job.hs = hs;
            g_ctx.shortconv_job.kernel = sd->conv_kernel;
            g_ctx.shortconv_job.batch = batch;
            g_ctx.shortconv_job.snap_conv_base = NULL;
            g_ctx.shortconv_job.snap_stride_f32 = 0u;
            dispatch_current_job();
            uint64_t td2 = read_utimer();
            dn_sub[2] += td2 - td1;
            {
                hmx_invalidate_act_cache();
                uint32_t out_dt = qwen35_mat_dtype_at(L, 3u), out_st = mat_is_striped(md, 3u);
                if (qwen35_hmx_mat_eligible(out_dt, out_had, hs, hs, batch)) {
                    hmx_prepare_act_f32(sc_y_b, batch, hs);
                }
                qwen35_prefill_mat(out_dt, out_st, out_had, slab + L->ssm_out_qs_off, slab + L->ssm_out_hi_off, (const uint16_t *)(slab + L->ssm_out_sc_off), sc_y_b, hs, hs, batch, sc_o_b, hmx_counts);
            }
            uint64_t td3 = read_utimer();
            dn_sub[0] += td3 - td2;
            layer_o_b = sc_o_b;
            acc_dn += td3 - ts0;
        } else {
            uint32_t is_sliding = (lk == QWEN35_LAYER_SLIDING_ATTN) ? 1u : 0u;
            uint32_t layer_kv_cap = is_sliding ? qwen35_sw_kv_cap(sd) : sd->kv_capacity;
            uint32_t eff_sw = is_sliding ? ((sd->sliding_window < layer_kv_cap) ? sd->sliding_window : layer_kv_cap) : 0u;
            uint32_t layer_rot = (is_sliding && dual_rope) ? hd : rotary_dim;
            const float *layer_aux = (is_sliding && dual_rope) ? (aux_all + (size_t)batch * 128u) : aux_all;
            uint32_t q_rows = gated_attn ? (q_dim * 2u) : q_dim;

            uint32_t q_dt = qwen35_mat_dtype_at(L, 0u), q_st = mat_is_striped(md, 0u);
            uint32_t k_dt = qwen35_mat_dtype_at(L, 1u), k_st = mat_is_striped(md, 1u);
            uint32_t v_dt = qwen35_mat_dtype_at(L, 2u), v_st = mat_is_striped(md, 2u);
            if (qwen35_hmx_mat_eligible(q_dt, in_had, q_rows, hs, batch)
                || qwen35_hmx_mat_eligible(k_dt, in_had, kv_dim, hs, batch)
                || qwen35_hmx_mat_eligible(v_dt, in_had, kv_dim, hs, batch)) {
                hmx_prepare_act_f32(norm_b, batch, hs);
            }
            qwen35_prefill_mat(q_dt, q_st, in_had, slab + L->q_qs_off, slab + L->q_hi_off, (const uint16_t *)(slab + L->q_sc_off), norm_b, q_rows, hs, batch, gated_attn ? q_raw_b : q_buf_b, hmx_counts);
            qwen35_prefill_mat(k_dt, k_st, in_had, slab + L->k_qs_off, slab + L->k_hi_off, (const uint16_t *)(slab + L->k_sc_off), norm_b, kv_dim, hs, batch, k_b, hmx_counts);
            qwen35_prefill_mat(v_dt, v_st, in_had, slab + L->v_qs_off, slab + L->v_hi_off, (const uint16_t *)(slab + L->v_sc_off), norm_b, kv_dim, hs, batch, v_b, hmx_counts);
            if (head_gate) {
                dispatch_f32_gemm_ab_b(
                    (const float *)(slab + L->head_gate_f32_off), NULL,
                    norm_b, alpha_buf, NULL, n_heads, hs, batch, 64u
                );
            }

            uint32_t kv_fmt = (sd->flags & QWEN35_SLAB_FLAG_KV_Q8) ? KV_FMT_Q8 : KV_FMT_F16;
            float *kv_k_base = (float *)(state_buf + L->kv_k_off);
            float *kv_v_base = (float *)(state_buf + L->kv_v_off);
            uint32_t sw_wrap_hazard = (is_sliding && layer_kv_cap > 0u && (pos0 + batch) > layer_kv_cap && (eff_sw + batch - 1u) > layer_kv_cap) ? 1u : 0u;

            g_ctx.job_kind = JOB_KIND_QKV_NORM_ROPE_B;
            g_ctx.qkv_rope_job.mode = 1u;
            g_ctx.qkv_rope_job.q_src = gated_attn ? q_raw_b : q_buf_b;
            g_ctx.qkv_rope_job.q_dst = q_buf_b;
            g_ctx.qkv_rope_job.gate_dst = gated_attn ? at_gate_b : NULL;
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

            if (sw_wrap_hazard) {
                uint64_t thv0 = read_utimer();
                run_qwen35_attn_sw_wrap_loop(
                    q_buf_b, gated_attn ? at_gate_b : NULL, head_gate ? alpha_buf : NULL,
                    k_b, v_b, at_out_b, scores, kv_k_base, kv_v_base,
                    attn_scale, n_heads, n_kv, hd, layer_kv_cap, eff_sw, kv_fmt, batch, pos0
                );
                attn_sub[3] += read_utimer() - thv0;
            } else if (hmx_attn_can_handle(kv_fmt, batch, hd)) {
                if (hmx_attn_q8_gqa(
                        q_buf_b, kv_k_base, kv_v_base, at_out_b, attn_scale,
                        n_heads, n_kv, hd, layer_kv_cap, is_sliding, batch, pos0,
                        eff_sw, attn_sub)) {
                    uint64_t tg0 = read_utimer();
                    if (gated_attn) {
                        qwen35_apply_attn_gate_f32_b(at_out_b, at_gate_b, batch, q_dim);
                    }
                    if (head_gate) {
                        qwen35_apply_head_gate_f32_b(at_out_b, alpha_buf, batch, n_heads, hd, 64u);
                    }
                    if (gated_attn || head_gate) {
                        attn_sub[3] += read_utimer() - tg0;
                    }
                } else {
                    __atomic_store_n(&g_hmx.ok, 0u, __ATOMIC_RELEASE);
                    g_hmx.step = HMX_STEP_RUNTIME_OFF;
                    hmx_release_op_lock();
                    hmx_counts[1]++;
                    uint64_t tfb0 = read_utimer();
                    run_qwen35_attn_hvx_chunked(
                        q_buf_b, gated_attn ? at_gate_b : NULL, head_gate ? alpha_buf : NULL,
                        at_out_b, scores, kv_k_base, kv_v_base,
                        attn_scale, n_heads, n_kv, hd, layer_kv_cap, is_sliding, eff_sw, kv_fmt, batch, pos0
                    );
                    attn_sub[3] += read_utimer() - tfb0;
                }
            } else {
                uint64_t thv0 = read_utimer();
                run_qwen35_attn_hvx_chunked(
                    q_buf_b, gated_attn ? at_gate_b : NULL, head_gate ? alpha_buf : NULL,
                    at_out_b, scores, kv_k_base, kv_v_base,
                    attn_scale, n_heads, n_kv, hd, layer_kv_cap, is_sliding, eff_sw, kv_fmt, batch, pos0
                );
                attn_sub[3] += read_utimer() - thv0;
            }

            {
                hmx_invalidate_act_cache();
                uint32_t out_dt = qwen35_mat_dtype_at(L, 3u), out_st = mat_is_striped(md, 3u);
                if (qwen35_hmx_mat_eligible(out_dt, out_had, hs, q_dim, batch)) {
                    hmx_prepare_act_f32(at_out_b, batch, q_dim);
                }
                qwen35_prefill_mat(out_dt, out_st, out_had, slab + L->o_qs_off, slab + L->o_hi_off, (const uint16_t *)(slab + L->o_sc_off), at_out_b, hs, q_dim, batch, at_o_b, hmx_counts);
            }
            layer_o_b = at_o_b;
            acc_attn += read_utimer() - ts0;
        }

        uint64_t ts1 = read_utimer();
        uint32_t gate_dt = qwen35_mat_dtype_at(L, 4u), gate_st = mat_is_striped(md, 4u);
        uint32_t up_dt   = qwen35_mat_dtype_at(L, 5u), up_st   = mat_is_striped(md, 5u);
        uint32_t down_dt = qwen35_mat_dtype_at(L, 6u), down_st = mat_is_striped(md, 6u);
        uint32_t gu_had  = had_at(hp, 2u);
        uint32_t dn_had  = had_at(hp, 3u);
        const float *post_op_nw = sandwich ? (const float *)(slab + L->post_op_norm_off) : NULL;
        dispatch_norm_fuse_b_ex(
            h_b, layer_o_b, post_op_nw, (const float *)(slab + L->post_attn_norm_off), norm_b,
            eps, 1.0f, batch, hs, 0u, 0u
        );
        hmx_invalidate_act_cache();

        int mlp_fused_ok = 0;
        if (qwen35_hmx_mat_eligible(gate_dt, gu_had, inter, hs, batch)
            && qwen35_hmx_mat_eligible(up_dt, gu_had, inter, hs, batch)
            && qwen35_hmx_mat_eligible(down_dt, dn_had, hs, inter, batch)) {
            if (dispatch_hmx_fused_mlp_b(
                    norm_b, HMX_ACT_SILU,
                    gate_dt, slab + L->ffn_gate_qs_off, slab + L->ffn_gate_hi_off, (const uint16_t *)(slab + L->ffn_gate_sc_off), gate_st,
                    up_dt,   slab + L->ffn_up_qs_off,   slab + L->ffn_up_hi_off,   (const uint16_t *)(slab + L->ffn_up_sc_off),   up_st,
                    down_dt, slab + L->ffn_down_qs_off, slab + L->ffn_down_hi_off, (const uint16_t *)(slab + L->ffn_down_sc_off), down_st,
                    hs, inter, batch, mlp_o_b,
                    NULL, NULL, NULL)) {
                hmx_counts[0] += 3u;
                mlp_fused_ok = 1;
            } else if (!hmx_is_ready()) {
                hmx_release_op_lock();
                hmx_counts[1]++;
            }
        }
        if (!mlp_fused_ok) {
            if (qwen35_hmx_mat_eligible(gate_dt, gu_had, inter, hs, batch)
                || qwen35_hmx_mat_eligible(up_dt, gu_had, inter, hs, batch)) {
                hmx_prepare_act_f32(norm_b, batch, hs);
            }
            qwen35_prefill_mat(gate_dt, gate_st, gu_had, slab + L->ffn_gate_qs_off, slab + L->ffn_gate_hi_off, (const uint16_t *)(slab + L->ffn_gate_sc_off), norm_b, inter, hs, batch, mlp_gate_b, hmx_counts);
            qwen35_prefill_mat(up_dt,   up_st,   gu_had, slab + L->ffn_up_qs_off,   slab + L->ffn_up_hi_off,   (const uint16_t *)(slab + L->ffn_up_sc_off),   norm_b, inter, hs, batch, mlp_up_b,   hmx_counts);

            qwen35_swiglu_f32_b_inplace(mlp_gate_b, mlp_up_b, batch, inter);
            hmx_invalidate_act_cache();

            if (qwen35_hmx_mat_eligible(down_dt, dn_had, hs, inter, batch)) {
                hmx_prepare_act_f32(mlp_gate_b, batch, inter);
            }
            qwen35_prefill_mat(down_dt, down_st, dn_had, slab + L->ffn_down_qs_off, slab + L->ffn_down_hi_off, (const uint16_t *)(slab + L->ffn_down_sc_off), mlp_gate_b, hs, inter, batch, mlp_o_b, hmx_counts);
        }

        {
            const float *post_ffn_nw = sandwich ? (const float *)(slab + L->post_ffn_norm_off) : NULL;
            if (li + 1u < sd->num_layers) {
                const qwen35_layer_desc_t *Ln = &sd->layers[li + 1u];
                dispatch_norm_fuse_b_ex(
                    h_b, mlp_o_b, post_ffn_nw, (const float *)(slab + Ln->attn_norm_off), norm_b,
                    eps, 1.0f, batch, hs, 0u, 0u
                );
                hmx_invalidate_act_cache();
            } else {
                dispatch_norm_fuse_b_ex(h_b, mlp_o_b, post_ffn_nw, NULL, NULL, eps, 1.0f, batch, hs, 0u, 0u);
                hmx_invalidate_act_cache();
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
    if (batch == 0u || batch > HMX_MAX_BATCH) return -2;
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
    uint64_t hmx_counts[2] = {0, 0};
    uint64_t attn_sub[4] = {0, 0, 0, 0};
    uint64_t dn_sub[4] = {0, 0, 0, 0};

    __builtin_memcpy(h_b, h_in, (size_t)batch * hs * sizeof(float));
    hmx_invalidate_act_cache();

    int locked = 0;
    locked = hvx_enter();
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    int rc;
    if (batch > MAX_PREFILL_B || (batch >= HMX_PREFILL_MIN_B && hmx_is_ready())) {
        rc = run_qwen35_slab_batch_hmx_body(
            slab, sd, sd->pos, batch, aux_all, state_buf, sub_ticks, hmx_counts, attn_sub, dn_sub
        );
    } else {
        g_qwen35_dn_sub = dn_sub;
        rc = run_qwen35_slab_batch_body(
            slab, sd, sd->pos, batch, aux_all, state_buf, snap_buf, snap_stride_f32, sub_ticks
        );
        g_qwen35_dn_sub = NULL;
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
    if (pra[n_in + 2].buf.nLen >= 7u * sizeof(uint64_t)) {
        stats[4] = sub_ticks[0];
        stats[5] = sub_ticks[1];
        stats[6] = sub_ticks[2];
    }
    if (pra[n_in + 2].buf.nLen >= 9u * sizeof(uint64_t)) {
        stats[7] = hmx_counts[0];
        stats[8] = hmx_counts[1];
    }
    if (pra[n_in + 2].buf.nLen >= 13u * sizeof(uint64_t)) {
        for (uint32_t k = 0u; k < 4u; k++) stats[9u + k] = attn_sub[k];
    }
    if (pra[n_in + 2].buf.nLen >= 17u * sizeof(uint64_t)) {
        for (uint32_t k = 0u; k < 4u; k++) stats[13u + k] = dn_sub[k];
    }
    return 0;
}
