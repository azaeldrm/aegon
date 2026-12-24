// Qwen3.5 and LFM layers, batched.
// Part of aegon_dsp_skel.c, included there in order.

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
