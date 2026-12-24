// Gemma 4 layers, one token (Method 4), and the auxiliary hidden-state tap.
// Part of aegon_dsp_skel.c, included there in order.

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
    uint32_t kv_format;          // KV_FMT_F16 (1) or KV_FMT_Q8 (2)
    layer_desc_t layers[MAX_SLAB_LAYERS];
} slab_desc_t;
_Static_assert(sizeof(slab_desc_t) == 48u + MAX_SLAB_LAYERS * 192u,
               "slab_desc_t ABI size mismatch with Rust SlabDesc");
_Static_assert(__builtin_offsetof(slab_desc_t, layers) == 48u,
               "slab_desc_t layers offset mismatch");

// in[0]: slab_buf (or 4-byte dummy when sd->slab_dsp_va != 0 via remote_mem_map)
// in[1]: slab_desc_t
// in[2]: aux_buf [cos_s(128), sin_s(128), cos_f(256), sin_f(256), ple_slab(num_layers * ple_dim)]
// in[3]: h_in[hidden_size] (float)
// out[0]: h_out[hidden_size] (float)
// out[1]: kv_buf (or 4-byte dummy when sd->kv_dsp_va != 0 via remote_mem_map)
// out[2]: uint64_t[11] { cycles, utimer_ticks, layers_run, status, sub-op ticks[7] }
static inline int gemma4_slab_check_striped(const slab_desc_t *sd) {
    if (sd->num_layers > MAX_SLAB_LAYERS) return -2;
    if (sd->kv_format != KV_FMT_F16 && sd->kv_format != KV_FMT_Q8) return -2;
    uint32_t cap_lim = kv_max_capacity_for_fmt(sd->kv_format);
    for (uint32_t li = 0u; li < sd->num_layers; li++) {
        const layer_desc_t *L = &sd->layers[li];
        if ((L->mat_dtypes & MAT_STRIPE_MASK_ALL) != 0u && !striped_vtcm_ready()) {
            return -2;
        }
        if (L->kv_capacity == 0u || L->kv_capacity > cap_lim) return -2;
        if (L->head_dim < 64u || L->head_dim > 512u || (L->head_dim & 63u) != 0u) return -2;
        if (sd->kv_format == KV_FMT_Q8 && !kv_q8_valid_hd(L->head_dim)) return -2;
    }
    return 0;
}

static void run_gemma4_slab_b1_body(
    const uint8_t *slab,
    const slab_desc_t *sd,
    uint32_t pos,
    const float *cos_s,
    const float *sin_s,
    const float *cos_f,
    const float *sin_f,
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
    _Static_assert(320u * 1024u + 256u * 1024u <= sizeof(g_l2_scratch), "Gemma 4 decode scratch exceeds g_l2_scratch");

    uint64_t acc_qkv = 0, acc_attn = 0, acc_o = 0, acc_gu = 0, acc_geglu = 0, acc_down = 0, acc_ple = 0;

    (void)norm_buf;
    if (sd->num_layers > 0u) {
        const layer_desc_t *L0 = &sd->layers[0];
        uint32_t md0 = L0->mat_dtypes;
        uint32_t qm0 = qmask_for_mat(mat_dtype_at(md0, 0u), mat_is_striped(md0, 0u));
        if (!L0->is_kv_shared) {
            qm0 |= qmask_for_mat(mat_dtype_at(md0, 1u), mat_is_striped(md0, 1u));
            qm0 |= qmask_for_mat(mat_dtype_at(md0, 2u), mat_is_striped(md0, 2u));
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
        dispatch_mat_gemv_ex(mat_dtype_at(md, 0u), mat_is_striped(md, 0u), slab + L->q_qs_off, slab + L->q_hi_off, (const uint16_t *)(slab + L->q_sc_off), q_dim, hs, q_buf);

        const float *q_nw = (const float *)(slab + L->q_norm_off);
        for (uint32_t head = 0; head < n_heads; head++) {
            float *qh = q_buf + head * hd;
            dsp_rmsnorm(qh, q_nw, hd, eps, qh);
            hvx_rope_head(qh, hd, cos_t, sin_t);
        }

        uint8_t *kv_k_raw = kv_buf + L->kv_k_off;
        uint8_t *kv_v_raw = kv_buf + L->kv_v_off;
        uint32_t kv_fmt = sd->kv_format;
        uint32_t kv_stride = n_kv * hd;

        if (!L->is_kv_shared) {
            dispatch_mat_gemv_ex(mat_dtype_at(md, 1u), mat_is_striped(md, 1u), slab + L->k_qs_off, slab + L->k_hi_off, (const uint16_t *)(slab + L->k_sc_off), kv_dim, hs, k_buf);
            dispatch_mat_gemv_ex(mat_dtype_at(md, 2u), mat_is_striped(md, 2u), slab + L->v_qs_off, slab + L->v_hi_off, (const uint16_t *)(slab + L->v_sc_off), kv_dim, hs, v_buf);
            const float *k_nw = (const float *)(slab + L->k_norm_off);
            uint32_t slot = pos;
            if (L->is_sliding && L->kv_capacity > 0u) {
                while (slot >= L->kv_capacity) slot -= L->kv_capacity;
            }
            if (kv_fmt == KV_FMT_Q8) {
                for (uint32_t head = 0; head < n_kv; head++) {
                    size_t hs_idx = (size_t)head * L->kv_capacity + slot;
                    float *kh = k_buf + head * hd;
                    dsp_rmsnorm(kh, k_nw, hd, eps, kh);
                    hvx_rope_head(kh, hd, cos_t, sin_t);
                    float *vh = v_buf + head * hd;
                    dsp_rmsnorm(vh, NULL, hd, eps, vh);
                    kv_q8_store_kv_row(kv_k_raw, kv_v_raw, kh, vh, hs_idx, n_kv, L->kv_capacity, hd);
                }
            } else {
                uint16_t *kv_k_hf = (uint16_t *)kv_k_raw;
                uint16_t *kv_v_hf = (uint16_t *)kv_v_raw;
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
        }
        (void)head_tmp;
        uint64_t ts1 = read_utimer(); acc_qkv += ts1 - ts0;

        // 2. 4-HVX Head-Major GQA Attention (Gemma 4 scaling = 1.0, F16 or Q8)
        uint32_t sw = sd->sliding_window ? sd->sliding_window : L->kv_capacity;
        uint32_t start_pos = (L->is_sliding && pos + 1u > sw) ? (pos + 1u - sw) : 0u;
        uint32_t seq_len = pos + 1u - start_pos;
        g_ctx.job_kind = JOB_KIND_ATTN;
        g_ctx.attn_job.q_buf = q_buf;
        g_ctx.attn_job.kv_k_base = (const float *)kv_k_raw;
        g_ctx.attn_job.kv_v_base = (const float *)kv_v_raw;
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
        g_ctx.attn_job.kv_fmt = kv_fmt;
        g_ctx.attn_job.head_gate_buf = NULL;
        dispatch_current_job();
        uint64_t ts2 = read_utimer(); acc_attn += ts2 - ts1;

        // 3. O projection + FUSED (post_attn_norm + residual + pre_ffn_norm + FWHT + 4T quant in 1 barrier!)
        {
            uint32_t o_dt = mat_dtype_at(md, 3u);
            uint32_t o_st = mat_is_striped(md, 3u);
            dispatch_quant_act_ex(attn_out, q_dim, qmask_for_mat(o_dt, o_st), had_at(hp, 1u));
            dispatch_mat_gemv_ex(o_dt, o_st, slab + L->o_qs_off, slab + L->o_hi_off, (const uint16_t *)(slab + L->o_sc_off), hs, q_dim, o_buf);
        }
        uint32_t gate_dt = mat_dtype_at(md, 4u), gate_st = mat_is_striped(md, 4u);
        uint32_t up_dt   = mat_dtype_at(md, 5u), up_st   = mat_is_striped(md, 5u);
        uint32_t down_dt = mat_dtype_at(md, 6u), down_st = mat_is_striped(md, 6u);
        uint32_t gu_qmask = qmask_for_mat(gate_dt, gate_st) | qmask_for_mat(up_dt, up_st);
        dispatch_norm_res_quant_ex(
            h, o_buf, (const float *)(slab + L->post_attn_norm_off),
            (const float *)(slab + L->pre_ffn_norm_off), NULL, eps, 1.0f, hs, gu_qmask, had_at(hp, 2u)
        );
        uint64_t ts3 = read_utimer(); acc_o += ts3 - ts2;

        // 4. MLP (GeGLU): FUSED 1-dispatch gate+up+GeGLU+FWHT+quant -> down (Q4/Q3/Q2_G32/Q2_G64!)
        uint32_t down_had = had_at(hp, 3u);
        if (gate_dt == up_dt && gate_st == up_st && gate_st != 0u
            && (inter & 511u) == 0u
            && (down_dt == MAT_DTYPE_Q3_G32 || down_dt == MAT_DTYPE_Q4_G32)
            && !(down_dt == MAT_DTYPE_Q3_G32 && down_st != 0u)) {
            uint32_t dst_b1_plain = (down_st == 0u) ? 1u : 0u;
            if (gate_dt == MAT_DTYPE_Q3_G32) {
                dispatch_q3_stripe_glu_b(
                    slab + L->gate_qs_off, slab + L->gate_hi_off, (const uint16_t *)(slab + L->gate_sc_off),
                    slab + L->up_qs_off,   slab + L->up_hi_off,   (const uint16_t *)(slab + L->up_sc_off),
                    inter, hs, 1u, 0u, down_dt, down_had, down_st, dst_b1_plain
                );
            } else {
                dispatch_q4_stripe_glu_b(
                    slab + L->gate_qs_off, (const uint16_t *)(slab + L->gate_sc_off),
                    slab + L->up_qs_off,   (const uint16_t *)(slab + L->up_sc_off),
                    inter, hs, 1u, 0u, down_dt, down_had, down_st, dst_b1_plain
                );
            }
        } else if (gate_dt == up_dt && gate_st == 0u && up_st == 0u && down_st == 0u) {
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
            dispatch_mat_gemv_ex(gate_dt, gate_st, slab + L->gate_qs_off, slab + L->gate_hi_off, (const uint16_t *)(slab + L->gate_sc_off), inter, hs, gate_buf);
            dispatch_mat_gemv_ex(up_dt,   up_st,   slab + L->up_qs_off,   slab + L->up_hi_off,   (const uint16_t *)(slab + L->up_sc_off),   inter, hs, up_buf);
            dispatch_glu_quant_ex_st(gate_buf, up_buf, inter, 0u, down_dt, down_had, down_st);
        }
        uint64_t ts4 = read_utimer(); acc_gu += ts4 - ts3;
        uint64_t ts5 = ts4;
        dispatch_mat_gemv_ex(down_dt, down_st, slab + L->down_qs_off, slab + L->down_hi_off, (const uint16_t *)(slab + L->down_sc_off), hs, inter, down_buf);

        // 5 & 6. PLE Residual Injection + Layer Scalar + fused next-layer in_norm + FWHT + quant!
        const float *next_in_nw = (li + 1u < sd->num_layers)
            ? (const float *)(slab + sd->layers[li + 1u].in_norm_off)
            : NULL;
        uint32_t next_qmask = QMASK_Q4;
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
            dispatch_norm_res_quant_ex(
                h, down_buf, (const float *)(slab + L->post_ffn_norm_off),
                NULL, NULL, eps, 1.0f, hs, qmask_for_mat(pg_dt, pg_st), had_at(hp, 4u)
            );
            uint64_t ts6 = read_utimer(); acc_down += ts6 - ts5;
            dispatch_mat_gemv_ex(pg_dt, pg_st, slab + L->ple_gate_qs_off, slab + L->ple_gate_hi_off, (const uint16_t *)(slab + L->ple_gate_sc_off), ple_dim, hs, ple_gate);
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
            dispatch_quant_act_ex(ple_gate, ple_dim, qmask_for_mat(pp_dt, pp_st), had_at(hp, 5u));
            dispatch_mat_gemv_ex(pp_dt, pp_st, slab + L->ple_proj_qs_off, slab + L->ple_proj_hi_off, (const uint16_t *)(slab + L->ple_proj_sc_off), hs, ple_dim, ple_proj);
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

    sub_ticks[0] += acc_qkv;
    sub_ticks[1] += acc_attn;
    sub_ticks[2] += acc_o;
    sub_ticks[3] += acc_gu;
    sub_ticks[4] += acc_geglu;
    sub_ticks[5] += acc_down;
    sub_ticks[6] += acc_ple;
}

static int op_run_layer_slab(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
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
    float *h = (float *)(g_l2_scratch + 0u);
    uint64_t sub_ticks[7] = {0};

    __builtin_memcpy(h, h_in, hs * sizeof(float));

    int locked = 0;
    locked = hvx_enter();

    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    run_gemma4_slab_b1_body(
        slab, sd, sd->pos, aux + 0, aux + 128, aux + 256, aux + 512, aux + 768,
        kv_buf, sub_ticks
    );
    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    hvx_leave(locked);

    __builtin_memcpy(h_out, h, hs * sizeof(float));
    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = sd->num_layers;
    stats[3] = 0;
    if (pra[n_in + 2].buf.nLen >= 11u * sizeof(uint64_t)) {
        for (uint32_t k = 0u; k < 7u; k++) stats[4u + k] = sub_ticks[k];
    }
    return 0;
}

// ============================================================================
// Target-side auxiliary hidden-state tap (for DSpark / EAGLE-3 speculative drafting).
// Configured via Method 16 (op_code == 2, flags == 6). Zero overhead when num_taps == 0.
// Layout in tap_buf: [B, num_taps, hs] row-major FP32 (row_stride_f32 == num_taps * hs).
// ============================================================================
#define AEGON_AUX_TAP_MAX_LAYERS 8u
typedef struct {
    uint32_t tap_buf_dsp_va;                       // 0 => disabled
    uint32_t row_stride_f32;                       // num_taps * hs
    uint32_t hs;                                   // hidden_size
    uint32_t num_taps;                             // 0..=AEGON_AUX_TAP_MAX_LAYERS
    uint32_t tap_layers[AEGON_AUX_TAP_MAX_LAYERS]; // ordered layer indices
} aegon_aux_tap_cfg_t;
_Static_assert(sizeof(aegon_aux_tap_cfg_t) == 48u, "aegon_aux_tap_cfg_t ABI size mismatch");

static aegon_aux_tap_cfg_t g_aux_tap;
static uint32_t g_q4_cur_layer_idx = 0u;

static inline uint32_t dsp_mod_u32(uint32_t x, uint32_t cap) {
    if ((cap & (cap - 1u)) == 0u) return x & (cap - 1u);
    while (x >= cap) x -= cap;
    return x;
}

static inline void aegon_aux_tap_record_b1(uint32_t layer_idx, const float *h, uint32_t hs) {
    if (__builtin_expect(g_aux_tap.num_taps == 0u, 1)) return;
    uint32_t n = g_aux_tap.num_taps;
    for (uint32_t k = 0u; k < n; k++) {
        if (g_aux_tap.tap_layers[k] == layer_idx) {
            float *dst = (float *)(uintptr_t)g_aux_tap.tap_buf_dsp_va + (size_t)k * hs;
            __builtin_memcpy(dst, h, (size_t)hs * sizeof(float));
            udma_dcache_clean_range(dst, (size_t)hs * sizeof(float));
            return;
        }
    }
}

static inline void aegon_aux_tap_record_batch(
    uint32_t layer_idx, const float *h_b, uint32_t batch, uint32_t hs, uint32_t h_stride_f32
) {
    if (__builtin_expect(g_aux_tap.num_taps == 0u, 1)) return;
    uint32_t n = g_aux_tap.num_taps;
    for (uint32_t k = 0u; k < n; k++) {
        if (g_aux_tap.tap_layers[k] == layer_idx) {
            float *base = (float *)(uintptr_t)g_aux_tap.tap_buf_dsp_va;
            uint32_t rstride = g_aux_tap.row_stride_f32;
            for (uint32_t t = 0u; t < batch; t++) {
                float *dst = base + (size_t)t * rstride + (size_t)k * hs;
                __builtin_memcpy(dst, h_b + (size_t)t * h_stride_f32, (size_t)hs * sizeof(float));
                udma_dcache_clean_range(dst, (size_t)hs * sizeof(float));
            }
            return;
        }
    }
}
