// Qwen3.5 and LFM layers, one token (Method 7).
// Part of aegon_dsp_skel.c, included there in order.

// ============================================================================
// Method 7: Run a contiguous slab of Qwen3.5 / LFM3 / LFM2.5 dense layers
// inside ONE FastRPC call! Supports DeltaNet, Full GQA, Sliding GQA, ShortConv.
// ============================================================================
#define QWEN35_LAYER_DELTANET     0u
#define QWEN35_LAYER_FULL_ATTN    1u
#define QWEN35_LAYER_SLIDING_ATTN 2u
#define QWEN35_LAYER_SHORTCONV    3u

typedef struct {
    uint32_t layer_idx;
    uint32_t is_full_attn;       // QWEN35_LAYER_* (0=DeltaNet, 1=FullAttn, 2=SlidingAttn, 3=ShortConv)
    uint32_t attn_norm_off;
    uint32_t post_attn_norm_off;
    // DeltaNet / ShortConv offsets (when is_full_attn == 0 or 3)
    // ShortConv reuses: qkv_* = in_proj [3*hs, hs], ssm_out_* = out_proj [hs, hs],
    //                   ssm_conv1d_off = transposed [k, hs] F32 conv weight,
    //                   state_conv_off = [(k-1)*hs] F32 history, snap_conv_off = snapshot.
    // SlidingAttn also uses snap_conv_off / snap_s_off for saved overwritten K / V ring slots.
    uint32_t qkv_qs_off, qkv_sc_off;
    uint32_t gate_dn_qs_off, gate_dn_sc_off;
    uint32_t ssm_out_qs_off, ssm_out_sc_off;
    uint32_t ssm_alpha_f32_off;  // [n_v_heads * hs] exact F32
    uint32_t ssm_beta_f32_off;   // [n_v_heads * hs] exact F32
    uint32_t ssm_conv1d_off;     // DeltaNet: [qkv_dim * 4] F32; ShortConv: [k * hs] transposed F32
    uint32_t ssm_a_off;          // [n_v_heads] F32
    uint32_t ssm_dt_bias_off;    // [n_v_heads] F32
    uint32_t ssm_norm_off;       // [d_v] F32
    uint32_t state_conv_off;     // in state_buf: DeltaNet [3 * qkv_dim], ShortConv [(k-1) * hs] F32
    uint32_t state_s_off;        // in state_buf: [n_v_heads * d_k * d_v] F32 (128B aligned)
    uint32_t snap_conv_off;      // in snap_buf slot (128B aligned)
    uint32_t snap_s_off;         // in snap_buf slot (128B aligned)
    // Full / Sliding Attention offsets (when is_full_attn == 1 or 2)
    uint32_t q_qs_off, q_sc_off;
    uint32_t k_qs_off, k_sc_off;
    uint32_t v_qs_off, v_sc_off;
    uint32_t o_qs_off, o_sc_off;
    uint32_t q_norm_off;
    uint32_t k_norm_off;
    uint32_t kv_k_off;           // in state_buf
    uint32_t kv_v_off;           // in state_buf
    // SwiGLU MLP offsets (every layer)
    uint32_t ffn_gate_qs_off, ffn_gate_sc_off;
    uint32_t ffn_up_qs_off, ffn_up_sc_off;
    uint32_t ffn_down_qs_off, ffn_down_sc_off;
    // Q3_G32 mixed-precision descriptors (q3_mask bit 0=qkv/q, 1=gate_dn/k, 2=v, 3=ssm_out/o, 4=ffn_gate, 5=ffn_up, 6=ffn_down)
    uint32_t q3_mask;
    uint32_t qkv_hi_off;
    uint32_t gate_dn_hi_off;
    uint32_t ssm_out_hi_off;
    uint32_t q_hi_off;
    uint32_t k_hi_off;
    uint32_t v_hi_off;
    uint32_t o_hi_off;
    uint32_t ffn_gate_hi_off;
    uint32_t ffn_up_hi_off;
    uint32_t ffn_down_hi_off;
    // Sub-3-bit Q2 + Hadamard extensions:
    // mat_dtypes: 2 bits/slot (0=Q4,1=Q3,2=Q2_G32,3=Q2_G64) for slots 0=qkv/q,1=gate_dn/k,2=v,3=ssm_out/o,4=ffn_gate,5=ffn_up,6=ffn_down
    // had_log2_pack: 4 bits/group: [3:0]=in, [7:4]=out, [11:8]=gu, [15:12]=down
    uint32_t mat_dtypes;
    uint32_t had_log2_pack;
    // LFM3 sandwich norms + per-head sigmoid attention gate (0 when unused):
    uint32_t post_op_norm_off;   // [hs] F32 when QWEN35_SLAB_FLAG_SANDWICH_NORM
    uint32_t post_ffn_norm_off;  // [hs] F32 when QWEN35_SLAB_FLAG_SANDWICH_NORM
    uint32_t head_gate_f32_off;  // [n_heads * hs] F32 when QWEN35_SLAB_FLAG_HEAD_GATE
} qwen35_layer_desc_t;
_Static_assert(sizeof(qwen35_layer_desc_t) == 216, "qwen35_layer_desc_t ABI size mismatch with Rust Qwen35LayerDesc");

#define QWEN35_SLAB_FLAG_QK_NORM       (1u << 0)
#define QWEN35_SLAB_FLAG_GATED_ATTN    (1u << 1)
#define QWEN35_SLAB_FLAG_SANDWICH_NORM (1u << 2)
#define QWEN35_SLAB_FLAG_HEAD_GATE     (1u << 3)
#define QWEN35_SLAB_FLAG_DUAL_ROPE     (1u << 4)
#define QWEN35_SLAB_FLAG_KV_Q8         (1u << 5)

typedef struct {
    uint32_t num_layers;
    uint32_t pos;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t rotary_dim;
    uint32_t ssm_num_k_heads;
    uint32_t ssm_num_v_heads;
    uint32_t ssm_state_size;
    uint32_t ssm_inner_size;
    uint32_t kv_capacity;
    float    rms_norm_eps;
    uint32_t slab_dsp_va;
    uint32_t state_dsp_va;
    uint32_t snap_dsp_va;        // 0 during normal prefill; non-zero for speculative verify (B=2..8)
    uint32_t snap_step_stride;   // byte stride between snapshot slots (128B aligned)
    float    attention_scale;    // multiplier on q.k before softmax (0 -> fallback 1/sqrt(head_dim))
    uint32_t flags;              // QWEN35_SLAB_FLAG_*
    uint32_t conv_kernel;        // ShortConv kernel size (0 if none, 2..=8)
    uint32_t sliding_window;     // SlidingAttn window / ring capacity (0 if none, e.g. 256)
    qwen35_layer_desc_t layers[MAX_SLAB_LAYERS];
} qwen35_slab_desc_t;
_Static_assert(sizeof(qwen35_slab_desc_t) == 88u + MAX_SLAB_LAYERS * 216u,
               "qwen35_slab_desc_t ABI size mismatch with Rust Qwen35SlabDesc");
_Static_assert(__builtin_offsetof(qwen35_slab_desc_t, layers) == 88u,
               "qwen35_slab_desc_t layers offset mismatch");

static void hvx_f32_gemv_small(const float *mat, const float *x, uint32_t rows, uint32_t cols, float *out) {
    uint32_t n_vec = cols >> 5;
    const HVX_Vector *xv = (const HVX_Vector *)x;
    HVX_Vector v_zero = Q6_V_vzero();
    for (uint32_t r = 0; r < rows; r++) {
        const HVX_Vector *mv = (const HVX_Vector *)(mat + (size_t)r * cols);
        HVX_Vector acc = v_zero;
        for (uint32_t v = 0; v < n_vec; v++) {
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(mv[v], xv[v]));
        }
        out[r] = hvx_reduce_qf32_scalar(acc);
    }
}

// in[0]: slab_buf (or 4B dummy if slab_dsp_va != 0)
// in[1]: qwen35_slab_desc_t
// in[2]: aux_buf [cos(64), sin(64)]
// in[3]: h_in[hidden_size]
// out[0]: h_out[hidden_size]
// out[1]: state_buf (or 4B dummy if state_dsp_va != 0)
// out[2]: uint64_t[8] { cycles, utimer_ticks, layers_run, status, t_dn, t_attn, t_mlp, t_misc }
static inline int qwen35_slab_check_striped(const qwen35_slab_desc_t *sd) {
    if (sd->num_layers > MAX_SLAB_LAYERS) return -2;
    if (sd->hidden_size == 0u || sd->hidden_size > 4096u || (sd->hidden_size & 255u) != 0u) return -2;
    if (sd->intermediate_size == 0u || sd->intermediate_size > 16384u || (sd->intermediate_size & 255u) != 0u) return -2;
    if (sd->head_dim == 0u || (sd->head_dim & 63u) != 0u || sd->head_dim > 512u) return -2;
    if (sd->rotary_dim > 128u || sd->rotary_dim > sd->head_dim || (sd->rotary_dim & 1u) != 0u) return -2;
    if (sd->num_kv_heads == 0u || sd->num_heads < sd->num_kv_heads || (sd->num_heads % sd->num_kv_heads) != 0u) return -2;
    uint32_t q_dim = sd->num_heads * sd->head_dim;
    uint32_t kv_dim = sd->num_kv_heads * sd->head_dim;
    if (q_dim == 0u || q_dim > 8192u || (q_dim & 255u) != 0u) return -2;
    if (kv_dim == 0u || kv_dim > 4096u) return -2;
    uint32_t kv_fmt = (sd->flags & QWEN35_SLAB_FLAG_KV_Q8) ? KV_FMT_Q8 : KV_FMT_F16;
    if (kv_fmt == KV_FMT_Q8 && !kv_q8_valid_hd(sd->head_dim)) return -2;
    uint32_t cap_lim = kv_max_capacity_for_fmt(kv_fmt);
    for (uint32_t li = 0u; li < sd->num_layers; li++) {
        uint32_t lk = sd->layers[li].is_full_attn;
        if (lk > QWEN35_LAYER_SHORTCONV) return -2;
        if ((sd->layers[li].mat_dtypes & MAT_STRIPE_MASK_ALL) != 0u && !striped_vtcm_ready()) {
            return -2;
        }
        if (lk == QWEN35_LAYER_DELTANET && (sd->ssm_num_v_heads == 0u || sd->ssm_num_k_heads == 0u)) {
            return -2;
        }
        if (lk == QWEN35_LAYER_FULL_ATTN && (sd->kv_capacity == 0u || sd->kv_capacity > cap_lim)) {
            return -2;
        }
        if (lk == QWEN35_LAYER_SLIDING_ATTN && (sd->sliding_window == 0u || sd->sliding_window > cap_lim)) {
            return -2;
        }
        if (lk == QWEN35_LAYER_SHORTCONV && (sd->conv_kernel < 2u || sd->conv_kernel > 8u)) {
            return -2;
        }
    }
    if ((sd->flags & QWEN35_SLAB_FLAG_HEAD_GATE) != 0u && sd->num_heads > 64u) return -2;
    return 0;
}

static inline uint32_t qwen35_layer_in_qmask(const qwen35_layer_desc_t *L) {
    uint32_t md = L->mat_dtypes;
    uint32_t lk = L->is_full_attn;
    uint32_t qm = qmask_for_mat(mat_dtype_at(md, 0u), mat_is_striped(md, 0u));
    if (lk == QWEN35_LAYER_DELTANET) {
        qm |= qmask_for_mat(mat_dtype_at(md, 1u), mat_is_striped(md, 1u));
    } else if (lk == QWEN35_LAYER_FULL_ATTN || lk == QWEN35_LAYER_SLIDING_ATTN) {
        qm |= qmask_for_mat(mat_dtype_at(md, 1u), mat_is_striped(md, 1u))
            | qmask_for_mat(mat_dtype_at(md, 2u), mat_is_striped(md, 2u));
    }
    return qm;
}

static inline uint32_t qwen35_layer_needs_norm(const qwen35_layer_desc_t *L, uint32_t head_gate) {
    uint32_t lk = L->is_full_attn;
    if (lk == QWEN35_LAYER_DELTANET) return 1u;
    if ((lk == QWEN35_LAYER_FULL_ATTN || lk == QWEN35_LAYER_SLIDING_ATTN) && head_gate != 0u) return 1u;
    return 0u;
}

static void run_qwen35_slab_b1_body(
    const uint8_t *slab,
    const qwen35_slab_desc_t *sd,
    uint32_t pos,
    const float *aux,
    uint8_t *state_buf,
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
    const float *cos_t = aux + 0;
    const float *sin_t = aux + 64;
    const float *cos_s = dual_rope ? (aux + 128) : cos_t;
    const float *sin_s = dual_rope ? (aux + 192) : sin_t;
    float eps = sd->rms_norm_eps;
    float attn_scale = (sd->attention_scale > 0.0f) ? sd->attention_scale : (1.0f / dsp_sqrtf((float)hd));

    // L1D+L2-cached activation scratchpad (676 KB <= 768 KB g_l2_scratch!)
    uint8_t *vbase = g_l2_scratch;
    float *h             = (float *)(vbase +   0u * 1024u); // 16 KB
    float *norm_buf      = (float *)(vbase +  16u * 1024u); // 16 KB
    float *qkv_buf       = (float *)(vbase +  32u * 1024u); // 64 KB (shared with q_gate_buf & shortconv bcx)
    float *conv_out      = (float *)(vbase +  96u * 1024u); // 64 KB (shared with q_buf)
    float *z_buf         = (float *)(vbase + 160u * 1024u); // 32 KB (shared with gate_attn_buf)
    float *k_buf         = (float *)(vbase + 192u * 1024u); // 16 KB
    float *v_buf         = (float *)(vbase + 208u * 1024u); // 16 KB
    float *attn_out      = (float *)(vbase + 224u * 1024u); // 32 KB (shared with ssm_y & shortconv y)
    float *o_buf         = (float *)(vbase + 256u * 1024u); // 16 KB
    float *mlp_gate      = (float *)(vbase + 272u * 1024u); // 64 KB
    float *mlp_up        = (float *)(vbase + 336u * 1024u); // 64 KB
    float *mlp_down      = (float *)(vbase + 400u * 1024u); // 16 KB
    float *head_tmp      = (float *)(vbase + 416u * 1024u); //  4 KB
    float *scores        = (float *)(vbase + 420u * 1024u); // 256 KB (4 * 64 KB)
    _Static_assert(420u * 1024u + 256u * 1024u <= sizeof(g_l2_scratch), "Qwen3.5 decode scratch exceeds g_l2_scratch");
    float alpha_buf[64], beta_buf[64];

    uint64_t acc_dn = 0, acc_attn = 0, acc_mlp = 0;

    if (sd->num_layers > 0u) {
        const qwen35_layer_desc_t *L0 = &sd->layers[0];
        dispatch_norm_res_quant_ex(
            h, NULL, NULL, (const float *)(slab + L0->attn_norm_off),
            qwen35_layer_needs_norm(L0, head_gate) ? norm_buf : NULL,
            eps, 1.0f, hs, qwen35_layer_in_qmask(L0), had_at(L0->had_log2_pack, 0u)
        );
    }

    for (uint32_t li = 0; li < sd->num_layers; li++) {
        const qwen35_layer_desc_t *L = &sd->layers[li];
        uint32_t lk = L->is_full_attn;
        uint32_t md = L->mat_dtypes;
        uint32_t hp = L->had_log2_pack;
        uint64_t ts0 = read_utimer();

        if (lk == QWEN35_LAYER_DELTANET) {
            // === Gated DeltaNet Layer ===
            dispatch_mat_gemv_ex(mat_dtype_at(md, 0u), mat_is_striped(md, 0u), slab + L->qkv_qs_off, slab + L->qkv_hi_off, (const uint16_t *)(slab + L->qkv_sc_off), qkv_dim, hs, qkv_buf);
            dispatch_mat_gemv_ex(mat_dtype_at(md, 1u), mat_is_striped(md, 1u), slab + L->gate_dn_qs_off, slab + L->gate_dn_hi_off, (const uint16_t *)(slab + L->gate_dn_sc_off), inner, hs, z_buf);
            dispatch_f32_gemv(
                (const float *)(slab + L->ssm_alpha_f32_off),
                (const float *)(slab + L->ssm_beta_f32_off),
                norm_buf, alpha_buf, beta_buf, n_vh, hs
            );

            // 4-thread Conv1D (k=4) + SiLU + history shift
            g_ctx.job_kind = JOB_KIND_CONV_SILU;
            g_ctx.conv_job.qkv_in = qkv_buf;
            g_ctx.conv_job.conv_w = (const float *)(slab + L->ssm_conv1d_off);
            g_ctx.conv_job.conv_hist = (float *)(state_buf + L->state_conv_off);
            g_ctx.conv_job.conv_out = conv_out;
            g_ctx.conv_job.qkv_dim = qkv_dim;
            dispatch_current_job();

            // 4-HVX Gated DeltaNet recurrence + Gated RMSNorm
            g_ctx.job_kind = JOB_KIND_DELTANET;
            g_ctx.dn_job.q_all = conv_out;
            g_ctx.dn_job.k_all = conv_out + qk_dim;
            g_ctx.dn_job.v_all = conv_out + 2u * qk_dim;
            g_ctx.dn_job.z_all = z_buf;
            g_ctx.dn_job.alpha = alpha_buf;
            g_ctx.dn_job.beta_raw = beta_buf;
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
            g_ctx.dn_job.use_sigmoid_gate = 0u;
            dispatch_current_job();

            {
                uint32_t out_dt = mat_dtype_at(md, 3u), out_st = mat_is_striped(md, 3u);
                dispatch_quant_act_ex(attn_out, inner, qmask_for_mat(out_dt, out_st), had_at(hp, 1u));
                dispatch_mat_gemv_ex(out_dt, out_st, slab + L->ssm_out_qs_off, slab + L->ssm_out_hi_off, (const uint16_t *)(slab + L->ssm_out_sc_off), hs, inner, o_buf);
            }
            acc_dn += read_utimer() - ts0;
        } else if (lk == QWEN35_LAYER_SHORTCONV) {
            // === Causal Gated ShortConv Layer (k=3 or k=7) ===
            dispatch_mat_gemv_ex(
                mat_dtype_at(md, 0u), mat_is_striped(md, 0u),
                slab + L->qkv_qs_off, slab + L->qkv_hi_off, (const uint16_t *)(slab + L->qkv_sc_off),
                3u * hs, hs, qkv_buf
            );
            g_ctx.job_kind = JOB_KIND_SHORTCONV;
            g_ctx.shortconv_job.bcx_in = qkv_buf;
            g_ctx.shortconv_job.conv_w_t = (const float *)(slab + L->ssm_conv1d_off);
            g_ctx.shortconv_job.conv_hist = (float *)(state_buf + L->state_conv_off);
            g_ctx.shortconv_job.y_out = attn_out;
            g_ctx.shortconv_job.hs = hs;
            g_ctx.shortconv_job.kernel = sd->conv_kernel;
            g_ctx.shortconv_job.batch = 1u;
            g_ctx.shortconv_job.snap_conv_base = NULL;
            g_ctx.shortconv_job.snap_stride_f32 = 0u;
            dispatch_current_job();
            {
                uint32_t out_dt = mat_dtype_at(md, 3u), out_st = mat_is_striped(md, 3u);
                dispatch_quant_act_ex(attn_out, hs, qmask_for_mat(out_dt, out_st), had_at(hp, 1u));
                dispatch_mat_gemv_ex(
                    out_dt, out_st,
                    slab + L->ssm_out_qs_off, slab + L->ssm_out_hi_off, (const uint16_t *)(slab + L->ssm_out_sc_off),
                    hs, hs, o_buf
                );
            }
            acc_dn += read_utimer() - ts0;
        } else {
            // === Full or Sliding GQA Attention Layer (Zero-Shuffle Native FP16 Head-Major KV) ===
            uint32_t is_sliding = (lk == QWEN35_LAYER_SLIDING_ATTN) ? 1u : 0u;
            uint32_t layer_kv_cap = is_sliding ? sd->sliding_window : sd->kv_capacity;
            uint32_t layer_rot = (is_sliding && dual_rope) ? hd : rotary_dim;
            const float *layer_cos = (is_sliding && dual_rope) ? cos_s : cos_t;
            const float *layer_sin = (is_sliding && dual_rope) ? sin_s : sin_t;
            uint32_t kv_slot = is_sliding ? dsp_mod_u32(pos, layer_kv_cap) : pos;
            uint32_t start_pos = (is_sliding && (pos + 1u) > layer_kv_cap) ? (pos + 1u - layer_kv_cap) : 0u;
            uint32_t seq_len = (pos + 1u) - start_pos;

            float *q_gate_buf = qkv_buf;
            float *q_buf = conv_out;
            float *gate_attn_buf = z_buf;
            const float *q_nw = qk_norm ? (const float *)(slab + L->q_norm_off) : NULL;
            const float *k_nw = qk_norm ? (const float *)(slab + L->k_norm_off) : NULL;

            dispatch_mat_gemv_ex(
                mat_dtype_at(md, 0u), mat_is_striped(md, 0u),
                slab + L->q_qs_off, slab + L->q_hi_off, (const uint16_t *)(slab + L->q_sc_off),
                gated_attn ? (q_dim * 2u) : q_dim, hs, gated_attn ? q_gate_buf : q_buf
            );
            dispatch_mat_gemv_ex(mat_dtype_at(md, 1u), mat_is_striped(md, 1u), slab + L->k_qs_off, slab + L->k_hi_off, (const uint16_t *)(slab + L->k_sc_off), kv_dim, hs, k_buf);
            dispatch_mat_gemv_ex(mat_dtype_at(md, 2u), mat_is_striped(md, 2u), slab + L->v_qs_off, slab + L->v_hi_off, (const uint16_t *)(slab + L->v_sc_off), kv_dim, hs, v_buf);
            if (head_gate) {
                dispatch_f32_gemv(
                    (const float *)(slab + L->head_gate_f32_off), NULL,
                    norm_buf, alpha_buf, NULL, n_heads, hs
                );
            }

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
                    hvx_rope_head(qd, layer_rot, layer_cos, layer_sin);
                }
            } else {
                for (uint32_t head = 0; head < n_heads; head++) {
                    float *qd = q_buf + head * hd;
                    if (q_nw) dsp_rmsnorm(qd, q_nw, hd, eps, qd);
                    hvx_rope_head(qd, layer_rot, layer_cos, layer_sin);
                }
            }
            uint32_t kv_fmt = (sd->flags & QWEN35_SLAB_FLAG_KV_Q8) ? KV_FMT_Q8 : KV_FMT_F16;
            uint8_t *kv_k_raw = state_buf + L->kv_k_off;
            uint8_t *kv_v_raw = state_buf + L->kv_v_off;
            if (kv_fmt == KV_FMT_Q8) {
                for (uint32_t head = 0; head < n_kv; head++) {
                    size_t hs_idx = (size_t)head * layer_kv_cap + kv_slot;
                    float *kh = k_buf + head * hd;
                    if (k_nw) dsp_rmsnorm(kh, k_nw, hd, eps, kh);
                    hvx_rope_head(kh, layer_rot, layer_cos, layer_sin);
                    kv_q8_store_kv_row(kv_k_raw, kv_v_raw, kh, v_buf + head * hd, hs_idx, n_kv, layer_kv_cap, hd);
                }
            } else {
                uint16_t *kv_k_hf = (uint16_t *)kv_k_raw;
                uint16_t *kv_v_hf = (uint16_t *)kv_v_raw;
                for (uint32_t head = 0; head < n_kv; head++) {
                    float *kh = k_buf + head * hd;
                    if (k_nw) dsp_rmsnorm(kh, k_nw, hd, eps, kh);
                    hvx_rope_head(kh, layer_rot, layer_cos, layer_sin);
                    hvx_store_f32_as_vhf(kh, kv_k_hf + ((size_t)head * layer_kv_cap + kv_slot) * hd, hd);
                    hvx_store_f32_as_vhf(v_buf + head * hd, kv_v_hf + ((size_t)head * layer_kv_cap + kv_slot) * hd, hd);
                }
            }
            (void)head_tmp;

            g_ctx.job_kind = JOB_KIND_ATTN;
            g_ctx.attn_job.q_buf = q_buf;
            g_ctx.attn_job.kv_k_base = (const float *)kv_k_raw;
            g_ctx.attn_job.kv_v_base = (const float *)kv_v_raw;
            g_ctx.attn_job.gate_buf = gated_attn ? gate_attn_buf : NULL;
            g_ctx.attn_job.head_gate_buf = head_gate ? alpha_buf : NULL;
            g_ctx.attn_job.head_gate_stride = 64u;
            g_ctx.attn_job.attn_out = attn_out;
            g_ctx.attn_job.scores_base = scores;
            g_ctx.attn_job.attn_scale = attn_scale;
            g_ctx.attn_job.n_heads = n_heads;
            g_ctx.attn_job.n_kv = n_kv;
            g_ctx.attn_job.hd = hd;
            g_ctx.attn_job.kv_stride = kv_dim;
            g_ctx.attn_job.kv_capacity = layer_kv_cap;
            g_ctx.attn_job.is_sliding = is_sliding;
            g_ctx.attn_job.start_pos = start_pos;
            g_ctx.attn_job.seq_len = seq_len;
            g_ctx.attn_job.kv_fmt = kv_fmt;
            dispatch_current_job();
            g_ctx.attn_job.head_gate_buf = NULL;

            {
                uint32_t out_dt = mat_dtype_at(md, 3u), out_st = mat_is_striped(md, 3u);
                dispatch_quant_act_ex(attn_out, q_dim, qmask_for_mat(out_dt, out_st), had_at(hp, 1u));
                dispatch_mat_gemv_ex(out_dt, out_st, slab + L->o_qs_off, slab + L->o_hi_off, (const uint16_t *)(slab + L->o_sc_off), hs, q_dim, o_buf);
            }
            acc_attn += read_utimer() - ts0;
        }

        // === SwiGLU MLP + fused residual/norm/FWHT/quant (FUSED 1-dispatch gate+up+SwiGLU+FWHT+quant!) ===
        uint64_t ts1 = read_utimer();
        uint32_t gate_dt = mat_dtype_at(md, 4u), gate_st = mat_is_striped(md, 4u);
        uint32_t up_dt   = mat_dtype_at(md, 5u), up_st   = mat_is_striped(md, 5u);
        uint32_t down_dt = mat_dtype_at(md, 6u), down_st = mat_is_striped(md, 6u);
        uint32_t gu_qmask = qmask_for_mat(gate_dt, gate_st) | qmask_for_mat(up_dt, up_st);
        const float *post_op_nw = sandwich ? (const float *)(slab + L->post_op_norm_off) : NULL;
        dispatch_norm_res_quant_ex(
            h, o_buf, post_op_nw, (const float *)(slab + L->post_attn_norm_off), NULL, eps, 1.0f, hs, gu_qmask, had_at(hp, 2u)
        );
        uint32_t down_had = had_at(hp, 3u);
        if (gate_dt == up_dt && gate_st == up_st && gate_st != 0u
            && (inter & 511u) == 0u
            && (down_dt == MAT_DTYPE_Q3_G32 || down_dt == MAT_DTYPE_Q4_G32)
            && !(down_dt == MAT_DTYPE_Q3_G32 && down_st != 0u)) {
            uint32_t dst_b1_plain = (down_st == 0u) ? 1u : 0u;
            if (gate_dt == MAT_DTYPE_Q3_G32) {
                dispatch_q3_stripe_glu_b(
                    slab + L->ffn_gate_qs_off, slab + L->ffn_gate_hi_off, (const uint16_t *)(slab + L->ffn_gate_sc_off),
                    slab + L->ffn_up_qs_off,   slab + L->ffn_up_hi_off,   (const uint16_t *)(slab + L->ffn_up_sc_off),
                    inter, hs, 1u, 1u, down_dt, down_had, down_st, dst_b1_plain
                );
            } else {
                dispatch_q4_stripe_glu_b(
                    slab + L->ffn_gate_qs_off, (const uint16_t *)(slab + L->ffn_gate_sc_off),
                    slab + L->ffn_up_qs_off,   (const uint16_t *)(slab + L->ffn_up_sc_off),
                    inter, hs, 1u, 1u, down_dt, down_had, down_st, dst_b1_plain
                );
            }
        } else if (gate_dt == up_dt && gate_st == 0u && up_st == 0u && down_st == 0u) {
            if (gate_dt == MAT_DTYPE_Q2_G64 || gate_dt == MAT_DTYPE_Q2_G32) {
                dispatch_q2_gemv_glu_quant(
                    slab + L->ffn_gate_qs_off, (const uint16_t *)(slab + L->ffn_gate_sc_off),
                    slab + L->ffn_up_qs_off,   (const uint16_t *)(slab + L->ffn_up_sc_off),
                    inter, hs, (gate_dt == MAT_DTYPE_Q2_G64) ? 1u : 0u, 1u, down_dt, down_had
                );
            } else if (gate_dt == MAT_DTYPE_Q3_G32) {
                dispatch_q3_gemv_glu_quant_full(
                    slab + L->ffn_gate_qs_off, slab + L->ffn_gate_hi_off, (const uint16_t *)(slab + L->ffn_gate_sc_off),
                    slab + L->ffn_up_qs_off,   slab + L->ffn_up_hi_off,   (const uint16_t *)(slab + L->ffn_up_sc_off),
                    inter, hs, 1u, down_dt, down_had
                );
            } else {
                dispatch_q4_gemv_glu_quant_full(
                    slab + L->ffn_gate_qs_off, (const uint16_t *)(slab + L->ffn_gate_sc_off),
                    slab + L->ffn_up_qs_off,   (const uint16_t *)(slab + L->ffn_up_sc_off),
                    inter, hs, 1u, down_dt, down_had
                );
            }
        } else {
            dispatch_mat_gemv_ex(gate_dt, gate_st, slab + L->ffn_gate_qs_off, slab + L->ffn_gate_hi_off, (const uint16_t *)(slab + L->ffn_gate_sc_off), inter, hs, mlp_gate);
            dispatch_mat_gemv_ex(up_dt,   up_st,   slab + L->ffn_up_qs_off,   slab + L->ffn_up_hi_off,   (const uint16_t *)(slab + L->ffn_up_sc_off),   inter, hs, mlp_up);
            dispatch_glu_quant_ex_st(mlp_gate, mlp_up, inter, 1u, down_dt, down_had, down_st);
        }
        dispatch_mat_gemv_ex(down_dt, down_st, slab + L->ffn_down_qs_off, slab + L->ffn_down_hi_off, (const uint16_t *)(slab + L->ffn_down_sc_off), hs, inter, mlp_down);
        {
            const float *post_ffn_nw = sandwich ? (const float *)(slab + L->post_ffn_norm_off) : NULL;
            if (li + 1u < sd->num_layers) {
                const qwen35_layer_desc_t *Ln = &sd->layers[li + 1u];
                dispatch_norm_res_quant_ex(
                    h, mlp_down, post_ffn_nw, (const float *)(slab + Ln->attn_norm_off),
                    qwen35_layer_needs_norm(Ln, head_gate) ? norm_buf : NULL,
                    eps, 1.0f, hs, qwen35_layer_in_qmask(Ln), had_at(Ln->had_log2_pack, 0u)
                );
            } else if (post_ffn_nw != NULL) {
                hvx_norm_res_scale_l1(h, mlp_down, post_ffn_nw, eps, 1.0f, hs, 0u);
            } else {
                hvx_vec_add_inplace(h, mlp_down, hs);
            }
            aegon_aux_tap_record_b1(L->layer_idx, h, hs);
        }
        acc_mlp += read_utimer() - ts1;
    }

    sub_ticks[0] += acc_dn;
    sub_ticks[1] += acc_attn;
    sub_ticks[2] += acc_mlp;
}

static int op_run_qwen35_slab(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 4 || n_out < 3) return -1;
    const qwen35_slab_desc_t *sd = (const qwen35_slab_desc_t *)pra[1].buf.pv;
    if (qwen35_slab_check_striped(sd) != 0) return -2;
    const uint8_t *slab = sd->slab_dsp_va
        ? (const uint8_t *)(uintptr_t)sd->slab_dsp_va
        : (const uint8_t *)pra[0].buf.pv;
    const float *aux = (const float *)pra[2].buf.pv;
    const float *h_in = (const float *)pra[3].buf.pv;
    float *h_out = (float *)pra[n_in].buf.pv;
    uint8_t *state_buf = sd->state_dsp_va
        ? (uint8_t *)(uintptr_t)sd->state_dsp_va
        : (uint8_t *)pra[n_in + 1].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 2].buf.pv;
    uint32_t hs = sd->hidden_size;
    float *h = (float *)(g_l2_scratch + 0u);
    uint64_t sub_ticks[3] = {0};

    __builtin_memcpy(h, h_in, hs * sizeof(float));

    int locked = 0;
    locked = hvx_enter();

    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    run_qwen35_slab_b1_body(slab, sd, sd->pos, aux, state_buf, sub_ticks);
    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    hvx_leave(locked);

    __builtin_memcpy(h_out, h, hs * sizeof(float));
    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = sd->num_layers;
    stats[3] = 0;
    if (pra[n_in + 2].buf.nLen >= 7u * sizeof(uint64_t)) {
        stats[4] = sub_ticks[0];
        stats[5] = sub_ticks[1];
        stats[6] = sub_ticks[2];
    }
    return 0;
}

// === Method 8: Qwen4-35B-A3B Hybrid MoE Layer (Dense Trunk on 4-HVX Hexagon, Top-8 Experts on ARM64) ===
typedef struct {
    uint32_t is_full_attn;
    uint32_t pos;
    uint32_t hidden_size;
    uint32_t hc_count;
    uint32_t hc_lowrank;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t rotary_dim;
    uint32_t ssm_num_k_heads;
    uint32_t ssm_num_v_heads;
    uint32_t ssm_state_size;
    uint32_t ssm_inner_size;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t shexp_inter;
    uint32_t kv_capacity;
    float    rms_norm_eps;
    uint32_t slab_dsp_va;
    uint32_t state_dsp_va;
    // HC Attn
    uint32_t hc_attn_norm_off;
    uint32_t hc_attn_down_qs_off, hc_attn_down_sc_off;
    uint32_t hc_attn_up_qs_off, hc_attn_up_sc_off;
    // DeltaNet (is_full_attn == 0)
    uint32_t qkv_gate_qs_off, qkv_gate_sc_off;
    uint32_t beta_alpha_f32_off;
    uint32_t ssm_out_qs_off, ssm_out_sc_off;
    uint32_t ssm_conv1d_off;
    uint32_t ssm_a_off;
    uint32_t ssm_dt_bias_off;
    uint32_t ssm_norm_off;
    uint32_t state_conv_off;
    uint32_t state_s_off;
    // Full Attn (is_full_attn == 1)
    uint32_t q_qs_off, q_sc_off;
    uint32_t k_qs_off, k_sc_off;
    uint32_t v_qs_off, v_sc_off;
    uint32_t o_qs_off, o_sc_off;
    uint32_t q_norm_off;
    uint32_t k_norm_off;
    uint32_t kv_k_off;
    uint32_t kv_v_off;
    // HC FFN
    uint32_t hc_ffn_norm_off;
    uint32_t hc_ffn_down_qs_off, hc_ffn_down_sc_off;
    uint32_t hc_ffn_up_qs_off, hc_ffn_up_sc_off;
    // Router (exact F32) + Shared Expert
    uint32_t router_f32_off;
    uint32_t shexp_gate_inp_off;
    uint32_t shexp_gate_qs_off, shexp_gate_sc_off;
    uint32_t shexp_up_qs_off, shexp_up_sc_off;
    uint32_t shexp_down_qs_off, shexp_down_sc_off;
    // Sub-3-bit Q3/Q2 + Hadamard extensions:
    // mat_dtypes: 2 bits/slot (0=Q4,1=Q3,2=Q2_G32,3=Q2_G64) for slots 0=qkv_gate/q, 1=k, 2=v, 3=ssm_out/o, 4=shexp_gate, 5=shexp_up, 6=shexp_down
    // had_log2_pack: 4 bits/group: [3:0]=in, [7:4]=out, [11:8]=shexp_in, [15:12]=shexp_down
    uint32_t mat_dtypes;
    uint32_t had_log2_pack;
    uint32_t qkv_gate_hi_off;
    uint32_t ssm_out_hi_off;
    uint32_t q_hi_off;
    uint32_t k_hi_off;
    uint32_t v_hi_off;
    uint32_t o_hi_off;
    uint32_t shexp_gate_hi_off;
    uint32_t shexp_up_hi_off;
    uint32_t shexp_down_hi_off;
    // Generic MoE extensions (0 for Qwen4-35B -> bit-identical legacy behavior):
    //   bit 0: standard 1-stream residual (hc_count==1, skip HC down/up mix)
    //   bit 1: Zero-Shuffle Vhf FP16 head-major KV cache
    //   bit 2: skip Q/K RMSNorm (qk_norm == false)
    //   bit 3: ungated attention (attn_q rows = q_dim, no sigmoid gate)
    //   bit 4: sigmoid + bias router with normalized weights * routed_scaling
    //   bit 5: shared expert has no scalar sigmoid gate (sh_scale = 1.0)
    uint32_t layer_flags;
    float    attention_scale;    // 0 -> fallback 1/sqrt(head_dim)
    uint32_t router_bias_f32_off;// offset of f32[num_experts] bias (0 if none)
    float    routed_scaling;     // multiplier on normalized chosen weights (0 -> 1.0)
    float    router_norm_eps;    // epsilon added to chosen weight sum before dividing
    uint32_t layer_idx;          // global layer index (for aux-hidden tap; formerly _pad_moe)
} qwen4_layer_desc_t;
_Static_assert(sizeof(qwen4_layer_desc_t) == 312, "qwen4_layer_desc_t ABI size mismatch with Rust Qwen4LayerDesc");

#define Q4_LAYER_FLAG_STD_RESIDUAL        (1u << 0)
#define Q4_LAYER_FLAG_KV_FP16             (1u << 1)
#define Q4_LAYER_FLAG_NO_QK_NORM          (1u << 2)
#define Q4_LAYER_FLAG_UNGATED_ATTN        (1u << 3)
#define Q4_LAYER_FLAG_ROUTER_SIGMOID_BIAS (1u << 4)
#define Q4_LAYER_FLAG_NO_SHEXP_GATE       (1u << 5)
#define Q4_LAYER_FLAG_SHORTCONV           (1u << 6)
#define Q4_LAYER_FLAG_KV_Q8               (1u << 7)
