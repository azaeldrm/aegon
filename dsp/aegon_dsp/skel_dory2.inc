#ifndef AEGON_SKEL_DORY2_INC
#define AEGON_SKEL_DORY2_INC

#define DORY2_SUBOP_STEP 7u

#define DORY2_LAYER_GDP  0u
#define DORY2_LAYER_ATTN 1u
#define DORY2_LAYER_MLP  2u

#define DORY2_VL_FLAG_HAS_COND (1u << 0)

#define DORY2_STEP_FLAG_KV_Q8              (1u << 0)
#define DORY2_STEP_FLAG_LM_HEAD_STRIPED    (1u << 1)
#define DORY2_STEP_FLAG_STATE_PROJ_STRIPED (1u << 2)
#define DORY2_STEP_FLAG_COMPUTE_HEAD       (1u << 3)
#define DORY2_STEP_FLAG_ALL_NORM_OUT       (1u << 4)

typedef struct {
    uint32_t kind;
    uint32_t flags;
    uint32_t slab_dsp_va;
    uint32_t norm_off;
    uint32_t cond_gamma_off;
    uint32_t cond_beta_off;
    uint32_t cond_gate_off;
    uint32_t cond_ag_off;
    uint32_t down_qs_off;
    uint32_t down_hi_off;
    uint32_t down_sc_off;
    uint32_t up_qs_off;
    uint32_t up_hi_off;
    uint32_t up_sc_off;
    uint32_t w0_qs_off;
    uint32_t w0_hi_off;
    uint32_t w0_sc_off;
    uint32_t w1_qs_off;
    uint32_t w1_hi_off;
    uint32_t w1_sc_off;
    uint32_t w2_qs_off;
    uint32_t w2_hi_off;
    uint32_t w2_sc_off;
    uint32_t w3_qs_off;
    uint32_t w3_hi_off;
    uint32_t w3_sc_off;
    uint32_t gdp_conv_off;
    uint32_t gdp_a_log_off;
    uint32_t gdp_dt_bias_off;
    uint32_t gdp_norm_off;
    uint32_t state0_off;
    uint32_t state1_off;
    uint32_t mat_dtypes;
    uint32_t had_log2_pack;
} dory2_layer_desc_t;
_Static_assert(sizeof(dory2_layer_desc_t) == 136u, "dory2_layer_desc_t ABI size mismatch");

typedef struct {
    uint32_t subop;
    uint32_t flags;
    uint32_t batch;
    uint32_t pos0;
    uint32_t loops;
    uint32_t n_input_layers;
    uint32_t n_recurrent_layers;
    uint32_t n_output_layers;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t vocab_size;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t kv_capacity;
    uint32_t gdp_value_heads;
    uint32_t gdp_value_dim;
    uint32_t gdp_key_heads;
    uint32_t gdp_key_dim;
    uint32_t gdp_writes;
    uint32_t conv_kernel;
    uint32_t adapter_rank;
    uint32_t max_loops;
    float    rms_norm_eps;
    uint32_t vlayers_dsp_va;
    uint32_t state_dsp_va;
    uint32_t seam_dsp_va;
    uint32_t entry_norm_off;
    uint32_t base_alpha_off;
    uint32_t entry_gamma_off;
    uint32_t entry_beta_off;
    uint32_t input_mix_off;
    uint32_t exit_gate_off;
    uint32_t state_proj_qs_off;
    uint32_t state_proj_hi_off;
    uint32_t state_proj_sc_off;
    uint32_t state_proj_bias_off;
    uint32_t state_proj_dtype;
    uint32_t output_norm_off;
    uint32_t lm_head_dsp_va;
    uint32_t lm_head_sc_off;
    uint32_t lm_head_had_log2;
} dory2_step_desc_t;
_Static_assert(sizeof(dory2_step_desc_t) == 168u, "dory2_step_desc_t ABI size mismatch");

static inline void dory2_dispatch_cond(void) {
    const dory2_cond_job_t *cj = &g_ctx.dory2_cond_job;
    if (cj->batch == 1u && (cj->op != DORY2_COND_RELU2 || cj->dim <= 4096u)) {
        run_dory2_cond_range(cj, 0u, 1u);
        return;
    }
    g_ctx.job_kind = JOB_KIND_DORY2_COND;
    dispatch_current_job();
}

static inline void dory2_run_cond_norm_affine(
    float *dst, const float *src, const float *norm_w,
    const float *gamma, const float *beta,
    uint32_t batch, uint32_t dim, float eps
) {
    g_ctx.dory2_cond_job.op = DORY2_COND_NORM_AFFINE;
    g_ctx.dory2_cond_job.dst = dst;
    g_ctx.dory2_cond_job.dst1 = NULL;
    g_ctx.dory2_cond_job.src0 = src;
    g_ctx.dory2_cond_job.src1 = NULL;
    g_ctx.dory2_cond_job.vec0 = norm_w;
    g_ctx.dory2_cond_job.vec1 = gamma;
    g_ctx.dory2_cond_job.vec2 = beta;
    g_ctx.dory2_cond_job.vec3 = NULL;
    g_ctx.dory2_cond_job.batch = batch;
    g_ctx.dory2_cond_job.dim = dim;
    g_ctx.dory2_cond_job.k_loop = 0u;
    g_ctx.dory2_cond_job.eps = eps;
    dory2_dispatch_cond();
}

static inline void dory2_run_cond_mul_vec(
    float *dst, const float *vec, uint32_t batch, uint32_t dim
) {
    g_ctx.dory2_cond_job.op = DORY2_COND_MUL_VEC;
    g_ctx.dory2_cond_job.dst = dst;
    g_ctx.dory2_cond_job.dst1 = NULL;
    g_ctx.dory2_cond_job.src0 = NULL;
    g_ctx.dory2_cond_job.src1 = NULL;
    g_ctx.dory2_cond_job.vec0 = vec;
    g_ctx.dory2_cond_job.vec1 = NULL;
    g_ctx.dory2_cond_job.vec2 = NULL;
    g_ctx.dory2_cond_job.vec3 = NULL;
    g_ctx.dory2_cond_job.batch = batch;
    g_ctx.dory2_cond_job.dim = dim;
    g_ctx.dory2_cond_job.k_loop = 0u;
    g_ctx.dory2_cond_job.eps = 0.0f;
    dory2_dispatch_cond();
}

static inline void dory2_run_cond_add_gated(
    float *dst, const float *src, const float *gate, uint32_t batch, uint32_t dim
) {
    g_ctx.dory2_cond_job.op = DORY2_COND_ADD_GATED;
    g_ctx.dory2_cond_job.dst = dst;
    g_ctx.dory2_cond_job.dst1 = NULL;
    g_ctx.dory2_cond_job.src0 = src;
    g_ctx.dory2_cond_job.src1 = NULL;
    g_ctx.dory2_cond_job.vec0 = gate;
    g_ctx.dory2_cond_job.vec1 = NULL;
    g_ctx.dory2_cond_job.vec2 = NULL;
    g_ctx.dory2_cond_job.vec3 = NULL;
    g_ctx.dory2_cond_job.batch = batch;
    g_ctx.dory2_cond_job.dim = dim;
    g_ctx.dory2_cond_job.k_loop = 0u;
    g_ctx.dory2_cond_job.eps = 0.0f;
    dory2_dispatch_cond();
}

static inline void dory2_run_cond_relu2(float *dst, uint32_t batch, uint32_t dim) {
    g_ctx.dory2_cond_job.op = DORY2_COND_RELU2;
    g_ctx.dory2_cond_job.dst = dst;
    g_ctx.dory2_cond_job.dst1 = NULL;
    g_ctx.dory2_cond_job.src0 = NULL;
    g_ctx.dory2_cond_job.src1 = NULL;
    g_ctx.dory2_cond_job.vec0 = NULL;
    g_ctx.dory2_cond_job.vec1 = NULL;
    g_ctx.dory2_cond_job.vec2 = NULL;
    g_ctx.dory2_cond_job.vec3 = NULL;
    g_ctx.dory2_cond_job.batch = batch;
    g_ctx.dory2_cond_job.dim = dim;
    g_ctx.dory2_cond_job.k_loop = 0u;
    g_ctx.dory2_cond_job.eps = 0.0f;
    dory2_dispatch_cond();
}

static inline void dory2_run_cond_loop_entry(
    float *h, float *li, const float *state, const float *h_in,
    const float *entry_norm, const float *eg, const float *eb, const float *im,
    uint32_t batch, uint32_t dim, uint32_t k_loop, float eps
) {
    g_ctx.dory2_cond_job.op = DORY2_COND_LOOP_ENTRY;
    g_ctx.dory2_cond_job.dst = h;
    g_ctx.dory2_cond_job.dst1 = li;
    g_ctx.dory2_cond_job.src0 = state;
    g_ctx.dory2_cond_job.src1 = h_in;
    g_ctx.dory2_cond_job.vec0 = entry_norm;
    g_ctx.dory2_cond_job.vec1 = eg;
    g_ctx.dory2_cond_job.vec2 = eb;
    g_ctx.dory2_cond_job.vec3 = im;
    g_ctx.dory2_cond_job.batch = batch;
    g_ctx.dory2_cond_job.dim = dim;
    g_ctx.dory2_cond_job.k_loop = k_loop;
    g_ctx.dory2_cond_job.eps = eps;
    dory2_dispatch_cond();
}

static inline void dory2_run_cond_loop_exit(
    float *state, const float *h, const float *sp,
    const float *sp_bias, const float *base_alpha, const float *exit_gate,
    uint32_t batch, uint32_t dim, uint32_t k_loop
) {
    g_ctx.dory2_cond_job.op = DORY2_COND_LOOP_EXIT;
    g_ctx.dory2_cond_job.dst = state;
    g_ctx.dory2_cond_job.dst1 = NULL;
    g_ctx.dory2_cond_job.src0 = h;
    g_ctx.dory2_cond_job.src1 = sp;
    g_ctx.dory2_cond_job.vec0 = sp_bias;
    g_ctx.dory2_cond_job.vec1 = base_alpha;
    g_ctx.dory2_cond_job.vec2 = exit_gate;
    g_ctx.dory2_cond_job.vec3 = NULL;
    g_ctx.dory2_cond_job.batch = batch;
    g_ctx.dory2_cond_job.dim = dim;
    g_ctx.dory2_cond_job.k_loop = k_loop;
    g_ctx.dory2_cond_job.eps = 0.0f;
    dory2_dispatch_cond();
}

static inline void dory2_quant_mat(
    const float *x, uint32_t batch, uint32_t cols, uint32_t qmask, uint32_t had_log2
) {
    if (batch == 1u) {
        dispatch_quant_act_ex(x, cols, qmask, had_log2);
    } else {
        dispatch_quant_xb_ex(x, batch, cols, qmask, had_log2);
    }
}

static inline void dory2_run_mat(
    uint32_t dtype, uint32_t striped,
    const uint8_t *qs, const uint8_t *hi, const uint16_t *sc,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out
) {
    if (batch == 1u) {
        dispatch_mat_gemv_ex(dtype, striped, qs, hi, sc, rows, cols, out);
    } else {
        dispatch_mat_gemm_b_ex(dtype, striped, qs, hi, sc, rows, cols, batch, out);
    }
}

typedef struct {
    float *h;
    float *h_in;
    float *state;
    float *li;
    float *x;
    float *y;
    float *ad_down;
    float *ad_up;
    float *gdp_in;
    float *conv_out;
    float *gdp_out;
    float *kn_scr;
    float *qn_scr;
    float *gr_scr;
    float *mlp_buf;
    float *q_buf;
    float *k_buf;
    float *v_buf;
    float *attn_out;
    float *scores;
    uint32_t kn_thr_stride;
    uint32_t qn_thr_stride;
    uint32_t gr_thr_stride;
} dory2_work_ptrs_t;

static __attribute__((noinline)) void dory2_run_vlayer(
    const dory2_step_desc_t *D,
    const dory2_layer_desc_t *L,
    const dory2_work_ptrs_t *W,
    uint8_t *state_buf,
    uint64_t sub_ticks[5]
) {
    uint32_t batch = D->batch;
    uint32_t hs = D->hidden_size;
    uint32_t inter = D->intermediate_size;
    uint32_t rank = D->adapter_rank;
    uint32_t n_heads = D->num_heads;
    uint32_t n_kv = D->num_kv_heads;
    uint32_t hd = D->head_dim;
    uint32_t q_dim = n_heads * hd;
    uint32_t kv_dim = n_kv * hd;
    uint32_t hv = D->gdp_value_heads;
    uint32_t dv = D->gdp_value_dim;
    uint32_t hk = D->gdp_key_heads;
    uint32_t dk = D->gdp_key_dim;
    uint32_t m = D->gdp_writes;
    uint32_t vd = hv * dv;
    uint32_t kd = hk * dk;
    uint32_t conv_ch = m * (vd + kd) + kd;
    uint32_t gdp_in_rows = conv_ch + vd + m * hv + hv;
    uint32_t kv_fmt = (D->flags & DORY2_STEP_FLAG_KV_Q8) ? KV_FMT_Q8 : KV_FMT_F16;
    uint32_t has_cond = (L->flags & DORY2_VL_FLAG_HAS_COND) ? 1u : 0u;
    uint32_t md = L->mat_dtypes;
    uint32_t hp = L->had_log2_pack;
    const uint8_t *slab = (const uint8_t *)(uintptr_t)L->slab_dsp_va;

    uint64_t tc0 = read_utimer();
    dory2_run_cond_norm_affine(
        W->x,
        W->h,
        (const float *)(slab + L->norm_off),
        has_cond ? (const float *)(slab + L->cond_gamma_off) : NULL,
        has_cond ? (const float *)(slab + L->cond_beta_off) : NULL,
        batch,
        hs,
        D->rms_norm_eps
    );
    if (has_cond) {
        uint32_t dn_dt = mat_dtype_at(md, 4u), dn_st = mat_is_striped(md, 4u);
        uint32_t up_dt = mat_dtype_at(md, 5u), up_st = mat_is_striped(md, 5u);
        dory2_quant_mat(W->x, batch, hs, qmask_for_mat(dn_dt, dn_st), had_at(hp, 2u));
        dory2_run_mat(
            dn_dt, dn_st,
            slab + L->down_qs_off, slab + L->down_hi_off, (const uint16_t *)(slab + L->down_sc_off),
            rank, hs, batch, W->ad_down
        );
        dory2_run_cond_mul_vec(W->ad_down, (const float *)(slab + L->cond_ag_off), batch, rank);
        dory2_quant_mat(W->ad_down, batch, rank, qmask_for_mat(up_dt, up_st), had_at(hp, 3u));
        dory2_run_mat(
            up_dt, up_st,
            slab + L->up_qs_off, slab + L->up_hi_off, (const uint16_t *)(slab + L->up_sc_off),
            hs, rank, batch, W->ad_up
        );
        dory2_run_cond_add_gated(W->x, W->ad_up, NULL, batch, hs);
    }
    sub_ticks[3] += read_utimer() - tc0;

    uint64_t tm0 = read_utimer();
    if (L->kind == DORY2_LAYER_GDP) {
        uint32_t in_dt = mat_dtype_at(md, 0u), in_st = mat_is_striped(md, 0u);
        uint32_t out_dt = mat_dtype_at(md, 1u), out_st = mat_is_striped(md, 1u);
        dory2_quant_mat(W->x, batch, hs, qmask_for_mat(in_dt, in_st), had_at(hp, 0u));
        dory2_run_mat(
            in_dt, in_st,
            slab + L->w0_qs_off, slab + L->w0_hi_off, (const uint16_t *)(slab + L->w0_sc_off),
            gdp_in_rows, hs, batch, W->gdp_in
        );

        g_ctx.job_kind = JOB_KIND_DORY2_CONV_SILU;
        g_ctx.dory2_conv_job.in_base = W->gdp_in;
        g_ctx.dory2_conv_job.conv_w = (const float *)(slab + L->gdp_conv_off);
        g_ctx.dory2_conv_job.conv_hist = (float *)(state_buf + L->state0_off);
        g_ctx.dory2_conv_job.out_base = W->conv_out;
        g_ctx.dory2_conv_job.conv_ch = conv_ch;
        g_ctx.dory2_conv_job.in_stride = gdp_in_rows;
        g_ctx.dory2_conv_job.batch = batch;
        dispatch_current_job();

        g_ctx.job_kind = JOB_KIND_DORY2_GDP;
        g_ctx.dory2_gdp_job.conv_out = W->conv_out;
        g_ctx.dory2_gdp_job.gdp_in = W->gdp_in;
        g_ctx.dory2_gdp_job.a_log = (const float *)(slab + L->gdp_a_log_off);
        g_ctx.dory2_gdp_job.dt_bias = (const float *)(slab + L->gdp_dt_bias_off);
        g_ctx.dory2_gdp_job.norm_w = (const float *)(slab + L->gdp_norm_off);
        g_ctx.dory2_gdp_job.s_state = (float *)(state_buf + L->state1_off);
        g_ctx.dory2_gdp_job.y_out = W->gdp_out;
        g_ctx.dory2_gdp_job.kn_scratch = W->kn_scr;
        g_ctx.dory2_gdp_job.qn_scratch = W->qn_scr;
        g_ctx.dory2_gdp_job.gram_scratch = W->gr_scr;
        g_ctx.dory2_gdp_job.n_v_heads = hv;
        g_ctx.dory2_gdp_job.d_v = dv;
        g_ctx.dory2_gdp_job.n_k_heads = hk;
        g_ctx.dory2_gdp_job.d_k = dk;
        g_ctx.dory2_gdp_job.writes = m;
        g_ctx.dory2_gdp_job.batch = batch;
        g_ctx.dory2_gdp_job.conv_stride = conv_ch;
        g_ctx.dory2_gdp_job.in_stride = gdp_in_rows;
        g_ctx.dory2_gdp_job.kn_thr_stride = W->kn_thr_stride;
        g_ctx.dory2_gdp_job.qn_thr_stride = W->qn_thr_stride;
        g_ctx.dory2_gdp_job.gram_thr_stride = W->gr_thr_stride;
        g_ctx.dory2_gdp_job.eps = D->rms_norm_eps;
        dispatch_current_job();

        dory2_quant_mat(W->gdp_out, batch, vd, qmask_for_mat(out_dt, out_st), had_at(hp, 1u));
        dory2_run_mat(
            out_dt, out_st,
            slab + L->w1_qs_off, slab + L->w1_hi_off, (const uint16_t *)(slab + L->w1_sc_off),
            hs, vd, batch, W->y
        );
        sub_ticks[0] += read_utimer() - tm0;
    } else if (L->kind == DORY2_LAYER_ATTN) {
        uint32_t q_dt = mat_dtype_at(md, 0u), q_st = mat_is_striped(md, 0u);
        uint32_t k_dt = mat_dtype_at(md, 1u), k_st = mat_is_striped(md, 1u);
        uint32_t v_dt = mat_dtype_at(md, 2u), v_st = mat_is_striped(md, 2u);
        uint32_t o_dt = mat_dtype_at(md, 3u), o_st = mat_is_striped(md, 3u);
        uint32_t qkv_qm = qmask_for_mat(q_dt, q_st) | qmask_for_mat(k_dt, k_st) | qmask_for_mat(v_dt, v_st);
        dory2_quant_mat(W->x, batch, hs, qkv_qm, had_at(hp, 0u));
        dory2_run_mat(
            q_dt, q_st,
            slab + L->w0_qs_off, slab + L->w0_hi_off, (const uint16_t *)(slab + L->w0_sc_off),
            q_dim, hs, batch, W->q_buf
        );
        dory2_run_mat(
            k_dt, k_st,
            slab + L->w1_qs_off, slab + L->w1_hi_off, (const uint16_t *)(slab + L->w1_sc_off),
            kv_dim, hs, batch, W->k_buf
        );
        dory2_run_mat(
            v_dt, v_st,
            slab + L->w2_qs_off, slab + L->w2_hi_off, (const uint16_t *)(slab + L->w2_sc_off),
            kv_dim, hs, batch, W->v_buf
        );

        uint8_t *kv_k_raw = state_buf + L->state0_off;
        uint8_t *kv_v_raw = state_buf + L->state1_off;
        uint32_t kv_cap = D->kv_capacity;
        for (uint32_t t = 0u; t < batch; t++) {
            uint32_t slot = D->pos0 + t;
            const float *kt = W->k_buf + (size_t)t * kv_dim;
            const float *vt = W->v_buf + (size_t)t * kv_dim;
            if (kv_fmt == KV_FMT_Q8) {
                for (uint32_t head = 0u; head < n_kv; head++) {
                    size_t hs_idx = (size_t)head * kv_cap + slot;
                    kv_q8_store_kv_row(
                        kv_k_raw, kv_v_raw,
                        kt + (size_t)head * hd, vt + (size_t)head * hd,
                        hs_idx, n_kv, kv_cap, hd
                    );
                }
            } else {
                uint16_t *kv_k_hf = (uint16_t *)kv_k_raw;
                uint16_t *kv_v_hf = (uint16_t *)kv_v_raw;
                for (uint32_t head = 0u; head < n_kv; head++) {
                    hvx_store_f32_as_vhf(kt + (size_t)head * hd, kv_k_hf + ((size_t)head * kv_cap + slot) * hd, hd);
                    hvx_store_f32_as_vhf(vt + (size_t)head * hd, kv_v_hf + ((size_t)head * kv_cap + slot) * hd, hd);
                }
            }
        }

        float attn_scale = 1.0f / dsp_sqrtf((float)hd);
        g_ctx.attn_job.q_buf = W->q_buf;
        g_ctx.attn_job.kv_k_base = (const float *)kv_k_raw;
        g_ctx.attn_job.kv_v_base = (const float *)kv_v_raw;
        g_ctx.attn_job.gate_buf = NULL;
        g_ctx.attn_job.head_gate_buf = NULL;
        g_ctx.attn_job.head_gate_stride = 0u;
        g_ctx.attn_job.attn_out = W->attn_out;
        g_ctx.attn_job.scores_base = W->scores;
        g_ctx.attn_job.attn_scale = attn_scale;
        g_ctx.attn_job.n_heads = n_heads;
        g_ctx.attn_job.n_kv = n_kv;
        g_ctx.attn_job.hd = hd;
        g_ctx.attn_job.kv_stride = kv_dim;
        g_ctx.attn_job.kv_capacity = kv_cap;
        g_ctx.attn_job.is_sliding = 0u;
        g_ctx.attn_job.sliding_window = 0u;
        g_ctx.attn_job.kv_fmt = kv_fmt;
        if (batch == 1u) {
            g_ctx.job_kind = JOB_KIND_ATTN;
            g_ctx.attn_job.start_pos = 0u;
            g_ctx.attn_job.seq_len = D->pos0 + 1u;
        } else {
            g_ctx.job_kind = JOB_KIND_ATTN_B;
            g_ctx.attn_job.batch = batch;
            g_ctx.attn_job.pos0 = D->pos0;
        }
        dispatch_current_job();

        dory2_quant_mat(W->attn_out, batch, q_dim, qmask_for_mat(o_dt, o_st), had_at(hp, 1u));
        dory2_run_mat(
            o_dt, o_st,
            slab + L->w3_qs_off, slab + L->w3_hi_off, (const uint16_t *)(slab + L->w3_sc_off),
            hs, q_dim, batch, W->y
        );
        sub_ticks[1] += read_utimer() - tm0;
    } else {
        uint32_t up_dt = mat_dtype_at(md, 0u), up_st = mat_is_striped(md, 0u);
        uint32_t dn_dt = mat_dtype_at(md, 1u), dn_st = mat_is_striped(md, 1u);
        dory2_quant_mat(W->x, batch, hs, qmask_for_mat(up_dt, up_st), had_at(hp, 0u));
        dory2_run_mat(
            up_dt, up_st,
            slab + L->w0_qs_off, slab + L->w0_hi_off, (const uint16_t *)(slab + L->w0_sc_off),
            inter, hs, batch, W->mlp_buf
        );
        dory2_run_cond_relu2(W->mlp_buf, batch, inter);
        dory2_quant_mat(W->mlp_buf, batch, inter, qmask_for_mat(dn_dt, dn_st), had_at(hp, 1u));
        dory2_run_mat(
            dn_dt, dn_st,
            slab + L->w1_qs_off, slab + L->w1_hi_off, (const uint16_t *)(slab + L->w1_sc_off),
            hs, inter, batch, W->y
        );
        sub_ticks[2] += read_utimer() - tm0;
    }

    uint64_t tc1 = read_utimer();
    dory2_run_cond_add_gated(
        W->h, W->y, has_cond ? (const float *)(slab + L->cond_gate_off) : NULL, batch, hs
    );
    sub_ticks[3] += read_utimer() - tc1;
}

static __attribute__((noinline)) int run_dory2_step_body(
    const dory2_step_desc_t *D,
    const float *h_in_host,
    float *norm_out,
    aegon_top2_t *top2_out,
    uint64_t sub_ticks[5]
) {
    uint32_t batch = D->batch;
    uint32_t hs = D->hidden_size;
    uint32_t inter = D->intermediate_size;
    uint32_t rank = D->adapter_rank;
    uint32_t q_dim = D->num_heads * D->head_dim;
    uint32_t kv_dim = D->num_kv_heads * D->head_dim;
    uint32_t hv = D->gdp_value_heads;
    uint32_t dv = D->gdp_value_dim;
    uint32_t hk = D->gdp_key_heads;
    uint32_t dk = D->gdp_key_dim;
    uint32_t m = D->gdp_writes;
    uint32_t vd = hv * dv;
    uint32_t kd = hk * dk;
    uint32_t conv_ch = m * (vd + kd) + kd;
    uint32_t gdp_in_rows = conv_ch + vd + m * hv + hv;

    uint8_t *pool = (batch == 1u) ? g_l2_scratch : g_prefill_l2;
    size_t pool_cap = (batch == 1u) ? sizeof(g_l2_scratch) : sizeof(g_prefill_l2);
    size_t off = 0u;
    #define D2_ALLOC(n_f32) ({ float *_p = (float *)(pool + off); off += (((size_t)(n_f32) * 4u) + 127u) & ~(size_t)127u; _p; })

    dory2_work_ptrs_t W;
    __builtin_memset(&W, 0, sizeof(W));
    W.h     = D2_ALLOC((size_t)batch * hs);
    W.h_in  = D2_ALLOC((size_t)batch * hs);
    W.state = D2_ALLOC((size_t)batch * hs);
    W.li    = D2_ALLOC((size_t)batch * hs);
    W.x     = D2_ALLOC((size_t)batch * hs);
    W.y     = D2_ALLOC((size_t)batch * hs);
    size_t off_phase = off;
    size_t max_off = off;

    off = off_phase;
    W.ad_down = D2_ALLOC((size_t)batch * (rank > 0u ? rank : 32u));
    W.ad_up   = D2_ALLOC((size_t)batch * hs);
    if (off > max_off) max_off = off;

    off = off_phase;
    W.gdp_in   = D2_ALLOC((size_t)batch * gdp_in_rows);
    W.conv_out = D2_ALLOC((size_t)batch * conv_ch);
    W.gdp_out  = D2_ALLOC((size_t)batch * vd);
    W.kn_thr_stride = (uint32_t)((((size_t)batch * m * dk) + 31u) & ~(size_t)31u);
    W.qn_thr_stride = (uint32_t)((((size_t)batch * dk) + 31u) & ~(size_t)31u);
    W.gr_thr_stride = (uint32_t)((((size_t)batch * 16u) + 31u) & ~(size_t)31u);
    W.kn_scr = D2_ALLOC((size_t)MAX_WORKERS * W.kn_thr_stride);
    W.qn_scr = D2_ALLOC((size_t)MAX_WORKERS * W.qn_thr_stride);
    W.gr_scr = D2_ALLOC((size_t)MAX_WORKERS * W.gr_thr_stride);
    if (off > max_off) max_off = off;

    off = off_phase;
    W.mlp_buf = D2_ALLOC((size_t)batch * inter);
    if (off > max_off) max_off = off;

    off = off_phase;
    W.q_buf    = D2_ALLOC((size_t)batch * q_dim);
    W.k_buf    = D2_ALLOC((size_t)batch * kv_dim);
    W.v_buf    = D2_ALLOC((size_t)batch * kv_dim);
    W.attn_out = D2_ALLOC((size_t)batch * q_dim);
    if (batch == 1u) {
        W.scores = D2_ALLOC((size_t)MAX_WORKERS * 16384u);
    } else {
        W.scores = (float *)(g_l2_scratch + 0u);
    }
    if (off > max_off) max_off = off;
    #undef D2_ALLOC

    if (max_off > pool_cap) return -3;
    if (batch > 1u && (size_t)MAX_WORKERS * 16384u * sizeof(float) > sizeof(g_l2_scratch)) return -3;

    const dory2_layer_desc_t *vlayers = (const dory2_layer_desc_t *)(uintptr_t)D->vlayers_dsp_va;
    uint8_t *state_buf = (uint8_t *)(uintptr_t)D->state_dsp_va;
    const uint8_t *seam = (const uint8_t *)(uintptr_t)D->seam_dsp_va;

    __builtin_memcpy(W.h, h_in_host, (size_t)batch * hs * sizeof(float));

    uint32_t vcursor = 0u;
    for (uint32_t i = 0u; i < D->n_input_layers; i++) {
        dory2_run_vlayer(D, &vlayers[vcursor++], &W, state_buf, sub_ticks);
    }

    __builtin_memcpy(W.h_in, W.h, (size_t)batch * hs * sizeof(float));
    __builtin_memcpy(W.state, W.h, (size_t)batch * hs * sizeof(float));

    const float *entry_norm = (const float *)(seam + D->entry_norm_off);
    const float *base_alpha = (const float *)(seam + D->base_alpha_off);
    const float *eg_tbl = (const float *)(seam + D->entry_gamma_off);
    const float *eb_tbl = (const float *)(seam + D->entry_beta_off);
    const float *im_tbl = (const float *)(seam + D->input_mix_off);
    const float *ex_tbl = (const float *)(seam + D->exit_gate_off);
    const float *sp_bias = (const float *)(seam + D->state_proj_bias_off);
    uint32_t sp_dt = D->state_proj_dtype & 3u;
    uint32_t sp_had = (D->state_proj_dtype >> 4) & 0x0fu;
    uint32_t sp_st = (D->flags & DORY2_STEP_FLAG_STATE_PROJ_STRIPED) ? 1u : 0u;

    for (uint32_t k = 0u; k < D->loops; k++) {
        uint32_t cond_row = (D->loops * (D->loops - 1u)) / 2u + k;
        size_t row_off = (size_t)cond_row * hs;

        uint64_t ts0 = read_utimer();
        dory2_run_cond_loop_entry(
            W.h, W.li, W.state, W.h_in,
            entry_norm, eg_tbl + row_off, eb_tbl + row_off, im_tbl + row_off,
            batch, hs, k, D->rms_norm_eps
        );
        sub_ticks[3] += read_utimer() - ts0;

        for (uint32_t i = 0u; i < D->n_recurrent_layers; i++) {
            dory2_run_vlayer(D, &vlayers[vcursor++], &W, state_buf, sub_ticks);
        }

        uint64_t ts1 = read_utimer();
        dory2_quant_mat(W.li, batch, hs, qmask_for_mat(sp_dt, sp_st), sp_had);
        dory2_run_mat(
            sp_dt, sp_st,
            seam + D->state_proj_qs_off, seam + D->state_proj_hi_off,
            (const uint16_t *)(seam + D->state_proj_sc_off),
            hs, hs, batch, W.y
        );
        dory2_run_cond_loop_exit(
            W.state, W.h, W.y, sp_bias, base_alpha, ex_tbl + row_off,
            batch, hs, k
        );
        sub_ticks[3] += read_utimer() - ts1;
    }

    __builtin_memcpy(W.h, W.state, (size_t)batch * hs * sizeof(float));

    for (uint32_t i = 0u; i < D->n_output_layers; i++) {
        dory2_run_vlayer(D, &vlayers[vcursor++], &W, state_buf, sub_ticks);
    }

    uint64_t tl0 = read_utimer();
    const float *out_norm_w = (const float *)(seam + D->output_norm_off);
    uint32_t all_norm = (D->flags & DORY2_STEP_FLAG_ALL_NORM_OUT) ? 1u : 0u;
    if (all_norm) {
        for (uint32_t t = 0u; t < batch; t++) {
            dsp_rmsnorm_exact(W.h + (size_t)t * hs, out_norm_w, D->rms_norm_eps, hs, g_dense_norm_tmp);
            __builtin_memcpy(norm_out + (size_t)t * hs, g_dense_norm_tmp, (size_t)hs * sizeof(float));
        }
    } else {
        dsp_rmsnorm_exact(W.h + (size_t)(batch - 1u) * hs, out_norm_w, D->rms_norm_eps, hs, g_dense_norm_tmp);
        __builtin_memcpy(norm_out, g_dense_norm_tmp, (size_t)hs * sizeof(float));
    }

    if ((D->flags & DORY2_STEP_FLAG_COMPUTE_HEAD) != 0u && D->lm_head_dsp_va != 0u) {
        const uint8_t *lm_base = (const uint8_t *)(uintptr_t)D->lm_head_dsp_va;
        uint32_t lm_st = (D->flags & DORY2_STEP_FLAG_LM_HEAD_STRIPED) ? 1u : 0u;
        uint32_t lm_had = D->lm_head_had_log2;
        if (lm_st) {
            dispatch_quant_act_ex(g_dense_norm_tmp, hs, QMASK_Q4_STRIPE, lm_had);
            dispatch_q4_stripe_gemm_b_top2(
                lm_base, (const uint16_t *)(lm_base + D->lm_head_sc_off),
                D->vocab_size, hs, 1u, &top2_out[0]
            );
        } else {
            dispatch_quant_act_ex(g_dense_norm_tmp, hs, QMASK_Q4, lm_had);
            dispatch_q4_gemv_top2_maybe_udma(
                lm_base, (const uint16_t *)(lm_base + D->lm_head_sc_off),
                D->vocab_size, hs, &top2_out[0]
            );
        }
    } else {
        aegon_top2_init(&top2_out[0]);
    }
    sub_ticks[4] += read_utimer() - tl0;
    return 0;
}

static int op_run_dory2_step(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 2u || n_out < 3u) return -1;
    if (pra[0].buf.nLen < sizeof(dory2_step_desc_t)) return -2;
    const dory2_step_desc_t *D = (const dory2_step_desc_t *)pra[0].buf.pv;
    if (D->subop != DORY2_SUBOP_STEP) return -2;

    uint32_t batch = D->batch;
    uint32_t hs = D->hidden_size;
    uint32_t inter = D->intermediate_size;
    uint32_t vocab = D->vocab_size;
    uint32_t n_heads = D->num_heads;
    uint32_t n_kv = D->num_kv_heads;
    uint32_t hd = D->head_dim;
    uint32_t hv = D->gdp_value_heads;
    uint32_t dv = D->gdp_value_dim;
    uint32_t hk = D->gdp_key_heads;
    uint32_t dk = D->gdp_key_dim;
    uint32_t m = D->gdp_writes;
    uint32_t rank = D->adapter_rank;

    if (batch == 0u || batch > MAX_PREFILL_B) return -2;
    if (D->max_loops == 0u || D->loops == 0u || D->loops > D->max_loops) return -2;
    if (hs == 0u || hs > DENSE_NORM_MAX_HS || (hs & 255u) != 0u) return -2;
    if (inter == 0u || inter > 16384u || (inter & 255u) != 0u) return -2;
    if (vocab == 0u) return -2;
    if (n_kv == 0u || n_heads < n_kv || (n_heads % n_kv) != 0u) return -2;
    if (hd < 64u || hd > 512u || (hd & 63u) != 0u) return -2;
    uint32_t q_dim = n_heads * hd;
    uint32_t kv_dim = n_kv * hd;
    if (q_dim == 0u || q_dim > 8192u || (q_dim & 255u) != 0u) return -2;
    if (kv_dim == 0u || kv_dim > 4096u) return -2;
    if (hv == 0u || dv == 0u || hk == 0u || dk == 0u) return -2;
    if ((hv % hk) != 0u || (dv & 31u) != 0u || (dk & 31u) != 0u || dk > DORY2_MAX_DK) return -2;
    uint32_t vd = hv * dv;
    uint32_t kd = hk * dk;
    if (vd == 0u || vd > 8192u || (vd & 255u) != 0u) return -2;
    if (m == 0u || m > DORY2_MAX_WRITES || D->conv_kernel != 4u) return -2;
    uint32_t conv_ch = m * (vd + kd) + kd;
    if ((conv_ch & 31u) != 0u) return -2;
    if ((D->n_recurrent_layers > 0u || D->n_output_layers > 0u)
        && (rank == 0u || rank > 4096u || (rank & 255u) != 0u)) return -2;
    if (D->vlayers_dsp_va == 0u || D->state_dsp_va == 0u || D->seam_dsp_va == 0u) return -2;

    uint32_t kv_fmt = (D->flags & DORY2_STEP_FLAG_KV_Q8) ? KV_FMT_Q8 : KV_FMT_F16;
    if (kv_fmt == KV_FMT_Q8 && !kv_q8_valid_hd(hd)) return -2;
    uint32_t cap_lim = kv_max_capacity_for_fmt(kv_fmt);
    if (D->kv_capacity == 0u || D->kv_capacity > cap_lim || D->pos0 + batch > D->kv_capacity) return -2;

    uint32_t any_striped = ((D->flags & (DORY2_STEP_FLAG_LM_HEAD_STRIPED | DORY2_STEP_FLAG_STATE_PROJ_STRIPED)) != 0u) ? 1u : 0u;
    uint32_t total_vl = D->n_input_layers + D->loops * D->n_recurrent_layers + D->n_output_layers;
    if (total_vl == 0u) return -2;
    const dory2_layer_desc_t *vl = (const dory2_layer_desc_t *)(uintptr_t)D->vlayers_dsp_va;
    for (uint32_t i = 0u; i < total_vl; i++) {
        if (vl[i].kind > DORY2_LAYER_MLP || vl[i].slab_dsp_va == 0u) return -2;
        if ((vl[i].mat_dtypes & MAT_STRIPE_MASK_ALL) != 0u) any_striped = 1u;
    }
    if (any_striped && !striped_vtcm_ready()) return -2;

    uint32_t all_norm = (D->flags & DORY2_STEP_FLAG_ALL_NORM_OUT) ? 1u : 0u;
    if (pra[1].buf.nLen < (size_t)batch * hs * sizeof(float)) return -2;
    if (pra[n_in].buf.nLen < (size_t)(all_norm ? batch : 1u) * hs * sizeof(float)) return -2;
    if (pra[n_in + 1u].buf.nLen < sizeof(aegon_top2_t)) return -2;
    if (pra[n_in + 2u].buf.nLen < 12u * sizeof(uint64_t)) return -2;

    const float *h_in = (const float *)pra[1].buf.pv;
    float *norm_out = (float *)pra[n_in].buf.pv;
    aegon_top2_t *top2_out = (aegon_top2_t *)pra[n_in + 1u].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 2u].buf.pv;
    uint64_t sub_ticks[5] = { 0u, 0u, 0u, 0u, 0u };

    int locked = hvx_enter();
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();

    int rc = run_dory2_step_body(D, h_in, norm_out, top2_out, sub_ticks);

    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    hvx_leave(locked);
    if (rc != 0) return rc;

    __builtin_memset(stats, 0, 12u * sizeof(uint64_t));
    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = sub_ticks[0];
    stats[3] = sub_ticks[1];
    stats[4] = sub_ticks[2];
    stats[5] = sub_ticks[3];
    stats[6] = sub_ticks[4];
    return 0;
}

#endif
