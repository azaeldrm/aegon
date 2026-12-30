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
    uint32_t fitq_mask;
} dory2_layer_desc_t;
_Static_assert(sizeof(dory2_layer_desc_t) == 140u, "dory2_layer_desc_t ABI size mismatch");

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
    uint32_t is_wide_relu = (cj->op == DORY2_COND_RELU2 || cj->op == DORY2_COND_RELU2_QUANT_Q4ST);
    if (cj->batch == 1u && (!is_wide_relu || cj->dim <= 4096u)) {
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

static inline void dory2_run_cond_relu2_quant_q4st(float *dst, uint32_t dim) {
    g_ctx.dory2_cond_job.op = DORY2_COND_RELU2_QUANT_Q4ST;
    g_ctx.dory2_cond_job.dst = dst;
    g_ctx.dory2_cond_job.dst1 = NULL;
    g_ctx.dory2_cond_job.src0 = NULL;
    g_ctx.dory2_cond_job.src1 = NULL;
    g_ctx.dory2_cond_job.vec0 = NULL;
    g_ctx.dory2_cond_job.vec1 = NULL;
    g_ctx.dory2_cond_job.vec2 = NULL;
    g_ctx.dory2_cond_job.vec3 = NULL;
    g_ctx.dory2_cond_job.batch = 1u;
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

static inline uint32_t dory2_mat_dtype_at(const dory2_layer_desc_t *L, uint32_t slot) {
    if ((L->fitq_mask >> slot) & 1u) return MAT_DTYPE_FITQ;
    return mat_dtype_at(L->mat_dtypes, slot);
}

static inline void dory2_run_mat_or_fitq(
    uint32_t dtype, uint32_t striped,
    const uint8_t *qs, const uint8_t *hi, const uint16_t *sc,
    const float *x_f32, uint32_t rows, uint32_t cols, uint32_t batch, float *out
) {
    if (dtype == MAT_DTYPE_FITQ) {
        if (batch == 1u) {
            dispatch_fitq_dense_gemv_hvx(qs, x_f32, rows, cols, out);
        } else {
            dispatch_fitq_dense_gemm_hvx_b(qs, x_f32, rows, cols, batch, out);
        }
        return;
    }
    dory2_run_mat(dtype, striped, qs, hi, sc, rows, cols, batch, out);
}

static inline int dory2_hmx_mat_eligible(
    uint32_t dtype, uint32_t had_log2, uint32_t rows, uint32_t cols, uint32_t batch
) {
    return (dtype == MAT_DTYPE_Q4_G32)
        && (had_log2 == 0u)
        && (batch >= HMX_PREFILL_MIN_B)
        && hmx_can_handle(rows, cols, batch);
}

static __attribute__((noinline)) void dory2_prefill_mat(
    uint32_t dtype, uint32_t striped, uint32_t had_log2,
    const uint8_t *qs, const uint8_t *hi, const uint16_t *sc,
    const float *x_f32, uint32_t rows, uint32_t cols, uint32_t batch, float *out,
    uint64_t hmx_counts[2]
) {
    if (dtype == MAT_DTYPE_FITQ) {
        if (batch == 1u) {
            dispatch_fitq_dense_gemv_hvx(qs, x_f32, rows, cols, out);
            return;
        }
        if (fitq_hmx_mat_eligible(qs, rows, cols, batch)) {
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
    if (batch == 1u) {
        dispatch_quant_act_ex(x_f32, cols, qmask_for_mat(dtype, striped), had_log2);
        dispatch_mat_gemv_ex(dtype, striped, qs, hi, sc, rows, cols, out);
        return;
    }
    if (dory2_hmx_mat_eligible(dtype, had_log2, rows, cols, batch)) {
        if (dispatch_q4_hmx_gemm_b(qs, sc, rows, cols, batch, out, striped)) {
            hmx_counts[0]++;
            return;
        }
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

static __attribute__((noinline)) void dory2_run_attn_hvx_chunked(
    const float *q_buf, const void *kv_k_raw, const void *kv_v_raw,
    float *attn_out, float *scores, float attn_scale,
    uint32_t n_heads, uint32_t n_kv, uint32_t hd, uint32_t kv_dim,
    uint32_t kv_cap, uint32_t kv_fmt, uint32_t batch, uint32_t pos0
) {
    uint32_t q_dim = n_heads * hd;
    g_ctx.attn_job.kv_k_base = (const float *)kv_k_raw;
    g_ctx.attn_job.kv_v_base = (const float *)kv_v_raw;
    g_ctx.attn_job.gate_buf = NULL;
    g_ctx.attn_job.head_gate_buf = NULL;
    g_ctx.attn_job.head_gate_stride = 0u;
    g_ctx.attn_job.scores_base = scores;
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
        g_ctx.attn_job.q_buf = q_buf;
        g_ctx.attn_job.attn_out = attn_out;
        g_ctx.attn_job.start_pos = 0u;
        g_ctx.attn_job.seq_len = pos0 + 1u;
        dispatch_current_job();
        return;
    }
    g_ctx.job_kind = JOB_KIND_ATTN_B;
    for (uint32_t t0 = 0u; t0 < batch; t0 += MAX_PREFILL_B) {
        uint32_t tb = batch - t0;
        if (tb > MAX_PREFILL_B) tb = MAX_PREFILL_B;
        g_ctx.attn_job.q_buf = q_buf + (size_t)t0 * q_dim;
        g_ctx.attn_job.attn_out = attn_out + (size_t)t0 * q_dim;
        g_ctx.attn_job.batch = tb;
        g_ctx.attn_job.pos0 = pos0 + t0;
        dispatch_current_job();
    }
}

_Static_assert(DORY2_HMX_BIAS_RESERVE == HMX_TILE_BYTES, "Dory2 GDP VTCM must preserve HMX bias tile");
_Static_assert(DORY2_GDP_MAX_BATCH == HMX_MAX_BATCH, "Dory2 GDP max batch must match HMX_MAX_BATCH");

typedef struct {
    uint64_t sub_ticks[5];
    uint64_t hmx_counts[2];
    uint64_t detail_ticks[7];
    uint64_t attn_sub[4];
    uint64_t gdp_sub[3];
} dory2_stats_t;

typedef struct {
    float *h;
    float *h_in;
    float *state;
    float *x;
    float *y_seam;
    float *ad_down;
    float *ad_up;
    float *gdp_in;
    float *gdp_out;
    float *y_gdp;
    float *kn_scr;
    float *qn_scr;
    float *gr_scr;
    float *mlp_buf;
    float *y_mlp_fused;
    float *y_mlp_unfused;
    float *q_buf;
    float *k_buf;
    float *v_buf;
    float *attn_out;
    float *y_attn;
    float *scores;
    uint32_t gdp_t_chunk;
    uint32_t kn_thr_stride;
    uint32_t qn_thr_stride;
    uint32_t gr_thr_stride;
} dory2_work_ptrs_t;

static __attribute__((noinline)) void dory2_run_vlayer(
    const dory2_step_desc_t *D,
    const dory2_layer_desc_t *L,
    const dory2_work_ptrs_t *W,
    uint8_t *state_buf,
    dory2_stats_t *st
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
    hmx_invalidate_act_cache();
    if (has_cond) {
        uint32_t dn_dt = dory2_mat_dtype_at(L, 4u), dn_st = mat_is_striped(md, 4u), dn_had = had_at(hp, 2u);
        uint32_t up_dt = dory2_mat_dtype_at(L, 5u), up_st = mat_is_striped(md, 5u), up_had = had_at(hp, 3u);
        if (dory2_hmx_mat_eligible(dn_dt, dn_had, rank, hs, batch)) {
            hmx_prepare_act_f32(W->x, batch, hs);
        }
        dory2_prefill_mat(
            dn_dt, dn_st, dn_had,
            slab + L->down_qs_off, slab + L->down_hi_off, (const uint16_t *)(slab + L->down_sc_off),
            W->x, rank, hs, batch, W->ad_down, st->hmx_counts
        );
        dory2_run_cond_mul_vec(W->ad_down, (const float *)(slab + L->cond_ag_off), batch, rank);
        hmx_invalidate_act_cache();
        if (dory2_hmx_mat_eligible(up_dt, up_had, hs, rank, batch)) {
            hmx_prepare_act_f32(W->ad_down, batch, rank);
        }
        dory2_prefill_mat(
            up_dt, up_st, up_had,
            slab + L->up_qs_off, slab + L->up_hi_off, (const uint16_t *)(slab + L->up_sc_off),
            W->ad_down, hs, rank, batch, W->ad_up, st->hmx_counts
        );
        dory2_run_cond_add_gated(W->x, W->ad_up, NULL, batch, hs);
        hmx_invalidate_act_cache();
    }
    st->sub_ticks[3] += read_utimer() - tc0;

    const float *layer_y = NULL;
    uint64_t tm0 = read_utimer();
    if (L->kind == DORY2_LAYER_GDP) {
        uint32_t in_dt = dory2_mat_dtype_at(L, 0u), in_st = mat_is_striped(md, 0u), in_had = had_at(hp, 0u);
        uint32_t out_dt = dory2_mat_dtype_at(L, 1u), out_st = mat_is_striped(md, 1u), out_had = had_at(hp, 1u);
        if (dory2_hmx_mat_eligible(in_dt, in_had, gdp_in_rows, hs, batch)) {
            hmx_prepare_act_f32(W->x, batch, hs);
        }
        dory2_prefill_mat(
            in_dt, in_st, in_had,
            slab + L->w0_qs_off, slab + L->w0_hi_off, (const uint16_t *)(slab + L->w0_sc_off),
            W->x, gdp_in_rows, hs, batch, W->gdp_in, st->hmx_counts
        );
        uint64_t tg1 = read_utimer();
        st->detail_ticks[0] += tg1 - tm0;

        g_ctx.job_kind = JOB_KIND_DORY2_CONV_SILU;
        g_ctx.dory2_conv_job.in_base = W->gdp_in;
        g_ctx.dory2_conv_job.conv_w = (const float *)(slab + L->gdp_conv_off);
        g_ctx.dory2_conv_job.conv_hist = (float *)(state_buf + L->state0_off);
        g_ctx.dory2_conv_job.out_base = W->gdp_in;
        g_ctx.dory2_conv_job.conv_ch = conv_ch;
        g_ctx.dory2_conv_job.in_stride = gdp_in_rows;
        g_ctx.dory2_conv_job.batch = batch;
        dispatch_current_job();
        uint64_t tg2 = read_utimer();
        st->detail_ticks[1] += tg2 - tg1;

        g_ctx.job_kind = JOB_KIND_DORY2_GDP;
        g_ctx.dory2_gdp_job.a_log = (const float *)(slab + L->gdp_a_log_off);
        g_ctx.dory2_gdp_job.dt_bias = (const float *)(slab + L->gdp_dt_bias_off);
        g_ctx.dory2_gdp_job.norm_w = (const float *)(slab + L->gdp_norm_off);
        g_ctx.dory2_gdp_job.s_state = (float *)(state_buf + L->state1_off);
        g_ctx.dory2_gdp_job.kn_scratch = W->kn_scr;
        g_ctx.dory2_gdp_job.qn_scratch = W->qn_scr;
        g_ctx.dory2_gdp_job.gram_scratch = W->gr_scr;
        g_ctx.dory2_gdp_job.n_v_heads = hv;
        g_ctx.dory2_gdp_job.d_v = dv;
        g_ctx.dory2_gdp_job.n_k_heads = hk;
        g_ctx.dory2_gdp_job.d_k = dk;
        g_ctx.dory2_gdp_job.writes = m;
        g_ctx.dory2_gdp_job.conv_stride = gdp_in_rows;
        g_ctx.dory2_gdp_job.in_stride = gdp_in_rows;
        g_ctx.dory2_gdp_job.kn_thr_stride = W->kn_thr_stride;
        g_ctx.dory2_gdp_job.qn_thr_stride = W->qn_thr_stride;
        g_ctx.dory2_gdp_job.gram_thr_stride = W->gr_thr_stride;
        g_ctx.dory2_gdp_job.eps = D->rms_norm_eps;
        g_dory2_gdp_sub_ticks[0] = 0ULL;
        g_dory2_gdp_sub_ticks[1] = 0ULL;
        g_dory2_gdp_sub_ticks[2] = 0ULL;
        for (uint32_t t0 = 0u; t0 < batch; t0 += W->gdp_t_chunk) {
            uint32_t tb = batch - t0;
            if (tb > W->gdp_t_chunk) tb = W->gdp_t_chunk;
            const float *gdp_in_t = W->gdp_in + (size_t)t0 * gdp_in_rows;
            g_ctx.dory2_gdp_job.conv_out = gdp_in_t;
            g_ctx.dory2_gdp_job.gdp_in = gdp_in_t;
            g_ctx.dory2_gdp_job.y_out = W->gdp_out + (size_t)t0 * vd;
            g_ctx.dory2_gdp_job.batch = tb;
            dispatch_current_job();
        }
        hmx_invalidate_act_cache();
        st->gdp_sub[0] += g_dory2_gdp_sub_ticks[0];
        st->gdp_sub[1] += g_dory2_gdp_sub_ticks[1];
        st->gdp_sub[2] += g_dory2_gdp_sub_ticks[2];
        uint64_t tg3 = read_utimer();
        st->detail_ticks[2] += tg3 - tg2;

        if (dory2_hmx_mat_eligible(out_dt, out_had, hs, vd, batch)) {
            hmx_prepare_act_f32(W->gdp_out, batch, vd);
        }
        dory2_prefill_mat(
            out_dt, out_st, out_had,
            slab + L->w1_qs_off, slab + L->w1_hi_off, (const uint16_t *)(slab + L->w1_sc_off),
            W->gdp_out, hs, vd, batch, W->y_gdp, st->hmx_counts
        );
        uint64_t tg4 = read_utimer();
        st->detail_ticks[0] += tg4 - tg3;
        st->sub_ticks[0] += tg4 - tm0;
        layer_y = W->y_gdp;
    } else if (L->kind == DORY2_LAYER_ATTN) {
        uint32_t q_dt = dory2_mat_dtype_at(L, 0u), q_st = mat_is_striped(md, 0u);
        uint32_t k_dt = dory2_mat_dtype_at(L, 1u), k_st = mat_is_striped(md, 1u);
        uint32_t v_dt = dory2_mat_dtype_at(L, 2u), v_st = mat_is_striped(md, 2u);
        uint32_t o_dt = dory2_mat_dtype_at(L, 3u), o_st = mat_is_striped(md, 3u);
        uint32_t qkv_had = had_at(hp, 0u);
        uint32_t o_had = had_at(hp, 1u);

        int qkv_any_q4_hmx = dory2_hmx_mat_eligible(q_dt, qkv_had, q_dim, hs, batch)
            || dory2_hmx_mat_eligible(k_dt, qkv_had, kv_dim, hs, batch)
            || dory2_hmx_mat_eligible(v_dt, qkv_had, kv_dim, hs, batch);
        int qkv_any_hmx = qkv_any_q4_hmx
            || (q_dt == MAT_DTYPE_FITQ && fitq_hmx_mat_eligible(slab + L->w0_qs_off, q_dim, hs, batch))
            || (k_dt == MAT_DTYPE_FITQ && fitq_hmx_mat_eligible(slab + L->w1_qs_off, kv_dim, hs, batch))
            || (v_dt == MAT_DTYPE_FITQ && fitq_hmx_mat_eligible(slab + L->w2_qs_off, kv_dim, hs, batch));
        if (qkv_any_hmx) {
            if (qkv_any_q4_hmx) {
                hmx_prepare_act_f32(W->x, batch, hs);
            }
            dory2_prefill_mat(
                q_dt, q_st, qkv_had,
                slab + L->w0_qs_off, slab + L->w0_hi_off, (const uint16_t *)(slab + L->w0_sc_off),
                W->x, q_dim, hs, batch, W->q_buf, st->hmx_counts
            );
            dory2_prefill_mat(
                k_dt, k_st, qkv_had,
                slab + L->w1_qs_off, slab + L->w1_hi_off, (const uint16_t *)(slab + L->w1_sc_off),
                W->x, kv_dim, hs, batch, W->k_buf, st->hmx_counts
            );
            dory2_prefill_mat(
                v_dt, v_st, qkv_had,
                slab + L->w2_qs_off, slab + L->w2_hi_off, (const uint16_t *)(slab + L->w2_sc_off),
                W->x, kv_dim, hs, batch, W->v_buf, st->hmx_counts
            );
        } else if (batch <= MAX_PREFILL_B) {
            uint32_t qkv_qm = qmask_for_mat(q_dt, q_st) | qmask_for_mat(k_dt, k_st) | qmask_for_mat(v_dt, v_st);
            if (qkv_qm != 0u) {
                dory2_quant_mat(W->x, batch, hs, qkv_qm, qkv_had);
            }
            dory2_run_mat_or_fitq(q_dt, q_st, slab + L->w0_qs_off, slab + L->w0_hi_off, (const uint16_t *)(slab + L->w0_sc_off), W->x, q_dim, hs, batch, W->q_buf);
            dory2_run_mat_or_fitq(k_dt, k_st, slab + L->w1_qs_off, slab + L->w1_hi_off, (const uint16_t *)(slab + L->w1_sc_off), W->x, kv_dim, hs, batch, W->k_buf);
            dory2_run_mat_or_fitq(v_dt, v_st, slab + L->w2_qs_off, slab + L->w2_hi_off, (const uint16_t *)(slab + L->w2_sc_off), W->x, kv_dim, hs, batch, W->v_buf);
        } else {
            uint32_t qkv_qm = qmask_for_mat(q_dt, q_st) | qmask_for_mat(k_dt, k_st) | qmask_for_mat(v_dt, v_st);
            for (uint32_t t0 = 0u; t0 < batch; t0 += MAX_PREFILL_B) {
                uint32_t tb = batch - t0;
                if (tb > MAX_PREFILL_B) tb = MAX_PREFILL_B;
                const float *x_sub = W->x + (size_t)t0 * hs;
                if (qkv_qm != 0u) {
                    dispatch_quant_xb_ex(x_sub, tb, hs, qkv_qm, qkv_had);
                }
                dory2_run_mat_or_fitq(q_dt, q_st, slab + L->w0_qs_off, slab + L->w0_hi_off, (const uint16_t *)(slab + L->w0_sc_off), x_sub, q_dim, hs, tb, W->q_buf + (size_t)t0 * q_dim);
                dory2_run_mat_or_fitq(k_dt, k_st, slab + L->w1_qs_off, slab + L->w1_hi_off, (const uint16_t *)(slab + L->w1_sc_off), x_sub, kv_dim, hs, tb, W->k_buf + (size_t)t0 * kv_dim);
                dory2_run_mat_or_fitq(v_dt, v_st, slab + L->w2_qs_off, slab + L->w2_hi_off, (const uint16_t *)(slab + L->w2_sc_off), x_sub, kv_dim, hs, tb, W->v_buf + (size_t)t0 * kv_dim);
            }
        }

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
        uint64_t ta1 = read_utimer();
        st->detail_ticks[3] += ta1 - tm0;

        float attn_scale = 1.0f / dsp_sqrtf((float)hd);
        if (hmx_attn_can_handle(kv_fmt, batch, hd)) {
            if (!hmx_attn_q8_gqa(
                    W->q_buf, kv_k_raw, kv_v_raw, W->attn_out, attn_scale,
                    n_heads, n_kv, hd, kv_cap, 0u, batch, D->pos0, 0u, st->attn_sub)) {
                __atomic_store_n(&g_hmx.ok, 0u, __ATOMIC_RELEASE);
                g_hmx.step = HMX_STEP_RUNTIME_OFF;
                hmx_release_op_lock();
                st->hmx_counts[1]++;
                uint64_t tfb0 = read_utimer();
                dory2_run_attn_hvx_chunked(
                    W->q_buf, kv_k_raw, kv_v_raw, W->attn_out, W->scores, attn_scale,
                    n_heads, n_kv, hd, kv_dim, kv_cap, kv_fmt, batch, D->pos0
                );
                st->attn_sub[3] += read_utimer() - tfb0;
            }
        } else {
            uint64_t thv0 = read_utimer();
            dory2_run_attn_hvx_chunked(
                W->q_buf, kv_k_raw, kv_v_raw, W->attn_out, W->scores, attn_scale,
                n_heads, n_kv, hd, kv_dim, kv_cap, kv_fmt, batch, D->pos0
            );
            st->attn_sub[3] += read_utimer() - thv0;
        }
        uint64_t ta2 = read_utimer();
        hmx_invalidate_act_cache();

        if (dory2_hmx_mat_eligible(o_dt, o_had, hs, q_dim, batch)) {
            hmx_prepare_act_f32(W->attn_out, batch, q_dim);
        }
        dory2_prefill_mat(
            o_dt, o_st, o_had,
            slab + L->w3_qs_off, slab + L->w3_hi_off, (const uint16_t *)(slab + L->w3_sc_off),
            W->attn_out, hs, q_dim, batch, W->y_attn, st->hmx_counts
        );
        uint64_t ta3 = read_utimer();
        st->detail_ticks[3] += ta3 - ta2;
        st->sub_ticks[1] += ta3 - tm0;
        layer_y = W->y_attn;
    } else {
        uint32_t up_dt = dory2_mat_dtype_at(L, 0u), up_st = mat_is_striped(md, 0u), up_had = had_at(hp, 0u);
        uint32_t dn_dt = dory2_mat_dtype_at(L, 1u), dn_st = mat_is_striped(md, 1u), dn_had = had_at(hp, 1u);
        int mlp_fused_ok = 0;
        if (dory2_hmx_mat_eligible(up_dt, up_had, inter, hs, batch)
            && dory2_hmx_mat_eligible(dn_dt, dn_had, hs, inter, batch)) {
            if (dispatch_q4_hmx_fused_relu2_mlp_b(
                    W->x,
                    slab + L->w0_qs_off, (const uint16_t *)(slab + L->w0_sc_off), up_st,
                    slab + L->w1_qs_off, (const uint16_t *)(slab + L->w1_sc_off), dn_st,
                    hs, inter, batch, W->y_mlp_fused,
                    &st->detail_ticks[4], &st->detail_ticks[5], &st->detail_ticks[6])) {
                st->hmx_counts[0] += 2u;
                mlp_fused_ok = 1;
                layer_y = W->y_mlp_fused;
            } else if (!hmx_is_ready()) {
                hmx_release_op_lock();
                st->hmx_counts[1]++;
            }
        }
        if (!mlp_fused_ok) {
            uint64_t tf0 = read_utimer();
            if (dory2_hmx_mat_eligible(up_dt, up_had, inter, hs, batch)) {
                hmx_prepare_act_f32(W->x, batch, hs);
            }
            dory2_prefill_mat(
                up_dt, up_st, up_had,
                slab + L->w0_qs_off, slab + L->w0_hi_off, (const uint16_t *)(slab + L->w0_sc_off),
                W->x, inter, hs, batch, W->mlp_buf, st->hmx_counts
            );
            uint64_t tf1 = read_utimer();
            st->detail_ticks[4] += tf1 - tf0;

            if (batch == 1u && dn_dt == MAT_DTYPE_Q4_G32 && dn_st != 0u && dn_had == 0u
                && (inter & 1023u) == 0u && g_ctx.xb_lohi_st_vtcm != NULL) {
                dory2_run_cond_relu2_quant_q4st(W->mlp_buf, inter);
                uint64_t tf2 = read_utimer();
                st->detail_ticks[5] += tf2 - tf1;
                dispatch_q4_stripe_gemm_b(
                    slab + L->w1_qs_off, (const uint16_t *)(slab + L->w1_sc_off),
                    hs, inter, 1u, W->y_mlp_unfused
                );
                st->detail_ticks[6] += read_utimer() - tf2;
            } else {
                dory2_run_cond_relu2(W->mlp_buf, batch, inter);
                hmx_invalidate_act_cache();
                uint64_t tf2 = read_utimer();
                st->detail_ticks[5] += tf2 - tf1;

                if (dory2_hmx_mat_eligible(dn_dt, dn_had, hs, inter, batch)) {
                    hmx_prepare_act_f32(W->mlp_buf, batch, inter);
                }
                dory2_prefill_mat(
                    dn_dt, dn_st, dn_had,
                    slab + L->w1_qs_off, slab + L->w1_hi_off, (const uint16_t *)(slab + L->w1_sc_off),
                    W->mlp_buf, hs, inter, batch, W->y_mlp_unfused, st->hmx_counts
                );
                st->detail_ticks[6] += read_utimer() - tf2;
            }
            layer_y = W->y_mlp_unfused;
        }
        st->sub_ticks[2] += read_utimer() - tm0;
    }

    uint64_t tc1 = read_utimer();
    dory2_run_cond_add_gated(
        W->h, layer_y, has_cond ? (const float *)(slab + L->cond_gate_off) : NULL, batch, hs
    );
    st->sub_ticks[3] += read_utimer() - tc1;
}

static __attribute__((noinline)) int run_dory2_step_body(
    const dory2_step_desc_t *D,
    const float *h_in_host,
    float *norm_out,
    aegon_top2_t *top2_out,
    dory2_stats_t *st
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
    #define D2_ALIGN128(n_f32) ((((size_t)(n_f32) * 4u) + 127u) & ~(size_t)127u)
    #define D2_ALLOC(n_f32) ({ float *_p = (float *)(pool + off); off += D2_ALIGN128(n_f32); _p; })

    dory2_work_ptrs_t W;
    __builtin_memset(&W, 0, sizeof(W));
    W.h     = D2_ALLOC((size_t)batch * hs);
    W.h_in  = D2_ALLOC((size_t)batch * hs);
    W.state = D2_ALLOC((size_t)batch * hs);
    size_t off_phase = off;
    size_t max_off = off;

    W.x = (float *)(pool + off_phase);
    size_t off_after_x = off_phase + D2_ALIGN128((size_t)batch * hs);

    off = off_after_x;
    W.y_seam = D2_ALLOC((size_t)batch * hs);
    if (off > max_off) max_off = off;

    off = off_after_x;
    W.ad_down = D2_ALLOC((size_t)batch * (rank > 0u ? rank : 32u));
    W.ad_up   = D2_ALLOC((size_t)batch * hs);
    if (off > max_off) max_off = off;

    off = off_phase;
    uint32_t gdp_slot0_f32 = (vd > hs) ? vd : hs;
    W.gdp_out = D2_ALLOC((size_t)batch * gdp_slot0_f32);
    uint32_t gdp_tail_f32 = (gdp_in_rows > hs) ? gdp_in_rows : hs;
    W.gdp_in  = D2_ALLOC((size_t)batch * gdp_tail_f32);
    W.y_gdp   = W.gdp_in;
    if (batch == 1u) {
        W.gdp_t_chunk   = 1u;
        W.kn_thr_stride = (uint32_t)((((size_t)m * dk) + 31u) & ~(size_t)31u);
        W.qn_thr_stride = (uint32_t)(((size_t)dk + 31u) & ~(size_t)31u);
        W.gr_thr_stride = 32u;
        W.kn_scr = D2_ALLOC((size_t)MAX_WORKERS * W.kn_thr_stride);
        W.qn_scr = D2_ALLOC((size_t)MAX_WORKERS * W.qn_thr_stride);
        W.gr_scr = D2_ALLOC((size_t)MAX_WORKERS * W.gr_thr_stride);
    } else {
        uint32_t t_chk = batch;
        while (t_chk > 1u) {
            size_t kn_s = (((size_t)t_chk * m * dk) + 31u) & ~(size_t)31u;
            size_t qn_s = (((size_t)t_chk * dk) + 31u) & ~(size_t)31u;
            size_t gr_s = (((size_t)t_chk * 16u) + 31u) & ~(size_t)31u;
            size_t need = D2_ALIGN128((size_t)MAX_WORKERS * kn_s)
                + D2_ALIGN128((size_t)MAX_WORKERS * qn_s)
                + D2_ALIGN128((size_t)MAX_WORKERS * gr_s);
            if (need <= sizeof(g_l2_scratch)) break;
            t_chk = (t_chk + 1u) >> 1;
        }
        W.gdp_t_chunk   = t_chk;
        W.kn_thr_stride = (uint32_t)((((size_t)t_chk * m * dk) + 31u) & ~(size_t)31u);
        W.qn_thr_stride = (uint32_t)((((size_t)t_chk * dk) + 31u) & ~(size_t)31u);
        W.gr_thr_stride = (uint32_t)((((size_t)t_chk * 16u) + 31u) & ~(size_t)31u);
        size_t l2_off = 0u;
        W.kn_scr = (float *)(g_l2_scratch + l2_off); l2_off += D2_ALIGN128((size_t)MAX_WORKERS * W.kn_thr_stride);
        W.qn_scr = (float *)(g_l2_scratch + l2_off); l2_off += D2_ALIGN128((size_t)MAX_WORKERS * W.qn_thr_stride);
        W.gr_scr = (float *)(g_l2_scratch + l2_off); l2_off += D2_ALIGN128((size_t)MAX_WORKERS * W.gr_thr_stride);
        if (l2_off > sizeof(g_l2_scratch)) return -3;
    }
    if (off > max_off) max_off = off;

    off = off_after_x;
    uint32_t mlp_tail_f32 = (inter > hs) ? inter : hs;
    W.mlp_buf       = D2_ALLOC((size_t)batch * mlp_tail_f32);
    W.y_mlp_fused   = W.mlp_buf;
    W.y_mlp_unfused = W.x;
    if (off > max_off) max_off = off;

    off = off_phase;
    uint32_t attn_slot0_f32 = (q_dim > hs) ? q_dim : hs;
    W.attn_out = D2_ALLOC((size_t)batch * attn_slot0_f32);
    size_t attn_tail_start = off;
    W.q_buf    = D2_ALLOC((size_t)batch * q_dim);
    W.k_buf    = D2_ALLOC((size_t)batch * kv_dim);
    W.v_buf    = D2_ALLOC((size_t)batch * kv_dim);
    W.y_attn   = W.q_buf;
    size_t attn_y_end = attn_tail_start + D2_ALIGN128((size_t)batch * hs);
    if (attn_y_end > off) off = attn_y_end;
    if (batch == 1u) {
        W.scores = D2_ALLOC((size_t)MAX_WORKERS * 16384u);
    } else {
        W.scores = (float *)(g_l2_scratch + 0u);
    }
    if (off > max_off) max_off = off;
    #undef D2_ALLOC
    #undef D2_ALIGN128

    if (max_off > pool_cap) return -3;
    if (batch > 1u && (size_t)MAX_WORKERS * 16384u * sizeof(float) > sizeof(g_l2_scratch)) return -3;

    const dory2_layer_desc_t *vlayers = (const dory2_layer_desc_t *)(uintptr_t)D->vlayers_dsp_va;
    uint8_t *state_buf = (uint8_t *)(uintptr_t)D->state_dsp_va;
    const uint8_t *seam = (const uint8_t *)(uintptr_t)D->seam_dsp_va;

    __builtin_memcpy(W.h, h_in_host, (size_t)batch * hs * sizeof(float));
    hmx_invalidate_act_cache();

    uint32_t vcursor = 0u;
    for (uint32_t i = 0u; i < D->n_input_layers; i++) {
        dory2_run_vlayer(D, &vlayers[vcursor++], &W, state_buf, st);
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
    uint32_t sp_dt = D->state_proj_dtype & 0x0fu;
    uint32_t sp_had = (D->state_proj_dtype >> 4) & 0x0fu;
    uint32_t sp_st = (D->flags & DORY2_STEP_FLAG_STATE_PROJ_STRIPED) ? 1u : 0u;

    for (uint32_t k = 0u; k < D->loops; k++) {
        uint32_t cond_row = (D->loops * (D->loops - 1u)) / 2u + k;
        size_t row_off = (size_t)cond_row * hs;

        uint64_t ts0 = read_utimer();
        dory2_run_cond_loop_entry(
            W.h, W.x, W.state, W.h_in,
            entry_norm, eg_tbl + row_off, eb_tbl + row_off, im_tbl + row_off,
            batch, hs, k, D->rms_norm_eps
        );
        st->sub_ticks[3] += read_utimer() - ts0;

        for (uint32_t i = 0u; i < D->n_recurrent_layers; i++) {
            dory2_run_vlayer(D, &vlayers[vcursor++], &W, state_buf, st);
        }

        uint64_t ts1 = read_utimer();
        __builtin_memcpy(W.x, W.state, (size_t)batch * hs * sizeof(float));
        dory2_run_cond_add_gated(W.x, W.h_in, NULL, batch, hs);
        hmx_invalidate_act_cache();
        if (dory2_hmx_mat_eligible(sp_dt, sp_had, hs, hs, batch)) {
            hmx_prepare_act_f32(W.x, batch, hs);
        }
        dory2_prefill_mat(
            sp_dt, sp_st, sp_had,
            seam + D->state_proj_qs_off, seam + D->state_proj_hi_off,
            (const uint16_t *)(seam + D->state_proj_sc_off),
            W.x, hs, hs, batch, W.y_seam, st->hmx_counts
        );
        dory2_run_cond_loop_exit(
            W.state, W.h, W.y_seam, sp_bias, base_alpha, ex_tbl + row_off,
            batch, hs, k
        );
        st->sub_ticks[3] += read_utimer() - ts1;
    }

    __builtin_memcpy(W.h, W.state, (size_t)batch * hs * sizeof(float));

    for (uint32_t i = 0u; i < D->n_output_layers; i++) {
        dory2_run_vlayer(D, &vlayers[vcursor++], &W, state_buf, st);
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
    st->sub_ticks[4] += read_utimer() - tl0;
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

    if (batch == 0u || batch > HMX_MAX_BATCH) return -2;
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
    dory2_stats_t st;
    __builtin_memset(&st, 0, sizeof(st));

    int locked = hvx_enter();
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();

    int rc = run_dory2_step_body(D, h_in, norm_out, top2_out, &st);

    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    hvx_leave(locked);
    if (rc != 0) return rc;

    __builtin_memset(stats, 0, 12u * sizeof(uint64_t));
    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = st.sub_ticks[0];
    stats[3] = st.sub_ticks[1];
    stats[4] = st.sub_ticks[2];
    stats[5] = st.sub_ticks[3];
    stats[6] = st.sub_ticks[4];
    stats[7] = st.hmx_counts[0];
    stats[8] = st.hmx_counts[1];
    stats[9] = st.detail_ticks[0];
    stats[10] = st.detail_ticks[1];
    stats[11] = st.detail_ticks[2];
    if (pra[n_in + 2u].buf.nLen >= 20u * sizeof(uint64_t)) {
        stats[12] = st.detail_ticks[3];
        stats[13] = st.attn_sub[0];
        stats[14] = st.attn_sub[1];
        stats[15] = st.attn_sub[2];
        stats[16] = st.attn_sub[3];
        stats[17] = st.detail_ticks[4];
        stats[18] = st.detail_ticks[5];
        stats[19] = st.detail_ticks[6];
    }
    if (pra[n_in + 2u].buf.nLen >= 23u * sizeof(uint64_t)) {
        stats[20] = st.gdp_sub[0];
        stats[21] = st.gdp_sub[1];
        stats[22] = st.gdp_sub[2];
    }
    return 0;
}

#endif
