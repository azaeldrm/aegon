#ifndef AEGON_DFLASH_HVX_INC
#define AEGON_DFLASH_HVX_INC

#define DFLASH_SUBOP_INGEST          8u
#define DFLASH_SUBOP_DRAFT           9u
#define DFLASH_MAX_LAYERS            12u
#define DFLASH_MAX_BLOCK             16u
#define DFLASH_MAX_DRAFT             15u
#define DFLASH_MAX_INGEST            32u
#define DFLASH_SEL_TOP_K             16u
#define DFLASH_MAX_SEL_RANK          256u
#define DFLASH_LM_HEAD_PLAIN         0u
#define DFLASH_LM_HEAD_STRIPED       1u
#define DFLASH_FLAG_BLOCK_CAUSAL     (1u << 0)
#define DFLASH_FLAG_HAS_CONV         (1u << 1)
#define DFLASH_FLAG_HAS_SELECTOR     (1u << 2)
#define DFLASH_FLAG_USE_DRAFT_HEAD   (1u << 3)
#define DFLASH_FLAG_RETURN_HIDDEN    (1u << 4)
#define DFLASH_FLAG_KV_Q8            (1u << 5)
#define DFLASH_FLAG_ALLOW_HMX        (1u << 6)
#define DFLASH_FLAG_PROFILE          (1u << 7)
#define DFLASH_FLAG_OPT1             (1u << 8)
#define DFLASH_FLAG_OPT2             (1u << 9)
#define DFLASH_FLAG_OPT3             (1u << 10)
#define DFLASH_PATH_PROJ_HMX         (1u << 0)
#define DFLASH_PATH_PROJ_HVX         (1u << 1)
#define DFLASH_PATH_ATTN_HMX         (1u << 2)
#define DFLASH_PATH_ATTN_HVX         (1u << 3)
#define DFLASH_PATH_MLP_HMX          (1u << 4)
#define DFLASH_PATH_MLP_HVX          (1u << 5)
#define DFLASH_PATH_HEAD_HMX         (1u << 6)
#define DFLASH_PATH_HEAD_HVX         (1u << 7)
#define DFLASH_PATH_UDMA             (1u << 8)
#define DFLASH_PATH_HMX_UDMA         (1u << 9)
#define DFLASH_PATH_UDMA_TRIPPED     (1u << 10)
#define DFLASH_STATS_LEN             16u
#define DFLASH_HMX_MIN_B             5u
#define DFLASH_HEAD_V_CHUNK          8192u
#define DFLASH_HEAD_V_CHUNK_OPT1     16384u
#define DFLASH_WORK_TOPK             0u
#define DFLASH_WORK_CONV_S0          1u
#define DFLASH_WORK_CONV_S1          2u
#define DFLASH_WORK_RMSNORM          3u
#define DFLASH_WORK_QKV_POST         4u

typedef struct {
    uint32_t in_ln_off;
    uint32_t post_ln_off;
    uint32_t q_norm_off;
    uint32_t k_norm_off;
    uint32_t q_qs_off;
    uint32_t q_sc_off;
    uint32_t k_qs_off;
    uint32_t k_sc_off;
    uint32_t v_qs_off;
    uint32_t v_sc_off;
    uint32_t o_qs_off;
    uint32_t o_sc_off;
    uint32_t gate_qs_off;
    uint32_t gate_sc_off;
    uint32_t up_qs_off;
    uint32_t up_sc_off;
    uint32_t down_qs_off;
    uint32_t down_sc_off;
    uint32_t attn_conv_base_off;
    uint32_t attn_conv_kp_qs_off;
    uint32_t attn_conv_kp_sc_off;
    uint32_t mlp_conv_base_off;
    uint32_t mlp_conv_kp_qs_off;
    uint32_t mlp_conv_kp_sc_off;
} dflash_layer_off_t;
_Static_assert(sizeof(dflash_layer_off_t) == 24u * 4u, "dflash_layer_off_t ABI size mismatch");

typedef struct {
    uint32_t subop;
    uint32_t flags;
    uint32_t lm_head_layout;
    uint32_t num_layers;
    uint32_t num_tap_layers;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t vocab_size;
    uint32_t block_size;
    uint32_t conv_group_size;
    uint32_t conv_kernel_size;
    uint32_t sel_rank;
    uint32_t sel_top_k;
    uint32_t kv_window;
    uint32_t kv_slot_cap;
    uint32_t kv_layer_stride;
    uint32_t kv_v_off;
    uint32_t ctx_len;
    uint32_t n_tokens;
    uint32_t k_max;
    float    rms_norm_eps;
    uint32_t weight_slab_va;
    uint32_t kv_buf_va;
    uint32_t lm_head_va;
    uint32_t lm_head_sc_off;
    uint32_t aux_dsp_va;
    uint32_t mask_embed_off;
    uint32_t hidden_norm_off;
    uint32_t final_norm_off;
    uint32_t fc_qs_off;
    uint32_t fc_sc_off;
    uint32_t sel_hp_qs_off;
    uint32_t sel_hp_sc_off;
    uint32_t draft_head_qs_off;
    uint32_t draft_head_sc_off;
    uint32_t hmx_min_b;
    uint32_t d2t_mask_off;
    dflash_layer_off_t layers[DFLASH_MAX_LAYERS];
} dflash_desc_t;
_Static_assert(
    sizeof(dflash_desc_t) == 40u * 4u + DFLASH_MAX_LAYERS * 24u * 4u,
    "dflash_desc_t ABI size mismatch"
);

typedef struct {
    uint32_t produced;
    uint32_t ctx_len_after;
    uint32_t hmx_ran;
    uint32_t hmx_fallback;
    uint32_t top_ids[DFLASH_MAX_DRAFT * DFLASH_SEL_TOP_K];
    float    top_logits[DFLASH_MAX_DRAFT * DFLASH_SEL_TOP_K];
    float    top_mass[DFLASH_MAX_DRAFT];
    float    reserved_f32;
    float    hp[DFLASH_MAX_DRAFT * DFLASH_MAX_SEL_RANK];
} dflash_out_t;
_Static_assert(
    sizeof(dflash_out_t) == 16u + (DFLASH_MAX_DRAFT * DFLASH_SEL_TOP_K * 8u) + (DFLASH_MAX_DRAFT * 4u) + 4u + (DFLASH_MAX_DRAFT * DFLASH_MAX_SEL_RANK * 4u),
    "dflash_out_t ABI size mismatch"
);

typedef struct __attribute__((aligned(128))) {
    uint32_t top_ids[DFLASH_SEL_TOP_K];
    uint32_t top_keys[DFLASH_SEL_TOP_K];
    float    top_vals[DFLASH_SEL_TOP_K];
    uint32_t top_len;
    float    run_max;
    uint32_t has_any;
    uint32_t _pad;
    double   run_sum;
} dflash_topk_row_t;

typedef struct {
    dflash_topk_row_t rows[DFLASH_MAX_DRAFT];
    dflash_topk_row_t parts[MAX_WORKERS][MAX_WORKERS];
} dflash_topk_state_t;

typedef struct {
    dflash_topk_state_t *st;
    const float         *logits_tile;
    const uint8_t       *d2t_mask;
    uint32_t             k_keep;
    uint32_t             v0;
    uint32_t             vn;
    uint32_t             top_k;
    uint32_t             shard_vocab;
} dflash_topk_job_t;

static dflash_topk_job_t g_dflash_topk_job __attribute__((aligned(128)));

typedef struct {
    const float *x;
    const float *base;
    const float *d;
    float       *out;
    uint32_t     block;
    uint32_t     hs;
    uint32_t     group_size;
} dflash_conv_job_t;

typedef struct {
    const float *src;
    const float *w;
    float       *dst;
    uint32_t     rows;
    uint32_t     dim;
    float        eps;
} dflash_norm_job_t;

typedef struct {
    const float *q_src;
    float       *q_dst;
    float       *k_buf;
    const float *v_buf;
    const float *q_nw;
    const float *k_nw;
    const float *rope_cs;
    uint8_t     *kv_k;
    uint8_t     *kv_v;
    uint32_t     run_b;
    uint32_t     q_dim;
    uint32_t     q_src_stride;
    uint32_t     kv_stride;
    uint32_t     n_heads;
    uint32_t     n_kv;
    uint32_t     hd;
    uint32_t     kv_cap;
    uint32_t     kv_fmt;
    uint32_t     ctx_len;
    float        eps;
} dflash_qkv_post_job_t;

static dflash_conv_job_t     g_dflash_conv_job     __attribute__((aligned(128)));
static dflash_norm_job_t     g_dflash_norm_job     __attribute__((aligned(128)));
static dflash_qkv_post_job_t g_dflash_qkv_post_job __attribute__((aligned(128)));
static uint32_t              g_dflash_work_mode;

typedef struct {
    uint64_t conv_ticks;
    uint64_t conv_kp_ticks;
    uint64_t norm_rope_ticks;
    uint64_t act_pack_ticks;
    uint64_t mlp_gu_ticks;
    uint64_t mlp_down_ticks;
    uint64_t head_topk_ticks;
    uint32_t path_mask;
    uint32_t enabled;
} dflash_prof_t;

static dflash_prof_t g_dflash_prof;

static inline uint32_t dflash_ring_slot(uint32_t pos, uint32_t cap) {
    if ((cap & (cap - 1u)) == 0u) return pos & (cap - 1u);
    return pos % cap;
}

static inline size_t dflash_align128(size_t n) {
    return (n + 127u) & ~(size_t)127u;
}

static inline void dflash_store_kv_row(
    void *kv_k, void *kv_v,
    const float *k_row, const float *v_row,
    uint32_t kv_fmt, uint32_t head, uint32_t slot,
    uint32_t n_kv, uint32_t kv_cap, uint32_t hd
) {
    size_t hs_idx = (size_t)head * kv_cap + slot;
    if (kv_fmt == KV_FMT_Q8) {
        kv_q8_store_kv_row(kv_k, kv_v, k_row, v_row, hs_idx, n_kv, kv_cap, hd);
    } else {
        uint16_t *kk = (uint16_t *)kv_k;
        uint16_t *vv = (uint16_t *)kv_v;
        hvx_store_f32_as_vhf(k_row, kk + hs_idx * hd, hd);
        hvx_store_f32_as_vhf(v_row, vv + hs_idx * hd, hd);
    }
}

__attribute__((noinline))
static void dflash_mat_q4(
    const uint8_t *qs, const uint16_t *sc, uint32_t striped,
    const float *x_f32, uint32_t rows, uint32_t cols, uint32_t batch, float *out,
    uint32_t allow_hmx, uint32_t hmx_min_b, uint32_t act_prepared,
    uint32_t use_hmx_udma,
    uint32_t path_hmx_bit, uint32_t path_hvx_bit,
    uint32_t *hmx_ran, uint32_t *hmx_fb
) {
    uint32_t prof = g_dflash_prof.enabled;
    if (allow_hmx && batch >= hmx_min_b && hmx_can_handle(rows, cols, batch)) {
        if (!act_prepared) {
            uint64_t t0 = prof ? read_utimer() : 0u;
            hmx_prepare_act_f32(x_f32, batch, cols);
            if (prof) g_dflash_prof.act_pack_ticks += read_utimer() - t0;
        }
        uint32_t udma_active = (use_hmx_udma && hmx_udma_hw_ready() && cols <= HMX_UDMA_GEMM_MAX_COLS) ? 1u : 0u;
        int ok = use_hmx_udma
            ? dispatch_q4_hmx_gemm_b_udma(qs, sc, rows, cols, batch, out, striped)
            : dispatch_q4_hmx_gemm_b(qs, sc, rows, cols, batch, out, striped);
        if (ok) {
            (*hmx_ran)++;
            g_dflash_prof.path_mask |= path_hmx_bit;
            if (udma_active) g_dflash_prof.path_mask |= DFLASH_PATH_HMX_UDMA;
            return;
        }
        if (!hmx_is_ready()) {
            hmx_release_op_lock();
            (*hmx_fb)++;
        }
    }
    g_dflash_prof.path_mask |= path_hvx_bit;
    uint64_t tq = prof ? read_utimer() : 0u;
    if (striped) {
        dispatch_q4_stripe_quant_xb(x_f32, batch, cols);
        if (prof) g_dflash_prof.act_pack_ticks += read_utimer() - tq;
        dispatch_q4_stripe_gemm_b(qs, sc, rows, cols, batch, out);
    } else {
        dispatch_quant_xb(x_f32, batch, cols);
        if (prof) g_dflash_prof.act_pack_ticks += read_utimer() - tq;
        dispatch_q4_gemm_b(qs, sc, rows, cols, batch, out);
    }
}

__attribute__((noinline))
static void dflash_qkv_q4(
    const uint8_t *q_qs, const uint16_t *q_sc,
    const uint8_t *k_qs, const uint16_t *k_sc,
    const uint8_t *v_qs, const uint16_t *v_sc,
    const float *x_f32, uint32_t q_dim, uint32_t kv_dim, uint32_t hs, uint32_t batch,
    float *q_out, float *k_out, float *v_out,
    uint32_t allow_hmx, uint32_t hmx_min_b, uint32_t use_hmx_udma,
    uint32_t *hmx_ran, uint32_t *hmx_fb
) {
    uint32_t prof = g_dflash_prof.enabled;
    uint32_t try_hmx = (allow_hmx && batch >= hmx_min_b && hmx_can_handle(kv_dim, hs, batch)
        && hmx_can_handle(q_dim, hs, batch)) ? 1u : 0u;
    if (try_hmx) {
        uint64_t t0 = prof ? read_utimer() : 0u;
        hmx_prepare_act_f32(x_f32, batch, hs);
        if (prof) g_dflash_prof.act_pack_ticks += read_utimer() - t0;
        uint32_t udma_active = (use_hmx_udma && hmx_udma_hw_ready() && hs <= HMX_UDMA_GEMM_MAX_COLS) ? 1u : 0u;
        int ok_q = use_hmx_udma
            ? dispatch_q4_hmx_gemm_b_udma(q_qs, q_sc, q_dim, hs, batch, q_out, 1u)
            : dispatch_q4_hmx_gemm_b(q_qs, q_sc, q_dim, hs, batch, q_out, 1u);
        if (ok_q) {
            (*hmx_ran)++;
            g_dflash_prof.path_mask |= DFLASH_PATH_PROJ_HMX;
            if (udma_active) g_dflash_prof.path_mask |= DFLASH_PATH_HMX_UDMA;
            int ok_k = use_hmx_udma
                ? dispatch_q4_hmx_gemm_b_udma(k_qs, k_sc, kv_dim, hs, batch, k_out, 1u)
                : dispatch_q4_hmx_gemm_b(k_qs, k_sc, kv_dim, hs, batch, k_out, 1u);
            if (ok_k) {
                (*hmx_ran)++;
                int ok_v = use_hmx_udma
                    ? dispatch_q4_hmx_gemm_b_udma(v_qs, v_sc, kv_dim, hs, batch, v_out, 1u)
                    : dispatch_q4_hmx_gemm_b(v_qs, v_sc, kv_dim, hs, batch, v_out, 1u);
                if (ok_v) {
                    (*hmx_ran)++;
                    return;
                }
                if (!hmx_is_ready()) { hmx_release_op_lock(); (*hmx_fb)++; }
                g_dflash_prof.path_mask |= DFLASH_PATH_PROJ_HVX;
                uint64_t tq = prof ? read_utimer() : 0u;
                dispatch_q4_stripe_quant_xb(x_f32, batch, hs);
                if (prof) g_dflash_prof.act_pack_ticks += read_utimer() - tq;
                dispatch_q4_stripe_gemm_b(v_qs, v_sc, kv_dim, hs, batch, v_out);
                return;
            }
            if (!hmx_is_ready()) { hmx_release_op_lock(); (*hmx_fb)++; }
            g_dflash_prof.path_mask |= DFLASH_PATH_PROJ_HVX;
            uint64_t tq = prof ? read_utimer() : 0u;
            dispatch_q4_stripe_quant_xb(x_f32, batch, hs);
            if (prof) g_dflash_prof.act_pack_ticks += read_utimer() - tq;
            dispatch_q4_stripe_gemm_b(k_qs, k_sc, kv_dim, hs, batch, k_out);
            dispatch_q4_stripe_gemm_b(v_qs, v_sc, kv_dim, hs, batch, v_out);
            return;
        }
        if (!hmx_is_ready()) { hmx_release_op_lock(); (*hmx_fb)++; }
    }
    g_dflash_prof.path_mask |= DFLASH_PATH_PROJ_HVX;
    uint64_t tq = prof ? read_utimer() : 0u;
    dispatch_q4_stripe_quant_xb(x_f32, batch, hs);
    if (prof) g_dflash_prof.act_pack_ticks += read_utimer() - tq;
    dispatch_q4_stripe_gemm_b(q_qs, q_sc, q_dim, hs, batch, q_out);
    dispatch_q4_stripe_gemm_b(k_qs, k_sc, kv_dim, hs, batch, k_out);
    dispatch_q4_stripe_gemm_b(v_qs, v_sc, kv_dim, hs, batch, v_out);
}

__attribute__((noinline))
static void dflash_conv_side0_slice(uint32_t tid) {
    const dflash_conv_job_t *j = &g_dflash_conv_job;
    uint32_t nt = g_ctx.n_threads;
    if (nt == 0u) nt = 1u;
    uint32_t block = j->block;
    uint32_t hs = j->hs;
    uint32_t gs = j->group_size;
    uint32_t ng = hs / gs;
    uint32_t d_stride = 4u * ng;
    const HVX_Vector *b0v = (const HVX_Vector *)j->base;
    const HVX_Vector *b1v = (const HVX_Vector *)(j->base + hs);

    if (gs == 32u) {
        for (uint32_t m = tid; m < block; m += nt) {
            const float *d0 = j->d + (size_t)m * d_stride;
            const float *d1 = d0 + ng;
            const HVX_Vector *xmv = (const HVX_Vector *)(j->x + (size_t)m * hs);
            HVX_Vector *omv = (HVX_Vector *)(j->out + (size_t)m * hs);
            if (m == 0u) {
                for (uint32_t g = 0u; g < ng; g++) {
                    HVX_Vector w0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(b0v[g], hvx_splat_f32(d0[g])));
                    omv[g] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(w0, xmv[g]));
                }
            } else {
                const HVX_Vector *xpv = (const HVX_Vector *)(j->x + (size_t)(m - 1u) * hs);
                for (uint32_t g = 0u; g < ng; g++) {
                    HVX_Vector w0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(b0v[g], hvx_splat_f32(d0[g])));
                    HVX_Vector w1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(b1v[g], hvx_splat_f32(d1[g])));
                    HVX_Vector p0 = Q6_Vqf32_vmpy_VsfVsf(w0, xmv[g]);
                    HVX_Vector p1 = Q6_Vqf32_vmpy_VsfVsf(w1, xpv[g]);
                    omv[g] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(p0, p1));
                }
            }
        }
        return;
    }

    uint32_t nv = hs >> 5;
    HVX_VectorPred q_lo = Q6_Q_vsetq_R(64);
    for (uint32_t m = tid; m < block; m += nt) {
        const float *d0 = j->d + (size_t)m * d_stride;
        const float *d1 = d0 + ng;
        const HVX_Vector *xmv = (const HVX_Vector *)(j->x + (size_t)m * hs);
        HVX_Vector *omv = (HVX_Vector *)(j->out + (size_t)m * hs);
        if (m == 0u) {
            for (uint32_t v = 0u; v < nv; v++) {
                uint32_t g = v << 1;
                HVX_Vector vd0 = Q6_V_vmux_QVV(q_lo, hvx_splat_f32(d0[g]), hvx_splat_f32(d0[g + 1u]));
                HVX_Vector w0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(b0v[v], vd0));
                omv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(w0, xmv[v]));
            }
        } else {
            const HVX_Vector *xpv = (const HVX_Vector *)(j->x + (size_t)(m - 1u) * hs);
            for (uint32_t v = 0u; v < nv; v++) {
                uint32_t g = v << 1;
                HVX_Vector vd0 = Q6_V_vmux_QVV(q_lo, hvx_splat_f32(d0[g]), hvx_splat_f32(d0[g + 1u]));
                HVX_Vector vd1 = Q6_V_vmux_QVV(q_lo, hvx_splat_f32(d1[g]), hvx_splat_f32(d1[g + 1u]));
                HVX_Vector w0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(b0v[v], vd0));
                HVX_Vector w1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(b1v[v], vd1));
                HVX_Vector p0 = Q6_Vqf32_vmpy_VsfVsf(w0, xmv[v]);
                HVX_Vector p1 = Q6_Vqf32_vmpy_VsfVsf(w1, xpv[v]);
                omv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(p0, p1));
            }
        }
    }
}

__attribute__((noinline))
static void dflash_conv_side1_slice(uint32_t tid) {
    const dflash_conv_job_t *j = &g_dflash_conv_job;
    uint32_t nt = g_ctx.n_threads;
    if (nt == 0u) nt = 1u;
    uint32_t block = j->block;
    uint32_t hs = j->hs;
    uint32_t gs = j->group_size;
    uint32_t ng = hs / gs;
    uint32_t d_stride = 4u * ng;
    const HVX_Vector *b0v = (const HVX_Vector *)(j->base + 2u * hs);
    const HVX_Vector *b1v = (const HVX_Vector *)(j->base + 3u * hs);

    if (gs == 32u) {
        for (uint32_t m = tid; m < block; m += nt) {
            const float *d0 = j->d + (size_t)m * d_stride + 2u * ng;
            const float *d1 = d0 + ng;
            const HVX_Vector *omv = (const HVX_Vector *)(j->x + (size_t)m * hs);
            HVX_Vector *hmv = (HVX_Vector *)(j->out + (size_t)m * hs);
            if (m == 0u) {
                for (uint32_t g = 0u; g < ng; g++) {
                    HVX_Vector w0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(b0v[g], hvx_splat_f32(d0[g])));
                    HVX_Vector p0 = Q6_Vqf32_vmpy_VsfVsf(w0, omv[g]);
                    hmv[g] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p0, hmv[g]));
                }
            } else {
                const HVX_Vector *opv = (const HVX_Vector *)(j->x + (size_t)(m - 1u) * hs);
                for (uint32_t g = 0u; g < ng; g++) {
                    HVX_Vector w0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(b0v[g], hvx_splat_f32(d0[g])));
                    HVX_Vector w1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(b1v[g], hvx_splat_f32(d1[g])));
                    HVX_Vector p0 = Q6_Vqf32_vmpy_VsfVsf(w0, omv[g]);
                    HVX_Vector p1 = Q6_Vqf32_vmpy_VsfVsf(w1, opv[g]);
                    HVX_Vector s  = Q6_Vqf32_vadd_Vqf32Vqf32(p0, p1);
                    hmv[g] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s, hmv[g]));
                }
            }
        }
        return;
    }

    uint32_t nv = hs >> 5;
    HVX_VectorPred q_lo = Q6_Q_vsetq_R(64);
    for (uint32_t m = tid; m < block; m += nt) {
        const float *d0 = j->d + (size_t)m * d_stride + 2u * ng;
        const float *d1 = d0 + ng;
        const HVX_Vector *omv = (const HVX_Vector *)(j->x + (size_t)m * hs);
        HVX_Vector *hmv = (HVX_Vector *)(j->out + (size_t)m * hs);
        if (m == 0u) {
            for (uint32_t v = 0u; v < nv; v++) {
                uint32_t g = v << 1;
                HVX_Vector vd0 = Q6_V_vmux_QVV(q_lo, hvx_splat_f32(d0[g]), hvx_splat_f32(d0[g + 1u]));
                HVX_Vector w0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(b0v[v], vd0));
                HVX_Vector p0 = Q6_Vqf32_vmpy_VsfVsf(w0, omv[v]);
                hmv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p0, hmv[v]));
            }
        } else {
            const HVX_Vector *opv = (const HVX_Vector *)(j->x + (size_t)(m - 1u) * hs);
            for (uint32_t v = 0u; v < nv; v++) {
                uint32_t g = v << 1;
                HVX_Vector vd0 = Q6_V_vmux_QVV(q_lo, hvx_splat_f32(d0[g]), hvx_splat_f32(d0[g + 1u]));
                HVX_Vector vd1 = Q6_V_vmux_QVV(q_lo, hvx_splat_f32(d1[g]), hvx_splat_f32(d1[g + 1u]));
                HVX_Vector w0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(b0v[v], vd0));
                HVX_Vector w1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(b1v[v], vd1));
                HVX_Vector p0 = Q6_Vqf32_vmpy_VsfVsf(w0, omv[v]);
                HVX_Vector p1 = Q6_Vqf32_vmpy_VsfVsf(w1, opv[v]);
                HVX_Vector s  = Q6_Vqf32_vadd_Vqf32Vqf32(p0, p1);
                hmv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s, hmv[v]));
            }
        }
    }
}

__attribute__((noinline))
static void dflash_rmsnorm_slice(uint32_t tid) {
    const dflash_norm_job_t *j = &g_dflash_norm_job;
    uint32_t nt = g_ctx.n_threads;
    if (nt == 0u) nt = 1u;
    for (uint32_t t = tid; t < j->rows; t += nt) {
        dsp_rmsnorm(j->src + (size_t)t * j->dim, j->w, j->dim, j->eps, j->dst + (size_t)t * j->dim);
    }
}

__attribute__((noinline))
static void dflash_qkv_post_slice(uint32_t tid) {
    const dflash_qkv_post_job_t *j = &g_dflash_qkv_post_job;
    uint32_t nt = g_ctx.n_threads;
    if (nt == 0u) nt = 1u;
    uint32_t hd = j->hd;
    uint32_t half = hd >> 1;
    uint32_t run_b = j->run_b;
    if (j->q_dst != NULL) {
        for (uint32_t t = tid; t < run_b; t += nt) {
            const float *cos_t = j->rope_cs + (size_t)t * hd;
            const float *sin_t = cos_t + half;
            const float *q_src_t = j->q_src + (size_t)t * j->q_src_stride;
            float *q_dst_t = j->q_dst + (size_t)t * j->q_dim;
            for (uint32_t qh = 0u; qh < j->n_heads; qh++) {
                float *qd = q_dst_t + (size_t)qh * hd;
                dsp_rmsnorm(q_src_t + (size_t)qh * hd, j->q_nw, hd, j->eps, qd);
                hvx_rope_head(qd, hd, cos_t, sin_t);
            }
        }
    }
    for (uint32_t kh_i = tid; kh_i < j->n_kv; kh_i += nt) {
        for (uint32_t t = 0u; t < run_b; t++) {
            const float *cos_t = j->rope_cs + (size_t)t * hd;
            const float *sin_t = cos_t + half;
            uint32_t slot = dflash_ring_slot(j->ctx_len + t, j->kv_cap);
            float *kp = j->k_buf + (size_t)t * j->kv_stride + (size_t)kh_i * hd;
            const float *vp = j->v_buf + (size_t)t * j->kv_stride + (size_t)kh_i * hd;
            dsp_rmsnorm(kp, j->k_nw, hd, j->eps, kp);
            hvx_rope_head(kp, hd, cos_t, sin_t);
            dflash_store_kv_row(j->kv_k, j->kv_v, kp, vp, j->kv_fmt, kh_i, slot, j->n_kv, j->kv_cap, hd);
        }
    }
}

static inline void dflash_rmsnorm_batch(
    const float *src, const float *w, float *dst,
    uint32_t rows, uint32_t dim, float eps, uint32_t parallel
) {
    if (parallel && g_ctx.n_threads > 1u && rows > 1u) {
        g_dflash_norm_job.src  = src;
        g_dflash_norm_job.w    = w;
        g_dflash_norm_job.dst  = dst;
        g_dflash_norm_job.rows = rows;
        g_dflash_norm_job.dim  = dim;
        g_dflash_norm_job.eps  = eps;
        g_dflash_work_mode = DFLASH_WORK_RMSNORM;
        g_ctx.job_kind = JOB_KIND_DFLASH_TOPK;
        dispatch_current_job();
        return;
    }
    for (uint32_t t = 0u; t < rows; t++) {
        dsp_rmsnorm(src + (size_t)t * dim, w, dim, eps, dst + (size_t)t * dim);
    }
}

__attribute__((noinline))
static void dflash_dynamic_conv_side0(
    const float *x, const float *base, const float *d,
    uint32_t block, uint32_t hs, uint32_t group_size, uint32_t opt1, float *out
) {
    if (opt1 && (group_size == 16u || group_size == 32u)
        && ((((uintptr_t)x | (uintptr_t)base | (uintptr_t)out) & 127u) == 0u)) {
        g_dflash_conv_job.x          = x;
        g_dflash_conv_job.base       = base;
        g_dflash_conv_job.d          = d;
        g_dflash_conv_job.out        = out;
        g_dflash_conv_job.block      = block;
        g_dflash_conv_job.hs         = hs;
        g_dflash_conv_job.group_size = group_size;
        g_dflash_work_mode = DFLASH_WORK_CONV_S0;
        g_ctx.job_kind = JOB_KIND_DFLASH_TOPK;
        dispatch_current_job();
        return;
    }

    uint32_t ng = hs / group_size;
    uint32_t d_stride = 4u * ng;
    const float *b0 = base;
    const float *b1 = base + hs;

    if (group_size == 32u
        && ((((uintptr_t)x | (uintptr_t)base | (uintptr_t)out) & 127u) == 0u)) {
        const HVX_Vector *b0v = (const HVX_Vector *)b0;
        const HVX_Vector *b1v = (const HVX_Vector *)b1;
        for (uint32_t m = 0u; m < block; m++) {
            const float *d0 = d + (size_t)m * d_stride;
            const float *d1 = d0 + ng;
            const HVX_Vector *xmv = (const HVX_Vector *)(x + (size_t)m * hs);
            HVX_Vector *omv = (HVX_Vector *)(out + (size_t)m * hs);
            if (m == 0u) {
                for (uint32_t g = 0u; g < ng; g++) {
                    HVX_Vector w0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(b0v[g], hvx_splat_f32(d0[g])));
                    omv[g] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(w0, xmv[g]));
                }
            } else {
                const HVX_Vector *xpv = (const HVX_Vector *)(x + (size_t)(m - 1u) * hs);
                for (uint32_t g = 0u; g < ng; g++) {
                    HVX_Vector w0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(b0v[g], hvx_splat_f32(d0[g])));
                    HVX_Vector w1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(b1v[g], hvx_splat_f32(d1[g])));
                    HVX_Vector p0 = Q6_Vqf32_vmpy_VsfVsf(w0, xmv[g]);
                    HVX_Vector p1 = Q6_Vqf32_vmpy_VsfVsf(w1, xpv[g]);
                    omv[g] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(p0, p1));
                }
            }
        }
        return;
    }

    for (uint32_t m = 0u; m < block; m++) {
        const float *d0 = d + (size_t)m * d_stride;
        const float *d1 = d0 + ng;
        const float *xm = x + (size_t)m * hs;
        float *om = out + (size_t)m * hs;
        if (m == 0u) {
            for (uint32_t g = 0u; g < ng; g++) {
                float dg0 = d0[g];
                uint32_t start = g * group_size;
                for (uint32_t i = start; i < start + group_size; i++) {
                    om[i] = (b0[i] + dg0) * xm[i];
                }
            }
        } else {
            const float *xp = x + (size_t)(m - 1u) * hs;
            for (uint32_t g = 0u; g < ng; g++) {
                float dg0 = d0[g];
                float dg1 = d1[g];
                uint32_t start = g * group_size;
                for (uint32_t i = start; i < start + group_size; i++) {
                    om[i] = (b0[i] + dg0) * xm[i] + (b1[i] + dg1) * xp[i];
                }
            }
        }
    }
}

__attribute__((noinline))
static void dflash_dynamic_conv_side1_res(
    const float *o, const float *base, const float *d,
    uint32_t block, uint32_t hs, uint32_t group_size, uint32_t opt1, float *h
) {
    if (opt1 && (group_size == 16u || group_size == 32u)
        && ((((uintptr_t)o | (uintptr_t)base | (uintptr_t)h) & 127u) == 0u)) {
        g_dflash_conv_job.x          = o;
        g_dflash_conv_job.base       = base;
        g_dflash_conv_job.d          = d;
        g_dflash_conv_job.out        = h;
        g_dflash_conv_job.block      = block;
        g_dflash_conv_job.hs         = hs;
        g_dflash_conv_job.group_size = group_size;
        g_dflash_work_mode = DFLASH_WORK_CONV_S1;
        g_ctx.job_kind = JOB_KIND_DFLASH_TOPK;
        dispatch_current_job();
        return;
    }

    uint32_t ng = hs / group_size;
    uint32_t d_stride = 4u * ng;
    const float *b0 = base + 2u * hs;
    const float *b1 = base + 3u * hs;

    if (group_size == 32u
        && ((((uintptr_t)o | (uintptr_t)base | (uintptr_t)h) & 127u) == 0u)) {
        const HVX_Vector *b0v = (const HVX_Vector *)b0;
        const HVX_Vector *b1v = (const HVX_Vector *)b1;
        for (uint32_t m = 0u; m < block; m++) {
            const float *d0 = d + (size_t)m * d_stride + 2u * ng;
            const float *d1 = d0 + ng;
            const HVX_Vector *omv = (const HVX_Vector *)(o + (size_t)m * hs);
            HVX_Vector *hmv = (HVX_Vector *)(h + (size_t)m * hs);
            if (m == 0u) {
                for (uint32_t g = 0u; g < ng; g++) {
                    HVX_Vector w0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(b0v[g], hvx_splat_f32(d0[g])));
                    HVX_Vector p0 = Q6_Vqf32_vmpy_VsfVsf(w0, omv[g]);
                    hmv[g] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p0, hmv[g]));
                }
            } else {
                const HVX_Vector *opv = (const HVX_Vector *)(o + (size_t)(m - 1u) * hs);
                for (uint32_t g = 0u; g < ng; g++) {
                    HVX_Vector w0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(b0v[g], hvx_splat_f32(d0[g])));
                    HVX_Vector w1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(b1v[g], hvx_splat_f32(d1[g])));
                    HVX_Vector p0 = Q6_Vqf32_vmpy_VsfVsf(w0, omv[g]);
                    HVX_Vector p1 = Q6_Vqf32_vmpy_VsfVsf(w1, opv[g]);
                    HVX_Vector s  = Q6_Vqf32_vadd_Vqf32Vqf32(p0, p1);
                    hmv[g] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s, hmv[g]));
                }
            }
        }
        return;
    }

    for (uint32_t m = 0u; m < block; m++) {
        const float *d0 = d + (size_t)m * d_stride + 2u * ng;
        const float *d1 = d0 + ng;
        const float *om = o + (size_t)m * hs;
        float *hm = h + (size_t)m * hs;
        if (m == 0u) {
            for (uint32_t g = 0u; g < ng; g++) {
                float dg0 = d0[g];
                uint32_t start = g * group_size;
                for (uint32_t i = start; i < start + group_size; i++) {
                    hm[i] += (b0[i] + dg0) * om[i];
                }
            }
        } else {
            const float *op = o + (size_t)(m - 1u) * hs;
            for (uint32_t g = 0u; g < ng; g++) {
                float dg0 = d0[g];
                float dg1 = d1[g];
                uint32_t start = g * group_size;
                for (uint32_t i = start; i < start + group_size; i++) {
                    hm[i] += (b0[i] + dg0) * om[i] + (b1[i] + dg1) * op[i];
                }
            }
        }
    }
}

__attribute__((noinline))
static void dflash_run_attn(
    const float *q_buf, const void *kv_k, const void *kv_v,
    float *attn_out, float *scores, float attn_scale,
    uint32_t n_heads, uint32_t n_kv, uint32_t hd,
    uint32_t kv_cap, uint32_t kv_window, uint32_t kv_fmt,
    uint32_t ctx_len, uint32_t run_b, uint32_t block_causal,
    uint32_t allow_hmx, uint32_t *hmx_ran, uint32_t *hmx_fb
) {
    uint32_t q_dim = n_heads * hd;
    uint32_t kv_dim = n_kv * hd;

    if (allow_hmx && kv_fmt == KV_FMT_Q8
        && hmx_attn_can_handle_ex(KV_FMT_Q8, run_b, hd, n_heads, n_kv, 1u)) {
        uint64_t attn_sub[4] = { 0u, 0u, 0u, 0u };
        uint32_t mode = HMX_ATTN_FLAG_SLIDING | HMX_ATTN_FLAG_SMALL_B
            | (block_causal ? 0u : HMX_ATTN_FLAG_BIDIR);
        if (hmx_attn_q8_gqa(
                q_buf, kv_k, kv_v, attn_out, attn_scale,
                n_heads, n_kv, hd, kv_cap, mode, run_b, ctx_len, kv_window, attn_sub)) {
            (*hmx_ran)++;
            g_dflash_prof.path_mask |= DFLASH_PATH_ATTN_HMX;
            return;
        }
        if (!hmx_is_ready()) {
            hmx_release_op_lock();
            (*hmx_fb)++;
        }
    }
    g_dflash_prof.path_mask |= DFLASH_PATH_ATTN_HVX;

    if (block_causal) {
        g_ctx.job_kind = JOB_KIND_ATTN_B;
        g_ctx.attn_job.q_buf            = q_buf;
        g_ctx.attn_job.kv_k_base        = (const float *)kv_k;
        g_ctx.attn_job.kv_v_base        = (const float *)kv_v;
        g_ctx.attn_job.gate_buf         = NULL;
        g_ctx.attn_job.head_gate_buf    = NULL;
        g_ctx.attn_job.head_gate_stride = 0u;
        g_ctx.attn_job.attn_out         = attn_out;
        g_ctx.attn_job.scores_base      = scores;
        g_ctx.attn_job.attn_scale       = attn_scale;
        g_ctx.attn_job.n_heads          = n_heads;
        g_ctx.attn_job.n_kv             = n_kv;
        g_ctx.attn_job.hd               = hd;
        g_ctx.attn_job.kv_stride        = kv_dim;
        g_ctx.attn_job.kv_capacity      = kv_cap;
        g_ctx.attn_job.is_sliding       = 1u;
        g_ctx.attn_job.batch            = run_b;
        g_ctx.attn_job.pos0             = ctx_len;
        g_ctx.attn_job.sliding_window   = kv_window;
        g_ctx.attn_job.kv_fmt           = kv_fmt;
        dispatch_current_job();
        return;
    }

    uint32_t p_end = ctx_len + run_b;
    for (uint32_t t = 0u; t < run_b; t++) {
        uint32_t pq = ctx_len + t;
        uint32_t st = (pq + 1u > kv_window) ? (pq + 1u - kv_window) : 0u;
        if (st > ctx_len) st = ctx_len;
        uint32_t seq_len = p_end - st;

        g_ctx.job_kind = JOB_KIND_ATTN;
        g_ctx.attn_job.q_buf            = q_buf + (size_t)t * q_dim;
        g_ctx.attn_job.kv_k_base        = (const float *)kv_k;
        g_ctx.attn_job.kv_v_base        = (const float *)kv_v;
        g_ctx.attn_job.gate_buf         = NULL;
        g_ctx.attn_job.head_gate_buf    = NULL;
        g_ctx.attn_job.head_gate_stride = 0u;
        g_ctx.attn_job.attn_out         = attn_out + (size_t)t * q_dim;
        g_ctx.attn_job.scores_base      = scores;
        g_ctx.attn_job.attn_scale       = attn_scale;
        g_ctx.attn_job.n_heads          = n_heads;
        g_ctx.attn_job.n_kv             = n_kv;
        g_ctx.attn_job.hd               = hd;
        g_ctx.attn_job.kv_stride        = kv_dim;
        g_ctx.attn_job.kv_capacity      = kv_cap;
        g_ctx.attn_job.is_sliding       = 1u;
        g_ctx.attn_job.start_pos        = st;
        g_ctx.attn_job.seq_len          = seq_len;
        g_ctx.attn_job.kv_fmt           = kv_fmt;
        dispatch_current_job();
    }
}

__attribute__((noinline))
static void dflash_run_mlp(
    const float *mlp_in,
    const uint8_t *gate_qs, const uint16_t *gate_sc,
    const uint8_t *up_qs,   const uint16_t *up_sc,
    const uint8_t *down_qs, const uint16_t *down_sc,
    uint32_t hs, uint32_t inter, uint32_t run_b,
    float *mlp_gate, float *mlp_up, float *mlp_down,
    uint32_t allow_hmx, uint32_t hmx_min_b, uint32_t use_hmx_udma,
    uint32_t *hmx_ran, uint32_t *hmx_fb
) {
    uint32_t prof = g_dflash_prof.enabled;
    if (allow_hmx && run_b >= hmx_min_b
        && hmx_can_handle(inter, hs, run_b) && hmx_can_handle(hs, inter, run_b)) {
        uint64_t *p_gu  = prof ? &g_dflash_prof.mlp_gu_ticks : NULL;
        uint64_t *p_act = prof ? &g_dflash_prof.act_pack_ticks : NULL;
        uint64_t *p_dn  = prof ? &g_dflash_prof.mlp_down_ticks : NULL;
        uint32_t udma_active = (use_hmx_udma && hmx_udma_hw_ready()
            && (hs <= HMX_UDMA_FUSED_MAX_HS || inter <= HMX_UDMA_GEMM_MAX_COLS)) ? 1u : 0u;
        int ok = use_hmx_udma
            ? dispatch_q4_hmx_fused_swiglu_mlp_b_udma(
                mlp_in, gate_qs, gate_sc, 1u, up_qs, up_sc, 1u, down_qs, down_sc, 1u,
                hs, inter, run_b, mlp_down, p_gu, p_act, p_dn)
            : dispatch_q4_hmx_fused_swiglu_mlp_b(
                mlp_in, gate_qs, gate_sc, 1u, up_qs, up_sc, 1u, down_qs, down_sc, 1u,
                hs, inter, run_b, mlp_down, p_gu, p_act, p_dn);
        if (ok) {
            (*hmx_ran)++;
            g_dflash_prof.path_mask |= DFLASH_PATH_MLP_HMX;
            if (udma_active) g_dflash_prof.path_mask |= DFLASH_PATH_HMX_UDMA;
            return;
        }
        if (!hmx_is_ready()) {
            hmx_release_op_lock();
            (*hmx_fb)++;
        }
    }

    g_dflash_prof.path_mask |= DFLASH_PATH_MLP_HVX;
    uint64_t t0 = prof ? read_utimer() : 0u;
    dispatch_q4_stripe_quant_xb(mlp_in, run_b, hs);
    uint64_t t1 = prof ? read_utimer() : 0u;
    if (prof) g_dflash_prof.act_pack_ticks += t1 - t0;
    if (run_b >= 2u && run_b <= 4u && (inter & 511u) == 0u) {
        dispatch_q4_stripe_glu_b(
            gate_qs, gate_sc, up_qs, up_sc,
            inter, hs, run_b, 1u, MAT_DTYPE_Q4_G32, 0u, 1u, 0u
        );
        uint64_t t2 = prof ? read_utimer() : 0u;
        dispatch_q4_stripe_gemm_b(down_qs, down_sc, hs, inter, run_b, mlp_down);
        if (prof) {
            uint64_t t3 = read_utimer();
            g_dflash_prof.mlp_gu_ticks += t2 - t1;
            g_dflash_prof.mlp_down_ticks += t3 - t2;
        }
        return;
    }

    dispatch_q4_stripe_gemm_b(gate_qs, gate_sc, inter, hs, run_b, mlp_gate);
    dispatch_q4_stripe_gemm_b(up_qs,   up_sc,   inter, hs, run_b, mlp_up);
    uint64_t t2 = prof ? read_utimer() : 0u;
    qwen35_swiglu_f32_b_inplace(mlp_gate, mlp_up, run_b, inter);
    dispatch_q4_stripe_quant_xb(mlp_gate, run_b, inter);
    uint64_t t3 = prof ? read_utimer() : 0u;
    dispatch_q4_stripe_gemm_b(down_qs, down_sc, hs, inter, run_b, mlp_down);
    if (prof) {
        uint64_t t4 = read_utimer();
        g_dflash_prof.mlp_gu_ticks += t2 - t1;
        g_dflash_prof.act_pack_ticks += t3 - t2;
        g_dflash_prof.mlp_down_ticks += t4 - t3;
    }
}

static inline void dflash_topk_insert_one(
    dflash_topk_row_t *dst,
    uint32_t top_k,
    uint32_t key,
    uint32_t vid,
    float v
) {
    uint32_t *ids  = dst->top_ids;
    uint32_t *keys = dst->top_keys;
    float    *vals = dst->top_vals;
    uint32_t  tlen = dst->top_len;
    if (tlen == top_k) {
        uint32_t lk = keys[top_k - 1u];
        uint32_t li = ids[top_k - 1u];
        if (key < lk || (key == lk && vid >= li)) return;
    }
    uint32_t pos = tlen;
    if (pos == top_k) pos = top_k - 1u;
    else tlen++;
    while (pos > 0u) {
        uint32_t pk = keys[pos - 1u];
        uint32_t pi = ids[pos - 1u];
        if (key > pk || (key == pk && vid < pi)) {
            keys[pos] = pk;
            ids[pos]  = pi;
            vals[pos] = vals[pos - 1u];
            pos--;
        } else {
            break;
        }
    }
    keys[pos] = key;
    ids[pos]  = vid;
    vals[pos] = v;
    dst->top_len = tlen;
}

__attribute__((noinline))
static double dflash_row_exp_sum_unmasked(const float *row, uint32_t vn, float new_max) {
    const HVX_Vector v_max      = hvx_splat_f32(new_max);
    const HVX_Vector v_zero     = Q6_V_vzero();
    const HVX_Vector v_abs_mask = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector v_inf_p1   = Q6_V_vsplat_R(0x7f800001);
    HVX_Vector v_acc = v_zero;
    uint32_t j = 0u;
    uint32_t row_al = ((((uintptr_t)row) & 127u) == 0u);
    if (row_al) {
        for (; j + 32u <= vn; j += 32u) {
            HVX_Vector rv = *(const HVX_Vector *)(row + j);
            HVX_Vector v_abs = Q6_V_vand_VV(rv, v_abs_mask);
            HVX_VectorPred q_ok = Q6_Q_vcmp_gt_VwVw(v_inf_p1, v_abs);
            HVX_Vector rv_clean = Q6_V_vmux_QVV(q_ok, rv, v_max);
            HVX_Vector diff = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(rv_clean, v_max));
            HVX_Vector e = Q6_V_vmux_QVV(q_ok, hvx_expf_fast_qf32(diff), v_zero);
            v_acc = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc, e);
        }
    } else {
        for (; j + 32u <= vn; j += 32u) {
            HVX_Vector rv = hvx_load_unaligned(row + j);
            HVX_Vector v_abs = Q6_V_vand_VV(rv, v_abs_mask);
            HVX_VectorPred q_ok = Q6_Q_vcmp_gt_VwVw(v_inf_p1, v_abs);
            HVX_Vector rv_clean = Q6_V_vmux_QVV(q_ok, rv, v_max);
            HVX_Vector diff = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(rv_clean, v_max));
            HVX_Vector e = Q6_V_vmux_QVV(q_ok, hvx_expf_fast_qf32(diff), v_zero);
            v_acc = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc, e);
        }
    }
    double chunk_sum = (double)hvx_reduce_qf32_scalar(v_acc);
    for (; j < vn; j++) {
        float v = row[j];
        uint32_t u;
        __builtin_memcpy(&u, &v, sizeof(u));
        if (!aegon_f32_bits_is_nan(u)) {
            chunk_sum += (double)dsp_expf(v - new_max);
        }
    }
    return chunk_sum;
}

__attribute__((noinline))
static void dflash_scan_row_range(
    dflash_topk_row_t *dst,
    const float *row,
    uint32_t v0,
    uint32_t j0,
    uint32_t j1,
    uint32_t top_k,
    const uint8_t *d2t_mask
) {
    uint32_t *ids  = dst->top_ids;
    uint32_t *keys = dst->top_keys;
    float    *vals = dst->top_vals;
    uint32_t  tlen = dst->top_len;
    uint32_t  last_key = (tlen == top_k) ? keys[top_k - 1u] : 0u;
    uint32_t  last_id  = (tlen == top_k) ? ids[top_k - 1u]  : 0xffffffffu;

    float chunk_max = -1e30f;
    uint32_t chunk_any = 0u;

    for (uint32_t j = j0; j < j1; j++) {
        uint32_t vid = v0 + j;
        if (d2t_mask && ((d2t_mask[vid >> 3] >> (vid & 7u)) & 1u) == 0u) continue;
        float v = row[j];
        uint32_t u;
        __builtin_memcpy(&u, &v, sizeof(u));
        if (aegon_f32_bits_is_nan(u)) continue;
        if (!chunk_any || v > chunk_max) {
            chunk_max = v;
            chunk_any = 1u;
        }
        uint32_t key = aegon_f32_bits_order_key(u);
        if (tlen < top_k || key > last_key || (key == last_key && vid < last_id)) {
            uint32_t pos = tlen;
            if (pos == top_k) pos = top_k - 1u;
            else tlen++;
            while (pos > 0u) {
                uint32_t pk = keys[pos - 1u];
                uint32_t pi = ids[pos - 1u];
                if (key > pk || (key == pk && vid < pi)) {
                    keys[pos] = pk;
                    ids[pos]  = pi;
                    vals[pos] = vals[pos - 1u];
                    pos--;
                } else {
                    break;
                }
            }
            keys[pos] = key;
            ids[pos]  = vid;
            vals[pos] = v;
            if (tlen == top_k) {
                last_key = keys[top_k - 1u];
                last_id  = ids[top_k - 1u];
            }
        }
    }
    dst->top_len = tlen;

    if (!chunk_any) return;
    float new_max = chunk_max;
    if (!dst->has_any) {
        dst->run_max = new_max;
        dst->run_sum = 0.0;
        dst->has_any = 1u;
    } else if (chunk_max > dst->run_max) {
        dst->run_sum *= (double)dsp_expf(dst->run_max - chunk_max);
        dst->run_max = chunk_max;
    } else {
        new_max = dst->run_max;
    }

    double chunk_sum = 0.0;
    if (!d2t_mask) {
        chunk_sum = dflash_row_exp_sum_unmasked(row + j0, j1 - j0, new_max);
    } else {
        for (uint32_t j = j0; j < j1; j++) {
            uint32_t vid = v0 + j;
            if (((d2t_mask[vid >> 3] >> (vid & 7u)) & 1u) == 0u) continue;
            float v = row[j];
            uint32_t u;
            __builtin_memcpy(&u, &v, sizeof(u));
            if (!aegon_f32_bits_is_nan(u)) {
                chunk_sum += (double)dsp_expf(v - new_max);
            }
        }
    }
    dst->run_sum += chunk_sum;
}

__attribute__((noinline))
static void run_dflash_topk_slice(uint32_t tid) {
    uint32_t mode = g_dflash_work_mode;
    if (mode == DFLASH_WORK_CONV_S0) {
        dflash_conv_side0_slice(tid);
        return;
    }
    if (mode == DFLASH_WORK_CONV_S1) {
        dflash_conv_side1_slice(tid);
        return;
    }
    if (mode == DFLASH_WORK_RMSNORM) {
        dflash_rmsnorm_slice(tid);
        return;
    }
    if (mode == DFLASH_WORK_QKV_POST) {
        dflash_qkv_post_slice(tid);
        return;
    }
    const dflash_topk_job_t *j = &g_dflash_topk_job;
    uint32_t nt = g_ctx.n_threads;
    if (nt == 0u) nt = 1u;
    if (!j->shard_vocab) {
        for (uint32_t d = tid; d < j->k_keep; d += nt) {
            const float *row = j->logits_tile + (size_t)d * j->vn;
            dflash_scan_row_range(&j->st->rows[d], row, j->v0, 0u, j->vn, j->top_k, j->d2t_mask);
        }
        return;
    }
    uint32_t chunks32 = (j->vn + 31u) >> 5;
    uint32_t per = (chunks32 + nt - 1u) / nt;
    uint32_t j0 = (tid * per) << 5;
    uint32_t j1 = j0 + (per << 5);
    if (j0 > j->vn) j0 = j->vn;
    if (j1 > j->vn) j1 = j->vn;
    for (uint32_t d = 0u; d < j->k_keep; d++) {
        dflash_topk_row_t *p = &j->st->parts[tid][d];
        p->top_len = 0u;
        p->run_max = -1e30f;
        p->has_any = 0u;
        p->run_sum = 0.0;
        if (j0 < j1) {
            const float *row = j->logits_tile + (size_t)d * j->vn;
            dflash_scan_row_range(p, row, j->v0, j0, j1, j->top_k, j->d2t_mask);
        }
    }
}

__attribute__((noinline))
static void dflash_head_topk_fold(
    dflash_topk_state_t *st,
    const float *logits_tile,
    uint32_t k_keep,
    uint32_t v0,
    uint32_t vn,
    uint32_t top_k,
    const uint8_t *d2t_mask
) {
    uint32_t nt = g_ctx.n_threads;
    uint32_t shard_vocab = (nt > 1u && k_keep < nt && vn >= 256u) ? 1u : 0u;
    g_dflash_topk_job.st          = st;
    g_dflash_topk_job.logits_tile = logits_tile;
    g_dflash_topk_job.d2t_mask    = d2t_mask;
    g_dflash_topk_job.k_keep      = k_keep;
    g_dflash_topk_job.v0          = v0;
    g_dflash_topk_job.vn          = vn;
    g_dflash_topk_job.top_k       = top_k;
    g_dflash_topk_job.shard_vocab = shard_vocab;
    g_dflash_work_mode = DFLASH_WORK_TOPK;
    g_ctx.job_kind = JOB_KIND_DFLASH_TOPK;
    dispatch_current_job();

    if (!shard_vocab) return;
    for (uint32_t d = 0u; d < k_keep; d++) {
        dflash_topk_row_t *dst = &st->rows[d];
        for (uint32_t tid = 0u; tid < nt; tid++) {
            const dflash_topk_row_t *p = &st->parts[tid][d];
            for (uint32_t c = 0u; c < p->top_len; c++) {
                dflash_topk_insert_one(dst, top_k, p->top_keys[c], p->top_ids[c], p->top_vals[c]);
            }
            if (!p->has_any) continue;
            if (!dst->has_any) {
                dst->run_max = p->run_max;
                dst->run_sum = p->run_sum;
                dst->has_any = 1u;
            } else if (p->run_max > dst->run_max) {
                dst->run_sum = dst->run_sum * (double)dsp_expf(dst->run_max - p->run_max) + p->run_sum;
                dst->run_max = p->run_max;
            } else {
                dst->run_sum += p->run_sum * (double)dsp_expf(p->run_max - dst->run_max);
            }
        }
    }
}

__attribute__((noinline))
static void dflash_head_and_proj(
    const dflash_desc_t *D,
    const uint8_t *slab,
    const float *draft_h,
    uint32_t k_keep,
    float *logits_tile,
    dflash_topk_state_t *st,
    dflash_out_t *out,
    uint32_t allow_hmx,
    uint32_t hmx_min_b,
    uint32_t *hmx_ran,
    uint32_t *hmx_fb
) {
    uint32_t hs = D->hidden_size;
    uint32_t vocab = D->vocab_size;
    uint32_t has_sel = (D->flags & DFLASH_FLAG_HAS_SELECTOR) ? 1u : 0u;
    uint32_t use_draft_head = (D->flags & DFLASH_FLAG_USE_DRAFT_HEAD) ? 1u : 0u;
    uint32_t top_k = has_sel ? D->sel_top_k : 1u;
    if (top_k > vocab) top_k = vocab;
    if (top_k > DFLASH_SEL_TOP_K) top_k = DFLASH_SEL_TOP_K;

    const uint8_t  *head_qs;
    const uint16_t *head_sc;
    uint32_t head_striped;
    if (use_draft_head) {
        head_qs = slab + D->draft_head_qs_off;
        head_sc = (const uint16_t *)(slab + D->draft_head_sc_off);
        head_striped = 1u;
    } else {
        head_qs = (const uint8_t *)(uintptr_t)D->lm_head_va;
        head_sc = (const uint16_t *)(head_qs + D->lm_head_sc_off);
        head_striped = (D->lm_head_layout == DFLASH_LM_HEAD_STRIPED) ? 1u : 0u;
    }
    const uint8_t *d2t_mask = (D->d2t_mask_off != 0u) ? (slab + D->d2t_mask_off) : NULL;

    for (uint32_t d = 0u; d < k_keep; d++) {
        st->rows[d].top_len = 0u;
        st->rows[d].run_max = -1e30f;
        st->rows[d].has_any = 0u;
        st->rows[d].run_sum = 0.0;
    }

    size_t q_row_stride = (size_t)(hs >> 1);
    size_t sc_row_stride = (size_t)(hs >> 5);

    uint32_t prof = g_dflash_prof.enabled;
    uint32_t opt1 = (D->flags & DFLASH_FLAG_OPT1) ? 1u : 0u;
    uint32_t opt3 = (D->flags & DFLASH_FLAG_OPT3) ? 1u : 0u;
    uint32_t head_hmx_min_b = (opt1 && hmx_min_b < 9u) ? 9u : hmx_min_b;
    uint32_t v_chunk = (opt1 && k_keep <= 8u) ? DFLASH_HEAD_V_CHUNK_OPT1 : DFLASH_HEAD_V_CHUNK;
    uint32_t use_hmx = (allow_hmx && k_keep >= head_hmx_min_b && hmx_can_handle(32u, hs, k_keep)) ? 1u : 0u;
    uint32_t hvx_quantized = 0u;
    uint64_t tq0 = prof ? read_utimer() : 0u;
    if (use_hmx) {
        hmx_prepare_act_f32(draft_h, k_keep, hs);
    } else {
        if (head_striped) dispatch_q4_stripe_quant_xb(draft_h, k_keep, hs);
        else dispatch_quant_xb(draft_h, k_keep, hs);
        hvx_quantized = 1u;
    }
    if (prof) g_dflash_prof.act_pack_ticks += read_utimer() - tq0;

    for (uint32_t v0 = 0u; v0 < vocab; v0 += v_chunk) {
        uint32_t vn = vocab - v0;
        if (vn > v_chunk) vn = v_chunk;

        uint32_t v_hmx = use_hmx ? (vn & ~31u) : 0u;
        if (v_hmx > 0u) {
            const uint8_t  *qs_c = head_qs + (size_t)v0 * q_row_stride;
            const uint16_t *sc_c = head_sc + (size_t)v0 * sc_row_stride;
            uint32_t udma_active = (opt3 && hmx_udma_hw_ready() && hs <= HMX_UDMA_GEMM_MAX_COLS) ? 1u : 0u;
            int ok_h = opt3
                ? dispatch_q4_hmx_gemm_b_udma(qs_c, sc_c, v_hmx, hs, k_keep, logits_tile, head_striped)
                : dispatch_q4_hmx_gemm_b(qs_c, sc_c, v_hmx, hs, k_keep, logits_tile, head_striped);
            if (ok_h) {
                (*hmx_ran)++;
                g_dflash_prof.path_mask |= DFLASH_PATH_HEAD_HMX;
                if (udma_active) g_dflash_prof.path_mask |= DFLASH_PATH_HMX_UDMA;
                uint64_t tf0 = prof ? read_utimer() : 0u;
                dflash_head_topk_fold(st, logits_tile, k_keep, v0, v_hmx, top_k, d2t_mask);
                if (prof) g_dflash_prof.head_topk_ticks += read_utimer() - tf0;
                if (v_hmx < vn) {
                    uint32_t v_rem = vn - v_hmx;
                    if (!hvx_quantized) {
                        uint64_t tqr = prof ? read_utimer() : 0u;
                        if (head_striped) dispatch_q4_stripe_quant_xb(draft_h, k_keep, hs);
                        else dispatch_quant_xb(draft_h, k_keep, hs);
                        if (prof) g_dflash_prof.act_pack_ticks += read_utimer() - tqr;
                        hvx_quantized = 1u;
                    }
                    g_dflash_prof.path_mask |= DFLASH_PATH_HEAD_HVX;
                    const uint8_t  *qs_r = head_qs + (size_t)(v0 + v_hmx) * q_row_stride;
                    const uint16_t *sc_r = head_sc + (size_t)(v0 + v_hmx) * sc_row_stride;
                    if (head_striped) dispatch_q4_stripe_gemm_b(qs_r, sc_r, v_rem, hs, k_keep, logits_tile);
                    else dispatch_q4_gemm_b(qs_r, sc_r, v_rem, hs, k_keep, logits_tile);
                    uint64_t tf1 = prof ? read_utimer() : 0u;
                    dflash_head_topk_fold(st, logits_tile, k_keep, v0 + v_hmx, v_rem, top_k, d2t_mask);
                    if (prof) g_dflash_prof.head_topk_ticks += read_utimer() - tf1;
                }
                continue;
            }
            if (!hmx_is_ready()) {
                hmx_release_op_lock();
                (*hmx_fb)++;
            }
            use_hmx = 0u;
            if (!hvx_quantized) {
                uint64_t tqf = prof ? read_utimer() : 0u;
                if (head_striped) dispatch_q4_stripe_quant_xb(draft_h, k_keep, hs);
                else dispatch_quant_xb(draft_h, k_keep, hs);
                if (prof) g_dflash_prof.act_pack_ticks += read_utimer() - tqf;
                hvx_quantized = 1u;
            }
        }

        const uint8_t  *qs_c = head_qs + (size_t)v0 * q_row_stride;
        const uint16_t *sc_c = head_sc + (size_t)v0 * sc_row_stride;
        if (!hvx_quantized) {
            uint64_t tqh = prof ? read_utimer() : 0u;
            if (head_striped) dispatch_q4_stripe_quant_xb(draft_h, k_keep, hs);
            else dispatch_quant_xb(draft_h, k_keep, hs);
            if (prof) g_dflash_prof.act_pack_ticks += read_utimer() - tqh;
            hvx_quantized = 1u;
        }
        g_dflash_prof.path_mask |= DFLASH_PATH_HEAD_HVX;
        if (head_striped) dispatch_q4_stripe_gemm_b(qs_c, sc_c, vn, hs, k_keep, logits_tile);
        else dispatch_q4_gemm_b(qs_c, sc_c, vn, hs, k_keep, logits_tile);
        uint64_t tf2 = prof ? read_utimer() : 0u;
        dflash_head_topk_fold(st, logits_tile, k_keep, v0, vn, top_k, d2t_mask);
        if (prof) g_dflash_prof.head_topk_ticks += read_utimer() - tf2;
    }

    uint64_t tfin0 = prof ? read_utimer() : 0u;
    for (uint32_t d = 0u; d < k_keep; d++) {
        const dflash_topk_row_t *r = &st->rows[d];
        uint32_t tlen = r->top_len;
        for (uint32_t c = 0u; c < tlen; c++) {
            out->top_ids[d * DFLASH_SEL_TOP_K + c] = r->top_ids[c];
            out->top_logits[d * DFLASH_SEL_TOP_K + c] = r->top_vals[c];
        }
        float max_v = r->run_max;
        double sum_all = r->run_sum;
        if (has_sel) {
            double sum_top = 0.0;
            for (uint32_t c = 0u; c < tlen; c++) {
                sum_top += (double)dsp_expf(r->top_vals[c] - max_v);
            }
            float mass = 0.0f;
            if (sum_all > 0.0 && sum_top > 0.0) {
                if (sum_top > sum_all) sum_top = sum_all;
                mass = dsp_logf((float)sum_top) - dsp_logf((float)sum_all);
                if (mass > 0.0f) mass = 0.0f;
            }
            out->top_mass[d] = mass;
        } else {
            float logp = (sum_all > 0.0) ? (-dsp_logf((float)sum_all)) : -1e30f;
            if (logp > 0.0f) logp = 0.0f;
            out->top_mass[d] = logp;
        }
    }

    if (has_sel) {
        uint32_t rank = D->sel_rank;
        const uint8_t  *hp_qs = slab + D->sel_hp_qs_off;
        const uint16_t *hp_sc = (const uint16_t *)(slab + D->sel_hp_sc_off);
        uint32_t hmx_act_ready = (use_hmx && g_hmx_act.packed_valid && g_hmx_act.x_all == draft_h
            && g_hmx_act.batch == k_keep && g_hmx_act.cols == hs) ? 1u : 0u;
        dflash_mat_q4(
            hp_qs, hp_sc, 1u, draft_h, rank, hs, k_keep, out->hp,
            allow_hmx, head_hmx_min_b, hmx_act_ready, opt3,
            DFLASH_PATH_HEAD_HMX, DFLASH_PATH_HEAD_HVX,
            hmx_ran, hmx_fb
        );
    }
    if (prof) g_dflash_prof.head_topk_ticks += read_utimer() - tfin0;
}

__attribute__((noinline))
static int dflash_ingest_body(
    const dflash_desc_t *D,
    const float *aux_f32,
    const float *rope_cs,
    dflash_out_t *out,
    uint64_t *out_fc_ticks,
    uint64_t *out_kv_ticks
) {
    uint32_t hs      = D->hidden_size;
    uint32_t aux_dim = D->num_tap_layers * hs;
    uint32_t n_lay   = D->num_layers;
    uint32_t n_kv    = D->num_kv_heads;
    uint32_t hd      = D->head_dim;
    uint32_t half    = hd >> 1;
    uint32_t kv_dim  = n_kv * hd;
    uint32_t n_tok   = D->n_tokens;
    uint32_t kv_cap  = D->kv_slot_cap;
    uint32_t kv_fmt  = (D->flags & DFLASH_FLAG_KV_Q8) ? KV_FMT_Q8 : KV_FMT_F16;
    uint32_t allow_hmx = (D->flags & DFLASH_FLAG_ALLOW_HMX) ? 1u : 0u;
    uint32_t hmx_min_b = D->hmx_min_b ? D->hmx_min_b : DFLASH_HMX_MIN_B;
    uint32_t opt2      = (D->flags & DFLASH_FLAG_OPT2) ? 1u : 0u;
    float    eps     = D->rms_norm_eps;

    const uint8_t  *slab    = (const uint8_t *)(uintptr_t)D->weight_slab_va;
    uint8_t        *kv_base = (uint8_t *)(uintptr_t)D->kv_buf_va;
    const uint8_t  *fc_qs   = slab + D->fc_qs_off;
    const uint16_t *fc_sc   = (const uint16_t *)(slab + D->fc_sc_off);
    const float    *h_norm  = (const float *)(slab + D->hidden_norm_off);

    size_t off = 0u;
    float *ctx_buf = (float *)(g_prefill_l2 + off); off += dflash_align128((size_t)n_tok * hs * 4u);
    size_t kv_off  = off;
    float *k_buf   = (float *)(g_prefill_l2 + off); off += dflash_align128((size_t)n_tok * kv_dim * 4u);
    float *v_buf   = (float *)(g_prefill_l2 + off); off += dflash_align128((size_t)n_tok * kv_dim * 4u);
    float *kv2_buf = (float *)(g_prefill_l2 + kv_off);
    size_t kv2_end = kv_off + dflash_align128((size_t)n_tok * (2u * kv_dim) * 4u);
    if (kv2_end > off) off = kv2_end;
    if (off > sizeof(g_prefill_l2)) return -3;

    uint32_t hmx_ran = 0u, hmx_fb = 0u;
    uint64_t t_fc0 = read_utimer();

    dflash_mat_q4(
        fc_qs, fc_sc, 1u, aux_f32, hs, aux_dim, n_tok, ctx_buf,
        allow_hmx, hmx_min_b, 0u, 0u,
        DFLASH_PATH_PROJ_HMX, DFLASH_PATH_PROJ_HVX,
        &hmx_ran, &hmx_fb
    );
    dflash_rmsnorm_batch(ctx_buf, h_norm, ctx_buf, n_tok, hs, eps, opt2);

    uint64_t t_kv0 = read_utimer();
    *out_fc_ticks = t_kv0 - t_fc0;

    size_t q_row_stride  = (size_t)(hs >> 1);
    size_t sc_row_stride = (size_t)(hs >> 4);
    uint32_t use_hmx_kv = (allow_hmx && n_tok >= hmx_min_b && hmx_can_handle(kv_dim, hs, n_tok)) ? 1u : 0u;
    uint32_t hvx_quantized = 0u;
    if (use_hmx_kv) {
        hmx_prepare_act_f32(ctx_buf, n_tok, hs);
    } else {
        dispatch_q4_stripe_quant_xb(ctx_buf, n_tok, hs);
        hvx_quantized = 1u;
    }

    for (uint32_t l = 0u; l < n_lay; l++) {
        const dflash_layer_off_t *L = &D->layers[l];
        const uint8_t  *k_qs = slab + L->k_qs_off;
        const uint16_t *k_sc = (const uint16_t *)(slab + L->k_sc_off);
        const uint8_t  *v_qs = slab + L->v_qs_off;
        const uint16_t *v_sc = (const uint16_t *)(slab + L->v_sc_off);

        uint32_t kv_contig = (opt2
            && L->v_qs_off == L->k_qs_off + (uint32_t)((size_t)kv_dim * q_row_stride)
            && L->v_sc_off == L->k_sc_off + (uint32_t)((size_t)kv_dim * sc_row_stride)) ? 1u : 0u;
        if (kv_contig) {
            uint32_t got_kv = 0u;
            if (use_hmx_kv) {
                if (dispatch_q4_hmx_gemm_b(k_qs, k_sc, 2u * kv_dim, hs, n_tok, kv2_buf, 1u)) {
                    hmx_ran++;
                    got_kv = 1u;
                } else {
                    if (!hmx_is_ready()) { hmx_release_op_lock(); hmx_fb++; }
                    use_hmx_kv = 0u;
                }
            }
            if (!got_kv) {
                if (!hvx_quantized) {
                    dispatch_q4_stripe_quant_xb(ctx_buf, n_tok, hs);
                    hvx_quantized = 1u;
                }
                dispatch_q4_stripe_gemm_b(k_qs, k_sc, 2u * kv_dim, hs, n_tok, kv2_buf);
            }
        } else {
            uint32_t got_k = 0u, got_v = 0u;
            if (use_hmx_kv) {
                if (dispatch_q4_hmx_gemm_b(k_qs, k_sc, kv_dim, hs, n_tok, k_buf, 1u)) {
                    hmx_ran++;
                    got_k = 1u;
                    if (dispatch_q4_hmx_gemm_b(v_qs, v_sc, kv_dim, hs, n_tok, v_buf, 1u)) {
                        hmx_ran++;
                        got_v = 1u;
                    }
                }
                if (!got_v) {
                    if (!hmx_is_ready()) { hmx_release_op_lock(); hmx_fb++; }
                    use_hmx_kv = 0u;
                }
            }
            if (!got_k || !got_v) {
                if (!hvx_quantized) {
                    dispatch_q4_stripe_quant_xb(ctx_buf, n_tok, hs);
                    hvx_quantized = 1u;
                }
                if (!got_k) dispatch_q4_stripe_gemm_b(k_qs, k_sc, kv_dim, hs, n_tok, k_buf);
                if (!got_v) dispatch_q4_stripe_gemm_b(v_qs, v_sc, kv_dim, hs, n_tok, v_buf);
            }
        }

        const float *k_nw = (const float *)(slab + L->k_norm_off);
        uint8_t *kv_k = kv_base + (size_t)l * D->kv_layer_stride;
        uint8_t *kv_v = kv_k + D->kv_v_off;

        if (opt2 && g_ctx.n_threads > 1u && n_kv > 1u) {
            g_dflash_qkv_post_job.q_src        = NULL;
            g_dflash_qkv_post_job.q_dst        = NULL;
            g_dflash_qkv_post_job.k_buf        = kv_contig ? kv2_buf : k_buf;
            g_dflash_qkv_post_job.v_buf        = kv_contig ? (kv2_buf + kv_dim) : v_buf;
            g_dflash_qkv_post_job.q_nw         = NULL;
            g_dflash_qkv_post_job.k_nw         = k_nw;
            g_dflash_qkv_post_job.rope_cs      = rope_cs;
            g_dflash_qkv_post_job.kv_k         = kv_k;
            g_dflash_qkv_post_job.kv_v         = kv_v;
            g_dflash_qkv_post_job.run_b        = n_tok;
            g_dflash_qkv_post_job.q_dim        = 0u;
            g_dflash_qkv_post_job.q_src_stride = 0u;
            g_dflash_qkv_post_job.kv_stride    = kv_contig ? (2u * kv_dim) : kv_dim;
            g_dflash_qkv_post_job.n_heads      = 0u;
            g_dflash_qkv_post_job.n_kv         = n_kv;
            g_dflash_qkv_post_job.hd           = hd;
            g_dflash_qkv_post_job.kv_cap       = kv_cap;
            g_dflash_qkv_post_job.kv_fmt       = kv_fmt;
            g_dflash_qkv_post_job.ctx_len      = D->ctx_len;
            g_dflash_qkv_post_job.eps          = eps;
            g_dflash_work_mode = DFLASH_WORK_QKV_POST;
            g_ctx.job_kind = JOB_KIND_DFLASH_TOPK;
            dispatch_current_job();
        } else {
            uint32_t kv_st = kv_contig ? (2u * kv_dim) : kv_dim;
            float *kb = kv_contig ? kv2_buf : k_buf;
            const float *vb = kv_contig ? (kv2_buf + kv_dim) : v_buf;
            for (uint32_t t = 0u; t < n_tok; t++) {
                const float *cos_t = rope_cs + (size_t)t * hd;
                const float *sin_t = cos_t + half;
                uint32_t slot = dflash_ring_slot(D->ctx_len + t, kv_cap);
                for (uint32_t head = 0u; head < n_kv; head++) {
                    float *kh = kb + (size_t)t * kv_st + (size_t)head * hd;
                    const float *vh = vb + (size_t)t * kv_st + (size_t)head * hd;
                    dsp_rmsnorm(kh, k_nw, hd, eps, kh);
                    hvx_rope_head(kh, hd, cos_t, sin_t);
                    dflash_store_kv_row(kv_k, kv_v, kh, vh, kv_fmt, head, slot, n_kv, kv_cap, hd);
                }
            }
        }
    }

    *out_kv_ticks = read_utimer() - t_kv0;
    out->produced = 0u;
    out->ctx_len_after = D->ctx_len + n_tok;
    out->hmx_ran = hmx_ran;
    out->hmx_fallback = hmx_fb;
    return 0;
}

__attribute__((noinline))
static int dflash_draft_body(
    const dflash_desc_t *D,
    const float *anchor_embed,
    const float *rope_cs,
    dflash_out_t *out,
    float *hidden_out,
    uint64_t *out_proj_ticks,
    uint64_t *out_attn_ticks,
    uint64_t *out_mlp_ticks,
    uint64_t *out_head_ticks
) {
    uint32_t hs        = D->hidden_size;
    uint32_t inter     = D->intermediate_size;
    uint32_t n_lay     = D->num_layers;
    uint32_t n_heads   = D->num_heads;
    uint32_t n_kv      = D->num_kv_heads;
    uint32_t hd        = D->head_dim;
    uint32_t half      = hd >> 1;
    uint32_t q_dim     = n_heads * hd;
    uint32_t kv_dim    = n_kv * hd;
    uint32_t block     = D->block_size;
    uint32_t block_causal = (D->flags & DFLASH_FLAG_BLOCK_CAUSAL) ? 1u : 0u;
    uint32_t has_conv     = (D->flags & DFLASH_FLAG_HAS_CONV) ? 1u : 0u;
    uint32_t ret_hidden   = ((D->flags & DFLASH_FLAG_RETURN_HIDDEN) && hidden_out != NULL) ? 1u : 0u;
    uint32_t kv_fmt       = (D->flags & DFLASH_FLAG_KV_Q8) ? KV_FMT_Q8 : KV_FMT_F16;
    uint32_t allow_hmx    = (D->flags & DFLASH_FLAG_ALLOW_HMX) ? 1u : 0u;
    uint32_t hmx_min_b    = D->hmx_min_b ? D->hmx_min_b : DFLASH_HMX_MIN_B;
    uint32_t allow_hmx_attn = (allow_hmx && hmx_min_b <= DFLASH_MAX_BLOCK) ? 1u : 0u;
    uint32_t opt1         = (D->flags & DFLASH_FLAG_OPT1) ? 1u : 0u;
    uint32_t opt2         = (D->flags & DFLASH_FLAG_OPT2) ? 1u : 0u;
    uint32_t opt3         = (D->flags & DFLASH_FLAG_OPT3) ? 1u : 0u;
    uint32_t prof         = g_dflash_prof.enabled;
    uint32_t kv_cap       = D->kv_slot_cap;
    uint32_t kv_window    = D->kv_window;
    uint32_t k_keep       = D->k_max;
    if (k_keep > block - 1u) k_keep = block - 1u;
    if (k_keep > DFLASH_MAX_DRAFT) k_keep = DFLASH_MAX_DRAFT;
    uint32_t run_b        = block_causal ? (1u + k_keep) : block;
    uint32_t conv_group   = D->conv_group_size;
    uint32_t conv_rows    = has_conv ? (4u * (hs / conv_group)) : 0u;
    uint32_t qkv_dim      = q_dim + 2u * kv_dim;
    uint32_t head_v_chunk = (opt1 && k_keep <= 8u) ? DFLASH_HEAD_V_CHUNK_OPT1 : DFLASH_HEAD_V_CHUNK;
    float    eps          = D->rms_norm_eps;
    float    attn_scale   = 1.0f / dsp_sqrtf((float)hd);

    const uint8_t *slab    = (const uint8_t *)(uintptr_t)D->weight_slab_va;
    uint8_t       *kv_base = (uint8_t *)(uintptr_t)D->kv_buf_va;
    const float   *mask_e  = (const float *)(slab + D->mask_embed_off);
    const float   *fin_nw  = (const float *)(slab + D->final_norm_off);

    size_t off = 0u;
    float *h_buf       = (float *)(g_prefill_l2 + off); off += dflash_align128((size_t)run_b * hs * 4u);
    float *n_buf       = (float *)(g_prefill_l2 + off); off += dflash_align128((size_t)run_b * hs * 4u);
    float *conv_x      = (float *)(g_prefill_l2 + off); off += dflash_align128((size_t)run_b * hs * 4u);
    float *conv_d      = (float *)(g_prefill_l2 + off); off += dflash_align128((size_t)run_b * (conv_rows ? conv_rows : 32u) * 4u);
    float *o_buf       = (float *)(g_prefill_l2 + off); off += dflash_align128((size_t)run_b * hs * 4u);
    size_t phase_off   = off;

    float *q_buf       = (float *)(g_prefill_l2 + off); off += dflash_align128((size_t)run_b * q_dim * 4u);
    size_t post_q_off  = off;
    float *k_buf       = (float *)(g_prefill_l2 + off); off += dflash_align128((size_t)run_b * kv_dim * 4u);
    float *v_buf       = (float *)(g_prefill_l2 + off); off += dflash_align128((size_t)run_b * kv_dim * 4u);
    size_t qkv_sep_end = off;

    off = post_q_off;
    float *qkv_buf     = (float *)(g_prefill_l2 + off); off += dflash_align128((size_t)run_b * qkv_dim * 4u);
    size_t qkv_fus_end = off;

    off = post_q_off;
    float *attn_out    = (float *)(g_prefill_l2 + off); off += dflash_align128((size_t)run_b * q_dim * 4u);
    float *scores      = (float *)(g_prefill_l2 + off); off += dflash_align128((size_t)MAX_WORKERS * 16384u * 4u);
    size_t attn_end    = off;
    if (qkv_sep_end > attn_end) attn_end = qkv_sep_end;
    if (qkv_fus_end > attn_end) attn_end = qkv_fus_end;

    off = phase_off;
    float *mlp_gate    = (float *)(g_prefill_l2 + off); off += dflash_align128((size_t)run_b * inter * 4u);
    float *mlp_up      = (float *)(g_prefill_l2 + off); off += dflash_align128((size_t)run_b * inter * 4u);
    size_t mlp_end     = off;

    off = phase_off;
    float *logits_tile = (float *)(g_prefill_l2 + off); off += dflash_align128((size_t)k_keep * head_v_chunk * 4u);
    dflash_topk_state_t *tk_st = (dflash_topk_state_t *)(g_prefill_l2 + off); off += dflash_align128(sizeof(dflash_topk_state_t));
    size_t head_end    = off;

    size_t max_used = attn_end;
    if (mlp_end > max_used) max_used = mlp_end;
    if (head_end > max_used) max_used = head_end;
    if (max_used > sizeof(g_prefill_l2)) return -3;

    __builtin_memcpy(h_buf, anchor_embed, (size_t)hs * sizeof(float));
    for (uint32_t t = 1u; t < run_b; t++) {
        __builtin_memcpy(h_buf + (size_t)t * hs, mask_e, (size_t)hs * sizeof(float));
    }

    size_t q_row_stride  = (size_t)(hs >> 1);
    size_t sc_row_stride = (size_t)(hs >> 4);
    uint32_t hmx_ran = 0u, hmx_fb = 0u;
    uint64_t proj_ticks = 0u, attn_ticks = 0u, mlp_ticks = 0u, head_ticks = 0u;

    for (uint32_t l = 0u; l < n_lay; l++) {
        const dflash_layer_off_t *L = &D->layers[l];
        uint64_t tp0 = read_utimer();

        const float *in_ln = (const float *)(slab + L->in_ln_off);
        dflash_rmsnorm_batch(h_buf, in_ln, n_buf, run_b, hs, eps, opt2);
        if (prof) g_dflash_prof.norm_rope_ticks += read_utimer() - tp0;

        const float *attn_in = n_buf;
        if (has_conv) {
            uint64_t tk0 = prof ? read_utimer() : 0u;
            dflash_mat_q4(
                slab + L->attn_conv_kp_qs_off, (const uint16_t *)(slab + L->attn_conv_kp_sc_off), 1u,
                n_buf, conv_rows, hs, run_b, conv_d,
                allow_hmx, hmx_min_b, 0u, opt3,
                DFLASH_PATH_PROJ_HMX, DFLASH_PATH_PROJ_HVX,
                &hmx_ran, &hmx_fb
            );
            uint64_t tc0 = prof ? read_utimer() : 0u;
            dflash_dynamic_conv_side0(
                n_buf, (const float *)(slab + L->attn_conv_base_off), conv_d,
                run_b, hs, conv_group, opt1, conv_x
            );
            if (prof) {
                uint64_t tc1 = read_utimer();
                g_dflash_prof.conv_kp_ticks += tc0 - tk0;
                g_dflash_prof.conv_ticks += tc1 - tc0;
            }
            attn_in = conv_x;
        }

        uint32_t qkv_fused = (opt2
            && L->k_qs_off == L->q_qs_off + (uint32_t)((size_t)q_dim * q_row_stride)
            && L->v_qs_off == L->k_qs_off + (uint32_t)((size_t)kv_dim * q_row_stride)
            && L->k_sc_off == L->q_sc_off + (uint32_t)((size_t)q_dim * sc_row_stride)
            && L->v_sc_off == L->k_sc_off + (uint32_t)((size_t)kv_dim * sc_row_stride)) ? 1u : 0u;
        if (qkv_fused) {
            dflash_mat_q4(
                slab + L->q_qs_off, (const uint16_t *)(slab + L->q_sc_off), 1u,
                attn_in, qkv_dim, hs, run_b, qkv_buf,
                allow_hmx, hmx_min_b, 0u, opt3,
                DFLASH_PATH_PROJ_HMX, DFLASH_PATH_PROJ_HVX,
                &hmx_ran, &hmx_fb
            );
        } else {
            dflash_qkv_q4(
                slab + L->q_qs_off, (const uint16_t *)(slab + L->q_sc_off),
                slab + L->k_qs_off, (const uint16_t *)(slab + L->k_sc_off),
                slab + L->v_qs_off, (const uint16_t *)(slab + L->v_sc_off),
                attn_in, q_dim, kv_dim, hs, run_b, q_buf, k_buf, v_buf,
                allow_hmx, hmx_min_b, opt3, &hmx_ran, &hmx_fb
            );
        }

        const float *q_nw = (const float *)(slab + L->q_norm_off);
        const float *k_nw = (const float *)(slab + L->k_norm_off);
        uint8_t *kv_k = kv_base + (size_t)l * D->kv_layer_stride;
        uint8_t *kv_v = kv_k + D->kv_v_off;

        uint64_t tnr0 = prof ? read_utimer() : 0u;
        if (opt2 && g_ctx.n_threads > 1u) {
            g_dflash_qkv_post_job.q_src        = qkv_fused ? qkv_buf : q_buf;
            g_dflash_qkv_post_job.q_dst        = q_buf;
            g_dflash_qkv_post_job.k_buf        = qkv_fused ? (qkv_buf + q_dim) : k_buf;
            g_dflash_qkv_post_job.v_buf        = qkv_fused ? (qkv_buf + q_dim + kv_dim) : v_buf;
            g_dflash_qkv_post_job.q_nw         = q_nw;
            g_dflash_qkv_post_job.k_nw         = k_nw;
            g_dflash_qkv_post_job.rope_cs      = rope_cs;
            g_dflash_qkv_post_job.kv_k         = kv_k;
            g_dflash_qkv_post_job.kv_v         = kv_v;
            g_dflash_qkv_post_job.run_b        = run_b;
            g_dflash_qkv_post_job.q_dim        = q_dim;
            g_dflash_qkv_post_job.q_src_stride = qkv_fused ? qkv_dim : q_dim;
            g_dflash_qkv_post_job.kv_stride    = qkv_fused ? qkv_dim : kv_dim;
            g_dflash_qkv_post_job.n_heads      = n_heads;
            g_dflash_qkv_post_job.n_kv         = n_kv;
            g_dflash_qkv_post_job.hd           = hd;
            g_dflash_qkv_post_job.kv_cap       = kv_cap;
            g_dflash_qkv_post_job.kv_fmt       = kv_fmt;
            g_dflash_qkv_post_job.ctx_len      = D->ctx_len;
            g_dflash_qkv_post_job.eps          = eps;
            g_dflash_work_mode = DFLASH_WORK_QKV_POST;
            g_ctx.job_kind = JOB_KIND_DFLASH_TOPK;
            dispatch_current_job();
        } else {
            const float *qs_b = qkv_fused ? qkv_buf : q_buf;
            uint32_t qs_st = qkv_fused ? qkv_dim : q_dim;
            float *kb = qkv_fused ? (qkv_buf + q_dim) : k_buf;
            const float *vb = qkv_fused ? (qkv_buf + q_dim + kv_dim) : v_buf;
            uint32_t kv_st = qkv_fused ? qkv_dim : kv_dim;
            for (uint32_t t = 0u; t < run_b; t++) {
                const float *cos_t = rope_cs + (size_t)t * hd;
                const float *sin_t = cos_t + half;
                for (uint32_t qh = 0u; qh < n_heads; qh++) {
                    float *qp = q_buf + (size_t)t * q_dim + (size_t)qh * hd;
                    dsp_rmsnorm(qs_b + (size_t)t * qs_st + (size_t)qh * hd, q_nw, hd, eps, qp);
                    hvx_rope_head(qp, hd, cos_t, sin_t);
                }
                uint32_t slot = dflash_ring_slot(D->ctx_len + t, kv_cap);
                for (uint32_t kh_i = 0u; kh_i < n_kv; kh_i++) {
                    float *kp = kb + (size_t)t * kv_st + (size_t)kh_i * hd;
                    const float *vp = vb + (size_t)t * kv_st + (size_t)kh_i * hd;
                    dsp_rmsnorm(kp, k_nw, hd, eps, kp);
                    hvx_rope_head(kp, hd, cos_t, sin_t);
                    dflash_store_kv_row(kv_k, kv_v, kp, vp, kv_fmt, kh_i, slot, n_kv, kv_cap, hd);
                }
            }
        }
        uint64_t ta0 = read_utimer();
        if (prof) g_dflash_prof.norm_rope_ticks += ta0 - tnr0;
        proj_ticks += ta0 - tp0;

        dflash_run_attn(
            q_buf, kv_k, kv_v, attn_out, scores, attn_scale,
            n_heads, n_kv, hd, kv_cap, kv_window, kv_fmt,
            D->ctx_len, run_b, block_causal, allow_hmx_attn, &hmx_ran, &hmx_fb
        );
        uint64_t ta1 = read_utimer();
        attn_ticks += ta1 - ta0;

        dflash_mat_q4(
            slab + L->o_qs_off, (const uint16_t *)(slab + L->o_sc_off), 1u,
            attn_out, hs, q_dim, run_b, o_buf,
            allow_hmx, hmx_min_b, 0u, opt3,
            DFLASH_PATH_PROJ_HMX, DFLASH_PATH_PROJ_HVX,
            &hmx_ran, &hmx_fb
        );
        if (has_conv) {
            uint64_t tc0 = prof ? read_utimer() : 0u;
            dflash_dynamic_conv_side1_res(
                o_buf, (const float *)(slab + L->attn_conv_base_off), conv_d,
                run_b, hs, conv_group, opt1, h_buf
            );
            if (prof) g_dflash_prof.conv_ticks += read_utimer() - tc0;
        } else {
            hvx_add_inplace_f32(h_buf, o_buf, run_b * hs);
        }

        uint64_t tpn0 = prof ? read_utimer() : 0u;
        const float *post_ln = (const float *)(slab + L->post_ln_off);
        dflash_rmsnorm_batch(h_buf, post_ln, n_buf, run_b, hs, eps, opt2);
        if (prof) g_dflash_prof.norm_rope_ticks += read_utimer() - tpn0;

        const float *mlp_in = n_buf;
        if (has_conv) {
            uint64_t tk0 = prof ? read_utimer() : 0u;
            dflash_mat_q4(
                slab + L->mlp_conv_kp_qs_off, (const uint16_t *)(slab + L->mlp_conv_kp_sc_off), 1u,
                n_buf, conv_rows, hs, run_b, conv_d,
                allow_hmx, hmx_min_b, 0u, opt3,
                DFLASH_PATH_PROJ_HMX, DFLASH_PATH_PROJ_HVX,
                &hmx_ran, &hmx_fb
            );
            uint64_t tc0 = prof ? read_utimer() : 0u;
            dflash_dynamic_conv_side0(
                n_buf, (const float *)(slab + L->mlp_conv_base_off), conv_d,
                run_b, hs, conv_group, opt1, conv_x
            );
            if (prof) {
                uint64_t tc1 = read_utimer();
                g_dflash_prof.conv_kp_ticks += tc0 - tk0;
                g_dflash_prof.conv_ticks += tc1 - tc0;
            }
            mlp_in = conv_x;
        }
        uint64_t tm0 = read_utimer();
        proj_ticks += tm0 - ta1;

        dflash_run_mlp(
            mlp_in,
            slab + L->gate_qs_off, (const uint16_t *)(slab + L->gate_sc_off),
            slab + L->up_qs_off,   (const uint16_t *)(slab + L->up_sc_off),
            slab + L->down_qs_off, (const uint16_t *)(slab + L->down_sc_off),
            hs, inter, run_b, mlp_gate, mlp_up, o_buf,
            allow_hmx, hmx_min_b, opt3, &hmx_ran, &hmx_fb
        );
        if (has_conv) {
            uint64_t tc0 = prof ? read_utimer() : 0u;
            dflash_dynamic_conv_side1_res(
                o_buf, (const float *)(slab + L->mlp_conv_base_off), conv_d,
                run_b, hs, conv_group, opt1, h_buf
            );
            if (prof) g_dflash_prof.conv_ticks += read_utimer() - tc0;
        } else {
            hvx_add_inplace_f32(h_buf, o_buf, run_b * hs);
        }
        mlp_ticks += read_utimer() - tm0;
    }

    uint64_t th0 = read_utimer();
    uint32_t norm_end = ret_hidden ? run_b : (1u + k_keep);
    dflash_rmsnorm_batch(h_buf, fin_nw, n_buf, norm_end, hs, eps, opt2);
    if (prof) g_dflash_prof.norm_rope_ticks += read_utimer() - th0;
    if (ret_hidden) {
        __builtin_memcpy(hidden_out, n_buf, (size_t)run_b * hs * sizeof(float));
    }

    if (k_keep > 0u) {
        dflash_head_and_proj(
            D, slab, n_buf + hs, k_keep, logits_tile, tk_st, out,
            allow_hmx, hmx_min_b, &hmx_ran, &hmx_fb
        );
    }
    head_ticks = read_utimer() - th0;

    out->produced = k_keep;
    out->ctx_len_after = D->ctx_len;
    out->hmx_ran = hmx_ran;
    out->hmx_fallback = hmx_fb;
    *out_proj_ticks = proj_ticks;
    *out_attn_ticks = attn_ticks;
    *out_mlp_ticks  = mlp_ticks;
    *out_head_ticks = head_ticks;
    return 0;
}

__attribute__((noinline))
static int op_dflash(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 3u || n_out < 2u) return -1;
    if (pra[0].buf.nLen < sizeof(dflash_desc_t)) return -2;
    if (pra[n_in].buf.nLen < sizeof(dflash_out_t)) return -2;
    if (pra[n_in + 1u].buf.nLen < 8u * sizeof(uint64_t)) return -2;

    const dflash_desc_t *D = (const dflash_desc_t *)pra[0].buf.pv;
    if (D->subop != DFLASH_SUBOP_INGEST && D->subop != DFLASH_SUBOP_DRAFT) return -2;

    uint32_t hs      = D->hidden_size;
    uint32_t inter   = D->intermediate_size;
    uint32_t n_lay   = D->num_layers;
    uint32_t n_taps  = D->num_tap_layers;
    uint32_t n_heads = D->num_heads;
    uint32_t n_kv    = D->num_kv_heads;
    uint32_t hd      = D->head_dim;
    uint32_t q_dim   = n_heads * hd;
    uint32_t kv_dim  = n_kv * hd;
    uint32_t block   = D->block_size;
    uint32_t aux_dim = n_taps * hs;
    uint32_t kv_fmt  = (D->flags & DFLASH_FLAG_KV_Q8) ? KV_FMT_Q8 : KV_FMT_F16;

    if (!striped_vtcm_ready()) return -2;
    if (hs == 0u || hs > 4096u || (hs & 255u) != 0u) return -2;
    if (inter == 0u || inter > 16384u || (inter & 255u) != 0u) return -2;
    if (n_lay == 0u || n_lay > DFLASH_MAX_LAYERS) return -2;
    if (n_taps == 0u || aux_dim > 16384u || (aux_dim & 255u) != 0u) return -2;
    if (n_heads == 0u || n_kv == 0u || (n_heads % n_kv) != 0u || n_heads > 64u) return -2;
    if (hd != 64u && hd != 128u && hd != 256u) return -2;
    if (q_dim > 8192u || kv_dim > 4096u) return -2;
    if (block < 2u || block > DFLASH_MAX_BLOCK) return -2;
    if (D->vocab_size == 0u) return -2;
    uint32_t min_slack = DFLASH_MAX_INGEST + block;
    if (2u * block > min_slack) min_slack = 2u * block;
    if (D->kv_window == 0u || D->kv_slot_cap < D->kv_window + min_slack) return -2;
    if (D->kv_slot_cap > kv_max_capacity_for_fmt(kv_fmt)) return -2;
    if (D->weight_slab_va == 0u || D->kv_buf_va == 0u) return -2;
    if (D->flags & DFLASH_FLAG_USE_DRAFT_HEAD) {
        if (D->draft_head_qs_off == 0u || D->draft_head_sc_off == 0u) return -2;
    } else {
        if (D->lm_head_va == 0u || D->lm_head_layout > DFLASH_LM_HEAD_STRIPED) return -2;
    }
    if (D->flags & DFLASH_FLAG_HAS_CONV) {
        if (D->conv_kernel_size != 2u || D->conv_group_size == 0u || (hs % D->conv_group_size) != 0u) return -2;
        if (4u * (hs / D->conv_group_size) > 1024u) return -2;
    }
    if (D->flags & DFLASH_FLAG_HAS_SELECTOR) {
        if (D->sel_rank == 0u || D->sel_rank > DFLASH_MAX_SEL_RANK) return -2;
        if (D->sel_top_k == 0u || D->sel_top_k > DFLASH_SEL_TOP_K) return -2;
        if (D->sel_hp_qs_off == 0u || D->sel_hp_sc_off == 0u) return -2;
    }

    dflash_out_t *out = (dflash_out_t *)pra[n_in].buf.pv;
    uint64_t *stats   = (uint64_t *)pra[n_in + 1u].buf.pv;
    uint32_t stats_n  = (pra[n_in + 1u].buf.nLen >= DFLASH_STATS_LEN * sizeof(uint64_t)) ? DFLASH_STATS_LEN : 8u;
    __builtin_memset(out, 0, sizeof(*out));
    __builtin_memset(stats, 0, (size_t)stats_n * sizeof(uint64_t));
    __builtin_memset(&g_dflash_prof, 0, sizeof(g_dflash_prof));
    g_dflash_prof.enabled = (D->flags & DFLASH_FLAG_PROFILE) ? 1u : 0u;
    if (udma_runtime_ready()) g_dflash_prof.path_mask |= DFLASH_PATH_UDMA;

    if (D->subop == DFLASH_SUBOP_INGEST) {
        uint32_t n_tok = D->n_tokens;
        if (n_tok == 0u) {
            out->ctx_len_after = D->ctx_len;
            return 0;
        }
        if (n_tok > DFLASH_MAX_INGEST) return -2;
        const float *aux_f32;
        if (D->aux_dsp_va != 0u) {
            aux_f32 = (const float *)(uintptr_t)D->aux_dsp_va;
        } else {
            if (pra[1].buf.nLen < (size_t)n_tok * aux_dim * sizeof(float)) return -2;
            aux_f32 = (const float *)pra[1].buf.pv;
        }
        if (pra[2].buf.nLen < (size_t)n_tok * hd * sizeof(float)) return -2;
        const float *rope_cs = (const float *)pra[2].buf.pv;

        int locked = hvx_enter();
        uint64_t c0 = read_upcycle(), t0 = read_utimer();
        uint64_t fc_ticks = 0u, kv_ticks = 0u;
        int rc = dflash_ingest_body(D, aux_f32, rope_cs, out, &fc_ticks, &kv_ticks);
        uint64_t t1 = read_utimer(), c1 = read_upcycle();
        hvx_leave(locked);
        if (rc != 0) return rc;

        stats[0] = c1 - c0;
        stats[1] = t1 - t0;
        stats[2] = fc_ticks;
        stats[3] = kv_ticks;
        stats[6] = ((uint64_t)out->hmx_fallback << 32) | (uint64_t)out->hmx_ran;
        stats[7] = n_tok;
        return 0;
    }

    uint32_t k_keep = D->k_max;
    if (k_keep > block - 1u) k_keep = block - 1u;
    if (k_keep > DFLASH_MAX_DRAFT) k_keep = DFLASH_MAX_DRAFT;
    if (k_keep == 0u) {
        out->produced = 0u;
        out->ctx_len_after = D->ctx_len;
        return 0;
    }
    uint32_t run_b = (D->flags & DFLASH_FLAG_BLOCK_CAUSAL) ? (1u + k_keep) : block;
    if (pra[1].buf.nLen < (size_t)hs * sizeof(float)) return -2;
    if (pra[2].buf.nLen < (size_t)run_b * hd * sizeof(float)) return -2;

    float *hidden_out = NULL;
    if (D->flags & DFLASH_FLAG_RETURN_HIDDEN) {
        if (n_out < 3u || pra[n_in + 2u].buf.nLen < (size_t)run_b * hs * sizeof(float)) return -2;
        hidden_out = (float *)pra[n_in + 2u].buf.pv;
    }

    const float *anchor_embed = (const float *)pra[1].buf.pv;
    const float *rope_cs      = (const float *)pra[2].buf.pv;

    int locked = hvx_enter();
    uint64_t c0 = read_upcycle(), t0 = read_utimer();
    uint64_t proj_ticks = 0u, attn_ticks = 0u, mlp_ticks = 0u, head_ticks = 0u;
    int rc = dflash_draft_body(
        D, anchor_embed, rope_cs, out, hidden_out,
        &proj_ticks, &attn_ticks, &mlp_ticks, &head_ticks
    );
    uint64_t t1 = read_utimer(), c1 = read_upcycle();
    hvx_leave(locked);
    if (rc != 0) return rc;

    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = proj_ticks;
    stats[3] = attn_ticks;
    stats[4] = mlp_ticks;
    stats[5] = head_ticks;
    stats[6] = ((uint64_t)out->hmx_fallback << 32) | (uint64_t)out->hmx_ran;
    stats[7] = out->produced;
    if (stats_n >= DFLASH_STATS_LEN) {
        if (hmx_udma_was_tripped()) g_dflash_prof.path_mask |= DFLASH_PATH_UDMA_TRIPPED;
        stats[8]  = g_dflash_prof.conv_ticks;
        stats[9]  = g_dflash_prof.conv_kp_ticks;
        stats[10] = g_dflash_prof.norm_rope_ticks;
        stats[11] = g_dflash_prof.act_pack_ticks;
        stats[12] = g_dflash_prof.mlp_gu_ticks;
        stats[13] = g_dflash_prof.mlp_down_ticks;
        stats[14] = g_dflash_prof.head_topk_ticks;
        stats[15] = (uint64_t)g_dflash_prof.path_mask;
    }
    return 0;
}

#endif
