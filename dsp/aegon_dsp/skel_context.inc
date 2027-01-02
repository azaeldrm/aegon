typedef struct {
    const uint8_t *qs_all;
    const uint16_t *sc_all;
    uint32_t rows;
    uint32_t cols;
    float *out;
    uint32_t udma_mode;
    uint32_t udma_tile_cap;
    volatile uint32_t udma_status;
    volatile uint32_t udma_flags;
} q2_g32_job_t;

typedef struct {
    float *h_b;
    const float *add_src;
    const float *post_nw;
    const float *pre_nw;
    float *norm_out;
    float eps;
    float layer_scalar;
    uint32_t batch;
    uint32_t cols;
    uint32_t do_quant;
    uint32_t had_log2;
} norm_fuse_job_t;

typedef struct {
    const float *w_alpha;
    const float *w_beta;
    const float *x_b;
    float *alpha_out;
    float *beta_out;
    uint32_t n_vh;
    uint32_t hs;
    uint32_t batch;
    uint32_t out_stride;
} f32_gemm_ab_job_t;

typedef struct {
    uint32_t mode;
    float *q_src;
    float *q_dst;
    float *gate_dst;
    float *k_src;
    float *v_src;
    const float *q_nw;
    const float *k_nw;
    const float *cos_base;
    const float *sin_base;
    void *kv_k_base;
    void *kv_v_base;
    float eps;
    uint32_t batch;
    uint32_t n_heads;
    uint32_t n_kv;
    uint32_t hd;
    uint32_t rotary_dim;
    uint32_t rope_stride;
    uint32_t kv_stride;
    uint32_t kv_capacity;
    uint32_t is_sliding;
    uint32_t pos0;
    uint32_t kv_fmt;
} qkv_norm_rope_job_t;

typedef struct {
    float *h;
    const float *add_src;
    const float *post_nw;
    const float *pre_nw;
    float *norm_out;
    float inv_post;
    float inv_pre;
    float layer_scalar;
    uint32_t cols;
    uint32_t quant_mode;
    uint32_t had_log2;
} norm_res_quant_job_t;

typedef struct {
    const float *mat0;
    const float *mat1;
    const float *x;
    float *out0;
    float *out1;
    uint32_t rows;
    uint32_t cols;
} f32_gemv_job_t;

typedef struct {
    const float *up_buf;
    const float *hc_norm_buf;
    float *mixed_out;
    uint32_t hs;
    uint32_t hc;
    uint32_t batch;
    float inv_hc;
} hc_sigmoid_mix_job_t;

#define Q4_PREFILL_MAX_B    32u
#define Q4P_TRUNK_MAX_SUB_B 128u
#define Q4P_BIG_MAX_B       512u
#define Q4_PREFILL_MAX_UNIQ 512u

typedef struct {
    uint32_t exp_dsp_va;
    uint32_t n_toks;
    uint8_t  tok_idx[Q4_PREFILL_MAX_B];
    uint8_t  tok_k[Q4_PREFILL_MAX_B];
    float    tok_w[Q4_PREFILL_MAX_B];
} qwen4_exp_group_t;
_Static_assert(sizeof(qwen4_exp_group_t) == 200u, "qwen4_exp_group_t ABI size mismatch");
_Static_assert(__builtin_offsetof(qwen4_exp_group_t, tok_idx) == 8u, "qwen4_exp_group_t tok_idx offset mismatch");
_Static_assert(__builtin_offsetof(qwen4_exp_group_t, tok_k) == 40u, "qwen4_exp_group_t tok_k offset mismatch");
_Static_assert(__builtin_offsetof(qwen4_exp_group_t, tok_w) == 72u, "qwen4_exp_group_t tok_w offset mismatch");

typedef struct {
    const qwen4_exp_group_t *groups;
    uint32_t n_groups;
    uint32_t batch;
    uint32_t top_k;
    uint32_t hs;
    uint32_t inter;
    uint32_t gate_bytes;
    uint32_t up_bytes;
    uint32_t exps_had_log2;
    uint32_t is_g64;
    const uint8_t *q2g_table;
    const uint8_t *q3g_table;
    float *exp_out_b;
    float *exp_w_b;
    float *shexp_out_b;
    volatile uint32_t next_group;
} q2g_experts_batch_job_t;

typedef struct {
    const uint8_t *qs_all;
    const uint8_t *hi1_all;
    const uint16_t *sc_all;
    uint32_t rows;
    uint32_t cols;
    uint32_t m;
    uint32_t is_g64;
    const void *views;
    float *out_ptrs[4];
} q2g_moe_rows_batch_job_t;

typedef struct {
    const float *shexp_out_b;
    const float *exp_out_b;
    const float *exp_w_b;
    const float *ffn_inj_b;
    float *h_streams_b;
    uint32_t batch;
    uint32_t top_k;
    uint32_t hs;
    uint32_t hc;
} q4_moe_reduce_batch_job_t;

#define MAX_RESTORE_ENTRIES 64u
typedef struct {
    uint32_t dst_off;
    uint32_t src_off;
    uint32_t n_bytes;
} memcpy_entry_t;
_Static_assert(sizeof(memcpy_entry_t) == 12u, "memcpy_entry_t ABI size mismatch with Rust Qwen35RestoreEntry/Qwen4RestoreEntry");
_Static_assert(__builtin_offsetof(memcpy_entry_t, src_off) == 4u, "memcpy_entry_t src_off offset mismatch");
_Static_assert(__builtin_offsetof(memcpy_entry_t, n_bytes) == 8u, "memcpy_entry_t n_bytes offset mismatch");

typedef struct {
    uint32_t state_dsp_va;
    uint32_t snap_slot_dsp_va;
    uint32_t num_entries;
    uint32_t _pad;
    memcpy_entry_t entries[MAX_RESTORE_ENTRIES];
} qwen35_restore_desc_t;
_Static_assert(sizeof(qwen35_restore_desc_t) == 16u + MAX_RESTORE_ENTRIES * 12u, "qwen35_restore_desc_t ABI size mismatch with Rust Qwen35RestoreDesc/Qwen4RestoreDesc");
_Static_assert(__builtin_offsetof(qwen35_restore_desc_t, entries) == 16u, "qwen35_restore_desc_t entries offset mismatch");

typedef struct {
    uint8_t *dst_base;
    const uint8_t *src_base;
    const memcpy_entry_t *entries;
    uint32_t num_entries;
} memcpy_list_job_t;

typedef struct {
    const float *h_streams;
    const float *weight;
    float *out;
    uint32_t hs;
    float eps;
    float *h_streams_mut;
    const float *inject_src;
    const float *inject_w;
} hc_norm_quant_job_t;

typedef struct {
    const uint8_t  *up_qs;
    const uint16_t *up_sc;
    const float    *hc_norm_buf;
    float          *mixed_out;
    uint32_t        hs;
    uint32_t        hc;
    uint32_t        quant_q4;
    float           inv_hc;
    uint32_t        udma_mode;
} hc_up_mix_quant_job_t;

typedef struct {
    const uint8_t  *qs[3];
    const uint16_t *sc[3];
    float          *out[3];
    uint32_t        rows[3];
    uint32_t        n_mats;
    uint32_t        cols;
    uint32_t        udma_mode;
} q4_gemv_multi_job_t;

typedef struct {
    const uint8_t  *qkv_qs;
    const uint16_t *qkv_sc;
    float          *qkv_out;
    uint32_t        qkv_total_rows;
    uint32_t        qkv_dim;
    uint32_t        cols;
    const float    *conv_w;
    float          *conv_hist;
    float          *conv_out;
    const float    *ba_f32;
    const float    *x_f32;
    float          *ba_out;
    uint32_t        ba_rows;
    uint32_t        udma_mode;
} q4_dn_qkv_beta_conv_job_t;

typedef struct {
    const float *q_src;
    float       *q_dst;
    float       *gate_dst;
    const float *q_nw;
    const float *cos_t;
    const float *sin_t;
    float        eps;
    uint32_t     rotary_dim;
    uint32_t     gated;
    uint32_t     quant_out_q4;
} attn_prep_quant_job_t;

typedef struct {
    void *vtcm_base;
    uint32_t vtcm_bytes;
    int initialized;

    float *f16_lut;
    int8_t *x_lo;
    int8_t *x_hi;
    int8_t *x_q8;
    uint16_t *x_sc_hf;
    float *x_sc_f32;
    int32_t *x_sum_x8;
    float *thr_out_v[4];
    int8_t *xb_lohi_vtcm;
    int8_t *xb_q3_vtcm;
    int8_t *xb_q2g64_vtcm;
    int8_t *xb_lohi_st_vtcm;
    int8_t *xb_q3_st_vtcm;
    udma_desc_slot_t *udma_desc_vtcm;
    uint8_t *udma_buf_vtcm;
    uint32_t act_bank;
    uint32_t q3_act_bank;
    uint32_t q2g64_act_bank;
    int8_t *x_q3[4];
    uint16_t *x_q3_sc_hf;
    int32_t *x_q3_sum_x7;
    int32_t *x_q2_sum_x3;
    int8_t *x_q2g64[4];
    uint16_t *x_q2g64_sc_hf;
    int32_t *x_q2g64_sum_even_x3;
    int32_t *x_q2g64_sum_odd_x3;

    uint32_t n_threads;
    uint32_t worker_tids[MAX_WORKERS];
    uint32_t workers_use_qurt;
    volatile uint32_t workers_exited;
    volatile uint32_t workers_sleeping;
    volatile uint32_t futex_disabled;
    volatile uint32_t job_epoch;
    volatile uint32_t stop_flag;
    volatile uint32_t done_count;
    uint32_t job_kind;
    gemv_job_t job;
    gemv_glu_job_t glu_job;
    attn_job_t attn_job;
    quant_job_t quant_job;
    conv_job_t conv_job;
    shortconv_job_t shortconv_job;
    deltanet_job_t dn_job;
    q2k_experts_job_t q2k_job;
    struct {
        const uint32_t *streams;
        const float    *s_row;
        const float    *x_rot;
        const int8_t   *a8_q;
        const float    *a8_sc;
        float           unit;
        float           sc_sum_a;
        uint32_t        code_id;
        uint32_t        rows;
        uint32_t        cols;
        uint32_t        use_a8;
        float          *out;
    } fitq_dense_job;
    struct {
        float          *out_b;
        const uint32_t *out_signs;
        uint32_t        rows;
        uint32_t        batch;
        uint32_t        rot_out;
    } fitq_fwht_out_job;
    struct {
        const float    *mixed_in_b;
        uint8_t        *a8_dst;
        const uint32_t *in_signs;
        uint32_t        batch;
        uint32_t        hs;
        uint32_t        rot_in;
        uint32_t        a8_stride;
    } fitq_prequant_job;
    struct {
        const uint8_t  *qs_all;
        const uint16_t *sc_all;
        const float    *x_all;
        float          *deq_rows;
        float          *out;
        uint32_t        rows;
        uint32_t        cols;
        uint32_t        batch;
        uint32_t        phase;
    } q4_f32_tail_job;
    struct {
        const float    *h_streams_b;
        const float    *nw;
        float          *out_b;
        uint32_t        batch;
        uint32_t        hs;
        uint32_t        hc;
        float           eps;
    } q4p_hc_norm_job;
    struct {
        uint32_t        mode;
        const float    *src0;
        const float    *src1;
        float          *dst0;
        float          *dst1;
        void           *aux_ptr;
        uint32_t        batch;
        uint32_t        dim0;
        uint32_t        dim1;
        uint32_t        stride0;
        uint32_t        flag0;
        float           f0;
        float           f1;
    } q4p_elem_job;
    q4_gemm_batch_job_t gemm_b_job;
    q2_g32_job_t q2g_job;
    norm_fuse_job_t norm_fuse_job;
    geglu_f32_job_t geglu_f32_job;
    f32_gemm_ab_job_t f32_ab_job;
    qkv_norm_rope_job_t qkv_rope_job;
    f32_gemv_job_t f32_gemv_job;
    hc_sigmoid_mix_job_t hc_mix_job;
    norm_res_quant_job_t norm_rq_job;
    memcpy_list_job_t memcpy_list_job;
    q3_g32_job_t q3g_job;
    q3_gemv_glu_job_t q3_glu_job;
    q3_gemm_batch_job_t q3_gemm_b_job;
    udma_probe_job_t udma_probe_job;
    q2_gemv_glu_job_t q2_glu_job;
    fwht_job_t fwht_job;
    q2g_experts_batch_job_t q2g_batch_job;
    q2g_moe_rows_batch_job_t q2g_rows_b_job;
    q4_moe_reduce_batch_job_t q4_red_b_job;
    struct {
        const qwen4_exp_group_t *groups;
        uint32_t n_groups;
        uint32_t sync_bytes;
    } q4p_sync_job;
    const void *step_link_mem;
    hc_norm_quant_job_t hc_nq_job;
    hc_up_mix_quant_job_t hc_umq_job;
    q4_gemv_multi_job_t q4_multi_job;
    q4_dn_qkv_beta_conv_job_t dn_qbc_job;
    attn_prep_quant_job_t attn_pq_job;
    dory2_conv_job_t dory2_conv_job;
    dory2_gdp_job_t dory2_gdp_job;
    dory2_cond_job_t dory2_cond_job;
    aegon_top2_t thr_top2[MAX_WORKERS][AEGON_TOP2_MAX_B];
    struct {
        const uint8_t  *qs_all;
        const uint16_t *sc_all;
        const uint32_t *row_ids;
        uint32_t n_ids;
        uint32_t vocab_rows;
        uint32_t cols;
        uint32_t layout;
        float *out;
    } q4_gather_job;
    struct {
        const float *vals;
        uint32_t count;
        uint32_t mode;
        float best_val;
    } mtp_stats_job;
    float mtp_thr_sum[MAX_WORKERS];
    struct {
        const uint8_t  *qs_all;
        const uint16_t *sc_all;
        uint32_t rows;
        uint32_t cols;
        float *out;
        uint32_t udma_mode;
        uint32_t udma_tile_cap;
        volatile uint32_t udma_status;
        volatile uint32_t udma_flags;
    } q8_job;
    struct {
        const uint8_t  *qs_all;
        const uint16_t *sc_all;
        const uint32_t *cluster_ids;
        uint32_t n_clusters;
        uint32_t rows_per_cluster;
        uint32_t total_clusters;
        float *out;
        uint32_t udma_mode;
        volatile uint32_t udma_status;
        volatile uint32_t udma_flags;
    } q8_cluster_job;
} dsp_ctx_t;

static float g_top2_tile_out[MAX_WORKERS][AEGON_TOP2_MAX_B * AEGON_TOP2_TILE_ROWS] __attribute__((aligned(128)));

static dsp_ctx_t g_ctx;
#define MAX_PREFILL_B 32u
#define XB_LOHI_STRIDE_BYTES  16512u
#define XB_Q3_STRIDE_BYTES    16512u
#define XB_Q2G64_STRIDE_BYTES 16512u
_Static_assert(Q4_PREFILL_MAX_B == MAX_PREFILL_B, "Q4_PREFILL_MAX_B must match MAX_PREFILL_B");
_Static_assert((size_t)MAX_PREFILL_B * XB_LOHI_STRIDE_BYTES <= VTCM_XB_LOHI_SIZE, "xb_lohi_vtcm exceeds VTCM reservation");
_Static_assert((size_t)MAX_PREFILL_B * XB_LOHI_STRIDE_BYTES <= VTCM_XB_LOHI_ST_SIZE, "xb_lohi_st_vtcm exceeds VTCM reservation");
_Static_assert((size_t)MAX_PREFILL_B * XB_Q3_STRIDE_BYTES <= VTCM_XB_Q3_SIZE, "xb_q3_vtcm exceeds VTCM reservation");
_Static_assert((size_t)MAX_PREFILL_B * XB_Q3_STRIDE_BYTES <= VTCM_XB_Q3_ST_SIZE, "xb_q3_st_vtcm exceeds VTCM reservation");
_Static_assert((size_t)MAX_PREFILL_B * XB_Q2G64_STRIDE_BYTES <= VTCM_XB_Q2G64_SIZE, "xb_q2g64_vtcm exceeds VTCM reservation");
_Static_assert((XB_LOHI_STRIDE_BYTES & 127u) == 0u && ((XB_LOHI_STRIDE_BYTES >> 7) & 1u) == 1u, "XB_LOHI_STRIDE_BYTES must be odd multiple of 128B for VTCM bank staggering");
_Static_assert((XB_Q3_STRIDE_BYTES & 127u) == 0u && ((XB_Q3_STRIDE_BYTES >> 7) & 1u) == 1u, "XB_Q3_STRIDE_BYTES must be odd multiple of 128B for VTCM bank staggering");
_Static_assert((XB_Q2G64_STRIDE_BYTES & 127u) == 0u && ((XB_Q2G64_STRIDE_BYTES >> 7) & 1u) == 1u, "XB_Q2G64_STRIDE_BYTES must be odd multiple of 128B for VTCM bank staggering");
_Static_assert(XB_LOHI_STRIDE_BYTES >= 16384u && XB_Q3_STRIDE_BYTES >= 16384u && XB_Q2G64_STRIDE_BYTES >= 16384u, "VTCM prefill activation strides must support cols up to 16384");
static uint16_t g_xb_sc[MAX_PREFILL_B][512]              __attribute__((aligned(128)));
static int32_t  g_xb_sum[MAX_PREFILL_B][512]             __attribute__((aligned(128)));
static uint16_t g_xb_q3_sc[MAX_PREFILL_B][512]           __attribute__((aligned(128)));
static int32_t  g_xb_q3_sum_x7[MAX_PREFILL_B][512]       __attribute__((aligned(128)));
static int32_t  g_xb_q2_sum_x3[MAX_PREFILL_B][512]       __attribute__((aligned(128)));
static uint16_t g_xb_q2g64_sc[MAX_PREFILL_B][512]        __attribute__((aligned(128)));
static int32_t  g_xb_q2g64_sum_even_x3[MAX_PREFILL_B][256] __attribute__((aligned(128)));
static int32_t  g_xb_q2g64_sum_odd_x3[MAX_PREFILL_B][256]  __attribute__((aligned(128)));
static uint8_t  g_prefill_l2[34816u * 1024u] __attribute__((aligned(128)));
static uint32_t g_q4p_tok_lock[Q4P_BIG_MAX_B][16] __attribute__((aligned(128)));
static int8_t   g_x_q2g[4][3072]    __attribute__((aligned(128)));
static uint16_t g_x_q2g_sc_hf[384]  __attribute__((aligned(128)));
static int32_t  g_x_q2g_sum_x3[384] __attribute__((aligned(128)));
static int32_t  g_x_q2g_sum_x7[384] __attribute__((aligned(128)));
static int8_t   g_x_q3_q[2][4][4096]  __attribute__((aligned(128)));
static uint16_t g_x_q3_sc_hf[2][512]  __attribute__((aligned(128)));
static int32_t  g_x_q3_sum_x7[2][512] __attribute__((aligned(128)));
static int32_t  g_x_q2_sum_x3[2][512] __attribute__((aligned(128)));
static int8_t   g_x_q2g64_q[2][4][4096]       __attribute__((aligned(128)));
static uint16_t g_x_q2g64_sc_hf[2][512]       __attribute__((aligned(128)));
static int32_t  g_x_q2g64_sum_even_x3[2][256] __attribute__((aligned(128)));
static int32_t  g_x_q2g64_sum_odd_x3[2][256]  __attribute__((aligned(128)));
static uint8_t g_l2_scratch[768u * 1024u] __attribute__((aligned(128)));
static uint8_t g_udma_init_probe_buf[16u * 1024u] __attribute__((aligned(128)));
_Static_assert(sizeof(g_udma_init_probe_buf) >= (size_t)MAX_WORKERS * 4096u, "g_udma_init_probe_buf must cover 4T x 4KB UDMA init probe");
static float   g_q4_h_streams[8192] __attribute__((aligned(128)));
static float   g_q4_mixed_in[2048]  __attribute__((aligned(128)));
static float   g_q4_shexp_out[2048] __attribute__((aligned(128)));
static float   g_q4_ffn_inj[4];
static float   g_q4_thr_gate[4][2048] __attribute__((aligned(128)));
static float   g_q4_thr_up[4][2048]   __attribute__((aligned(128)));
static float   g_q4_exp_out[16][2048] __attribute__((aligned(128)));
static float   g_q4_exp_w[16];
static float   g_q4p_exp_w[Q4P_BIG_MAX_B][16];
static float   g_q4p_aux_b[Q4P_BIG_MAX_B * 128u] __attribute__((aligned(128)));

#define Q4_DBG_MAX_LAYERS 64u
#define Q4_DBG_MAX_TOKS   4u
#define Q4_DBG_NUM_STAGES 8u
typedef struct {
    uint64_t hash;
    uint32_t first_bits;
    uint32_t _pad;
} qwen4_dbg_entry_t;
_Static_assert(sizeof(qwen4_dbg_entry_t) == 16u, "qwen4_dbg_entry_t ABI size mismatch");

static uint32_t g_q4_dbg_enabled = 0u;
static uint32_t g_q4_dbg_layer = 0u;
static uint32_t g_q4_dbg_tok = 0u;
static qwen4_dbg_entry_t g_q4_dbg_log[Q4_DBG_MAX_LAYERS][Q4_DBG_MAX_TOKS][Q4_DBG_NUM_STAGES];

static __attribute__((noinline)) void q4_dbg_record_u32(
    uint32_t layer, uint32_t tok, uint32_t stage, const uint32_t *words, uint32_t count
) {
    if (layer >= Q4_DBG_MAX_LAYERS || tok >= Q4_DBG_MAX_TOKS || stage >= Q4_DBG_NUM_STAGES) return;
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0u; i < count; i++) {
        uint32_t w = words[i];
        h ^= (uint64_t)(w & 0xffu); h *= 1099511628211ULL;
        h ^= (uint64_t)((w >> 8) & 0xffu); h *= 1099511628211ULL;
        h ^= (uint64_t)((w >> 16) & 0xffu); h *= 1099511628211ULL;
        h ^= (uint64_t)((w >> 24) & 0xffu); h *= 1099511628211ULL;
    }
    g_q4_dbg_log[layer][tok][stage].hash = h;
    g_q4_dbg_log[layer][tok][stage].first_bits = (count > 0u) ? words[0] : 0u;
    g_q4_dbg_log[layer][tok][stage]._pad = count;
}

static inline void q4_dbg_record_f32(
    uint32_t layer, uint32_t tok, uint32_t stage, const float *buf, uint32_t count
) {
    q4_dbg_record_u32(layer, tok, stage, (const uint32_t *)buf, count);
}
static HVX_Vector g_q2k_x_vec[16]    __attribute__((aligned(128)));
static HVX_Vector g_q2k_x_sc[4]      __attribute__((aligned(128)));
static HVX_Vector g_q2k_x_msum[4]    __attribute__((aligned(128)));
static HVX_Vector g_q4k_x_lo[8]      __attribute__((aligned(128)));
static HVX_Vector g_q4k_x_hi[8]      __attribute__((aligned(128)));
static float      g_q4k_x_sc[64]     __attribute__((aligned(128)));
static float      g_q4k_x_msum[64]   __attribute__((aligned(128)));
static int8_t   g_x_lo_l2[2][16u * 1024u] __attribute__((aligned(128)));
static int8_t   g_x_hi_l2[2][16u * 1024u] __attribute__((aligned(128)));
static int8_t   g_x_q8_l2[16u * 1024u]    __attribute__((aligned(128)));
static uint16_t g_x_sc_hf_l2[2][2u * 1024u] __attribute__((aligned(128)));
static float    g_x_sc_f32_l2[2][2u * 1024u] __attribute__((aligned(128)));
static int32_t  g_x_sum_l2[2][2u * 1024u] __attribute__((aligned(128)));

static __attribute__((always_inline)) inline void hvx_store_unaligned(void *ptr, HVX_Vector v) {
    typedef HVX_Vector hvx_u_t __attribute__((aligned(1)));
    *(hvx_u_t *)ptr = v;
}

static __attribute__((always_inline)) inline void hvx_reduce4_qf32_store(
    HVX_Vector a0, HVX_Vector a1, HVX_Vector a2, HVX_Vector a3,
    float *out, uint32_t out_stride, uint32_t t0, uint32_t r
) {
    HVX_VectorPair p0 = Q6_W_vdeal_VVR(a1, a0, -64);
    HVX_Vector s01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0), Q6_V_hi_W(p0));
    HVX_VectorPair p1 = Q6_W_vdeal_VVR(a3, a2, -64);
    HVX_Vector s23 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1), Q6_V_hi_W(p1));
    HVX_VectorPair p2 = Q6_W_vdeal_VVR(s23, s01, -32);
    HVX_Vector s = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p2), Q6_V_hi_W(p2));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 16));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 8));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 4));
    HVX_Vector sf = Q6_Vsf_equals_Vqf32(s);
    union { int32_t i; float f; } o0, o1, o2, o3;
    o0.i = Q6_R_vextract_VR(sf, 0);
    o1.i = Q6_R_vextract_VR(sf, 32);
    o2.i = Q6_R_vextract_VR(sf, 64);
    o3.i = Q6_R_vextract_VR(sf, 96);
    out[(size_t)(t0 + 0u) * out_stride + r] = o0.f;
    out[(size_t)(t0 + 1u) * out_stride + r] = o1.f;
    out[(size_t)(t0 + 2u) * out_stride + r] = o2.f;
    out[(size_t)(t0 + 3u) * out_stride + r] = o3.f;
}

static __attribute__((always_inline)) inline void hvx_reduce4_qf32_store_rem(
    HVX_Vector a0, HVX_Vector a1, HVX_Vector a2, HVX_Vector a3,
    float *out, uint32_t out_stride, uint32_t t0, uint32_t r, uint32_t rem
) {
    HVX_VectorPair p0 = Q6_W_vdeal_VVR(a1, a0, -64);
    HVX_Vector s01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0), Q6_V_hi_W(p0));
    HVX_VectorPair p1 = Q6_W_vdeal_VVR(a3, a2, -64);
    HVX_Vector s23 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1), Q6_V_hi_W(p1));
    HVX_VectorPair p2 = Q6_W_vdeal_VVR(s23, s01, -32);
    HVX_Vector s = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p2), Q6_V_hi_W(p2));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 16));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 8));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 4));
    HVX_Vector sf = Q6_Vsf_equals_Vqf32(s);
    union { int32_t i; float f; } o0, o1, o2, o3;
    o0.i = Q6_R_vextract_VR(sf, 0);
    o1.i = Q6_R_vextract_VR(sf, 32);
    o2.i = Q6_R_vextract_VR(sf, 64);
    o3.i = Q6_R_vextract_VR(sf, 96);
    out[(size_t)(t0 + 0u) * out_stride + r] = o0.f;
    if (rem >= 2u) out[(size_t)(t0 + 1u) * out_stride + r] = o1.f;
    if (rem >= 3u) out[(size_t)(t0 + 2u) * out_stride + r] = o2.f;
    if (rem >= 4u) out[(size_t)(t0 + 3u) * out_stride + r] = o3.f;
}
