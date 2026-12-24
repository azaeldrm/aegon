// More job structs, the global context `g_ctx`, and the debug log.
// Part of aegon_dsp_skel.c, included there in order.

typedef struct {
    const uint8_t *qs_all;
    const uint16_t *sc_all;
    uint32_t rows;
    uint32_t cols;
    float *out;
    uint32_t udma_mode;      // 0=l2fetch, 1=UDMA src_bypass=1, 2=UDMA src_bypass=0
    uint32_t udma_tile_cap;  // 0 => UDMA_DEFAULT_TILE_CAP (64)
    volatile uint32_t udma_status;
    volatile uint32_t udma_flags;
} q2_g32_job_t;

// 4-thread fused post_norm + residual + [layer_scalar] + next pre_norm + direct VTCM quant
typedef struct {
    float *h_b;              // [batch * hs] (in/out)
    const float *add_src;    // optional [batch * hs] to norm (if post_nw) and add into h_b
    const float *post_nw;    // optional [hs] RMSNorm weight applied to add_src before adding to h_b
    const float *pre_nw;     // optional [hs] RMSNorm weight applied to updated h_b before quant
    float *norm_out;         // optional [batch * hs] save normalized pre-norm output (e.g. for DeltaNet alpha/beta)
    float eps;
    float layer_scalar;      // applied to h_b if != 1.0f
    uint32_t batch;
    uint32_t cols;           // hs (multiple of 256)
    uint32_t do_quant;       // 0=none, else QMASK_* bitmask (Q4=1, Q3=2, Q2_G32=4, Q2_G64=8)
    uint32_t had_log2;       // 0, 6 (B=64), or 7 (B=128)
} norm_fuse_job_t;

// 4-thread row-outer x4 F32 GEMM for Qwen3.5 prefill alpha & beta (32x less L2 traffic!)
typedef struct {
    const float *w_alpha;    // [n_vh * hs]
    const float *w_beta;     // [n_vh * hs]
    const float *x_b;        // [batch * hs]
    float *alpha_out;        // [batch * out_stride]
    float *beta_out;         // [batch * out_stride]
    uint32_t n_vh;
    uint32_t hs;
    uint32_t batch;
    uint32_t out_stride;     // 64
} f32_gemm_ab_job_t;

// 4-thread HVX Q/K/V head norm + vectorized RoPE + direct KV cache write for prefill
typedef struct {
    uint32_t mode;           // 0 = Gemma 4 (separate q_b/k_b/v_b), 1 = Qwen3.5 (packed qkv_b -> q_out/gate_out)
    float *q_src;            // mode 0: in-place q_b [B*n_heads*hd]; mode 1: packed qkv_b [B*n_heads*2*hd]
    float *q_dst;            // mode 1 only: q_buf_b [B*n_heads*hd]
    float *gate_dst;         // mode 1 only: z_b [B*n_heads*hd]
    float *k_src;            // NULL if is_kv_shared; else k_b [B*n_kv*hd] (normed in-place when kv_fmt != KV_FMT_F32)
    float *v_src;            // NULL if is_kv_shared; else v_b [B*n_kv*hd] (normed in-place when kv_fmt != KV_FMT_F32)
    const float *q_nw;       // [hd]
    const float *k_nw;       // [hd]
    const float *cos_base;   // mode 0: [B * rope_stride]; mode 1: aux_all [B * 128]
    const float *sin_base;   // mode 0: [B * rope_stride]; mode 1: unused (cos_t + 64)
    void *kv_k_base;         // float* (F32), uint16_t* (F16), or int8_t*+sc (Q8)
    void *kv_v_base;         // float* (F32), uint16_t* (F16), or int8_t*+sc (Q8)
    float eps;
    uint32_t batch;
    uint32_t n_heads;
    uint32_t n_kv;
    uint32_t hd;
    uint32_t rotary_dim;     // hd for Gemma 4; rotary_dim for Qwen3.5
    uint32_t rope_stride;    // 128 or 256 for Gemma 4; 128 for Qwen3.5
    uint32_t kv_stride;      // n_kv * hd
    uint32_t kv_capacity;
    uint32_t is_sliding;
    uint32_t pos0;
    uint32_t kv_fmt;         // KV_FMT_F32(0), KV_FMT_F16(1), KV_FMT_Q8(2)
} qkv_norm_rope_job_t;

// 4-thread decode fused [post_norm+res+lsc] + [pre_norm] + direct Q8_G32 quant (ZERO extra barriers!)
typedef struct {
    float *h;                // [cols] in/out residual stream (128B aligned)
    const float *add_src;    // optional [cols] delta (only used in workers when pre_nw == NULL)
    const float *post_nw;    // optional [cols] post_norm weight (only used in workers when pre_nw == NULL)
    const float *pre_nw;     // optional [cols] pre_norm weight applied to h before quant
    float *norm_out;         // optional [cols] save pre_norm(h) (for Qwen3.5 DeltaNet alpha/beta)
    float inv_post;          // precomputed 1/sqrt(mean(add_src^2)+eps)
    float inv_pre;           // precomputed 1/sqrt(mean(h^2)+eps)
    float layer_scalar;      // applied to h in worker when pre_nw == NULL && layer_scalar != 1.0f
    uint32_t cols;           // hs (multiple of 256)
    uint32_t quant_mode;     // QMASK_* bitmask (Q4=1, Q3=2, Q2_G32=4, Q2_G64=8)
    uint32_t had_log2;       // 0, 6 (B=64), or 7 (B=128)
} norm_res_quant_job_t;

// 4-thread 2-row interleaved HVX F32 GEMV (for Qwen4 router_f32 / beta_alpha & Qwen3.5 decode alpha/beta)
typedef struct {
    const float *mat0;
    const float *mat1;       // optional second matrix (same rows/cols/x -> 1 barrier for alpha+beta!)
    const float *x;
    float *out0;
    float *out1;
    uint32_t rows;
    uint32_t cols;
} f32_gemv_job_t;

// 4-thread HVX Hyper-Connection sigmoid mix (kills 655k scalar expf@plt/tok on Qwen4!)
typedef struct {
    const float *up_buf;     // [batch * hc * hs]
    const float *hc_norm_buf;// [batch * hc * hs]
    float *mixed_out;        // [batch * hs]
    uint32_t hs;
    uint32_t hc;
    uint32_t batch;
    float inv_hc;
} hc_sigmoid_mix_job_t;

#define Q4_PREFILL_MAX_B    32u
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
    const uint8_t *q3g_table; // mixed G32+Q3 pre-quantized table (stride 2688 B)
    float *exp_out_b;        // [batch][top_k][hs] canonical buffer (or NULL for direct fallback)
    float *exp_w_b;          // [batch][16] canonical weights
    float *shexp_out_b;      // only used when exp_out_b == NULL
    volatile uint32_t next_group;
} q2g_experts_batch_job_t;

typedef struct {
    const uint8_t *qs_all;
    const uint8_t *hi1_all;  // non-NULL when is_g64 == 2u (Q3_G32)
    const uint16_t *sc_all;
    uint32_t rows;
    uint32_t cols;
    uint32_t m;
    uint32_t is_g64;         // 0 = Q2_G32, 1 = Q2_G64, 2 = Q3_G32
    const void *views;       // q2g32_act_view_t[4] or q2g64_act_view_t[4]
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
} hc_norm_quant_job_t;

typedef struct {
    void *vtcm_base;
    uint32_t vtcm_bytes;
    int initialized;

    // VTCM-resident arrays (318 GB/s SRAM, all 128-byte aligned):
    float *f16_lut;          // 256 KB (fallback for small tail)
    int8_t *x_lo;            // 16 KB (lower 16 bytes of each 32-el group)
    int8_t *x_hi;            // 16 KB (upper 16 bytes of each 32-el group)
    int8_t *x_q8;            // 16 KB (linear signed int8 activation for Q8_G32 GEMV)
    uint16_t *x_sc_hf;       // 2 KB (f16 activation scales, padded to multiple of 64)
    float *x_sc_f32;         // 4 KB (f32 activation scales)
    int32_t *x_sum_x8;       // 4 KB (8 * sum(x_q) per 32-el group, padded to multiple of 64)
    float *thr_out_v[4];     // 4 * 128B per-thread HVX reduction scratch in VTCM
    int8_t *xb_lohi_vtcm;    // Interleaved [lo_0, hi_0, ...] bank-staggered: MAX_PREFILL_B * 16512 B (516 KB) @ +320 KB!
    int8_t *xb_q3_vtcm;      // Quarter-packed Q3_G32/Q2_G32 prefill VTCM: MAX_PREFILL_B * 16512 B (516 KB) @ +2048 KB!
    int8_t *xb_q2g64_vtcm;   // Quarter-packed Q2_G64 prefill VTCM: MAX_PREFILL_B * 16512 B (516 KB) @ +2688 KB!
    int8_t *xb_lohi_st_vtcm; // Word-striped Q4 act VTCM: MAX_PREFILL_B * 16512 B (516 KB) @ +3264 KB (NULL if VTCM < 4.5 MB)
    int8_t *xb_q3_st_vtcm;   // Word-striped Q3 act VTCM: MAX_PREFILL_B * 16512 B (516 KB) @ +3840 KB (NULL if VTCM < 4.5 MB)
    udma_desc_slot_t *udma_desc_vtcm; // 4 threads * 16 slots * 32B in DDR pool (64B aligned)
    uint8_t *udma_buf_vtcm;  // 4 threads * 2 ping-pong * 128 KB in VTCM @ +1024 KB (128B aligned)
    uint32_t act_bank;       // ping-pong bank 0/1 for race-free fused Q4 GEMV+GLU+Quant
    uint32_t q3_act_bank;    // ping-pong bank 0/1 for race-free fused Q3/Q2_G32 GEMV+GLU+Quant
    uint32_t q2g64_act_bank; // ping-pong bank 0/1 for race-free fused Q2_G64 GEMV+GLU+Quant
    int8_t *x_q3[4];         // Active Q3_G32 / Q2_G32 quarter-packed activation pointers (cols up to 16384)
    uint16_t *x_q3_sc_hf;    // Active Q3_G32 / Q2_G32 f16(0.5 * x_scale)
    int32_t *x_q3_sum_x7;    // Active Q3_G32 7 * sum(x_q)
    int32_t *x_q2_sum_x3;    // Active Q2_G32 3 * sum(x_q)
    int8_t *x_q2g64[4];      // Active Q2_G64 quarter-packed activation pointers (16B/64-el group, cols up to 16384)
    uint16_t *x_q2g64_sc_hf; // Active Q2_G64 f16(0.5 * x_scale) per 32-el group
    int32_t *x_q2g64_sum_even_x3; // Active Q2_G64 3 * sum(x_q[2*G])
    int32_t *x_q2g64_sum_odd_x3;  // Active Q2_G64 3 * sum(x_q[2*G+1])

    uint32_t n_threads;
    uint32_t worker_tids[MAX_WORKERS];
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
    const void *step_link_mem;
    hc_norm_quant_job_t hc_nq_job;
    aegon_top2_t thr_top2[MAX_WORKERS][AEGON_TOP2_MAX_B];
    struct {
        const uint8_t  *qs_all;
        const uint16_t *sc_all;
        const uint32_t *row_ids;
        uint32_t n_ids;
        uint32_t vocab_rows;
        uint32_t cols;
        uint32_t layout; // 0 = legacy Q4_G32, 1 = word-striped Q4_G32
        float *out;
    } q4_gather_job;
    struct {
        const float *vals;
        uint32_t count;
        uint32_t mode; // 0 = top2/argmax, 1 = sum_exp(v - best_val) for v - best_val > -20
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
// 32-token batched prefill activation buffers: interleaved [lo_0, hi_0, ...] with odd 129*128B stride (bank-staggered!)
// in 8 MB VTCM (32 * 16512 = 516 KB @ +320 KB, supports cols up to 16384 incl. Gemma 4 E2B double-wide MLP 12288!),
// while compact per-group scales/sums (96 KB) stay L1D/L2-cached!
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
static uint16_t g_xb_q3_sc[MAX_PREFILL_B][512]           __attribute__((aligned(128))); // f16(0.5 * x_scale) for batched Q3_G32/Q2_G32
static int32_t  g_xb_q3_sum_x7[MAX_PREFILL_B][512]       __attribute__((aligned(128))); // 7 * sum(x_q) for batched Q3_G32
static int32_t  g_xb_q2_sum_x3[MAX_PREFILL_B][512]       __attribute__((aligned(128))); // 3 * sum(x_q) for batched Q2_G32
static uint16_t g_xb_q2g64_sc[MAX_PREFILL_B][512]        __attribute__((aligned(128))); // f16(0.5 * x_scale) for batched Q2_G64
static int32_t  g_xb_q2g64_sum_even_x3[MAX_PREFILL_B][256] __attribute__((aligned(128)));
static int32_t  g_xb_q2g64_sum_odd_x3[MAX_PREFILL_B][256]  __attribute__((aligned(128)));
// 13.5 MiB L2/DDR-cached batched prefill activation scratchpad:
// fits B=128 across Gemma 4 E4B (12.5 MiB) and E2B double-wide (13.5 MiB) via phase + o_b/mlp_o_b aliasing,
// and B=32 canonical [B=32][top_k=16][hs=2048] f32 MoE reduction (5.75 MiB).
static uint8_t  g_prefill_l2[13824u * 1024u] __attribute__((aligned(128)));
// Q2_G32 / Q3_G32 shared quarter-packed activation buffers (cols up to 12288 -> 4 quarters x 3072 B):
static int8_t   g_x_q2g[4][3072]    __attribute__((aligned(128)));
static uint16_t g_x_q2g_sc_hf[384]  __attribute__((aligned(128))); // f16(0.5 * x_scale) for exact (2*dot - {3,7}*sum) HVX path!
static int32_t  g_x_q2g_sum_x3[384] __attribute__((aligned(128))); // 3 * sum(x_q) per 32-el group!
static int32_t  g_x_q2g_sum_x7[384] __attribute__((aligned(128))); // 7 * sum(x_q) per 32-el group (shared with Q3_G32 experts)!
// Q3_G32 / Q2_G32 ping-pong quarter-packed activation banks (cols up to 16384 -> 2 * 4 * 4096 B, 100% L2-resident):
static int8_t   g_x_q3_q[2][4][4096]  __attribute__((aligned(128)));
static uint16_t g_x_q3_sc_hf[2][512]  __attribute__((aligned(128))); // f16(0.5 * x_scale)
static int32_t  g_x_q3_sum_x7[2][512] __attribute__((aligned(128))); // 7 * sum(x_q) per 32-el group!
static int32_t  g_x_q2_sum_x3[2][512] __attribute__((aligned(128))); // 3 * sum(x_q) per 32-el group!
// Q2_G64 ping-pong quarter-packed activation banks (cols up to 16384 -> 2 * 4 * 4096 B, 100% L2-resident):
static int8_t   g_x_q2g64_q[2][4][4096]       __attribute__((aligned(128)));
static uint16_t g_x_q2g64_sc_hf[2][512]       __attribute__((aligned(128)));
static int32_t  g_x_q2g64_sum_even_x3[2][256] __attribute__((aligned(128)));
static int32_t  g_x_q2g64_sum_odd_x3[2][256]  __attribute__((aligned(128)));
// 768 KB L1D+L2-cached activation scratchpad for scalar+HVX ops (avoids scalar->VTCM uncached stalls!).
static uint8_t g_l2_scratch[768u * 1024u] __attribute__((aligned(128)));
// Dedicated 16 KB DDR buffer for op_init bounded UDMA self-probe (cleaned via dccleaninva before DMA).
static uint8_t g_udma_init_probe_buf[16u * 1024u] __attribute__((aligned(128)));
_Static_assert(sizeof(g_udma_init_probe_buf) >= (size_t)MAX_WORKERS * 4096u, "g_udma_init_probe_buf must cover 4T x 4KB UDMA init probe");
// Persistent Qwen4 L2 state kept hot on Hexagon across fused Method 8 / Method 9 calls:
static float   g_q4_h_streams[8192] __attribute__((aligned(128)));
static float   g_q4_mixed_in[2048]  __attribute__((aligned(128)));
static float   g_q4_shexp_out[2048] __attribute__((aligned(128)));
static float   g_q4_ffn_inj[4];
static float   g_q4_thr_gate[4][2048] __attribute__((aligned(128)));
static float   g_q4_thr_up[4][2048]   __attribute__((aligned(128)));
static float   g_q4_exp_out[16][2048] __attribute__((aligned(128)));
static float   g_q4_exp_w[16];
static float   g_q4p_exp_w[Q4_PREFILL_MAX_B][16];
static float   g_q4p_aux_b[Q4_PREFILL_MAX_B * 128u] __attribute__((aligned(128)));

// Optional phone-side per-layer / per-stage bit-exact debug probe (OFF by default, zero cost when off).
// Stages: 0=hc_attn_mixed, 1=sublayer_out, 2=post_attn_h, 3=hc_ffn_mixed, 4=router_out, 5=shexp_out, 6=post_moe_h.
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
// Pre-quantized Q2_K & Q4_K activation buffers for mixed_in (cols=2048 -> 4 Q2K pairs / 8 Q4K sbs):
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

// Transposed 17-op horizontal reduction of 4 QF32 accumulators (tokens t0..t0+3 for row r).
// Uses vdeal(-64) + vdeal(-32) + vror(16,8,4) -> exact bit-identical reduction tree to hvx_reduce_qf32_scalar!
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

// Tail-safe transposed horizontal reduction storing ONLY `rem` (1..4) outputs starting at t0.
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
