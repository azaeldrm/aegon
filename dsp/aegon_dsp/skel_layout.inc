// VTCM memory map, weight layout helpers and job structs.
// Part of aegon_dsp_skel.c, included there in order.

// ============================================================================
// Persistent 4-HVX Thread Pool + 8 MB VTCM Layout
// ============================================================================
// Complete VTCM Memory Map (128B aligned regions; total 3204 KB = ~3.13 MB,
// strictly < 7.5 MB budget and fits even in 4 MB fallback VTCM!):
//   +0 KB    .. +256 KB   (256 KB)  : f16_lut          (65536 x f32)
//   +304 KB  .. +304.5 KB (512 B)   : thr_out_v[0..3]  (4 x 128B reduction/tail scratch)
//   +320 KB  .. +836 KB   (516 KB)  : xb_lohi_vtcm     (32 x 16512B batched Q4 prefill act)
//   +896 KB  .. +898 KB   (2 KB)    : udma_desc_vtcm   (reserved; active descriptors live in DDR)
//   +1024 KB .. +2048 KB  (1024 KB) : udma_buf_vtcm    (4 thr x 2 x 128KB ping-pong tiles;
//                                                       also reused as 1 MB probe target)
//   +2048 KB .. +2564 KB  (516 KB)  : xb_q3_vtcm       (32 x 16512B batched Q3/Q2_G32 prefill act)
//   +2688 KB .. +3204 KB  (516 KB)  : xb_q2g64_vtcm    (32 x 16512B batched Q2_G64 prefill act)
//   Optional striped activation regions (enabled iff vtcm_bytes >= VTCM_STRIPE_END_BYTES):
//   +3264 KB .. +3780 KB  (516 KB)  : xb_lohi_st_vtcm  (32 x 16512B striped Q4 act)
//   +3840 KB .. +4356 KB  (516 KB)  : xb_q3_st_vtcm    (32 x 16512B striped Q3 act)
// ============================================================================
#define VTCM_F16_LUT_OFF       (0u)
#define VTCM_F16_LUT_SIZE      (256u * 1024u)
#define VTCM_THR_OUT_OFF       (304u * 1024u)
#define VTCM_THR_OUT_SIZE      (4u * 128u)
#define VTCM_XB_LOHI_OFF       (320u * 1024u)
#define VTCM_XB_LOHI_SIZE      (32u * 16512u)
#define VTCM_UDMA_DESC_OFF     (896u * 1024u)
#define VTCM_UDMA_DESC_SIZE    (4u * UDMA_DESC_SLOTS_PER_THR * sizeof(udma_desc_slot_t))
#define VTCM_UDMA_BUF_OFF      (1024u * 1024u)
#define VTCM_UDMA_BUF_SIZE     (UDMA_TOTAL_BUF_BYTES)
#define VTCM_XB_Q3_OFF         (2048u * 1024u)
#define VTCM_XB_Q3_SIZE        (32u * 16512u)
#define VTCM_XB_Q2G64_OFF      (2688u * 1024u)
#define VTCM_XB_Q2G64_SIZE     (32u * 16512u)
#define VTCM_TOTAL_USED_BYTES  (VTCM_XB_Q2G64_OFF + VTCM_XB_Q2G64_SIZE)
#define VTCM_XB_LOHI_ST_OFF    (3264u * 1024u)
#define VTCM_XB_LOHI_ST_SIZE   (32u * 16512u)
#define VTCM_XB_Q3_ST_OFF      (3840u * 1024u)
#define VTCM_XB_Q3_ST_SIZE     (32u * 16512u)
#define VTCM_STRIPE_END_BYTES  (VTCM_XB_Q3_ST_OFF + VTCM_XB_Q3_ST_SIZE)
// HMX FP16 region above VTCM_STRIPE_END_BYTES (4360 KB .. 8192 KB = 3832 KB, 2 KB aligned)
#define VTCM_HMX_OFF           (4360u * 1024u)
#define VTCM_HMX_SIZE          (3832u * 1024u)
#define VTCM_HMX_END_BYTES     (VTCM_HMX_OFF + VTCM_HMX_SIZE)

_Static_assert((VTCM_F16_LUT_OFF    & 127u) == 0u, "VTCM f16_lut 128B aligned");
_Static_assert((VTCM_THR_OUT_OFF    & 127u) == 0u, "VTCM thr_out_v 128B aligned");
_Static_assert((VTCM_XB_LOHI_OFF    & 127u) == 0u, "VTCM xb_lohi_vtcm 128B aligned");
_Static_assert((VTCM_UDMA_DESC_OFF  & 127u) == 0u, "VTCM udma_desc_vtcm 128B aligned");
_Static_assert((VTCM_UDMA_BUF_OFF   & 127u) == 0u, "VTCM udma_buf_vtcm 128B aligned");
_Static_assert((VTCM_XB_Q3_OFF      & 127u) == 0u, "VTCM xb_q3_vtcm 128B aligned");
_Static_assert((VTCM_XB_Q2G64_OFF   & 127u) == 0u, "VTCM xb_q2g64_vtcm 128B aligned");
_Static_assert((VTCM_XB_LOHI_ST_OFF & 127u) == 0u, "VTCM xb_lohi_st_vtcm 128B aligned");
_Static_assert((VTCM_XB_Q3_ST_OFF   & 127u) == 0u, "VTCM xb_q3_st_vtcm 128B aligned");
_Static_assert(VTCM_F16_LUT_OFF    + VTCM_F16_LUT_SIZE    <= VTCM_THR_OUT_OFF,    "VTCM overlap: f16_lut -> thr_out");
_Static_assert(VTCM_THR_OUT_OFF    + VTCM_THR_OUT_SIZE    <= VTCM_XB_LOHI_OFF,    "VTCM overlap: thr_out -> xb_lohi");
_Static_assert(VTCM_XB_LOHI_OFF    + VTCM_XB_LOHI_SIZE    <= VTCM_UDMA_DESC_OFF,  "VTCM overlap: xb_lohi -> udma_desc");
_Static_assert(VTCM_UDMA_DESC_OFF  + VTCM_UDMA_DESC_SIZE  <= VTCM_UDMA_BUF_OFF,   "VTCM overlap: udma_desc -> udma_buf");
_Static_assert(VTCM_UDMA_BUF_OFF   + VTCM_UDMA_BUF_SIZE   <= VTCM_XB_Q3_OFF,      "VTCM overlap: udma_buf -> xb_q3");
_Static_assert(VTCM_XB_Q3_OFF      + VTCM_XB_Q3_SIZE      <= VTCM_XB_Q2G64_OFF,   "VTCM overlap: xb_q3 -> xb_q2g64");
_Static_assert(VTCM_XB_Q2G64_OFF   + VTCM_XB_Q2G64_SIZE   <= VTCM_XB_LOHI_ST_OFF, "VTCM overlap: xb_q2g64 -> xb_lohi_st");
_Static_assert(VTCM_XB_LOHI_ST_OFF + VTCM_XB_LOHI_ST_SIZE <= VTCM_XB_Q3_ST_OFF,   "VTCM overlap: xb_lohi_st -> xb_q3_st");
_Static_assert(VTCM_TOTAL_USED_BYTES <= (4u * 1024u * 1024u),                     "VTCM base budget must fit 4 MB fallback");
_Static_assert(VTCM_STRIPE_END_BYTES <  (7u * 1024u * 1024u + 512u * 1024u),      "VTCM striped budget must stay < 7.5 MB");
_Static_assert((VTCM_HMX_OFF & 2047u) == 0u,                                      "VTCM HMX region 2048B aligned");
_Static_assert(VTCM_STRIPE_END_BYTES <= VTCM_HMX_OFF,                             "VTCM overlap: xb_q3_st -> hmx");
_Static_assert(VTCM_HMX_END_BYTES    <= (8u * 1024u * 1024u),                     "VTCM HMX region must fit 8 MB VTCM");

#define MAX_WORKERS 4
#define JOB_KIND_GEMV            0u
#define JOB_KIND_ATTN            1u
#define JOB_KIND_GEGLU_QUANT     2u
#define JOB_KIND_QUANT           3u
#define JOB_KIND_SWIGLU_QUANT    4u
#define JOB_KIND_CONV_SILU       5u
#define JOB_KIND_DELTANET        6u
#define JOB_KIND_Q2K_EXPERTS     7u
#define JOB_KIND_Q4_GEMM_B       8u
#define JOB_KIND_Q2_G32_GEMV     9u
#define JOB_KIND_QUANT_B         10u
#define JOB_KIND_SWIGLU_QB       11u
#define JOB_KIND_CONV_SILU_B     12u
#define JOB_KIND_DELTANET_B      13u
#define JOB_KIND_GEGLU_QB        14u
#define JOB_KIND_ATTN_B          15u
#define JOB_KIND_GEMV_GLU_QUANT  16u
#define JOB_KIND_GEMV_UDMA       17u
#define JOB_KIND_Q2G32_EXPERTS   18u
#define JOB_KIND_NORM_FUSE_B     19u
#define JOB_KIND_F32_GEMM_AB_B   20u
#define JOB_KIND_QKV_NORM_ROPE_B 21u
#define JOB_KIND_F32_GEMV        22u
#define JOB_KIND_HC_SIGMOID_MIX  23u
#define JOB_KIND_NORM_RES_QUANT    24u
#define JOB_KIND_MEMCPY_LIST       25u
#define JOB_KIND_Q3_G32_GEMV       26u
#define JOB_KIND_QUANT_Q3          27u
#define JOB_KIND_Q3_GEMV_GLU_QUANT 28u
#define JOB_KIND_Q3_GEMM_B         29u
#define JOB_KIND_QUANT_Q3_B        30u
#define JOB_KIND_SWIGLU_Q3_B       31u
#define JOB_KIND_GEGLU_Q3_B        32u
#define JOB_KIND_GEGLU_QUANT_Q3    33u
#define JOB_KIND_SWIGLU_QUANT_Q3   34u
#define JOB_KIND_UDMA_PROBE              35u
#define JOB_KIND_Q3_G32_UDMA             36u
#define JOB_KIND_Q2_G32_UDMA             37u
#define JOB_KIND_GEMV_GLU_QUANT_UDMA     38u
#define JOB_KIND_Q3_GEMV_GLU_QUANT_UDMA  39u
#define JOB_KIND_FWHT                    40u
#define JOB_KIND_QUANT_Q2_G32            41u
#define JOB_KIND_QUANT_Q2_G64            42u
#define JOB_KIND_QUANT_MULTI             43u
#define JOB_KIND_Q2_G32_TRUNK_GEMV       44u
#define JOB_KIND_Q2_G64_GEMV             45u
#define JOB_KIND_Q2_GEMV_GLU_QUANT       46u
#define JOB_KIND_Q2_G32_GEMM_B           47u
#define JOB_KIND_Q2_G64_GEMM_B           48u
#define JOB_KIND_QUANT_Q2G32_B           49u
#define JOB_KIND_SWIGLU_Q2G32_B          50u
#define JOB_KIND_GEGLU_Q2G32_B           51u
#define JOB_KIND_QUANT_Q2G64_B           52u
#define JOB_KIND_SWIGLU_Q2G64_B          53u
#define JOB_KIND_GEGLU_Q2G64_B           54u
#define JOB_KIND_QUANT_MULTI_B           55u
#define JOB_KIND_SWIGLU_MULTI_B          56u
#define JOB_KIND_GEGLU_MULTI_B           57u
#define JOB_KIND_SWIGLU_QUANT_Q2G32      58u
#define JOB_KIND_GEGLU_QUANT_Q2G32       59u
#define JOB_KIND_SWIGLU_QUANT_Q2G64      60u
#define JOB_KIND_GEGLU_QUANT_Q2G64       61u
#define JOB_KIND_SWIGLU_MULTI            62u
#define JOB_KIND_GEGLU_MULTI             63u
#define JOB_KIND_Q2G64_EXPERTS           64u
#define JOB_KIND_Q4_GEMM_B_UDMA          65u
#define JOB_KIND_Q3_GEMM_B_UDMA          66u
#define JOB_KIND_Q4_GEMM_GLU_QUANT_B     67u
#define JOB_KIND_Q4_GEMM_GLU_QUANT_B_UDMA 68u
#define JOB_KIND_Q3_GEMM_GLU_QUANT_B     69u
#define JOB_KIND_Q3_GEMM_GLU_QUANT_B_UDMA 70u
#define JOB_KIND_HC_SIGMOID_MIX_B        71u
#define JOB_KIND_Q2G32_EXPERTS_BATCH     72u
#define JOB_KIND_Q2G64_EXPERTS_BATCH     73u
#define JOB_KIND_Q2G_MOE_ROWS_B          74u
#define JOB_KIND_Q4_MOE_REDUCE_B         75u
#define JOB_KIND_STEP_LINK_SYNC          76u
#define JOB_KIND_F32_GEMV_UDMA           78u
#define JOB_KIND_HC_NORM_QUANT           79u
#define JOB_KIND_Q4_STRIPE_QUANT_B       80u
#define JOB_KIND_Q4_STRIPE_GEMM_B        81u
#define JOB_KIND_Q4_STRIPE_GEMM_B_UDMA   82u
#define JOB_KIND_Q3_STRIPE_QUANT_B       83u
#define JOB_KIND_Q3_STRIPE_GEMM_B        84u
#define JOB_KIND_Q3_STRIPE_GEMM_B_UDMA   85u
#define JOB_KIND_Q4_STRIPE_GLU_B         86u
#define JOB_KIND_Q4_STRIPE_GLU_B_UDMA    87u
#define JOB_KIND_Q3_STRIPE_GLU_B         88u
#define JOB_KIND_Q3_STRIPE_GLU_B_UDMA    89u
#define JOB_KIND_Q4_GATHER_ROWS          90u
#define JOB_KIND_MTP_SHORTLIST_STATS     91u
#define JOB_KIND_QUANT_Q8                92u
#define JOB_KIND_Q8_GEMV                 93u
#define JOB_KIND_Q8_GEMV_UDMA            94u
#define JOB_KIND_Q8_CLUSTER256           95u
#define JOB_KIND_Q8_CLUSTER256_UDMA      96u
#define JOB_KIND_Q34_EXPERTS             97u
#define JOB_KIND_Q34_EXPERTS_BATCH       98u
#define JOB_KIND_Q34_MOE_ROWS_B          99u
#define JOB_KIND_HVX_SETTLE              100u
#define JOB_KIND_SHORTCONV               101u
#define JOB_KIND_Q3G32_EXPERTS           102u
#define JOB_KIND_MIXED_AEGON_EXPERTS     103u
#define JOB_KIND_Q3G32_EXPERTS_BATCH     104u
#define JOB_KIND_MIXED_AEGON_EXPERTS_BATCH 105u
#define JOB_KIND_HMX_PACK_ACT            106u
#define JOB_KIND_HMX_Q4_GEMM_B           107u
#define JOB_KIND_HMX_BENCH_WEXP          108u
#define JOB_KIND_HMX_BENCH_OUTCVT        109u
#define JOB_KIND_GEGLU_F32_B             110u
#define JOB_KIND_HMX_ATTN_PACK_Q         111u
#define JOB_KIND_HMX_ATTN_EXP_K          112u
#define JOB_KIND_HMX_ATTN_SOFTMAX        113u
#define JOB_KIND_HMX_ATTN_EXP_V          114u
#define JOB_KIND_HMX_ATTN_ACC_O          115u
#define JOB_KIND_HMX_FUSED_GU_GEGLU      116u
#define JOB_KIND_HMX_FUSED_RESCALE_ACT   117u
#define JOB_KIND_HMX_ATTN_SCAN_SC        118u

// 2-bit per-projection weight dtype encoding (in LayerDesc::mat_dtypes)
#define MAT_DTYPE_Q4_G32 0u
#define MAT_DTYPE_Q3_G32 1u
#define MAT_DTYPE_Q2_G32 2u
#define MAT_DTYPE_Q2_G64 3u
// Reserved for future Q8_G32 MTP drafter weights (outside 2-bit LayerDesc bitfield)
#define MAT_DTYPE_Q8_G32 4u

// 6-bit activation quantization format bitmask (bits 0..3 = plain, bits 4..5 = word-striped)
#define QMASK_Q4        (1u << 0)
#define QMASK_Q3        (1u << 1)
#define QMASK_Q2_G32    (1u << 2)
#define QMASK_Q2_G64    (1u << 3)
#define QMASK_Q4_STRIPE (1u << 4)
#define QMASK_Q3_STRIPE (1u << 5)

// Per-matrix word-striped bit packed in LayerDesc::mat_dtypes bits [28:20] (bit 20 + slot).
#define MAT_STRIPE_BIT_BASE 20u
#define MAT_STRIPE_MASK_ALL (0x1ffu << MAT_STRIPE_BIT_BASE)
static inline uint32_t mat_is_striped(uint32_t mat_dtypes, uint32_t slot) {
    return (mat_dtypes >> (MAT_STRIPE_BIT_BASE + slot)) & 1u;
}
static inline uint32_t qmask_for_mat(uint32_t dtype, uint32_t striped) {
    if (striped) {
        if (dtype == MAT_DTYPE_Q4_G32) return QMASK_Q4_STRIPE;
        if (dtype == MAT_DTYPE_Q3_G32) return QMASK_Q3_STRIPE;
    }
    return 1u << (dtype & 3u);
}

typedef struct {
    int8_t   *q4_lo;
    int8_t   *q4_hi;
    uint16_t *q4_sc_hf;
    float    *q4_sc_f32;
    int32_t  *q4_sum_x8;
    int8_t   *q3[4];
    uint16_t *q3_sc_hf;
    int32_t  *q3_sum_x7;
    int32_t  *q2_sum_x3;
    int8_t   *q2g64[4];
    uint16_t *q2g64_sc_hf;
    int32_t  *q2g64_sum_e;
    int32_t  *q2g64_sum_o;
} q2_glu_dst_t;

typedef struct {
    float *gate_io;          // [batch, cols] in-place GeGLU destination (128B aligned)
    const float *up_src;     // [batch, cols] f32 up / PLE input
    uint32_t batch;
    uint32_t cols;
} geglu_f32_job_t;

typedef struct {
    const float *src;
    float *dst;
    uint32_t cols;
    uint32_t batch;
    uint32_t had_log2;
} fwht_job_t;

typedef struct {
    const uint8_t *qs_all;
    const uint16_t *sc_all;
    uint32_t rows;
    uint32_t cols;
    float *out;
    uint32_t row_stride;
    uint32_t udma_mode;      // 0=l2fetch, 1=UDMA src_bypass=1, 2=UDMA src_bypass=0
    uint32_t udma_tile_cap;  // 0 => UDMA_DEFAULT_TILE_CAP (64)
    uint32_t top2_mode;      // 0=write out[rows], 1=reduce top-2 into g_ctx.thr_top2[tid][0]
    volatile uint32_t udma_status;
    volatile uint32_t udma_flags;
} gemv_job_t;

typedef struct {
    const uint8_t *gate_qs;
    const uint16_t *gate_sc;
    const uint8_t *up_qs;
    const uint16_t *up_sc;
    uint32_t rows;
    uint32_t cols;
    uint32_t is_silu;        // 0=GeGLU (Gemma 4), 1=SwiGLU (Qwen3.5/Qwen4)
    uint32_t dst_dtype;      // 0=Q4_G32, 1=Q3_G32, 2=Q2_G32, 3=Q2_G64
    uint32_t dst_had_log2;   // 0, 6 (B=64), or 7 (B=128)
    q2_glu_dst_t dst;
    uint32_t batch;
    uint32_t dst_t_off;
    uint32_t dst_striped;
    uint32_t dst_b1_plain;
    uint32_t udma_mode;
    volatile uint32_t udma_status;
    volatile uint32_t udma_flags;
} gemv_glu_job_t;

typedef struct {
    const uint8_t *lo2_all;
    const uint8_t *hi1_all;
    const uint16_t *sc_all;
    uint32_t rows;
    uint32_t cols;
    float *out;
    uint32_t udma_mode;      // 0=l2fetch, 1=UDMA src_bypass=1, 2=UDMA src_bypass=0
    uint32_t udma_tile_cap;  // 0 => UDMA_DEFAULT_TILE_CAP (64)
    volatile uint32_t udma_status;
    volatile uint32_t udma_flags;
} q3_g32_job_t;

typedef struct {
    const uint8_t *gate_lo2;
    const uint8_t *gate_hi1;
    const uint16_t *gate_sc;
    const uint8_t *up_lo2;
    const uint8_t *up_hi1;
    const uint16_t *up_sc;
    uint32_t rows;
    uint32_t cols;
    uint32_t is_silu;
    uint32_t dst_dtype;
    uint32_t dst_had_log2;
    q2_glu_dst_t dst;
    uint32_t batch;
    uint32_t dst_t_off;
    uint32_t dst_striped;
    uint32_t dst_b1_plain;
    uint32_t udma_mode;
    volatile uint32_t udma_status;
    volatile uint32_t udma_flags;
} q3_gemv_glu_job_t;

typedef struct {
    const uint8_t *gate_qs;
    const uint16_t *gate_sc;
    const uint8_t *up_qs;
    const uint16_t *up_sc;
    uint32_t rows;
    uint32_t cols;
    uint32_t is_g64;         // 0=Q2_G32, 1=Q2_G64
    uint32_t is_silu;
    uint32_t dst_dtype;
    uint32_t dst_had_log2;
    q2_glu_dst_t dst;
} q2_gemv_glu_job_t;

typedef struct {
    const uint8_t *lo2_all;
    const uint8_t *hi1_all;
    const uint16_t *sc_all;
    uint32_t rows;
    uint32_t cols;
    uint32_t batch;
    float *out;
    uint32_t udma_mode;      // 0=l2fetch, 1=UDMA src_bypass=1, 2=UDMA src_bypass=0
    uint32_t udma_tile_cap;  // 0 => UDMA_DEFAULT_TILE_CAP (64)
    volatile uint32_t udma_status;
    volatile uint32_t udma_flags;
} q3_gemm_batch_job_t;

typedef struct {
    const float *q_buf;
    const float *kv_k_base;
    const float *kv_v_base;
    const float *gate_buf;   // optional (NULL for Gemma 4; sigmoid output gate for Qwen3.5)
    float *attn_out;
    float *scores_base;      // 4 * 64KB per-thread scores scratch
    float attn_scale;        // 1.0 for Gemma 4; 1/sqrt(hd) for Qwen3.5
    uint32_t n_heads;
    uint32_t n_kv;
    uint32_t hd;
    uint32_t kv_stride;
    uint32_t kv_capacity;
    uint32_t is_sliding;
    uint32_t start_pos;
    uint32_t seq_len;
    uint32_t batch;          // for JOB_KIND_ATTN_B (1..MAX_PREFILL_B)
    uint32_t pos0;           // starting token position for JOB_KIND_ATTN_B
    uint32_t sliding_window; // attention window for sliding layers (0 => full causal)
    uint32_t kv_fmt;         // KV_FMT_F32(0) token-major, KV_FMT_F16(1) Vhf head-major, KV_FMT_Q8(2) Q8_G32 head-major
    const float *head_gate_buf; // optional [batch, head_gate_stride] raw gate logits (per-head sigmoid)
    uint32_t head_gate_stride;  // stride in floats between tokens (e.g. 64u)
} attn_job_t;

typedef struct {
    const float *bcx_in;          // [batch, 3 * hs] (B[hs], C[hs], x[hs])
    const float *conv_w_t;        // [kernel, hs] transposed conv weight (oldest j=0 .. current j=k-1)
    float       *conv_hist;       // [(kernel - 1), hs] history (oldest first), updated in place
    float       *y_out;           // [batch, hs]
    uint32_t     hs;              // hidden_size (multiple of 32, <= 4096)
    uint32_t     kernel;          // 2..=8 (LFM2.5 = 3, LFM3 = 7)
    uint32_t     batch;           // 1..=32
    float       *snap_conv_base;  // NULL or snap_buf + L->snap_conv_off
    uint32_t     snap_stride_f32; // snap_step_stride / 4
} shortconv_job_t;

typedef struct {
    const float *src0;       // gate_buf (or x for JOB_KIND_QUANT / QUANT_B)
    const float *src1;       // up_buf (for JOB_KIND_GEGLU_QUANT / SWIGLU_QUANT / SWIGLU_QB)
    uint32_t cols;
    uint32_t batch;          // for batched quant jobs (1..MAX_PREFILL_B)
    uint32_t had_log2;       // 0, 6 (B=64), or 7 (B=128)
    uint32_t qmask;          // QMASK_* bitmask for multi-format quantizers
} quant_job_t;

typedef struct {
    const float *qkv_in;
    const float *conv_w;     // [qkv_dim * 4]
    float *conv_hist;        // [3 * qkv_dim]
    float *conv_out;         // [qkv_dim] (or in-place qkv_b[batch * qkv_dim] for CONV_SILU_B)
    uint32_t qkv_dim;
    uint32_t batch;          // for batched Conv1D+SiLU
    float *snap_conv_base;   // NULL when disabled; else slot 0 conv_hist base for speculative verify
    uint32_t snap_conv_stride_f32;
} conv_job_t;

typedef struct {
    const float *q_all;
    const float *k_all;
    const float *v_all;
    const float *z_all;
    const float *alpha;
    const float *beta_raw;
    const float *ssm_a;
    const float *ssm_dt_bias;
    const float *ssm_norm;
    float *s_state;          // [n_v_heads * d_k * d_v] (128B aligned)
    float *y_out;            // [n_v_heads * d_v] (or [batch * z_stride] for DELTANET_B)
    uint32_t n_k_heads;
    uint32_t n_v_heads;
    uint32_t d_k;
    uint32_t d_v;
    float eps;
    uint32_t use_sigmoid_gate;
    uint32_t batch;
    uint32_t qkv_stride;
    uint32_t z_stride;
    uint32_t ab_stride;
    float *snap_s_base;      // NULL when disabled; else slot 0 s_state base for speculative verify
    uint32_t snap_s_stride_f32;
} deltanet_job_t;

typedef struct {
    uint32_t top_k;
    uint32_t hs;
    uint32_t inter;
    uint32_t gate_bytes;
    uint32_t up_bytes;
    uint32_t gate_is_q4k;
    uint32_t up_is_q4k;
    uint32_t down_is_q4k;
    uint32_t exps_had_log2;  // 0, 6 (B=64), or 7 (B=128) for rotated Q2_G32 MoE experts
    uint32_t exp_dsp_va[16];
    float    top_w[16];
    uint8_t  exp_slot[16];   // canonical rank k in 0..total_top_k-1
    float   *exp_out_base;   // [16][hs] canonical per-slot down outputs
    float   *exp_w_base;     // [16] canonical per-slot routing weights
    float   *thr_out[4];     // legacy/scratch
} q2k_experts_job_t;

typedef struct {
    const uint8_t *qs_all;
    const uint16_t *sc_all;
    uint32_t rows;
    uint32_t cols;
    uint32_t batch;          // 1..32 tokens processed in parallel per weight-row stream!
    float *out;              // [batch * rows]
    uint32_t udma_mode;      // 0=l2fetch, 1=UDMA src_bypass=1, 2=UDMA src_bypass=0
    uint32_t udma_tile_cap;  // 0 => UDMA_DEFAULT_TILE_CAP (64)
    uint32_t top2_mode;      // 0=write out[batch*rows], 1=reduce top-2 into g_ctx.thr_top2[tid][0..batch]
    volatile uint32_t udma_status;
    volatile uint32_t udma_flags;
} q4_gemm_batch_job_t;
