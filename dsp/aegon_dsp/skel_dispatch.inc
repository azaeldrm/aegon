static void dispatch_q4_gemv(const uint8_t *qs_all, const uint16_t *sc_all, uint32_t rows, uint32_t cols, uint32_t row_stride, float *out) {
    g_ctx.job_kind = JOB_KIND_GEMV;
    g_ctx.job.qs_all = qs_all;
    g_ctx.job.sc_all = sc_all;
    g_ctx.job.rows = rows;
    g_ctx.job.cols = cols;
    g_ctx.job.row_stride = row_stride;
    g_ctx.job.udma_mode = 0u;
    g_ctx.job.udma_tile_cap = UDMA_DEFAULT_TILE_CAP;
    g_ctx.job.top2_mode = 0u;
    g_ctx.job.has_out_scale = 0u;
    g_ctx.job.out_scale = 1.0f;
    g_ctx.job.udma_status = 0u;
    g_ctx.job.udma_flags = 0u;
    g_ctx.job.out = out;
    dispatch_current_job();
}

static void dispatch_q4_gemv_udma(
    const uint8_t *qs_all, const uint16_t *sc_all, uint32_t rows, uint32_t cols,
    uint32_t row_stride, float *out, uint32_t udma_mode, uint32_t tile_cap,
    uint32_t *out_dm_status, uint32_t *out_sw_flags
) {
    g_ctx.job_kind = JOB_KIND_GEMV_UDMA;
    g_ctx.job.qs_all = qs_all;
    g_ctx.job.sc_all = sc_all;
    g_ctx.job.rows = rows;
    g_ctx.job.cols = cols;
    g_ctx.job.row_stride = row_stride;
    g_ctx.job.udma_mode = udma_mode;
    g_ctx.job.udma_tile_cap = tile_cap ? tile_cap : UDMA_DEFAULT_TILE_CAP;
    g_ctx.job.top2_mode = 0u;
    g_ctx.job.has_out_scale = 0u;
    g_ctx.job.out_scale = 1.0f;
    g_ctx.job.udma_status = 0u;
    g_ctx.job.udma_flags = 0u;
    g_ctx.job.out = out;
    dispatch_current_job();
    if (out_dm_status) *out_dm_status |= g_ctx.job.udma_status;
    if (out_sw_flags)  *out_sw_flags  |= g_ctx.job.udma_flags;
}

static void dispatch_q4_gemv_scaled_udma(
    const uint8_t *qs_all, const uint16_t *sc_all, uint32_t rows, uint32_t cols,
    float *out, uint32_t has_scale, float out_scale
) {
    uint32_t use_udma = (udma_runtime_ready() && cols >= 256u && (cols & 255u) == 0u) ? 1u : 0u;
    g_ctx.job_kind = use_udma ? JOB_KIND_GEMV_UDMA : JOB_KIND_GEMV;
    g_ctx.job.qs_all = qs_all;
    g_ctx.job.sc_all = sc_all;
    g_ctx.job.rows = rows;
    g_ctx.job.cols = cols;
    g_ctx.job.row_stride = 0u;
    g_ctx.job.udma_mode = use_udma ? g_udma_default_mode : 0u;
    g_ctx.job.udma_tile_cap = UDMA_DEFAULT_TILE_CAP;
    g_ctx.job.top2_mode = 0u;
    g_ctx.job.has_out_scale = has_scale;
    g_ctx.job.out_scale = out_scale;
    g_ctx.job.udma_status = 0u;
    g_ctx.job.udma_flags = 0u;
    g_ctx.job.out = out;
    dispatch_current_job();
}

static void dispatch_q4_gemv_top2_mode(
    const uint8_t *qs_all, const uint16_t *sc_all, uint32_t rows, uint32_t cols,
    aegon_top2_t *out_top2, uint32_t udma_mode, uint32_t tile_cap,
    uint32_t *out_dm_status, uint32_t *out_sw_flags
) {
    for (uint32_t t = 0u; t < MAX_WORKERS; t++) aegon_top2_init(&g_ctx.thr_top2[t][0]);
    g_ctx.job_kind = (udma_mode != 0u) ? JOB_KIND_GEMV_UDMA : JOB_KIND_GEMV;
    g_ctx.job.qs_all = qs_all;
    g_ctx.job.sc_all = sc_all;
    g_ctx.job.rows = rows;
    g_ctx.job.cols = cols;
    g_ctx.job.row_stride = 0u;
    g_ctx.job.udma_mode = udma_mode;
    g_ctx.job.udma_tile_cap = tile_cap ? tile_cap : UDMA_DEFAULT_TILE_CAP;
    g_ctx.job.top2_mode = 1u;
    g_ctx.job.has_out_scale = 0u;
    g_ctx.job.out_scale = 1.0f;
    g_ctx.job.udma_status = 0u;
    g_ctx.job.udma_flags = 0u;
    g_ctx.job.out = NULL;
    dispatch_current_job();
    if (out_dm_status) *out_dm_status |= g_ctx.job.udma_status;
    if (out_sw_flags)  *out_sw_flags  |= g_ctx.job.udma_flags;
    aegon_top2_t merged = g_ctx.thr_top2[0][0];
    for (uint32_t tid = 1u; tid < g_ctx.n_threads; tid++) {
        aegon_top2_merge(&merged, &g_ctx.thr_top2[tid][0]);
    }
    *out_top2 = merged;
}

static void dispatch_q4_gemv_top2_maybe_udma(
    const uint8_t *qs_all, const uint16_t *sc_all, uint32_t rows, uint32_t cols,
    aegon_top2_t *out_top2
) {
    uint32_t mode = (udma_runtime_ready()
        && udma_gemv_big_enough(rows, cols)
        && cols >= 256u
        && (cols & 255u) == 0u) ? g_udma_default_mode : 0u;
    dispatch_q4_gemv_top2_mode(qs_all, sc_all, rows, cols, out_top2, mode, UDMA_DEFAULT_TILE_CAP, NULL, NULL);
}

static void dispatch_q4_gemv_maybe_udma(
    const uint8_t *qs_all, const uint16_t *sc_all, uint32_t rows, uint32_t cols,
    uint32_t row_stride, float *out
) {
    if (udma_runtime_ready() && udma_gemv_big_enough(rows, cols) && row_stride == 0u && cols >= 256u && (cols & 255u) == 0u) {
        dispatch_q4_gemv_udma(qs_all, sc_all, rows, cols, 0u, out, g_udma_default_mode, UDMA_DEFAULT_TILE_CAP, NULL, NULL);
    } else {
        dispatch_q4_gemv(qs_all, sc_all, rows, cols, row_stride, out);
    }
}

static inline uint32_t mat_dtype_at(uint32_t mat_dtypes, uint32_t slot) {
    return (mat_dtypes >> (slot << 1)) & 3u;
}
static inline uint32_t qmask_for_dtype(uint32_t dtype) {
    return 1u << (dtype & 3u);
}
static inline uint32_t had_at(uint32_t had_pack, uint32_t grp) {
    return (had_pack >> (grp << 2)) & 0x0fu;
}

static inline void prepare_glu_dst_bank(uint32_t dst_dtype, q2_glu_dst_t *dst, uint32_t *out_nxt) {
    if (dst_dtype == MAT_DTYPE_Q2_G64) {
        uint32_t nxt = g_ctx.q2g64_act_bank ^ 1u;
        for (uint32_t q = 0; q < 4u; q++) dst->q2g64[q] = g_x_q2g64_q[nxt][q];
        dst->q2g64_sc_hf = g_x_q2g64_sc_hf[nxt];
        dst->q2g64_sum_e = g_x_q2g64_sum_even_x3[nxt];
        dst->q2g64_sum_o = g_x_q2g64_sum_odd_x3[nxt];
        *out_nxt = nxt;
    } else if (dst_dtype == MAT_DTYPE_Q3_G32 || dst_dtype == MAT_DTYPE_Q2_G32) {
        uint32_t nxt = g_ctx.q3_act_bank ^ 1u;
        for (uint32_t q = 0; q < 4u; q++) dst->q3[q] = g_x_q3_q[nxt][q];
        dst->q3_sc_hf = g_x_q3_sc_hf[nxt];
        dst->q3_sum_x7 = g_x_q3_sum_x7[nxt];
        dst->q2_sum_x3 = g_x_q2_sum_x3[nxt];
        *out_nxt = nxt;
    } else {
        uint32_t nxt = g_ctx.act_bank ^ 1u;
        dst->q4_lo = g_x_lo_l2[nxt];
        dst->q4_hi = g_x_hi_l2[nxt];
        dst->q4_sc_hf = g_x_sc_hf_l2[nxt];
        dst->q4_sc_f32 = g_x_sc_f32_l2[nxt];
        dst->q4_sum_x8 = g_x_sum_l2[nxt];
        *out_nxt = nxt;
    }
}

static inline void commit_glu_dst_bank(uint32_t dst_dtype, uint32_t nxt) {
    if (dst_dtype == MAT_DTYPE_Q2_G64) {
        g_ctx.q2g64_act_bank = nxt;
        for (uint32_t q = 0; q < 4u; q++) g_ctx.x_q2g64[q] = g_x_q2g64_q[nxt][q];
        g_ctx.x_q2g64_sc_hf = g_x_q2g64_sc_hf[nxt];
        g_ctx.x_q2g64_sum_even_x3 = g_x_q2g64_sum_even_x3[nxt];
        g_ctx.x_q2g64_sum_odd_x3 = g_x_q2g64_sum_odd_x3[nxt];
    } else if (dst_dtype == MAT_DTYPE_Q3_G32 || dst_dtype == MAT_DTYPE_Q2_G32) {
        g_ctx.q3_act_bank = nxt;
        for (uint32_t q = 0; q < 4u; q++) g_ctx.x_q3[q] = g_x_q3_q[nxt][q];
        g_ctx.x_q3_sc_hf = g_x_q3_sc_hf[nxt];
        g_ctx.x_q3_sum_x7 = g_x_q3_sum_x7[nxt];
        g_ctx.x_q2_sum_x3 = g_x_q2_sum_x3[nxt];
    } else {
        g_ctx.act_bank = nxt;
        g_ctx.x_lo = g_x_lo_l2[nxt];
        g_ctx.x_hi = g_x_hi_l2[nxt];
        g_ctx.x_sc_hf = g_x_sc_hf_l2[nxt];
        g_ctx.x_sc_f32 = g_x_sc_f32_l2[nxt];
        g_ctx.x_sum_x8 = g_x_sum_l2[nxt];
    }
}

static void dispatch_q4_gemv_glu_quant_common(
    const uint8_t *gate_qs, const uint16_t *gate_sc,
    const uint8_t *up_qs, const uint16_t *up_sc,
    uint32_t rows, uint32_t cols, uint32_t is_silu, uint32_t dst_dtype, uint32_t dst_had_log2,
    uint32_t udma_mode, uint32_t *out_dm_status, uint32_t *out_sw_flags
) {
    uint32_t nxt = 0u;
    g_ctx.job_kind = (udma_mode != 0u) ? JOB_KIND_GEMV_GLU_QUANT_UDMA : JOB_KIND_GEMV_GLU_QUANT;
    g_ctx.glu_job.gate_qs      = gate_qs;
    g_ctx.glu_job.gate_sc      = gate_sc;
    g_ctx.glu_job.up_qs        = up_qs;
    g_ctx.glu_job.up_sc        = up_sc;
    g_ctx.glu_job.rows         = rows;
    g_ctx.glu_job.cols         = cols;
    g_ctx.glu_job.is_silu      = is_silu;
    g_ctx.glu_job.dst_dtype    = dst_dtype;
    g_ctx.glu_job.dst_had_log2 = dst_had_log2;
    g_ctx.glu_job.udma_mode    = udma_mode;
    g_ctx.glu_job.udma_status  = 0u;
    g_ctx.glu_job.udma_flags   = 0u;
    prepare_glu_dst_bank(dst_dtype, &g_ctx.glu_job.dst, &nxt);
    dispatch_current_job();
    commit_glu_dst_bank(dst_dtype, nxt);
    if (out_dm_status) *out_dm_status |= g_ctx.glu_job.udma_status;
    if (out_sw_flags)  *out_sw_flags  |= g_ctx.glu_job.udma_flags;
}

static void dispatch_q4_gemv_glu_quant_full(
    const uint8_t *gate_qs, const uint16_t *gate_sc,
    const uint8_t *up_qs, const uint16_t *up_sc,
    uint32_t rows, uint32_t cols, uint32_t is_silu, uint32_t dst_dtype, uint32_t dst_had_log2
) {
    uint32_t mode = (udma_runtime_ready() && cols >= 256u && (cols & 255u) == 0u) ? g_udma_default_mode : 0u;
    dispatch_q4_gemv_glu_quant_common(
        gate_qs, gate_sc, up_qs, up_sc, rows, cols, is_silu, dst_dtype, dst_had_log2, mode, NULL, NULL
    );
}

static void dispatch_q3_gemv_glu_quant_common(
    const uint8_t *gate_lo2, const uint8_t *gate_hi1, const uint16_t *gate_sc,
    const uint8_t *up_lo2,   const uint8_t *up_hi1,   const uint16_t *up_sc,
    uint32_t rows, uint32_t cols, uint32_t is_silu, uint32_t dst_dtype, uint32_t dst_had_log2,
    uint32_t udma_mode, uint32_t *out_dm_status, uint32_t *out_sw_flags
) {
    uint32_t nxt = 0u;
    g_ctx.job_kind = (udma_mode != 0u) ? JOB_KIND_Q3_GEMV_GLU_QUANT_UDMA : JOB_KIND_Q3_GEMV_GLU_QUANT;
    g_ctx.q3_glu_job.gate_lo2     = gate_lo2;
    g_ctx.q3_glu_job.gate_hi1     = gate_hi1;
    g_ctx.q3_glu_job.gate_sc      = gate_sc;
    g_ctx.q3_glu_job.up_lo2       = up_lo2;
    g_ctx.q3_glu_job.up_hi1       = up_hi1;
    g_ctx.q3_glu_job.up_sc        = up_sc;
    g_ctx.q3_glu_job.rows         = rows;
    g_ctx.q3_glu_job.cols         = cols;
    g_ctx.q3_glu_job.is_silu      = is_silu;
    g_ctx.q3_glu_job.dst_dtype    = dst_dtype;
    g_ctx.q3_glu_job.dst_had_log2 = dst_had_log2;
    g_ctx.q3_glu_job.udma_mode    = udma_mode;
    g_ctx.q3_glu_job.udma_status  = 0u;
    g_ctx.q3_glu_job.udma_flags   = 0u;
    prepare_glu_dst_bank(dst_dtype, &g_ctx.q3_glu_job.dst, &nxt);
    dispatch_current_job();
    commit_glu_dst_bank(dst_dtype, nxt);
    if (out_dm_status) *out_dm_status |= g_ctx.q3_glu_job.udma_status;
    if (out_sw_flags)  *out_sw_flags  |= g_ctx.q3_glu_job.udma_flags;
}

static void dispatch_q3_gemv_glu_quant_full(
    const uint8_t *gate_lo2, const uint8_t *gate_hi1, const uint16_t *gate_sc,
    const uint8_t *up_lo2,   const uint8_t *up_hi1,   const uint16_t *up_sc,
    uint32_t rows, uint32_t cols, uint32_t is_silu, uint32_t dst_dtype, uint32_t dst_had_log2
) {
    uint32_t mode = (udma_runtime_ready() && cols >= 512u && (cols & 511u) == 0u) ? g_udma_default_mode : 0u;
    dispatch_q3_gemv_glu_quant_common(
        gate_lo2, gate_hi1, gate_sc, up_lo2, up_hi1, up_sc, rows, cols, is_silu, dst_dtype, dst_had_log2, mode, NULL, NULL
    );
}

static void dispatch_q4_gemm_glu_quant_b(
    const uint8_t *gate_qs, const uint16_t *gate_sc,
    const uint8_t *up_qs,   const uint16_t *up_sc,
    uint32_t rows, uint32_t cols, uint32_t batch,
    uint32_t is_silu, uint32_t dst_dtype, uint32_t dst_had_log2
) {
    uint32_t mode = (udma_runtime_ready() && batch <= UDMA_MAX_GEMM_B && cols >= 256u && (cols & 255u) == 0u)
        ? g_udma_default_mode : 0u;
    uint32_t dst_t_off = (dst_dtype == MAT_DTYPE_Q4_G32) ? 16u : 0u;
    g_ctx.job_kind = (mode != 0u) ? JOB_KIND_Q4_GEMM_GLU_QUANT_B_UDMA : JOB_KIND_Q4_GEMM_GLU_QUANT_B;
    g_ctx.glu_job.gate_qs      = gate_qs;
    g_ctx.glu_job.gate_sc      = gate_sc;
    g_ctx.glu_job.up_qs        = up_qs;
    g_ctx.glu_job.up_sc        = up_sc;
    g_ctx.glu_job.rows         = rows;
    g_ctx.glu_job.cols         = cols;
    g_ctx.glu_job.batch        = batch;
    g_ctx.glu_job.is_silu      = is_silu;
    g_ctx.glu_job.dst_dtype    = dst_dtype;
    g_ctx.glu_job.dst_had_log2 = dst_had_log2;
    g_ctx.glu_job.dst_t_off    = dst_t_off;
    g_ctx.glu_job.udma_mode    = mode;
    g_ctx.glu_job.udma_status  = 0u;
    g_ctx.glu_job.udma_flags   = 0u;
    dispatch_current_job();
    hvx_glu_commit_dst_batch(rows >> 5, batch, dst_dtype, dst_t_off);
}

static void dispatch_q3_gemm_glu_quant_b(
    const uint8_t *gate_lo2, const uint8_t *gate_hi1, const uint16_t *gate_sc,
    const uint8_t *up_lo2,   const uint8_t *up_hi1,   const uint16_t *up_sc,
    uint32_t rows, uint32_t cols, uint32_t batch,
    uint32_t is_silu, uint32_t dst_dtype, uint32_t dst_had_log2
) {
    uint32_t mode = (udma_runtime_ready() && batch <= UDMA_MAX_GEMM_B && cols >= 512u && (cols & 511u) == 0u)
        ? g_udma_default_mode : 0u;
    uint32_t dst_t_off = (dst_dtype == MAT_DTYPE_Q3_G32) ? 16u : 0u;
    g_ctx.job_kind = (mode != 0u) ? JOB_KIND_Q3_GEMM_GLU_QUANT_B_UDMA : JOB_KIND_Q3_GEMM_GLU_QUANT_B;
    g_ctx.q3_glu_job.gate_lo2     = gate_lo2;
    g_ctx.q3_glu_job.gate_hi1     = gate_hi1;
    g_ctx.q3_glu_job.gate_sc      = gate_sc;
    g_ctx.q3_glu_job.up_lo2       = up_lo2;
    g_ctx.q3_glu_job.up_hi1       = up_hi1;
    g_ctx.q3_glu_job.up_sc        = up_sc;
    g_ctx.q3_glu_job.rows         = rows;
    g_ctx.q3_glu_job.cols         = cols;
    g_ctx.q3_glu_job.batch        = batch;
    g_ctx.q3_glu_job.is_silu      = is_silu;
    g_ctx.q3_glu_job.dst_dtype    = dst_dtype;
    g_ctx.q3_glu_job.dst_had_log2 = dst_had_log2;
    g_ctx.q3_glu_job.dst_t_off    = dst_t_off;
    g_ctx.q3_glu_job.udma_mode    = mode;
    g_ctx.q3_glu_job.udma_status  = 0u;
    g_ctx.q3_glu_job.udma_flags   = 0u;
    dispatch_current_job();
    hvx_glu_commit_dst_batch(rows >> 5, batch, dst_dtype, dst_t_off);
}

static void dispatch_q2_gemv_glu_quant(
    const uint8_t *gate_qs, const uint16_t *gate_sc,
    const uint8_t *up_qs,   const uint16_t *up_sc,
    uint32_t rows, uint32_t cols, uint32_t is_g64, uint32_t is_silu, uint32_t dst_dtype, uint32_t dst_had_log2
) {
    uint32_t nxt = 0u;
    g_ctx.job_kind = JOB_KIND_Q2_GEMV_GLU_QUANT;
    g_ctx.q2_glu_job.gate_qs = gate_qs;
    g_ctx.q2_glu_job.gate_sc = gate_sc;
    g_ctx.q2_glu_job.up_qs = up_qs;
    g_ctx.q2_glu_job.up_sc = up_sc;
    g_ctx.q2_glu_job.rows = rows;
    g_ctx.q2_glu_job.cols = cols;
    g_ctx.q2_glu_job.is_g64 = is_g64;
    g_ctx.q2_glu_job.is_silu = is_silu;
    g_ctx.q2_glu_job.dst_dtype = dst_dtype;
    g_ctx.q2_glu_job.dst_had_log2 = dst_had_log2;
    prepare_glu_dst_bank(dst_dtype, &g_ctx.q2_glu_job.dst, &nxt);
    dispatch_current_job();
    commit_glu_dst_bank(dst_dtype, nxt);
}

static void dispatch_fwht_f32(const float *src, float *dst, uint32_t cols, uint32_t batch, uint32_t had_log2) {
    g_ctx.job_kind = JOB_KIND_FWHT;
    g_ctx.fwht_job.src = src;
    g_ctx.fwht_job.dst = dst;
    g_ctx.fwht_job.cols = cols;
    g_ctx.fwht_job.batch = batch;
    g_ctx.fwht_job.had_log2 = had_log2;
    dispatch_current_job();
}

static void dispatch_quant_q3_act(const float *x, uint32_t cols) {
    g_ctx.job_kind = JOB_KIND_QUANT_Q3;
    g_ctx.quant_job.src0 = x;
    g_ctx.quant_job.src1 = NULL;
    g_ctx.quant_job.cols = cols;
    g_ctx.quant_job.batch = 1u;
    g_ctx.quant_job.had_log2 = 0u;
    g_ctx.quant_job.qmask = QMASK_Q3;
    dispatch_current_job();
}

static void dispatch_q3_gemv(
    const uint8_t *lo2_all, const uint8_t *hi1_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, float *out
) {
    g_ctx.job_kind = JOB_KIND_Q3_G32_GEMV;
    g_ctx.q3g_job.lo2_all       = lo2_all;
    g_ctx.q3g_job.hi1_all       = hi1_all;
    g_ctx.q3g_job.sc_all        = sc_all;
    g_ctx.q3g_job.rows          = rows;
    g_ctx.q3g_job.cols          = cols;
    g_ctx.q3g_job.out           = out;
    g_ctx.q3g_job.udma_mode     = 0u;
    g_ctx.q3g_job.udma_tile_cap = UDMA_DEFAULT_TILE_CAP;
    g_ctx.q3g_job.udma_status   = 0u;
    g_ctx.q3g_job.udma_flags    = 0u;
    dispatch_current_job();
}

static void dispatch_q3_gemv_udma(
    const uint8_t *lo2_all, const uint8_t *hi1_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, float *out, uint32_t udma_mode, uint32_t tile_cap,
    uint32_t *out_dm_status, uint32_t *out_sw_flags
) {
    g_ctx.job_kind = JOB_KIND_Q3_G32_UDMA;
    g_ctx.q3g_job.lo2_all       = lo2_all;
    g_ctx.q3g_job.hi1_all       = hi1_all;
    g_ctx.q3g_job.sc_all        = sc_all;
    g_ctx.q3g_job.rows          = rows;
    g_ctx.q3g_job.cols          = cols;
    g_ctx.q3g_job.out           = out;
    g_ctx.q3g_job.udma_mode     = udma_mode;
    g_ctx.q3g_job.udma_tile_cap = tile_cap ? tile_cap : UDMA_DEFAULT_TILE_CAP;
    g_ctx.q3g_job.udma_status   = 0u;
    g_ctx.q3g_job.udma_flags    = 0u;
    dispatch_current_job();
    if (out_dm_status) *out_dm_status |= g_ctx.q3g_job.udma_status;
    if (out_sw_flags)  *out_sw_flags  |= g_ctx.q3g_job.udma_flags;
}

static void dispatch_q3_gemv_maybe_udma(
    const uint8_t *lo2_all, const uint8_t *hi1_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, float *out
) {
    if (udma_runtime_ready() && udma_gemv_big_enough(rows, cols) && cols >= 512u && (cols & 511u) == 0u) {
        dispatch_q3_gemv_udma(lo2_all, hi1_all, sc_all, rows, cols, out, g_udma_default_mode, UDMA_DEFAULT_TILE_CAP, NULL, NULL);
    } else {
        dispatch_q3_gemv(lo2_all, hi1_all, sc_all, rows, cols, out);
    }
}

static void dispatch_q2_g32_gemv(
    const uint8_t *qs_all, const uint16_t *sc_all, uint32_t rows, uint32_t cols, float *out
) {
    g_ctx.job_kind = JOB_KIND_Q2_G32_GEMV;
    g_ctx.q2g_job.qs_all        = qs_all;
    g_ctx.q2g_job.sc_all        = sc_all;
    g_ctx.q2g_job.rows          = rows;
    g_ctx.q2g_job.cols          = cols;
    g_ctx.q2g_job.out           = out;
    g_ctx.q2g_job.udma_mode     = 0u;
    g_ctx.q2g_job.udma_tile_cap = UDMA_DEFAULT_TILE_CAP;
    g_ctx.q2g_job.udma_status   = 0u;
    g_ctx.q2g_job.udma_flags    = 0u;
    dispatch_current_job();
}

static void dispatch_q2_g32_gemv_udma(
    const uint8_t *qs_all, const uint16_t *sc_all, uint32_t rows, uint32_t cols,
    float *out, uint32_t udma_mode, uint32_t tile_cap, uint32_t *out_dm_status, uint32_t *out_sw_flags
) {
    g_ctx.job_kind = JOB_KIND_Q2_G32_UDMA;
    g_ctx.q2g_job.qs_all        = qs_all;
    g_ctx.q2g_job.sc_all        = sc_all;
    g_ctx.q2g_job.rows          = rows;
    g_ctx.q2g_job.cols          = cols;
    g_ctx.q2g_job.out           = out;
    g_ctx.q2g_job.udma_mode     = udma_mode;
    g_ctx.q2g_job.udma_tile_cap = tile_cap ? tile_cap : UDMA_DEFAULT_TILE_CAP;
    g_ctx.q2g_job.udma_status   = 0u;
    g_ctx.q2g_job.udma_flags    = 0u;
    dispatch_current_job();
    if (out_dm_status) *out_dm_status |= g_ctx.q2g_job.udma_status;
    if (out_sw_flags)  *out_sw_flags  |= g_ctx.q2g_job.udma_flags;
}

__attribute__((unused))
static void dispatch_q2_g32_gemv_maybe_udma(
    const uint8_t *qs_all, const uint16_t *sc_all, uint32_t rows, uint32_t cols, float *out
) {
    if (udma_runtime_ready() && udma_gemv_big_enough(rows, cols)) {
        dispatch_q2_g32_gemv_udma(qs_all, sc_all, rows, cols, out, g_udma_default_mode, UDMA_DEFAULT_TILE_CAP, NULL, NULL);
    } else {
        dispatch_q2_g32_gemv(qs_all, sc_all, rows, cols, out);
    }
}

static void dispatch_q2g32_trunk_gemv(
    const uint8_t *qs_all, const uint16_t *sc_all, uint32_t rows, uint32_t cols, float *out
) {
    g_ctx.job_kind = JOB_KIND_Q2_G32_TRUNK_GEMV;
    g_ctx.q2g_job.qs_all      = qs_all;
    g_ctx.q2g_job.sc_all      = sc_all;
    g_ctx.q2g_job.rows        = rows;
    g_ctx.q2g_job.cols        = cols;
    g_ctx.q2g_job.out         = out;
    g_ctx.q2g_job.udma_mode   = 0u;
    g_ctx.q2g_job.udma_status = 0u;
    g_ctx.q2g_job.udma_flags  = 0u;
    dispatch_current_job();
}

static void dispatch_q2g64_gemv(
    const uint8_t *qs_all, const uint16_t *sc_all, uint32_t rows, uint32_t cols, float *out
) {
    g_ctx.job_kind = JOB_KIND_Q2_G64_GEMV;
    g_ctx.q2g_job.qs_all = qs_all;
    g_ctx.q2g_job.sc_all = sc_all;
    g_ctx.q2g_job.rows   = rows;
    g_ctx.q2g_job.cols   = cols;
    g_ctx.q2g_job.out    = out;
    dispatch_current_job();
}

static inline uint32_t striped_vtcm_ready(void) {
    return (g_ctx.xb_lohi_st_vtcm != NULL && g_ctx.xb_q3_st_vtcm != NULL) ? 1u : 0u;
}

static inline void dispatch_q4_stripe_quant_xb(const float *x_all, uint32_t batch, uint32_t cols) {
    g_ctx.job_kind = JOB_KIND_Q4_STRIPE_QUANT_B;
    g_ctx.quant_job.src0 = x_all;
    g_ctx.quant_job.src1 = NULL;
    g_ctx.quant_job.cols = cols;
    g_ctx.quant_job.batch = batch;
    g_ctx.quant_job.had_log2 = 0u;
    g_ctx.quant_job.qmask = QMASK_Q4_STRIPE;
    dispatch_current_job();
}

static inline void dispatch_q4_stripe_gemm_b_mode(
    const uint8_t *qs_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out,
    uint32_t udma_mode, uint32_t tile_cap, uint32_t *out_dm_status, uint32_t *out_sw_flags
) {
    g_ctx.job_kind = (udma_mode != 0u) ? JOB_KIND_Q4_STRIPE_GEMM_B_UDMA : JOB_KIND_Q4_STRIPE_GEMM_B;
    g_ctx.gemm_b_job.qs_all = qs_all;
    g_ctx.gemm_b_job.sc_all = sc_all;
    g_ctx.gemm_b_job.rows = rows;
    g_ctx.gemm_b_job.cols = cols;
    g_ctx.gemm_b_job.batch = batch;
    g_ctx.gemm_b_job.out = out;
    g_ctx.gemm_b_job.udma_mode = udma_mode;
    g_ctx.gemm_b_job.udma_tile_cap = tile_cap;
    g_ctx.gemm_b_job.top2_mode = 0u;
    g_ctx.gemm_b_job.udma_status = 0u;
    g_ctx.gemm_b_job.udma_flags = 0u;
    dispatch_current_job();
    if (out_dm_status) *out_dm_status |= g_ctx.gemm_b_job.udma_status;
    if (out_sw_flags)  *out_sw_flags  |= g_ctx.gemm_b_job.udma_flags;
}

static inline void dispatch_q4_stripe_gemm_b(
    const uint8_t *qs_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out
) {
    uint32_t mode = (udma_runtime_ready()
        && udma_gemv_big_enough(rows, cols)
        && batch <= UDMA_MAX_GEMM_B
        && cols >= 256u
        && (cols & 255u) == 0u) ? g_udma_default_mode : 0u;
    dispatch_q4_stripe_gemm_b_mode(qs_all, sc_all, rows, cols, batch, out, mode, 0u, NULL, NULL);
}

static inline void dispatch_q4_stripe_gemm_b_top2_mode(
    const uint8_t *qs_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, aegon_top2_t *out_top2,
    uint32_t udma_mode, uint32_t tile_cap, uint32_t *out_dm_status, uint32_t *out_sw_flags
) {
    for (uint32_t tid = 0u; tid < MAX_WORKERS; tid++) {
        for (uint32_t t = 0u; t < batch; t++) aegon_top2_init(&g_ctx.thr_top2[tid][t]);
    }
    g_ctx.job_kind = (udma_mode != 0u) ? JOB_KIND_Q4_STRIPE_GEMM_B_UDMA : JOB_KIND_Q4_STRIPE_GEMM_B;
    g_ctx.gemm_b_job.qs_all = qs_all;
    g_ctx.gemm_b_job.sc_all = sc_all;
    g_ctx.gemm_b_job.rows = rows;
    g_ctx.gemm_b_job.cols = cols;
    g_ctx.gemm_b_job.batch = batch;
    g_ctx.gemm_b_job.out = NULL;
    g_ctx.gemm_b_job.udma_mode = udma_mode;
    g_ctx.gemm_b_job.udma_tile_cap = tile_cap;
    g_ctx.gemm_b_job.top2_mode = 1u;
    g_ctx.gemm_b_job.udma_status = 0u;
    g_ctx.gemm_b_job.udma_flags = 0u;
    dispatch_current_job();
    if (out_dm_status) *out_dm_status |= g_ctx.gemm_b_job.udma_status;
    if (out_sw_flags)  *out_sw_flags  |= g_ctx.gemm_b_job.udma_flags;
    for (uint32_t t = 0u; t < batch; t++) {
        aegon_top2_t merged = g_ctx.thr_top2[0][t];
        for (uint32_t tid = 1u; tid < g_ctx.n_threads; tid++) {
            aegon_top2_merge(&merged, &g_ctx.thr_top2[tid][t]);
        }
        out_top2[t] = merged;
    }
}

static inline void dispatch_q4_stripe_gemm_b_top2(
    const uint8_t *qs_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, aegon_top2_t *out_top2
) {
    uint32_t mode = (udma_runtime_ready()
        && udma_gemv_big_enough(rows, cols)
        && batch <= UDMA_MAX_GEMM_B
        && cols >= 256u
        && (cols & 255u) == 0u) ? g_udma_default_mode : 0u;
    dispatch_q4_stripe_gemm_b_top2_mode(qs_all, sc_all, rows, cols, batch, out_top2, mode, 0u, NULL, NULL);
}

static inline void dispatch_q3_stripe_quant_xb(const float *x_all, uint32_t batch, uint32_t cols, uint32_t had_log2) {
    g_ctx.job_kind = JOB_KIND_Q3_STRIPE_QUANT_B;
    g_ctx.quant_job.src0 = x_all;
    g_ctx.quant_job.src1 = NULL;
    g_ctx.quant_job.cols = cols;
    g_ctx.quant_job.batch = batch;
    g_ctx.quant_job.had_log2 = had_log2;
    g_ctx.quant_job.qmask = QMASK_Q3_STRIPE;
    dispatch_current_job();
}

static inline void dispatch_q3_stripe_gemm_b_mode(
    const uint8_t *lo2_all, const uint8_t *hi1_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out,
    uint32_t udma_mode, uint32_t tile_cap, uint32_t *out_dm_status, uint32_t *out_sw_flags
) {
    g_ctx.job_kind = (udma_mode != 0u) ? JOB_KIND_Q3_STRIPE_GEMM_B_UDMA : JOB_KIND_Q3_STRIPE_GEMM_B;
    g_ctx.q3_gemm_b_job.lo2_all = lo2_all;
    g_ctx.q3_gemm_b_job.hi1_all = hi1_all;
    g_ctx.q3_gemm_b_job.sc_all  = sc_all;
    g_ctx.q3_gemm_b_job.rows    = rows;
    g_ctx.q3_gemm_b_job.cols    = cols;
    g_ctx.q3_gemm_b_job.batch   = batch;
    g_ctx.q3_gemm_b_job.out     = out;
    g_ctx.q3_gemm_b_job.udma_mode = udma_mode;
    g_ctx.q3_gemm_b_job.udma_tile_cap = tile_cap ? tile_cap : UDMA_DEFAULT_TILE_CAP;
    g_ctx.q3_gemm_b_job.udma_status = 0u;
    g_ctx.q3_gemm_b_job.udma_flags  = 0u;
    dispatch_current_job();
    if (out_dm_status) *out_dm_status |= g_ctx.q3_gemm_b_job.udma_status;
    if (out_sw_flags)  *out_sw_flags  |= g_ctx.q3_gemm_b_job.udma_flags;
}

static inline void dispatch_q3_stripe_gemm_b(
    const uint8_t *lo2_all, const uint8_t *hi1_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out
) {
    uint32_t mode = (udma_runtime_ready()
        && udma_gemv_big_enough(rows, cols)
        && batch <= UDMA_MAX_GEMM_B
        && cols >= 512u
        && (cols & 511u) == 0u) ? g_udma_default_mode : 0u;
    dispatch_q3_stripe_gemm_b_mode(lo2_all, hi1_all, sc_all, rows, cols, batch, out, mode, UDMA_DEFAULT_TILE_CAP, NULL, NULL);
}

static inline void dispatch_q4_stripe_glu_b_mode(
    const uint8_t *gate_qs, const uint16_t *gate_sc,
    const uint8_t *up_qs,   const uint16_t *up_sc,
    uint32_t rows, uint32_t cols, uint32_t batch,
    uint32_t is_silu, uint32_t dst_dtype, uint32_t dst_had_log2,
    uint32_t dst_striped, uint32_t dst_b1_plain,
    uint32_t udma_mode, uint32_t *out_dm_status, uint32_t *out_sw_flags
) {
    uint32_t dst_t_off = (!dst_b1_plain && dst_dtype == MAT_DTYPE_Q4_G32) ? 16u : 0u;
    g_ctx.job_kind = (udma_mode != 0u) ? JOB_KIND_Q4_STRIPE_GLU_B_UDMA : JOB_KIND_Q4_STRIPE_GLU_B;
    g_ctx.glu_job.gate_qs      = gate_qs;
    g_ctx.glu_job.gate_sc      = gate_sc;
    g_ctx.glu_job.up_qs        = up_qs;
    g_ctx.glu_job.up_sc        = up_sc;
    g_ctx.glu_job.rows         = rows;
    g_ctx.glu_job.cols         = cols;
    g_ctx.glu_job.batch        = batch;
    g_ctx.glu_job.is_silu      = is_silu;
    g_ctx.glu_job.dst_dtype    = dst_dtype;
    g_ctx.glu_job.dst_had_log2 = dst_had_log2;
    g_ctx.glu_job.dst_t_off    = dst_t_off;
    g_ctx.glu_job.dst_striped  = dst_striped;
    g_ctx.glu_job.dst_b1_plain = dst_b1_plain;
    g_ctx.glu_job.udma_mode    = udma_mode;
    g_ctx.glu_job.udma_status  = 0u;
    g_ctx.glu_job.udma_flags   = 0u;
    dispatch_current_job();
    hvx_glu_commit_dst_batch_ex(rows >> 5, batch, dst_dtype, dst_t_off, dst_striped, dst_b1_plain);
    if (out_dm_status) *out_dm_status |= g_ctx.glu_job.udma_status;
    if (out_sw_flags)  *out_sw_flags  |= g_ctx.glu_job.udma_flags;
}

static inline void dispatch_q4_stripe_glu_b(
    const uint8_t *gate_qs, const uint16_t *gate_sc,
    const uint8_t *up_qs,   const uint16_t *up_sc,
    uint32_t rows, uint32_t cols, uint32_t batch,
    uint32_t is_silu, uint32_t dst_dtype, uint32_t dst_had_log2,
    uint32_t dst_striped, uint32_t dst_b1_plain
) {
    uint32_t mode = (udma_runtime_ready()
        && batch <= UDMA_MAX_GEMM_B
        && cols >= 256u
        && (cols & 255u) == 0u) ? g_udma_default_mode : 0u;
    dispatch_q4_stripe_glu_b_mode(
        gate_qs, gate_sc, up_qs, up_sc, rows, cols, batch,
        is_silu, dst_dtype, dst_had_log2, dst_striped, dst_b1_plain, mode, NULL, NULL
    );
}

static inline void dispatch_q3_stripe_glu_b_mode(
    const uint8_t *gate_lo2, const uint8_t *gate_hi1, const uint16_t *gate_sc,
    const uint8_t *up_lo2,   const uint8_t *up_hi1,   const uint16_t *up_sc,
    uint32_t rows, uint32_t cols, uint32_t batch,
    uint32_t is_silu, uint32_t dst_dtype, uint32_t dst_had_log2,
    uint32_t dst_striped, uint32_t dst_b1_plain,
    uint32_t udma_mode, uint32_t *out_dm_status, uint32_t *out_sw_flags
) {
    uint32_t dst_t_off = (!dst_b1_plain && dst_dtype == MAT_DTYPE_Q3_G32) ? 16u : 0u;
    g_ctx.job_kind = (udma_mode != 0u) ? JOB_KIND_Q3_STRIPE_GLU_B_UDMA : JOB_KIND_Q3_STRIPE_GLU_B;
    g_ctx.q3_glu_job.gate_lo2     = gate_lo2;
    g_ctx.q3_glu_job.gate_hi1     = gate_hi1;
    g_ctx.q3_glu_job.gate_sc      = gate_sc;
    g_ctx.q3_glu_job.up_lo2       = up_lo2;
    g_ctx.q3_glu_job.up_hi1       = up_hi1;
    g_ctx.q3_glu_job.up_sc        = up_sc;
    g_ctx.q3_glu_job.rows         = rows;
    g_ctx.q3_glu_job.cols         = cols;
    g_ctx.q3_glu_job.batch        = batch;
    g_ctx.q3_glu_job.is_silu      = is_silu;
    g_ctx.q3_glu_job.dst_dtype    = dst_dtype;
    g_ctx.q3_glu_job.dst_had_log2 = dst_had_log2;
    g_ctx.q3_glu_job.dst_t_off    = dst_t_off;
    g_ctx.q3_glu_job.dst_striped  = dst_striped;
    g_ctx.q3_glu_job.dst_b1_plain = dst_b1_plain;
    g_ctx.q3_glu_job.udma_mode    = udma_mode;
    g_ctx.q3_glu_job.udma_status  = 0u;
    g_ctx.q3_glu_job.udma_flags   = 0u;
    dispatch_current_job();
    hvx_glu_commit_dst_batch_ex(rows >> 5, batch, dst_dtype, dst_t_off, dst_striped, dst_b1_plain);
    if (out_dm_status) *out_dm_status |= g_ctx.q3_glu_job.udma_status;
    if (out_sw_flags)  *out_sw_flags  |= g_ctx.q3_glu_job.udma_flags;
}

static inline void dispatch_q3_stripe_glu_b(
    const uint8_t *gate_lo2, const uint8_t *gate_hi1, const uint16_t *gate_sc,
    const uint8_t *up_lo2,   const uint8_t *up_hi1,   const uint16_t *up_sc,
    uint32_t rows, uint32_t cols, uint32_t batch,
    uint32_t is_silu, uint32_t dst_dtype, uint32_t dst_had_log2,
    uint32_t dst_striped, uint32_t dst_b1_plain
) {
    uint32_t mode = (udma_runtime_ready()
        && batch <= UDMA_MAX_GEMM_B
        && cols >= 512u
        && (cols & 511u) == 0u) ? g_udma_default_mode : 0u;
    dispatch_q3_stripe_glu_b_mode(
        gate_lo2, gate_hi1, gate_sc, up_lo2, up_hi1, up_sc, rows, cols, batch,
        is_silu, dst_dtype, dst_had_log2, dst_striped, dst_b1_plain, mode, NULL, NULL
    );
}

static inline void dispatch_mat_gemv(
    uint32_t dtype,
    const uint8_t *qs, const uint8_t *hi, const uint16_t *sc,
    uint32_t rows, uint32_t cols, float *out
) {
    if (dtype == MAT_DTYPE_Q2_G64) {
        dispatch_q2g64_gemv(qs, sc, rows, cols, out);
    } else if (dtype == MAT_DTYPE_Q2_G32) {
        dispatch_q2g32_trunk_gemv(qs, sc, rows, cols, out);
    } else if (dtype == MAT_DTYPE_Q3_G32) {
        dispatch_q3_gemv_maybe_udma(qs, hi, sc, rows, cols, out);
    } else {
        dispatch_q4_gemv_maybe_udma(qs, sc, rows, cols, 0, out);
    }
}

static inline void dispatch_mat_gemv_ex(
    uint32_t dtype, uint32_t striped,
    const uint8_t *qs, const uint8_t *hi, const uint16_t *sc,
    uint32_t rows, uint32_t cols, float *out
) {
    if (striped) {
        if (dtype == MAT_DTYPE_Q3_G32) {
            dispatch_q3_stripe_gemm_b(qs, hi, sc, rows, cols, 1u, out);
            return;
        }
        if (dtype == MAT_DTYPE_Q4_G32) {
            dispatch_q4_stripe_gemm_b(qs, sc, rows, cols, 1u, out);
            return;
        }
    }
    dispatch_mat_gemv(dtype, qs, hi, sc, rows, cols, out);
}

static void dispatch_quant_act(const float *x, uint32_t cols) {
    if (cols <= 256u) {
        quantize_act_to_vtcm(x, cols);
        return;
    }
    g_ctx.job_kind = JOB_KIND_QUANT;
    g_ctx.quant_job.src0 = x;
    g_ctx.quant_job.src1 = NULL;
    g_ctx.quant_job.cols = cols;
    g_ctx.quant_job.batch = 1u;
    g_ctx.quant_job.had_log2 = 0u;
    g_ctx.quant_job.qmask = QMASK_Q4;
    dispatch_current_job();
}

static void dispatch_quant_act_ex(const float *x, uint32_t cols, uint32_t qmask, uint32_t had_log2) {
    if (qmask == QMASK_Q4 && had_log2 == 0u) {
        dispatch_quant_act(x, cols);
        return;
    }
    if (qmask == QMASK_Q4_STRIPE && had_log2 == 0u) {
        dispatch_q4_stripe_quant_xb(x, 1u, cols);
        return;
    }
    if (qmask == QMASK_Q3_STRIPE) {
        dispatch_q3_stripe_quant_xb(x, 1u, cols, had_log2);
        return;
    }
    g_ctx.quant_job.src0 = x;
    g_ctx.quant_job.src1 = NULL;
    g_ctx.quant_job.cols = cols;
    g_ctx.quant_job.batch = 1u;
    g_ctx.quant_job.had_log2 = had_log2;
    g_ctx.quant_job.qmask = qmask;
    if (qmask == QMASK_Q2_G64) {
        g_ctx.job_kind = JOB_KIND_QUANT_Q2_G64;
    } else if (qmask == QMASK_Q2_G32) {
        g_ctx.job_kind = JOB_KIND_QUANT_Q2_G32;
    } else if (qmask == QMASK_Q3) {
        g_ctx.job_kind = JOB_KIND_QUANT_Q3;
    } else {
        g_ctx.job_kind = JOB_KIND_QUANT_MULTI;
    }
    dispatch_current_job();
}

static void dispatch_glu_quant_ex_st(
    const float *gate, const float *up, uint32_t cols,
    uint32_t is_silu, uint32_t dst_dtype, uint32_t had_log2, uint32_t dst_striped
) {
    g_ctx.quant_job.src0 = gate;
    g_ctx.quant_job.src1 = up;
    g_ctx.quant_job.cols = cols;
    g_ctx.quant_job.batch = 1u;
    g_ctx.quant_job.had_log2 = had_log2;
    g_ctx.quant_job.qmask = qmask_for_mat(dst_dtype, dst_striped);
    if (dst_striped != 0u) {
        g_ctx.job_kind = is_silu ? JOB_KIND_SWIGLU_MULTI : JOB_KIND_GEGLU_MULTI;
    } else if (dst_dtype == MAT_DTYPE_Q2_G64) {
        g_ctx.job_kind = is_silu ? JOB_KIND_SWIGLU_QUANT_Q2G64 : JOB_KIND_GEGLU_QUANT_Q2G64;
    } else if (dst_dtype == MAT_DTYPE_Q2_G32) {
        g_ctx.job_kind = is_silu ? JOB_KIND_SWIGLU_QUANT_Q2G32 : JOB_KIND_GEGLU_QUANT_Q2G32;
    } else if (dst_dtype == MAT_DTYPE_Q3_G32) {
        g_ctx.job_kind = is_silu ? JOB_KIND_SWIGLU_QUANT_Q3 : JOB_KIND_GEGLU_QUANT_Q3;
    } else if (had_log2 == 0u) {
        g_ctx.job_kind = is_silu ? JOB_KIND_SWIGLU_QUANT : JOB_KIND_GEGLU_QUANT;
    } else {
        g_ctx.job_kind = is_silu ? JOB_KIND_SWIGLU_MULTI : JOB_KIND_GEGLU_MULTI;
    }
    dispatch_current_job();
}

static inline void dispatch_glu_quant_ex(
    const float *gate, const float *up, uint32_t cols,
    uint32_t is_silu, uint32_t dst_dtype, uint32_t had_log2
) {
    dispatch_glu_quant_ex_st(gate, up, cols, is_silu, dst_dtype, had_log2, 0u);
}

static void dispatch_geglu_f32_b(float *gate_io, const float *up_src, uint32_t batch, uint32_t cols) {
    g_ctx.job_kind = JOB_KIND_GEGLU_F32_B;
    g_ctx.geglu_f32_job.gate_io = gate_io;
    g_ctx.geglu_f32_job.up_src  = up_src;
    g_ctx.geglu_f32_job.batch   = batch;
    g_ctx.geglu_f32_job.cols    = cols;
    dispatch_current_job();
}

static void dispatch_norm_fuse_b_ex(
    float *h_b, const float *add_src, const float *post_nw,
    const float *pre_nw, float *norm_out,
    float eps, float layer_scalar, uint32_t batch, uint32_t cols, uint32_t do_quant_qmask, uint32_t had_log2
) {
    g_ctx.job_kind = JOB_KIND_NORM_FUSE_B;
    g_ctx.norm_fuse_job.h_b = h_b;
    g_ctx.norm_fuse_job.add_src = add_src;
    g_ctx.norm_fuse_job.post_nw = post_nw;
    g_ctx.norm_fuse_job.pre_nw = pre_nw;
    g_ctx.norm_fuse_job.norm_out = norm_out;
    g_ctx.norm_fuse_job.eps = eps;
    g_ctx.norm_fuse_job.layer_scalar = layer_scalar;
    g_ctx.norm_fuse_job.batch = batch;
    g_ctx.norm_fuse_job.cols = cols;
    g_ctx.norm_fuse_job.do_quant = do_quant_qmask;
    g_ctx.norm_fuse_job.had_log2 = had_log2;
    dispatch_current_job();
}

static float hvx_norm_res_scale_l1(
    float *h, const float *add_src, const float *post_nw,
    float eps, float layer_scalar, uint32_t cols, uint32_t need_ss
) {
    uint32_t nv = cols >> 5;
    HVX_Vector *hv = (HVX_Vector *)h;
    HVX_Vector v_zero = Q6_V_vzero();
    uint32_t do_lsc = (layer_scalar != 1.0f);
    HVX_Vector v_lsc = hvx_splat_f32(layer_scalar);
    HVX_Vector ss_h = v_zero;

    if (add_src && post_nw) {
        const HVX_Vector *av = (const HVX_Vector *)add_src;
        HVX_Vector ss_a = v_zero;
        for (uint32_t i = 0; i < nv; i++) {
            HVX_Vector ai = av[i];
            ss_a = Q6_Vqf32_vadd_Vqf32Vqf32(ss_a, Q6_Vqf32_vmpy_VsfVsf(ai, ai));
        }
        HVX_Vector v_inv = hvx_splat_f32(1.0f / dsp_sqrtf(hvx_reduce_qf32_scalar(ss_a) / (float)cols + eps));
        if ((((uintptr_t)post_nw) & 127u) == 0u) {
            const HVX_Vector *pw = (const HVX_Vector *)post_nw;
            for (uint32_t i = 0; i < nv; i++) {
                HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(av[i], v_inv));
                HVX_Vector nrm = Q6_Vqf32_vmpy_VsfVsf(xi, pw[i]);
                HVX_Vector hn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(nrm, hv[i]));
                if (do_lsc) hn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hn, v_lsc));
                hv[i] = hn;
                if (need_ss) ss_h = Q6_Vqf32_vadd_Vqf32Vqf32(ss_h, Q6_Vqf32_vmpy_VsfVsf(hn, hn));
            }
        } else {
            for (uint32_t i = 0; i < nv; i++) {
                HVX_Vector xi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(av[i], v_inv));
                HVX_Vector wi = hvx_load_unaligned(post_nw + (i << 5));
                HVX_Vector nrm = Q6_Vqf32_vmpy_VsfVsf(xi, wi);
                HVX_Vector hn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(nrm, hv[i]));
                if (do_lsc) hn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hn, v_lsc));
                hv[i] = hn;
                if (need_ss) ss_h = Q6_Vqf32_vadd_Vqf32Vqf32(ss_h, Q6_Vqf32_vmpy_VsfVsf(hn, hn));
            }
        }
    } else if (add_src) {
        const HVX_Vector *av = (const HVX_Vector *)add_src;
        for (uint32_t i = 0; i < nv; i++) {
            HVX_Vector hn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(hv[i], av[i]));
            if (do_lsc) hn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hn, v_lsc));
            hv[i] = hn;
            if (need_ss) ss_h = Q6_Vqf32_vadd_Vqf32Vqf32(ss_h, Q6_Vqf32_vmpy_VsfVsf(hn, hn));
        }
    } else if (do_lsc) {
        for (uint32_t i = 0; i < nv; i++) {
            HVX_Vector hn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hv[i], v_lsc));
            hv[i] = hn;
            if (need_ss) ss_h = Q6_Vqf32_vadd_Vqf32Vqf32(ss_h, Q6_Vqf32_vmpy_VsfVsf(hn, hn));
        }
    } else if (need_ss) {
        for (uint32_t i = 0; i < nv; i++) {
            HVX_Vector hn = hv[i];
            ss_h = Q6_Vqf32_vadd_Vqf32Vqf32(ss_h, Q6_Vqf32_vmpy_VsfVsf(hn, hn));
        }
    }
    return need_ss ? hvx_reduce_qf32_scalar(ss_h) : 0.0f;
}

static void dispatch_norm_res_quant_ex(
    float *h, const float *add_src, const float *post_nw,
    const float *pre_nw, float *norm_out,
    float eps, float layer_scalar, uint32_t cols, uint32_t quant_qmask, uint32_t had_log2
) {
    float inv_post = 1.0f;
    float inv_pre = 1.0f;
    if (pre_nw) {
        float ss = hvx_norm_res_scale_l1(h, add_src, post_nw, eps, layer_scalar, cols, 1u);
        inv_pre = 1.0f / dsp_sqrtf(ss / (float)cols + eps);
        g_ctx.norm_rq_job.add_src = NULL;
        g_ctx.norm_rq_job.post_nw = NULL;
        g_ctx.norm_rq_job.layer_scalar = 1.0f;
    } else {
        if (add_src && post_nw) {
            uint32_t nv = cols >> 5;
            const HVX_Vector *av = (const HVX_Vector *)add_src;
            HVX_Vector ss_a = Q6_V_vzero();
            for (uint32_t i = 0; i < nv; i++) {
                HVX_Vector ai = av[i];
                ss_a = Q6_Vqf32_vadd_Vqf32Vqf32(ss_a, Q6_Vqf32_vmpy_VsfVsf(ai, ai));
            }
            inv_post = 1.0f / dsp_sqrtf(hvx_reduce_qf32_scalar(ss_a) / (float)cols + eps);
        }
        g_ctx.norm_rq_job.add_src = add_src;
        g_ctx.norm_rq_job.post_nw = post_nw;
        g_ctx.norm_rq_job.layer_scalar = layer_scalar;
    }
    g_ctx.job_kind = JOB_KIND_NORM_RES_QUANT;
    g_ctx.norm_rq_job.h = h;
    g_ctx.norm_rq_job.pre_nw = pre_nw;
    g_ctx.norm_rq_job.norm_out = norm_out;
    g_ctx.norm_rq_job.inv_post = inv_post;
    g_ctx.norm_rq_job.inv_pre = inv_pre;
    g_ctx.norm_rq_job.cols = cols;
    g_ctx.norm_rq_job.quant_mode = quant_qmask;
    g_ctx.norm_rq_job.had_log2 = had_log2;
    dispatch_current_job();
}

static void dispatch_f32_gemm_ab_b(
    const float *w_alpha, const float *w_beta, const float *x_b,
    float *alpha_out, float *beta_out,
    uint32_t n_vh, uint32_t hs, uint32_t batch, uint32_t out_stride
) {
    g_ctx.job_kind = JOB_KIND_F32_GEMM_AB_B;
    g_ctx.f32_ab_job.w_alpha = w_alpha;
    g_ctx.f32_ab_job.w_beta = w_beta;
    g_ctx.f32_ab_job.x_b = x_b;
    g_ctx.f32_ab_job.alpha_out = alpha_out;
    g_ctx.f32_ab_job.beta_out = beta_out;
    g_ctx.f32_ab_job.n_vh = n_vh;
    g_ctx.f32_ab_job.hs = hs;
    g_ctx.f32_ab_job.batch = batch;
    g_ctx.f32_ab_job.out_stride = out_stride;
    dispatch_current_job();
}

#define UDMA_MIN_F32_BYTES (512u * 1024u)
static void dispatch_f32_gemv(
    const float *mat0, const float *mat1, const float *x,
    float *out0, float *out1, uint32_t rows, uint32_t cols
) {
    uint32_t use_udma = mat1 == NULL && rows * cols * 4u >= UDMA_MIN_F32_BYTES && (cols & 31u) == 0u
        && cols * 8u <= UDMA_SLOT_BYTES && ((((uintptr_t)mat0) | ((uintptr_t)x)) & 127u) == 0u
        && udma_runtime_ready();
    g_ctx.job_kind = use_udma ? JOB_KIND_F32_GEMV_UDMA : JOB_KIND_F32_GEMV;
    g_ctx.f32_gemv_job.mat0 = mat0;
    g_ctx.f32_gemv_job.mat1 = mat1;
    g_ctx.f32_gemv_job.x = x;
    g_ctx.f32_gemv_job.out0 = out0;
    g_ctx.f32_gemv_job.out1 = out1;
    g_ctx.f32_gemv_job.rows = rows;
    g_ctx.f32_gemv_job.cols = cols;
    dispatch_current_job();
}

static void dispatch_hc_sigmoid_mix(
    const float *up_buf, const float *hc_norm_buf, float *mixed_out,
    uint32_t hs, uint32_t hc, float inv_hc
) {
    g_ctx.job_kind = JOB_KIND_HC_SIGMOID_MIX;
    g_ctx.hc_mix_job.up_buf = up_buf;
    g_ctx.hc_mix_job.hc_norm_buf = hc_norm_buf;
    g_ctx.hc_mix_job.mixed_out = mixed_out;
    g_ctx.hc_mix_job.hs = hs;
    g_ctx.hc_mix_job.hc = hc;
    g_ctx.hc_mix_job.batch = 1u;
    g_ctx.hc_mix_job.inv_hc = inv_hc;
    dispatch_current_job();
}

static void dispatch_hc_sigmoid_mix_b(
    const float *up_buf, const float *hc_norm_buf, float *mixed_out,
    uint32_t hs, uint32_t hc, uint32_t batch, float inv_hc
) {
    g_ctx.job_kind = JOB_KIND_HC_SIGMOID_MIX_B;
    g_ctx.hc_mix_job.up_buf = up_buf;
    g_ctx.hc_mix_job.hc_norm_buf = hc_norm_buf;
    g_ctx.hc_mix_job.mixed_out = mixed_out;
    g_ctx.hc_mix_job.hs = hs;
    g_ctx.hc_mix_job.hc = hc;
    g_ctx.hc_mix_job.batch = batch;
    g_ctx.hc_mix_job.inv_hc = inv_hc;
    dispatch_current_job();
}

__attribute__((noinline))
static void dispatch_hc_up_mix_quant(
    const uint8_t *up_qs, const uint16_t *up_sc,
    const float *hc_norm_buf, float *mixed_out,
    uint32_t hs, uint32_t hc, float inv_hc, uint32_t quant_q4
) {
    uint32_t nxt = g_ctx.act_bank ^ 1u;
    g_ctx.job_kind = JOB_KIND_HC_UP_MIX_QUANT;
    g_ctx.hc_umq_job.up_qs = up_qs;
    g_ctx.hc_umq_job.up_sc = up_sc;
    g_ctx.hc_umq_job.hc_norm_buf = hc_norm_buf;
    g_ctx.hc_umq_job.mixed_out = mixed_out;
    g_ctx.hc_umq_job.hs = hs;
    g_ctx.hc_umq_job.hc = hc;
    g_ctx.hc_umq_job.inv_hc = inv_hc;
    g_ctx.hc_umq_job.quant_q4 = quant_q4;
    g_ctx.hc_umq_job.udma_mode = udma_runtime_ready() ? g_udma_default_mode : 0u;
    dispatch_current_job();
    if (quant_q4) {
        commit_glu_dst_bank(MAT_DTYPE_Q4_G32, nxt);
    }
}

__attribute__((noinline))
static void dispatch_q4_gemv_multi3(
    const uint8_t *qs0, const uint16_t *sc0, uint32_t rows0, float *out0,
    const uint8_t *qs1, const uint16_t *sc1, uint32_t rows1, float *out1,
    const uint8_t *qs2, const uint16_t *sc2, uint32_t rows2, float *out2,
    uint32_t cols
) {
    uint32_t total_rows = rows0 + rows1 + rows2;
    g_ctx.job_kind = JOB_KIND_Q4_GEMV_MULTI;
    g_ctx.q4_multi_job.qs[0] = qs0; g_ctx.q4_multi_job.sc[0] = sc0; g_ctx.q4_multi_job.rows[0] = rows0; g_ctx.q4_multi_job.out[0] = out0;
    g_ctx.q4_multi_job.qs[1] = qs1; g_ctx.q4_multi_job.sc[1] = sc1; g_ctx.q4_multi_job.rows[1] = rows1; g_ctx.q4_multi_job.out[1] = out1;
    g_ctx.q4_multi_job.qs[2] = qs2; g_ctx.q4_multi_job.sc[2] = sc2; g_ctx.q4_multi_job.rows[2] = rows2; g_ctx.q4_multi_job.out[2] = out2;
    g_ctx.q4_multi_job.n_mats = 3u;
    g_ctx.q4_multi_job.cols = cols;
    g_ctx.q4_multi_job.udma_mode = (udma_runtime_ready()
        && udma_gemv_big_enough(total_rows, cols)
        && cols >= 256u
        && (cols & 255u) == 0u) ? g_udma_default_mode : 0u;
    dispatch_current_job();
}

__attribute__((noinline))
static void dispatch_q4_dn_qkv_beta_conv(
    const uint8_t *qkv_qs, const uint16_t *qkv_sc,
    uint32_t qkv_total_rows, uint32_t qkv_dim, uint32_t cols,
    float *qkv_out,
    const float *conv_w, float *conv_hist, float *conv_out,
    const float *ba_f32, const float *x_f32, float *ba_out, uint32_t ba_rows
) {
    g_ctx.job_kind = JOB_KIND_Q4_DN_QKV_BETA_CONV;
    g_ctx.dn_qbc_job.qkv_qs = qkv_qs;
    g_ctx.dn_qbc_job.qkv_sc = qkv_sc;
    g_ctx.dn_qbc_job.qkv_total_rows = qkv_total_rows;
    g_ctx.dn_qbc_job.qkv_dim = qkv_dim;
    g_ctx.dn_qbc_job.cols = cols;
    g_ctx.dn_qbc_job.qkv_out = qkv_out;
    g_ctx.dn_qbc_job.conv_w = conv_w;
    g_ctx.dn_qbc_job.conv_hist = conv_hist;
    g_ctx.dn_qbc_job.conv_out = conv_out;
    g_ctx.dn_qbc_job.ba_f32 = ba_f32;
    g_ctx.dn_qbc_job.x_f32 = x_f32;
    g_ctx.dn_qbc_job.ba_out = ba_out;
    g_ctx.dn_qbc_job.ba_rows = ba_rows;
    g_ctx.dn_qbc_job.udma_mode = (udma_runtime_ready()
        && cols >= 256u
        && (cols & 255u) == 0u
        && cols * 8u <= UDMA_SLOT_BYTES
        && ((((uintptr_t)ba_f32) | ((uintptr_t)x_f32)) & 127u) == 0u) ? g_udma_default_mode : 0u;
    dispatch_current_job();
}

static __attribute__((noinline)) void dispatch_fitq_dense_gemv_hvx(
    const uint8_t * __restrict rec,
    const float * __restrict x_in,
    uint32_t rows,
    uint32_t cols,
    float * __restrict out
) {
    if (!out || rows == 0u) return;
    if (!rec || !x_in || cols == 0u || cols > FITQ_DENSE_MAX_DIM
        || !fitq_dense_hdr_valid((const fitq_matrix_hdr_t *)rec, rows, cols)) {
        __builtin_memset(out, 0, (size_t)rows * sizeof(float));
        return;
    }
    const fitq_matrix_hdr_t *hdr = (const fitq_matrix_hdr_t *)rec;
    const uint32_t *words = (const uint32_t *)rec;
    const uint32_t *streams = words + hdr->streams_off_w;
    const float *s_row = (const float *)(words + hdr->srow_off_w);
    const uint32_t *in_signs = (hdr->rot_in > 1u) ? (words + hdr->in_signs_off_w) : NULL;
    const uint32_t *out_signs = (hdr->rot_out > 1u) ? (words + hdr->out_signs_off_w) : NULL;
    float unit = (hdr->code_id == FITQ_PLAIN8_CODE_ID) ? 1.0f : fitq_f32_from_bits(hdr->unit_bits);
    uint32_t use_a8 = (hdr->rot_in > 1u) ? 1u : 0u;

    fitq_fwht_transform_f32(x_in, g_fitq_dense_x_rot, cols, hdr->rot_in, in_signs, 0u, 1u);
    float sc_sum_a = 0.0f;
    if (use_a8) {
        uint32_t b_a8 = fitq_a8_block_size(cols);
        uint32_t n_blocks = cols / b_a8;
        fitq_a8_quant_generic(
            g_fitq_dense_x_rot, cols,
            g_fitq_dense_a8_q, g_fitq_dense_a8_sc, g_fitq_dense_a8_sum
        );
        for (uint32_t b = 0u; b < n_blocks; b++) {
            sc_sum_a += g_fitq_dense_a8_sc[b] * (float)g_fitq_dense_a8_sum[b];
        }
    }

    g_ctx.job_kind = JOB_KIND_FITQ_DENSE_GEMV;
    g_ctx.fitq_dense_job.streams  = streams;
    g_ctx.fitq_dense_job.s_row    = s_row;
    g_ctx.fitq_dense_job.x_rot    = g_fitq_dense_x_rot;
    g_ctx.fitq_dense_job.a8_q     = g_fitq_dense_a8_q;
    g_ctx.fitq_dense_job.a8_sc    = g_fitq_dense_a8_sc;
    g_ctx.fitq_dense_job.unit     = unit;
    g_ctx.fitq_dense_job.sc_sum_a = sc_sum_a;
    g_ctx.fitq_dense_job.code_id  = hdr->code_id;
    g_ctx.fitq_dense_job.rows     = rows;
    g_ctx.fitq_dense_job.cols     = cols;
    g_ctx.fitq_dense_job.use_a8   = use_a8;
    g_ctx.fitq_dense_job.out      = out;
    dispatch_current_job();

    if (hdr->rot_out > 1u) {
        g_ctx.job_kind = JOB_KIND_FITQ_DENSE_FWHT_OUT;
        g_ctx.fitq_fwht_out_job.out_b     = out;
        g_ctx.fitq_fwht_out_job.out_signs = out_signs;
        g_ctx.fitq_fwht_out_job.rows      = rows;
        g_ctx.fitq_fwht_out_job.batch     = 1u;
        g_ctx.fitq_fwht_out_job.rot_out   = hdr->rot_out;
        dispatch_current_job();
    }
}

static __attribute__((noinline)) void dispatch_fitq_dense_gemm_hvx_b(
    const uint8_t * __restrict rec,
    const float * __restrict x_in_b,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    float * __restrict out_b
) {
    if (!out_b || rows == 0u || batch == 0u) return;
    if (!rec || !x_in_b || cols == 0u || cols > FITQ_DENSE_MAX_DIM
        || !fitq_dense_hdr_valid((const fitq_matrix_hdr_t *)rec, rows, cols)) {
        __builtin_memset(out_b, 0, (size_t)batch * rows * sizeof(float));
        return;
    }
    const fitq_matrix_hdr_t *hdr = (const fitq_matrix_hdr_t *)rec;
    const uint32_t *words = (const uint32_t *)rec;
    const uint32_t *streams = words + hdr->streams_off_w;
    const float *s_row = (const float *)(words + hdr->srow_off_w);
    const uint32_t *in_signs = (hdr->rot_in > 1u) ? (words + hdr->in_signs_off_w) : NULL;
    const uint32_t *out_signs = (hdr->rot_out > 1u) ? (words + hdr->out_signs_off_w) : NULL;
    float unit = (hdr->code_id == FITQ_PLAIN8_CODE_ID) ? 1.0f : fitq_f32_from_bits(hdr->unit_bits);
    uint32_t use_a8 = (hdr->rot_in > 1u) ? 1u : 0u;
    uint32_t b_a8 = use_a8 ? fitq_a8_block_size(cols) : 1u;
    uint32_t n_blocks = use_a8 ? (cols / b_a8) : 0u;

    for (uint32_t t = 0u; t < batch; t++) {
        fitq_fwht_transform_f32(
            x_in_b + (size_t)t * cols, g_fitq_dense_x_rot, cols, hdr->rot_in, in_signs, 0u, 1u
        );
        float sc_sum_a = 0.0f;
        if (use_a8) {
            fitq_a8_quant_generic(
                g_fitq_dense_x_rot, cols,
                g_fitq_dense_a8_q, g_fitq_dense_a8_sc, g_fitq_dense_a8_sum
            );
            for (uint32_t b = 0u; b < n_blocks; b++) {
                sc_sum_a += g_fitq_dense_a8_sc[b] * (float)g_fitq_dense_a8_sum[b];
            }
        }
        g_ctx.job_kind = JOB_KIND_FITQ_DENSE_GEMV;
        g_ctx.fitq_dense_job.streams  = streams;
        g_ctx.fitq_dense_job.s_row    = s_row;
        g_ctx.fitq_dense_job.x_rot    = g_fitq_dense_x_rot;
        g_ctx.fitq_dense_job.a8_q     = g_fitq_dense_a8_q;
        g_ctx.fitq_dense_job.a8_sc    = g_fitq_dense_a8_sc;
        g_ctx.fitq_dense_job.unit     = unit;
        g_ctx.fitq_dense_job.sc_sum_a = sc_sum_a;
        g_ctx.fitq_dense_job.code_id  = hdr->code_id;
        g_ctx.fitq_dense_job.rows     = rows;
        g_ctx.fitq_dense_job.cols     = cols;
        g_ctx.fitq_dense_job.use_a8   = use_a8;
        g_ctx.fitq_dense_job.out      = out_b + (size_t)t * rows;
        dispatch_current_job();
    }

    if (hdr->rot_out > 1u) {
        g_ctx.job_kind = JOB_KIND_FITQ_DENSE_FWHT_OUT;
        g_ctx.fitq_fwht_out_job.out_b     = out_b;
        g_ctx.fitq_fwht_out_job.out_signs = out_signs;
        g_ctx.fitq_fwht_out_job.rows      = rows;
        g_ctx.fitq_fwht_out_job.batch     = batch;
        g_ctx.fitq_fwht_out_job.rot_out   = hdr->rot_out;
        dispatch_current_job();
    }
}

static inline int fitq_hmx_mat_eligible(
    const uint8_t *qs, uint32_t rows, uint32_t cols, uint32_t batch
) {
    if (batch < HMX_PREFILL_MIN_B || !hmx_can_handle(rows, cols, batch)) return 0;
    if (!qs) return 0;
    const fitq_matrix_hdr_t *hdr = (const fitq_matrix_hdr_t *)qs;
    return fitq_dense_hdr_valid(hdr, rows, cols) && hmx_fitq_unit_f16_ok(hdr);
}
