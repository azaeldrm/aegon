// Starting batched matmul, quantize and GLU jobs.
// Part of aegon_dsp_skel.c, included there in order.

static inline void dispatch_quant_xb(const float *x_all, uint32_t batch, uint32_t cols) {
    g_ctx.job_kind = JOB_KIND_QUANT_B;
    g_ctx.quant_job.src0 = x_all;
    g_ctx.quant_job.src1 = NULL;
    g_ctx.quant_job.cols = cols;
    g_ctx.quant_job.batch = batch;
    g_ctx.quant_job.had_log2 = 0u;
    g_ctx.quant_job.qmask = QMASK_Q4;
    dispatch_current_job();
}

static inline void dispatch_q4_gemm_b_mode(
    const uint8_t *qs_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out,
    uint32_t udma_mode, uint32_t tile_cap, uint32_t *out_dm_status, uint32_t *out_sw_flags
) {
    g_ctx.job_kind = (udma_mode != 0u) ? JOB_KIND_Q4_GEMM_B_UDMA : JOB_KIND_Q4_GEMM_B;
    g_ctx.gemm_b_job.qs_all = qs_all;
    g_ctx.gemm_b_job.sc_all = sc_all;
    g_ctx.gemm_b_job.rows = rows;
    g_ctx.gemm_b_job.cols = cols;
    g_ctx.gemm_b_job.batch = batch;
    g_ctx.gemm_b_job.out = out;
    g_ctx.gemm_b_job.udma_mode = udma_mode;
    g_ctx.gemm_b_job.udma_tile_cap = tile_cap ? tile_cap : UDMA_DEFAULT_TILE_CAP;
    g_ctx.gemm_b_job.top2_mode = 0u;
    g_ctx.gemm_b_job.udma_status = 0u;
    g_ctx.gemm_b_job.udma_flags = 0u;
    dispatch_current_job();
    if (out_dm_status) *out_dm_status |= g_ctx.gemm_b_job.udma_status;
    if (out_sw_flags)  *out_sw_flags  |= g_ctx.gemm_b_job.udma_flags;
}

static inline void dispatch_q4_gemm_b_top2_mode(
    const uint8_t *qs_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, aegon_top2_t *out_top2,
    uint32_t udma_mode, uint32_t tile_cap, uint32_t *out_dm_status, uint32_t *out_sw_flags
) {
    for (uint32_t tid = 0u; tid < MAX_WORKERS; tid++) {
        for (uint32_t t = 0u; t < batch; t++) aegon_top2_init(&g_ctx.thr_top2[tid][t]);
    }
    g_ctx.job_kind = (udma_mode != 0u) ? JOB_KIND_Q4_GEMM_B_UDMA : JOB_KIND_Q4_GEMM_B;
    g_ctx.gemm_b_job.qs_all = qs_all;
    g_ctx.gemm_b_job.sc_all = sc_all;
    g_ctx.gemm_b_job.rows = rows;
    g_ctx.gemm_b_job.cols = cols;
    g_ctx.gemm_b_job.batch = batch;
    g_ctx.gemm_b_job.out = NULL;
    g_ctx.gemm_b_job.udma_mode = udma_mode;
    g_ctx.gemm_b_job.udma_tile_cap = tile_cap ? tile_cap : UDMA_DEFAULT_TILE_CAP;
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

static inline void dispatch_q4_gemm_b_top2(
    const uint8_t *qs_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, aegon_top2_t *out_top2
) {
    uint32_t mode = (udma_runtime_ready()
        && udma_gemv_big_enough(rows, cols)
        && batch <= UDMA_MAX_GEMM_B
        && cols >= 256u
        && (cols & 255u) == 0u) ? g_udma_default_mode : 0u;
    dispatch_q4_gemm_b_top2_mode(qs_all, sc_all, rows, cols, batch, out_top2, mode, UDMA_DEFAULT_TILE_CAP, NULL, NULL);
}

static inline void dispatch_q4_gemm_b(
    const uint8_t *qs_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out
) {
    uint32_t mode = (udma_runtime_ready()
        && udma_gemv_big_enough(rows, cols)
        && batch <= UDMA_MAX_GEMM_B
        && cols >= 256u
        && (cols & 255u) == 0u) ? g_udma_default_mode : 0u;
    dispatch_q4_gemm_b_mode(qs_all, sc_all, rows, cols, batch, out, mode, UDMA_DEFAULT_TILE_CAP, NULL, NULL);
}

static inline void dispatch_quant_q3_xb(const float *x_all, uint32_t batch, uint32_t cols) {
    g_ctx.job_kind = JOB_KIND_QUANT_Q3_B;
    g_ctx.quant_job.src0 = x_all;
    g_ctx.quant_job.src1 = NULL;
    g_ctx.quant_job.cols = cols;
    g_ctx.quant_job.batch = batch;
    g_ctx.quant_job.had_log2 = 0u;
    g_ctx.quant_job.qmask = QMASK_Q3;
    dispatch_current_job();
}

static inline void dispatch_q3_gemm_b_mode(
    const uint8_t *lo2_all, const uint8_t *hi1_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out,
    uint32_t udma_mode, uint32_t tile_cap, uint32_t *out_dm_status, uint32_t *out_sw_flags
) {
    g_ctx.job_kind = (udma_mode != 0u) ? JOB_KIND_Q3_GEMM_B_UDMA : JOB_KIND_Q3_GEMM_B;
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
    g_ctx.q3_gemm_b_job.udma_flags = 0u;
    dispatch_current_job();
    if (out_dm_status) *out_dm_status |= g_ctx.q3_gemm_b_job.udma_status;
    if (out_sw_flags)  *out_sw_flags  |= g_ctx.q3_gemm_b_job.udma_flags;
}

static inline void dispatch_q3_gemm_b(
    const uint8_t *lo2_all, const uint8_t *hi1_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out
) {
    uint32_t mode = (udma_runtime_ready()
        && udma_gemv_big_enough(rows, cols)
        && batch <= UDMA_MAX_GEMM_B
        && cols >= 512u
        && (cols & 511u) == 0u) ? g_udma_default_mode : 0u;
    dispatch_q3_gemm_b_mode(lo2_all, hi1_all, sc_all, rows, cols, batch, out, mode, UDMA_DEFAULT_TILE_CAP, NULL, NULL);
}

static inline void dispatch_q2g32_gemm_b(
    const uint8_t *qs_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out
) {
    g_ctx.job_kind = JOB_KIND_Q2_G32_GEMM_B;
    g_ctx.gemm_b_job.qs_all = qs_all;
    g_ctx.gemm_b_job.sc_all = sc_all;
    g_ctx.gemm_b_job.rows = rows;
    g_ctx.gemm_b_job.cols = cols;
    g_ctx.gemm_b_job.batch = batch;
    g_ctx.gemm_b_job.out = out;
    dispatch_current_job();
}

static inline void dispatch_q2g64_gemm_b(
    const uint8_t *qs_all, const uint16_t *sc_all,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out
) {
    g_ctx.job_kind = JOB_KIND_Q2_G64_GEMM_B;
    g_ctx.gemm_b_job.qs_all = qs_all;
    g_ctx.gemm_b_job.sc_all = sc_all;
    g_ctx.gemm_b_job.rows = rows;
    g_ctx.gemm_b_job.cols = cols;
    g_ctx.gemm_b_job.batch = batch;
    g_ctx.gemm_b_job.out = out;
    dispatch_current_job();
}

static inline void dispatch_mat_gemm_b(
    uint32_t dtype,
    const uint8_t *qs, const uint8_t *hi, const uint16_t *sc,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out
) {
    if (dtype == MAT_DTYPE_Q2_G64) {
        dispatch_q2g64_gemm_b(qs, sc, rows, cols, batch, out);
    } else if (dtype == MAT_DTYPE_Q2_G32) {
        dispatch_q2g32_gemm_b(qs, sc, rows, cols, batch, out);
    } else if (dtype == MAT_DTYPE_Q3_G32) {
        dispatch_q3_gemm_b(qs, hi, sc, rows, cols, batch, out);
    } else {
        dispatch_q4_gemm_b(qs, sc, rows, cols, batch, out);
    }
}

static inline void dispatch_mat_gemm_b_ex(
    uint32_t dtype, uint32_t striped,
    const uint8_t *qs, const uint8_t *hi, const uint16_t *sc,
    uint32_t rows, uint32_t cols, uint32_t batch, float *out
) {
    if (striped) {
        if (dtype == MAT_DTYPE_Q3_G32) {
            dispatch_q3_stripe_gemm_b(qs, hi, sc, rows, cols, batch, out);
            return;
        }
        if (dtype == MAT_DTYPE_Q4_G32) {
            dispatch_q4_stripe_gemm_b(qs, sc, rows, cols, batch, out);
            return;
        }
    }
    dispatch_mat_gemm_b(dtype, qs, hi, sc, rows, cols, batch, out);
}

static inline void dispatch_quant_xb_ex(
    const float *x_all, uint32_t batch, uint32_t cols, uint32_t qmask, uint32_t had_log2
) {
    g_ctx.quant_job.src0 = x_all;
    g_ctx.quant_job.src1 = NULL;
    g_ctx.quant_job.cols = cols;
    g_ctx.quant_job.batch = batch;
    g_ctx.quant_job.had_log2 = had_log2;
    g_ctx.quant_job.qmask = qmask;
    if (qmask == QMASK_Q4 && had_log2 == 0u) {
        g_ctx.job_kind = JOB_KIND_QUANT_B;
    } else if (qmask == QMASK_Q4_STRIPE && had_log2 == 0u) {
        g_ctx.job_kind = JOB_KIND_Q4_STRIPE_QUANT_B;
    } else if (qmask == QMASK_Q3) {
        g_ctx.job_kind = JOB_KIND_QUANT_Q3_B;
    } else if (qmask == QMASK_Q3_STRIPE) {
        g_ctx.job_kind = JOB_KIND_Q3_STRIPE_QUANT_B;
    } else if (qmask == QMASK_Q2_G32) {
        g_ctx.job_kind = JOB_KIND_QUANT_Q2G32_B;
    } else if (qmask == QMASK_Q2_G64) {
        g_ctx.job_kind = JOB_KIND_QUANT_Q2G64_B;
    } else {
        g_ctx.job_kind = JOB_KIND_QUANT_MULTI_B;
    }
    dispatch_current_job();
}

static inline void dispatch_glu_quant_xb_ex_st(
    const float *gate_all, const float *up_all, uint32_t batch, uint32_t cols,
    uint32_t is_silu, uint32_t dst_dtype, uint32_t had_log2, uint32_t dst_striped
) {
    g_ctx.quant_job.src0 = gate_all;
    g_ctx.quant_job.src1 = up_all;
    g_ctx.quant_job.cols = cols;
    g_ctx.quant_job.batch = batch;
    g_ctx.quant_job.had_log2 = had_log2;
    g_ctx.quant_job.qmask = qmask_for_mat(dst_dtype, dst_striped);
    if (dst_striped != 0u) {
        g_ctx.job_kind = is_silu ? JOB_KIND_SWIGLU_MULTI_B : JOB_KIND_GEGLU_MULTI_B;
    } else if (dst_dtype == MAT_DTYPE_Q2_G64) {
        g_ctx.job_kind = is_silu ? JOB_KIND_SWIGLU_Q2G64_B : JOB_KIND_GEGLU_Q2G64_B;
    } else if (dst_dtype == MAT_DTYPE_Q2_G32) {
        g_ctx.job_kind = is_silu ? JOB_KIND_SWIGLU_Q2G32_B : JOB_KIND_GEGLU_Q2G32_B;
    } else if (dst_dtype == MAT_DTYPE_Q3_G32) {
        g_ctx.job_kind = is_silu ? JOB_KIND_SWIGLU_Q3_B : JOB_KIND_GEGLU_Q3_B;
    } else if (had_log2 == 0u) {
        g_ctx.job_kind = is_silu ? JOB_KIND_SWIGLU_QB : JOB_KIND_GEGLU_QB;
    } else {
        g_ctx.job_kind = is_silu ? JOB_KIND_SWIGLU_MULTI_B : JOB_KIND_GEGLU_MULTI_B;
    }
    dispatch_current_job();
}

static inline void dispatch_glu_quant_xb_ex(
    const float *gate_all, const float *up_all, uint32_t batch, uint32_t cols,
    uint32_t is_silu, uint32_t dst_dtype, uint32_t had_log2
) {
    dispatch_glu_quant_xb_ex_st(gate_all, up_all, batch, cols, is_silu, dst_dtype, had_log2, 0u);
}
