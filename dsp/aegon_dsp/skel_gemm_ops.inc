// Batched GEMM methods and their benchmarks.
// Part of aegon_dsp_skel.c, included there in order.

// Method 10: Batched Multi-Token Q4_G32 Prefill/SpecVerify GEMM on 4-HVX (up to 32 tokens per call, VTCM-backed!)
// in[0]: dummy (if dsp_va != 0) or weight_buf
// in[1]: x_batch[batch * cols] f32
// in[2]: uint32_t[6..7] { rows, cols, sc_off, batch, dsp_va, udma_mode, [udma_tile_cap] }
//        udma_mode: 0=auto (follows AEGON_HVX_UDMA & B<=UDMA_MAX_GEMM_B), 1=force UDMA bypass=1,
//                   2=force UDMA bypass=0, 3=force l2fetch
// out[0]: y_batch[batch * rows] f32
// out[1]: uint64_t[4] stats (stats[3] = udma_pack_stats when udma_mode==1 or 2, else 0)
static void copy_glu_quant_out_for_bench(
    uint8_t *dst, uint32_t dst_len,
    uint32_t rows, uint32_t batch, uint32_t dst_dtype, uint32_t from_b1_bank, uint32_t dst_striped
) {
    uint32_t n_row_groups = rows >> 5;
    uint32_t q_bytes   = rows;
    uint32_t sc_bytes  = n_row_groups * (uint32_t)sizeof(uint16_t);
    uint32_t sum_bytes = n_row_groups * (uint32_t)sizeof(int32_t);
    uint32_t tok_bytes = q_bytes + sc_bytes + sum_bytes;
    if (dst_len < tok_bytes * batch) return;

    for (uint32_t t = 0u; t < batch; t++) {
        uint8_t *out_t = dst + (size_t)t * tok_bytes;
        if (dst_dtype == MAT_DTYPE_Q3_G32) {
            if (from_b1_bank) {
                uint32_t n_g16 = rows >> 9;
                for (uint32_t g16 = 0u; g16 < n_g16; g16++) {
                    for (uint32_t q = 0u; q < 4u; q++) {
                        __builtin_memcpy(
                            out_t + (size_t)(g16 * 4u + q) * 128u,
                            g_ctx.x_q3[q] + (size_t)g16 * 128u,
                            128u
                        );
                    }
                }
                __builtin_memcpy(out_t + q_bytes,            g_ctx.x_q3_sc_hf,  sc_bytes);
                __builtin_memcpy(out_t + q_bytes + sc_bytes, g_ctx.x_q3_sum_x7, sum_bytes);
            } else {
                const int8_t *qsrc = dst_striped ? g_ctx.xb_q3_st_vtcm : g_ctx.xb_q3_vtcm;
                __builtin_memcpy(out_t,                      qsrc + (size_t)t * XB_Q3_STRIDE_BYTES, q_bytes);
                __builtin_memcpy(out_t + q_bytes,            g_xb_q3_sc[t],     sc_bytes);
                __builtin_memcpy(out_t + q_bytes + sc_bytes, g_xb_q3_sum_x7[t], sum_bytes);
            }
        } else {
            if (from_b1_bank) {
                uint32_t n_g8 = rows >> 8;
                for (uint32_t g8 = 0u; g8 < n_g8; g8++) {
                    __builtin_memcpy(out_t + (size_t)(g8 * 2u + 0u) * 128u, g_ctx.x_lo + (size_t)g8 * 128u, 128u);
                    __builtin_memcpy(out_t + (size_t)(g8 * 2u + 1u) * 128u, g_ctx.x_hi + (size_t)g8 * 128u, 128u);
                }
                __builtin_memcpy(out_t + q_bytes,            g_ctx.x_sc_hf,  sc_bytes);
                __builtin_memcpy(out_t + q_bytes + sc_bytes, g_ctx.x_sum_x8, sum_bytes);
            } else {
                const int8_t *qsrc = dst_striped ? g_ctx.xb_lohi_st_vtcm : g_ctx.xb_lohi_vtcm;
                __builtin_memcpy(out_t,                      qsrc + (size_t)t * XB_LOHI_STRIDE_BYTES, q_bytes);
                __builtin_memcpy(out_t + q_bytes,            g_xb_sc[t],  sc_bytes);
                __builtin_memcpy(out_t + q_bytes + sc_bytes, g_xb_sum[t], sum_bytes);
            }
        }
    }
}

// Method 30: Striped-weight Q4/Q3 & fused GLU+quant benchmark dispatcher (subop in params[7]).
// subop=0 (or nLen < 32): Q4 striped plain GEMM
// subop=1: Q3 striped plain GEMM (params[8]=hi1_off)
// subop=2: Q3 striped fused GLU+quant (B=1..4; params[8..13]={hi1_off, up_off, is_silu, dst_dtype, dst_had_log2, dst_striped})
// subop=3: Q4 striped fused GLU+quant (B=1..4; params[9..13]={up_off, is_silu, dst_dtype, dst_had_log2, dst_striped})
// subop=4: Q3 legacy fused GLU+quant  (B=1..4; same params as subop=2)
// subop=5: Q4 legacy fused GLU+quant  (B=1..4; same params as subop=3)
static int op_q4_stripe_bench(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 3u || n_out < 2u) return -1;
    if (pra[2].buf.nLen < 20u || pra[n_in + 1u].buf.nLen < 32u) return -2;
    const uint32_t *params = (const uint32_t *)pra[2].buf.pv;
    uint32_t rows = params[0];
    uint32_t cols = params[1];
    uint32_t sc_off = params[2];
    uint32_t batch = params[3];
    uint32_t dsp_va = params[4];
    uint32_t udma_req = (pra[2].buf.nLen >= 24u) ? params[5] : 1u;
    uint32_t udma_tile_cap = (pra[2].buf.nLen >= 28u) ? params[6] : 0u;
    uint32_t subop = (pra[2].buf.nLen >= 32u) ? params[7] : 0u;
    if (rows == 0u || batch == 0u || batch > MAX_PREFILL_B || cols < 256u || cols > 16384u || (cols & 255u) != 0u) return -2;
    if ((subop <= 3u || (subop >= 2u && pra[2].buf.nLen >= 56u && params[13] != 0u)) && !striped_vtcm_ready()) return -2;

    const uint8_t *w_base = dsp_va ? (const uint8_t *)(uintptr_t)dsp_va : (const uint8_t *)pra[0].buf.pv;
    const float *x_all = (const float *)pra[1].buf.pv;
    void *out_pv = pra[n_in].buf.pv;
    uint32_t out_len = (uint32_t)pra[n_in].buf.nLen;
    uint64_t *stats = (uint64_t *)pra[n_in + 1u].buf.pv;
    uint32_t eff_mode = (udma_req == 1u || udma_req == 2u) ? udma_req : 0u;

    int locked = hvx_enter();
    uint32_t udma_status_acc = 0u;
    uint32_t udma_flags_acc = 0u;
    uint64_t c0 = 0, c1 = 0, t0 = 0, t1 = 0;

    if (subop == 0u) {
        c0 = read_upcycle(); t0 = read_utimer();
        dispatch_q4_stripe_quant_xb(x_all, batch, cols);
        dispatch_q4_stripe_gemm_b_mode(
            w_base, (const uint16_t *)(w_base + sc_off), rows, cols, batch, (float *)out_pv,
            eff_mode, udma_tile_cap, &udma_status_acc, &udma_flags_acc
        );
        t1 = read_utimer(); c1 = read_upcycle();
    } else if (subop == 1u) {
        if (pra[2].buf.nLen < 36u || cols < 512u || (cols & 511u) != 0u) {
            hvx_leave(locked);
            return -2;
        }
        uint32_t hi1_off = params[8];
        c0 = read_upcycle(); t0 = read_utimer();
        dispatch_q3_stripe_quant_xb(x_all, batch, cols, 0u);
        dispatch_q3_stripe_gemm_b_mode(
            w_base, w_base + hi1_off, (const uint16_t *)(w_base + sc_off),
            rows, cols, batch, (float *)out_pv,
            eff_mode, udma_tile_cap, &udma_status_acc, &udma_flags_acc
        );
        t1 = read_utimer(); c1 = read_upcycle();
    } else if (subop >= 2u && subop <= 5u) {
        if (pra[2].buf.nLen < 52u || batch > 4u || (rows & 511u) != 0u) {
            hvx_leave(locked);
            return -2;
        }
        uint32_t hi1_off      = params[8];
        uint32_t up_off       = params[9];
        uint32_t is_silu      = params[10];
        uint32_t dst_dtype    = params[11];
        uint32_t dst_had_log2 = params[12];
        uint32_t dst_striped  = (pra[2].buf.nLen >= 56u) ? params[13] : 0u;
        const uint8_t *g_base = w_base;
        const uint8_t *u_base = w_base + up_off;
        uint32_t from_b1_bank = 0u;

        if (subop == 2u) {
            if (cols < 512u || (cols & 511u) != 0u) {
                hvx_leave(locked);
                return -2;
            }
            c0 = read_upcycle(); t0 = read_utimer();
            dispatch_q3_stripe_quant_xb(x_all, batch, cols, 0u);
            dispatch_q3_stripe_glu_b_mode(
                g_base, g_base + hi1_off, (const uint16_t *)(g_base + sc_off),
                u_base, u_base + hi1_off, (const uint16_t *)(u_base + sc_off),
                rows, cols, batch, is_silu, dst_dtype, dst_had_log2, dst_striped, 0u,
                eff_mode, &udma_status_acc, &udma_flags_acc
            );
            t1 = read_utimer(); c1 = read_upcycle();
        } else if (subop == 3u) {
            c0 = read_upcycle(); t0 = read_utimer();
            dispatch_q4_stripe_quant_xb(x_all, batch, cols);
            dispatch_q4_stripe_glu_b_mode(
                g_base, (const uint16_t *)(g_base + sc_off),
                u_base, (const uint16_t *)(u_base + sc_off),
                rows, cols, batch, is_silu, dst_dtype, dst_had_log2, dst_striped, 0u,
                eff_mode, &udma_status_acc, &udma_flags_acc
            );
            t1 = read_utimer(); c1 = read_upcycle();
        } else if (subop == 4u) {
            if (cols < 512u || (cols & 511u) != 0u) {
                hvx_leave(locked);
                return -2;
            }
            c0 = read_upcycle(); t0 = read_utimer();
            if (batch == 1u) {
                from_b1_bank = 1u;
                dispatch_quant_q3_act(x_all, cols);
                dispatch_q3_gemv_glu_quant_common(
                    g_base, g_base + hi1_off, (const uint16_t *)(g_base + sc_off),
                    u_base, u_base + hi1_off, (const uint16_t *)(u_base + sc_off),
                    rows, cols, is_silu, dst_dtype, dst_had_log2,
                    eff_mode, &udma_status_acc, &udma_flags_acc
                );
            } else {
                dispatch_quant_q3_xb(x_all, batch, cols);
                uint32_t dst_t_off = (dst_dtype == MAT_DTYPE_Q3_G32) ? 16u : 0u;
                g_ctx.job_kind = (eff_mode != 0u) ? JOB_KIND_Q3_GEMM_GLU_QUANT_B_UDMA : JOB_KIND_Q3_GEMM_GLU_QUANT_B;
                g_ctx.q3_glu_job.gate_lo2     = g_base;
                g_ctx.q3_glu_job.gate_hi1     = g_base + hi1_off;
                g_ctx.q3_glu_job.gate_sc      = (const uint16_t *)(g_base + sc_off);
                g_ctx.q3_glu_job.up_lo2       = u_base;
                g_ctx.q3_glu_job.up_hi1       = u_base + hi1_off;
                g_ctx.q3_glu_job.up_sc        = (const uint16_t *)(u_base + sc_off);
                g_ctx.q3_glu_job.rows         = rows;
                g_ctx.q3_glu_job.cols         = cols;
                g_ctx.q3_glu_job.batch        = batch;
                g_ctx.q3_glu_job.is_silu      = is_silu;
                g_ctx.q3_glu_job.dst_dtype    = dst_dtype;
                g_ctx.q3_glu_job.dst_had_log2 = dst_had_log2;
                g_ctx.q3_glu_job.dst_t_off    = dst_t_off;
                g_ctx.q3_glu_job.udma_mode    = eff_mode;
                g_ctx.q3_glu_job.udma_status  = 0u;
                g_ctx.q3_glu_job.udma_flags   = 0u;
                dispatch_current_job();
                hvx_glu_commit_dst_batch(rows >> 5, batch, dst_dtype, dst_t_off);
                udma_status_acc |= g_ctx.q3_glu_job.udma_status;
                udma_flags_acc  |= g_ctx.q3_glu_job.udma_flags;
            }
            t1 = read_utimer(); c1 = read_upcycle();
        } else {
            // subop == 5u: legacy Q4 fused GLU+quant
            c0 = read_upcycle(); t0 = read_utimer();
            if (batch == 1u) {
                from_b1_bank = 1u;
                dispatch_quant_act(x_all, cols);
                dispatch_q4_gemv_glu_quant_common(
                    g_base, (const uint16_t *)(g_base + sc_off),
                    u_base, (const uint16_t *)(u_base + sc_off),
                    rows, cols, is_silu, dst_dtype, dst_had_log2,
                    eff_mode, &udma_status_acc, &udma_flags_acc
                );
            } else {
                dispatch_quant_xb(x_all, batch, cols);
                uint32_t dst_t_off = (dst_dtype == MAT_DTYPE_Q4_G32) ? 16u : 0u;
                g_ctx.job_kind = (eff_mode != 0u) ? JOB_KIND_Q4_GEMM_GLU_QUANT_B_UDMA : JOB_KIND_Q4_GEMM_GLU_QUANT_B;
                g_ctx.glu_job.gate_qs      = g_base;
                g_ctx.glu_job.gate_sc      = (const uint16_t *)(g_base + sc_off);
                g_ctx.glu_job.up_qs        = u_base;
                g_ctx.glu_job.up_sc        = (const uint16_t *)(u_base + sc_off);
                g_ctx.glu_job.rows         = rows;
                g_ctx.glu_job.cols         = cols;
                g_ctx.glu_job.batch        = batch;
                g_ctx.glu_job.is_silu      = is_silu;
                g_ctx.glu_job.dst_dtype    = dst_dtype;
                g_ctx.glu_job.dst_had_log2 = dst_had_log2;
                g_ctx.glu_job.dst_t_off    = dst_t_off;
                g_ctx.glu_job.udma_mode    = eff_mode;
                g_ctx.glu_job.udma_status  = 0u;
                g_ctx.glu_job.udma_flags   = 0u;
                dispatch_current_job();
                hvx_glu_commit_dst_batch(rows >> 5, batch, dst_dtype, dst_t_off);
                udma_status_acc |= g_ctx.glu_job.udma_status;
                udma_flags_acc  |= g_ctx.glu_job.udma_flags;
            }
            t1 = read_utimer(); c1 = read_upcycle();
        }
        // Copy quantized output to out[0] AFTER timer stops for 0-bit verification
        copy_glu_quant_out_for_bench((uint8_t *)out_pv, out_len, rows, batch, dst_dtype, from_b1_bank, (subop <= 3u) ? dst_striped : 0u);
    } else {
        hvx_leave(locked);
        return -2;
    }

    hvx_leave(locked);

    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = batch;
    stats[3] = (eff_mode != 0u) ? udma_pack_stats(udma_status_acc, udma_flags_acc) : 0u;
    return 0;
}

static void run_q4_gemm_batch_hvx_chunked(
    const uint8_t *w_base, const uint16_t *sc_all, const float *x_all,
    uint32_t rows, uint32_t cols, uint32_t batch, float *y_all,
    uint32_t stripe_mode, uint32_t udma_req, uint32_t raw_tile_cap, uint32_t udma_tile_cap,
    uint32_t *udma_status_acc, uint32_t *udma_flags_acc
) {
    for (uint32_t t0 = 0u; t0 < batch; t0 += MAX_PREFILL_B) {
        uint32_t tb = batch - t0;
        if (tb > MAX_PREFILL_B) tb = MAX_PREFILL_B;
        const float *x_sub = x_all + (size_t)t0 * cols;
        float *y_sub = y_all + (size_t)t0 * rows;
        if (stripe_mode) {
            dispatch_q4_stripe_quant_xb(x_sub, tb, cols);
            if (udma_req == 1u || udma_req == 2u) {
                dispatch_q4_stripe_gemm_b_mode(
                    w_base, sc_all, rows, cols, tb, y_sub,
                    udma_req, raw_tile_cap, udma_status_acc, udma_flags_acc
                );
            } else if (udma_req == 3u) {
                dispatch_q4_stripe_gemm_b_mode(w_base, sc_all, rows, cols, tb, y_sub, 0u, 0u, NULL, NULL);
            } else {
                dispatch_q4_stripe_gemm_b(w_base, sc_all, rows, cols, tb, y_sub);
            }
        } else {
            dispatch_quant_xb(x_sub, tb, cols);
            if (udma_req == 1u || udma_req == 2u) {
                dispatch_q4_gemm_b_mode(
                    w_base, sc_all, rows, cols, tb, y_sub,
                    udma_req, udma_tile_cap, udma_status_acc, udma_flags_acc
                );
            } else if (udma_req == 3u) {
                dispatch_q4_gemm_b_mode(w_base, sc_all, rows, cols, tb, y_sub, 0u, UDMA_DEFAULT_TILE_CAP, NULL, NULL);
            } else {
                dispatch_q4_gemm_b(w_base, sc_all, rows, cols, tb, y_sub);
            }
        }
    }
}

static int op_q4_gemm_batch(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 3 || n_out < 2) return -1;
    const uint32_t *params = (const uint32_t *)pra[2].buf.pv;
    uint32_t rows = params[0];
    uint32_t cols = params[1];
    uint32_t sc_off = params[2];
    uint32_t batch = params[3];
    uint32_t dsp_va = params[4];
    uint32_t udma_req = (pra[2].buf.nLen >= 24u) ? params[5] : 0u;
    uint32_t raw_tile_cap = (pra[2].buf.nLen >= 28u) ? params[6] : 0u;
    uint32_t udma_tile_cap = raw_tile_cap ? raw_tile_cap : UDMA_DEFAULT_TILE_CAP;
    uint32_t flags = (pra[2].buf.nLen >= 32u) ? params[7] : 0u;
    if ((flags & ~(AEGON_GEMV_FLAG_TOP2 | AEGON_GEMV_FLAG_STRIPE | AEGON_GEMV_FLAG_HMX | AEGON_GEMV_FLAG_HMX_BENCH)) != 0u) return -2;
    uint32_t top2_mode      = (flags & AEGON_GEMV_FLAG_TOP2) ? 1u : 0u;
    uint32_t stripe_mode    = (flags & AEGON_GEMV_FLAG_STRIPE) ? 1u : 0u;
    uint32_t hmx_mode       = (flags & AEGON_GEMV_FLAG_HMX) ? 1u : 0u;
    uint32_t hmx_bench_mode = (flags & AEGON_GEMV_FLAG_HMX_BENCH) ? 1u : 0u;
    if (batch == 0u || batch > HMX_MAX_BATCH || cols > 16384u || (cols & 255u) != 0u) return -2;
    if (top2_mode && (hmx_mode || hmx_bench_mode || rows == 0u || batch > AEGON_TOP2_MAX_B || pra[n_in].buf.nLen < (size_t)batch * sizeof(aegon_top2_t))) return -2;
    if (stripe_mode && (!striped_vtcm_ready() || rows == 0u || cols < 256u)) return -2;
    if (hmx_bench_mode && pra[n_in + 1].buf.nLen < 16u * sizeof(uint64_t)) return -2;

    const uint8_t *w_base = dsp_va ? (const uint8_t *)(uintptr_t)dsp_va : (const uint8_t *)pra[0].buf.pv;
    const uint16_t *sc_all = (const uint16_t *)(w_base + sc_off);
    const float *x_all = (const float *)pra[1].buf.pv;
    float *y_all = (float *)pra[n_in].buf.pv;
    aegon_top2_t *y_top2 = (aegon_top2_t *)pra[n_in].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 1].buf.pv;

    int locked = 0;
    locked = hvx_enter();
    uint32_t udma_status_acc = 0u;
    uint32_t udma_flags_acc = 0u;

    if (hmx_bench_mode) {
        // Measure HVX on the same matrix first, then run full HMX breakdown + verified HMX into y_all.
        uint64_t hc0 = read_upcycle();
        uint64_t ht0 = read_utimer();
        run_q4_gemm_batch_hvx_chunked(
            w_base, sc_all, x_all, rows, cols, batch, y_all,
            stripe_mode, udma_req, raw_tile_cap, udma_tile_cap,
            &udma_status_acc, &udma_flags_acc
        );
        uint64_t ht1 = read_utimer();
        uint64_t hc1 = read_upcycle();

        hmx_bench_breakdown(x_all, w_base, sc_all, rows, cols, batch, y_all, stripe_mode, stats);
        stats[11] = hc1 - hc0;
        stats[12] = ht1 - ht0;
        if ((stats[2] & 1u) == 0u) {
            // HMX did not run (unavailable/disabled/failed): leave HVX output in y_all
            run_q4_gemm_batch_hvx_chunked(
                w_base, sc_all, x_all, rows, cols, batch, y_all,
                stripe_mode, udma_req, raw_tile_cap, udma_tile_cap,
                &udma_status_acc, &udma_flags_acc
            );
        }
        hvx_leave(locked);
        return 0;
    }

    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();

    if (hmx_mode) {
        hmx_prepare_act_f32(x_all, batch, cols);
        int ran = dispatch_q4_hmx_gemm_b(w_base, sc_all, rows, cols, batch, y_all, stripe_mode);
        if (!ran) {
            run_q4_gemm_batch_hvx_chunked(
                w_base, sc_all, x_all, rows, cols, batch, y_all,
                stripe_mode, udma_req, raw_tile_cap, udma_tile_cap,
                &udma_status_acc, &udma_flags_acc
            );
        }
        uint64_t t1 = read_utimer();
        uint64_t c1 = read_upcycle();
        hvx_leave(locked);
        stats[0] = c1 - c0;
        stats[1] = t1 - t0;
        stats[2] = batch;
        stats[3] = (uint64_t)(ran ? 1u : 0u) | ((uint64_t)(g_hmx.step & 0xffu) << 32);
        return 0;
    }

    if (top2_mode) {
        if (stripe_mode) {
            dispatch_q4_stripe_quant_xb(x_all, batch, cols);
            if (udma_req == 1u || udma_req == 2u) {
                dispatch_q4_stripe_gemm_b_top2_mode(
                    w_base, sc_all, rows, cols, batch, y_top2,
                    udma_req, raw_tile_cap, &udma_status_acc, &udma_flags_acc
                );
            } else if (udma_req == 3u) {
                dispatch_q4_stripe_gemm_b_top2_mode(w_base, sc_all, rows, cols, batch, y_top2, 0u, 0u, NULL, NULL);
            } else {
                dispatch_q4_stripe_gemm_b_top2(w_base, sc_all, rows, cols, batch, y_top2);
            }
        } else {
            dispatch_quant_xb(x_all, batch, cols);
            if (udma_req == 1u || udma_req == 2u) {
                dispatch_q4_gemm_b_top2_mode(
                    w_base, sc_all, rows, cols, batch, y_top2,
                    udma_req, udma_tile_cap, &udma_status_acc, &udma_flags_acc
                );
            } else if (udma_req == 3u) {
                dispatch_q4_gemm_b_top2_mode(w_base, sc_all, rows, cols, batch, y_top2, 0u, UDMA_DEFAULT_TILE_CAP, NULL, NULL);
            } else {
                dispatch_q4_gemm_b_top2(w_base, sc_all, rows, cols, batch, y_top2);
            }
        }
    } else {
        run_q4_gemm_batch_hvx_chunked(
            w_base, sc_all, x_all, rows, cols, batch, y_all,
            stripe_mode, udma_req, raw_tile_cap, udma_tile_cap,
            &udma_status_acc, &udma_flags_acc
        );
    }

    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    hvx_leave(locked);

    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    stats[2] = batch;
    stats[3] = (udma_req == 1u || udma_req == 2u)
        ? udma_pack_stats(udma_status_acc, udma_flags_acc)
        : 0u;
    return 0;
}

// Method 11: Sub-4-bit Symmetric 2.5 bpw Q2_G32 GEMV on 4-HVX (44.4% less DRAM than Q4_G32!)
// in[0]: dummy (if dsp_va != 0) or weight_buf
// in[1]: x[cols] f32
// in[2]: uint32_t[4..7] { rows, cols, sc_off, dsp_va, [iters], [udma_mode], [udma_tile_cap] }
// out[0]: y[rows] f32
// out[1]: uint64_t[4] stats:
//   legacy (in[2] < 20B): { cycles, utimer_ticks, rows, cols }
//   extended (in[2] >= 20B): { cycles, utimer_ticks, mat_bytes * iters, udma_packed_stats }
static int op_q2_g32_gemv(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 3 || n_out < 2) return -1;
    if (pra[2].buf.nLen < 16u || pra[n_in + 1].buf.nLen < 32u) return -2;
    const uint32_t *params = (const uint32_t *)pra[2].buf.pv;
    uint32_t rows          = params[0];
    uint32_t cols          = params[1];
    uint32_t sc_off        = params[2];
    uint32_t dsp_va        = params[3];
    uint32_t extended      = (pra[2].buf.nLen >= 20u) ? 1u : 0u;
    uint32_t iters         = (extended && params[4] > 0u) ? params[4] : 1u;
    uint32_t udma_mode     = (pra[2].buf.nLen >= 24u) ? params[5] : 0u;
    uint32_t udma_tile_cap = (pra[2].buf.nLen >= 28u && params[6] > 0u) ? params[6] : UDMA_DEFAULT_TILE_CAP;
    if (rows == 0u || cols < 512u || cols > 12288u || (cols & 511u) != 0u) return -2;

    const uint8_t *w_base = dsp_va ? (const uint8_t *)(uintptr_t)dsp_va : (const uint8_t *)pra[0].buf.pv;
    const float *x = (const float *)pra[1].buf.pv;
    float *y = (float *)pra[n_in].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 1].buf.pv;

    int locked = 0;
    locked = hvx_enter();
    uint32_t udma_status_acc = 0u;
    uint32_t udma_flags_acc  = 0u;

    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    for (uint32_t it = 0u; it < iters; it++) {
        quantize_act_q2g32(x, cols, g_x_q2g[0], g_x_q2g[1], g_x_q2g[2], g_x_q2g[3], g_x_q2g_sc_hf, g_x_q2g_sum_x3);
        if (udma_mode != 0u && g_ctx.vtcm_bytes >= UDMA_VTCM_MIN_BYTES) {
            dispatch_q2_g32_gemv_udma(
                w_base, (const uint16_t *)(w_base + sc_off), rows, cols, y,
                udma_mode, udma_tile_cap, &udma_status_acc, &udma_flags_acc
            );
        } else {
            dispatch_q2_g32_gemv(w_base, (const uint16_t *)(w_base + sc_off), rows, cols, y);
        }
    }
    uint64_t t1 = read_utimer();
    uint64_t c1 = read_upcycle();
    hvx_leave(locked);

    stats[0] = c1 - c0;
    stats[1] = t1 - t0;
    if (extended) {
        uint64_t mat_bytes = (uint64_t)rows * (uint64_t)((cols >> 2) + ((cols >> 5) << 1));
        stats[2] = mat_bytes * (uint64_t)iters;
        stats[3] = udma_pack_stats(udma_status_acc, udma_flags_acc);
    } else {
        stats[2] = rows;
        stats[3] = cols;
    }
    return 0;
}
