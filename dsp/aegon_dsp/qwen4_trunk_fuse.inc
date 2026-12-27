#ifndef AEGON_QWEN4_TRUNK_FUSE_INC
#define AEGON_QWEN4_TRUNK_FUSE_INC

static uint32_t g_q4_trunk_fuse = 1u;

typedef struct {
    HVX_Vector x_lo0;
    HVX_Vector x_hi0;
    HVX_Vector v_xsum_rep4;
    HVX_Vector v_xsc_rep8;
    HVX_Vector v_0f;
    HVX_Vector v_zero;
    HVX_Vector v_inv_hc;
} hc_up_ctx_t;

__attribute__((noinline))
static void hc_up_mix_tile128_compute(
    const uint8_t * const *qs_s,
    const uint16_t * const *sc_s,
    const float *hc_norm_buf,
    float *mixed_out,
    uint32_t hs,
    uint32_t hc,
    uint32_t d_cur,
    const hc_up_ctx_t *ctx
) {
    HVX_Vector *mv = (HVX_Vector *)mixed_out;
    HVX_Vector x_lo0 = ctx->x_lo0;
    HVX_Vector x_hi0 = ctx->x_hi0;
    HVX_Vector v_xsum_rep4 = ctx->v_xsum_rep4;
    HVX_Vector v_xsc_rep8 = ctx->v_xsc_rep8;
    HVX_Vector v_0f = ctx->v_0f;
    HVX_Vector v_zero = ctx->v_zero;
    HVX_Vector v_inv_hc = ctx->v_inv_hc;

    Q4S_NO_UNROLL
    for (uint32_t rv = 0u; rv < 4u; rv++) {
        uint32_t r_loc = rv << 5;
        uint32_t vec_idx = (d_cur >> 5) + rv;
        HVX_Vector mix_acc = v_zero;
        Q4S_NO_UNROLL
        for (uint32_t s = 0u; s < hc; s++) {
            const HVX_Vector *qr = (const HVX_Vector *)qs_s[s] + r_loc;
            const uint16_t *sr = sc_s[s] + ((size_t)r_loc << 3);
            HVX_Vector o0 = q4s_cols256_pack8(qr +  0u, sr +   0u, x_lo0, x_hi0, v_xsum_rep4, v_xsc_rep8, v_0f);
            HVX_Vector o1 = q4s_cols256_pack8(qr +  8u, sr +  64u, x_lo0, x_hi0, v_xsum_rep4, v_xsc_rep8, v_0f);
            HVX_Vector o2 = q4s_cols256_pack8(qr + 16u, sr + 128u, x_lo0, x_hi0, v_xsum_rep4, v_xsc_rep8, v_0f);
            HVX_Vector o3 = q4s_cols256_pack8(qr + 24u, sr + 192u, x_lo0, x_hi0, v_xsum_rep4, v_xsc_rep8, v_0f);
            HVX_Vector v_up = q4s_fold4_sf(q4s_fold8(o0, o1), q4s_fold8(o2, o3));
            HVX_Vector sg = hvx_sigmoid_fast(v_up);
            const HVX_Vector *hn_s = (const HVX_Vector *)(hc_norm_buf + (size_t)s * hs);
            mix_acc = Q6_Vqf32_vadd_Vqf32Vqf32(mix_acc, Q6_Vqf32_vmpy_VsfVsf(sg, hn_s[vec_idx]));
        }
        mv[vec_idx] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(mix_acc), v_inv_hc));
    }
}

__attribute__((noinline))
static void hc_up_quant_tile128(
    const float *mixed_out,
    uint32_t d_cur,
    uint32_t tile_idx,
    HVX_Vector *acc_lo_io, HVX_Vector *acc_hi_io,
    HVX_Vector *vlo_dst, HVX_Vector *vhi_dst,
    uint16_t *sc_hf_dst, float *sc_f32_dst, int32_t *sum_x8_dst
) {
    const HVX_Vector *mv = (const HVX_Vector *)mixed_out;
    HVX_Vector acc_lo = *acc_lo_io;
    HVX_Vector acc_hi = *acc_hi_io;
    uint32_t base = d_cur >> 5;
    Q4S_NO_UNROLL
    for (uint32_t rv = 0u; rv < 4u; rv++) {
        uint32_t vec_idx = base + rv;
        HVX_Vector vb = hvx_quant_group32_vec(mv[vec_idx], &sc_hf_dst[vec_idx], &sc_f32_dst[vec_idx], &sum_x8_dst[vec_idx]);
        acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
        acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
    }
    if ((tile_idx & 1u) != 0u) {
        uint32_t g8 = d_cur >> 8;
        vlo_dst[g8] = acc_lo;
        vhi_dst[g8] = acc_hi;
        acc_lo = Q6_V_vzero();
        acc_hi = Q6_V_vzero();
    }
    *acc_lo_io = acc_lo;
    *acc_hi_io = acc_hi;
}

static inline void hc_up_mix_quant_tile128(
    const uint8_t * const *qs_s,
    const uint16_t * const *sc_s,
    const float *hc_norm_buf,
    float *mixed_out,
    uint32_t hs,
    uint32_t hc,
    uint32_t d_cur,
    uint32_t tile_idx,
    uint32_t quant_q4,
    const hc_up_ctx_t *ctx,
    HVX_Vector *acc_lo_io, HVX_Vector *acc_hi_io,
    HVX_Vector *vlo_dst, HVX_Vector *vhi_dst,
    uint16_t *sc_hf_dst, float *sc_f32_dst, int32_t *sum_x8_dst
) {
    hc_up_mix_tile128_compute(qs_s, sc_s, hc_norm_buf, mixed_out, hs, hc, d_cur, ctx);
    if (quant_q4) {
        hc_up_quant_tile128(
            mixed_out, d_cur, tile_idx, acc_lo_io, acc_hi_io,
            vlo_dst, vhi_dst, sc_hf_dst, sc_f32_dst, sum_x8_dst
        );
    }
}

__attribute__((noinline))
static void hc_up_accum_stream_rows(
    const uint8_t *qs_s,
    const uint16_t *sc_s,
    const float *hc_norm_buf,
    HVX_Vector *mix_acc_thr,
    uint32_t hs,
    uint32_t s,
    uint32_t d0,
    uint32_t n_vec,
    const hc_up_ctx_t *ctx
) {
    HVX_Vector x_lo0 = ctx->x_lo0;
    HVX_Vector x_hi0 = ctx->x_hi0;
    HVX_Vector v_xsum_rep4 = ctx->v_xsum_rep4;
    HVX_Vector v_xsc_rep8 = ctx->v_xsc_rep8;
    HVX_Vector v_0f = ctx->v_0f;
    HVX_Vector v_zero = ctx->v_zero;
    const HVX_Vector *hn_s = (const HVX_Vector *)(hc_norm_buf + (size_t)s * hs);

    Q4S_NO_UNROLL
    for (uint32_t rv = 0u; rv < n_vec; rv++) {
        uint32_t r_loc = rv << 5;
        uint32_t vec_idx = (d0 >> 5) + rv;
        const HVX_Vector *qr = (const HVX_Vector *)qs_s + r_loc;
        const uint16_t *sr = sc_s + ((size_t)r_loc << 3);
        HVX_Vector o0 = q4s_cols256_pack8(qr +  0u, sr +   0u, x_lo0, x_hi0, v_xsum_rep4, v_xsc_rep8, v_0f);
        HVX_Vector o1 = q4s_cols256_pack8(qr +  8u, sr +  64u, x_lo0, x_hi0, v_xsum_rep4, v_xsc_rep8, v_0f);
        HVX_Vector o2 = q4s_cols256_pack8(qr + 16u, sr + 128u, x_lo0, x_hi0, v_xsum_rep4, v_xsc_rep8, v_0f);
        HVX_Vector o3 = q4s_cols256_pack8(qr + 24u, sr + 192u, x_lo0, x_hi0, v_xsum_rep4, v_xsc_rep8, v_0f);
        HVX_Vector v_up = q4s_fold4_sf(q4s_fold8(o0, o1), q4s_fold8(o2, o3));
        HVX_Vector sg = hvx_sigmoid_fast(v_up);
        HVX_Vector term = Q6_Vqf32_vmpy_VsfVsf(sg, hn_s[vec_idx]);
        mix_acc_thr[rv] = (s == 0u)
            ? Q6_Vqf32_vadd_Vqf32Vqf32(v_zero, term)
            : Q6_Vqf32_vadd_Vqf32Vqf32(mix_acc_thr[rv], term);
    }
}

__attribute__((noinline))
static void run_hc_up_mix_quant_slice(uint32_t tid) {
    const hc_up_mix_quant_job_t *j = &g_ctx.hc_umq_job;
    uint32_t hs = j->hs;
    uint32_t hc = j->hc;
    uint32_t nt = g_ctx.n_threads;
    uint32_t n_g8 = hs >> 8;
    uint32_t chunk_g8 = (n_g8 + nt - 1u) / nt;
    uint32_t g8_0 = tid * chunk_g8;
    uint32_t g8_1 = g8_0 + chunk_g8;
    if (g8_0 >= n_g8) return;
    if (g8_1 > n_g8) g8_1 = n_g8;

    uint32_t d0 = g8_0 << 8;
    uint32_t d1 = g8_1 << 8;
    uint32_t n_rows = d1 - d0;
    uint32_t quant_q4 = j->quant_q4;
    uint32_t nxt_bank = g_ctx.act_bank ^ 1u;
    HVX_Vector *vlo_dst = (HVX_Vector *)g_x_lo_l2[nxt_bank];
    HVX_Vector *vhi_dst = (HVX_Vector *)g_x_hi_l2[nxt_bank];
    uint16_t *sc_hf_dst = g_x_sc_hf_l2[nxt_bank];
    float *sc_f32_dst   = g_x_sc_f32_l2[nxt_bank];
    int32_t *sum_x8_dst = g_x_sum_l2[nxt_bank];

    HVX_Vector x_sum0 = ((const HVX_Vector *)g_ctx.x_sum_x8)[0];
    HVX_Vector x_sc0  = ((const HVX_Vector *)g_ctx.x_sc_hf)[0];
    HVX_Vector v_zero = Q6_V_vzero();
    hc_up_ctx_t ctx;
    ctx.x_lo0       = ((const HVX_Vector *)g_ctx.x_lo)[0];
    ctx.x_hi0       = ((const HVX_Vector *)g_ctx.x_hi)[0];
    ctx.v_xsum_rep4 = q4s_rep32_x4(x_sum0, v_zero);
    ctx.v_xsc_rep8  = q4s_rep16_x8(x_sc0, v_zero);
    ctx.v_0f        = Q6_Vb_vsplat_R(0x0f);
    ctx.v_zero      = v_zero;
    ctx.v_inv_hc    = hvx_splat_f32(j->inv_hc);

    HVX_Vector acc_lo = v_zero;
    HVX_Vector acc_hi = v_zero;
    uint32_t use_udma = (j->udma_mode != 0u
        && __atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) == 0u
        && g_ctx.vtcm_bytes >= UDMA_VTCM_MIN_BYTES
        && hc <= 4u) ? 1u : 0u;

    if (use_udma && hc == 4u && n_rows <= 512u && (n_rows & 127u) == 0u && tid < MAX_WORKERS) {
        _Static_assert(512u * 128u + 512u * 16u + 1024u <= UDMA_SLOT_BYTES, "HC up stream-major UDMA tile exceeds UDMA_SLOT_BYTES");
        _Static_assert((size_t)MAX_WORKERS * 512u * sizeof(float) <= 32u * 1024u, "HC up stream-major mix_acc exceeds hc_up_buf");

        uint8_t *slot_buf[2];
        slot_buf[0] = g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES;
        slot_buf[1] = slot_buf[0] + UDMA_SLOT_BYTES;
        udma_desc_slot_t *desc_bank[2];
        desc_bank[0] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 0u;
        desc_bank[1] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 4u;
        uint32_t ctrl_flags = udma_mode_ctrl_flags(j->udma_mode);
        uint32_t qs_bytes = n_rows * 128u;
        uint32_t sc_bytes = n_rows * 16u;
        uint32_t n_vec = n_rows >> 5;
        HVX_Vector *mix_acc_thr = (HVX_Vector *)(g_l2_scratch + 32u * 1024u) + (size_t)tid * 16u;

        uint32_t cur = 0u;
        {
            udma_desc_1d_t *dq = &desc_bank[0][0].d1;
            udma_desc_1d_t *ds = &desc_bank[0][1].d1;
            udma_build_1d(dq, ds,   j->up_qs + (size_t)d0 * 128u, slot_buf[0] + 0u,          qs_bytes, ctrl_flags);
            udma_build_1d(ds, NULL, j->up_sc + (size_t)d0 *   8u, slot_buf[0] + 64u * 1024u, sc_bytes, ctrl_flags);
            udma_desc_clean_nosync(dq);
            udma_desc_clean_nosync(ds);
            udma_desc_sync();
            udma_start(dq);
        }

        for (uint32_t s = 0u; s < hc; s++) {
            uint32_t nxt = cur ^ 1u;
            if (s + 1u < hc) {
                size_t row_off = (size_t)(s + 1u) * hs + d0;
                udma_desc_1d_t *dq = &desc_bank[nxt][0].d1;
                udma_desc_1d_t *ds = &desc_bank[nxt][1].d1;
                udma_build_1d(dq, ds,   j->up_qs + row_off * 128u, slot_buf[nxt] + 0u,          qs_bytes, ctrl_flags);
                udma_build_1d(ds, NULL, j->up_sc + row_off *   8u, slot_buf[nxt] + 64u * 1024u, sc_bytes, ctrl_flags);
                udma_desc_clean_nosync(dq);
                udma_desc_clean_nosync(ds);
                udma_desc_sync();
            }

            uint32_t dm_raw = 0u;
            int rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
            if (rc != UDMA_OK) {
                __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
                for (; s < hc; s++) {
                    size_t row_off = (size_t)s * hs + d0;
                    hc_up_accum_stream_rows(
                        j->up_qs + row_off * 128u, j->up_sc + row_off * 8u,
                        j->hc_norm_buf, mix_acc_thr, hs, s, d0, n_vec, &ctx
                    );
                }
                break;
            }
            if (s + 1u < hc) {
                udma_start(&desc_bank[nxt][0].d1);
            }
            hc_up_accum_stream_rows(
                slot_buf[cur] + 0u, (const uint16_t *)(slot_buf[cur] + 64u * 1024u),
                j->hc_norm_buf, mix_acc_thr, hs, s, d0, n_vec, &ctx
            );
            cur = nxt;
        }

        HVX_Vector *mv = (HVX_Vector *)j->mixed_out;
        HVX_Vector v_inv_hc = ctx.v_inv_hc;
        Q4S_NO_UNROLL
        for (uint32_t rv = 0u; rv < n_vec; rv++) {
            mv[(d0 >> 5) + rv] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(mix_acc_thr[rv]), v_inv_hc));
        }
        if (quant_q4) {
            uint32_t tile_idx = 0u;
            for (uint32_t d_cur = d0; d_cur < d1; d_cur += 128u, tile_idx++) {
                hc_up_quant_tile128(
                    j->mixed_out, d_cur, tile_idx, &acc_lo, &acc_hi,
                    vlo_dst, vhi_dst, sc_hf_dst, sc_f32_dst, sum_x8_dst
                );
            }
        }
    } else if (use_udma) {
        _Static_assert(4u * 32u * 1024u <= UDMA_SLOT_BYTES, "HC up mix UDMA 4-stream partition exceeds UDMA_SLOT_BYTES");
        _Static_assert(128u * 128u + 128u * 16u + 1024u <= 32u * 1024u, "HC up mix per-stream tile exceeds 32KB");
        _Static_assert(2u * 4u * 2u <= UDMA_DESC_SLOTS_PER_THR, "HC up mix double-buffered descriptors exceed UDMA_DESC_SLOTS_PER_THR");

        uint8_t *slot_buf[2];
        slot_buf[0] = g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES;
        slot_buf[1] = slot_buf[0] + UDMA_SLOT_BYTES;
        udma_desc_slot_t *desc_bank[2];
        desc_bank[0] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 0u;
        desc_bank[1] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 8u;
        uint32_t ctrl_flags = udma_mode_ctrl_flags(j->udma_mode);

        uint32_t cur = 0u;
        uint32_t d_cur = d0;
        uint32_t tile_idx = 0u;
        {
            for (uint32_t s = 0u; s < hc; s++) {
                udma_desc_1d_t *dq = &desc_bank[0][s * 2u + 0u].d1;
                udma_desc_1d_t *ds = &desc_bank[0][s * 2u + 1u].d1;
                void *nxt_d = (s + 1u < hc) ? (void *)&desc_bank[0][(s + 1u) * 2u].d1 : NULL;
                size_t row_off = (size_t)s * hs + d_cur;
                udma_build_1d(dq, ds,    j->up_qs + row_off * 128u, slot_buf[0] + s * 32768u +     0u, 128u * 128u, ctrl_flags);
                udma_build_1d(ds, nxt_d, j->up_sc + row_off *   8u, slot_buf[0] + s * 32768u + 16384u, 128u *  16u, ctrl_flags);
                udma_desc_clean_nosync(dq);
                udma_desc_clean_nosync(ds);
            }
            udma_desc_sync();
            udma_start(&desc_bank[0][0].d1);
        }

        while (d_cur < d1) {
            uint32_t d_next = d_cur + 128u;
            uint32_t nxt = cur ^ 1u;
            if (d_next < d1) {
                for (uint32_t s = 0u; s < hc; s++) {
                    udma_desc_1d_t *dq = &desc_bank[nxt][s * 2u + 0u].d1;
                    udma_desc_1d_t *ds = &desc_bank[nxt][s * 2u + 1u].d1;
                    void *nxt_d = (s + 1u < hc) ? (void *)&desc_bank[nxt][(s + 1u) * 2u].d1 : NULL;
                    size_t row_off = (size_t)s * hs + d_next;
                    udma_build_1d(dq, ds,    j->up_qs + row_off * 128u, slot_buf[nxt] + s * 32768u +     0u, 128u * 128u, ctrl_flags);
                    udma_build_1d(ds, nxt_d, j->up_sc + row_off *   8u, slot_buf[nxt] + s * 32768u + 16384u, 128u *  16u, ctrl_flags);
                    udma_desc_clean_nosync(dq);
                    udma_desc_clean_nosync(ds);
                }
                udma_desc_sync();
            }

            uint32_t dm_raw = 0u;
            int rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
            if (rc != UDMA_OK) {
                __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
                for (; d_cur < d1; d_cur += 128u, tile_idx++) {
                    const uint8_t *qs_s[4];
                    const uint16_t *sc_s[4];
                    for (uint32_t s = 0u; s < hc; s++) {
                        size_t row_off = (size_t)s * hs + d_cur;
                        qs_s[s] = j->up_qs + row_off * 128u;
                        sc_s[s] = j->up_sc + row_off *   8u;
                    }
                    hc_up_mix_quant_tile128(
                        qs_s, sc_s, j->hc_norm_buf, j->mixed_out, hs, hc, d_cur, tile_idx, quant_q4,
                        &ctx, &acc_lo, &acc_hi, vlo_dst, vhi_dst, sc_hf_dst, sc_f32_dst, sum_x8_dst
                    );
                }
                break;
            }
            if (d_next < d1) {
                udma_start(&desc_bank[nxt][0].d1);
            }

            const uint8_t *qs_s[4];
            const uint16_t *sc_s[4];
            for (uint32_t s = 0u; s < hc; s++) {
                qs_s[s] = slot_buf[cur] + s * 32768u + 0u;
                sc_s[s] = (const uint16_t *)(slot_buf[cur] + s * 32768u + 16384u);
            }
            hc_up_mix_quant_tile128(
                qs_s, sc_s, j->hc_norm_buf, j->mixed_out, hs, hc, d_cur, tile_idx, quant_q4,
                &ctx, &acc_lo, &acc_hi, vlo_dst, vhi_dst, sc_hf_dst, sc_f32_dst, sum_x8_dst
            );
            d_cur = d_next;
            tile_idx++;
            cur = nxt;
        }
    } else {
        uint32_t tile_idx = 0u;
        for (uint32_t d_cur = d0; d_cur < d1; d_cur += 128u, tile_idx++) {
            const uint8_t *qs_s[4];
            const uint16_t *sc_s[4];
            for (uint32_t s = 0u; s < hc; s++) {
                size_t row_off = (size_t)s * hs + d_cur;
                qs_s[s] = j->up_qs + row_off * 128u;
                sc_s[s] = j->up_sc + row_off *   8u;
                if (d_cur + 128u < d1) {
                    l2fetch_1d(qs_s[s] + 128u * 128u, 128u * 128u);
                    l2fetch_1d(sc_s[s] + 128u *   8u, 128u *  16u);
                }
            }
            hc_up_mix_quant_tile128(
                qs_s, sc_s, j->hc_norm_buf, j->mixed_out, hs, hc, d_cur, tile_idx, quant_q4,
                &ctx, &acc_lo, &acc_hi, vlo_dst, vhi_dst, sc_hf_dst, sc_f32_dst, sum_x8_dst
            );
        }
    }

    if (quant_q4 && tid == 0u) {
        uint32_t n_groups = hs >> 5;
        uint32_t pad_end = (n_groups + 63u) & ~63u;
        for (uint32_t g = n_groups; g < pad_end; g++) {
            sc_f32_dst[g] = 0.0f;
            sc_hf_dst[g] = 0u;
            sum_x8_dst[g] = 0;
        }
    }
}

static __attribute__((always_inline)) inline uint32_t q4_multi_next_tile(
    const q4_gemv_multi_job_t *mj, uint32_t g_cur, uint32_t g1, uint32_t tile_rows,
    uint32_t *out_m, uint32_t *out_r, uint32_t *out_take
) {
    if (g_cur >= g1) return 0u;
    uint32_t base = 0u;
    for (uint32_t m = 0u; m < mj->n_mats; m++) {
        uint32_t seg_end = base + mj->rows[m];
        if (g_cur < seg_end) {
            uint32_t lim = (g1 < seg_end) ? g1 : seg_end;
            uint32_t take = lim - g_cur;
            if (take > tile_rows) take = tile_rows;
            *out_m = m;
            *out_r = g_cur - base;
            *out_take = take;
            return 1u;
        }
        base = seg_end;
    }
    return 0u;
}

static void run_q4_multi_fallback(
    const q4_gemv_multi_job_t *mj, uint32_t g_start, uint32_t g1,
    HVX_Vector v_tail_mask, uint64_t *sc_pad64
) {
    uint32_t base = 0u;
    for (uint32_t m = 0u; m < mj->n_mats; m++) {
        uint32_t seg_end = base + mj->rows[m];
        uint32_t lo = (g_start > base) ? g_start : base;
        uint32_t hi = (g1 < seg_end) ? g1 : seg_end;
        if (lo < hi) {
            gemv_job_t tmp;
            tmp.qs_all = mj->qs[m];
            tmp.sc_all = mj->sc[m];
            tmp.rows   = mj->rows[m];
            tmp.cols   = mj->cols;
            tmp.out    = mj->out[m];
            run_q4_gemv_fallback_range(&tmp, lo - base, hi - base, v_tail_mask, sc_pad64);
        }
        base = seg_end;
    }
}

__attribute__((noinline))
static void run_q4_gemv_multi_slice(uint32_t tid) {
    const q4_gemv_multi_job_t *mj = &g_ctx.q4_multi_job;
    uint32_t total_rows = 0u;
    for (uint32_t m = 0u; m < mj->n_mats; m++) total_rows += mj->rows[m];
    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (total_rows + nt - 1u) / nt;
    uint32_t g0 = tid * chunk;
    uint32_t g1 = g0 + chunk;
    if (g0 >= total_rows) return;
    if (g1 > total_rows) g1 = total_rows;

    uint32_t cols = mj->cols;
    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1;
    uint32_t rem_hvx = (cols >> 8) & 7u;
    uint32_t rem_u64 = rem_hvx << 1;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_tail_mask = v_zero;
    if (rem_hvx > 0u) {
        *(HVX_Vector *)sc_pad64 = v_zero;
        for (uint32_t k = 0u; k < rem_u64; k++) sc_pad64[k] = ~0ULL;
        v_tail_mask = *(const HVX_Vector *)sc_pad64;
    }

    uint32_t max_q_rows = (96u * 1024u) / q_stride;
    uint32_t max_s_rows = (31u * 1024u) / sc_row_bytes;
    uint32_t tile_rows = max_q_rows < max_s_rows ? max_q_rows : max_s_rows;
    uint32_t default_cap = (cols == 256u) ? 512u
        : (cols == 512u) ? 256u
        : (cols == 1024u) ? 128u
        : (cols == 2048u) ? 96u
        : UDMA_DEFAULT_TILE_CAP;
    if (tile_rows > default_cap) tile_rows = default_cap;
    tile_rows &= ~1u;

    if (mj->udma_mode == 0u
        || __atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) != 0u
        || g_ctx.vtcm_bytes < UDMA_VTCM_MIN_BYTES
        || (cols & 255u) != 0u
        || tile_rows < 2u) {
        run_q4_multi_fallback(mj, g0, g1, v_tail_mask, sc_pad64);
        return;
    }

    uint8_t *slot_buf[2];
    slot_buf[0] = g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES;
    slot_buf[1] = slot_buf[0] + UDMA_SLOT_BYTES;
    udma_desc_slot_t *desc_bank[2];
    desc_bank[0] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 0u;
    desc_bank[1] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 4u;
    uint32_t ctrl_flags = udma_mode_ctrl_flags(mj->udma_mode);

    uint32_t cur = 0u;
    uint32_t g_cur = g0;
    uint32_t m_cur = 0u, r_cur = 0u, take_cur = 0u;
    if (!q4_multi_next_tile(mj, g_cur, g1, tile_rows, &m_cur, &r_cur, &take_cur)) return;
    {
        udma_desc_1d_t *dq = &desc_bank[0][0].d1;
        udma_desc_1d_t *ds = &desc_bank[0][1].d1;
        udma_build_1d(dq, ds,   mj->qs[m_cur] + (size_t)r_cur * q_stride, slot_buf[0] + 0u,          take_cur * q_stride,     ctrl_flags);
        udma_build_1d(ds, NULL, mj->sc[m_cur] + (size_t)r_cur * n_groups, slot_buf[0] + 96u * 1024u, take_cur * sc_row_bytes, ctrl_flags);
        udma_desc_clean_nosync(dq);
        udma_desc_clean_nosync(ds);
        udma_desc_sync();
        udma_start(dq);
    }

    while (g_cur < g1) {
        uint32_t g_next = g_cur + take_cur;
        uint32_t m_next = 0u, r_next = 0u, take_next = 0u;
        uint32_t nxt = cur ^ 1u;
        uint32_t has_next = q4_multi_next_tile(mj, g_next, g1, tile_rows, &m_next, &r_next, &take_next);
        if (has_next) {
            udma_desc_1d_t *dq = &desc_bank[nxt][0].d1;
            udma_desc_1d_t *ds = &desc_bank[nxt][1].d1;
            udma_build_1d(dq, ds,   mj->qs[m_next] + (size_t)r_next * q_stride, slot_buf[nxt] + 0u,          take_next * q_stride,     ctrl_flags);
            udma_build_1d(ds, NULL, mj->sc[m_next] + (size_t)r_next * n_groups, slot_buf[nxt] + 96u * 1024u, take_next * sc_row_bytes, ctrl_flags);
            udma_desc_clean_nosync(dq);
            udma_desc_clean_nosync(ds);
            udma_desc_sync();
        }

        uint32_t dm_raw = 0u;
        int rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
        if (rc != UDMA_OK) {
            __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
            run_q4_multi_fallback(mj, g_cur, g1, v_tail_mask, sc_pad64);
            break;
        }
        if (has_next) {
            udma_start(&desc_bank[nxt][0].d1);
        }

        const uint8_t *qs_tile = slot_buf[cur];
        const uint16_t *sc_tile = (const uint16_t *)(slot_buf[cur] + 96u * 1024u);
        run_q4_gemv_subblock_vtcm(qs_tile, sc_tile, mj->out[m_cur] + r_cur, take_cur, cols, v_tail_mask);

        g_cur = g_next;
        m_cur = m_next;
        r_cur = r_next;
        take_cur = take_next;
        cur = nxt;
    }
}

__attribute__((noinline))
static void dn_conv_silu_range(
    const float *x, const float *w, float *conv_hist, float *out,
    uint32_t dim, uint32_t c0, uint32_t c1
) {
    float *h0 = conv_hist;
    float *h1 = conv_hist + dim;
    float *h2 = conv_hist + 2u * dim;
    uint32_t c = c0;
    for (; c + 32u <= c1; c += 32u) {
        HVX_Vector vw0, vw1, vw2, vw3;
        hvx_load_conv4_weights(w + (c << 2), &vw0, &vw1, &vw2, &vw3);
        HVX_Vector a0 = hvx_load_unaligned(h0 + c);
        HVX_Vector a1 = hvx_load_unaligned(h1 + c);
        HVX_Vector a2 = hvx_load_unaligned(h2 + c);
        HVX_Vector a3 = (((uintptr_t)(x + c)) & 127u) == 0u ? *(const HVX_Vector *)(x + c) : hvx_load_unaligned(x + c);
        HVX_Vector s = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vw0, a0), Q6_Vqf32_vmpy_VsfVsf(vw1, a1)),
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vw2, a2), Q6_Vqf32_vmpy_VsfVsf(vw3, a3))
        );
        HVX_Vector y = hvx_silu_fast(Q6_Vsf_equals_Vqf32(s));
        if ((((uintptr_t)(out + c)) & 127u) == 0u) *(HVX_Vector *)(out + c) = y;
        else hvx_store_unaligned(out + c, y);
        hvx_store_unaligned(h0 + c, a1);
        hvx_store_unaligned(h1 + c, a2);
        hvx_store_unaligned(h2 + c, a3);
    }
    for (; c < c1; c++) {
        const float *wc = w + (c << 2);
        float a0 = h0[c], a1 = h1[c], a2 = h2[c], a3 = x[c];
        float s = wc[0] * a0 + wc[1] * a1 + wc[2] * a2 + wc[3] * a3;
        out[c] = dsp_silu_fast(s);
        h0[c] = a1; h1[c] = a2; h2[c] = a3;
    }
}

__attribute__((noinline))
static void run_q4_dn_qkv_beta_conv_slice(uint32_t tid) {
    const q4_dn_qkv_beta_conv_job_t *dj = &g_ctx.dn_qbc_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t total_rows = dj->qkv_total_rows;
    uint32_t qkv_dim = dj->qkv_dim;
    uint32_t cols = dj->cols;
    uint32_t chunk = (total_rows + nt - 1u) / nt;
    uint32_t r0 = tid * chunk;
    uint32_t r1 = r0 + chunk;
    if (r1 > total_rows) r1 = total_rows;

    uint32_t ba_rows = dj->ba_rows;
    uint32_t ba_chunk = (ba_rows + nt - 1u) / nt;
    uint32_t ba_r0 = tid * ba_chunk;
    uint32_t ba_r1 = ba_r0 + ba_chunk;
    if (ba_r1 > ba_rows) ba_r1 = ba_rows;

    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    uint32_t sc_row_bytes = n_groups << 1;
    uint32_t rem_hvx = (cols >> 8) & 7u;
    uint32_t rem_u64 = rem_hvx << 1;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_tail_mask = v_zero;
    if (rem_hvx > 0u) {
        *(HVX_Vector *)sc_pad64 = v_zero;
        for (uint32_t k = 0u; k < rem_u64; k++) sc_pad64[k] = ~0ULL;
        v_tail_mask = *(const HVX_Vector *)sc_pad64;
    }

    uint32_t max_q_rows = (96u * 1024u) / q_stride;
    uint32_t max_s_rows = (31u * 1024u) / sc_row_bytes;
    uint32_t tile_rows = max_q_rows < max_s_rows ? max_q_rows : max_s_rows;
    uint32_t default_cap = (cols == 2048u) ? 96u : UDMA_DEFAULT_TILE_CAP;
    if (tile_rows > default_cap) tile_rows = default_cap;
    tile_rows &= ~31u;

    uint32_t ba_row_bytes = cols << 2;
    uint32_t ba_tile = (UDMA_SLOT_BYTES / ba_row_bytes) & ~1u;
    const HVX_Vector *xv_f32 = (const HVX_Vector *)dj->x_f32;

    if (dj->udma_mode == 0u
        || __atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE) != 0u
        || g_ctx.vtcm_bytes < UDMA_VTCM_MIN_BYTES
        || (cols & 255u) != 0u
        || tile_rows < 32u
        || ba_tile < 2u) {
        if (r0 < r1) {
            gemv_job_t tmp;
            tmp.qs_all = dj->qkv_qs;
            tmp.sc_all = dj->qkv_sc;
            tmp.rows   = total_rows;
            tmp.cols   = cols;
            tmp.out    = dj->qkv_out;
            run_q4_gemv_fallback_range(&tmp, r0, r1, v_tail_mask, sc_pad64);
            if (r0 < qkv_dim) {
                uint32_t c1 = (r1 < qkv_dim) ? r1 : qkv_dim;
                dn_conv_silu_range(dj->qkv_out, dj->conv_w, dj->conv_hist, dj->conv_out, qkv_dim, r0, c1);
            }
        }
        if (ba_r0 < ba_r1) {
            f32_gemv_rows_aligned(dj->ba_f32 + (size_t)ba_r0 * cols, xv_f32, dj->ba_out + ba_r0, ba_r1 - ba_r0, cols);
        }
        return;
    }

    uint8_t *slot_buf[2];
    slot_buf[0] = g_ctx.udma_buf_vtcm + (size_t)tid * UDMA_THR_BUF_BYTES;
    slot_buf[1] = slot_buf[0] + UDMA_SLOT_BYTES;
    udma_desc_slot_t *desc_bank[2];
    desc_bank[0] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 0u;
    desc_bank[1] = g_ctx.udma_desc_vtcm + (size_t)tid * UDMA_DESC_SLOTS_PER_THR + 4u;
    uint32_t ctrl_flags = udma_mode_ctrl_flags(dj->udma_mode);

    uint32_t cur = 0u;
    uint32_t ba_started = 0u;
    uint32_t ba_cur = ba_r0;
    uint32_t ba_take_cur = 0u;

    if (r0 < r1) {
        uint32_t r_cur = r0;
        uint32_t take_cur = (r1 - r_cur) < tile_rows ? (r1 - r_cur) : tile_rows;
        {
            udma_desc_1d_t *dq = &desc_bank[0][0].d1;
            udma_desc_1d_t *ds = &desc_bank[0][1].d1;
            udma_build_1d(dq, ds,   dj->qkv_qs + (size_t)r_cur * q_stride, slot_buf[0] + 0u,          take_cur * q_stride,     ctrl_flags);
            udma_build_1d(ds, NULL, dj->qkv_sc + (size_t)r_cur * n_groups, slot_buf[0] + 96u * 1024u, take_cur * sc_row_bytes, ctrl_flags);
            udma_desc_clean_nosync(dq);
            udma_desc_clean_nosync(ds);
            udma_desc_sync();
            udma_start(dq);
        }

        while (r_cur < r1) {
            uint32_t r_next = r_cur + take_cur;
            uint32_t take_next = 0u;
            uint32_t nxt = cur ^ 1u;
            if (r_next < r1) {
                take_next = (r1 - r_next) < tile_rows ? (r1 - r_next) : tile_rows;
                udma_desc_1d_t *dq = &desc_bank[nxt][0].d1;
                udma_desc_1d_t *ds = &desc_bank[nxt][1].d1;
                udma_build_1d(dq, ds,   dj->qkv_qs + (size_t)r_next * q_stride, slot_buf[nxt] + 0u,          take_next * q_stride,     ctrl_flags);
                udma_build_1d(ds, NULL, dj->qkv_sc + (size_t)r_next * n_groups, slot_buf[nxt] + 96u * 1024u, take_next * sc_row_bytes, ctrl_flags);
                udma_desc_clean_nosync(dq);
                udma_desc_clean_nosync(ds);
                udma_desc_sync();
            } else if (ba_cur < ba_r1) {
                ba_take_cur = (ba_r1 - ba_cur) < ba_tile ? (ba_r1 - ba_cur) : ba_tile;
                udma_desc_1d_t *db = &desc_bank[nxt][0].d1;
                udma_build_1d(db, NULL, dj->ba_f32 + (size_t)ba_cur * cols, slot_buf[nxt], ba_take_cur * ba_row_bytes, ctrl_flags);
                udma_desc_publish(db);
            }

            uint32_t dm_raw = 0u;
            int rc = udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw);
            if (rc != UDMA_OK) {
                __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
                gemv_job_t tmp;
                tmp.qs_all = dj->qkv_qs;
                tmp.sc_all = dj->qkv_sc;
                tmp.rows   = total_rows;
                tmp.cols   = cols;
                tmp.out    = dj->qkv_out;
                run_q4_gemv_fallback_range(&tmp, r_cur, r1, v_tail_mask, sc_pad64);
                if (r_cur < qkv_dim) {
                    uint32_t c1 = (r1 < qkv_dim) ? r1 : qkv_dim;
                    dn_conv_silu_range(dj->qkv_out, dj->conv_w, dj->conv_hist, dj->conv_out, qkv_dim, r_cur, c1);
                }
                if (ba_cur < ba_r1) {
                    f32_gemv_rows_aligned(dj->ba_f32 + (size_t)ba_cur * cols, xv_f32, dj->ba_out + ba_cur, ba_r1 - ba_cur, cols);
                }
                return;
            }

            if (take_next > 0u) {
                udma_start(&desc_bank[nxt][0].d1);
            } else if (ba_take_cur > 0u) {
                udma_start(&desc_bank[nxt][0].d1);
                ba_started = 1u;
            }

            const uint8_t *qs_tile = slot_buf[cur];
            const uint16_t *sc_tile = (const uint16_t *)(slot_buf[cur] + 96u * 1024u);
            run_q4_gemv_subblock_vtcm(qs_tile, sc_tile, dj->qkv_out + r_cur, take_cur, cols, v_tail_mask);
            if (r_cur < qkv_dim) {
                uint32_t c1 = (r_cur + take_cur < qkv_dim) ? (r_cur + take_cur) : qkv_dim;
                dn_conv_silu_range(dj->qkv_out, dj->conv_w, dj->conv_hist, dj->conv_out, qkv_dim, r_cur, c1);
            }

            r_cur = r_next;
            take_cur = take_next;
            cur = nxt;
        }
    }

    if (ba_cur < ba_r1) {
        if (!ba_started) {
            ba_take_cur = (ba_r1 - ba_cur) < ba_tile ? (ba_r1 - ba_cur) : ba_tile;
            udma_desc_1d_t *db = &desc_bank[cur][0].d1;
            udma_build_1d(db, NULL, dj->ba_f32 + (size_t)ba_cur * cols, slot_buf[cur], ba_take_cur * ba_row_bytes, ctrl_flags);
            udma_desc_publish(db);
            udma_start(db);
        }
        while (ba_cur < ba_r1) {
            uint32_t ba_next = ba_cur + ba_take_cur;
            uint32_t ba_take_next = (ba_next < ba_r1)
                ? (((ba_r1 - ba_next) < ba_tile) ? (ba_r1 - ba_next) : ba_tile)
                : 0u;
            uint32_t nxt = cur ^ 1u;
            if (ba_take_next > 0u) {
                udma_desc_1d_t *db = &desc_bank[nxt][0].d1;
                udma_build_1d(db, NULL, dj->ba_f32 + (size_t)ba_next * cols, slot_buf[nxt], ba_take_next * ba_row_bytes, ctrl_flags);
                udma_desc_publish(db);
            }
            uint32_t dm_raw = 0u;
            if (udma_wait_bounded(UDMA_DEFAULT_TIMEOUT_TICKS, &dm_raw) != UDMA_OK) {
                __atomic_store_n(&g_udma_disabled, 1u, __ATOMIC_RELEASE);
                f32_gemv_rows_aligned(dj->ba_f32 + (size_t)ba_cur * cols, xv_f32, dj->ba_out + ba_cur, ba_r1 - ba_cur, cols);
                return;
            }
            if (ba_take_next > 0u) {
                udma_start(&desc_bank[nxt][0].d1);
            }
            f32_gemv_rows_aligned((const float *)slot_buf[cur], xv_f32, dj->ba_out + ba_cur, ba_take_cur, cols);
            ba_cur = ba_next;
            ba_take_cur = ba_take_next;
            cur = nxt;
        }
    }
}

static inline void attn_slice_head_range(
    const attn_job_t *aj, uint32_t tid, uint32_t nt, uint32_t *out_h0, uint32_t *out_h1
) {
    uint32_t n_heads = aj->n_heads;
    uint32_t hd = aj->hd;
    if (aj->kv_fmt == KV_FMT_Q8) {
        uint32_t G = n_heads / aj->n_kv;
        uint32_t g_sz = 1u;
        if (G == 5u && (n_heads / 5u) >= nt) g_sz = 5u;
        else if ((G & 3u) == 0u && (n_heads >> 2) >= nt) g_sz = 4u;
        else if ((G & 1u) == 0u && (n_heads >> 1) >= nt) g_sz = 2u;
        uint32_t n_groups = n_heads / g_sz;
        uint32_t chunk = (n_groups + nt - 1u) / nt;
        uint32_t grp0 = tid * chunk;
        uint32_t grp1 = grp0 + chunk;
        if (grp0 >= n_groups) { *out_h0 = n_heads; *out_h1 = n_heads; return; }
        if (grp1 > n_groups) grp1 = n_groups;
        *out_h0 = grp0 * g_sz;
        *out_h1 = grp1 * g_sz;
        return;
    }
    if (aj->kv_fmt == KV_FMT_F16) {
        uint32_t G = n_heads / aj->n_kv;
        uint32_t scores_stride = (aj->seq_len + 31u) & ~31u;
        if (scores_stride == 0u) scores_stride = 32u;
        uint32_t g_sz = 1u;
        if (G == 5u && hd == 64u && (n_heads / 5u) >= nt && (5u * scores_stride <= 16384u)) g_sz = 5u;
        else if ((G & 3u) == 0u && (n_heads >> 2) >= nt && (4u * scores_stride <= 16384u)) g_sz = 4u;
        else if ((G & 1u) == 0u && (n_heads >> 1) >= nt && (2u * scores_stride <= 16384u)) g_sz = 2u;
        uint32_t n_groups = n_heads / g_sz;
        uint32_t chunk = (n_groups + nt - 1u) / nt;
        uint32_t grp0 = tid * chunk;
        uint32_t grp1 = grp0 + chunk;
        if (grp0 >= n_groups) { *out_h0 = n_heads; *out_h1 = n_heads; return; }
        if (grp1 > n_groups) grp1 = n_groups;
        *out_h0 = grp0 * g_sz;
        *out_h1 = grp1 * g_sz;
        return;
    }
    uint32_t chunk = (n_heads + nt - 1u) / nt;
    uint32_t h0 = tid * chunk;
    uint32_t h1 = h0 + chunk;
    if (h0 >= n_heads) { *out_h0 = n_heads; *out_h1 = n_heads; return; }
    if (h1 > n_heads) h1 = n_heads;
    *out_h0 = h0;
    *out_h1 = h1;
}

static inline uint32_t attn_can_quant_out_q4(const attn_job_t *aj, uint32_t nt) {
    uint32_t hd = aj->hd;
    uint32_t n_heads = aj->n_heads;
    if (((n_heads * hd) & 255u) != 0u) return 0u;
    uint32_t prev = 0u;
    for (uint32_t t = 0u; t < nt; t++) {
        uint32_t h0 = 0u, h1 = 0u;
        attn_slice_head_range(aj, t, nt, &h0, &h1);
        if (h0 == h1) continue;
        if (h0 != prev) return 0u;
        if (((h0 * hd) & 255u) != 0u || ((h1 * hd) & 255u) != 0u) return 0u;
        prev = h1;
    }
    return prev == n_heads ? 1u : 0u;
}

__attribute__((noinline))
static void attn_prep_q_heads_range(const attn_prep_quant_job_t *pq, uint32_t hd, uint32_t h0, uint32_t h1) {
    if (pq->gated) {
        for (uint32_t head = h0; head < h1; head++) {
            const float *q_src = pq->q_src + (size_t)head * (hd * 2u);
            const float *g_src = q_src + hd;
            __builtin_memcpy(pq->gate_dst + (size_t)head * hd, g_src, (size_t)hd * sizeof(float));
            float *qd = pq->q_dst + (size_t)head * hd;
            if (pq->q_nw) {
                dsp_rmsnorm(q_src, pq->q_nw, hd, pq->eps, qd);
            } else {
                __builtin_memcpy(qd, q_src, (size_t)hd * sizeof(float));
            }
            hvx_rope_head(qd, pq->rotary_dim, pq->cos_t, pq->sin_t);
        }
    } else {
        for (uint32_t head = h0; head < h1; head++) {
            float *qd = pq->q_dst + (size_t)head * hd;
            if (pq->q_nw) dsp_rmsnorm(qd, pq->q_nw, hd, pq->eps, qd);
            hvx_rope_head(qd, pq->rotary_dim, pq->cos_t, pq->sin_t);
        }
    }
}

__attribute__((noinline))
static void attn_quant_out_q4_range(const float *attn_out, uint32_t elem0, uint32_t elem1, uint32_t total_elems, uint32_t tid) {
    uint32_t b0 = elem0 >> 8;
    uint32_t b1 = elem1 >> 8;
    HVX_Vector *vlo_dst = (HVX_Vector *)g_ctx.x_lo;
    HVX_Vector *vhi_dst = (HVX_Vector *)g_ctx.x_hi;
    uint32_t x_al = (((uintptr_t)attn_out) & 127u) == 0u;
    for (uint32_t g8 = b0; g8 < b1; g8++) {
        uint32_t g_base = g8 << 3;
        HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
        for (uint32_t k = 0u; k < 8u; k++) {
            uint32_t g = g_base + k;
            const float *p = attn_out + (g << 5);
            HVX_Vector v = x_al ? *(const HVX_Vector *)p : hvx_load_unaligned(p);
            HVX_Vector vb = hvx_quant_group32_vec(v, &g_ctx.x_sc_hf[g], &g_ctx.x_sc_f32[g], &g_ctx.x_sum_x8[g]);
            acc_lo = Q6_V_valign_VVR(vb, acc_lo, 16);
            acc_hi = Q6_V_valign_VVR(Q6_V_vror_VR(vb, 16), acc_hi, 16);
        }
        vlo_dst[g8] = acc_lo;
        vhi_dst[g8] = acc_hi;
    }
    if (tid == 0u) {
        uint32_t n_groups = total_elems >> 5;
        uint32_t pad_end = (n_groups + 63u) & ~63u;
        for (uint32_t g = n_groups; g < pad_end; g++) {
            g_ctx.x_sc_f32[g] = 0.0f;
            g_ctx.x_sc_hf[g] = 0u;
            g_ctx.x_sum_x8[g] = 0;
        }
    }
}

__attribute__((noinline))
static void run_attn_prep_quant_slice(uint32_t tid) {
    const attn_job_t *aj = &g_ctx.attn_job;
    const attn_prep_quant_job_t *pq = &g_ctx.attn_pq_job;
    uint32_t h0 = 0u, h1 = 0u;
    attn_slice_head_range(aj, tid, g_ctx.n_threads, &h0, &h1);
    if (h0 < h1) {
        attn_prep_q_heads_range(pq, aj->hd, h0, h1);
    }
    run_attn_slice(tid);
    if (pq->quant_out_q4) {
        attn_quant_out_q4_range(aj->attn_out, h0 * aj->hd, h1 * aj->hd, aj->n_heads * aj->hd, tid);
    }
}

#endif
